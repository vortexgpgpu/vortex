// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

`include "VX_define.vh"

`ifdef VX_CFG_TCU_WGMMA_ENABLE

//
// Per-block A buffer (k-stripe storage, supports both block-major and
// row-major SMEM layouts).
//
// Holds the M_STEPS A-blocks for the current k-stripe of one warp slot.
// Storage is A_STRIPE_WORDS = M_STEPS × tcM × tcK 32-bit words, indexed
// by `row_idx * tcK + k_in` where row_idx ∈ [0, M_STEPS*tcM). The output
// mux is layout-agnostic — only the fetch path differs.
//
// Mode is selected by the descriptor's stride field (req_desc_a[31:18]):
//   stride == 0 → block-major. SMEM layout:
//     A_smem[(k_blk * M_STEPS + m_blk) * BLOCK_WORDS + i*TC_K + k_in]
//   stride != 0 → row-major (matches WGMMA SS descriptors and
//     DXA-loaded slabs). ldm_words = the stride field = words per row.
//     A_smem[row * ldm_words + col_word].
//
// Block-major refill key = {desc_a, step_k}; one fetch reads M_STEPS
// adjacent bank-rows (one full stripe) starting at
//   base_a + step_k * M_STEPS * BLOCK_BANK_ROWS.
//
// Row-major refill key = {desc_a, step_k}; the FSM issues one LMEM read
// per row (M_STEPS*tcM total) at addr
//   base_a + (r * ldm_words + step_k * tcK) >> log2(BANK_ROW_WORDS)
// and extracts tcK consecutive words at lane
//   (r * ldm_words + step_k * tcK) & (BANK_ROW_WORDS-1).
//
// Output rs1_data carries one A-block per cycle, selected by step_m.
// Format-aware sub-word extraction (fp16/fp8 packing) happens
// downstream in the FEDP grid; abuf is word pass-through.
//

module VX_tcu_abuf import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID     = "",
    parameter         NUM_BANKS       = 4,
    parameter         BANK_ADDR_WIDTH = 12
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] abuf_stalls,
    output wire [PERF_CTR_BITS-1:0] lmem_reads,
`endif

    // Execute-side observation (req_valid is already gated to WGMMA)
    input  wire [NW_WIDTH-1:0]      req_wid,
    input  wire                     req_valid,
    input  wire                     req_setup,
    input  wire [3:0]               req_step_m,
    input  wire [3:0]               req_step_n,
    input  wire [3:0]               req_step_k,
    input  wire [`VX_CFG_XLEN-1:0]  req_desc_a,
    input  wire                     req_a_is_smem,
    input  wire                     req_is_sparse,
    input  wire [UUID_WIDTH-1:0]    req_uuid,

    // LMEM bank-parallel read port
    VX_mem_bus_if.master            tcu_lmem_if,

    // Outputs
    output wire                     abuf_ready,
    output wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] abuf_rs1_data
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_VAR (req_wid)

    // -----------------------------------------------------------------------
    // Constants
    // -----------------------------------------------------------------------

    localparam BANK_SEL_BITS      = $clog2(NUM_BANKS);
    localparam WORD_SIZE_LOG2     = $clog2(`VX_CFG_XLEN / 8);
    localparam A_BLOCK_WORDS      = TCU_TC_M * TCU_WG_FEDP_K;
    localparam A_BLOCK_WORDS_SP   = TCU_TC_M * TCU_TC_K;
    localparam A_BLOCK_BANK_ROWS  = (A_BLOCK_WORDS + NUM_BANKS - 1) / NUM_BANKS;
    localparam A_BLOCK_BANK_ROWS_SP = (A_BLOCK_WORDS_SP + NUM_BANKS - 1) / NUM_BANKS;
    localparam BLOCK_WORDS_PADDED = A_BLOCK_BANK_ROWS * NUM_BANKS;
    localparam BLOCK_WORDS_PADDED_SP = A_BLOCK_BANK_ROWS_SP * NUM_BANKS;
    localparam A_STRIPE_BANK_ROWS = TCU_WG_M_STEPS * A_BLOCK_BANK_ROWS;
    localparam A_STRIPE_BANK_ROWS_SP = TCU_WG_M_STEPS * A_BLOCK_BANK_ROWS_SP;
    localparam A_STRIPE_WORDS     = A_STRIPE_BANK_ROWS * NUM_BANKS;
    // XLEN ratio: each physical LMEM bank-row carries XLEN_RATIO logical
    // 32-bit bank-rows side-by-side. Smem layout is XLEN-independent, so the
    // LMEM fetch count and stride must scale down by XLEN_RATIO.
    localparam XLEN_RATIO         = `VX_CFG_XLEN / 32;
    localparam BANK_ROW_WORDS     = NUM_BANKS * XLEN_RATIO; // 32-bit words per LMEM bank-row
    localparam BANK_ROW_WORDS_LOG2 = $clog2(BANK_ROW_WORDS);
    localparam A_STRIPE_LMEM_ROWS = (A_STRIPE_WORDS + BANK_ROW_WORDS - 1) / BANK_ROW_WORDS;
    localparam A_STRIPE_LMEM_ROWS_SP = (A_STRIPE_BANK_ROWS_SP * NUM_BANKS + BANK_ROW_WORDS - 1) / BANK_ROW_WORDS;
    // Row-major path issues one LMEM read per logical row (M_STEPS*TC_M rows).
    localparam A_TOTAL_ROWS       = TCU_WG_M_STEPS * TCU_TC_M;
    localparam FETCH_CTR_W_BM     = `CLOG2(A_STRIPE_LMEM_ROWS + 1);
    localparam FETCH_CTR_W_RM     = `CLOG2(A_TOTAL_ROWS + 1);
    localparam FETCH_CTR_W        = (FETCH_CTR_W_BM > FETCH_CTR_W_RM) ? FETCH_CTR_W_BM : FETCH_CTR_W_RM;
    localparam K_STEPS_W          = `CLOG2(TCU_WG_K_STEPS);
    // ldm field width: the descriptor's per-row 32-bit-word stride.
    localparam LDM_W              = TCU_SMEM_DESC_LDM_BITS;

    // Canonical configs fit an A block in one bank-row normally and two
    // bank-rows with dense FEDP2K.

    // -----------------------------------------------------------------------
    // Resident slot state
    // -----------------------------------------------------------------------

    logic                       slot_valid_r;
    logic [BANK_ADDR_WIDTH-1:0] slot_desc_a_row_base_r;
    logic [`UP(K_STEPS_W)-1:0]  slot_step_k_r;
    logic                       slot_fetching_r;
    // Row-major mode: latched per-row stride. ldm_words=0 means block-major;
    // the fetch FSM falls through to the existing path. Latched at alloc_en
    // alongside fetch_base_r and slot_step_k_r.
    logic                       slot_row_major_r;
    logic [LDM_W-1:0]           slot_ldm_words_r;
    logic [BANK_ROW_WORDS_LOG2-1:0] slot_desc_a_inrow_r;
    logic                       slot_is_sparse_r;
    // Swizzled row-major slab (128 B mode) and whether this fetch gathers
    // GATHER_ROWS rows per LMEM read.
`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    logic                       slot_swz_r;
    logic                       slot_gather_r;
`else
    wire                        slot_swz_r    = 1'b0;
    wire                        slot_gather_r = 1'b0;
`endif

    wire [`UP(K_STEPS_W)-1:0]   req_step_k_trunc = `UP(K_STEPS_W)'(req_step_k);
    if (4 > K_STEPS_W) begin : g_step_k_upper_unused
        `UNUSED_VAR (req_step_k[3:`UP(K_STEPS_W)])
    end

    // The WGMMA wrapper supplies the setup-latched descriptor on compute uops.
    wire is_first_compute_uop = (req_step_m == '0) && (req_step_n == '0) && (req_step_k == '0);
    `UNUSED_VAR (req_step_n)  // only used in is_first_uop computation

    // Force a refetch on every WGMMA's first compute uop. A cooperative-load
    // pattern (K-tile loop rewrites A_warp_smem in place, issues a fresh
    // WGMMA with an unchanged descriptor) would incorrectly hit the cached
    // stripe and serve stale A data if residency were checked by desc_a alone.
    // refetched_for_first_compute_r gates stripe_resident: cleared until the
    // current WGMMA's first compute fetch completes, then set; cleared again
    // on later compute uops so the next WGMMA always triggers a fresh fetch.
    reg refetched_for_first_compute_r;
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // The descriptor the slot was fetched for: an async turn's prefetch may
    // fill the slot for a descriptor its first WGMMA does not use.
    logic [31:0] slot_key_r;
    wire key_match = (slot_key_r == req_desc_a[31:0]);
`else
    wire key_match = 1'b1;
`endif
    wire stripe_resident = slot_valid_r
                        && (slot_step_k_r == req_step_k_trunc)
                        && (!is_first_compute_uop || refetched_for_first_compute_r)
                        && key_match;

    // RS mode (a_from_smem=0): A from registers, abuf bypassed → always ready.
    wire need_smem  = req_valid && req_a_is_smem;
    wire need_fetch = need_smem && !stripe_resident;
    wire alloc_en   = need_fetch && !slot_fetching_r;

    assign abuf_ready = !req_valid || !req_a_is_smem || stripe_resident;

    wire fire = req_valid && abuf_ready;

    // -----------------------------------------------------------------------
    // Address compute
    // -----------------------------------------------------------------------
    // base_a is the bank-row address of block(k=0, m=0). One k-stripe is
    // M_STEPS adjacent bank-rows starting at base + k * M_STEPS.

    localparam DESC_ADDR_W = BANK_ADDR_WIDTH + BANK_SEL_BITS;
    wire [DESC_ADDR_W-1:0]      desc_a_word_base = DESC_ADDR_W'(req_desc_a[TCU_SMEM_DESC_OFF_BITS-1:0] >> WORD_SIZE_LOG2);
    wire [BANK_ADDR_WIDTH-1:0]  desc_a_row_base  = desc_a_word_base[BANK_SEL_BITS +: BANK_ADDR_WIDTH];
    if (BANK_SEL_BITS > 0) begin : g_addr_lsb_unused
        `UNUSED_VAR (desc_a_word_base[BANK_SEL_BITS-1:0])
    end
    // desc_a's low bits encode the smem byte offset; the bits above carry the
    // per-row word stride (matches WGMMA SS descriptor). Stride=0 keeps
    // the canonical block-major layout; non-zero selects the row-major path.
    wire [LDM_W-1:0] desc_a_ldm_words = req_desc_a[TCU_SMEM_DESC_OFF_BITS +: LDM_W];
`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    wire desc_a_swz = (req_desc_a[TCU_SMEM_DESC_SWZ_LSB +: 2] == TCU_SMEM_SWZ_128B);
`endif
    // The base's 32-bit-word offset inside its bank row; the row-major row
    // offsets start from it, as SimX reads A from the exact base.
    wire [BANK_ROW_WORDS_LOG2-1:0] desc_a_inrow = BANK_ROW_WORDS_LOG2'(req_desc_a[TCU_SMEM_DESC_OFF_BITS-1:0] >> 2);
    if (`VX_CFG_XLEN > 32) begin : g_desc_a_upper_unused
        `UNUSED_VAR (req_desc_a[`VX_CFG_XLEN-1:32])
    end

    localparam STRIPE_STRIDE_BANK_ROWS = A_STRIPE_LMEM_ROWS;

    // Compute uops use the setup-latched descriptor. Without this,
    // k-stripe-transition refills mid-WGMMA would compute the wrong fetch_base.
    wire [BANK_ADDR_WIDTH-1:0]  effective_desc_a_row_base =
        is_first_compute_uop ? desc_a_row_base : slot_desc_a_row_base_r;
    wire [LDM_W-1:0]            effective_ldm_words =
        is_first_compute_uop ? desc_a_ldm_words : slot_ldm_words_r;
    wire                        effective_row_major = (effective_ldm_words != '0);
`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    wire                        effective_swz =
        is_first_compute_uop ? desc_a_swz : slot_swz_r;
`endif
    wire [BANK_ROW_WORDS_LOG2-1:0] effective_inrow =
        is_first_compute_uop ? desc_a_inrow : slot_desc_a_inrow_r;

    // Block-major stripe base (unchanged): one fetch covers M_STEPS A-blocks.
    wire [BANK_ADDR_WIDTH-1:0]  stripe_base =
        effective_desc_a_row_base
      + BANK_ADDR_WIDTH'(req_step_k_trunc) * BANK_ADDR_WIDTH'(STRIPE_STRIDE_BANK_ROWS);
    // M_STEPS, A_BLOCK_BANK_ROWS are compile-time; STRIPE_STRIDE_BANK_ROWS
    // is a power of 2 in canonical configs, so synth folds the multiply
    // into a shift.

    // -----------------------------------------------------------------------
    // Fetch FSM
    // -----------------------------------------------------------------------

    typedef enum logic {
        S_IDLE  = 1'b0,
        S_FETCH = 1'b1
    } state_e;
    state_e fsm_state_r;

    wire in_fetch = (fsm_state_r == S_FETCH);

    logic [FETCH_CTR_W-1:0]     req_ctr_r;
    logic [FETCH_CTR_W-1:0]     rsp_ctr_r;
    logic                       req_inflight_r;
    logic [BANK_ADDR_WIDTH-1:0] fetch_base_r;

    // Total fetches differs by mode:
    //   block-major: A_STRIPE_LMEM_ROWS adjacent bank-row reads
    //   row-major:   A_TOTAL_ROWS per-row reads (one per logical row)
    wire [FETCH_CTR_W-1:0] target_fetches = slot_row_major_r
        ? (slot_gather_r ? FETCH_CTR_W'(A_TOTAL_ROWS / GATHER_ROWS) : FETCH_CTR_W'(A_TOTAL_ROWS))
        : (slot_is_sparse_r ? FETCH_CTR_W'(A_STRIPE_LMEM_ROWS_SP)
                            : FETCH_CTR_W'(A_STRIPE_LMEM_ROWS));

    wire all_requested = (req_ctr_r >= target_fetches);
    wire can_issue     = in_fetch && !all_requested
                      && (!req_inflight_r || tcu_lmem_if.rsp_valid);
    wire last_rsp      = in_fetch && tcu_lmem_if.rsp_valid
                      && (rsp_ctr_r == target_fetches - FETCH_CTR_W'(1));

    // Per-row 32-bit-word offset (relative to fetch_base_r * BANK_ROW_WORDS).
    // Width = LDM (row stride) + counter + a bit for step_k*TC_K headroom.
    // The offset is linear in the fetch counter and the first issue is at
    // least one cycle after alloc: the step_k product is registered at alloc
    // and each request/response accumulates the row stride, keeping the
    // multiplier off the LMEM request-address and response-lane paths.
    localparam ROW_OFF_W = LDM_W + FETCH_CTR_W + 4;

    // Shared-memory swizzle (128 B mode): 16 B chunk c of LMEM row r sits at
    // chunk c ^ r[2:0]. With 16 B row segments and a one-row stride, 8
    // consecutive rows' segments occupy 8 distinct chunks, so one gather read
    // (a per-bank row address) returns all of them.
    localparam GATHER_ROWS = 8;
    localparam CHUNK_WORDS = 4;
    localparam BANKS_PER_CHUNK = 16 / (`VX_CFG_XLEN / 8);
`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    `STATIC_ASSERT(BANK_ROW_WORDS * 4 == 128, ("VX_CFG_TCU_SWIZZLE_ENABLE needs a 128-byte LMEM bank row"))
    localparam bit GATHER_OK = (TCU_WG_FEDP_K == CHUNK_WORDS) && (A_TOTAL_ROWS % GATHER_ROWS == 0);
`endif
    localparam ROW_STEP_GATHER = BANK_ROW_WORDS * GATHER_ROWS;
    wire [3:0] row_k_words_alloc = req_is_sparse ? 4'(TCU_TC_K) : 4'(TCU_WG_FEDP_K);

    wire [ROW_OFF_W-1:0] row_word_off_init =
        ROW_OFF_W'(req_step_k_trunc) * ROW_OFF_W'(row_k_words_alloc)
      + ROW_OFF_W'(effective_inrow);

    logic [ROW_OFF_W-1:0] row_word_off_req_r;
    logic [ROW_OFF_W-1:0] row_word_off_rsp_r;

    wire [BANK_ADDR_WIDTH-1:0] row_lmem_addr =
        fetch_base_r + BANK_ADDR_WIDTH'(row_word_off_req_r >> BANK_ROW_WORDS_LOG2);

    // LMEM master driver
    assign tcu_lmem_if.req_valid       = can_issue;
    assign tcu_lmem_if.req_data.rw     = 1'b0;
    assign tcu_lmem_if.req_data.addr   = slot_row_major_r
        ? row_lmem_addr
        : (fetch_base_r + BANK_ADDR_WIDTH'(req_ctr_r));
    // Gather read q covers rows 8q..8q+7. Row j's segment is in LMEM row
    // R + j (R = this read's first row) at chunk c0 ^ (R + j)[2:0], so the
    // bank holding chunk p reads row R + ((p ^ c0) - R)[2:0].
    wire [BANK_ADDR_WIDTH-1:0] g_req_row = fetch_base_r + BANK_ADDR_WIDTH'(row_word_off_req_r >> BANK_ROW_WORDS_LOG2);
    wire [2:0]                 g_req_c0  = 3'((row_word_off_req_r & ROW_OFF_W'(BANK_ROW_WORDS - 1)) >> 2);
    logic [NUM_BANKS-1:0][`VX_CFG_XLEN-1:0] g_req_addrs;
    always_comb begin
        g_req_addrs = '0;
        for (int b = 0; b < NUM_BANKS; ++b) begin
            automatic logic [2:0] p = 3'(b / BANKS_PER_CHUNK);
            automatic logic [2:0] j = (p ^ g_req_c0) - 3'(g_req_row);
            g_req_addrs[b] = `VX_CFG_XLEN'(g_req_row + BANK_ADDR_WIDTH'(j));
        end
    end
    assign tcu_lmem_if.req_data.data   = slot_gather_r ? g_req_addrs : '0;
    assign tcu_lmem_if.req_data.byteen = slot_gather_r ? '1 : '0;
    assign tcu_lmem_if.req_data.attr   = '0;
    assign tcu_lmem_if.req_data.tag.uuid  = req_uuid;
    assign tcu_lmem_if.req_data.tag.value = '0;
    assign tcu_lmem_if.rsp_ready       = 1'b1;
    `UNUSED_VAR (tcu_lmem_if.rsp_data.tag)

    always_ff @(posedge clk) begin
        if (reset) begin
            fsm_state_r            <= S_IDLE;
            req_ctr_r              <= '0;
            rsp_ctr_r              <= '0;
            row_word_off_req_r     <= '0;
            row_word_off_rsp_r     <= '0;
            req_inflight_r         <= 1'b0;
            slot_valid_r           <= 1'b0;
            slot_fetching_r        <= 1'b0;
            slot_desc_a_row_base_r <= '0;
            slot_step_k_r          <= '0;
            fetch_base_r           <= '0;
            slot_row_major_r       <= 1'b0;
            slot_ldm_words_r       <= '0;
            slot_desc_a_inrow_r    <= '0;
            slot_is_sparse_r       <= 1'b0;
        `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
            slot_swz_r             <= 1'b0;
            slot_gather_r          <= 1'b0;
        `endif
            refetched_for_first_compute_r <= 1'b0;
        end else begin
            if (req_setup) begin
                fsm_state_r      <= S_IDLE;
                req_ctr_r        <= '0;
                rsp_ctr_r        <= '0;
                req_inflight_r   <= 1'b0;
                slot_valid_r     <= 1'b0;
                slot_fetching_r  <= 1'b0;
                refetched_for_first_compute_r <= 1'b0;
            end else begin
                // Inflight tracker (single outstanding request at a time)
                if (tcu_lmem_if.rsp_valid)
                    req_inflight_r <= 1'b0;
                if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready)
                    req_inflight_r <= 1'b1;

                // Latch descriptor fields on the first compute uop, and with
                // async WGMMA not under a fetch, which reads them.
                if (req_valid && is_first_compute_uop
                `ifdef VX_CFG_TCU_ASYNC_ENABLE
                    && !slot_fetching_r
                `endif
                    ) begin
                    slot_desc_a_row_base_r <= desc_a_row_base;
                    slot_ldm_words_r       <= desc_a_ldm_words;
                    slot_desc_a_inrow_r    <= desc_a_inrow;
                    slot_row_major_r       <= (desc_a_ldm_words != '0);
                `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
                    slot_swz_r             <= desc_a_swz;
                `endif
                end

                if (last_rsp && is_first_compute_uop)
                    refetched_for_first_compute_r <= 1'b1;
                else if (fire && !is_first_compute_uop)
                    refetched_for_first_compute_r <= 1'b0;

                case (fsm_state_r)
                    S_IDLE: begin
                        if (alloc_en) begin
                            fsm_state_r      <= S_FETCH;
                            slot_fetching_r  <= 1'b1;
                            slot_valid_r     <= 1'b0;
                            slot_step_k_r    <= req_step_k_trunc;
                            slot_is_sparse_r  <= req_is_sparse;
                        `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
                            slot_gather_r     <= GATHER_OK && effective_row_major && effective_swz && !req_is_sparse
                                              && (effective_ldm_words == LDM_W'(BANK_ROW_WORDS));
                        `endif
                            // Row-major base is the A_warp start bank-row (no
                            // step_k offset; per-row arithmetic derives the
                            // exact LMEM addr). Block-major base is the stripe
                            // origin (step_k already factored in).
                            fetch_base_r     <= effective_row_major
                                ? effective_desc_a_row_base
                                : stripe_base;
                        `ifdef VX_CFG_TCU_ASYNC_ENABLE
                            slot_key_r       <= req_desc_a[31:0];
                        `endif
                            req_ctr_r        <= '0;
                            rsp_ctr_r        <= '0;
                            row_word_off_req_r <= row_word_off_init;
                            row_word_off_rsp_r <= row_word_off_init;
                            req_inflight_r   <= 1'b0;
                        end
                    end
                    S_FETCH: begin
                        if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready) begin
                            req_ctr_r <= req_ctr_r + FETCH_CTR_W'(1);
                            row_word_off_req_r <= row_word_off_req_r + (slot_gather_r ? ROW_OFF_W'(ROW_STEP_GATHER)
                                                                                         : ROW_OFF_W'(slot_ldm_words_r));
                        end
                        if (last_rsp) begin
                            fsm_state_r     <= S_IDLE;
                            slot_fetching_r <= 1'b0;
                            slot_valid_r    <= 1'b1;
                            req_inflight_r  <= 1'b0;
                        end else if (tcu_lmem_if.rsp_valid) begin
                            rsp_ctr_r <= rsp_ctr_r + FETCH_CTR_W'(1);
                            row_word_off_rsp_r <= row_word_off_rsp_r + (slot_gather_r ? ROW_OFF_W'(ROW_STEP_GATHER)
                                                                                         : ROW_OFF_W'(slot_ldm_words_r));
                        end
                    end
                    default: fsm_state_r <= S_IDLE;
                endcase
            end
        end
    end

    // -----------------------------------------------------------------------
    // Storage (LUTRAM): A_STRIPE_BANK_ROWS × NUM_BANKS 32-bit words.
    // Each LMEM response writes one bank-row at offset rsp_ctr_r.
    // -----------------------------------------------------------------------

    wire [A_STRIPE_WORDS-1:0][31:0] storage_wdata;
    wire [A_STRIPE_WORDS-1:0]       storage_wren;

    wire storage_write = in_fetch && tcu_lmem_if.rsp_valid;
    wire [BANK_ROW_WORDS-1:0][31:0] rsp_words = tcu_lmem_if.rsp_data.data;

    // Row-major per-response decoding: the row being written is rsp_ctr_r,
    // and its tcK source words start at lane = row_word_off & (BANK_ROW_WORDS-1)
    // within the LMEM response (registered accumulator, see above).
    wire [BANK_ROW_WORDS_LOG2:0] row_lane_rsp = (BANK_ROW_WORDS_LOG2+1)'(
        row_word_off_rsp_r & ROW_OFF_W'(BANK_ROW_WORDS - 1));

    // Source word k of the current row. A lane past the response is never
    // written, so its index may wrap.
    // The response's LMEM row: its low bits are the swizzle key.
    wire [2:0] rsp_row = 3'(fetch_base_r) + 3'(row_word_off_rsp_r >> BANK_ROW_WORDS_LOG2);
    wire [2:0] rsp_key = slot_swz_r ? rsp_row : 3'd0;
`ifndef VX_CFG_TCU_SWIZZLE_ENABLE
    `UNUSED_VAR (rsp_key)
`endif

    wire [TCU_WG_FEDP_K-1:0][31:0] row_src_words;
    for (genvar k = 0; k < TCU_WG_FEDP_K; ++k) begin : g_row_src
        wire [`UP(BANK_ROW_WORDS_LOG2)-1:0] lin_idx = `UP(BANK_ROW_WORDS_LOG2)'(row_lane_rsp)
                                                    + `UP(BANK_ROW_WORDS_LOG2)'(k);
    `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        // 16 B chunk lin_idx[4:2] is stored at chunk lin_idx[4:2] ^ key.
        wire [`UP(BANK_ROW_WORDS_LOG2)-1:0] src_idx = (BANK_ROW_WORDS * 4 == 128)
            ? {lin_idx[`UP(BANK_ROW_WORDS_LOG2)-1:2] ^ (`UP(BANK_ROW_WORDS_LOG2)-2)'(rsp_key), lin_idx[1:0]}
            : lin_idx;
    `else
        wire [`UP(BANK_ROW_WORDS_LOG2)-1:0] src_idx = lin_idx;
    `endif
        assign row_src_words[k] = rsp_words[src_idx];
    end

    // Gather response: row j (of this read's 8) is chunk c0 ^ (rsp_row + j)[2:0].
    wire [2:0] g_rsp_c0 = 3'((row_word_off_rsp_r & ROW_OFF_W'(BANK_ROW_WORDS - 1)) >> 2);
    if (BANK_ROW_WORDS < GATHER_ROWS * CHUNK_WORDS) begin : g_gather_unused
        `UNUSED_VAR (g_rsp_c0)
    end
    wire [GATHER_ROWS-1:0][CHUNK_WORDS-1:0][31:0] g_rows;
    for (genvar j = 0; j < GATHER_ROWS; ++j) begin : g_gather_rows
        for (genvar k = 0; k < CHUNK_WORDS; ++k) begin : g_k
            if (BANK_ROW_WORDS >= GATHER_ROWS * CHUNK_WORDS) begin : g_fit
                wire [2:0] pj = g_rsp_c0 ^ (rsp_row + 3'(j));
                assign g_rows[j][k] = rsp_words[{pj, 2'(k)}];
            end else begin : g_nofit
                assign g_rows[j][k] = '0;
            end
        end
    end

    // Stripe word w has one source per mode: response word w % BANK_ROW_WORDS
    // (block-major) or row word w % k_words (row-major). The write data is
    // therefore fixed wiring, and only the enables decode rsp_ctr_r.
    for (genvar w = 0; w < A_STRIPE_WORDS; ++w) begin : g_storage_wr
        localparam DN_ROW = w / TCU_WG_FEDP_K;
        localparam DN_K   = w % TCU_WG_FEDP_K;
        localparam SP_ROW = w / TCU_TC_K;
        localparam SP_K   = w % TCU_TC_K;
        localparam BM_ROW = w / BANK_ROW_WORDS;
        localparam BM_B   = w % BANK_ROW_WORDS;

        wire dn_wren = slot_gather_r ? ((int'(rsp_ctr_r) == DN_ROW / GATHER_ROWS) && (DN_K < CHUNK_WORDS))
                                     : ((int'(rsp_ctr_r) == DN_ROW) && (int'(row_lane_rsp) + DN_K < BANK_ROW_WORDS));
        wire sp_wren = (int'(rsp_ctr_r) == SP_ROW) && (int'(row_lane_rsp) + SP_K < BANK_ROW_WORDS);
        wire bm_wren = (int'(rsp_ctr_r) == BM_ROW);

        assign storage_wren[w] = storage_write
                              && (slot_row_major_r ? (slot_is_sparse_r ? sp_wren : dn_wren)
                                                   : bm_wren);
        wire [31:0] dn_word = slot_gather_r ? g_rows[DN_ROW % GATHER_ROWS][DN_K % CHUNK_WORDS] : row_src_words[DN_K];
        assign storage_wdata[w] = slot_row_major_r
            ? (slot_is_sparse_r ? row_src_words[SP_K] : dn_word)
            : rsp_words[BM_B];
    end

    wire [A_STRIPE_WORDS-1:0][31:0] storage_rdata;

    VX_dp_ram #(
        .DATAW   (A_STRIPE_WORDS * 32),
        .SIZE    (1),
        .WRENW   (A_STRIPE_WORDS),
        .LUTRAM  (1),
        .OUT_REG (0),
        .RDW_MODE("W")
    ) storage_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (storage_write),
        .wren  (storage_wren),
        .waddr (1'b0),
        .wdata (storage_wdata),
        .raddr (1'b0),
        .rdata (storage_rdata)
    );

    // -----------------------------------------------------------------------
    // Output: select A-block based on step_m. Sparse data is stored compactly,
    // then expanded into FEDP_K row stride with the unavailable tail lanes zero.
    // -----------------------------------------------------------------------

    // The stripe holds A_M_BLOCKS M blocks; a lane's word of block m is at a
    // fixed index, so the read is an A_M_BLOCKS-way select on step_m (a step
    // past the stripe reads zero).
    localparam A_M_BLOCKS    = (A_STRIPE_WORDS + BLOCK_WORDS_PADDED - 1) / BLOCK_WORDS_PADDED;
    localparam A_M_BLOCKS_SP = (A_STRIPE_WORDS + BLOCK_WORDS_PADDED_SP - 1) / BLOCK_WORDS_PADDED_SP;
    logic [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] rs1_mux;
    always_comb begin
        rs1_mux = '0;
        for (int lane = 0; lane < TCU_WG_A_DATA_SIZE; ++lane) begin
            if (req_is_sparse) begin
                automatic int row = lane / int'(TCU_WG_FEDP_K);
                automatic int k   = lane % int'(TCU_WG_FEDP_K);
                if (row < int'(TCU_TC_M) && k < int'(TCU_TC_K)) begin
                    for (int m = 0; m < A_M_BLOCKS_SP; ++m) begin
                        automatic int src = m * int'(BLOCK_WORDS_PADDED_SP) + row * int'(TCU_TC_K) + k;
                        if (src < int'(A_STRIPE_WORDS) && int'(req_step_m) == m)
                            rs1_mux[lane] = `VX_CFG_XLEN'(storage_rdata[src]);
                    end
                end
            end else if (lane < int'(A_BLOCK_WORDS)) begin
                for (int m = 0; m < A_M_BLOCKS; ++m) begin
                    automatic int src = m * int'(BLOCK_WORDS_PADDED) + lane;
                    if (src < int'(A_STRIPE_WORDS) && int'(req_step_m) == m)
                        rs1_mux[lane] = `VX_CFG_XLEN'(storage_rdata[src]);
                end
            end
        end
    end
    assign abuf_rs1_data = rs1_mux;

    // -----------------------------------------------------------------------
    // Performance counters
    // -----------------------------------------------------------------------

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] stall_ctr_r;
    reg [PERF_CTR_BITS-1:0] reads_ctr_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            stall_ctr_r <= '0;
            reads_ctr_r <= '0;
        end else begin
            if (req_valid && !abuf_ready)
                stall_ctr_r <= stall_ctr_r + PERF_CTR_BITS'(1);
            if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready)
                reads_ctr_r <= reads_ctr_r + PERF_CTR_BITS'(1);
        end
    end
    assign abuf_stalls = stall_ctr_r;
    assign lmem_reads  = reads_ctr_r;
`endif

    // -----------------------------------------------------------------------
    // Debug trace
    // -----------------------------------------------------------------------

`ifdef DBG_TRACE_TCU
    always @(posedge clk) begin
        if (!reset) begin
            if (alloc_en)
                `TRACE(3, ("%t: %s abuf: alloc desc_a=0x%0h step_k=%0d base=0x%0h\n",
                    $time, INSTANCE_ID, req_desc_a, req_step_k, stripe_base))
            if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready)
                `TRACE(3, ("%t: %s abuf: rd_req addr=0x%0h req_ctr=%0d\n",
                    $time, INSTANCE_ID, tcu_lmem_if.req_data.addr, req_ctr_r))
            if (tcu_lmem_if.rsp_valid)
                `TRACE(3, ("%t: %s abuf: rd_rsp rsp_ctr=%0d\n",
                    $time, INSTANCE_ID, rsp_ctr_r))
            if (last_rsp)
                `TRACE(3, ("%t: %s abuf: stripe READY\n", $time, INSTANCE_ID))
        end
    end
`endif

`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    // Only the 128-byte swizzle of a dense row-major operand is implemented.
    `RUNTIME_ASSERT (~(req_valid && req_a_is_smem && is_first_compute_uop
                     && (req_desc_a[TCU_SMEM_DESC_SWZ_LSB +: 2] != 2'd0)
                     && (~desc_a_swz || (desc_a_ldm_words == '0) || req_is_sparse)),
        ("%t: *** %s: a swizzled A operand must be dense row-major in the 128-byte mode", $time, INSTANCE_ID))
`endif

    // A block-major A operand must start an LMEM bank row: the fetch drops the
    // offset inside the row.
    `RUNTIME_ASSERT (~(req_valid && req_a_is_smem && is_first_compute_uop && (desc_a_ldm_words == '0)
                     && (req_desc_a[BANK_ROW_WORDS_LOG2+1:0] != '0)),
        ("%t: *** %s: block-major A base 0x%0h is not bank-row aligned", $time, INSTANCE_ID,
         req_desc_a[TCU_SMEM_DESC_OFF_BITS-1:0]))

endmodule

`endif // VX_CFG_TCU_WGMMA_ENABLE
