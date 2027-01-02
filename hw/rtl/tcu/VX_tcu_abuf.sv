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
// Swizzled row-major (descriptor bit TCU_SMEM_DESC_SWZ_BIT): one read
// gathers SWZ_COLS consecutive rows, each bank at its own bank-row (see
// VX_tcu_swizzle for the layout and what it asks of the operand).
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
    input  wire [TCU_TBUF_N_W-1:0]  req_step_n,
    input  wire [3:0]               req_step_k,
    input  wire [`VX_CFG_XLEN-1:0]  req_desc_a,
    input  wire                     req_a_is_smem,
    input  wire                     req_is_sparse_in,
    input  wire [UUID_WIDTH-1:0]    req_uuid,

`ifdef VX_CFG_TCU_UMMA_ENABLE
    // One TMEM read of a tensor op's A: K words [a_fill_idx * TC_N, +TC_N) of
    // every M row of the block.
    input  wire                     a_fill_valid,
    input  wire [3:0]               a_fill_idx,
    input  wire [TCU_WG_TILE_M-1:0][TCU_TC_N-1:0][31:0] a_fill_data,
`endif

    // LMEM bank-parallel read port
    VX_mem_bus_if.master            tcu_lmem_if,

    // Outputs
    output wire                     abuf_ready,
    output wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] abuf_rs1_data
);
    `UNUSED_SPARAM (INSTANCE_ID)

    // A full-K sparse tensor-op step's compressed A has the dense shape (fedpK words).
    wire req_is_sparse = req_is_sparse_in && (TCU_WG_SP_FULLK == 0);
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
`ifdef VX_CFG_TCU_UMMA_ENABLE
    `STATIC_ASSERT (BLOCK_WORDS_PADDED == A_BLOCK_WORDS, ("A from TMEM assumes unpadded A blocks"))
`endif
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
    localparam LDM_W              = 32 - TCU_SMEM_DESC_OFF_BITS;
    localparam SWZ_COLS           = TCU_SWZ_COLS;
    localparam SWZ_READS          = (A_TOTAL_ROWS + SWZ_COLS - 1) / SWZ_COLS;

    // Row-major rows one bank-row read serves: one, or with
    // VX_CFG_TCU_UMMA_A_BANKROW every remaining row that lies in that bank row.
`ifdef VX_CFG_TCU_UMMA_ENABLE
    localparam bit A_MERGE        = (`VX_CFG_TCU_UMMA_A_BANKROW != 0);
`else
    localparam bit A_MERGE        = 1'b0;
`endif
    localparam MRG_ROWS_ROW       = BANK_ROW_WORDS / TCU_TC_K;
    localparam MRG_ROWS_MAX       = (MRG_ROWS_ROW < A_TOTAL_ROWS) ? MRG_ROWS_ROW : A_TOTAL_ROWS;
    localparam MRG_ROWS           = A_MERGE ? MRG_ROWS_MAX : 1;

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
`ifdef VX_CFG_TCU_UMMA_ENABLE
    // Tensor ops take row-major A only.
    wire slot_rm = 1'b1;
    `UNUSED_VAR (slot_row_major_r)
`else
    wire slot_rm = slot_row_major_r;
`endif
    logic [LDM_W-1:0]           slot_ldm_words_r;
    logic [BANK_ROW_WORDS_LOG2-1:0] slot_desc_a_inrow_r;
    logic                       slot_is_sparse_r;
    // the slot holds a swizzled operand (a constant where nothing is permuted)
    logic                       slot_swizzled;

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
    wire stripe_resident = slot_valid_r
                        && (slot_step_k_r == req_step_k_trunc)
                        && (!is_first_compute_uop || refetched_for_first_compute_r);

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
    wire [LDM_W-1:0] desc_a_ldm_words = req_desc_a[31:TCU_SMEM_DESC_OFF_BITS];
    // The base's 32-bit-word offset inside its bank row; the row-major row
    // offsets start from it, as SimX reads A from the exact base.
    wire [BANK_ROW_WORDS_LOG2-1:0] desc_a_inrow = BANK_ROW_WORDS_LOG2'(req_desc_a[TCU_SMEM_DESC_OFF_BITS-1:0] >> 2);
    wire desc_a_swizzled = (SWZ_COLS > 1) && req_desc_a[TCU_SMEM_DESC_SWZ_BIT];
    if (`VX_CFG_XLEN > 32) begin : g_desc_a_upper_unused
        `UNUSED_VAR (req_desc_a[`VX_CFG_XLEN-1:32])
    end

    localparam STRIPE_STRIDE_BANK_ROWS = A_STRIPE_LMEM_ROWS;

    // Compute uops use the setup-latched descriptor. Without this,
    // k-stripe-transition refills mid-WGMMA would compute the wrong fetch_base.
    wire [BANK_ADDR_WIDTH-1:0]  effective_desc_a_row_base =
        is_first_compute_uop ? desc_a_row_base : slot_desc_a_row_base_r;
`ifdef VX_CFG_TCU_UMMA_ENABLE
    wire                        effective_row_major = 1'b1;
`else
    wire [LDM_W-1:0]            effective_ldm_words =
        is_first_compute_uop ? desc_a_ldm_words : slot_ldm_words_r;
    wire                        effective_row_major = (effective_ldm_words != '0);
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
    //   row-major:   A_TOTAL_ROWS per-row reads (one per logical row), or
    //                SWZ_READS gathers of a swizzled operand
    wire [FETCH_CTR_W-1:0] target_fetches = slot_rm
        ? (slot_swizzled ? FETCH_CTR_W'(SWZ_READS) : FETCH_CTR_W'(A_TOTAL_ROWS))
        : (slot_is_sparse_r ? FETCH_CTR_W'(A_STRIPE_LMEM_ROWS_SP)
                            : FETCH_CTR_W'(A_STRIPE_LMEM_ROWS));

    wire all_requested = (req_ctr_r >= target_fetches);
    wire can_issue     = in_fetch && !all_requested
                      && (!req_inflight_r || tcu_lmem_if.rsp_valid);
    // Rows the request being issued and the response being received carry.
    wire [FETCH_CTR_W-1:0] req_rows, rsp_rows;
    wire last_rsp      = in_fetch && tcu_lmem_if.rsp_valid
                      && (A_MERGE ? (rsp_ctr_r + rsp_rows >= target_fetches)
                                  : (rsp_ctr_r == target_fetches - FETCH_CTR_W'(1)));

    // Per-row 32-bit-word offset (relative to fetch_base_r * BANK_ROW_WORDS).
    // Width = LDM (row stride) + counter + a bit for step_k*TC_K headroom.
    // The offset is linear in the fetch counter and the first issue is at
    // least one cycle after alloc: the step_k product is registered at alloc
    // and each request/response accumulates the row stride, keeping the
    // multiplier off the LMEM request-address and response-lane paths.
    localparam ROW_OFF_W = LDM_W + FETCH_CTR_W + 4;
    wire [3:0] row_k_words_alloc = req_is_sparse ? 4'(TCU_TC_K) : 4'(TCU_WG_FEDP_K);

    wire [ROW_OFF_W-1:0] row_word_off_init =
        ROW_OFF_W'(req_step_k_trunc) * ROW_OFF_W'(row_k_words_alloc)
      + ROW_OFF_W'(effective_inrow);

    logic [ROW_OFF_W-1:0] row_word_off_req_r;
    logic [ROW_OFF_W-1:0] row_word_off_rsp_r;

    wire [BANK_ADDR_WIDTH-1:0] row_lmem_addr =
        fetch_base_r + BANK_ADDR_WIDTH'(row_word_off_req_r >> BANK_ROW_WORDS_LOG2);

    // A gather moves the row pointers by SWZ_COLS rows.
    wire [ROW_OFF_W-1:0] row_word_off_step = slot_swizzled
        ? (ROW_OFF_W'(slot_ldm_words_r) * ROW_OFF_W'(SWZ_COLS))
        : ROW_OFF_W'(slot_ldm_words_r);

    // Row j past the next one to request (to receive) is at the offset plus j
    // row strides, and is served by the same read while it stays in the bank
    // row: the rows of a read are a run.
    wire [MRG_ROWS:0][ROW_OFF_W-1:0] mrg_req_off, mrg_rsp_off;
    logic [MRG_ROWS-1:0] mrg_req_in, mrg_rsp_in;
    for (genvar j = 0; j <= MRG_ROWS; ++j) begin : g_mrg_off
        assign mrg_req_off[j] = row_word_off_req_r + ROW_OFF_W'(j) * row_word_off_step;
        assign mrg_rsp_off[j] = row_word_off_rsp_r + ROW_OFF_W'(j) * row_word_off_step;
    end
    always_comb begin
        automatic logic req_run = 1'b1;
        automatic logic rsp_run = 1'b1;
        for (int j = 0; j < MRG_ROWS; ++j) begin
            if (j != 0) begin
                req_run = req_run && slot_rm
                       && (32'(req_ctr_r) + j < 32'(target_fetches))
                       && ((mrg_req_off[j] >> BANK_ROW_WORDS_LOG2) == (mrg_req_off[0] >> BANK_ROW_WORDS_LOG2));
                rsp_run = rsp_run && slot_rm
                       && (32'(rsp_ctr_r) + j < 32'(target_fetches))
                       && ((mrg_rsp_off[j] >> BANK_ROW_WORDS_LOG2) == (mrg_rsp_off[0] >> BANK_ROW_WORDS_LOG2));
            end
            mrg_req_in[j] = req_run;
            mrg_rsp_in[j] = rsp_run;
        end
    end
    assign req_rows = A_MERGE ? FETCH_CTR_W'($countones(mrg_req_in)) : FETCH_CTR_W'(1);
    assign rsp_rows = A_MERGE ? FETCH_CTR_W'($countones(mrg_rsp_in)) : FETCH_CTR_W'(1);

    // LMEM master driver
    assign tcu_lmem_if.req_valid       = can_issue;
    assign tcu_lmem_if.req_data.rw     = 1'b0;
    assign tcu_lmem_if.req_data.addr   = slot_rm
        ? row_lmem_addr
        : (fetch_base_r + BANK_ADDR_WIDTH'(req_ctr_r));
    assign tcu_lmem_if.req_data.byteen = '0;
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

                // Latch descriptor fields on the first compute uop.
                if (req_valid && is_first_compute_uop) begin
                    slot_desc_a_row_base_r <= desc_a_row_base;
                    slot_ldm_words_r       <= desc_a_ldm_words;
                    slot_desc_a_inrow_r    <= desc_a_inrow;
                    slot_row_major_r       <= (desc_a_ldm_words != '0);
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
                            // Row-major base is the A_warp start bank-row (no
                            // step_k offset; per-row arithmetic derives the
                            // exact LMEM addr). Block-major base is the stripe
                            // origin (step_k already factored in).
                            fetch_base_r     <= effective_row_major
                                ? effective_desc_a_row_base
                                : stripe_base;
                            req_ctr_r        <= '0;
                            rsp_ctr_r        <= '0;
                            row_word_off_req_r <= row_word_off_init;
                            row_word_off_rsp_r <= row_word_off_init;
                            req_inflight_r   <= 1'b0;
                        end
                    end
                    S_FETCH: begin
                        if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready) begin
                            req_ctr_r <= req_ctr_r + req_rows;
                            row_word_off_req_r <= A_MERGE ? mrg_req_off[req_rows]
                                 : row_word_off_req_r + row_word_off_step;
                        end
                        if (last_rsp) begin
                            fsm_state_r     <= S_IDLE;
                            slot_fetching_r <= 1'b0;
                            slot_valid_r    <= 1'b1;
                            req_inflight_r  <= 1'b0;
                        end else if (tcu_lmem_if.rsp_valid) begin
                            rsp_ctr_r <= rsp_ctr_r + rsp_rows;
                            row_word_off_rsp_r <= A_MERGE ? mrg_rsp_off[rsp_rows]
                                 : row_word_off_rsp_r + row_word_off_step;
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

    // Row-major per-response decoding: the rows being written are rsp_ctr_r
    // + j, and row j's source words start at lane = its word offset &
    // (BANK_ROW_WORDS-1) within the LMEM response (registered accumulator, see
    // above).
    wire [MRG_ROWS-1:0][BANK_ROW_WORDS_LOG2:0] row_lane_rsp;
    // Source word k of row j. A lane past the response is never written, so
    // its index may wrap.
    wire [MRG_ROWS-1:0][TCU_WG_FEDP_K-1:0][31:0] row_src_words;
    for (genvar j = 0; j < MRG_ROWS; ++j) begin : g_row_lane
        assign row_lane_rsp[j] = (BANK_ROW_WORDS_LOG2+1)'(
            mrg_rsp_off[j] & ROW_OFF_W'(BANK_ROW_WORDS - 1));
        for (genvar k = 0; k < TCU_WG_FEDP_K; ++k) begin : g_row_src
            wire [`UP(BANK_ROW_WORDS_LOG2)-1:0] src_idx = `UP(BANK_ROW_WORDS_LOG2)'(row_lane_rsp[j])
                                                        + `UP(BANK_ROW_WORDS_LOG2)'(k);
            assign row_src_words[j][k] = rsp_words[src_idx];
        end
    end

    // Row i of a gathered group, unswizzled.
    wire [SWZ_COLS-1:0][TCU_WG_FEDP_K-1:0][31:0] swz_src_words;
    if (SWZ_COLS > 1) begin : g_swizzle
        localparam SWZ_COLS_W  = $clog2(SWZ_COLS);
        localparam SLICE_W     = BANK_ROW_WORDS_LOG2 - SWZ_COLS_W; // log2 of a slice's words
        localparam SWZ_STRIDE_W = SWZ_COLS_W + 1;
        wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] swz_bank_row;
        wire [SWZ_COLS-1:0][SWZ_COLS_W-1:0] swz_row_col;
        reg  [SWZ_COLS-1:0][SWZ_COLS_W-1:0] swz_row_col_r;

        // fetch_base_r + SWZ_COLS, so the gather's next bank-row group comes
        // from an adder beside row_lmem_addr's rather than after it
        reg [BANK_ADDR_WIDTH-1:0] fetch_base_next_r;
        always_ff @(posedge clk) begin
            if (!req_setup && (fsm_state_r == S_IDLE) && alloc_en) begin
                fetch_base_next_r <= effective_desc_a_row_base + BANK_ADDR_WIDTH'(SWZ_COLS);
            end
        end
        wire [BANK_ADDR_WIDTH-1:0] row_lmem_addr_next =
            fetch_base_next_r + BANK_ADDR_WIDTH'(row_word_off_req_r >> BANK_ROW_WORDS_LOG2);

        VX_tcu_swizzle #(
            .NUM_BANKS       (NUM_BANKS),
            .BANK_ADDR_WIDTH (BANK_ADDR_WIDTH),
            .NUM_COLS        (SWZ_COLS)
        ) swizzle (
            .first_row      (row_lmem_addr),
            .first_row_next (row_lmem_addr_next),
            .first_col      (row_word_off_req_r[SLICE_W +: SWZ_COLS_W]),
            .stride         (slot_ldm_words_r[SLICE_W +: SWZ_STRIDE_W]),
            .bank_row       (swz_bank_row),
            .row_col        (swz_row_col)
        );

        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_bank_row
            assign tcu_lmem_if.req_data.data[i * `VX_CFG_XLEN +: `VX_CFG_XLEN] = `VX_CFG_XLEN'(
                slot_swizzled ? swz_bank_row[i] : tcu_lmem_if.req_data.addr);
        end

        // One read is outstanding: its columns hold until the next one may
        // issue, which is its response's cycle at the earliest. Loaded while a
        // request waits, so the enable does not see the port's grant.
        always_ff @(posedge clk) begin
            if (can_issue) begin
                swz_row_col_r <= swz_row_col;
            end
        end

        wire [SWZ_COLS-1:0][TCU_WG_FEDP_K-1:0][31:0] rsp_slices = rsp_words;
        for (genvar i = 0; i < SWZ_COLS; ++i) begin : g_rows
            assign swz_src_words[i] = rsp_slices[swz_row_col_r[i]];
        end

        `RUNTIME_ASSERT (~(req_valid && req_a_is_smem && is_first_compute_uop && desc_a_swizzled)
                       || (~req_is_sparse_in && tcu_swizzle_legal(req_desc_a[31:0])),
            ("%t: *** %s: A descriptor 0x%0h cannot be swizzled", $time, INSTANCE_ID, req_desc_a[31:0]))
        always_ff @(posedge clk) begin
            if (reset) begin
                slot_swizzled <= 1'b0;
            end else if (req_valid && is_first_compute_uop && !req_setup) begin
                slot_swizzled <= desc_a_swizzled;
            end
        end
    end else begin : g_no_swizzle
        assign slot_swizzled = 1'b0;
        `UNUSED_VAR (desc_a_swizzled)
        assign swz_src_words = '0;
        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_bank_row
            assign tcu_lmem_if.req_data.data[i * `VX_CFG_XLEN +: `VX_CFG_XLEN] =
                `VX_CFG_TCU_SWIZZLE_ENABLED ? `VX_CFG_XLEN'(tcu_lmem_if.req_data.addr) : '0;
        end
    end

    // Stripe word w has one source per mode: response word w % BANK_ROW_WORDS
    // (block-major) or row word w % k_words (row-major). The write data is
    // therefore fixed wiring, and only the enables decode rsp_ctr_r. Row-major
    // rows land in the M blocks' padded places the output select reads; a
    // word past a block's rows is padding, never written.
    for (genvar w = 0; w < A_STRIPE_WORDS; ++w) begin : g_storage_wr
        localparam DN_I   = w % BLOCK_WORDS_PADDED;
        localparam DN_ROW = (w / BLOCK_WORDS_PADDED) * TCU_TC_M + DN_I / TCU_WG_FEDP_K;
        localparam DN_K   = DN_I % TCU_WG_FEDP_K;
        localparam DN_PAD = (DN_I >= A_BLOCK_WORDS);
        localparam SP_I   = w % BLOCK_WORDS_PADDED_SP;
        localparam SP_ROW = (w / BLOCK_WORDS_PADDED_SP) * TCU_TC_M + SP_I / TCU_TC_K;
        localparam SP_K   = SP_I % TCU_TC_K;
        localparam SP_PAD = (SP_I >= A_BLOCK_WORDS_SP);
        localparam BM_ROW = w / BANK_ROW_WORDS;
        localparam BM_B   = w % BANK_ROW_WORDS;

        // Row j of the response is this word's row: one j at most.
        logic dn_wren, sp_wren;
        logic [31:0] dn_wdata, sp_wdata;
        always_comb begin
            dn_wren  = 1'b0;
            sp_wren  = 1'b0;
            dn_wdata = row_src_words[0][DN_K];
            sp_wdata = row_src_words[0][SP_K];
            for (int j = 0; j < MRG_ROWS; ++j) begin
                if (!DN_PAD && mrg_rsp_in[j] && (int'(rsp_ctr_r) + j == DN_ROW)) begin
                    dn_wren  = (int'(row_lane_rsp[j]) + DN_K < BANK_ROW_WORDS);
                    dn_wdata = row_src_words[j][DN_K];
                end
                if (!SP_PAD && mrg_rsp_in[j] && (int'(rsp_ctr_r) + j == SP_ROW)) begin
                    sp_wren  = (int'(row_lane_rsp[j]) + SP_K < BANK_ROW_WORDS);
                    sp_wdata = row_src_words[j][SP_K];
                end
            end
        end
        wire bm_wren = (int'(rsp_ctr_r) == BM_ROW);
        wire sz_wren = !DN_PAD && (int'(rsp_ctr_r) == DN_ROW / SWZ_COLS);

        wire fetch_wren = storage_write
                              && (slot_swizzled ? sz_wren
                                : slot_rm ? (slot_is_sparse_r ? sp_wren : dn_wren)
                                                   : bm_wren);
        wire [31:0] fetch_wdata = slot_swizzled ? swz_src_words[DN_ROW % SWZ_COLS][DN_K]
            : slot_rm
            ? (slot_is_sparse_r ? sp_wdata : dn_wdata)
            : rsp_words[BM_B];
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        // A from TMEM: word (row, k) comes from read k / TC_N, word k % TC_N
        // of the row, with fixed wiring.
        wire        fill_wren  = (int'(a_fill_idx) == DN_K / TCU_TC_N);
        wire [31:0] fill_wdata = a_fill_data[DN_ROW][DN_K % TCU_TC_N];
        assign storage_wren[w]  = a_fill_valid ? fill_wren : fetch_wren;
        assign storage_wdata[w] = a_fill_valid ? fill_wdata : fetch_wdata;
    `else
        assign storage_wren[w]  = fetch_wren;
        assign storage_wdata[w] = fetch_wdata;
    `endif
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
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        .write (storage_write || a_fill_valid),
    `else
        .write (storage_write),
    `endif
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
    // A warp's dense WGMMA at XLEN 64 packs its two m-steps in one uop;
    // a tensor job's steps (UMMA) stay one M block each.
`ifdef TCU_WARP_WGMMA_ENABLE
    localparam A_PACKED = MTX_PACKED;
    `STATIC_ASSERT (!A_PACKED || (TCU_WG_M_STEPS == 2 && A_M_BLOCKS >= 2), ("a packed WGMMA pairs two M blocks"))
`else
    localparam A_PACKED = 0;
`endif
    `UNUSED_VAR (req_step_m)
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
                // a packed WGMMA uop takes both M blocks, block m in word m of
                // each lane: the tensor core's pass m reads it
                automatic logic [`VX_CFG_XLEN/32-1:0][31:0] pk = '0;
                for (int m = 0; m < A_M_BLOCKS; ++m) begin
                    automatic int src = m * int'(BLOCK_WORDS_PADDED) + lane;
                    if (A_PACKED) begin
                        if (src < int'(A_STRIPE_WORDS) && m < `VX_CFG_XLEN/32)
                            pk[m] = storage_rdata[src];
                    end else if (src < int'(A_STRIPE_WORDS) && int'(req_step_m) == m) begin
                        rs1_mux[lane] = `VX_CFG_XLEN'(storage_rdata[src]);
                    end
                end
                if (A_PACKED) begin
                    rs1_mux[lane] = pk;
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

    `RUNTIME_ASSERT (~(req_valid && req_a_is_smem && req_desc_a[TCU_SMEM_DESC_SWZ_BIT]) || `VX_CFG_TCU_SWIZZLE_ENABLED,
        ("%t: *** %s: swizzled A descriptor 0x%0h without the swizzle extension", $time, INSTANCE_ID, req_desc_a[31:0]))

    // A block-major A operand must start an LMEM bank row: the fetch drops the
    // offset inside the row.
    `RUNTIME_ASSERT (~(req_valid && req_a_is_smem && is_first_compute_uop && (desc_a_ldm_words == '0)
                     && (req_desc_a[BANK_ROW_WORDS_LOG2+1:0] != '0)),
        ("%t: *** %s: block-major A base 0x%0h is not bank-row aligned", $time, INSTANCE_ID,
         req_desc_a[TCU_SMEM_DESC_OFF_BITS-1:0]))

endmodule

`endif // VX_CFG_TCU_WGMMA_ENABLE
