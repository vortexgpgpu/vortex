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
// TB-shared B buffer (block-major SMEM, 1 bank-row storage).
//
// Single instance per core (in VX_tcu_shared). Holds the bank-row of B that contains
// the current (step_k, step_n) block. All Q tcu_cores read from the
// same buffer (structural fan-out, not arbitrated).
//
// A B row is one tcu block (TCU_BLOCK_CAP 32-bit words): it holds
// B_SUB_BLOCKS = TCU_BLOCK_CAP / (FEDP_K * TC_N) consecutive (k,n) blocks, and
// an LMEM bank-row (NUM_BANKS x XLEN bits) carries ROW_RATIO B rows side by side.
// Refill key = {desc_b, b_row_index} where
//   b_row_index = (step_k * N_STEPS + step_n) >> LG_B_SUB_BLOCKS.
//
// The bus to tcu_core carries the whole B row; tcu_core's b_off
// (= step_n & (B_SUB_BLOCKS-1) << LG_B_BS) selects within.
//
// Block-major within-block layout:
//   B_smem[(k*N_STEPS+n) * BLOCK_WORDS + j*(TC_K*i_ratio) + k_in_elem]
// Each 32-bit word packs i_ratio K-elements at one (j, k_word) cell.
// This matches tcu_core's `b_col[k] = rs2_data[b_off + j*TC_K + k]` indexing,
// so bbuf is word pass-through (no format-aware extraction needed here).
//

module VX_tcu_bbuf import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID     = "",
    parameter         NUM_BANKS       = 4,
    parameter         BANK_ADDR_WIDTH = 12,
    // the K-major row key's LMEM word-address bits (slot_km_key); 0: no key
    parameter         KM_KEY_OFF_W    = 0
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] bbuf_stalls,
    output wire [PERF_CTR_BITS-1:0] bbuf_cache_hits,
    output wire [PERF_CTR_BITS-1:0] lmem_reads,
`endif

    // TB-level uop observation (req_valid is already gated to WGMMA at wrapper)
    input  wire                     req_valid,
    input  wire                     req_setup,
    input  wire                     req_is_first_uop,
    input  wire                     req_is_last_uop,
    input  wire [TCU_TBUF_PF_W-1:0] req_pf_n,
    input  wire                     req_is_sparse,
    input  wire [3:0]               req_step_m,
    input  wire [3:0]               req_step_k,
    input  wire [TCU_TBUF_N_W-1:0]  req_step_n,
    input  wire [1:0]               req_cd_nregs,
    input  wire [NCTA_WIDTH-1:0]    req_cta_id,
    input  wire [`VX_CFG_XLEN-1:0]  req_desc_b,
    input  wire [UUID_WIDTH-1:0]    req_uuid,
    // the request's descriptor matches the resident K-major row's key
    input  wire                     req_desc_match,
    output wire [KM_KEY_OFF_W+31-TCU_SMEM_DESC_OFF_BITS:0] slot_km_key,

    // LMEM bank-parallel read port
    VX_mem_bus_if.master            tcu_lmem_if,

    // Outputs (broadcast to all Q tcu_cores)
    output wire                     bbuf_ready,
    output wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] bbuf_rs2_data
);
    `UNUSED_SPARAM (INSTANCE_ID)

    // -----------------------------------------------------------------------
    // Constants
    // -----------------------------------------------------------------------

    localparam BANK_SEL_BITS      = $clog2(NUM_BANKS);
    localparam WORD_SIZE_LOG2     = $clog2(`VX_CFG_XLEN / 8);
    localparam B_BLOCK_WORDS      = TCU_WG_FEDP_K * TCU_TC_N;
    localparam B_BLOCK_WORDS_SP   = TCU_TC_K * TCU_TC_N;
    // K-major sparse: the two storage slots split at a K-word group boundary,
    // which a full-K sparse tensor-op step moves to fedpK words (= B_BLOCK_WORDS_SP
    // otherwise).
    localparam B_KMAJ_SPLIT_SP    = TCU_WG_SP_K_WORDS * TCU_TC_N;
    localparam B_BUF_WORDS        = TCU_BLOCK_CAP;         // storage per slot (= 1 B row)
    localparam LG_B_SUB_BLOCKS    = $clog2(TCU_WG_B_SUB_BLOCKS);
    localparam XLEN_RATIO         = `VX_CFG_XLEN / 32;
    // B rows side by side in one physical LMEM bank-row.
    localparam ROW_RATIO          = (NUM_BANKS * XLEN_RATIO) / B_BUF_WORDS;
    localparam LG_ROW_RATIO       = (ROW_RATIO > 1) ? $clog2(ROW_RATIO) : 0;

    localparam LOGICAL_ROWS_PER_BLK = TCU_WG_B_BLOCK_SIZE_SP / B_BUF_WORDS;
    `STATIC_ASSERT (LOGICAL_ROWS_PER_BLK == 1 || LOGICAL_ROWS_PER_BLK == 2,
                    ("flat sparse-B supports 1 or 2 B rows per block"))
    localparam bit SPARSE_TWO_SLOT = (LOGICAL_ROWS_PER_BLK == 2);
    localparam bit SPARSE_TWO_FETCH = SPARSE_TWO_SLOT && (ROW_RATIO == 1);

    // A B row holds whole blocks, and a bank-row whole B rows (the smem
    // layout is independent of XLEN and of the LMEM bank count).
    `STATIC_ASSERT (B_BLOCK_WORDS * TCU_WG_B_SUB_BLOCKS == B_BUF_WORDS,
                    ("VX_tcu_bbuf: a B row of TCU_BLOCK_CAP words must hold B_SUB_BLOCKS whole blocks"))
    `STATIC_ASSERT (ROW_RATIO >= 1 && ROW_RATIO * B_BUF_WORDS == NUM_BANKS * XLEN_RATIO,
                    ("VX_tcu_bbuf: an LMEM bank-row (NUM_BANKS x XLEN bits) must hold whole B rows of TCU_BLOCK_CAP words"))

    // K-major (= row-major SMEM where K runs along contiguous bytes; the
    // WGMMA SS-descriptor's canonical layout) fetch path. Engaged
    // when desc_b's stride field (bits [31:18]) is non-zero. Performs
    // TCU_TC_N per-N-row LMEM reads per (step_k, step_n) WGMMA uop, writing
    // TCU_WG_FEDP_K 32-bit words per row into storage at the b_off offset
    // tcu_core's `b_off + j*tcK + k` indexing will read. Mirrors
    // VX_tcu_abuf.sv's row-major fetch for A.
    localparam LDM_W              = 32 - TCU_SMEM_DESC_OFF_BITS;
    localparam BANK_ROW_WORDS     = NUM_BANKS * XLEN_RATIO;
    localparam BANK_ROW_WORDS_LOG2= $clog2(BANK_ROW_WORDS);
    localparam LG_B_BLOCK_WORDS   = $clog2(B_BLOCK_WORDS);
    localparam KM_CTR_W           = $clog2(TCU_TC_N + 1);
    // 32-bit-word offset width for K-major address arithmetic.
    //   step_n × TCU_TC_N + j has ≤ 4+4 bits; × ldm_words adds LDM_W.
    localparam KM_OFF_W           = LDM_W + TCU_TBUF_N_W + 4;
    // Tensor ops (UMMA builds): K-major B only, one K step per request,
    // rows sharing a bank row merged into one read, row reads pipelined.
    localparam bit UMMA_EN        = (`VX_CFG_TCU_UMMA_ENABLED != 0);
    // A gather of a swizzled operand takes SWZ_COLS rows: SWZ_ROWS of each
    // block, and every block of the B row when they all fit in it.
    localparam SWZ_COLS           = TCU_SWZ_COLS;
    localparam SWZ_COLS_W         = $clog2(SWZ_COLS);
    localparam SWZ_ROWS           = (SWZ_COLS < TCU_TC_N) ? SWZ_COLS : TCU_TC_N;
    localparam SWZ_BLOCKS         = (SWZ_COLS >= TCU_WG_B_SUB_BLOCKS * TCU_TC_N) ? TCU_WG_B_SUB_BLOCKS : 1;
    localparam LG_SWZ_BLOCKS      = $clog2(SWZ_BLOCKS);
    // With an ahead fetcher, which takes every dense K-major operand, the
    // resident slot never holds a swizzled one.
    localparam bit SLOT_SWZ       = (SWZ_COLS > 1) && (TCU_UMMA_B_AHEAD == 0);

    // -----------------------------------------------------------------------
    // Block-index compute (variable N_STEPS via cd_nregs).
    // K_STEPS=2 always; N_STEPS=4/8/16 for cd_nregs=0/1/2 (NRC=8/16/32).
    // -----------------------------------------------------------------------

    // A tensor op is one K step (step_k = 0) over up to 2^N_W N blocks, so
    // its block index is step_n itself.
    localparam BI_W = 1 + TCU_TBUF_N_W;
    logic [BI_W-1:0] block_index;
    if (UMMA_EN) begin : g_bi_umma
        assign block_index = BI_W'(req_step_n);
        `UNUSED_VAR (req_cd_nregs)
    end else begin : g_bi
        always_comb begin
            case (req_cd_nregs)
                2'd0:    block_index = {2'b0, req_step_k[0], req_step_n[1:0]};   // N_STEPS=4
                2'd1:    block_index = {1'b0, req_step_k[0], req_step_n[2:0]};   // N_STEPS=8
                default: block_index = {req_step_k[0], req_step_n[3:0]};         // N_STEPS=16
            endcase
        end
    end
    `RUNTIME_ASSERT (~(UMMA_EN && req_valid && (req_step_k != 4'd0)),
        ("%s tensor-op tile-buffer request with step_k %0d", INSTANCE_ID, req_step_k))
    if (4 > 1) begin : g_step_k_upper_unused
        `UNUSED_VAR (req_step_k[3:1])
    end

    // LMEM bank-row offset.
    //
    //   Dense:  one B row holds B_SUB_BLOCKS dense blocks; ROW_RATIO of
    //           them fit in one physical bank-row. So advance the LMEM addr
    //           every (B_SUB_BLOCKS * ROW_RATIO) blocks.
    // Sparse blocks use the flat producer layout and can span one or two
    // B rows.
    localparam TOTAL_SHIFT = LG_B_SUB_BLOCKS + LG_ROW_RATIO;
    wire [BI_W-1:0] dense_offset = (TOTAL_SHIFT == 0)
                            ? block_index
                            : BI_W'(block_index >> TOTAL_SHIFT);
    // Tensor ops fetch K-major B only: the block-major offset is unused.
    if (UMMA_EN) begin : g_dense_offset_unused
        `UNUSED_VAR (dense_offset)
    end

    // Dense within-physical-bank-row selector (ROW_RATIO > 1 only). Picks
    // which of the ROW_RATIO B rows to copy into slot A.
    localparam SUB_HALF_W = (LG_ROW_RATIO == 0) ? 1 : LG_ROW_RATIO;
    wire [SUB_HALF_W-1:0] dense_sub_half =
        (LG_ROW_RATIO == 0)
        ? '0
        : SUB_HALF_W'((32'(block_index) >> LG_B_SUB_BLOCKS) & ((1 << LG_ROW_RATIO) - 1));

    localparam SP_LOGROW_W = BI_W + 1;
    wire [SP_LOGROW_W-1:0] sp_logrow_a =
        SP_LOGROW_W'(block_index) * SP_LOGROW_W'(LOGICAL_ROWS_PER_BLK);
    wire [SP_LOGROW_W-1:0] sp_logrow_b = sp_logrow_a + SP_LOGROW_W'(1);
    wire [SUB_HALF_W-1:0] sp_sub_a = (LG_ROW_RATIO == 0) ? '0
                                   : SUB_HALF_W'(sp_logrow_a & SP_LOGROW_W'((1 << LG_ROW_RATIO) - 1));
    wire [SUB_HALF_W-1:0] sp_sub_b = (LG_ROW_RATIO == 0) ? '0
                                   : SUB_HALF_W'(sp_logrow_b & SP_LOGROW_W'((1 << LG_ROW_RATIO) - 1));

    // -----------------------------------------------------------------------
    // Address compute (block-major)
    // -----------------------------------------------------------------------

    localparam DESC_ADDR_W = BANK_ADDR_WIDTH + BANK_SEL_BITS;
    wire [DESC_ADDR_W-1:0]      desc_b_word_base = DESC_ADDR_W'(req_desc_b[TCU_SMEM_DESC_OFF_BITS-1:0] >> WORD_SIZE_LOG2);
    wire [BANK_ADDR_WIDTH-1:0]  desc_b_row_base  = desc_b_word_base[BANK_SEL_BITS +: BANK_ADDR_WIDTH];
    // desc_b's upper bits encode the per-row word stride (WGMMA
    // SS-descriptor `ldm`). Non-zero stride selects the K-major fetch path.
    wire [LDM_W-1:0] desc_b_ldm_words = req_desc_b[31:TCU_SMEM_DESC_OFF_BITS];
    // The base's 32-bit-word offset inside its bank row; K-major row offsets
    // start from it, as SimX reads B from the exact base.
    wire [BANK_ROW_WORDS_LOG2-1:0] desc_b_inrow = BANK_ROW_WORDS_LOG2'(req_desc_b[TCU_SMEM_DESC_OFF_BITS-1:0] >> 2);
    wire desc_b_swizzled = SLOT_SWZ && req_desc_b[TCU_SMEM_DESC_SWZ_BIT];
    if (`VX_CFG_XLEN > 32) begin : g_desc_b_upper_unused
        `UNUSED_VAR (req_desc_b[`VX_CFG_XLEN-1:32])
    end
    if (BANK_SEL_BITS > 0) begin : g_addr_lsb_unused
        `UNUSED_VAR (desc_b_word_base[BANK_SEL_BITS-1:0])
    end

    // -----------------------------------------------------------------------
    // Resident slots
    //   slot A: holds k_blk=0 bank-row (dense uses this exclusively)
    //   slot B: holds k_blk=1 bank-row (sparse only)
    // -----------------------------------------------------------------------

    logic                       slot_a_valid_r;
    logic [BANK_ADDR_WIDTH-1:0] slot_a_addr_r;
    logic [BANK_ADDR_WIDTH-1:0] slot_desc_b_row_base_r;
    logic [BANK_ROW_WORDS_LOG2-1:0] slot_inrow_r;
    logic                       slot_fetching_r;
    // Dense within-physical-bank-row half (XLEN>32 only).
    logic [SUB_HALF_W-1:0]      slot_a_sub_half_r;
    // Second slot for sparse blocks spanning two logical rows.
    logic                       slot_b_valid_r;
    logic [BANK_ADDR_WIDTH-1:0] slot_b_addr_r;
    logic [SUB_HALF_W-1:0]      slot_b_sub_half_r;
    // Mode the slot pair was filled under (sparse vs dense). On mode
    // transition for the same warpgroup we must refill.
    logic                       slot_is_sparse_r;
    // K-major mode, descriptor and step fields of the block the slot holds,
    // latched when its fetch is allocated.
    logic                       slot_row_major_r;
    // Tensor ops take K-major B only.
    wire slot_rm = UMMA_EN || slot_row_major_r;
    logic [LDM_W-1:0]           slot_ldm_words_r;
    // the slot holds a swizzled operand (a constant where nothing is permuted)
    logic                       slot_swizzled;
    logic [3:0]                 slot_step_k_r;
    logic [TCU_TBUF_N_W-1:0]    slot_step_n_r;
    logic [NCTA_WIDTH-1:0]      slot_cta_id_r;
    // A WGMMA's first uops may use the slot only after a fetch made for one of
    // them: its B tile, in either layout, can be rewritten between WGMMAs and
    // kernels. Set by that fetch and cleared by a last uop, so one refetch
    // serves the first uops of all warps of the WGMMA, in whatever order they come.
    logic                       refetched_for_first_uop_r;
    // K-major multi-fetch counters (count up to TCU_TC_N requests / responses
    // per WGMMA uop, one per N-row of the (step_k, step_n) block).
    logic [KM_CTR_W-1:0]        km_req_ctr_r;
    logic [KM_CTR_W-1:0]        km_rsp_ctr_r;

    // Every compute uop carries its WGMMA's descriptor (the WGMMA wrapper
    // supplies the setup-latched one after the first uop). The representative
    // request can change while a fetch is in flight, so a fetch reads only the
    // slot fields latched at its allocation.
    `UNUSED_VAR (req_step_m)

    // Per-mode fetch addresses.
    wire [BANK_ADDR_WIDTH-1:0] fetch_addr_dense =
        desc_b_row_base + BANK_ADDR_WIDTH'(dense_offset);
    wire [BANK_ADDR_WIDTH-1:0] fetch_addr_a_sparse =
        desc_b_row_base + BANK_ADDR_WIDTH'(sp_logrow_a >> LG_ROW_RATIO);
    wire [BANK_ADDR_WIDTH-1:0] fetch_addr_b_sparse =
        desc_b_row_base + BANK_ADDR_WIDTH'(sp_logrow_b >> LG_ROW_RATIO);

    wire [BANK_ADDR_WIDTH-1:0] fetch_addr_a =
        req_is_sparse ? fetch_addr_a_sparse : fetch_addr_dense;

    // The slot is reset only by reset and by a setup uop, so a block-major B row
    // can outlive the WGMMA that fetched it, and the kernel launch too. A WGMMA's
    // first uops refetch it, as for K-major below: a WGMMA never reads a B row an
    // earlier WGMMA or kernel left in the slot. A block-major hit also needs a
    // slot filled block-major: a K-major fill holds extracted rows under the
    // same address key, not the bank row.
    wire bank_row_resident_dense =
        slot_a_valid_r && !slot_is_sparse_r && !slot_rm
        && (!req_is_first_uop || refetched_for_first_uop_r)
        && (slot_a_addr_r == fetch_addr_dense)
        && (slot_a_sub_half_r == dense_sub_half);

    wire bank_row_resident_sparse =
        slot_a_valid_r && slot_is_sparse_r && !slot_rm
        && (!req_is_first_uop || refetched_for_first_uop_r)
        && (slot_a_addr_r == fetch_addr_a_sparse)
        && (slot_a_sub_half_r == sp_sub_a)
        && (!SPARSE_TWO_SLOT || (slot_b_valid_r
                                 && (slot_b_addr_r == fetch_addr_b_sparse)
                                 && (slot_b_sub_half_r == sp_sub_b)));

    // K-major residency (dense + sparse): same (step_k, step_n) already in
    // the slot pair. For sparse, both slots must be filled because sparse B
    // is split across the two dense candidate streams.
    // A swizzled gather holds the rows of SWZ_BLOCKS consecutive blocks.
    wire bank_row_resident_kmajor =
        slot_a_valid_r && slot_rm && req_desc_match
        && (slot_is_sparse_r == req_is_sparse)
        && (!slot_is_sparse_r || slot_b_valid_r)
        && (!req_is_first_uop || refetched_for_first_uop_r)
        && (slot_cta_id_r == req_cta_id)
        && (slot_step_k_r == req_step_k)
        && ((slot_step_n_r == req_step_n)
         || (slot_swizzled && ((slot_step_n_r >> LG_SWZ_BLOCKS) == (req_step_n >> LG_SWZ_BLOCKS))))
        // A tensor op's slot is reused across descriptors: match it exactly.
        && (!UMMA_EN || ((slot_desc_b_row_base_r == desc_b_row_base)
                      && (slot_inrow_r           == desc_b_inrow)
                      && (slot_ldm_words_r       == desc_b_ldm_words)));

    // Block-major residency is the existing dense/sparse branch; K-major
    // overrides it when the request's descriptor selects K-major.
    wire req_wants_kmajor = UMMA_EN || (desc_b_ldm_words != '0);

    localparam PF_D = TCU_UMMA_B_AHEAD;
    localparam bit PF_EN = PF_D != 0;
    wire pf_req = PF_EN && req_valid && !req_is_sparse && (desc_b_ldm_words != '0);
    wire pf_resident, pf_rq_valid, pf_rsp;
    wire [KM_KEY_OFF_W+LDM_W-1:0] pf_km_key;
    wire [BANK_ADDR_WIDTH-1:0] pf_rq_addr;
    wire [B_BUF_WORDS-1:0][31:0] pf_rdata;

    wire bank_row_resident = pf_req ? pf_resident : req_wants_kmajor
        ? bank_row_resident_kmajor
        : (req_is_sparse ? bank_row_resident_sparse : bank_row_resident_dense);

    // A setup abandons the fetch in flight, but not its reads. Each fetch
    // tags its reads with an epoch that toggles on alloc, so the abandoned
    // reads' responses carry the other epoch and are dropped. A fetch may
    // reuse an epoch only once no read of it is outstanding, which matters
    // only when two setups fall within one read latency. That hold ends when
    // those reads return: the LMEM answers every read it accepted and this
    // buffer always takes responses, so the return never waits on the alloc.
    // Stressed by dense FEDP2K RS with several blocks; no case forces it.
    logic                      rd_epoch_r;
    logic [1:0][KM_CTR_W-1:0]  rd_pend_r;   // reads outstanding, per epoch
    wire rsp_epoch = tcu_lmem_if.rsp_data.tag.value[0];
    wire rsp_cur   = tcu_lmem_if.rsp_valid && !pf_rsp && (rsp_epoch == rd_epoch_r);
    wire epoch_free = (rd_pend_r[~rd_epoch_r] == '0);

    wire need_fetch        = req_valid && !pf_req && !bank_row_resident;
    wire alloc_en          = need_fetch && !slot_fetching_r && epoch_free;

    assign bbuf_ready = !req_valid || bank_row_resident;
    wire fire = req_valid && bbuf_ready;

    // -----------------------------------------------------------------------
    // K-major address generation
    // -----------------------------------------------------------------------
    // For row r (= km_req_ctr_r) of the current (step_k, step_n) block:
    //   word_off = inrow + (step_n × TCU_TC_N + r) × ldm_words + step_k × k_words
    //   bank_row = base + (word_off >> log2(BANK_ROW_WORDS))
    //   lane     = word_off & (BANK_ROW_WORDS - 1)
    // k_words is fedpK for dense and tcK for sparse

    // The word offset is linear in the row counter and the first issue is at
    // least one cycle after alloc: the product is registered at alloc (from
    // the values being latched into the slot) and each request/response
    // accumulates the row stride, keeping the multiplier chain off the LMEM
    // request-address and response-lane paths.
    wire [3:0] km_k_words_alloc = req_is_sparse ? 4'(TCU_TC_K) : 4'(TCU_WG_FEDP_K);

    // a swizzled fetch starts at the first of the blocks its gather takes
    wire [TCU_TBUF_N_W-1:0] km_step_n_alloc = desc_b_swizzled ? TCU_TBUF_N_W'((req_step_n >> LG_SWZ_BLOCKS) << LG_SWZ_BLOCKS)
                                                 : req_step_n;

    wire [KM_OFF_W-1:0] km_word_off_init =
        KM_OFF_W'(km_step_n_alloc) * KM_OFF_W'(TCU_TC_N) * KM_OFF_W'(desc_b_ldm_words)
      + KM_OFF_W'(req_step_k) * KM_OFF_W'(km_k_words_alloc)
      + KM_OFF_W'(desc_b_inrow);

    logic [KM_OFF_W-1:0] km_word_off_req_r;
    logic [KM_OFF_W-1:0] km_word_off_rsp_r;

    wire [BANK_ADDR_WIDTH-1:0] km_lmem_addr =
        slot_desc_b_row_base_r + BANK_ADDR_WIDTH'(km_word_off_req_r >> BANK_ROW_WORDS_LOG2);

    wire [BANK_ROW_WORDS_LOG2:0] km_lane_rsp = (BANK_ROW_WORDS_LOG2+1)'(
        km_word_off_rsp_r & KM_OFF_W'(BANK_ROW_WORDS - 1));

    // UMMA descriptors keep each row inside a bank row, including sparse
    // operands, so testing the first word is sufficient.
    localparam KM_LAST = UMMA_EN ? 0 : (TCU_WG_FEDP_K - 1);
    // Row merging (K-major): a read serves the remaining rows of the
    // block whose fedpK words lie in its bank row, a run d = 0 .. m-1 from the
    // pointer's row (offsets rise by ldm). Row d > 0 is in the run iff the
    // pointer's lane is below BANK_ROW_WORDS - KM_LAST - d*ldm. These
    // thresholds depend only on ldm's bank-row bits, so they come from a
    // constant table registered with the alloc (0 for sparse WGMMA, which reads one
    // row per request, and for an ldm of a bank row or more). The pointer
    // then moves by m*ldm, a constant multiple of the slot's ldm. A row that
    // would cross the bank row gets its own read.
    localparam KM_TH_W = BANK_ROW_WORDS_LOG2 + 1;
    localparam KM_LN_W = BANK_ROW_WORDS_LOG2 + KM_CTR_W + 1;
    logic km_fresh_r;      // the first cycle of a fetch, after S_IDLE
    function automatic logic [TCU_TC_N-1:0][KM_TH_W-1:0] km_thr_of(input int ldm);
        km_thr_of = '0;
        for (int d = 1; d < TCU_TC_N; ++d) begin
            if (d * ldm + KM_LAST < BANK_ROW_WORDS) begin
                km_thr_of[d] = KM_TH_W'(BANK_ROW_WORDS - KM_LAST - d * ldm);
            end
        end
    endfunction
    wire [TCU_TC_N-1:0][KM_TH_W-1:0] km_thr_tab [BANK_ROW_WORDS];
    for (genvar l = 0; l < BANK_ROW_WORDS; ++l) begin : g_km_thr_tab
        assign km_thr_tab[l] = km_thr_of(l);
    end
    wire km_ldm_far = (desc_b_ldm_words >> BANK_ROW_WORDS_LOG2) != '0;
    // A gather of a swizzled operand serves SWZ_ROWS rows whatever their bank
    // rows: a threshold no lane reaches for each of them.
    function automatic logic [TCU_TC_N-1:0][KM_TH_W-1:0] km_thr_swz();
        km_thr_swz = '0;
        for (int d = 1; d < SWZ_ROWS; ++d) begin
            km_thr_swz[d] = KM_TH_W'(BANK_ROW_WORDS);
        end
    endfunction
    wire [TCU_TC_N-1:0][KM_TH_W-1:0] km_thr_alloc =
        desc_b_swizzled ? km_thr_swz()
      : ((!UMMA_EN && req_is_sparse) || km_ldm_far) ? '0
      : km_thr_tab[desc_b_ldm_words[BANK_ROW_WORDS_LOG2-1:0]];
    logic [TCU_TC_N-1:0][KM_TH_W-1:0] km_thr_r;
    wire [KM_OFF_W-1:0] km_ldm_mul [TCU_TC_N + 1];
    for (genvar m = 0; m <= TCU_TC_N; ++m) begin : g_km_mul
        assign km_ldm_mul[m] = KM_OFF_W'(m) * KM_OFF_W'(slot_ldm_words_r);
    end
    function automatic logic [KM_CTR_W-1:0] km_run(
        input logic [KM_CTR_W-1:0]            ctr,
        input logic [BANK_ROW_WORDS_LOG2-1:0] lane,
        input logic [TCU_TC_N-1:0][KM_TH_W-1:0] thr
    );
        km_run = KM_CTR_W'(1);
        for (int d = 1; d < TCU_TC_N; ++d) begin
            if ((KM_TH_W'(lane) < thr[d]) && (32'(ctr) + 32'(d) < 32'(TCU_TC_N)))
                km_run = km_run + KM_CTR_W'(1);
        end
    endfunction
    wire [KM_CTR_W-1:0] km_req_run = km_run(km_req_ctr_r,
        BANK_ROW_WORDS_LOG2'(km_word_off_req_r), km_thr_r);
    wire [KM_CTR_W-1:0] km_rsp_run = km_run(km_rsp_ctr_r,
        BANK_ROW_WORDS_LOG2'(km_word_off_rsp_r), km_thr_r);
    wire [KM_CTR_W-1:0] km_req_ctr_next = km_req_ctr_r + km_req_run;
    wire [KM_CTR_W-1:0] km_rsp_ctr_next = km_rsp_ctr_r + km_rsp_run;
    wire [KM_OFF_W-1:0] km_word_off_req_next = km_word_off_req_r + km_ldm_mul[km_req_run];
    wire [KM_OFF_W-1:0] km_word_off_rsp_next = km_word_off_rsp_r + km_ldm_mul[km_rsp_run];
    // the rows a response carries, and each one's lane in it
    logic [TCU_TC_N-1:0] km_row_in_rsp;
    // Row jj's lane, (row 0's lane + jj*ldm) mod BANK_ROW_WORDS, registered
    // in a fetch's first cycle, while the response pointer still holds row
    // 0's offset; the first response comes a cycle after the first request
    // at the earliest.
    logic [TCU_TC_N-1:0][BANK_ROW_WORDS_LOG2:0] km_lane;
    // the column permutation of each row of a swizzled block, in lane bits
    wire [TCU_TC_N-1:0][BANK_ROW_WORDS_LOG2-1:0] km_lane_key;
    // the rows a gather takes of the B row's blocks past the first
    wire [B_BUF_WORDS-1:0][31:0] swz_blk_words;
    always_ff @(posedge clk) begin
        if (km_fresh_r) begin
            for (int jj = 0; jj < TCU_TC_N; ++jj) begin
                km_lane[jj] <= (BANK_ROW_WORDS_LOG2+1)'(BANK_ROW_WORDS_LOG2'(
                    KM_LN_W'(BANK_ROW_WORDS_LOG2'(km_word_off_rsp_r))
                  + KM_LN_W'(jj) * KM_LN_W'(slot_ldm_words_r)) ^ km_lane_key[jj]);
            end
        end
    end
    if (SLOT_SWZ) begin : g_swizzle
        localparam SLICE_W      = BANK_ROW_WORDS_LOG2 - SWZ_COLS_W; // log2 of a slice's words
        localparam SWZ_STRIDE_W = SWZ_COLS_W + 1;
        localparam KM_ROW_LSB_W = BANK_ROW_WORDS_LOG2 + SWZ_COLS_W; // offset bits the key needs
        wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] swz_bank_row;

        VX_tcu_swizzle #(
            .NUM_BANKS       (NUM_BANKS),
            .BANK_ADDR_WIDTH (BANK_ADDR_WIDTH),
            .NUM_COLS        (SWZ_COLS)
        ) swizzle (
            .first_row      (km_lmem_addr),
            .first_row_next (km_lmem_addr + BANK_ADDR_WIDTH'(SWZ_COLS)),
            .first_col      (km_word_off_req_r[SLICE_W +: SWZ_COLS_W]),
            .stride         (slot_ldm_words_r[SLICE_W +: SWZ_STRIDE_W]),
            .bank_row       (swz_bank_row),
            `UNUSED_PIN (row_col)
        );

        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_bank_row
            assign tcu_lmem_if.req_data.data[i * `VX_CFG_XLEN +: `VX_CFG_XLEN] = `VX_CFG_XLEN'(
                slot_swizzled ? swz_bank_row[i] : tcu_lmem_if.req_data.addr);
        end

        // The slice holding each row: its bank-row's low bits, and its column.
        wire [SWZ_BLOCKS*TCU_TC_N-1:0][SWZ_COLS_W-1:0] row_key, row_col;
        for (genvar r = 0; r < SWZ_BLOCKS * TCU_TC_N; ++r) begin : g_rows
            wire [KM_ROW_LSB_W-1:0] off = KM_ROW_LSB_W'(km_word_off_rsp_r)
                                        + KM_ROW_LSB_W'(r) * KM_ROW_LSB_W'(slot_ldm_words_r);
            `UNUSED_VAR (off[SLICE_W-1:0])
            assign row_key[r] = off[BANK_ROW_WORDS_LOG2 +: SWZ_COLS_W]
                              + slot_desc_b_row_base_r[SWZ_COLS_W-1:0];
            assign row_col[r] = off[SLICE_W +: SWZ_COLS_W] ^ row_key[r];
        end
        for (genvar jj = 0; jj < TCU_TC_N; ++jj) begin : g_lane_key
            assign km_lane_key[jj] = slot_swizzled ? (BANK_ROW_WORDS_LOG2'(row_key[jj]) << SLICE_W) : '0;
        end

        wire [SWZ_COLS-1:0][TCU_WG_FEDP_K-1:0][31:0] rsp_slices = tcu_lmem_if.rsp_data.data;
        assign swz_blk_words[B_BLOCK_WORDS-1:0] = '0;
        for (genvar r = TCU_TC_N; r < B_BUF_WORDS / TCU_WG_FEDP_K; ++r) begin : g_blk_rows
            if (SWZ_BLOCKS > 1) begin : g_gather
                reg [SWZ_COLS_W-1:0] row_col_r;
                always_ff @(posedge clk) begin
                    if (km_fresh_r) begin
                        row_col_r <= row_col[r];
                    end
                end
                assign swz_blk_words[r * TCU_WG_FEDP_K +: TCU_WG_FEDP_K] = rsp_slices[row_col_r];
            end else begin : g_none
                assign swz_blk_words[r * TCU_WG_FEDP_K +: TCU_WG_FEDP_K] = '0;
            end
        end
        if (SWZ_BLOCKS == 1) begin : g_blk_unused
            `UNUSED_VAR (rsp_slices)
        end
        `UNUSED_VAR (row_col)
    end else begin : g_no_swizzle
        assign km_lane_key = '0;
        assign swz_blk_words = '0;
        `UNUSED_VAR (swz_blk_words)
        if (SWZ_COLS == 1) begin : g_no_gather // else the ahead fetcher drives it
            for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_bank_row
                assign tcu_lmem_if.req_data.data[i * `VX_CFG_XLEN +: `VX_CFG_XLEN] =
                    `VX_CFG_TCU_SWIZZLE_ENABLED ? `VX_CFG_XLEN'(tcu_lmem_if.req_data.addr) : '0;
            end
        end
    end
    // the run is a prefix: row jj is in it iff it is the pointer's row or its
    // own d is (thresholds fall with d); row 0 is only ever the pointer's row
    // (a gather's thresholds take the SWZ_ROWS rows from the pointer's)
    assign km_row_in_rsp[0] = (km_rsp_ctr_r == '0);
    for (genvar jj = 1; jj < TCU_TC_N; ++jj) begin : g_km_rows
        wire [KM_CTR_W-1:0] d = KM_CTR_W'(jj) - km_rsp_ctr_r;
        assign km_row_in_rsp[jj] = (KM_CTR_W'(jj) == km_rsp_ctr_r)
                                || ((KM_CTR_W'(jj) > km_rsp_ctr_r)
                                 && (KM_TH_W'(BANK_ROW_WORDS_LOG2'(km_word_off_rsp_r)) < km_thr_r[d]));
    end
    // A run is a prefix of the remaining rows, so a response is the block's
    // last iff it carries the last row; this skips the run-length adder.
    wire km_rsp_last = km_row_in_rsp[TCU_TC_N-1];

    // Storage offset where this K-major block lands (matches tcu_core's
    // b_off = (step_n & (B_SUB_BLOCKS-1)) << LG_B_BLOCK_WORDS so the
    // FEDP's `rs2[b_off + j*tcK + k]` reads what we wrote).
    localparam BUF_OFF_W = $clog2(B_BUF_WORDS);
    wire [BUF_OFF_W:0] km_b_off;
    if (LG_B_SUB_BLOCKS > 0) begin : g_km_b_off
        assign km_b_off = (BUF_OFF_W+1)'(slot_step_n_r[LG_B_SUB_BLOCKS-1:0])
                          << LG_B_BLOCK_WORDS;
    end else begin : g_km_b_off_zero
        assign km_b_off = '0;
    end

    // -----------------------------------------------------------------------
    // Fetch FSM
    //   S_IDLE  → S_FETCH_A → S_IDLE                          (dense)
    //   S_IDLE  → S_FETCH_A → S_FETCH_B → S_IDLE              (sparse)
    // -----------------------------------------------------------------------

    typedef enum logic [1:0] {
        S_IDLE     = 2'b00,
        S_FETCH_A  = 2'b01,
        S_FETCH_B  = 2'b10
    } state_e;
    state_e fsm_state_r;

    wire in_fetch_a = (fsm_state_r == S_FETCH_A);
    wire in_fetch_b = (fsm_state_r == S_FETCH_B);
    wire in_fetch   = in_fetch_a || in_fetch_b;

    if (SLOT_SWZ) begin : g_slot_swizzled
        always_ff @(posedge clk) begin
            if (reset) begin
                slot_swizzled <= 1'b0;
            end else if (!req_setup && (fsm_state_r == S_IDLE) && alloc_en) begin
                slot_swizzled <= desc_b_swizzled;
            end
        end
    end else begin : g_slot_linear
        assign slot_swizzled = 1'b0;
    end
    logic req_inflight_r;

    // K-major: counter-gated multi-fire (up to TC_N requests per uop).
    // Block-major: original single-fire-per-state behavior (km_req_ctr_r is
    // reset on alloc; goes 0 → 1 for one block-major fire).
    wire km_more_to_request =
        slot_rm ? (km_req_ctr_r < KM_CTR_W'(TCU_TC_N))
                : (km_req_ctr_r == '0);
    // A dense K-major block keeps its row reads in flight together (LMEM
    // responses return in order); other fetches keep one outstanding.
    wire km_pipelined = slot_rm && !slot_is_sparse_r;
    wire can_issue  = in_fetch && (!req_inflight_r || km_pipelined) && km_more_to_request;
    wire km_final_rsp = slot_rm
                     && rsp_cur
                     && km_rsp_last;
    wire bm_final_rsp = !slot_rm && rsp_cur;
    wire last_rsp  = in_fetch && (km_final_rsp || bm_final_rsp);

    // Issue address: K-major path uses km_lmem_addr (re-derived per
    // km_req_ctr_r); block-major path uses the original slot_a/b addr.
    wire [BANK_ADDR_WIDTH-1:0] active_lmem_addr =
        slot_rm ? km_lmem_addr
                : (in_fetch_b ? slot_b_addr_r : slot_a_addr_r);

    assign tcu_lmem_if.req_valid       = can_issue || pf_rq_valid;
    assign tcu_lmem_if.req_data.rw     = 1'b0;
    assign tcu_lmem_if.req_data.addr   = pf_rq_valid ? pf_rq_addr : active_lmem_addr;
    assign tcu_lmem_if.req_data.byteen = '0;
    assign tcu_lmem_if.req_data.attr   = '0;
    assign tcu_lmem_if.req_data.tag.uuid  = req_uuid;
    assign tcu_lmem_if.req_data.tag.value = rd_epoch_r;
    assign tcu_lmem_if.rsp_ready       = 1'b1;
    `UNUSED_VAR (tcu_lmem_if.rsp_data.tag.uuid)

    always_ff @(posedge clk) begin
        if (reset) begin
            fsm_state_r            <= S_IDLE;
            req_inflight_r         <= 1'b0;
            slot_a_valid_r         <= 1'b0;
            slot_b_valid_r         <= 1'b0;
            slot_fetching_r        <= 1'b0;
            slot_a_addr_r          <= '0;
            slot_b_addr_r          <= '0;
            slot_desc_b_row_base_r <= '0;
            slot_a_sub_half_r      <= '0;
            slot_b_sub_half_r      <= '0;
            slot_is_sparse_r       <= 1'b0;
            slot_row_major_r       <= 1'b0;
            slot_ldm_words_r       <= '0;
            slot_step_k_r          <= '0;
            slot_step_n_r          <= '0;
            slot_cta_id_r          <= '0;
            refetched_for_first_uop_r <= 1'b0;
            km_req_ctr_r           <= '0;
            km_rsp_ctr_r           <= '0;
            km_word_off_req_r      <= '0;
            km_word_off_rsp_r      <= '0;
            km_fresh_r             <= 1'b0;
            km_thr_r               <= '0;
            rd_epoch_r             <= 1'b0;
            rd_pend_r              <= '0;
        end else begin
            for (int e = 0; e < 2; ++e) begin
                rd_pend_r[e] <= rd_pend_r[e]
                    + KM_CTR_W'(can_issue && tcu_lmem_if.req_ready
                             && (rd_epoch_r == 1'(e)))
                    - KM_CTR_W'(tcu_lmem_if.rsp_valid && !pf_rsp && (rsp_epoch == 1'(e)));
            end
            // a fetch's first cycle follows S_IDLE, where its slot was allocated
            km_fresh_r <= (fsm_state_r == S_IDLE);
            // only a fetch reads the thresholds: load them in every idle
            // cycle, the alloc's included, rather than on alloc_en
            if (fsm_state_r == S_IDLE)
                km_thr_r <= km_thr_alloc;
            if (req_setup) begin
                slot_a_valid_r  <= 1'b0;
                slot_b_valid_r  <= 1'b0;
                slot_fetching_r <= 1'b0;
                fsm_state_r     <= S_IDLE;
                req_inflight_r  <= 1'b0;
                km_req_ctr_r    <= '0;
                km_rsp_ctr_r    <= '0;
                refetched_for_first_uop_r <= 1'b0;
            end else begin
                if (rsp_cur)
                    req_inflight_r <= 1'b0;
                if (can_issue && tcu_lmem_if.req_ready) begin
                    req_inflight_r <= 1'b1;
                end

                if (last_rsp && req_is_first_uop)
                    refetched_for_first_uop_r <= 1'b1;
                else if (fire && req_is_last_uop)
                    refetched_for_first_uop_r <= 1'b0;

                // K-major req/rsp counters advance independently of FSM state
                // (one outstanding via req_inflight_r unless km_pipelined).
                if (slot_rm && can_issue && tcu_lmem_if.req_ready) begin
                    km_req_ctr_r      <= km_req_ctr_next;
                    km_word_off_req_r <= km_word_off_req_next;
                end
                if (slot_rm && rsp_cur && !km_final_rsp) begin
                    km_rsp_ctr_r      <= km_rsp_ctr_next;
                    km_word_off_rsp_r <= km_word_off_rsp_next;
                end

                case (fsm_state_r)
                    S_IDLE: begin
                        if (alloc_en) begin
                            fsm_state_r         <= S_FETCH_A;
                            rd_epoch_r          <= ~rd_epoch_r;
                            slot_fetching_r     <= 1'b1;
                            slot_a_valid_r      <= 1'b0;
                            slot_b_valid_r      <= 1'b0;
                            slot_a_addr_r       <= fetch_addr_a;
                            slot_a_sub_half_r   <= req_is_sparse ? sp_sub_a : dense_sub_half;
                            slot_b_addr_r       <= fetch_addr_b_sparse;
                            slot_b_sub_half_r   <= sp_sub_b;
                            slot_is_sparse_r    <= req_is_sparse;
                            slot_desc_b_row_base_r <= desc_b_row_base;
                            slot_ldm_words_r    <= desc_b_ldm_words;
                            slot_row_major_r    <= req_wants_kmajor;
                            // K-major per-compute slot state for this
                            // (step_k, step_n) block.
                            slot_step_k_r       <= req_step_k;
                            slot_step_n_r       <= req_step_n;
                            slot_cta_id_r       <= req_cta_id;
                            km_req_ctr_r        <= '0;
                            km_rsp_ctr_r        <= '0;
                            km_word_off_req_r   <= km_word_off_init;
                            km_word_off_rsp_r   <= km_word_off_init;
                            req_inflight_r      <= 1'b0;
                        end
                    end
                    S_FETCH_A: begin
                        if (last_rsp) begin
                            slot_a_valid_r <= 1'b1;
                            req_inflight_r <= 1'b0;
                            if (slot_is_sparse_r && slot_rm) begin
                                slot_b_valid_r  <= 1'b1;
                                fsm_state_r     <= S_IDLE;
                                slot_fetching_r <= 1'b0;
                            end else if (slot_is_sparse_r && SPARSE_TWO_FETCH) begin
                                fsm_state_r <= S_FETCH_B;
                            end else begin
                                if (slot_is_sparse_r && SPARSE_TWO_SLOT)
                                    slot_b_valid_r <= 1'b1;
                                fsm_state_r     <= S_IDLE;
                                slot_fetching_r <= 1'b0;
                            end
                        end
                    end
                    S_FETCH_B: begin
                        if (last_rsp) begin
                            fsm_state_r     <= S_IDLE;
                            slot_fetching_r <= 1'b0;
                            slot_b_valid_r  <= 1'b1;
                            req_inflight_r  <= 1'b0;
                        end
                    end
                    default: fsm_state_r <= S_IDLE;
                endcase
            end
        end
    end

    // A K-major row's key is the descriptor bits its fetch reads: the base's
    // LMEM word address (row base and in-row word) and the row stride.
    `STATIC_ASSERT (KM_KEY_OFF_W == 0
                    || KM_KEY_OFF_W == `MIN(TCU_SMEM_DESC_OFF_BITS - 2, BANK_ADDR_WIDTH + BANK_ROW_WORDS_LOG2),
                    ("VX_tcu_bbuf: KM_KEY_OFF_W must be the LMEM word-address width"))
    if ((KM_KEY_OFF_W != 0) || UMMA_EN) begin : g_km_inrow
        always @(posedge clk) begin
            if (reset) begin
                slot_inrow_r <= '0;
            end else if ((fsm_state_r == S_IDLE) && alloc_en) begin
                slot_inrow_r <= desc_b_inrow;
            end
        end
    end else begin : g_no_km_inrow
        assign slot_inrow_r = '0;
    end
    if (KM_KEY_OFF_W != 0) begin : g_km_key
        // The representative and its peers must compare against the same fetcher's descriptor.
        assign slot_km_key = pf_req ? pf_km_key
                           : {slot_ldm_words_r, KM_KEY_OFF_W'({slot_desc_b_row_base_r, slot_inrow_r})};
    end else begin : g_no_km_key
        `UNUSED_VAR (pf_km_key)
        assign slot_km_key = '0;
    end

    // -----------------------------------------------------------------------
    // Storage (LUTRAM): two slots × B_BUF_WORDS 32-bit words.
    //   slot A is always written on FETCH_A response (dense + sparse).
    //   slot B is written on FETCH_B response (sparse only).
    //
    //   Dense write:  copies one B row (B_BUF_WORDS words) from the physical
    //                 response — picked by sub_half when ROW_RATIO > 1, the
    //                 lower B_BUF_WORDS otherwise. tcu_core's
    //                 b_off then picks within those words at execute time.
    //
    //   Sparse write: extracts the compressed candidate lanes from one or two
    //                 dense B blocks and stores them in the compact rs2 order.
    // -----------------------------------------------------------------------

    logic [B_BUF_WORDS*32-1:0] storage_a_wdata, storage_b_wdata;
    logic [B_BUF_WORDS-1:0]    storage_a_wren,  storage_b_wren;

    // Per-slot logical-row offsets within a physical LMEM response.
    localparam OFF_W = $clog2(NUM_BANKS * XLEN_RATIO) + 1;
    wire [OFF_W-1:0] a_off_words = OFF_W'(slot_a_sub_half_r) * OFF_W'(B_BUF_WORDS);
    wire [OFF_W-1:0] b_off_words = OFF_W'(slot_b_sub_half_r) * OFF_W'(B_BUF_WORDS);
    wire sparse_b_from_a = SPARSE_TWO_SLOT && !SPARSE_TWO_FETCH
                          && slot_is_sparse_r && !slot_rm;

    // K-major rows: one shifter per row a response carries,
    // km_rot[jj][k] = response word (row jj's lane) + k.
    localparam KM_ROT_SP = (UMMA_EN && `VX_CFG_TCU_SPARSE_ENABLED) ? (2 * TCU_WG_SP_K_WORDS) : 0;
    localparam KM_ROT    = (KM_ROT_SP > TCU_WG_FEDP_K) ? KM_ROT_SP : TCU_WG_FEDP_K;
    logic [TCU_TC_N-1:0][KM_ROT-1:0][31:0] km_rot;
    logic [TCU_TC_N-1:0][KM_ROT-1:0]       km_rot_ok;
    always_comb begin
        for (int jj = 0; jj < TCU_TC_N; ++jj) begin
            for (int x = 0; x < KM_ROT; ++x) begin
                // a merged row lies in the bank row (its threshold); the
                // pointer's row is checked as a single read is
                km_rot_ok[jj][x] = (!UMMA_EN && (KM_CTR_W'(jj) != km_rsp_ctr_r))
                                || ((UMMA_EN ? int'(km_lane[jj]) : int'(km_lane_rsp)) + x < BANK_ROW_WORDS);
                km_rot[jj][x]    = '0;
                for (int i = x; i < BANK_ROW_WORDS; ++i) begin
                    if (int'(km_lane[jj]) == i - x)
                        km_rot[jj][x] = tcu_lmem_if.rsp_data.data[i * 32 +: 32];
                end
            end
        end
    end

    always_comb begin
        storage_a_wdata = '0;
        storage_a_wren  = '0;
        storage_b_wdata = '0;
        storage_b_wren  = '0;
        if (rsp_cur) begin
            if (UMMA_EN && slot_is_sparse_r) begin
                // K-major sparse: row jj's K dimension is z-major with the two
                // candidates adjacent, word (z*2 + cand) from its lane. Flat
                // target z*(TC_N*2) + jj*2 + cand splits across slot A || slot B
                // at B_KMAJ_SPLIT_SP. Each storage word has one (z, jj, cand):
                // its data is a fixed shifter output, its enable the row's.
                for (int w = 0; w < 2 * B_BUF_WORDS; ++w) begin
                    if (w < 2 * int'(B_KMAJ_SPLIT_SP)) begin
                        automatic int z  = w / (TCU_TC_N * 2);
                        automatic int jj = (w % (TCU_TC_N * 2)) / 2;
                        automatic int x  = z * 2 + (w % 2);
                        automatic bit en = in_fetch_a && km_row_in_rsp[jj] && km_rot_ok[jj][x];
                        if (w < int'(B_KMAJ_SPLIT_SP)) begin
                            storage_a_wren[w]             = en;
                            storage_a_wdata[w * 32 +: 32] = km_rot[jj][x];
                        end else begin
                            automatic int wb = w - int'(B_KMAJ_SPLIT_SP);
                            storage_b_wren[wb]             = en;
                            storage_b_wdata[wb * 32 +: 32] = km_rot[jj][x];
                        end
                    end
                end
            end else if (slot_rm && slot_is_sparse_r) begin
                // K-major sparse: per N-row r (= km_rsp_ctr_r = column j) the
                // response carries this column's K dimension z-major with the
                // two sparse candidates adjacent — word (z*2 + cand) holds the
                // FEDP's bword{cand} for K-step z.
                // The FEDP reads rs2[k_idx*(TC_N*2) + j*2 + cand] with k_idx=z;
                // slot_a||slot_b splits at B_BLOCK_WORDS_SP (= TC_K*TC_N).
                // Drive each (z,cand) word to its exact flat target and route by slot.
                for (int z = 0; z < TCU_TC_K; ++z) begin
                    for (int c = 0; c < 2; ++c) begin
                        automatic int src = int'(km_lane_rsp) + z * 2 + c;
                        automatic int tgt = z * (TCU_TC_N * 2) + int'(km_rsp_ctr_r) * 2 + c;
                        if (src < (NUM_BANKS * XLEN_RATIO) && in_fetch_a) begin
                            if (tgt < int'(B_BLOCK_WORDS_SP)) begin
                                if (tgt < B_BUF_WORDS) begin
                                    storage_a_wren[tgt]             = 1'b1;
                                    storage_a_wdata[tgt * 32 +: 32] =
                                        tcu_lmem_if.rsp_data.data[src * 32 +: 32];
                                end
                            end else begin
                                automatic int tgt_b = tgt - int'(B_BLOCK_WORDS_SP);
                                if (tgt_b < B_BUF_WORDS) begin
                                    storage_b_wren[tgt_b]             = 1'b1;
                                    storage_b_wdata[tgt_b * 32 +: 32] =
                                        tcu_lmem_if.rsp_data.data[src * 32 +: 32];
                                end
                            end
                        end
                    end
                end
            end else if (slot_rm) begin
                // K-major dense: row jj's fedpK words land at
                // km_b_off + jj*fedpK + k, from the response at the row's lane;
                // a response writes every row it carries (km_row_in_rsp).
                for (int w = 0; w < B_BUF_WORDS; ++w) begin
                    automatic int sb = w / B_BLOCK_WORDS;
                    automatic int jj = (w % B_BLOCK_WORDS) / TCU_WG_FEDP_K;
                    automatic int k  = w % TCU_WG_FEDP_K;
                    storage_a_wren[w] = in_fetch_a && km_rot_ok[jj][k]
                                     && ((slot_swizzled && (SWZ_BLOCKS > 1))
                                      || (int'(km_b_off) == sb * B_BLOCK_WORDS))
                                     && km_row_in_rsp[jj];
                    storage_a_wdata[w * 32 +: 32] = (slot_swizzled && (SWZ_BLOCKS > 1) && (sb != 0))
                                                  ? swz_blk_words[w] : km_rot[jj][k];
                end
            end else begin
                for (int b = 0; b < B_BUF_WORDS; ++b) begin
                    if (in_fetch_a) begin
                        storage_a_wren[b]             = 1'b1;
                        storage_a_wdata[b * 32 +: 32] =
                            tcu_lmem_if.rsp_data.data[(int'(a_off_words) + b) * 32 +: 32];
                        if (sparse_b_from_a) begin
                            storage_b_wren[b]             = 1'b1;
                            storage_b_wdata[b * 32 +: 32] =
                                tcu_lmem_if.rsp_data.data[(int'(b_off_words) + b) * 32 +: 32];
                        end
                    end
                    if (in_fetch_b) begin
                        storage_b_wren[b]             = 1'b1;
                        storage_b_wdata[b * 32 +: 32] =
                            tcu_lmem_if.rsp_data.data[(int'(b_off_words) + b) * 32 +: 32];
                    end
                end
            end
        end
    end

    wire [B_BUF_WORDS-1:0][31:0] storage_a_rdata, storage_b_rdata;

    VX_dp_ram #(
        .DATAW   (B_BUF_WORDS * 32),
        .SIZE    (1),
        .WRENW   (B_BUF_WORDS),
        .LUTRAM  (1),
        .OUT_REG (0),
        .RDW_MODE("W")
    ) storage_a_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (in_fetch_a && rsp_cur),
        .wren  (storage_a_wren),
        .waddr (1'b0),
        .wdata (storage_a_wdata),
        .raddr (1'b0),
        .rdata (storage_a_rdata)
    );

    VX_dp_ram #(
        .DATAW   (B_BUF_WORDS * 32),
        .SIZE    (1),
        .WRENW   (B_BUF_WORDS),
        .LUTRAM  (1),
        .OUT_REG (0),
        .RDW_MODE("W")
    ) storage_b_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write ((in_fetch_b && rsp_cur)
             || (in_fetch_a && rsp_cur && slot_is_sparse_r
                 && (slot_rm || sparse_b_from_a))),
        .wren  (storage_b_wren),
        .waddr (1'b0),
        .wdata (storage_b_wdata),
        .raddr (1'b0),
        .rdata (storage_b_rdata)
    );

    // -----------------------------------------------------------------------
    // Output mux.
    //   Dense:  rs2[0..B_BUF_WORDS-1] = storage_A. tcu_core's b_off
    //           picks within at execute time.
    //   Sparse K-major is written directly in FEDP order. Block-major keeps
    //   the flat producer layout and applies a fixed read permutation.
    // -----------------------------------------------------------------------

    logic [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] rs2_mux;
    always_comb begin
        rs2_mux = '0;
        for (int lane = 0; lane < TCU_WG_RS2_WIDTH; ++lane) begin
            if (slot_is_sparse_r) begin
                if (slot_rm) begin
                    if (lane < int'(B_KMAJ_SPLIT_SP)) begin
                        rs2_mux[lane] = `VX_CFG_XLEN'(storage_a_rdata[lane]);
                    end else if (lane < int'(2 * B_KMAJ_SPLIT_SP)) begin
                        rs2_mux[lane] = `VX_CFG_XLEN'(
                            storage_b_rdata[lane - int'(B_KMAJ_SPLIT_SP)]);
                    end
                end else begin
                    automatic int unsigned k_idx_l = lane / (TCU_TC_N * 2);
                    automatic int unsigned rem_l   = lane % (TCU_TC_N * 2);
                    automatic int unsigned n_in_l  = rem_l / 2;
                    automatic int unsigned cand_l  = rem_l % 2;
                    automatic int unsigned w_l =
                        (k_idx_l * 2 + cand_l) * TCU_TC_N + n_in_l;
                    if (w_l < int'(B_BUF_WORDS)) begin
                        rs2_mux[lane] = `VX_CFG_XLEN'(storage_a_rdata[w_l]);
                    end else if (w_l < int'(2 * B_BLOCK_WORDS)) begin
                        rs2_mux[lane] = `VX_CFG_XLEN'(
                            storage_b_rdata[(w_l - int'(B_BUF_WORDS)) & (B_BUF_WORDS-1)]);
                    end
                end
            end else if (lane < int'(B_BUF_WORDS)) begin
                rs2_mux[lane] = `VX_CFG_XLEN'(storage_a_rdata[lane]);
            end
        end
    end
    for (genvar lane = 0; lane < TCU_WG_RS2_WIDTH; ++lane) begin : g_rs2_out
        if (PF_EN && lane < B_BUF_WORDS) begin : g_ahead
            assign bbuf_rs2_data[lane] = pf_req ? `VX_CFG_XLEN'(pf_rdata[lane]) : rs2_mux[lane];
        end else begin : g_lg
            assign bbuf_rs2_data[lane] = rs2_mux[lane];
        end
    end

    // -----------------------------------------------------------------------
    // Ahead fetcher (TCU_UMMA_B_AHEAD > 0): a tensor op's dense K-major B.
    // Block n is requested once the walk is within PF_D blocks of it and goes
    // to slot n % PF_SLOTS, which the block PF_SLOTS before it has left.
    // Requests run ahead of the responses, which return in order: each side
    // keeps its own block, row counter and row offsets.
    // -----------------------------------------------------------------------

    if (PF_EN) begin : g_pf
        localparam PF_SLOTS = PF_D + 1;
        localparam PF_SW    = $clog2(PF_SLOTS);
        localparam PF_IW    = $clog2(PF_SLOTS * TCU_TC_N + 1);

        logic                       pf_live_r;       // slots belong to the op being walked
        logic                       pf_first_done_r; // its first step has been taken up
        logic [BANK_ADDR_WIDTH-1:0] pf_row_base_r;
        logic [LDM_W-1:0]           pf_ldm_r;
        logic [BANK_ROW_WORDS_LOG2-1:0] pf_inrow_r;
        logic [KM_OFF_W-1:0]        pf_rq_row0_r, pf_rs_row0_r;
        logic [KM_OFF_W-1:0]        pf_rq_off_r,  pf_rs_off_r;
        logic [KM_CTR_W-1:0]        pf_rq_ctr_r,  pf_rs_ctr_r;
        logic [TCU_TBUF_N_W:0]      pf_rq_n_r;
        logic [TCU_TBUF_N_W-1:0]    pf_rs_n_r;
        logic [PF_SW-1:0]           pf_rq_slot_r, pf_rs_slot_r;
        logic [PF_SLOTS-1:0]        pf_valid_r;
        logic [PF_SLOTS-1:0][TCU_TBUF_N_W-1:0] pf_tag_r;
        logic [PF_IW-1:0]           pf_inflight_r;

        // An op's first step flushes the slots: it reloads a stage at the
        // same address as the op before it.
        wire pf_start = pf_req && req_is_first_uop && !pf_first_done_r;

        wire [KM_OFF_W-1:0] pf_stride = KM_OFF_W'(TCU_TC_N) * KM_OFF_W'(pf_ldm_r);

        // Row jj of a block is at its row-0 offset plus jj strides; one read
        // serves the remaining rows that share its bank row. A gather of a
        // swizzled operand serves them all (g_pf_swizzle).
        wire  [KM_OFF_W-1:0] pf_rq_row_off [TCU_TC_N];
        wire  [KM_OFF_W-1:0] pf_rs_row_off [TCU_TC_N];
        logic [TCU_TC_N-1:0] pf_rq_in, pf_rs_in;
        logic [KM_CTR_W-1:0] pf_rq_ctr_next, pf_rs_ctr_next;
        logic [KM_OFF_W-1:0] pf_rq_off_next, pf_rs_off_next;
        for (genvar jj = 0; jj < TCU_TC_N; ++jj) begin : g_rows
            assign pf_rq_row_off[jj] = pf_rq_row0_r + KM_OFF_W'(jj) * KM_OFF_W'(pf_ldm_r);
            assign pf_rs_row_off[jj] = pf_rs_row0_r + KM_OFF_W'(jj) * KM_OFF_W'(pf_ldm_r);
            assign pf_rq_in[jj] = (KM_CTR_W'(jj) >= pf_rq_ctr_r)
                               && ((pf_rq_row_off[jj] >> BANK_ROW_WORDS_LOG2) == (pf_rq_off_r >> BANK_ROW_WORDS_LOG2));
            assign pf_rs_in[jj] = (KM_CTR_W'(jj) >= pf_rs_ctr_r)
                               && ((pf_rs_row_off[jj] >> BANK_ROW_WORDS_LOG2) == (pf_rs_off_r >> BANK_ROW_WORDS_LOG2));
        end
        always_comb begin
            pf_rq_ctr_next = pf_rq_ctr_r;
            pf_rs_ctr_next = pf_rs_ctr_r;
            for (int jj = 0; jj < TCU_TC_N; ++jj) begin
                if (pf_rq_in[jj]) begin
                    pf_rq_ctr_next = pf_rq_ctr_next + KM_CTR_W'(1);
                end
                if (pf_rs_in[jj]) begin
                    pf_rs_ctr_next = pf_rs_ctr_next + KM_CTR_W'(1);
                end
            end
            pf_rq_off_next = pf_rq_off_r;
            pf_rs_off_next = pf_rs_off_r;
            for (int jj = 0; jj < TCU_TC_N; ++jj) begin
                if (KM_CTR_W'(jj) == pf_rq_ctr_next) begin
                    pf_rq_off_next = pf_rq_row_off[jj];
                end
                if (KM_CTR_W'(jj) == pf_rs_ctr_next) begin
                    pf_rs_off_next = pf_rs_row_off[jj];
                end
            end
        end
        // the read, and the response, that ends its block
        wire pf_rq_blk_last, pf_rs_blk_last;

        // Blocks up to req_pf_n past the one the walk is at may be requested.
        // The limit only moves forward in an op, so the next block is at most
        // one past it, and waits while it is.
        wire [PF_D:0] pf_rq_past;
        for (genvar d = 0; d <= PF_D; ++d) begin : g_rq_past
            assign pf_rq_past[d] = (req_pf_n == TCU_TBUF_PF_W'(d))
                                && ((TCU_TBUF_N_W+1)'(req_step_n) == pf_rq_n_r - (TCU_TBUF_N_W+1)'(d + 1));
        end
        assign pf_rq_valid = pf_req && pf_live_r && !pf_start && ~(|pf_rq_past);
        `RUNTIME_ASSERT (~pf_rq_valid || (32'(pf_rq_n_r) <= 32'(req_step_n) + 32'(req_pf_n)),
            ("%s: B block %0d requested past step %0d + %0d", INSTANCE_ID, pf_rq_n_r, req_step_n, req_pf_n))
        assign pf_rq_addr  = pf_row_base_r + BANK_ADDR_WIDTH'(pf_rq_off_r >> BANK_ROW_WORDS_LOG2);
        wire pf_rq_fire    = pf_rq_valid && tcu_lmem_if.req_ready;
        assign pf_rsp      = tcu_lmem_if.rsp_valid && (pf_inflight_r != '0);

        wire [PF_SW-1:0] pf_rq_slot_next = (pf_rq_slot_r == PF_SW'(PF_SLOTS - 1)) ? '0 : (pf_rq_slot_r + PF_SW'(1));
        wire [PF_SW-1:0] pf_rs_slot_next = (pf_rs_slot_r == PF_SW'(PF_SLOTS - 1)) ? '0 : (pf_rs_slot_r + PF_SW'(1));

        always_ff @(posedge clk) begin
            if (reset || req_setup) begin
                pf_live_r       <= 1'b0;
                pf_first_done_r <= 1'b0;
                pf_valid_r      <= '0;
                pf_inflight_r   <= '0;
                pf_rq_n_r       <= '0;
                pf_rs_n_r       <= '0;
                pf_rq_ctr_r     <= '0;
                pf_rs_ctr_r     <= '0;
                pf_rq_slot_r    <= '0;
                pf_rs_slot_r    <= '0;
            end else begin
                if (pf_start) begin
                    pf_first_done_r <= 1'b1;
                end else if (fire && !req_is_first_uop) begin
                    pf_first_done_r <= 1'b0;
                end
                if (pf_start) begin
                    pf_live_r    <= 1'b1;
                    pf_valid_r   <= '0;
                    pf_rq_n_r    <= '0;
                    pf_rs_n_r    <= '0;
                    pf_rq_ctr_r  <= '0;
                    pf_rs_ctr_r  <= '0;
                    pf_rq_slot_r <= '0;
                    pf_rs_slot_r <= '0;
                end else begin
                    if (pf_rq_fire) begin
                        if (pf_rq_ctr_r == '0) begin
                            pf_valid_r[pf_rq_slot_r] <= 1'b0;
                            pf_tag_r[pf_rq_slot_r]   <= pf_rq_n_r[TCU_TBUF_N_W-1:0];
                        end
                        if (pf_rq_blk_last) begin
                            pf_rq_n_r    <= pf_rq_n_r + (TCU_TBUF_N_W+1)'(1);
                            pf_rq_ctr_r  <= '0;
                            pf_rq_slot_r <= pf_rq_slot_next;
                        end else begin
                            pf_rq_ctr_r  <= pf_rq_ctr_next;
                        end
                    end
                    if (pf_rsp) begin
                        if (pf_rs_blk_last) begin
                            pf_valid_r[pf_rs_slot_r] <= 1'b1;
                            pf_rs_n_r    <= pf_rs_n_r + TCU_TBUF_N_W'(1);
                            pf_rs_ctr_r  <= '0;
                            pf_rs_slot_r <= pf_rs_slot_next;
                        end else begin
                            pf_rs_ctr_r  <= pf_rs_ctr_next;
                        end
                    end
                end
                pf_inflight_r <= pf_inflight_r + PF_IW'(pf_rq_fire) - PF_IW'(pf_rsp);
            end
        end

        // Descriptor and row offsets (no reset: read only while live).
        always_ff @(posedge clk) begin
            if (pf_start) begin
                pf_inrow_r   <= desc_b_inrow;
                pf_row_base_r <= desc_b_row_base;
                pf_ldm_r      <= desc_b_ldm_words;
                pf_rq_row0_r  <= KM_OFF_W'(desc_b_inrow);
                pf_rq_off_r   <= KM_OFF_W'(desc_b_inrow);
                pf_rs_row0_r  <= KM_OFF_W'(desc_b_inrow);
                pf_rs_off_r   <= KM_OFF_W'(desc_b_inrow);
            end else begin
                if (pf_rq_fire) begin
                    if (pf_rq_blk_last) begin
                        pf_rq_row0_r <= pf_rq_row0_r + pf_stride;
                        pf_rq_off_r  <= pf_rq_row0_r + pf_stride;
                    end else begin
                        pf_rq_off_r  <= pf_rq_off_next;
                    end
                end
                if (pf_rsp) begin
                    if (pf_rs_blk_last) begin
                        pf_rs_row0_r <= pf_rs_row0_r + pf_stride;
                        pf_rs_off_r  <= pf_rs_row0_r + pf_stride;
                    end else begin
                        pf_rs_off_r  <= pf_rs_off_next;
                    end
                end
            end
        end

        // A response's rows: row jj's fedpK words from its lane, to
        // b_off + jj*fedpK + k of the block's slot.
        logic [TCU_TC_N-1:0][TCU_WG_FEDP_K-1:0][31:0] pf_rot;
        logic [TCU_TC_N-1:0][TCU_WG_FEDP_K-1:0]       pf_rot_ok;
        wire [TCU_TC_N-1:0][BANK_ROW_WORDS_LOG2:0] pf_lane;
        // the rows it carries
        wire [TCU_TC_N-1:0] pf_rs_row;
        if (SWZ_COLS > 1) begin : g_pf_swizzle
            localparam SLICE_W      = BANK_ROW_WORDS_LOG2 - SWZ_COLS_W; // log2 of a slice's words
            localparam SWZ_STRIDE_W = SWZ_COLS_W + 1;
            // An LMEM bank row holds whole fragment rows, so a gather has a
            // column for every row of a block.
            `STATIC_ASSERT (SWZ_COLS >= TCU_TC_N, ("a gather must hold every row of a B block"))
            reg                       swizzled_r;      // the op's B is swizzled
            reg [BANK_ADDR_WIDTH-1:0] row_base_next_r; // pf_row_base_r + SWZ_COLS
            always_ff @(posedge clk) begin
                if (pf_start) begin
                    swizzled_r      <= req_desc_b[TCU_SMEM_DESC_SWZ_BIT];
                    row_base_next_r <= desc_b_row_base + BANK_ADDR_WIDTH'(SWZ_COLS);
                end
            end

            assign pf_rq_blk_last = swizzled_r || (pf_rq_ctr_next == KM_CTR_W'(TCU_TC_N));
            assign pf_rs_blk_last = swizzled_r || (pf_rs_ctr_next == KM_CTR_W'(TCU_TC_N));
            assign pf_rs_row      = pf_rs_in | {TCU_TC_N{swizzled_r}};

            wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] bank_row;
            VX_tcu_swizzle #(
                .NUM_BANKS       (NUM_BANKS),
                .BANK_ADDR_WIDTH (BANK_ADDR_WIDTH),
                .NUM_COLS        (SWZ_COLS)
            ) swizzle (
                .first_row      (pf_rq_addr),
                .first_row_next (row_base_next_r + BANK_ADDR_WIDTH'(pf_rq_off_r >> BANK_ROW_WORDS_LOG2)),
                .first_col      (pf_rq_off_r[SLICE_W +: SWZ_COLS_W]),
                .stride         (pf_ldm_r[SLICE_W +: SWZ_STRIDE_W]),
                .bank_row       (bank_row),
                `UNUSED_PIN (row_col)
            );
            for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_bank_row
                assign tcu_lmem_if.req_data.data[i * `VX_CFG_XLEN +: `VX_CFG_XLEN] = `VX_CFG_XLEN'(
                    (pf_rq_valid && swizzled_r) ? bank_row[i] : tcu_lmem_if.req_data.addr);
            end

            // a swizzled row's slice is in its column XOR its bank row's low bits
            for (genvar jj = 0; jj < TCU_TC_N; ++jj) begin : g_lane
                wire [SWZ_COLS_W-1:0] row_key = pf_rs_row_off[jj][BANK_ROW_WORDS_LOG2 +: SWZ_COLS_W]
                                              + pf_row_base_r[SWZ_COLS_W-1:0];
                wire [BANK_ROW_WORDS_LOG2-1:0] lane_key = swizzled_r ? (BANK_ROW_WORDS_LOG2'(row_key) << SLICE_W) : '0;
                assign pf_lane[jj] = (BANK_ROW_WORDS_LOG2+1)'(BANK_ROW_WORDS_LOG2'(pf_rs_row_off[jj]) ^ lane_key);
            end

            `RUNTIME_ASSERT (~(pf_req && pf_resident) || (swizzled_r == req_desc_b[TCU_SMEM_DESC_SWZ_BIT]),
                ("%s: a B block fetched in the other layout than descriptor 0x%0h", INSTANCE_ID, req_desc_b[31:0]))
        end else begin : g_pf_linear
            assign pf_rq_blk_last = (pf_rq_ctr_next == KM_CTR_W'(TCU_TC_N));
            assign pf_rs_blk_last = (pf_rs_ctr_next == KM_CTR_W'(TCU_TC_N));
            assign pf_rs_row      = pf_rs_in;
            for (genvar jj = 0; jj < TCU_TC_N; ++jj) begin : g_lane
                assign pf_lane[jj] = (BANK_ROW_WORDS_LOG2+1)'(pf_rs_row_off[jj] & KM_OFF_W'(BANK_ROW_WORDS - 1));
            end
        end
        always_comb begin
            for (int jj = 0; jj < TCU_TC_N; ++jj) begin
                for (int x = 0; x < TCU_WG_FEDP_K; ++x) begin
                    // before the column permutation, which moves whole slices
                    pf_rot_ok[jj][x] = (int'((BANK_ROW_WORDS_LOG2+1)'(pf_rs_row_off[jj] & KM_OFF_W'(BANK_ROW_WORDS - 1))) + x < BANK_ROW_WORDS);
                    pf_rot[jj][x]    = '0;
                    for (int i = x; i < BANK_ROW_WORDS; ++i) begin
                        if (int'(pf_lane[jj]) == i - x) begin
                            pf_rot[jj][x] = tcu_lmem_if.rsp_data.data[i * 32 +: 32];
                        end
                    end
                end
            end
        end
        wire [BUF_OFF_W:0] pf_b_off;
        if (LG_B_SUB_BLOCKS > 0) begin : g_b_off
            assign pf_b_off = (BUF_OFF_W+1)'(pf_rs_n_r[LG_B_SUB_BLOCKS-1:0]) << LG_B_BLOCK_WORDS;
        end else begin : g_b_off_zero
            assign pf_b_off = '0;
        end
        logic [B_BUF_WORDS*32-1:0] pf_wdata;
        logic [B_BUF_WORDS-1:0]    pf_wren;
        always_comb begin
            for (int w = 0; w < B_BUF_WORDS; ++w) begin
                automatic int sb = w / B_BLOCK_WORDS;
                automatic int jj = (w % B_BLOCK_WORDS) / TCU_WG_FEDP_K;
                automatic int k  = w % TCU_WG_FEDP_K;
                pf_wren[w] = pf_rot_ok[jj][k] && (int'(pf_b_off) == sb * B_BLOCK_WORDS) && pf_rs_row[jj];
                pf_wdata[w * 32 +: 32] = pf_rot[jj][k];
            end
        end

        wire [PF_SLOTS-1:0][B_BUF_WORDS-1:0][31:0] pf_slot_rdata;
        logic [PF_SLOTS-1:0] pf_hit;
        for (genvar sl = 0; sl < PF_SLOTS; ++sl) begin : g_slots
            VX_dp_ram #(
                .DATAW   (B_BUF_WORDS * 32),
                .SIZE    (1),
                .WRENW   (B_BUF_WORDS),
                .LUTRAM  (1),
                .OUT_REG (0),
                .RDW_MODE("W")
            ) slot_ram (
                .clk   (clk),
                .reset (reset),
                .read  (1'b1),
                .write (pf_rsp && (pf_rs_slot_r == PF_SW'(sl))),
                .wren  (pf_wren),
                .waddr (1'b0),
                .wdata (pf_wdata),
                .raddr (1'b0),
                .rdata (pf_slot_rdata[sl])
            );
            assign pf_hit[sl] = pf_valid_r[sl] && (pf_tag_r[sl] == req_step_n);
        end
        if (KM_KEY_OFF_W != 0) begin : g_key
            assign pf_km_key = {pf_ldm_r, KM_KEY_OFF_W'({pf_row_base_r, pf_inrow_r})};
        end else begin : g_no_key
            assign pf_km_key = '0;
        end
        assign pf_resident = pf_live_r && !pf_start && (|pf_hit)
                          && (pf_row_base_r == desc_b_row_base) && (pf_ldm_r == desc_b_ldm_words)
                          && (pf_inrow_r == desc_b_inrow);
        logic [B_BUF_WORDS-1:0][31:0] pf_rdata_mux;
        always_comb begin
            pf_rdata_mux = '0;
            for (int sl = 0; sl < PF_SLOTS; ++sl) begin
                if (pf_hit[sl]) begin
                    pf_rdata_mux |= pf_slot_rdata[sl];
                end
            end
        end
        assign pf_rdata = pf_rdata_mux;

        `RUNTIME_ASSERT (~(pf_rsp && in_fetch), ("%s B responses of both fetchers in flight", INSTANCE_ID))
        `RUNTIME_ASSERT (~(pf_start && (pf_inflight_r != '0)),
            ("%s tensor op starts with B reads of the op before it in flight", INSTANCE_ID))
        `RUNTIME_ASSERT (~(can_issue && pf_rq_valid), ("%s both B fetchers request", INSTANCE_ID))
    `ifndef SYNTHESIS
        logic pf_row_spill;
        always_comb begin
            pf_row_spill = 1'b0;
            for (int jj = 0; jj < TCU_TC_N; ++jj) begin
                if (pf_rsp && pf_rs_row[jj] && !pf_rot_ok[jj][TCU_WG_FEDP_K - 1]) begin
                    pf_row_spill = 1'b1;
                end
            end
        end
        `RUNTIME_ASSERT (~pf_row_spill,
            ("%s K-major B row straddles an LMEM bank row (misaligned descriptor)", INSTANCE_ID))
    `endif
    end else begin : g_pf_off
        assign pf_km_key   = '0;
        assign pf_rsp      = 1'b0;
        assign pf_resident = 1'b0;
        assign pf_rq_valid = 1'b0;
        assign pf_rq_addr  = '0;
        assign pf_rdata    = '0;
        `UNUSED_VAR (pf_rdata)
        `UNUSED_VAR (req_pf_n)
    end


    if (SWZ_COLS > 1) begin : g_swizzle_check
        `RUNTIME_ASSERT (~(req_valid && req_desc_b[TCU_SMEM_DESC_SWZ_BIT])
                       || (~req_is_sparse && tcu_swizzle_legal(req_desc_b[31:0])),
            ("%t: *** %s: B descriptor 0x%0h cannot be swizzled", $time, INSTANCE_ID, req_desc_b[31:0]))
    end

    `STATIC_ASSERT (B_KMAJ_SPLIT_SP <= B_BUF_WORDS,
                    ("K-major sparse candidate lanes exceed the two B storage slots"))
`ifndef SYNTHESIS
    logic km_sp_row_spill;
    always_comb begin
        km_sp_row_spill = 1'b0;
        for (int jj = 0; jj < TCU_TC_N; ++jj) begin
            if (UMMA_EN && rsp_cur && in_fetch_a && slot_rm && slot_is_sparse_r
             && km_row_in_rsp[jj]
             && (int'(km_lane[jj]) + 2 * TCU_WG_SP_K_WORDS
                 > (NUM_BANKS * XLEN_RATIO)))
                km_sp_row_spill = 1'b1;
        end
    end
    `RUNTIME_ASSERT (~km_sp_row_spill,
        ("%s K-major sparse B row straddles an LMEM bank row (misaligned descriptor)", INSTANCE_ID))
`endif

    // -----------------------------------------------------------------------
    // Performance counters
    // -----------------------------------------------------------------------

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] stall_ctr_r;
    reg [PERF_CTR_BITS-1:0] hits_ctr_r;
    reg [PERF_CTR_BITS-1:0] reads_ctr_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            stall_ctr_r <= '0;
            hits_ctr_r  <= '0;
            reads_ctr_r <= '0;
        end else begin
            // Stall: a request is pending and the resident bank-row doesn't match.
            if (req_valid && !bbuf_ready)
                stall_ctr_r <= stall_ctr_r + PERF_CTR_BITS'(1);
            // Hit: a request is pending and the resident bank-row already serves
            // it (no LMEM refill triggered). Counts cycles of bbuf reuse — a
            // direct measure of CTA-internal B-tile sharing across warps.
            if (req_valid && bank_row_resident)
                hits_ctr_r <= hits_ctr_r + PERF_CTR_BITS'(1);
            if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready)
                reads_ctr_r <= reads_ctr_r + PERF_CTR_BITS'(1);
        end
    end
    assign bbuf_stalls     = stall_ctr_r;
    assign bbuf_cache_hits = hits_ctr_r;
    assign lmem_reads      = reads_ctr_r;
`endif

    // -----------------------------------------------------------------------
    // Debug trace
    // -----------------------------------------------------------------------

`ifdef DBG_TRACE_TCU
    always @(posedge clk) begin
        if (!reset) begin
            if (alloc_en)
                `TRACE(3, ("%t: %s bbuf: alloc desc_b=0x%0h sparse=%0d step_k=%0d step_n=%0d addr_a=0x%0h addr_b=0x%0h sub_half=%0d\n",
                    $time, INSTANCE_ID, req_desc_b, req_is_sparse, req_step_k, req_step_n,
                    fetch_addr_a, fetch_addr_b_sparse, dense_sub_half))
            if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready)
                `TRACE(3, ("%t: %s bbuf: rd_req addr=0x%0h\n",
                    $time, INSTANCE_ID, tcu_lmem_if.req_data.addr))
            if (tcu_lmem_if.rsp_valid)
                `TRACE(3, ("%t: %s bbuf: rd_rsp\n", $time, INSTANCE_ID))
            if (last_rsp)
                `TRACE(3, ("%t: %s bbuf: bank-row READY\n", $time, INSTANCE_ID))
        end
    end
`endif

`ifdef SIMULATION
    // A K-major hit carries the full descriptor of the row's fetch.
    if (KM_KEY_OFF_W != 0) begin : g_km_key_check
        reg [31:0] fetch_desc_b_r;
        always @(posedge clk) begin
            if ((fsm_state_r == S_IDLE) && alloc_en) begin
                fetch_desc_b_r <= req_desc_b[31:0];
            end
        end
        `RUNTIME_ASSERT (~(req_valid && !pf_req && req_wants_kmajor && bank_row_resident
                         && (req_desc_b[31:0] != fetch_desc_b_r)),
            ("%t: *** %s: K-major B hit with descriptor 0x%0h on a row fetched for 0x%0h", $time, INSTANCE_ID,
             req_desc_b[31:0], fetch_desc_b_r))
    end
`endif

    // A block-major B operand must start an LMEM bank row: the fetch drops the
    // offset inside the row.
    `RUNTIME_ASSERT (~(req_valid && req_desc_b[TCU_SMEM_DESC_SWZ_BIT]) || `VX_CFG_TCU_SWIZZLE_ENABLED,
        ("%t: *** %s: swizzled B descriptor 0x%0h without the swizzle extension", $time, INSTANCE_ID, req_desc_b[31:0]))

    `RUNTIME_ASSERT (~(req_valid && ~req_wants_kmajor
                     && (req_desc_b[BANK_ROW_WORDS_LOG2+1:0] != '0)),
        ("%t: *** %s: block-major B base 0x%0h is not bank-row aligned", $time, INSTANCE_ID,
         req_desc_b[TCU_SMEM_DESC_OFF_BITS-1:0]))

endmodule

`endif // VX_CFG_TCU_WGMMA_ENABLE
