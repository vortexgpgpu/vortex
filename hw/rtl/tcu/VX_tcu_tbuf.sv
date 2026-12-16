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
// TB-level WGMMA tile-buffer subsystem.
//
// Owns the entire tile-buffer + LMEM-port surface for a single TCU:
//   - BLOCK_SIZE × VX_tcu_abuf  (per-block A buffers, k-stripe storage)
//   - 1        × VX_tcu_bbuf   (TB-shared B buffer, 2-slot for sparse)
//   - 1        × VX_mem_bus_arb    (LMEM masters → 1 LMEM port)
//
// LMEM master count: BLOCK_SIZE (abufs) + 1 (bbuf).
//
// With VX_CFG_TCU_STREAM_ENABLE, the streaming tile buffers sit beside them:
//   - 1        × VX_tcu_bbuf_stream (shared B ring, a read port per block)
//   - BLOCK_SIZE × VX_tcu_abuf_stream
// An async WGMMA uop whose A (or B) operand streams (tcu_stream_ok) takes it
// from the streaming buffer; sync WGMMA and the other operands keep the
// buffers above. The streaming masters follow on the port arbiter: stream B,
// then stream A. The blocks' stream A buffers compete on their slots' keys
// (current turn first, then stripe; ties to the lower block): the blocks fire
// together, so all their first stripes of a turn go before any second. Each block's next WGMMA, which the streaming buffers
// prefetch, is the guess from its last two WGMMAs while its batch is open
// (next = current + stride, learned within the turn), else the turn's first
// WGMMA from its WG_ARRIVE descriptors (VX_tcu_turn).
//
// Sparse metadata: a sync sparse WGMMA's is preloaded into the metadata SRAM
// by TCU_LD. An async sparse WGMMA streams both operands, and its A slots
// fetch its metadata with its A tile (VX_tcu_abuf_stream).
//
// Inputs are Q-replicated execute-side observations (one per block).
// Outputs are Q-replicated operand buses; rs2 (B) is broadcast since the
// bbuf serves all Q tcu_cores from one shared storage.
//
// Lock-step Q invariant: all Q blocks dispatch the same uop in the same
// cycle, so any active block's (desc_b, step_k, step_n, cd_nregs) is
// representative for the TB.
//

module VX_tcu_tbuf import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID     = "",
    parameter         NUM_BANKS       = 4,
    parameter         BANK_ADDR_WIDTH = 12,
    parameter         BLOCK_SIZE      = `VX_CFG_NUM_TCU_BLOCKS
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] tbuf_stalls,
    output wire [PERF_CTR_BITS-1:0] tbuf_cache_hits,
    output wire [PERF_CTR_BITS-1:0] lmem_reads,
`endif

    // Per-block uop observation (sized BLOCK_SIZE; req.valid pre-gated to WGMMA)
    input  tcu_tbuf_req_t [BLOCK_SIZE-1:0]                              req,

`ifdef VX_CFG_TCU_STREAM_ENABLE
    // Each block's turn epoch, the async WGMMAs it starts, and the turn's prefetch.
    input  wire [BLOCK_SIZE-1:0][TCU_STREAM_TE_W-1:0]                   stream_te,
    input  wire [BLOCK_SIZE-1:0]                                        stream_first_fire,
    input  tcu_prefetch_t [BLOCK_SIZE-1:0]                              prefetch,
`endif

    // Single LMEM master out (post-arb)
    VX_mem_bus_if.master                                                tcu_lmem_if,

    // Per-block operand outputs (rs2 is broadcast — bbuf is shared)
    output wire [BLOCK_SIZE-1:0][TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] tbuf_rs1_data,
    output wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]tbuf_rs2_data,
    output wire [BLOCK_SIZE-1:0]                                        tbuf_ready
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam BBUF_IDX         = BLOCK_SIZE;
`ifdef VX_CFG_TCU_STREAM_ENABLE
    localparam SBBUF_IDX        = BLOCK_SIZE + 1;
    localparam SABUF_IDX        = BLOCK_SIZE + 2;
    localparam NUM_LMEM_MASTERS = 2 * BLOCK_SIZE + 2;
`else
    localparam NUM_LMEM_MASTERS = BLOCK_SIZE + 1;
`endif
    `STATIC_ASSERT (NUM_LMEM_MASTERS == TCU_LMEM_NUM_MASTERS, ("VX_tcu_tbuf: LMEM master count"))

    // Which blocks' uops take each operand from the streaming buffers.
    wire [BLOCK_SIZE-1:0] sa_use;
    wire [BLOCK_SIZE-1:0] sb_use;
`ifdef VX_CFG_TCU_STREAM_ENABLE
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_use
        wire async_uop = req[b].valid && req[b].is_async
                    `ifndef TCU_SP_STREAM_ENABLE
                      `ifdef VX_CFG_TCU_SPARSE_ENABLE
                         && !req[b].is_sparse
                      `endif
                    `endif
                         ;
        assign sa_use[b] = async_uop && req[b].a_is_smem && req[b].sa_ok;
        assign sb_use[b] = async_uop && req[b].sb_ok;
    `ifdef TCU_SP_STREAM_ENABLE
        `RUNTIME_ASSERT (~(req[b].valid && req[b].is_async && req[b].is_sparse && ~(sa_use[b] && sb_use[b])),
            ("%t: *** %s block %0d: an async sparse WGMMA needs A and B in the 128-byte swizzle, A rows 128 and B rows 256 bytes apart (#%0d)",
                $time, INSTANCE_ID, b, req[b].uuid))
    `endif
    end
`else
    assign sa_use = '0;
    assign sb_use = '0;
`endif

    // -----------------------------------------------------------------------
    // LMEM master fan-in interface array (BLOCK_SIZE abufs + 1 bbuf)
    // -----------------------------------------------------------------------

    VX_mem_bus_if #(
        .DATA_SIZE  (NUM_BANKS * (`VX_CFG_XLEN / 8)),
        .TAG_WIDTH  (TCU_LMEM_BLK_TAG_W),
        .ATTR_WIDTH (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH (BANK_ADDR_WIDTH)
    ) lmem_masters[NUM_LMEM_MASTERS]();

    // -----------------------------------------------------------------------
    // Per-block abufs
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0][TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] abuf_rs1_data_w;
    wire [BLOCK_SIZE-1:0]                                      abuf_ready_w;

`ifdef PERF_ENABLE
    wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0] abuf_stalls_w;
    wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0] abuf_lmem_reads_w;
`endif

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_abufs
        VX_tcu_abuf #(
            .INSTANCE_ID    (`SFORMATF(("%s-abuf%0d", INSTANCE_ID, b))),
            .NUM_BANKS      (NUM_BANKS),
            .BANK_ADDR_WIDTH(BANK_ADDR_WIDTH)
        ) abuf (
            .clk            (clk),
            .reset          (reset),
        `ifdef PERF_ENABLE
            .abuf_stalls    (abuf_stalls_w[b]),
            .lmem_reads     (abuf_lmem_reads_w[b]),
        `endif
            .req_wid        (req[b].wid),
            .req_valid      (req[b].valid && !sa_use[b]),
            .req_setup      (req[b].setup_fire),
            .req_step_m     (req[b].step_m),
            .req_step_n     (req[b].step_n),
            .req_step_k     (req[b].step_k),
            .req_desc_a     (req[b].desc_a),
            .req_a_is_smem  (req[b].a_is_smem),
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            .req_is_sparse  (req[b].is_sparse),
        `else
            .req_is_sparse  (1'b0),
        `endif
            .req_uuid       (req[b].uuid),
            .tcu_lmem_if    (lmem_masters[b]),
            .abuf_ready     (abuf_ready_w[b]),
            .abuf_rs1_data  (abuf_rs1_data_w[b])
        );
    end

    // -----------------------------------------------------------------------
    // TB-shared bbuf — first-active-block representative.
    //
    // All active blocks in a warpgroup carry identical (desc_b, step_k,
    // step_n, cd_nregs), so the lowest-indexed active block (selected via
    // priority encoder) is a valid representative for the shared bbuf input.
    // -----------------------------------------------------------------------

    wire                                              bbuf_ready_w;
    wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]     bbuf_rs2_data_w;

`ifdef PERF_ENABLE
    wire [PERF_CTR_BITS-1:0] bbuf_stalls_w;
    wire [PERF_CTR_BITS-1:0] bbuf_cache_hits_w;
    wire [PERF_CTR_BITS-1:0] bbuf_lmem_reads_w;
`endif

    wire                          bbuf_req_valid;
    wire                          bbuf_req_setup;
    wire                          bbuf_req_is_first_uop;
    wire                          bbuf_req_is_last_uop;
    wire                          bbuf_req_is_sparse;
    wire [3:0]                    bbuf_req_step_m;
    wire [3:0]                    bbuf_req_step_k;
    wire [3:0]                    bbuf_req_step_n;
    wire [1:0]                    bbuf_req_cd_nregs;
    wire [NCTA_WIDTH-1:0]         bbuf_req_cta_id;
    wire [`VX_CFG_XLEN-1:0]       bbuf_req_desc_b;
    wire [UUID_WIDTH-1:0]         bbuf_req_uuid;

    if (BLOCK_SIZE == 1) begin : g_bbuf_inputs_n1
        assign bbuf_req_uuid         = req[0].uuid;
        assign bbuf_req_valid        = req[0].valid && !sb_use[0];
        assign bbuf_req_setup        = req[0].setup_fire;
        assign bbuf_req_is_first_uop = req[0].is_first_uop;
        assign bbuf_req_is_last_uop  = req[0].is_last_uop;
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        assign bbuf_req_is_sparse    = req[0].is_sparse;
    `else
        assign bbuf_req_is_sparse    = 1'b0;
    `endif
        assign bbuf_req_step_m       = req[0].step_m;
        assign bbuf_req_step_k       = req[0].step_k;
        assign bbuf_req_step_n       = req[0].step_n;
        assign bbuf_req_cd_nregs     = req[0].cd_nregs;
        assign bbuf_req_cta_id       = req[0].cta_id;
        assign bbuf_req_desc_b       = req[0].desc_b;
    end else begin : g_bbuf_inputs_pe
        wire [BLOCK_SIZE-1:0] req_valid_v;
        wire [BLOCK_SIZE-1:0] req_setup_v;
        for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_req_valid_v
            assign req_valid_v[b] = req[b].valid && !sb_use[b];
            assign req_setup_v[b] = req[b].setup_fire;
        end

        wire [BLOCK_SIZE-1:0] bbuf_sel_oh;
        wire                  bbuf_sel_valid;
        VX_priority_encoder #(
            .N (BLOCK_SIZE)
        ) bbuf_rep_pe (
            .data_in    (req_valid_v),
            .onehot_out (bbuf_sel_oh),
            `UNUSED_PIN (index_out),
            .valid_out  (bbuf_sel_valid)
        );

        // OR-mux: under lock-step all active inputs match, so OR-ing the
        // masked values is equivalent to selecting via the one-hot index.
        logic              sel_is_first_uop;
        logic              sel_is_last_uop;
        logic              sel_is_sparse;
        logic [3:0]        sel_step_m;
        logic [3:0]        sel_step_k;
        logic [3:0]        sel_step_n;
        logic [1:0]        sel_cd_nregs;
        logic [NCTA_WIDTH-1:0] sel_cta_id;
        logic [`VX_CFG_XLEN-1:0]  sel_desc_b;
        logic [UUID_WIDTH-1:0]    sel_uuid;
        always_comb begin
            sel_is_first_uop = 1'b0;
            sel_is_last_uop  = 1'b0;
            sel_is_sparse    = 1'b0;
            sel_step_m       = '0;
            sel_step_k       = '0;
            sel_step_n       = '0;
            sel_cd_nregs     = '0;
            sel_cta_id       = '0;
            sel_desc_b       = '0;
            sel_uuid         = '0;
            for (int b = 0; b < BLOCK_SIZE; ++b) begin
                if (bbuf_sel_oh[b]) begin
                    sel_is_first_uop = req[b].is_first_uop;
                    sel_is_last_uop  = req[b].is_last_uop;
                `ifdef VX_CFG_TCU_SPARSE_ENABLE
                    sel_is_sparse = req[b].is_sparse;
                `endif
                    sel_step_m   = req[b].step_m;
                    sel_step_k   = req[b].step_k;
                    sel_step_n   = req[b].step_n;
                    sel_cd_nregs = req[b].cd_nregs;
                    sel_cta_id   = req[b].cta_id;
                    sel_desc_b   = req[b].desc_b;
                    sel_uuid     = req[b].uuid;
                end
            end
        end

        assign bbuf_req_uuid         = sel_uuid;
        assign bbuf_req_valid        = bbuf_sel_valid;
        assign bbuf_req_setup        = |req_setup_v;
        assign bbuf_req_is_first_uop = sel_is_first_uop;
        assign bbuf_req_is_last_uop  = sel_is_last_uop;
        assign bbuf_req_is_sparse    = sel_is_sparse;
        assign bbuf_req_step_m       = sel_step_m;
        assign bbuf_req_step_k       = sel_step_k;
        assign bbuf_req_step_n       = sel_step_n;
        assign bbuf_req_cd_nregs     = sel_cd_nregs;
        assign bbuf_req_cta_id       = sel_cta_id;
        assign bbuf_req_desc_b       = sel_desc_b;
    end

    VX_tcu_bbuf #(
        .INSTANCE_ID    (`SFORMATF(("%s-bbuf", INSTANCE_ID))),
        .NUM_BANKS      (NUM_BANKS),
        .BANK_ADDR_WIDTH(BANK_ADDR_WIDTH)
    ) bbuf (
        .clk              (clk),
        .reset            (reset),
    `ifdef PERF_ENABLE
        .bbuf_stalls      (bbuf_stalls_w),
        .bbuf_cache_hits  (bbuf_cache_hits_w),
        .lmem_reads       (bbuf_lmem_reads_w),
    `endif
        .req_valid        (bbuf_req_valid),
        .req_setup        (bbuf_req_setup),
        .req_is_first_uop (bbuf_req_is_first_uop),
        .req_is_last_uop  (bbuf_req_is_last_uop),
        .req_is_sparse    (bbuf_req_is_sparse),
        .req_step_m       (bbuf_req_step_m),
        .req_step_k       (bbuf_req_step_k),
        .req_step_n       (bbuf_req_step_n),
        .req_cd_nregs     (bbuf_req_cd_nregs),
        .req_cta_id       (bbuf_req_cta_id),
        .req_desc_b       (bbuf_req_desc_b),
        .req_uuid         (bbuf_req_uuid),
        .tcu_lmem_if      (lmem_masters[BBUF_IDX]),
        .bbuf_ready       (bbuf_ready_w),
        .bbuf_rs2_data    (bbuf_rs2_data_w)
    );

    // -----------------------------------------------------------------------
    // Streaming tile buffers
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0]                                            sa_ready_w;
    wire [BLOCK_SIZE-1:0][TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0]  sa_rs1_data_w;
    wire [BLOCK_SIZE-1:0]                                            sb_ready_w;
    wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]    sb_rs2_data_w;
`ifdef PERF_ENABLE
    wire [PERF_CTR_BITS-1:0] stream_stalls_w;
    wire [PERF_CTR_BITS-1:0] stream_reads_w;
`endif

`ifdef VX_CFG_TCU_STREAM_ENABLE
    // Each block's next WGMMA: within a turn whose batch is still open, its
    // current descriptors plus the stride between its last two WGMMAs; else
    // the turn's first WGMMA. A guess that misses only costs reads: its slots
    // never match.
    localparam TE_W = TCU_STREAM_TE_W;

    logic [BLOCK_SIZE-1:0]             tg_valid;
    logic [BLOCK_SIZE-1:0][TE_W-1:0]   tg_te;
    logic [BLOCK_SIZE-1:0][31:0]       tg_desc_a;
    logic [BLOCK_SIZE-1:0][31:0]       tg_desc_b;
    logic [BLOCK_SIZE-1:0][1:0]        tg_cdn;
    logic [BLOCK_SIZE-1:0]             tg_sp;
    logic [BLOCK_SIZE-1:0][TCU_SMEM_DESC_OFF_BITS-1:0] tg_meta;
    logic [BLOCK_SIZE-1:0][3:0]        tg_rw;

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_pred
        logic            open_r;      // the block's WGMMA at its head is counted
        logic            have_r;
        logic            stride_ok_r;
        logic            commit_r;
        logic [TE_W-1:0] te_r;
        logic [31:0]     desc_a_r, desc_b_r;
        logic [31:0]     stride_a_r, stride_b_r;
        // the guess desc + stride, summed as the two are learnt so that no
        // adder sits on the prefetch target
        logic [31:0]     guess_a_r, guess_b_r;
        logic [1:0]      cdn_r;
        // a sparse WGMMA's, the next one's metadata offset and words per step_m
        logic            sp_r;
        logic [TCU_SMEM_DESC_OFF_BITS-1:0] meta_r;
        logic [3:0]      rw_r;

        wire learn = req[b].valid && req[b].is_async && req[b].is_first_uop && !open_r
            `ifndef TCU_SP_STREAM_ENABLE
              `ifdef VX_CFG_TCU_SPARSE_ENABLE
                  && !req[b].is_sparse
              `endif
            `endif
                  ;
        wire        restride   = have_r && (te_r == stream_te[b]);
        wire [31:0] stride_a_n = restride ? (req[b].desc_a[31:0] - desc_a_r) : stride_a_r;
        wire [31:0] stride_b_n = restride ? (req[b].desc_b[31:0] - desc_b_r) : stride_b_r;
        always_ff @(posedge clk) begin
            if (reset) begin
                open_r      <= 1'b0;
                have_r      <= 1'b0;
                stride_ok_r <= 1'b0;
                cdn_r       <= '0;
                sp_r        <= 1'b0;
                meta_r      <= '0;
                rw_r        <= '0;
            end else begin
                if (learn) begin
                    if (restride) begin
                        stride_ok_r <= 1'b1;
                    end
                    stride_a_r <= stride_a_n;
                    stride_b_r <= stride_b_n;
                    guess_a_r  <= req[b].desc_a[31:0] + stride_a_n;
                    guess_b_r  <= req[b].desc_b[31:0] + stride_b_n;
                    have_r   <= 1'b1;
                    open_r   <= 1'b1;
                    te_r     <= stream_te[b];
                    desc_a_r <= req[b].desc_a[31:0];
                    desc_b_r <= req[b].desc_b[31:0];
                    cdn_r    <= req[b].cd_nregs;
                    commit_r <= req[b].commit;
                `ifdef TCU_SP_STREAM_ENABLE
                    sp_r     <= req[b].is_sparse;
                    meta_r   <= req[b].is_sparse
                              ? (req[b].meta + TCU_SMEM_DESC_OFF_BITS'(32'(TCU_WG_M_STEPS) * 32'(req[b].meta_rw) * 4))
                              : '0;
                    rw_r     <= req[b].meta_rw;
                `endif
                end
                if (stream_first_fire[b]) begin
                    open_r <= 1'b0;
                end
            end
        end

        wire guess = have_r && (te_r == stream_te[b]) && !commit_r && stride_ok_r;
        assign tg_valid[b]  = guess || prefetch[b].valid;
        assign tg_te[b]     = guess ? te_r : prefetch[b].te;
        assign tg_desc_a[b] = guess ? guess_a_r : prefetch[b].desc_a;
        assign tg_desc_b[b] = guess ? guess_b_r : prefetch[b].desc_b;
        assign tg_cdn[b]    = cdn_r;
        assign tg_sp[b]     = sp_r;
        assign tg_rw[b]     = rw_r;
    `ifdef TCU_SP_STREAM_ENABLE
        assign tg_meta[b]   = !sp_r ? '0 : (guess ? meta_r : prefetch[b].meta);
    `else
        assign tg_meta[b]   = '0;
        `UNUSED_VAR (meta_r)
    `endif
    end
`ifndef TCU_SP_STREAM_ENABLE
    `UNUSED_VAR ({tg_sp, tg_meta, tg_rw})
`endif

`ifdef PERF_ENABLE
    wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0] sa_stalls_w;
    wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0] sa_reads_w;
`endif
    // Stream A port competition: a slot waits while another block's slot with
    // reads left has a lower key, or the same key in a lower block.
    wire  [BLOCK_SIZE-1:0][TCU_STREAM_ASLOTS-1:0]      sk_pend;
    wire  [BLOCK_SIZE-1:0][TCU_STREAM_ASLOTS-1:0][4:0] sk_key;
    logic [BLOCK_SIZE-1:0][TCU_STREAM_ASLOTS-1:0]      sk_hold;
    always_comb begin
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            for (int i = 0; i < TCU_STREAM_ASLOTS; ++i) begin
                sk_hold[b][i] = 1'b0;
                for (int o = 0; o < BLOCK_SIZE; ++o) begin
                    for (int j = 0; j < TCU_STREAM_ASLOTS; ++j) begin
                        if ((o != b) && sk_pend[o][j]
                         && ((sk_key[o][j] < sk_key[b][i]) || ((sk_key[o][j] == sk_key[b][i]) && (o < b)))) begin
                            sk_hold[b][i] = 1'b1;
                        end
                    end
                end
            end
        end
    end

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_sabufs
        VX_tcu_abuf_stream #(
            .INSTANCE_ID    (`SFORMATF(("%s-sabuf%0d", INSTANCE_ID, b))),
            .NUM_BANKS      (NUM_BANKS),
            .BANK_ADDR_WIDTH(BANK_ADDR_WIDTH)
        ) sabuf (
            .clk         (clk),
            .reset       (reset),
        `ifdef PERF_ENABLE
            .abuf_stalls (sa_stalls_w[b]),
            .lmem_reads  (sa_reads_w[b]),
        `endif
            .te          (stream_te[b]),
            .req_valid   (sa_use[b]),
            .req_off     (req[b].desc_a[TCU_SMEM_DESC_OFF_BITS-1:0]),
            .req_step_m  (req[b].step_m),
            .req_step_k  (req[b].step_k),
            .req_uuid    (req[b].uuid),
        `ifdef TCU_SP_STREAM_ENABLE
            .req_sp      (req[b].is_sparse),
            .req_meta    (req[b].meta),
            .req_rw      (req[b].meta_rw),
            .tg_valid    (tg_valid[b] && tcu_stream_ok(tg_desc_a[b])
                       && (!tg_sp[b] || tcu_stream_ok_sp_b(tg_desc_b[b]))),
            .tg_sp       (tg_sp[b]),
            .tg_meta     (tg_meta[b]),
            .tg_rw       (tg_rw[b]),
        `else
            .tg_valid    (tg_valid[b] && tcu_stream_ok(tg_desc_a[b])),
        `endif
            .tg_te       (tg_te[b]),
            .tg_off      (tg_desc_a[b][TCU_SMEM_DESC_OFF_BITS-1:0]),
            .sk_pend     (sk_pend[b]),
            .sk_key      (sk_key[b]),
            .sk_hold     (sk_hold[b]),
            .tcu_lmem_if (lmem_masters[SABUF_IDX + b]),
            .abuf_ready  (sa_ready_w[b]),
            .abuf_rs1_data (sa_rs1_data_w[b])
        );
    end

    // The shared ring prefetches the next WGMMA of the lowest block that has one.
    logic              sb_tg_valid;
    logic [TE_W-1:0]   sb_tg_te;
    logic [31:0]       sb_tg_desc;
    logic [1:0]        sb_tg_cdn;
    logic              sb_tg_sp;
    logic [31:0]       sb_tg_desc_a;
    always_comb begin
        sb_tg_valid  = 1'b0;
        sb_tg_te     = '0;
        sb_tg_desc   = '0;
        sb_tg_cdn    = '0;
        sb_tg_sp     = 1'b0;
        sb_tg_desc_a = '0;
        for (int b = BLOCK_SIZE-1; b >= 0; --b) begin
            if (tg_valid[b]) begin
                sb_tg_valid  = 1'b1;
                sb_tg_te     = tg_te[b];
                sb_tg_desc   = tg_desc_b[b];
                sb_tg_cdn    = tg_cdn[b];
                sb_tg_sp     = tg_sp[b];
                sb_tg_desc_a = tg_desc_a[b];
            end
        end
    end

    wire [BLOCK_SIZE-1:0][TCU_SMEM_DESC_OFF_BITS-1:0] sb_req_off;
    wire [BLOCK_SIZE-1:0][1:0]                        sb_req_cdn;
    wire [BLOCK_SIZE-1:0][3:0]                        sb_req_step_k;
    wire [BLOCK_SIZE-1:0][3:0]                        sb_req_step_n;
    wire [BLOCK_SIZE-1:0]                             sb_req_sp;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_sb_req
    `ifdef TCU_SP_STREAM_ENABLE
        assign sb_req_sp[b]     = req[b].is_sparse;
    `else
        assign sb_req_sp[b]     = 1'b0;
    `endif
        assign sb_req_off[b]    = req[b].desc_b[TCU_SMEM_DESC_OFF_BITS-1:0];
        assign sb_req_cdn[b]    = req[b].cd_nregs;
        assign sb_req_step_k[b] = req[b].step_k;
        assign sb_req_step_n[b] = req[b].step_n;
    end

`ifndef TCU_SP_STREAM_ENABLE
    `UNUSED_VAR ({sb_req_sp, sb_tg_sp, sb_tg_desc_a})
`endif

    VX_tcu_bbuf_stream #(
        .INSTANCE_ID    (`SFORMATF(("%s-sbbuf", INSTANCE_ID))),
        .NUM_BANKS      (NUM_BANKS),
        .BANK_ADDR_WIDTH(BANK_ADDR_WIDTH),
        .BLOCK_SIZE     (BLOCK_SIZE)
    ) sbbuf (
        .clk          (clk),
        .reset        (reset),
    `ifdef PERF_ENABLE
        .bbuf_stalls  (stream_stalls_w),
        .lmem_reads   (stream_reads_w),
    `endif
        .te           (stream_te),
        .req_valid    (sb_use),
        .req_off      (sb_req_off),
        .req_cd_nregs (sb_req_cdn),
        .req_step_k   (sb_req_step_k),
        .req_step_n   (sb_req_step_n),
        .req_uuid     (bbuf_req_uuid),
    `ifdef TCU_SP_STREAM_ENABLE
        .req_sp       (sb_req_sp),
        .tg_valid     (sb_tg_valid && (sb_tg_sp ? (tcu_stream_ok_sp_b(sb_tg_desc) && tcu_stream_ok(sb_tg_desc_a))
                                                : tcu_stream_ok(sb_tg_desc))),
        .tg_sp        (sb_tg_sp),
    `else
        .tg_valid     (sb_tg_valid && tcu_stream_ok(sb_tg_desc)),
    `endif
        .tg_te        (sb_tg_te),
        .tg_off       (sb_tg_desc[TCU_SMEM_DESC_OFF_BITS-1:0]),
        .tg_cd_nregs  (sb_tg_cdn),
        .tcu_lmem_if  (lmem_masters[SBBUF_IDX]),
        .bbuf_ready   (sb_ready_w),
        .bbuf_rs2_data(sb_rs2_data_w)
    );
`else
    assign sa_ready_w    = '0;
    assign sa_rs1_data_w = '0;
    assign sb_ready_w    = '0;
    assign sb_rs2_data_w = '0;
`ifdef PERF_ENABLE
    assign stream_stalls_w = '0;
    assign stream_reads_w  = '0;
`endif
`endif

    // -----------------------------------------------------------------------
    // LMEM port arbitration (NUM_LMEM_MASTERS → 1)
    // -----------------------------------------------------------------------

    VX_mem_bus_if #(
        .DATA_SIZE  (NUM_BANKS * (`VX_CFG_XLEN / 8)),
        .TAG_WIDTH  (TCU_LMEM_TAG_W),
        .ATTR_WIDTH (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH (BANK_ADDR_WIDTH)
    ) lmem_arb_out_if[1]();

    VX_mem_bus_arb #(
        .NUM_INPUTS  (NUM_LMEM_MASTERS),
        .NUM_OUTPUTS (1),
        .DATA_SIZE   (NUM_BANKS * (`VX_CFG_XLEN / 8)),
        .TAG_WIDTH   (TCU_LMEM_BLK_TAG_W),
        .ATTR_WIDTH  (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH  (BANK_ADDR_WIDTH),
        .ARBITER     ("P")
    ) lmem_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (lmem_masters),
        .bus_out_if (lmem_arb_out_if)
    );

    VX_mem_bus_connect tcu_lmem_connect (
        .bus_in_if  (lmem_arb_out_if[0]),
        .bus_out_if (tcu_lmem_if)
    );

    // -----------------------------------------------------------------------
    // Per-block bbuf-key match.
    //
    // Gates tbuf_ready for any block whose (desc_b, step_k, step_n, cd_nregs)
    // key differs from the representative's. Inactive blocks always match.
    // When all active blocks share the key (normal case), the gate is a no-op;
    // otherwise execution serializes.
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0] block_key_match;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_block_match
        wire same_desc_b = (req[b].desc_b[TCU_SMEM_DESC_OFF_BITS-1:0] == bbuf_req_desc_b[TCU_SMEM_DESC_OFF_BITS-1:0]);
        wire same_step_k = (req[b].step_k       == bbuf_req_step_k);
        wire same_step_n = (req[b].step_n       == bbuf_req_step_n);
        wire same_cd_n   = (req[b].cd_nregs     == bbuf_req_cd_nregs);
        // Inactive blocks, and blocks streaming B, always "match" (they don't
        // consume bbuf data). Active blocks must match the representative's key.
        assign block_key_match[b] = !req[b].valid || sb_use[b]
                                  || (same_desc_b && same_step_k && same_step_n && same_cd_n);
    end

    // -----------------------------------------------------------------------
    // Per-block operand outputs.
    //   rs1_data: per-block abuf
    //   rs2_data: broadcast from shared bbuf
    //   ready:    abuf_ready[b] AND bbuf_ready AND key_match[b]
    // -----------------------------------------------------------------------

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_outs
        assign tbuf_rs1_data[b] = sa_use[b] ? sa_rs1_data_w[b] : abuf_rs1_data_w[b];
        assign tbuf_rs2_data[b] = sb_use[b] ? sb_rs2_data_w[b] : bbuf_rs2_data_w;
        assign tbuf_ready[b]    = (sa_use[b] ? sa_ready_w[b] : abuf_ready_w[b])
                               && (sb_use[b] ? sb_ready_w[b] : (bbuf_ready_w && block_key_match[b]));
    end

    // -----------------------------------------------------------------------
    // Performance counters (aggregate)
    // -----------------------------------------------------------------------

`ifdef PERF_ENABLE
    logic [PERF_CTR_BITS-1:0] stalls_sum;
    logic [PERF_CTR_BITS-1:0] reads_sum;
    always_comb begin
        stalls_sum = bbuf_stalls_w + stream_stalls_w;
        reads_sum  = bbuf_lmem_reads_w + stream_reads_w;
        for (int bi = 0; bi < BLOCK_SIZE; bi++) begin
            stalls_sum += abuf_stalls_w[bi];
            reads_sum  += abuf_lmem_reads_w[bi];
        `ifdef VX_CFG_TCU_STREAM_ENABLE
            stalls_sum += sa_stalls_w[bi];
            reads_sum  += sa_reads_w[bi];
        `endif
        end
    end
    assign tbuf_stalls     = stalls_sum;
    assign tbuf_cache_hits = bbuf_cache_hits_w;  // cycles of resident bbuf reuse
    assign lmem_reads      = reads_sum;
`endif

endmodule

`endif // VX_CFG_TCU_WGMMA_ENABLE
