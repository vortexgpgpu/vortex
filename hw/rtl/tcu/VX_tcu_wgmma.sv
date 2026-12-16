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

// WGMMA orchestrator. Owns everything that exists only because WGMMA
// exists: dispatch-IF unpack into tbuf request, VX_tcu_tbuf instantiation,
// CTA lockstep gate, and WGMMA-specific perf counters.
//
// Observation-only on the dispatch path: this module does not drive
// .ready. VX_tcu_shared exports tbuf_ready_eff per block; the block's
// tcu_core produces the actual handshake .ready going back to dispatch.
// With async WGMMA the observed ready leaves out the tile buffers' ready
// (VX_tcu_block), so a WGMMA uop is taken when it is valid, ready and
// tbuf_ready_eff is set.

module VX_tcu_wgmma import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID     = "",
    parameter         BLOCK_SIZE      = `VX_CFG_NUM_TCU_BLOCKS,
    parameter         BANK_ADDR_WIDTH = `VX_CFG_LMEM_LOG_SIZE
                                      - $clog2(`VX_CFG_XLEN / 8)
                                      - $clog2(`VX_CFG_LMEM_NUM_BANKS)
) (
    input wire clk,
    input wire reset,

`ifdef PERF_ENABLE
    output tcu_perf_t                                                    tcu_perf,
`endif

    // Observation of dispatch path (read-only; does not drive .ready).
    VX_execute_if.monitor                                                exec_if [BLOCK_SIZE],

`ifdef VX_CFG_TCU_STREAM_ENABLE
    // The turn's first tiles, for the streaming tile buffers.
    input tcu_prefetch_t [BLOCK_SIZE-1:0]                                prefetch,
`endif
`ifdef TCU_SP_STREAM_ENABLE
    // The metadata pointer of the warp each block presents (VX_tcu_turn).
    output wire [BLOCK_SIZE-1:0][TCU_SMEM_DESC_OFF_BITS-1:0]             meta_ptr,
`endif

    // Bank-parallel LMEM read port.
    VX_mem_bus_if.master                                                 tcu_lmem_if,

    // Outputs to tcu_core (consumed by the wrapper).
    output wire [BLOCK_SIZE-1:0][TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] tbuf_rs1_data,
    output wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] tbuf_rs2_data,
    output wire [BLOCK_SIZE-1:0]                                         tbuf_ready_eff
);
    `UNUSED_SPARAM (INSTANCE_ID)

    // -----------------------------------------------------------------------
    // CTA lockstep gate. is_first_uop / is_last_uop come from op_args.tcu,
    // set by VX_tcu_uops alongside fu_lock/fu_unlock.
    // -----------------------------------------------------------------------
    wire [BLOCK_SIZE-1:0]                  cta_conflict;
    wire [BLOCK_SIZE-1:0]                  is_wgmma_b_w;
    wire [BLOCK_SIZE-1:0][NCTA_WIDTH-1:0]  new_cta_b_w;
    wire [BLOCK_SIZE-1:0]                  exec_fire_b_w;
    wire [BLOCK_SIZE-1:0]                  is_first_uop_b_w;
    wire [BLOCK_SIZE-1:0]                  is_last_uop_b_w;
    wire [BLOCK_SIZE-1:0]                  is_setup_uop_b_w;
    wire [BLOCK_SIZE-1:0]                  needs_setup_b_w;
    wire [BLOCK_SIZE-1:0]                  a_from_smem_b_w;
    wire [BLOCK_SIZE-1:0][`VX_CFG_XLEN-1:0] desc_a_b_w;
    wire [BLOCK_SIZE-1:0][`VX_CFG_XLEN-1:0] desc_b_b_w;

    logic [BLOCK_SIZE-1:0][`VX_CFG_XLEN-1:0] desc_a_r;
    logic [BLOCK_SIZE-1:0][`VX_CFG_XLEN-1:0] desc_b_r;

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_lockstep_inputs
        wire is_wgmma_op = (exec_if[bi].data.op_type == INST_TCU_WGMMA)
                    `ifdef VX_CFG_TCU_SPARSE_ENABLE
                       || (exec_if[bi].data.op_type == INST_TCU_WGMMA_SP)
                    `endif
                    `ifdef VX_CFG_TCU_ASYNC_ENABLE
                       || tcu_op_is_async(exec_if[bi].data.op_type)
                    `endif
                       ;
        assign is_setup_uop_b_w[bi] = is_wgmma_op && !exec_if[bi].data.header.wb;
        assign needs_setup_b_w[bi] =
            `ifdef VX_CFG_TCU_FEDP2K
                is_wgmma_op && !exec_if[bi].data.op_args.tcu.a_from_smem
            `ifdef VX_CFG_TCU_SPARSE_ENABLE
                && (exec_if[bi].data.op_type != INST_TCU_WGMMA_SP)
            `endif
            `else
                1'b0
            `endif
                ;
        assign is_wgmma_b_w[bi]     = exec_if[bi].valid && is_wgmma_op && !is_setup_uop_b_w[bi];
        assign new_cta_b_w[bi]      = exec_if[bi].data.header.cta_id;
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        assign exec_fire_b_w[bi]    = exec_if[bi].valid && exec_if[bi].ready
                                   && (~is_wgmma_op || tbuf_ready_eff[bi]);
    `else
        assign exec_fire_b_w[bi]    = exec_if[bi].valid && exec_if[bi].ready;
    `endif
        assign is_first_uop_b_w[bi] = is_wgmma_op && exec_if[bi].data.op_args.tcu.is_first_uop;
        assign is_last_uop_b_w[bi]  = is_wgmma_op && exec_if[bi].data.op_args.tcu.is_last_uop;
        assign a_from_smem_b_w[bi]  = exec_if[bi].data.op_args.tcu.a_from_smem;
        assign desc_a_b_w[bi]       = exec_if[bi].data.rs1_data[0];
        assign desc_b_b_w[bi]       = exec_if[bi].data.rs2_data[0];
    end

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // Async step form. When a block's async WGMMA fires its last uop, the
    // block's latched descriptors move one WGMMA K step on; a step form's
    // first uop takes them in place of rs1/rs2. A block runs one warp's
    // WGMMAs of a batch in order, so the latched descriptors are the same
    // warp's previous WGMMA's. The step is tileK along K for a row-major
    // operand (stride field != 0), and the next tileK slab of a block-major
    // one: xtileM x tileK for A, tileK x xtileN for B.
    localparam DESC_STEP_BYTES = TCU_WG_TILE_K * 4;

    // A sparse A holds half of tileK.
    function automatic logic [`VX_CFG_XLEN-1:0] desc_step(input logic [`VX_CFG_XLEN-1:0] desc,
                                                          input logic                     is_b,
                                                          input logic [1:0]               cd_nregs,
                                                          input logic                     is_sp);
        logic [TCU_SMEM_DESC_OFF_BITS-1:0] inc;
        logic [`VX_CFG_XLEN-1:0] res;
        if (desc[TCU_SMEM_DESC_OFF_BITS +: TCU_SMEM_DESC_LDM_BITS] != '0) begin
            inc = (is_sp && !is_b) ? TCU_SMEM_DESC_OFF_BITS'(DESC_STEP_BYTES / 2)
                                   : TCU_SMEM_DESC_OFF_BITS'(DESC_STEP_BYTES);
        end else if (!is_b) begin
            inc = is_sp ? TCU_SMEM_DESC_OFF_BITS'((DESC_STEP_BYTES / 2) * TCU_WG_TILE_M)
                        : TCU_SMEM_DESC_OFF_BITS'(DESC_STEP_BYTES * TCU_WG_TILE_M);
        end else begin
            case (cd_nregs)
                2'd0:    inc = TCU_SMEM_DESC_OFF_BITS'(DESC_STEP_BYTES * (TCU_WG_TILE_N / 4));
                2'd1:    inc = TCU_SMEM_DESC_OFF_BITS'(DESC_STEP_BYTES * (TCU_WG_TILE_N / 2));
                default: inc = TCU_SMEM_DESC_OFF_BITS'(DESC_STEP_BYTES * TCU_WG_TILE_N);
            endcase
        end
        res = desc;
        res[TCU_SMEM_DESC_OFF_BITS-1:0] = desc[TCU_SMEM_DESC_OFF_BITS-1:0] + inc;
        return res;
    endfunction

    wire [BLOCK_SIZE-1:0]      is_step_b_w;
    wire [BLOCK_SIZE-1:0]      desc_adv_b_w;
    wire [BLOCK_SIZE-1:0][1:0] cd_nregs_b_w;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_desc_step
        assign is_step_b_w[bi]  = tcu_op_is_step(exec_if[bi].data.op_type);
        assign desc_adv_b_w[bi] = exec_fire_b_w[bi] && is_last_uop_b_w[bi]
                               && tcu_op_is_async(exec_if[bi].data.op_type);
        assign cd_nregs_b_w[bi] = exec_if[bi].data.op_args.tcu.cd_nregs;
    end
`else
    wire [BLOCK_SIZE-1:0] is_step_b_w = '0;
`endif

    // An async sparse WGMMA's uop.
    wire [BLOCK_SIZE-1:0] sp_async_b_w;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_sp_async
    `ifdef TCU_SP_STREAM_ENABLE
        assign sp_async_b_w[bi] = tcu_op_is_async(exec_if[bi].data.op_type)
                               && exec_if[bi].data.op_args.tcu.fmt_d[INST_TCU_ASYNC_SP_FMT_BIT];
    `else
        assign sp_async_b_w[bi] = 1'b0;
    `endif
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            desc_a_r <= '0;
            desc_b_r <= '0;
        end else begin
            for (int bi = 0; bi < BLOCK_SIZE; ++bi) begin
                if (exec_fire_b_w[bi]
                 && (is_setup_uop_b_w[bi]
                  || (is_first_uop_b_w[bi] && !needs_setup_b_w[bi] && !is_step_b_w[bi]))) begin
                    if (a_from_smem_b_w[bi])
                        desc_a_r[bi] <= desc_a_b_w[bi];
                    desc_b_r[bi] <= desc_b_b_w[bi];
                end
            `ifdef VX_CFG_TCU_ASYNC_ENABLE
                else if (desc_adv_b_w[bi]) begin
                    desc_a_r[bi] <= desc_step(desc_a_r[bi], 1'b0, cd_nregs_b_w[bi], sp_async_b_w[bi]);
                    desc_b_r[bi] <= desc_step(desc_b_r[bi], 1'b1, cd_nregs_b_w[bi], sp_async_b_w[bi]);
                end
            `endif
            end
        end
    end

`ifdef VX_CFG_TCU_ASYNC_ENABLE
`ifdef SIMULATION
    // A step form follows an async WGMMA of the same batch at its block.
    logic [BLOCK_SIZE-1:0] step_ok_r;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_step_check
        wire first_fire = exec_fire_b_w[bi] && is_first_uop_b_w[bi];
        wire close_fire = exec_fire_b_w[bi] && is_last_uop_b_w[bi]
                       && tcu_op_is_async(exec_if[bi].data.op_type)
                       && exec_if[bi].data.op_type[INST_TCU_ASYNC_COMMIT_BIT];
        always_ff @(posedge clk) begin
            if (reset) begin
                step_ok_r[bi] <= 1'b0;
            end else if (close_fire) begin
                step_ok_r[bi] <= 1'b0;
            end else if (first_fire) begin
                step_ok_r[bi] <= tcu_op_is_async(exec_if[bi].data.op_type);
            end
        end
        `RUNTIME_ASSERT (~first_fire || ~is_step_b_w[bi] || step_ok_r[bi],
            ("%t: *** %s block %0d: async WGMMA step form without a previous async WGMMA in the batch", $time, INSTANCE_ID, bi))
    end
`endif
`endif

    VX_tcu_lockstep #(
        .INSTANCE_ID (`SFORMATF(("%s-lockstep", INSTANCE_ID))),
        .BLOCK_SIZE  (BLOCK_SIZE)
    ) lockstep (
        .clk            (clk),
        .reset          (reset),
        .is_wgmma_b     (is_wgmma_b_w),
        .new_cta_b      (new_cta_b_w),
        .exec_fire_b    (exec_fire_b_w),
        .is_first_uop_b (is_first_uop_b_w),
        .is_last_uop_b  (is_last_uop_b_w),
        .cta_conflict   (cta_conflict)
    );

    // -----------------------------------------------------------------------
    // Per-block uop observation → VX_tcu_tbuf request.
    // req[b].valid is masked by cta_conflict so the shared bbuf doesn't
    // refill its bank-row for a CTA whose fire is currently gated by
    // lockstep.
    // -----------------------------------------------------------------------
`ifdef TCU_SP_STREAM_ENABLE
    // Async sparse metadata: each warp's pointer, set by a TCU_LD of slot
    // TCU_LD_SP_META_PTR; an async sparse WGMMA takes it at its first uop
    // and moves it past its metadata. A warp is served by one block, so the
    // blocks' updates are to distinct warps.
    localparam OFF_W = TCU_SMEM_DESC_OFF_BITS;
    logic [`VX_CFG_NUM_WARPS-1:0][OFF_W-1:0] meta_ptr_r;
    logic [BLOCK_SIZE-1:0][OFF_W-1:0]        meta_r;
    wire  [BLOCK_SIZE-1:0][OFF_W-1:0]        meta_cur;
    wire  [BLOCK_SIZE-1:0][3:0]              meta_rw;
    wire  [BLOCK_SIZE-1:0][NW_WIDTH-1:0]     meta_wid;
    wire  [BLOCK_SIZE-1:0]                   meta_set;
    wire  [BLOCK_SIZE-1:0][OFF_W-1:0]        meta_set_val;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_meta_cur
        assign meta_wid[bi]     = exec_if[bi].data.header.wid;
        assign meta_cur[bi]     = meta_ptr_r[meta_wid[bi]];
        assign meta_rw[bi]      = tcu_sp_meta_row_words(exec_if[bi].data.op_args.tcu.fmt_s);
        assign meta_set[bi]     = exec_fire_b_w[bi] && (exec_if[bi].data.op_type == INST_OP_BITS'(INST_TCU_LD))
                               && (exec_if[bi].data.op_args.tcu.fmt_d == 5'(TCU_LD_SP_META_PTR));
        assign meta_set_val[bi] = exec_if[bi].data.rs1_data[0][OFF_W-1:0];
    end
    assign meta_ptr = meta_cur;
    always_ff @(posedge clk) begin
        if (reset) begin
            meta_ptr_r <= '0;
        end else begin
            for (int bi = 0; bi < BLOCK_SIZE; ++bi) begin
                automatic logic [NW_WIDTH-1:0] w = meta_wid[bi];
                if (meta_set[bi]) begin
                    meta_ptr_r[w] <= meta_set_val[bi];
                end else if (exec_fire_b_w[bi] && sp_async_b_w[bi] && is_first_uop_b_w[bi]) begin
                    meta_ptr_r[w] <= meta_cur[bi] + OFF_W'(32'(TCU_WG_M_STEPS) * 32'(meta_rw[bi]) * 4);
                end
            end
        end
        for (int bi = 0; bi < BLOCK_SIZE; ++bi) begin
            if (exec_fire_b_w[bi] && sp_async_b_w[bi] && is_first_uop_b_w[bi]) begin
                meta_r[bi] <= meta_cur[bi];
            end
        end
    end
`endif

    tcu_tbuf_req_t [BLOCK_SIZE-1:0] req;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_tbuf_inputs
        wire is_wgmma_b = (exec_if[bi].data.op_type == INST_TCU_WGMMA)
                    `ifdef VX_CFG_TCU_SPARSE_ENABLE
                       || (exec_if[bi].data.op_type == INST_TCU_WGMMA_SP)
                    `endif
                    `ifdef VX_CFG_TCU_ASYNC_ENABLE
                       || tcu_op_is_async(exec_if[bi].data.op_type)
                    `endif
                       ;
        wire is_setup_uop = is_wgmma_b && !exec_if[bi].data.header.wb;
        assign req[bi].valid        = exec_if[bi].valid && is_wgmma_b && !is_setup_uop
                                    && !cta_conflict[bi];
        assign req[bi].uuid         = exec_if[bi].data.header.uuid;
        assign req[bi].wid          = exec_if[bi].data.header.wid;
        assign req[bi].cta_id       = exec_if[bi].data.header.cta_id;
        assign req[bi].step_m       = exec_if[bi].data.op_args.tcu.step_m;
        assign req[bi].step_k       = exec_if[bi].data.op_args.tcu.step_k;
        assign req[bi].step_n       = exec_if[bi].data.op_args.tcu.step_n;
        assign req[bi].cd_nregs     = exec_if[bi].data.op_args.tcu.cd_nregs;
        wire use_live_desc = is_first_uop_b_w[bi]
                          && !needs_setup_b_w[bi]
                          && !is_step_b_w[bi];
        assign req[bi].desc_a       = use_live_desc ? exec_if[bi].data.rs1_data[0] : desc_a_r[bi];
        assign req[bi].desc_b       = use_live_desc ? exec_if[bi].data.rs2_data[0] : desc_b_r[bi];
        assign req[bi].a_is_smem    = exec_if[bi].data.op_args.tcu.a_from_smem;
        assign req[bi].is_first_uop = exec_if[bi].data.op_args.tcu.is_first_uop;
        assign req[bi].is_last_uop  = exec_if[bi].data.op_args.tcu.is_last_uop;
        assign req[bi].setup_fire   = exec_if[bi].valid && exec_if[bi].ready && is_setup_uop;
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        assign req[bi].is_sparse = (exec_if[bi].data.op_type == INST_TCU_WGMMA_SP) || sp_async_b_w[bi];
    `endif
    `ifdef VX_CFG_TCU_STREAM_ENABLE
        assign req[bi].is_async  = tcu_op_is_async(exec_if[bi].data.op_type);
        assign req[bi].commit    = tcu_op_is_async(exec_if[bi].data.op_type)
                                && exec_if[bi].data.op_type[INST_TCU_ASYNC_COMMIT_BIT];
        // Both descriptors' checks ahead of the live/latched select, so the
        // streaming buffers' use does not wait for it.
        assign req[bi].sa_ok     = use_live_desc ? tcu_stream_ok(exec_if[bi].data.rs1_data[0][31:0])
                                                 : tcu_stream_ok(desc_a_r[bi][31:0]);
    `ifdef TCU_SP_STREAM_ENABLE
        assign req[bi].sb_ok     = sp_async_b_w[bi]
                                 ? (use_live_desc ? tcu_stream_ok_sp_b(exec_if[bi].data.rs2_data[0][31:0])
                                                  : tcu_stream_ok_sp_b(desc_b_r[bi][31:0]))
                                 : (use_live_desc ? tcu_stream_ok(exec_if[bi].data.rs2_data[0][31:0])
                                                  : tcu_stream_ok(desc_b_r[bi][31:0]));
        assign req[bi].meta      = !sp_async_b_w[bi] ? '0 : (is_first_uop_b_w[bi] ? meta_cur[bi] : meta_r[bi]);
        assign req[bi].meta_rw   = meta_rw[bi];
    `else
        assign req[bi].sb_ok     = use_live_desc ? tcu_stream_ok(exec_if[bi].data.rs2_data[0][31:0])
                                                 : tcu_stream_ok(desc_b_r[bi][31:0]);
    `endif
    `endif
    end

`ifdef VX_CFG_TCU_STREAM_ENABLE
    // Streaming tile buffers: each block's turn epoch counts the batch closes
    // it has accepted (the last uop of a commit WGMMA, or a WG_COMMIT), so a
    // block's uops carry the epoch of the turn they belong to; and the first
    // uop of each async WGMMA it accepts.
    logic [BLOCK_SIZE-1:0][TCU_STREAM_TE_W-1:0] stream_te_r;
    wire  [BLOCK_SIZE-1:0]                      stream_first_fire;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_stream_te
        wire [INST_OP_BITS-1:0] op = exec_if[bi].data.op_type;
        wire is_async = tcu_op_is_async(op);
        wire close = exec_fire_b_w[bi]
                  && ((op == INST_OP_BITS'(INST_TCU_WG_COMMIT))
                   || (is_async && op[INST_TCU_ASYNC_COMMIT_BIT] && exec_if[bi].data.op_args.tcu.is_last_uop));
        assign stream_first_fire[bi] = exec_fire_b_w[bi] && is_async && exec_if[bi].data.op_args.tcu.is_first_uop;
        always_ff @(posedge clk) begin
            if (reset) begin
                stream_te_r[bi] <= TCU_STREAM_TE_W'(1);
            end else if (close) begin
                stream_te_r[bi] <= stream_te_r[bi] + TCU_STREAM_TE_W'(1);
            end
        end
    end
`endif

    wire [BLOCK_SIZE-1:0] tbuf_ready;

`ifdef PERF_ENABLE
    wire [PERF_CTR_BITS-1:0] tbuf_stalls_w;
    wire [PERF_CTR_BITS-1:0] tbuf_cache_hits_w;
    wire [PERF_CTR_BITS-1:0] lmem_reads_w;
`endif

    VX_tcu_tbuf #(
        .INSTANCE_ID    (`SFORMATF(("%s-tbuf", INSTANCE_ID))),
        .NUM_BANKS      (`VX_CFG_LMEM_NUM_BANKS),
        .BANK_ADDR_WIDTH(BANK_ADDR_WIDTH),
        .BLOCK_SIZE     (BLOCK_SIZE)
    ) tbuf (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .tbuf_stalls    (tbuf_stalls_w),
        .tbuf_cache_hits(tbuf_cache_hits_w),
        .lmem_reads     (lmem_reads_w),
    `endif
        .req            (req),
    `ifdef VX_CFG_TCU_STREAM_ENABLE
        .stream_te      (stream_te_r),
        .stream_first_fire (stream_first_fire),
        .prefetch       (prefetch),
    `endif
        .tcu_lmem_if    (tcu_lmem_if),
        .tbuf_rs1_data  (tbuf_rs1_data),
        .tbuf_rs2_data  (tbuf_rs2_data),
        .tbuf_ready     (tbuf_ready)
    );

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // Gang fire: the blocks take the turn's async compute uops together or
    // not at all. A block presenting one holds it until every block presents
    // one with its core and tile buffers ready; since all the blocks take
    // the turn's uops in the same order, they are the same uop of the turn.
    // A control op retires beside the check. A FEDP array narrower than the
    // block (PE_RATIO > 1) takes a uop over several cycles: no gang.
    localparam GANG = (`VX_CFG_TCU_PE_RATIO == 1);
    wire [BLOCK_SIZE-1:0] gang_head;
    wire [BLOCK_SIZE-1:0] gang_ok;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_gang
        assign gang_head[bi] = GANG && exec_if[bi].valid && !is_setup_uop_b_w[bi]
                            && tcu_op_is_async(exec_if[bi].data.op_type);
        assign gang_ok[bi]   = gang_head[bi] && exec_if[bi].ready
                            && tbuf_ready[bi] && !cta_conflict[bi];
    end
    wire gang_all = (& gang_ok);

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_tbuf_eff
        assign tbuf_ready_eff[bi] = is_setup_uop_b_w[bi] ? 1'b1
                                  : (tbuf_ready[bi] && !cta_conflict[bi]
                                  && (!gang_head[bi] || gang_all));
    end

    // the blocks' heads, all presented, are one uop of one warpgroup
    for (genvar bi = 1; bi < BLOCK_SIZE; ++bi) begin : g_gang_asserts
        `RUNTIME_ASSERT (~((& gang_head)
                        && ((wid_to_wis(exec_if[bi].data.header.wid) != wid_to_wis(exec_if[0].data.header.wid))
                         || (exec_if[bi].data.op_type != exec_if[0].data.op_type)
                         || (exec_if[bi].data.header.rd != exec_if[0].data.header.rd)
                         || (exec_if[bi].data.op_args.tcu.step_m != exec_if[0].data.op_args.tcu.step_m)
                         || (exec_if[bi].data.op_args.tcu.step_n != exec_if[0].data.op_args.tcu.step_n)
                         || (exec_if[bi].data.op_args.tcu.step_k != exec_if[0].data.op_args.tcu.step_k))),
            ("%t: *** %s: gang heads differ: block %0d wid=%0d rd=%0d (#%0d), block 0 wid=%0d rd=%0d (#%0d)",
                $time, INSTANCE_ID, bi, exec_if[bi].data.header.wid, exec_if[bi].data.header.rd, exec_if[bi].data.header.uuid,
                exec_if[0].data.header.wid, exec_if[0].data.header.rd, exec_if[0].data.header.uuid))
    end
`else
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_tbuf_eff
        assign tbuf_ready_eff[bi] = is_setup_uop_b_w[bi] ? 1'b1
                                  : (tbuf_ready[bi] && !cta_conflict[bi]);
    end
`endif

    // -----------------------------------------------------------------------
    // WGMMA perf counters (instrs / stalls).
    // -----------------------------------------------------------------------
`ifdef PERF_ENABLE
    assign tcu_perf.tbuf_stalls     = tbuf_stalls_w;
    assign tcu_perf.tbuf_cache_hits = tbuf_cache_hits_w;
    assign tcu_perf.lmem_reads      = lmem_reads_w;

    logic wgmma_fire_b  [BLOCK_SIZE];
    logic wgmma_stall_b [BLOCK_SIZE];
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_wgmma_perf
        wire is_wgmma_p = (exec_if[bi].data.op_type == INST_TCU_WGMMA)
                    `ifdef VX_CFG_TCU_SPARSE_ENABLE
                       || (exec_if[bi].data.op_type == INST_TCU_WGMMA_SP)
                    `endif
                    `ifdef VX_CFG_TCU_ASYNC_ENABLE
                       || tcu_op_is_async(exec_if[bi].data.op_type)
                    `endif
                       ;
        assign wgmma_fire_b [bi] = exec_fire_b_w[bi] && is_wgmma_p;
        assign wgmma_stall_b[bi] = exec_if[bi].valid && !exec_fire_b_w[bi] && is_wgmma_p;
    end

    logic [PERF_CTR_BITS-1:0] wgmma_instrs_ctr_r;
    logic [PERF_CTR_BITS-1:0] wgmma_stalls_ctr_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            wgmma_instrs_ctr_r <= '0;
            wgmma_stalls_ctr_r <= '0;
        end else begin
            for (int bi = 0; bi < BLOCK_SIZE; bi++) begin
                if (wgmma_fire_b[bi])  wgmma_instrs_ctr_r <= wgmma_instrs_ctr_r + PERF_CTR_BITS'(1);
                if (wgmma_stall_b[bi]) wgmma_stalls_ctr_r <= wgmma_stalls_ctr_r + PERF_CTR_BITS'(1);
            end
        end
    end
    assign tcu_perf.wgmma_instrs = wgmma_instrs_ctr_r;
    assign tcu_perf.wgmma_stalls = wgmma_stalls_ctr_r;
`endif

endmodule

`endif // VX_CFG_TCU_WGMMA_ENABLE
