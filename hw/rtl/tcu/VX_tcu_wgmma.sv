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

// WGMMA orchestrator for the state the TCU blocks share: dispatch-IF
// unpack into tbuf request, VX_tcu_tbuf instantiation, CTA lock,
// and WGMMA-specific perf counters. Each block's A buffer lives in its
// VX_tcu_block.
//
// Observation-only on the dispatch path: this module does not drive
// .ready. VX_tcu_shared exports bbuf_ready and cta_conflict per block; the
// block combines them with its A buffer's readiness, and its tcu_core
// produces the actual handshake .ready going back to dispatch.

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

    // The blocks' A-buffer LMEM masters and their perf counters.
    VX_mem_bus_if.slave                                                  abuf_lmem_if [BLOCK_SIZE],
`ifdef PERF_ENABLE
    input wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0]                       abuf_stalls,
    input wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0]                       abuf_lmem_reads,
`endif

    // Bank-parallel LMEM read port.
    VX_mem_bus_if.master                                                 tcu_lmem_if,

`ifdef VX_CFG_TCU_UMMA_ENABLE
    // Tensor-job steps own the tile buffers; warps do not issue WGMMA.
    input  tcu_tbuf_req_t [BLOCK_SIZE-1:0]                               job_req,
    VX_mem_bus_if.slave                                                  job_cp_lmem_if,
`endif

    // Outputs to the blocks.
    output wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] bbuf_rs2_data,
    output wire [BLOCK_SIZE-1:0]                                         bbuf_ready,
    output wire [BLOCK_SIZE-1:0]                                         cta_conflict
);
    `UNUSED_SPARAM (INSTANCE_ID)

`ifdef VX_CFG_TCU_UMMA_ENABLE
    assign cta_conflict = '0;
`else
    // -----------------------------------------------------------------------
    // CTA lock. is_first_uop / is_last_uop come from op_args.tcu, set by
    // VX_tcu_uops. A WGMMA holds only the slice's TCU, never the FU lock.
    // -----------------------------------------------------------------------
    wire [BLOCK_SIZE-1:0]                  is_wgmma_b_w;
    wire [BLOCK_SIZE-1:0][NCTA_WIDTH-1:0]  new_cta_b_w;
    wire [BLOCK_SIZE-1:0]                  exec_fire_b_w;
    wire [BLOCK_SIZE-1:0]                  exec_valid_b_w;
    wire [BLOCK_SIZE-1:0]                  is_first_uop_b_w;
    wire [BLOCK_SIZE-1:0]                  is_last_uop_b_w;
    wire [BLOCK_SIZE-1:0]                  is_setup_uop_b_w;
    wire [BLOCK_SIZE-1:0]                  needs_setup_b_w;
    wire [BLOCK_SIZE-1:0][`VX_CFG_XLEN-1:0] desc_b_b_w;

    logic [BLOCK_SIZE-1:0][`VX_CFG_XLEN-1:0] desc_b_r;

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_lockstep_inputs
        wire is_wgmma_op = (exec_if[bi].data.op_type == INST_TCU_WGMMA)
                    `ifdef VX_CFG_TCU_SPARSE_ENABLE
                       || (exec_if[bi].data.op_type == INST_TCU_WGMMA_SP)
                    `endif
                       ;
        assign is_setup_uop_b_w[bi] = is_wgmma_op && !exec_if[bi].data.header.wb;
        // a dense uop with A in registers takes the B descriptor in a setup
        // uop under FEDP2K and with packed registers (XLEN 64), as VX_tcu_uops
        assign needs_setup_b_w[bi] = (1'(TCU_FEDP2K_EN) || 1'(MTX_PACKED))
                && is_wgmma_op && !exec_if[bi].data.op_args.tcu.a_from_smem
            `ifdef VX_CFG_TCU_SPARSE_ENABLE
                && (exec_if[bi].data.op_type != INST_TCU_WGMMA_SP)
            `endif
                ;
        assign is_wgmma_b_w[bi]     = exec_if[bi].valid && is_wgmma_op && !is_setup_uop_b_w[bi];
        assign new_cta_b_w[bi]      = exec_if[bi].data.header.cta_id;
        assign exec_fire_b_w[bi]    = exec_if[bi].valid && exec_if[bi].ready;
        assign exec_valid_b_w[bi]   = exec_if[bi].valid;
        assign is_first_uop_b_w[bi] = is_wgmma_op && exec_if[bi].data.op_args.tcu.is_first_uop;
        assign is_last_uop_b_w[bi]  = is_wgmma_op && exec_if[bi].data.op_args.tcu.is_last_uop;
        assign desc_b_b_w[bi]       = exec_if[bi].data.rs2_data[0];
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            desc_b_r <= '0;
        end else begin
            for (int bi = 0; bi < BLOCK_SIZE; ++bi) begin
                if (exec_valid_b_w[bi]
                 && (is_setup_uop_b_w[bi]
                  || (is_first_uop_b_w[bi] && !needs_setup_b_w[bi]))) begin
                    desc_b_r[bi] <= desc_b_b_w[bi];
                end
            end
        end
    end
    VX_tcu_cta_lock #(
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
    // the CTA lock.
    // -----------------------------------------------------------------------
    tcu_tbuf_req_t [BLOCK_SIZE-1:0] req;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_tbuf_inputs
        wire is_wgmma_b = (exec_if[bi].data.op_type == INST_TCU_WGMMA)
                    `ifdef VX_CFG_TCU_SPARSE_ENABLE
                       || (exec_if[bi].data.op_type == INST_TCU_WGMMA_SP)
                    `endif
                       ;
        wire is_setup_uop = is_wgmma_b && !exec_if[bi].data.header.wb;
        assign req[bi].valid        = exec_if[bi].valid && is_wgmma_b && !is_setup_uop
                                    && !cta_conflict[bi];
        assign req[bi].uuid         = exec_if[bi].data.header.uuid;
        assign req[bi].cta_id       = exec_if[bi].data.header.cta_id;
        assign req[bi].step_m       = exec_if[bi].data.op_args.tcu.step_m;
        assign req[bi].step_k       = exec_if[bi].data.op_args.tcu.step_k;
        assign req[bi].step_n       = TCU_TBUF_N_W'(exec_if[bi].data.op_args.tcu.step_n);
        assign req[bi].cd_nregs     = exec_if[bi].data.op_args.tcu.cd_nregs;
        wire use_live_desc = is_first_uop_b_w[bi]
                          && !needs_setup_b_w[bi];
        assign req[bi].desc_b       = use_live_desc ? exec_if[bi].data.rs2_data[0] : desc_b_r[bi];
        assign req[bi].is_first_uop = exec_if[bi].data.op_args.tcu.is_first_uop;
        assign req[bi].pf_n         = '0;
        assign req[bi].is_last_uop  = exec_if[bi].data.op_args.tcu.is_last_uop;
        assign req[bi].setup_fire   = exec_if[bi].valid && exec_if[bi].ready && is_setup_uop;
        // B is released after its last m-step: every uop of a packed (dense,
        // XLEN 64) WGMMA covers both
        assign req[bi].pass_fire    = exec_fire_b_w[bi] && is_wgmma_b_w[bi]
                                    && ((exec_if[bi].data.op_args.tcu.step_m == 4'(TCU_WG_M_STEPS - 1))
                                     || (1'(MTX_PACKED) && (exec_if[bi].data.op_type == INST_TCU_WGMMA)));
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        assign req[bi].is_sparse = (exec_if[bi].data.op_type == INST_TCU_WGMMA_SP);
    `endif
    end

`endif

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
        .abuf_stalls    (abuf_stalls),
        .abuf_lmem_reads(abuf_lmem_reads),
    `endif
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        .req            (job_req),
        .tcu_cp_lmem_if (job_cp_lmem_if),
    `else
        .req            (req),
    `endif
        .abuf_lmem_if   (abuf_lmem_if),
        .tcu_lmem_if    (tcu_lmem_if),
        .bbuf_rs2_data  (bbuf_rs2_data),
        .bbuf_ready     (bbuf_ready)
    );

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
                       ;
        assign wgmma_fire_b [bi] = exec_if[bi].valid && exec_if[bi].ready && is_wgmma_p;
        assign wgmma_stall_b[bi] = exec_if[bi].valid && !exec_if[bi].ready && is_wgmma_p;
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
`ifdef VX_CFG_TCU_UMMA_ENABLE
    assign tcu_perf.mma_busy     = '0;
    assign tcu_perf.opnd_waits   = '0;
    assign tcu_perf.job_other    = '0;
    assign tcu_perf.idle         = '0;
    assign tcu_perf.tmem_xfers   = '0;
`endif
`endif

endmodule

`endif // VX_CFG_TCU_WGMMA_ENABLE
