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

// TCU state shared by every TCU block: the WGMMA B buffer (a warpgroup's B
// operand is common to its blocks), the CTA lockstep gate, and the LMEM port
// the blocks' A buffers fill through; with async WGMMA, the warpgroup turn
// gate.
module VX_tcu_shared import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter BLOCK_SIZE = `VX_CFG_NUM_TCU_BLOCKS
) (
`ifdef PERF_ENABLE
    output tcu_perf_t       tcu_perf,
`endif

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    VX_execute_if.monitor   exec_if [BLOCK_SIZE],
    output wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]   bbuf_rs2_data,
    output wire [BLOCK_SIZE-1:0] bbuf_ready,
    output wire [BLOCK_SIZE-1:0] cta_conflict,
    // the blocks' A-buffer fills
    VX_mem_bus_if.slave     abuf_lmem_if [BLOCK_SIZE],
`ifdef PERF_ENABLE
    input wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0] abuf_stalls,
    input wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0] abuf_lmem_reads,
`endif
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    output tcu_shared_rsp_t [BLOCK_SIZE-1:0] shared_rsp,
    input  tcu_block_rsp_t  [BLOCK_SIZE-1:0] block_rsp,
`endif
    // Bank-parallel LMEM read port
    VX_mem_bus_if.master    tcu_lmem_if,
`endif

    input wire              clk,
    input wire              reset
);
    `UNUSED_SPARAM (INSTANCE_ID)
`ifndef VX_CFG_TCU_WGMMA_ENABLE
    `UNUSED_PARAM (BLOCK_SIZE)
    `UNUSED_VAR ({clk, reset})
`endif

`ifdef VX_CFG_TCU_WGMMA_ENABLE
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    wire [BLOCK_SIZE-1:0]          tbuf_ready_eff;
    tcu_turn_t                     turn;
`ifdef VX_CFG_TCU_STREAM_ENABLE
    tcu_prefetch_t [BLOCK_SIZE-1:0] prefetch;
    wire [BLOCK_SIZE-1:0]          sa_use;
    wire [BLOCK_SIZE-1:0]          sa_ready;
    wire [BLOCK_SIZE-1:0][TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] sa_rs1_data;
`endif

    VX_tcu_turn #(
        .INSTANCE_ID (`SFORMATF(("%s-turn", INSTANCE_ID))),
        .BLOCK_SIZE  (BLOCK_SIZE)
    ) tcu_turn (
        .clk      (clk),
        .reset    (reset),
        .exec_if  (exec_if),
        .tbuf_ready (tbuf_ready_eff),
        .turn     (turn)
    `ifdef VX_CFG_TCU_STREAM_ENABLE
      , .prefetch (prefetch)
    `endif
    );

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_rsp
        assign shared_rsp[b].turn       = turn;
        assign shared_rsp[b].tbuf_ready = tbuf_ready_eff[b];
    `ifdef VX_CFG_TCU_STREAM_ENABLE
        assign shared_rsp[b].sa_use      = sa_use[b];
        assign shared_rsp[b].sa_ready    = sa_ready[b];
        assign shared_rsp[b].sa_rs1_data = sa_rs1_data[b];
    `endif
    end
`endif

    VX_tcu_wgmma #(
        .INSTANCE_ID (`SFORMATF(("%s-wgmma", INSTANCE_ID))),
        .BLOCK_SIZE  (BLOCK_SIZE)
    ) wgmma (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .tcu_perf       (tcu_perf),
    `endif
        .exec_if        (exec_if),
        .abuf_lmem_if   (abuf_lmem_if),
    `ifdef PERF_ENABLE
        .abuf_stalls    (abuf_stalls),
        .abuf_lmem_reads(abuf_lmem_reads),
    `endif
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        .block_rsp      (block_rsp),
        .tbuf_ready_eff (tbuf_ready_eff),
    `endif
    `ifdef VX_CFG_TCU_STREAM_ENABLE
        .prefetch       (prefetch),
        .sa_use         (sa_use),
        .sa_ready       (sa_ready),
        .sa_rs1_data    (sa_rs1_data),
    `endif
        .tcu_lmem_if    (tcu_lmem_if),
        .bbuf_rs2_data  (bbuf_rs2_data),
        .bbuf_ready     (bbuf_ready),
        .cta_conflict   (cta_conflict)
    );
`else
`ifdef PERF_ENABLE
    assign tcu_perf.tbuf_stalls     = '0;
    assign tcu_perf.tbuf_cache_hits = '0;
    assign tcu_perf.lmem_reads      = '0;
    assign tcu_perf.wgmma_instrs    = '0;
    assign tcu_perf.wgmma_stalls    = '0;
`endif
`endif

endmodule
