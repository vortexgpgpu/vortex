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

module VX_execute import VX_gpu_pkg::*;
`ifdef VX_CFG_EXT_TCU_ENABLE
import VX_tcu_pkg::*;
`endif
#(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    input wire              clk,
    input wire              reset,

    input wire [CORE_ID_WIDTH-1:0] core_id,

    // LSU memory paths
`ifdef PERF_ENABLE
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_rd_req_fire,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_wr_req_fire,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_rsp_fire,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][PERF_CTR_BITS-1:0] lsu_coalescer_misses,
`endif
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_sched_empty,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_store_empty,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_busy,
`ifdef VX_CFG_LMEM_ENABLE
    VX_lsu_mem_if.master    lmem_if [`VX_CFG_NUM_LSU_BLOCKS],
`endif
    VX_mem_bus_if.master    dcache_bus_if [DCACHE_NUM_REQS],

    // dispatch interface
    VX_dispatch_if.slave    dispatch_if [NUM_EX_UNITS * `VX_CFG_ISSUE_WIDTH],

    // commit interface
    VX_commit_if.master     commit_if [NUM_EX_UNITS * `VX_CFG_ISSUE_WIDTH],

    // per-block ports of the core-wide SFU and TCU services
`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dxa_req_bus_if.master dxa_req_bus_if [`VX_CFG_NUM_SFU_BLOCKS],
`endif

`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_bus_if.master    tex_bus_if [`VX_CFG_NUM_SFU_BLOCKS],
`endif

`ifdef VX_CFG_EXT_OM_ENABLE
`endif

`ifdef VX_CFG_EXT_RASTER_ENABLE
    // FWD raster payload-stage write port (from the core-level distributor).
`endif

`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_bus_if.master    rtu_bus_if [`VX_CFG_NUM_SFU_BLOCKS],
`endif
`ifdef VX_SCHED_UNLOCK_ENABLE
    VX_sched_unlock_if.master sched_unlock_if [`VX_CFG_NUM_SFU_BLOCKS],
`endif

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    VX_execute_if.tap       tcu_exec_if [`VX_CFG_NUM_TCU_BLOCKS],
    input wire [`VX_CFG_NUM_TCU_BLOCKS-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]   tcu_bbuf_rs2_data,
    input wire [`VX_CFG_NUM_TCU_BLOCKS-1:0] tcu_bbuf_ready,
    input wire [`VX_CFG_NUM_TCU_BLOCKS-1:0] tcu_cta_conflict,
    VX_mem_bus_if.master    tcu_abuf_lmem_if [`VX_CFG_NUM_TCU_BLOCKS],
`ifdef PERF_ENABLE
    output wire [`VX_CFG_NUM_TCU_BLOCKS-1:0][PERF_CTR_BITS-1:0] tcu_abuf_stalls,
    output wire [`VX_CFG_NUM_TCU_BLOCKS-1:0][PERF_CTR_BITS-1:0] tcu_abuf_lmem_reads,
`endif
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    input tcu_shared_rsp_t [`VX_CFG_NUM_TCU_BLOCKS-1:0] tcu_shared_rsp,
    output tcu_block_rsp_t [`VX_CFG_NUM_TCU_BLOCKS-1:0] tcu_block_rsp,
`endif
`endif

    // scheduler interfaces
    VX_sched_csr_if.slave   sched_csr_if [`VX_CFG_NUM_SFU_BLOCKS],
    VX_branch_ctl_if.master branch_ctl_if [`VX_CFG_NUM_ALU_BLOCKS],
    VX_warp_shared_if.master warp_shared_if [`VX_CFG_NUM_SFU_BLOCKS],
    VX_warp_ctl_if.master   warp_ctl_if [`VX_CFG_NUM_SFU_BLOCKS],
    input cta_bcast_t       cta_bcast
);

`ifdef VX_CFG_EXT_F_ENABLE
    VX_fpu_csr_if fpu_csr_if[`VX_CFG_NUM_FPU_BLOCKS]();
`endif

    VX_alu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-alu", INSTANCE_ID)))
    ) alu_unit (
        .clk            (clk),
        .reset          (reset),
        .dispatch_if    (dispatch_if[EX_ALU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if      (commit_if[EX_ALU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .branch_ctl_if  (branch_ctl_if)
    );

`ifdef SCOPE
    localparam SCOPE_COUNT = 1 + `VX_CFG_EXT_TCU_ENABLED;
`endif
    `SCOPE_IO_SWITCH (SCOPE_COUNT);

`ifdef TCU_META_ENABLE
    // TCU_LD memory clients of the LSU blocks' schedulers
    VX_lsu_sched_if lsu_tcu_mem_if [`VX_CFG_NUM_LSU_BLOCKS]();
`endif

    VX_lsu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-lsu", INSTANCE_ID)))
    ) lsu_unit (
        `SCOPE_IO_BIND  (0)
        .clk             (clk),
        .reset           (reset),
        .core_id         (core_id),
        .dispatch_if         (dispatch_if[EX_LSU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if           (commit_if[EX_LSU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
    `ifdef PERF_ENABLE
        .perf_rd_req_fire    (lsu_perf_rd_req_fire),
        .perf_wr_req_fire    (lsu_perf_wr_req_fire),
        .perf_rsp_fire       (lsu_perf_rsp_fire),
        .coalescer_misses    (lsu_coalescer_misses),
    `endif
    `ifdef TCU_META_ENABLE
        .tcu_mem_if          (lsu_tcu_mem_if),
    `endif
        .sched_empty         (lsu_sched_empty),
        .store_empty         (lsu_store_empty),
        .busy                (lsu_busy),
    `ifdef VX_CFG_LMEM_ENABLE
        .lmem_if             (lmem_if),
    `endif
        .dcache_bus_if       (dcache_bus_if)
    );

`ifdef VX_CFG_EXT_F_ENABLE
    VX_fpu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-fpu", INSTANCE_ID)))
    ) fpu_unit (
        .clk            (clk),
        .reset          (reset),
        .dispatch_if    (dispatch_if[EX_FPU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if      (commit_if[EX_FPU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .fpu_csr_if     (fpu_csr_if)
    );
`endif

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    wire [`VX_CFG_NUM_TCU_BLOCKS-1:0]               tcu_unlock_valid;
    wire [`VX_CFG_NUM_TCU_BLOCKS-1:0][NW_WIDTH-1:0] tcu_unlock_wid;
`ifdef VX_CFG_EXT_RTU_ENABLE
    // the SFU blocks' warp releases, merged with the TCU blocks' below
    VX_sched_unlock_if sfu_unlock_if [`VX_CFG_NUM_SFU_BLOCKS]();
`endif
`endif

`ifdef VX_CFG_EXT_TCU_ENABLE
    VX_tcu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-tcu", INSTANCE_ID)))
    ) tcu_unit (
        `SCOPE_IO_BIND  (1)
        .clk              (clk),
        .reset            (reset),
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        .unlock_valid     (tcu_unlock_valid),
        .unlock_wid       (tcu_unlock_wid),
    `endif
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        .exec_if          (tcu_exec_if),
        .bbuf_rs2_data    (tcu_bbuf_rs2_data),
        .bbuf_ready       (tcu_bbuf_ready),
        .cta_conflict     (tcu_cta_conflict),
        .abuf_lmem_if     (tcu_abuf_lmem_if),
    `ifdef PERF_ENABLE
        .abuf_stalls      (tcu_abuf_stalls),
        .abuf_lmem_reads  (tcu_abuf_lmem_reads),
    `endif
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        .shared_rsp       (tcu_shared_rsp),
        .block_rsp        (tcu_block_rsp),
    `endif
    `endif
    `ifdef TCU_META_ENABLE
        .tcu_mem_if       (lsu_tcu_mem_if),
    `endif
        .dispatch_if      (dispatch_if[EX_TCU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if        (commit_if[EX_TCU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH])
    );
`endif

    VX_sfu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-sfu", INSTANCE_ID)))
    ) sfu_unit (
        .clk            (clk),
        .reset          (reset),
        .core_id        (core_id),
        .dispatch_if    (dispatch_if[EX_SFU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if      (commit_if[EX_SFU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
    `ifdef VX_CFG_EXT_F_ENABLE
        .fpu_csr_if     (fpu_csr_if),
    `endif
    `ifdef VX_CFG_EXT_DXA_ENABLE
        .dxa_req_bus_if (dxa_req_bus_if),
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .tex_bus_if     (tex_bus_if),
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        .rtu_bus_if     (rtu_bus_if),
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        .sched_unlock_if (sfu_unlock_if),
    `else
        .sched_unlock_if (sched_unlock_if),
    `endif
    `endif
        .sched_csr_if   (sched_csr_if),
        .warp_shared_if (warp_shared_if),
        .warp_ctl_if    (warp_ctl_if),
        .cta_bcast      (cta_bcast)
    );

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // One warp-release port per SFU block: the releases of the TCU blocks
    // serving its warps (block b serves wid % ISSUE_WIDTH == b, SFU block s
    // wid % NUM_SFU_BLOCKS == s) merge with the SFU block's.
    localparam NUM_SFU_B     = `VX_CFG_NUM_SFU_BLOCKS;
    localparam TCU_PER_SFU   = `VX_CFG_NUM_TCU_BLOCKS / NUM_SFU_B;
    localparam UNLOCK_REQS   = TCU_PER_SFU + `VX_CFG_EXT_RTU_ENABLED;
    `STATIC_ASSERT ((`VX_CFG_NUM_TCU_BLOCKS % NUM_SFU_B) == 0, ("NUM_SFU_BLOCKS must divide NUM_TCU_BLOCKS"))

    for (genvar s = 0; s < NUM_SFU_B; ++s) begin : g_unlock_merge
        wire [UNLOCK_REQS-1:0]               req_valid;
        wire [UNLOCK_REQS-1:0][NW_WIDTH-1:0] req_wid;
        for (genvar j = 0; j < TCU_PER_SFU; ++j) begin : g_tcu
            assign req_valid[j] = tcu_unlock_valid[j * NUM_SFU_B + s];
            assign req_wid[j]   = tcu_unlock_wid[j * NUM_SFU_B + s];
        end
    `ifdef VX_CFG_EXT_RTU_ENABLE
        assign req_valid[TCU_PER_SFU] = sfu_unlock_if[s].valid;
        assign req_wid[TCU_PER_SFU]   = sfu_unlock_if[s].wid;
    `endif
        VX_tcu_unlock_merge #(
            .INSTANCE_ID (`SFORMATF(("%s-unlock%0d", INSTANCE_ID, s))),
            .NUM_REQS    (UNLOCK_REQS)
        ) unlock_merge (
            .clk             (clk),
            .reset           (reset),
            .req_valid       (req_valid),
            .req_wid         (req_wid),
            .sched_unlock_if (sched_unlock_if[s])
        );
    end
`endif

endmodule
