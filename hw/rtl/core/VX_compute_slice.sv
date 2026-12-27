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

// A frontend slice and its backend slice: the warps with wid mod ISSUE_WIDTH ==
// slice_id carried through fetch, decode, issue, execute and commit. Used when
// the fetch, issue and every execution-unit width are equal, so frontend slice i
// serves only issue slice i and the blocks of slice i, and the two meet
// directly. Only the core scheduler, the icache, the memory system and the
// shared SFU/TCU services are reached through the ports.
module VX_compute_slice import VX_gpu_pkg::*;
`ifdef VX_CFG_EXT_TCU_ENABLE
import VX_tcu_pkg::*;
`endif
#(
    parameter `STRING INSTANCE_ID = "",
    parameter `STRING SLICE_STR   = ""
) (
    `SCOPE_IO_DECL

    input wire              clk,
    input wire              reset,
    input gpr_layout_t     gpr_layout,

    input wire [CORE_ID_WIDTH-1:0] core_id,
    input wire [ISSUE_ISW_W-1:0]   slice_id,

`ifdef PERF_ENABLE
    output fetch_perf_t     fetch_perf,
    output issue_perf_t     issue_perf,
`endif

    // core scheduler and icache
    VX_slice_sched_if.slave slice_sched_if,
    VX_mem_bus_if.master    icache_bus_if,
`ifdef VX_CFG_ICACHE_L0_ENABLE
    input wire              icache_flush,
`ifdef PERF_ENABLE
    output wire             perf_icache_req_fire,
    output wire             perf_icache_rsp_fire,
`endif
`endif
    output wire [PER_ISSUE_WARPS-1:0] committed_wis,

    // core scheduler state
    input wire [PERF_CTR_BITS-1:0] cycles,
    input wire [PERF_CTR_BITS-1:0] instret,
    input wire [`VX_CFG_NUM_WARPS-1:0] active_warps,
    input wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] all_lsu_sched_empty,
    input wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] all_lsu_sched_sent,
    input wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] all_lsu_store_empty,
    input wire [MMU_EMPTY_W-1:0] mmu_empty,
    input cta_bcast_t       cta_bcast,
`ifdef VX_CFG_VM_ENABLE
    input wire [`VX_CFG_XLEN-1:0] satp,
    output wire             satp_wr_valid,
    output wire [INST_SFU_BITS-1:0] satp_wr_op,
    output wire [`VX_CFG_XLEN-1:0] satp_wr_src,
`endif
    input wire [`VX_CFG_XLEN-1:0] mtvec,
    output wire             mtvec_wr_valid,
    output wire [`VX_CFG_XLEN-1:0] mtvec_wr_data,

    // LSU
`ifdef PERF_ENABLE
    output wire [`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_rd_req_fire,
    output wire [`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_wr_req_fire,
    output wire [`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_rsp_fire,
    output wire [PERF_CTR_BITS-1:0] lsu_coalescer_misses,
`endif
    output wire             lsu_sched_empty,
    output wire             lsu_sched_sent,
    output wire             lsu_store_empty,
    output wire             lsu_busy,
`ifdef VX_CFG_LMEM_ENABLE
    VX_lsu_mem_if.master    lmem_if,
`endif
    VX_mem_bus_if.master    dcache_bus_if [DCACHE_CHANNELS],

    // SFU
`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dxa_req_bus_if.master dxa_req_bus_if,
`endif
`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_bus_if.master    tex_bus_if,
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_bus_if.master    rtu_bus_if,
`endif

    // TCU
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    VX_execute_if.tap       tcu_exec_if,
    input wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]   tcu_bbuf_rs2_data,
    input wire              tcu_bbuf_ready,
    input wire              tcu_cta_conflict,
    VX_mem_bus_if.master    tcu_abuf_lmem_if,
`ifdef TCU_WARP_WGMMA_ENABLE
    VX_txbar_bus_if.master  tcu_txbar_bus_if,
`endif
`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] tcu_abuf_stalls,
    output wire [PERF_CTR_BITS-1:0] tcu_abuf_lmem_reads,
`endif
`endif
`ifdef VX_CFG_TCU_UMMA_ENABLE
    VX_tcu_job_if.block     tcu_job_if,
`endif
`ifdef VX_CFG_TCU_TMEM_ENABLE
    VX_tcu_job_if.block     tcu_job_if,
`endif

    // core-wide warp control
    VX_warp_shared_if.master warp_shared_if
);
    `STATIC_ASSERT (COMPUTE_SLICES, ("invalid parameter"))

    localparam SW = PER_FETCH_WARPS;

    `SCOPE_IO_SWITCH (2);

    VX_decode_if        decode_if();
    VX_branch_ctl_if    branch_ctl_if();
    VX_warp_ctl_if      warp_ctl_if();
    VX_sched_csr_if     sched_csr_if();
`ifdef VX_SCHED_UNLOCK_ENABLE
    VX_sched_unlock_if  sched_unlock_if();
`endif

    wire warp_issued;
    wire [ISSUE_WIS_W-1:0] warp_issued_wis;

    // slice-local view of the frontend slice's ports: block i serves only frontend slice
    // i, and a warp's fetch-local and issue-local ids are the same
    sched_branch_t [0:0] branch;
    sched_wctl_t [0:0] wctl;
    wire [0:0][NW_WIDTH-1:0] dvstack_wid;
    wire [0:0][DV_STACK_SIZEW-1:0] dvstack_ptr;
    wire [0:0][`VX_CFG_MEM_ADDR_WIDTH-1:0] dvstack_mscratch;
    wire [0:0][NW_WIDTH-1:0] csr_rd_wid;
    sched_csr_rd_t [0:0] csr_rd;
    sched_csr_wr_t [0:0] csr_wr;
`ifdef VX_SCHED_UNLOCK_ENABLE
    wire [0:0] sched_unlock_valid;
    wire [0:0][NW_WIDTH-1:0] sched_unlock_wid;
`endif
    wire [SW-1:0] issued;
    wire [SW-1:0] pending_alm_empty;

    // The core-wide accounting retires an exiting warp when the shared unit grants
    // its exit request. With several requesters, the slice sees that grant on its
    // own request (registered toward the unit) and retires the warp in the same
    // cycle, so the retirement does not cross the core's arbiter; with a sole
    // requester, the core's retirement is already registered.
    VX_slice_sched_if fs_sched_if();

    assign fs_sched_if.cta_fire         = slice_sched_if.cta_fire;
    assign fs_sched_if.cta_lid          = slice_sched_if.cta_lid;
    assign fs_sched_if.cta_PC           = slice_sched_if.cta_PC;
    assign fs_sched_if.cta_tmask        = slice_sched_if.cta_tmask;
    assign fs_sched_if.cta_param        = slice_sched_if.cta_param;
    assign fs_sched_if.cta_init         = slice_sched_if.cta_init;
    assign fs_sched_if.warp_write       = slice_sched_if.warp_write;
    assign fs_sched_if.warp_waddr       = slice_sched_if.warp_waddr;
    assign fs_sched_if.warp_wdata       = slice_sched_if.warp_wdata;
    assign fs_sched_if.id_write         = slice_sched_if.id_write;
    assign fs_sched_if.id_waddr         = slice_sched_if.id_waddr;
    assign fs_sched_if.id_wdata         = slice_sched_if.id_wdata;
    assign fs_sched_if.wspawn_apply     = slice_sched_if.wspawn_apply;
    assign fs_sched_if.wspawn_wmask     = slice_sched_if.wspawn_wmask;
    assign fs_sched_if.wspawn_pc        = slice_sched_if.wspawn_pc;
    assign fs_sched_if.wspawn_src       = slice_sched_if.wspawn_src;
    assign fs_sched_if.wspawn_src_lid   = slice_sched_if.wspawn_src_lid;
    assign fs_sched_if.wspawn_mscratch  = slice_sched_if.wspawn_mscratch;
    assign fs_sched_if.bar_unlock_valid = slice_sched_if.bar_unlock_valid;
    assign fs_sched_if.bar_unlock_mask  = slice_sched_if.bar_unlock_mask;
    assign fs_sched_if.slice_ibuf_full  = slice_sched_if.slice_ibuf_full;
    assign fs_sched_if.mtvec            = slice_sched_if.mtvec;
`ifdef EXT_SCHED_TIMEOUT_DUMP
    assign fs_sched_if.timeout_dump     = slice_sched_if.timeout_dump;
`endif

    if (SLICE_RETIRE) begin : g_retire
        assign fs_sched_if.retire_valid = warp_shared_if.req_valid && warp_shared_if.req_ready
                                       && (warp_shared_if.req_data.kind == WSH_EXIT);
        assign fs_sched_if.retire_lid   = wid_to_wfs(warp_shared_if.req_data.wid);
        `UNUSED_VAR ({slice_sched_if.retire_valid, slice_sched_if.retire_lid})
    end else begin : g_retire_core
        assign fs_sched_if.retire_valid = slice_sched_if.retire_valid;
        assign fs_sched_if.retire_lid   = slice_sched_if.retire_lid;
    end

    assign slice_sched_if.active           = fs_sched_if.active;
    assign slice_sched_if.stalled          = fs_sched_if.stalled;
    assign slice_sched_if.ibuf_full        = fs_sched_if.ibuf_full;
    assign slice_sched_if.pending_empty    = fs_sched_if.pending_empty;
    assign slice_sched_if.branch_valid     = fs_sched_if.branch_valid;
    assign slice_sched_if.divergence       = fs_sched_if.divergence;
    assign slice_sched_if.sched_valid_room = fs_sched_if.sched_valid_room;
    assign slice_sched_if.sched_valid_full = fs_sched_if.sched_valid_full;
    assign slice_sched_if.sched_fire       = fs_sched_if.sched_fire;
    assign slice_sched_if.sched_tmask      = fs_sched_if.sched_tmask;

    VX_frontend_slice #(
        .INSTANCE_ID (INSTANCE_ID),
        .SLICE_STR   ((`VX_CFG_FETCH_WIDTH > 1) ? SLICE_STR : "")
    ) frontend_slice (
        `SCOPE_IO_BIND (0)
        .clk               (clk),
        .reset             (reset),
        .core_id           (core_id),
        .slice_id          (FETCH_FSW_W'(slice_id)),
    `ifdef PERF_ENABLE
        .fetch_perf        (fetch_perf),
    `endif
        .slice_sched_if    (fs_sched_if),
        .icache_bus_if     (icache_bus_if),
    `ifdef VX_CFG_ICACHE_L0_ENABLE
        .icache_flush      (icache_flush),
    `ifdef PERF_ENABLE
        .perf_icache_req_fire (perf_icache_req_fire),
        .perf_icache_rsp_fire (perf_icache_rsp_fire),
    `endif
    `endif
        .decode_if         (decode_if),
        .branch            (branch),
        .wctl              (wctl),
        .dvstack_wid       (dvstack_wid),
        .dvstack_ptr       (dvstack_ptr),
        .dvstack_mscratch  (dvstack_mscratch),
        .csr_rd_wid        (csr_rd_wid),
        .csr_rd            (csr_rd),
        .csr_wr            (csr_wr),
    `ifdef VX_SCHED_UNLOCK_ENABLE
        .sched_unlock_valid (sched_unlock_valid),
        .sched_unlock_wid   (sched_unlock_wid),
    `endif
        .issued            (issued),
        .committed         (committed_wis),
        .pending_alm_empty (pending_alm_empty)
    );

    for (genvar l = 0; l < SW; ++l) begin : g_issued
        assign issued[l] = warp_issued && (warp_issued_wis == ISSUE_WIS_W'(l));
    end

    assign branch[0].valid      = branch_ctl_if.valid;
    assign branch[0].wid        = branch_ctl_if.wid;
    assign branch[0].taken      = branch_ctl_if.taken;
    assign branch[0].dest       = branch_ctl_if.dest;
    assign branch[0].is_trap    = branch_ctl_if.is_trap;
    assign branch[0].is_mret    = branch_ctl_if.is_mret;
    assign branch[0].trap_cause = branch_ctl_if.trap_cause;

    assign wctl[0].tmc_valid    = warp_ctl_if.tmc_valid;
    assign wctl[0].split_valid  = warp_ctl_if.split_valid;
    assign wctl[0].sjoin_valid  = warp_ctl_if.sjoin_valid;
    assign wctl[0].wsync_valid  = warp_ctl_if.wsync_valid;
    assign wctl[0].wid          = warp_ctl_if.wid;
    assign wctl[0].tmc          = warp_ctl_if.tmc;
    assign wctl[0].split        = warp_ctl_if.split;
    assign wctl[0].sjoin        = warp_ctl_if.sjoin;
    assign dvstack_wid[0]       = warp_ctl_if.dvstack_wid;
    assign warp_ctl_if.dvstack_ptr = dvstack_ptr[0];
    assign warp_ctl_if.mscratch    = dvstack_mscratch[0];
    assign warp_ctl_if.warp_pending_alm_empty = pending_alm_empty;
    assign warp_ctl_if.lsu_sched_empty        = all_lsu_sched_empty;
    assign warp_ctl_if.lsu_sched_sent         = all_lsu_sched_sent;
    assign warp_ctl_if.lsu_store_empty        = all_lsu_store_empty;
    assign warp_ctl_if.mmu_empty              = mmu_empty;

    assign csr_rd_wid[0]        = sched_csr_if.csr_rd_wid;
    assign csr_wr[0].valid      = sched_csr_if.csr_wr_valid;
    assign csr_wr[0].wid        = sched_csr_if.csr_wr_wid;
    assign csr_wr[0].data       = sched_csr_if.csr_wr_data;
    assign csr_wr[0].trap_valid = sched_csr_if.trap_csr_wr_valid;
    assign csr_wr[0].trap_data  = sched_csr_if.trap_csr_wr_data;

    assign sched_csr_if.cycles       = cycles;
    assign sched_csr_if.instret      = instret;
    assign sched_csr_if.active_warps = active_warps;
    assign sched_csr_if.thread_mask  = csr_rd[0].thread_mask;
    assign sched_csr_if.mscratch     = csr_rd[0].mscratch;
    assign sched_csr_if.csr_mstatus  = csr_rd[0].mstatus;
    assign sched_csr_if.csr_mepc     = csr_rd[0].mepc;
    assign sched_csr_if.csr_mcause   = csr_rd[0].mcause;
    assign sched_csr_if.cta_rank     = csr_rd[0].cta_rank;
    assign sched_csr_if.cta_lane     = csr_rd[0].cta_lane;
`ifdef VX_CFG_VM_ENABLE
    assign sched_csr_if.csr_satp     = satp;
    assign satp_wr_valid             = sched_csr_if.satp_wr_valid;
    assign satp_wr_op                = sched_csr_if.satp_wr_op;
    assign satp_wr_src               = sched_csr_if.satp_wr_src;
`endif
    assign sched_csr_if.csr_mtvec    = mtvec;
    assign mtvec_wr_valid            = sched_csr_if.mtvec_wr_valid;
    assign mtvec_wr_data             = sched_csr_if.mtvec_wr_data;

`ifdef VX_SCHED_UNLOCK_ENABLE
    assign sched_unlock_valid[0] = sched_unlock_if.valid;
    assign sched_unlock_wid[0]   = sched_unlock_if.wid;
`endif

    VX_backend_slice #(
        .INSTANCE_ID (INSTANCE_ID),
        .SLICE_STR   (SLICE_STR)
    ) backend_slice (
        `SCOPE_IO_BIND (1)
        .clk                  (clk),
        .reset                (reset),
        .gpr_layout (gpr_layout),
        .core_id              (core_id),
        .slice_id             (slice_id),
    `ifdef PERF_ENABLE
        .issue_perf           (issue_perf),
    `endif
        .decode_if            (decode_if),
        .warp_issued          (warp_issued),
        .warp_issued_wis      (warp_issued_wis),
        .committed_wis        (committed_wis),
        .branch_ctl_if        (branch_ctl_if),
        .warp_ctl_if          (warp_ctl_if),
        .sched_csr_if         (sched_csr_if),
    `ifdef VX_SCHED_UNLOCK_ENABLE
        .sched_unlock_if      (sched_unlock_if),
    `endif
    `ifdef PERF_ENABLE
        .lsu_perf_rd_req_fire (lsu_perf_rd_req_fire),
        .lsu_perf_wr_req_fire (lsu_perf_wr_req_fire),
        .lsu_perf_rsp_fire    (lsu_perf_rsp_fire),
        .lsu_coalescer_misses (lsu_coalescer_misses),
    `endif
        .lsu_sched_empty      (lsu_sched_empty),
        .lsu_sched_sent       (lsu_sched_sent),
        .lsu_store_empty      (lsu_store_empty),
        .lsu_busy             (lsu_busy),
    `ifdef VX_CFG_LMEM_ENABLE
        .lmem_if              (lmem_if),
    `endif
        .dcache_bus_if        (dcache_bus_if),
    `ifdef VX_CFG_EXT_DXA_ENABLE
        .dxa_req_bus_if       (dxa_req_bus_if),
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .tex_bus_if           (tex_bus_if),
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        .rtu_bus_if           (rtu_bus_if),
    `endif
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        .tcu_exec_if          (tcu_exec_if),
        .tcu_bbuf_rs2_data    (tcu_bbuf_rs2_data),
        .tcu_bbuf_ready       (tcu_bbuf_ready),
        .tcu_cta_conflict     (tcu_cta_conflict),
        .tcu_abuf_lmem_if     (tcu_abuf_lmem_if),
    `ifdef TCU_WARP_WGMMA_ENABLE
        .tcu_txbar_bus_if     (tcu_txbar_bus_if),
    `endif
    `ifdef PERF_ENABLE
        .tcu_abuf_stalls      (tcu_abuf_stalls),
        .tcu_abuf_lmem_reads  (tcu_abuf_lmem_reads),
    `endif
    `endif
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        .tcu_job_if           (tcu_job_if),
    `endif
    `ifdef VX_CFG_TCU_TMEM_ENABLE
        .tcu_job_if           (tcu_job_if),
    `endif
        .warp_shared_if       (warp_shared_if),
        .cta_bcast            (cta_bcast)
    );

endmodule
