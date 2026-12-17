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

interface VX_sched_csr_if import VX_gpu_pkg::*; ();

    wire [PERF_CTR_BITS-1:0]        cycles;
    wire [PERF_CTR_BITS-1:0]        instret;
    wire [`VX_CFG_NUM_WARPS-1:0]    active_warps;
    wire [`VX_CFG_NUM_WARPS-1:0]    warp_launch;  // warps launching this cycle
    wire [`VX_CFG_NUM_THREADS-1:0]  thread_mask;  // selected by csr_rd_wid

    // Read port: slave sends wid, master returns the selected warp's mscratch
    // and CTA rank.
    logic [NW_WIDTH-1:0]            csr_rd_wid;
    logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] mscratch;
    logic [NW_WIDTH-1:0]            cta_rank;
    // Per-lane launch record; the CSR unit reads the view (thread index or fragment
    // stamp) the accessed CSR needs.
    cta_lane_t [`VX_CFG_NUM_THREADS-1:0] cta_lane;

`ifdef VX_CFG_VM_ENABLE
    logic [`VX_CFG_XLEN-1:0]        csr_satp;
    // SATP write: the CSR operation and its source; the master applies the
    // read-modify-write.
    logic                           satp_wr_valid;
    logic [INST_SFU_BITS-1:0]       satp_wr_op;
    logic [`VX_CFG_XLEN-1:0]        satp_wr_src;
`endif

    // Write port: slave notifies scheduler of MSCRATCH CSR writes
    logic                           csr_wr_valid;
    logic [NW_WIDTH-1:0]            csr_wr_wid;
    logic [`VX_CFG_MEM_ADDR_WIDTH-1:0]     csr_wr_data;

    // The per-warp trap CSRs (mstatus, mepc, mcause) live in the warp
    // schedulers, which own warp PC redirection. Reads are returned already
    // selected by csr_rd_wid; csrw writes are forwarded here as a one-hot
    // {mstatus, mcause, mepc}. csr_wr_wid is shared with mscratch.
    logic [`VX_CFG_XLEN-1:0]               csr_mstatus;
    logic [`VX_CFG_XLEN-1:0]               csr_mepc;
    logic [`VX_CFG_XLEN-1:0]               csr_mcause;
    logic [NUM_TRAP_CSRS-1:0]       trap_csr_wr_valid;
    logic [`VX_CFG_XLEN-1:0]               trap_csr_wr_data;
    // An mstatus access stalls its warp from decode; this releases it (csr_wr_wid).
    logic                           csr_unlock;

    // The per-core mtvec lives in the core scheduler, as SATP does.
    logic [`VX_CFG_XLEN-1:0]               csr_mtvec;
    logic                           mtvec_wr_valid;
    logic [`VX_CFG_XLEN-1:0]               mtvec_wr_data;

    modport master (
        output cycles,
        output instret,
        output active_warps,
        output warp_launch,
        output thread_mask,
        output mscratch,
        output cta_rank,
        output cta_lane,
        output csr_mstatus,
        output csr_mtvec,
        output csr_mepc,
        output csr_mcause,
    `ifdef VX_CFG_VM_ENABLE
        output csr_satp,
        input  satp_wr_valid,
        input  satp_wr_op,
        input  satp_wr_src,
    `endif
        input  csr_rd_wid,
        input  csr_wr_valid,
        input  csr_wr_wid,
        input  csr_wr_data,
        input  trap_csr_wr_valid,
        input  trap_csr_wr_data,
        input  csr_unlock,
        input  mtvec_wr_valid,
        input  mtvec_wr_data
    );

    modport slave (
        input  cycles,
        input  instret,
        input  active_warps,
        input  warp_launch,
        input  thread_mask,
        input  mscratch,
        input  cta_rank,
        input  cta_lane,
        input  csr_mstatus,
        input  csr_mtvec,
        input  csr_mepc,
        input  csr_mcause,
    `ifdef VX_CFG_VM_ENABLE
        input  csr_satp,
        output satp_wr_valid,
        output satp_wr_op,
        output satp_wr_src,
    `endif
        output csr_rd_wid,
        output csr_wr_valid,
        output csr_wr_wid,
        output csr_wr_data,
        output trap_csr_wr_valid,
        output trap_csr_wr_data,
        output csr_unlock,
        output mtvec_wr_valid,
        output mtvec_wr_data
    );

endinterface
