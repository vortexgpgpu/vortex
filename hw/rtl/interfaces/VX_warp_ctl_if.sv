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

interface VX_warp_ctl_if import VX_gpu_pkg::*; ();

    wire tmc_valid;
    wire split_valid;
    wire sjoin_valid;
    // The warp may resume: a WSYNC, a barrier arrival or a FRAG_RELEASE has
    // drained what it waits for.
    wire wsync_valid;
    wire [NW_WIDTH-1:0] wid;
    tmc_t     tmc;
    split_t   split;
    join_t    sjoin;

    // Pipeline drain status of the scheduler's warps, by SFU-block-local warp id
    wire [SFU_BLOCK_WARPS-1:0] warp_pending_alm_empty;

    // Each LSU block's memory scheduler is empty, and the data path has
    // drained (no waiting core request, no request in the dMMU or link, no
    // store in a shared dcache input arbiter for this core, and none of the
    // block's stores in the dcache's request stages). VX_wctl_unit ANDs
    // those of the LSU blocks that serve the warp, MMU bits included, to
    // gate BAR (both vx_barrier and vx_barrier_arrive)
    // so the barrier acts as a SMEM/GMEM fence — the warp's pending LSU memory
    // ops finish before it suspends or its barrier arrival is registered.
    // This is the CUDA __syncthreads / OpenCL barrier(CLK_LOCAL_MEM_FENCE)
    // contract.
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_sched_empty;
    wire [MMU_EMPTY_W-1:0] mmu_empty;

    // Each LSU scheduler has sent all accepted requests. Only read replies
    // may still be pending. With VX_CFG_BAR_DRAIN_SCOPE, a blocking BAR
    // uses this instead of lsu_sched_empty because warp_pending_alm_empty
    // covers the warp's own loads. Tied low when the option is off.
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_sched_sent;

    // Each LSU block's store path has handed its requests to the L1 and local
    // memory, past the last point where two blocks' requests can reorder. BAR
    // waits for it on the warp's blocks, so a peer warp past the barrier sees
    // this warp's stores.
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_store_empty;

    // IPDOM stack address and mscratch of the warp at dvstack_wid
    wire [NW_WIDTH-1:0] dvstack_wid;
    wire [DV_STACK_SIZEW-1:0] dvstack_ptr;
    wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] mscratch;

    modport master (
        output tmc_valid,
        output split_valid,
        output sjoin_valid,
        output wsync_valid,
        output wid,
        output tmc,
        output split,
        output sjoin,
        input  warp_pending_alm_empty,
        input  lsu_sched_empty,
        input  lsu_sched_sent,
        input  lsu_store_empty,
        input  mmu_empty,
        output dvstack_wid,
        input  dvstack_ptr,
        input  mscratch
    );

    modport slave (
        input  tmc_valid,
        input  split_valid,
        input  sjoin_valid,
        input  wsync_valid,
        input  wid,
        input  tmc,
        input  split,
        input  sjoin,
        output warp_pending_alm_empty,
        output lsu_sched_empty,
        output lsu_sched_sent,
        output lsu_store_empty,
        output mmu_empty,
        input  dvstack_wid,
        output dvstack_ptr,
        output mscratch
    );

endinterface
