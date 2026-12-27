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

// The dispatcher with one launch lane per fetch slot, as the core builds it.
module VX_cta_dispatch_top import VX_gpu_pkg::*; #(
    parameter NUM_LANES = `VX_CFG_FETCH_WIDTH
) (
    input wire                          clk,
    input wire                          reset,

    // KMU bus input (struct fields flattened for C++ testbench driving)
    input  wire                         task_in_valid,
    output wire                         task_in_ready,
    input  wire [PC_BITS-1:0]           in_PC,
    input  wire [31:0]                  in_cta_id,
    input  wire [31:0]                  in_block_idx_x,
    input  wire [31:0]                  in_block_idx_y,
    input  wire [31:0]                  in_block_idx_z,
    input  wire [CTA_TID_WIDTH:0]       in_block_dim_x,
    input  wire [CTA_TID_WIDTH:0]       in_block_dim_y,
    input  wire [CTA_TID_WIDTH:0]       in_block_dim_z,
    input  wire [31:0]                  in_grid_dim_x,
    input  wire [31:0]                  in_grid_dim_y,
    input  wire [31:0]                  in_grid_dim_z,
    input  wire [`VX_CFG_MEM_ADDR_WIDTH-1:0]   in_param,
    input  wire [`VX_CFG_LMEM_LOG_SIZE:0]      in_lmem_size,
    input  wire [CTA_TID_WIDTH:0]       in_block_size,
    input  wire [CTA_TID_WIDTH-1:0]     in_warp_step_x,
    input  wire [CTA_TID_WIDTH-1:0]     in_warp_step_y,
    input  wire [CTA_TID_WIDTH-1:0]     in_warp_step_z,
    input  wire [7:0]                   in_ctx_id,
    // the launch's VX_DCR_KMU_NUM_REGS value, as the KMU latches it
    input  wire [31:0]                  in_num_regs,

`ifdef KMU_LANE_PAYLOAD_ENABLE
    // a header with a lane payload, and the payload beat that follows it
    input  wire                         in_has_payload,
    input  wire                         in_payload_beat,
    input  wire [`VX_CFG_NUM_THREADS-1:0][KMU_LANE_PAYLOAD_BITS-1:0] in_payload,
`endif

    input  wire [`VX_CFG_NUM_WARPS-1:0]        active_warps,
    input  wire                         warp_done,
    input  wire [NW_WIDTH-1:0]          warp_done_wid,

    // Outputs: the warps launched, one per launch lane
    output wire [NUM_LANES-1:0]         cta_fire,
    output wire [NUM_LANES-1:0][NW_WIDTH-1:0] cta_wid,
    output wire [NUM_LANES-1:0][`VX_CFG_NUM_THREADS-1:0] cta_tmask,
    output wire [NUM_LANES-1:0]         cta_init,

    // The warp lane records as they are written, per launch lane: the warp's
    // CTA rank and each lane's launch word (its thread indices {z, y, x}, or a
    // lane payload word)
    output wire [NUM_LANES-1:0]         rec_write,
    output wire [NUM_LANES-1:0][NW_WIDTH-1:0] rec_wid,
    output wire [NUM_LANES-1:0][NW_WIDTH-1:0] rec_rank,
    output wire [NUM_LANES-1:0][`VX_CFG_NUM_THREADS-1:0][LANE_LAUNCH_BITS-1:0] rec_lane,
    // the register layout and fit the dispatcher latched for the running kernel
    output wire [GPR_SET_W-1:0]         layout_size4,
    output wire [`VX_CFG_NUM_WARPS-1:0] resident_mask,
    output wire [NW_WIDTH:0]            resident_warps,
    output wire                         busy
);

    VX_kmu_bus_if kmu_bus();

    // The KMU is not instantiated in this unit test, so the bench supplies the
    // values the dispatcher expects precomputed on the bus:
    //   aligned_lmem_size  — in_lmem_size rounded up to MEM_BLOCK_SIZE.
    //   lmem_slots         — the slots that footprint fits.
    //   cluster_size = 1 — degenerate (1,1,1) cluster, so every block is its own
    //   cluster and always first-of-cluster.
    wire [`VX_CFG_LMEM_LOG_SIZE:0] aligned_lmem_size_w =
        ((`VX_CFG_LMEM_LOG_SIZE+1)'(in_lmem_size) + (`VX_CFG_LMEM_LOG_SIZE+1)'(`VX_CFG_MEM_BLOCK_SIZE-1))
        & ~((`VX_CFG_LMEM_LOG_SIZE+1)'(`VX_CFG_MEM_BLOCK_SIZE-1));

    // The bus carries the launch as a flat data beat; the dispatcher casts it
    // back to kmu_req_t. CTA ids are allocated inside the dispatcher.
    kmu_req_t kmu_req;
    always_comb begin
        kmu_req = '0;
        kmu_req.PC                = in_PC;
        kmu_req.entry             = in_PC;
        kmu_req.param             = in_param;
        kmu_req.ctx_id            = in_ctx_id;
        kmu_req.num_regs          = kmu_num_regs(in_num_regs);
        kmu_req.aligned_lmem_size = aligned_lmem_size_w;
        kmu_req.lmem_slots        = lmem_slots_fit(aligned_lmem_size_w);
        kmu_req.args.grid_dim[0]  = in_grid_dim_x;
        kmu_req.args.grid_dim[1]  = in_grid_dim_y;
        kmu_req.args.grid_dim[2]  = in_grid_dim_z;
        kmu_req.args.block_idx[0] = in_block_idx_x;
        kmu_req.args.block_idx[1] = in_block_idx_y;
        kmu_req.args.block_idx[2] = in_block_idx_z;
        kmu_req.args.block_dim[0] = in_block_dim_x;
        kmu_req.args.block_dim[1] = in_block_dim_y;
        kmu_req.args.block_dim[2] = in_block_dim_z;
        kmu_req.args.block_size   = in_block_size;
        kmu_req.args.warp_step[0] = in_warp_step_x;
        kmu_req.args.warp_step[1] = in_warp_step_y;
        kmu_req.args.warp_step[2] = in_warp_step_z;
        kmu_req.args.cluster_size = (NW_WIDTH+1)'(1);
        kmu_req.args.is_first_of_cluster = 1'b1;
    `ifdef KMU_LANE_PAYLOAD_ENABLE
        kmu_req.has_lane_payload  = in_has_payload;
    `endif
    end

    assign kmu_bus.valid = task_in_valid;
    assign kmu_bus.kind  = KMU_KIND_COMPUTE;
    assign kmu_bus.dest  = '0;
    assign kmu_bus.tail  = 1'b1;
`ifdef KMU_LANE_PAYLOAD_ENABLE
    assign kmu_bus.eop   = in_payload_beat || ~in_has_payload;
    assign kmu_bus.data  = in_payload_beat ? KMU_DATAW'(in_payload) : KMU_DATAW'(kmu_req);
`else
    assign kmu_bus.eop   = 1'b1;
    assign kmu_bus.data  = KMU_DATAW'(kmu_req);
`endif
    assign task_in_ready = kmu_bus.ready;
    `UNUSED_VAR (in_cta_id)

    wire [PC_BITS-1:0]      cta_PC;
    wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] cta_param;

    // The per-CTA context broadcast is unexercised by this bench; each lane's
    // warp record is checked.
    cta_bcast_t                       cta_bcast;
    cta_lane_bcast_t [NUM_LANES-1:0]  cta_lane_bcast;
    gpr_layout_t                      gpr_layout;
    assign layout_size4 = gpr_layout.size4;

    `UNUSED_VAR (cta_PC)
    `UNUSED_VAR (cta_param)
    `UNUSED_VAR (cta_bcast)

    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_rec
        assign rec_write[l] = cta_lane_bcast[l].warp_write;
        assign rec_wid[l]   = cta_lane_bcast[l].warp_waddr;
        assign rec_rank[l]  = cta_lane_bcast[l].warp_wdata.cta_rank;
        assign rec_lane[l]  = cta_lane_bcast[l].warp_wdata.lane_launch;
        `UNUSED_VAR ({cta_lane_bcast[l].id_write, cta_lane_bcast[l].id_wid, cta_lane_bcast[l].id_cta})
    end

    VX_cta_dispatch #(
        .NUM_LANES (NUM_LANES)
    ) cta_dispatch (
        .clk           (clk),
        .reset         (reset),
        .kmu_bus_if    (kmu_bus),
        .active_warps  (active_warps),
        .warp_done     (warp_done),
        .warp_done_wid (warp_done_wid),
        .cta_fire      (cta_fire),
        .cta_wid       (cta_wid),
        .cta_PC        (cta_PC),
        .cta_tmask     (cta_tmask),
        .cta_param     (cta_param),
        .cta_init      (cta_init),
        .cta_bcast     (cta_bcast),
        .cta_lane_bcast(cta_lane_bcast),
        .gpr_layout    (gpr_layout),
        .resident_mask (resident_mask),
        .resident_warps(resident_warps),
        .busy          (busy)
    );

endmodule
