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

// The KMU alone for synthesis: every port of VX_kmu on a wire, so nothing it
// drives is pruned (VX_kmu_top, the simulation bench, keeps 16 bits of the
// launch stream and adds a second launch master).
module VX_kmu_unit_top import VX_gpu_pkg::*; (
    input  wire                         clk,
    input  wire                         reset,

    input  wire                         dcr_req_valid,
    input  wire                         dcr_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0] dcr_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0] dcr_req_data,

    input  wire                         start,
    output wire                         busy,

`ifdef VX_CFG_EXT_RASTER_ENABLE
    output wire                         kick_valid,
    output wire [KMU_CTX_ID_BITS-1:0]   kick_ctx_id,
    input  wire                         kick_ready,
`endif

    output wire                         out_valid,
    output wire                         out_kind,
    output wire                         out_eop,
    output wire [KMU_DEST_W-1:0]        out_dest,
    output wire                         out_tail,
    output wire [KMU_DATAW-1:0]         out_data,
    input  wire                         out_ready
);
    VX_kmu_bus_if kmu_bus_if();

    assign out_valid        = kmu_bus_if.valid;
    assign out_kind         = kmu_bus_if.kind;
    assign out_eop          = kmu_bus_if.eop;
    assign out_dest         = kmu_bus_if.dest;
    assign out_tail         = kmu_bus_if.tail;
    assign out_data         = kmu_bus_if.data;
    assign kmu_bus_if.ready = out_ready;

`ifdef VX_CFG_EXT_RASTER_ENABLE
    VX_raster_launch_if raster_launch_if();
    assign kick_valid             = raster_launch_if.valid;
    assign kick_ctx_id            = raster_launch_if.ctx_id;
    assign raster_launch_if.ready = kick_ready;
`endif

    VX_kmu #(
        .INSTANCE_ID ("kmu_unit_top")
    ) kmu (
        .clk           (clk),
        .reset         (reset),
        .dcr_req_valid (dcr_req_valid),
        .dcr_req_rw    (dcr_req_rw),
        .dcr_req_addr  (dcr_req_addr),
        .dcr_req_data  (dcr_req_data),
        .start         (start),
        .busy          (busy),
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        .raster_launch_if (raster_launch_if),
    `endif
        .kmu_bus_if    (kmu_bus_if)
    );

endmodule
