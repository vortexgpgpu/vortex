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

module VX_kmu_top import VX_gpu_pkg::*;
(
    input wire                              clk,
    input wire                              reset,

    // DCR request interface
    input  wire                             dcr_req_valid,
    input  wire                             dcr_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0]     dcr_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0]     dcr_req_data,

    // Start trigger: pulse high for one cycle to begin CTA dispatch
    input  wire                             start,

    // The launch context the KMU stamps on its CTAs
    output wire [KMU_CTX_ID_BITS-1:0]       ctx_id,

    // The draw kick (grid-less start), the context it carries, and the raster
    // engines' ready, which the test holds off
    output wire                             kick_valid,
    output wire [KMU_CTX_ID_BITS-1:0]       kick_ctx_id,
    input  wire                             kick_ready,

    // A second launch master beside the KMU, merged with it as the cluster
    // merges the raster engines' launches: its messages are a header then a
    // payload beat (eop), tagged in the low data bits.
    input  wire                             pm_valid,
    input  wire                             pm_eop,
    input  wire [15:0]                      pm_tag,
    output wire                             pm_ready,

    // the merged launch stream
    output wire                             out_valid,
    output wire                             out_kind,
    output wire                             out_eop,
    // the merged beat's launch-tail bit (the grid's last wave binds late)
    output wire                             out_tail,
    output wire [15:0]                      out_tag,
    input  wire                             out_ready,

    output wire                             busy
);

    VX_kmu_bus_if kmu_bus_if();

    kmu_req_t kmu_req;
    assign kmu_req = kmu_req_t'(kmu_bus_if.data[$bits(kmu_req_t)-1:0]);
    assign ctx_id  = kmu_req.ctx_id;
    `UNUSED_VAR (kmu_req)

    VX_kmu_bus_if merge_in_if[2]();
    VX_kmu_bus_if merge_out_if[1]();

    assign merge_in_if[0].valid = kmu_bus_if.valid;
    assign merge_in_if[0].kind  = kmu_bus_if.kind;
    assign merge_in_if[0].eop   = kmu_bus_if.eop;
    assign merge_in_if[0].dest  = kmu_bus_if.dest;
    assign merge_in_if[0].tail  = kmu_bus_if.tail;
    assign merge_in_if[0].data  = kmu_bus_if.data;
    assign kmu_bus_if.ready     = merge_in_if[0].ready;

    assign merge_in_if[1].valid = pm_valid;
    assign merge_in_if[1].kind  = KMU_KIND_FRAGMENT;
    assign merge_in_if[1].eop   = pm_eop;
    assign merge_in_if[1].dest  = '0;
    assign merge_in_if[1].tail  = 1'b1;
    assign merge_in_if[1].data  = KMU_DATAW'(pm_tag);
    assign pm_ready             = merge_in_if[1].ready;

    VX_kmu_bus_arb #(
        .NUM_INPUTS  (2),
        .NUM_OUTPUTS (1),
        .ARBITER     ("R"),
        .OUT_BUF     (3)
    ) kmu_merge (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (merge_in_if),
        .bus_out_if (merge_out_if)
    );

    assign out_valid = merge_out_if[0].valid;
    assign out_kind  = merge_out_if[0].kind;
    assign out_eop   = merge_out_if[0].eop;
    assign out_tail  = merge_out_if[0].tail;
    assign out_tag   = merge_out_if[0].data[15:0];
    assign merge_out_if[0].ready = out_ready;
    `UNUSED_VAR (merge_out_if[0].dest)
    `UNUSED_VAR (merge_out_if[0].data)


    VX_raster_launch_if raster_launch_if();
    assign raster_launch_if.ready = kick_ready;
    assign kick_valid  = raster_launch_if.valid;
    assign kick_ctx_id = raster_launch_if.ctx_id;

    VX_kmu kmu (
        .clk           (clk),
        .reset         (reset),
        .dcr_req_valid (dcr_req_valid),
        .dcr_req_rw    (dcr_req_rw),
        .dcr_req_addr  (dcr_req_addr),
        .dcr_req_data  (dcr_req_data),
        .start         (start),
        .busy          (busy),
        .raster_launch_if (raster_launch_if),
        .kmu_bus_if    (kmu_bus_if)
    );

endmodule

