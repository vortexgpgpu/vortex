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

    output wire                             busy
);

    VX_kmu_bus_if kmu_bus_if();

    // Tie off ready so KMU advances through CTAs immediately
    assign kmu_bus_if.ready = 1'b1;

    `UNUSED_VAR (kmu_bus_if.valid)
    `UNUSED_VAR (kmu_bus_if.kind)
    `UNUSED_VAR (kmu_bus_if.eop)
    `UNUSED_VAR (kmu_bus_if.dest)
    kmu_req_t kmu_req;
    assign kmu_req = kmu_req_t'(kmu_bus_if.data[$bits(kmu_req_t)-1:0]);
    assign ctx_id  = kmu_req.ctx_id;
    `UNUSED_VAR (kmu_req)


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

