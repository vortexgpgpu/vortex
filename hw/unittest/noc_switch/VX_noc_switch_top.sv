// Copyright © 2019-2026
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

// One SM group's switch as the cluster builds it: the group's socket ports
// and uplink lanes flattened to wires, and each lane's delivery taken where
// the lane meets the L2. In the cluster it is taken after the lane's link
// delay, whose output is a register like the switch's, so the delivery
// counter's path starts at a register either way.
module VX_noc_switch_top import VX_gpu_pkg::*; #(
    parameter ADDR_W   = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(L2_WORD_SIZE),
    parameter PORT_REQ_W = 1 + ADDR_W + L2_WORD_SIZE * 9 + `UP(MEM_ATTR_WIDTH) + SOCKET_MEM_ARB_TAG_WIDTH,
    parameter PORT_RSP_W = L2_WORD_SIZE * 8 + SOCKET_MEM_ARB_TAG_WIDTH,
    parameter LANE_REQ_W = 1 + ADDR_W + L2_WORD_SIZE * 9 + `UP(MEM_ATTR_WIDTH) + L2_TAG_WIDTH,
    parameter LANE_RSP_W = L2_WORD_SIZE * 8 + L2_TAG_WIDTH
) (
    input  wire                                     clk,
    input  wire                                     reset,

    input  wire [NOC_GROUP_PORTS-1:0]                    port_req_valid,
    input  wire [NOC_GROUP_PORTS-1:0][PORT_REQ_W-1:0]    port_req_data,
    output wire [NOC_GROUP_PORTS-1:0]                    port_req_ready,
    output wire [NOC_GROUP_PORTS-1:0]                    port_rsp_valid,
    output wire [NOC_GROUP_PORTS-1:0][PORT_RSP_W-1:0]    port_rsp_data,
    input  wire [NOC_GROUP_PORTS-1:0]                    port_rsp_ready,

    output wire [`VX_CFG_NOC_UPLINK_PORTS-1:0]                 lane_req_valid,
    output wire [`VX_CFG_NOC_UPLINK_PORTS-1:0][LANE_REQ_W-1:0] lane_req_data,
    input  wire [`VX_CFG_NOC_UPLINK_PORTS-1:0]                 lane_req_ready,
    input  wire [`VX_CFG_NOC_UPLINK_PORTS-1:0]                 lane_rsp_valid,
    input  wire [`VX_CFG_NOC_UPLINK_PORTS-1:0][LANE_RSP_W-1:0] lane_rsp_data,
    output wire [`VX_CFG_NOC_UPLINK_PORTS-1:0]                 lane_rsp_ready,

    output wire                                     req_empty,
    output wire                                     rsp_empty
);
    localparam NOC_LANES = `VX_CFG_NOC_UPLINK_PORTS;

    `STATIC_ASSERT(`VX_CFG_NOC_GROUP_SIZE != 0, ("the switch exists only with SM groups"))

    VX_mem_bus_if #(
        .DATA_SIZE (L2_WORD_SIZE),
        .TAG_WIDTH (SOCKET_MEM_ARB_TAG_WIDTH)
    ) sm_bus_if[NOC_GROUP_PORTS]();

    VX_mem_bus_if #(
        .DATA_SIZE (L2_WORD_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) lane_bus_if[NOC_LANES]();

    `STATIC_ASSERT($bits(sm_bus_if[0].req_data) == PORT_REQ_W, ("port request width"))
    `STATIC_ASSERT($bits(lane_bus_if[0].req_data) == LANE_REQ_W, ("lane request width"))

    for (genvar p = 0; p < NOC_GROUP_PORTS; ++p) begin : g_ports
        assign sm_bus_if[p].req_valid = port_req_valid[p];
        assign sm_bus_if[p].req_data  = port_req_data[p];
        assign port_req_ready[p]      = sm_bus_if[p].req_ready;
        assign port_rsp_valid[p]      = sm_bus_if[p].rsp_valid;
        assign port_rsp_data[p]       = sm_bus_if[p].rsp_data;
        assign sm_bus_if[p].rsp_ready = port_rsp_ready[p];
    end

    wire [NOC_LANES-1:0]                          deliver_valid;
    wire [NOC_LANES-1:0][`UP(NOC_PORT_BITS)-1:0]  deliver_port;
    wire [NOC_LANES-1:0]                          deliver_token;

    for (genvar l = 0; l < NOC_LANES; ++l) begin : g_lanes
        assign lane_req_valid[l]        = lane_bus_if[l].req_valid;
        assign lane_req_data[l]         = lane_bus_if[l].req_data;
        assign lane_bus_if[l].req_ready = lane_req_ready[l];
        assign lane_bus_if[l].rsp_valid = lane_rsp_valid[l];
        assign lane_bus_if[l].rsp_data  = lane_rsp_data[l];
        assign lane_rsp_ready[l]        = lane_bus_if[l].rsp_ready;

        assign deliver_valid[l] = lane_bus_if[l].req_valid && lane_req_ready[l];
        assign deliver_port[l]  = `UP(NOC_PORT_BITS)'(lane_bus_if[l].req_data.tag);
        assign deliver_token[l] = lane_bus_if[l].req_data.attr[MEM_ATTR_FLUSH_OFFS];
    end

    // the cluster's parameters
    VX_noc_switch #(
        .NUM_PORTS (NOC_GROUP_PORTS),
        .NUM_LANES (NOC_LANES),
        .DATA_SIZE (L2_WORD_SIZE),
        .TAG_WIDTH (SOCKET_MEM_ARB_TAG_WIDTH)
    ) noc_switch (
        .clk           (clk),
        .reset         (reset),
        .port_bus_if   (sm_bus_if),
        .lane_bus_if   (lane_bus_if),
        .deliver_valid (deliver_valid),
        .deliver_port  (deliver_port),
        .deliver_token (deliver_token),
        .req_empty     (req_empty),
        .rsp_empty     (rsp_empty)
    );

endmodule
