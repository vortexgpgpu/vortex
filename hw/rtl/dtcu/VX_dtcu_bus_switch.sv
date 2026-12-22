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

// DTCU start bus switch: sends a start request to the engine it names and
// brings the tickets of both engines back on the one input bus.

module VX_dtcu_bus_switch import VX_gpu_pkg::*; #(
    parameter TAG_WIDTH = 1
) (
    input wire              clk,
    input wire              reset,

    VX_dtcu_bus_if.slave    bus_in_if,
    VX_dtcu_bus_if.master   socket_bus_if,  // engine = 0
    VX_dtcu_bus_if.master   cluster_bus_if  // engine = 1
);
    localparam RSP_DATAW = TAG_WIDTH + 32;

    wire sel = bus_in_if.req_data.engine;

    assign socket_bus_if.req_valid  = bus_in_if.req_valid && ~sel;
    assign socket_bus_if.req_data   = bus_in_if.req_data;
    assign cluster_bus_if.req_valid = bus_in_if.req_valid && sel;
    assign cluster_bus_if.req_data  = bus_in_if.req_data;
    assign bus_in_if.req_ready      = sel ? cluster_bus_if.req_ready : socket_bus_if.req_ready;

    wire [1:0]                rsp_valid_in;
    wire [1:0][RSP_DATAW-1:0] rsp_data_in;
    wire [1:0]                rsp_ready_in;

    assign rsp_valid_in[0] = socket_bus_if.rsp_valid;
    assign rsp_data_in[0]  = {socket_bus_if.rsp_data.tag, socket_bus_if.rsp_data.ticket};
    assign socket_bus_if.rsp_ready = rsp_ready_in[0];

    assign rsp_valid_in[1] = cluster_bus_if.rsp_valid;
    assign rsp_data_in[1]  = {cluster_bus_if.rsp_data.tag, cluster_bus_if.rsp_data.ticket};
    assign cluster_bus_if.rsp_ready = rsp_ready_in[1];

    VX_stream_arb #(
        .NUM_INPUTS  (2),
        .NUM_OUTPUTS (1),
        .DATAW       (RSP_DATAW),
        .ARBITER     ("R"),
        .OUT_BUF     (0)
    ) rsp_arb (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (rsp_valid_in),
        .ready_in  (rsp_ready_in),
        .data_in   (rsp_data_in),
        .data_out  ({bus_in_if.rsp_data.tag, bus_in_if.rsp_data.ticket}),
        .valid_out (bus_in_if.rsp_valid),
        .ready_out (bus_in_if.rsp_ready),
        `UNUSED_PIN (sel_out)
    );

endmodule
