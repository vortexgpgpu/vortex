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

// The socket's DXA-lane arbiter (VX_socket g_dxa_lane): dcache bank i (input 0)
// and DXA issue lane i (input 1) on memory port i, fixed priority, no buffers.
module VX_dxa_lane_arb_top import VX_gpu_pkg::*; #(
    parameter TAG_WIDTH = 12, // tag value bits (the uuid field is held at 0)
    parameter DATA_SIZE = 4
) (
    input  wire                  clk,
    input  wire                  reset,
    input  wire [1:0]            in_valid,
    input  wire [1:0][31:0]      in_addr,
    input  wire [1:0][TAG_WIDTH-1:0] in_tag,
    output wire [1:0]            in_ready,
    output wire                  out_valid,
    output wire [31:0]           out_addr,
    output wire [TAG_WIDTH:0]    out_tag,
    input  wire                  out_ready,
    input  wire                  rsp_valid,
    input  wire [TAG_WIDTH:0]    rsp_tag,
    output wire                  rsp_ready,
    output wire [1:0]            in_rsp_valid,
    output wire [1:0][TAG_WIDTH-1:0] in_rsp_tag,
    input  wire [1:0]            in_rsp_ready
);
    localparam AW = 32;
    localparam TW = UUID_WIDTH + TAG_WIDTH;
    VX_mem_bus_if #(.DATA_SIZE (DATA_SIZE), .TAG_WIDTH (TW), .ADDR_WIDTH (AW)) arb_in_if[2]();
    VX_mem_bus_if #(.DATA_SIZE (DATA_SIZE), .TAG_WIDTH (TW + 1), .ADDR_WIDTH (AW)) arb_out_if[1]();
    for (genvar i = 0; i < 2; ++i) begin : g_in
        assign arb_in_if[i].req_valid       = in_valid[i];
        assign arb_in_if[i].req_data.rw     = 1'b0;
        assign arb_in_if[i].req_data.addr   = in_addr[i];
        assign arb_in_if[i].req_data.data   = '0;
        assign arb_in_if[i].req_data.byteen = '1;
        assign arb_in_if[i].req_data.attr   = '0;
        assign arb_in_if[i].req_data.tag    = TW'(in_tag[i]);
        assign in_ready[i]                  = arb_in_if[i].req_ready;
        assign in_rsp_valid[i]              = arb_in_if[i].rsp_valid;
        assign in_rsp_tag[i]                = TAG_WIDTH'(arb_in_if[i].rsp_data.tag);
        `UNUSED_VAR (arb_in_if[i].rsp_data.tag)
        assign arb_in_if[i].rsp_ready       = in_rsp_ready[i];
        `UNUSED_VAR (arb_in_if[i].rsp_data.data)
    end
    VX_mem_bus_arb #(
        .NUM_INPUTS (2),
        .NUM_OUTPUTS(1),
        .DATA_SIZE  (DATA_SIZE),
        .TAG_WIDTH  (TW),
        .TAG_SEL_IDX(0),
        .ARBITER    ("P"),
        .REQ_OUT_BUF(0),
        .RSP_OUT_BUF(0),
        .ADDR_WIDTH (AW)
    ) lane_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (arb_in_if),
        .bus_out_if (arb_out_if)
    );
    assign out_valid = arb_out_if[0].req_valid;
    assign out_addr  = arb_out_if[0].req_data.addr;
    assign out_tag   = (TAG_WIDTH+1)'(arb_out_if[0].req_data.tag);
    assign arb_out_if[0].req_ready = out_ready;
    assign arb_out_if[0].rsp_valid = rsp_valid;
    assign arb_out_if[0].rsp_data.tag  = (TW+1)'(rsp_tag);
    assign arb_out_if[0].rsp_data.data = '0;
    assign rsp_ready = arb_out_if[0].rsp_ready;
    `UNUSED_VAR (arb_out_if[0].req_data)
endmodule
