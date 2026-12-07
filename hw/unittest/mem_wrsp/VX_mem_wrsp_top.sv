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

// VX_mem_wrsp with its two buses as plain ports: 8-bit tags, 32-bit data.
module VX_mem_wrsp_top import VX_gpu_pkg::*; (
    input  wire        clk,
    input  wire        reset,

    input  wire        in_req_valid,
    input  wire        in_req_rw,
    input  wire        in_req_wrsp,
    input  wire [7:0]  in_req_tag,
    output wire        in_req_ready,

    output wire        in_rsp_valid,
    output wire [7:0]  in_rsp_tag,
    output wire [31:0] in_rsp_data,
    input  wire        in_rsp_ready,

    output wire        out_req_valid,
    output wire        out_req_rw,
    output wire        out_req_wrsp,
    output wire [7:0]  out_req_tag,
    input  wire        out_req_ready,

    input  wire        out_rsp_valid,
    input  wire [7:0]  out_rsp_tag,
    input  wire [31:0] out_rsp_data,
    output wire        out_rsp_ready
);
    localparam TAG_WIDTH = UUID_WIDTH + 8;

    VX_mem_bus_if #(.DATA_SIZE(4), .TAG_WIDTH(TAG_WIDTH)) in_bus();
    VX_mem_bus_if #(.DATA_SIZE(4), .TAG_WIDTH(TAG_WIDTH)) out_bus();

    always_comb begin
        in_bus.req_data = '0;
        in_bus.req_data.rw = in_req_rw;
        in_bus.req_data.attr[MEM_ATTR_WRSP_OFFS] = in_req_wrsp;
        in_bus.req_data.tag.value = in_req_tag;
    end
    assign in_bus.req_valid = in_req_valid;
    assign in_req_ready = in_bus.req_ready;
    assign in_rsp_valid = in_bus.rsp_valid;
    assign in_rsp_tag   = in_bus.rsp_data.tag.value;
    assign in_rsp_data  = in_bus.rsp_data.data;
    assign in_bus.rsp_ready = in_rsp_ready;
    `UNUSED_VAR (in_bus.rsp_data.tag.uuid)

    assign out_req_valid = out_bus.req_valid;
    assign out_req_rw    = out_bus.req_data.rw;
    assign out_req_wrsp  = out_bus.req_data.attr[MEM_ATTR_WRSP_OFFS];
    assign out_req_tag   = out_bus.req_data.tag.value;
    assign out_bus.req_ready = out_req_ready;
    `UNUSED_VAR ({out_bus.req_data.addr, out_bus.req_data.data, out_bus.req_data.byteen, out_bus.req_data.attr, out_bus.req_data.tag.uuid})
    always_comb begin
        out_bus.rsp_data = '0;
        out_bus.rsp_data.tag.value = out_rsp_tag;
        out_bus.rsp_data.data = out_rsp_data;
    end
    assign out_bus.rsp_valid = out_rsp_valid;
    assign out_rsp_ready = out_bus.rsp_ready;

    VX_mem_wrsp #(
        .DATA_SIZE (4),
        .TAG_WIDTH (TAG_WIDTH)
    ) dut (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (in_bus),
        .bus_out_if (out_bus)
    );

endmodule
