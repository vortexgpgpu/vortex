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

// Test wrapper of the two modules that let the DTCU share memory paths with
// the cores: VX_mem_bus_prio_arb (a priority arbiter with a bound) and
// VX_dtcu_fence (the done flag waits for the D stores in front of L2). The two
// are independent here.
//
// A request of the arbiter carries a 32-bit payload in the data field and a
// 16-bit tag. The select bits the arbiter inserts come out in out_tag[1:0].

module VX_dtcu_lane_top import VX_gpu_pkg::*; #(
    parameter NUM_INPUTS   = 4,
    parameter BYPASS_LIMIT = 8,
    parameter HOLD_BITS    = 4,
    parameter RSP_OUT_BUF  = 0,
    parameter NUM_PORTS    = 2
) (
    input wire clk,
    input wire reset,

    // arbiter, requester side (4 ports, the unused ones stay quiet)
    input  wire [3:0]         in_valid,
    output wire [3:0]         in_ready,
    input  wire [3:0]         in_flush,
    input  wire [3:0][31:0]   in_data,
    input  wire [3:0][15:0]   in_tag,
    output wire [3:0]         in_rsp_valid,
    input  wire [3:0]         in_rsp_ready,
    output wire [3:0][31:0]   in_rsp_data,
    output wire [3:0][15:0]   in_rsp_tag,

    // arbiter, cache side
    output wire               out_valid,
    input  wire               out_ready,
    output wire               out_flush,
    output wire [31:0]        out_data,
    output wire [17:0]        out_tag,
    input  wire               out_rsp_valid,
    output wire               out_rsp_ready,
    input  wire [31:0]        out_rsp_data,
    input  wire [17:0]        out_rsp_tag,

    // fence
    input  wire                 store_in,
    input  wire [NUM_PORTS-1:0] store_out,
    input  wire                 rd_valid,
    output wire                 rd_ready,
    input  wire                 rd_rw,
    input  wire [31:0]          rd_data,
    output wire                 fo_valid,
    input  wire                 fo_ready,
    output wire                 fo_rw,
    output wire [31:0]          fo_data,
    input  wire                 fo_rsp_valid,
    input  wire [31:0]          fo_rsp_data,
    output wire                 rd_rsp_valid,
    output wire [31:0]          rd_rsp_data
);
    localparam SEL_BITS  = `CLOG2(NUM_INPUTS);
    localparam IN_TAGW   = UUID_WIDTH + 16;
    localparam OUT_TAGW  = IN_TAGW + SEL_BITS;

    `STATIC_ASSERT (NUM_INPUTS >= 2 && NUM_INPUTS <= 4, ("the wrapper has 2 to 4 requesters"))

    VX_mem_bus_if #(.DATA_SIZE (4), .TAG_WIDTH (IN_TAGW))  in_bus_if[NUM_INPUTS]();
    VX_mem_bus_if #(.DATA_SIZE (4), .TAG_WIDTH (OUT_TAGW)) out_bus_if[1]();

    for (genvar i = 0; i < 4; ++i) begin : g_in
        if (i < NUM_INPUTS) begin : g_used
            mem_bus_attr_t attr;
            always @(*) begin
                attr          = '0;
                attr.is_flush = in_flush[i];
            end
            assign in_bus_if[i].req_valid          = in_valid[i];
            assign in_bus_if[i].req_data.rw        = 1'b0;
            assign in_bus_if[i].req_data.addr      = '0;
            assign in_bus_if[i].req_data.data      = in_data[i];
            assign in_bus_if[i].req_data.byteen    = '1;
            assign in_bus_if[i].req_data.attr      = attr;
            assign in_bus_if[i].req_data.tag.uuid  = '0;
            assign in_bus_if[i].req_data.tag.value = in_tag[i];
            assign in_ready[i]                     = in_bus_if[i].req_ready;
            assign in_rsp_valid[i]                 = in_bus_if[i].rsp_valid;
            assign in_rsp_data[i]                  = in_bus_if[i].rsp_data.data;
            assign in_rsp_tag[i]                   = in_bus_if[i].rsp_data.tag.value;
            assign in_bus_if[i].rsp_ready          = in_rsp_ready[i];
            `UNUSED_VAR (in_bus_if[i].rsp_data.tag.uuid)
        end else begin : g_unused
            assign in_ready[i]     = 1'b0;
            assign in_rsp_valid[i] = 1'b0;
            assign in_rsp_data[i]  = '0;
            assign in_rsp_tag[i]   = '0;
            `UNUSED_VAR ({in_valid[i], in_flush[i], in_data[i], in_tag[i], in_rsp_ready[i]})
        end
    end

    VX_mem_bus_prio_arb #(
        .NUM_INPUTS   (NUM_INPUTS),
        .DATA_SIZE    (4),
        .TAG_WIDTH    (IN_TAGW),
        .TAG_SEL_IDX  (0),
        .BYPASS_LIMIT (BYPASS_LIMIT),
        .HOLD_BITS    (HOLD_BITS),
        .RSP_OUT_BUF  (RSP_OUT_BUF)
    ) arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (in_bus_if),
        .bus_out_if (out_bus_if)
    );

    assign out_valid = out_bus_if[0].req_valid;
    assign out_flush = out_bus_if[0].req_data.attr[MEM_ATTR_FLUSH_OFFS];
    assign out_data  = out_bus_if[0].req_data.data;
    assign out_tag   = 18'(out_bus_if[0].req_data.tag.value);
    assign out_bus_if[0].req_ready          = out_ready;
    assign out_bus_if[0].rsp_valid          = out_rsp_valid;
    assign out_bus_if[0].rsp_data.data      = out_rsp_data;
    assign out_bus_if[0].rsp_data.tag.uuid  = '0;
    assign out_bus_if[0].rsp_data.tag.value = out_rsp_tag[16+SEL_BITS-1:0];
    assign out_rsp_ready                    = out_bus_if[0].rsp_ready;
    `UNUSED_VAR (out_rsp_tag)
    `UNUSED_VAR (out_bus_if[0].req_data.rw)
    `UNUSED_VAR (out_bus_if[0].req_data.addr)
    `UNUSED_VAR (out_bus_if[0].req_data.byteen)
    `UNUSED_VAR (out_bus_if[0].req_data.attr)
    `UNUSED_VAR (out_bus_if[0].req_data.tag.uuid)

    ///////////////////////////////////////////////////////////////////////////

    VX_mem_bus_if #(.DATA_SIZE (4), .TAG_WIDTH (UUID_WIDTH + 4)) rd_bus_if();
    VX_mem_bus_if #(.DATA_SIZE (4), .TAG_WIDTH (UUID_WIDTH + 4)) fo_bus_if();

    assign rd_bus_if.req_valid       = rd_valid;
    assign rd_bus_if.req_data.rw     = rd_rw;
    assign rd_bus_if.req_data.addr   = '0;
    assign rd_bus_if.req_data.data   = rd_data;
    assign rd_bus_if.req_data.byteen = '1;
    assign rd_bus_if.req_data.attr   = '0;
    assign rd_bus_if.req_data.tag    = '0;
    assign rd_bus_if.rsp_ready       = 1'b1;
    assign rd_ready                  = rd_bus_if.req_ready;
    assign rd_rsp_valid              = rd_bus_if.rsp_valid;
    assign rd_rsp_data               = rd_bus_if.rsp_data.data;
    `UNUSED_VAR (rd_bus_if.rsp_data.tag)

    VX_dtcu_fence #(
        .NUM_PORTS (NUM_PORTS)
    ) fence (
        .clk        (clk),
        .reset      (reset),
        .store_in   (store_in),
        .store_out  (store_out),
        .bus_in_if  (rd_bus_if),
        .bus_out_if (fo_bus_if)
    );

    assign fo_valid = fo_bus_if.req_valid;
    assign fo_rw    = fo_bus_if.req_data.rw;
    assign fo_data  = fo_bus_if.req_data.data;
    assign fo_bus_if.req_ready     = fo_ready;
    assign fo_bus_if.rsp_valid     = fo_rsp_valid;
    assign fo_bus_if.rsp_data.data = fo_rsp_data;
    assign fo_bus_if.rsp_data.tag  = '0;
    `UNUSED_VAR (fo_bus_if.rsp_ready)
    `UNUSED_VAR (fo_bus_if.req_data.addr)
    `UNUSED_VAR (fo_bus_if.req_data.byteen)
    `UNUSED_VAR (fo_bus_if.req_data.attr)
    `UNUSED_VAR (fo_bus_if.req_data.tag)

endmodule
