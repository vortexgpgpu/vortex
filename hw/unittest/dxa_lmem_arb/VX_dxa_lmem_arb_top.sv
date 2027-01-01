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

// The row arbiter behind the two-entry registered buffer each DXA worker puts
// in front of it, with flat ports for the checks in main.cpp.
// An input count that is not a multiple of four makes groups of unequal size.
module VX_dxa_lmem_arb_top import VX_gpu_pkg::*; #(
    parameter NUM_INPUTS  = 5,
    parameter PARTS       = 2,
    parameter DATA_SIZE   = 8,
    parameter ADDR_WIDTH  = 8,
    parameter VALUE_W     = 2,
    parameter DONE_WIDTH  = 2,
    localparam TAG_WIDTH  = UUID_WIDTH + VALUE_W,
    localparam ATTR_WIDTH = DONE_WIDTH + (PARTS - 1) * ADDR_WIDTH,
    localparam SEL_W      = `CLOG2(NUM_INPUTS),
    localparam BEAT_W     = ADDR_WIDTH + DATA_SIZE * 8 + DATA_SIZE + DONE_WIDTH + VALUE_W
) (
    input  wire                                   clk,
    input  wire                                   reset,

    input  wire [NUM_INPUTS-1:0]                  in_valid,
    input  wire [NUM_INPUTS-1:0][ADDR_WIDTH-1:0]  in_addr,
    input  wire [NUM_INPUTS-1:0][DATA_SIZE*8-1:0] in_data,
    input  wire [NUM_INPUTS-1:0][DATA_SIZE-1:0]   in_byteen,
    input  wire [NUM_INPUTS-1:0][DONE_WIDTH-1:0]  in_done,
    input  wire [NUM_INPUTS-1:0][VALUE_W-1:0]     in_value,
    // the buffered beat is held: it goes only as a partner
    input  wire [NUM_INPUTS-1:0]                  in_hold,
    output wire [NUM_INPUTS-1:0]                  in_ready,

    output wire                                   out_valid,
    output wire [ADDR_WIDTH-1:0]                  out_addr,
    output wire [DATA_SIZE*8-1:0]                 out_data,
    output wire [DATA_SIZE-1:0]                   out_byteen,
    output wire [ATTR_WIDTH-1:0]                  out_attr,
    output wire [VALUE_W-1:0]                     out_value,
    output wire [SEL_W-1:0]                       out_sel,
    input  wire                                   out_ready
);
    VX_mem_bus_if #(
        .DATA_SIZE  (DATA_SIZE),
        .TAG_WIDTH  (TAG_WIDTH),
        .ATTR_WIDTH (ATTR_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) in_if[NUM_INPUTS]();

    VX_mem_bus_if #(
        .DATA_SIZE  (DATA_SIZE),
        .TAG_WIDTH  (TAG_WIDTH + SEL_W),
        .ATTR_WIDTH (ATTR_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) out_if[1]();

    wire [NUM_INPUTS-1:0] head;
    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_in
        wire [DONE_WIDTH-1:0] done;
        VX_elastic_buffer #(
            .DATAW   (BEAT_W),
            .SIZE    (2),
            .OUT_REG (1)
        ) beat_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (in_valid[i]),
            .ready_in  (in_ready[i]),
            .data_in   ({in_addr[i], in_data[i], in_byteen[i], in_done[i], in_value[i]}),
            .data_out  ({in_if[i].req_data.addr, in_if[i].req_data.data, in_if[i].req_data.byteen,
                         done, in_if[i].req_data.tag.value}),
            .valid_out (head[i]),
            .ready_out (in_if[i].req_ready)
        );
        assign in_if[i].req_valid = head[i] && ~in_hold[i];
        assign in_if[i].req_data.rw       = 1'b1;
        assign in_if[i].req_data.attr     = ATTR_WIDTH'(done);
        assign in_if[i].req_data.tag.uuid = '0;
        assign in_if[i].rsp_ready         = 1'b0;
        `UNUSED_VAR (in_if[i].rsp_valid)
        `UNUSED_VAR (in_if[i].rsp_data)
    end

    VX_dxa_lmem_arb #(
        .NUM_INPUTS  (NUM_INPUTS),
        .PARTS       (PARTS),
        .DATA_SIZE   (DATA_SIZE),
        .ADDR_WIDTH  (ADDR_WIDTH),
        .TAG_WIDTH   (TAG_WIDTH),
        .TAG_SEL_IDX (VALUE_W),
        .DONE_WIDTH  (DONE_WIDTH),
        .ATTR_WIDTH  (ATTR_WIDTH),
        .REQ_OUT_BUF (3)
    ) arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (in_if),
        .head_in    (head),
        .bus_out_if (out_if)
    );

    assign out_valid  = out_if[0].req_valid;
    assign out_addr   = out_if[0].req_data.addr;
    assign out_data   = out_if[0].req_data.data;
    assign out_byteen = out_if[0].req_data.byteen;
    assign out_attr   = out_if[0].req_data.attr;
    assign out_value  = out_if[0].req_data.tag.value[VALUE_W-1:0];
    assign out_sel    = out_if[0].req_data.tag.value[VALUE_W +: SEL_W];
    assign out_if[0].req_ready = out_ready;
    assign out_if[0].rsp_valid = 1'b0;
    assign out_if[0].rsp_data  = '0;
    `UNUSED_VAR (out_if[0].req_data.rw)
    `UNUSED_VAR (out_if[0].req_data.tag.uuid)
    `UNUSED_VAR (out_if[0].rsp_ready)

endmodule
