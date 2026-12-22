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

// DTCU start bus arbiter: NUM_INPUTS submitters share one bus.
//
// The index of the granted input is inserted into the request tag at
// TAG_SEL_IDX and steers the ticket back, so the output tag is
// CLOG2(NUM_INPUTS) bits wider than the input tag.

module VX_dtcu_bus_arb import VX_gpu_pkg::*; #(
    parameter NUM_INPUTS  = 1,
    parameter TAG_WIDTH   = 1, // tag width of the inputs
    parameter TAG_SEL_IDX = 0,
    parameter OUT_BUF_REQ = 0,
    parameter OUT_BUF_RSP = 0,
    parameter `STRING ARBITER = "R"
) (
    input wire              clk,
    input wire              reset,

    VX_dtcu_bus_if.slave    bus_in_if [NUM_INPUTS],
    VX_dtcu_bus_if.master   bus_out_if
);
    localparam SEL_BITS  = `ARB_SEL_BITS(NUM_INPUTS, 1);
    localparam ADDRW     = `VX_CFG_MEM_ADDR_WIDTH;
    localparam REQ_DATAW = TAG_WIDTH + 1 + ADDRW;
    localparam RSP_DATAW = TAG_WIDTH + 32;

    wire [NUM_INPUTS-1:0]                req_valid_in;
    wire [NUM_INPUTS-1:0][REQ_DATAW-1:0] req_data_in;
    wire [NUM_INPUTS-1:0]                req_ready_in;

    wire                                 req_valid_out;
    wire [REQ_DATAW-1:0]                 req_data_out;
    wire [`UP(SEL_BITS)-1:0]             req_sel_out;
    wire                                 req_ready_out;

    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_req_in
        assign req_valid_in[i] = bus_in_if[i].req_valid;
        assign req_data_in[i]  = {bus_in_if[i].req_data.tag, bus_in_if[i].req_data.engine, bus_in_if[i].req_data.addr};
        assign bus_in_if[i].req_ready = req_ready_in[i];
    end

    VX_stream_arb #(
        .NUM_INPUTS  (NUM_INPUTS),
        .NUM_OUTPUTS (1),
        .DATAW       (REQ_DATAW),
        .ARBITER     (ARBITER),
        .OUT_BUF     (OUT_BUF_REQ)
    ) req_arb (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (req_valid_in),
        .ready_in  (req_ready_in),
        .data_in   (req_data_in),
        .data_out  (req_data_out),
        .sel_out   (req_sel_out),
        .valid_out (req_valid_out),
        .ready_out (req_ready_out)
    );

    wire [TAG_WIDTH-1:0] req_tag_out;
    assign bus_out_if.req_valid = req_valid_out;
    assign {req_tag_out, bus_out_if.req_data.engine, bus_out_if.req_data.addr} = req_data_out;
    assign req_ready_out = bus_out_if.req_ready;

    wire [NUM_INPUTS-1:0]                rsp_valid_out;
    wire [NUM_INPUTS-1:0][RSP_DATAW-1:0] rsp_data_out;
    wire [NUM_INPUTS-1:0]                rsp_ready_out;

    if (NUM_INPUTS > 1) begin : g_sel

        VX_bits_insert #(
            .N   (TAG_WIDTH),
            .S   (SEL_BITS),
            .POS (TAG_SEL_IDX)
        ) tag_insert (
            .data_in  (req_tag_out),
            .ins_in   (req_sel_out),
            .data_out (bus_out_if.req_data.tag)
        );

        wire [SEL_BITS-1:0]  rsp_sel_in;
        wire [TAG_WIDTH-1:0] rsp_tag_in;

        VX_bits_remove #(
            .N   (TAG_WIDTH + SEL_BITS),
            .S   (SEL_BITS),
            .POS (TAG_SEL_IDX)
        ) tag_remove (
            .data_in  (bus_out_if.rsp_data.tag),
            .sel_out  (rsp_sel_in),
            .data_out (rsp_tag_in)
        );

        VX_stream_switch #(
            .NUM_INPUTS  (1),
            .NUM_OUTPUTS (NUM_INPUTS),
            .DATAW       (RSP_DATAW),
            .OUT_BUF     (OUT_BUF_RSP)
        ) rsp_switch (
            .clk       (clk),
            .reset     (reset),
            .sel_in    (rsp_sel_in),
            .valid_in  (bus_out_if.rsp_valid),
            .ready_in  (bus_out_if.rsp_ready),
            .data_in   ({rsp_tag_in, bus_out_if.rsp_data.ticket}),
            .data_out  (rsp_data_out),
            .valid_out (rsp_valid_out),
            .ready_out (rsp_ready_out)
        );

    end else begin : g_one

        `UNUSED_VAR (req_sel_out)
        assign bus_out_if.req_data.tag = req_tag_out;

        VX_elastic_buffer #(
            .DATAW   (RSP_DATAW),
            .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF_RSP)),
            .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF_RSP))
        ) rsp_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (bus_out_if.rsp_valid),
            .ready_in  (bus_out_if.rsp_ready),
            .data_in   ({bus_out_if.rsp_data.tag, bus_out_if.rsp_data.ticket}),
            .data_out  (rsp_data_out[0]),
            .valid_out (rsp_valid_out[0]),
            .ready_out (rsp_ready_out[0])
        );

    end

    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_rsp_out
        assign bus_in_if[i].rsp_valid = rsp_valid_out[i];
        assign {bus_in_if[i].rsp_data.tag, bus_in_if[i].rsp_data.ticket} = rsp_data_out[i];
        assign rsp_ready_out[i] = bus_in_if[i].rsp_ready;
    end

endmodule
