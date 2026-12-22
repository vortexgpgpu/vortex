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

// DTCU memory port arbiter and response demultiplexer.
//
// The engine has four kinds of memory requests: the done flag store, the
// descriptor read, operand line reads (A, B, C) and D line stores. Each port
// carries one request per cycle, chosen by fixed priority in that order.
//   With a D port (socket engine): the read port carries the done flag, the
//     descriptor read and the A and B lines; the D port carries the C lines
//     and the D stores.
//   Without (cluster engine): one port carries everything.
//
// The operand line channel feeds both ports of the socket engine, and the kind
// of the offered line can change from cycle to cycle while it waits. Its port
// is therefore taken from the tag of the current cycle and nothing about the
// channel is remembered here.
//
// Each port ends in a two-entry buffer with registered outputs, so the port
// signals come from flip-flops and the port's ready does not reach the
// requesters combinationally.
//
// Responses are never back-pressured. They are routed by tag: operand lines
// to the request window, the descriptor line to the control unit, store
// acknowledgements to the store. An acknowledgement of the done flag, if the
// memory sends one, is dropped.

module VX_dtcu_mem_arb import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter HAS_D_PORT = 1
) (
    input wire clk,
    input wire reset,

    // done flag store
    input  wire                         df_valid,
    output wire                         df_ready,
    input  wire [DTCU_ADDR_W-1:0]       df_addr,
    input  wire [31:0]                  df_value,

    // descriptor read
    input  wire                         dr_valid,
    output wire                         dr_ready,
    input  wire [DTCU_LINE_AW-1:0]      dr_line,
    output wire                         dr_rsp_valid,
    output wire [DTCU_LINE_DATAW-1:0]   dr_rsp_data,

    // operand line read
    input  wire                         lr_valid,
    output wire                         lr_ready,
    input  wire [DTCU_LINE_AW-1:0]      lr_line,
    input  wire [DTCU_TAG_W-1:0]        lr_tag,

    // operand line responses: read port, D port
    output wire                         lrsp0_valid,
    output wire [DTCU_SLOT_BITS-1:0]    lrsp0_slot,
    output wire [DTCU_LINE_DATAW-1:0]   lrsp0_data,
    output wire                         lrsp1_valid,
    output wire [DTCU_SLOT_BITS-1:0]    lrsp1_slot,
    output wire [DTCU_LINE_DATAW-1:0]   lrsp1_data,

    // D line store
    input  wire                         sr_valid,
    output wire                         sr_ready,
    input  wire [DTCU_LINE_AW-1:0]      sr_line,
    input  wire [DTCU_LINE_DATAW-1:0]   sr_data,
    input  wire [DTCU_LINE_BYTES-1:0]   sr_byteen,
    output wire                         sr_ack,

    // read port
    output wire                         mem_req_valid,
    input  wire                         mem_req_ready,
    output wire                         mem_req_rw,
    output wire [DTCU_LINE_AW-1:0]      mem_req_addr,
    output wire [DTCU_LINE_DATAW-1:0]   mem_req_data,
    output wire [DTCU_LINE_BYTES-1:0]   mem_req_byteen,
    output wire [DTCU_TAG_W-1:0]        mem_req_tag,
    output wire                         mem_req_wack,
    input  wire                         mem_rsp_valid,
    output wire                         mem_rsp_ready,
    input  wire [DTCU_LINE_DATAW-1:0]   mem_rsp_data,
    input  wire [DTCU_TAG_W-1:0]        mem_rsp_tag,

    // D port
    output wire                         d_req_valid,
    input  wire                         d_req_ready,
    output wire                         d_req_rw,
    output wire [DTCU_LINE_AW-1:0]      d_req_addr,
    output wire [DTCU_LINE_DATAW-1:0]   d_req_data,
    output wire [DTCU_LINE_BYTES-1:0]   d_req_byteen,
    output wire [DTCU_TAG_W-1:0]        d_req_tag,
    output wire                         d_req_wack,
    input  wire                         d_rsp_valid,
    output wire                         d_rsp_ready,
    input  wire [DTCU_LINE_DATAW-1:0]   d_rsp_data,
    input  wire [DTCU_TAG_W-1:0]        d_rsp_tag
);
    localparam KIND_W = DTCU_KIND_BITS;
    localparam SLOT_W = DTCU_SLOT_BITS;

    localparam [DTCU_TAG_W-1:0] TAG_DESC  = {KIND_W'(DTCU_KIND_X), SLOT_W'(DTCU_XTAG_DESC)};
    localparam [DTCU_TAG_W-1:0] TAG_STORE = {KIND_W'(DTCU_KIND_X), SLOT_W'(DTCU_XTAG_STORE)};
    localparam [DTCU_TAG_W-1:0] TAG_DONE  = {KIND_W'(DTCU_KIND_X), SLOT_W'(DTCU_XTAG_DONE)};

    typedef struct packed {
        logic                       wack;
        logic                       rw;
        logic [DTCU_TAG_W-1:0]      tag;
        logic [DTCU_LINE_AW-1:0]    addr;
        logic [DTCU_LINE_BYTES-1:0] byteen;
        logic [DTCU_LINE_DATAW-1:0] data;
    } req_t;

    ///////////////////////////////////////////////////////////////////////////
    // Requests

    // the done flag is one 32-bit word of its line
    wire [DTCU_LINE_OFFW-3:0] df_word = df_addr[DTCU_LINE_OFFW-1:2];
    `UNUSED_VAR (df_addr[1:0])

    req_t df_req, dr_req, lr_req, sr_req;

    always @(*) begin
        df_req.wack   = 1'b0;
        df_req.rw     = 1'b1;
        df_req.tag    = TAG_DONE;
        df_req.addr   = df_addr[DTCU_ADDR_W-1:DTCU_LINE_OFFW];
        df_req.byteen = DTCU_LINE_BYTES'(4'hF) << {df_word, 2'b00};
        df_req.data   = DTCU_LINE_DATAW'(df_value) << {df_word, 5'd0};

        dr_req.wack   = 1'b0;
        dr_req.rw     = 1'b0;
        dr_req.tag    = TAG_DESC;
        dr_req.addr   = dr_line;
        dr_req.byteen = '1;
        dr_req.data   = '0;

        lr_req.wack   = 1'b0;
        lr_req.rw     = 1'b0;
        lr_req.tag    = lr_tag;
        lr_req.addr   = lr_line;
        lr_req.byteen = '1;
        lr_req.data   = '0;

        sr_req.wack   = 1'b1;
        sr_req.rw     = 1'b1;
        sr_req.tag    = TAG_STORE;
        sr_req.addr   = sr_line;
        sr_req.byteen = sr_byteen;
        sr_req.data   = sr_data;
    end

    // port of the operand line offered in this cycle: 1 = D port
    wire lr_port = (HAS_D_PORT != 0) && (lr_tag[DTCU_TAG_W-1:SLOT_W] == KIND_W'(DTCU_KIND_C));

    `RUNTIME_ASSERT (~lr_valid || (lr_tag[DTCU_TAG_W-1:SLOT_W] != KIND_W'(DTCU_KIND_X)),
        ("%t: operand line request without an operand kind", $time))

    ///////////////////////////////////////////////////////////////////////////
    // Read port: done flag > descriptor read > operand line (> D store)

    wire m_ok; // the port buffer accepts a request in this cycle

    wire m_lr_valid = lr_valid && ~lr_port;
    wire m_sr_valid = (HAS_D_PORT == 0) && sr_valid;

    req_t m_req_in, m_req_out;
    always @(*) begin
        if (df_valid) begin
            m_req_in = df_req;
        end else if (dr_valid) begin
            m_req_in = dr_req;
        end else if (m_lr_valid || (HAS_D_PORT != 0)) begin
            m_req_in = lr_req;
        end else begin
            m_req_in = sr_req;
        end
    end

    VX_elastic_buffer #(
        .DATAW   ($bits(req_t)),
        .SIZE    (2),
        .OUT_REG (1)
    ) mem_req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (df_valid || dr_valid || m_lr_valid || m_sr_valid),
        .ready_in  (m_ok),
        .data_in   (m_req_in),
        .data_out  (m_req_out),
        .valid_out (mem_req_valid),
        .ready_out (mem_req_ready)
    );

    assign mem_req_wack   = m_req_out.wack;
    assign mem_req_rw     = m_req_out.rw;
    assign mem_req_tag    = m_req_out.tag;
    assign mem_req_addr   = m_req_out.addr;
    assign mem_req_byteen = m_req_out.byteen;
    assign mem_req_data   = m_req_out.data;

    wire m_free = m_ok && ~df_valid && ~dr_valid; // left to the operand lines

    assign df_ready = m_ok;
    assign dr_ready = m_ok && ~df_valid;

    ///////////////////////////////////////////////////////////////////////////
    // D port: C line > D store

    if (HAS_D_PORT != 0) begin : g_d_port

        wire d_ok;

        wire d_lr_valid = lr_valid && lr_port;

        req_t d_req_out;

        VX_elastic_buffer #(
            .DATAW   ($bits(req_t)),
            .SIZE    (2),
            .OUT_REG (1)
        ) d_req_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (d_lr_valid || sr_valid),
            .ready_in  (d_ok),
            .data_in   (d_lr_valid ? lr_req : sr_req),
            .data_out  (d_req_out),
            .valid_out (d_req_valid),
            .ready_out (d_req_ready)
        );

        assign d_req_wack   = d_req_out.wack;
        assign d_req_rw     = d_req_out.rw;
        assign d_req_tag    = d_req_out.tag;
        assign d_req_addr   = d_req_out.addr;
        assign d_req_byteen = d_req_out.byteen;
        assign d_req_data   = d_req_out.data;

        assign lr_ready = lr_port ? d_ok : m_free;
        assign sr_ready = d_ok && ~d_lr_valid;

    end else begin : g_no_d_port

        assign d_req_valid  = 1'b0;
        assign d_req_wack   = 1'b0;
        assign d_req_rw     = 1'b0;
        assign d_req_tag    = '0;
        assign d_req_addr   = '0;
        assign d_req_byteen = '0;
        assign d_req_data   = '0;

        assign lr_ready = m_free;
        assign sr_ready = m_free && ~lr_valid;

        `UNUSED_VAR (d_req_ready)

    end

    ///////////////////////////////////////////////////////////////////////////
    // Responses

    assign mem_rsp_ready = 1'b1;
    assign d_rsp_ready   = 1'b1;

    wire [KIND_W-1:0] m_rsp_kind = mem_rsp_tag[DTCU_TAG_W-1:SLOT_W];
    wire [SLOT_W-1:0] m_rsp_slot = mem_rsp_tag[SLOT_W-1:0];

    wire m_rsp_x    = (m_rsp_kind == KIND_W'(DTCU_KIND_X));
    wire m_rsp_c    = (m_rsp_kind == KIND_W'(DTCU_KIND_C));
    wire m_rsp_line = ~m_rsp_x && ~((HAS_D_PORT != 0) && m_rsp_c);
    wire m_rsp_desc = (mem_rsp_tag == TAG_DESC);
    wire m_rsp_ack  = (HAS_D_PORT == 0) && (mem_rsp_tag == TAG_STORE);
    wire m_rsp_done = (mem_rsp_tag == TAG_DONE);

    assign lrsp0_valid  = mem_rsp_valid && m_rsp_line;
    assign lrsp0_slot   = m_rsp_slot;
    assign lrsp0_data   = mem_rsp_data;

    assign dr_rsp_valid = mem_rsp_valid && m_rsp_desc;
    assign dr_rsp_data  = mem_rsp_data;

    `RUNTIME_ASSERT (~mem_rsp_valid || m_rsp_line || m_rsp_desc || m_rsp_ack || m_rsp_done,
        ("%t: read port: response with tag 0x%0h, which this port never requests", $time, mem_rsp_tag))

    if (HAS_D_PORT != 0) begin : g_d_rsp

        wire d_rsp_c   = (d_rsp_tag[DTCU_TAG_W-1:SLOT_W] == KIND_W'(DTCU_KIND_C));
        wire d_rsp_ack = (d_rsp_tag == TAG_STORE);

        assign lrsp1_valid = d_rsp_valid && d_rsp_c;
        assign lrsp1_slot  = d_rsp_tag[SLOT_W-1:0];
        assign lrsp1_data  = d_rsp_data;

        assign sr_ack = d_rsp_valid && d_rsp_ack;

        `RUNTIME_ASSERT (~d_rsp_valid || d_rsp_c || d_rsp_ack,
            ("%t: D port: response with tag 0x%0h, which this port never requests", $time, d_rsp_tag))

    end else begin : g_no_d_rsp

        assign lrsp1_valid = 1'b0;
        assign lrsp1_slot  = '0;
        assign lrsp1_data  = '0;

        assign sr_ack = mem_rsp_valid && m_rsp_ack;

        `UNUSED_VAR ({d_rsp_valid, d_rsp_data, d_rsp_tag})

    end

endmodule
