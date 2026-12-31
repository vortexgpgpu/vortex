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

// Write acknowledgement at the device's memory port, for a device with no cache
// level to give it (no L2 and no L3): a write that asks for a response
// (mem_bus_attr_t::is_wrsp) is answered once memory takes it, which orders it
// before every later access to its address there. Read responses from memory
// pass first unless an acknowledgement is already presented; an
// acknowledgement waits in a QUEUE-deep FIFO, and such a write is held while
// the FIFO and the writes in the request register would fill it.
// Requests reach memory through a register, a cycle later; every other request
// and response passes through unchanged.
module VX_mem_wrsp import VX_gpu_pkg::*; #(
    parameter DATA_SIZE  = 1,
    parameter TAG_WIDTH  = 1,
    parameter QUEUE      = 4
) (
    input wire          clk,
    input wire          reset,
    VX_mem_bus_if.slave  bus_in_if,
    VX_mem_bus_if.master bus_out_if
);
`ifdef VX_MEM_WRSP_ENABLE
    localparam SIZEW = `CLOG2(QUEUE+1);
    localparam REG_SIZE = `TO_OUT_BUF_SIZE(3);

    // The request register comes after the hold, which gates the request's
    // valid, so the port leaves registered.
    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) req_reg_in_if();
    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) req_reg_out_if();

    wire in_wrsp  = bus_in_if.req_data.rw && bus_in_if.req_data.attr[MEM_ATTR_WRSP_OFFS];
    wire out_wrsp = req_reg_out_if.req_data.rw && req_reg_out_if.req_data.attr[MEM_ATTR_WRSP_OFFS];
    wire in_fire  = bus_in_if.req_valid && bus_in_if.req_ready;
    wire out_fire = req_reg_out_if.req_valid && req_reg_out_if.req_ready;
    wire ack_empty;
    wire [SIZEW-1:0] ack_size;
    wire [TAG_WIDTH-1:0] ack_tag;

    // The writes in the register each hold a queue entry until memory takes
    // them.
    reg [`CLOG2(REG_SIZE+1)-1:0] reg_wrsp;
    always @(posedge clk) begin
        if (reset) begin
            reg_wrsp <= '0;
        end else begin
            reg_wrsp <= reg_wrsp + `CLOG2(REG_SIZE+1)'(in_fire && in_wrsp) - `CLOG2(REG_SIZE+1)'(out_fire && out_wrsp);
        end
    end
    wire ack_hold_req = in_wrsp && ((SIZEW+2)'(ack_size) + (SIZEW+2)'(reg_wrsp) >= (SIZEW+2)'(QUEUE));

    // An acknowledgement keeps the response port from the cycle it is presented
    // until it is taken, so a stalled response holds; a read response arriving
    // meanwhile waits behind it. An acknowledgement carries no data.
    reg  ack_hold;
    wire ack_sel  = ~ack_empty && (ack_hold || ~req_reg_in_if.rsp_valid);
    wire ack_pop  = ack_sel && bus_in_if.rsp_ready;
    always @(posedge clk) begin
        if (reset) begin
            ack_hold <= 1'b0;
        end else begin
            ack_hold <= ack_sel && ~bus_in_if.rsp_ready;
        end
    end

    VX_fifo_queue #(
        .DATAW (TAG_WIDTH),
        .DEPTH (QUEUE)
    ) ack_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (out_fire && out_wrsp),
        .pop      (ack_pop),
        .data_in  (req_reg_out_if.req_data.tag),
        .data_out (ack_tag),
        .empty    (ack_empty),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_full),
        .size     (ack_size)
    );
    `RUNTIME_ASSERT (~(out_fire && out_wrsp && ack_size == SIZEW'(QUEUE) && ~ack_pop), ("%t: write acknowledgement queue overflow", $time))

    assign req_reg_in_if.req_valid = bus_in_if.req_valid && ~ack_hold_req;
    assign req_reg_in_if.req_data  = bus_in_if.req_data;
    assign bus_in_if.req_ready     = req_reg_in_if.req_ready && ~ack_hold_req;

    VX_mem_bus_slice #(
        .DATA_SIZE   (DATA_SIZE),
        .TAG_WIDTH   (TAG_WIDTH),
        .REQ_OUT_BUF (3),
        .RSP_OUT_BUF (0)
    ) req_reg (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (req_reg_in_if),
        .bus_out_if (req_reg_out_if)
    );

    assign bus_out_if.req_valid = req_reg_out_if.req_valid;
    always_comb begin
        bus_out_if.req_data = req_reg_out_if.req_data;
        bus_out_if.req_data.attr[MEM_ATTR_WRSP_OFFS] = 1'b0;
    end
    assign req_reg_out_if.req_ready = bus_out_if.req_ready;

    assign req_reg_out_if.rsp_valid = bus_out_if.rsp_valid;
    assign req_reg_out_if.rsp_data  = bus_out_if.rsp_data;
    assign bus_out_if.rsp_ready     = req_reg_out_if.rsp_ready;

    assign bus_in_if.rsp_valid = req_reg_in_if.rsp_valid || ack_sel;
    always_comb begin
        bus_in_if.rsp_data = req_reg_in_if.rsp_data;
        if (ack_sel) begin
            bus_in_if.rsp_data.tag = ack_tag;
        end
    end
    assign req_reg_in_if.rsp_ready = bus_in_if.rsp_ready && ~ack_sel;
`else
    `UNUSED_PARAM (DATA_SIZE)
    `UNUSED_PARAM (QUEUE)
    `UNUSED_PARAM (TAG_WIDTH)
    `UNUSED_VAR ({clk, reset})
    VX_mem_bus_connect bus_out_connect (
        .bus_in_if  (bus_in_if),
        .bus_out_if (bus_out_if)
    );
`endif

endmodule
