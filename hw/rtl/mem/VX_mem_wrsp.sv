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
// (mem_bus_attr_t::is_wrsp, the geometry front end's record writes) is answered
// once memory takes it, which orders it before every later access to its
// address there. Read responses from memory pass first unless an
// acknowledgement is already presented; an acknowledgement waits in a
// QUEUE-deep FIFO, and such a write is held while the FIFO is full.
// Every other request and response passes through unchanged.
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
    `UNUSED_PARAM (DATA_SIZE)
`ifdef VX_CFG_EXT_GEOM_ENABLE
    wire is_wrsp = bus_in_if.req_data.rw && bus_in_if.req_data.attr[MEM_ATTR_WRSP_OFFS];
    wire ack_full, ack_empty;
    wire [TAG_WIDTH-1:0] ack_tag;
    wire req_fire = bus_in_if.req_valid && bus_in_if.req_ready;
    // An acknowledgement keeps the response port from the cycle it is presented
    // until it is taken, so a stalled response holds; a read response arriving
    // meanwhile waits behind it. An acknowledgement carries no data.
    reg  ack_hold;
    wire ack_sel  = ~ack_empty && (ack_hold || ~bus_out_if.rsp_valid);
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
        .push     (req_fire && is_wrsp),
        .pop      (ack_pop),
        .data_in  (bus_in_if.req_data.tag),
        .data_out (ack_tag),
        .empty    (ack_empty),
        `UNUSED_PIN (alm_empty),
        .full     (ack_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    assign bus_out_if.req_valid = bus_in_if.req_valid && ~(is_wrsp && ack_full);
    always_comb begin
        bus_out_if.req_data = bus_in_if.req_data;
        bus_out_if.req_data.attr[MEM_ATTR_WRSP_OFFS] = 1'b0;
    end
    assign bus_in_if.req_ready = bus_out_if.req_ready && ~(is_wrsp && ack_full);

    assign bus_in_if.rsp_valid = bus_out_if.rsp_valid || ack_sel;
    always_comb begin
        bus_in_if.rsp_data = bus_out_if.rsp_data;
        if (ack_sel) begin
            bus_in_if.rsp_data.tag = ack_tag;
        end
    end
    assign bus_out_if.rsp_ready = bus_in_if.rsp_ready && ~ack_sel;
`else
    `UNUSED_PARAM (QUEUE)
    `UNUSED_PARAM (TAG_WIDTH)
    `UNUSED_VAR ({clk, reset})
    VX_mem_bus_connect bus_out_connect (
        .bus_in_if  (bus_in_if),
        .bus_out_if (bus_out_if)
    );
`endif

endmodule
