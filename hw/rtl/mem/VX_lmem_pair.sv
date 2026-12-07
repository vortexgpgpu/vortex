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

// The pair stage of an LSU block's local path, for local memory's matrix port
// (VX_CFG_LMEM_MATRIX_PORT_ENABLE). A fragment-load packet (mem_attr_is_mtx)
// at its input is held; the next cycle the held packet goes out with the
// packet then at the input, if that is a fragment-load packet too, as one
// request of twice the lanes, or alone. The choice holds until the request is
// taken. Any other request passes through, in the low lanes, while nothing is
// held. A pair's first packet has the low lanes and tag, its second the high
// ones, with the byte enables that pick each lane's 4-byte word; lane 0 of a
// pair or a lone held packet carries the mark, a plain read's attributes.
// Responses come back a packet at a time in the low lanes.
//
// Only a read's lane rows are held, and of their addresses the bits local
// memory decodes: a fragment load writes nothing.
//
// Modelled by: sim/simx/mem/local_mem.cpp (LocalMem::Impl::pair_arbitrate)
module VX_lmem_pair import VX_gpu_pkg::*; #(
    parameter NUM_LANES  = 1,
    parameter TAG_WIDTH  = 1,
    // the low address bits local memory decodes
    parameter ADDR_WIDTH = 1
) (
    input wire           clk,
    input wire           reset,

    VX_lsu_mem_if.slave  in_if,
    VX_lsu_mem_if.master out_if,

    // nothing is held
    output wire          empty
);
    localparam ST_IDLE  = 2'd0;
    localparam ST_HOLD  = 2'd1;
    localparam ST_ALONE = 2'd2;

    reg [1:0]                           state;
    reg [NUM_LANES-1:0]                 hold_mask;
    reg [NUM_LANES-1:0][ADDR_WIDTH-1:0] hold_addr;
    reg [TAG_WIDTH-1:0]                 hold_tag;

    wire [NUM_LANES-1:0] in_marked;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_marked
        mem_bus_attr_t lane_attr;
        assign lane_attr    = mem_bus_attr_t'(in_if.req_data.user[i]);
        assign in_marked[i] = in_if.req_data.mask[i] && mem_attr_is_mtx(lane_attr);
        `UNUSED_VAR (lane_attr)
    end
    wire in_mtx = in_if.req_valid && (| in_marked);

    wire idle = (state == ST_IDLE);
    // the held packet goes with the one at the input
    wire pair = (state == ST_HOLD) && in_mtx;

    assign out_if.req_valid = ~idle || (in_if.req_valid && ~in_mtx);
    wire out_fire = out_if.req_valid && out_if.req_ready;
    assign in_if.req_ready  = idle ? (in_mtx || out_if.req_ready) : (pair && out_if.req_ready);

    always @(posedge clk) begin
        if (reset) begin
            state <= ST_IDLE;
        end else begin
            case (state)
            ST_IDLE:  if (in_mtx) state <= ST_HOLD;
            ST_HOLD:  if (out_fire) state <= ST_IDLE; else if (~in_mtx) state <= ST_ALONE;
            default:  if (out_fire) state <= ST_IDLE;
            endcase
        end
        if (idle && in_mtx) begin
            hold_mask <= in_if.req_data.mask;
            for (integer i = 0; i < NUM_LANES; ++i) begin
                hold_addr[i] <= in_if.req_data.addr[i][ADDR_WIDTH-1:0];
            end
            hold_tag  <= in_if.req_data.tag;
        end
    end

    // a held request's rw is a read's; its first packet's data and byte
    // enables, and its user fields but lane 0's, are don't-cares a read does
    // not use
    assign out_if.req_data.rw = idle && in_if.req_data.rw;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lo
        assign out_if.req_data.mask[i]   = idle ? in_if.req_data.mask[i] : hold_mask[i];
        assign out_if.req_data.addr[i]   = idle ? in_if.req_data.addr[i] : LSU_ADDR_WIDTH'(hold_addr[i]);
        assign out_if.req_data.data[i]   = in_if.req_data.data[i];
        assign out_if.req_data.byteen[i] = in_if.req_data.byteen[i];
        if (i == 0) begin : g_mark
            assign out_if.req_data.user[i] = idle ? in_if.req_data.user[i] : mem_mtx_attr();
        end else begin : g_user
            assign out_if.req_data.user[i] = in_if.req_data.user[i];
        end
        assign out_if.req_data.mask[NUM_LANES + i]   = pair && in_if.req_data.mask[i];
        assign out_if.req_data.addr[NUM_LANES + i]   = in_if.req_data.addr[i];
        assign out_if.req_data.data[NUM_LANES + i]   = '0;
        assign out_if.req_data.byteen[NUM_LANES + i] = in_if.req_data.byteen[i];
        assign out_if.req_data.user[NUM_LANES + i]   = '0;
    end
    assign out_if.req_data.tag = {in_if.req_data.tag, (idle ? TAG_WIDTH'(in_if.req_data.tag) : hold_tag)};

    assign in_if.rsp_valid     = out_if.rsp_valid;
    assign in_if.rsp_data.mask = out_if.rsp_data.mask[NUM_LANES-1:0];
    assign in_if.rsp_data.data = out_if.rsp_data.data[NUM_LANES-1:0];
    assign in_if.rsp_data.tag  = out_if.rsp_data.tag[TAG_WIDTH-1:0];
    assign out_if.rsp_ready    = in_if.rsp_ready;
    `UNUSED_VAR (out_if.rsp_data)

    assign empty = idle;

`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (out_fire && ~idle) begin
            `TRACE(2, ("%t: lmem-pair: pair=%b, mask=%b, tag=0x%0h\n",
                $time, pair, out_if.req_data.mask, out_if.req_data.tag))
        end
    end
`endif

endmodule
