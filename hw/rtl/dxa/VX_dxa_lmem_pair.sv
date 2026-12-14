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

// Two-entry DXA row-write buffer that sends two half-row writes as one LMEM
// pass. A cache line fills half a bank row, so most DXA writes touch one half;
// when its two entries write opposite halves they leave together, the upper
// half's row address in the attr's pair field.
module VX_dxa_lmem_pair import VX_gpu_pkg::*; #(
    parameter DATA_SIZE    = 1,
    parameter ADDR_WIDTH   = 1,
    parameter ATTR_WIDTH   = 1, // the completion attr {last, bar}
    parameter OATTR_WIDTH  = ATTR_WIDTH + 1 + ADDR_WIDTH
) (
    input wire           clk,
    input wire           reset,
    VX_mem_bus_if.slave  bus_in_if,
    VX_mem_bus_if.master bus_out_if
);
    localparam HALF   = DATA_SIZE / 2;
    localparam TAG_VW = bus_in_if.TAG_WIDTH - UUID_WIDTH;
    `STATIC_ASSERT (OATTR_WIDTH == ATTR_WIDTH + 1 + ADDR_WIDTH, ("pair attr width mismatch"))

    typedef struct packed {
        logic                    rw;
        logic [ADDR_WIDTH-1:0]   addr;
        logic [DATA_SIZE*8-1:0]  data;
        logic [DATA_SIZE-1:0]    byteen;
        logic [ATTR_WIDTH-1:0]   attr;
        logic [UUID_WIDTH-1:0]   uuid;
        logic [TAG_VW-1:0]       tag;
    } ent_t;

    ent_t ent_r [2];
    reg [1:0] vld_r;

    ent_t in_ent;
    assign in_ent.rw     = bus_in_if.req_data.rw;
    assign in_ent.addr   = bus_in_if.req_data.addr;
    assign in_ent.data   = bus_in_if.req_data.data;
    assign in_ent.byteen = bus_in_if.req_data.byteen;
    assign in_ent.attr   = bus_in_if.req_data.attr;
    assign in_ent.uuid   = bus_in_if.req_data.tag.uuid;
    assign in_ent.tag    = bus_in_if.req_data.tag.value;

    wire e0_lo = (| ent_r[0].byteen[0 +: HALF]);
    wire e0_hi = (| ent_r[0].byteen[HALF +: HALF]);
    wire e1_lo = (| ent_r[1].byteen[0 +: HALF]);
    wire e1_hi = (| ent_r[1].byteen[HALF +: HALF]);
    wire e0_last = ent_r[0].attr[ATTR_WIDTH-1];
    wire e1_last = ent_r[1].attr[ATTR_WIDTH-1];

    // two writes of one core on opposite halves, at most one of them a transfer's last
    wire pair = (& vld_r) && ent_r[0].rw && ent_r[1].rw
             && (ent_r[0].tag == ent_r[1].tag)
             && ~(e0_last && e1_last)
             && ((~e0_hi && ~e1_lo) || (~e0_lo && ~e1_hi));
    // the entry that writes the lower half
    wire lo_sel = e0_hi;
    ent_t lo_ent, hi_ent;
    assign lo_ent = lo_sel ? ent_r[1] : ent_r[0];
    assign hi_ent = lo_sel ? ent_r[0] : ent_r[1];
    `UNUSED_VAR ({lo_ent.rw, lo_ent.addr, lo_ent.byteen[HALF +: HALF], lo_ent.attr, lo_ent.uuid, lo_ent.tag})
    `UNUSED_VAR ({hi_ent.rw, hi_ent.byteen[0 +: HALF], hi_ent.attr, hi_ent.uuid, hi_ent.tag})

    wire out_fire = bus_out_if.req_valid && bus_out_if.req_ready;
    wire in_fire  = bus_in_if.req_valid && bus_in_if.req_ready;

    // a full buffer takes a write in the cycle its head leaves
    assign bus_in_if.req_ready = ~vld_r[1] || out_fire;

    always @(posedge clk) begin
        if (reset) begin
            vld_r <= '0;
        end else begin
            case ({in_fire, out_fire})
            2'b01: vld_r <= pair ? 2'b00 : {1'b0, vld_r[1]};
            2'b10: vld_r <= vld_r[0] ? 2'b11 : 2'b01;
            2'b11: vld_r <= pair ? 2'b01 : {vld_r[1], 1'b1};
            default:;
            endcase
        end
        // the head moves up on a single pop; the new entry takes the first free slot
        if (out_fire && ~pair) begin
            ent_r[0] <= ent_r[1];
        end
        if (in_fire) begin
            if (out_fire ? (pair || ~vld_r[1]) : ~vld_r[0]) begin
                ent_r[0] <= in_ent;
            end else begin
                ent_r[1] <= in_ent;
            end
        end
    end

    assign bus_out_if.req_valid       = vld_r[0];
    assign bus_out_if.req_data.rw     = ent_r[0].rw;
    assign bus_out_if.req_data.addr   = pair ? lo_ent.addr : ent_r[0].addr;
    assign bus_out_if.req_data.data   = pair ? {hi_ent.data[HALF*8 +: HALF*8], lo_ent.data[0 +: HALF*8]} : ent_r[0].data;
    assign bus_out_if.req_data.byteen = pair ? {hi_ent.byteen[HALF +: HALF], lo_ent.byteen[0 +: HALF]} : ent_r[0].byteen;
    assign bus_out_if.req_data.attr   = {pair, (pair ? hi_ent.addr : ent_r[0].addr), (e1_last && pair) ? ent_r[1].attr : ent_r[0].attr};
    assign bus_out_if.req_data.tag.uuid  = ent_r[0].uuid;
    assign bus_out_if.req_data.tag.value = ent_r[0].tag;

    assign bus_in_if.rsp_valid = bus_out_if.rsp_valid;
    assign bus_in_if.rsp_data  = bus_out_if.rsp_data;
    assign bus_out_if.rsp_ready = bus_in_if.rsp_ready;

endmodule
