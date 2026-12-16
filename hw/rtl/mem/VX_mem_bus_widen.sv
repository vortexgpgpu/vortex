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

// Carries a narrow memory bus (bus_in_if) on a wider one (bus_out_if): a
// request takes its slot of the wide word, with byte enables on that slot
// only, and its response returns that slot. The slot index rides the low tag
// bits, below the uuid, so bus_out_if's tag is CLOG2(width ratio) bits wider.
// Buses of one width are wired through. Combinational: no cycle is added.

`TRACING_OFF
module VX_mem_bus_widen import VX_gpu_pkg::*; (
    VX_mem_bus_if.slave  bus_in_if,
    VX_mem_bus_if.master bus_out_if
);
    localparam SRC_SIZE = bus_in_if.DATA_SIZE;
    localparam DST_SIZE = bus_out_if.DATA_SIZE;
    localparam P        = DST_SIZE / SRC_SIZE;
    localparam D        = `CLOG2(P);
    localparam TS       = bus_in_if.TAG_WIDTH;
    localparam TD       = bus_out_if.TAG_WIDTH;

    `STATIC_ASSERT (DST_SIZE >= SRC_SIZE && `IS_POW2(P), ("invalid parameter: the output bus must be a power-of-two multiple of the input"))
    `STATIC_ASSERT (bus_out_if.ADDR_WIDTH + D == bus_in_if.ADDR_WIDTH, ("address width mismatch"))
    `STATIC_ASSERT (bus_in_if.ATTR_WIDTH == bus_out_if.ATTR_WIDTH, ("attribute width mismatch"))
    `STATIC_ASSERT (TD == TS + D, ("invalid parameter: the output tag must carry the slot index"))

    if (P == 1) begin : g_wire
        assign bus_out_if.req_valid = bus_in_if.req_valid;
        assign bus_out_if.req_data  = bus_in_if.req_data;
        assign bus_in_if.req_ready  = bus_out_if.req_ready;
        assign bus_in_if.rsp_valid  = bus_out_if.rsp_valid;
        assign bus_in_if.rsp_data   = bus_out_if.rsp_data;
        assign bus_out_if.rsp_ready = bus_in_if.rsp_ready;
    end else begin : g_widen
        wire [D-1:0] req_idx = bus_in_if.req_data.addr[D-1:0];
        wire [D-1:0] rsp_idx = bus_out_if.rsp_data.tag.value[D-1:0];

        wire [P-1:0][SRC_SIZE-1:0] req_byteen;
        for (genvar i = 0; i < P; ++i) begin : g_byteen
            assign req_byteen[i] = (req_idx == D'(i)) ? bus_in_if.req_data.byteen : '0;
        end

        assign bus_out_if.req_valid       = bus_in_if.req_valid;
        assign bus_out_if.req_data.rw     = bus_in_if.req_data.rw;
        assign bus_out_if.req_data.addr   = bus_in_if.req_data.addr[bus_in_if.ADDR_WIDTH-1:D];
        assign bus_out_if.req_data.data   = {P{bus_in_if.req_data.data}};
        assign bus_out_if.req_data.byteen = req_byteen;
        assign bus_out_if.req_data.attr   = bus_in_if.req_data.attr;
        assign bus_out_if.req_data.tag    = {bus_in_if.req_data.tag.uuid, bus_in_if.req_data.tag.value, req_idx};
        assign bus_in_if.req_ready        = bus_out_if.req_ready;

        wire [P-1:0][SRC_SIZE*8-1:0] rsp_data = bus_out_if.rsp_data.data;

        assign bus_in_if.rsp_valid        = bus_out_if.rsp_valid;
        assign bus_in_if.rsp_data.data    = rsp_data[rsp_idx];
        assign bus_in_if.rsp_data.tag     = {bus_out_if.rsp_data.tag.uuid, bus_out_if.rsp_data.tag.value[TD-UUID_WIDTH-1:D]};
        assign bus_out_if.rsp_ready       = bus_in_if.rsp_ready;
    end

endmodule
`TRACING_ON
