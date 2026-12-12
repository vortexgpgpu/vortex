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

// The gather stage of an LSU block's local path, for local-memory wavefronts
// (VX_CFG_LMEM_WAVEFRONT_ENABLE). It registers the block's local requests in
// one entry of twice the lanes. A plain read or store packet whose instruction
// has packets after it (mem_attr_wf_more) fills the entry's low half and waits
// a cycle: the request then at the input joins it in the high half if it is of
// the same kind (a read with a read, a store with a store), and the entry goes
// out as one request; otherwise the entry goes out alone and the input waits.
// Any other request fills the low half and goes out the next cycle.
//
// The joining request is the waiting instruction's next packet, or, when that
// packet had no local lanes, a later request of the block: either may join, as
// its lanes are the high ones, which local memory serves after the low ones at
// any bank they share.
//
// A wavefront's first packet has the low lanes and tag, its second the high
// ones. Of the high half, only the fields local memory uses for a plain read
// or store are kept: the lanes' addresses (the bits local memory decodes),
// store data, byte enables and, with atomics, the hart ids a store clears
// reservations of. Its other attributes go out as zero, which local memory
// takes for a plain access. The mark itself is a don't-care to local memory,
// which reads the bit only for an atomic. Responses come back a packet at a
// time in the low lanes.
//
// The wait releases itself: the entry goes out the cycle after its low half
// is filled, joined or not, so the low half never waits on the input; the
// input waits only for the entry to be taken, and local memory takes it
// without waiting on the block (its responses go to their own registers). The
// stress case is several blocks on one engine with its response queue full:
// the a100 and h100 profiles (four blocks) in the sgemm cells, and the
// parity-sgemm2-lmem-wavefront case (two blocks) in CI.
//
// Modelled by: sim/simx/mem/local_mem.cpp
module VX_lmem_gather import VX_gpu_pkg::*; #(
    parameter NUM_LANES  = 1,
    parameter TAG_WIDTH  = 1,
    // the low address bits local memory decodes
    parameter ADDR_WIDTH = 1
) (
    input wire           clk,
    input wire           reset,

    VX_lsu_mem_if.slave  in_if,
    VX_lsu_mem_if.master out_if,

    // the entry holds no request
    output wire          empty
);
    localparam WORD_WIDTH = LSU_WORD_SIZE * 8;

    // the entry goes out
    reg                                     valid_r;
    // the entry's low half waits for the next request
    reg                                     wait_r;
    // neither: one register, so empty adds no level to the LSU's busy
    reg                                     empty_r;
    reg                                     lo_rw;
    reg [NUM_LANES-1:0]                     lo_mask;
    reg [NUM_LANES-1:0][LSU_ADDR_WIDTH-1:0] lo_addr;
    reg [NUM_LANES-1:0][WORD_WIDTH-1:0]     lo_data;
    reg [NUM_LANES-1:0][LSU_WORD_SIZE-1:0]  lo_byteen;
    reg [NUM_LANES-1:0][MEM_ATTR_WIDTH-1:0] lo_user;
    reg [TAG_WIDTH-1:0]                     lo_tag;
    reg [NUM_LANES-1:0]                     hi_mask;
    reg [NUM_LANES-1:0][ADDR_WIDTH-1:0]     hi_addr;
    reg [NUM_LANES-1:0][WORD_WIDTH-1:0]     hi_data;
    reg [NUM_LANES-1:0][LSU_WORD_SIZE-1:0]  hi_byteen;
    reg [TAG_WIDTH-1:0]                     hi_tag;

    wire [NUM_LANES-1:0] in_marked;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_marked
        mem_bus_attr_t lane_attr;
        assign lane_attr    = mem_bus_attr_t'(in_if.req_data.user[i]);
        assign in_marked[i] = in_if.req_data.mask[i] && mem_attr_wf_more(lane_attr);
        `UNUSED_VAR (lane_attr)
    end

    // the atomic sideband is the same on every lane of a request
    mem_bus_attr_t in_attr0;
    assign in_attr0 = mem_bus_attr_t'(in_if.req_data.user[0]);
`ifdef VX_CFG_EXT_A_ENABLE
    wire in_amo = in_attr0.amo.amo_valid;
`else
    wire in_amo = 1'b0;
`endif
    `UNUSED_VAR (in_attr0)

    wire out_fire = valid_r && out_if.req_ready;
    // the entry takes a new request into its low half
    wire load  = in_if.req_valid && ((~valid_r && ~wait_r) || out_fire);
    // a marked lane carries no atomic, so a marked packet is a plain one
    wire start = (| in_marked);
    // the request at the input joins the waiting low half
    wire joins = wait_r && in_if.req_valid && ~in_amo && (in_if.req_data.rw == lo_rw);

    assign in_if.req_ready = ((~valid_r && ~wait_r) || out_fire) || joins;

    always @(posedge clk) begin
        if (reset) begin
            valid_r <= 1'b0;
            wait_r  <= 1'b0;
            empty_r <= 1'b1;
        end else if (wait_r) begin
            valid_r <= 1'b1;
            wait_r  <= 1'b0;
            empty_r <= 1'b0;
        end else if (load) begin
            valid_r <= ~start;
            wait_r  <= start;
            empty_r <= 1'b0;
        end else if (out_fire) begin
            valid_r <= 1'b0;
            empty_r <= 1'b1;
        end
        if (load) begin
            lo_rw     <= in_if.req_data.rw;
            lo_mask   <= in_if.req_data.mask;
            lo_addr   <= in_if.req_data.addr;
            lo_data   <= in_if.req_data.data;
            lo_byteen <= in_if.req_data.byteen;
            lo_user   <= in_if.req_data.user;
            lo_tag    <= in_if.req_data.tag;
            hi_mask   <= '0;
        end
        if (wait_r) begin
            hi_mask <= joins ? in_if.req_data.mask : '0;
        end
        if (joins) begin
            for (integer i = 0; i < NUM_LANES; ++i) begin
                hi_addr[i] <= in_if.req_data.addr[i][ADDR_WIDTH-1:0];
            end
            hi_data   <= in_if.req_data.data;
            hi_byteen <= in_if.req_data.byteen;
            hi_tag    <= in_if.req_data.tag;
        end
    end

    // a high lane's attributes: a plain access's, with its hart id
    wire [NUM_LANES-1:0][MEM_ATTR_WIDTH-1:0] hi_user;
`ifdef VX_CFG_EXT_A_ENABLE
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_hi_user
        reg [HART_ID_WIDTH-1:0] hi_hart_id;
        mem_bus_attr_t in_lane_attr, lane_attr;
        assign in_lane_attr = mem_bus_attr_t'(in_if.req_data.user[i]);
        always @(posedge clk) begin
            if (joins) begin
                hi_hart_id <= in_lane_attr.amo.hart_id;
            end
        end
        always @(*) begin
            lane_attr = '0;
            lane_attr.amo.hart_id = hi_hart_id;
        end
        assign hi_user[i] = lane_attr;
        `UNUSED_VAR (in_lane_attr)
    end
`else
    assign hi_user = '0;
`endif

    assign out_if.req_valid   = valid_r;
    assign out_if.req_data.rw = lo_rw;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
        assign out_if.req_data.mask[i]               = lo_mask[i];
        assign out_if.req_data.addr[i]               = lo_addr[i];
        assign out_if.req_data.data[i]               = lo_data[i];
        assign out_if.req_data.byteen[i]             = lo_byteen[i];
        assign out_if.req_data.user[i]               = lo_user[i];
        assign out_if.req_data.mask[NUM_LANES + i]   = hi_mask[i];
        assign out_if.req_data.addr[NUM_LANES + i]   = LSU_ADDR_WIDTH'(hi_addr[i]);
        assign out_if.req_data.data[NUM_LANES + i]   = hi_data[i];
        assign out_if.req_data.byteen[NUM_LANES + i] = hi_byteen[i];
        assign out_if.req_data.user[NUM_LANES + i]   = hi_user[i];
    end
    assign out_if.req_data.tag = {hi_tag, lo_tag};

    assign in_if.rsp_valid     = out_if.rsp_valid;
    assign in_if.rsp_data.mask = out_if.rsp_data.mask[NUM_LANES-1:0];
    assign in_if.rsp_data.data = out_if.rsp_data.data[NUM_LANES-1:0];
    assign in_if.rsp_data.tag  = out_if.rsp_data.tag[TAG_WIDTH-1:0];
    assign out_if.rsp_ready    = in_if.rsp_ready;
    `UNUSED_VAR (out_if.rsp_data)

    assign empty = empty_r;

`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (wait_r) begin
            `TRACE(2, ("%t: lmem-gather: joins=%b, rw=%b, lo_mask=%b, hi_mask=%b, tag=0x%0h\n",
                $time, joins, lo_rw, lo_mask, (joins ? in_if.req_data.mask : NUM_LANES'(0)), lo_tag))
        end
    end
`endif

endmodule
