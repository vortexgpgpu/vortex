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

// Narrows the LSU's two-word lanes to the D-cache path's one-word lanes.
//
// A lane addresses one word. One that accesses only that word (in its low
// half), as every access but a vx_flw.q does, takes its own output lane, so the
// coalescer sees what it sees with one-word LSU lanes, and the word returns in
// the low half. A vx_flw.q lane reads both words in one access: the load goes
// in two passes, each carrying half the lanes, lane j of the pass on output
// lanes 2j and 2j+1, which the coalescer merges into one D-cache word. A pass
// with no active lane is skipped. Each pass's response holds its own lanes, so
// the scheduler merges the two as it does any partial response. The pass and
// the two-word flag ride in the tag's low bits, below the UUID.
//
// The load is taken with its first pass and its second pass's lanes are kept
// here, so the input's ready depends on registers only and the next request
// follows the second pass as it would follow a load held for it.
module VX_lsu_dcache_narrow import VX_gpu_pkg::*; #(
    parameter NUM_LANES = 2,
    // input tag width; the output tag has two more bits
    parameter TAG_WIDTH = 1
) (
    input wire              clk,
    input wire              reset,

    VX_lsu_mem_if.slave     lsu_in_if,
    VX_lsu_mem_if.master    lsu_out_if
);
    localparam WORD_SIZE  = LSU_MEM_WORD_SIZE;
    localparam WORD_WIDTH = WORD_SIZE * 8;
    localparam HALF_LANES = NUM_LANES / 2;
    localparam ADDR_WIDTH = $bits(lsu_in_if.req_data.addr[0]);
    localparam USER_WIDTH = $bits(lsu_in_if.req_data.user[0]);

    `STATIC_ASSERT (LSU_WORD_SIZE == 2 * WORD_SIZE, ("invalid parameter"))
    `STATIC_ASSERT ((NUM_LANES % 2) == 0, ("a wide load's two passes need an even lane count"))

    // the request

    wire [NUM_LANES-1:0][1:0][WORD_SIZE-1:0]  in_byteen = lsu_in_if.req_data.byteen;
    wire [NUM_LANES-1:0][1:0][WORD_WIDTH-1:0] in_data   = lsu_in_if.req_data.data;
    wire [NUM_LANES-1:0] in_mask = lsu_in_if.req_data.mask;

    // Only a vx_flw.q lane enables its high half, and every lane of one is
    // formatted so, active or not, so lane 0 tells.
    wire req_wide = in_byteen[0][1][WORD_SIZE-1];

    wire lo_any = (| in_mask[HALF_LANES-1:0]);
    wire hi_any = (| in_mask[NUM_LANES-1:HALF_LANES]);
    // the first pass carries the high half when the low half has no lane
    wire first_hi = ~lo_any;

    // the second pass, held
    reg                                   pass2_valid;
    reg [HALF_LANES-1:0]                  pass2_mask;
    reg [HALF_LANES-1:0][ADDR_WIDTH-1:0]  pass2_addr;
    reg [HALF_LANES-1:0][USER_WIDTH-1:0]  pass2_user;
    reg [TAG_WIDTH-1:0]                   pass2_tag;

    wire in_fire  = lsu_in_if.req_valid && lsu_in_if.req_ready;
    wire out_fire = lsu_out_if.req_valid && lsu_out_if.req_ready;

    always @(posedge clk) begin
        if (reset) begin
            pass2_valid <= 1'b0;
        end else if (in_fire) begin
            pass2_valid <= req_wide && lo_any && hi_any;
        end else if (out_fire) begin
            pass2_valid <= 1'b0;
        end
        if (in_fire) begin
            pass2_mask <= in_mask[NUM_LANES-1:HALF_LANES];
            pass2_addr <= lsu_in_if.req_data.addr[NUM_LANES-1:HALF_LANES];
            pass2_user <= lsu_in_if.req_data.user[NUM_LANES-1:HALF_LANES];
            pass2_tag  <= lsu_in_if.req_data.tag;
        end
    end

    for (genvar o = 0; o < NUM_LANES; ++o) begin : g_req
        // a wide pass's output lane o carries word o % 2 of lane o / 2 of the
        // pass, whose address is aligned to two words; any other request's
        // lane o carries lane o's word
        localparam h = o % 2;
        localparam lo_src = o / 2;
        localparam hi_src = HALF_LANES + o / 2;
        reg                  lane_mask;
        reg [ADDR_WIDTH-1:0] lane_addr;
        reg [WORD_WIDTH-1:0] lane_data;
        reg [WORD_SIZE-1:0]  lane_byteen;
        reg [USER_WIDTH-1:0] lane_user;
        always @(*) begin
            if (pass2_valid) begin
                lane_mask   = pass2_mask[lo_src];
                lane_addr   = {pass2_addr[lo_src][ADDR_WIDTH-1:1], 1'(h)};
                lane_data   = '0;
                lane_byteen = '1;
                lane_user   = pass2_user[lo_src];
            end else if (req_wide) begin
                lane_mask   = first_hi ? in_mask[hi_src] : in_mask[lo_src];
                lane_addr   = {(first_hi ? lsu_in_if.req_data.addr[hi_src][ADDR_WIDTH-1:1]
                                         : lsu_in_if.req_data.addr[lo_src][ADDR_WIDTH-1:1]), 1'(h)};
                lane_data   = '0;
                lane_byteen = '1;
                lane_user   = first_hi ? lsu_in_if.req_data.user[hi_src] : lsu_in_if.req_data.user[lo_src];
            end else begin
                lane_mask   = in_mask[o];
                lane_addr   = lsu_in_if.req_data.addr[o];
                lane_data   = in_data[o][0];
                lane_byteen = in_byteen[o][0];
                lane_user   = lsu_in_if.req_data.user[o];
            end
        end
        assign lsu_out_if.req_data.mask[o]   = lane_mask;
        assign lsu_out_if.req_data.addr[o]   = lane_addr;
        assign lsu_out_if.req_data.data[o]   = lane_data;
        assign lsu_out_if.req_data.byteen[o] = lane_byteen;
        assign lsu_out_if.req_data.user[o]   = lane_user;
    end

    // a wide request is a load
    wire out_wide = pass2_valid || req_wide;
    wire out_pass = pass2_valid || (req_wide && first_hi);
    wire [TAG_WIDTH-1:0] out_tag = pass2_valid ? pass2_tag : lsu_in_if.req_data.tag;

    assign lsu_out_if.req_valid    = pass2_valid || lsu_in_if.req_valid;
    assign lsu_out_if.req_data.rw  = ~pass2_valid && lsu_in_if.req_data.rw;
    assign lsu_out_if.req_data.tag = {out_tag, out_pass, out_wide};
    assign lsu_in_if.req_ready     = lsu_out_if.req_ready && ~pass2_valid;

    // every active lane of a wide load is wide and aligned, and no other
    // access uses a lane's high half
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_wide_lanes
        `RUNTIME_ASSERT(~(lsu_in_if.req_valid && in_mask[i])
                     || (req_wide ? ((& in_byteen[i]) && ~lsu_in_if.req_data.addr[i][0])
                                  : (in_byteen[i][1] == '0)),
            ("%t: *** a wide load's lane %0d is not wide, or a narrow lane uses its high half", $time, i))
    end
    `UNUSED_VAR (in_data)
    `RUNTIME_ASSERT(~(lsu_in_if.req_valid && req_wide) || ~lsu_in_if.req_data.rw,
        ("%t: *** a wide request is not a load", $time))

    // the response

    wire [TAG_WIDTH-1:0] rsp_tag;
    wire rsp_pass, rsp_wide;
    assign {rsp_tag, rsp_pass, rsp_wide} = lsu_out_if.rsp_data.tag;

    wire [NUM_LANES-1:0] out_mask = lsu_out_if.rsp_data.mask;
    wire [NUM_LANES-1:0][WORD_WIDTH-1:0] out_data = lsu_out_if.rsp_data.data;

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rsp
        // a wide pass returns lane i on output lanes 2j and 2j+1
        localparam j = i % HALF_LANES;
        wire in_pass = ((i / HALF_LANES) == int'(rsp_pass));
        assign lsu_in_if.rsp_data.mask[i] = rsp_wide ? (in_pass && (out_mask[2*j] || out_mask[2*j+1]))
                                                     : out_mask[i];
        assign lsu_in_if.rsp_data.data[i] = rsp_wide ? {out_data[2*j+1], out_data[2*j]}
                                                     : {out_data[i], out_data[i]};
    end

    assign lsu_in_if.rsp_valid    = lsu_out_if.rsp_valid;
    assign lsu_in_if.rsp_data.tag = rsp_tag;
    assign lsu_out_if.rsp_ready   = lsu_in_if.rsp_ready;

    // the coalescer merges a lane's two words, so they return together
    `RUNTIME_ASSERT(~(lsu_out_if.rsp_valid && rsp_wide)
                 || ((out_mask & {HALF_LANES{2'b01}}) == ((out_mask >> 1) & {HALF_LANES{2'b01}})),
        ("%t: *** a wide load lane's two words returned apart", $time))

endmodule
