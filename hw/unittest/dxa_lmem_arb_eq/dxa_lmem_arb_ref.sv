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

// Behavioural reference of the DXA row arbiter (VX_dxa_lmem_arb), written
// from its rule rather than its structure:
// - Workers form groups of GROUP neighbours (the last group may be smaller).
// - In each group a round-robin picks the lead: the first valid input after
//   the one it last granted.
// - The lead's partner is the first input after the lead in the group that
//   holds a beat (head_in), covers none of the lead's parts, has the same tag
//   value, and neither beat completes a transfer.
// - A round-robin over the groups that have a lead picks the write. Each part
//   comes from the partner when the partner covers it, else from the lead, at
//   that beat's address; part 0's address is the write's, and part p's goes in
//   the attribute above the completion bits. The completion bits and the tag
//   come from the lead, with the lead's input index inserted into the tag at
//   TAG_SEL_IDX. An input's attribute bits above its completion are unused.
// - The lead and the partner are taken (ready) when the write enters the output
//   buffer, the same two-entry registered buffer as the arbiter's.
module dxa_lmem_arb_ref import VX_gpu_pkg::*; #(
    parameter NUM_INPUTS  = 1,
    parameter PARTS       = 2,
    parameter DATA_SIZE   = 1,
    parameter ADDR_WIDTH  = 1,
    parameter TAG_WIDTH   = 1,
    parameter TAG_SEL_IDX = 0,
    parameter DONE_WIDTH  = 1,
    parameter GROUP       = 4,
    localparam ATTR_WIDTH = DONE_WIDTH + (PARTS - 1) * ADDR_WIDTH,
    localparam SEL_W      = arb_sel_bits(NUM_INPUTS, 1),
    localparam OUT_TAG_W  = TAG_WIDTH + SEL_W
) (
    input  wire                                   clk,
    input  wire                                   reset,

    input  wire [NUM_INPUTS-1:0]                  valid_in,
    input  wire [NUM_INPUTS-1:0]                  head_in,
    input  wire [NUM_INPUTS-1:0][ADDR_WIDTH-1:0]  addr_in,
    input  wire [NUM_INPUTS-1:0][DATA_SIZE*8-1:0] data_in,
    input  wire [NUM_INPUTS-1:0][DATA_SIZE-1:0]   byteen_in,
    input  wire [NUM_INPUTS-1:0][ATTR_WIDTH-1:0]  attr_in,
    input  wire [NUM_INPUTS-1:0][TAG_WIDTH-1:0]   tag_in,
    output reg  [NUM_INPUTS-1:0]                  ready_in,

    output wire                                   valid_out,
    output wire [ADDR_WIDTH-1:0]                  addr_out,
    output wire [DATA_SIZE*8-1:0]                 data_out,
    output wire [DATA_SIZE-1:0]                   byteen_out,
    output wire [ATTR_WIDTH-1:0]                  attr_out,
    output wire [OUT_TAG_W-1:0]                   tag_out,
    input  wire                                   ready_out
);
    localparam NUM_GROUPS  = (NUM_INPUTS + GROUP - 1) / GROUP;
    localparam PART_SIZE   = DATA_SIZE / PARTS;
    localparam PART_WIDTH  = PART_SIZE * 8;
    localparam TAG_VALUE_W = TAG_WIDTH - UUID_WIDTH;
    localparam DATAW       = ADDR_WIDTH + DATA_SIZE * 8 + DATA_SIZE + ATTR_WIDTH + OUT_TAG_W;

    // the last input each round-robin granted
    integer lead_rr [NUM_GROUPS];
    integer group_rr;

    function automatic integer group_size(input integer g);
        return ((NUM_INPUTS - g * GROUP) < GROUP) ? (NUM_INPUTS - g * GROUP) : GROUP;
    endfunction

    function automatic logic covers(input integer i, input integer p);
        return (| byteen_in[i][p * PART_SIZE +: PART_SIZE]);
    endfunction

    function automatic logic shares(input integer a, input integer b);
        logic disjoint = 1'b1;
        for (integer p = 0; p < PARTS; ++p) begin
            if (covers(a, p) && covers(b, p)) begin
                disjoint = 1'b0;
            end
        end
        return head_in[b] && disjoint
            && (tag_in[a][TAG_VALUE_W-1:0] == tag_in[b][TAG_VALUE_W-1:0])
            && ~attr_in[a][DONE_WIDTH-1] && ~attr_in[b][DONE_WIDTH-1];
    endfunction

    integer lead [NUM_GROUPS];     // input index, -1 when the group has no lead
    integer partner [NUM_GROUPS];  // input index, -1 when the lead goes alone
    integer sel_group;             // -1 when no group has a lead
    logic   write_valid;
    logic [DATAW-1:0] write_data;
    wire              buf_ready;

    always @(*) begin
        for (integer g = 0; g < NUM_GROUPS; ++g) begin
            lead[g] = -1;
            partner[g] = -1;
            for (integer k = 1; k <= group_size(g); ++k) begin
                if (lead[g] < 0 && valid_in[g * GROUP + (lead_rr[g] + k) % group_size(g)]) begin
                    lead[g] = g * GROUP + (lead_rr[g] + k) % group_size(g);
                end
            end
            if (lead[g] >= 0) begin
                for (integer d = 1; d < group_size(g); ++d) begin
                    if (partner[g] < 0
                     && shares(lead[g], g * GROUP + (lead[g] - g * GROUP + d) % group_size(g))) begin
                        partner[g] = g * GROUP + (lead[g] - g * GROUP + d) % group_size(g);
                    end
                end
            end
        end

        sel_group = -1;
        for (integer j = 1; j <= NUM_GROUPS; ++j) begin
            if (sel_group < 0 && lead[(group_rr + j) % NUM_GROUPS] >= 0) begin
                sel_group = (group_rr + j) % NUM_GROUPS;
            end
        end
        write_valid = (sel_group >= 0);

        ready_in = '0;
        write_data = '0;
        if (write_valid) begin
            automatic integer l = lead[sel_group];
            automatic integer m = partner[sel_group];
            automatic logic [PARTS-1:0][ADDR_WIDTH-1:0] p_addr;
            automatic logic [PARTS-1:0][PART_WIDTH-1:0] p_data;
            automatic logic [PARTS-1:0][PART_SIZE-1:0]  p_byteen;
            automatic logic [ATTR_WIDTH-1:0]            attr;
            automatic logic [TAG_WIDTH-1:0]             tag = tag_in[l];
            automatic logic [OUT_TAG_W-1:0]             otag = '0;
            for (integer p = 0; p < PARTS; ++p) begin
                automatic integer s = (m >= 0 && covers(m, p)) ? m : l;
                p_addr[p]   = addr_in[s];
                p_data[p]   = data_in[s][p * PART_WIDTH +: PART_WIDTH];
                p_byteen[p] = byteen_in[s][p * PART_SIZE +: PART_SIZE];
            end
            attr = ATTR_WIDTH'(attr_in[l][DONE_WIDTH-1:0]);
            for (integer p = 1; p < PARTS; ++p) begin
                attr[DONE_WIDTH + (p - 1) * ADDR_WIDTH +: ADDR_WIDTH] = p_addr[p];
            end
            // the lead's index goes into the tag at TAG_SEL_IDX
            for (integer b = 0; b < OUT_TAG_W; ++b) begin
                if (b < TAG_SEL_IDX) begin
                    otag[b] = tag[b];
                end else if (b < TAG_SEL_IDX + SEL_W) begin
                    otag[b] = 1'(l >> (b - TAG_SEL_IDX));
                end else begin
                    otag[b] = tag[b - SEL_W];
                end
            end
            write_data = {p_addr[0], p_data, p_byteen, attr, otag};
            ready_in[l] = buf_ready;
            if (m >= 0) begin
                ready_in[m] = buf_ready;
            end
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            for (integer g = 0; g < NUM_GROUPS; ++g) begin
                lead_rr[g] <= group_size(g) - 1;
            end
            group_rr <= NUM_GROUPS - 1;
        end else if (write_valid && buf_ready) begin
            lead_rr[sel_group] <= lead[sel_group] - sel_group * GROUP;
            group_rr <= sel_group;
        end
    end

    VX_elastic_buffer #(
        .DATAW   (DATAW),
        .SIZE    (2),
        .OUT_REG (1)
    ) out_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (write_valid),
        .ready_in  (buf_ready),
        .data_in   (write_data),
        .data_out  ({addr_out, data_out, byteen_out, attr_out, tag_out}),
        .valid_out (valid_out),
        .ready_out (ready_out)
    );

endmodule
