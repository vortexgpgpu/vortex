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

// DXA shared-memory write arbiter, one bank row per cycle (DXA_LMEM_ROW).
//
// A worker's beat covers one or more line-wide parts of a bank row. Workers
// form fixed groups of GROUP neighbours. In each group a round-robin picks a
// lead beat, and the first beat after it in the group that covers other
// parts and targets the same core goes with it, even a beat its worker still
// holds for the rest of its row (head_in), unless either completes a
// transfer (a beat carrying the completion goes alone, so a write carries at
// most one completion). A round-robin over the groups picks the write. The parts are
// written at their own rows: part 0 at the request address, part p at the
// address carried in the attribute above the completion bits. Each bank is
// written at most once per cycle.
//
// Each input comes from a worker's row buffer (VX_dxa_row_buf): its valid
// and head flags are registers, and its address, data and byte enables come
// through the buffer's two-entry read select, so the choice starts one select
// after the registers. For every beat that could lead, the partner it would
// take and the beat that writes each part (as an index in the group) are
// formed from the inputs alone, beside the round-robins; the lead grant then
// only selects the part writers, so the part selects do not wait for the
// partner search and it drives no wide select. Each group takes its parts
// with a binary select over its own inputs, and the granted group's write is
// taken with a one-hot select, the level the output buffer's own select
// joins. A ready reaches back only into a worker's row buffer, where it pops
// the head; it does not reach the buffer's merge.

`include "VX_define.vh"

module VX_dxa_lmem_arb import VX_gpu_pkg::*; #(
    parameter NUM_INPUTS  = 1,
    parameter PARTS       = 2,
    parameter DATA_SIZE   = 1,
    parameter ADDR_WIDTH  = 1,
    parameter TAG_WIDTH   = 1,
    parameter TAG_SEL_IDX = 0,
    // completion bits {last, bar} at the bottom of the attribute
    parameter DONE_WIDTH  = 1,
    parameter ATTR_WIDTH  = DONE_WIDTH + (PARTS - 1) * ADDR_WIDTH,
    parameter REQ_OUT_BUF = 3,
    // workers per packing group
    parameter GROUP       = 4
) (
    input wire clk,
    input wire reset,

    VX_mem_bus_if.slave  bus_in_if [NUM_INPUTS],
    // an input holds a beat, ready to go (req_valid) or held for more of its
    // row; a held beat goes only as a partner
    input wire [NUM_INPUTS-1:0] head_in,
    VX_mem_bus_if.master bus_out_if [1]
);
    `STATIC_ASSERT ((PARTS > 1) && `IS_DIVISBLE(DATA_SIZE, PARTS), ("invalid parameter"))
    `STATIC_ASSERT ((ATTR_WIDTH == DONE_WIDTH + (PARTS - 1) * ADDR_WIDTH), ("invalid parameter"))
    `STATIC_ASSERT (`IS_POW2(GROUP), ("invalid parameter"))

    localparam PART_SIZE  = DATA_SIZE / PARTS;
    localparam PART_WIDTH = PART_SIZE * 8;
    localparam LOG_NUM_REQS = arb_sel_bits(NUM_INPUTS, 1);
    localparam OUT_TAG_W  = TAG_WIDTH + LOG_NUM_REQS;
    localparam TAG_VALUE_W = TAG_WIDTH - UUID_WIDTH;
    localparam REQ_DATAW  = ADDR_WIDTH + DATA_SIZE * 8 + DATA_SIZE + ATTR_WIDTH + OUT_TAG_W;
    localparam NUM_GROUPS = (NUM_INPUTS + GROUP - 1) / GROUP;

    wire [NUM_INPUTS-1:0]                    valid_in;
    wire [NUM_INPUTS-1:0][PARTS-1:0]         part_mask;
    wire [NUM_INPUTS-1:0]                    last_in;
    wire [NUM_INPUTS-1:0][TAG_VALUE_W-1:0]   tag_value_in;

    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_in
        assign valid_in[i] = bus_in_if[i].req_valid;
        for (genvar p = 0; p < PARTS; ++p) begin : g_part
            assign part_mask[i][p] = (| bus_in_if[i].req_data.byteen[p * PART_SIZE +: PART_SIZE]);
        end
        assign last_in[i]      = bus_in_if[i].req_data.attr[DONE_WIDTH-1];
        assign tag_value_in[i] = bus_in_if[i].req_data.tag.value;
        `UNUSED_VAR (bus_in_if[i].req_data.rw)
        if (ATTR_WIDTH > DONE_WIDTH) begin : g_attr_hi
            `UNUSED_VAR (bus_in_if[i].req_data.attr[ATTR_WIDTH-1:DONE_WIDTH])
        end
    end

    // groups: a round-robin lead per group, and the first beat after it that
    // can share its row; a round-robin over the groups picks the write

    localparam PART_W   = ADDR_WIDTH + PART_WIDTH + PART_SIZE;
    localparam LEAD_W   = `UP(LOG_NUM_REQS);

    wire                     out_ready;
    wire [NUM_GROUPS-1:0]    group_valid;
    wire [NUM_GROUPS-1:0]    group_onehot;
    wire                     group_gvalid;
    wire [NUM_INPUTS-1:0]    lead_in_group;
    wire [NUM_INPUTS-1:0]    partner_in_group;

    // each group's candidate write: its parts, its lead's completion bits and
    // tag, and its lead's index among all inputs
    wire [NUM_GROUPS-1:0][PARTS-1:0][PART_W-1:0]         group_part;
    wire [NUM_GROUPS-1:0][DONE_WIDTH + TAG_WIDTH - 1:0]  group_lead;
    wire [NUM_GROUPS-1:0][LEAD_W-1:0]                    group_lead_idx;

    for (genvar g = 0; g < NUM_GROUPS; ++g) begin : g_groups
        localparam BASE = g * GROUP;
        localparam SIZE = `MIN(GROUP, NUM_INPUTS - BASE);
        localparam SIZE_W = `LOG2UP(SIZE);
        wire [SIZE-1:0]   lead;
        wire [SIZE_W-1:0] lead_idx_g;
        VX_generic_arbiter #(
            .NUM_REQS (SIZE),
            .TYPE     ("R")
        ) lead_arb (
            .clk          (clk),
            .reset        (reset),
            .requests     (valid_in[BASE +: SIZE]),
            .grant_valid  (group_valid[g]),
            .grant_index  (lead_idx_g),
            .grant_onehot (lead),
            .grant_ready  (out_ready && group_onehot[g])
        );

        // pair[a][b]: beats a and b can share a row, formed once per pair;
        // can[a][b]: were a the lead, b could go with it (a lead is valid,
        // and the partner may be held)
        wire [SIZE-1:0][SIZE-1:0] pair;
        wire [SIZE-1:0][SIZE-1:0] can;
        for (genvar a = 0; a < SIZE; ++a) begin : g_a
            for (genvar b = 0; b < SIZE; ++b) begin : g_b
                if (a == b) begin : g_self
                    assign pair[a][b] = 1'b0;
                end else if (a < b) begin : g_lower
                    assign pair[a][b] = ((part_mask[BASE + a] & part_mask[BASE + b]) == '0)
                                     && (tag_value_in[BASE + a] == tag_value_in[BASE + b])
                                     && ~last_in[BASE + a] && ~last_in[BASE + b];
                end else begin : g_upper
                    assign pair[a][b] = pair[b][a];
                end
                assign can[a][b] = pair[a][b] && head_in[BASE + b];
            end
        end

        // pick[a][b]: were a the lead, b would be its partner, the first beat
        // after a that can share its row. The choice, and the beat that
        // writes each part, are formed for every lead from the inputs alone,
        // beside the round-robin, whose grant then only selects them.
        wire [SIZE-1:0][SIZE-1:0] pick;
        for (genvar a = 0; a < SIZE; ++a) begin : g_pick_a
            for (genvar b = 0; b < SIZE; ++b) begin : g_pick_b
                localparam D = (b + SIZE - a) % SIZE; // b's distance after a
                if (D == 0) begin : g_self
                    assign pick[a][b] = 1'b0;
                end else begin : g_other
                    wire [SIZE-1:0] nearer; // the beats between a and b
                    for (genvar c = 0; c < SIZE; ++c) begin : g_c
                        localparam DC = (c + SIZE - a) % SIZE;
                        assign nearer[c] = (DC != 0) && (DC < D) && can[a][c];
                    end
                    assign pick[a][b] = can[a][b] && ~(| nearer);
                end
            end
        end

        // writer[a][p]: were a the lead, the beat that writes part p: its
        // partner if that covers the part, else a
        wire [SIZE-1:0][PARTS-1:0][SIZE_W-1:0] writer;
        for (genvar a = 0; a < SIZE; ++a) begin : g_writer_a
            for (genvar p = 0; p < PARTS; ++p) begin : g_writer_p
                wire [SIZE-1:0] covers;
                for (genvar b = 0; b < SIZE; ++b) begin : g_cover
                    assign covers[b] = pick[a][b] && part_mask[BASE + b][p];
                end
                wire [SIZE_W-1:0] cover_idx;
                VX_onehot_encoder #(
                    .N (SIZE)
                ) cover_enc (
                    .data_in  (covers),
                    .data_out (cover_idx),
                    `UNUSED_PIN (valid_out)
                );
                assign writer[a][p] = (| covers) ? cover_idx : SIZE_W'(a);
            end
        end

        // the partner: the first beat after the lead that can share its row,
        // searched from the grant, the form the ready takes
        reg [SIZE-1:0] partner;
        always @(*) begin
            partner = '0;
            for (integer a = 0; a < SIZE; ++a) begin
                for (integer d = SIZE - 1; d > 0; --d) begin
                    if (lead[a] && can[a][(a + d) % SIZE]) begin
                        partner = '0;
                        partner[(a + d) % SIZE] = 1'b1;
                    end
                end
            end
        end
        assign partner_in_group[BASE +: SIZE] = partner;

        assign lead_in_group[BASE +: SIZE] = lead;

        // the group's write: each part from the beat its lead names for it
        for (genvar p = 0; p < PARTS; ++p) begin : g_part
            wire [SIZE-1:0][PART_W-1:0] part_in;
            wire [SIZE-1:0][SIZE_W-1:0] writer_p;
            for (genvar k = 0; k < SIZE; ++k) begin : g_in
                assign part_in[k] = {bus_in_if[BASE + k].req_data.addr,
                                     bus_in_if[BASE + k].req_data.data[p * PART_WIDTH +: PART_WIDTH],
                                     bus_in_if[BASE + k].req_data.byteen[p * PART_SIZE +: PART_SIZE]};
                assign writer_p[k] = writer[k][p];
            end
            wire [SIZE_W-1:0] owner;
            VX_onehot_mux #(
                .DATAW (SIZE_W),
                .N     (SIZE)
            ) owner_mux (
                .data_in  (writer_p),
                .sel_in   (lead),
                .data_out (owner)
            );
            VX_mux #(
                .DATAW (PART_W),
                .N     (SIZE)
            ) part_mux (
                .data_in  (part_in),
                .sel_in   (owner),
                .data_out (group_part[g][p])
            );
        end

        wire [SIZE-1:0][DONE_WIDTH + TAG_WIDTH - 1:0] lead_in;
        for (genvar k = 0; k < SIZE; ++k) begin : g_lead_in
            assign lead_in[k] = {bus_in_if[BASE + k].req_data.attr[DONE_WIDTH-1:0], bus_in_if[BASE + k].req_data.tag};
        end
        VX_mux #(
            .DATAW (DONE_WIDTH + TAG_WIDTH),
            .N     (SIZE)
        ) lead_mux (
            .data_in  (lead_in),
            .sel_in   (lead_idx_g),
            .data_out (group_lead[g])
        );
        // BASE is a multiple of GROUP, a power of two: its low bits are free
        assign group_lead_idx[g] = LEAD_W'(BASE) | LEAD_W'(lead_idx_g);

        if (SIZE == 1) begin : g_alone
            `UNUSED_VAR (pair)
            `UNUSED_VAR (can)
            `UNUSED_VAR (last_in[BASE])
            `UNUSED_VAR (tag_value_in[BASE])
            `UNUSED_VAR (head_in[BASE])
            `UNUSED_VAR (part_mask[BASE])
        end
    end

    VX_generic_arbiter #(
        .NUM_REQS (NUM_GROUPS),
        .TYPE     ("R")
    ) group_arb (
        .clk          (clk),
        .reset        (reset),
        .requests     (group_valid),
        .grant_valid  (group_gvalid),
        `UNUSED_PIN (grant_index),
        .grant_onehot (group_onehot),
        .grant_ready  (out_ready)
    );

    // granted beats
    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_ready
        wire lead_i    = group_onehot[i / GROUP] && lead_in_group[i];
        wire partner_i = group_onehot[i / GROUP] && partner_in_group[i];
        assign bus_in_if[i].req_ready = out_ready && (lead_i || partner_i);
    end

    // the granted group's write
    wire [NUM_GROUPS-1:0][PARTS * PART_W + DONE_WIDTH + TAG_WIDTH + LEAD_W - 1:0] group_data;
    for (genvar g = 0; g < NUM_GROUPS; ++g) begin : g_group_data
        assign group_data[g] = {group_part[g], group_lead[g], group_lead_idx[g]};
    end

    wire [PARTS-1:0][PART_W-1:0] sel_part;
    wire [DONE_WIDTH-1:0] lead_done;
    wire [TAG_WIDTH-1:0]  lead_tag;
    wire [LEAD_W-1:0]     lead_idx;

    VX_onehot_mux #(
        .DATAW (PARTS * PART_W + DONE_WIDTH + TAG_WIDTH + LEAD_W),
        .N     (NUM_GROUPS)
    ) group_mux (
        .data_in  (group_data),
        .sel_in   (group_onehot),
        .data_out ({sel_part, lead_done, lead_tag, lead_idx})
    );

    wire [PARTS-1:0][ADDR_WIDTH-1:0]  part_addr;
    wire [PARTS-1:0][PART_WIDTH-1:0]  part_data;
    wire [PARTS-1:0][PART_SIZE-1:0]   part_byteen;
    for (genvar p = 0; p < PARTS; ++p) begin : g_sel_part
        assign {part_addr[p], part_data[p], part_byteen[p]} = sel_part[p];
    end

    wire [OUT_TAG_W-1:0] out_tag;
    if (LOG_NUM_REQS != 0) begin : g_tag_sel
        VX_bits_insert #(
            .N   (TAG_WIDTH),
            .S   (LOG_NUM_REQS),
            .POS (TAG_SEL_IDX)
        ) bits_insert (
            .data_in  (lead_tag),
            .ins_in   (lead_idx),
            .data_out (out_tag)
        );
    end else begin : g_tag
        `UNUSED_VAR (lead_idx)
        assign out_tag = lead_tag;
    end

    wire [ATTR_WIDTH-1:0] out_attr;
    for (genvar p = 1; p < PARTS; ++p) begin : g_attr_addr
        assign out_attr[DONE_WIDTH + (p - 1) * ADDR_WIDTH +: ADDR_WIDTH] = part_addr[p];
    end
    assign out_attr[DONE_WIDTH-1:0] = lead_done;

    wire [REQ_DATAW-1:0] req_data_out;

    VX_elastic_buffer #(
        .DATAW   (REQ_DATAW),
        .SIZE    (`TO_OUT_BUF_SIZE(REQ_OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(REQ_OUT_BUF)),
        .LUTRAM  (`TO_OUT_BUF_LUTRAM(REQ_OUT_BUF))
    ) out_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (group_gvalid),
        .ready_in  (out_ready),
        .data_in   ({part_addr[0], part_data, part_byteen, out_attr, out_tag}),
        .data_out  (req_data_out),
        .valid_out (bus_out_if[0].req_valid),
        .ready_out (bus_out_if[0].req_ready)
    );

    assign bus_out_if[0].req_data.rw = 1'b1;
    assign {
        bus_out_if[0].req_data.addr,
        bus_out_if[0].req_data.data,
        bus_out_if[0].req_data.byteen,
        bus_out_if[0].req_data.attr,
        bus_out_if[0].req_data.tag
    } = req_data_out;

    // writes only: no response
    assign bus_out_if[0].rsp_ready = 1'b0;
    `UNUSED_VAR (bus_out_if[0].rsp_valid)
    `UNUSED_VAR (bus_out_if[0].rsp_data)
    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_rsp
        assign bus_in_if[i].rsp_valid = 1'b0;
        assign bus_in_if[i].rsp_data  = '0;
        `UNUSED_VAR (bus_in_if[i].rsp_ready)
    end

endmodule
