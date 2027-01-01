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

// One pass engine of the warp-wide local memory. It takes a whole warp request
// and gives it to the banks in passes: in a pass every bank goes to the lowest
// pending lane that maps to it, and a plain read also serves every pending lane
// reading that lane's word. Lanes left over replay in the next passes, and the
// request retires before the next one starts.
//
//   S0  the engine's input queue of two requests; the head's lanes' words are
//       compared pairwise
//   S1  the request, its comparison matrices, its pending lanes and the next
//       pass's bank winners; a pass moves the winners' rows and payloads into
//       the bank registers
//   then the banks access their SRAM, two cycles after the pass each served
//   lane takes its bank's word into the response register, and from there the
//   response enters the response queue, or passes it when it is empty, on its
//   way to its block's response register.
//
// The pair matrices are computed once per request, and each pass's bank
// winners and whether it is the last are registered ahead of it, so nothing
// combinational sits in front of the bank registers but the winners' row and
// payload mux. The first pass's winners come from S0, and so do the lanes it
// leaves, so the second pass's winners are found while the first goes out and
// the second pass follows at once. A later replay finds the next winners in the
// cycle after a pass, so from the third pass on a conflicting request replays
// at one pass per two cycles. The last pass frees S1 in its own cycle.
//
// Plain stores to different units (4 bytes or 1 byte) of
// one bank word do not compete for the bank: they win it together, and the bank
// mux ORs their disjoint bytes into one write. Lanes that share a unit still
// land in lane order, and atomics never merge.
//
// With two contexts (NUM_CTX = 2, multi-request), a request may carry the warp
// requests of two blocks, which go through the engine as one: their lanes are
// numbered across both, context 0's first, so context 0's lanes win their
// banks first and each bank still serves its lanes in order. A read lane joins
// only a read winner, and only stores merge. Context 1 is never an atomic. A
// pass answers each context it served lanes of, so it may push two responses,
// and the response queue takes and gives two a cycle, in order. When each
// context alone goes in one pass but the two do not, the first pass serves
// context 0, with context 1's reads of its words, and the second the rest,
// whose winners are context 1's own: the second pass follows the first at
// once, and each context answers in one response.
module VX_lmem_engine import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES       = 4,
    parameter NUM_BANKS       = 4,
    parameter WORD_SIZE       = 4,
    // word address width
    parameter ADDR_WIDTH      = 12,
    parameter TAG_WIDTH       = 8,
    // per-lane write payload carried to the banks (data, byte enables, atomic sideband)
    parameter PAYLOAD_WIDTH   = 1,
    // request attributes common to every lane
    parameter ATTR_WIDTH      = 1,
    parameter NUM_BLOCKS      = 1,
    parameter RSP_QUEUE_SIZE  = 8,
    // plain stores to different units of one bank word share its access;
    // the payload's low bits are then {byte enables, data}
    parameter STORE_MERGE     = 0,
    parameter MERGE_UNIT      = 4,
    parameter PREVIEW         = 0,
    // the blocks' requests one request carries: 1, or 2 with multi-request
    parameter NUM_CTX         = 1,
    // A dedicated engine serves only one block, regardless of its block ID.
    parameter NUM_OWNERS      = NUM_BLOCKS,
    // count each owner's stores and atomics until their last pass
    parameter WRITE_TRACK     = 1,

    parameter WORD_WIDTH      = WORD_SIZE * 8,
    parameter BLOCK_WIDTH     = `UP(`CLOG2(NUM_BLOCKS)),
    parameter DONE_WIDTH      = `CLOG2(NUM_BLOCKS + 1),
    parameter BANK_ADDR_WIDTH = ADDR_WIDTH - `CLOG2(NUM_BANKS)
) (
    input wire                                       clk,
    input wire                                       reset,

    // request; context c's fields are entry c
    input wire                                       req_valid,
    // context 1 holds a request too
    input wire                                       req_pair,
    input wire [NUM_CTX-1:0][BLOCK_WIDTH-1:0]        req_block,
    // reads and atomics respond, stores do not
    input wire [NUM_CTX-1:0]                         req_rw,
    // a plain read: its lanes of one word share a bank access
    input wire [NUM_CTX-1:0]                         req_read,
    // context 0 only
    input wire                                       req_amo,
    input wire [ATTR_WIDTH-1:0]                      req_attr,
    input wire [NUM_CTX-1:0][NUM_LANES-1:0]          req_mask,
    input wire [NUM_CTX-1:0][NUM_LANES-1:0][ADDR_WIDTH-1:0] req_addr,
    input wire [NUM_CTX-1:0][NUM_LANES-1:0][PAYLOAD_WIDTH-1:0] req_payload,
    input wire [NUM_CTX-1:0][TAG_WIDTH-1:0]          req_tag,
    output wire                                      req_ready,

    // busy for any request; holds_write for each block with a store or atomic
    output wire                                      busy,
    output wire [NUM_OWNERS-1:0]                     holds_write,

    // the banks are free for a pass this cycle
    input wire                                       pass_en,
    output wire [NUM_BANKS-1:0]                      want_banks,
    output wire                                      want_amo,
    output wire                                      want_read,
    // a pass is ready to go but for pass_en (the DMA arbitration's input)
    output wire                                      pass_wait,
    // an atomic pass went out
    output wire                                      pass_amo,

    // bank requests, registered
    output wire [NUM_BANKS-1:0]                      bank_valid,
    output wire [NUM_BANKS-1:0]                      bank_rw,
    output wire                                      bank_amo,
    output wire [ATTR_WIDTH-1:0]                     bank_attr,
    output wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] bank_addr,
    output wire [NUM_BANKS-1:0][PAYLOAD_WIDTH-1:0]   bank_payload,

    // the banks' read data, two cycles after the pass
    input wire [NUM_BANKS-1:0][WORD_WIDTH-1:0]       bank_rdata,

    // the response queue's first NUM_CTX entries, in order; entry 1 is taken
    // only with entry 0. rsp_done counts this engine's responses the blocks
    // took this cycle.
    output wire [NUM_CTX-1:0]                        rsp_valid,
    output wire [NUM_CTX-1:0][BLOCK_WIDTH-1:0]       rsp_block,
    output wire [NUM_CTX-1:0][NUM_LANES-1:0]         rsp_mask,
    output wire [NUM_CTX-1:0][NUM_LANES-1:0][WORD_WIDTH-1:0] rsp_data,
    output wire [NUM_CTX-1:0][TAG_WIDTH-1:0]         rsp_tag,
    input wire [NUM_CTX-1:0]                         rsp_take,
    input wire [DONE_WIDTH-1:0]                      rsp_done,

    // perf: lanes served by this cycle's pass, whether each context stores,
    // whether lanes were left over, and a pass ready but held off by ~pass_en
    output wire [NUM_CTX-1:0][NUM_LANES-1:0]         perf_served,
    output wire [NUM_CTX-1:0]                        perf_store,
    output wire                                      perf_replay,
    output wire                                      perf_held
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam BANK_SEL_BITS  = `CLOG2(NUM_BANKS);
    localparam BANK_SEL_WIDTH = `UP(BANK_SEL_BITS);
    localparam CREDIT_WIDTH   = `CLOG2(RSP_QUEUE_SIZE + 1);
    localparam RSP_DATAW      = BLOCK_WIDTH + NUM_LANES + NUM_LANES * WORD_WIDTH + TAG_WIDTH;
    localparam NUM_UNITS      = `UP(WORD_SIZE / MERGE_UNIT);
    localparam MERGE_ENABLE   = (STORE_MERGE != 0) && (NUM_UNITS > 1);
    // the lanes of all contexts, context 0's first
    localparam NL             = NUM_CTX * NUM_LANES;
    localparam MULTI          = (NUM_CTX > 1);

    `STATIC_ASSERT(ADDR_WIDTH > BANK_SEL_BITS, ("invalid parameter"))
    `STATIC_ASSERT(!MERGE_ENABLE || (PAYLOAD_WIDTH >= WORD_WIDTH + WORD_SIZE), ("invalid parameter"))
    `STATIC_ASSERT((NUM_CTX == 1) || (NUM_CTX == 2), ("invalid parameter"))
    // the paired response queue indexes its two RAMs' rows by pointer bits
    `STATIC_ASSERT(!MULTI || ((RSP_QUEUE_SIZE >= 4) && `IS_POW2(RSP_QUEUE_SIZE)), ("invalid parameter"))

    // S0: the engine's input queue. Holding two requests, it takes one in any
    // cycle that starts with at most one, so its ready is a register and the
    // head stays put while S1 is busy.

    localparam S0_DATAW = NUM_CTX * (BLOCK_WIDTH + 2 + NUM_LANES + NUM_LANES * (ADDR_WIDTH + PAYLOAD_WIDTH) + TAG_WIDTH)
                        + (NUM_CTX - 1) + 1 + ATTR_WIDTH;

    wire                                    s0_valid;
    wire                                    s0_pair;
    wire [NUM_CTX-1:0][BLOCK_WIDTH-1:0]     s0_block;
    wire [NUM_CTX-1:0]                      s0_rw;
    wire [NUM_CTX-1:0]                      s0_read;
    wire                                    s0_amo;
    wire [ATTR_WIDTH-1:0]                   s0_attr;
    wire [NL-1:0]                           s0_mask;
    wire [NL-1:0][ADDR_WIDTH-1:0]           s0_addr;
    wire [NL-1:0][PAYLOAD_WIDTH-1:0]        s0_payload;
    wire [NUM_CTX-1:0][TAG_WIDTH-1:0]       s0_tag;
    wire [S0_DATAW-1:0]                     s0_data_in;
    wire [S0_DATAW-1:0]                     s0_data_out;
    wire                                    s1_free;

    if (MULTI) begin : g_s0_pair
        // context 1's fields are a request only with req_pair
        wire [1:0][NUM_LANES-1:0] req_mask_in = {req_mask[1] & {NUM_LANES{req_pair}}, req_mask[0]};
        assign s0_data_in = {req_pair, req_block, req_rw, req_read, req_amo, req_attr, req_mask_in, req_addr, req_payload, req_tag};
        assign {s0_pair, s0_block, s0_rw, s0_read, s0_amo, s0_attr, s0_mask, s0_addr, s0_payload, s0_tag} = s0_data_out;
    end else begin : g_s0_single
        assign s0_data_in = {req_block, req_rw, req_read, req_amo, req_attr, req_mask, req_addr, req_payload, req_tag};
        assign {s0_block, s0_rw, s0_read, s0_amo, s0_attr, s0_mask, s0_addr, s0_payload, s0_tag} = s0_data_out;
        assign s0_pair = 1'b0;
        `UNUSED_VAR (req_pair)
    end

    VX_elastic_buffer #(
        .DATAW   (S0_DATAW),
        .SIZE    (2),
        .OUT_REG (1)
    ) s0_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (req_valid),
        .ready_in  (req_ready),
        .data_in   (s0_data_in),
        .data_out  (s0_data_out),
        .valid_out (s0_valid),
        .ready_out (s1_free)
    );

    // per lane: its context is a plain read, or a plain store
    wire [NL-1:0] s0_lread;
    wire [NL-1:0] s0_lstore;
    for (genvar k = 0; k < NL; ++k) begin : g_s0_lanes
        assign s0_lread[k]  = s0_read[k / NUM_LANES];
        assign s0_lstore[k] = s0_rw[k / NUM_LANES] && ~s0_amo;
    end

    // store merging: the units of its word each lane writes
    wire [NL-1:0][NUM_UNITS-1:0] s0_units;
    if (MERGE_ENABLE) begin : g_units
        for (genvar i = 0; i < NL; ++i) begin : g_lanes
            for (genvar u = 0; u < NUM_UNITS; ++u) begin : g_unit
                assign s0_units[i][u] = (| s0_payload[i][WORD_WIDTH + u * MERGE_UNIT +: MERGE_UNIT]);
            end
        end
    end else begin : g_no_units
        assign s0_units = '1;
        `UNUSED_VAR (s0_units)
        `UNUSED_VAR (s0_lstore)
    end

    // pairwise comparison for lower lanes j < i: bank_conflict[i][j], the lanes
    // compete for one bank, which merging stores do not, and same_word[i][j]

    wire [NL-1:0][NL-1:0] s0_bank_conflict;
    wire [NL-1:0][NL-1:0] s0_same_word;
    wire [NL-1:0][NL-1:0] s0_conflict;
    for (genvar i = 0; i < NL; ++i) begin : g_cmp_i
        for (genvar j = 0; j < NL; ++j) begin : g_cmp_j
            if (j < i) begin : g_lower
                wire merge;
                wire both_read = MULTI ? (s0_lread[i] && s0_lread[j]) : s0_read[0];
                if (BANK_SEL_BITS != 0) begin : g_banks
                    assign s0_bank_conflict[i][j] = (s0_addr[i][BANK_SEL_BITS-1:0] == s0_addr[j][BANK_SEL_BITS-1:0]) && ~merge;
                end else begin : g_one_bank
                    assign s0_bank_conflict[i][j] = ~merge;
                end
                assign s0_same_word[i][j] = (s0_addr[i] == s0_addr[j]);
                if (MERGE_ENABLE) begin : g_merge
                    wire both_store = MULTI ? (s0_lstore[i] && s0_lstore[j]) : s0_lstore[0];
                    assign merge = both_store && s0_same_word[i][j] && ~(| (s0_units[i] & s0_units[j]));
                end else begin : g_no_merge
                    assign merge = 1'b0;
                end
                // two lanes that need different passes
                assign s0_conflict[i][j] = s0_mask[i] && s0_mask[j] && s0_bank_conflict[i][j]
                                        && ~(both_read && s0_same_word[i][j]);
            end else begin : g_none
                assign s0_bank_conflict[i][j] = 1'b0;
                assign s0_same_word[i][j] = 1'b0;
                assign s0_conflict[i][j]  = 1'b0;
            end
        end
    end
    wire s0_one_pass = ~(| s0_conflict);

    // the first pass's bank winners: each bank's lowest lane, and the stores that merge with it
    wire [NL-1:0] s0_first;
    for (genvar i = 0; i < NL; ++i) begin : g_s0_first
        assign s0_first[i] = s0_mask[i] && ~(| (s0_mask & s0_bank_conflict[i]));
    end

    // Two contexts that each go in one pass on their own but not together:
    // the first pass's winners are context 0's, and the second pass's are
    // context 1's own first winners, minus the lanes the first pass served.
    // Each context then answers in one response.
    wire          s0_back_to_back;
    wire [NL-1:0] s0_next;
    wire [NL-1:0] s0_winners;
    if (MULTI) begin : g_s0_b2b
        wire [NL-1:0] ctx1_lanes = {{NUM_LANES{1'b1}}, {NUM_LANES{1'b0}}};
        wire [1:0] ctx_one_pass;
        for (genvar c = 0; c < 2; ++c) begin : g_ctx
            wire [NUM_LANES-1:0] lane_conflict;
            for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
                assign lane_conflict[i] = (| s0_conflict[c * NUM_LANES + i][c * NUM_LANES +: NUM_LANES]);
            end
            assign ctx_one_pass[c] = ~(| lane_conflict);
        end
        assign s0_back_to_back = s0_pair && (& ctx_one_pass);
        for (genvar i = 0; i < NL; ++i) begin : g_next
            assign s0_next[i] = ctx1_lanes[i] && s0_mask[i] && ~(| (s0_mask & ctx1_lanes & s0_bank_conflict[i]));
        end
        assign s0_winners = (s0_back_to_back && ~s0_one_pass) ? (s0_first & ~ctx1_lanes) : s0_first;
    end else begin : g_s0_no_b2b
        assign s0_back_to_back = 1'b0;
        assign s0_next = '0;
        assign s0_winners = s0_first;
    end

    // The lanes the first pass leaves: all but its winners and the read lanes
    // of their words. S1 finds the second pass's winners among them while the
    // first pass goes out.
    wire [NL-1:0] s0_join = MULTI ? (s0_first & s0_lread) : s0_first;
    wire [NL-1:0] s0_rest;
    for (genvar i = 0; i < NL; ++i) begin : g_s0_rest
        assign s0_rest[i] = s0_mask[i] && ~s0_first[i] && ~(s0_lread[i] && (| (s0_join & s0_same_word[i])));
    end

    // S1

    reg                          s1_valid;
    // the bank winners of the next pass are in s1_winners
    reg                          s1_ready;
    // the next pass serves every pending lane
    reg                                    s1_last;
    reg [NL-1:0]                           s1_winners;
    reg [NUM_CTX-1:0][BLOCK_WIDTH-1:0]     s1_block;
    reg [NUM_CTX-1:0]                      s1_rw;
    reg [NUM_CTX-1:0]                      s1_read;
    reg                                    s1_amo;
    reg [ATTR_WIDTH-1:0]                   s1_attr;
    reg [NL-1:0]                           s1_pending;
    // the lanes the next pass leaves, before the first pass; then s1_pending
    reg [NL-1:0]                           s1_rest;
    // the request made a pass
    reg                                    s1_replay;
    reg [NL-1:0][ADDR_WIDTH-1:0]           s1_addr;
    reg [NL-1:0][PAYLOAD_WIDTH-1:0]        s1_payload;
    reg [NUM_CTX-1:0][TAG_WIDTH-1:0]       s1_tag;
    reg [NL-1:0][NL-1:0]                   s1_bank_conflict;
    reg [NL-1:0][NL-1:0]                   s1_same_word;
    wire                                   s1_pair;
    wire                                   s1_back_to_back;
    wire [NL-1:0]                          s1_next;

    wire [NL-1:0] s1_lread;
    for (genvar k = 0; k < NL; ++k) begin : g_s1_lanes
        assign s1_lread[k] = s1_read[k / NUM_LANES];
    end

    // A pass serves the registered bank winners and the pending read lanes of
    // their words. The next winners, and whether the pass after serves them all,
    // come from s1_rest: in the first pass's cycle it holds the lanes that pass
    // leaves (from S0), so the second pass follows at once; after a later pass
    // the next cycle finds them, so from the third pass on a request replays at
    // one pass per two cycles. The last pass frees S1.

    // a read lane joins a read winner of its word
    wire [NL-1:0] join_src = MULTI ? (s1_winners & s1_lread) : s1_winners;
    wire [NL-1:0] served;
    for (genvar i = 0; i < NL; ++i) begin : g_served
        assign served[i] = s1_winners[i] || (s1_lread[i] && s1_pending[i] && (| (join_src & s1_same_word[i])));
    end

    wire [NL-1:0]         winners_n;
    wire [NL-1:0][NL-1:0] pending_conflict;
    for (genvar i = 0; i < NL; ++i) begin : g_winners_n
        assign winners_n[i] = s1_rest[i] && ~(| (s1_rest & s1_bank_conflict[i]));
        for (genvar j = 0; j < NL; ++j) begin : g_conflict
            wire both_read = MULTI ? (s1_lread[i] && s1_lread[j]) : s1_read[0];
            assign pending_conflict[i][j] = s1_rest[i] && s1_rest[j] && s1_bank_conflict[i][j]
                                         && ~(both_read && s1_same_word[i][j]);
        end
    end
    wire last_n = ~(| pending_conflict);

    // the contexts that respond
    wire [NUM_CTX-1:0] has_rsp;
    for (genvar c = 0; c < NUM_CTX; ++c) begin : g_has_rsp
        if (c == 0) begin : g_first
            assign has_rsp[c] = ~s1_rw[c];
        end else begin : g_paired
            assign has_rsp[c] = ~s1_rw[c] && s1_pair;
        end
    end

    // A pass takes a response slot for each context that responds. With two
    // contexts:
    // - release: a slot comes back when the LSU takes the response from its
    //   block's response register (rsp_done), or a cycle after the pass for a
    //   context the pass served no lane of (rsp_drop);
    // - no wait cycle: credit_ge1_r and credit_ge2_r are registered from
    //   credits_n, so they hold this cycle's count exactly;
    // - no deadlock: the block registers drain to the LSU whatever the engine
    //   does, so a pair waiting for two slots gets them;
    // - stress case: 4 blocks, mostly reads, RSP_QUEUE_SIZE = 4, the smallest
    //   queue (lmem_access, as in regression:lmem-access-amo-multi-req-merge).
    reg [CREDIT_WIDTH-1:0] credits;
    wire credit_ok;
    wire [CREDIT_WIDTH-1:0] credits_n;
    if (MULTI) begin : g_credit_pair
        reg credit_ge1_r;
        reg credit_ge2_r;
        always @(posedge clk) begin
            if (reset) begin
                credit_ge1_r <= 1'b1;
                credit_ge2_r <= 1'b1;
            end else begin
                credit_ge1_r <= (credits_n >= CREDIT_WIDTH'(1));
                credit_ge2_r <= (credits_n >= CREDIT_WIDTH'(2));
            end
        end
        assign credit_ok = (& has_rsp) ? credit_ge2_r : (~(| has_rsp) || credit_ge1_r);
    end else begin : g_credit_single
        assign credit_ok = ~has_rsp[0] || (credits != '0);
    end

    // a pass ready to go; pass_en lets it go
    assign pass_wait = s1_valid && s1_ready && credit_ok;
    wire pass_fire  = pass_wait && pass_en;
    // Only single-context engines participate in bank and DMA arbitration.
    wire pass_ready = PREVIEW && s1_valid && s1_ready && credit_ok;
    assign want_amo = pass_ready && s1_amo;
    assign want_read = pass_ready && s1_read[0];
    wire s1_release = pass_fire && s1_last;
    assign s1_free  = ~s1_valid || s1_release;
    wire   s1_load  = s0_valid && s1_free;

    always @(posedge clk) begin
        if (reset) begin
            s1_valid <= 1'b0;
        end else if (s1_load) begin
            s1_valid <= 1'b1;
        end else if (s1_release) begin
            s1_valid <= 1'b0;
        end
        if (s1_load) begin
            s1_ready     <= 1'b1;
            s1_last      <= s0_one_pass;
            s1_winners   <= s0_winners;
            s1_pending   <= s0_mask;
            s1_rest      <= s0_rest;
            s1_replay    <= 1'b0;
            s1_block     <= s0_block;
            s1_rw        <= s0_rw;
            s1_read      <= s0_read;
            s1_amo       <= s0_amo;
            s1_attr      <= s0_attr;
            s1_addr      <= s0_addr;
            s1_payload   <= s0_payload;
            s1_tag       <= s0_tag;
            s1_bank_conflict <= s0_bank_conflict;
            s1_same_word <= s0_same_word;
            if (MERGE_ENABLE) begin
                // clear what a lane does not write: the bank mux ORs its winners
                for (integer i = 0; i < NL; ++i) begin
                    for (integer u = 0; u < NUM_UNITS; ++u) begin
                        if (~s0_units[i][u]) begin
                            s1_payload[i][u * MERGE_UNIT * 8 +: MERGE_UNIT * 8] <= '0;
                        end
                    end
                end
            end
        end else if (pass_fire) begin
            // the second pass follows the first at once
            s1_ready     <= ~s1_replay;
            s1_replay    <= 1'b1;
            s1_pending   <= s1_pending & ~served;
            s1_rest      <= s1_pending & ~served;
            if (s1_back_to_back) begin
                s1_last    <= 1'b1;
                s1_winners <= s1_next & ~served;
            end else if (~s1_replay) begin
                s1_last    <= last_n;
                s1_winners <= winners_n;
            end
        end else if (~s1_ready) begin
            s1_ready     <= 1'b1;
            s1_last      <= last_n;
            s1_winners   <= winners_n;
        end
    end

    if (MULTI) begin : g_s1_pair
        reg          pair_r;
        reg          back_to_back_r;
        reg [NL-1:0] next_r;
        always @(posedge clk) begin
            if (s1_load) begin
                pair_r         <= s0_pair;
                back_to_back_r <= s0_back_to_back;
                next_r         <= s0_next;
            end else if (pass_fire) begin
                // only the first pass goes straight on
                back_to_back_r <= 1'b0;
            end
        end
        assign s1_pair         = pair_r;
        assign s1_back_to_back = back_to_back_r;
        assign s1_next         = next_r;
    end else begin : g_s1_single
        assign s1_pair         = 1'b0;
        assign s1_back_to_back = 1'b0;
        assign s1_next         = '0;
        `UNUSED_VAR ({s0_pair, s0_back_to_back, s0_next, s1_pair, s1_next})
    end

    `RUNTIME_ASSERT(~s1_release || ((s1_pending & ~served) == '0),
        ("%t: *** %s last pass leaves lanes pending: pending=%b, served=%b", $time, INSTANCE_ID, s1_pending, served))

    if (WRITE_TRACK) begin : g_track
        // A pair always comes from distinct blocks. Each block can occupy at
        // most one context in each of S0's two entries and in S1.
        if (MULTI) begin : g_pair_check
            `RUNTIME_ASSERT(~(req_valid && req_ready && req_pair) || (req_block[0] != req_block[1]),
                ("%t: *** %s paired requests from one block %0d", $time, INSTANCE_ID, req_block[0]))
        end
        for (genvar k = 0; k < NUM_OWNERS; ++k) begin : g_writes
            wire       write_in;
            wire [1:0] write_out;
            if (MULTI) begin : g_pair
                // A context's write leaves with its own last lane: in a pair,
                // a block may finish before its partner, so not at the release.
                // A context without lanes leaves as it enters S1.
                wire [NUM_CTX-1:0] entering, finishing, empty_load;
                for (genvar c = 0; c < NUM_CTX; ++c) begin : g_ctx
                    wire [NUM_LANES-1:0] lanes = s1_pending[c * NUM_LANES +: NUM_LANES];
                    assign entering[c]   = (c == 0 || req_pair) && ~req_read[c] && req_block[c] == BLOCK_WIDTH'(k);
                    assign finishing[c]  = pass_fire && ~s1_read[c] && s1_block[c] == BLOCK_WIDTH'(k)
                                        && (| lanes) && ((lanes & ~served[c * NUM_LANES +: NUM_LANES]) == '0);
                    assign empty_load[c] = s1_load && (c == 0 || s0_pair) && ~s0_read[c] && s0_block[c] == BLOCK_WIDTH'(k)
                                        && (s0_mask[c * NUM_LANES +: NUM_LANES] == '0);
                end
                assign write_in  = req_valid && req_ready && (| entering);
                assign write_out = 2'(| finishing) + 2'(| empty_load);
            end else begin : g_single
                assign write_in  = req_valid && req_ready && ~req_read[0]
                                 && (NUM_OWNERS == 1 || req_block[0] == BLOCK_WIDTH'(k));
                assign write_out = 2'(s1_release && ~s1_read[0]
                                 && (NUM_OWNERS == 1 || s1_block[0] == BLOCK_WIDTH'(k)));
            end

            // The status leaves the engine from a register: the next count's
            // zero test, so it reads as the count would a cycle later.
            reg [1:0] num_writes;
            reg       holds_r;
            wire [1:0] num_writes_n = num_writes + 2'(write_in) - write_out;
            always @(posedge clk) begin
                if (reset) begin
                    num_writes <= '0;
                    holds_r    <= 1'b0;
                end else begin
                    num_writes <= num_writes_n;
                    holds_r    <= (num_writes_n != '0);
                end
            end
            `RUNTIME_ASSERT(~(write_in && (write_out == '0)) || (num_writes != 2'd3),
                ("%t: *** %s block %0d holds more than three writes", $time, INSTANCE_ID, k))
            `RUNTIME_ASSERT((2'(write_in) + num_writes) >= write_out,
                ("%t: *** %s block %0d releases a write it does not hold", $time, INSTANCE_ID, k))
            assign holds_write[k] = holds_r;
        end
    end else begin : g_no_track
        assign holds_write = '0;
    end

    assign busy = s0_valid || s1_valid;
    assign pass_amo = pass_fire && s1_amo;

    // bank registers: each bank takes its winner's row and payload, and with
    // two contexts its context's direction. Merging stores win a bank
    // together, on one row and with disjoint bytes; a bank ignores the
    // sideband of a store.

    localparam BANK_DATAW = BANK_ADDR_WIDTH + PAYLOAD_WIDTH + (MULTI ? 1 : 0);

    wire [NL-1:0][BANK_SEL_WIDTH-1:0] s1_bank;
    wire [NL-1:0][BANK_DATAW-1:0]     s1_bank_data;
    for (genvar i = 0; i < NL; ++i) begin : g_lane_addr
        if (BANK_SEL_BITS != 0) begin : g_banks
            assign s1_bank[i] = s1_addr[i][BANK_SEL_BITS-1:0];
        end else begin : g_one_bank
            assign s1_bank[i] = '0;
        end
        if (MULTI) begin : g_rw
            assign s1_bank_data[i] = {s1_rw[i / NUM_LANES], s1_addr[i][BANK_SEL_BITS +: BANK_ADDR_WIDTH], s1_payload[i]};
        end else begin : g_no_rw
            assign s1_bank_data[i] = {s1_addr[i][BANK_SEL_BITS +: BANK_ADDR_WIDTH], s1_payload[i]};
        end
    end

    reg [NUM_BANKS-1:0]                      bank_valid_r;
    reg                                      bank_amo_r;
    reg [ATTR_WIDTH-1:0]                     bank_attr_r;
    reg [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] bank_addr_r;
    reg [NUM_BANKS-1:0][PAYLOAD_WIDTH-1:0]   bank_payload_r;
    wire [NUM_BANKS-1:0]                     bank_sel_rw;

    for (genvar b = 0; b < NUM_BANKS; ++b) begin : g_banks
        wire [NL-1:0] sel;
        for (genvar i = 0; i < NL; ++i) begin : g_sel
            assign sel[i] = s1_winners[i] && (s1_bank[i] == BANK_SEL_WIDTH'(b));
        end

        assign want_banks[b] = pass_ready && (| sel);
        wire [BANK_ADDR_WIDTH-1:0] sel_addr;
        wire [PAYLOAD_WIDTH-1:0]   sel_payload;

        if (MULTI) begin : g_rw
            VX_onehot_mux #(
                .DATAW (BANK_DATAW),
                .N     (NL)
            ) bank_mux (
                .data_in  (s1_bank_data),
                .sel_in   (sel),
                .data_out ({bank_sel_rw[b], sel_addr, sel_payload})
            );
        end else begin : g_no_rw
            VX_onehot_mux #(
                .DATAW (BANK_DATAW),
                .N     (NL)
            ) bank_mux (
                .data_in  (s1_bank_data),
                .sel_in   (sel),
                .data_out ({sel_addr, sel_payload})
            );
            assign bank_sel_rw[b] = 1'b0;
        end

        always @(posedge clk) begin
            if (reset) begin
                bank_valid_r[b] <= 1'b0;
            end else begin
                bank_valid_r[b] <= pass_fire && (| sel);
            end
            bank_addr_r[b]    <= sel_addr;
            bank_payload_r[b] <= sel_payload;
        end
    end

    if (MERGE_ENABLE) begin : g_merge_check
        wire [NL-1:0] s1_lstore;
        for (genvar k = 0; k < NL; ++k) begin : g_lstore
            assign s1_lstore[k] = s1_rw[k / NUM_LANES] && ~s1_amo;
        end
        for (genvar i = 0; i < NL; ++i) begin : g_i
            for (genvar u = 0; u < NUM_UNITS; ++u) begin : g_unit
                wire written = (| s1_payload[i][WORD_WIDTH + u * MERGE_UNIT +: MERGE_UNIT]);
                wire cleared = (s1_payload[i][u * MERGE_UNIT * 8 +: MERGE_UNIT * 8] == '0);
                `RUNTIME_ASSERT(~(pass_fire && s1_rw[i / NUM_LANES] && s1_winners[i]) || written || cleared,
                    ("%t: *** %s lane %0d stores data in unit %0d, which it does not write", $time, INSTANCE_ID, i, u))
            end
            for (genvar j = 0; j < i; ++j) begin : g_j
                wire shared = s1_winners[i] && s1_winners[j] && (s1_bank[i] == s1_bank[j]);
                wire merged = s1_lstore[i] && s1_lstore[j] && (s1_addr[i] == s1_addr[j])
                           && ((s1_payload[i][WORD_WIDTH +: WORD_SIZE] & s1_payload[j][WORD_WIDTH +: WORD_SIZE]) == '0);
                `RUNTIME_ASSERT(~(pass_fire && shared) || merged,
                    ("%t: *** %s lanes %0d and %0d win one bank without merging", $time, INSTANCE_ID, i, j))
            end
        end
    end

    if (MULTI) begin : g_bank_rw
        reg [NUM_BANKS-1:0] bank_rw_r;
        always @(posedge clk) begin
            bank_rw_r <= bank_sel_rw;
        end
        assign bank_rw = bank_rw_r;
    end else begin : g_bank_rw_one
        // every bank of a pass goes one way
        reg bank_rw_r;
        always @(posedge clk) begin
            bank_rw_r <= s1_rw[0];
        end
        assign bank_rw = {NUM_BANKS{bank_rw_r}};
        `UNUSED_VAR (bank_sel_rw)
    end

    always @(posedge clk) begin
        bank_amo_r  <= s1_amo;
        bank_attr_r <= s1_attr;
    end

    assign bank_valid   = bank_valid_r;
    assign bank_amo     = bank_amo_r;
    assign bank_attr    = bank_attr_r;
    assign bank_addr    = bank_addr_r;
    assign bank_payload = bank_payload_r;

    // response: the pass's lanes and banks follow it to the SRAM output. Each
    // slot carries one context's response; with two, a lone response takes
    // slot 0 whichever context it answers.

    localparam META_WIDTH = BLOCK_WIDTH + NUM_LANES + NUM_LANES * BANK_SEL_WIDTH + TAG_WIDTH;

    wire [NUM_CTX-1:0][META_WIDTH-1:0] ctx_meta;
    for (genvar c = 0; c < NUM_CTX; ++c) begin : g_ctx_meta
        assign ctx_meta[c] = {s1_block[c], served[c * NUM_LANES +: NUM_LANES],
                              s1_bank[c * NUM_LANES +: NUM_LANES], s1_tag[c]};
    end

    wire [NUM_CTX-1:0]                                   m2_valid;
    wire [NUM_CTX-1:0][BLOCK_WIDTH-1:0]                  m2_block;
    wire [NUM_CTX-1:0][NUM_LANES-1:0]                    m2_mask;
    wire [NUM_CTX-1:0][NUM_LANES-1:0][BANK_SEL_WIDTH-1:0] m2_bank;
    wire [NUM_CTX-1:0][TAG_WIDTH-1:0]                    m2_tag;
    wire [NUM_CTX-1:0][META_WIDTH-1:0]                   m2_meta;
    // responses of a context the pass served no lane of, dropped
    wire [1:0]                                           rsp_drop;

    if (MULTI) begin : g_meta_pair
        // the pass's contexts that respond, then, a cycle later, those with
        // lanes; a lone response takes slot 0 whichever context it answers
        wire [1:0]                  m1_valid;
        wire [1:0][META_WIDTH-1:0]  m1_meta;

        VX_pipe_register #(
            .DATAW  (2 * (1 + META_WIDTH)),
            .RESETW (2)
        ) rsp_meta_reg1 (
            .clk      (clk),
            .reset    (reset),
            .enable   (1'b1),
            .data_in  ({{2{pass_fire}} & has_rsp, ctx_meta}),
            .data_out ({m1_valid, m1_meta})
        );

        wire [1:0] m1_any;
        for (genvar c = 0; c < 2; ++c) begin : g_any
            assign m1_any[c] = m1_valid[c] && (| m1_meta[c][BANK_SEL_WIDTH * NUM_LANES + TAG_WIDTH +: NUM_LANES]);
            assign rsp_drop[c] = m1_valid[c] && ~m1_any[c];
        end

        VX_pipe_register #(
            .DATAW  (2 * (1 + META_WIDTH)),
            .RESETW (2)
        ) rsp_meta_reg2 (
            .clk      (clk),
            .reset    (reset),
            .enable   (1'b1),
            .data_in  ({(& m1_any), (| m1_any), m1_meta[1], (m1_any[0] ? m1_meta[0] : m1_meta[1])}),
            .data_out ({m2_valid, m2_meta})
        );
    end else begin : g_meta_single
        VX_pipe_register #(
            .DATAW  (1 + META_WIDTH),
            .RESETW (1),
            .DEPTH  (2)
        ) rsp_meta_pipe (
            .clk      (clk),
            .reset    (reset),
            .enable   (1'b1),
            .data_in  ({pass_fire && has_rsp[0], ctx_meta}),
            .data_out ({m2_valid, m2_meta})
        );
        assign rsp_drop = '0;
        `UNUSED_VAR (rsp_drop)
    end

    wire [NUM_CTX-1:0][NUM_LANES-1:0][WORD_WIDTH-1:0] m2_data;
    wire [NUM_CTX-1:0][RSP_DATAW-1:0]                 m2_rsp;
    for (genvar s = 0; s < NUM_CTX; ++s) begin : g_rsp_slots
        assign {m2_block[s], m2_mask[s], m2_bank[s], m2_tag[s]} = m2_meta[s];
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rsp_data
            VX_mux #(
                .DATAW (WORD_WIDTH),
                .N     (NUM_BANKS)
            ) rsp_data_mux (
                .data_in  (bank_rdata),
                .sel_in   (m2_bank[s][i]),
                .data_out (m2_data[s][i])
            );
        end
        assign m2_rsp[s] = {m2_block[s], m2_mask[s], m2_data[s], m2_tag[s]};
    end

    // The lane mux reads the SRAM outputs; its result is registered before it
    // travels to the response queue.
    wire [NUM_CTX-1:0]                m3_valid;
    wire [NUM_CTX-1:0][RSP_DATAW-1:0] m3_rsp;

    VX_pipe_register #(
        .DATAW  (NUM_CTX * (RSP_DATAW + 1)),
        .RESETW (NUM_CTX)
    ) rsp_data_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({m2_valid, m2_rsp}),
        .data_out ({m3_valid, m3_rsp})
    );

    // The queue has a slot for every response in flight toward its block, so
    // it never fills. A response that finds the queue empty passes straight on
    // to its block's register.
    wire [NUM_CTX-1:0][RSP_DATAW-1:0] rsp_head;

    if (MULTI) begin : g_rsp_pair
        // One queue over two RAMs, its even and odd entries, so its first two
        // entries are read in one cycle. The arriving responses are always
        // written at the tail, the next one or two entries, and a response
        // taken on arrival is passed over by the head: only the pointers
        // depend on what the blocks take.
        localparam ROWS = RSP_QUEUE_SIZE / 2;
        localparam ROWW = `LOG2UP(ROWS);
        localparam PTRW = ROWW + 2;

        reg  [PTRW-1:0] rd_r;
        reg  [PTRW-1:0] wr_r;
        wire [PTRW-1:0] rd1 = rd_r + PTRW'(1);
        wire [PTRW-1:0] wr1 = wr_r + PTRW'(1);
        wire [PTRW-1:0] count = wr_r - rd_r;
        `UNUSED_VAR ({rd1[PTRW-1], wr1[PTRW-1], wr1[0]})

        wire [1:0][RSP_DATAW-1:0] q_rdata;
        for (genvar q = 0; q < 2; ++q) begin : g_rams
            // the tail's first entry if it is in this RAM, else its second
            wire first = (wr_r[0] == 1'(q));
            wire head  = (rd_r[0] == 1'(q));
            VX_dp_ram #(
                .DATAW    (RSP_DATAW),
                .SIZE     (ROWS),
                .LUTRAM   (1),
                .RDW_MODE ("W")
            ) rsp_ram (
                .clk   (clk),
                .reset (reset),
                .read  (1'b1),
                .write (first ? m3_valid[0] : m3_valid[1]),
                .wren  (1'b1),
                .raddr (head ? rd_r[1 +: ROWW] : rd1[1 +: ROWW]),
                .waddr (first ? wr_r[1 +: ROWW] : wr1[1 +: ROWW]),
                .wdata (first ? m3_rsp[0] : m3_rsp[1]),
                .rdata (q_rdata[q])
            );
        end

        // the queued responses: none, one, or two or more
        wire q_has1 = (count != '0);
        wire q_has2 = (count[PTRW-1:1] != '0);

        assign rsp_valid[0] = q_has1 || m3_valid[0];
        assign rsp_valid[1] = q_has2 || (q_has1 ? m3_valid[0] : m3_valid[1]);
        assign rsp_head[0]  = q_has1 ? q_rdata[rd_r[0]] : m3_rsp[0];
        assign rsp_head[1]  = q_has2 ? q_rdata[rd1[0]] : (q_has1 ? m3_rsp[0] : m3_rsp[1]);

        always @(posedge clk) begin
            if (reset) begin
                rd_r <= '0;
                wr_r <= '0;
            end else begin
                rd_r <= rd_r + PTRW'(rsp_take[0]) + PTRW'(rsp_take[1]);
                wr_r <= wr_r + PTRW'(m3_valid[0]) + PTRW'(m3_valid[1]);
            end
        end

        `RUNTIME_ASSERT(~rsp_take[1] || rsp_take[0], ("%t: *** %s second response taken alone", $time, INSTANCE_ID))
        `RUNTIME_ASSERT(~m3_valid[1] || m3_valid[0], ("%t: *** %s response in slot 1 alone", $time, INSTANCE_ID))
        `RUNTIME_ASSERT((count + PTRW'(m3_valid[0]) + PTRW'(m3_valid[1])) <= PTRW'(RSP_QUEUE_SIZE),
            ("%t: *** %s response queue overflow", $time, INSTANCE_ID))
    end else begin : g_rsp_single
        wire rsp_empty;
        wire [RSP_DATAW-1:0] q_head;
        wire rsp_push = m3_valid[0] && ~(rsp_empty && rsp_take[0]);
        wire rsp_pop  = ~rsp_empty && rsp_take[0];

        VX_fifo_queue #(
            .DATAW   (RSP_DATAW),
            .DEPTH   (RSP_QUEUE_SIZE),
            .OUT_REG (0),
            .LUTRAM  (1)
        ) rsp_queue (
            .clk      (clk),
            .reset    (reset),
            .push     (rsp_push),
            .pop      (rsp_pop),
            .data_in  (m3_rsp[0]),
            .data_out (q_head),
            .empty    (rsp_empty),
            `UNUSED_PIN (alm_empty),
            `UNUSED_PIN (full),
            `UNUSED_PIN (alm_full),
            `UNUSED_PIN (size)
        );
        assign rsp_valid[0] = ~rsp_empty || m3_valid[0];
        assign rsp_head[0]  = rsp_empty ? m3_rsp[0] : q_head;
    end

    for (genvar s = 0; s < NUM_CTX; ++s) begin : g_rsp_out
        assign {rsp_block[s], rsp_mask[s], rsp_data[s], rsp_tag[s]} = rsp_head[s];
    end

    // a response's slot is free again once its block has taken it on
    if (MULTI) begin : g_credits_pair
        wire [CREDIT_WIDTH-1:0] credit_take = pass_fire ? (CREDIT_WIDTH'(has_rsp[0]) + CREDIT_WIDTH'(has_rsp[1])) : '0;
        wire [CREDIT_WIDTH-1:0] credit_back = CREDIT_WIDTH'(rsp_done) + CREDIT_WIDTH'(rsp_drop[0]) + CREDIT_WIDTH'(rsp_drop[1]);
        assign credits_n = credits - credit_take + credit_back;
    end else begin : g_credits_single
        wire credit_take = pass_fire && has_rsp[0];
        assign credits_n = credits - CREDIT_WIDTH'(credit_take) + CREDIT_WIDTH'(rsp_done);
    end
    always @(posedge clk) begin
        if (reset) begin
            credits <= CREDIT_WIDTH'(RSP_QUEUE_SIZE);
        end else begin
            credits <= credits_n;
        end
    end

    assign perf_served = pass_fire ? served : '0;
    assign perf_store  = s1_rw;
    assign perf_replay = pass_fire && ~s1_last;
    assign perf_held   = s1_valid && s1_ready && ~pass_en && credit_ok;

`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (pass_fire) begin
            `TRACE(2, ("%t: %s pass: rw=%b, amo=%b, pending=%b, served=%b, tag=0x%0h\n",
                $time, INSTANCE_ID, s1_rw, s1_amo, s1_pending, served, s1_tag))
        end
    end
`endif

endmodule
