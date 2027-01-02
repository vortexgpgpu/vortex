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

`include "VX_cache_define.vh"

// One input of the cache, up to the bank arbiters: the flush token it shows,
// what that token owes this level, and whether that token is still to be answered (the flush sequencer,
// VX_cache_init, holds what all inputs share), the input's admission, its bank
// select (hashed with BANK_HASH), the request packed for the banks, the
// request stage, and the one-hot request to the banks with its ready.
// Every input of a cache is the same module with the same parameters; the
// logic that combines inputs (the sequencer's reductions, read merging, the
// bank arbiters) stays in VX_cache.
module VX_cache_req_port import VX_gpu_pkg::*; #(
    parameter NUM_BANKS       = 1,  // Number of banks
    parameter WORD_SIZE       = 4,  // Word size in bytes
    parameter WORD_SEL_BITS   = 0,  // Word select bits of the word address
    parameter ADDR_WIDTH      = 30, // Word address width
    parameter TAG_WIDTH       = 1,  // Request tag width
    parameter MERGE_GROUP     = 1,  // Read-merge group size (1: no read merging)
    parameter bit SLICE_BIND  = 0,
    parameter SLICE_GRANULE   = 1,
    parameter BANK_HASH       = 0,  // Hashed bank select (cache_bank_hash)
    parameter SET_HASH        = 0,  // Hashed set index (cache_set_hash)
    parameter LINE_SEL_BITS   = 0,  // Set select bits of the bank's line address
    parameter SHARED_LLC      = 0,  // The LLC serving every memory client alone (VX_cache_init)
    parameter WRITEBACK       = 0,  // Write-back cache: a release walks to write its dirty lines back
    parameter SLOTS_WIDTH     = 0,  // Line merging: every group input's {tag, word select} rides the request
    parameter REQ_STAGE       = 0,  // A request stage before the bank arbiters

    parameter BANK_SEL_BITS   = `CLOG2(NUM_BANKS),
    parameter BANK_SEL_WIDTH  = `UP(BANK_SEL_BITS),
    parameter WORD_SEL_WIDTH  = `UP(WORD_SEL_BITS),
    parameter LINE_ADDR_WIDTH = ADDR_WIDTH - BANK_SEL_BITS - WORD_SEL_BITS,
    parameter MERGE_WIDTH     = (MERGE_GROUP > 1) ? MERGE_GROUP : 0,
    parameter BANK_TAG_WIDTH  = TAG_WIDTH + SLOTS_WIDTH + MERGE_WIDTH,
    parameter ATTR_WIDTH      = `UP(MEM_ATTR_WIDTH),
    parameter DATAW           = LINE_ADDR_WIDTH + 1 + WORD_SEL_WIDTH + WORD_SIZE + 8 * WORD_SIZE + BANK_TAG_WIDTH + ATTR_WIDTH
) (
    input wire                      clk,
    input wire                      reset,

    // the requester
    input wire                      in_valid,
    input wire                      in_rw,
    input wire [ADDR_WIDTH-1:0]     in_addr,
    input wire [8*WORD_SIZE-1:0]    in_data,
    input wire [WORD_SIZE-1:0]      in_byteen,
    input wire [ATTR_WIDTH-1:0]     in_attr,
    input wire [TAG_WIDTH-1:0]      in_tag,
    output wire                     in_ready,

    // the flush sequencer
    output wire                     flush,        // a token is visible here
    output wire                     flush_walk,   // the token owes this level a walk
    output wire                     flush_work,   // the token owes this level a walk or a drain
    output fence_op_t               flush_op,     // the token's fence operation
    input wire                      flush_hold,   // every input closed for a token
    input wire                      dbg_stall,
    input wire                      pending_load, // the visible tokens become pending
    input wire                      pending_owed, // only those a quiesce without a walk serves
    input wire                      rsp_take,     // this input's token is answered now
    output wire                     pending,      // this input's token is still to be answered

    // the admitted request and its stage's ready, for read merging and the counters
    output wire                     req_valid,
    output wire                     req_ready,    // the request stage takes a request now
    input wire                      merge_follower, // held out of the bank arbiters: served by a lower input's access, or waiting for it
    input wire                      merge_ready,    // that access is accepted now
    input wire [`UP(MERGE_WIDTH)-1:0] merge_mask,   // the inputs this one's access serves
    input wire [`UP(SLOTS_WIDTH)-1:0] merge_slots,  // line merging: the group inputs' {tag, word select}

    // the banks
    output wire                     stage_valid,  // a request is held for the banks
    output wire [NUM_BANKS-1:0]     bank_valid,
    output wire [DATAW-1:0]         bank_data,
    input wire [NUM_BANKS-1:0]      bank_ready
);
    // What the flush token owes this level (VX_cache_init): above the point
    // of coherence (every level but a shared LLC, and every level for a
    // system-scope token) an acquire walks, and a release walks a write-back
    // level and only quiesces a write-through one; an IO token drains.
    mem_bus_attr_t req_attr;
    assign req_attr = mem_bus_attr_t'(in_attr);
    assign flush    = in_valid && req_attr.is_flush;
    assign flush_op = mem_attr_fence_op(req_attr);
    wire above_poc  = (SHARED_LLC == 0) || flush_op.sys;
    assign flush_walk = flush && above_poc && (flush_op.acq || ((WRITEBACK != 0) && flush_op.rel));
    assign flush_work = flush && ((above_poc && (flush_op.acq || flush_op.rel)) || flush_op.io);
    `RUNTIME_ASSERT (~flush || ~req_attr.amo.amo_valid, ("%t: flush token with an atomic", $time))

    // whether the token is still to be answered: a quiesce without a walk
    // serves only the tokens owing none
    reg pending_r;
    always @(posedge clk) begin
        if (reset) begin
            pending_r <= 1'b0;
        end else begin
            pending_r <= pending_load ? (flush && ~(pending_owed && flush_walk)) : (pending_r && ~rsp_take);
        end
    end
    assign pending = pending_r;

    // the debug backpressure (VX_cache_init) and read merging exist only
    // where they are configured
`ifdef DBG_FLUSH_STALL
    wire stall = dbg_stall;
`else
    wire stall = 1'b0;
    `UNUSED_VAR (dbg_stall)
`endif
    wire follower, follower_ready;
    if (MERGE_WIDTH != 0) begin : g_merge
        assign follower       = merge_follower;
        assign follower_ready = merge_ready;
    end else begin : g_no_merge
        assign follower       = 1'b0;
        assign follower_ready = 1'b0;
        `UNUSED_VAR (merge_follower)
        `UNUSED_VAR (merge_ready)
    end

    // Normal requests stay blocked while any token is visible. A token is
    // consumed when its answer is sent and never reaches the banks.
    wire input_enable = ~flush_hold && ~flush && ~stall;
    wire stage_in_ready;
    assign req_valid = in_valid && input_enable;
    assign req_ready = stage_in_ready;
    assign in_ready  = rsp_take || ((follower ? follower_ready : stage_in_ready) && input_enable);

    // the bank select and the request for the banks
    wire [LINE_ADDR_WIDTH-1:0] line_addr;
    wire [BANK_SEL_WIDTH-1:0] bank_id;
    if (SLICE_BIND) begin : g_bound
        wire [63:0] byte_addr = 64'(in_addr) << `CLOG2(WORD_SIZE);
        wire [63:0] local_addr = l2_slice_local_addr(byte_addr, `CLOG2(SLICE_GRANULE), BANK_SEL_BITS);
        assign line_addr = LINE_ADDR_WIDTH'(local_addr >> (`CLOG2(WORD_SIZE) + WORD_SEL_BITS));
        assign bank_id = BANK_SEL_WIDTH'(l2_slice_channel(byte_addr, `CLOG2(SLICE_GRANULE), BANK_SEL_BITS));
    end else begin : g_interleaved
        assign line_addr = in_addr[(BANK_SEL_BITS + WORD_SEL_BITS) +: LINE_ADDR_WIDTH];
        if (NUM_BANKS > 1) begin : g_multibanks
            wire [BANK_SEL_BITS-1:0] raw_bid = in_addr[WORD_SEL_BITS +: BANK_SEL_BITS];
            if (BANK_HASH != 0) begin : g_hash
                assign bank_id = raw_bid ^ BANK_SEL_BITS'(cache_bank_hash(32'(line_addr), BANK_SEL_BITS));
            end else begin : g_raw
                assign bank_id = raw_bid;
            end
        end else begin : g_singlebank
            assign bank_id = '0;
        end
    end

    wire [WORD_SEL_WIDTH-1:0] wsel;
    if (WORD_SEL_BITS != 0) begin : g_wsel
        assign wsel = in_addr[0 +: WORD_SEL_BITS];
    end else begin : g_no_wsel
        assign wsel = '0;
    end

    wire [BANK_TAG_WIDTH-1:0] bank_tag;
    if (SLOTS_WIDTH != 0) begin : g_slots_tag
        assign bank_tag = {in_tag, merge_slots, merge_mask};
    end else if (MERGE_WIDTH != 0) begin : g_merge_tag
        assign bank_tag = {in_tag, merge_mask};
        `UNUSED_VAR (merge_slots)
    end else begin : g_no_merge_tag
        assign bank_tag = in_tag;
        `UNUSED_VAR (merge_mask)
        `UNUSED_VAR (merge_slots)
    end

    // With SET_HASH the bank sees the set bits XOR the fold of the tag bits
    // above them (`CS_LINE_SET_HASH); the bank select stays on the raw line,
    // as the memory side recovers it.
    wire [LINE_ADDR_WIDTH-1:0] bank_line;
    if (SET_HASH != 0 && LINE_SEL_BITS != 0) begin : g_set_hash
        assign bank_line = line_addr ^ LINE_ADDR_WIDTH'(cache_set_hash(32'(line_addr >> LINE_SEL_BITS), LINE_SEL_BITS));
    end else begin : g_no_set_hash
        assign bank_line = line_addr;
    end

    wire [DATAW-1:0] req_data = {bank_line, in_rw, wsel, in_byteen, in_data, bank_tag, in_attr};

    // the request stage
    wire                      sel_valid;
    wire [BANK_SEL_WIDTH-1:0] sel_bid;
    wire                      sel_ready;
    if (REQ_STAGE != 0) begin : g_req_stage
        VX_elastic_buffer #(
            .DATAW   (BANK_SEL_WIDTH + DATAW),
            .SIZE    (2),
            .OUT_REG (0)
        ) req_stage (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (req_valid && ~follower),
            .data_in   ({bank_id, req_data}),
            .ready_in  (stage_in_ready),
            .valid_out (sel_valid),
            .data_out  ({sel_bid, bank_data}),
            .ready_out (sel_ready)
        );
    end else begin : g_no_req_stage
        assign sel_valid      = req_valid && ~follower;
        assign sel_bid        = bank_id;
        assign bank_data      = req_data;
        assign stage_in_ready = sel_ready;
    end
    assign stage_valid = sel_valid;

    // the request to its bank
    VX_demux #(
        .DATAW (1),
        .N     (NUM_BANKS)
    ) sel_demux (
        .sel_in   (sel_bid),
        .data_in  (sel_valid),
        .data_out (bank_valid)
    );
    // A bank arbiter may be ready to an input that does not request it (a
    // single-input fan-in slice passes its buffer's ready through), so the
    // selected bank's ready answers. The readies arrive late and the select
    // early, so each ready meets its decoded select alone; an indexed mux
    // would put the select and the readies in one LUT tree.
    if (NUM_BANKS > 1) begin : g_sel_ready
        wire [NUM_BANKS-1:0] sel_onehot = NUM_BANKS'(1) << sel_bid;
        assign sel_ready = (| (bank_ready & sel_onehot));
    end else begin : g_one_bank
        assign sel_ready = bank_ready;
    end

endmodule
