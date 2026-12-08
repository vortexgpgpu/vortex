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

// Flush sequencer. Flush tokens (requests with the flush attribute) at any
// input start one walk: every input is blocked, in-flight requests drain and
// every bank writes back and invalidates its lines. With FLUSH_FORWARD, the
// cache then sends one token down each memory port, behind that port's
// write-backs, and waits for every port to answer, so the next level has
// each port's data before it releases that port's token. Finally each token
// visible at the end of the walk is answered locally, one at a time through
// the cache's own response path, and the inputs reopen.
// A token that arrives during the walk is visible only after all of its
// input's earlier requests were accepted, so the walk covered them.
// Bank arbiters that can hold requests apart from their input order
// (XBAR_SIZE != 0: fan-in slices) drain into the banks first, while the
// inputs are held, so no earlier request of a token's input is passed by a
// later one. A request held in a bank's skid register has left its input but
// not reached the bank, so the walk also waits for every skid to empty.
// Each token carries a fence operation (fence_op_t). A last-level cache that
// alone serves every memory client (SHARED_LLC) is the device's point of
// coherence: once a device-scope token is visible, its input's earlier
// requests are inside the cache, ahead of anything later, so it answers the
// token without a walk. Every other level, and every level for a system-scope
// token, is above the point of coherence: an acquire walks (writes back and
// invalidates); a release alone walks a write-back level, whose dirty lines
// must reach the next level, and only quiesces a write-through one; the round
// then forwards its operation down behind the write-backs. An acquire alone owes a
// next level that is the point of coherence nothing (NEXT_IS_POC). An IO token
// also waits until the non-cacheable path is empty and goes down every memory
// port, so its answer proves the earlier IO writes reached memory. The
// operations of the tokens one round serves combine by OR.
module VX_cache_init import VX_gpu_pkg::*; #(
    parameter NUM_REQS         = 4,              // Number of Word requests per cycle
    parameter NUM_BANKS        = 1,              // Number of banks
    parameter MEM_PORTS        = 1,              // Number of memory ports
    parameter FLUSH_FORWARD    = 1,              // Forward the flush to the next level
    parameter NEXT_IS_POC      = 1,              // The next level is the point of coherence: an acquire alone stops here
    parameter TAG_WIDTH        = UUID_WIDTH + 1, // core request tag size
    parameter REQ_STAGE        = 0,              // A request stage between the inputs and the banks
    parameter XBAR_SIZE        = 0,              // Requests the bank arbiters can hold apart from input order
    parameter REQ_SEL_WIDTH    = `UP(`CLOG2(NUM_REQS))
) (
    input wire                        clk,
    input wire                        reset,
    // the inputs (VX_cache_req_port): their tokens, and the inputs' gating
    input wire [NUM_REQS-1:0]         flush_req_mask,  // a token is visible at the input
    input wire [NUM_REQS-1:0]         flush_walk_mask, // the token owes this level a walk
    input wire [NUM_REQS-1:0]         flush_work_mask, // the token owes this level a walk or a drain
    input fence_op_t [NUM_REQS-1:0]   flush_req_op,    // the token's fence operation
    input wire [NUM_REQS-1:0][TAG_WIDTH-1:0] req_tag,
    input wire [NUM_REQS-1:0]         rsp_pending,     // the input's token is still to be answered
    output wire                       flush_hold,      // every input closed for a token
    output wire [NUM_REQS-1:0]        dbg_stall,
    output wire                       pending_load,    // the visible tokens become pending
    output wire                       pending_owed,    // only those a quiesce without a walk serves
    output wire [NUM_REQS-1:0]        rsp_take,        // the input's token is answered now
    input wire                        req_stage_empty, // nothing accepted at the outputs short of the banks
    input wire [NUM_REQS-1:0]         xbar_req_fire,   // a request enters the bank arbiters
    input wire [NUM_BANKS-1:0]        bank_req_fire,   // a request enters a bank
    input wire [NUM_BANKS-1:0]        bank_req_held,   // a request sits in a bank's skid register
    output wire [NUM_BANKS-1:0]       flush_begin,
    output wire                       flush_skip,    // the banks only quiesce: no walk is owed
    output wire [`UP(UUID_WIDTH)-1:0] flush_uuid,
    input wire [NUM_BANKS-1:0]        flush_end,
    // flush tokens to the next level
    input wire                        mem_req_empty, // no write-back left between the banks and the ports
    input wire                        nc_req_empty,  // no request held between the inputs and the memory side
    output wire [MEM_PORTS-1:0]       mem_flush_valid,
    output fence_op_t                 mem_flush_op,
    input wire [MEM_PORTS-1:0]        mem_flush_ready,
    output wire                       mem_flush_rsp_phase,
    input wire [MEM_PORTS-1:0]        mem_flush_rsp_valid,
    // answers to the requesters' tokens
    output wire                       flush_rsp_valid,
    output wire [REQ_SEL_WIDTH-1:0]   flush_rsp_idx,
    output wire [NUM_REQS-1:0]        flush_rsp_onehot,
    output wire [TAG_WIDTH-1:0]       flush_rsp_tag,
`ifdef VX_CFG_CLOCK_GATING_ENABLE
    output wire                       busy,          // a flush or fence is in progress
`endif
    input wire                        flush_rsp_ready
);
    localparam STATE_IDLE    = 0;
    localparam STATE_WAIT1   = 1;
    localparam STATE_FLUSH   = 2;
    localparam STATE_WAIT2   = 3;
    localparam STATE_FORWARD = 4;
    localparam STATE_RESPOND = 5;

    reg [2:0] state, state_n;

`ifdef VX_CFG_CLOCK_GATING_ENABLE
    assign busy = (state != STATE_IDLE);
`endif

    // track requests accepted at the inputs that have not reached a bank: the
    // request stages, the bank arbiters' slices and the banks' skid registers

    wire stage_empty;
    if (REQ_STAGE != 0) begin : g_req_stage
        assign stage_empty = req_stage_empty;
    end else begin : g_no_req_stage
        assign stage_empty = 1'b1;
        `UNUSED_VAR (req_stage_empty)
    end

    wire xbar_drained;
    if (XBAR_SIZE != 0) begin : g_xbar_inflight

        localparam REQS_W  = `CLOG2(NUM_REQS+1);
        localparam INCRW   = `CLOG2(`MIN(NUM_REQS, XBAR_SIZE)+1);
        localparam BANKS_W = `CLOG2(NUM_BANKS+1);

        // The fires and their counts are registered ahead of the counter, so
        // the arbitration, the popcounts and the counter's add are three
        // cycles apart. A request is in flight from the cycle after it fires:
        // until the counter holds it, the registered fire or count does.
        // Decrements arrive as late, so the counter only overstates.
        reg [NUM_REQS-1:0]  xbar_req_fire_r;
        reg [NUM_BANKS-1:0] bank_req_fire_r;
        reg [REQS_W-1:0]    xbar_req_cnt_r;
        reg [BANKS_W-1:0]   bank_req_cnt_r;
        wire [REQS_W-1:0]   xbar_req_cnt;
        wire [BANKS_W-1:0]  bank_req_cnt;

        `POP_COUNT(xbar_req_cnt, xbar_req_fire_r);
        `POP_COUNT(bank_req_cnt, bank_req_fire_r);

        always @(posedge clk) begin
            if (reset) begin
                xbar_req_fire_r <= '0;
                bank_req_fire_r <= '0;
                xbar_req_cnt_r  <= '0;
                bank_req_cnt_r  <= '0;
            end else begin
                xbar_req_fire_r <= xbar_req_fire;
                bank_req_fire_r <= bank_req_fire;
                xbar_req_cnt_r  <= xbar_req_cnt;
                bank_req_cnt_r  <= bank_req_cnt;
            end
        end

        wire xbar_empty;

        VX_pending_size #(
            .SIZE  (XBAR_SIZE),
            .INCRW (INCRW),
            .DECRW (BANKS_W)
        ) pending_size (
            .clk   (clk),
            .reset (reset),
            .incr  (INCRW'(xbar_req_cnt_r)),
            .decr  (bank_req_cnt_r),
            .empty (xbar_empty),
            `UNUSED_PIN (alm_empty),
            `UNUSED_PIN (full),
            `UNUSED_PIN (alm_full),
            `UNUSED_PIN (size)
        );

        assign xbar_drained = xbar_empty && ~(| xbar_req_fire_r) && (xbar_req_cnt_r == '0);

    end else begin : g_no_xbar_inflight
        assign xbar_drained = 1'b1;
        `UNUSED_VAR ({xbar_req_fire, bank_req_fire})
    end

    // a token waits for that drain where any of it exists
    wire drain_wait = (REQ_STAGE != 0) || (XBAR_SIZE != 0) || (| bank_req_held);
    wire no_inflight_reqs = stage_empty && xbar_drained && ~(| bank_req_held);

    wire flush_req_enable = (| flush_req_mask);
    // Over many inputs with a request stage the hold of every input on any
    // input's token is registered: the other inputs close a cycle after a
    // token shows (they are not ordered against it, and the walk waits for
    // the stage that holds what they sent), while a token's own input never
    // passes it. Without the stage nothing would wait for them.
    localparam HOLD_REG = (REQ_STAGE != 0) && (NUM_REQS > 4);
    if (HOLD_REG) begin : g_hold_reg
        reg flush_hold_r;
        always @(posedge clk) begin
            if (reset) begin
                flush_hold_r <= 1'b0;
            end else begin
                flush_hold_r <= flush_req_enable;
            end
        end
        assign flush_hold = flush_hold_r;
    end else begin : g_hold_now
        assign flush_hold = flush_req_enable;
    end

    wire flush_walk = (| flush_walk_mask);
    wire flush_work = (| flush_work_mask);

    reg [NUM_BANKS-1:0] flush_done, flush_done_n;
    reg                 fwd_go, fwd_go_n;   // the crossbar drained; only tokens enter it now
    reg [MEM_PORTS-1:0] fwd_sent, fwd_sent_n;
    reg [MEM_PORTS-1:0] fwd_done, fwd_done_n;
    reg                 pending_load_n, pending_owed_n;
    reg [`UP(UUID_WIDTH)-1:0] flush_uuid_r, flush_uuid_n;
    reg                 skip_r, skip_n;

    // answer the lowest pending input; its token stays at the input until then
    wire [NUM_REQS-1:0]      rsp_sel_onehot;
    wire [REQ_SEL_WIDTH-1:0] rsp_sel_idx;
    wire                     rsp_sel_valid;
    VX_priority_encoder #(
        .N (NUM_REQS)
    ) rsp_sel (
        .data_in    (rsp_pending),
        .onehot_out (rsp_sel_onehot),
        .index_out  (rsp_sel_idx),
        .valid_out  (rsp_sel_valid)
    );
    assign flush_rsp_valid = (state == STATE_RESPOND) && rsp_sel_valid;
    assign flush_rsp_idx   = rsp_sel_idx;
    assign flush_rsp_onehot = rsp_sel_onehot;
    wire flush_rsp_fire = flush_rsp_valid && flush_rsp_ready;

    // The answers end when no token is left after this cycle's: none is
    // pending, or the one pending is answered now (only the lowest is). At
    // most one pending comes from a tree of (any, several) over the inputs,
    // off the priority encoder's carry chain. Node k reduces children 2k+1
    // and 2k+2; the tree is local to one block so no node feeds itself, which
    // the -O0 builds, splitting no vector, would otherwise read as a loop.
    localparam RSP_TREE = 1 << `CLOG2(NUM_REQS);
    reg rsp_any, rsp_many;
    always @(*) begin : g_rsp_tree
        reg [2*RSP_TREE-2:0] any_n, many_n;
        any_n  = '0;
        many_n = '0;
        for (integer i = 0; i < NUM_REQS; ++i) begin
            any_n[RSP_TREE-1+i] = rsp_pending[i];
        end
        for (integer k = RSP_TREE-2; k >= 0; --k) begin
            any_n[k]  = any_n[2*k+1] | any_n[2*k+2];
            many_n[k] = many_n[2*k+1] | many_n[2*k+2] | (any_n[2*k+1] & any_n[2*k+2]);
        end
        rsp_any  = any_n[0];
        rsp_many = many_n[0];
    end
    wire rsp_last = ~rsp_any || (flush_rsp_fire && ~rsp_many);

    // The lowest pending input's tag by a tree of selects over the pending
    // bits rather than a one-hot mux behind the encoder's carry chain; zero
    // when none is pending, as the one-hot mux gives (one input: its tag, as
    // it passes it).
    if (NUM_REQS > 1) begin : g_rsp_tag_sel
        wire [TAG_WIDTH-1:0] rsp_tag_first;
        wire                 rsp_tag_valid;
        VX_find_first #(
            .N     (NUM_REQS),
            .DATAW (TAG_WIDTH)
        ) rsp_tag_sel (
            .data_in   (req_tag),
            .valid_in  (rsp_pending),
            .data_out  (rsp_tag_first),
            .valid_out (rsp_tag_valid)
        );
        assign flush_rsp_tag = rsp_tag_valid ? rsp_tag_first : '0;
    end else begin : g_rsp_tag_one
        assign flush_rsp_tag = req_tag[0];
    end

`ifdef DBG_FLUSH_STALL
    // Random input backpressure, a new mask every 128 cycles (each input
    // stalled half the time), to widen ordering windows under test.
    reg [31:0] dbg_lfsr_r;
    reg [6:0]  dbg_cnt_r;
    reg [NUM_REQS-1:0] dbg_stall_r;
    always @(posedge clk) begin
        if (reset) begin
            dbg_lfsr_r  <= 32'hACE1_2468;
            dbg_cnt_r   <= '0;
            dbg_stall_r <= '0;
        end else begin
            dbg_lfsr_r <= {dbg_lfsr_r[30:0], dbg_lfsr_r[31] ^ dbg_lfsr_r[21] ^ dbg_lfsr_r[1] ^ dbg_lfsr_r[0]};
            dbg_cnt_r  <= dbg_cnt_r + 7'd1;
            if (dbg_cnt_r == '0) begin
                dbg_stall_r <= (NUM_REQS > 1) ? NUM_REQS'(dbg_lfsr_r) : '0;
            end
        end
    end
    assign dbg_stall = dbg_stall_r;
`else
    assign dbg_stall = '0;
`endif

    // the token answered now: its input consumes it (VX_cache_req_port)
    assign rsp_take = rsp_sel_onehot & {NUM_REQS{flush_rsp_fire}};

    wire [NUM_REQS-1:0][`UP(UUID_WIDTH)-1:0] core_bus_in_uuid;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_bus_in_uuid
        if (UUID_WIDTH != 0) begin : g_uuid
            assign core_bus_in_uuid[i] = req_tag[i][TAG_WIDTH-1 -: UUID_WIDTH];
        end else begin : g_no_uuid
            assign core_bus_in_uuid[i] = 0;
        end
    end

    // A round serves every visible token after a walk, and after a quiesce
    // only those owing no walk (VX_cache_req_port loads its pending bit the
    // same way).
    wire [NUM_REQS-1:0] flush_rsp_mask = skip_r ? (flush_req_mask & ~flush_walk_mask) : flush_req_mask;
    fence_op_t rsp_op;
    always @(*) begin
        rsp_op = '0;
        for (integer i = 0; i < NUM_REQS; ++i) begin
            rsp_op = rsp_op | (flush_req_op[i] & {`VX_FENCE_OP_BITS{flush_rsp_mask[i]}});
        end
    end

    // The forwarded operation: a walk forwards an acquire, a quiesce none. A
    // release alone also walks a write-back level, whose next level is memory
    // or the point of coherence, so the acquire it forwards there costs
    // nothing. At the point of coherence the tokens go on to memory, which
    // reads no operation.
    fence_op_t fwd_op;
    if (FLUSH_FORWARD != 0) begin : g_fwd_op
        reg fwd_rel_r, fwd_sys_r, fwd_io_r;
        always @(posedge clk) begin
            if (state == STATE_WAIT2) begin
                fwd_rel_r <= rsp_op.rel;
                fwd_sys_r <= rsp_op.sys;
                fwd_io_r  <= rsp_op.io;
            end
        end
        assign fwd_op = '{io: fwd_io_r, sys: fwd_sys_r, rel: fwd_rel_r, acq: ~skip_r};
    end else begin : g_no_fwd_op
        assign fwd_op = '0;
    end
    `UNUSED_VAR (rsp_op.acq)

    // an IO token also waits for the non-cacheable path, which carries the IO
    // writes it orders
    wire fwd_ready = mem_req_empty && (~fwd_op.io || nc_req_empty);

    // an acquire alone owes the next level nothing unless it is above the
    // point of coherence
    wire rsp_fwd = (FLUSH_FORWARD != 0) && (rsp_op.rel || rsp_op.sys || rsp_op.io || (NEXT_IS_POC == 0));

    always @(*) begin
        state_n       = state;
        flush_done_n  = flush_done;
        fwd_go_n      = fwd_go;
        fwd_sent_n    = fwd_sent;
        fwd_done_n    = fwd_done;
        pending_load_n = 1'b0;
        pending_owed_n = 1'b0;
        flush_uuid_n  = flush_uuid_r;
        skip_n        = skip_r;
        case (state)
            // STATE_IDLE:
            default: begin
                if (flush_hold && flush_req_enable) begin
                    if (drain_wait) begin
                        state_n = STATE_WAIT1;
                    end else if (~flush_work) begin
                        pending_load_n = 1'b1;
                        state_n = STATE_RESPOND;
                    end else begin
                        skip_n = ~flush_walk;
                        state_n = STATE_FLUSH;
                    end
                    for (integer i = NUM_REQS-1; i >= 0; --i) begin
                        if (flush_req_mask[i]) begin
                            flush_uuid_n = core_bus_in_uuid[i];
                        end
                    end
                end
            end
            STATE_WAIT1: begin
                if (no_inflight_reqs) begin
                    if (~flush_work) begin
                        pending_load_n = 1'b1;
                        state_n = STATE_RESPOND;
                    end else begin
                        skip_n = ~flush_walk;
                        state_n = STATE_FLUSH;
                    end
                end
            end
            STATE_FLUSH: begin
                // generate a flush request pulse
                state_n = STATE_WAIT2;
            end
            STATE_WAIT2: begin
                // wait for all banks to finish flushing
                flush_done_n = flush_done | flush_end;
                if (flush_done_n == {NUM_BANKS{1'b1}}) begin
                    flush_done_n = '0;
                    // answer the tokens visible now; later ones start a new round
                    pending_load_n = 1'b1;
                    pending_owed_n = skip_r;
                    state_n = rsp_fwd ? STATE_FORWARD : STATE_RESPOND;
                end
            end
            STATE_FORWARD: begin
                fwd_go_n   = fwd_go | fwd_ready;
                fwd_sent_n = fwd_sent | (mem_flush_valid & mem_flush_ready);
                fwd_done_n = fwd_done | mem_flush_rsp_valid;
                if (fwd_done_n == {MEM_PORTS{1'b1}}) begin
                    fwd_go_n   = 1'b0;
                    fwd_sent_n = '0;
                    fwd_done_n = '0;
                    state_n = STATE_RESPOND;
                end
            end
            STATE_RESPOND: begin
                if (rsp_last) begin
                    state_n = STATE_IDLE;
                end
            end
        endcase
    end

    always @(posedge clk) begin
        if (reset) begin
            state       <= STATE_IDLE;
            flush_done  <= '0;
            fwd_go      <= 1'b0;
            fwd_sent    <= '0;
            fwd_done    <= '0;
        end else begin
            state       <= state_n;
            flush_done  <= flush_done_n;
            fwd_go      <= fwd_go_n;
            fwd_sent    <= fwd_sent_n;
            fwd_done    <= fwd_done_n;
        end
        flush_uuid_r <= flush_uuid_n;
        skip_r       <= skip_n;
    end

    assign pending_load = pending_load_n;
    assign pending_owed = pending_owed_n;

    assign flush_begin = {NUM_BANKS{state == STATE_FLUSH}};
    assign flush_skip  = skip_r;
    assign flush_uuid = flush_uuid_r;

    // The drain counter counts the tokens too, so the first one sent must not
    // take the others' valid away.
    assign mem_flush_valid     = {MEM_PORTS{(state == STATE_FORWARD) && (fwd_go || fwd_ready)}} & ~fwd_sent;
    assign mem_flush_rsp_phase = (state == STATE_FORWARD);
    assign mem_flush_op        = fwd_op;

endmodule
