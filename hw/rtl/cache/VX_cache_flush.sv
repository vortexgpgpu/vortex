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

module VX_cache_flush import VX_gpu_pkg::*; #(
    parameter CACHE_SIZE = 1024,              // Size of cache in bytes
    parameter LINE_SIZE  = 64,                // Size of line inside a bank in bytes
    parameter NUM_BANKS  = 1,                 // Number of banks
    parameter NUM_WAYS   = 1,                 // Number of associative ways
    parameter WRITEBACK  = 0                  // Enable cache writeback
) (
    input  wire clk,
    input  wire reset,
    input  wire flush_begin,
    input  wire flush_skip,  // the flush only quiesces the bank: an IO token
    output wire flush_end,
    output wire flush_init,
    output wire flush_valid,
    output wire [`CS_LINE_SEL_BITS-1:0] flush_line,
    output wire [`CS_WAY_SEL_WIDTH-1:0] flush_way,
    input  wire flush_ready,
    input  wire mshr_empty,
`ifdef VX_CFG_CLOCK_GATING_ENABLE
    output wire busy,        // the walk or its wait states are in progress
`endif
    input  wire bank_empty
);
    // way iteration is only needed when eviction is enabled; the way sits
    // above the line, so the walk ends at the last way's last line
    localparam CTR_WIDTH = `CS_LINE_SEL_BITS + (WRITEBACK ? `CS_WAY_SEL_BITS : 0);
    localparam CTR_LAST  = (WRITEBACK ? NUM_WAYS : 1) * (2 ** `CS_LINE_SEL_BITS) - 1;

    localparam STATE_IDLE  = 0;
    localparam STATE_INIT  = 1;
    localparam STATE_WAIT1 = 2;
    localparam STATE_FLUSH = 3;
    localparam STATE_WAIT2 = 4;
    localparam STATE_DONE  = 5;

    reg [2:0] state, state_n;

    reg [CTR_WIDTH-1:0] counter;

    // latch flush_begin that arrives while init is in progress
    reg flush_pending_r, flush_pending_n;
    reg skip_r;

    always @(*) begin
        state_n = state;
        flush_pending_n = flush_pending_r;
        case (state)
            // STATE_IDLE:
            default : begin
                if (flush_begin) begin
                    state_n = STATE_WAIT1;
                end
            end
            STATE_INIT: begin
                if (flush_begin) begin
                    flush_pending_n = 1'b1;
                end
                if (counter == ((2 ** `CS_LINE_SEL_BITS)-1)) begin
                    // STATE_INIT already invalidated all lines, so if a flush
                    // was requested during init, generate flush_end now.
                    state_n = flush_pending_n ? STATE_DONE : STATE_IDLE;
                    flush_pending_n = 1'b0;
                end
            end
            STATE_WAIT1: begin
                // Wait for the bank to fully quiesce before evicting:
                // both MSHR must drain, and the bank pipeline as well to ensure no inflight misses.
                if (mshr_empty && bank_empty) begin
                    state_n = skip_r ? STATE_WAIT2 : STATE_FLUSH;
                end
            end
            STATE_FLUSH: begin
                if (counter == CTR_WIDTH'(CTR_LAST) && flush_ready) begin
                    state_n = STATE_WAIT2;
                end
            end
            STATE_WAIT2: begin
                // the write-backs must leave the bank before the cache sends
                // its flush tokens behind them
                if (bank_empty) begin
                    state_n = STATE_DONE;
                end
            end
            STATE_DONE: begin
                // generate a completion pulse
                state_n = STATE_IDLE;
            end
        endcase
    end

    always @(posedge clk) begin
        if (reset) begin
            state          <= STATE_INIT;
            counter        <= '0;
            flush_pending_r <= 1'b0;
        end else begin
            state          <= state_n;
            flush_pending_r <= flush_pending_n;
            if (flush_begin) begin
                skip_r <= flush_skip;
            end
            if (state != STATE_IDLE) begin
                if ((state == STATE_INIT)
                || ((state == STATE_FLUSH) && flush_ready)) begin
                    counter <= counter + CTR_WIDTH'(1);
                end
            end else begin
                counter <= '0;
            end
        end
    end

`ifdef VX_CFG_CLOCK_GATING_ENABLE
    assign busy        = (state != STATE_IDLE);
`endif
    assign flush_end   = (state == STATE_DONE);
    assign flush_init  = (state == STATE_INIT);
    assign flush_valid = (state == STATE_FLUSH);
    assign flush_line  = counter[`CS_LINE_SEL_BITS-1:0];

    if (WRITEBACK && (NUM_WAYS > 1)) begin : g_flush_way
        assign flush_way = counter[`CS_LINE_SEL_BITS +: `CS_WAY_SEL_BITS];
    end else begin : g_flush_way_all
        assign flush_way = '0;
    end

endmodule
