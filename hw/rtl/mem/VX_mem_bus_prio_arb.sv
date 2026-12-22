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

// Fixed-priority memory bus arbiter that cannot starve its lower inputs.
//
// Input 0 (the cores) goes first whenever it has a request, then input 1, and
// so on. With that rule alone input 0 could keep the others out for ever, and
// cores do: threads that poll a completion flag with AMOs can fill a cache
// lane completely. The engine that has to set the flag shares the lane, never
// gets its turn, and the poll never ends. So the arbiter counts, for every
// other input, the requests of input 0 that were accepted while it waited.
// When BYPASS_LIMIT of them have gone ahead, the waiting request is due: input
// 0 and the inputs that are not due are held back until it has been accepted.
//
// A hold must not last for ever either. The due request can be for a cache
// bank that is stalled, and the stall can end only after requests that wait
// behind input 0 have left. So after 2^HOLD_BITS cycles without an accepted
// request one request of input 0 goes first, then the hold goes on. (The
// bound assumes that the cache serves a lane more often than that. With ten
// bits more than a hundred lanes would have to poll one L2 bank to break it.)
//
// The request path has no buffer: input 0 sees the timing of a bus without an
// arbiter as long as it is not held. A hold starts only right after a request
// of input 0 was accepted, so a request it has presented is never withdrawn.
// A flush request is not held at all: a cache watches it at its input from
// the first cycle until the flush is done.

module VX_mem_bus_prio_arb import VX_gpu_pkg::*; #(
    parameter NUM_INPUTS   = 2,
    parameter DATA_SIZE    = 1,
    parameter TAG_WIDTH    = 1,
    parameter TAG_SEL_IDX  = 0,
    parameter BYPASS_LIMIT = 8,
    parameter HOLD_BITS    = 10,
    parameter RSP_OUT_BUF  = 0
) (
    input wire              clk,
    input wire              reset,

    VX_mem_bus_if.slave     bus_in_if [NUM_INPUTS],
    VX_mem_bus_if.master    bus_out_if [1]
);
    `STATIC_ASSERT (BYPASS_LIMIT > 0, ("a limit of 0 would be a plain priority arbiter, which can starve its lower inputs"))

    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) arb_in_if[NUM_INPUTS]();

    wire [NUM_INPUTS-1:0] req_valid, req_fire;
    wire [NUM_INPUTS-1:0] enable; // inputs the arbiter may serve in this cycle

    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_in
        assign arb_in_if[i].req_valid = bus_in_if[i].req_valid && enable[i];
        assign arb_in_if[i].req_data  = bus_in_if[i].req_data;
        assign bus_in_if[i].req_ready = arb_in_if[i].req_ready && enable[i];

        assign bus_in_if[i].rsp_valid = arb_in_if[i].rsp_valid;
        assign bus_in_if[i].rsp_data  = arb_in_if[i].rsp_data;
        assign arb_in_if[i].rsp_ready = bus_in_if[i].rsp_ready;

        assign req_valid[i] = bus_in_if[i].req_valid;
        assign req_fire[i]  = bus_in_if[i].req_valid && bus_in_if[i].req_ready;
    end

    if (NUM_INPUTS > 1) begin : g_bound
        localparam COUNT_WIDTH = `CLOG2(BYPASS_LIMIT + 1);

        wire [NUM_INPUTS-1:0] is_due;
        assign is_due[0] = 1'b0;

        for (genvar i = 1; i < NUM_INPUTS; ++i) begin : g_passed
            // requests of input 0 accepted while this request waits
            reg [COUNT_WIDTH-1:0] passed;
            wire at_limit = (passed == COUNT_WIDTH'(BYPASS_LIMIT));

            always @(posedge clk) begin
                if (reset || req_fire[i] || ~req_valid[i]) begin
                    passed <= '0;
                end else if (req_fire[0] && ~at_limit) begin
                    passed <= passed + COUNT_WIDTH'(1);
                end
            end

            assign is_due[i] = req_valid[i] && at_limit;
        end

        wire any_due     = (| is_due);
        wire any_fire    = (| req_fire);
        wire flush_first = req_valid[0] && bus_in_if[0].req_data.attr[MEM_ATTR_FLUSH_OFFS];

        reg [HOLD_BITS-1:0] hold_time;
        reg give_way; // the hold took too long: input 0 goes first once

        wire hold = any_due && ~give_way && ~flush_first;

        always @(posedge clk) begin
            if (reset || ~hold || any_fire) begin
                hold_time <= '0;
            end else begin
                hold_time <= hold_time + HOLD_BITS'(1);
            end
            if (reset || any_fire || ~any_due) begin
                give_way <= 1'b0;
            end else if (hold && (& hold_time)) begin
                give_way <= 1'b1;
            end
        end

        assign enable = hold ? is_due : '1;
    end else begin : g_single
        assign enable = '1;
        `UNUSED_VAR (req_valid)
        `UNUSED_VAR (req_fire)
        `UNUSED_PARAM (HOLD_BITS)
    end

    VX_mem_bus_arb #(
        .NUM_INPUTS  (NUM_INPUTS),
        .NUM_OUTPUTS (1),
        .DATA_SIZE   (DATA_SIZE),
        .TAG_WIDTH   (TAG_WIDTH),
        .TAG_SEL_IDX (TAG_SEL_IDX),
        .ARBITER     ("P"),
        .REQ_OUT_BUF (0),
        .RSP_OUT_BUF (RSP_OUT_BUF)
    ) prio_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (arb_in_if),
        .bus_out_if (bus_out_if)
    );

endmodule
