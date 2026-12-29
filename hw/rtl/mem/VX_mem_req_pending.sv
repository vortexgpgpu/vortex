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

// Tracks the requests held between the input and output handshakes of a
// section that neither creates nor drops requests (arbiters, buffers).
module VX_mem_req_pending #(
    parameter NUM_INPUTS  = 1,
    parameter NUM_OUTPUTS = 1,
    parameter SIZE        = 8 * NUM_OUTPUTS + 2 * NUM_INPUTS, // bound on the requests the section can hold
    // empty after the count's registers, for a reader whose path is already
    // deep: never early, and at most one cycle late (true once nothing is
    // held and nothing entered in the last cycle)
    parameter LAG_EMPTY   = 0
) (
    input wire                   clk,
    input wire                   reset,
    input wire [NUM_INPUTS-1:0]  in_fire,
    input wire [NUM_OUTPUTS-1:0] out_fire,
    output wire                  empty
);
    // The handshakes usually end long ready chains, so they are registered
    // before counting.
    reg [NUM_INPUTS-1:0]  in_fire_r;
    reg [NUM_OUTPUTS-1:0] out_fire_r;
    always @(posedge clk) begin
        if (reset) begin
            in_fire_r  <= '0;
            out_fire_r <= '0;
        end else begin
            in_fire_r  <= in_fire;
            out_fire_r <= out_fire;
        end
    end

    if (LAG_EMPTY != 0) begin : g_lag

        localparam INCRW = `CLOG2(NUM_INPUTS+1);
        localparam DECRW = `CLOG2(NUM_OUTPUTS+1);
        localparam SIZEW = `CLOG2(SIZE+1);

        wire [INCRW-1:0] in_cnt;
        wire [DECRW-1:0] out_cnt;
        `POP_COUNT(in_cnt, in_fire_r);
        `POP_COUNT(out_cnt, out_fire_r);

        // The counts are registered and the count steps from registers, so
        // count_r holds the requests as of the handshakes three cycles back.
        // A request leaves no earlier than the cycle it enters, so the count
        // never goes below zero.
        reg [INCRW-1:0] in_cnt_r;
        reg [DECRW-1:0] out_cnt_r;
        reg [SIZEW-1:0] count_r;
        wire [SIZEW-1:0] count_n = count_r + SIZEW'(in_cnt_r) - SIZEW'(out_cnt_r);

        // Nothing held after the handshakes two cycles back and nothing taken
        // since: outputs since then can only have emptied the section
        // further. The compare reads only registers, so it is registered from
        // their next values: the same value on every cycle, and empty is that
        // register and the last cycle's inputs.
        reg held_none_r;
        always @(posedge clk) begin
            if (reset) begin
                in_cnt_r    <= '0;
                out_cnt_r   <= '0;
                count_r     <= '0;
                held_none_r <= 1'b1;
            end else begin
                in_cnt_r    <= in_cnt;
                out_cnt_r   <= out_cnt;
                count_r     <= count_n;
                held_none_r <= ((SIZEW+1)'(count_n) + (SIZEW+1)'(in_cnt) == (SIZEW+1)'(out_cnt));
            end
        end
        `RUNTIME_ASSERT(held_none_r == ((SIZEW+1)'(count_r) + (SIZEW+1)'(in_cnt_r) == (SIZEW+1)'(out_cnt_r)),
            ("runtime error: registered empty compare differs from the counters"))

        assign empty = held_none_r && ~(| in_fire_r);

    end else if (NUM_INPUTS <= 5) begin : g_narrow

        // Over a few inputs their count is one LUT and the sum after it is
        // shallow. Over more (g_wide), the count is a tree, and empty is kept
        // to one compare after it.

        localparam INCRW = `CLOG2(NUM_INPUTS+1);
        localparam DECRW = `CLOG2(NUM_OUTPUTS+1);
        localparam SIZEW = `CLOG2(SIZE+1);

        // the count lags a cycle and empty adds back the registered
        // handshakes, the same value on every cycle
        wire [INCRW-1:0] in_cnt;
        wire [DECRW-1:0] out_cnt;
        `POP_COUNT(in_cnt, in_fire_r);
        `POP_COUNT(out_cnt, out_fire_r);

        wire [SIZEW-1:0] size_lag;
        VX_pending_size #(
            .SIZE  (SIZE),
            .INCRW (INCRW),
            .DECRW (DECRW)
        ) pending (
            .clk       (clk),
            .reset     (reset),
            .incr      (in_cnt),
            .decr      (out_cnt),
            `UNUSED_PIN (empty),
            `UNUSED_PIN (alm_empty),
            `UNUSED_PIN (full),
            `UNUSED_PIN (alm_full),
            .size      (size_lag)
        );

        assign empty = ((SIZEW+1)'(size_lag) + (SIZEW+1)'(in_cnt)) == (SIZEW+1)'(out_cnt);

    end else begin : g_wide

        localparam FIREW = `CLOG2(NUM_INPUTS+NUM_OUTPUTS+1);
        localparam HELDW = `CLOG2(SIZE+NUM_INPUTS+1);

        `STATIC_ASSERT(NUM_OUTPUTS <= SIZE, ("invalid parameter: NUM_OUTPUTS=%0d > SIZE=%0d", NUM_OUTPUTS, SIZE))

        // One count of the output fires and the inputs that did not fire:
        // out - in + NUM_INPUTS, never negative, so no subtraction follows it.
        wire [FIREW-1:0] fire_cnt;
        `POP_COUNT(fire_cnt, {out_fire_r, ~in_fire_r});

        // The count is registered as well, so the counter steps by registers
        // alone; held, its next value, is the requests held before the
        // registered handshakes plus NUM_INPUTS, from registers only.
        reg [FIREW-1:0] fire_cnt_r;
        reg [HELDW-1:0] held_r;
        wire [HELDW-1:0] held = held_r + HELDW'(NUM_INPUTS) - HELDW'(fire_cnt_r);
        always @(posedge clk) begin
            if (reset) begin
                fire_cnt_r <= FIREW'(NUM_INPUTS);
                held_r     <= HELDW'(NUM_INPUTS);
            end else begin
                fire_cnt_r <= fire_cnt;
                held_r     <= held;
            end
        end
        `RUNTIME_ASSERT(held >= HELDW'(NUM_INPUTS), ("%t: more requests out than in", $time))

        // held + in - out == 0 is held == fire_cnt: one compare after the count.
        assign empty = (held == HELDW'(fire_cnt));

    end

endmodule
