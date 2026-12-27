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

`include "VX_platform.vh"

`TRACING_OFF
module VX_serial_div #(
    parameter WIDTHN = 32,
    parameter WIDTHD = 32,
    parameter WIDTHQ = 32,
    parameter WIDTHR = 32,
    parameter LANES  = 1
) (
    input wire                      clk,
    input wire                      reset,

    input wire                      strobe,
    output wire                     busy,

    input wire                      is_signed,
    input wire [LANES-1:0][WIDTHN-1:0] numer,
    input wire [LANES-1:0][WIDTHD-1:0] denom,

    output wire [LANES-1:0][WIDTHQ-1:0] quotient,
    output wire [LANES-1:0][WIDTHR-1:0] remainder
);
    // Past 32 bits the operands' negation and the results' are each a step
    // of their own (a first step takes the magnitudes, WIDTHN division steps
    // follow, a last step applies the signs), so neither wide negate sits in
    // series with the operand select or the response. Up to 32 bits they stay
    // at the strobe and the output, and the divider takes WIDTHN steps.
    localparam SIGN_STEPS = (WIDTHN > 32) || (WIDTHD > 32) || (WIDTHQ > 32) || (WIDTHR > 32);
    localparam STEPS      = SIGN_STEPS ? (WIDTHN + 2) : WIDTHN;
    localparam CNTRW      = `CLOG2(STEPS);

    reg [CNTRW-1:0] cntr;
    reg busy_r;
    reg abs_r;  // the step in progress takes the magnitudes
    reg fix_r;  // the step in progress applies the signs
    wire last_step = SIGN_STEPS ? fix_r : (cntr == 0);

`ifdef ASIC
    // The divider is clocked only while it divides; the counter it would
    // otherwise run down is read only then and reloads on strobe.
    wire div_clk;
    VX_clockgate div_cg (.clk_in (clk), .en (reset || strobe || busy_r), .clk_out (div_clk));
`endif

    always @(posedge `GATED_CLK(clk, div_clk)) begin
        if (reset) begin
            busy_r <= 0;
        end else begin
            if (strobe) begin
                busy_r <= 1;
            end
            if (busy_r && last_step) begin
                busy_r <= 0;
            end
        end
        cntr  <= cntr - CNTRW'(1);
        abs_r <= 0;
        fix_r <= SIGN_STEPS && (cntr == CNTRW'(1));
        if (strobe) begin
            cntr  <= CNTRW'(STEPS-1);
            abs_r <= SIGN_STEPS;
            fix_r <= 0;
        end
    end

    for (genvar i = 0; i < LANES; ++i) begin : g_lanes
        VX_serial_div_lane #(
            .WIDTHN     (WIDTHN),
            .WIDTHD     (WIDTHD),
            .WIDTHQ     (WIDTHQ),
            .WIDTHR     (WIDTHR),
            .SIGN_STEPS (SIGN_STEPS)
        ) div_lane (
            .clk       (`GATED_CLK(clk, div_clk)),
            .strobe    (strobe),
            .busy      (busy_r),
            .abs_step  (abs_r),
            .fix_step  (fix_r),
            .is_signed (is_signed),
            .numer     (numer[i]),
            .denom     (denom[i]),
            .quotient  (quotient[i]),
            .remainder (remainder[i])
        );
    end

    assign busy = busy_r;

endmodule
`TRACING_ON
