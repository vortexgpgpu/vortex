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

// One lane of VX_serial_div: a restoring divider retiring one quotient bit per
// busy step. With SIGN_STEPS, a first step takes the operands' magnitudes and
// a last step applies the result signs, both in place; without, the operands
// are made positive at the strobe and the results sign-corrected at the
// output. The shared step counter stays in VX_serial_div.
`TRACING_OFF
module VX_serial_div_lane #(
    parameter WIDTHN = 32,
    parameter WIDTHD = 32,
    parameter WIDTHQ = 32,
    parameter WIDTHR = 32,
    parameter SIGN_STEPS = 0
) (
    input wire                  clk,

    input wire                  strobe,
    input wire                  busy,
    input wire                  abs_step,   // the step in progress takes the magnitudes
    input wire                  fix_step,   // the step in progress applies the signs

    input wire                  is_signed,
    input wire [WIDTHN-1:0]     numer,
    input wire [WIDTHD-1:0]     denom,

    output wire [WIDTHQ-1:0]    quotient,
    output wire [WIDTHR-1:0]    remainder
);
    localparam MIN_ND  = (WIDTHN < WIDTHD) ? WIDTHN : WIDTHD;
    localparam SUBW    = WIDTHD + 1;      // a step's trial subtract, with its borrow
    localparam L_WIDTH = SUBW / 2;        // its carry-select split

    reg [WIDTHN + MIN_ND:0] working;
    reg [WIDTHD-1:0] denom_r;

    // trial subtract, carry-select at L_WIDTH: the upper part both ways
    // beside the lower part's borrow (a - b - 1 = a + ~b, one adder)
    wire [SUBW-1:0] rem_w = SUBW'(working[WIDTHN + MIN_ND : WIDTHN]);
    wire [SUBW-1:0] den_w = SUBW'(denom_r);
    wire [L_WIDTH:0] lo = {1'b0, rem_w[L_WIDTH-1:0]} - {1'b0, den_w[L_WIDTH-1:0]};
    wire [SUBW-L_WIDTH-1:0] hi0 = rem_w[SUBW-1:L_WIDTH] - den_w[SUBW-1:L_WIDTH];
    wire [SUBW-L_WIDTH-1:0] hi1 = rem_w[SUBW-1:L_WIDTH] + ~den_w[SUBW-1:L_WIDTH];
    wire [SUBW-1:0] sub_result = {(lo[L_WIDTH] ? hi1 : hi0), lo[L_WIDTH-1:0]};

    wire [WIDTHN-1:0] n = working[WIDTHN:1];
    wire [WIDTHD-1:0] d = denom_r;
    wire [WIDTHQ-1:0] q = working[WIDTHQ-1:0];
    wire [WIDTHR-1:0] r = working[WIDTHN+WIDTHR:WIDTHN+1];

    if (SIGN_STEPS != 0) begin : g_sign_steps

        // -x, carry-select at half width past 32 bits: -x = {-x_hi - b, -x_lo},
        // the borrow b being whether x_lo is nonzero (and -x_hi - 1 = ~x_hi)
        wire [WIDTHN-1:0] n_neg;
        wire [WIDTHD-1:0] d_neg;
        wire [WIDTHQ-1:0] q_neg;
        wire [WIDTHR-1:0] r_neg;
        if (WIDTHN > 32) begin : g_n
            assign n_neg = {((| n[WIDTHN/2-1:0]) ? ~n[WIDTHN-1:WIDTHN/2] : -n[WIDTHN-1:WIDTHN/2]), -n[WIDTHN/2-1:0]};
        end else begin : g_n
            assign n_neg = -n;
        end
        if (WIDTHD > 32) begin : g_d
            assign d_neg = {((| d[WIDTHD/2-1:0]) ? ~d[WIDTHD-1:WIDTHD/2] : -d[WIDTHD-1:WIDTHD/2]), -d[WIDTHD/2-1:0]};
        end else begin : g_d
            assign d_neg = -d;
        end
        if (WIDTHQ > 32) begin : g_q
            assign q_neg = {((| q[WIDTHQ/2-1:0]) ? ~q[WIDTHQ-1:WIDTHQ/2] : -q[WIDTHQ-1:WIDTHQ/2]), -q[WIDTHQ/2-1:0]};
        end else begin : g_q
            assign q_neg = -q;
        end
        if (WIDTHR > 32) begin : g_r
            assign r_neg = {((| r[WIDTHR/2-1:0]) ? ~r[WIDTHR-1:WIDTHR/2] : -r[WIDTHR-1:WIDTHR/2]), -r[WIDTHR/2-1:0]};
        end else begin : g_r
            assign r_neg = -r;
        end

        // the quotient is negative for operands of opposite signs, but a division
        // by zero (all ones) is not; the remainder takes the dividend's sign
        reg neg_numer, neg_denom;
        wire inv_quot = (neg_numer ^ neg_denom) && (d != 0);
        wire inv_rem  = neg_numer;

        always @(posedge clk) begin
            if (strobe) begin
                working   <= {{WIDTHD{1'b0}}, numer, 1'b0};
                denom_r   <= denom;
                neg_numer <= is_signed && numer[WIDTHN-1];
                neg_denom <= is_signed && denom[WIDTHD-1];
            end else if (busy) begin
                if (abs_step) begin
                    if (neg_numer) begin
                        working[WIDTHN:1] <= n_neg;
                    end
                    if (neg_denom) begin
                        denom_r <= d_neg;
                    end
                end else if (fix_step) begin
                    if (inv_quot) begin
                        working[WIDTHQ-1:0] <= q_neg;
                    end
                    if (inv_rem) begin
                        working[WIDTHN+WIDTHR:WIDTHN+1] <= r_neg;
                    end
                end else begin
                    working <= sub_result[WIDTHD] ? {working[WIDTHN+MIN_ND-1:0], 1'b0} :
                                                    {sub_result[WIDTHD-1:0], working[WIDTHN-1:0], 1'b1};
                end
            end
        end

        assign quotient  = q;
        assign remainder = r;

    end else begin : g_sign_inline

        // the signs at the strobe and the output
        reg inv_quot, inv_rem;
        wire negate_numer = is_signed && numer[WIDTHN-1];
        wire negate_denom = is_signed && denom[WIDTHD-1];
        wire [WIDTHN-1:0] numer_qual = negate_numer ? -numer : numer;
        wire [WIDTHD-1:0] denom_qual = negate_denom ? -denom : denom;

        always @(posedge clk) begin
            if (strobe) begin
                working  <= {{WIDTHD{1'b0}}, numer_qual, 1'b0};
                denom_r  <= denom_qual;
                inv_quot <= (denom != 0) && (negate_numer ^ negate_denom);
                inv_rem  <= negate_numer;
            end else if (busy) begin
                working  <= sub_result[WIDTHD] ? {working[WIDTHN+MIN_ND-1:0], 1'b0} :
                                                 {sub_result[WIDTHD-1:0], working[WIDTHN-1:0], 1'b1};
            end
        end

        assign quotient  = inv_quot ? -q : q;
        assign remainder = inv_rem ? -r : r;
        `UNUSED_VAR ({abs_step, fix_step})
        `UNUSED_VAR ({n, d})

    end

endmodule
`TRACING_ON
