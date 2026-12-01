//!/bin/bash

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

module VX_tex_lerp #(
    parameter LATENCY = 3,
    // The weight is frac/256 (8 subtexel fraction bits). A bilinear tap blend
    // rounds to nearest; the mip-level blend truncates, as the software
    // sampler's level blend does, so both paths keep producing the same texel.
    parameter ROUND = 1
) (
    input wire clk,
    input wire reset,
    input wire enable,
    input wire [7:0]  in1,
    input wire [7:0]  in2,
    input wire [7:0]  frac,
    output wire [7:0] out
);
    `UNUSED_VAR (reset)
    `STATIC_ASSERT(LATENCY == 3, ("invalid value"))
    `STATIC_ASSERT(ROUND == 0 || ROUND == 1, ("invalid value"))

    localparam [15:0] BIAS = ROUND ? 16'h80 : 16'h0;

    reg [7:0]  res;
    // VX_CFG_TEX_LERP_PREADD (VX_config.toml, through VX_define.vh): 1 the
    // pre-adder form, 0 the two-product form
    if (`VX_CFG_TEX_LERP_PREADD == 0) begin : g_two
        reg [15:0] p1, p2;
        reg [15:0] sum;
        // The result is the high byte; the low one is the discarded remainder.
        `UNUSED_VAR (sum[7:0])

        wire [8:0] sub = (9'h100 - 9'(frac));

        // 255*256 + 128 < 2^16: the 16-bit accumulator cannot overflow.
        always @(posedge clk) begin
            if (enable) begin
                p1  <= 16'(in1 * sub);
                p2  <= 16'(in2 * frac);
                sum <= p1 + p2 + BIAS;
                res <= sum[15:8];
            end
        end
    end else begin : g_preadd
        // TEX_LERP_PREADD (tex_share): in1 * (256 - frac) + in2 * frac is
        // in1 * 256 + (in2 - in1) * frac exactly, so one product of the
        // difference replaces two -- the DSP48E2 pre-adder form (AD, M and P
        // registers: the difference, the product, then the sum with in1 << 8
        // and the bias), and half the multipliers on an ASIC.
        // USE_DSP on the product: Vivado leaves a 9 x 9 product in LUTs by
        // default; with the attribute the difference (pre-adder, AD), product
        // (M) and sum (P) go into one DSP48E2 (an attribute on the difference
        // would give it a DSP of its own). Other tools ignore it.
        reg signed [8:0]  d;
        reg [7:0]         a1, a2, f1;
        (* use_dsp = "yes" *) reg signed [16:0] p;
    `ifdef VX_DBG_TEX_SHARE_BAD
        // known-bad control VX_DBG_TEX_SHARE_BAD=5: the rounding bias dropped
        localparam [15:0] PBIAS = (`VX_DBG_TEX_SHARE_BAD == 5) ? 16'h0 : BIAS;
    `else
        localparam [15:0] PBIAS = BIAS;
    `endif
        // one addend: in1 << 8 with the bias in its (zero) low byte, so the sum
        // is the DSP's two-operand post-add P = C + M
        wire signed [17:0] sum = 18'(p) + 18'($signed({1'b0, a2, PBIAS[7:0]}));
        `UNUSED_VAR (PBIAS[15:8])
        `UNUSED_VAR (sum)
        always @(posedge clk) begin
            if (enable) begin
                d   <= $signed({1'b0, in2}) - $signed({1'b0, in1});
                a1  <= in1;
                f1  <= frac;
                p   <= d * $signed({1'b0, f1});
                a2  <= a1;
                res <= sum[15:8];
            end
        end
    end

    assign out = res;

endmodule
