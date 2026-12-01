// Copyright © 2019-2026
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

// The low R bits of a 32 x 32 unsigned product, three cycles after the
// operands: the geometry front end's record addresses (record index x stride)
// and its per-pass counts. The operands are registered first, so the caller's
// operand select ends at a register instead of running into the multiplier.
// ASIC: the partial products reduced by a word-level Wallace tree of 3:2
// compressors (8 levels for 32 rows), registered as sum and carry, then a
// Kogge-Stone carry-propagate add. FPGA (USE_DSP): the DSP48E2's A/B, M and P.
module VX_raster_geom_amul #(
    parameter R       = 32,
    parameter USE_DSP = 0
) (
    input  wire          clk,
    input  wire [31:0]   dataa,
    input  wire [31:0]   datab,
    output wire [R-1:0]  result
);
    if (USE_DSP != 0) begin : g_dsp
        (* use_dsp = "yes" *) reg [R-1:0] m_r, p_r;
        reg [31:0] a_r, b_r;
        always @(posedge clk) begin
            a_r <= dataa;
            b_r <= datab;
            m_r <= R'(a_r) * R'(b_r);
            p_r <= m_r;
        end
        assign result = p_r;
    end else begin : g_tree
        reg [31:0] a_r, b_r;
        always @(posedge clk) begin
            a_r <= dataa;
            b_r <= datab;
        end
        wire [31:0][R-1:0] pp;
        for (genvar i = 0; i < 32; ++i) begin : g_pp
            assign pp[i] = b_r[i] ? (R'(a_r) << i) : '0;
        end
        wire [R-1:0] tsum, tcarry;
        VX_raster_geom_csa #(
            .N (32),
            .W (R)
        ) tree (
            .rows  (pp),
            .sum   (tsum),
            .carry (tcarry)
        );

        reg [R-1:0] s_r, c_r, p_r;
        wire [R-1:0] sum;
        VX_ks_adder #(
            .N (R)
        ) cpa (
            .dataa (s_r),
            .datab (c_r),
            .cin   (1'b0),
            .sum   (sum),
            `UNUSED_PIN (cout)
        );
        always @(posedge clk) begin
            s_r <= tsum;
            c_r <= tcarry;
            p_r <= sum;
        end
        assign result = p_r;
    end

endmodule
