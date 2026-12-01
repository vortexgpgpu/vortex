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

`include "VX_tex_define.vh"

// Unit-test wrapper: the wide filter with two lane slots, a sample's two
// levels as two passes (the first pass's level words held, the second pass
// blending with them, as the sampler does), in either order (`swap`: the upper
// level first). result2: the two-channel form at five registers; result4: the
// four channels as two channel pairs (the pair buffer's B,A pass), at
// TEX_WIDE4_STAGES registers. A form of S registers answers after 2S - 1.
`ifndef TEX_WIDE4_STAGES
`define TEX_WIDE4_STAGES 10
`endif

module VX_tex_wide_chain import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter STAGES = 5
) (
    input wire                      clk,
    input wire                      reset,
    input wire [7:0]                tag_in,
    input wire                      swap,
    input wire [1:0][1:0][3:0][31:0] taps,     // [slot][level]
    input wire [1:0][1:0][1:0][7:0] blends,
    input wire [1:0][7:0]           lodfrac,
    input wire [1:0]                bilinear,
    output wire [7:0]               tag_out,
    output wire [1:0][31:0]         result
);
    localparam LVL_W = 2 * 29;
    // the registers up to the one after step 3b, where the second pass takes
    // the held words (VX_tex_wide's CUTS bits 0, 8, 1, 2, 3, 4)
    localparam [8:0] CUTS = (STAGES == 5) ? 9'b001010101 : (STAGES == 6) ? 9'b001010111
                          : (STAGES == 7) ? 9'b001110111 : (STAGES == 8) ? 9'b011110111
                          : (STAGES == 9) ? 9'b011111111 : 9'b111111111;
    localparam L3 = 32'(CUTS[0]) + 32'(CUTS[8]) + 32'(CUTS[1]) + 32'(CUTS[2]) + 32'(CUTS[3]) + 32'(CUTS[4]);
    // the second pass starts when the first's words reach that register
    localparam D = STAGES - L3;
    wire [1:0][3:0][31:0] taps_a, taps_b, taps_bd;
    wire [1:0][1:0][7:0]  blends_a, blends_b, blends_bd;
    wire [1:0][7:0] lodfrac_d;
    wire [1:0] bilinear_d;
    wire swap_d;
    wire [7:0] tag_d;
    for (genvar s = 0; s < 2; ++s) begin : g_s
        assign taps_a[s]   = swap ? taps[s][1] : taps[s][0];
        assign taps_b[s]   = swap ? taps[s][0] : taps[s][1];
        assign blends_a[s] = swap ? blends[s][1] : blends[s][0];
        assign blends_b[s] = swap ? blends[s][0] : blends[s][1];
    end
    VX_shift_register #(
        .DATAW  ($bits(taps_b) + $bits(blends_b) + 16 + 2 + 1 + 8),
        .DEPTH  (D),
        .RESETW (0)
    ) delay (
        .clk (clk), .reset (reset), .enable (1'b1),
        .data_in  ({taps_b,  blends_b,  lodfrac,   bilinear,   swap,   tag_in}),
        .data_out ({taps_bd, blends_bd, lodfrac_d, bilinear_d, swap_d, tag_d})
    );
    wire [1:0][LVL_W-1:0] lvl_a;
    wire [1:0][31:0] res_a, res_b;
    wire [7:0] tag_b;
    wire va, vb;
    wire [7:0] tag_a;
    VX_tex_wide #(.NUM_SLOTS (2), .NCH (2), .SIDE_W (9), .STAGES (STAGES)) pass_a (
        .clk (clk), .reset (reset), .enable (1'b1),
        .side_in ({1'b1, tag_in}), .taps (taps_a), .blends (blends_a), .lodfrac (lodfrac), .bilinear (bilinear),
        .level ({2{swap}}), .second (2'b00), .held ('0), `UNUSED_PIN (side_3b),
        .side_out ({va, tag_a}), .result (res_a), .lvl_out (lvl_a));
    VX_tex_wide #(.NUM_SLOTS (2), .NCH (2), .SIDE_W (9), .STAGES (STAGES)) pass_b (
        .clk (clk), .reset (reset), .enable (1'b1),
        .side_in ({1'b1, tag_d}), .taps (taps_bd), .blends (blends_bd), .lodfrac (lodfrac_d), .bilinear (bilinear_d),
        .level ({2{~swap_d}}), .second (2'b11), .held (lvl_a), `UNUSED_PIN (side_3b),
        .side_out ({vb, tag_b}), .result (res_b), `UNUSED_PIN (lvl_out));
    `UNUSED_VAR ({va, vb, tag_a, res_a})
    // pad to 2 STAGES - 1 overall
    VX_shift_register #(
        .DATAW  (8 + 64),
        .DEPTH  (L3 - 1),
        .RESETW (0)
    ) pad (
        .clk (clk), .reset (reset), .enable (1'b1),
        .data_in ({tag_b, res_b}), .data_out ({tag_out, result}));
endmodule

module VX_tex_wide_top import VX_gpu_pkg::*, VX_tex_pkg::*; (
    input wire                      clk,
    input wire                      reset,
    input wire [7:0]                tag_in,
    input wire                      swap,
    input wire [1:0][1:0][3:0][63:0] taps,
    input wire [1:0][1:0][1:0][7:0] blends,
    input wire [1:0][7:0]           lodfrac,
    input wire [1:0]                bilinear,
    output wire [7:0]               tag2,
    output wire [1:0][31:0]         result2,
    output wire [7:0]               tag4,
    output wire [1:0][63:0]         result4
);
    `UNUSED_PARAM (TEX_LOD_BITS)
    `UNUSED_PARAM (TEX_ARG_BITS)
    `UNUSED_PARAM (TEX_LAYOUT_BITS)
    `UNUSED_PARAM (TEX_FMT_D16)
    `UNUSED_PARAM (TEX_FMT_D32F)
    `UNUSED_PARAM (TEX_FMT_D24)

    wire [1:0][1:0][3:0][31:0] taps_lo, taps_hi;
    for (genvar s = 0; s < 2; ++s) begin : g_s
        for (genvar k = 0; k < 2; ++k) begin : g_k
            for (genvar j = 0; j < 4; ++j) begin : g_j
                assign taps_lo[s][k][j] = taps[s][k][j][31:0];
                assign taps_hi[s][k][j] = taps[s][k][j][63:32];
            end
        end
    end
    wire [1:0][31:0] r4_lo, r4_hi;
    wire [7:0] tag4_hi;
    VX_tex_wide_chain #(.STAGES (5)) c2 (
        .clk (clk), .reset (reset), .tag_in (tag_in), .swap (swap), .taps (taps_lo), .blends (blends),
        .lodfrac (lodfrac), .bilinear (bilinear), .tag_out (tag2), .result (result2));
    VX_tex_wide_chain #(.STAGES (`TEX_WIDE4_STAGES)) c4lo (
        .clk (clk), .reset (reset), .tag_in (tag_in), .swap (swap), .taps (taps_lo), .blends (blends),
        .lodfrac (lodfrac), .bilinear (bilinear), .tag_out (tag4), .result (r4_lo));
    VX_tex_wide_chain #(.STAGES (`TEX_WIDE4_STAGES)) c4hi (
        .clk (clk), .reset (reset), .tag_in (tag_in), .swap (~swap), .taps (taps_hi), .blends (blends),
        .lodfrac (lodfrac), .bilinear (bilinear), .tag_out (tag4_hi), .result (r4_hi));
    `UNUSED_VAR (tag4_hi)
    for (genvar s = 0; s < 2; ++s) begin : g_r4
        assign result4[s] = {r4_hi[s], r4_lo[s]};
    end
endmodule
