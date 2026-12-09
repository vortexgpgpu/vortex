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

`include "VX_tex_define.vh"

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE

// TEX format extension: one texel (sub) of a BC1-BC5 block, as the reference
// decode gives it:
//  - rgba8: BC1/BC1A/BC2/BC3 (and their sRGB twins' 8-bit values) as
//    R | G << 8 | B << 16 | A << 24 -- 565 endpoints bit-replicated, the
//    interpolants (2a + b) / 3, (a + 2b) / 3, (a + b) / 2 and BC3's alpha ramp
//    truncated, BC2's 4-bit alpha times 17;
//  - rg_half: BC4/BC5 (unsigned and signed) as halves {G, R}, the exact ramp
//    value (a ratio of the endpoint integers) rounded once to nearest even.
// The steps are VX_tex_pkg's (VX_tex_fmt_fns.vh), the ones VX_tex_decode
// runs at the tcache response; LATENCY registers sit between them (0:
// combinational, 1: before step 3, 2: also before step 2). This module is
// their unit-test and standalone-synthesis wrapper.
module VX_tex_bc15_dec import VX_tex_pkg::*; #(
    parameter LATENCY = 0
) (
    input wire                       clk,
    input wire                       enable,
    input wire [TEX_FORMAT_BITS-1:0] format,
    input wire [127:0]               block,
    input wire [3:0]                 sub,
    output wire [31:0]               rgba8,
    output wire [31:0]               rg_half
);
    `STATIC_ASSERT (LATENCY >= 0 && LATENCY <= 2, ("invalid parameter"))

    wire [2:0] kind = tex_bc_kind(format);
    wire sign = (format == TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC4SN))
             || (format == TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC5SN));
    wire two  = (format == TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC5))
             || (format == TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC5SN));
    wire rgba = (kind != TEX_BC_KIND_NONE);

    tex_bc_col_t col_1, col_2, col_3;
    tex_ratio1_t r_1, g_1, r_2a, g_2a;
    tex_ratio2_t r_2, g_2, r_3, g_3;
    wire rgba_2, two_2, rgba_3, two_3;

    assign col_1 = tex_bc_col_step1(kind, block, sub);
    assign r_1   = tex_bc4_step1(block[63:0], sub, sign);
    assign g_1   = tex_bc4_step1(block[127:64], sub, sign);

    VX_pipe_register #(
        .DATAW (2 + 2 * $bits(tex_ratio1_t) + $bits(tex_bc_col_t)),
        .DEPTH (LATENCY >= 2 ? 1 : 0)
    ) cut1 (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  ({rgba,   two,   col_1, r_1,  g_1}),
        .data_out ({rgba_2, two_2, col_2, r_2a, g_2a})
    );

    assign r_2 = tex_ratio_step2(r_2a);
    assign g_2 = tex_ratio_step2(g_2a);

    VX_pipe_register #(
        .DATAW (2 + 2 * $bits(tex_ratio2_t) + $bits(tex_bc_col_t)),
        .DEPTH (LATENCY >= 1 ? 1 : 0)
    ) cut2 (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  ({rgba_2, two_2, col_2, r_2, g_2}),
        .data_out ({rgba_3, two_3, col_3, r_3, g_3})
    );

    wire [15:0] half_r = tex_ratio_step3(r_3);
    wire [15:0] half_g = tex_ratio_step3(g_3);

    assign rgba8   = rgba_3 ? tex_bc_col_step3(col_3) : 32'd0;
    assign rg_half = rgba_3 ? 32'd0 : {two_3 ? half_g : 16'h0000, half_r};

endmodule

`endif // VX_CFG_EXT_TEX_FMT_ENABLE
