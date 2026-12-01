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

// vx_tex_cmp's depth compare for one lane's taps: `ref <func> texel`, exact over
// the reals. A unorm texel d of n bits stands for
// d / (2^n - 1), whose binary expansion is d repeated, so the reference --
// clamped to [0, 1] and taken as a 0.48 fixed-point fraction -- compares against
// d tiled to 48 bits: a fraction below the tiling is below d's value, and one
// equal to it is too unless d is 0, since the tiling continues past bit 48.
// Equality holds only at 0 and 1, which the clamp flags carry. A D32F texel and
// a border tap (whose depth is an f32) compare as floats, by their ordered keys;
// under a unorm format the border tap takes the clamped reference too. Each tap
// leaves as both compares' outcomes (tex_cmp_raw_t), which tex_cmp_rel reduces to
// the relation and tex_cmp_pass tests against the function.
module VX_tex_compare import VX_tex_pkg::*; #(
    parameter NUM_TAPS = 4
) (
    input wire [TEX_FORMAT_BITS-1:0]      format,
    input tex_cmp_ref_t                   ref_p,     // the reference, prepared (tex_cmp_ref_prep)
    input wire [NUM_TAPS-1:0][31:0]       texels,
    input wire [NUM_TAPS-1:0]             border,
    input wire [31:0]                     border_depth,
    output tex_cmp_raw_t [NUM_TAPS-1:0]  raw
);
    // The reference's side (its 0.48 fraction, keys and clamp flags) depends on
    // the reference and the format only, so the sampler prepares it a register
    // ahead (tex_cmp_ref_prep) and this stage holds the texel side alone.
    wire        ref_nan  = ref_p.nan;
    wire        ref_le0  = ref_p.le0;
    wire        ref_ge1  = ref_p.ge1;
    wire [47:0] ref_fx   = ref_p.fx;
    wire [31:0] ref_key  = ref_p.key;
    wire [31:0] refb_key = ref_p.bkey;
    wire        refb_nan = ref_p.bnan;

    wire d16 = (format == TEX_FMT_D16);
    wire f32 = (format == TEX_FMT_D32F);

    for (genvar j = 0; j < NUM_TAPS; ++j) begin : g_tap
        wire [31:0] t = texels[j];
        // unorm
        wire [23:0] d     = d16 ? {8'h0, t[15:0]} : t[23:0];
        wire [47:0] tiled = d16 ? {t[15:0], t[15:0], t[15:0]} : {t[23:0], t[23:0]};
        wire        dzero = (d == '0);
        wire        dmax  = d16 ? (t[15:0] == 16'hffff) : (t[23:0] == 24'hffffff);
        wire lt_u = ref_ge1 ? 1'b0 : ref_le0 ? ~dzero : ((ref_fx < tiled) || ((ref_fx == tiled) && ~dzero));
        wire eq_u = ref_ge1 ? dmax : ref_le0 ? dzero : 1'b0;
        // float
        wire [31:0] b     = border[j] ? border_depth : t;
        wire [31:0] b_key = (b[30:0] == '0) ? 32'h80000000 : (b[31] ? ~b : {1'b1, b[30:0]});
        wire b_nan        = (b[30:23] == 8'hff) && (b[22:0] != '0);
        wire [31:0] r_key = border[j] ? refb_key : ref_key;
        wire ordered      = ~(border[j] ? refb_nan : ref_nan) && ~b_nan;
        wire lt_f = ordered && (r_key < b_key);
        wire eq_f = ordered && (r_key == b_key);
        wire gt_f = ordered && (r_key > b_key);

        wire use_f = border[j] || f32;
        assign raw[j] = {use_f, lt_f, eq_f, gt_f, lt_u, eq_u};   // tex_cmp_raw_t's order
    end

endmodule
