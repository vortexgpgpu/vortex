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

// TEX format extension: the texel decoder at the tcache response. One tap a
// cycle: the 16-byte tcache word that holds the tap's texel or block, the tap's
// position in it (`meta`, VX_tex_mem's tap address bits [5:0]) and the
// request's format, to the tap word the sampler reads, as the reference
// decode gives it:
//  - the FF colour formats, the narrow uncompressed formats and BC1/BC1A/BC2/
//    BC3: A8R8G8B8 (the sampler's 8-bit lerps take it as is);
//  - the depth formats: the raw texel, zero-extended (vx_tex_cmp compares it);
//  - the wide formats: halves {hi, lo} of the channel pair (R,G), or (B,A)
//    under the pair bit -- or, OUT_W = 64 (the pair buffer), all four
//    {A, B, G, R}. Halves pass through with their NaNs made quiet; the
//    packed floats unpack exactly; sRGB bytes linearise by table, unorm8
//    alpha by table, snorm8 and BC4/BC5 ramps by the exact ratio unit.
// meta: [0] the channel pair (VX_TEX_ARG_PAIR); a texel's byte offset in the
// word in [5:2]; a block's texel (y & 3) * 4 + (x & 3) in [4:1] and, for an
// 8-byte block, its half of the word in [5].
// Four steps -- (1) select (1a), unpack and index (1b), ramp sums (1c); (2)
// ratio normalisation; (3) reciprocal products (3a), divisions resolved (3b);
// (4) the byte tables and the assembly -- with STAGES registers from the inputs
// to the outputs: the output register, then CUTS = STAGES - 1 before step 4.
// Steps 1-3 take up to six of them, in this order as STAGES grows: before
// step 3, before step 2, between 1a and 1b, between 3a and 3b, between 1b and
// 1c, inside 1c after BC4's ramp sum (the last four for targets with slow
// multipliers or few logic levels, such as FPGAs); the rest delay their result. BC7 and BC6H (VX_CFG_TEX_FMT_BPTC_ENABLE) decode
// beside them with up to 4 and 6 registers of their own and are delayed to the
// same CUTS, so every format reaches step 4 together. `side_in` rides along, its top
// bit reset (valid).
module VX_tex_decode import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter STAGES = 1,
    parameter SIDE_W = 1,
    parameter OUT_W  = 32
) (
    input wire                       clk,
    input wire                       reset,
    input wire                       enable,
    input wire [SIDE_W-1:0]          side_in,
    input wire [TEX_FORMAT_BITS-1:0] format,
    input wire [5:0]                 meta,
    input wire [127:0]               data,
    output wire [SIDE_W-1:0]         side_out,
    output wire [OUT_W-1:0]          texel
);
    `STATIC_ASSERT (STAGES >= 1, ("invalid parameter"))
    `STATIC_ASSERT (OUT_W == 32 || OUT_W == 64, ("invalid parameter"))

    localparam NH       = OUT_W / 16;                 // half slots
    localparam ALL_CUTS = STAGES - 1;
    localparam CUTS     = (ALL_CUTS > 6) ? 6 : ALL_CUTS;
    localparam ALIGN    = ALL_CUTS - CUTS;
    localparam BC7_LAT  = (ALL_CUTS > 4) ? 4 : ALL_CUTS;
    // BC6H takes up to 6 cuts, 7 with TEX_XCUTS (its interpolation product
    // registered in the DSP; VX_tex_mem adds the stage)
    localparam BC6_MAX  = 6 + (`TEX_XCUT_ADDR_MEM ? 1 : 0);
    localparam BC6_LAT  = (ALL_CUTS > BC6_MAX) ? BC6_MAX : ALL_CUTS;

    localparam SRC_DIRECT = 2'd0, SRC_RATIO = 2'd1, SRC_SRGB = 2'd2, SRC_UNORM = 2'd3;
    // where a slot's byte (sRGB, unorm) or value comes from
    localparam BC_NONE = 2'd0, BC_13 = 2'd1, BC_7 = 2'd2, BC_6 = 2'd3;

    // a half slot after step 1: where its value comes from
    typedef struct packed {
        logic [1:0]  src;
        logic [15:0] val;       // the value, or (sRGB, unorm) its byte
        logic [1:0]  bc;        // the byte (value, BC6H) is a block decode's channel `ch`
        logic [1:0]  ch;
    } slot_t;

    // ---- step 1 ------------------------------------------------------------

    wire [`TEX_LGSTRIDE_BITS-1:0] lgstride;
    VX_tex_stride tex_stride (
        .format     (format),
        .log_stride (lgstride)
    );

    wire [3:0]  off  = meta[5:2];
    wire        pair = meta[0];
    wire [31:0] word = data[off[3:2] * 32 +: 32];
    wire [63:0] raw64 = off[3] ? data[127:64] : data[63:0];
    reg  [31:0] shifted, raw;
    always @(*) begin
        shifted[31:16] = word[31:16];
        shifted[15:0]  = off[1] ? word[31:16]   : word[15:0];
        shifted[7:0]   = off[0] ? shifted[15:8] : shifted[7:0];
        case (lgstride)
        0:       raw = 32'(shifted[7:0]);
        1:       raw = 32'(shifted[15:0]);
        default: raw = shifted;
        endcase
    end


    // an 8-byte block sits in one half of the word
    wire [127:0] block = (lgstride == `TEX_LGSTRIDE_BITS'(3)) ? {64'd0, raw64} : data;

    // known-bad control VX_DBG_TEX_FMT_BAD=6: a block
    // tap decodes its neighbour texel in the block
`ifdef VX_DBG_TEX_FMT_BAD
    wire [3:0] sub = meta[4:1] ^ 4'((`VX_DBG_TEX_FMT_BAD == 6) ? 1 : 0);
`else
    wire [3:0] sub = meta[4:1];
`endif

    // cut A (deep decoders): the selected word, its texel and the block
    wire [SIDE_W-1:0] side_a;
    wire [TEX_FORMAT_BITS-1:0] fmt_a;
    wire pair_a;
    wire [3:0] sub_a;
    wire [31:0] raw_a;
    wire [63:0] raw64_a;
    wire [127:0] block_a;
    VX_pipe_register #(
        .DATAW  (SIDE_W + TEX_FORMAT_BITS + 1 + 4 + 32 + 64 + 128),
        .RESETW (1),
        .DEPTH  (CUTS >= 3 ? 1 : 0)
    ) cut_a (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({side_in, format, pair,   sub,   raw,   raw64,   block}),
        .data_out ({side_a,  fmt_a,  pair_a, sub_a, raw_a, raw64_a, block_a})
    );

    wire [31:0] expanded;
    VX_tex_format tex_format (
        .format    (fmt_a),
        .texel_in  (raw_a),
        .texel_out (expanded)
    );

    wire is_depth = (fmt_a == TEX_FMT_D16) || (fmt_a == TEX_FMT_D24) || (fmt_a == TEX_FMT_D32F);
`ifdef VX_DBG_TEX_FMT_BAD
    // known-bad control VX_DBG_TEX_FMT_BAD=7: a narrow
    // uncompressed texel decodes with red and blue swapped
    wire bad7 = (`VX_DBG_TEX_FMT_BAD == 7) && tex_fmt_narrow_raw(fmt_a);
    wire [31:0] plain = is_depth ? raw_a : (bad7 ? {expanded[31:24], expanded[7:0], expanded[15:8], expanded[23:16]} : expanded);
`else
    wire [31:0] plain = is_depth ? raw_a : expanded;
`endif

    wire is_wide = tex_fmt_wide(fmt_a);
    wire [2:0] bc_kind = tex_bc_kind(fmt_a);
    wire is_bc13 = (bc_kind != TEX_BC_KIND_NONE);
    wire bc_sign = (fmt_a == TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC4SN))
                || (fmt_a == TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC5SN));

    tex_bc_ext_t col_x;
    assign col_x = tex_bc_col_step1a(bc_kind, block_a, sub_a);

    // a ratio channel after step 1b: a BC4 ramp's endpoints and index (its sum
    // and ratio formed in step 1c), or the ratio itself
    typedef struct packed {
        logic         bc4;
        tex_bc4_ext_t x;
        tex_ratio1_t  r;
    } rat0_t;
    function automatic rat0_t r_val(input tex_ratio1_t r);
        return rat0_t'{1'b0, tex_bc4_ext_t'(0), r};
    endfunction
    function automatic rat0_t r_bc4(input tex_bc4_ext_t x);
        return rat0_t'{1'b1, x, tex_ratio1_t'(0)};
    endfunction

    // the wide channels R, G, B, A
    slot_t [3:0] chs;
    rat0_t [3:0] chr;
    wire [3:0][7:0] b = raw_a;

    function automatic slot_t s_direct(input logic [15:0] v);
        return slot_t'{SRC_DIRECT, v, BC_NONE, 2'd0};
    endfunction
    function automatic slot_t s_byte(input logic [1:0] src, input logic [7:0] v);
        return slot_t'{src, 16'(v), BC_NONE, 2'd0};
    endfunction
    function automatic slot_t s_bc(input logic [1:0] src, input logic [1:0] bc, input logic [1:0] c);
        return slot_t'{src, 16'd0, bc, c};
    endfunction

    always @(*) begin
        for (integer c = 0; c < 4; ++c) begin
            chs[c] = s_direct((c == 3) ? 16'h3c00 : 16'h0000);
            chr[c] = r_val(tex_ratio_const(16'h0000));
        end
        case (fmt_a)
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R16F): begin
            chs[0] = s_direct(tex_half_canon(raw_a[15:0]));
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RG16F): begin
            chs[0] = s_direct(tex_half_canon(raw_a[15:0]));
            chs[1] = s_direct(tex_half_canon(raw_a[31:16]));
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBA16F): begin
            for (integer c = 0; c < 4; ++c) begin
                chs[c] = s_direct(tex_half_canon(raw64_a[16 * c +: 16]));
            end
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R11G11B10F): begin
            chs[0] = s_direct(tex_f11_half(raw_a[10:0]));
            chs[1] = s_direct(tex_f11_half(raw_a[21:11]));
            chs[2] = s_direct(tex_f10_half(raw_a[31:22]));
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGB9E5): begin
            chs[0] = s_direct(tex_e5_half(raw_a[8:0],   raw_a[31:27]));
            chs[1] = s_direct(tex_e5_half(raw_a[17:9],  raw_a[31:27]));
            chs[2] = s_direct(tex_e5_half(raw_a[26:18], raw_a[31:27]));
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R8SN): begin
            chs[0].src = SRC_RATIO;  chr[0] = r_val(tex_snorm8_step1(b[0]));
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RG8SN): begin
            chs[0].src = SRC_RATIO;  chr[0] = r_val(tex_snorm8_step1(b[0]));
            chs[1].src = SRC_RATIO;  chr[1] = r_val(tex_snorm8_step1(b[1]));
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBA8SN): begin
            for (integer c = 0; c < 4; ++c) begin
                chs[c].src = SRC_RATIO;  chr[c] = r_val(tex_snorm8_step1(b[c]));
            end
        end
        // sRGB: R, G, B linearised, alpha linear (or 1)
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGB8): begin
            chs[0] = s_byte(SRC_SRGB, b[2]);  chs[1] = s_byte(SRC_SRGB, b[1]);  chs[2] = s_byte(SRC_SRGB, b[0]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGB8A8),
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SBGRA8): begin
            chs[0] = s_byte(SRC_SRGB, b[2]);  chs[1] = s_byte(SRC_SRGB, b[1]);  chs[2] = s_byte(SRC_SRGB, b[0]);
            chs[3] = s_byte(SRC_UNORM, b[3]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGBA8): begin
            chs[0] = s_byte(SRC_SRGB, b[0]);  chs[1] = s_byte(SRC_SRGB, b[1]);  chs[2] = s_byte(SRC_SRGB, b[2]);
            chs[3] = s_byte(SRC_UNORM, b[3]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGBX8): begin
            chs[0] = s_byte(SRC_SRGB, b[0]);  chs[1] = s_byte(SRC_SRGB, b[1]);  chs[2] = s_byte(SRC_SRGB, b[2]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SBGRX8): begin
            chs[0] = s_byte(SRC_SRGB, b[2]);  chs[1] = s_byte(SRC_SRGB, b[1]);  chs[2] = s_byte(SRC_SRGB, b[0]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1_SRGB),
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1A_SRGB),
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC2_SRGB),
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC3_SRGB): begin
            chs[0] = s_bc(SRC_SRGB, BC_13, 2'd0);  chs[1] = s_bc(SRC_SRGB, BC_13, 2'd1);
            chs[2] = s_bc(SRC_SRGB, BC_13, 2'd2);  chs[3] = s_bc(SRC_UNORM, BC_13, 2'd3);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC7_SRGB): begin
            chs[0] = s_bc(SRC_SRGB, BC_7, 2'd0);   chs[1] = s_bc(SRC_SRGB, BC_7, 2'd1);
            chs[2] = s_bc(SRC_SRGB, BC_7, 2'd2);   chs[3] = s_bc(SRC_UNORM, BC_7, 2'd3);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6UF),
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6SF): begin
            chs[0] = s_bc(SRC_DIRECT, BC_6, 2'd0); chs[1] = s_bc(SRC_DIRECT, BC_6, 2'd1);
            chs[2] = s_bc(SRC_DIRECT, BC_6, 2'd2);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC4),
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC4SN): begin
            chs[0].src = SRC_RATIO;  chr[0] = r_bc4(tex_bc4_step1a(block_a[63:0], sub_a, bc_sign));
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC5),
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC5SN): begin
            chs[0].src = SRC_RATIO;  chr[0] = r_bc4(tex_bc4_step1a(block_a[63:0], sub_a, bc_sign));
            chs[1].src = SRC_RATIO;  chr[1] = r_bc4(tex_bc4_step1a(block_a[127:64], sub_a, bc_sign));
        end
        default:;
        endcase
    end

    // the half slots: (R,G) or (B,A) by the pair bit, or all four
    slot_t [NH-1:0] slot_b;
    rat0_t [NH-1:0] rat_b;
    for (genvar h = 0; h < NH; ++h) begin : g_slot1
        if (NH == 4) begin : g_all
            assign slot_b[h] = chs[h];
            assign rat_b[h]  = chr[h];
        end else begin : g_pair
            assign slot_b[h] = pair_a ? chs[h + 2] : chs[h];
            assign rat_b[h]  = pair_a ? chr[h + 2] : chr[h];
        end
    end
    if (NH == 4) begin : g_nopair
        `UNUSED_VAR (pair_a)
    end

    wire is_blk = tex_fmt_block(fmt_a);
    wire is_bc7 = (fmt_a == TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC7));

    // cut B (deep decoders): before the ramp sums
    localparam SB_W = 4 + 32 + $bits(tex_bc_ext_t) + NH * ($bits(slot_t) + $bits(rat0_t));
    wire [SIDE_W-1:0] side_1;
    wire is_wide_1, is_bc13_1, is_blk_1, is_bc7_1;
    wire [31:0] plain_1;
    tex_bc_ext_t col_x1;
    slot_t [NH-1:0] slot_1;
    rat0_t [NH-1:0] rat_1b;
    VX_pipe_register #(
        .DATAW  (SIDE_W + SB_W),
        .RESETW (1),
        .DEPTH  (CUTS >= 5 ? 1 : 0)
    ) cut_b (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({side_a, is_wide,   is_bc13,   is_blk,   is_bc7,   plain,   col_x,  slot_b, rat_b}),
        .data_out ({side_1, is_wide_1, is_bc13_1, is_blk_1, is_bc7_1, plain_1, col_x1, slot_1, rat_1b})
    );

    // step 1c: the ramp sums, then (after cut B2) BC4's ratio
    typedef struct packed {
        logic         bc4;
        tex_bc4_sum_t s;
        tex_ratio1_t  r;
    } rats_t;
    tex_bc_col_t col_1s;
    assign col_1s = tex_bc_col_step1b(col_x1);
    rats_t [NH-1:0] rat_1s;
    for (genvar h = 0; h < NH; ++h) begin : g_step1c
        assign rat_1s[h] = rats_t'{rat_1b[h].bc4, tex_bc4_sum(rat_1b[h].x), rat_1b[h].r};
    end

    // cut B2 (deep decoders): BC4's ramp sum before its ratio
    localparam SB2_W = 4 + 32 + $bits(tex_bc_col_t) + NH * ($bits(slot_t) + $bits(rats_t));
    wire [SIDE_W-1:0] side_1c;
    wire is_wide_1c, is_bc13_1c, is_blk_1c, is_bc7_1c;
    wire [31:0] plain_1c;
    tex_bc_col_t col_1;
    slot_t [NH-1:0] slot_1c;
    rats_t [NH-1:0] rat_1c;
    VX_pipe_register #(
        .DATAW  (SIDE_W + SB2_W),
        .RESETW (1),
        .DEPTH  (CUTS >= 6 ? 1 : 0)
    ) cut_b2 (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({side_1,  is_wide_1,  is_bc13_1,  is_blk_1,  is_bc7_1,  plain_1,  col_1s, slot_1,  rat_1s}),
        .data_out ({side_1c, is_wide_1c, is_bc13_1c, is_blk_1c, is_bc7_1c, plain_1c, col_1,  slot_1c, rat_1c})
    );

    tex_ratio1_t [NH-1:0] rat_1;
    for (genvar h = 0; h < NH; ++h) begin : g_step1d
        assign rat_1[h] = rat_1c[h].bc4 ? tex_bc4_ratio(rat_1c[h].s) : rat_1c[h].r;
    end

    // ---- cuts and steps 2, 3 -------------------------------------------------

    localparam S1_W = 4 + 32 + $bits(tex_bc_col_t) + NH * ($bits(slot_t) + $bits(tex_ratio1_t));
    localparam S2_W = 4 + 32 + $bits(tex_bc_col_t) + NH * ($bits(slot_t) + $bits(tex_ratio2_t));
    wire [SIDE_W-1:0] side_2, side_3;
    wire is_wide_2, is_bc13_2, is_blk_2, is_bc7_2, is_wide_3, is_bc13_3, is_blk_3, is_bc7_3;
    wire [31:0] plain_2, plain_3;
    tex_bc_col_t col_2, col_3;
    slot_t [NH-1:0] slot_2, slot_3;
    tex_ratio1_t [NH-1:0] rat_2a;
    tex_ratio2_t [NH-1:0] rat_2, rat_3;

    VX_pipe_register #(
        .DATAW  (SIDE_W + S1_W),
        .RESETW (1),
        .DEPTH  (CUTS >= 2 ? 1 : 0)
    ) cut1 (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({side_1c, is_wide_1c, is_bc13_1c, is_blk_1c, is_bc7_1c, plain_1c, col_1, slot_1c, rat_1}),
        .data_out ({side_2,  is_wide_2, is_bc13_2, is_blk_2, is_bc7_2, plain_2, col_2, slot_2, rat_2a})
    );

    for (genvar h = 0; h < NH; ++h) begin : g_step2
        assign rat_2[h] = tex_ratio_step2(rat_2a[h]);
    end

    VX_pipe_register #(
        .DATAW  (SIDE_W + S2_W),
        .RESETW (1),
        .DEPTH  (CUTS >= 1 ? 1 : 0)
    ) cut2 (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({side_2, is_wide_2, is_bc13_2, is_blk_2, is_bc7_2, plain_2, col_2, slot_2, rat_2}),
        .data_out ({side_3, is_wide_3, is_bc13_3, is_blk_3, is_bc7_3, plain_3, col_3, slot_3, rat_3})
    );

    // step 3a: the reciprocal products
    tex_bc_q_t bcq_3;
    assign bcq_3 = tex_bc_col_step3a(col_3);
    tex_ratio3_t [NH-1:0] rq_3;
    for (genvar h = 0; h < NH; ++h) begin : g_step3a
        assign rq_3[h] = tex_ratio_step3a(rat_3[h]);
    end

    // cut C (deep decoders): after the products
    localparam SC_W = 3 + 32 + $bits(tex_bc_q_t) + NH * ($bits(slot_t) + $bits(tex_ratio3_t));
    wire [SIDE_W-1:0] side_3c;
    wire is_wide_3c, is_bc7_3c, is_bc13blk_3c;
    wire [31:0] plain_3c;
    tex_bc_q_t bcq_3c;
    slot_t [NH-1:0] slot_3c;
    tex_ratio3_t [NH-1:0] rq_3c;
    VX_pipe_register #(
        .DATAW  (SIDE_W + SC_W),
        .RESETW (1),
        .DEPTH  (CUTS >= 4 ? 1 : 0)
    ) cut_c (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({side_3,  is_wide_3,  is_bc7_3,  is_blk_3 && is_bc13_3, plain_3,  bcq_3,  slot_3,  rq_3}),
        .data_out ({side_3c, is_wide_3c, is_bc7_3c, is_bc13blk_3c,         plain_3c, bcq_3c, slot_3c, rq_3c})
    );

    // step 3b: the divisions resolved; a BC1-BC3 byte picked
    wire [31:0] bc_rgba8 = tex_bc_col_step3b(bcq_3c);
    wire [31:0] bc_argb8 = {bc_rgba8[31:24], bc_rgba8[7:0], bc_rgba8[15:8], bc_rgba8[23:16]};
    slot_t [NH-1:0] slot_3r;
    for (genvar h = 0; h < NH; ++h) begin : g_step3
        always @(*) begin
            slot_3r[h] = slot_3c[h];
            if (slot_3c[h].src == SRC_RATIO) begin
                slot_3r[h].src = SRC_DIRECT;
                slot_3r[h].val = tex_ratio_step3b(rq_3c[h]);
            end else if (slot_3c[h].bc == BC_13) begin
                slot_3r[h].val = 16'(bc_rgba8[8 * slot_3c[h].ch +: 8]);
                slot_3r[h].bc  = BC_NONE;
            end
        end
    end
    wire [31:0] narrow_3 = is_bc13blk_3c ? bc_argb8 : plain_3c;

    // the steps 1-3 result, delayed to the BPTC decoders'
    wire [SIDE_W-1:0] side_4;
    wire is_wide_4, is_bc7_4;
    wire [31:0] narrow_4;
    slot_t [NH-1:0] slot_4;

    VX_pipe_register #(
        .DATAW  (SIDE_W + 2 + 32 + NH * $bits(slot_t)),
        .RESETW (1),
        .DEPTH  (ALIGN)
    ) align_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({side_3c, is_wide_3c, is_bc7_3c, narrow_3, slot_3r}),
        .data_out ({side_4, is_wide_4, is_bc7_4, narrow_4, slot_4})
    );
    `UNUSED_VAR ({is_bc13_3, is_blk_2, is_bc13_2})

    // ---- BC7, BC6H ------------------------------------------------------------

    wire [31:0] bc7_rgba;
    wire [47:0] bc6_rgb;
`ifdef VX_CFG_TEX_FMT_BPTC_ENABLE
    wire bc6_sign = (format == TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6SF));
    wire [31:0] bc7_rgba_d;
    wire [47:0] bc6_rgb_d;
    VX_tex_bc7_dec #(
        .LATENCY (BC7_LAT)
    ) bc7_dec (
        .clk    (clk),
        .enable (enable),
        .blk    (data),
        .t      (sub),
        .rgba   (bc7_rgba_d)
    );
    VX_tex_bc6_dec #(
        .LATENCY (BC6_LAT)
    ) bc6_dec (
        .clk    (clk),
        .enable (enable),
        .blk    (data),
        .t      (sub),
        .sign   (bc6_sign),
        .rgb    (bc6_rgb_d)
    );
    VX_pipe_register #(
        .DATAW (32),
        .DEPTH (ALL_CUTS - BC7_LAT)
    ) bc7_align (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  (bc7_rgba_d),
        .data_out (bc7_rgba)
    );
    VX_pipe_register #(
        .DATAW (48),
        .DEPTH (ALL_CUTS - BC6_LAT)
    ) bc6_align (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  (bc6_rgb_d),
        .data_out (bc6_rgb)
    );
`else
    `UNUSED_PARAM (BC7_LAT)
    `UNUSED_PARAM (BC6_LAT)
    assign bc7_rgba = '0;
    assign bc6_rgb  = '0;
`endif

    // ---- step 4: the byte tables and the assembly ------------------------------
    // The sRGB and unorm8 tables (256 x 16 each, per half slot) are ROMs read
    // into the output register (block RAM on an FPGA); the value each half
    // takes otherwise, and which, ride the output register beside them.

    function automatic logic [256*16-1:0] srgb_rom_init();
        logic [256*16-1:0] r;
        for (integer i = 0; i < 256; ++i) begin
            r[i * 16 +: 16] = tex_srgb8_half(8'(i));
        end
        return r;
    endfunction
    function automatic logic [256*16-1:0] unorm_rom_init();
        logic [256*16-1:0] r;
        for (integer i = 0; i < 256; ++i) begin
            r[i * 16 +: 16] = tex_unorm8_half(8'(i));
        end
        return r;
    endfunction
    localparam logic [256*16-1:0] SRGB_ROM  = srgb_rom_init();
    localparam logic [256*16-1:0] UNORM_ROM = unorm_rom_init();

    wire [31:0] bc7_argb8 = {bc7_rgba[31:24], bc7_rgba[7:0], bc7_rgba[15:8], bc7_rgba[23:16]};
    wire [31:0] narrow = is_bc7_4 ? bc7_argb8 : narrow_4;
    wire [NH-1:0][15:0] other;
    wire [NH-1:0][1:0]  src;
    wire [NH-1:0][15:0] srgb_q, unorm_q;
    for (genvar h = 0; h < NH; ++h) begin : g_step4
        wire [7:0] byte_v = (slot_4[h].bc == BC_7) ? bc7_rgba[8 * slot_4[h].ch +: 8] : slot_4[h].val[7:0];
        assign other[h] = (slot_4[h].bc == BC_6) ? bc6_rgb[16 * slot_4[h].ch +: 16] : slot_4[h].val;
        assign src[h]   = is_wide_4 ? slot_4[h].src : SRC_DIRECT;
        VX_rom #(
            .DATAW     (16),
            .SIZE      (256),
            .OUT_REG   (1),
            .INIT_DATA (SRGB_ROM)
        ) srgb_rom (
            .clk   (clk),
            .read  (enable),
            .addr  (byte_v),
            .rdata (srgb_q[h])
        );
        VX_rom #(
            .DATAW     (16),
            .SIZE      (256),
            .OUT_REG   (1),
            .INIT_DATA (UNORM_ROM)
        ) unorm_rom (
            .clk   (clk),
            .read  (enable),
            .addr  (byte_v),
            .rdata (unorm_q[h])
        );
    end

    wire [OUT_W-1:0] fixed = is_wide_4 ? OUT_W'(other) : OUT_W'(narrow);
    wire [NH-1:0][1:0] src_o;
    wire [OUT_W-1:0] fixed_o;
    VX_pipe_register #(
        .DATAW  (SIDE_W + NH * 2 + OUT_W),
        .RESETW (1)
    ) out_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({side_4,   src,   fixed}),
        .data_out ({side_out, src_o, fixed_o})
    );
    for (genvar h = 0; h < NH; ++h) begin : g_out
        assign texel[16 * h +: 16] = (src_o[h] == SRC_SRGB)  ? srgb_q[h]
                                   : (src_o[h] == SRC_UNORM) ? unorm_q[h] : fixed_o[16 * h +: 16];
    end

endmodule

`endif // VX_CFG_EXT_TEX_FMT_ENABLE
