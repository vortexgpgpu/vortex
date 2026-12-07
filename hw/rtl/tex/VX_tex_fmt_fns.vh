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

// TEX format extension: the decode steps of the decoder at the tcache
// response (VX_tex_decode), included in VX_tex_pkg. hw/unittest/tex_bc15 and
// tex_decode check each against the reference decode, bit for bit.

`ifndef VX_TEX_FMT_FNS_VH
`define VX_TEX_FMT_FNS_VH

// x * k for a 3-bit k as shifts and adds: the ramp weights are 0..7, and a
// small product stays in logic (an FPGA would otherwise spend a slow DSP on it)
function automatic logic [12:0] tex_mul3(input logic [12:0] x, input logic [2:0] k);
    return (k[0] ? x : 13'd0) + (k[1] ? 13'(x << 1) : 13'd0) + (k[2] ? 13'(x << 2) : 13'd0);
endfunction

// ---- BC1-BC3 colour and alpha ---------------------------------------------
// Step 1 picks the texel's index and endpoints and forms the ramp sums; step 3
// divides (by 3, 5, 7 as 16-bit reciprocal products, exact for the sums'
// range) and truncates.

localparam TEX_BC_OP_DIRECT = 2'd0, TEX_BC_OP_DIV3 = 2'd1, TEX_BC_OP_HALF = 2'd2, TEX_BC_OP_ZERO = 2'd3;
localparam TEX_BC_AOP_DIRECT = 2'd0, TEX_BC_AOP_DIV7 = 2'd1, TEX_BC_AOP_DIV5 = 2'd2;
// the block layout: 0 BC1, 1 BC1A, 2 BC2, 3 BC3, 4 not BC1-BC3
localparam TEX_BC_KIND_BC1 = 3'd0, TEX_BC_KIND_BC1A = 3'd1, TEX_BC_KIND_BC2 = 3'd2,
           TEX_BC_KIND_BC3 = 3'd3, TEX_BC_KIND_NONE = 3'd4;

typedef struct packed {
    logic [9:0] s;
    logic [1:0] op;
} tex_bc_chan_t;

typedef struct packed {
    tex_bc_chan_t [2:0] ch;
    logic [7:0]  ca;        // alpha when it needs no division
    logic        a_bc3;
    logic [10:0] as;
    logic [1:0]  aop;
} tex_bc_col_t;

function automatic logic [2:0] tex_bc_kind(input logic [TEX_FORMAT_BITS-1:0] f);
    case (f)
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1_SRGB):  return TEX_BC_KIND_BC1;
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1A),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1A_SRGB): return TEX_BC_KIND_BC1A;
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC2),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC2_SRGB):  return TEX_BC_KIND_BC2;
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC3),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC3_SRGB):  return TEX_BC_KIND_BC3;
    default:                                    return TEX_BC_KIND_NONE;
    endcase
endfunction

// step 1a: the texel's index and endpoints, picked from the block; step 1b:
// the ramp sums (two steps, so a deep decoder can cut between them)
typedef struct packed {
    logic             punch;
    logic             gt;
    logic [1:0]       ci;
    logic [2:0][7:0]  e0;
    logic [2:0][7:0]  e1;
    logic [7:0]       ca;
    logic [7:0]       a0;
    logic [7:0]       a1;
    logic [2:0]       ai;
    logic             agt;      // a0 > a1 (the 8-entry alpha ramp), taken in step 1a
    logic             a_bc3;
} tex_bc_ext_t;

function automatic tex_bc_ext_t tex_bc_col_step1a(input logic [2:0] kind, input logic [127:0] b, input logic [3:0] t);
    logic [63:0] cb;
    logic [15:0] c0, c1;
    tex_bc_ext_t x;
    x.punch = (kind == TEX_BC_KIND_BC1) || (kind == TEX_BC_KIND_BC1A);
    cb = x.punch ? b[63:0] : b[127:64];
    c0 = cb[15:0];
    c1 = cb[31:16];
    x.ci = cb[32 + 2 * t +: 2];
    x.gt = (c0 > c1);
    x.e0[0] = {c0[15:11], c0[15:13]}; x.e0[1] = {c0[10:5], c0[10:9]}; x.e0[2] = {c0[4:0], c0[4:2]};
    x.e1[0] = {c1[15:11], c1[15:13]}; x.e1[1] = {c1[10:5], c1[10:9]}; x.e1[2] = {c1[4:0], c1[4:2]};
    x.ca = (kind == TEX_BC_KIND_BC1A && ~x.gt && x.ci == 2'd3) ? 8'd0
         : (kind == TEX_BC_KIND_BC2) ? {2{b[4 * t +: 4]}} : 8'hff;
    x.a0 = b[7:0];
    x.a1 = b[15:8];
    x.ai = b[16 + 3 * t +: 3];
    x.agt = (b[7:0] > b[15:8]);
    x.a_bc3 = (kind == TEX_BC_KIND_BC3);
    return x;
endfunction

function automatic tex_bc_col_t tex_bc_col_step1b(input tex_bc_ext_t x);
    tex_bc_col_t c;
    c = '0;
    for (integer k = 0; k < 3; ++k) begin
        if (x.ci == 2'd0) begin
            c.ch[k].s = 10'(x.e0[k]);  c.ch[k].op = TEX_BC_OP_DIRECT;
        end else if (x.ci == 2'd1) begin
            c.ch[k].s = 10'(x.e1[k]);  c.ch[k].op = TEX_BC_OP_DIRECT;
        end else if (~x.punch || x.gt) begin
            c.ch[k].s  = (x.ci == 2'd2) ? (10'(2 * x.e0[k]) + 10'(x.e1[k])) : (10'(x.e0[k]) + 10'(2 * x.e1[k]));
            c.ch[k].op = TEX_BC_OP_DIV3;
        end else if (x.ci == 2'd2) begin
            c.ch[k].s = 10'(x.e0[k]) + 10'(x.e1[k]);  c.ch[k].op = TEX_BC_OP_HALF;
        end else begin
            c.ch[k].s = '0;  c.ch[k].op = TEX_BC_OP_ZERO;
        end
    end
    c.ca = x.ca;
    c.a_bc3 = x.a_bc3;
    if (x.ai == 3'd0) begin
        c.as = 11'(x.a0);  c.aop = TEX_BC_AOP_DIRECT;
    end else if (x.ai == 3'd1) begin
        c.as = 11'(x.a1);  c.aop = TEX_BC_AOP_DIRECT;
    end else if (x.agt) begin
        c.as = 11'(tex_mul3(13'(x.a0), 3'(8 - x.ai)) + tex_mul3(13'(x.a1), 3'(x.ai - 1)));  c.aop = TEX_BC_AOP_DIV7;
    end else if (x.ai == 3'd6) begin
        c.as = 11'd0;  c.aop = TEX_BC_AOP_DIRECT;
    end else if (x.ai == 3'd7) begin
        c.as = 11'd255;  c.aop = TEX_BC_AOP_DIRECT;
    end else begin
        c.as = 11'(tex_mul3(13'(x.a0), 3'(6 - x.ai)) + tex_mul3(13'(x.a1), 3'(x.ai - 1)));  c.aop = TEX_BC_AOP_DIV5;
    end
    return c;
endfunction

function automatic tex_bc_col_t tex_bc_col_step1(input logic [2:0] kind, input logic [127:0] b, input logic [3:0] t);
    return tex_bc_col_step1b(tex_bc_col_step1a(kind, b, t));
endfunction

// step 3a: every candidate quotient (the reciprocal products); step 3b: the
// one each channel takes
typedef struct packed {
    logic [2:0][7:0] q;       // the channel's DIV3 quotient
    logic [2:0][7:0] v;       // or its value without a division
    logic [2:0]      div;
    logic [7:0]      a;       // alpha
} tex_bc_q_t;

function automatic tex_bc_q_t tex_bc_col_step3a(input tex_bc_col_t c);
    tex_bc_q_t r = '0;
    for (integer k = 0; k < 3; ++k) begin
        r.q[k]   = 8'((26'(c.ch[k].s) * 26'd21846) >> 16);
        r.div[k] = (c.ch[k].op == TEX_BC_OP_DIV3);
        case (c.ch[k].op)
        TEX_BC_OP_DIRECT: r.v[k] = c.ch[k].s[7:0];
        TEX_BC_OP_HALF:   r.v[k] = c.ch[k].s[8:1];
        default:          r.v[k] = 8'd0;
        endcase
    end
    if (c.a_bc3) begin
        case (c.aop)
        TEX_BC_AOP_DIV7: r.a = 8'((27'(c.as) * 27'd9363) >> 16);
        TEX_BC_AOP_DIV5: r.a = 8'((27'(c.as) * 27'd13108) >> 16);
        default:         r.a = c.as[7:0];
        endcase
    end else begin
        r.a = c.ca;
    end
    return r;
endfunction

// the texel as R | G << 8 | B << 16 | A << 24
function automatic logic [31:0] tex_bc_col_step3b(input tex_bc_q_t r);
    logic [31:0] o;
    for (integer k = 0; k < 3; ++k) begin
        o[8 * k +: 8] = r.div[k] ? r.q[k] : r.v[k];
    end
    o[31:24] = r.a;
    return o;
endfunction

function automatic logic [31:0] tex_bc_col_step3(input tex_bc_col_t c);
    return tex_bc_col_step3b(tex_bc_col_step3a(c));
endfunction

// ---- ratios to a half: BC4/BC5's ramp, snorm8 -----------------------------
// n / d with d one of 255, 127 and their multiples by 7 and 5 (all odd), 0 < n
// <= d: n normalised to n' in [2^10, 2^11) (step 2), then n' * ceil(2^34 / d')
// >> 22 with d' = d normalised the same way, which is floor(n' * 2^12 / d')
// exactly for every n' and the six d' (step 3). d is odd, so n / d for n < d has
// bits below any precision: the sticky bit is 1, rounding to nearest takes the
// round bit alone, and n == d is exactly 1.

typedef struct packed {
    logic        neg;
    logic [10:0] n;
    logic [2:0]  dc;        // 0: 255, 1: 127, 2: 1785, 3: 889, 4: 1275, 5: 635
    logic        eqd;       // n == d
    logic        special;   // the value is sval
    logic [15:0] sval;
} tex_ratio1_t;

typedef struct packed {
    logic        neg;
    logic [10:0] nn;
    logic [3:0]  s;
    logic [2:0]  dc;
    logic        eqd;
    logic        special;
    logic [15:0] sval;
} tex_ratio2_t;

// BC4's ramp: 64 bits, texel t, unsigned or snorm8 (-128 as -127); step 1a
// picks the endpoints and index, step 1b forms the ramp sum
typedef struct packed {
    logic signed [8:0] e0;
    logic signed [8:0] e1;
    logic [2:0]        i;
    logic              gt;      // e0 > e1 (the 8-entry ramp), taken in step 1a
    logic              sign;
} tex_bc4_ext_t;

function automatic tex_bc4_ext_t tex_bc4_step1a(input logic [63:0] b, input logic [3:0] t, input logic sign);
    tex_bc4_ext_t x;
    logic signed [8:0] e0, e1;
    if (sign) begin
        e0 = ($signed(b[7:0]) < -8'sd127) ? -9'sd127 : 9'($signed(b[7:0]));
        e1 = ($signed(b[15:8]) < -8'sd127) ? -9'sd127 : 9'($signed(b[15:8]));
    end else begin
        e0 = 9'(b[7:0]);
        e1 = 9'(b[15:8]);
    end
    x.e0 = e0;
    x.e1 = e1;
    x.i = b[16 + 3 * t +: 3];
    x.gt = (e0 > e1);
    x.sign = sign;
    return x;
endfunction

// step 1b in two parts, so a deep decoder can cut between them: the ramp sum
// (tex_bc4_sum), then its sign, magnitude and compare (tex_bc4_ratio)
typedef struct packed {
    logic signed [12:0] num;
    logic [2:0]         dc;
    logic               special;
    logic [15:0]        sval;
} tex_bc4_sum_t;

function automatic tex_bc4_sum_t tex_bc4_sum(input tex_bc4_ext_t x);
    tex_bc4_sum_t o;
    o = '0;
    if (x.i == 3'd0) begin
        o.num = 13'(x.e0);
        o.dc = x.sign ? 3'd1 : 3'd0;
    end else if (x.i == 3'd1) begin
        o.num = 13'(x.e1);
        o.dc = x.sign ? 3'd1 : 3'd0;
    end else if (x.gt) begin
        o.num = $signed(tex_mul3(13'(x.e0), 3'(8 - x.i)) + tex_mul3(13'(x.e1), 3'(x.i - 1)));
        o.dc = x.sign ? 3'd3 : 3'd2;
    end else begin
        o.num = $signed(tex_mul3(13'(x.e0), 3'(6 - x.i)) + tex_mul3(13'(x.e1), 3'(x.i - 1)));
        o.dc = x.sign ? 3'd5 : 3'd4;
        if (x.i == 3'd6) begin
            o.special = 1'b1;
            o.sval = x.sign ? 16'hbc00 : 16'h0000;
        end else if (x.i == 3'd7) begin
            o.special = 1'b1;
            o.sval = 16'h3c00;
        end
    end
    return o;
endfunction

function automatic tex_ratio1_t tex_bc4_ratio(input tex_bc4_sum_t s);
    logic [10:0] d;
    tex_ratio1_t r;
    r = '0;
    r.special = s.special;
    r.sval = s.sval;
    case (s.dc)
    3'd0: d = 11'd255;
    3'd1: d = 11'd127;
    3'd2: d = 11'd1785;
    3'd3: d = 11'd889;
    3'd4: d = 11'd1275;
    default: d = 11'd635;
    endcase
    r.neg = s.num[12];
    r.n   = 11'(r.neg ? -s.num : s.num);
    r.dc  = s.dc;
    // |num| == d, compared on num itself (beside its negation, not after it)
    r.eqd = (s.num == $signed({2'b00, d})) || (s.num == -$signed({2'b00, d}));
    if (s.num == 0 && ~s.special) begin
        r.special = 1'b1;
        r.sval = 16'h0000;
    end
    return r;
endfunction

function automatic tex_ratio1_t tex_bc4_step1b(input tex_bc4_ext_t x);
    return tex_bc4_ratio(tex_bc4_sum(x));
endfunction

function automatic tex_ratio1_t tex_bc4_step1(input logic [63:0] b, input logic [3:0] t, input logic sign);
    return tex_bc4_step1b(tex_bc4_step1a(b, t, sign));
endfunction

// snorm8: max(c / 127, -1)
function automatic tex_ratio1_t tex_snorm8_step1(input logic [7:0] c);
    tex_ratio1_t r;
    logic [7:0] m;
    m = c[7] ? ((c == 8'h80) ? 8'd127 : 8'(-c)) : c;
    r.neg = c[7];
    r.n   = 11'(m);
    r.dc  = 3'd1;
    r.eqd = (m == 8'd127);
    r.special = (c == 8'd0);
    r.sval = 16'h0000;
    return r;
endfunction

function automatic tex_ratio1_t tex_ratio_const(input logic [15:0] v);
    tex_ratio1_t r;
    r = '0;
    r.special = 1'b1;
    r.sval = v;
    return r;
endfunction

function automatic tex_ratio2_t tex_ratio_step2(input tex_ratio1_t r);
    tex_ratio2_t o;
    logic [3:0] s;
    s = 4'd10;
    for (integer k = 0; k < 11; ++k) begin
        if (r.n[k]) begin
            s = 4'(10 - k);
        end
    end
    o.neg = r.neg;
    o.nn  = r.n << s;
    o.s   = s;
    o.dc  = r.dc;
    o.eqd = r.eqd;
    o.special = r.special;
    o.sval = r.sval;
    return o;
endfunction

// step 3a: the reciprocal product; step 3b: the half's rounding and exponent
typedef struct packed {
    logic        neg;
    logic [12:0] q;         // floor(n' * 2^12 / d'), in [2^11, 2^13)
    logic [3:0]  t;
    logic [3:0]  s;
    logic        eqd;
    logic        special;
    logic [15:0] sval;
} tex_ratio3_t;

function automatic tex_ratio3_t tex_ratio_step3a(input tex_ratio2_t r);
    logic [24:0] m;
    tex_ratio3_t o = '0;
    case (r.dc)
    3'd0: begin m = 25'h1010102; o.t = 4'd2; end   // 255  -> 1020
    3'd1: begin m = 25'h1020409; o.t = 4'd3; end   // 127  -> 1016
    3'd2: begin m = 25'h092dc01; o.t = 4'd0; end   // 1785
    3'd3: begin m = 25'h0937005; o.t = 4'd1; end   // 889  -> 1778
    3'd4: begin m = 25'h0cd9a68; o.t = 4'd0; end   // 1275
    default: begin m = 25'h0ce69a1; o.t = 4'd1; end // 635 -> 1270
    endcase
    o.q       = 13'((36'(r.nn) * 36'(m)) >> 22);
    o.neg     = r.neg;
    o.s       = r.s;
    o.eqd     = r.eqd;
    o.special = r.special;
    o.sval    = r.sval;
    return o;
endfunction

function automatic logic [15:0] tex_ratio_step3b(input tex_ratio3_t r);
    logic [10:0] m11;
    logic        rb;
    logic [5:0]  e;
    logic [9:0]  mf;   // the rounded fraction
    logic        fc;   // its carry into the implicit one (m11[10])
    if (r.special) begin
        return r.sval;
    end
    if (r.eqd) begin
        return {r.neg, 15'h3c00};
    end
    if (r.q[12]) begin
        m11 = r.q[12:2];  rb = r.q[1];  e = 6'd15 + 6'(r.t) - 6'(r.s);
    end else begin
        m11 = r.q[11:1];  rb = r.q[0];  e = 6'd14 + 6'(r.t) - 6'(r.s);
    end
    {fc, mf} = 11'(m11[9:0]) + 11'(rb);
    if (m11[10] && fc) begin
        return {r.neg, 5'(e + 6'd1), 10'd0};
    end
    return {r.neg, e[4:0], mf};
endfunction

function automatic logic [15:0] tex_ratio_step3(input tex_ratio2_t r);
    return tex_ratio_step3b(tex_ratio_step3a(r));
endfunction

// ---- floats to halves ------------------------------------------------------

// a half, its NaNs quiet with no payload (sign kept)
function automatic logic [15:0] tex_half_canon(input logic [15:0] h);
    return ((h[14:10] == 5'h1f) && (h[9:0] != 0)) ? {h[15], 15'h7e00} : h;
endfunction

// an unsigned 11-bit float (5-bit exponent, 6-bit mantissa) as a half
function automatic logic [15:0] tex_f11_half(input logic [10:0] f);
    return ((f[10:6] == 5'h1f) && (f[5:0] != 0)) ? 16'h7e00 : {1'b0, f, 4'd0};
endfunction

// an unsigned 10-bit float (5-bit exponent, 5-bit mantissa) as a half
function automatic logic [15:0] tex_f10_half(input logic [9:0] f);
    return ((f[9:5] == 5'h1f) && (f[4:0] != 0)) ? 16'h7e00 : {1'b0, f, 5'd0};
endfunction

// RGB9E5: m * 2^(e - 24), 9-bit m, as a half (always exact)
function automatic logic [15:0] tex_e5_half(input logic [8:0] m, input logic [4:0] e);
    logic [3:0] p;
    logic [5:0] eh;
    logic [9:0] f;
    p = 4'd0;
    for (integer k = 0; k < 9; ++k) begin
        if (m[k]) begin
            p = 4'(k);
        end
    end
    if (m == 0) begin
        return 16'h0000;
    end
    eh = 6'(p) + 6'(e) - 6'd9;
    if (~eh[5] && (eh != 0)) begin
        f = 10'(19'(m) << (4'd10 - p));
        return {1'b0, eh[4:0], f};
    end
    return {6'd0, 10'(19'(m) << e)};   // subnormal: m * 2^e units of 2^-24
endfunction

`include "VX_tex_fmt_tables.vh"

`endif // VX_TEX_FMT_FNS_VH
