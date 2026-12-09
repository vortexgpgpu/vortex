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

// TEX format extension: the wide (half-float) filter. One lane's pass per
// cycle per lane slot (NUM_SLOTS), pipelined, bit for bit as the reference
// filter:
//  - per channel and level, each tap that takes part (nonzero bilinear weight)
//    contributes its 11-bit significand times its 17-bit weight, shifted left
//    4 (guard bits), aligned to the largest tap exponent and truncated; the
//    four are summed;
//  - one level rounds the sum to a half (nearest even); two round each level
//    to a 16-bit significand, blend them by the level fraction (9-bit weights,
//    4 guard bits, truncated) and round the blend to a half;
//  - a NaN among the taps that take part gives 0x7e00, an infinity that
//    infinity, both infinities 0x7e00; a tap of zero weight has no effect;
//  - a point sample of one level returns its tap word unchanged.
// A pass filters one level (the datapath has one; VX_tex_core replays a
// mip-linear sample as two passes). Each slot returns, beside its result, its
// level word (lvl_out): with a level fraction, the level's 16-bit significand,
// exponent, sign and NaN/infinity flags per channel, otherwise the result
// itself. The sampler keeps the first pass's level words in its hold RAM; the
// second pass (`second`) reads them back as it reaches step 3b (the sideband
// there, side_3b, addresses a registered read) and they arrive on `held` with
// the register after step 3b, where the blend (step 4a) takes them: a pair's
// first pass need only be that far ahead of its second. The held level is the
// other one (`level` names this pass's).
// Nine steps: (1) weights, tap fields, the level's largest exponent; (2a)
// products (2p), alignment and signs (2q); (2b) the level sum; (3a) its
// magnitude normalised; (3b) a one-level result and the level rounded to 16
// bits; (4a) the level blend's products; (4b) their alignment and sum; (5a) its
// magnitude normalised; (5b) its rounding. STAGES (5..10) registers, the last
// after step 5b, the others at the boundaries CUTS picks (10 also cuts inside
// 2a, after the products, for targets with slow multipliers such as FPGAs).
module VX_tex_wide import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter NUM_SLOTS = 1,
    parameter NCH       = 2,
    parameter SIDE_W    = 1,    // sideband; its top bit is reset (valid)
    parameter STAGES    = 5,
    // a level word: per channel the 16-bit significand, the exponent, the sign
    // and the NaN / +inf / -inf flags
    parameter LVL_W     = NCH * (16 + 9 + 1 + 3)
) (
    input wire                      clk,
    input wire                      reset,
    input wire                      enable,

    input wire [SIDE_W-1:0]         side_in,
    input wire [NUM_SLOTS-1:0][3:0][NCH*16-1:0] taps,
    input wire [NUM_SLOTS-1:0][1:0][`TEX_BLEND_FRAC-1:0] blends,
    input wire [NUM_SLOTS-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] lodfrac,
    input wire [NUM_SLOTS-1:0]      bilinear,
    // this pass's level (0: the lower one) and whether it blends with `held`
    input wire [NUM_SLOTS-1:0]      level,
    input wire [NUM_SLOTS-1:0]      second,
    // the other level's words, with the register after step 3b
    input wire [NUM_SLOTS-1:0][LVL_W-1:0] held,
    // the sideband entering that register (the held words' read address)
    output wire [SIDE_W-1:0]        side_3b,

    output wire [SIDE_W-1:0]        side_out,
    output wire [NUM_SLOTS-1:0][NCH*16-1:0] result,
    output wire [NUM_SLOTS-1:0][LVL_W-1:0] lvl_out
);
    `STATIC_ASSERT (`TEX_BLEND_FRAC == 8, ("the wide filter assumes 8-bit weights"))
    `STATIC_ASSERT (`VX_TEX_LOD_FRAC_BITS == 8, ("the wide filter assumes an 8-bit level fraction"))
    `STATIC_ASSERT (LVL_W == NCH * 29, ("invalid parameter"))

    `STATIC_ASSERT (STAGES >= 5 && STAGES <= 10, ("invalid parameter"))

    localparam SUM_W = 36;   // a level sum: four products < 2^32, signed
    localparam BL_W  = 31;   // the blend: two terms < 2^29, signed
    // the boundaries cut (bit k after step 1, 2a, 2b, 3a, 3b, 4a, 4b, 5a, 2p)
    localparam [8:0] CUTS = (STAGES == 5) ? 9'b001010101 : (STAGES == 6) ? 9'b001010111
                          : (STAGES == 7) ? 9'b001110111 : (STAGES == 8) ? 9'b011110111
                          : (STAGES == 9) ? 9'b011111111 : 9'b111111111;

    // ---- helpers ---------------------------------------------------------------

    // leading zeros of a 36-bit value (36 for 0)
    function automatic logic [5:0] clz36(input logic [35:0] a);
        logic [5:0] z;
        z = 6'd36;
        for (integer i = 0; i < 36; ++i) begin
            if (a[i]) begin
                z = 6'(35 - i);
            end
        end
        return z;
    endfunction

    // round a = |v| (a > 0) with value a * 2^k to 16 significant bits: the
    // significand in [2^15, 2^16) and its exponent x (TexRoundSig, bits = 16).
    // `an` is a normalised (msb to bit 35, lz leading zeros), so the round and
    // sticky bits sit at fixed places.
    function automatic void round_sig16(input logic [35:0] an, input logic [5:0] lz,
                                        input logic signed [8:0] k,
                                        output logic [15:0] m, output logic signed [8:0] x);
        logic [16:0] r;
        logic up;
        up = an[19] && ((an[18:0] != 0) || an[20]);
        r  = 17'(an[35:20]) + 17'(up);
        x  = k + 9'sd20 - 9'(lz);   // k + p - 15, p = 35 - lz
        if (r[16]) begin
            m = 16'h8000;
            x = x + 9'sd1;
        end else begin
            m = r[15:0];
        end
    endfunction

    // (neg ? -a : a) * 2^k as a half, nearest even; zero is +0 (TexFixedToHalf).
    // A normal result rounds the normalised value `an` (lz leading zeros) at
    // fixed places; a subnormal one (units of 2^-24) shifts a by -k - 24.
    function automatic logic [15:0] fixed_to_half(input logic neg, input logic [35:0] a,
                                                  input logic [35:0] an, input logic [5:0] lz,
                                                  input logic signed [8:0] k);
        logic [35:0] r, rmask;
        logic signed [9:0] e, sh;
        logic [9:0] rf;    // the rounded fraction
        logic       fc;    // its carry into the implicit one (an[35])
        logic up;
        if (a == 0) begin
            return 16'h0000;
        end
        e  = 10'sd50 - 10'(lz) + 10'(k);   // p + k + 15, p = 35 - lz
        if (e >= 1) begin
            up = an[24] && ((an[23:0] != 0) || an[25]);
            {fc, rf} = 11'(an[34:25]) + 11'(up);
            if (an[35] && fc) begin   // rounded up to the next power of two
                e = e + 10'sd1;
            end
            if (e >= 31) begin
                return {neg, 15'h7c00};
            end
            return {neg, e[4:0], rf};
        end
        sh = -10'(k) - 10'sd24;
        if (sh <= 0) begin
            r = a << 6'(-sh);   // -sh <= 18: the value is small
        end else if (sh >= 36) begin
            r = 36'd0;          // below half the least subnormal
        end else begin
            r     = a >> 6'(sh);
            rmask = (36'd1 << 6'(sh - 10'sd1)) - 36'd1;   // below the round bit
            up    = a[6'(sh - 10'sd1)] && (((a & rmask) != 0) || r[0]);
            r     = r + 36'(up);
        end
        return {neg, 15'(r[10:0])};   // rounding up to 0x400 is the least normal
    endfunction

    // ---- the pass's control and level words -----------------------------------

    typedef struct packed {
        logic                                        level;     // this pass's level
        logic                                        second;    // blends with the held level
    } ctl_t;

    typedef struct packed {
        logic [NCH-1:0]                              nan;
        logic [NCH-1:0]                              pinf;
        logic [NCH-1:0]                              ninf;
    } flags_t;

    // a level word (LVL_W bits); with no level fraction m holds the result
    typedef struct packed {
        logic [NCH-1:0][15:0]                        m;         // 0: the level sums to 0
        logic [NCH-1:0][8:0]                         x;
        logic [NCH-1:0]                              nl;
        flags_t                                      f;
    } lvl_t;

    function automatic logic [NCH-1:0][15:0] specials(input flags_t f);
        logic [NCH-1:0][15:0] o;
        for (integer c = 0; c < NCH; ++c) begin
            o[c] = (f.nan[c] || (f.pinf[c] && f.ninf[c])) ? 16'h7e00
                 : f.pinf[c] ? 16'h7c00 : f.ninf[c] ? 16'hfc00 : 16'h0000;
        end
        return o;
    endfunction

    // ---- stage 1: weights, tap fields, largest exponents --------------------

    typedef struct packed {
        ctl_t                                        ctl;
        logic                                        levels2;   // two levels blend
        logic                                        point;     // one level, point: the tap word
        logic [`VX_TEX_LOD_FRAC_BITS-1:0]            frac;
        logic [NCH*16-1:0]                           tap0;
        logic [3:0][16:0]                            w;
        logic [NCH-1:0][3:0][10:0]                   sig;
        logic [NCH-1:0][3:0][4:0]                    ex;
        logic [NCH-1:0][3:0]                         neg;
        logic [NCH-1:0][4:0]                         emax;
        flags_t                                      f;
    } s1_t;

    typedef struct packed {
        ctl_t                                        ctl;
        logic                                        levels2;
        logic                                        point;
        logic [`VX_TEX_LOD_FRAC_BITS-1:0]            frac;
        logic [NCH*16-1:0]                           tap0;
        logic [NCH-1:0][3:0][31:0]                   p;         // the products, << 4
        logic [NCH-1:0][3:0][4:0]                    d;         // their alignment
        logic [NCH-1:0][3:0]                         neg;
        logic [NCH-1:0][4:0]                         emax;
        flags_t                                      f;
    } s2p_t;

    typedef struct packed {
        ctl_t                                        ctl;
        logic                                        levels2;
        logic                                        point;
        logic [`VX_TEX_LOD_FRAC_BITS-1:0]            frac;
        logic [NCH*16-1:0]                           tap0;
        logic [NCH-1:0][3:0][SUM_W-1:0]              term;      // the aligned products, signed
        logic [NCH-1:0][4:0]                         emax;
        flags_t                                      f;
    } s2a_t;

    typedef struct packed {
        ctl_t                                        ctl;
        logic                                        levels2;
        logic                                        point;
        logic [`VX_TEX_LOD_FRAC_BITS-1:0]            frac;
        logic [NCH*16-1:0]                           tap0;
        logic [NCH-1:0][SUM_W-1:0]                   sum;
        logic [NCH-1:0][4:0]                         emax;
        flags_t                                      f;
    } s2_t;

    typedef struct packed {
        ctl_t                                        ctl;
        logic                                        levels2;
        logic                                        point;
        logic [`VX_TEX_LOD_FRAC_BITS-1:0]            frac;
        logic [NCH*16-1:0]                           tap0;
        logic [NCH-1:0]                              nl;        // the level sum is negative
        logic [NCH-1:0][SUM_W-1:0]                   a;         // its magnitude
        logic [NCH-1:0][SUM_W-1:0]                   an;        // normalised
        logic [NCH-1:0][5:0]                         lz;
        logic [NCH-1:0][4:0]                         emax;
        flags_t                                      f;
    } s3a_t;

    typedef struct packed {
        ctl_t                                        ctl;
        logic                                        levels2;
        logic                                        point;
        logic [`VX_TEX_LOD_FRAC_BITS-1:0]            frac;
        logic [NCH*16-1:0]                           tap0;
        logic [NCH-1:0][15:0]                        one;       // the one-level result
        lvl_t                                        cur;       // this level's word
    } s3_t;

    // from step 4a on: the blend, and what the output needs beside it
    typedef struct packed {
        ctl_t                                        ctl;
        logic [NCH*16-1:0]                           held_res;  // the held result (no fraction)
        lvl_t                                        cur;
        logic                                        levels2;
        logic                                        point;
        logic [NCH*16-1:0]                           tap0;
        logic [NCH-1:0][15:0]                        one;
        logic [NCH-1:0][15:0]                        special;   // 0: none
    } tail_t;

    typedef struct packed {
        tail_t                                       t;
        logic [NCH-1:0][1:0][28:0]                   q;         // the blend's products
        logic [NCH-1:0][1:0]                         mz;        // the level rounded to 0
        logic [NCH-1:0][1:0]                         nl;
        logic [NCH-1:0][1:0][5:0]                    sh;        // the alignment: bit 5 = 32 or more
        logic [NCH-1:0][8:0]                         xmax;
    } s4a_t;

    typedef struct packed {
        tail_t                                       t;
        logic [NCH-1:0][BL_W-1:0]                    v;
        logic [NCH-1:0][8:0]                         xmax;
    } s4_t;

    typedef struct packed {
        tail_t                                       t;
        logic [NCH-1:0]                              nv;
        logic [NCH-1:0][35:0]                        a;
        logic [NCH-1:0][35:0]                        an;
        logic [NCH-1:0][5:0]                         lz;
        logic [NCH-1:0][8:0]                         xmax;
    } s5a_t;

    function automatic logic [35:0] norm36(input logic [35:0] a, output logic [5:0] lz);
        lz = clz36(a);
        return a << lz;
    endfunction

    function automatic s1_t step1(input logic [3:0][NCH*16-1:0] t,
                                  input logic [1:0][7:0] bl,
                                  input logic [7:0] fr, input logic lin, input ctl_t ctl);
        s1_t o;
        logic [8:0] ua, ub, la, lb;
        logic [3:0] live;
        logic [15:0] h;
        logic [3:0][4:0] el;
        logic [4:0] e01, e23;
        o = '0;
        el = '0;
        o.ctl     = ctl;
        o.levels2 = (fr != 0);
        o.point   = ~lin && (fr == 0);
        o.frac    = fr;
        o.tap0    = t[0];
        la = 9'(bl[0]);  ua = 9'd256 - la;
        lb = 9'(bl[1]);  ub = 9'd256 - lb;
        // the pass's level takes part (with no fraction it is the only one)
        o.w[0] = lin ? 17'(ua * ub) : 17'd65536;
        o.w[1] = lin ? 17'(la * ub) : 17'd0;
        o.w[2] = lin ? 17'(ua * lb) : 17'd0;
        o.w[3] = lin ? 17'(la * lb) : 17'd0;
        // a weight is nonzero exactly when its fractions are (256 - x >= 1)
        live[0] = 1'b1;
        live[1] = lin && (la != 0);
        live[2] = lin && (lb != 0);
        live[3] = lin && (la != 0) && (lb != 0);
        for (integer c = 0; c < NCH; ++c) begin
            for (integer j = 0; j < 4; ++j) begin
                h = t[j][16 * c +: 16];
                o.sig[c][j] = (h[14:10] != 0) ? {1'b1, h[9:0]} : {1'b0, h[9:0]};
                o.ex[c][j]  = (h[14:10] != 0) ? h[14:10] : 5'd1;
                o.neg[c][j] = h[15];
                // a tap left out counts as exponent 1, the floor every tap has
                el[j] = live[j] ? o.ex[c][j] : 5'd1;
                if (live[j]) begin
                    if (h[14:10] == 5'h1f) begin
                        if (h[9:0] != 0) begin
                            o.f.nan[c]  = 1'b1;
                        end else if (h[15]) begin
                            o.f.ninf[c] = 1'b1;
                        end else begin
                            o.f.pinf[c] = 1'b1;
                        end
                    end
                end
            end
            // the largest exponent as a two-level tree (the four live taps'
            // compares in a chain were the wide filter's deepest path)
            e01 = (el[1] > el[0]) ? el[1] : el[0];
            e23 = (el[3] > el[2]) ? el[3] : el[2];
            o.emax[c] = (e23 > e01) ? e23 : e01;
        end
        return o;
    endfunction

    function automatic s2p_t step2p(input s1_t i);
        s2p_t o = '0;
        o.ctl     = i.ctl;
        o.levels2 = i.levels2;
        o.point   = i.point;
        o.frac    = i.frac;
        o.tap0    = i.tap0;
        o.emax    = i.emax;
        o.f       = i.f;
        for (integer c = 0; c < NCH; ++c) begin
            for (integer j = 0; j < 4; ++j) begin
                o.p[c][j]   = 32'((28'(i.sig[c][j]) * 28'(i.w[j])) << 4);
                o.d[c][j]   = i.emax[c] - i.ex[c][j];   // < 31
                o.neg[c][j] = i.neg[c][j];
            end
        end
        return o;
    endfunction

    function automatic s2a_t step2q(input s2p_t i);
        s2a_t o = '0;
        logic [31:0] a;
        o.ctl     = i.ctl;
        o.levels2 = i.levels2;
        o.point   = i.point;
        o.frac    = i.frac;
        o.tap0    = i.tap0;
        o.emax    = i.emax;
        o.f       = i.f;
        for (integer c = 0; c < NCH; ++c) begin
            for (integer j = 0; j < 4; ++j) begin
                a = i.p[c][j] >> i.d[c][j];
                o.term[c][j] = i.neg[c][j] ? -SUM_W'(a) : SUM_W'(a);
            end
        end
        return o;
    endfunction

    function automatic s2_t step2b(input s2a_t i);
        s2_t o = '0;
        o.ctl     = i.ctl;
        o.levels2 = i.levels2;
        o.point   = i.point;
        o.frac    = i.frac;
        o.tap0    = i.tap0;
        o.emax    = i.emax;
        o.f       = i.f;
        for (integer c = 0; c < NCH; ++c) begin
            o.sum[c] = (i.term[c][0] + i.term[c][1]) + (i.term[c][2] + i.term[c][3]);
        end
        return o;
    endfunction

    function automatic s3a_t step3a(input s2_t i);
        s3a_t o = '0;
        logic [5:0] lz;
        o.ctl     = i.ctl;
        o.levels2 = i.levels2;
        o.point   = i.point;
        o.frac    = i.frac;
        o.tap0    = i.tap0;
        o.emax    = i.emax;
        o.f       = i.f;
        for (integer c = 0; c < NCH; ++c) begin
            o.nl[c] = i.sum[c][SUM_W-1];
            o.a[c]  = o.nl[c] ? -i.sum[c] : i.sum[c];
            o.an[c] = norm36(o.a[c], lz);
            o.lz[c] = lz;
        end
        return o;
    endfunction

    function automatic s3_t step3b(input s3a_t i);
        s3_t o = '0;
        o.ctl     = i.ctl;
        o.levels2 = i.levels2;
        o.point   = i.point;
        o.frac    = i.frac;
        o.tap0    = i.tap0;
        o.cur.f   = i.f;
        o.cur.nl  = i.nl;
        for (integer c = 0; c < NCH; ++c) begin
            if (i.a[c] != 0) begin
                round_sig16(i.an[c], i.lz[c], 9'(i.emax[c]) - 9'sd45, o.cur.m[c], o.cur.x[c]);
            end else begin
                o.cur.m[c] = '0;
                o.cur.x[c] = '0;
            end
            o.one[c] = fixed_to_half(i.nl[c], i.a[c], i.an[c], i.lz[c], 9'(i.emax[c]) - 9'sd45);
        end
        return o;
    endfunction

    // the blend: the lower level weighs 256 - frac, the upper one frac; on a
    // second pass one of them is the held level, and the NaN/infinity flags
    // are both levels'
    function automatic s4a_t step4a(input s3_t i, input lvl_t hd);
        s4a_t o = '0;
        // the two levels' words without their flags (merged below)
        logic [NCH-1:0][15:0] lo_m, hi_m;
        logic [NCH-1:0][8:0]  lo_x, hi_x;
        logic [NCH-1:0]       lo_nl, hi_nl;
        logic                 lo_hd, hi_hd;
        flags_t f;
        logic signed [8:0] dd;
        lo_hd = i.ctl.second && i.ctl.level;
        hi_hd = i.ctl.second && ~i.ctl.level;
        lo_m  = lo_hd ? hd.m  : i.cur.m;
        lo_x  = lo_hd ? hd.x  : i.cur.x;
        lo_nl = lo_hd ? hd.nl : i.cur.nl;
        hi_m  = hi_hd ? hd.m  : i.cur.m;
        hi_x  = hi_hd ? hd.x  : i.cur.x;
        hi_nl = hi_hd ? hd.nl : i.cur.nl;
        // (a lane with no fraction holds a result, not a level, on its word)
        f.nan  = i.cur.f.nan  | ((i.ctl.second && i.levels2) ? hd.f.nan  : '0);
        f.pinf = i.cur.f.pinf | ((i.ctl.second && i.levels2) ? hd.f.pinf : '0);
        f.ninf = i.cur.f.ninf | ((i.ctl.second && i.levels2) ? hd.f.ninf : '0);
        o.t.ctl      = i.ctl;
        o.t.held_res = hd.m;
        o.t.cur      = i.cur;
        o.t.levels2  = i.levels2;
        o.t.point    = i.point;
        o.t.tap0     = i.tap0;
        o.t.one      = i.one;
        // a first pass's own word: its flags only (the blend result is unused)
        o.t.special  = specials(f);
        for (integer c = 0; c < NCH; ++c) begin
            o.q[c][0] = 29'((25'(lo_m[c]) * 25'(9'd256 - 9'(i.frac))) << 4);
            o.q[c][1] = 29'((25'(hi_m[c]) * 25'(i.frac)) << 4);
            o.mz[c][0] = (lo_m[c] == 0);
            o.mz[c][1] = (hi_m[c] == 0);
            o.nl[c][0] = lo_nl[c];
            o.nl[c][1] = hi_nl[c];
            if (lo_m[c] != 0 && hi_m[c] != 0) begin
                o.xmax[c] = ($signed(lo_x[c]) > $signed(hi_x[c])) ? lo_x[c] : hi_x[c];
            end else begin
                o.xmax[c] = (lo_m[c] != 0) ? lo_x[c] : hi_x[c];
            end
            // each term's alignment to the larger exponent, here so step 4b
            // starts at its shifts
            for (integer k = 0; k < 2; ++k) begin
                dd = $signed(o.xmax[c]) - $signed((k == 0) ? lo_x[c] : hi_x[c]);
                o.sh[c][k] = (dd >= 32) ? 6'd32 : {1'b0, 5'(dd)};
            end
        end
        return o;
    endfunction

    function automatic s4_t step4b(input s4a_t i);
        s4_t o = '0;
        logic [BL_W-1:0] a;
        logic signed [BL_W-1:0] v;
        o.t = i.t;
        for (integer c = 0; c < NCH; ++c) begin
            v = '0;
            for (integer k = 0; k < 2; ++k) begin
                if (!i.mz[c][k] && i.q[c][k] != 0) begin
                    a  = i.sh[c][k][5] ? '0 : BL_W'(i.q[c][k] >> i.sh[c][k][4:0]);
                    v  = i.nl[c][k] ? (v - BL_W'(a)) : (v + BL_W'(a));
                end
            end
            o.v[c]    = v;
            o.xmax[c] = i.xmax[c];
        end
        return o;
    endfunction

    function automatic s5a_t step5a(input s4_t i);
        s5a_t o = '0;
        logic [BL_W-1:0] a;
        logic [5:0] lz;
        o.t    = i.t;
        o.xmax = i.xmax;
        for (integer c = 0; c < NCH; ++c) begin
            o.nv[c] = i.v[c][BL_W-1];
            a = o.nv[c] ? -i.v[c] : i.v[c];
        `ifdef VX_DBG_TEX_FMT_BAD
            // known-bad control VX_DBG_TEX_FMT_BAD=4:
            // the level blend truncated to 11 bits instead of rounded
            if (`VX_DBG_TEX_FMT_BAD == 4) begin
                logic [5:0] pb;
                pb = 6'd35 - clz36(36'(a));
                if (a != 0 && pb > 6'd10) begin
                    a = a & ~((BL_W'(1) << 5'(pb - 6'd10)) - BL_W'(1));
                end
            end
        `endif
            o.a[c]  = 36'(a);
            o.an[c] = norm36(36'(a), lz);
            o.lz[c] = lz;
        end
        return o;
    endfunction

    // the result; a lane with no level fraction on the second pass of its
    // sample was not fetched again (VX_tex_core masks it): it takes its result
    // from the held word when the held pass is its level
    function automatic logic [NCH*16-1:0] step5b(input s5a_t i);
        logic [NCH*16-1:0] o = '0;
        if (i.t.ctl.second && ~i.t.levels2 && i.t.ctl.level) begin
            return i.t.held_res;
        end
        if (i.t.point) begin
            return i.t.tap0;
        end
        for (integer c = 0; c < NCH; ++c) begin
            o[16 * c +: 16] = (i.t.special[c] != 0) ? i.t.special[c]
                            : ~i.t.levels2 ? i.t.one[c]
                            : fixed_to_half(i.nv[c], i.a[c], i.an[c], i.lz[c], $signed(i.xmax[c]) - 9'sd12);
        end
        return o;
    endfunction

    // the level word a first pass leaves: the level itself with a fraction,
    // otherwise the result
    function automatic lvl_t lvl_word(input lvl_t cur, input logic levels2, input logic [NCH*16-1:0] res);
        lvl_t o;
        o = cur;
        if (~levels2) begin
            o.m = res;
        end
        return o;
    endfunction

    // ---- pipeline ----------------------------------------------------------

    s1_t  [NUM_SLOTS-1:0] s1_in,  s1_out;
    s2p_t [NUM_SLOTS-1:0] s2p_in, s2p_out;
    s2a_t [NUM_SLOTS-1:0] s2a_in, s2a_out;
    s2_t  [NUM_SLOTS-1:0] s2_in,  s2_out;
    s3a_t [NUM_SLOTS-1:0] s3a_in, s3a_out;
    s3_t  [NUM_SLOTS-1:0] s3_in,  s3_out;
    s4a_t [NUM_SLOTS-1:0] s4a_in, s4a_out;
    s4_t  [NUM_SLOTS-1:0] s4_in,  s4_out;
    s5a_t [NUM_SLOTS-1:0] s5a_in, s5a_out;
    wire [NUM_SLOTS-1:0][NCH*16-1:0] s5_in;
    lvl_t [NUM_SLOTS-1:0] lvl_in;
    wire [SIDE_W-1:0] side_1, side_2p, side_2a, side_2, side_3a, side_3, side_4a, side_4, side_5a;

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s1
        ctl_t ctl;
        assign ctl.level  = level[s];
        assign ctl.second = second[s];
        assign s1_in[s] = step1(taps[s], blends[s], lodfrac[s], bilinear[s], ctl);
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s1_t)),
        .RESETW (1),
        .DEPTH  (CUTS[0] ? 1 : 0)
    ) reg1 (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_in, s1_in}),
        .data_out ({side_1, s1_out})
    );
    `STATIC_ASSERT (CUTS[4], ("the held words arrive with the register after step 3b"))
    assign side_3b = side_3a;

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s2p
        assign s2p_in[s] = step2p(s1_out[s]);
    end

    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s2p_t)),
        .RESETW (1),
        .DEPTH  (CUTS[8] ? 1 : 0)
    ) reg2p (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_1, s2p_in}),
        .data_out ({side_2p, s2p_out})
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s2a
        assign s2a_in[s] = step2q(s2p_out[s]);
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s2a_t)),
        .RESETW (1),
        .DEPTH  (CUTS[1] ? 1 : 0)
    ) reg2a (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_2p, s2a_in}),
        .data_out ({side_2a, s2a_out})
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s2
        assign s2_in[s] = step2b(s2a_out[s]);
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s2_t)),
        .RESETW (1),
        .DEPTH  (CUTS[2] ? 1 : 0)
    ) reg2 (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_2a, s2_in}),
        .data_out ({side_2, s2_out})
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s3a
        assign s3a_in[s] = step3a(s2_out[s]);
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s3a_t)),
        .RESETW (1),
        .DEPTH  (CUTS[3] ? 1 : 0)
    ) reg3a (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_2, s3a_in}),
        .data_out ({side_3a, s3a_out})
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s3
        assign s3_in[s] = step3b(s3a_out[s]);
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s3_t)),
        .RESETW (1),
        .DEPTH  (CUTS[4] ? 1 : 0)
    ) reg3 (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_3a, s3_in}),
        .data_out ({side_3, s3_out})
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s4a
        assign s4a_in[s] = step4a(s3_out[s], lvl_t'(held[s]));
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s4a_t)),
        .RESETW (1),
        .DEPTH  (CUTS[5] ? 1 : 0)
    ) reg4a (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_3, s4a_in}),
        .data_out ({side_4a, s4a_out})
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s4
        assign s4_in[s] = step4b(s4a_out[s]);
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s4_t)),
        .RESETW (1),
        .DEPTH  (CUTS[6] ? 1 : 0)
    ) reg4 (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_4a, s4_in}),
        .data_out ({side_4, s4_out})
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s5a
        assign s5a_in[s] = step5a(s4_out[s]);
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * $bits(s5a_t)),
        .RESETW (1),
        .DEPTH  (CUTS[7] ? 1 : 0)
    ) reg5a (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_4, s5a_in}),
        .data_out ({side_5a, s5a_out})
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_s5
        assign s5_in[s] = step5b(s5a_out[s]);
    end
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_lvl
        assign lvl_in[s] = lvl_word(s5a_out[s].t.cur, s5a_out[s].t.levels2, s5_in[s]);
    end
    VX_pipe_register #(
        .DATAW  (SIDE_W + NUM_SLOTS * (NCH * 16 + LVL_W)),
        .RESETW (1)
    ) reg5 (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .data_in  ({side_5a, s5_in, lvl_in}),
        .data_out ({side_out, result, lvl_out})
    );

endmodule

`endif // VX_CFG_EXT_TEX_FMT_ENABLE
