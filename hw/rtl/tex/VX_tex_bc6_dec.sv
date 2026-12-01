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

// TEX format extension: one texel (t) of a BC6H block, bit for bit as the
// reference decode gives it -- rgb = the three half bit patterns
// {B, G, R}; a reserved mode decodes to zero; `sign` selects BC6H_SF.
// Seven steps, each narrowed to the widths the format needs (endpoints are at
// most 16 bits, so a 17-bit signed datapath; sign extension by per-mode masks
// rather than shifts; the unquantize is one shift; the interpolation two 7 x 17
// products; the finish a shift-subtract):
//  A  mode, partition, the texel's subset and index position;
//  B  the endpoint fields the subset uses (its two endpoints and channel base),
//     the index, the mode's width masks;
//  C1 the delta transform and sign extension of those endpoints;
//  C2a the unquantize of the magnitudes;  C2b their signs back;
//  D1 the interpolation;  D2 the finish.
// LATENCY (0..6) registers sit between them, at the boundaries CUTS picks;
// `enable` advances them.
module VX_tex_bc6_dec #(
    parameter LATENCY = 0
) (
    input wire          clk,
    input wire          enable,
    input wire [127:0]  blk,
    input wire [3:0]    t,
    input wire          sign,
    output wire [47:0]  rgb
);
    `STATIC_ASSERT (LATENCY >= 0 && LATENCY <= 7, ("invalid parameter"))
`include "VX_tex_bptc_tables.vh"

    // the boundaries cut, by LATENCY: bit k = after step k (A, B, C1, C2a, C2b, D1)
    // bit 6 (LATENCY 7, the FPGA-only TEX_XCUTS stage): inside D1, after the
    // product (the DSP48E2's MREG; U55C -0.32 ns through the unregistered DSP)
    localparam [6:0] CUTS = (LATENCY == 0) ? 7'b0000000 : (LATENCY == 1) ? 7'b0000100
                          : (LATENCY == 2) ? 7'b0010010 : (LATENCY == 3) ? 7'b0010011
                          : (LATENCY == 4) ? 7'b0110011 : (LATENCY == 5) ? 7'b0110111
                          : (LATENCY == 6) ? 7'b0111111 : 7'b1111111;

    // delta bits per channel (R, G, B) by mode, as three 1-D tables: CIRCT's
    // Verilog front end (logic_gate) does not resolve a 2-D unpacked localparam
    localparam logic [4:0] DB0 [14] = '{5'd5,5'd6,5'd5,5'd4,5'd4,5'd5,5'd6,5'd5,5'd5,5'd6,5'd10,5'd9,5'd8,5'd4};
    localparam logic [4:0] DB1 [14] = '{5'd5,5'd6,5'd4,5'd5,5'd4,5'd5,5'd5,5'd6,5'd5,5'd6,5'd10,5'd9,5'd8,5'd4};
    localparam logic [4:0] DB2 [14] = '{5'd5,5'd6,5'd4,5'd4,5'd5,5'd5,5'd5,5'd5,5'd6,5'd6,5'd10,5'd9,5'd8,5'd4};
    localparam logic [4:0] EPB [14] = '{5'd10,5'd7,5'd11,5'd11,5'd11,5'd9,5'd8,5'd8,5'd8,5'd6,5'd10,5'd11,5'd12,5'd16};

    typedef struct packed {
        logic         valid;
        logic         sign;
        logic [3:0]   mode;
        logic         subset;
        logic [7:0]   ioff;
        logic [2:0]   in;       // index bits read (the anchor's one fewer)
        logic [2:0]   ib;
        logic [127:0] blk;
    } a_t;

    typedef struct packed {
        logic         valid;
        logic         sign;
        logic [4:0]   epb;
        logic [16:0]  emask;    // (1 << epb) - 1
        logic [16:0]  esign;    // 1 << (epb - 1)
        logic         transformed;
        logic         sub0;     // subset 0: its first endpoint is the base
        logic [2:0][16:0] x0;   // channel base (sign-extended in a signed format)
        logic [2:0][15:0] ea;   // the subset's endpoints
        logic [2:0][15:0] eb;
        logic [2:0][16:0] da;   // and sign-extended as deltas
        logic [2:0][16:0] db;
        logic [3:0]   idx;
        logic [2:0]   ib;
    } b_t;

    typedef struct packed {
        logic         valid;
        logic         sign;
        logic [4:0]   epb;
        logic [16:0]  emask;
        logic [2:0][16:0] a;    // signed
        logic [2:0][16:0] b;
        logic [3:0]   idx;
        logic [2:0]   ib;
    } c_t;

    typedef struct packed {
        logic         valid;
        logic         sign;
        logic [2:0][24:0] v;    // the interpolated values, signed
    } d_t;

    typedef struct packed {
        logic         valid;
        logic         sign;
        logic [2:0]   na, nb;   // negative (signed format)
        logic [2:0][16:0] ma;   // unquantized magnitudes
        logic [2:0][16:0] mb;
        logic [3:0]   idx;
        logic [2:0]   ib;
    } u_t;

    function automatic logic [15:0] field16(input logic [127:0] b, input logic [7:0] off, input logic [2:0] n);
        logic [15:0] s;
        s = 16'(b >> off);
        return s & ((16'd1 << n) - 16'd1);
    endfunction

    // v (zero above its width) sign-extended from the bit `sbit` marks
    function automatic logic [16:0] sext_m(input logic [16:0] v, input logic [16:0] sbit);
        return ((v & sbit) != 0) ? (v | ~((sbit << 1) - 17'd1)) : v;
    endfunction

    function automatic a_t step_a(input logic [127:0] b, input logic [3:0] tt, input logic sgn);
        a_t o = '0;
        logic [4:0] m5;
        logic [4:0] part;
        logic [3:0] anchor;
        logic [3:0] nanch;
        logic two;
        m5 = b[4:0];
        o.valid = 1'b1;
        if (m5[1:0] < 2'd2) begin
            o.mode = 4'(m5[1:0]);
        end else if (m5 == 5'h13 || m5 == 5'h17 || m5 == 5'h1b || m5 == 5'h1f) begin
            o.mode = 4'd0;
            o.valid = 1'b0;
        end else begin
            o.mode = ((m5[1:0] == 2'd2) ? 4'd2 : 4'd10) + 4'(m5[4:2]);
        end
        two    = (o.mode <= 4'd9);
        part   = two ? b[81:77] : 5'd0;
        o.ib   = two ? 3'd3 : 3'd4;
        o.subset = two ? PART2[6'(part)][{tt, 1'b0}] : 1'b0;
        anchor = o.subset ? ANCH2[6'(part)] : 4'd0;
        nanch  = ((tt != 4'd0) ? 4'd1 : 4'd0) + ((two && ANCH2[6'(part)] < tt) ? 4'd1 : 4'd0);
        o.ioff = (two ? 8'd82 : 8'd65) + 8'(tt) * 8'(o.ib) - 8'(nanch);
        o.in   = o.ib - 3'(tt == anchor);
        o.sign = sgn;
        o.blk  = b;
        return o;
    endfunction

    function automatic b_t step_b(input a_t i);
        b_t o;
        logic [16:0] dsign;     // 1 << (db - 1), per channel
        logic [15:0] ep [12];
        logic [127:0] bk;
        bk = i.blk;
        for (integer k = 0; k < 12; ++k) begin
            ep[k] = '0;
        end
        case (i.mode)
// generated from the BC6H per-mode endpoint field table
        4'd0: begin ep[6][4+:1] |= bk[2+:1]; ep[10][4+:1] |= bk[3+:1]; ep[11][4+:1] |= bk[4+:1]; ep[0][0+:10] |= bk[5+:10]; ep[4][0+:10] |= bk[15+:10]; ep[8][0+:10] |= bk[25+:10]; ep[1][0+:5] |= bk[35+:5]; ep[7][4+:1] |= bk[40+:1]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:5] |= bk[45+:5]; ep[11][0+:1] |= bk[50+:1]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:5] |= bk[55+:5]; ep[11][1+:1] |= bk[60+:1]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:5] |= bk[65+:5]; ep[11][2+:1] |= bk[70+:1]; ep[3][0+:5] |= bk[71+:5]; ep[11][3+:1] |= bk[76+:1]; end
        4'd1: begin ep[6][5+:1] |= bk[2+:1]; ep[7][4+:1] |= bk[3+:1]; ep[7][5+:1] |= bk[4+:1]; ep[0][0+:7] |= bk[5+:7]; ep[11][0+:1] |= bk[12+:1]; ep[11][1+:1] |= bk[13+:1]; ep[10][4+:1] |= bk[14+:1]; ep[4][0+:7] |= bk[15+:7]; ep[10][5+:1] |= bk[22+:1]; ep[11][2+:1] |= bk[23+:1]; ep[6][4+:1] |= bk[24+:1]; ep[8][0+:7] |= bk[25+:7]; ep[11][3+:1] |= bk[32+:1]; ep[11][5+:1] |= bk[33+:1]; ep[11][4+:1] |= bk[34+:1]; ep[1][0+:6] |= bk[35+:6]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:6] |= bk[45+:6]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:6] |= bk[55+:6]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:6] |= bk[65+:6]; ep[3][0+:6] |= bk[71+:6]; end
        4'd2: begin ep[0][0+:10] |= bk[5+:10]; ep[4][0+:10] |= bk[15+:10]; ep[8][0+:10] |= bk[25+:10]; ep[1][0+:5] |= bk[35+:5]; ep[0][10+:1] |= bk[40+:1]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:4] |= bk[45+:4]; ep[4][10+:1] |= bk[49+:1]; ep[11][0+:1] |= bk[50+:1]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:4] |= bk[55+:4]; ep[8][10+:1] |= bk[59+:1]; ep[11][1+:1] |= bk[60+:1]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:5] |= bk[65+:5]; ep[11][2+:1] |= bk[70+:1]; ep[3][0+:5] |= bk[71+:5]; ep[11][3+:1] |= bk[76+:1]; end
        4'd3: begin ep[0][0+:10] |= bk[5+:10]; ep[4][0+:10] |= bk[15+:10]; ep[8][0+:10] |= bk[25+:10]; ep[1][0+:4] |= bk[35+:4]; ep[0][10+:1] |= bk[39+:1]; ep[7][4+:1] |= bk[40+:1]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:5] |= bk[45+:5]; ep[4][10+:1] |= bk[50+:1]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:4] |= bk[55+:4]; ep[8][10+:1] |= bk[59+:1]; ep[11][1+:1] |= bk[60+:1]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:4] |= bk[65+:4]; ep[11][0+:1] |= bk[69+:1]; ep[11][2+:1] |= bk[70+:1]; ep[3][0+:4] |= bk[71+:4]; ep[6][4+:1] |= bk[75+:1]; ep[11][3+:1] |= bk[76+:1]; end
        4'd4: begin ep[0][0+:10] |= bk[5+:10]; ep[4][0+:10] |= bk[15+:10]; ep[8][0+:10] |= bk[25+:10]; ep[1][0+:4] |= bk[35+:4]; ep[0][10+:1] |= bk[39+:1]; ep[10][4+:1] |= bk[40+:1]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:4] |= bk[45+:4]; ep[4][10+:1] |= bk[49+:1]; ep[11][0+:1] |= bk[50+:1]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:5] |= bk[55+:5]; ep[8][10+:1] |= bk[60+:1]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:4] |= bk[65+:4]; ep[11][1+:1] |= bk[69+:1]; ep[11][2+:1] |= bk[70+:1]; ep[3][0+:4] |= bk[71+:4]; ep[11][4+:1] |= bk[75+:1]; ep[11][3+:1] |= bk[76+:1]; end
        4'd5: begin ep[0][0+:9] |= bk[5+:9]; ep[10][4+:1] |= bk[14+:1]; ep[4][0+:9] |= bk[15+:9]; ep[6][4+:1] |= bk[24+:1]; ep[8][0+:9] |= bk[25+:9]; ep[11][4+:1] |= bk[34+:1]; ep[1][0+:5] |= bk[35+:5]; ep[7][4+:1] |= bk[40+:1]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:5] |= bk[45+:5]; ep[11][0+:1] |= bk[50+:1]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:5] |= bk[55+:5]; ep[11][1+:1] |= bk[60+:1]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:5] |= bk[65+:5]; ep[11][2+:1] |= bk[70+:1]; ep[3][0+:5] |= bk[71+:5]; ep[11][3+:1] |= bk[76+:1]; end
        4'd6: begin ep[0][0+:8] |= bk[5+:8]; ep[7][4+:1] |= bk[13+:1]; ep[10][4+:1] |= bk[14+:1]; ep[4][0+:8] |= bk[15+:8]; ep[11][2+:1] |= bk[23+:1]; ep[6][4+:1] |= bk[24+:1]; ep[8][0+:8] |= bk[25+:8]; ep[11][3+:1] |= bk[33+:1]; ep[11][4+:1] |= bk[34+:1]; ep[1][0+:6] |= bk[35+:6]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:5] |= bk[45+:5]; ep[11][0+:1] |= bk[50+:1]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:5] |= bk[55+:5]; ep[11][1+:1] |= bk[60+:1]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:6] |= bk[65+:6]; ep[3][0+:6] |= bk[71+:6]; end
        4'd7: begin ep[0][0+:8] |= bk[5+:8]; ep[11][0+:1] |= bk[13+:1]; ep[10][4+:1] |= bk[14+:1]; ep[4][0+:8] |= bk[15+:8]; ep[6][5+:1] |= bk[23+:1]; ep[6][4+:1] |= bk[24+:1]; ep[8][0+:8] |= bk[25+:8]; ep[7][5+:1] |= bk[33+:1]; ep[11][4+:1] |= bk[34+:1]; ep[1][0+:5] |= bk[35+:5]; ep[7][4+:1] |= bk[40+:1]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:6] |= bk[45+:6]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:5] |= bk[55+:5]; ep[11][1+:1] |= bk[60+:1]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:5] |= bk[65+:5]; ep[11][2+:1] |= bk[70+:1]; ep[3][0+:5] |= bk[71+:5]; ep[11][3+:1] |= bk[76+:1]; end
        4'd8: begin ep[0][0+:8] |= bk[5+:8]; ep[11][1+:1] |= bk[13+:1]; ep[10][4+:1] |= bk[14+:1]; ep[4][0+:8] |= bk[15+:8]; ep[10][5+:1] |= bk[23+:1]; ep[6][4+:1] |= bk[24+:1]; ep[8][0+:8] |= bk[25+:8]; ep[11][5+:1] |= bk[33+:1]; ep[11][4+:1] |= bk[34+:1]; ep[1][0+:5] |= bk[35+:5]; ep[7][4+:1] |= bk[40+:1]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:5] |= bk[45+:5]; ep[11][0+:1] |= bk[50+:1]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:6] |= bk[55+:6]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:5] |= bk[65+:5]; ep[11][2+:1] |= bk[70+:1]; ep[3][0+:5] |= bk[71+:5]; ep[11][3+:1] |= bk[76+:1]; end
        4'd9: begin ep[0][0+:6] |= bk[5+:6]; ep[7][4+:1] |= bk[11+:1]; ep[11][0+:2] |= bk[12+:2]; ep[10][4+:1] |= bk[14+:1]; ep[4][0+:6] |= bk[15+:6]; ep[6][5+:1] |= bk[21+:1]; ep[10][5+:1] |= bk[22+:1]; ep[11][2+:1] |= bk[23+:1]; ep[6][4+:1] |= bk[24+:1]; ep[8][0+:6] |= bk[25+:6]; ep[7][5+:1] |= bk[31+:1]; ep[11][3+:1] |= bk[32+:1]; ep[11][5+:1] |= bk[33+:1]; ep[11][4+:1] |= bk[34+:1]; ep[1][0+:6] |= bk[35+:6]; ep[6][0+:4] |= bk[41+:4]; ep[5][0+:6] |= bk[45+:6]; ep[7][0+:4] |= bk[51+:4]; ep[9][0+:6] |= bk[55+:6]; ep[10][0+:4] |= bk[61+:4]; ep[2][0+:6] |= bk[65+:6]; ep[3][0+:6] |= bk[71+:6]; end
        4'd10: begin ep[0][0+:10] |= bk[5+:10]; ep[4][0+:10] |= bk[15+:10]; ep[8][0+:10] |= bk[25+:10]; ep[1][0+:10] |= bk[35+:10]; ep[5][0+:10] |= bk[45+:10]; ep[9][0+:10] |= bk[55+:10]; end
        4'd11: begin ep[0][0+:10] |= bk[5+:10]; ep[4][0+:10] |= bk[15+:10]; ep[8][0+:10] |= bk[25+:10]; ep[1][0+:9] |= bk[35+:9]; ep[0][10+:1] |= bk[44+:1]; ep[5][0+:9] |= bk[45+:9]; ep[4][10+:1] |= bk[54+:1]; ep[9][0+:9] |= bk[55+:9]; ep[8][10+:1] |= bk[64+:1]; end
        4'd12: begin ep[0][0+:10] |= bk[5+:10]; ep[4][0+:10] |= bk[15+:10]; ep[8][0+:10] |= bk[25+:10]; ep[1][0+:8] |= bk[35+:8]; ep[0][11] |= bk[43]; ep[0][10] |= bk[44]; ep[5][0+:8] |= bk[45+:8]; ep[4][11] |= bk[53]; ep[4][10] |= bk[54]; ep[9][0+:8] |= bk[55+:8]; ep[8][11] |= bk[63]; ep[8][10] |= bk[64]; end
        4'd13: begin ep[0][0+:10] |= bk[5+:10]; ep[4][0+:10] |= bk[15+:10]; ep[8][0+:10] |= bk[25+:10]; ep[1][0+:4] |= bk[35+:4]; ep[0][15] |= bk[39]; ep[0][14] |= bk[40]; ep[0][13] |= bk[41]; ep[0][12] |= bk[42]; ep[0][11] |= bk[43]; ep[0][10] |= bk[44]; ep[5][0+:4] |= bk[45+:4]; ep[4][15] |= bk[49]; ep[4][14] |= bk[50]; ep[4][13] |= bk[51]; ep[4][12] |= bk[52]; ep[4][11] |= bk[53]; ep[4][10] |= bk[54]; ep[9][0+:4] |= bk[55+:4]; ep[8][15] |= bk[59]; ep[8][14] |= bk[60]; ep[8][13] |= bk[61]; ep[8][12] |= bk[62]; ep[8][11] |= bk[63]; ep[8][10] |= bk[64]; end
        default: ;
        endcase
        o.valid = i.valid;
        o.sign  = i.sign;
        o.epb   = EPB[i.mode];
        o.emask = (17'd1 << EPB[i.mode]) - 17'd1;
        o.esign = 17'd1 << (EPB[i.mode] - 5'd1);
        o.transformed = (i.mode != 4'd9) && (i.mode != 4'd10);
        for (integer c = 0; c < 3; ++c) begin
            dsign = 17'd1 << (((c == 0) ? DB0[i.mode] : (c == 1) ? DB1[i.mode] : DB2[i.mode]) - 5'd1);
            o.ea[c] = ep[4 * c + 2 * 32'(i.subset)];
            o.eb[c] = ep[4 * c + 2 * 32'(i.subset) + 1];
            // the sign extensions step C1 adds to, here so it starts at its sums
            o.x0[c] = i.sign ? sext_m(17'(ep[4 * c]), o.esign) : 17'(ep[4 * c]);
            o.da[c] = sext_m(17'(o.ea[c]), dsign);
            o.db[c] = sext_m(17'(o.eb[c]), dsign);
        end
        o.sub0 = ~i.subset;
        o.idx  = 4'(field16(bk, i.ioff, i.in));
        o.ib   = i.ib;
        return o;
    endfunction

    // endpoint transform and sign extension (golden: e[0] sign-extended; e[i]
    // = (e[0] + sext(e[i], db)) & mask when transformed; then sign-extended)
    function automatic c_t step_c1(input b_t i);
        c_t o = '0;
        logic [16:0] va, vb;
        o.valid = i.valid;
        o.sign  = i.sign;
        o.epb   = i.epb;
        o.emask = i.emask;
        o.idx   = i.idx;
        o.ib    = i.ib;
        for (integer c = 0; c < 3; ++c) begin
            va = i.sub0 ? i.x0[c] : (i.transformed ? ((i.x0[c] + i.da[c]) & i.emask) : 17'(i.ea[c]));
            vb = i.transformed ? ((i.x0[c] + i.db[c]) & i.emask) : 17'(i.eb[c]);
            o.a[c] = i.sign ? sext_m(va & i.emask, i.esign) : va;
            o.b[c] = i.sign ? sext_m(vb & i.emask, i.esign) : vb;
        end
        return o;
    endfunction

    // the unquantize: (x << 15 + 0x4000) >> (bits - 1) is x << (16 - bits) with
    // bit 15 - bits set, as x << 15 is a multiple of 2^(bits - 1). A signed
    // value's magnitude is unquantized and its sign put back after. `zero`
    // (m == 0) and `sat` (signed: m >= (1 << (bits - 1)) - 1, unsigned: m is
    // the largest) come from the signed value, beside its negation.
    function automatic logic [16:0] unq_mag(input logic [16:0] m, input logic [4:0] bits,
                                            input logic sgn, input logic zero, input logic sat);
        if (sgn) begin
            if (bits >= 5'd16 || zero) begin
                return m;
            end
            return sat ? 17'h7fff : ((m << (5'd16 - bits)) | (17'd1 << (5'd15 - bits)));
        end
        if (bits >= 5'd15 || zero) begin
            return m;
        end
        if (sat) begin
            return 17'hffff;
        end
        return (m << (5'd16 - bits)) | (17'd1 << (5'd15 - bits));
    endfunction

    // unq_mag's sat for the value v, negative (neg) or not: (1 << (bits - 1))
    // - 1 is emask >> 1, and -v >= t is ~v >= t - 1 (t >= 31)
    function automatic logic unq_sat(input logic [16:0] v, input logic neg,
                                     input logic [16:0] emask, input logic sgn);
        if (~sgn) begin
            return (v == emask);
        end
        return neg ? ((~v) >= ((emask >> 1) - 17'd1)) : (v >= (emask >> 1));
    endfunction

    function automatic u_t step_c2a(input c_t i);   // the magnitudes' top bit is unused
        u_t o = '0;
        o.valid = i.valid;
        o.sign  = i.sign;
        o.idx   = i.idx;
        o.ib    = i.ib;
        for (integer c = 0; c < 3; ++c) begin
            o.na[c] = i.sign && i.a[c][16];
            o.nb[c] = i.sign && i.b[c][16];
            o.ma[c] = unq_mag(o.na[c] ? -i.a[c] : i.a[c], i.epb, i.sign, (i.a[c] == 0),
                              unq_sat(i.a[c], o.na[c], i.emask, i.sign));
            o.mb[c] = unq_mag(o.nb[c] ? -i.b[c] : i.b[c], i.epb, i.sign, (i.b[c] == 0),
                              unq_sat(i.b[c], o.nb[c], i.emask, i.sign));
        end
        return o;
    endfunction

    function automatic c_t step_c2b(input u_t i);
        c_t o;
        o = '0;
        o.valid = i.valid;
        o.sign  = i.sign;
        o.idx   = i.idx;
        o.ib    = i.ib;
        for (integer c = 0; c < 3; ++c) begin
            o.a[c] = i.na[c] ? -i.ma[c] : i.ma[c];
            o.b[c] = i.nb[c] ? -i.mb[c] : i.mb[c];
        end
        return o;
    endfunction

    function automatic logic [6:0] weight(input logic [2:0] bits, input logic [3:0] idx);
        logic [6:0] w3 [8]  = '{7'd0, 7'd9, 7'd18, 7'd27, 7'd37, 7'd46, 7'd55, 7'd64};
        logic [6:0] w4 [16] = '{7'd0, 7'd4, 7'd9, 7'd13, 7'd17, 7'd21, 7'd26, 7'd30,
                                7'd34, 7'd38, 7'd43, 7'd47, 7'd51, 7'd55, 7'd60, 7'd64};
        return (bits == 3'd3) ? w3[idx[2:0]] : w4[idx];
    endfunction

    function automatic d_t step_d1(input logic i_valid, input logic i_sign, input logic [2:0][16:0] i_a,
                                   input logic [2:0][16:0] i_b, input logic [3:0] i_idx, input logic [2:0] i_ib);
        d_t o = '0;
        logic [7:0] w;
        logic signed [17:0] dd;
        logic signed [25:0] sum;
        w = 8'(weight(i_ib, i_idx));
        o.valid = i_valid;
        o.sign  = i_sign;
        for (integer c = 0; c < 3; ++c) begin
            // (64 - w) * a + w * b + 32 as a * 64 + w * (b - a) + 32: the same
            // integer with one product instead of two (a, b 17-bit signed)
            dd  = $signed({i_b[c][16], i_b[c]}) - $signed({i_a[c][16], i_a[c]});
            sum = ($signed({{9{i_a[c][16]}}, i_a[c]}) <<< 6) + $signed({1'b0, w}) * dd + 26'sd32;
            o.v[c] = 25'(sum >>> 6);
        end
        return o;
    endfunction

    typedef struct packed {
        logic         valid;
        logic         sign;
        logic [2:0][25:0] p;    // w * (b - a), signed
        logic [2:0][25:0] q;    // a * 64 + 32, signed
    } m_t;

    function automatic m_t step_d1a(input logic i_valid, input logic i_sign, input logic [2:0][16:0] i_a,
                                    input logic [2:0][16:0] i_b, input logic [3:0] i_idx, input logic [2:0] i_ib);
        m_t o = '0;
        logic [7:0] w;
        logic signed [17:0] dd;
        logic signed [25:0] pw, qa;
        w = 8'(weight(i_ib, i_idx));
        o.valid = i_valid;
        o.sign  = i_sign;
        for (integer c = 0; c < 3; ++c) begin
            dd     = $signed({i_b[c][16], i_b[c]}) - $signed({i_a[c][16], i_a[c]});
            pw     = $signed({1'b0, w}) * dd;
            qa     = ($signed({{9{i_a[c][16]}}, i_a[c]}) <<< 6) + 26'sd32;
            o.p[c] = pw;
            o.q[c] = qa;
        end
        return o;
    endfunction

    function automatic d_t step_d1b(input m_t i);
        d_t o = '0;
        logic signed [25:0] sum;
        o.valid = i.valid;
        o.sign  = i.sign;
        for (integer c = 0; c < 3; ++c) begin
            sum    = $signed(i.q[c]) + $signed(i.p[c]);
            o.v[c] = 25'(sum >>> 6);
        end
        return o;
    endfunction

    function automatic logic [47:0] step_d2(input d_t i);
        logic [47:0] o = '0;
        logic [24:0] v;
        logic [29:0] p, pp, pn;
        for (integer c = 0; c < 3; ++c) begin
            v = i.v[c];
            // |v| * 31: v * 31 and -v * 31 side by side, picked by the sign
            pp = (30'(v) << 5) - 30'(v);
            pn = {{5{v[24]}}, v} - ({{5{v[24]}}, v} << 5);
            p  = (i.sign && v[24]) ? pn : pp;
            if (~i.sign) begin
                o[16 * c +: 16] = 16'(p >> 6);
            end else begin
                o[16 * c +: 16] = 16'(p >> 5) | (v[24] ? 16'h8000 : 16'h0000);
            end
        end
        return i.valid ? o : 48'd0;
    endfunction

    a_t a_1, a_2;
    b_t b_1, b_2;
    c_t c1_1, c1_2, c2_1, c2_2;
    `UNUSED_VAR ({c2_2.epb, c2_2.emask})   // C2a's inputs, carried with the word
    u_t u_1, u_2;
    d_t d1_1, d1_2;

    assign a_1 = step_a(blk, t, sign);
    VX_pipe_register #(
        .DATAW ($bits(a_t)),
        .DEPTH (CUTS[0] ? 1 : 0)
    ) cut_a (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (a_1),
        .data_out (a_2)
    );
    assign b_1 = step_b(a_2);
    VX_pipe_register #(
        .DATAW ($bits(b_t)),
        .DEPTH (CUTS[1] ? 1 : 0)
    ) cut_b (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (b_1),
        .data_out (b_2)
    );
    assign c1_1 = step_c1(b_2);
    VX_pipe_register #(
        .DATAW ($bits(c_t)),
        .DEPTH (CUTS[2] ? 1 : 0)
    ) cut_c1 (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (c1_1),
        .data_out (c1_2)
    );
    assign u_1 = step_c2a(c1_2);
    VX_pipe_register #(
        .DATAW ($bits(u_t)),
        .DEPTH (CUTS[3] ? 1 : 0)
    ) cut_c2a (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (u_1),
        .data_out (u_2)
    );
    assign c2_1 = step_c2b(u_2);
    VX_pipe_register #(
        .DATAW ($bits(c_t)),
        .DEPTH (CUTS[4] ? 1 : 0)
    ) cut_c2 (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (c2_1),
        .data_out (c2_2)
    );
    if (CUTS[6]) begin : g_d1_split
        // D1 in two: the product w * (b - a) and a * 64 + 32 (D1a), registered,
        // then their sum (D1b) -- the same integer as step_d1
        m_t m_1, m_2;
        assign m_1 = step_d1a(c2_2.valid, c2_2.sign, c2_2.a, c2_2.b, c2_2.idx, c2_2.ib);
        VX_pipe_register #(
            .DATAW ($bits(m_t)),
            .DEPTH (1)
        ) cut_d1a (
            .clk      (clk),
            .reset    (1'b0),
            .enable   (enable),
            .data_in  (m_1),
            .data_out (m_2)
        );
        assign d1_1 = step_d1b(m_2);
    end else begin : g_d1
        assign d1_1 = step_d1(c2_2.valid, c2_2.sign, c2_2.a, c2_2.b, c2_2.idx, c2_2.ib);
    end
    VX_pipe_register #(
        .DATAW ($bits(d_t)),
        .DEPTH (CUTS[5] ? 1 : 0)
    ) cut_d1 (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (d1_1),
        .data_out (d1_2)
    );
    assign rgb = step_d2(d1_2);

endmodule

`endif // VX_CFG_EXT_TEX_FMT_ENABLE
