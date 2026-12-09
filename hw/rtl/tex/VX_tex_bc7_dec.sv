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

// TEX format extension: one texel (t) of a BC7 block, bit for bit as the
// reference decode gives it -- rgba = R | G << 8 | B << 16 |
// A << 24; a reserved mode (byte 0 zero) decodes to zero. Five steps:
//  A1 mode, partition, rotation and index mode, the texel's subset and anchors;
//  A2 from them every field position the texel reads (per-mode constants plus
//     the subset's and texel's terms);
//  B  those fields: the subset's two endpoints per channel, their p-bits, the
//     colour and alpha indices;
//  C  the endpoints widened to eight bits, the indices' weights;
//  D  the interpolation (two 7 x 8 products a channel) and the rotation.
// LATENCY (0..4) registers sit between them, at the boundaries CUTS picks;
// `enable` advances them.
module VX_tex_bc7_dec #(
    parameter LATENCY = 0
) (
    input wire          clk,
    input wire          enable,
    input wire [127:0]  blk,
    input wire [3:0]    t,
    output wire [31:0]  rgba
);
    `STATIC_ASSERT (LATENCY >= 0 && LATENCY <= 4, ("invalid parameter"))
`include "VX_tex_bptc_tables.vh"
    // the three-subset partition and anchor tables
    localparam logic [31:0] PART3 [64] = '{32'haa685050, 32'h6a5a5040, 32'h5a5a4200, 32'h5450a0a8, 32'ha5a50000, 32'ha0a05050, 32'h5555a0a0, 32'h5a5a5050, 32'haa550000, 32'haa555500, 32'haaaa5500, 32'h90909090, 32'h94949494, 32'ha4a4a4a4, 32'ha9a59450, 32'h2a0a4250, 32'ha5945040, 32'ha425054, 32'ha5a5a500, 32'h55a0a0a0, 32'ha8a85454, 32'h6a6a4040, 32'ha4a45000, 32'h1a1a0500, 32'h50a4a4, 32'haaa59090, 32'h14696914, 32'h69691400, 32'ha08585a0, 32'haa821414, 32'h50a4a450, 32'h6a5a0200, 32'ha9a58000, 32'h5090a0a8, 32'ha8a09050, 32'h24242424, 32'haa5500, 32'h24924924, 32'h24499224, 32'h50a50a50, 32'h500aa550, 32'haaaa4444, 32'h66660000, 32'ha5a0a5a0, 32'h50a050a0, 32'h69286928, 32'h44aaaa44, 32'h66666600, 32'haa444444, 32'h54a854a8, 32'h95809580, 32'h96969600, 32'ha85454a8, 32'h80959580, 32'haa141414, 32'h96960000, 32'haaaa1414, 32'ha05050a0, 32'ha0a5a5a0, 32'h96000000, 32'h40804080, 32'ha9a8a9a8, 32'haaaaaa44, 32'h2a4a5254};
    localparam logic [3:0] ANCH3B [64] = '{4'h3, 4'h3, 4'hf, 4'hf, 4'h8, 4'h3, 4'hf, 4'hf, 4'h8, 4'h8, 4'h6, 4'h6, 4'h6, 4'h5, 4'h3, 4'h3, 4'h3, 4'h3, 4'h8, 4'hf, 4'h3, 4'h3, 4'h6, 4'ha, 4'h5, 4'h8, 4'h8, 4'h6, 4'h8, 4'h5, 4'hf, 4'hf, 4'h8, 4'hf, 4'h3, 4'h5, 4'h6, 4'ha, 4'h8, 4'hf, 4'hf, 4'h3, 4'hf, 4'h5, 4'hf, 4'hf, 4'hf, 4'hf, 4'h3, 4'hf, 4'h5, 4'h5, 4'h5, 4'h8, 4'h5, 4'ha, 4'h5, 4'ha, 4'h8, 4'hd, 4'hf, 4'hc, 4'h3, 4'h3};
    localparam logic [3:0] ANCH3C [64] = '{4'hf, 4'h8, 4'h8, 4'h3, 4'hf, 4'hf, 4'h3, 4'h8, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'h8, 4'hf, 4'h8, 4'hf, 4'h3, 4'hf, 4'h8, 4'hf, 4'h8, 4'h3, 4'hf, 4'h6, 4'ha, 4'hf, 4'hf, 4'ha, 4'h8, 4'hf, 4'h3, 4'hf, 4'ha, 4'ha, 4'h8, 4'h9, 4'ha, 4'h6, 4'hf, 4'h8, 4'hf, 4'h3, 4'h6, 4'h6, 4'h8, 4'hf, 4'h3, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'h3, 4'hf, 4'hf, 4'h8};

    // the boundaries cut, by LATENCY: bit k = after step k (A1, A2, B, C)
    localparam [3:0] CUTS = (LATENCY == 0) ? 4'b0000 : (LATENCY == 1) ? 4'b0100
                          : (LATENCY == 2) ? 4'b0101 : (LATENCY == 3) ? 4'b0111 : 4'b1111;
    // per mode: the first endpoint bit, the p-bits' and the indices'
    localparam logic [7:0] EOFF [8] = '{8'd5, 8'd8, 8'd9, 8'd10, 8'd8, 8'd8, 8'd7, 8'd14};

    localparam logic [1:0] SUBSETS  [8] = '{2'd3, 2'd2, 2'd3, 2'd2, 2'd1, 2'd1, 2'd1, 2'd2};
    localparam logic [3:0] CBITS    [8] = '{4'd4, 4'd6, 4'd5, 4'd7, 4'd5, 4'd7, 4'd7, 4'd5};
    localparam logic [3:0] ABITS    [8] = '{4'd0, 4'd0, 4'd0, 4'd0, 4'd6, 4'd8, 4'd7, 4'd5};
    localparam logic [1:0] PBITS    [8] = '{2'd1, 2'd2, 2'd0, 2'd1, 2'd0, 2'd0, 2'd1, 2'd1};
    localparam logic [2:0] IBITS    [8] = '{3'd3, 3'd3, 3'd2, 3'd2, 3'd2, 3'd2, 3'd4, 3'd2};

    typedef struct packed {
        logic         res;
        logic [2:0]   mode;
        logic [1:0]   rotation;
        logic         idx_mode;
        logic [1:0]   subsets, subset;
        logic [3:0]   anchor1, anchor2, anchor;
        logic [3:0]   t;
        logic [127:0] blk;
    } a1_t;

    typedef struct packed {
        logic         res;          // reserved mode
        logic [1:0]   rotation;
        logic         idx_mode;
        logic         m45;          // modes 4 and 5: separate colour and alpha indices
        logic [3:0]   cb, ab;
        logic         pb;           // p-bits present
        logic [3:0][7:0] eoff;      // the subset's first endpoint, per channel
        logic [7:0]   poff0, poff1; // the endpoints' p-bits
        logic [7:0]   i0off, i1off;
        logic [2:0]   i0n, i1n;     // index bits read
        logic [2:0]   ib, ib2;
        logic [127:0] blk;
    } a_t;

    typedef struct packed {
        logic         res;
        logic [1:0]   rotation;
        logic         idx_mode;
        logic         m45;
        logic [3:0]   cb, ab;
        logic         pb;
        logic [1:0][3:0][8:0] ep;   // p-bit appended
        logic [3:0]   i0, i1;
        logic [2:0]   ib, ib2;
    } b_t;

    // after step C: per output channel (the rotation applied) its first
    // endpoint, the endpoints' difference and its weight
    typedef struct packed {
        logic                     res;
        logic [3:0][7:0]          e0;
        logic [3:0][8:0]          d;     // e1 - e0, signed
        logic [3:0][6:0]          w;
    } c_t;

    function automatic logic [8:0] field9(input logic [127:0] b, input logic [7:0] off, input logic [3:0] n);
        logic [8:0] s;
        s = 9'(b >> off);
        return s & ((9'd1 << n) - 9'd1);
    endfunction

    function automatic a1_t step_a1(input logic [127:0] b, input logic [3:0] tt);
        a1_t o;
        logic [2:0] mode;
        logic [5:0] part;
        logic [31:0] w;
        mode = 3'd0;
        for (integer m = 7; m >= 0; --m) begin
            if (b[m]) begin
                mode = 3'(m);
            end
        end
        o.mode = mode;
        o.res = (b[7:0] == 8'd0);
        o.subsets = SUBSETS[mode];
        // the partition field, then (modes 4, 5) rotation and index mode, at fixed places
        case (mode)
        3'd0:    part = {2'd0, b[4:1]};
        3'd1:    part = b[7:2];
        3'd2:    part = b[8:3];
        3'd3:    part = b[9:4];
        3'd7:    part = b[13:8];
        default: part = 6'd0;
        endcase
        o.rotation = (mode == 3'd4) ? b[6:5] : ((mode == 3'd5) ? b[7:6] : 2'd0);
        o.idx_mode = (mode == 3'd4) && b[7];
        w = (o.subsets == 2'd2) ? PART2[part] : PART3[part];
        o.subset = (o.subsets == 2'd1) ? 2'd0 : 2'(w >> {tt, 1'b0});
    `ifdef VX_DBG_TEX_FMT_BAD
        // known-bad control 3: one wrong partition
        // entry, texel 6 of two-subset partition 13 in the second subset
        if (`VX_DBG_TEX_FMT_BAD == 3 && o.subsets == 2'd2 && part == 6'd13 && tt == 4'd6) begin
            o.subset = 2'd1;
        end
    `endif
        o.anchor1 = (o.subsets == 2'd2) ? ANCH2[part] : ANCH3B[part];
        o.anchor2 = ANCH3C[part];
        o.anchor = (o.subset == 2'd0) ? 4'd0 : ((o.subset == 2'd1) ? o.anchor1 : o.anchor2);
        o.t = tt;
        o.blk = b;
        return o;
    endfunction

    function automatic a_t step_a2(input a1_t i);
        a_t o = '0;
        logic [2:0] mode;
        logic [7:0] off, step_c, step_a8, poff, ioff;
        logic [3:0] nanch;
        logic anchor_rm;
        mode = i.mode;
        o.res = i.res;
        o.rotation = i.rotation;
        o.idx_mode = i.idx_mode;
        o.m45 = (mode == 3'd4) || (mode == 3'd5);
        o.cb = CBITS[mode];
        o.ab = ABITS[mode];
        off = EOFF[mode];
        // endpoints channel-major: each channel's 2 * subsets endpoints
        step_c  = 8'(2 * i.subsets) * 8'(o.cb);
        step_a8 = 8'(2 * i.subsets) * 8'(o.ab);
        for (integer c = 0; c < 3; ++c) begin
            o.eoff[c] = off + 8'(c) * step_c + 8'(2 * i.subset) * 8'(o.cb);
        end
        o.eoff[3] = off + 8'd3 * step_c + 8'(2 * i.subset) * 8'(o.ab);
        poff = off + 8'd3 * step_c + step_a8;
        o.pb = (PBITS[mode] != 2'd0);
        if (PBITS[mode] == 2'd1) begin
            o.poff0 = poff + 8'(2 * i.subset);
            o.poff1 = poff + 8'(2 * i.subset) + 8'd1;
            ioff = poff + 8'(2 * i.subsets);
        end else if (PBITS[mode] == 2'd2) begin
            o.poff0 = poff + 8'(i.subset);
            o.poff1 = poff + 8'(i.subset);
            ioff = poff + 8'(i.subsets);
        end else begin
            o.poff0 = poff;
            o.poff1 = poff;
            ioff = poff;
        end
        anchor_rm = (i.t == i.anchor);
        nanch = ((i.t != 4'd0) ? 4'd1 : 4'd0)
              + ((i.subsets >= 2'd2 && i.anchor1 < i.t) ? 4'd1 : 4'd0)
              + ((i.subsets == 2'd3 && i.anchor2 < i.t) ? 4'd1 : 4'd0);
        o.ib  = IBITS[mode];
        o.ib2 = (mode == 3'd4) ? 3'd3 : 3'd2;
        if (o.m45) begin
            o.i0off = ioff + ((i.t != 4'd0) ? (8'(i.t) * 8'(o.ib) - 8'd1) : 8'd0);
            o.i1off = ioff + 8'd16 * 8'(o.ib) - 8'd1 + ((i.t != 4'd0) ? (8'(i.t) * 8'(o.ib2) - 8'd1) : 8'd0);
        end else begin
            o.i0off = ioff + 8'(i.t) * 8'(o.ib) - 8'(nanch);
            o.i1off = o.i0off;
        end
        o.i0n = o.ib - 3'(anchor_rm);
        o.i1n = o.ib2 - 3'(anchor_rm);
        o.blk = i.blk;
        return o;
    endfunction

    function automatic b_t step_b(input a_t i);
        b_t o = '0;
        logic [3:0] n;
        logic p0, p1;
        o.res = i.res;
        o.rotation = i.rotation;
        o.idx_mode = i.idx_mode;
        o.m45 = i.m45;
        o.cb = i.cb;
        o.ab = i.ab;
        o.pb = i.pb;
        o.ib = i.ib;
        o.ib2 = i.ib2;
        p0 = i.blk[i.poff0[6:0]];
        p1 = i.blk[i.poff1[6:0]];
    `ifdef VX_DBG_TEX_FMT_BAD
        // known-bad control 2: the p-bit dropped
        if (`VX_DBG_TEX_FMT_BAD == 2) begin p0 = 1'b0; p1 = 1'b0; end
    `endif
        for (integer c = 0; c < 4; ++c) begin
            n = (c < 3) ? i.cb : i.ab;
            o.ep[0][c] = field9(i.blk, i.eoff[c], n);
            o.ep[1][c] = field9(i.blk, i.eoff[c] + 8'(n), n);
            if (i.pb) begin
                o.ep[0][c] = {o.ep[0][c][7:0], p0};
                o.ep[1][c] = {o.ep[1][c][7:0], p1};
            end
        end
        o.i0 = 4'(field9(i.blk, i.i0off, 4'(i.i0n)));
        o.i1 = 4'(field9(i.blk, i.i1off, 4'(i.i1n)));
        return o;
    endfunction

    function automatic logic [6:0] weight(input logic [2:0] bits, input logic [3:0] idx);
        logic [6:0] w2 [4]  = '{7'd0, 7'd21, 7'd43, 7'd64};
        logic [6:0] w3 [8]  = '{7'd0, 7'd9, 7'd18, 7'd27, 7'd37, 7'd46, 7'd55, 7'd64};
        logic [6:0] w4 [16] = '{7'd0, 7'd4, 7'd9, 7'd13, 7'd17, 7'd21, 7'd26, 7'd30,
                                7'd34, 7'd38, 7'd43, 7'd47, 7'd51, 7'd55, 7'd60, 7'd64};
        case (bits)
        3'd2:    return w2[idx[1:0]];
        3'd3:    return w3[idx[2:0]];
        default: return w4[idx];
        endcase
    endfunction

    function automatic c_t step_c(input b_t i);
        c_t o;
        logic [3:0] n;
        logic [15:0] v;
        logic [3:0] ci, ai;
        logic [2:0] cbits, abits;
        logic [1:0][3:0][7:0] e8;
        logic [6:0] wc, wa;
        logic [3:0][1:0] src;   // the channel each output channel interpolates
        o = '0;
        o.res = i.res;
        for (integer e = 0; e < 2; ++e) begin
            for (integer c = 0; c < 4; ++c) begin
                n = ((c < 3) ? i.cb : i.ab) + 4'(i.pb);
                v = 16'(i.ep[e][c]);
                e8[e][c] = (c == 3 && i.ab == 4'd0) ? 8'd255
                         : 8'(((v << (4'd8 - n)) | (v >> (5'(n) * 5'd2 - 5'd8))) & 16'hff);
            end
        end
        if (i.m45 && i.idx_mode) begin
            ci = i.i1; cbits = i.ib2; ai = i.i0; abits = i.ib;
        end else if (i.m45) begin
            ci = i.i0; cbits = i.ib;  ai = i.i1; abits = i.ib2;
        end else begin
            ci = i.i0; cbits = i.ib;  ai = i.i0; abits = i.ib;
        end
        wc = weight(cbits, ci);
        wa = weight(abits, ai);
        // the rotation swaps alpha with channel rotation - 1 after the
        // interpolation; swapped here instead (each channel keeps its own
        // weight), so step D is the interpolation alone
        for (integer c = 0; c < 4; ++c) begin
            src[c] = (i.rotation == 2'd0) ? 2'(c)
                   : (c == 3) ? (i.rotation - 2'd1)
                   : (2'(c) == i.rotation - 2'd1) ? 2'd3 : 2'(c);
        end
        for (integer c = 0; c < 4; ++c) begin
            o.e0[c] = e8[0][src[c]];
            o.d[c]  = 9'($signed({1'b0, e8[1][src[c]]}) - $signed({1'b0, e8[0][src[c]]}));
            o.w[c]  = (src[c] == 2'd3) ? wa : wc;
        end
        return o;
    endfunction

    function automatic logic [31:0] step_d(input c_t i);
        logic [3:0][7:0] ch;
        logic signed [15:0] acc;
        for (integer c = 0; c < 4; ++c) begin
            // (64 - w) * e0 + w * e1 + 32 as e0 * 64 + w * (e1 - e0) + 32: the
            // same integer (in [0, 2^14)) with one product instead of two
            acc = $signed({2'b00, i.e0[c], 6'b000000}) + $signed({1'b0, i.w[c]}) * $signed(i.d[c]) + 16'sd32;
            ch[c] = 8'(acc >> 6);   // acc is in [0, 2^14)
        end
        return i.res ? 32'd0 : {ch[3], ch[2], ch[1], ch[0]};
    endfunction

    a1_t a1_1, a1_2;
    a_t a_1, a_2;
    b_t b_1, b_2;
    c_t c_1, c_2;

    assign a1_1 = step_a1(blk, t);
    VX_pipe_register #(
        .DATAW ($bits(a1_t)),
        .DEPTH (CUTS[0] ? 1 : 0)
    ) cut_a1 (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (a1_1),
        .data_out (a1_2)
    );
    assign a_1 = step_a2(a1_2);
    VX_pipe_register #(
        .DATAW ($bits(a_t)),
        .DEPTH (CUTS[1] ? 1 : 0)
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
        .DEPTH (CUTS[2] ? 1 : 0)
    ) cut_b (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (b_1),
        .data_out (b_2)
    );
    assign c_1 = step_c(b_2);
    VX_pipe_register #(
        .DATAW ($bits(c_t)),
        .DEPTH (CUTS[3] ? 1 : 0)
    ) cut_c (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  (c_1),
        .data_out (c_2)
    );
    assign rgba = step_d(c_2);

endmodule

`endif // VX_CFG_EXT_TEX_FMT_ENABLE
