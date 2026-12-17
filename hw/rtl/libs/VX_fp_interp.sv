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

`include "VX_platform.vh"

// Back end of the table-interpolated FP32 functions, 8 stages from a reduced
// argument: coefficient ROM read, P = a0 + a1*xl + a2*xl^2, normalize, round
// and pack. The result is special ? sval : P * 2^(exp - 30), signed by neg
// (zsign if P is zero); lg2 adds exp as the integer part before normalizing.
module VX_fp_interp #(
    // 512: every table; 128: the reciprocal table alone (tbl unused)
    parameter ROM_SIZE   = 512,
    parameter LG2_ENABLE = 1
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              enable,

    input  wire              special,
    input  wire [31:0]       sval,
    input  wire [2:0]        tbl,
    input  wire [6:0]        idx,
    input  wire [17:0]       xl,
    input  wire signed [9:0] exp,
    input  wire              neg,
    input  wire              zsign,
    input  wire              lg2,

    output wire [31:0]       result
);
    localparam F32_POS_INF = 32'h7f800000;

    localparam MISC_W = 1 + 32 + 10 + 1 + 1 + 1;

    wire [MISC_W-1:0] s1_misc, s2_misc, s3_misc, s4_misc;
    wire [2:0]  s1_tbl;
    wire [6:0]  s1_idx;
    wire [17:0] s1_xl, s2_xl, s3_xl;

    VX_pipe_register #(
        .DATAW (MISC_W + 3 + 7 + 18)
    ) s1_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({special, sval, exp, neg, zsign, lg2, tbl,    idx,    xl}),
        .data_out ({s1_misc,                            s1_tbl, s1_idx, s1_xl})
    );

    wire [31:0]        rom_a0;
    wire signed [26:0] rom_a1;
    wire signed [19:0] rom_a2;

    VX_fp_interp_rom #(
        .SIZE (ROM_SIZE)
    ) rom (
        .clk    (clk),
        .enable (enable),
        .tbl    (s1_tbl),
        .idx    (s1_idx),
        .a0     (rom_a0),
        .a1     (rom_a1),
        .a2     (rom_a2)
    );

    VX_pipe_register #(
        .DATAW (MISC_W + 18)
    ) s2_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({s1_misc, s1_xl}),
        .data_out ({s2_misc, s2_xl})
    );

    wire [35:0] xl_sq = 36'(s2_xl) * 36'(s2_xl);
    `UNUSED_VAR (xl_sq[17:0])

    wire [17:0] s3_sq;

    VX_pipe_register #(
        .DATAW (MISC_W + 18 + 18)
    ) s3_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({s2_misc, s2_xl, xl_sq[35:18]}),
        .data_out ({s3_misc, s3_xl, s3_sq})
    );

    wire signed [45:0] s4_p1;
    wire signed [38:0] s4_p2;

    VX_multiplier #(
        .A_WIDTH (27),
        .B_WIDTH (19),
        .R_WIDTH (46),
        .SIGNED  (1),
        .LATENCY (1)
    ) mul1 (
        .clk    (clk),
        .enable (enable),
        .dataa  (rom_a1),
        .datab  ({1'b0, s3_xl}),
        .result (s4_p1)
    );

    VX_multiplier #(
        .A_WIDTH (20),
        .B_WIDTH (19),
        .R_WIDTH (39),
        .SIGNED  (1),
        .LATENCY (1)
    ) mul2 (
        .clk    (clk),
        .enable (enable),
        .dataa  (rom_a2),
        .datab  ({1'b0, s3_sq}),
        .result (s4_p2)
    );

    wire [31:0] s4_a0;

    VX_pipe_register #(
        .DATAW (MISC_W + 32)
    ) s4_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({s3_misc, rom_a0}),
        .data_out ({s4_misc, s4_a0})
    );

    wire signed [27:0] t1 = 28'(s4_p1 >>> 18);
    wire signed [20:0] t2 = 21'(s4_p2 >>> 18);
    wire signed [34:0] p_sum = $signed({3'b000, s4_a0}) + 35'(t1) + 35'(t2);
    wire [33:0] p_pos_in = p_sum[34] ? 34'd0 : p_sum[33:0];

    wire [MISC_W-1:0] s4b_misc;
    wire [33:0] p_pos;

    VX_pipe_register #(
        .DATAW (MISC_W + 34)
    ) s4b_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({s4_misc,  p_pos_in}),
        .data_out ({s4b_misc, p_pos})
    );

    wire        s4b_special, s4b_neg, s4b_zsign, s4b_lg2;
    wire [31:0] s4b_sval;
    wire signed [9:0] s4b_exp;
    assign {s4b_special, s4b_sval, s4b_exp, s4b_neg, s4b_zsign, s4b_lg2} = s4b_misc;

    wire [39:0] mag;
    wire        mag_neg;
    wire signed [9:0] exp_adj;
    wire        mag_zsign;

    if (LG2_ENABLE != 0) begin : g_lg2
        // LG2: k * 2^30 + p_pos. The low 30 bits are p_pos's, so only the top
        // takes the add; its magnitude negates the two parts side by side.
        wire signed [10:0] lg2_hi = 11'(s4b_exp) + 11'(p_pos[33:30]);
        wire [29:0] p_lo = p_pos[29:0];
        wire        lg2_neg = lg2_hi[10];
        wire [29:0] lg2_lo_neg = -p_lo;
        wire [9:0]  lg2_hi_neg = ~lg2_hi[9:0] + 10'(p_lo == 30'd0);
        wire [39:0] lg2_mag = lg2_neg ? {lg2_hi_neg, lg2_lo_neg} : {lg2_hi[9:0], p_lo};

        assign mag       = s4b_lg2 ? lg2_mag : 40'(p_pos);
        assign mag_neg   = s4b_lg2 ? lg2_neg : s4b_neg;
        assign exp_adj   = s4b_lg2 ? 10'sd0 : s4b_exp;
        assign mag_zsign = s4b_lg2 ? 1'b0 : s4b_zsign;
    end else begin : g_no_lg2
        `UNUSED_VAR (s4b_lg2)
        assign mag       = 40'(p_pos);
        assign mag_neg   = s4b_neg;
        assign exp_adj   = s4b_exp;
        assign mag_zsign = s4b_zsign;
    end

    wire        s5_special, s5_neg, s5_zsign;
    wire [31:0] s5_sval;
    wire signed [9:0] s5_exp;
    wire [39:0] s5_mag;

    VX_pipe_register #(
        .DATAW (1 + 32 + 10 + 1 + 1 + 40)
    ) s5_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({s4b_special, s4b_sval, exp_adj, mag_neg, mag_zsign, mag}),
        .data_out ({s5_special,  s5_sval,  s5_exp,  s5_neg,  s5_zsign,  s5_mag})
    );

    wire [5:0] lz;
    wire mag_nz;

    VX_lzc #(
        .N (40)
    ) lzc (
        .data_in   (s5_mag),
        .data_out  (lz),
        .valid_out (mag_nz)
    );

    wire [39:0] norm = s5_mag << lz;
    wire signed [11:0] bexp_n = 12'sd136 - 12'($signed({1'b0, lz})) + 12'(s5_exp);
    `UNUSED_VAR (norm[14:0])

    // A subnormal result (bexp_n <= 0) shifts down 1 - bexp_n places in the
    // next stage. Both are taken here as lz against thresholds of s5_exp
    // alone, so the next stage starts from a registered amount; 31 places
    // clear the 25-bit significand.
    wire signed [11:0] lz_s   = 12'($signed({1'b0, lz}));
    wire signed [11:0] dn_lim = 12'sd136 + 12'(s5_exp);
    wire        dn_in     = (lz_s >= dn_lim);
    wire        dn_far_in = (lz_s >= dn_lim + 12'sd24);
    wire [4:0]  dn_sh_in  = dn_far_in ? 5'd31 : 5'(lz_s - dn_lim + 12'sd1);

    wire        s6_special, s6_neg, s6_zsign, s6_nz, s6_dn;
    wire [31:0] s6_sval;
    wire signed [11:0] s6_bexp;
    wire [4:0]  s6_dn_sh;
    wire [24:0] s6_sig;

    VX_pipe_register #(
        .DATAW (1 + 32 + 1 + 1 + 1 + 12 + 1 + 5 + 25)
    ) s6_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({s5_special, s5_sval, s5_neg, s5_zsign, mag_nz, bexp_n,  dn_in, dn_sh_in, norm[39:15]}),
        .data_out ({s6_special, s6_sval, s6_neg, s6_zsign, s6_nz,  s6_bexp, s6_dn, s6_dn_sh, s6_sig})
    );

    wire [24:0] sig_r = {1'b0, s6_sig[24:1]} + 25'(s6_sig[0]);
    // The rounding carry bumps the exponent by one: both range checks are
    // taken on the unrounded exponent and the carry selects.
    wire [7:0]  bexp = s6_bexp[7:0] + 8'(sig_r[24]);
    wire bexp_ovf = sig_r[24] ? (s6_bexp >= 12'sd254) : (s6_bexp >= 12'sd255);
    wire [22:0] mant = sig_r[24] ? sig_r[23:1] : sig_r[22:0];

    // Subnormal: the significand and its rounding bit shift down to the 2^-149
    // position and round there; a carry yields 2^-126.
    wire [24:0] dn_sig = s6_sig >> s6_dn_sh;
    wire [23:0] dn_r   = 24'(dn_sig[24:1]) + 24'(dn_sig[0]);

    reg [31:0] packed_res;
    always @(*) begin
        if (s6_special) begin
            packed_res = s6_sval;
        end else if (~s6_nz) begin
            packed_res = {s6_zsign, 31'd0};
        end else if (bexp_ovf) begin
            packed_res = {s6_neg, F32_POS_INF[30:0]};
        end else if (s6_dn) begin
            packed_res = {s6_neg, 7'd0, dn_r};
        end else begin
            packed_res = {s6_neg, bexp, mant};
        end
    end

    VX_pipe_register #(
        .DATAW (32)
    ) s7_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  (packed_res),
        .data_out (result)
    );

endmodule
