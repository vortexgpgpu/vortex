`include "VX_define.vh"

module VX_tfu_pe import VX_gpu_pkg::*; (
    input wire          clk,
    input wire          reset,
    input wire          enable,
    input wire [2:0]    fn,
    input wire [31:0]   dataa,
    output wire [31:0]  result
);
    `STATIC_ASSERT (`VX_TFU_LATENCY == 7, ("VX_tfu_pe: the datapath is 7 stages, VX_TFU_LATENCY=%0d", `VX_TFU_LATENCY))

    localparam TBL_RCP   = 3'd0;
    localparam TBL_RSQRT = 3'd1;
    localparam TBL_EX2   = 3'd2;
    localparam TBL_LG2   = 3'd3;
    localparam TBL_SIN   = 3'd4;
    localparam TBL_TANH  = 3'd5;

    localparam F32_QNAN    = 32'h7fc00000;
    localparam F32_POS_INF = 32'h7f800000;
    localparam F32_NEG_INF = 32'hff800000;
    localparam F32_ONE     = 32'h3f800000;

    wire        x_s = dataa[31];
    wire [7:0]  x_e = dataa[30:23];
    wire [22:0] x_m = dataa[22:0];
    wire [23:0] x_sig = {1'b1, x_m};

    wire x_zero = (x_e == 8'd0);
    wire x_inf  = (x_e == 8'hff) && (x_m == 23'd0);
    wire x_nan  = (x_e == 8'hff) && (x_m != 23'd0);

    wire signed [9:0] x_k = 10'($signed({2'b00, x_e})) - 10'sd127;

    // ex2 and sin/cos both take x_sig * 2^(x_e - 96) over x_e in [96, 159],
    // where the shift amount is just {x_e[7], x_e[4:0]}: no subtract, no compare.
    wire        x_e_mid = (x_e[7:5] == 3'b011) || (x_e[7:5] == 3'b100);
    wire [61:0] x_sig_sh = x_e_mid ? (62'(x_sig) << {x_e[7], x_e[4:0]}) : 62'd0;

    wire [37:0] ex2_mag = x_sig_sh[61:24];
    // A negative ex2 argument is negated as ~mag + 1. The +1 is deferred to
    // stage 2 as carries: c0 into the fraction, cz past it into the table index.
    wire [38:0] ex2_x = x_s ? ~{1'b0, ex2_mag} : {1'b0, ex2_mag};
    wire        ex2_c0 = x_s && (ex2_mag[5:0] == 6'd0);
    wire        ex2_cz = x_s && (ex2_mag[23:0] == 24'd0);

    wire is_sin = (fn == 3'(INST_TFU_SINPI));
    wire [31:0] trig_u0 = x_sig_sh[54:23];
    wire [31:0] trig_u = {trig_u0[31] ^ (~is_sin && trig_u0[30]), trig_u0[30] ^ ~is_sin, trig_u0[29:0]};
    wire        trig_odd = trig_u[30];
    wire [29:0] trig_t = trig_odd ? ~trig_u[29:0] : trig_u[29:0];
    wire        trig_neg = trig_u[31] ^ (is_sin && x_s);
    // sin/cos of an odd multiple of 1/2 is exactly +-1: u[29:0] == 0. Bits
    // [29:6] are the registered ~idx and ~xl, so only u[5:0] is tested here.
    wire        trig_one_lo = trig_odd && (trig_u[5:0] == 6'd0);
    `UNUSED_VAR ({x_sig_sh[22:0], ex2_x[5:0], trig_t[5:0]})

    reg         r_special;
    reg [31:0]  r_sval;
    reg [2:0]   r_tbl;
    reg [6:0]   r_idx;
    reg [17:0]  r_xl;
    reg signed [9:0] r_exp;
    reg         r_neg;
    reg         r_zsign;
    reg         r_lg2;
    reg         r_c0;
    reg         r_cz;
    reg         r_one;

    always @(*) begin
        r_special = 1'b0;
        r_sval    = 32'd0;
        r_tbl     = TBL_RCP;
        r_idx     = x_m[22:16];
        r_xl      = {x_m[15:0], 2'b00};
        r_exp     = 10'sd0;
        r_neg     = 1'b0;
        r_zsign   = 1'b0;
        r_lg2     = 1'b0;
        r_c0      = 1'b0;
        r_cz      = 1'b0;
        r_one     = 1'b0;
        case (fn)
        3'(INST_TFU_RCP): begin
            r_neg = x_s;
            r_exp = 10'sd127 - 10'($signed({2'b00, x_e}));
            if (x_inf) begin
                r_special = 1'b1;
                r_sval = {x_s, 31'd0};
            end else if (x_zero) begin
                r_special = 1'b1;
                r_sval = x_s ? F32_NEG_INF : F32_POS_INF;
            end
        end
        3'(INST_TFU_RSQRT): begin
            r_tbl = TBL_RSQRT;
            r_idx = {x_k[0], x_m[22:17]};
            r_xl  = {x_m[16:0], 1'b0};
            r_exp = -(x_k >>> 1);
            if (x_zero) begin
                r_special = 1'b1;
                r_sval = x_s ? F32_NEG_INF : F32_POS_INF;
            end else if (x_s) begin
                r_special = 1'b1;
                r_sval = F32_QNAN;
            end else if (x_inf) begin
                r_special = 1'b1;
                r_sval = 32'd0;
            end
        end
        3'(INST_TFU_EX2): begin
            r_tbl = TBL_EX2;
            r_idx = {1'b0, ex2_x[29:24]};
            r_xl  = ex2_x[23:6];
            r_exp = 10'($signed(ex2_x[38:30]));
            r_c0  = ex2_c0;
            r_cz  = ex2_cz;
            if (x_inf) begin
                r_special = 1'b1;
                r_sval = x_s ? 32'd0 : F32_POS_INF;
            end else if (x_zero) begin
                r_special = 1'b1;
                r_sval = F32_ONE;
            end else if (x_e >= 8'd134) begin
                r_special = 1'b1;
                r_sval = x_s ? 32'd0 : F32_POS_INF;
            end
        end
        3'(INST_TFU_LG2): begin
            r_tbl = TBL_LG2;
            r_idx = {1'b0, x_m[22:17]};
            r_xl  = {x_m[16:0], 1'b0};
            r_lg2 = 1'b1;
            if (x_zero) begin
                r_special = 1'b1;
                r_sval = F32_NEG_INF;
            end else if (x_s) begin
                r_special = 1'b1;
                r_sval = F32_QNAN;
            end else if (x_inf) begin
                r_special = 1'b1;
                r_sval = F32_POS_INF;
            end
        end
        3'(INST_TFU_SINPI),
        3'(INST_TFU_COSPI): begin
            r_tbl   = TBL_SIN;
            r_idx   = {1'b0, trig_t[29:24]};
            r_xl    = trig_t[23:6];
            r_neg   = trig_neg;
            r_zsign = is_sin && x_s;
            r_one   = trig_one_lo;
            if (x_inf) begin
                r_special = 1'b1;
                r_sval = F32_QNAN;
            end else if (x_zero) begin
                r_special = 1'b1;
                r_sval = is_sin ? {x_s, 31'd0} : F32_ONE;
            end
        end
        3'(INST_TFU_TANH): begin
            r_tbl = TBL_TANH;
            r_idx = {1'b0, 3'(x_e - 8'd122), x_m[22:20]};
            r_xl  = x_m[19:2];
            r_exp = x_k + 10'sd4;
            r_neg = x_s;
            if (x_e >= 8'd130) begin
                r_special = 1'b1;
                r_sval = {x_s, F32_ONE[30:0]};
            end else if (x_zero) begin
                r_special = 1'b1;
                r_sval = {x_s, 31'd0};
            end else if (x_e < 8'd122) begin
                r_special = 1'b1;
                r_sval = dataa;
            end
        end
        default: begin
            r_special = 1'b1;
            r_sval = 32'd0;
        end
        endcase
        if (x_nan) begin
            r_special = 1'b1;
            r_sval = F32_QNAN;
        end
    end

    localparam MISC_W = 1 + 32 + 10 + 1 + 1 + 1 + 10;

    wire [MISC_W-1:0] s1_misc_r, s1_misc, s2_misc, s3_misc, s4_misc;
    wire [2:0]  s1_tbl;
    wire [6:0]  s1_idx;
    wire [17:0] s1_xl, s2_xl, s3_xl;
    wire        s1_c0, s1_cz, s1_one;

    VX_pipe_register #(
        .DATAW (MISC_W + 3 + 3 + 7 + 18)
    ) s1_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({r_special, r_sval, r_exp, r_neg, r_zsign, r_lg2, x_k, r_c0,  r_cz,  r_one,  r_tbl,  r_idx,  r_xl}),
        .data_out ({s1_misc_r,                                        s1_c0, s1_cz, s1_one, s1_tbl, s1_idx, s1_xl})
    );

    wire        s1_special;
    wire [31:0] s1_sval;
    wire signed [9:0] s1_exp;
    wire        s1_neg;
    wire [11:0] s1_rest;
    assign {s1_special, s1_sval, s1_exp, s1_neg, s1_rest} = s1_misc_r;

    // What stage 1 deferred: the ex2 negation's carries and the sin/cos +-1 case.

    wire [6:0]  s1_idx_c = {s1_idx[6], s1_idx[5:0] + 6'(s1_cz)};
    wire [17:0] s1_xl_c  = s1_xl + 18'(s1_c0);
    wire signed [9:0] s1_exp_c = s1_exp + 10'(s1_cz && (s1_idx[5:0] == 6'h3f));
    wire        s1_trig_one = s1_one && ~s1_special && (s1_idx[5:0] == 6'h3f) && (s1_xl == 18'h3ffff);
    wire [31:0] s1_sval_c = s1_trig_one ? {s1_neg, F32_ONE[30:0]} : s1_sval;
    assign s1_misc = {s1_special || s1_trig_one, s1_sval_c, s1_exp_c, s1_neg, s1_rest};

    wire [31:0]        rom_a0;
    wire signed [26:0] rom_a1;
    wire signed [19:0] rom_a2;

    VX_tfu_rom rom (
        .clk    (clk),
        .enable (enable),
        .tbl    (s1_tbl),
        .idx    (s1_idx_c),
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
        .data_in  ({s1_misc, s1_xl_c}),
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

    wire        s4_special, s4_neg, s4_zsign, s4_lg2;
    wire [31:0] s4_sval;
    wire signed [9:0] s4_exp, s4_k;
    assign {s4_special, s4_sval, s4_exp, s4_neg, s4_zsign, s4_lg2, s4_k} = s4_misc;

    wire signed [27:0] t1 = 28'(s4_p1 >>> 18);
    wire signed [20:0] t2 = 21'(s4_p2 >>> 18);
    wire signed [34:0] p_sum = $signed({3'b000, s4_a0}) + 35'(t1) + 35'(t2);
    wire        p_neg = p_sum[34];
    wire [33:0] p_pos = p_neg ? 34'd0 : p_sum[33:0];

    // lg2 = k * 2^30 + p_pos. Its value and its negation are each one sum of
    // the polynomial terms, in parallel, so no negate follows the sum.
    wire signed [40:0] lg2_k = 41'($signed({s4_k, 30'd0}));
    wire signed [40:0] lg2_a = 41'($signed({3'b000, s4_a0}));
    wire signed [40:0] lg2_p = lg2_k + lg2_a + 41'(t1) + 41'(t2);
    wire [39:0] lg2_n = 40'(~lg2_k + ~lg2_a + ~41'(t1) + ~41'(t2) + 41'sd4);
    wire [9:0]  lg2_kabs = s4_k[9] ? 10'(-s4_k) : 10'(s4_k);
    wire lg2_neg = p_neg ? s4_k[9] : lg2_p[40];
    wire [39:0] lg2_mag = p_neg ? {lg2_kabs, 30'd0} : (lg2_p[40] ? lg2_n : lg2_p[39:0]);

    wire [39:0] mag = s4_lg2 ? lg2_mag : 40'(p_pos);
    wire        neg = s4_lg2 ? lg2_neg : s4_neg;
    wire signed [9:0] exp_adj = s4_lg2 ? 10'sd0 : s4_exp;
    wire zsign = s4_lg2 ? 1'b0 : s4_zsign;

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
        .data_in  ({s4_special, s4_sval, exp_adj, neg,    zsign,    mag}),
        .data_out ({s5_special, s5_sval, s5_exp,  s5_neg, s5_zsign, s5_mag})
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

    wire        s6_special, s6_neg, s6_zsign, s6_nz;
    wire [31:0] s6_sval;
    wire signed [11:0] s6_bexp;
    wire [24:0] s6_sig;

    VX_pipe_register #(
        .DATAW (1 + 32 + 1 + 1 + 1 + 12 + 25)
    ) s6_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({s5_special, s5_sval, s5_neg, s5_zsign, mag_nz, bexp_n,  norm[39:15]}),
        .data_out ({s6_special, s6_sval, s6_neg, s6_zsign, s6_nz,  s6_bexp, s6_sig})
    );

    wire [24:0] sig_r = {1'b0, s6_sig[24:1]} + 25'(s6_sig[0]);
    wire signed [11:0] bexp = s6_bexp + 12'(sig_r[24]);
    wire [22:0] mant = sig_r[24] ? sig_r[23:1] : sig_r[22:0];

    // Results within two binades below the normal range (the reciprocal of a
    // large finite value) become subnormals, rounded beside the normal path;
    // a rounding carry yields 2^-126.
    wire s6_dn1 = (s6_bexp == 12'sd0);
    wire s6_dn2 = (s6_bexp == -12'sd1);
    wire [23:0] dn_sig = s6_dn2 ? {2'b00, s6_sig[24:3]} : {1'b0, s6_sig[24:2]};
    wire [23:0] dn_r = dn_sig + 24'(s6_dn2 ? s6_sig[2] : s6_sig[1]);

    reg [31:0] packed_res;
    always @(*) begin
        if (s6_special) begin
            packed_res = s6_sval;
        end else if (~s6_nz) begin
            packed_res = {s6_zsign, 31'd0};
        end else if (s6_dn1 || s6_dn2) begin
            packed_res = {s6_neg, 7'd0, dn_r};
        end else if (bexp >= 12'sd255) begin
            packed_res = {s6_neg, F32_POS_INF[30:0]};
        end else if (bexp <= 12'sd0) begin
            packed_res = {s6_neg, 31'd0};
        end else begin
            packed_res = {s6_neg, bexp[7:0], mant};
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
