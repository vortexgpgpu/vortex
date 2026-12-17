`include "VX_define.vh"

module VX_tfu_pe import VX_gpu_pkg::*; (
    input wire          clk,
    input wire          reset,
    input wire          enable,
    input wire [2:0]    fn,
    input wire [31:0]   dataa,
    output wire [31:0]  result
);
    `STATIC_ASSERT (`VX_TFU_LATENCY == 9, ("VX_tfu_pe: the datapath is 9 stages, VX_TFU_LATENCY=%0d", `VX_TFU_LATENCY))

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

    // Stage 0: unpack and the shared argument shift of EX2 and SINPI/COSPI.
    wire [7:0]  in_e   = dataa[30:23];
    wire [23:0] in_sig = {1'b1, dataa[22:0]};

    // Both take in_sig * 2^(in_e - 96) over in_e in [96, 159], where the
    // shift amount is {in_e[7], in_e[4:0]}: no subtract, no compare. Below 96
    // both arguments are zero; above 159 the sine's is zero and EX2's
    // (in_e >= 135, or 134 when positive) is a special.
    wire        in_e_mid = (in_e[7:5] == 3'b011) || (in_e[7:5] == 3'b100);
    wire [61:0] in_sig_sh = in_e_mid ? (62'(in_sig) << {in_e[7], in_e[4:0]}) : 62'd0;

    `UNUSED_VAR (in_sig_sh[22:0])

    wire [2:0]  s0_fn;
    wire [31:0] s0_data;
    wire [38:0] s0_sig_sh;

    // EX2 reads bits 61:24 of the shift and SINPI/COSPI bits 54:23: one copy
    // of their union.
    VX_pipe_register #(
        .DATAW (3 + 32 + 39)
    ) s0_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({fn,    dataa,   in_sig_sh[61:23]}),
        .data_out ({s0_fn, s0_data, s0_sig_sh})
    );

    wire [37:0] ex2_mag = s0_sig_sh[38:1];
    wire [31:0] trig_u0 = s0_sig_sh[31:0];

    // Stage 1: specials, table select and reduced argument.
    wire        x_s = s0_data[31];
    wire [7:0]  x_e = s0_data[30:23];
    wire [22:0] x_m = s0_data[22:0];

    wire x_zero = (x_e == 8'd0);
    wire x_inf  = (x_e == 8'hff) && (x_m == 23'd0);
    wire x_nan  = (x_e == 8'hff) && (x_m != 23'd0);

    wire signed [9:0] x_k = 10'($signed({2'b00, x_e})) - 10'sd127;

    wire [38:0] ex2_x = x_s ? -{1'b0, ex2_mag} : {1'b0, ex2_mag};

    wire is_sin = (s0_fn == 3'(INST_TFU_SINPI));
    // COSPI adds a quarter period: only the two top bits take the carry.
    wire [31:0] trig_u = is_sin ? trig_u0 : {trig_u0[31:30] + 2'b01, trig_u0[29:0]};
    wire        trig_odd = trig_u[30];
    wire [29:0] trig_t = trig_odd ? ~trig_u[29:0] : trig_u[29:0];
    wire        trig_neg = trig_u[31] ^ (is_sin && x_s);
    wire        trig_one = trig_odd && (trig_u[29:0] == 30'd0);
    `UNUSED_VAR ({ex2_x[5:0], trig_t[5:0]})

    // In the RCP/RSQRT arm below, fn[0] tells the two apart.
    `STATIC_ASSERT ((INST_TFU_RCP == 0) && (INST_TFU_RSQRT == 1), ("VX_tfu_pe: RCP/RSQRT encoding"))
    wire is_rsqrt = s0_fn[0];

    wire              rr_special;
    wire [31:0]       rr_sval;
    wire [6:0]        rr_idx;
    wire [17:0]       rr_xl;
    wire signed [9:0] rr_exp;
    wire              rr_neg;

    VX_fp_rcp_reduce rcp_reduce (
        .rsqrt   (is_rsqrt),
        .dataa   (s0_data),
        .special (rr_special),
        .sval    (rr_sval),
        .idx     (rr_idx),
        .xl      (rr_xl),
        .exp     (rr_exp),
        .neg     (rr_neg)
    );

    reg         r_special;
    reg [31:0]  r_sval;
    reg [2:0]   r_tbl;
    reg [6:0]   r_idx;
    reg [17:0]  r_xl;
    reg signed [9:0] r_exp;
    reg         r_neg;
    reg         r_zsign;
    reg         r_lg2;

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
        case (s0_fn)
        3'(INST_TFU_RCP),
        3'(INST_TFU_RSQRT): begin
            if (is_rsqrt) begin
                r_tbl = TBL_RSQRT;
            end
            r_special = rr_special;
            r_sval    = rr_sval;
            r_idx     = rr_idx;
            r_xl      = rr_xl;
            r_exp     = rr_exp;
            r_neg     = rr_neg;
        end
        3'(INST_TFU_EX2): begin
            r_tbl = TBL_EX2;
            r_idx = {1'b0, ex2_x[29:24]};
            r_xl  = ex2_x[23:6];
            r_exp = 10'($signed(ex2_x[38:30]));
            if (x_inf) begin
                r_special = 1'b1;
                r_sval = x_s ? 32'd0 : F32_POS_INF;
            end else if (x_zero) begin
                r_special = 1'b1;
                r_sval = F32_ONE;
            end else if (x_e >= 8'd135 || (x_e == 8'd134 && ~x_s)) begin
                // 2^x overflows from x = 128 and rounds to zero below x = -150.
                r_special = 1'b1;
                r_sval = x_s ? 32'd0 : F32_POS_INF;
            end
        end
        3'(INST_TFU_LG2): begin
            r_tbl = TBL_LG2;
            r_idx = {1'b0, x_m[22:17]};
            r_xl  = {x_m[16:0], 1'b0};
            // LG2 takes no exponent offset: the field carries k to lg2_hi.
            r_exp = x_k;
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
            if (x_inf) begin
                r_special = 1'b1;
                r_sval = F32_QNAN;
            end else if (x_zero) begin
                r_special = 1'b1;
                r_sval = is_sin ? {x_s, 31'd0} : F32_ONE;
            end else if (trig_one) begin
                r_special = 1'b1;
                r_sval = {trig_neg, F32_ONE[30:0]};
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
                r_sval = s0_data;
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

    // Stages 1-8: the coefficient ROM, interpolation, normalize, round, pack.
    VX_fp_interp #(
        .ROM_SIZE   (512),
        .LG2_ENABLE (1)
    ) interp (
        .clk     (clk),
        .reset   (reset),
        .enable  (enable),
        .special (r_special),
        .sval    (r_sval),
        .tbl     (r_tbl),
        .idx     (r_idx),
        .xl      (r_xl),
        .exp     (r_exp),
        .neg     (r_neg),
        .zsign   (r_zsign),
        .lg2     (r_lg2),
        .result  (result)
    );

endmodule
