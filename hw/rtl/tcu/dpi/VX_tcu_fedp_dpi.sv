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

`include "VX_define.vh"
`include "dpi_float.vh"

module VX_tcu_fedp_dpi import VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter LATENCY = 0,
    parameter N = TCU_TC_K,
    parameter SF = 1
) (
    input  wire clk,
    input  wire reset,
    input  wire enable,

    input  wire[4:0] fmt_s,
    input  wire[4:0] fmt_d,

    input  wire [N-1:0][31:0] a_row,
    input  wire [N-1:0][31:0] b_col,
`ifdef VX_CFG_TCU_MX_ENABLE
    input  wire [SF-1:0][7:0]  sf_a,
    input  wire [SF-1:0][7:0]  sf_b,
`endif
    input  wire [31:0] c_val,
    output wire [31:0] d_val
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam FMUL_LATENCY = 2;
    localparam FACC_LATENCY = 2;
    localparam TOTAL_LATENCY= FMUL_LATENCY + FACC_LATENCY;
    `STATIC_ASSERT (LATENCY == 0 || LATENCY == TOTAL_LATENCY, ("invalid latency! expected=%0d, actual=%0d", TOTAL_LATENCY, LATENCY));

`ifndef VX_CFG_TCU_MX_ENABLE
    `UNUSED_PARAM (SF)
`endif

    `UNUSED_VAR (fmt_d);

`ifdef VX_CFG_TCU_MX_ENABLE
    // E8M0 scale as the fp32 value 2^(scale-127): 0 is subnormal, and 0xFF
    // is NaN, so every element it scales is NaN
    function automatic [63:0] mx_scale_f32(input logic [7:0] scale);
        mx_scale_f32 = {32'hffffffff, 1'b0, scale, 23'h0};
        if (scale == 8'd0) begin
            mx_scale_f32[31:0] = 32'h00400000;
        end else if (scale == 8'hff) begin
            mx_scale_f32[31:0] = 32'h7fc00000;
        end
    endfunction
`endif

    wire [31:0] mult_result [N];

    // multiplication stage
    for (genvar i = 0; i < N; i++) begin : g_prod
        reg [63:0] a_f, b_f;
        reg [63:0] temp, prod;
        reg [4:0] fflags;
    `ifdef VX_CFG_TCU_MX_ENABLE
        reg [63:0] group_prod;
    `endif

        `UNUSED_VAR({fflags, prod[63:32]});

        always_latch begin
            case (fmt_s)
        `ifdef VX_CFG_TCU_FP16_ENABLE
            TCU_FP16_ID: begin
                prod = 64'hffffffff00000000;
                for (int j = 0; j < 2; j++) begin
                    dpi_f2f(enable, int'(0), int'(2), {48'hffffffffffff, a_row[i][j * 16 +: 16]}, 3'b0, a_f, fflags);
                    dpi_f2f(enable, int'(0), int'(2), {48'hffffffffffff, b_col[i][j * 16 +: 16]}, 3'b0, b_f, fflags);
                    dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                    dpi_fadd(enable, int'(0), temp, prod, 3'b0, prod, fflags);
                end
            end
            TCU_BF16_ID: begin
                prod = 64'hffffffff00000000;
                for (int j = 0; j < 2; j++) begin
                    dpi_f2f(enable, int'(0), int'(3), {48'hffffffffffff, a_row[i][j * 16 +: 16]}, 3'b0, a_f, fflags);
                    dpi_f2f(enable, int'(0), int'(3), {48'hffffffffffff, b_col[i][j * 16 +: 16]}, 3'b0, b_f, fflags);
                    dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                    dpi_fadd(enable, int'(0), temp, prod, 3'b0, prod, fflags);
                end
            end
        `endif
        `ifdef VX_CFG_TCU_FP8_ENABLE
            TCU_FP8_ID: begin
                prod = 64'hffffffff00000000;
                for (int j = 0; j < 4; j++) begin
                    dpi_f2f(enable, int'(0), int'(4), {56'hffffffffffffff, a_row[i][j * 8 +: 8]}, 3'b0, a_f, fflags);
                    dpi_f2f(enable, int'(0), int'(4), {56'hffffffffffffff, b_col[i][j * 8 +: 8]}, 3'b0, b_f, fflags);
                    dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                    dpi_fadd(enable, int'(0), temp, prod, 3'b0, prod, fflags);
                end
            end
            TCU_BF8_ID: begin
                prod = 64'hffffffff00000000;
                for (int j = 0; j < 4; j++) begin
                    dpi_f2f(enable, int'(0), int'(5), {56'hffffffffffffff, a_row[i][j * 8 +: 8]}, 3'b0, a_f, fflags);
                    dpi_f2f(enable, int'(0), int'(5), {56'hffffffffffffff, b_col[i][j * 8 +: 8]}, 3'b0, b_f, fflags);
                    dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                    dpi_fadd(enable, int'(0), temp, prod, 3'b0, prod, fflags);
                end
            end
        `endif
        `ifdef VX_CFG_TCU_TF32_ENABLE
            TCU_TF32_ID: begin
                prod = 64'hffffffff00000000;
                dpi_f2f(enable, int'(0), int'(6), {32'hffffffff, a_row[i]}, 3'b0, a_f, fflags);
                dpi_f2f(enable, int'(0), int'(6), {32'hffffffff, b_col[i]}, 3'b0, b_f, fflags);
                dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, prod, fflags);
            end
        `endif
        `ifdef VX_CFG_TCU_MX_ENABLE
        `ifdef VX_CFG_TCU_FP8_ENABLE
            TCU_MXFP8_ID: begin
                prod = 64'hffffffff00000000;
                for (int s = 0; s < SF; ++s) begin
                    group_prod = 64'hffffffff00000000;
                    for (int j = 0; j < 4; j++) begin
                        if ((((i * 4 + j) * SF) / (N * 4)) == s) begin
                            dpi_f2f(enable, int'(0), int'(4), {56'hffffffffffffff, a_row[i][j * 8 +: 8]}, 3'b0, a_f, fflags);
                            dpi_f2f(enable, int'(0), int'(4), {56'hffffffffffffff, b_col[i][j * 8 +: 8]}, 3'b0, b_f, fflags);
                            dpi_fmul(enable, int'(0), a_f, mx_scale_f32(sf_a[s]), 3'b0, a_f, fflags);
                            dpi_fmul(enable, int'(0), b_f, mx_scale_f32(sf_b[s]), 3'b0, b_f, fflags);
                            dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                            dpi_fadd(enable, int'(0), temp, group_prod, 3'b0, group_prod, fflags);
                        end
                    end
                    dpi_fadd(enable, int'(0), group_prod, prod, 3'b0, prod, fflags);
                end
            end
            TCU_MXBF8_ID: begin
                prod = 64'hffffffff00000000;
                for (int s = 0; s < SF; ++s) begin
                    group_prod = 64'hffffffff00000000;
                    for (int j = 0; j < 4; j++) begin
                        if ((((i * 4 + j) * SF) / (N * 4)) == s) begin
                            dpi_f2f(enable, int'(0), int'(5), {56'hffffffffffffff, a_row[i][j * 8 +: 8]}, 3'b0, a_f, fflags);
                            dpi_f2f(enable, int'(0), int'(5), {56'hffffffffffffff, b_col[i][j * 8 +: 8]}, 3'b0, b_f, fflags);
                            dpi_fmul(enable, int'(0), a_f, mx_scale_f32(sf_a[s]), 3'b0, a_f, fflags);
                            dpi_fmul(enable, int'(0), b_f, mx_scale_f32(sf_b[s]), 3'b0, b_f, fflags);
                            dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                            dpi_fadd(enable, int'(0), temp, group_prod, 3'b0, group_prod, fflags);
                        end
                    end
                    dpi_fadd(enable, int'(0), group_prod, prod, 3'b0, prod, fflags);
                end
            end
        `endif
        `ifdef VX_CFG_TCU_FP4_ENABLE
        `ifdef VX_CFG_TCU_MXFP4_ENABLE
            TCU_MXFP4_ID: begin
                prod = 64'hffffffff00000000;
                for (int s = 0; s < SF; ++s) begin
                    group_prod = 64'hffffffff00000000;
                    for (int j = 0; j < 8; j++) begin
                        if ((((i * 8 + j) * SF) / (N * 8)) == s) begin
                            dpi_f2f(enable, int'(0), int'(7), {60'hfffffffffffffff, a_row[i][j * 4 +: 4]}, 3'b0, a_f, fflags);
                            dpi_f2f(enable, int'(0), int'(7), {60'hfffffffffffffff, b_col[i][j * 4 +: 4]}, 3'b0, b_f, fflags);
                            dpi_fmul(enable, int'(0), a_f, mx_scale_f32(sf_a[s]), 3'b0, a_f, fflags);
                            dpi_fmul(enable, int'(0), b_f, mx_scale_f32(sf_b[s]), 3'b0, b_f, fflags);
                            dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                            dpi_fadd(enable, int'(0), temp, group_prod, 3'b0, group_prod, fflags);
                        end
                    end
                    dpi_fadd(enable, int'(0), group_prod, prod, 3'b0, prod, fflags);
                end
            end
        `endif  // VX_CFG_TCU_MXFP4_ENABLE
        `ifdef VX_CFG_TCU_NVFP4_ENABLE
            TCU_NVFP4_ID: begin
                prod = 64'hffffffff00000000;
                for (int s = 0; s < SF; ++s) begin
                    group_prod = 64'hffffffff00000000;
                    for (int j = 0; j < 8; j++) begin
                        if ((((i * 8 + j) * SF) / (N * 8)) == s) begin
                            dpi_f2f(enable, int'(0), int'(7), {60'hfffffffffffffff, a_row[i][j * 4 +: 4]}, 3'b0, a_f, fflags);
                            dpi_f2f(enable, int'(0), int'(7), {60'hfffffffffffffff, b_col[i][j * 4 +: 4]}, 3'b0, b_f, fflags);
                            dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                            dpi_fadd(enable, int'(0), temp, group_prod, 3'b0, group_prod, fflags);
                        end
                    end
                    // UE4M3 block scale: bit 7 is padding, 0x7F/0xFF are NaN.
                    dpi_f2f(enable, int'(0), int'(4), {56'hffffffffffffff, sf_a[s] & 8'h7f}, 3'b0, a_f, fflags);
                    dpi_f2f(enable, int'(0), int'(4), {56'hffffffffffffff, sf_b[s] & 8'h7f}, 3'b0, b_f, fflags);
                    dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                    dpi_fmul(enable, int'(0), group_prod, temp, 3'b0, group_prod, fflags);
                    dpi_fadd(enable, int'(0), group_prod, prod, 3'b0, prod, fflags);
                end
            end
        `endif  // VX_CFG_TCU_NVFP4_ENABLE
        `ifdef VX_CFG_TCU_LNSF4_ENABLE
            TCU_LNSF4_ID: begin
                prod = 64'hffffffff00000000;
                for (int s = 0; s < SF; ++s) begin
                    group_prod = 64'hffffffff00000000;
                    for (int j = 0; j < 8; j++) begin
                        if ((((i * 8 + j) * SF) / (N * 8)) == s) begin
                            dpi_f2f(enable, int'(0), int'(7), {60'hfffffffffffffff, a_row[i][j * 4 +: 4]}, 3'b0, a_f, fflags);
                            dpi_f2f(enable, int'(0), int'(7), {60'hfffffffffffffff, b_col[i][j * 4 +: 4]}, 3'b0, b_f, fflags);
                            dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                            dpi_fadd(enable, int'(0), temp, group_prod, 3'b0, group_prod, fflags);
                        end
                    end
                    dpi_f2f(enable, int'(0), int'(8), {56'hffffffffffffff, sf_a[s]}, 3'b0, a_f, fflags);
                    dpi_f2f(enable, int'(0), int'(8), {56'hffffffffffffff, sf_b[s]}, 3'b0, b_f, fflags);
                    dpi_fmul(enable, int'(0), a_f, b_f, 3'b0, temp, fflags);
                    dpi_fmul(enable, int'(0), group_prod, temp, 3'b0, group_prod, fflags);
                    dpi_fadd(enable, int'(0), group_prod, prod, 3'b0, prod, fflags);
                end
            end
        `endif  // VX_CFG_TCU_LNSF4_ENABLE
        `endif  // VX_CFG_TCU_FP4_ENABLE
        `endif  // VX_CFG_TCU_MX_ENABLE
        `ifdef VX_CFG_TCU_INT8_ENABLE
            TCU_I8_ID: begin
                prod = 0;
                for (int j = 0; j < 4; j++) begin
                    prod += $signed({{24{a_row[i][8 * j + 7]}}, a_row[i][8 * j +: 8]}) * $signed({{24{b_col[i][8 * j + 7]}}, b_col[i][8 * j +: 8]});
                end
            end
            TCU_U8_ID: begin
                prod = 0;
                for (int j = 0; j < 4; j++) begin
                    prod += a_row[i][8 * j +: 8] * b_col[i][8 * j +: 8];
                end
            end
        `endif
        `ifdef VX_CFG_TCU_INT4_ENABLE
            TCU_I4_ID: begin
                prod = 0;
                for (int j = 0; j < 8; j++) begin
                    prod += $signed({{28{a_row[i][4 * j + 3]}}, a_row[i][4 * j +: 4]}) * $signed({{28{b_col[i][4 * j + 3]}}, b_col[i][4 * j +: 4]});
                end
            end
            TCU_U4_ID: begin
                prod = 0;
                for (int j = 0; j < 8; j++) begin
                    prod += a_row[i][4 * j +: 4] * b_col[i][4 * j +: 4];
                end
            end
        `endif
            default: begin
                prod = 'x;
            end
            endcase
        end

        VX_pipe_register #(
            .DATAW (32),
            .DEPTH (FMUL_LATENCY)
        ) pipe_mult (
            .clk      (clk),
            .reset    (reset),
            .enable   (enable),
            .data_in  (prod[31:0]),
            .data_out (mult_result[i])
        );
    end

    wire [31:0] delayed_c;
    wire delayed_is_int;

    VX_pipe_register #(
        .DATAW (1 + 32),
        .DEPTH (FMUL_LATENCY)
    ) pipe_c (
        .clk     (clk),
        .reset   (reset),
        .enable  (enable),
        .data_in ({fmt_s[4], c_val[31:0]}),
        .data_out({delayed_is_int, delayed_c})
    );

    //floating point accumulator
    reg [63:0] acc_f;
    reg [4:0] fflags;
    `UNUSED_VAR(fflags);
    `UNUSED_VAR(acc_f[63:32]);
    always_comb begin
        acc_f = 64'hffffffff00000000;

        //adder chain
        for (int i = 0; i < N; ++i) begin
            dpi_fadd(enable, int'(0), {32'hffffffff, mult_result[i]}, acc_f, 3'b0, acc_f, fflags);
        end

        //addend addition
        dpi_fadd(enable, int'(0), {32'hffffffff, delayed_c}, acc_f, 3'b0, acc_f, fflags);
    end

    //integer accumulator
    reg [31:0] acc_i;
    always_comb begin
        acc_i = 0;
        for (int i = 0; i < N; ++i) begin
            acc_i = acc_i + mult_result[i];
        end
        acc_i += delayed_c;
    end

    VX_pipe_register #(
        .DATAW (32),
        .DEPTH (FACC_LATENCY)
    ) pipe_acc (
        .clk     (clk),
        .reset   (reset),
        .enable  (enable),
        .data_in (delayed_is_int ? acc_i : acc_f[31:0]),
        .data_out(d_val)
    );

endmodule
