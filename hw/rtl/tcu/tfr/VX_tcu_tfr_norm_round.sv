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

module VX_tcu_tfr_norm_round import VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter WA = 30,
    parameter EXP_W = 10,
    parameter C_HI_W = 8,
    // 2 registers the normalized sum and its exponent ahead of the rounding
    parameter LATENCY = 1
) (
    input wire          clk,
    input wire          enable,
    input wire          valid_in,
    input wire [31:0]   req_id,
    input wire [EXP_W-1:0] max_exp,
    // Subnormal placement, from max_exp alone (VX_tcu_fedp_tfr): a marker
    // that caps the leading-zero count, or a right shift when it is negative.
    input wire [WA-1:0] sub_marker,
    input wire          sub_right,
    input wire [$clog2(WA+1)-1:0] sub_rshift,
    input wire [WA-1:0] acc_sig,   // Sum magnitude
    input wire          acc_sign,  // Sum sign
    input wire [C_HI_W-1:0] cval_hi,
    input wire          is_int,
    input wire          sticky_in,
    input fedp_excep_t  exceptions,
    output wire [31:0]  result
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_VAR ({clk, req_id, valid_in, is_int, cval_hi})

    `STATIC_ASSERT (LATENCY == 1 || LATENCY == 2, ("invalid parameter: LATENCY=%0d", LATENCY))
    `STATIC_ASSERT (WA <= 128, ("accumulator wider than the exponent bias: WA=%0d", WA))

    // The accumulator resolves the sum in sign-magnitude form, so the leading
    // zero count runs directly on the exact magnitude: no abs conversion, no
    // prediction slack, and the normalized MSB lands on bit WA-1 (below it
    // only for a subnormal).
    wire sum_sign_w = acc_sign;
    wire [WA-1:0] abs_sum_w = acc_sig;
    wire zero_sum_w = ~|acc_sig;

    localparam LZ_W = $clog2(WA);
    localparam RS_W = $clog2(WA + 1);

    wire [LZ_W-1:0] lz_count;
    VX_lzc #(
        .N(WA)
    ) lzc_inst (
        .data_in   (abs_sum_w | sub_marker),
        .data_out  (lz_count),
        `UNUSED_PIN (valid_out)
    );

    // Parallel exponent calculation: norm_exp_base = max_exp - (lz_count + 128)
    wire signed [EXP_W-1:0] norm_exp_base_w;
    wire signed [EXP_W-1:0] norm_exp_base;
    wire signed [EXP_W-1:0] norm_exp_plus1;

    // lz_count < 128, so OR-ing in the 128 is the sum without a carry chain
    wire [EXP_W-1:0] sub_term = EXP_W'(lz_count) | EXP_W'(128);
    VX_ks_adder #(
        .N(EXP_W),
        .BYPASS (`FORCE_BUILTIN_ADDER(EXP_W))
    ) exp_sub (
        .cin   (1'b1),
        .dataa (max_exp),
        .datab (~sub_term),
        .sum   (norm_exp_base_w),
        `UNUSED_PIN (cout)
    );

    // Normalization shift: exact count (capped by the marker), fixed window.
    wire [WA-1:0] left_sum_w = abs_sum_w << lz_count;

    // Below exponent 1 even before normalization: shift right, lost bits to sticky.
    wire [WA-1:0] right_sum_w = abs_sum_w >> sub_rshift;
    wire [WA-1:0] right_lost  = abs_sum_w << (RS_W'(WA) - sub_rshift);

    wire [WA-1:0] shifted_sum_w = sub_right ? right_sum_w : left_sum_w;
    wire          sticky_w      = sticky_in | (sub_right & (|right_lost));

    // The rounding and the result packing see the normalized sum at the cut.
    wire                 sum_sign;
    wire [WA-1:0]        abs_sum;
    wire                 zero_sum;
    wire [WA-1:0]        shifted_sum;
    wire                 sticky_c;
    fedp_excep_t         exceptions_c;
    wire                 is_int_c;
    wire [C_HI_W-1:0]    cval_hi_c;
    wire                 valid_c;
    wire [31:0]          req_id_c;
    VX_pipe_register #(
        .DATAW (1 + WA + 1 + WA + EXP_W + 1 + $bits(fedp_excep_t) + 1 + C_HI_W + 1 + 32),
        .DEPTH (LATENCY - 1)
    ) pipe_cut (
        .clk      (clk),
        .reset    (1'b0),
        .enable   (enable),
        .data_in  ({sum_sign_w, abs_sum_w, zero_sum_w, shifted_sum_w, norm_exp_base_w, sticky_w, exceptions,   is_int,   cval_hi,   valid_in, req_id}),
        .data_out ({sum_sign,   abs_sum,   zero_sum,   shifted_sum,   norm_exp_base,   sticky_c, exceptions_c, is_int_c, cval_hi_c, valid_c,  req_id_c})
    );
    `UNUSED_VAR ({valid_c, req_id_c, is_int_c, cval_hi_c, abs_sum})

    assign norm_exp_plus1 = norm_exp_base + EXP_W'(1'b1);

    wire [26:0] aligned_bits = shifted_sum[WA-1 -: 27];

    // Below the normal range: the placement left the hidden bit clear.
    wire unf_base = ~shifted_sum[WA-1];

    // The rounding: a subnormal sum arrives already on its grid.
    wire [23:0] norm_man   = aligned_bits[26:3];
    wire        guard_bit  = aligned_bits[2];
    wire        sticky_bit = aligned_bits[1] | aligned_bits[0] | (|shifted_sum[WA-27:0]) | sticky_c;
    wire        lsb_bit    = norm_man[0];
`ifdef VX_CFG_TCU_ROUND_MODE_RTZ
    // Truncation: the discarded bits never round the magnitude up.
    wire round_up = 1'b0;
    `UNUSED_VAR ({guard_bit, lsb_bit, sticky_bit})
`else
    wire round_up = guard_bit && (sticky_bit || lsb_bit);
`endif

    // Parallel rounding (select-add: the incremented mantissa is computed
    // alongside the round decision, a mux picks the outcome)
    wire [24:0] man_plus_zero = {1'b0, norm_man};
    wire [24:0] man_plus_one;
    VX_ks_adder #(
        .N(25),
        .BYPASS (`FORCE_BUILTIN_ADDER(25))
    ) round_adder (
        .cin   (1'b1),
        .dataa (man_plus_zero),
        .datab (25'd0),
        .sum   (man_plus_one),
        `UNUSED_PIN (cout)
    );

    wire [24:0] rounded_sig_full = round_up ? man_plus_one : man_plus_zero;
    wire carry_out = rounded_sig_full[24];

    // A subnormal that rounds up into bit 23 becomes the smallest normal.
    wire [22:0] final_man = carry_out ? rounded_sig_full[23:1] : rounded_sig_full[22:0];
    wire [7:0]  sub_exp   = {7'd0, rounded_sig_full[23]};

    // Final exponent and exception. The range checks run beside the
    // rounding, on both exponents the rounding carry chooses between, and
    // the carry selects their outcome.
    wire [7:0] final_exp = carry_out ? norm_exp_plus1[7:0] : norm_exp_base[7:0];

    wire ovf_base = (norm_exp_base >= 255);
    wire ovf_plus1 = (norm_exp_plus1 >= 255);
    wire exp_underflow = unf_base;
    wire exp_overflow  = ~unf_base & (carry_out ? ovf_plus1 : ovf_base);
    wire [7:0] packed_exp = exp_underflow ? sub_exp : final_exp;

    wire [31:0] fp_nan_result = {1'b0, 8'hFF, 1'b1, 22'd0};
    wire [31:0] fp_inf_result = {exceptions_c.sign, 8'hFF, 23'd0};
    wire [31:0] fp_zero_result = {sum_sign, 8'd0, 23'd0};
`ifdef VX_CFG_TCU_ROUND_MODE_RTZ
    wire [31:0] fp_overflow_result = {sum_sign, 8'hFE, {23{1'b1}}};
`else
    wire [31:0] fp_overflow_result = {sum_sign, 8'hFF, 23'd0};
`endif
    wire [31:0] fp_normal_result = {sum_sign, packed_exp, final_man};

    logic [31:0] fp_result;
    always_comb begin
        if (exceptions_c.is_nan) begin
            fp_result = fp_nan_result;
        end else if (exceptions_c.is_inf) begin
            fp_result = fp_inf_result;
        end else begin
            if (zero_sum) begin
                 fp_result = fp_zero_result;
            end else if (exp_overflow) begin
                 fp_result = fp_overflow_result;
            end else begin
                 fp_result = fp_normal_result;
            end
        end
    end

`ifdef TCU_TFR_INT_ENABLE
    // Integer handling: reconstruct the two's-complement sum
    wire [WA-1:0] acc_tc = sum_sign ? (-abs_sum) : abs_sum;

    wire [6:0] ext_acc_int = 7'($signed(acc_tc[WA-1:25]));
    wire [6:0] int_hi;
    VX_ks_adder #(
        .N (7),
        .BYPASS (`FORCE_BUILTIN_ADDER(7))
    ) int_adder (
        .cin   (0),
        .dataa (ext_acc_int),
        .datab (cval_hi_c),
        .sum   (int_hi),
        `UNUSED_PIN (cout)
    );

    wire [31:0] int_result = {int_hi, acc_tc[24:0]};

    assign result = is_int_c ? int_result : fp_result;
`else
    assign result = fp_result;
`endif

`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (valid_in && !is_int && !zero_sum_w
         && !exceptions.is_nan && !exceptions.is_inf) begin
            `ASSERT((sub_marker != '0) || shifted_sum_w[WA-1],
                ("%t: %s FEDP-NORM(%0d): normalized MSB missing, mag=0x%0h lzc=%0d",
                 $time, INSTANCE_ID, req_id, acc_sig, lz_count));
        end
    end
`endif

`ifdef DBG_TRACE_TCU
    always_ff @(posedge clk) begin
        if (valid_c) begin
            `TRACE(4, ("%t: %s FEDP-NORM(%0d): is_int=%b, abs_sum=0x%0h, sign=%b, norm_exp=%0d, shifted=0x%0h, G=%b, S=%b, Rup=%b, carry=%b, final_exp=%0d, result=0x%0h\n",
                $time, INSTANCE_ID, req_id_c, is_int_c, abs_sum, sum_sign, norm_exp_base, shifted_sum, guard_bit, sticky_bit, round_up, carry_out, final_exp, result));
        end
    end
`endif

endmodule
