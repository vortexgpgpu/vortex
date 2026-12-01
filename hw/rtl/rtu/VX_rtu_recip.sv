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

// VX_rtu_recip — F32 reciprocal (1/x) for the ray-setup datapath (inv_d = 1/dir),
// with two interchangeable backends selected by BACKEND:
//
//   LUT_NR   : the portable default — a VX_fdiv_unit doing 1.0/x. Full
//              Newton-Raphson in LUTs, 0 DSP (the fabric-heavy baseline).
//   DSP_SEED : a seed-table reciprocal — a BlockRAM seed ROM gives ~10 bits of
//              1/significand, refined by two Newton-Raphson steps whose multiplies
//              map to DSP48. Trades ~2K LUT/unit onto the idle BRAM + DSP blocks.
//              ~9e-8 max relative error (well inside the RTU's 1e-4 tolerance).
//
// A zero (or, flushed, subnormal) operand returns +FLT_MAX rather than inf: a
// slab along a zero direction component then stays finite, (b - o) * FLT_MAX,
// instead of 0 * inf = NaN.
//
// The input is presented combinationally and held stable for the whole setup
// span by the scheduler; the result is a fixed-latency pipeline output, valid
// after the backend's pipeline depth (DSP_SEED: 9 stages; the scheduler's RECIP_LAT).

`include "VX_define.vh"

module VX_rtu_recip import VX_gpu_pkg::*, VX_fpu_pkg::*; #(
    parameter LATENCY  = `VX_CFG_RTU_FDIV_LATENCY, // divide-unit depth (vendor 28 / soft 17)
    parameter DSP_SEED = 0                    // 0: LUT_NR (default) | 1: DSP_SEED
) (
    input  wire        clk,
    input  wire        reset,
    input  wire        enable,
    input  wire        mask,
    input  wire [31:0] x,                     // operand (dir component)
    output wire [31:0] result                 // 1 / x (+FLT_MAX for x == 0)
);
    localparam [31:0] F32_MAX = 32'h7F7FFFFF;

    // DSP-seed ROM contents (see g_dsp_seed). Module scope: a constant
    // function inside a generate block cannot be called in a constant expression.
    localparam SEED_KIDX    = 10;
    localparam SEED_ENTRIES = 1 << SEED_KIDX;
    typedef logic [SEED_ENTRIES-1:0][31:0] seed_rom_t;
    function automatic seed_rom_t seed_gen();
        seed_rom_t r;
        logic [63:0] d, num;
        num = (64'd1 << 33) * SEED_ENTRIES;
        for (int i = 0; i < SEED_ENTRIES; i++) begin
            d    = 64'(2*SEED_ENTRIES + 2*i + 1);
            r[i] = 32'((num + d) / (2 * d));
        end
        return r;
    endfunction

    if (DSP_SEED != 0) begin : g_dsp_seed
        `UNUSED_VAR (mask)
        `UNUSED_VAR (reset)
        // ── seed ROM: 1/a for a = 1.fraction in [1,2), indexed by the top 10
        //    fraction bits, stored as Q1.31 (value = entry / 2^31, in (0.5,1]). ──
        localparam KIDX = SEED_KIDX;
        // round(2^31 / a) in exact integer arithmetic. Substituting
        // a = (2*SEED_N + 2i + 1) / (2*SEED_N) gives
        //     round(2^32 * SEED_N / d) == (2^33*SEED_N + d) / (2*d),  d odd
        // which is bit-identical to the float form for every entry: d is odd
        // and > 1, so 2^33*SEED_N/d is never a half-integer and the exact and
        // double-rounded results cannot disagree. Written this way because
        // yosys rejects `real` outright (TOK_REAL), and the ASIC flow needs
        // this module to elaborate. Filled by seed_gen() above, not an initial
        // block: CIRCT (Beacon, logic_gate) cannot map an array an initial block fills.
        localparam seed_rom_t SEED_ROM = seed_gen();

        // S0: unpack the operand
        wire        s0_sign = x[31];
        wire [7:0]  s0_exp  = x[30:23];
        wire [22:0] s0_frac = x[22:0];
        wire [23:0] s0_A    = {1'b1, s0_frac};           // significand a*2^23
        wire [30:0] s0_afx  = {s0_A, 7'b0};              // a in Q2.30
        wire        s0_inf  = (s0_exp == 8'h00);         // 1/0 -> FLT_MAX
        wire        s0_zero = (s0_exp == 8'hFF);         // 1/inf -> 0, 1/NaN -> NaN
        wire        s0_nan  = s0_zero && (s0_frac != 23'd0);
        wire [KIDX-1:0] s0_idx = s0_frac[22 -: KIDX];

        reg        s1_sign, s1_inf, s1_zero, s1_nan;
        reg [7:0]  s1_exp;
        reg [30:0] s1_afx;
        reg [31:0] s1_y;                                 // seed, Q1.31
        always_ff @(posedge clk) if (enable) begin
            s1_sign <= s0_sign; s1_inf <= s0_inf; s1_zero <= s0_zero; s1_nan <= s0_nan;
            s1_exp  <= s0_exp;  s1_afx <= s0_afx;
            s1_y    <= SEED_ROM[s0_idx];                 // registered ROM read -> BRAM
        end

        // NR step 1:  p = a*y (Q2.30);  t = 2 - p;  y = y*(2 - a*y)
        wire [62:0] s1_ay = s1_afx * s1_y;               // -> DSP (31b * 32b)
        wire [31:0] s1_p  = 32'(s1_ay >> 31);            // a*y  (Q2.30)
        // Each NR step's product is registered before its 2 - p, so the
        // multiply and the subtract are not one cycle's path. It costs two
        // cycles on each reciprocal (the scheduler's RECIP_LAT is 7), inside
        // the ray set-up's divide latency.
        reg        s1b_sign, s1b_inf, s1b_zero, s1b_nan;
        reg [7:0]  s1b_exp;
        reg [30:0] s1b_afx;
        reg [31:0] s1b_y, s1b_p;
        always_ff @(posedge clk) if (enable) begin
            s1b_sign <= s1_sign; s1b_inf <= s1_inf; s1b_zero <= s1_zero; s1b_nan <= s1_nan;
            s1b_exp  <= s1_exp;  s1b_afx <= s1_afx;
            s1b_y    <= s1_y;    s1b_p   <= s1_p;
        end
        wire [31:0] s1_t  = 32'h8000_0000 - s1b_p;       // 2 - p  (2 == 2^31 in Q2.30)
        reg        s2_sign, s2_inf, s2_zero, s2_nan;
        reg [7:0]  s2_exp;
        reg [30:0] s2_afx;
        reg [31:0] s2_y0, s2_t;
        always_ff @(posedge clk) if (enable) begin
            s2_sign <= s1b_sign; s2_inf <= s1b_inf; s2_zero <= s1b_zero; s2_nan <= s1b_nan;
            s2_exp  <= s1b_exp;  s2_afx <= s1b_afx;
            s2_y0   <= s1b_y;    s2_t   <= s1_t;
        end
        // The 32b x 32b products of y*(2-p) are registered once more, so the
        // DSP's own pipeline register holds them before the cascade's carry
        // add (U55C: s2_yt -> s3_y1 at 13 levels, -0.015 ns at 300 MHz).
        wire [63:0] s2_yt = s2_y0 * s2_t;                // -> DSP (32b * 32b)
        reg        s2b_sign, s2b_inf, s2b_zero, s2b_nan;
        reg [7:0]  s2b_exp;
        reg [30:0] s2b_afx;
        reg [63:0] s2b_yt;
        always_ff @(posedge clk) if (enable) begin
            s2b_sign <= s2_sign; s2b_inf <= s2_inf; s2b_zero <= s2_zero; s2b_nan <= s2_nan;
            s2b_exp  <= s2_exp;  s2b_afx <= s2_afx;  s2b_yt <= s2_yt;
        end
        wire [31:0] s2_y1 = 32'(s2b_yt >> 30);           // y*(2-a*y)  (Q1.31)
        `UNUSED_VAR ({s2b_yt[63:62], s2b_yt[29:0]})
        reg        s3_sign, s3_inf, s3_zero, s3_nan;
        reg [7:0]  s3_exp;
        reg [30:0] s3_afx;
        reg [31:0] s3_y1;
        always_ff @(posedge clk) if (enable) begin
            s3_sign <= s2b_sign; s3_inf <= s2b_inf; s3_zero <= s2b_zero; s3_nan <= s2b_nan;
            s3_exp  <= s2b_exp;  s3_afx <= s2b_afx;  s3_y1 <= s2_y1;
        end

        // NR step 2
        wire [62:0] s3_ay = s3_afx * s3_y1;              // -> DSP (31b * 32b)
        wire [31:0] s3_p  = 32'(s3_ay >> 31);
        reg        s3b_sign, s3b_inf, s3b_zero, s3b_nan;
        reg [7:0]  s3b_exp;
        reg [31:0] s3b_y1, s3b_p;
        always_ff @(posedge clk) if (enable) begin
            s3b_sign <= s3_sign; s3b_inf <= s3_inf; s3b_zero <= s3_zero; s3b_nan <= s3_nan;
            s3b_exp  <= s3_exp;  s3b_y1 <= s3_y1;   s3b_p <= s3_p;
        end
        wire [31:0] s3_t  = 32'h8000_0000 - s3b_p;
        reg        s4_sign, s4_inf, s4_zero, s4_nan;
        reg [7:0]  s4_exp;
        reg [31:0] s4_y1, s4_t;
        always_ff @(posedge clk) if (enable) begin
            s4_sign <= s3b_sign; s4_inf <= s3b_inf; s4_zero <= s3b_zero; s4_nan <= s3b_nan;
            s4_exp  <= s3b_exp;  s4_y1 <= s3b_y1;   s4_t <= s3_t;
        end
        wire [63:0] s4_yt = s4_y1 * s4_t;                // -> DSP (32b * 32b)
        reg        s4b_sign, s4b_inf, s4b_zero, s4b_nan;
        reg [7:0]  s4b_exp;
        reg [63:0] s4b_yt;
        always_ff @(posedge clk) if (enable) begin
            s4b_sign <= s4_sign; s4b_inf <= s4_inf; s4b_zero <= s4_zero; s4b_nan <= s4_nan;
            s4b_exp  <= s4_exp;  s4b_yt <= s4_yt;
        end
        wire [31:0] s4_y2 = 32'(s4b_yt >> 30);           // 1/a in Q1.31
        `UNUSED_VAR ({s4b_yt[63:62], s4b_yt[29:0]})
        reg        s5_sign, s5_inf, s5_zero, s5_nan;
        reg [7:0]  s5_exp;
        reg [31:0] s5_y2;
        always_ff @(posedge clk) if (enable) begin
            s5_sign <= s4b_sign; s5_inf <= s4b_inf; s5_zero <= s4b_zero; s5_nan <= s4b_nan;
            s5_exp  <= s4b_exp;  s5_y2 <= s4_y2;
        end

        // Normalize + pack:  1/a in (0.5,1] -> significand 2/a in (1,2], exp-1.
        wire [32:0] s5_2y  = {s5_y2, 1'b0};              // 2y, value = s5_2y/2^31
        wire [32:0] s5_dw  = s5_2y - 33'h8000_0000;      // (2y - 1)
        wire [31:0] s5_d   = s5_dw[31:0];
        `UNUSED_VAR (s5_dw[32])
        `UNUSED_VAR (s5_d[6:0])
        wire [23:0] s5_fr  = s5_d[31:8] + {23'b0, s5_d[7]};  // round to 23 frac bits
        wire [8:0]  s5_exf = 9'd253 - {1'b0, s5_exp};
        `UNUSED_VAR (s5_exf[8])
        wire        s5_ovf = s5_fr[23];                  // 2y rounded up to 2.0
        wire [7:0]  s5_expf = s5_ovf ? (s5_exf[7:0] + 8'd1) : s5_exf[7:0];
        wire [22:0] s5_frac = s5_ovf ? 23'd0 : s5_fr[22:0];
        assign result = s5_inf  ? F32_MAX
                      : s5_nan  ? 32'h7FC00000
                      : s5_zero ? {s5_sign, 8'h00, 23'd0}
                      :           {s5_sign, s5_expf, s5_frac};
        `UNUSED_PARAM (LATENCY)
    end else begin : g_lut_nr
        // portable baseline: 1.0 / x via the shared divide unit — vendor xil_fdiv
        // on Vivado (USE_DSP=VX_CFG_RTU_USE_DSP, LATENCY 28), soft NR in sim (17).
        wire [31:0] quot;
        VX_fdiv_unit #(
            .USE_DSP        (`VX_CFG_RTU_USE_DSP),
            .LATENCY        (LATENCY),
            .SUBNORM_ENABLE (0),
            .EXCEPT_ENABLE  (1)
        ) u_recip (
            .clk     (clk),
            .reset   (reset),
            .enable  (enable),
            .mask    (mask),
            .fmt     (INST_FMT_S),
            .frm     (INST_FRM_RNE),
            .dataa   (32'h3F800000 /*1.0*/),
            .datab   (x),
            .result  (quot),
            `UNUSED_PIN (fflags)
        );
        wire x_zero_q;
        VX_shift_register #(
            .DATAW (1),
            .DEPTH (LATENCY)
        ) sr_zero (
            .clk      (clk),
            .reset    (reset),
            .enable   (enable),
            .data_in  (x[30:23] == 8'd0),
            .data_out (x_zero_q)
        );
        assign result = x_zero_q ? F32_MAX : quot;
    end

endmodule
