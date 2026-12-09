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

// Single-lane pipelined FSQRT (pure RTL, single-function).
//
// Specialization of VX_fdivsqrt_unit with the DIV path removed: the same
// radix-2 carry-save NR recurrence on the partial root S, sized for the widest
// supported format (SUPER = F64 when FLEN>=64, else F32). Only the front
// (unpack) and back (extract/round/pack) stages are format-aware:
//   - the radicand is unpacked at its active format (F32/F64) and the
//     normalized significand is LEFT-justified into the SUPER significand,
//   - the exponent is tracked in the ACTIVE format's frame (bias/range), so
//     an F32 op rounds ONCE at 24-bit precision (no double rounding) and
//     under/overflows at the F32 boundary.
//
// Pipeline: 1 PRE + 1 INI + NR_STAGES SRT + 1 CONV + 1 NRM.
//   SUPER=F32: NR_STAGES=13 -> LATENCY 17
//   SUPER=F64: NR_STAGES=28 -> LATENCY 32
//
// SQRT: NR radix-2 with W and S (partial root) scaled x2^SCALE_SQRT.
//   SCALE_SQRT is chosen by SUPER_SIG parity so the per-stage ULP schedule
//   lands on the same endpoints (step-B ULP last = 2 for NRO=0, 1 for NRO=1).

`include "VX_fpu_define.vh"

module VX_fsqrt_unit_rtl import VX_gpu_pkg::*, VX_fpu_pkg::*; #(
    parameter LATENCY = 17,
    parameter FLEN    = 32,
    // Reserved for a future vendor/DSP backend select. The SRT datapath has no
    // multiplier, so it is a no-op here; accepted for a uniform FPU unit API.
    parameter USE_DSP = 0,
    // 1: full IEEE subnormal support. 0: flush-to-zero (DAZ subnormal radicand to
    //    signed zero + FTZ subnormal results) for area. Use 0 for relaxed paths.
    parameter SUBNORM_ENABLE = 1,
    // 1: detect NaN/inf + produce IEEE special results + fflags. 0: assume finite
    //    operands; drop the exception cone and tie fflags to 0 (area).
    parameter EXCEPT_ENABLE = 1,
    // 1: one NR step per pipeline stage, and the rounding in a stage of its own
    //    (Fmax: LATENCY + NR_STAGES + 1); the same results. 0: two NR steps per stage.
    parameter SPLIT = 0
) (
    input  wire clk,
    input  wire reset,
    input  wire enable,
    input  wire mask,

    input  wire [INST_FMT_BITS-1:0] fmt,
    input  wire [INST_FRM_BITS-1:0] frm,

    input  wire [FLEN-1:0] dataa,   // radicand

    output wire [FLEN-1:0] result,
    output wire [`FP_FLAGS_BITS-1:0] fflags
);
    localparam HAS_D     = (FLEN >= 64);
    wire is_d = HAS_D && (fmt == INST_FMT_D);
    `UNUSED_VAR (fmt)
    `UNUSED_PARAM (USE_DSP)

    // ---- SUPER (widest) format the datapath is built for ----
    localparam SUPER_MAN = HAS_D ? 52 : 23;
    localparam SUPER_SIG = SUPER_MAN + 1;                 // 24 / 53

    localparam PRE_LATENCY  = 1;
    localparam INI_LATENCY  = 1;
    localparam CONV_LATENCY = 1;
    localparam NRM_LATENCY  = 1;
    localparam RND_LATENCY  = (SPLIT != 0) ? 1 : 0;

    // carry-save working-width scale: the partial remainder spans SQRT_LEAD + 3
    // bits (sign + 2 S), so one more than the root's scale (F32 5, F64 6).
    localparam SCALE_SQRT = (SUPER_SIG % 2 == 1) ? 5 : 4; // even SIG->4 (F32), odd->5 (F64)
    localparam SCALE_W    = SCALE_SQRT + 1;

    localparam W_BITS   = SUPER_SIG + SCALE_W + 1;        // 30 / 60
    localparam CS_BITS  = W_BITS + 1;                     // 31 / 61: carry-save component width
    localparam NR_BITS  = (SUPER_SIG + 2) + ((SUPER_SIG + 2) % 2); // even: 26 / 56
    localparam NR_STAGES = NR_BITS / 2;
    localparam NSRT     = (SPLIT != 0) ? NR_BITS : NR_STAGES;  // SRT pipeline stages                  // 13 / 28
    localparam EXP_W    = HAS_D ? 14 : 10;               // signed exponent working width

    // SQRT scaled-S leading-bit position: S in [2^SQRT_LEAD, 2^(SQRT_LEAD+1))
    localparam SQRT_LEAD = SUPER_SIG + SCALE_SQRT - 1;   // 27 / 57

    `STATIC_ASSERT(LATENCY == (PRE_LATENCY + INI_LATENCY + NSRT + CONV_LATENCY + RND_LATENCY + NRM_LATENCY), ("VX_fsqrt_unit: LATENCY must be %0d, got %0d", PRE_LATENCY+INI_LATENCY+NSRT+CONV_LATENCY+RND_LATENCY+NRM_LATENCY, LATENCY))

    reg [LATENCY-1:0] mask_pipe;
    always @(posedge clk) begin
        if (reset) begin
            mask_pipe <= '0;
        end else if (enable) begin
            mask_pipe <= {mask_pipe[LATENCY-2:0], mask};
        end
    end
    wire valid_ini  = mask_pipe[PRE_LATENCY-1];
    wire valid_conv = mask_pipe[PRE_LATENCY+INI_LATENCY+NSRT-1];
    wire valid_rnd  = mask_pipe[PRE_LATENCY+INI_LATENCY+NSRT+CONV_LATENCY-1];
    wire valid_nrm  = mask_pipe[PRE_LATENCY+INI_LATENCY+NSRT+CONV_LATENCY+RND_LATENCY-1];

    // ---- SRT state vector layout ----
    localparam EXC_LO  = 0;
    localparam FRM_LO  = EXC_LO  + 5;
    localparam SGN_LO  = FRM_LO  + INST_FRM_BITS;
    localparam EXP_LO  = SGN_LO  + 1;
    localparam DS_LO   = EXP_LO  + EXP_W;                 // S (partial root)
    localparam W_LO    = DS_LO   + W_BITS;                // Ws (CS_BITS wide)
    localparam WC_LO   = W_LO    + CS_BITS;               // Wc (CS_BITS wide)
    localparam NRO_LO  = WC_LO   + CS_BITS;               // nr_offset
    localparam ISD_LO  = NRO_LO  + 1;                     // is_double
    localparam STAGE_W = ISD_LO  + 1;

    // =========================================================================
    // Active-format unpack: classify, LZC-normalize the active significand, then
    // LEFT-justify it into the SUPER significand. Exponent stays in active frame.
    // =========================================================================
    wire [EXP_W-1:0] BIAS = is_d ? EXP_W'(1023) : EXP_W'(127);

    // DAZ: flush a subnormal radicand to signed zero when subnormals are disabled
    // (the input LZC normalizer then goes dead and is pruned).
    localparam DAZ = (SUBNORM_ENABLE == 0);
    wire [FLEN-1:0] da;
    if (HAS_D) begin : g_daz
        wire as = is_d ? ((dataa[62:52]=='0) && (|dataa[51:0])) : ((dataa[30:23]=='0) && (|dataa[22:0]));
        assign da = (DAZ & as) ? {dataa[FLEN-1], {(FLEN-1){1'b0}}} : dataa;
    end else begin : g_daz_s
        wire as = (dataa[30:23]=='0) && (|dataa[22:0]);
        assign da = (DAZ & as) ? {dataa[31], 31'b0} : dataa;
    end

    // -- raw active field extraction --
    wire s_a = is_d ? da[FLEN-1] : da[31];

    // active exponent / mantissa selectors and classification
    wire ea_allones, ea_zero, ma_nz, ma_q;
    wire [SUPER_SIG-1:0] siga_ljn;   // normalized, left-justified into SUPER_SIG
    wire signed [EXP_W-1:0] exp_a;

    // --- F32 view ---
    wire        f32a_z  = (da[30:23] == 8'd0) && (da[22:0] == 23'd0);
    wire        f32a_sub= (da[30:23] == 8'd0) && (da[22:0] != 23'd0);
    wire [23:0] f32a_sig = {~(f32a_z | f32a_sub), da[22:0]};
    wire [4:0]  f32a_lzc;
    wire f32a_lvld;
    VX_lzc #(.N(24)) lz_f32a (.data_in(f32a_sig), .data_out(f32a_lzc), .valid_out(f32a_lvld));
    wire [23:0] f32a_norm = f32a_sub ? (f32a_sig << f32a_lzc) : f32a_sig;
    wire signed [EXP_W-1:0] f32a_exp = f32a_sub ? (EXP_W'(1) - EXP_W'(f32a_lzc)) : f32a_z ? '0 : EXP_W'(da[30:23]);
    `UNUSED_VAR (f32a_lvld)

    if (HAS_D) begin : g_unpack_d
        wire        f64a_z  = (da[62:52] == 11'd0) && (da[51:0] == 52'd0);
        wire        f64a_sub= (da[62:52] == 11'd0) && (da[51:0] != 52'd0);
        wire [52:0] f64a_sig = {~(f64a_z | f64a_sub), da[51:0]};
        wire [5:0]  f64a_lzc;
        wire f64a_lvld;
        VX_lzc #(.N(53)) lz_f64a (.data_in(f64a_sig), .data_out(f64a_lzc), .valid_out(f64a_lvld));
        wire [52:0] f64a_norm = f64a_sub ? (f64a_sig << f64a_lzc) : f64a_sig;
        wire signed [EXP_W-1:0] f64a_exp = f64a_sub ? (EXP_W'(1) - EXP_W'(f64a_lzc)) : f64a_z ? '0 : EXP_W'(da[62:52]);
        `UNUSED_VAR (f64a_lvld)

        assign ea_allones = is_d ? (&da[62:52]) : (&da[30:23]);
        assign ea_zero    = is_d ? f64a_z  : f32a_z;
        assign ma_nz      = is_d ? (|da[51:0]) : (|da[22:0]);
        assign ma_q       = is_d ? da[51] : da[22];   // quiet bit (msb of man)
        assign siga_ljn   = is_d ? f64a_norm : {f32a_norm, {(SUPER_SIG-24){1'b0}}};
        assign exp_a      = is_d ? f64a_exp : f32a_exp;
    end else begin : g_unpack_s
        assign ea_allones = &da[30:23];
        assign ea_zero    = f32a_z;
        assign ma_nz      = |da[22:0];
        assign ma_q       = da[22];
        assign siga_ljn   = f32a_norm;
        assign exp_a      = f32a_exp;
    end

    // classification flags (active format)
    wire nan_a  = ea_allones &  ma_nz;
    wire inf_a  = ea_allones & ~ma_nz;
    wire zero_a = ea_zero    & ~ma_nz;
    wire snan_a = nan_a & ~ma_q;

    // =========================================================================
    // PRE: SQRT path
    // =========================================================================
    wire signed [EXP_W-1:0] exp_r0_sqrt = ($signed(exp_a) + BIAS) >>> 1;

    wire nv0_sq   = snan_a | (s_a & ~nan_a & ~zero_a);
    wire rnan_sq  = nan_a | nv0_sq;
    wire rinf_sq  = inf_a & ~rnan_sq;
    wire rzro_sq  = zero_a & ~rnan_sq;
    // EXCEPT_ENABLE=0 assumes finite operands: drop the NaN/inf cone + fflags.
    wire [4:0] exc0_sq  = EXCEPT_ENABLE ? {rnan_sq, rinf_sq, rzro_sq, 1'b0, nv0_sq} : 5'b0;
    wire sign_r0_sq = zero_a & s_a;   // sqrt(-0) = -0; other valid: +

    // Scale-by-2 parity must use the NORMALIZED exponent (exp_a = 1-lzc for
    // subnormals), not the raw biased field LSB (which is always 0 for subnormals
    // and gives the wrong parity -> wrong sqrt of a subnormal radicand).
    wire ea_lsb_sq = exp_a[0];
    wire is_scale2_sq = ~ea_lsb_sq;
    // Q_0=1.5 pre-commit when scaling and sig >= 1.125 (top 3 mantissa bits nonzero).
    wire [2:0] top3_man = siga_ljn[SUPER_SIG-2 -: 3];
    wire nr_offset0_sq = is_scale2_sq & (|top3_man);

    // man (fraction) as integer at SUPER width; the normalized hidden bit
    // (siga_ljn[SUPER_SIG-1], always 1) is implicit in the sqrt recurrence.
    `UNUSED_VAR (siga_ljn[SUPER_SIG-1])
    wire [SUPER_MAN-1:0] man_a = siga_ljn[SUPER_MAN-1:0];

    // SQRT W_0 / S_0 (see header; derived symbolically; reduce to the F32 constants at SUPER=F32)
    wire [W_BITS-1:0] manSC1 = W_BITS'(man_a) << (SCALE_SQRT + 1);  // man * 2^(SC+1)

    wire [W_BITS-1:0] S0_sq = nr_offset0_sq ? W_BITS'(3) << (SQRT_LEAD - 1)  // 3*2^(LEAD-1)
                                            : W_BITS'(1) << SQRT_LEAD;        // 2^LEAD

    wire [W_BITS-1:0] W0_sq = !is_scale2_sq  ? (W_BITS'(man_a) << SCALE_SQRT)              // case1: man*2^SC
                             : !nr_offset0_sq ? ((W_BITS'(1) << SQRT_LEAD) + manSC1)        // case2: 2^LEAD + man*2^(SC+1)
                             :                  (manSC1 - (W_BITS'(1) << (SUPER_SIG + SCALE_SQRT - 3))); // case3

    // =========================================================================
    // PRE pipeline register (cycle 1): normalize + exc.
    // =========================================================================
    localparam INI_EXPS_LO  = 0;
    localparam INI_SGNS_LO  = INI_EXPS_LO  + EXP_W;
    localparam INI_NRO_LO   = INI_SGNS_LO  + 1;
    localparam INI_W0SQ_LO  = INI_NRO_LO   + 1;
    localparam INI_S0SQ_LO  = INI_W0SQ_LO  + W_BITS;
    localparam INI_EXCSQ_LO = INI_S0SQ_LO  + W_BITS;
    localparam INI_FRM_LO   = INI_EXCSQ_LO + 5;
    localparam INI_ISD_LO   = INI_FRM_LO   + INST_FRM_BITS;
    localparam INI_W        = INI_ISD_LO   + 1;

    wire [INI_W-1:0] ini_in;
    assign ini_in[INI_EXPS_LO  +: EXP_W]         = exp_r0_sqrt;
    assign ini_in[INI_SGNS_LO]                   = sign_r0_sq;
    assign ini_in[INI_NRO_LO]                    = nr_offset0_sq;
    assign ini_in[INI_W0SQ_LO  +: W_BITS]        = W0_sq;
    assign ini_in[INI_S0SQ_LO  +: W_BITS]        = S0_sq;
    assign ini_in[INI_EXCSQ_LO +: 5]             = exc0_sq;
    assign ini_in[INI_FRM_LO   +: INST_FRM_BITS] = frm;
    assign ini_in[INI_ISD_LO]                    = is_d;

    wire [INI_W-1:0] ini_out;
    VX_pipe_register #(.DATAW (INI_W), .DEPTH (1)) pre_reg (
        .clk (clk), .reset (reset), .enable (enable && mask),
        .data_in (ini_in), .data_out (ini_out)
    );

    // =========================================================================
    // INI pipeline register (cycle 2): pack SRT state.
    // =========================================================================
    wire [EXP_W-1:0]         i_exp_sq  = ini_out[INI_EXPS_LO  +: EXP_W];
    wire                     i_sgn_sq  = ini_out[INI_SGNS_LO];
    wire                     i_nro_sq  = ini_out[INI_NRO_LO];
    wire [W_BITS-1:0]        i_W0_sq   = ini_out[INI_W0SQ_LO  +: W_BITS];
    wire [W_BITS-1:0]        i_S0_sq   = ini_out[INI_S0SQ_LO  +: W_BITS];
    wire [4:0]               i_exc_sq  = ini_out[INI_EXCSQ_LO +: 5];
    wire [INST_FRM_BITS-1:0] i_frm     = ini_out[INI_FRM_LO   +: INST_FRM_BITS];
    wire                     i_isd     = ini_out[INI_ISD_LO];

    wire [STAGE_W-1:0] srt_stage [0:NSRT];
    wire [STAGE_W-1:0] pre_in;

    assign pre_in[W_LO  +: CS_BITS]        = {1'b0, i_W0_sq};
    assign pre_in[WC_LO +: CS_BITS]        = '0;
    assign pre_in[DS_LO +: W_BITS]         = i_S0_sq;
    assign pre_in[EXP_LO +: EXP_W]         = i_exp_sq;
    assign pre_in[SGN_LO]                  = i_sgn_sq;
    assign pre_in[FRM_LO +: INST_FRM_BITS] = i_frm;
    assign pre_in[EXC_LO +: 5]             = i_exc_sq;
    assign pre_in[NRO_LO]                  = i_nro_sq;
    assign pre_in[ISD_LO]                  = i_isd;

    VX_pipe_register #(.DATAW (STAGE_W), .DEPTH (1)) ini_reg (
        .clk (clk), .reset (reset), .enable (enable && valid_ini),
        .data_in (pre_in), .data_out (srt_stage[0])
    );

    // =========================================================================
    // SRT stages 1..NR_STAGES (two NR steps each, carry-save W). Format-independent.
    // =========================================================================
    for (genvar k = 0; k < NSRT; k++) begin : g_srt
        // NR step j of the stage's first (A) and second (B) step: 2k and 2k + 1, or k alone with SPLIT
        localparam JA = (SPLIT != 0) ? k : 2*k;
        localparam JB = (SPLIT != 0) ? 0 : 2*k + 1;
        localparam [W_BITS-1:0] ULP_A_NRO0 = W_BITS'(1) << (SUPER_SIG + SCALE_SQRT - 2 - JA);
        localparam [W_BITS-1:0] ULP_B_NRO0 = W_BITS'(1) << (SUPER_SIG + SCALE_SQRT - 2 - JB);
        localparam [W_BITS-1:0] ULP_A_NRO1 = W_BITS'(1) << (SUPER_SIG + SCALE_SQRT - 3 - JA);
        localparam [W_BITS-1:0] ULP_B_NRO1 = W_BITS'(1) << (SUPER_SIG + SCALE_SQRT - 3 - JB);

        wire [CS_BITS-1:0]       Ws_in  = srt_stage[k][W_LO  +: CS_BITS];
        wire [CS_BITS-1:0]       Wc_in  = srt_stage[k][WC_LO +: CS_BITS];
        wire [W_BITS-1:0]        DS_in  = srt_stage[k][DS_LO +: W_BITS];
        wire [EXP_W-1:0]         exp_in = srt_stage[k][EXP_LO +: EXP_W];
        wire                     sgn_in = srt_stage[k][SGN_LO];
        wire [INST_FRM_BITS-1:0] frm_in = srt_stage[k][FRM_LO +: INST_FRM_BITS];
        wire [4:0]               exc_in = srt_stage[k][EXC_LO +: 5];
        wire                     nro_in = srt_stage[k][NRO_LO];
        wire                     isd_in = srt_stage[k][ISD_LO];

        wire [W_BITS-1:0] ulp_a = nro_in ? ULP_A_NRO1 : ULP_A_NRO0;
        wire [W_BITS-1:0] ulp_b = nro_in ? ULP_B_NRO1 : ULP_B_NRO0;

        // --- Step A ---
        wire [W_BITS-1:0] D_S_a30 = nro_in ? DS_in : {DS_in[W_BITS-2:0], 1'b0};
        wire [W_BITS-1:0] D_ulp_a = nro_in ? (ulp_a >> 1) : ulp_a;
        wire [W_BITS-1:0] val_a_add = D_S_a30 - D_ulp_a;
        wire [W_BITS-1:0] val_a_neg = D_S_a30 + D_ulp_a;
        wire [W_BITS-1:0] DS_a_plus  = DS_in + ulp_a;
        wire [W_BITS-1:0] DS_a_minus = DS_in - ulp_a;

        wire [CS_BITS:0] W_a_sum = {1'b0, Ws_in} + {1'b0, Wc_in};
        wire q_a = ~W_a_sum[CS_BITS-1];

        wire [CS_BITS-1:0] X_a    = q_a ? {1'b1, ~val_a_neg} : {1'b0, val_a_add};
        wire [CS_BITS-1:0] W2s_a  = {Ws_in[CS_BITS-2:0], q_a};
        wire [CS_BITS-1:0] W2c_a  = {Wc_in[CS_BITS-2:0], 1'b0};
        wire [CS_BITS-1:0] Ws_a   = W2s_a ^ W2c_a ^ X_a;
        wire [W_BITS-1:0]  Wca_raw = (W2s_a[W_BITS-1:0] & W2c_a[W_BITS-1:0]) | (W2c_a[W_BITS-1:0] & X_a[W_BITS-1:0]) | (W2s_a[W_BITS-1:0] & X_a[W_BITS-1:0]);
        wire [CS_BITS-1:0] Wc_a   = {Wca_raw, 1'b0};

        wire [W_BITS-1:0] DS_a = q_a ? DS_a_plus : DS_a_minus;

        // --- Step B ---
        wire [W_BITS-1:0] D_S_b30 = nro_in ? DS_a : {DS_a[W_BITS-2:0], 1'b0};
        wire [W_BITS-1:0] D_ulp_b = nro_in ? (ulp_b >> 1) : ulp_b;
        wire [W_BITS-1:0] val_b_add = D_S_b30 - D_ulp_b;
        wire [W_BITS-1:0] val_b_neg = D_S_b30 + D_ulp_b;
        wire [W_BITS-1:0] DS_b_plus  = DS_a + ulp_b;
        wire [W_BITS-1:0] DS_b_minus = DS_a - ulp_b;

        wire [CS_BITS:0] W_b_sum = {1'b0, Ws_a} + {1'b0, Wc_a};
        wire q_b = ~W_b_sum[CS_BITS-1];

        wire [CS_BITS-1:0] X_b    = q_b ? {1'b1, ~val_b_neg} : {1'b0, val_b_add};
        wire [CS_BITS-1:0] W2s_b  = {Ws_a[CS_BITS-2:0], q_b};
        wire [CS_BITS-1:0] W2c_b  = {Wc_a[CS_BITS-2:0], 1'b0};
        wire [CS_BITS-1:0] Ws_b   = W2s_b ^ W2c_b ^ X_b;
        wire [W_BITS-1:0]  Wcb_raw = (W2s_b[W_BITS-1:0] & W2c_b[W_BITS-1:0]) | (W2c_b[W_BITS-1:0] & X_b[W_BITS-1:0]) | (W2s_b[W_BITS-1:0] & X_b[W_BITS-1:0]);
        wire [CS_BITS-1:0] Wc_b   = {Wcb_raw, 1'b0};

        wire [W_BITS-1:0] DS_b = q_b ? DS_b_plus : DS_b_minus;

        wire [STAGE_W-1:0] s_out;
        assign s_out[W_LO  +: CS_BITS]        = (SPLIT != 0) ? Ws_a : Ws_b;
        assign s_out[WC_LO +: CS_BITS]        = (SPLIT != 0) ? Wc_a : Wc_b;
        assign s_out[DS_LO +: W_BITS]         = (SPLIT != 0) ? DS_a : DS_b;
        assign s_out[EXP_LO +: EXP_W]         = exp_in;
        assign s_out[SGN_LO]                  = sgn_in;
        assign s_out[FRM_LO +: INST_FRM_BITS] = frm_in;
        assign s_out[EXC_LO +: 5]             = exc_in;
        assign s_out[NRO_LO]                  = nro_in;
        assign s_out[ISD_LO]                  = isd_in;

        VX_pipe_register #(.DATAW (STAGE_W), .DEPTH (1)) srt_reg (
            .clk (clk), .reset (reset),
            .enable (enable && mask_pipe[PRE_LATENCY+INI_LATENCY-1+k]),
            .data_in (s_out), .data_out (srt_stage[k+1])
        );
    end

    // =========================================================================
    // CONV (combinational after srt_stage[NSRT])
    // =========================================================================
    wire [CS_BITS-1:0]       Ws_cv  = srt_stage[NSRT][W_LO  +: CS_BITS];
    wire [CS_BITS-1:0]       Wc_cv  = srt_stage[NSRT][WC_LO +: CS_BITS];
    wire [W_BITS-1:0]        DS_cv  = srt_stage[NSRT][DS_LO +: W_BITS];
    wire [EXP_W-1:0]         exp_cv = srt_stage[NSRT][EXP_LO +: EXP_W];
    wire                     sgn_cv = srt_stage[NSRT][SGN_LO];
    wire [INST_FRM_BITS-1:0] frm_cv = srt_stage[NSRT][FRM_LO +: INST_FRM_BITS];
    wire [4:0]               exc_cv = srt_stage[NSRT][EXC_LO +: 5];
    wire                     nro_cv = srt_stage[NSRT][NRO_LO];
    wire                     isd_cv = srt_stage[NSRT][ISD_LO];

    wire signed [CS_BITS:0] W_cv_sum = $signed(Ws_cv) + $signed(Wc_cv);
    wire [W_BITS-1:0] W_cv = W_cv_sum[W_BITS-1:0];
    `UNUSED_VAR (W_cv_sum[CS_BITS:W_BITS])

    // ---- SQRT CONV ----
    wire              W_neg_sq  = W_cv[W_BITS-1];
    wire [W_BITS-1:0] ulp_last  = nro_cv ? W_BITS'(1) : W_BITS'(2);
    wire [W_BITS-1:0] S_corr    = W_neg_sq ? (DS_cv - ulp_last) : DS_cv;

    wire [W_BITS:0]   W_cv_sx   = {W_cv[W_BITS-1], W_cv};
    wire [W_BITS:0]   W_D_sq    = nro_cv ? ({1'b0, DS_cv} - {1'b0, ulp_last})
                                         : ({DS_cv, 1'b0}  - {1'b0, ulp_last});
    wire [W_BITS:0]   W_corr_sq31 = W_neg_sq ? (W_cv_sx + W_D_sq) : W_cv_sx;
    `UNUSED_VAR (W_corr_sq31[W_BITS])
    wire sticky_sq_w  = (W_corr_sq31[W_BITS-1:0] != '0);

    // S_corr leading bit at SQRT_LEAD; man=[LEAD -: act_sig], guard=[LEAD-act_sig], etc.
    wire [SUPER_SIG-1:0] man_sq_d   = S_corr[SQRT_LEAD -: SUPER_SIG];
    wire                 guard_sq_d = S_corr[SQRT_LEAD - SUPER_SIG];
    wire                 round_sq_d = S_corr[SQRT_LEAD - SUPER_SIG - 1];
    wire                 sticky_sq_d= (|S_corr[SQRT_LEAD - SUPER_SIG - 2 : 0]) | sticky_sq_w;

    wire [23:0] man_sq_s   = S_corr[SQRT_LEAD -: 24];
    wire        guard_sq_s = S_corr[SQRT_LEAD - 24];
    wire        round_sq_s = S_corr[SQRT_LEAD - 25];
    wire        sticky_sq_s = (|S_corr[SQRT_LEAD - 26 : 0]) | sticky_sq_w;
    `UNUSED_VAR (S_corr[W_BITS-1:SQRT_LEAD+1])

    wire signed [EXP_W-1:0] exp_res_sq = $signed(exp_cv);

    // ---- Unified CONV output (mux format) ----
    wire act_s = (HAS_D && !isd_cv);   // active F32 extraction
    wire [SUPER_SIG-1:0] man_cv_out   = act_s ? SUPER_SIG'(man_sq_s) : man_sq_d;
    wire                 guard_cv_out = act_s ? guard_sq_s   : guard_sq_d;
    wire                 round_cv_out = act_s ? round_sq_s   : round_sq_d;
    wire                 sticky_cv_out= act_s ? sticky_sq_s  : sticky_sq_d;
    wire signed [EXP_W-1:0] exp_res   = exp_res_sq;

    // =========================================================================
    // CONV pipeline register
    // =========================================================================
    // The subnormal shift comes from the exponent and the special cases alone,
    // so it is made here and registered with the significand (between CONV
    // and the rounding it was the unit's deepest cone: the 1 - exp subtract,
    // the range compare, then the shift and the sticky OR; ASAP7 46 levels).
    localparam SH_W = `CLOG2(SUPER_SIG + 2) + 1;
    wire c_special  = exc_cv[4] | exc_cv[3] | exc_cv[2];   // NaN, Inf, zero
    wire c_result_sub = ($signed(exp_res) <= 0) & ~c_special;
    wire c_is_sub   = (SUBNORM_ENABLE != 0) & c_result_sub;
    wire signed [EXP_W-1:0] c_damt = c_is_sub ? (EXP_W'(1) - exp_res) : '0;
    wire c_huge     = c_is_sub & ($signed(c_damt) >= $signed(EXP_W'(SUPER_SIG + 1)));
    wire [SH_W-1:0] c_dsh = c_huge ? SH_W'(SUPER_SIG) : SH_W'(c_damt);

    localparam CONV_W = SUPER_SIG + 1 + 1 + 1 + EXP_W + 1 + INST_FRM_BITS + 5 + 1 + 3 + SH_W;

    wire [CONV_W-1:0] conv_in = {man_cv_out, guard_cv_out, round_cv_out, sticky_cv_out,
                                  exp_res, sgn_cv, frm_cv, exc_cv, isd_cv,
                                  c_result_sub, c_is_sub, c_huge, c_dsh};
    wire [CONV_W-1:0] conv_out;
    VX_pipe_register #(.DATAW (CONV_W), .DEPTH (1)) conv_reg (
        .clk (clk), .reset (reset), .enable (enable && valid_conv),
        .data_in (conv_in), .data_out (conv_out)
    );

    // =========================================================================
    // NRM stage: round, overflow/underflow, pack at active format.
    // =========================================================================
    wire [SUPER_SIG-1:0]     s_man;
    wire                     s_guard, s_round, s_sticky;
    wire [EXP_W-1:0]         s_exp_bits;
    wire                     s_sign;
    wire [INST_FRM_BITS-1:0] s_frm;
    wire [4:0]               s_exc;
    wire                     s_isd;

    wire                     result_sub, is_sub_res, huge_denorm;
    wire [SH_W-1:0]          dsh;
    assign {s_man, s_guard, s_round, s_sticky, s_exp_bits, s_sign, s_frm, s_exc, s_isd,
            result_sub, is_sub_res, huge_denorm, dsh} = conv_out;
    wire signed [EXP_W-1:0] s_exp = $signed(s_exp_bits);

    wire act_d = HAS_D ? s_isd : 1'b0;   // double result

    wire is_nan  = s_exc[4];
    wire is_inf  = s_exc[3];
    wire is_zero = s_exc[2];
    wire dz_flag = s_exc[1];
    wire nv_flag = s_exc[0];

    // Subnormal handling (see VX_fdiv_unit): denormalize-then-round-once when
    // SUBNORM_ENABLE; flush-to-zero otherwise.
    // (result_sub, is_sub_res, huge_denorm and dsh: made ahead of the CONV register)

    // the bits below the new guard: [dsh-2:0] (none for dsh <= 1), as a thermometer
    wire [SUPER_SIG-1:0] below_gmsk;
    for (genvar i = 0; i < SUPER_SIG; ++i) begin : g_gmsk
        assign below_gmsk[i] = (SH_W'(i + 1) < dsh);
    end
    wire [SUPER_SIG-1:0] sub_man = s_man >> dsh;
    // the new guard: s_guard at dsh 0, else s_man[dsh-1] (none when huge)
    wire [SUPER_SIG:0] man_g = {s_man, s_guard};
    wire sub_guard  = ~huge_denorm & man_g[`CLOG2(SUPER_SIG + 1)'(dsh)];   // dsh <= SUPER_SIG
    wire sub_sticky = (dsh == 0) ? (s_round | s_sticky)
                    : ((huge_denorm ? (|s_man) : (|(s_man & below_gmsk))) | s_guard | s_round | s_sticky);

    // With SPLIT the rounding starts a pipeline stage of its own.
    localparam RB_W = SUPER_SIG + 2 + 1 + INST_FRM_BITS + EXP_W + 8;
    wire [RB_W-1:0] rb_in = {sub_man, sub_guard, sub_sticky, s_sign, s_frm, s_exp, is_nan, is_inf, is_zero,
                             dz_flag, nv_flag, act_d, is_sub_res, result_sub};
    wire [RB_W-1:0] rb_out;
    if (SPLIT != 0) begin : g_rnd_reg
        VX_pipe_register #(
            .DATAW (RB_W),
            .DEPTH (1)
        ) rnd_reg (
            .clk      (clk),
            .reset    (reset),
            .enable   (enable && valid_rnd),
            .data_in  (rb_in),
            .data_out (rb_out)
        );
    end else begin : g_rnd_comb
        assign rb_out = rb_in;
        `UNUSED_VAR (valid_rnd)
    end
    wire [SUPER_SIG-1:0] r_sub_man;
    wire r_sub_guard, r_sub_sticky, r_s_sign;
    wire [INST_FRM_BITS-1:0] r_s_frm;
    wire signed [EXP_W-1:0] r_s_exp;
    wire r_is_nan, r_is_inf, r_is_zero, r_dz_flag, r_nv_flag, r_act_d, r_is_sub_res, r_result_sub;
    assign {r_sub_man, r_sub_guard, r_sub_sticky, r_s_sign, r_s_frm, r_s_exp, r_is_nan, r_is_inf, r_is_zero,
            r_dz_flag, r_nv_flag, r_act_d, r_is_sub_res, r_result_sub} = rb_out;

    // Round at the (possibly denormalized) active mantissa width.
    wire [SUPER_SIG-1:0] abs_rounded;
    wire        round_sign, exact_zero, round_up;
    VX_fp_rounding #(.DAT_WIDTH(SUPER_SIG)) u_rnd (
        .abs_value_i            (r_sub_man),
        .sign_i                 (r_s_sign),
        .round_sticky_bits_i    ({r_sub_guard, r_sub_sticky}),
        .rnd_mode_i             (r_s_frm),
        .effective_subtraction_i(1'b0),
        .abs_rounded_o          (abs_rounded),
        .sign_o                 (round_sign),
        .exact_zero_o           (exact_zero),
        .round_up_o             (round_up)
    );

    // The increment's carries are round_up AND an all-ones run of r_sub_man, so the
    // exponent, the overflow test and the pack select do not wait for its carry chain.
    wire sub_carry = r_sub_man[SUPER_MAN] ^ (round_up & (&r_sub_man[SUPER_MAN-1:0]));
    wire norm_carry;
    if (HAS_D) begin : g_rcarry_d
        wire rc_d = round_up & (&r_sub_man);                 // 53-bit wrap (F64)
        wire rc_s = r_sub_man[24] ^ (round_up & (&r_sub_man[23:0])); // carry out of 24-bit man (F32)
        assign norm_carry = r_act_d ? rc_d : rc_s;
    end else begin : g_rcarry_s
        assign norm_carry = round_up & (&r_sub_man);         // 24-bit wrap
    end

    wire signed [EXP_W-1:0] r_s_exp_p1 = r_s_exp + EXP_W'(1);
    wire signed [EXP_W-1:0] fin_exp = r_is_sub_res ? (sub_carry ? EXP_W'(1) : '0)
                                                 : (norm_carry ? r_s_exp_p1 : r_s_exp);
    `UNUSED_VAR (fin_exp[EXP_W-1:8])
    `UNUSED_VAR (abs_rounded[SUPER_MAN])

    wire [SUPER_MAN-1:0] fin_man_d = abs_rounded[SUPER_MAN-1:0];
    wire [22:0]          fin_man_s = abs_rounded[22:0];

    // a subnormal's exponent (0 or 1) never overflows
    wire [EXP_W-1:0] act_allones = r_act_d ? EXP_W'(2047) : EXP_W'(255);
    wire of_exp0 = ($signed(r_s_exp)    >= $signed(act_allones));
    wire of_exp1 = ($signed(r_s_exp_p1) >= $signed(act_allones));
    wire of_flag = ~r_is_sub_res & (norm_carry ? of_exp1 : of_exp0) & ~r_is_nan & ~r_is_inf;
    wire nx_flag = (r_sub_guard | r_sub_sticky) & ~r_is_nan & ~r_is_inf & ~r_is_zero;
    wire uf_flag = r_result_sub & nx_flag;
    wire ftz_flush = r_result_sub & (SUBNORM_ENABLE == 0);

    // Overflow result is max-normal vs infinity per rounding mode/sign (IEEE).
    wire ovf_to_max = (r_s_frm == INST_FRM_RTZ)
                    | (r_s_frm == INST_FRM_RDN & ~round_sign)
                    | (r_s_frm == INST_FRM_RUP &  round_sign);

    // F32 pack (always present)
    wire [31:0] nan_s     = 32'h7FC00000;
    wire [31:0] inf_s     = {round_sign, 8'hFF, 23'd0};
    wire [31:0] maxnorm_s = {round_sign, 8'hFE, 23'h7FFFFF};
    wire [31:0] zero_s    = {round_sign, 31'd0};
    wire [31:0] norm_s    = {round_sign, fin_exp[7:0], fin_man_s};

    reg [31:0] res_s;
    always @(*) begin
        if (r_is_nan)                              res_s = nan_s;
        else if (r_is_inf)                         res_s = inf_s;
        else if (of_flag)                        res_s = ovf_to_max ? maxnorm_s : inf_s;
        else if (r_is_zero | exact_zero | ftz_flush) res_s = zero_s;
        else                                     res_s = norm_s;
    end

    // Pack into FLEN: F64 fills the width; F32 is NaN-boxed (upper bits ones).
    wire [FLEN-1:0] nrm_result;
    if (HAS_D) begin : g_pack_d
        wire [63:0] nan_d     = 64'h7FF8000000000000;
        wire [63:0] inf_d     = {round_sign, 11'h7FF, 52'd0};
        wire [63:0] maxnorm_d = {round_sign, 11'h7FE, 52'hFFFFFFFFFFFFF};
        wire [63:0] zero_d    = {round_sign, 63'd0};
        wire [63:0] norm_d    = {round_sign, fin_exp[10:0], fin_man_d};
        reg [63:0] res_d;
        always @(*) begin
            if (r_is_nan)                              res_d = nan_d;
            else if (r_is_inf)                         res_d = inf_d;
            else if (of_flag)                        res_d = ovf_to_max ? maxnorm_d : inf_d;
            else if (r_is_zero | exact_zero | ftz_flush) res_d = zero_d;
            else                                     res_d = norm_d;
        end
        assign nrm_result = r_act_d ? FLEN'(res_d) : {{(FLEN-32){1'b1}}, res_s};
    end else begin : g_pack_s
        assign nrm_result = FLEN'(res_s);
        `UNUSED_VAR (fin_man_d)
    end

    fflags_t nrm_fflags;
    assign nrm_fflags.NV = EXCEPT_ENABLE & r_nv_flag;
    assign nrm_fflags.DZ = EXCEPT_ENABLE & r_dz_flag;
    assign nrm_fflags.OF = EXCEPT_ENABLE & of_flag;
    assign nrm_fflags.UF = EXCEPT_ENABLE & uf_flag;
    assign nrm_fflags.NX = EXCEPT_ENABLE & (nx_flag | of_flag | uf_flag);

    VX_pipe_register #(.DATAW (FLEN + `FP_FLAGS_BITS), .DEPTH (1)) nrm_reg (
        .clk (clk), .reset (reset), .enable (enable && valid_nrm),
        .data_in  ({nrm_result, nrm_fflags}),
        .data_out ({result,     fflags})
    );

endmodule
