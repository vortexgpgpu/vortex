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

`include "VX_fpu_define.vh"

`ifdef VX_CFG_FPU_TYPE_DSP

module VX_fpu_dsp import VX_gpu_pkg::*, VX_fpu_pkg::*; #(
    parameter NUM_LANES = 4,
    parameter TAG_WIDTH = 4,
    parameter OUT_BUF   = 0,
    // Widest float format this datapath implements: an FP32-only datapath beside
    // a narrow FP64 one is built at FLEN 32 inside a FLEN 64 core.
    parameter FLEN          = `VX_CFG_FLEN,
    parameter FMA_LATENCY   = `VX_CFG_FMA_LATENCY,
    parameter FDIV_LATENCY  = `VX_CFG_FDIV_LATENCY,
    parameter FSQRT_LATENCY = `VX_CFG_FSQRT_LATENCY,
    // At FLEN 64, F64 FMAs (FMA64_SPLIT_EN) and F64 divides and square roots
    // (DIVSQRT64_SPLIT_EN) run on F64-only cores at the latency above, and F32
    // ones on F32-only cores at the F32 latency, instead of on cores that hold
    // both and pad F32 to the F64 depth.
    parameter FMA64_SPLIT_EN     = `VX_CFG_FPU_FMA64_SPLIT,
    parameter DIVSQRT64_SPLIT_EN = `VX_CFG_FPU_FDIVSQRT64_SPLIT
) (
    input wire clk,
    input wire reset,

    input wire  valid_in,
    output wire ready_in,

    input wire [NUM_LANES-1:0] mask_in,

    input wire [TAG_WIDTH-1:0] tag_in,

    input wire [INST_FPU_BITS-1:0] op_type,
    input wire [INST_FMT_BITS-1:0] dst_fmt,
    input wire [INST_FMT_BITS-1:0] src_fmt,
    input wire                     op_mod,
    input wire [INST_FRM_BITS-1:0] frm,

    input wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0]  dataa,
    input wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0]  datab,
    input wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0]  datac,
    output wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] result,

    output wire has_fflags,
    output wire [`FP_FLAGS_BITS-1:0] fflags,

    output wire [TAG_WIDTH-1:0] tag_out,

    input wire  ready_out,
    output wire valid_out
);
    localparam NUM_PES_FMA   = `UP(NUM_LANES / `VX_CFG_FMA_PE_RATIO);
    localparam NUM_PES_FMA64 = `UP(NUM_LANES / `VX_CFG_FMA64_PE_RATIO);
    localparam NUM_PES_DIV   = `UP(NUM_LANES / `VX_CFG_FDIV_PE_RATIO);
    localparam NUM_PES_SQRT  = `UP(NUM_LANES / `VX_CFG_FSQRT_PE_RATIO);
    localparam NUM_PES_CVT   = `UP(NUM_LANES / `VX_CFG_FCVT_PE_RATIO);
    localparam NUM_PES_NCP   = `UP(NUM_LANES / `VX_CFG_FNCP_PE_RATIO);
    localparam CVT_LATENCY   = (`VX_CFG_XLEN == 64) ? `VX_CFG_FCVT_LATENCY + 1 : `VX_CFG_FCVT_LATENCY;

    // A narrower F64 FMA rate, or FMA64_SPLIT_EN, gets the F64 FMAs their own
    // pool of F64-only PEs, and the F32 pool then drops its F64 units. With
    // FMA64_SPLIT_EN the F32 pool runs at the F32 cores' own latency.
    localparam FMA64_SPLIT = (FLEN >= 64) && ((NUM_PES_FMA64 != NUM_PES_FMA) || (FMA64_SPLIT_EN != 0));
    localparam FMA_HAS_F64 = (FLEN >= 64) && !FMA64_SPLIT;
    localparam FMA32_LATENCY = ((FLEN >= 64) && (FMA64_SPLIT_EN != 0)) ? `VX_CFG_FMA_F32_LATENCY : FMA_LATENCY;
    // DIVSQRT64_SPLIT_EN: an F32 and an F64 path each for divide and square root
    localparam DIVSQRT64_SPLIT = (FLEN >= 64) && (DIVSQRT64_SPLIT_EN != 0);

    localparam FPU_FMA     = 0;
    localparam FPU_DIVSQRT = 1;
    localparam FPU_CVT     = 2;
    localparam FPU_NCP     = 3;
    localparam FPU_FMA64   = 4;
    localparam NUM_FPCORES = FMA64_SPLIT ? 5 : 4;
    localparam FPCORES_BITS = `LOG2UP(NUM_FPCORES);

    // The vendor FP IP (Xilinx/Altera) is flush-to-zero, so on those FPGA flows the
    // FMA/DIV/SQRT units run FTZ to select it; every other flow (ASIC, simulation)
    // keeps full IEEE subnormals in the soft core.
`ifdef VIVADO
    localparam FPU_SNORM = 0;
`elsif QUARTUS
    localparam FPU_SNORM = 0;
`else
    localparam FPU_SNORM = 1;
`endif

    localparam REQ_DATAW = NUM_LANES + TAG_WIDTH + INST_FPU_BITS + 2 * INST_FMT_BITS + 1 + INST_FRM_BITS + 3 * (NUM_LANES * `VX_CFG_XLEN);
    localparam RSP_DATAW = (NUM_LANES * `VX_CFG_XLEN) + 1 + $bits(fflags_t) + TAG_WIDTH;

    wire [NUM_FPCORES-1:0] per_core_valid_in;
    wire [NUM_FPCORES-1:0][REQ_DATAW-1:0] per_core_data_in;
    wire [NUM_FPCORES-1:0] per_core_ready_in;

    wire [NUM_FPCORES-1:0][NUM_LANES-1:0] per_core_mask_in;
    wire [NUM_FPCORES-1:0][TAG_WIDTH-1:0] per_core_tag_in;
    wire [NUM_FPCORES-1:0][INST_FPU_BITS-1:0] per_core_op_type;
    wire [NUM_FPCORES-1:0][INST_FMT_BITS-1:0] per_core_dst_fmt;
    wire [NUM_FPCORES-1:0][INST_FMT_BITS-1:0] per_core_src_fmt;
    wire [NUM_FPCORES-1:0]                    per_core_op_mod;
    wire [NUM_FPCORES-1:0][INST_FRM_BITS-1:0] per_core_frm;
    wire [NUM_FPCORES-1:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] per_core_dataa;
    wire [NUM_FPCORES-1:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] per_core_datab;
    wire [NUM_FPCORES-1:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] per_core_datac;

    wire [NUM_FPCORES-1:0] per_core_valid_out;
    wire [NUM_FPCORES-1:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] per_core_result;
    wire [NUM_FPCORES-1:0][TAG_WIDTH-1:0] per_core_tag_out;
    wire [NUM_FPCORES-1:0] per_core_has_fflags;
    fflags_t [NUM_FPCORES-1:0] per_core_fflags;
    wire [NUM_FPCORES-1:0] per_core_ready_out;

    // Decode fpu core type
    wire is_fma64 = FMA64_SPLIT && (op_type[3:2] == 2'(FPU_FMA)) && (dst_fmt == INST_FMT_D);
    wire [FPCORES_BITS-1:0] core_select = (op_type == INST_FPU_F2F) ? FPCORES_BITS'(FPU_CVT)
                                        : (is_fma64 ? FPCORES_BITS'(FPU_FMA64) : FPCORES_BITS'(op_type[3:2]));

    VX_stream_switch #(
        .DATAW       (REQ_DATAW),
        .NUM_INPUTS  (1),
        .NUM_OUTPUTS (NUM_FPCORES)
    ) req_switch (
        .clk       (clk),
        .reset     (reset),
        .sel_in    (core_select),
        .valid_in  (valid_in),
        .ready_in  (ready_in),
        .data_in   ({mask_in, tag_in, dst_fmt, src_fmt, op_mod, frm, dataa, datab, datac, op_type}),
        .data_out  (per_core_data_in),
        .valid_out (per_core_valid_in),
        .ready_out (per_core_ready_in)
    );

    for (genvar i = 0; i < NUM_FPCORES; ++i) begin : g_per_core_data_in
        assign {
            per_core_mask_in[i],
            per_core_tag_in[i],
            per_core_dst_fmt[i],
            per_core_src_fmt[i],
            per_core_op_mod[i],
            per_core_frm[i],
            per_core_dataa[i],
            per_core_datab[i],
            per_core_datac[i],
            per_core_op_type[i]
        } = per_core_data_in[i];
    end

    // FMA core ///////////////////////////////////////////////////////////////

    if (1) begin : g_fma

        wire [NUM_LANES-1:0] mask_out;
        wire [NUM_LANES-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] data_out;
        wire [NUM_PES_FMA-1:0] pe_enable;
        wire [NUM_PES_FMA-1:0] pe_mask_out;
        wire [NUM_PES_FMA-1:0][(3*`VX_CFG_XLEN)-1:0] pe_data_in;
        wire [INST_FPU_BITS+1+INST_FMT_BITS+INST_FRM_BITS-1:0] pe_shared;
        wire [NUM_PES_FMA-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] pe_data_out;
        wire [NUM_LANES-1:0][(3*`VX_CFG_XLEN)-1:0] lane_data;

        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane_data
            assign lane_data[i] = {per_core_datac[FPU_FMA][i], per_core_datab[FPU_FMA][i], per_core_dataa[FPU_FMA][i]};
        end

        VX_pe_serializer #(
            .NUM_LANES      (NUM_LANES),
            .NUM_PES        (NUM_PES_FMA),
            .LATENCY        (FMA32_LATENCY),
            .DATA_IN_WIDTH  (3*`VX_CFG_XLEN),
            .DATA_OUT_WIDTH (`FP_FLAGS_BITS+`VX_CFG_XLEN),
            .SHARED_WIDTH   (INST_FPU_BITS+1+INST_FMT_BITS+INST_FRM_BITS),
            .TAG_WIDTH      (TAG_WIDTH),
            .PE_REG         (0),
            .OUT_BUF        (`OUT_BUF_BYPASS),
            .PE_ENABLES     (NUM_PES_FMA)
        ) pe_ser (
            .clk           (clk),
            .reset         (reset),
            .valid_in      (per_core_valid_in[FPU_FMA]),
            .mask_in       (per_core_mask_in[FPU_FMA]),
            .data_in       (lane_data),
            .shared_in     ({per_core_op_type[FPU_FMA], per_core_op_mod[FPU_FMA], per_core_dst_fmt[FPU_FMA], per_core_frm[FPU_FMA]}),
            .tag_in        (per_core_tag_in[FPU_FMA]),
            .ready_in      (per_core_ready_in[FPU_FMA]),
            .pe_enable     (pe_enable),
            .pe_mask_out   (pe_mask_out),
            .pe_data_out   (pe_data_in),
            .pe_shared_out (pe_shared),
            .pe_data_in    (pe_data_out),
            .valid_out     (per_core_valid_out[FPU_FMA]),
            .mask_out      (mask_out),
            .data_out      (data_out),
            .tag_out       (per_core_tag_out[FPU_FMA]),
            .ready_out     (per_core_ready_out[FPU_FMA])
        );

        fflags_t [NUM_LANES-1:0] fflags_lanes;

        // Each branch writes a fully-boxed XLEN result (F64 fills the width; F32
        // is NaN-boxed): the vendor F32 IPs box their 32-bit output explicitly,
        // the native units self-box. The response path is a pass-through.
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_result
            assign per_core_result[FPU_FMA][i] = data_out[i][0+:`VX_CFG_XLEN];
            assign fflags_lanes[i] = data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS];
        end

        // Per-IP enable copies so each backend IP's clock-enable fanout stays
        // local routing instead of merging into one global buffer.
        wire [NUM_PES_FMA-1:0] fma_pe_ce;
        assign fma_pe_ce = pe_enable;

        wire [INST_FRM_BITS-1:0] pe_frm    = pe_shared[0+:INST_FRM_BITS];
        wire [INST_FMT_BITS-1:0] pe_fmt    = pe_shared[INST_FRM_BITS+:INST_FMT_BITS];
        wire                     pe_op_mod = pe_shared[INST_FRM_BITS+INST_FMT_BITS];
        wire [INST_FPU_BITS-1:0] pe_op     = pe_shared[INST_FRM_BITS+INST_FMT_BITS+1+:INST_FPU_BITS];

        // Separate F32 / F64 FMA cores (pure-RTL, mantissa multiply mapped to DSP
        // via USE_DSP). The format selects the result; pe_shared is input-aligned,
        // so delay the selector by FMA latency to line it up with the unit output.
        wire is_d_in = FMA_HAS_F64 && (pe_fmt == INST_FMT_D);
        wire is_d_fma;
        if (FMA_HAS_F64) begin : g_isd_pipe
            VX_shift_register #(
                .DATAW  (1),
                .RESETW (1),
                .DEPTH  (FMA_LATENCY)
            ) is_d_pipe (
                .clk      (clk),
                .reset    (reset),
                .enable   (pe_enable[0]),
                .data_in  (is_d_in),
                .data_out (is_d_fma)
            );
        end else begin : g_isd_s
            assign is_d_fma = 1'b0;
            `UNUSED_VAR (is_d_in)
            `UNUSED_VAR (is_d_fma)
        end
        for (genvar i = 0; i < NUM_PES_FMA; ++i) begin : g_units
            wire [31:0]               res32;
            wire [`FP_FLAGS_BITS-1:0] ff32;
            VX_fma_unit #(
                .LATENCY  (FMA32_LATENCY),
                .MAN_BITS (23),
                .EXP_BITS (8),
                .USE_DSP  (1),
                .SUBNORM_ENABLE (FPU_SNORM)
            ) fma32 (
                .clk     (clk),
                .reset   (reset),
                .enable  (fma_pe_ce[i]),
                .mask    (pe_mask_out[i]),
                .op_type (pe_op),
                .op_mod  (pe_op_mod),
                .frm     (pe_frm),
                .dataa   (fp_unbox_s(64'(pe_data_in[i][0+:`VX_CFG_XLEN]))),
                .datab   (fp_unbox_s(64'(pe_data_in[i][`VX_CFG_XLEN+:`VX_CFG_XLEN]))),
                .datac   (fp_unbox_s(64'(pe_data_in[i][2*`VX_CFG_XLEN+:`VX_CFG_XLEN]))),
                .result  (res32),
                .fflags  (ff32)
            );
            if (FMA_HAS_F64) begin : g_fma_d
                wire [63:0]               res64;
                wire [`FP_FLAGS_BITS-1:0] ff64;
                VX_fma_unit #(
                    .LATENCY  (FMA_LATENCY),
                    .MAN_BITS (52),
                    .EXP_BITS (11),
                    .USE_DSP  (1),
                    .SUBNORM_ENABLE (FPU_SNORM)
                ) fma64 (
                    .clk     (clk),
                    .reset   (reset),
                    .enable  (fma_pe_ce[i]),
                    .mask    (pe_mask_out[i]),
                    .op_type (pe_op),
                    .op_mod  (pe_op_mod),
                    .frm     (pe_frm),
                    .dataa   (pe_data_in[i][0+:64]),
                    .datab   (pe_data_in[i][`VX_CFG_XLEN+:64]),
                    .datac   (pe_data_in[i][2*`VX_CFG_XLEN+:64]),
                    .result  (res64),
                    .fflags  (ff64)
                );
                assign pe_data_out[i][0+:`VX_CFG_XLEN] = is_d_fma ? `VX_CFG_XLEN'(res64)
                                                                  : {{(`VX_CFG_XLEN-32){1'b1}}, res32};
                assign pe_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS] = is_d_fma ? ff64 : ff32;
            end else begin : g_fma_s
                if (`VX_CFG_XLEN > 32) begin : g_box
                    assign pe_data_out[i][0+:`VX_CFG_XLEN] = {{(`VX_CFG_XLEN-32){1'b1}}, res32};
                end else begin : g_no_box
                    assign pe_data_out[i][0+:`VX_CFG_XLEN] = `VX_CFG_XLEN'(res32);
                end
                assign pe_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS] = ff32;
            end
        end

        assign per_core_has_fflags[FPU_FMA] = 1;

        fflags_t merged_fflags;
        `FPU_MERGE_FFLAGS(merged_fflags, fflags_lanes, mask_out, NUM_LANES);
        assign per_core_fflags[FPU_FMA] = merged_fflags;

    end

    // F64 FMA core ///////////////////////////////////////////////////////////

    if (FMA64_SPLIT) begin : g_fma64

        wire [NUM_LANES-1:0] mask_out;
        wire [NUM_LANES-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] data_out;
        wire [NUM_PES_FMA64-1:0] pe_enable;
        wire [NUM_PES_FMA64-1:0] pe_mask_out;
        wire [NUM_PES_FMA64-1:0][(3*`VX_CFG_XLEN)-1:0] pe_data_in;
        wire [INST_FPU_BITS+1+INST_FRM_BITS-1:0] pe_shared;
        wire [NUM_PES_FMA64-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] pe_data_out;
        wire [NUM_LANES-1:0][(3*`VX_CFG_XLEN)-1:0] lane_data;

        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane_data
            assign lane_data[i] = {per_core_datac[FPU_FMA64][i], per_core_datab[FPU_FMA64][i], per_core_dataa[FPU_FMA64][i]};
        end

        VX_pe_serializer #(
            .NUM_LANES      (NUM_LANES),
            .NUM_PES        (NUM_PES_FMA64),
            .LATENCY        (FMA_LATENCY),
            .DATA_IN_WIDTH  (3*`VX_CFG_XLEN),
            .DATA_OUT_WIDTH (`FP_FLAGS_BITS+`VX_CFG_XLEN),
            .SHARED_WIDTH   (INST_FPU_BITS+1+INST_FRM_BITS),
            .TAG_WIDTH      (TAG_WIDTH),
            .PE_REG         (0),
            .OUT_BUF        (`OUT_BUF_BYPASS),
            .PE_ENABLES     (NUM_PES_FMA64)
        ) pe_ser (
            .clk           (clk),
            .reset         (reset),
            .valid_in      (per_core_valid_in[FPU_FMA64]),
            .mask_in       (per_core_mask_in[FPU_FMA64]),
            .data_in       (lane_data),
            .shared_in     ({per_core_op_type[FPU_FMA64], per_core_op_mod[FPU_FMA64], per_core_frm[FPU_FMA64]}),
            .tag_in        (per_core_tag_in[FPU_FMA64]),
            .ready_in      (per_core_ready_in[FPU_FMA64]),
            .pe_enable     (pe_enable),
            .pe_mask_out   (pe_mask_out),
            .pe_data_out   (pe_data_in),
            .pe_shared_out (pe_shared),
            .pe_data_in    (pe_data_out),
            .valid_out     (per_core_valid_out[FPU_FMA64]),
            .mask_out      (mask_out),
            .data_out      (data_out),
            .tag_out       (per_core_tag_out[FPU_FMA64]),
            .ready_out     (per_core_ready_out[FPU_FMA64])
        );

        fflags_t [NUM_LANES-1:0] fflags_lanes;

        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_result
            assign per_core_result[FPU_FMA64][i] = data_out[i][0+:`VX_CFG_XLEN];
            assign fflags_lanes[i] = data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS];
        end

        wire [NUM_PES_FMA64-1:0] fma_pe_ce;
        assign fma_pe_ce = pe_enable;

        for (genvar i = 0; i < NUM_PES_FMA64; ++i) begin : g_units
            VX_fma_unit #(
                .LATENCY  (FMA_LATENCY),
                .MAN_BITS (52),
                .EXP_BITS (11),
                .USE_DSP  (1),
                .SUBNORM_ENABLE (FPU_SNORM)
            ) fma64 (
                .clk     (clk),
                .reset   (reset),
                .enable  (fma_pe_ce[i]),
                .mask    (pe_mask_out[i]),
                .op_type (pe_shared[INST_FRM_BITS+1+:INST_FPU_BITS]),
                .op_mod  (pe_shared[INST_FRM_BITS]),
                .frm     (pe_shared[0+:INST_FRM_BITS]),
                .dataa   (pe_data_in[i][0+:64]),
                .datab   (pe_data_in[i][`VX_CFG_XLEN+:64]),
                .datac   (pe_data_in[i][2*`VX_CFG_XLEN+:64]),
                .result  (pe_data_out[i][0+:`VX_CFG_XLEN]),
                .fflags  (pe_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS])
            );
        end

        assign per_core_has_fflags[FPU_FMA64] = 1;

        fflags_t merged_fflags;
        `FPU_MERGE_FFLAGS(merged_fflags, fflags_lanes, mask_out, NUM_LANES);
        assign per_core_fflags[FPU_FMA64] = merged_fflags;

    end

    // Div/Sqrt core //////////////////////////////////////////////////////////

    if (1) begin : g_fdivsqrt

        // A path per operation and precision, in the response arbiter's
        // priority order: divide, square root, then with DIVSQRT64_SPLIT the F64
        // divide and square root. Split, the F32 paths are FLEN 32 at the F32
        // latencies and the F64 paths F64-only at the datapath's.
        localparam NUM_PREC  = DIVSQRT64_SPLIT ? 2 : 1;
        // Serialized lanes reach the units through a batch-select mux; a
        // register after it keeps that mux off the units' first stage.
        localparam DIV_PE_REG  = (NUM_PES_DIV != NUM_LANES) ? 1 : 0;
        localparam SQRT_PE_REG = (NUM_PES_SQRT != NUM_LANES) ? 1 : 0;
        localparam NUM_PATHS = 2 * NUM_PREC;
        localparam PATH_SEL_BITS = `LOG2UP(NUM_PATHS);
        localparam PATH_REQ_DATAW = NUM_LANES + TAG_WIDTH + INST_FMT_BITS + INST_FRM_BITS + 2 * (NUM_LANES * `VX_CFG_XLEN);
        localparam PATH_RSP_DATAW = (NUM_LANES * `VX_CFG_XLEN) + 1 + $bits(fflags_t) + TAG_WIDTH;

        wire is_sqrt = per_core_op_type[FPU_DIVSQRT][0];
        wire is_d    = DIVSQRT64_SPLIT && (per_core_dst_fmt[FPU_DIVSQRT] == INST_FMT_D);
        wire [1:0] path_idx = {is_d, is_sqrt};
        wire [PATH_SEL_BITS-1:0] path_sel = path_idx[PATH_SEL_BITS-1:0];
        if (!DIVSQRT64_SPLIT) begin : g_is_d_unused
            `UNUSED_VAR (path_idx[1])
        end

        wire [NUM_PATHS-1:0] path_valid_in;
        wire [NUM_PATHS-1:0][PATH_REQ_DATAW-1:0] path_data_in;
        wire [NUM_PATHS-1:0] path_ready_in;

        wire [NUM_PATHS-1:0][NUM_LANES-1:0] path_mask;
        wire [NUM_PATHS-1:0][TAG_WIDTH-1:0] path_tag;
        wire [NUM_PATHS-1:0][INST_FMT_BITS-1:0] path_fmt;
        wire [NUM_PATHS-1:0][INST_FRM_BITS-1:0] path_frm;
        wire [NUM_PATHS-1:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] path_dataa;
        wire [NUM_PATHS-1:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] path_datab;

        `UNUSED_VAR (per_core_datac[FPU_DIVSQRT])

        VX_stream_switch #(
            .DATAW       (PATH_REQ_DATAW),
            .NUM_INPUTS  (1),
            .NUM_OUTPUTS (NUM_PATHS),
            .OUT_BUF     (0)
        ) req_switch (
            .clk       (clk),
            .reset     (reset),
            .sel_in    (path_sel),
            .valid_in  (per_core_valid_in[FPU_DIVSQRT]),
            .ready_in  (per_core_ready_in[FPU_DIVSQRT]),
            .data_in   ({per_core_mask_in[FPU_DIVSQRT], per_core_tag_in[FPU_DIVSQRT], per_core_dst_fmt[FPU_DIVSQRT], per_core_frm[FPU_DIVSQRT], per_core_dataa[FPU_DIVSQRT], per_core_datab[FPU_DIVSQRT]}),
            .data_out  (path_data_in),
            .valid_out (path_valid_in),
            .ready_out (path_ready_in)
        );

        for (genvar i = 0; i < NUM_PATHS; ++i) begin : g_unpack
            assign {
                path_mask[i],
                path_tag[i],
                path_fmt[i],
                path_frm[i],
                path_dataa[i],
                path_datab[i]
            } = path_data_in[i];
        end

        wire [NUM_PATHS-1:0] path_valid_out;
        wire [NUM_PATHS-1:0][PATH_RSP_DATAW-1:0] path_data_out;
        wire [NUM_PATHS-1:0] path_ready_out;

        for (genvar d = 0; d < NUM_PREC; ++d) begin : g_prec

            localparam IS_F64_PATH    = DIVSQRT64_SPLIT && (d == 1);
            localparam P_FLEN         = DIVSQRT64_SPLIT ? (IS_F64_PATH ? 64 : 32) : FLEN;
            localparam P_FDIV_LATENCY = (DIVSQRT64_SPLIT && !IS_F64_PATH) ? `VX_CFG_FDIV_F32_LATENCY : FDIV_LATENCY;
            localparam P_FSQRT_LATENCY= (DIVSQRT64_SPLIT && !IS_F64_PATH) ? `VX_CFG_FSQRT_F32_LATENCY : FSQRT_LATENCY;
            localparam DP = 2 * d;     // divide path
            localparam SP = 2 * d + 1; // square-root path

            `UNUSED_VAR (path_datab[SP])

            // DIV path

            wire [TAG_WIDTH-1:0] div_tag_out;
            wire [NUM_LANES-1:0] div_mask_out;
            wire [NUM_LANES-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] div_data_out;
            wire [NUM_PES_DIV-1:0] div_pe_enable;
            wire [NUM_PES_DIV-1:0] div_pe_mask_out;
            wire [NUM_PES_DIV-1:0][(2*`VX_CFG_XLEN)-1:0] div_pe_data_in;
            wire [INST_FMT_BITS+INST_FRM_BITS-1:0] div_pe_shared;
            wire [NUM_PES_DIV-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] div_pe_data_out;
            wire [NUM_LANES-1:0][(2*`VX_CFG_XLEN)-1:0] div_lane_data;

            for (genvar i = 0; i < NUM_LANES; ++i) begin : g_div_lane_data
                assign div_lane_data[i] = {path_datab[DP][i], path_dataa[DP][i]};
            end

            VX_pe_serializer #(
                .NUM_LANES      (NUM_LANES),
                .NUM_PES        (NUM_PES_DIV),
                .LATENCY        (P_FDIV_LATENCY),
                .DATA_IN_WIDTH  (2*`VX_CFG_XLEN),
                .DATA_OUT_WIDTH (`FP_FLAGS_BITS+`VX_CFG_XLEN),
                .SHARED_WIDTH   (INST_FMT_BITS+INST_FRM_BITS),
                .TAG_WIDTH      (TAG_WIDTH),
                .PE_REG         (DIV_PE_REG),
                .OUT_BUF        (`OUT_BUF_BYPASS),
                .PE_ENABLES     (NUM_PES_DIV)
            ) div_pe_ser (
                .clk           (clk),
                .reset         (reset),
                .valid_in      (path_valid_in[DP]),
                .mask_in       (path_mask[DP]),
                .data_in       (div_lane_data),
                .shared_in     ({path_fmt[DP], path_frm[DP]}),
                .tag_in        (path_tag[DP]),
                .ready_in      (path_ready_in[DP]),
                .pe_enable     (div_pe_enable),
                .pe_mask_out   (div_pe_mask_out),
                .pe_data_out   (div_pe_data_in),
                .pe_shared_out (div_pe_shared),
                .pe_data_in    (div_pe_data_out),
                .valid_out     (path_valid_out[DP]),
                .mask_out      (div_mask_out),
                .data_out      (div_data_out),
                .tag_out       (div_tag_out),
                .ready_out     (path_ready_out[DP])
            );

            fflags_t [NUM_LANES-1:0] div_fflags_lanes;
            wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] div_result;

            // Pass-through: the unit self-boxes (F64 fills the width, F32 NaN-boxed).
            for (genvar i = 0; i < NUM_LANES; ++i) begin : g_div_result
                assign div_result[i] = div_data_out[i][0+:`VX_CFG_XLEN];
                assign div_fflags_lanes[i] = div_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS];
            end

            wire div_has_fflags;

            // Per-IP enable copies so each backend IP's clock-enable fanout stays
            // local routing instead of merging into one global buffer.
            wire [NUM_PES_DIV-1:0] div_pe_ce;
            assign div_pe_ce = div_pe_enable;

            wire div_pe_is_s = (div_pe_shared[INST_FRM_BITS+:INST_FMT_BITS] == INST_FMT_S);

            for (genvar i = 0; i < NUM_PES_DIV; ++i) begin : g_div_units
                if (`VX_CFG_XLEN > P_FLEN) begin : g_pad
                    // An FP32-only path in a FLEN 64 core NaN-boxes its results.
                    assign div_pe_data_out[i][P_FLEN +: (`VX_CFG_XLEN-P_FLEN)] = {(`VX_CFG_XLEN-P_FLEN){P_FLEN < `VX_CFG_FLEN}};
                end
                VX_fdiv_unit #(
                    .LATENCY  (P_FDIV_LATENCY),
                    .FLEN     (P_FLEN),
                    .USE_DSP  (1),
                    .SUBNORM_ENABLE (FPU_SNORM),
                    .F64_ONLY (IS_F64_PATH)
                ) fdiv_unit (
                    .clk     (clk),
                    .reset   (reset),
                    .enable  (div_pe_ce[i]),
                    .mask    (div_pe_mask_out[i]),
                    .fmt     (div_pe_shared[INST_FRM_BITS+:INST_FMT_BITS]),
                    .frm     (div_pe_shared[0+:INST_FRM_BITS]),
                    .dataa   (P_FLEN'(fp_unbox_fmt(div_pe_data_in[i][0+:`VX_CFG_FLEN], div_pe_is_s))),
                    .datab   (P_FLEN'(fp_unbox_fmt(div_pe_data_in[i][`VX_CFG_XLEN+:`VX_CFG_FLEN], div_pe_is_s))),
                    .result  (div_pe_data_out[i][0+:P_FLEN]),
                    .fflags  (div_pe_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS])
                );
            end

            assign div_has_fflags = 1;

            fflags_t div_merged_fflags;
            `FPU_MERGE_FFLAGS(div_merged_fflags, div_fflags_lanes, div_mask_out, NUM_LANES);
            assign path_data_out[DP] = {div_result, div_has_fflags, div_merged_fflags, div_tag_out};

            // SQRT path

            wire [TAG_WIDTH-1:0] sqrt_tag_out;
            wire [NUM_LANES-1:0] sqrt_mask_out;
            wire [NUM_LANES-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] sqrt_data_out;
            wire [NUM_PES_SQRT-1:0] sqrt_pe_enable;
            wire [NUM_PES_SQRT-1:0] sqrt_pe_mask_out;
            wire [NUM_PES_SQRT-1:0][`VX_CFG_XLEN-1:0] sqrt_pe_data_in;
            wire [INST_FMT_BITS+INST_FRM_BITS-1:0] sqrt_pe_shared;
            wire [NUM_PES_SQRT-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] sqrt_pe_data_out;

            VX_pe_serializer #(
                .NUM_LANES      (NUM_LANES),
                .NUM_PES        (NUM_PES_SQRT),
                .LATENCY        (P_FSQRT_LATENCY),
                .DATA_IN_WIDTH  (`VX_CFG_XLEN),
                .DATA_OUT_WIDTH (`FP_FLAGS_BITS+`VX_CFG_XLEN),
                .SHARED_WIDTH   (INST_FMT_BITS+INST_FRM_BITS),
                .TAG_WIDTH      (TAG_WIDTH),
                .PE_REG         (SQRT_PE_REG),
                .OUT_BUF        (`OUT_BUF_BYPASS),
                .PE_ENABLES     (NUM_PES_SQRT)
            ) sqrt_pe_ser (
                .clk           (clk),
                .reset         (reset),
                .valid_in      (path_valid_in[SP]),
                .mask_in       (path_mask[SP]),
                .data_in       (path_dataa[SP]),
                .shared_in     ({path_fmt[SP], path_frm[SP]}),
                .tag_in        (path_tag[SP]),
                .ready_in      (path_ready_in[SP]),
                .pe_enable     (sqrt_pe_enable),
                .pe_mask_out   (sqrt_pe_mask_out),
                .pe_data_out   (sqrt_pe_data_in),
                .pe_shared_out (sqrt_pe_shared),
                .pe_data_in    (sqrt_pe_data_out),
                .valid_out     (path_valid_out[SP]),
                .mask_out      (sqrt_mask_out),
                .data_out      (sqrt_data_out),
                .tag_out       (sqrt_tag_out),
                .ready_out     (path_ready_out[SP])
            );

            fflags_t [NUM_LANES-1:0] sqrt_fflags_lanes;
            wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] sqrt_result;

            // Pass-through: the unit self-boxes (F64 fills the width, F32 NaN-boxed).
            for (genvar i = 0; i < NUM_LANES; ++i) begin : g_sqrt_result
                assign sqrt_result[i] = sqrt_data_out[i][0+:`VX_CFG_XLEN];
                assign sqrt_fflags_lanes[i] = sqrt_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS];
            end

            wire sqrt_has_fflags;

            // Per-IP enable copies so each backend IP's clock-enable fanout stays
            // local routing instead of merging into one global buffer.
            wire [NUM_PES_SQRT-1:0] sqrt_pe_ce;
            assign sqrt_pe_ce = sqrt_pe_enable;

            wire sqrt_pe_is_s = (sqrt_pe_shared[INST_FRM_BITS+:INST_FMT_BITS] == INST_FMT_S);

            for (genvar i = 0; i < NUM_PES_SQRT; ++i) begin : g_sqrt_units
                if (`VX_CFG_XLEN > P_FLEN) begin : g_pad
                    // An FP32-only path in a FLEN 64 core NaN-boxes its results.
                    assign sqrt_pe_data_out[i][P_FLEN +: (`VX_CFG_XLEN-P_FLEN)] = {(`VX_CFG_XLEN-P_FLEN){P_FLEN < `VX_CFG_FLEN}};
                end
                VX_fsqrt_unit #(
                    .LATENCY  (P_FSQRT_LATENCY),
                    .FLEN     (P_FLEN),
                    .USE_DSP  (1),
                    .SUBNORM_ENABLE (FPU_SNORM),
                    .F64_ONLY (IS_F64_PATH)
                ) fsqrt_unit (
                    .clk     (clk),
                    .reset   (reset),
                    .enable  (sqrt_pe_ce[i]),
                    .mask    (sqrt_pe_mask_out[i]),
                    .fmt     (sqrt_pe_shared[INST_FRM_BITS+:INST_FMT_BITS]),
                    .frm     (sqrt_pe_shared[0+:INST_FRM_BITS]),
                    .dataa   (P_FLEN'(fp_unbox_fmt(sqrt_pe_data_in[i][0+:`VX_CFG_FLEN], sqrt_pe_is_s))),
                    .result  (sqrt_pe_data_out[i][0+:P_FLEN]),
                    .fflags  (sqrt_pe_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS])
                );
            end

            assign sqrt_has_fflags = 1;

            fflags_t sqrt_merged_fflags;
            `FPU_MERGE_FFLAGS(sqrt_merged_fflags, sqrt_fflags_lanes, sqrt_mask_out, NUM_LANES);
            assign path_data_out[SP] = {sqrt_result, sqrt_has_fflags, sqrt_merged_fflags, sqrt_tag_out};
        end

        VX_stream_arb #(
            .NUM_INPUTS (NUM_PATHS),
            .DATAW      (PATH_RSP_DATAW),
            .ARBITER    ("P"),
            .OUT_BUF    (0)
        ) rsp_arb (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (path_valid_out),
            .ready_in  (path_ready_out),
            .data_in   (path_data_out),
            .data_out  ({per_core_result[FPU_DIVSQRT], per_core_has_fflags[FPU_DIVSQRT], per_core_fflags[FPU_DIVSQRT], per_core_tag_out[FPU_DIVSQRT]}),
            .valid_out (per_core_valid_out[FPU_DIVSQRT]),
            .ready_out (per_core_ready_out[FPU_DIVSQRT]),
            `UNUSED_PIN (sel_out)
        );

    end

    // CVT core ///////////////////////////////////////////////////////////////

    if (1) begin : g_cvt

        wire [NUM_LANES-1:0] mask_out;
        wire [NUM_LANES-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] data_out;
        wire [NUM_PES_CVT-1:0] pe_enable;
        wire [NUM_PES_CVT-1:0] pe_mask_out;
        wire [NUM_PES_CVT-1:0][`VX_CFG_XLEN-1:0] pe_data_in;
        wire [INST_FPU_BITS+2*INST_FMT_BITS+INST_FRM_BITS-1:0] pe_shared;
        wire [NUM_PES_CVT-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] pe_data_out;

        `UNUSED_VAR ({per_core_datab[FPU_CVT], per_core_datac[FPU_CVT]})

        VX_pe_serializer #(
            .NUM_LANES      (NUM_LANES),
            .NUM_PES        (NUM_PES_CVT),
            .LATENCY        (CVT_LATENCY),
            .DATA_IN_WIDTH  (`VX_CFG_XLEN),
            .DATA_OUT_WIDTH (`FP_FLAGS_BITS+`VX_CFG_XLEN),
            .SHARED_WIDTH   (INST_FPU_BITS+2*INST_FMT_BITS+INST_FRM_BITS),
            .TAG_WIDTH      (TAG_WIDTH),
            .PE_REG         (0),
            .OUT_BUF        (`OUT_BUF_BYPASS),
            .PE_ENABLES     (NUM_PES_CVT)
        ) pe_ser (
            .clk           (clk),
            .reset         (reset),
            .valid_in      (per_core_valid_in[FPU_CVT]),
            .mask_in       (per_core_mask_in[FPU_CVT]),
            .data_in       (per_core_dataa[FPU_CVT]),
            .shared_in     ({per_core_op_type[FPU_CVT], per_core_dst_fmt[FPU_CVT], per_core_src_fmt[FPU_CVT], per_core_frm[FPU_CVT]}),
            .tag_in        (per_core_tag_in[FPU_CVT]),
            .ready_in      (per_core_ready_in[FPU_CVT]),
            .pe_enable     (pe_enable),
            .pe_mask_out   (pe_mask_out),
            .pe_data_out   (pe_data_in),
            .pe_shared_out (pe_shared),
            .pe_data_in    (pe_data_out),
            .valid_out     (per_core_valid_out[FPU_CVT]),
            .mask_out      (mask_out),
            .data_out      (data_out),
            .tag_out       (per_core_tag_out[FPU_CVT]),
            .ready_out     (per_core_ready_out[FPU_CVT])
        );

        fflags_t [NUM_LANES-1:0] fflags_lanes;

        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_result
            assign per_core_result[FPU_CVT][i] = data_out[i][0+:`VX_CFG_XLEN];
            assign fflags_lanes[i] = data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS];
        end

        for (genvar i = 0; i < NUM_PES_CVT; ++i) begin : g_units
            wire [INST_FRM_BITS-1:0] pe_frm     = pe_shared[0+:INST_FRM_BITS];
            wire [INST_FMT_BITS-1:0] pe_src_fmt = pe_shared[INST_FRM_BITS+:INST_FMT_BITS];
            wire [INST_FMT_BITS-1:0] pe_dst_fmt = pe_shared[INST_FRM_BITS+INST_FMT_BITS+:INST_FMT_BITS];
            wire [INST_FPU_BITS-1:0] pe_op      = pe_shared[INST_FRM_BITS+2*INST_FMT_BITS+:INST_FPU_BITS];

            wire is_f2f    = (pe_op == INST_FPU_F2F);
            wire is_itof   = pe_op[1] & ~is_f2f;
            wire is_ftoi   = ~pe_op[1] & ~is_f2f;
            wire is_signed = ~pe_op[0];

            VX_fcvt_unit #(
                .LATENCY (CVT_LATENCY),
                .FLEN    (FLEN),
                .REGW    (`VX_CFG_FLEN),
            `ifdef VX_CFG_EXT_ZFHMIN_ENABLE
                .HALF_ENABLE (1),
            `endif
                .OUT_REG (1)
            ) fcvt_unit (
                .clk        (clk),
                .reset      (reset),
                .enable     (pe_enable[i]),
                .mask       (pe_mask_out[i]),
                .frm        (pe_frm),
                .is_itof    (is_itof),
                .is_ftoi    (is_ftoi),
                .is_f2f     (is_f2f),
                .is_signed  (is_signed),
                .src_fmt    (pe_src_fmt),
                .dst_fmt    (pe_dst_fmt),
                .dataa      (pe_data_in[i][0+:`VX_CFG_XLEN]),
                .result     (pe_data_out[i][0+:`VX_CFG_XLEN]),
                .fflags     (pe_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS])
            );
        end

        assign per_core_has_fflags[FPU_CVT] = 1;
        fflags_t merged_fflags;
        `FPU_MERGE_FFLAGS(merged_fflags, fflags_lanes, mask_out, NUM_LANES);
        assign per_core_fflags[FPU_CVT] = merged_fflags;

    end

    // NCP core ///////////////////////////////////////////////////////////////

    if (1) begin : g_ncp

        wire [NUM_LANES-1:0] mask_out;
        wire [NUM_LANES-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] data_out;
        wire [NUM_PES_NCP-1:0] pe_enable;
        wire [NUM_PES_NCP-1:0] pe_mask_out;
        wire [NUM_PES_NCP-1:0][(2*`VX_CFG_XLEN)-1:0] pe_data_in;
        wire [INST_FPU_BITS+INST_FMT_BITS+INST_FRM_BITS-1:0] pe_shared;
        wire [NUM_PES_NCP-1:0][(`FP_FLAGS_BITS+`VX_CFG_XLEN)-1:0] pe_data_out;
        wire [NUM_LANES-1:0][(2*`VX_CFG_XLEN)-1:0] lane_data;

        `UNUSED_VAR (per_core_datac[FPU_NCP])

        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane_data
            assign lane_data[i] = {per_core_datab[FPU_NCP][i], per_core_dataa[FPU_NCP][i]};
        end

        VX_pe_serializer #(
            .NUM_LANES      (NUM_LANES),
            .NUM_PES        (NUM_PES_NCP),
            .LATENCY        (`VX_CFG_FNCP_LATENCY),
            .DATA_IN_WIDTH  (2*`VX_CFG_XLEN),
            .DATA_OUT_WIDTH (`FP_FLAGS_BITS+`VX_CFG_XLEN),
            .SHARED_WIDTH   (INST_FPU_BITS+INST_FMT_BITS+INST_FRM_BITS),
            .TAG_WIDTH      (TAG_WIDTH),
            .PE_REG         (0),
            .OUT_BUF        (`OUT_BUF_BYPASS),
            .PE_ENABLES     (NUM_PES_NCP)
        ) pe_ser (
            .clk           (clk),
            .reset         (reset),
            .valid_in      (per_core_valid_in[FPU_NCP]),
            .mask_in       (per_core_mask_in[FPU_NCP]),
            .data_in       (lane_data),
            .shared_in     ({per_core_op_type[FPU_NCP], per_core_dst_fmt[FPU_NCP], per_core_frm[FPU_NCP]}),
            .tag_in        (per_core_tag_in[FPU_NCP]),
            .ready_in      (per_core_ready_in[FPU_NCP]),
            .pe_enable     (pe_enable),
            .pe_mask_out   (pe_mask_out),
            .pe_data_out   (pe_data_in),
            .pe_shared_out (pe_shared),
            .pe_data_in    (pe_data_out),
            .valid_out     (per_core_valid_out[FPU_NCP]),
            .mask_out      (mask_out),
            .data_out      (data_out),
            .tag_out       (per_core_tag_out[FPU_NCP]),
            .ready_out     (per_core_ready_out[FPU_NCP])
        );

        fflags_t [NUM_LANES-1:0] fflags_lanes;

        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_result
            assign per_core_result[FPU_NCP][i] = data_out[i][0+:`VX_CFG_XLEN];
            assign fflags_lanes[i] = data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS];
        end

        for (genvar i = 0; i < NUM_PES_NCP; ++i) begin : g_units
            VX_fncp_unit #(
                .LATENCY (`VX_CFG_FNCP_LATENCY),
                .FLEN    (FLEN),
                .REGW    (`VX_CFG_FLEN),
                .OUT_REG (1)
            ) fncp_unit (
                .clk     (clk),
                .reset   (reset),
                .enable  (pe_enable[i]),
                .mask    (pe_mask_out[i]),
                .frm     (pe_shared[0+:INST_FRM_BITS]),
                .fmt     (pe_shared[INST_FRM_BITS+:INST_FMT_BITS]),
                .op_type (pe_shared[INST_FRM_BITS+INST_FMT_BITS+:INST_FPU_BITS]),
                .dataa   (pe_data_in[i][0+:`VX_CFG_FLEN]),
                .datab   (pe_data_in[i][`VX_CFG_XLEN+:`VX_CFG_FLEN]),
                .result  (pe_data_out[i][0+:`VX_CFG_XLEN]),
                .fflags  (pe_data_out[i][`VX_CFG_XLEN+:`FP_FLAGS_BITS])
            );
        end

        assign per_core_has_fflags[FPU_NCP] = 1;
        fflags_t merged_fflags;
        `FPU_MERGE_FFLAGS(merged_fflags, fflags_lanes, mask_out, NUM_LANES);
        assign per_core_fflags[FPU_NCP] = merged_fflags;

    end

    ///////////////////////////////////////////////////////////////////////////

    reg [NUM_FPCORES-1:0][RSP_DATAW-1:0] per_core_data_out;

    always @(*) begin
        for (integer i = 0; i < NUM_FPCORES; ++i) begin
            per_core_data_out[i] = {
                per_core_result[i],
                per_core_has_fflags[i],
                per_core_fflags[i],
                per_core_tag_out[i]
            };
        end
    end

    VX_stream_arb #(
        .NUM_INPUTS (NUM_FPCORES),
        .DATAW      (RSP_DATAW),
        .ARBITER    ("R"),
        .OUT_BUF    (OUT_BUF)
    ) rsp_arb (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (per_core_valid_out),
        .ready_in  (per_core_ready_out),
        .data_in   (per_core_data_out),
        .data_out  ({result, has_fflags, fflags, tag_out}),
        .valid_out (valid_out),
        .ready_out (ready_out),
        `UNUSED_PIN (sel_out)
    );

endmodule

`endif
