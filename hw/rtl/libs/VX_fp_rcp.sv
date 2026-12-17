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

`include "VX_define.vh"

// FP32 reciprocal by table interpolation, within 0.834 ULP, the TFU's RCP bit
// for bit. +-0 and subnormal inputs give +-inf, +-inf gives +-0, NaN gives the
// canonical qNaN; results below 2^-126 are subnormal. Fully pipelined,
// VX_FP_RCP_LATENCY cycles.
module VX_fp_rcp (
    input  wire        clk,
    input  wire        reset,
    input  wire        enable,
    input  wire [31:0] dataa,
    output wire [31:0] result
);
    `STATIC_ASSERT (`VX_FP_RCP_LATENCY == 8, ("VX_fp_rcp: the datapath is 8 stages, VX_FP_RCP_LATENCY=%0d", `VX_FP_RCP_LATENCY))

    wire              r_special;
    wire [31:0]       r_sval;
    wire [6:0]        r_idx;
    wire [17:0]       r_xl;
    wire signed [9:0] r_exp;
    wire              r_neg;

    VX_fp_rcp_reduce reduce (
        .rsqrt   (1'b0),
        .dataa   (dataa),
        .special (r_special),
        .sval    (r_sval),
        .idx     (r_idx),
        .xl      (r_xl),
        .exp     (r_exp),
        .neg     (r_neg)
    );

    VX_fp_interp #(
        .ROM_SIZE   (128),
        .LG2_ENABLE (0)
    ) interp (
        .clk     (clk),
        .reset   (reset),
        .enable  (enable),
        .special (r_special),
        .sval    (r_sval),
        .tbl     (3'd0),
        .idx     (r_idx),
        .xl      (r_xl),
        .exp     (r_exp),
        .neg     (r_neg),
        .zsign   (1'b0),
        .lg2     (1'b0),
        .result  (result)
    );

endmodule
