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
// on VX_fp_rcp: within 0.834 ULP, VX_FP_RCP_LATENCY cycles.
//
// A zero (or subnormal) operand returns +FLT_MAX rather than inf: a slab along
// a zero direction component then stays finite, (b - o) * FLT_MAX, instead of
// 0 * inf = NaN.

`include "VX_define.vh"

module VX_rtu_recip (
    input  wire        clk,
    input  wire        reset,
    input  wire        enable,
    input  wire [31:0] x,
    output wire [31:0] result
);
    localparam [31:0] F32_MAX = 32'h7F7FFFFF;

    wire [31:0] rcp;

    VX_fp_rcp rcp_unit (
        .clk    (clk),
        .reset  (reset),
        .enable (enable),
        .dataa  (x),
        .result (rcp)
    );

    wire x_zero_q;

    VX_shift_register #(
        .DATAW (1),
        .DEPTH (`VX_FP_RCP_LATENCY)
    ) sr_zero (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  (x[30:23] == 8'd0),
        .data_out (x_zero_q)
    );

    assign result = x_zero_q ? F32_MAX : rcp;

endmodule
