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

// Signed integer multiply of the geometry setup engine's snapped-edge path
// (exact products of sub-pixel coordinates), pipelined LATENCY deep; stalls
// with `enable` low. ASIC: the partial products (the sign row of b negated, as
// ~row + 1) reduced by a Wallace tree and registered as sum and carry, then a
// Kogge-Stone add and LATENCY - 1 more registers. FPGA (USE_DSP): a multiply
// and LATENCY registers (DSP48E2 M and P stages).
module VX_raster_geom_imul #(
    parameter A_WIDTH = 32,
    parameter B_WIDTH = 32,
    parameter LATENCY = 2,
    parameter USE_DSP = 0
) (
    input  wire clk,
    input  wire enable,
    input  wire signed [A_WIDTH-1:0] dataa,
    input  wire signed [B_WIDTH-1:0] datab,
    output wire signed [A_WIDTH+B_WIDTH-1:0] result
);
    localparam R = A_WIDTH + B_WIDTH;
    `STATIC_ASSERT (LATENCY >= 1, ("invalid parameter"))
    if (USE_DSP != 0 || LATENCY < 2) begin : g_dsp
        wire signed [R-1:0] prod = dataa * datab;
        VX_pipe_register #(
            .DATAW (R),
            .DEPTH (LATENCY)
        ) pipe_reg (
            .clk      (clk),
            .reset    (1'b0),
            .enable   (enable),
            .data_in  (prod),
            .data_out (result)
        );
    end else begin : g_tree
        wire [R-1:0] a_ext = R'(dataa);   // sign-extended
        wire [B_WIDTH:0][R-1:0] pp;
        for (genvar i = 0; i < B_WIDTH - 1; ++i) begin : g_pp
            assign pp[i] = datab[i] ? (a_ext << i) : '0;
        end
        // b's sign bit weighs -2^(B-1): its row is negated, ~row + 1
        assign pp[B_WIDTH-1] = datab[B_WIDTH-1] ? ~(a_ext << (B_WIDTH - 1)) : '0;
        assign pp[B_WIDTH]   = R'(datab[B_WIDTH-1]);
        wire [R-1:0] tsum, tcarry;
        VX_raster_geom_csa #(
            .N (B_WIDTH + 1),
            .W (R)
        ) tree (
            .rows  (pp),
            .sum   (tsum),
            .carry (tcarry)
        );
        reg [R-1:0] s_r, c_r;
        always @(posedge clk) begin
            if (enable) begin
                s_r <= tsum;
                c_r <= tcarry;
            end
        end
        wire [R-1:0] prod;
        VX_ks_adder #(
            .N (R)
        ) cpa (
            .dataa (s_r),
            .datab (c_r),
            .cin   (1'b0),
            .sum   (prod),
            `UNUSED_PIN (cout)
        );
        VX_pipe_register #(
            .DATAW (R),
            .DEPTH (LATENCY - 1)
        ) pipe_reg (
            .clk      (clk),
            .reset    (1'b0),
            .enable   (enable),
            .data_in  (prod),
            .data_out (result)
        );
    end

endmodule
