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

`include "VX_platform.vh"

// Range reduction of FP32 1/x and 1/sqrt(x) for VX_fp_interp, combinational:
// the table index and position from the mantissa (and, for 1/sqrt(x), the
// exponent's parity), the result's exponent, and the special results. Zero
// and subnormal inputs count as zero.
module VX_fp_rcp_reduce (
    input  wire              rsqrt,
    input  wire [31:0]       dataa,

    output reg               special,
    output reg  [31:0]       sval,
    output reg  [6:0]        idx,
    output reg  [17:0]       xl,
    output reg  signed [9:0] exp,
    output reg               neg
);
    localparam F32_QNAN    = 32'h7fc00000;
    localparam F32_POS_INF = 32'h7f800000;
    localparam F32_NEG_INF = 32'hff800000;

    wire        x_s = dataa[31];
    wire [7:0]  x_e = dataa[30:23];
    wire [22:0] x_m = dataa[22:0];

    wire x_zero = (x_e == 8'd0);
    wire x_inf  = (x_e == 8'hff) && (x_m == 23'd0);
    wire x_nan  = (x_e == 8'hff) && (x_m != 23'd0);

    wire signed [9:0] x_k = 10'($signed({2'b00, x_e})) - 10'sd127;

    always @(*) begin
        special = 1'b0;
        sval    = 32'd0;
        if (rsqrt) begin
            idx = {x_k[0], x_m[22:17]};
            xl  = {x_m[16:0], 1'b0};
            exp = -(x_k >>> 1);
            neg = 1'b0;
            if (x_zero) begin
                special = 1'b1;
                sval = x_s ? F32_NEG_INF : F32_POS_INF;
            end else if (x_s) begin
                special = 1'b1;
                sval = F32_QNAN;
            end else if (x_inf) begin
                special = 1'b1;
                sval = 32'd0;
            end
        end else begin
            idx = x_m[22:16];
            xl  = {x_m[15:0], 2'b00};
            exp = 10'sd127 - 10'($signed({2'b00, x_e}));
            neg = x_s;
            if (x_inf) begin
                special = 1'b1;
                sval = {x_s, 31'd0};
            end else if (x_zero) begin
                special = 1'b1;
                sval = x_s ? F32_NEG_INF : F32_POS_INF;
            end
        end
        if (x_nan) begin
            special = 1'b1;
            sval = F32_QNAN;
        end
    end

endmodule
