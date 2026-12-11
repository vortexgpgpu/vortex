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

// N rows of W bits reduced to two (sum + carry = the rows' sum mod 2^W) by a
// word-level Wallace tree of 3:2 compressors: ceil(log1.5(N / 2)) levels, the
// geometry front end's multipliers' partial-product reduction.
module VX_raster_geom_csa #(
    parameter N = 32,
    parameter W = 32
) (
    input  wire [N-1:0][W-1:0] rows,
    output wire [W-1:0]        sum,
    output wire [W-1:0]        carry
);
    // rows remaining after level l
    function automatic integer cnt(input integer l);
        integer n;
        n = N;
        for (integer i = 0; i < l; ++i) begin
            n = 2 * (n / 3) + (n % 3);
        end
        return n;
    endfunction
    function automatic integer levels();
        integer l;
        l = 0;
        while (cnt(l) > 2) begin
            l = l + 1;
        end
        return l;
    endfunction
    localparam L = levels();
    `STATIC_ASSERT (N >= 2, ("VX_raster_geom_csa: two rows at least"))

    wire [L:0][N-1:0][W-1:0] lv;    // rows past cnt(l) are zero and unread
    for (genvar i = 0; i < N; ++i) begin : g_in
        assign lv[0][i] = rows[i];
    end
    for (genvar l = 0; l < L; ++l) begin : g_lv
        localparam C = cnt(l);
        localparam G = C / 3;
        for (genvar j = 0; j < G; ++j) begin : g_csa
            wire [W-1:0] a = lv[l][3*j], b = lv[l][3*j+1], c = lv[l][3*j+2];
            assign lv[l+1][2*j]   = a ^ b ^ c;
            assign lv[l+1][2*j+1] = ((a & b) | (a & c) | (b & c)) << 1;
        end
        for (genvar j = 3 * G; j < C; ++j) begin : g_pass
            assign lv[l+1][2*G + (j - 3*G)] = lv[l][j];
        end
        for (genvar j = cnt(l+1); j < N; ++j) begin : g_zero
            assign lv[l+1][j] = '0;
        end
    end
    assign sum   = lv[L][0];
    assign carry = lv[L][1];

endmodule
