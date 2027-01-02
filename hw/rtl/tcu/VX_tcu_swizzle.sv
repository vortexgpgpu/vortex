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

`ifdef VX_CFG_TCU_WGMMA_ENABLE

//
// Gather address of NUM_COLS consecutive rows of a swizzled operand.
//
// A bank-row holds NUM_COLS K-slices (TCU_WG_FEDP_K 32-bit words each). The
// swizzled layout stores the slice of column c, bank-row q at column
// c ^ (q mod NUM_COLS) of the same bank-row. The operand's row stride is
// 2^j slices, j in [0, log2(NUM_COLS)] (one-hot in `stride`), and for a
// stride below a bank-row the NUM_COLS rows start at a multiple of
// NUM_COLS rows from a column below the stride (tcu_swizzle_legal). The
// rows' slices then lie in distinct columns, so one access can read them all.
//
// Column p holds the row whose bank-row q satisfies, with k = p ^ first_col:
//   j = log2(NUM_COLS): q mod NUM_COLS = k, the first such q from first_row
//   otherwise         : q's low j bits are k's, the others first_row's
// first_col's bits from j up are then zero for a group's first row; for a
// later row of the group they do not matter, since only k's low j bits are used.
//
// row_col[i] is the column that holds row i from the first one.
// first_row_next is first_row + NUM_COLS: a caller that has first_row from an
// adder computes it with a second adder alongside, off the address path.
//

module VX_tcu_swizzle #(
    parameter NUM_BANKS       = 4,
    parameter BANK_ADDR_WIDTH = 12,
    parameter NUM_COLS        = 2,
    parameter COL_WIDTH       = $clog2(NUM_COLS)
) (
    input  wire [BANK_ADDR_WIDTH-1:0]                first_row,
    input  wire [BANK_ADDR_WIDTH-1:0]                first_row_next,
    input  wire [COL_WIDTH-1:0]                      first_col,
    input  wire [COL_WIDTH:0]                        stride,

    output wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] bank_row,
    output wire [NUM_COLS-1:0][COL_WIDTH-1:0]        row_col
);
    localparam BANKS_PER_COL = NUM_BANKS / NUM_COLS;
    localparam UPPER_WIDTH   = BANK_ADDR_WIDTH - COL_WIDTH;

    `STATIC_ASSERT (BANKS_PER_COL * NUM_COLS == NUM_BANKS, ("a K-slice must fill whole banks"))
    `STATIC_ASSERT (UPPER_WIDTH > 0, ("a bank must hold more than NUM_COLS rows"))

    wire [COL_WIDTH-1:0]   row_lo = first_row[COL_WIDTH-1:0];
    wire [UPPER_WIDTH-1:0] row_hi = first_row[BANK_ADDR_WIDTH-1:COL_WIDTH];
    wire [UPPER_WIDTH-1:0] row_hi_next = first_row_next[BANK_ADDR_WIDTH-1:COL_WIDTH];
    `UNUSED_VAR (first_row_next[COL_WIDTH-1:0])

    // bit b of the bank-row comes from the column when j > b
    wire [COL_WIDTH-1:0] from_col;
    for (genvar b = 0; b < COL_WIDTH; ++b) begin : g_from_col
        assign from_col[b] = | stride[COL_WIDTH:b+1];
    end

    for (genvar p = 0; p < NUM_COLS; ++p) begin : g_cols
        wire [COL_WIDTH-1:0] k = COL_WIDTH'(p) ^ first_col;
        wire wrap = stride[COL_WIDTH] && (k < row_lo);
        wire [BANK_ADDR_WIDTH-1:0] col_row = {
            wrap ? row_hi_next : row_hi,
            (k & from_col) | (row_lo & ~from_col)
        };
        for (genvar i = 0; i < BANKS_PER_COL; ++i) begin : g_banks
            assign bank_row[p * BANKS_PER_COL + i] = col_row;
        end
    end

    for (genvar i = 0; i < NUM_COLS; ++i) begin : g_rows
        wire [2*COL_WIDTH-1:0] slice = {row_lo, first_col}
                                     + (2*COL_WIDTH)'(i) * (2*COL_WIDTH)'(stride);
        assign row_col[i] = slice[COL_WIDTH-1:0] ^ slice[2*COL_WIDTH-1:COL_WIDTH];
    end

endmodule

`endif // VX_CFG_TCU_WGMMA_ENABLE
