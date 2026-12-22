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

// DTCU descriptor decode (combinational).
//
// Turns the 64-byte descriptor line into the fields the engine keeps and
// checks that the engine can run it. An invalid descriptor is not executed:
// the control unit reports the error code in the done flag. When several
// checks fail the lowest code is reported.
//
// Pointers are memory addresses: the bits of the 64-bit descriptor fields
// above the memory address width are ignored, as a core does for its own
// loads and stores.
//
// The geometry outputs avoid a divider: the last K tile is found by a shift,
// and the control unit finds the last output tile by comparison.

module VX_dtcu_desc import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE = DTCU_ENGINE_SOCKET
) (
    input  wire [DTCU_LINE_DATAW-1:0] line, // descriptor line as read from memory
    input  wire [DTCU_ADDR_W-1:0]     addr, // byte address the descriptor was submitted with
    output wire dtcu_desc_t           desc, // undefined when err != 0
    output wire [DTCU_ERR_BITS-1:0]   err   // DTCU_ERR_NONE or the first failing check
);
    localparam TILE_N_MAX  = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_N_MAX : DTCU_SOCKET_TILE_N_MAX;
    localparam SHAPE_N_MAX = TILE_N_MAX / DTCU_TILE_N_GRAN;

    `STATIC_ASSERT ($bits(dtcu_desc_raw_t) == DTCU_LINE_DATAW, ("the descriptor must fill exactly one line"))
    `STATIC_ASSERT (DTCU_TILE_N_GRAN == 16 && SHAPE_N_MAX < 16, ("tile width does not fit the tile_n field"))

    wire dtcu_desc_raw_t raw = line;

    wire zero_acc = raw.flags[DTCU_FLAG_ZERO_ACC];
    wire no_tma   = raw.flags[DTCU_FLAG_NO_TMA];

    ///////////////////////////////////////////////////////////////////////////
    // Fields. A K tile holds 16 fp16 elements in 8 words; the last K tile of
    // a GEMM may be shorter and its last word may hold a single element.

    wire [15:0] k_m1 = raw.K - 16'd1;

    assign desc.ptrA     = raw.ptrA[DTCU_ADDR_W-1:0];
    assign desc.ptrB     = raw.ptrB[DTCU_ADDR_W-1:0];
    assign desc.ptrC     = raw.ptrC[DTCU_ADDR_W-1:0];
    assign desc.ptrD     = raw.ptrD[DTCU_ADDR_W-1:0];
    assign desc.ldmA     = raw.ldmA;
    assign desc.ldmB     = raw.ldmB;
    assign desc.ldmC     = raw.ldmC;
    assign desc.ldmD     = raw.ldmD;
    assign desc.M        = raw.M;
    assign desc.N        = raw.N;
    assign desc.K        = raw.K;
    assign desc.zero_acc = zero_acc;
    assign desc.no_tma   = no_tma;
    assign desc.tile_n   = {raw.shape_n_size[3:0], 4'b0};
    assign desc.k_last   = k_m1[15:4];
    assign desc.kw_last  = {1'b0, k_m1[3:1]} + 4'd1;
    assign desc.k_odd    = raw.K[0];

    ///////////////////////////////////////////////////////////////////////////
    // Checks, in the order of their codes.

    // the engine reads the descriptor with a single line request
    wire e_desc_align = (addr[DTCU_LINE_OFFW-1:0] != 0);

    wire e_dim_zero = (raw.M == 0) || (raw.N == 0) || (raw.K == 0);

    wire e_flags = (raw.flags[7:DTCU_FLAG_BITS] != 0);

    wire e_shape_n = (raw.shape_n_size == 0) || (raw.shape_n_size > 8'(SHAPE_N_MAX));

    wire e_shape_pol = (raw.shape_policy != 0);

    // fp16 operands accumulated in fp32
    wire e_format = (raw.fmt_s != 8'(TCU_FP16_ID)) || (raw.fmt_d != 8'(TCU_FP32_ID));

    // Every operand word the engine moves must lie inside one line: pointers
    // and the byte stride of an A row or a B column (2 * ldm) are multiples
    // of 4. C is not read under ZERO_ACC.
    wire e_word_align = (raw.ptrA[1:0] != 0) || (raw.ptrB[1:0] != 0) || (raw.ptrD[1:0] != 0)
                     || raw.ldmA[0] || raw.ldmB[0]
                     || (~zero_acc && (raw.ptrC[1:0] != 0));

    // Rows of D must not overlap in memory: a byte of D has one value. The
    // rows of A and C and the columns of B may overlap (a stride smaller than
    // the row, down to 0): they are only read.
    wire rows_gt1 = (raw.M > 16'd1);
    wire e_ldm = rows_gt1 && (raw.ldmD < 32'(raw.N));

    reg [DTCU_ERR_BITS-1:0] err_w;
    always @(*) begin
        if (e_desc_align) begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_DESC_ALIGN);
        end else if (e_dim_zero) begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_DIM_ZERO);
        end else if (e_flags) begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_FLAGS);
        end else if (e_shape_n) begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_SHAPE_N);
        end else if (e_shape_pol) begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_SHAPE_POL);
        end else if (e_format) begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_FORMAT);
        end else if (e_word_align) begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_WORD_ALIGN);
        end else if (e_ldm) begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_LDM);
        end else begin
            err_w = DTCU_ERR_BITS'(DTCU_ERR_NONE);
        end
    end
    assign err = err_w;

    `UNUSED_VAR (k_m1[0])
    `UNUSED_VAR (raw.done)
    `UNUSED_VAR (addr[DTCU_ADDR_W-1:DTCU_LINE_OFFW])
    if (DTCU_ADDR_W < 64) begin : g_ptr_upper
        `UNUSED_VAR ({raw.ptrA[63:DTCU_ADDR_W], raw.ptrB[63:DTCU_ADDR_W], raw.ptrC[63:DTCU_ADDR_W], raw.ptrD[63:DTCU_ADDR_W]})
    end

endmodule
