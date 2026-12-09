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

// Pure combinational RVA RMW kernel. Given the cache line's current word
// at the AMO byte offset, the rs2 operand, and (for compare-and-swap) the
// comparand, derives:
//   - new_word: the value to write back for store-bearing AMOs (all except LR).
//   - ret_word: the original loaded value, sign-extended into rd.
//               For SC the bank overrides this with 0/1 outside this module.
// DATA_WIDTH is the synthesized operand width (= the cache word width, capped
// at 64): a 32-bit-word cache can only carry .W atomics, so the adder and
// comparators are built 32-bit rather than 64-bit. width selects .W vs .D and
// is only meaningful when DATA_WIDTH > 32. ARITH_WIDTH bounds every op except
// compare-and-swap: a 32-bit hart without AMO64 issues no 64-bit atomic, so
// its adder and comparators shrink to 32 bits while the CAS equality keeps the
// full width.
module VX_amo_alu import VX_gpu_pkg::*; #(
    parameter DATA_WIDTH  = 64,
    parameter ARITH_WIDTH = DATA_WIDTH
) (
    input  amo_op_e     op,
    input  wire         is_unsigned, // selects MIN/MAX variant
    input  wire [1:0]   width,        // 2 = .W, 3 = .D
    input  wire [63:0]  old_word,
    input  wire [63:0]  rhs,
    input  wire [63:0]  cmp,         // compare-and-swap comparand
    output wire [63:0]  new_word,
    output wire [63:0]  ret_word
);
    localparam AW  = DATA_WIDTH;
    localparam ARW = (ARITH_WIDTH < AW) ? ARITH_WIDTH : AW;

    // .W and .D only differ when the datapath is wider than 32 bits;
    // a <= 32-bit operand width can only ever be a .W atomic. Non-CAS ops
    // additionally cap at ARW (a .D non-CAS atomic cannot reach an
    // ARITH_WIDTH=32 build; the bank asserts this).
    wire is_w = (AW > 32) ? (width == 2'd2) : 1'b1;
    wire arith_w = (ARW > 32) ? is_w : 1'b1;
    if (AW <= 32) begin : g_w_only
        `UNUSED_VAR (width)
    end
    if (AW < 64) begin : g_hi_unused
        `UNUSED_VAR (old_word[63:AW])
        `UNUSED_VAR (rhs[63:AW])
    end

    wire [AW-1:0] a = old_word[AW-1:0];
    wire [AW-1:0] b = rhs[AW-1:0];

    wire [ARW-1:0] a_v = a[ARW-1:0];
    wire [ARW-1:0] b_v = b[ARW-1:0];

    // a < b, signed or unsigned, at .W or .D. The compare is split at bit 32:
    // two 32-bit compares side by side instead of one full-width one. A
    // signed compare is the unsigned compare of the operands with their sign
    // bits flipped, so each compare's output is the order itself; the low
    // half is signed only as a .W operand (the extension of a .W operand
    // only decides the sign, taken from bit 31).
    wire sgn_lo = ~is_unsigned && arith_w;
    wire lo_lt  = ({a_v[31] ^ sgn_lo, a_v[30:0]} < {b_v[31] ^ sgn_lo, b_v[30:0]});
    wire lt;
    if (ARW > 32) begin : g_lt_d
        wire [ARW-33:0] a_hi = a_v[ARW-1:32];
        wire [ARW-33:0] b_hi = b_v[ARW-1:32];
        wire hi_lt  = ({a_hi[ARW-33] ^ ~is_unsigned, a_hi[ARW-34:0]} < {b_hi[ARW-33] ^ ~is_unsigned, b_hi[ARW-34:0]});
        wire hi_eq  = (a_hi == b_hi);
        assign lt = (arith_w || hi_eq) ? lo_lt : hi_lt;
    end else begin : g_lt_w
        assign lt = lo_lt;
    end

    // a + b: the upper half is added both ways beside the lower half's
    // carry, which then selects.
    wire [ARW-1:0] sum;
    if (ARW > 32) begin : g_add_d
        wire [32:0]     lo_sum  = {1'b0, a_v[31:0]} + {1'b0, b_v[31:0]};
        wire [ARW-33:0] hi_sum0 = a_v[ARW-1:32] + b_v[ARW-1:32];
        // a + b + 1 as one adder: the carry-in rides in a forced low bit
        wire [ARW-32:0] hi_sum1_c = {a_v[ARW-1:32], 1'b1} + {b_v[ARW-1:32], 1'b1};
        wire [ARW-33:0] hi_sum1 = hi_sum1_c[ARW-32:1];
        `UNUSED_VAR (hi_sum1_c[0])
        assign sum = {(lo_sum[32] ? hi_sum1 : hi_sum0), lo_sum[31:0]};
    end else begin : g_add_w
        assign sum = a_v + b_v;
    end

    // A .W result is the low word, zero-extended; the extension is applied to
    // each candidate rather than after the op select.
    function automatic [ARW-1:0] wext(input [ARW-1:0] x, input w);
        wext = w ? {{(ARW-32){1'b0}}, x[31:0]} : x;
    endfunction

    // MIN keeps a when a < b, MAX keeps b; equal operands give the same value.
    // Both orderings are formed beside the compare, which then selects.
`ifdef VX_DBG_AMO_FAULT
    // Known-bad control for CI negative cases (never synthesized): MIN and
    // MAX trade places.
    wire           is_min    = (op == AMO_OP_MAX);
`else
    wire           is_min    = (op == AMO_OP_MIN);
`endif
    wire           is_minmax = (op == AMO_OP_MIN) || (op == AMO_OP_MAX);
    wire           is_add    = (op == AMO_OP_ADD);
    wire [ARW-1:0] minmax_lt = wext(is_min ? a_v : b_v, arith_w);
    wire [ARW-1:0] minmax_ge = wext(is_min ? b_v : a_v, arith_w);

    // Every other op settles from the operands; it is zero for ADD and
    // MIN/MAX, whose results (the latest) are ORed in, one level after them.
    reg [ARW-1:0] early_res;
    always @(*) begin
        case (op)
            AMO_OP_LR:    early_res = a_v;
            AMO_OP_SC:    early_res = b_v;
            AMO_OP_SWAP:  early_res = b_v;
            AMO_OP_AND:   early_res = a_v & b_v;
            AMO_OP_OR:    early_res = a_v | b_v;
            AMO_OP_XOR:   early_res = a_v ^ b_v;
            AMO_OP_ADD,
            AMO_OP_MIN,
            AMO_OP_MAX:   early_res = '0;
        `ifdef VX_CFG_EXT_ZACAS_ENABLE
            AMO_OP_CAS:   early_res = '0;   // ORed in below
        `endif
            default:      early_res = a_v;
        endcase
        early_res = wext(early_res, arith_w);
    end

    wire [ARW-1:0] arith_res = early_res
                             | ({ARW{is_add}}    & wext(sum, arith_w))
                             | ({ARW{is_minmax}} & (lt ? minmax_lt : minmax_ge));

`ifdef VX_CFG_EXT_ZACAS_ENABLE
    wire [AW-1:0] c = cmp[AW-1:0];
    if (AW < 64) begin : g_cmp_hi_unused
        `UNUSED_VAR (cmp[63:AW])
    end
    wire [AW-1:0] a_cu = is_w ? {{(AW-32){1'b0}}, a[31:0]} : a;
    wire [AW-1:0] b_cu = is_w ? {{(AW-32){1'b0}}, b[31:0]} : b;
    wire [AW-1:0] c_cu = is_w ? {{(AW-32){1'b0}}, c[31:0]} : c;
    // On a mismatch the old value is written back unchanged rather than the
    // store being suppressed; the commit still breaks other harts'
    // reservations on the word, which is the required behaviour and the
    // reason it is not treated as a no-op.
    wire [AW-1:0] cas_res = (a_cu == c_cu) ? b_cu : a_cu;
    wire [AW-1:0] res = ({AW{op == AMO_OP_CAS}} & cas_res) | AW'(arith_res);
`else
    `UNUSED_VAR (cmp)
    if (ARW < AW) begin : g_arith_hi_unused
        `UNUSED_VAR (b[AW-1:ARW])
    end
    wire [AW-1:0] res = AW'(arith_res);
`endif

    // Zero-extend the AW-sized results back to the 64-bit port.
    // For SC the bank overrides ret_word with 0/1.
    assign new_word = 64'(res);
    assign ret_word = 64'(is_w ? {{(AW-32){1'b0}}, a[31:0]} : a);

endmodule
