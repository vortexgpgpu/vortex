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

`ifdef VX_CFG_EXT_F_ENABLE

// VX_uop_fdiv: FDIV and FSQRT as TFU micro-ops (not IEEE-exact).
//
// Every uop writes only rd, so a source that rd aliases is consumed before rd
// is first overwritten:
//
//   FDIV, rd != rs1         : rd = rcp(rs2); rd = rs1 * rd
//   FDIV, rd == rs1 != rs2  : rd = rcp(rd);  rd = rd * rs2; rd = rcp(rd)
//   FDIV, rd == rs1 == rs2  : rd = |rd|; rd = lg2(rd); rd = rd - rd; rd = ex2(rd)
//   FSQRT                   : rd = rsqrt(rs1); rd = rcp(rd)
//
// x/x goes through lg2 so that 0, inf and NaN still give NaN. A double runs
// each TFU step on its single-precision conversion: rd = cvt.s.d(src),
// rd = tfu(rd), rd = cvt.d.s(rd).
module VX_uop_fdiv import VX_gpu_pkg::*; (
    input clk,
    input reset,

    input  ibuffer_t ibuf_in,
    output ibuffer_t ibuf_out,

    input wire start,
    input wire advance,
    input wire [UOP_CTR_W-1:0] uop_idx,
    output wire [UOP_CTR_W-1:0] uop_count
);
    `UNUSED_VAR ({clk, reset, start, advance})

    localparam SEL_NONE = 2'd0;
    localparam SEL_RS1  = 2'd1;
    localparam SEL_RS2  = 2'd2;
    localparam SEL_RD   = 2'd3;

    localparam STEP_TFU   = 3'd0; // fn
    localparam STEP_FMUL  = 3'd1;
    localparam STEP_FSUB  = 3'd2;
    localparam STEP_FABS  = 3'd3;
    localparam STEP_CVT_S = 3'd4; // double -> single
    localparam STEP_CVT_D = 3'd5; // single -> double

    wire is_sqrt = (ibuf_in.op_type == INST_OP_BITS'(INST_FPU_SQRT));
`ifdef VX_CFG_EXT_D_ENABLE
    wire is_d = (ibuf_in.op_args.fpu.dst_fmt == INST_FMT_D);
`else
    wire is_d = 1'b0;
`endif
    wire rd_is_rs1 = (ibuf_in.rd == ibuf_in.rs1);
    wire rd_is_rs2 = (ibuf_in.rd == ibuf_in.rs2);

    // uop = {step, fn, sel_a, sel_b}
    localparam UOPW = 3 + INST_TFU_BITS + 2 + 2;
    localparam SEQ_LEN = 8;

    function automatic logic [UOPW-1:0] U(input logic [2:0] step,
                                          input logic [INST_TFU_BITS-1:0] fn,
                                          input logic [1:0] a,
                                          input logic [1:0] b);
        return {step, fn, a, b};
    endfunction

    localparam logic [INST_TFU_BITS-1:0] X = '0;

    // The sequences, as constants so the uop lookup is a shallow ROM. A
    // double's TFU step becomes cvt.s.d, tfu, cvt.d.s.
    localparam logic [SEQ_LEN-1:0][UOPW-1:0] SEQ_SQRT = {
        {6{U(STEP_TFU, X, SEL_NONE, SEL_NONE)}},
        U(STEP_TFU, INST_TFU_RCP,   SEL_RD,  SEL_NONE),
        U(STEP_TFU, INST_TFU_RSQRT, SEL_RS1, SEL_NONE)};
    localparam logic [SEQ_LEN-1:0][UOPW-1:0] SEQ_DIV = {
        {6{U(STEP_TFU, X, SEL_NONE, SEL_NONE)}},
        U(STEP_FMUL, X, SEL_RS1, SEL_RD),
        U(STEP_TFU, INST_TFU_RCP, SEL_RS2, SEL_NONE)};
    localparam logic [SEQ_LEN-1:0][UOPW-1:0] SEQ_DIV_RD_RS1 = {
        {5{U(STEP_TFU, X, SEL_NONE, SEL_NONE)}},
        U(STEP_TFU, INST_TFU_RCP, SEL_RD, SEL_NONE),
        U(STEP_FMUL, X, SEL_RD, SEL_RS2),
        U(STEP_TFU, INST_TFU_RCP, SEL_RD, SEL_NONE)};
    localparam logic [SEQ_LEN-1:0][UOPW-1:0] SEQ_DIV_SELF = {
        {4{U(STEP_TFU, X, SEL_NONE, SEL_NONE)}},
        U(STEP_TFU, INST_TFU_EX2, SEL_RD, SEL_NONE),
        U(STEP_FSUB, X, SEL_RD, SEL_RD),
        U(STEP_TFU, INST_TFU_LG2, SEL_RD, SEL_NONE),
        U(STEP_FABS, X, SEL_RD, SEL_RD)};
    localparam logic [SEQ_LEN-1:0][UOPW-1:0] SEQ_SQRT_D = {
        {2{U(STEP_TFU, X, SEL_NONE, SEL_NONE)}},
        U(STEP_CVT_D, X, SEL_RD, SEL_NONE),
        U(STEP_TFU, INST_TFU_RCP, SEL_RD, SEL_NONE),
        U(STEP_CVT_S, X, SEL_RD, SEL_NONE),
        U(STEP_CVT_D, X, SEL_RD, SEL_NONE),
        U(STEP_TFU, INST_TFU_RSQRT, SEL_RD, SEL_NONE),
        U(STEP_CVT_S, X, SEL_RS1, SEL_NONE)};
    localparam logic [SEQ_LEN-1:0][UOPW-1:0] SEQ_DIV_D = {
        {4{U(STEP_TFU, X, SEL_NONE, SEL_NONE)}},
        U(STEP_FMUL, X, SEL_RS1, SEL_RD),
        U(STEP_CVT_D, X, SEL_RD, SEL_NONE),
        U(STEP_TFU, INST_TFU_RCP, SEL_RD, SEL_NONE),
        U(STEP_CVT_S, X, SEL_RS2, SEL_NONE)};
    localparam logic [SEQ_LEN-1:0][UOPW-1:0] SEQ_DIV_RD_RS1_D = {
        U(STEP_TFU, X, SEL_NONE, SEL_NONE),
        U(STEP_CVT_D, X, SEL_RD, SEL_NONE),
        U(STEP_TFU, INST_TFU_RCP, SEL_RD, SEL_NONE),
        U(STEP_CVT_S, X, SEL_RD, SEL_NONE),
        U(STEP_FMUL, X, SEL_RD, SEL_RS2),
        U(STEP_CVT_D, X, SEL_RD, SEL_NONE),
        U(STEP_TFU, INST_TFU_RCP, SEL_RD, SEL_NONE),
        U(STEP_CVT_S, X, SEL_RD, SEL_NONE)};
    localparam logic [SEQ_LEN-1:0][UOPW-1:0] SEQ_DIV_SELF_D = {
        U(STEP_CVT_D, X, SEL_RD, SEL_NONE),
        U(STEP_TFU, INST_TFU_EX2, SEL_RD, SEL_NONE),
        U(STEP_CVT_S, X, SEL_RD, SEL_NONE),
        U(STEP_FSUB, X, SEL_RD, SEL_RD),
        U(STEP_CVT_D, X, SEL_RD, SEL_NONE),
        U(STEP_TFU, INST_TFU_LG2, SEL_RD, SEL_NONE),
        U(STEP_CVT_S, X, SEL_RD, SEL_NONE),
        U(STEP_FABS, X, SEL_RD, SEL_RD)};

    logic [SEQ_LEN-1:0][UOPW-1:0] seq;
    logic [UOP_CTR_W-1:0] count;

    always_comb begin
        case ({is_d, is_sqrt, rd_is_rs1, rd_is_rs2})
        4'b0100, 4'b0101, 4'b0110, 4'b0111: begin seq = SEQ_SQRT;         count = 2; end
        4'b0000, 4'b0001:                   begin seq = SEQ_DIV;          count = 2; end
        4'b0010:                            begin seq = SEQ_DIV_RD_RS1;   count = 3; end
        4'b0011:                            begin seq = SEQ_DIV_SELF;     count = 4; end
        4'b1100, 4'b1101, 4'b1110, 4'b1111: begin seq = SEQ_SQRT_D;       count = 6; end
        4'b1000, 4'b1001:                   begin seq = SEQ_DIV_D;        count = 4; end
        4'b1010:                            begin seq = SEQ_DIV_RD_RS1_D; count = 7; end
        default:                            begin seq = SEQ_DIV_SELF_D;   count = 8; end
        endcase
    end

    assign uop_count = count;

    wire [2:0] step;
    wire [INST_TFU_BITS-1:0] fn;
    wire [1:0] sel_a, sel_b;
    assign {step, fn, sel_a, sel_b} = seq[uop_idx[2:0]];
    `UNUSED_VAR (uop_idx[UOP_CTR_W-1:3])

    function automatic logic [NUM_REGS_BITS-1:0] sel_reg(input logic [1:0] sel,
                                                         input logic [NUM_REGS_BITS-1:0] rs1,
                                                         input logic [NUM_REGS_BITS-1:0] rs2,
                                                         input logic [NUM_REGS_BITS-1:0] rd);
        case (sel)
        SEL_RS1: return rs1;
        SEL_RS2: return rs2;
        SEL_RD:  return rd;
        default: return '0;
        endcase
    endfunction

    wire [INST_FMT_BITS-1:0] fmt = ibuf_in.op_args.fpu.dst_fmt;

    ibuffer_t ibuf_r;

    always_comb begin
        ibuf_r = ibuf_in;
        ibuf_r.rs1       = sel_reg(sel_a, ibuf_in.rs1, ibuf_in.rs2, ibuf_in.rd);
        ibuf_r.rs2       = sel_reg(sel_b, ibuf_in.rs1, ibuf_in.rs2, ibuf_in.rd);
        ibuf_r.rs3       = '0;
        ibuf_r.used_rs   = NUM_SRC_OPDS'({1'b0, (sel_b != SEL_NONE), 1'b1});
        ibuf_r.fu_lock   = 1'b1;
        ibuf_r.fu_unlock = 1'b1;
        ibuf_r.op_args   = '0;
        if (step == STEP_TFU) begin
            ibuf_r.ex_type  = EX_SFU;
            ibuf_r.op_type  = INST_OP_BITS'(INST_SFU_TFU);
            ibuf_r.op_args.tfu.fn = fn;
            ibuf_r.rd_xregs = '0;
            ibuf_r.wr_xregs = '0;
        end else begin
            ibuf_r.ex_type = EX_FPU;
            ibuf_r.op_args.fpu.frm     = ibuf_in.op_args.fpu.frm;
            ibuf_r.op_args.fpu.src_fmt = fmt;
            ibuf_r.op_args.fpu.dst_fmt = fmt;
            case (step)
            STEP_FMUL: ibuf_r.op_type = INST_OP_BITS'(INST_FPU_MUL);
            STEP_FSUB: begin
                ibuf_r.op_type = INST_OP_BITS'(INST_FPU_ADD);
                ibuf_r.op_args.fpu.op_mod = 1'b1;
            end
            STEP_FABS: begin
                ibuf_r.op_type = INST_OP_BITS'(INST_FPU_MISC);
                ibuf_r.op_args.fpu.frm = INST_FRM_BITS'(2); // FSGNJX
                ibuf_r.rd_xregs = '0;
                ibuf_r.wr_xregs = '0;
            end
            STEP_CVT_S: begin
                ibuf_r.op_type = INST_OP_BITS'(INST_FPU_F2F);
                ibuf_r.op_args.fpu.src_fmt = INST_FMT_D;
                ibuf_r.op_args.fpu.dst_fmt = INST_FMT_S;
            end
            default: begin // STEP_CVT_D
                ibuf_r.op_type = INST_OP_BITS'(INST_FPU_F2F);
                ibuf_r.op_args.fpu.src_fmt = INST_FMT_S;
                ibuf_r.op_args.fpu.dst_fmt = INST_FMT_D;
            end
            endcase
        end
    end

    assign ibuf_out = ibuf_r;

endmodule

`endif
