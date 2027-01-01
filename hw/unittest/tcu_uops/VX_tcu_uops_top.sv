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

// Flat-port wrapper of the tensor micro-op expanders: VX_tcu_uops (the MMA
// steps) and VX_uop_packld (vx_ldm/vx_stm fragment accesses), each a
// combinational table of its macro-op and micro-op index. The fragment's
// bytesel is formed from its immediate as VX_decode forms it.

module VX_tcu_uops_top import VX_gpu_pkg::*, VX_tcu_pkg::*; (
    input  wire                      clk,
    input  wire                      reset,

    // MMA macro-op
    input  wire [INST_OP_BITS-1:0]   mma_op_type,
    input  wire [4:0]                mma_fmt_s,
    input  wire                      mma_a_from_smem,
    input  wire [1:0]                mma_cd_nregs,
    input  wire [NUM_REGS_BITS-1:0]  mma_rd,
    input  wire [NUM_REGS_BITS-1:0]  mma_rs1,
    input  wire [NUM_REGS_BITS-1:0]  mma_rs2,
    input  wire [UOP_CTR_W-1:0]      mma_idx,
    output wire [UOP_CTR_W-1:0]      mma_count,
    output wire [3:0]                mma_step_m,
    output wire [3:0]                mma_step_n,
    output wire [3:0]                mma_step_k,
    output wire                      mma_wb,
    output wire [NUM_SRC_OPDS-1:0]   mma_used_rs,
    output wire [NUM_REGS_BITS-1:0]  mma_uop_rd,
    output wire [NUM_REGS_BITS-1:0]  mma_uop_rs1,
    output wire [NUM_REGS_BITS-1:0]  mma_uop_rs2,
    output wire [NUM_REGS_BITS-1:0]  mma_uop_rs3,

    // fragment access macro-op (vx_ldm: lw, vx_stm: sw)
    input  wire                      ldm_store,
    input  wire [11:0]               ldm_imm,
    input  wire [NUM_REGS_BITS-1:0]  ldm_rd,
    input  wire [NUM_REGS_BITS-1:0]  ldm_rs1,
    input  wire [NUM_REGS_BITS-1:0]  ldm_rs2,
    input  wire [UOP_CTR_W-1:0]      ldm_idx,
    output wire                      ldm_valid,
    output wire [UOP_CTR_W-1:0]      ldm_count,
    output wire [INST_OP_BITS-1:0]   ldm_uop_op_type,
    output wire [11:0]               ldm_uop_offset,
    output wire [NUM_REGS_BITS-1:0]  ldm_uop_rd,
    output wire [NUM_REGS_BITS-1:0]  ldm_uop_rs1,
    output wire [NUM_REGS_BITS-1:0]  ldm_uop_rs2,
    output wire [BYTESEL_BITS-1:0]   ldm_uop_bytesel
);
    ibuffer_t mma_in, mma_out;
    always_comb begin
        mma_in = '0;
        mma_in.ex_type = EX_TCU;
        mma_in.op_type = mma_op_type;
        mma_in.op_args.tcu.fmt_s = mma_fmt_s;
        mma_in.op_args.tcu.fmt_d = tcu_fmt_is_int(mma_fmt_s) ? TCU_FMT_WIDTH'(TCU_I32_ID) : TCU_FMT_WIDTH'(TCU_FP32_ID);
        mma_in.op_args.tcu.a_from_smem = mma_a_from_smem;
        mma_in.op_args.tcu.cd_nregs = mma_cd_nregs;
        mma_in.wb  = 1'b1;
        mma_in.rd  = mma_rd;
        mma_in.rs1 = mma_rs1;
        mma_in.rs2 = mma_rs2;
        mma_in.used_rs = '1;
        mma_in.tmask = '1;
    end

    VX_tcu_uops tcu_uops (
        .clk       (clk),
        .reset     (reset),
        .ibuf_in   (mma_in),
        .ibuf_out  (mma_out),
        .start     (1'b0),
        .advance   (1'b0),
        .uop_idx   (mma_idx),
        .uop_count (mma_count)
    );

    assign mma_step_m  = mma_out.op_args.tcu.step_m;
    assign mma_step_n  = mma_out.op_args.tcu.step_n;
    assign mma_step_k  = mma_out.op_args.tcu.step_k;
    assign mma_wb      = mma_out.wb;
    assign mma_used_rs = mma_out.used_rs;
    assign mma_uop_rd  = mma_out.rd;
    assign mma_uop_rs1 = mma_out.rs1;
    assign mma_uop_rs2 = mma_out.rs2;
    assign mma_uop_rs3 = mma_out.rs3;

    ibuffer_t ldm_in, ldm_out;
    always_comb begin
        ldm_in = '0;
        ldm_in.ex_type = EX_LSU;
        ldm_in.op_type = ldm_store ? INST_OP_BITS'(INST_LSU_SW) : INST_OP_BITS'(INST_LSU_LW);
        ldm_in.op_args.lsu.is_store = ldm_store;
        ldm_in.op_args.lsu.is_float = 1'b1;
        ldm_in.op_args.lsu.pack     = 2'b11;
        ldm_in.op_args.lsu.offset   = ldm_imm;
        // as VX_decode
        ldm_in.bytesel = BYTESEL_BITS'({XLENB_W'(XLENB-1), mtx_ldm_cnt_sel(mtx_ldm_amh(ldm_imm[3:0]), ldm_imm[2:0])});
        ldm_in.wb  = ~ldm_store;
        ldm_in.rd  = ldm_rd;
        ldm_in.rs1 = ldm_rs1;
        ldm_in.rs2 = ldm_rs2;
        ldm_in.tmask = '1;
    end
    assign ldm_valid = mtx_ldm_valid(ldm_imm[2:0]);

    VX_uop_packld uop_packld (
        .clk       (clk),
        .reset     (reset),
        .ibuf_in   (ldm_in),
        .ibuf_out  (ldm_out),
        .start     (1'b0),
        .advance   (1'b0),
        .uop_idx   (ldm_idx),
        .uop_count (ldm_count)
    );

    assign ldm_uop_op_type = ldm_out.op_type;
    assign ldm_uop_offset  = ldm_out.op_args.lsu.offset;
    assign ldm_uop_rd      = ldm_out.rd;
    assign ldm_uop_rs1     = ldm_out.rs1;
    assign ldm_uop_rs2     = ldm_out.rs2;
    assign ldm_uop_bytesel = ldm_out.bytesel;

    `UNUSED_VAR ({mma_out, ldm_out})

endmodule
