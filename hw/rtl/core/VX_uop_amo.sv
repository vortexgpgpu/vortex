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

// VX_uop_amo: checks an atomic's alignment and orders it with the hart's
// other accesses.
//
//   check [release fence] atomic [acquire fence]
//
// The check is an ALU branch-port uop (INST_BR_AMOCHK, INST_BR_LRCHK on rs1)
// that raises the address-misaligned trap when an active lane's address is not
// aligned to the access size. Its warp stalls at decode until the check
// resolves, so the trap is precise; the LSU drops a misaligned atomic itself.
// The check reads the trap pseudo-register, as ECALL does, so that an older
// mtvec write has landed when it traps.
//
// An AMO, LR or SC with .rl is preceded by a release fence (earlier writes
// become visible first) and one with .aq is followed by an acquire fence
// (later reads see what the atomic observed), unless the dcache is itself the
// point of coherence. The fences are plain LSU fence ops carrying the acquire
// or release fence operation; they read and write no register.
//
// A .D atomic on a 32-bit hart (AMO64) is a register-pair atomic: it reads
// rs1, the rs2 pair and the rd pair (the compare-and-swap comparand), and
// writes the rd pair, more than one uop's three source slots and one
// destination. Its atomic becomes a locked burst:
//
//   check [release fence] CMP AMO HI [acquire fence]
//
//   CMP : reads rd, rd+1 as rs2/rs3; the LSU holds them as the comparand
//   AMO : reads rs1, rs2, rs2+1 as rs3; writes rd (old low word)
//   HI  : writes rd+1; reserves it until the LSU retires the atomic's old
//         high word into it
//
// CMP leads every pair atomic, not only compare-and-swap: reading rd+1 makes
// the burst wait for an older write of rd+1 to land, which AMO's own register
// check (rd only) does not cover and which would otherwise race the atomic's
// high word into rd+1. The LSU holds one comparand per issue slot and operand
// collector, so the lock keeps another warp of the slot from issuing between
// CMP and HI. x0 as a pair base names x0 for both halves.

module VX_uop_amo import VX_gpu_pkg::*; (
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

    wire aq = ibuf_in.op_args.lsu.amo_aq && !DCACHE_SHARED_LLC;
    wire rl = ibuf_in.op_args.lsu.amo_rl && !DCACHE_SHARED_LLC;
    wire is_lr  = (ibuf_in.op_args.lsu.amo_op == AMO_OP_LR);
    wire is_d   = (inst_lsu_wsize(INST_LSU_BITS'(ibuf_in.op_type)) == 2'd3);
`ifdef VX_CFG_EXT_AMO64_ENABLE
    wire is_pair = is_d;
`else
    wire is_pair = 1'b0;
`endif
    // the atomic's uops: one, or CMP, AMO and HI
    wire [UOP_CTR_W-1:0] amo_len = is_pair ? UOP_CTR_W'(3) : UOP_CTR_W'(1);
    assign uop_count = UOP_CTR_W'(1) + amo_len + UOP_CTR_W'(aq) + UOP_CTR_W'(rl);

    wire [UOP_CTR_W-1:0] amo_idx = UOP_CTR_W'(1) + UOP_CTR_W'(rl);
    wire is_chk = (uop_idx == '0);
    wire is_rel = rl && (uop_idx == UOP_CTR_W'(1));
    wire is_acq = aq && (uop_idx == amo_idx + amo_len);
    wire is_cmp = is_pair && (uop_idx == amo_idx);
    wire is_hi  = is_pair && (uop_idx == amo_idx + UOP_CTR_W'(2));

    wire [RV_REGS_BITS-1:0] rd_idx  = get_reg_idx(ibuf_in.rd);
    wire [RV_REGS_BITS-1:0] rs2_idx = get_reg_idx(ibuf_in.rs2);
    wire [NUM_REGS_BITS-1:0] rd_hi  = (rd_idx != 0)  ? make_reg_num(REG_TYPE_I, rd_idx | RV_REGS_BITS'(1))  : '0;
    wire [NUM_REGS_BITS-1:0] rs2_hi = (rs2_idx != 0) ? make_reg_num(REG_TYPE_I, rs2_idx | RV_REGS_BITS'(1)) : '0;

    ibuffer_t ibuf_r;
    always_comb begin
        ibuf_r = ibuf_in;
        if (is_chk) begin
            ibuf_r.ex_type  = EX_ALU;
            ibuf_r.op_type  = INST_OP_BITS'(is_lr ? INST_BR_LRCHK : INST_BR_AMOCHK);
            ibuf_r.op_args  = '0;
            ibuf_r.op_args.br.xtype   = ALU_TYPE_BRANCH;
            ibuf_r.op_args.br.use_PC  = 1'b1;
            ibuf_r.op_args.br.use_imm = 1'b1;
            ibuf_r.op_args.br.imm20   = 20'd2; // PC + 4: a PC-relative offset is in halfwords
            ibuf_r.op_args.br.is_rvc  = is_d;
            ibuf_r.wb       = 1'b0;
            ibuf_r.rd_xregs = '0;
            ibuf_r.rd_xregs[XREG_2] = 1'b1;
            ibuf_r.wr_xregs = '0;
            ibuf_r.used_rs  = NUM_SRC_OPDS'(1);
        end else if (is_rel || is_acq) begin
            ibuf_r.op_type  = INST_OP_BITS'(INST_LSU_FENCE);
            ibuf_r.op_args  = '0;
            ibuf_r.op_args.lsu.amo_op = amo_op_e'(fence_op_t'{io: 1'b0, sys: 1'b0, rel: is_rel, acq: is_acq});
            ibuf_r.wb       = 1'b0;
            ibuf_r.rd_xregs = '0;
            ibuf_r.wr_xregs = '0;
            ibuf_r.used_rs  = '0;
        end else if (is_cmp) begin
            ibuf_r.op_args.lsu.amo_valid = 1'b0;
            ibuf_r.op_args.lsu.amo_pair  = 1'b1;
            ibuf_r.op_args.lsu.is_store  = 1'b1;
            ibuf_r.wb       = 1'b0;
            ibuf_r.rd       = '0;
            ibuf_r.rs2      = ibuf_in.rd;
            ibuf_r.rs3      = rd_hi;
            ibuf_r.used_rs  = 3'b110;
            ibuf_r.fu_lock  = 1'b1;
            ibuf_r.fu_unlock = 1'b0;
        end else if (is_hi) begin
            ibuf_r.op_args.lsu.amo_valid = 1'b0;
            ibuf_r.op_args.lsu.amo_pair  = 1'b1;
            ibuf_r.op_args.lsu.is_store  = 1'b0;
            ibuf_r.rd       = rd_hi;
            ibuf_r.used_rs  = '0;
            ibuf_r.fu_lock  = 1'b0;
            ibuf_r.fu_unlock = 1'b1;
        end else if (is_pair) begin
            ibuf_r.rs3      = rs2_hi;
            ibuf_r.used_rs  = 3'b111;
            ibuf_r.fu_lock  = 1'b0;
            ibuf_r.fu_unlock = 1'b0;
        end
    end
    assign ibuf_out = ibuf_r;

endmodule
