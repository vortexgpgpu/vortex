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
    assign uop_count = UOP_CTR_W'(2) + UOP_CTR_W'(aq) + UOP_CTR_W'(rl);

    wire [UOP_CTR_W-1:0] amo_idx = UOP_CTR_W'(1) + UOP_CTR_W'(rl);
    wire is_chk = (uop_idx == '0);
    wire is_rel = rl && (uop_idx == UOP_CTR_W'(1));
    wire is_acq = aq && (uop_idx == amo_idx + UOP_CTR_W'(1));
    wire is_lr  = (ibuf_in.op_args.lsu.amo_op == AMO_OP_LR);
    wire is_d   = (inst_lsu_wsize(INST_LSU_BITS'(ibuf_in.op_type)) == 2'd3);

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
            ibuf_r.op_args.br.imm20   = 20'd2; // PC + 4, in halfwords like every branch offset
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
        end
    end
    assign ibuf_out = ibuf_r;

endmodule
