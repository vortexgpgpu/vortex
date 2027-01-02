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

// VX_uop_packld: Micro-op sequencer for pack-load, wide store and matrix load/store instructions.
//
// Expands one vx_packlb_f / vx_packlh_f instruction into N sequential LSU uops:
//   pack==1 (PACKLB) → 4 byte loads
//   pack==2 (PACKLH) → 2 halfword loads
//   The leading uops load unsigned (LBU/LHU) and write their element. The last
//   loads signed (LB/LH) and writes every byte from its element up, so the
//   packed word is sign-extended to XLEN, as Zfinx holds a single in an x
//   register.
//   pack==3 (vx_fsw.d/.q) → 2 or 4 plain sw uops (a wide load, vx_flw.d/.q,
//   is one LSU instruction and does not come here)
//   pack==3 with bytesel offset 2/3 (vx_ldm, vx_stm) → 4/8 lw/sw, one per
//   register of a matrix fragment
//
// A pack-load uop encodes its index in op_args.lsu.offset[1:0]; the LSU AGU
// reads pack (non-zero) to identify it and computes
//   eff_rs1[lane] = rs1[lane] + rs2[lane] * uop_idx   (shift-and-add)
// A wide uop carries word k in offset[3:2] and register fs2+k, and leaves
// with pack cleared, so the LSU sees a plain sw.
// A fragment uop e moves element e of the fragment, column by column: it
// reads its base from rs1 | grp(e), ORs its column into the immediate (whose
// low 3 bits hold the shape) and moves register fd/fs2 + reg(e), where the
// fragment layout puts that element.

module VX_uop_packld import VX_gpu_pkg::*; (
    input clk,
    input reset,

    input  ibuffer_t ibuf_in,
    output ibuffer_t ibuf_out,

    input wire start,
    input wire advance,
    input wire [UOP_CTR_W-1:0] uop_idx,
    output wire [UOP_CTR_W-1:0] uop_count
);
    `UNUSED_VAR ({clk, reset, start, advance, uop_idx})

`ifdef EXT_LDST_ANY_ENABLE
    // pack==1 → PACKLB: 4 byte-load uops;
    // pack==2 → PACKLH: 2 halfword-load uops;
    // pack==3 → bytesel offset 0/1: a wide pair/quad, 2 or 4 uops;
    //           bytesel offset 2/3: a 4/8-register fragment
    wire is_packlb = (ibuf_in.op_args.lsu.pack == 2'b01);
    wire is_packlh = (ibuf_in.op_args.lsu.pack == 2'b10);
    wire is_wide   = (ibuf_in.op_args.lsu.pack == 2'b11);
`ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
`ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
    wire is_matrix = is_wide && ibuf_in.bytesel[1];
`else
    wire is_matrix = is_wide;
`endif
    mtx_ldm_uop_t ldm_uop;
`ifdef VX_CFG_XLEN_64
    // A packed fragment (mtx_ldm_uop_pk): a K-paired register moves whole
    // (LD/SD), every other packed register one word a uop (LW/SW of a word).
    wire ldm_amh = mtx_ldm_amh(ibuf_in.op_args.lsu.offset[3:0]);
    mtx_ldm_puop_t ldm_puop;
    assign ldm_puop = mtx_ldm_uop_pk(ldm_amh, ibuf_in.op_args.lsu.offset[2:0], uop_idx[2:0]);
    assign ldm_uop = '{grp: ldm_puop.grp, col: ldm_puop.col, reg_off: ldm_puop.reg_off};

    // uop e of every shape moves its register words, a whole register or one
    // of its words, each word once, in the fragment's packed registers
    for (genvar a = 0; a < 2; ++a) begin : g_ldm_check_pk
        for (genvar s = 0; s < 8; ++s) begin : g_shapes
            if (mtx_ldm_valid(3'(s)) && (a == 0 || mtx_ldm_amh(4'(8 | s)))) begin : g_valid
                localparam CNT = mtx_ldm_count_pk(1'(a), 3'(s));
                for (genvar e = 0; e < CNT; ++e) begin : g_uops
                    for (genvar f = 0; f < e; ++f) begin : g_distinct
                        localparam mtx_ldm_puop_t UE = mtx_ldm_uop_pk(1'(a), 3'(s), 3'(e));
                        localparam mtx_ldm_puop_t UF = mtx_ldm_uop_pk(1'(a), 3'(s), 3'(f));
                        `STATIC_ASSERT ((UE.reg_off != UF.reg_off) || (UE.part && UF.part && (UE.word != UF.word)),
                            ("packed vx_ldm shape %0d uops %0d and %0d move the same register word", s, f, e))
                        `STATIC_ASSERT ((UE.dw == UF.dw) && (UE.part == UF.part) && (UE.word || !UF.word),
                            ("packed vx_ldm shape %0d uops %0d and %0d: one access kind a shape, first words first", s, f, e))
                    end
                end
            end
        end
    end
`else
    assign ldm_uop = mtx_ldm_uop(ibuf_in.op_args.lsu.offset[2:0], uop_idx[2:0]);
`endif

    // uop e of every shape moves its element to or from the register the
    // fragment register layout puts it in, a distinct one per uop
    for (genvar s = 0; s < 6; ++s) begin : g_ldm_check
        if (s != MTX_LDM_IDX_B_SP || MTX_SYM_SPARSE) begin : g_valid
            for (genvar e = 0; e < mtx_ldm_count(3'(s)); ++e) begin : g_uops
                `STATIC_ASSERT (mtx_ldm_reg(3'(s), mtx_ldm_uop(3'(s), 3'(e))) == int'(mtx_ldm_uop_reg(3'(s), 3'(e))),
                    ("vx_ldm shape %0d uop %0d does not follow the fragment register permutation", s, e))
                for (genvar f = 0; f < e; ++f) begin : g_distinct
                    `STATIC_ASSERT (mtx_ldm_uop_reg(3'(s), 3'(f)) != mtx_ldm_uop_reg(3'(s), 3'(e)),
                        ("vx_ldm shape %0d uops %0d and %0d move the same register", s, f, e))
                end
            end
        end
    end
`endif
    // Decode sets the bytesel offset to the uop count: 0 → 2 (PACKLH, a wide
    // pair), 1 → 4 (PACKLB, a wide quad), 2 → 4 and 3 → 8 (fragments)
`ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
    wire cnt8 = ibuf_in.bytesel[1] && ibuf_in.bytesel[0];
`ifdef VX_CFG_XLEN_64
    // offset bit 2 marks a 2-uop packed fragment (mtx_ldm_cnt_sel)
    wire cnt4 = (ibuf_in.bytesel[1] ^ ibuf_in.bytesel[0]) && ~ibuf_in.bytesel[2];
`else
    wire cnt4 = ibuf_in.bytesel[1] ^ ibuf_in.bytesel[0];
`endif
`else
    wire cnt8 = 1'b0;
    wire cnt4 = ibuf_in.bytesel[0];
`endif
    assign uop_count = UOP_CTR_W'({cnt8, cnt4, ~(cnt8 || cnt4), 1'b0});

    wire [1:0] idx2 = uop_idx[1:0];
    wire pack_last = is_packlh ? idx2[0] : (is_packlb && (&idx2));
    wire [XLENB_W-1:0] byte_size = (ibuf_in.op_args.lsu.pack[1] || pack_last) ? '1 : '0;
    wire [XLENB_W-1:0] byte_off  = is_packlb ? XLENB_W'(idx2) : (is_packlh ? XLENB_W'({idx2[0], 1'b0}) : '0);

    // Decode leaves a packed load's offset zero, and a wide access's offset and
    // register have their low group bits clear, so each uop ORs its index in:
    // into offset[1:0] for a packed load; into offset[3:2] (word k) and the
    // register (fs2+k) for a wide store, which becomes a plain sw.
    // A fragment uop replaces offset[2:0] (the shape) with its column and adds
    // its register offset, through the same adder the wide uops use.
`ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
    wire [1:0] wide_idx = is_wide ? idx2 : 2'b00;
`ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
    wire is_wide_word = is_wide && ~ibuf_in.bytesel[1];
`else
    wire is_wide_word = is_wide;
`endif
`else
    wire [1:0] wide_idx = 2'b00;
`endif
    wire [1:0] pack_idx = is_wide ? 2'b00 : idx2;

`ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
`ifdef VX_CFG_XLEN_64
    wire [11:0] off_base = is_matrix ? {ibuf_in.op_args.lsu.offset[11:4], ibuf_in.op_args.lsu.offset[3] && ~ldm_amh, 3'd0}
                                     : ibuf_in.op_args.lsu.offset;
`else
    wire [11:0] off_base = is_matrix ? {ibuf_in.op_args.lsu.offset[11:3], 3'd0} : ibuf_in.op_args.lsu.offset;
`endif
    wire [11:0] off_add  = is_matrix ? 12'(ldm_uop.col) : {8'd0, wide_idx, pack_idx};
    wire [4:0]  reg_add  = is_matrix ? 5'(ldm_uop.reg_off) : 5'(wide_idx);
    wire [1:0]  grp      = is_matrix ? ldm_uop.grp : 2'b00;
`endif

    ibuffer_t ibuf_r;
    logic uop_continue;
    always_comb begin
        ibuf_r = ibuf_in;
        // the last packed uop loads signed: LBU/LHU → LB/LH
        ibuf_r.op_type = ibuf_in.op_type & ~INST_OP_BITS'(pack_last ? 4'b0100 : 4'b0000);
        ibuf_r.op_args.lsu.pack = is_wide ? 2'b00 : ibuf_in.op_args.lsu.pack;
    `ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
        ibuf_r.op_args.lsu.offset = off_base | off_add;
        ibuf_r.rs1 = ibuf_in.rs1 | NUM_REGS_BITS'(grp);
        ibuf_r.rd  = {ibuf_in.rd[NUM_REGS_BITS-1:5], ibuf_in.rd[4:0] + reg_add};
        ibuf_r.rs2 = {ibuf_in.rs2[NUM_REGS_BITS-1:5], ibuf_in.rs2[4:0] + reg_add};
    `else
        ibuf_r.op_args.lsu.offset = ibuf_in.op_args.lsu.offset | {8'd0, wide_idx, pack_idx};
        ibuf_r.rs2 = ibuf_in.rs2 | NUM_REGS_BITS'(wide_idx);
    `endif
        ibuf_r.bytesel = BYTESEL_BITS'({byte_size, byte_off});
    `ifdef VX_CFG_XLEN_64
    `ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
        // A whole packed register is a doubleword access (LW -> LD, SW -> SD);
        // a packed word one word, whose bytesel names it: the bytes a load
        // writes, the word of rs2 a store sends.
        if (is_matrix && ldm_puop.dw) begin
            ibuf_r.op_type = ibuf_in.op_type | INST_OP_BITS'(4'b0001);
        end
        if (is_matrix && ldm_puop.part) begin
            ibuf_r.bytesel = BYTESEL_BITS'({XLENB_W'(3), ldm_puop.word, 2'b00});
        end
    `endif
    `endif
        // every uop of a wide store or fragment access but its last continues
        // the sequence unlocked, so several warps' accesses interleave at issue
        // as their scalar accesses do
    `ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
        uop_continue = (is_matrix && (uop_idx[2:0] != 3'(uop_count - 1)))
    `ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
                    || (is_wide_word && (~idx2[0] || (ibuf_in.bytesel[0] && ~idx2[1])))
    `endif
                     ;
    `else
        uop_continue = is_wide_word && (~idx2[0] || (ibuf_in.bytesel[0] && ~idx2[1]));
    `endif
        ibuf_r.fu_lock   = ~uop_continue;
        ibuf_r.fu_unlock = ~uop_continue;
    end
    assign ibuf_out = ibuf_r;
`else
    wire is_packlh = (ibuf_in.op_args.lsu.pack == 2'b10);
    assign uop_count = is_packlh ? UOP_CTR_W'(2) : UOP_CTR_W'(4);

    wire [1:0] idx2 = uop_idx[1:0];
    wire pack_last = is_packlh ? idx2[0] : (&idx2);
    wire [XLENB_W-1:0] byte_size = (is_packlh || pack_last) ? '1 : '0;
    wire [XLENB_W-1:0] byte_off  = is_packlh ? XLENB_W'({idx2[0], 1'b0}) : XLENB_W'(idx2);

    ibuffer_t ibuf_r;
    always_comb begin
        ibuf_r = ibuf_in;
        // the last packed uop loads signed: LBU/LHU → LB/LH
        ibuf_r.op_type = ibuf_in.op_type & ~INST_OP_BITS'(pack_last ? 4'b0100 : 4'b0000);
        ibuf_r.op_args.lsu.offset = {10'd0, idx2};
        ibuf_r.bytesel = BYTESEL_BITS'({byte_size, byte_off});
    end
    assign ibuf_out = ibuf_r;
`endif

endmodule
