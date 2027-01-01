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

module VX_decode import
`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_pkg::*,
`endif
    VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

    input wire [FETCH_FSW_W-1:0] slice_id,

    // inputs
    VX_fetch_if.slave       fetch_if,

    // outputs
    VX_decode_if.master     decode_if,
    VX_decode_sched_if.master decode_sched_if
);

    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_VAR (clk)
    `UNUSED_VAR (reset)
`ifndef DBG_TRACE_PIPELINE
    `UNUSED_VAR (slice_id)
`endif

    localparam OUT_DATAW = $bits(decode_t);

    reg [EX_BITS-1:0] ex_type;
    reg [INST_OP_BITS-1:0] op_type;
    op_args_t op_args;
    reg [NUM_SRC_OPDS:0][NUM_REGS_BITS-1:0] reg_ids;
    reg [NUM_SRC_OPDS:0] use_regs;
    reg [NUM_XREGS-1:0] rd_xregs;
    reg [NUM_XREGS-1:0] wr_xregs;
    reg [BYTESEL_BITS-1:0] bytesel;
    reg is_wstall;
    reg illegal;

    // The instruction decoded and its register fields, each with its window
    // applied (g_rwin below). A vx_rwin or vx_rpfx fetched with the
    // instruction after it is applied and that instruction decoded in the same
    // step (fused fetch).
    wire [31:0] instr0 = fetch_if.data.instr;
    wire [31:0] instr;
    // decode takes a window write and the instruction after it together
    wire rwin_fused;
    // decode consumes a window write alone: it never enters the ibuffer
    wire is_rwin;
    // the instruction decoded runs under a vx_rpfx
    wire instr_pfx;
    wire [RV_REGS_BITS-1:0] rd_i, rs1_i, rs2_i, rs3_i;
    // the 8-byte fetch word's upper half, by the PC's word bit
    localparam RWIN_WORD_LSB = 2 - (`VX_CFG_XLEN - PC_BITS);

    wire [6:0] opcode = instr[6:0];
    wire [1:0] funct2 = instr[26:25];
    wire [2:0] funct3 = instr[14:12];
    wire [4:0] funct5 = instr[31:27];
    wire [6:0] funct7 = instr[31:25];
    wire [11:0] u_12  = instr[31:20];

    wire [4:0] rd  = instr[11:7];
    wire [4:0] rs1 = instr[19:15];
    wire [4:0] rs2 = instr[24:20];
    wire [4:0] rs3 = instr[31:27];

    `UNUSED_VAR (funct2)

    if (RWIN_EN) begin : g_rwin
        // The window write comes predecoded with the fetch word (the L0 keeps
        // the bit with the line), so the drop below, which gates the
        // instruction-buffer push, is a short function of early bits. funct7 2
        // (vx_rpfx) has bit 26 set, 1 (vx_rwin) not.
        wire is_rwin0 = fetch_if.data.rwin;
        wire is_pfx0  = is_rwin0 && instr0[26];
        `RUNTIME_ASSERT(~fetch_if.valid || (is_rwin0 == is_rwin_instr(instr0)),
            ("%t: *** %s window-write predecode mismatch, wid=%0d, PC=0x%0h, instr=0x%0h", $time, INSTANCE_ID, fetch_if.data.wid, to_fullPC(fetch_if.data.PC), instr0))
    `ifndef VX_CFG_EXT_C_ENABLE
        if (RWIN_FUSED_FETCH) begin : g_fuse
            wire [31:0] instr2 = fetch_if.data.instr2;
            // The pair fuses unless the window write is the word's upper half or
            // the word after it is another window write. The PC bit, not the
            // data, says whether the second word is there, and fetch takes it
            // from the L0's response tag register, which keeps the drop decision
            // short.
            assign rwin_fused = is_rwin0 && ~fetch_if.data.PC[RWIN_WORD_LSB] && ~fetch_if.data.rwin2;
            `RUNTIME_ASSERT(~fetch_if.valid || (fetch_if.data.rwin2 == is_rwin_instr(instr2)),
                ("%t: *** %s window-write predecode mismatch (upper word), wid=%0d, PC=0x%0h", $time, INSTANCE_ID, fetch_if.data.wid, to_fullPC(fetch_if.data.PC)))
            assign instr = rwin_fused ? instr2 : instr0;
        end else begin : g_alone
            // a 4-byte fetch word (an L1 line under 8 bytes): no second word
            assign rwin_fused = 1'b0;
            assign instr = instr0;
            `UNUSED_VAR (fetch_if.data.instr2)
            `UNUSED_VAR (fetch_if.data.rwin2)
        end
    `else
        assign rwin_fused = 1'b0;
        assign instr = instr0;
    `endif

        // vx_rwin (custom-2, funct7 1) sets the warp's windows for the rd, rs1,
        // rs2 and rs3 fields; vx_rpfx (funct7 2) gives them to the next instruction
        // only. Decode consumes both, so neither reaches the ibuffer.
        // vx_rwin encodes 3 bits per field; a window above the configured
        // registers drops its high bits
        `STATIC_ASSERT (RWIN_BITS <= 3, ("register windows need 64, 128 or 256 registers"))
        localparam RWIN_W = 4 * RWIN_BITS;
        // a fused write yields the instruction after it; an unfused one is dropped
        assign is_rwin = is_rwin0 && ~rwin_fused;
        wire [RWIN_W-1:0] rwin_new = {instr0[12 +: RWIN_BITS], instr0[20 +: RWIN_BITS], instr0[15 +: RWIN_BITS], instr0[7 +: RWIN_BITS]};
        // per warp of the slice, by its slice-local id
        wire [FETCH_WFS_W-1:0] rwin_wid = fetch_if.data.wid[FETCH_WFS_W-1:0];
        reg [PER_FETCH_WARPS-1:0][RWIN_W-1:0] rwin_r;
        // The windows each warp's next instruction takes: a pending vx_rpfx's,
        // else the warp's own. Kept as a register of their own, updated as the
        // window writes decode, so that applying them is one read by the warp id
        // in series with the field decode, not a select between the prefix and
        // the warp's windows after it.
        reg [PER_FETCH_WARPS-1:0][RWIN_W-1:0] cur_r;
        // an unfused prefix waits for its warp's next instruction
        reg [PER_FETCH_WARPS-1:0] pfx_valid_r;
        wire [RWIN_W-1:0] rwin_cur = rwin_fused ? rwin_new : cur_r[rwin_wid];
        // the instruction decoded takes a prefix's windows: its own word's
        // (fused) or a pending one; a window write alone is not decoded
        assign instr_pfx = rwin_fused ? is_pfx0 : (pfx_valid_r[rwin_wid] && ~is_rwin0);
        // A warp's new life (CTA launch, wspawn) starts in window 0. A trap entry
        // saves the warp's windows and runs the handler in window 0; mret restores
        // them. A pending vx_rpfx is dropped at the trap: the trapping instruction
        // consumed it, and its restart PC is the prefix's (instr_pfx). No
        // instruction of the warp is in decode at these events.
        wire [PER_FETCH_WARPS-1:0] rwin_clr  = decode_sched_if.rwin_clr;
        wire [PER_FETCH_WARPS-1:0] rwin_trap = decode_sched_if.rwin_trap;
        wire [PER_FETCH_WARPS-1:0] rwin_mret = decode_sched_if.rwin_mret;
        reg [PER_FETCH_WARPS-1:0][RWIN_W-1:0] rwin_save_r;
        always @(posedge clk) begin
            if (reset) begin
                rwin_r      <= '0;
                cur_r       <= '0;
                rwin_save_r <= '0;
                pfx_valid_r <= '0;
            end else begin
                for (integer w = 0; w < PER_FETCH_WARPS; ++w) begin
                    if (rwin_clr[w] || rwin_trap[w]) begin
                        rwin_r[w]      <= '0;
                        cur_r[w]       <= '0;
                        pfx_valid_r[w] <= 1'b0;
                    end
                    if (rwin_clr[w]) begin
                        rwin_save_r[w] <= '0;
                    end
                    if (rwin_trap[w]) begin
                        rwin_save_r[w] <= rwin_r[w];
                    end
                    if (rwin_mret[w]) begin
                        rwin_r[w] <= rwin_save_r[w];
                        // a pending prefix still applies to the next instruction
                        if (~pfx_valid_r[w] || rwin_clr[w] || rwin_trap[w]) begin
                            cur_r[w] <= rwin_save_r[w];
                        end
                    end
                end
                if (fetch_if.valid && fetch_if.ready) begin
                    if (is_rwin0 && ~is_pfx0) begin
                        rwin_r[rwin_wid] <= rwin_new;
                    end
                    pfx_valid_r[rwin_wid] <= is_pfx0 && ~rwin_fused;
                    // a vx_rwin, or a prefix left for the next instruction, sets
                    // the windows; anything else (a fused prefix included) leaves
                    // the warp's own
                    cur_r[rwin_wid] <= (is_rwin0 && ~(is_pfx0 && rwin_fused)) ? rwin_new : rwin_r[rwin_wid];
                end
            end
        end
        `RUNTIME_ASSERT(~(fetch_if.valid && (rwin_clr[rwin_wid] || rwin_trap[rwin_wid] || rwin_mret[rwin_wid])),
            ("%t: *** %s window event while decoding the warp, wid=%0d", $time, INSTANCE_ID, fetch_if.data.wid))
        // each field's window is applied as the field is extracted, beside the
        // opcode decode; field 0 names x0 only in window 0
        assign rd_i  = {rwin_cur[0 * RWIN_BITS +: RWIN_BITS], rd};
        assign rs1_i = {rwin_cur[1 * RWIN_BITS +: RWIN_BITS], rs1};
        assign rs2_i = {rwin_cur[2 * RWIN_BITS +: RWIN_BITS], rs2};
        assign rs3_i = {rwin_cur[3 * RWIN_BITS +: RWIN_BITS], rs3};
    end else begin : g_no_rwin
        // 32 registers: no windows, and the 4-byte fetch word holds one
        // instruction. vx_rwin and vx_rpfx are custom-2 encodings no arm
        // decodes, so they trap as illegal instructions.
        assign rwin_fused = 1'b0;
        assign is_rwin    = 1'b0;
        assign instr_pfx  = 1'b0;
        assign instr      = instr0;
        assign rd_i       = rd;
        assign rs1_i      = rs1;
        assign rs2_i      = rs2;
        assign rs3_i      = rs3;
        `UNUSED_VAR (fetch_if.data.rwin)
    `ifndef VX_CFG_EXT_C_ENABLE
        `UNUSED_VAR (fetch_if.data.instr2)
        `UNUSED_VAR (fetch_if.data.rwin2)
    `endif
        `UNUSED_VAR (decode_sched_if.rwin_clr)
        `UNUSED_VAR (decode_sched_if.rwin_trap)
        `UNUSED_VAR (decode_sched_if.rwin_mret)
    end

`ifdef VX_CFG_EXT_F_ENABLE
    // FCVT between float formats: rs2[1:0] is the source format, funct2 the destination.
    wire fcvt_fmt_valid = (rs2[4:2] == 3'b000) && (rs2[1:0] != 2'b11) && (funct2 != 2'b11) && (rs2[1:0] != funct2);
`ifdef VX_CFG_FLEN_64
    wire fcvt_has_d = 1'b1;
`else
    wire fcvt_has_d = (rs2[1:0] != INST_FMT_D) && (funct2 != INST_FMT_D);
`endif
`ifdef VX_CFG_EXT_ZFHMIN_ENABLE
    wire fcvt_has_h = 1'b1;
`else
    wire fcvt_has_h = (rs2[1:0] != INST_FMT_H) && (funct2 != INST_FMT_H);
`endif
    wire fcvt_fmt_supported = fcvt_fmt_valid && fcvt_has_d && fcvt_has_h;
    // Arithmetic and integer conversions: funct2 is S, or D with FLEN 64.
    // Zfhmin gives H only loads, stores, moves and float conversions.
`ifdef VX_CFG_FLEN_64
    wire fmt_supported = (funct2 == INST_FMT_S) || (funct2 == INST_FMT_D);
`else
    wire fmt_supported = (funct2 == INST_FMT_S);
`endif
`ifdef VX_CFG_XLEN_64
    wire icvt_int_supported = 1'b1;
`else
    wire icvt_int_supported = ~rs2[1];
`endif
    // FCI 11100: funct3 001 is FCLASS; FMV.X.W (000) and FMV.W.X (11110) do not exist under Zfinx.
    reg fci_legal;
    always @(*) begin
        case (funct5)
            5'b00000, 5'b00001, 5'b00010, 5'b00011,
            5'b00100, 5'b00101, 5'b01011, 5'b10100:
                      fci_legal = fmt_supported;
            5'b01000: fci_legal = fcvt_fmt_supported;
            5'b11000,
            5'b11010: fci_legal = fmt_supported && icvt_int_supported;
            5'b11100: fci_legal = (funct3 == 3'b001) && fmt_supported;
            default:  fci_legal = 1'b0;
        endcase
    end
    wire fp_legal = (opcode == INST_FCI) ? fci_legal : fmt_supported;
`endif
`ifndef VX_CFG_EXT_A_ENABLE
    `UNUSED_VAR (funct5)
`endif

    wire is_itype_sh   = funct3[0] && ~funct3[1];
    wire is_csr_fflags = (u_12 == `VX_CSR_FFLAGS);
    wire is_csr_frm    = (u_12 == `VX_CSR_FRM);
    wire is_csr_fcsr   = (u_12 == `VX_CSR_FCSR);
    // Trap CSRs that a trap or MRET reads or writes when it executes in the
    // ALU, while the CSR unit reads and writes them: XREG_2 orders the two.
    // Every access claims it, a read too, so an older csrw mcause cannot land
    // after a trap's cause (RAW), and an older csrr mcause, waiting behind the
    // SFU's queue, cannot read the cause of a trap that ran ahead of it in the
    // ALU (WAR).
    wire is_csr_trap   = (u_12 == `VX_CSR_MSTATUS) || (u_12 == `VX_CSR_MTVEC) || (u_12 == `VX_CSR_MEPC)
                      || (u_12 == `VX_CSR_MCAUSE);
    // Without C, a jump or taken branch to a target with bit 1 set traps in
    // the ALU, so it is ordered against the trap CSRs like ECALL. The PC is
    // 4-byte aligned then, so a JAL or branch can trap only when its offset
    // has bit 1 set (jal_imm[0], b_imm[0]); a JALR's target is a register.
`ifdef VX_CFG_EXT_C_ENABLE
    localparam BR_MAY_TRAP = 1'b0;
`else
    localparam BR_MAY_TRAP = 1'b1;
`endif
    wire frm_is_dyn    = (funct3 == 3'b111);
    `UNUSED_VAR (frm_is_dyn)

    wire [19:0] ui_imm  = instr[31:12];
`ifdef VX_CFG_XLEN_64
    wire [11:0] i_imm   = is_itype_sh ? {6'b0, instr[25:20]} : u_12;
    wire [11:0] iw_imm  = is_itype_sh ? {7'b0, instr[24:20]} : u_12;
`else
    wire [11:0] i_imm   = is_itype_sh ? {7'b0, instr[24:20]} : u_12;
`endif
    wire [11:0] s_imm   = {funct7, rd};
    wire [11:0] b_imm   = {instr[31], instr[7], instr[30:25], instr[11:8]};
    wire [19:0] jal_imm = {instr[31], instr[19:12], instr[20], instr[30:21]};

    reg [INST_ALU_BITS-1:0] r_type;
    always @(*) begin
        case (funct3)
            3'h0: r_type = (opcode[5] && funct7[5]) ? INST_ALU_SUB : INST_ALU_ADD;
            3'h1: r_type = INST_ALU_SLL;
            3'h2: r_type = INST_ALU_SLT;
            3'h3: r_type = INST_ALU_SLTU;
            3'h4: r_type = INST_ALU_XOR;
            3'h5: r_type = funct7[5] ? INST_ALU_SRA : INST_ALU_SRL;
            3'h6: r_type = INST_ALU_OR;
            3'h7: r_type = INST_ALU_AND;
        endcase
    end

    reg [INST_BR_BITS-1:0] b_type;
    always @(*) begin
        case (funct3)
            3'h0: b_type = INST_BR_BEQ;
            3'h1: b_type = INST_BR_BNE;
            3'h4: b_type = INST_BR_BLT;
            3'h5: b_type = INST_BR_BGE;
            3'h6: b_type = INST_BR_BLTU;
            3'h7: b_type = INST_BR_BGEU;
            default: b_type = 'x;
        endcase
    end

    reg [INST_BR_BITS-1:0] s_type;
    reg s_legal;
    always @(*) begin
        s_legal = 1;
        case (u_12)
            12'h000: s_type = INST_OP_BITS'(INST_BR_ECALL);
            12'h001: s_type = INST_OP_BITS'(INST_BR_EBREAK);
            12'h002: s_type = INST_OP_BITS'(INST_BR_URET);
            12'h102: s_type = INST_OP_BITS'(INST_BR_SRET);
            12'h302: s_type = INST_OP_BITS'(INST_BR_MRET);
            // WFI: no interrupt to wait for, so a jump to the next instruction
            12'h105: s_type = INST_OP_BITS'(INST_BR_JAL);
            default: begin
                s_type  = 'x;
                s_legal = 0;
            end
        endcase
    end

`ifdef VX_CFG_EXT_M_ENABLE
    reg [INST_M_BITS-1:0] m_type;
    always @(*) begin
        case (funct3)
            3'h0: m_type = INST_M_MUL;
            3'h1: m_type = INST_M_MULH;
            3'h2: m_type = INST_M_MULHSU;
            3'h3: m_type = INST_M_MULHU;
            3'h4: m_type = INST_M_DIV;
            3'h5: m_type = INST_M_DIVU;
            3'h6: m_type = INST_M_REM;
            3'h7: m_type = INST_M_REMU;
        endcase
    end
`endif

`ifdef VX_CFG_EXT_A_ENABLE
    // Map RVA funct5 (instr[31:27]) to amo_op_e + amo_unsigned bit.
    // MINU/MAXU collapse into MIN/MAX + amo_unsigned=1.
    // amo_legal clears for a funct5 with no operation (amocas without Zacas
    // included); the width check below adds the funct3 and register rules.
    amo_op_e amo_type;
    reg      amo_unsigned;
    reg      amo_legal;
    always @(*) begin
        amo_unsigned = 1'b0;
        amo_legal    = 1'b1;
        case (funct5)
            5'h00: amo_type = AMO_OP_ADD;
            5'h01: amo_type = AMO_OP_SWAP;
            5'h02: amo_type = AMO_OP_LR;
            5'h03: amo_type = AMO_OP_SC;
            5'h04: amo_type = AMO_OP_XOR;
            5'h08: amo_type = AMO_OP_OR;
            5'h0c: amo_type = AMO_OP_AND;
            5'h10: amo_type = AMO_OP_MIN;
            5'h14: amo_type = AMO_OP_MAX;
            5'h18: begin amo_type = AMO_OP_MIN; amo_unsigned = 1'b1; end
            5'h1c: begin amo_type = AMO_OP_MAX; amo_unsigned = 1'b1; end
        `ifdef VX_CFG_EXT_ZACAS_ENABLE
            5'h05: amo_type = AMO_OP_CAS;
        `endif
            default: begin amo_type = AMO_OP_LR; amo_legal = 1'b0; end
        endcase
    end
    // From funct5, not amo_type: the case's output is too deep for the illegal
    // flag. They differ only where amo_legal already clears.
    wire amo_is_lrsc = (funct5 == 5'h02) || (funct5 == 5'h03);
`ifdef VX_CFG_XLEN_64
    wire amo_width_ok = (funct3 == 3'h2) || (funct3 == 3'h3);
    `UNUSED_VAR (amo_is_lrsc)
`elsif VX_CFG_EXT_AMO64_ENABLE
    // A .D atomic on a 32-bit hart names even-aligned register pairs (the
    // VX_uop_amo expander splits it); LR.D and SC.D have no pair form.
    wire amo_width_ok = (funct3 == 3'h2)
                     || ((funct3 == 3'h3) && ~amo_is_lrsc && ~rd[0] && ~rs2[0]);
`else
    wire amo_width_ok = (funct3 == 3'h2);
    `UNUSED_VAR (amo_is_lrsc)
`endif
    wire amo_ok = amo_legal && amo_width_ok;
`endif

`ifdef VX_CFG_EXT_C_ENABLE
    wire decode_is_rvc = fetch_if.data.is_rvc;
`else
    wire decode_is_rvc = 1'b0;
`endif

    // A 32-bit hart has no 64-bit integer access (ld, lwu, sd). Written as
    // gates of the funct3 bits: compare nodes would sit in series with the
    // opcode decode on the illegal flag's path.
`ifdef VX_CFG_XLEN_32
    // loads lb/lh/lw/lbu/lhu (0, 1, 2, 4, 5); stores sb/sh/sw (0, 1, 2)
    wire ld_ok = ~(funct3[1] && (funct3[0] || funct3[2]));
    wire st_ok = ~(funct3[2] || (funct3[1] && funct3[0]));
`else
    wire ld_ok = 1'b1;
    wire st_ok = 1'b1;
`endif

`ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
    `STATIC_ASSERT (RWIN_EN, ("wide loads and stores name their register groups at x32 up: they need register windows (at least 64 registers)"))
    // A wide access names a register group and a byte offset aligned to its
    // width: .d (funct3 3, 5) two words, .q (funct3 4, 6) four.
    wire wide_ld_ok = ~rd[0]  && ~(| u_12[2:0])  && (funct3[0] || ~(rd[1]  || u_12[3]));
    wire wide_st_ok = ~rs2[0] && ~(| s_imm[2:0]) && (funct3[0] || ~(rs2[1] || s_imm[3]));
`endif

`ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
    `STATIC_ASSERT (RWIN_EN, ("matrix loads and stores build with register windows: they need at least 64 registers"))
`endif

`ifdef VX_CFG_EXT_TFU_ENABLE
    // A TFU instruction: funct7 and funct3 0, rs2 a function up to tanh. Gates
    // of the raw bits, as ld_ok: a compare node would sit in series on the
    // arm's data path.
    `STATIC_ASSERT(INST_TFU_TANH == 3'h6, ("invalid parameter: tfu_ok assumes INST_TFU_TANH=6"))
    wire tfu_ok = ~(| funct7) && ~(| funct3) && ~(| rs2[4:3]) && ~(& rs2[2:0]);
`endif

    // The trap uop's fields. The load, store and AMO arms apply them on their
    // own width check (ld_ok, st_ok, amo_ok), and the custom-opcode arms on an
    // encoding they do not decode: the check then enters the opcode case as
    // arm data and stays off the trap select after the case, which every
    // decoded field goes through.
`define DECODE_TRAP_UOP \
    ex_type = EX_ALU; \
    op_type = INST_OP_BITS'(INST_BR_ILLEGAL); \
    op_args = '0; \
    op_args.br.xtype   = ALU_TYPE_BRANCH; \
    op_args.br.use_PC  = 1; \
    op_args.br.use_imm = 1; \
    op_args.br.imm20   = 20'd2; \
    op_args.br.is_rvc  = decode_is_rvc; \
    use_regs  = '0; \
    rd_xregs  = '0; \
    rd_xregs[XREG_2] = 1'b1; \
    wr_xregs  = '0; \
    bytesel   = BYTESEL_DEFAULT; \
    is_wstall = 1

    fence_op_t fence_op;

    // x0 is the register the windowed field names, so a field of 0 in
    // window 1 is x32: a destination, and a CSRRS/CSRRC source that writes
    wire is_rd_zero = (rd_i == '0);
    // A register group at x0 names x0 for each of its registers, as a register
    // pair at x0 does (the pair atomics): a load into it writes nothing (no
    // write-back, as for any x0 destination) and a store of it reads no
    // register, so every word it writes is zero.
    wire is_rs2_zero = (rs2_i == '0);
    `UNUSED_VAR (is_rs2_zero) // the group stores are optional extensions

    reg csr_write;
    always @(*) begin
        csr_write = 1'b0;
        unique case (funct3)
            3'b001, // CSRRW
            3'b101: // CSRRWI
                csr_write = 1'b1;
            3'b010, // CSRRS
            3'b011: // CSRRC
                csr_write = (rs1_i != '0);
            3'b110, // CSRRSI
            3'b111: // CSRRCI (rs1 is the immediate)
                csr_write = (rs1 != 0);
            default: csr_write = 1'b0;
        endcase
    end

`ifdef VX_CFG_EXT_TCU_ENABLE
`ifdef VX_CFG_TCU_WMMA_ENABLE
    // The MMAs, custom-0 funct7 = {1, sparse, fmt_s}: funct3 0 is vx_wmma,
    // funct3 1 vx_wgmma where it is built. rd, rs1 and rs2 name register
    // groups, each widened by its field's window like any operand, and the
    // uop expander takes the groups' first registers from the macro-op. The
    // checks below are SimX's; an encoding that fails one traps as illegal.
    wire [4:0] tcu_fmt_s  = funct7[4:0];
    wire       tcu_sparse = funct7[5];
    // a group may not hold x0: its field is 0 in window 0
    wire tcu_rd_x0  = (rd_i == '0);
    wire tcu_rs2_x0 = (rs2_i == '0);
    // vx_wmma: the C/D and A groups are 8 registers, B is 4 or 8; C/D and B
    // start at 0 mod 4 and A at 2 mod 4 (so the operands of each uop sit in
    // different banks), and each group stays inside its window.
    localparam TCU_NRB_GROUP = (MTX_NRB == 4) ? 4 : 8;
`ifdef VX_CFG_XLEN_64
    // At XLEN 64 a dense MMA's groups hold two words a register, so they take
    // half the registers: C/D and A are 4, B is 2 or 4.
    wire tcu_pk = ~tcu_sparse;
    wire wmma_regs_ok = ~(| rd[1:0]) && (tcu_pk || ~(& rd[4:2])) && ~tcu_rd_x0
                     && (rs1[1:0] == 2'b10) && (tcu_pk ? ~(& rs1[4:2]) : ~(& rs1[4:3]))
                     && ~(| rs2[1:0]) && (tcu_pk || (TCU_NRB_GROUP == 4) || ~(& rs2[4:2])) && ~tcu_rs2_x0;
    // vx_wgmma: rs1 is 0, rs2 = {0, a_from_smem, cd_nregs, 0} with cd_nregs
    // up to 2, and the C/D group is aligned to its 8, 16 or 32 registers (4,
    // 8 or 16 dense at XLEN 64).
    wire [1:0] wg_rd_al = tcu_pk ? rd[3:2] : rd[4:3];
    wire wgmma_regs_ok = ~(| rs1) && ~rs2[4] && ~rs2[0] && ~(& rs2[2:1])
                      && ~(| rd[1:0]) && ~(~tcu_pk && rd[2])
                      && ~((rs2[2] || rs2[1]) && wg_rd_al[0]) && ~(rs2[2] && wg_rd_al[1])
                      && ~tcu_rd_x0;
`else
    wire wmma_regs_ok = ~(| rd[1:0]) && ~(& rd[4:2]) && ~tcu_rd_x0
                     && (rs1[1:0] == 2'b10) && ~(& rs1[4:3])
                     && ~(| rs2[1:0]) && ((TCU_NRB_GROUP == 4) || ~(& rs2[4:2])) && ~tcu_rs2_x0;
    // vx_wgmma: rs1 is 0, rs2 = {0, a_from_smem, cd_nregs, 0} with cd_nregs
    // up to 2, and the C/D group is aligned to its 8, 16 or 32 registers.
    wire wgmma_regs_ok = ~(| rs1) && ~rs2[4] && ~rs2[0] && ~(& rs2[2:1])
                      && ~(| rd[2:0]) && ~((rs2[2] || rs2[1]) && rd[3]) && ~(rs2[2] && rd[4])
                      && ~tcu_rd_x0;
`endif
`ifdef TCU_WARP_WGMMA_ENABLE
    wire tcu_mma_regs_ok = funct3[0] ? wgmma_regs_ok : wmma_regs_ok;
`else
    wire tcu_mma_regs_ok = ~funct3[0] && wmma_regs_ok;
    `UNUSED_VAR (wgmma_regs_ok)
`endif
    wire tcu_mma_ok = ~(| funct3[2:1])
                   && VX_tcu_pkg::tcu_fmt_defined(tcu_fmt_s)
                   && (`VX_CFG_TCU_SPARSE_ENABLED || ~tcu_sparse)
                   && tcu_mma_regs_ok;
`endif
`endif

`ifdef VX_CFG_TCU_UMMA_ENABLE
    // A TMEM transfer moves registers rd .. rd + n - 1 (the rs2 field is
    // n - 1), which stay inside rd's 32-register window: one that would leave
    // it traps as illegal.
    wire tmem_cross = ({1'b0, rd} + {1'b0, rs2}) >= 6'd32;
`endif

    always @(*) begin

        ex_type   = 'x;
        op_type   = 'x;
        op_args   = 'x;
        reg_ids   = 'x;
        use_regs  = '0;
        rd_xregs  = '0;
        wr_xregs  = '0;
        bytesel   = BYTESEL_DEFAULT;
        is_wstall = 0;
        fence_op  = 'x;
        illegal   = 0;

    `ifdef VX_CFG_EXT_A_ENABLE
        // Default the LSU amo sideband to "not an AMO" so plain
        // loads/stores/fences/packed-loads don't propagate 'x through
        op_args.lsu.amo_valid = 1'b0;
    `endif
    `ifdef VX_CFG_EXT_AMO64_ENABLE
        // the pair-uop marker is set only by the expander
        op_args.lsu.amo_pair = 1'b0;
    `endif
    `ifdef VX_CFG_EXT_OM_ENABLE
        // Same reason: op_args defaults to 'x, and a stale export_mask makes
        // VX_gfx_uops expand an ORDINARY store into an aperture record --
        // rewriting its offset and renaming rs2:=rs3, i.e. corrupting the
        // address of every store in the program.
        op_args.lsu.export_mask = 2'b00;
    `endif

        case (opcode)
            INST_I: begin
                ex_type = EX_ALU;
                op_type = INST_OP_BITS'(r_type);
                op_args.alu.xtype = ALU_TYPE_ARITH;
                op_args.alu.is_w = 0;
                op_args.alu.use_PC = 0;
                op_args.alu.use_imm = 1;
                op_args.alu.imm20 = `SEXT(20, i_imm);
                `USED_IREG (rd);
                `USED_IREG (rs1);
            `ifndef VX_CFG_XLEN_64
                // shamt[5] is reserved on RV32
                illegal = is_itype_sh && instr[25];
            `endif
            end
            INST_R: begin
                ex_type = EX_ALU;
                op_args.alu.is_w = 0;
                op_args.alu.use_PC = 0;
                op_args.alu.use_imm = 0;
                `USED_IREG (rd);
                `USED_IREG (rs1);
                `USED_IREG (rs2);
                case (funct7)
                `ifdef VX_CFG_EXT_M_ENABLE
                    INST_R_F7_MUL: begin
                        // MUL, MULH, MULHSU, MULHU
                        op_type = INST_OP_BITS'(m_type);
                        op_args.alu.xtype = ALU_TYPE_MULDIV;
                    end
                `endif
                `ifdef VX_CFG_EXT_ZICOND_ENABLE
                    INST_R_F7_ZICOND: begin
                        // CZERO-EQZ, CZERO-NEZ
                        op_type = funct3[1] ? INST_OP_BITS'(INST_ALU_CZNE) : INST_OP_BITS'(INST_ALU_CZEQ);
                        op_args.alu.xtype = ALU_TYPE_ARITH;
                    end
                `endif
                    default: begin
                        op_type = INST_OP_BITS'(r_type);
                        op_args.alu.xtype = ALU_TYPE_ARITH;
                    end
                endcase
            end
        `ifdef VX_CFG_XLEN_64
            INST_I_W: begin
                // ADDIW, SLLIW, SRLIW, SRAIW
                ex_type = EX_ALU;
                op_type = INST_OP_BITS'(r_type);
                op_args.alu.xtype = ALU_TYPE_ARITH;
                op_args.alu.is_w = 1;
                op_args.alu.use_PC = 0;
                op_args.alu.use_imm = 1;
                op_args.alu.imm20 = `SEXT(20, iw_imm);
                `USED_IREG (rd);
                `USED_IREG (rs1);
                // shamt[5] is reserved for the word shifts
                illegal = is_itype_sh && instr[25];
            end
            INST_R_W: begin
                ex_type = EX_ALU;
                op_args.alu.is_w = 1;
                op_args.alu.use_PC = 0;
                op_args.alu.use_imm = 0;
                `USED_IREG (rd);
                `USED_IREG (rs1);
                `USED_IREG (rs2);
                case (funct7)
                `ifdef VX_CFG_EXT_M_ENABLE
                    INST_R_F7_MUL: begin
                        // MULW, DIVW, DIVUW, REMW, REMUW
                        op_type = INST_OP_BITS'(m_type);
                        op_args.alu.xtype = ALU_TYPE_MULDIV;
                    end
                `endif
                    default: begin
                        // ADDW, SUBW, SLLW, SRLW, SRAW
                        op_type = INST_OP_BITS'(r_type);
                        op_args.alu.xtype = ALU_TYPE_ARITH;
                    end
                endcase
            end
        `endif
            INST_LUI: begin
                ex_type = EX_ALU;
                op_type = INST_OP_BITS'(INST_ALU_LUI);
                op_args.alu.xtype = ALU_TYPE_ARITH;
                op_args.alu.is_w = 0;
                op_args.alu.use_PC = 0;
                op_args.alu.use_imm = 1;
                op_args.alu.imm20 = ui_imm;
                `USED_IREG (rd);
            end
            INST_AUIPC: begin
                ex_type = EX_ALU;
                op_type = INST_OP_BITS'(INST_ALU_AUIPC);
                op_args.alu.xtype = ALU_TYPE_ARITH;
                op_args.alu.is_w = 0;
                op_args.alu.use_PC = 1;
                op_args.alu.use_imm = 1;
                op_args.alu.imm20 = ui_imm;
                `USED_IREG (rd);
            end
            INST_JAL: begin
                ex_type = EX_ALU;
                op_type = INST_OP_BITS'(INST_BR_JAL);
                op_args.br.xtype  = ALU_TYPE_BRANCH;
                op_args.br.use_PC = 1;
                op_args.br.use_imm= 1;
                op_args.br.imm20  = jal_imm;
                op_args.br.is_rvc = decode_is_rvc;
                is_wstall = 1;
                rd_xregs[XREG_2] = BR_MAY_TRAP && jal_imm[0];
                `USED_IREG (rd);
            end
            INST_JALR: begin
                ex_type = EX_ALU;
                op_type = INST_OP_BITS'(INST_BR_JALR);
                op_args.br.xtype  = ALU_TYPE_BRANCH;
                op_args.br.use_PC = 0;
                op_args.br.use_imm= 1;
                op_args.br.imm20  = `SEXT(20, u_12);
                op_args.br.is_rvc = decode_is_rvc;
                is_wstall = 1;
                rd_xregs[XREG_2] = BR_MAY_TRAP;
                `USED_IREG (rd);
                `USED_IREG (rs1);
            end
            INST_B: begin
                ex_type = EX_ALU;
                op_type = INST_OP_BITS'(b_type);
                illegal = (funct3[2:1] == 2'b01);
                op_args.br.xtype  = ALU_TYPE_BRANCH;
                op_args.br.use_PC = 1;
                op_args.br.use_imm= 1;
                op_args.br.imm20  = `SEXT(20, b_imm);
                op_args.br.is_rvc = decode_is_rvc;
                is_wstall = 1;
                rd_xregs[XREG_2] = BR_MAY_TRAP && b_imm[0];
                `USED_IREG (rs1);
                `USED_IREG (rs2);
            end
            INST_FENCE: begin
                ex_type = EX_LSU;
                op_type = INST_LSU_FENCE;
                op_args.lsu.is_store = 0;
                op_args.lsu.is_float = 0;
                op_args.lsu.pack     = 0;
                op_args.lsu.offset   = 0;
                // A fence whose predecessor and successor sets (pred =
                // instr[27:24], succ = instr[23:20], IORW) hold no memory read
                // or write orders only the IO path. Otherwise a later read must
                // see other harts' data (acquire) when the successor set reads;
                // earlier writes must be visible (release) when the predecessor
                // set writes. A fence with neither releases; one with a device
                // access in its predecessor set, or fence.i, does both.
                fence_op = '0;
                if ((funct3 == 3'b000) && (instr[25:24] == 2'b00) && (instr[21:20] == 2'b00)) begin
                    fence_op.io = 1'b1;
                end else begin
                    fence_op.acq = (funct3 != 3'b000) || (instr[27:26] != 2'b00) || instr[21];
                    fence_op.rel = (funct3 != 3'b000) || (instr[27:26] != 2'b00) || instr[24] || ~instr[21];
                end
                op_args.lsu.amo_op = amo_op_e'(fence_op);
            end
        `ifdef VX_CFG_EXT_A_ENABLE
            INST_AMO: begin
                // RVA: funct3 = 010 (.W) or 011 (.D); we route AMO down
                // the LSU's load path (every AMO returns to rd). The
                // bank does the RMW commit; LSU just packs the AMO
                // sideband on the dcache request.
                ex_type = EX_LSU;
                op_type = INST_OP_BITS'({1'b0, funct3}); // load-style width
                op_args.lsu.is_store = 0;
                op_args.lsu.is_float = 0;
                op_args.lsu.pack     = 0;
                op_args.lsu.offset   = 0;     // AMO has no immediate offset
                op_args.lsu.amo_valid= 1'b1;
                op_args.lsu.amo_op   = amo_type;
                op_args.lsu.amo_unsigned = amo_unsigned;
                op_args.lsu.amo_aq   = instr[26];
                op_args.lsu.amo_rl   = instr[25];
                // The warp fetches on once the atomic's alignment check
                // (VX_uop_amo) resolves through the branch port.
                is_wstall = 1;
                `USED_IREG (rd);
                `USED_IREG (rs1);
                // LR has rs2=x0; the LSU just sees rs2_data=0 as rhs.
                if (amo_type != AMO_OP_LR) begin
                    `USED_IREG (rs2);
                end
            `ifdef VX_CFG_EXT_ZACAS_ENABLE
                // Compare-and-swap reads rd as well as writing it: rd holds
                // the comparand. The third operand slot carries any register
                // the decoder puts in it, so rd goes there directly -- the
                // rs3 wire is the funct5 field for an AMO and is not used.
                if (amo_type == AMO_OP_CAS) begin
                    reg_ids[RV_RS3]  = make_reg_num(REG_TYPE_I, rd_i);
                    use_regs[RV_RS3] = 1'b1;
                end
            `endif
                if (~amo_ok) begin
                    `DECODE_TRAP_UOP;
                end
            end
        `endif
            INST_SYS : begin
                if (funct3[1:0] != 0) begin
                    ex_type = EX_SFU;
                    op_type = INST_OP_BITS'(inst_sfu_csr(funct3));
                    op_args.csr.addr = u_12;
                    op_args.csr.use_imm = funct3[2];
                    op_args.csr.imm5 = rs1;
                    rd_xregs[XREG_0] = is_csr_fcsr || is_csr_fflags;
                    // A frm write waits for the older FP ops, which read frm at
                    // the FPU input, not at issue.
                    rd_xregs[XREG_FFLAGS_ACC] = is_csr_fcsr || is_csr_fflags || (csr_write && is_csr_frm);
                    rd_xregs[XREG_1]    = is_csr_fcsr || is_csr_frm;
                    // A read writes XREG_0 too: a younger FP op, which sets
                    // the flags, waits until the read has been made.
                    wr_xregs[XREG_0] = is_csr_fcsr || is_csr_fflags;
                    wr_xregs[XREG_1]    = csr_write && (is_csr_fcsr || is_csr_frm);
                    rd_xregs[XREG_2] = is_csr_trap;
                    wr_xregs[XREG_2] = is_csr_trap;
                    // CSR addresses 0xC00-0xFFF are read-only
                    illegal = csr_write && (u_12[11:10] == 2'b11);
                    `USED_IREG (rd);
                    `USED_REG (REG_TYPE_I, rs1, ~funct3[2]);
                end else begin
                    ex_type = EX_ALU;
                    op_type = INST_OP_BITS'(s_type);
                    illegal = funct3[2] || ~s_legal;
                    op_args.br.xtype  = ALU_TYPE_BRANCH;
                    op_args.br.use_imm= 1;
                    op_args.br.use_PC = 1;
                    // the ALU scales a branch offset by 2: PC + 4 (WFI falls through)
                    op_args.br.imm20  = 20'd2;
                    op_args.br.is_rvc = decode_is_rvc;
                    is_wstall = 1;
                    rd_xregs[XREG_2] = 1'b1;
                end
            end
            INST_L: begin
                ex_type = EX_LSU;
                op_type = INST_OP_BITS'({1'b0, funct3});
                op_args.lsu.is_store = 0;
                op_args.lsu.is_float = 0;
                op_args.lsu.pack     = 0;
                op_args.lsu.offset   = u_12;
                `USED_IREG (rs1);
                `USED_IREG (rd);
                if (~ld_ok) begin
                    `DECODE_TRAP_UOP;
                end
            end
            INST_S: begin
                ex_type = EX_LSU;
                op_type = INST_OP_BITS'({1'b1, funct3});
                op_args.lsu.is_store = 1;
                op_args.lsu.is_float = 0;
                op_args.lsu.pack    = 0;
                op_args.lsu.offset   = s_imm;
                `USED_IREG (rs1);
                `USED_IREG (rs2);
                if (~st_ok) begin
                    `DECODE_TRAP_UOP;
                end
            end
        `ifdef EXT_LDST_ANY_ENABLE
            INST_EXT4: begin
                case (funct3)
                `ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
                    // vx_ldm/vx_stm: a matrix fragment, expanded into one lw/sw
                    // per register (at XLEN 64 one ld/sd per K-paired packed
                    // register, else one lw/sw per packed word). imm[2:0] is the
                    // fragment shape; a bytesel offset with bit 1 set marks the
                    // access as a fragment and carries its uop count
                    // (mtx_ldm_cnt_sel).
                    3'h0: begin
                        if (mtx_ldm_valid(u_12[2:0])) begin
                            ex_type = EX_LSU;
                            op_type = INST_OP_BITS'(INST_LSU_LW);
                            op_args.lsu.is_store = 0;
                            op_args.lsu.is_float = 1;
                            op_args.lsu.pack     = 2'b11;
                            op_args.lsu.offset   = u_12;
                            bytesel = BYTESEL_BITS'({XLENB_W'(XLENB-1), mtx_ldm_cnt_sel(mtx_ldm_amh(u_12[3:0]), u_12[2:0])});
                            `USED_IREG (rs1);
                            `USED_IREG (rd);
                        end else begin
                            `DECODE_TRAP_UOP;
                        end
                    end
                    3'h2: begin
                        if (mtx_ldm_valid(rd[2:0])) begin
                            ex_type = EX_LSU;
                            op_type = INST_OP_BITS'(INST_LSU_SW);
                            op_args.lsu.is_store = 1;
                            op_args.lsu.is_float = 1;
                            op_args.lsu.pack     = 2'b11;
                            op_args.lsu.offset   = s_imm;
                            bytesel = BYTESEL_BITS'({XLENB_W'(XLENB-1), mtx_ldm_cnt_sel(mtx_ldm_amh(s_imm[3:0]), rd[2:0])});
                            `USED_IREG (rs1);
                            `USED_REG (REG_TYPE_I, rs2, ~is_rs2_zero); // a group at x0 stores zeros
                        end else begin
                            `DECODE_TRAP_UOP;
                        end
                    end
                `endif
                `ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
                    // vx_flw.d/.q: 2 or 4 words into an aligned x-register
                    // group, one LSU instruction. Each of its words is a slot of
                    // XLEN bits, which the LSU serves in phases; the bytesel
                    // group field carries the log2 register count.
                    3'h3, 3'h4: begin
                        ex_type = EX_LSU;
                    `ifdef VX_CFG_XLEN_64
                        op_type = INST_OP_BITS'(INST_LSU_LD);
                    `else
                        op_type = INST_OP_BITS'(INST_LSU_LW);
                    `endif
                        op_args.lsu.is_store = 0;
                        op_args.lsu.is_float = 1;
                        op_args.lsu.pack     = 2'b00;
                        op_args.lsu.offset   = u_12;
                        bytesel = {WB_PHASE_BITS'(0), WB_CNT_BITS'(funct3[2] ? 2 : 1), XLENB_W'(XLENB-1), XLENB_W'(0)};
                        `USED_IREG (rs1);
                        `USED_IREG (rd);
                        if (~wide_ld_ok) begin
                            `DECODE_TRAP_UOP;
                        end
                    end
                    // vx_fsw.d/.q: 2 or 4 words of an aligned x-register group,
                    // expanded into sw uops; the bytesel offset carries the
                    // group size.
                    3'h5, 3'h6: begin
                        ex_type = EX_LSU;
                        op_type = INST_OP_BITS'(INST_LSU_SW);
                        op_args.lsu.is_store = 1;
                        op_args.lsu.is_float = 1;
                        op_args.lsu.pack     = 2'b11;
                        op_args.lsu.offset   = s_imm;
                        bytesel = BYTESEL_BITS'({XLENB_W'(XLENB-1), XLENB_W'(!funct3[0])});
                        `USED_IREG (rs1);
                        `USED_REG (REG_TYPE_I, rs2, ~is_rs2_zero); // a group at x0 stores zeros
                        if (~wide_st_ok) begin
                            `DECODE_TRAP_UOP;
                        end
                    end
                `endif
                    default: begin
                        `DECODE_TRAP_UOP;
                    end
                endcase
            end
        `endif
        `ifdef VX_CFG_EXT_F_ENABLE
            INST_FMADD,  // 7'b1000011
            INST_FMSUB,  // 7'b1000111
            INST_FNMSUB, // 7'b1001011
            INST_FNMADD, // 7'b1001111
            INST_FCI:
            begin
                ex_type = EX_FPU;
                op_args.fpu.frm     = funct3;
                op_args.fpu.dst_fmt = funct2;
                op_args.fpu.src_fmt = funct2;
                op_args.fpu.op_mod  = 1'b0;
                // a reserved encoding traps; the fields below are then unused
                illegal = ~fp_legal;
                if (opcode != INST_FCI) begin
                    op_type = INST_OP_BITS'({2'b00, 1'b1, opcode[3]});
                    op_args.fpu.op_mod = opcode[3] ^ opcode[2]; // MSUB, NMSUB

                    // track FCSR dependencies
                    rd_xregs[XREG_0] = 1'b1;
                    rd_xregs[XREG_1] = frm_is_dyn;
                    wr_xregs[XREG_FFLAGS_ACC] = 1'b1;

                    `USED_IREG (rd);
                    `USED_IREG (rs1);
                    `USED_IREG (rs2);
                    `USED_IREG (rs3);
                end else begin
                    // Most FP operations may set exception flags
                    rd_xregs[XREG_0] = 1'b1;
                    wr_xregs[XREG_FFLAGS_ACC] = 1'b1;
                    case (funct5)
                        5'b00000, // FADD
                        5'b00001, // FSUB
                        5'b00010: // FMUL
                        begin
                            op_type = INST_OP_BITS'({2'b00, 1'b0, funct5[1]});
                            op_args.fpu.op_mod = funct5[0]; // SUB
                            rd_xregs[XREG_1] = frm_is_dyn;
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                            `USED_IREG (rs2);
                        end
                        5'b00100: begin
                            // NCP: FSGNJ=0, FSGNJN=1, FSGNJX=2
                            op_type = INST_OP_BITS'(INST_FPU_MISC);
                            op_args.fpu.frm = INST_FRM_BITS'(funct3[1:0]);
                            rd_xregs[XREG_0] = 1'b0;
                            wr_xregs[XREG_FFLAGS_ACC] = 1'b0;
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                            `USED_IREG (rs2);
                        end
                        5'b00101: begin
                            // NCP: FMIN=6, FMAX=7
                            op_type = INST_OP_BITS'(INST_FPU_MISC);
                            op_args.fpu.frm = INST_FRM_BITS'(funct3[0] ? 7 : 6);
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                            `USED_IREG (rs2);
                        end
                        5'b01000: begin
                            // FCVT between float formats
                            op_type = INST_OP_BITS'(INST_FPU_F2F);
                            op_args.fpu.src_fmt = rs2[1:0];
                            rd_xregs[XREG_1] = frm_is_dyn;
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                        end
                        5'b00011: begin
                            // FDIV
                            op_type = INST_OP_BITS'(INST_FPU_DIV);
                            rd_xregs[XREG_1] = frm_is_dyn;
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                            `USED_IREG (rs2);
                        end
                        5'b01011: begin
                            // FSQRT
                            op_type = INST_OP_BITS'(INST_FPU_SQRT);
                            rd_xregs[XREG_1] = frm_is_dyn;
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                        end
                        5'b10100: begin
                            // FCMP
                            op_type = INST_OP_BITS'(INST_FPU_CMP);
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                            `USED_IREG (rs2);
                        end
                        5'b11000: begin
                            // FCVT.W.X, FCVT.WU.X
                            op_type = (rs2[0]) ? INST_OP_BITS'(INST_FPU_F2U) : INST_OP_BITS'(INST_FPU_F2I);
                            op_args.fpu.dst_fmt = rs2[1] ? INST_FMT_L : INST_FMT_W;
                            rd_xregs[XREG_1] = frm_is_dyn;
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                        end
                        5'b11010: begin
                            // FCVT.X.W, FCVT.X.WU
                            op_type = (rs2[0]) ? INST_OP_BITS'(INST_FPU_U2F) : INST_OP_BITS'(INST_FPU_I2F);
                            op_args.fpu.src_fmt = rs2[1] ? INST_FMT_L : INST_FMT_W;
                            rd_xregs[XREG_1] = frm_is_dyn;
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                        end
                        5'b11100: begin
                            // NCP: FCLASS=3
                            op_type = INST_OP_BITS'(INST_FPU_MISC);
                            op_args.fpu.frm = INST_FRM_BITS'(3);
                            rd_xregs[XREG_0] = 1'b0;
                            wr_xregs[XREG_FFLAGS_ACC] = 1'b0;
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                        end
                        default:;
                    endcase
                end
            end
        `endif
            INST_EXT1: begin
                case (funct7)
                    7'h00: begin
                        ex_type = EX_SFU;
                        is_wstall = 1;
                        case (funct3)
                            3'h0: begin // TMC
                                op_type = INST_OP_BITS'(INST_SFU_TMC);
                                `USED_IREG (rs1);
                            end
                            3'h1: begin // WSPAWN
                                op_type = INST_OP_BITS'(INST_SFU_WSPAWN);
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                                is_wstall = 1; // should wait for current warp's states to be copied to other warps
                            end
                            3'h2: begin // SPLIT
                                op_type = INST_OP_BITS'(INST_SFU_SPLIT);
                                op_args.wctl.is_cond_neg = rs2[0];
                                `USED_IREG (rs1);
                                `USED_IREG (rd);
                            end
                            3'h3: begin // JOIN
                                op_type = INST_OP_BITS'(INST_SFU_JOIN);
                                // an 'x here cancels algebraically in 2-state but
                                // poisons the warp mask in 4-state simulators
                                op_args.wctl.is_cond_neg = 1'b0;
                                `USED_IREG (rs1);
                            end
                            3'h4: begin // BAR
                                op_type = INST_OP_BITS'(INST_SFU_BAR);
                                op_args.wctl.is_sync_bar = 1;
                                op_args.wctl.is_bar_arrive = 0;
                            `ifdef VX_CFG_TCU_WGMMA_ENABLE
                                op_args.wctl.no_drain = 0;
                            `endif
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                            end
                            3'h5: begin // PRED
                                op_type = INST_OP_BITS'(INST_SFU_PRED);
                                op_args.wctl.is_cond_neg = rd[0];
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                            end
                            3'h6: begin // Asynchronous arrive/wait barrier
                                op_type = INST_OP_BITS'(INST_SFU_BAR);
                                op_args.wctl.is_sync_bar = 0;
                                op_args.wctl.is_bar_arrive = ~is_rd_zero;
                            `ifdef VX_CFG_TCU_WGMMA_ENABLE
                                op_args.wctl.no_drain = 0;
                            `endif
                                `USED_IREG (rd);
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                            end
                            3'h7: begin // WSYNC
                                op_type = INST_OP_BITS'(INST_SFU_WSYNC);
                            end
                        endcase
                    end
                    7'h01: begin // VOTE, SHFL
                        ex_type = EX_ALU;
                        op_args.alu.xtype = ALU_TYPE_OTHER;
                        op_args.alu.is_w = 0;
                        `USED_IREG (rd);
                        `USED_IREG (rs1);
                        if (funct3[2]) begin
                            `USED_IREG (rs2);
                        end
                        op_type = INST_OP_BITS'(funct3);
                    end
                `ifdef VX_CFG_EXT_TCU_ENABLE
                `ifdef VX_CFG_TCU_WMMA_ENABLE
                    7'h02: begin
                        ex_type = EX_TCU;
                    `ifdef TCU_META_ENABLE
                        if (funct3 == 3'h2) begin
                            // TCU_LD — warp-level metadata load.
                            // rs1: I-reg holding the base address (warp-broadcast).
                            // rs2[4:0]: fmt_s (format), encoded via the rs2
                            //          instruction field (immediate-style; no
                            //          actual register read).
                            // rd[4]: metadata namespace (0=sparse, 1=MX).
                            // rd[3:0]: namespace-local slot selector.
                            op_type = INST_OP_BITS'(INST_TCU_LD);
                            op_args.tcu.cd_nregs    = '0;
                            op_args.tcu.a_from_smem = 1'b0;
                            op_args.tcu.fmt_s       = rs2[4:0];
                            op_args.tcu.fmt_d       = rd[4:0]; // meta slot selector
                            op_args.tcu.step_m      = '0;
                            op_args.tcu.step_n      = '0;
                            op_args.tcu.step_k      = '0;
                            op_args.tcu.is_first_uop = 1'b0;
                            op_args.tcu.is_last_uop  = 1'b0;
                            // scoreboard bits for metadata: XREG_0 = SP, XREG_1 = MX
                            wr_xregs[rd[4] ? XREG_1 : XREG_0] = 1'b1;
                            // No GPR writeback (wb stays default 0).
                            `USED_IREG (rs1);
                        end else
                    `endif
                    `ifdef TCU_WARP_WGMMA_ENABLE
                        // WG_COMMIT and WG_WAIT have no rd operand: their rd
                        // field is 0 in the encoding, whatever the rd window
                        if ((funct3 == 3'h3) && (rd == 0)) begin
                            // WG_COMMIT: rs1 = barrier, rs2 = {phase, participants}.
                            // It takes a result slot like an MMA, so it carries
                            // a format pair the datapath accepts.
                            op_type = INST_OP_BITS'(INST_TCU_WG_COMMIT);
                            op_args.tcu = '0;
                            op_args.tcu.fmt_s = 5'(VX_tcu_pkg::TCU_FP16_ID);
                            op_args.tcu.fmt_d = 5'(VX_tcu_pkg::TCU_FP32_ID);
                            reg_ids[RV_RD] = '0;
                            `USED_IREG (rs1);
                            `USED_IREG (rs2);
                        end else if ((funct3 == 3'h4) && (rd == 0)) begin
                            // WG_WAIT: a barrier wait without the drain
                            ex_type = EX_SFU;
                            op_type = INST_OP_BITS'(INST_SFU_BAR);
                            op_args.wctl.is_sync_bar = 0;
                            op_args.wctl.is_bar_arrive = 0;
                            op_args.wctl.no_drain = 1;
                            is_wstall = 1;
                            `USED_IREG (rs1);
                            `USED_IREG (rs2);
                        end else
                    `endif
                        begin
                            // funct3 0 and 1, the fixed-register MMAs, are
                            // illegal: the MMAs name their registers (funct7
                            // 64..127), so a binary built for fragments at
                            // fixed registers traps instead of computing on
                            // other registers.
                            `DECODE_TRAP_UOP;
                        end
                    end
                `endif
                `endif
                `ifdef VX_CFG_TCU_UMMA_ENABLE
                    7'h05: begin // TMEM transfers and tensor jobs
                        ex_type = EX_TCU;
                        op_args.tcu = '0;
                        case (funct3)
                            3'h0, 3'h4: begin // TMEM_LD fd, (rs1), n: rs2 field = n-1
                                op_type = INST_OP_BITS'(INST_TCU_TMEM_LD);
                                op_args.tcu.fmt_s       = rs2;
                                op_args.tcu.a_from_smem = funct3[2];
                                `USED_IREG (rd);
                                `USED_IREG (rs1);
                                if (tmem_cross) begin
                                    `DECODE_TRAP_UOP;
                                end
                            end
                            3'h1, 3'h5: begin // TMEM_ST fs, (rs1), n: rd field = first source
                                op_type = INST_OP_BITS'(INST_TCU_TMEM_ST);
                                op_args.tcu.fmt_s       = rs2;
                                op_args.tcu.a_from_smem = funct3[2];
                                `USED_IREG (rs1);
                                reg_ids[RV_RS2]  = make_reg_num(REG_TYPE_I, rd_i);
                                use_regs[RV_RS2] = ~is_rd_zero; // a group at x0 stores zeros
                                if (tmem_cross) begin
                                    `DECODE_TRAP_UOP;
                                end
                            end
                            3'h6: begin // TMEM_ALLOC rd, rs1: rs1 columns
                                op_type = INST_OP_BITS'(INST_TCU_TMEM_ALLOC);
                                `USED_IREG (rd);
                                `USED_IREG (rs1);
                            end
                            3'h7: begin // TMEM_DEALLOC rs1, rs2: rs2 columns from column rs1
                                op_type = INST_OP_BITS'(INST_TCU_TMEM_DEALLOC);
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                            end
                            default: begin
                                `DECODE_TRAP_UOP;
                            end
                        endcase
                    end
                    7'h06: begin // tcgen05-style async tensor ops
                        ex_type = EX_TCU;
                        op_args.tcu = '0;
                        case (funct3)
                            3'h1: begin // TC_COMMIT rs1, rs2: barrier id, arrival count
                                op_type = INST_OP_BITS'(INST_TCU_TC_COMMIT);
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                            end
                            3'h2: begin // TC_CP rs1, rs2: {columns, taddr}, source
                                op_type = INST_OP_BITS'(INST_TCU_TC_CP);
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                            end
                            3'h4: begin // TC_MMA rs1, rs2, rs3 (rd field): instruction descriptor, A, B
                                op_type = INST_OP_BITS'(INST_TCU_TC_MMA);
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                                reg_ids[RV_RS3]  = make_reg_num(REG_TYPE_I, rd_i);
                                use_regs[RV_RS3] = 1'b1;
                            end
                            default: begin
                                `DECODE_TRAP_UOP;
                            end
                        endcase
                    end
                `endif
                `ifdef VX_CFG_EXT_DXA_ENABLE
                    7'h03: begin // DXA issue
                        // Multicast is determined by cta_mask (>1 bit set).
                        // Expanded into micro-ops by VX_dxa_uops.
                        ex_type = EX_SFU;
                        op_type = INST_OP_BITS'(INST_SFU_DXA);
                        `USED_IREG (rs1);
                        `USED_IREG (rs2);
                    end
                `endif
                    7'h04: begin // Load packing: vx_packlb_f / vx_packlh_f
                        case (funct3)
                            3'h1: begin // vx_packlb_f — pack 4 strided bytes into float
                                ex_type              = EX_LSU;
                                op_type              = INST_OP_BITS'(INST_LSU_LBU);
                                op_args.lsu.is_store = 0;
                                op_args.lsu.is_float = 1;
                                op_args.lsu.pack     = 2'b01;
                                op_args.lsu.offset   = '0;
                                // the bytesel offset of a pack/wide/fragment access
                                // carries its uop count: 0 → 2, 1 or 2 → 4, 3 → 8
                                bytesel = BYTESEL_BITS'({XLENB_W'(XLENB-1), XLENB_W'(1)});
                                `USED_IREG (rd);
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                            end
                            3'h2: begin // vx_packlh_f — pack 2 strided halfwords into float
                                ex_type              = EX_LSU;
                                op_type              = INST_OP_BITS'(INST_LSU_LHU);
                                op_args.lsu.is_store = 0;
                                op_args.lsu.is_float = 1;
                                op_args.lsu.pack     = 2'b10;
                                op_args.lsu.offset   = '0;
                                `USED_IREG (rd);
                                `USED_IREG (rs1);
                                `USED_IREG (rs2);
                            end
                            default: begin
                                `DECODE_TRAP_UOP;
                            end
                        endcase
                    end
                    default: begin
                    `ifdef VX_CFG_EXT_TCU_ENABLE
                    `ifdef VX_CFG_TCU_WMMA_ENABLE
                        // funct7 64..127: vx_wmma / vx_wgmma, dense or sparse
                        if (funct7[6] && tcu_mma_ok) begin
                            ex_type = EX_TCU;
                    `ifdef VX_CFG_TCU_SPARSE_ENABLE
                            // Sparse variants live in a separate op_type so
                            // tcu_args_t doesn't carry a per-uop is_sparse bit.
                            if (tcu_sparse) begin
                        `ifdef TCU_WARP_WGMMA_ENABLE
                                op_type = funct3[0] ? INST_OP_BITS'(INST_TCU_WGMMA_SP)
                                                    : INST_OP_BITS'(INST_TCU_WMMA_SP);
                        `else
                                op_type = INST_OP_BITS'(INST_TCU_WMMA_SP);
                        `endif
                                // Sparse MMA consumes metadata loaded by a preceding
                                // TCU_LD; stall until that writeback releases the slot.
                                rd_xregs[XREG_0] = 1'b1;
                            end else
                    `endif
                            begin
                        `ifdef TCU_WARP_WGMMA_ENABLE
                                op_type = funct3[0] ? INST_OP_BITS'(INST_TCU_WGMMA)
                                                    : INST_OP_BITS'(INST_TCU_WMMA);
                        `else
                                op_type = INST_OP_BITS'(INST_TCU_WMMA);
                        `endif
                            end
                            // a vx_wgmma's rs2 field holds its flags; a vx_wmma has none
                            op_args.tcu.cd_nregs    = rs2[2:1] & {2{funct3[0]}};
                            op_args.tcu.a_from_smem = rs2[3] && funct3[0];
                            op_args.tcu.fmt_s  = tcu_fmt_s;
                            op_args.tcu.fmt_d  = VX_tcu_pkg::tcu_fmt_output(tcu_fmt_s);
                            op_args.tcu.step_m = '0;
                            op_args.tcu.step_n = '0;
                            op_args.tcu.step_k = '0;
                            op_args.tcu.is_first_uop = 1'b0;
                            op_args.tcu.is_last_uop  = 1'b0;
                        `ifdef VX_CFG_TCU_MX_ENABLE
                            // MX formats are encoded with 2nd MSB of fmt_s set
                            if (tcu_fmt_s[3]) begin
                                rd_xregs[XREG_1] = 1'b1;
                            end
                        `endif
                            // the groups' first registers, windowed: C/D, and
                            // a vx_wmma's A and B (the uops override the rest)
                            `USED_IREG (rd);
                            `USED_IREG (rs1);
                            `USED_IREG (rs2);
                            `USED_IREG (rs3);
                        end else
                    `endif
                    `endif
                        begin
                            `DECODE_TRAP_UOP;
                        end
                    end
                endcase
            end
            INST_EXT2: begin
                case (funct3)
                3'h0: begin // WGATHER: R4-type, funct2=src_lane
                    ex_type = EX_ALU;
                    op_args.alu.xtype = ALU_TYPE_OTHER;
                    op_args.alu.imm20 = {{18{1'b0}}, funct2}; // src_lane in imm20[1:0]
                    op_args.alu.is_w  = 0;
                    `USED_IREG (rd);
                    `USED_IREG (rs1);
                    `USED_IREG (rs2);
                    `USED_IREG (rs3);
                    op_type = INST_OP_BITS'(INST_WGATHER);
                end
            `ifdef VX_CFG_EXT_TEX_ENABLE
                3'h1,       // vx_tex_cmp: rs1=u, rs2=v (fields above the coordinates),
                            // rs3=f32 depth reference, rd=f32 compare result.
                3'h5: begin // vx_tex: R4-type. rs1=u, rs2=v, rs3=lod, rd=texel, funct2=stage.
                            // TEX takes its operands in registers.
                    ex_type = EX_SFU;
                    op_type = INST_OP_BITS'(INST_SFU_TEX);
                    op_args.tex.stage = funct2[0 +: TEX_STAGE_BITS];
                    op_args.tex.cmp = (funct3 == 3'h1);
                `ifdef VX_CFG_TEX_DESC_CMP_ENABLE
                    // descriptor mode: vx_tex and vx_tex_cmp (a vx_tex_cmp's
                    // compare function then comes from the descriptor, VX_tex_desc)
                    op_args.tex.desc = funct2[1];
                `else
                    // descriptor mode: vx_tex only (vx_tex_cmp ignores funct2[1])
                    op_args.tex.desc = (funct3 == 3'h5) && funct2[1];
                `endif
                    `USED_IREG (rd);    // texel
                    `USED_IREG (rs1);   // u
                    `USED_IREG (rs2);   // v
                    `USED_IREG (rs3);   // explicit LOD
                end
            `endif
            `ifdef VX_CFG_EXT_RASTER_ENABLE
                3'h4: begin // vx_frag_order_{wait,release}: R4-type, no operands.
                            // funct2 0 = wait, 1 = release. Warp control: the warp
                            // stalls until the scheduler admits it to the merge, or
                            // until its release has drained the merge before it.
                    if (funct2[1] == 1'b0) begin
                        ex_type = EX_SFU;
                        op_type = INST_OP_BITS'(INST_SFU_RASTER);
                        op_args.wctl.is_cond_neg   = funct2[0];
                        op_args.wctl.is_sync_bar   = 1'b0;
                        op_args.wctl.is_bar_arrive = 1'b0;
                        is_wstall = 1;
                    end else begin
                        `DECODE_TRAP_UOP;
                    end
                end
            `endif
            `ifdef VX_CFG_EXT_OM_ENABLE
                3'h3: begin // vx_om_export: R4-type, rd=x0 (posted). The fragment export.
                    // funct7[1:0] = {has_depth, has_colour}: a shader may emit colour
                    // only (early-Z owns depth), depth only (z-prepass), or both
                    // (gl_FragDepth). VX_gfx_uops expands this into one store uop per
                    // set bit, locking the issue stage across the pair so no warp can
                    // split it -- which is what bounds the OM ingress to one hold
                    // register per source port.
                    ex_type = EX_LSU;
                    op_type = INST_OP_BITS'(INST_LSU_SW);   // word beats, full byteen
                    // op_args is a union defaulting to 'x, so set EVERY field of the
                    // variant: a field left stray resolves per-instance under
                    // --x-assign unique, so the bug only shows up at cores > 1.
                    op_args.lsu.is_store = 1'b1;
                    op_args.lsu.is_float = 1'b0;            // integer colour/depth words
                    op_args.lsu.export_mask = funct7[1:0];
                    op_args.lsu.pack = 2'b00;               // plain addressing: the AGU
                                                            // must add the depth uop's
                                                            // offset, not a pack stride
                    op_args.lsu.offset = '0;                // address is rs1, verbatim
                    `USED_IREG (rs1);   // aperture record address
                    `USED_IREG (rs2);   // colour  -> record + 0
                    `USED_IREG (rs3);   // depth   -> record + 4
                end
            `endif
            `ifdef VX_CFG_EXT_RTU_ENABLE
                3'h6: begin // hit-window reads / callback return. funct2: 0=CB_RET, 2=GETWF, 3=GETW.
                    ex_type = EX_SFU;
                    op_type = INST_OP_BITS'(INST_SFU_RTUW);
                    op_args.rtuw.slot      = funct7[6:2];
                    op_args.rtuw.count     = rs2[3:0];
                    op_args.rtuw.uop       = '0;
                    op_args.rtuw.pl        = 1'b0;
                    if (funct2[1]) begin
                        // GETWF/GETW windowed read: start slot rides funct7[6:2],
                        // count rides the rs2 instruction field (e.g. x3 -> 3).
                        if (~funct2[0]) begin
                            op_args.rtuw.op = RTUW_OP_BITS'(RTUW_OP_GETWF);
                            `USED_IREG (rd);   // FP window base register
                        end else begin
                            op_args.rtuw.op = RTUW_OP_BITS'(RTUW_OP_GETW);
                            `USED_IREG (rd);   // GP window base register
                        end
                        `USED_IREG (rs1);      // status word (scoreboard chain)
                    end else if (~funct2[0]) begin
                        // CB_RET / CONTINUE: the lane's action (rs1) with the hit
                        // distance (rs2) and attribute (rs3) it decided. No writeback.
                        op_args.rtuw.op = RTUW_OP_BITS'(RTUW_OP_CB_RET);
                        // The shared decode above latches count from rs2, which for
                        // a verdict is a real register, not x0. op_args is a
                        // union: leave no field of a variant holding a stray value.
                        op_args.rtuw.count = '0;
                        `USED_IREG (rs1);  // action (ACCEPT/IGNORE/TERMINATE)
                        `USED_IREG (rs2);  // hit distance t
                        `USED_IREG (rs3);  // hit attribute
                    end else begin
                        `DECODE_TRAP_UOP;
                    end
                end
            `endif
            `ifdef VX_CFG_EXT_RTU_ENABLE
                3'h7: begin // vx_rt_* trace/wait. funct2: 0=TRACE, 1=WAIT, 2=TRACE.PL.
                    ex_type = EX_SFU;
                    op_type = INST_OP_BITS'(INST_SFU_RTUW);
                    // Both suspend the warp, and the RTU releases each through
                    // sched_unlock_if:
                    //   TRACE — a locked 4-uop burst; released once the last uop
                    //           has handed the RTU its ray.
                    //   WAIT  — the block itself; released when a record lands and
                    //           the WAIT retires with its status. A returned
                    //           candidate is serviced inline by the warp's CONTINUE
                    //           loop (no trap), which re-enters WAIT and re-stalls.
                    // WAIT owning its own stall is what keeps it from fetching ahead
                    // of a response, so TRACE does not have to hold the warp until
                    // the traversal answers.
                    is_wstall = 1;
                    op_args.rtuw.slot      = '0;
                    op_args.rtuw.count     = '0;
                    op_args.rtuw.uop       = '0;
                    op_args.rtuw.pl        = 1'b0;
                    case (funct2)
                        2'd1: begin // WAIT — single-op terminal block
                            op_args.rtuw.op = RTUW_OP_BITS'(RTUW_OP_WAIT);
                            `USED_IREG (rd);   // status
                            `USED_IREG (rs1);  // handle
                        end
                        2'd2: begin // TRACE.PL — per-lane scene/flags/cull (R4-type)
                            op_args.rtuw.op = RTUW_OP_BITS'(RTUW_OP_TRACE);
                            op_args.rtuw.pl = 1'b1;
                            `USED_IREG (rd);   // handle
                            `USED_IREG (rs1);  // lane-packed config (payload)
                            `USED_IREG (rs2);  // per-lane flags|cull
                            `USED_IREG (rs3);  // per-lane scene
                        end
                        2'd0: begin // TRACE — warp-uniform
                            op_args.rtuw.op = RTUW_OP_BITS'(RTUW_OP_TRACE);
                            `USED_IREG (rd);   // handle
                            `USED_IREG (rs1);  // lane-packed config
                        end
                        default: begin
                            `DECODE_TRAP_UOP;
                        end
                    endcase
                    // The f0..f7 ray window is read by HW convention (the
                    // VX_gfx_uops expander names f0..f7 per uop); it is not in
                    // the architectural encoding, so it is not marked here.
                end
            `endif
                default: begin
                    `DECODE_TRAP_UOP;
                end
                endcase
            end
        `ifdef VX_CFG_EXT_TFU_ENABLE
            INST_EXT3: begin
                if (tfu_ok) begin
                    ex_type = EX_SFU;
                    op_type = INST_OP_BITS'(INST_SFU_TFU);
                    op_args.tfu.__padding = '0;
                    op_args.tfu.fn = INST_TFU_BITS'(rs2);
                    `USED_IREG (rd);
                    `USED_IREG (rs1);
                end else begin
                    `DECODE_TRAP_UOP;
                end
            end
        `endif
            default: illegal = 1;
        endcase

        // An illegal instruction becomes a trap uop: no operands, no
        // writeback. A load, store or AMO the decoder refuses, and a
        // custom-opcode encoding its arm does not decode, already is one (its
        // arm).
        if (illegal) begin
            `DECODE_TRAP_UOP;
        end

        // Decoded here so that the ALU's adder operand (rs2 or the immediate,
        // inverted to subtract) is one LUT ahead of its carry chain.
        if (ex_type == EX_ALU) begin
            op_args.alu.is_sub = (op_args.alu.xtype == ALU_TYPE_BRANCH) ? ~op_type[3]
                               : ((op_args.alu.xtype == ALU_TYPE_ARITH) && (op_type[3:2] == 2'b01));
        end
    end
`undef DECODE_TRAP_UOP

    // Without its extension a TCU, DXA, wide or matrix load/store instruction
    // traps as illegal; in simulation these assertions stop the run at it
    // instead, naming the extension the build left out.
`ifdef VX_CFG_EXT_TCU_ENABLE
`ifndef VX_CFG_TCU_WMMA_ENABLE
    `RUNTIME_ASSERT(~(fetch_if.valid && (opcode == INST_EXT1) && (funct7 == 7'h02)),
        ("%t: %s per-warp MMA or TCU_LD on a core built without VX_CFG_TCU_WMMA_ENABLE, wid=%0d, PC=0x%0h (#%0d)",
            $time, INSTANCE_ID, fetch_if.data.wid, to_fullPC(fetch_if.data.PC), fetch_if.data.uuid))
`endif
`endif
`ifndef VX_CFG_EXT_TCU_ENABLE
    `RUNTIME_ASSERT(~(fetch_if.valid && (opcode == INST_EXT1) && (funct7 == 7'h02)),
        ("%t: %s TCU instruction on a core built without VX_CFG_EXT_TCU_ENABLE, wid=%0d, PC=0x%0h (#%0d)",
            $time, INSTANCE_ID, fetch_if.data.wid, to_fullPC(fetch_if.data.PC), fetch_if.data.uuid))
`endif
`ifndef VX_CFG_EXT_DXA_ENABLE
    `RUNTIME_ASSERT(~(fetch_if.valid && (opcode == INST_EXT1) && (funct7 == 7'h03)),
        ("%t: %s DXA instruction on a core built without VX_CFG_EXT_DXA_ENABLE, wid=%0d, PC=0x%0h (#%0d)",
            $time, INSTANCE_ID, fetch_if.data.wid, to_fullPC(fetch_if.data.PC), fetch_if.data.uuid))
`endif
    // Without either load/store extension the opcode is illegal and traps.
`ifdef EXT_LDST_ANY_ENABLE
`ifndef VX_CFG_EXT_LDST_WIDE_ENABLE
    `RUNTIME_ASSERT(~(fetch_if.valid && (opcode == INST_EXT4) && (funct3 >= 3'h3) && (funct3 <= 3'h6)),
        ("%t: %s wide load/store on a core built without VX_CFG_EXT_LDST_WIDE_ENABLE, wid=%0d, PC=0x%0h (#%0d)",
            $time, INSTANCE_ID, fetch_if.data.wid, to_fullPC(fetch_if.data.PC), fetch_if.data.uuid))
`endif
`ifndef VX_CFG_EXT_LDST_MATRIX_ENABLE
    `RUNTIME_ASSERT(~(fetch_if.valid && (opcode == INST_EXT4) && ((funct3 == 3'h0) || (funct3 == 3'h2))),
        ("%t: %s matrix load/store on a core built without VX_CFG_EXT_LDST_MATRIX_ENABLE, wid=%0d, PC=0x%0h (#%0d)",
            $time, INSTANCE_ID, fetch_if.data.wid, to_fullPC(fetch_if.data.PC), fetch_if.data.uuid))
`endif
`endif

    // disable writes to x0
    wire wb = use_regs[RV_RD] && (reg_ids[RV_RD] != 0);

    wire req_ready;
    assign fetch_if.ready = req_ready || is_rwin;

    // A fused pair starts its 8-byte fetch word: the instruction after the
    // window write is at PC + 4, the word's upper half.
    logic [PC_BITS-1:0] dec_PC;
    always @(*) begin
        dec_PC = fetch_if.data.PC;
        dec_PC[RWIN_WORD_LSB] = fetch_if.data.PC[RWIN_WORD_LSB] | rwin_fused;
    end

    VX_elastic_buffer #(
        .DATAW (OUT_DATAW),
        .SIZE  (0)
    ) req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (fetch_if.valid && ~is_rwin),
        .ready_in  (req_ready),
        .data_in   ({fetch_if.data.uuid,  fetch_if.data.wid,  fetch_if.data.cta_id,  fetch_if.data.tmask,  dec_PC,  ex_type,                op_type,                op_args,                wb,                rd_xregs,                wr_xregs,                use_regs[3:1],          reg_ids[RV_RD],    bytesel,                  reg_ids[RV_RS1],    reg_ids[RV_RS2],    reg_ids[RV_RS3]}),
        .data_out  ({decode_if.data.uuid, decode_if.data.wid, decode_if.data.cta_id, decode_if.data.tmask, decode_if.data.PC, decode_if.data.ex_type, decode_if.data.op_type, decode_if.data.op_args, decode_if.data.wb, decode_if.data.rd_xregs, decode_if.data.wr_xregs, decode_if.data.used_rs, decode_if.data.rd, decode_if.data.bytesel,   decode_if.data.rs1, decode_if.data.rs2, decode_if.data.rs3}),
        .valid_out (decode_if.valid),
        .ready_out (decode_if.ready)
    );

    ///////////////////////////////////////////////////////////////////////////

    wire fetch_fire = fetch_if.valid && fetch_if.ready;

    // Register decode_sched_if to break the long combinational path.
    reg                  decode_sched_valid_r;
    reg                  decode_sched_unlock_r;
    reg [NW_WIDTH-1:0]   decode_sched_wid_r;
`ifdef VX_CFG_EXT_C_ENABLE
    reg                  decode_sched_is_rvc_r;
`endif

    always @(posedge clk) begin
        if (reset) begin
            decode_sched_valid_r <= 1'b0;
        end else begin
            decode_sched_valid_r  <= fetch_fire;
            decode_sched_unlock_r <= ~is_wstall || is_rwin;
            decode_sched_wid_r    <= fetch_if.data.wid;
        `ifdef VX_CFG_EXT_C_ENABLE
            decode_sched_is_rvc_r <= fetch_if.data.is_rvc;
        `endif
        end
    end

    assign decode_sched_if.valid  = decode_sched_valid_r;
    assign decode_sched_if.wid    = decode_sched_wid_r;
    assign decode_sched_if.unlock = decode_sched_unlock_r;
    // the window writes decode consumed, alone or fused: none without windows
    if (RWIN_EN) begin : g_sched_rwin
        reg decode_sched_drop_r;
        reg decode_sched_fused_r;
        reg decode_sched_pfx_r;
        always @(posedge clk) begin
            if (~reset) begin
                decode_sched_drop_r  <= is_rwin;
                decode_sched_fused_r <= rwin_fused;
                decode_sched_pfx_r   <= instr_pfx;
            end
        end
        assign decode_sched_if.drop  = decode_sched_drop_r;
        assign decode_sched_if.fused = decode_sched_fused_r;
        assign decode_sched_if.pfx   = decode_sched_pfx_r;
    end else begin : g_sched_no_rwin
        `UNUSED_VAR (instr_pfx)
        assign decode_sched_if.drop  = 1'b0;
        assign decode_sched_if.fused = 1'b0;
        assign decode_sched_if.pfx   = 1'b0;
    end
`ifdef VX_CFG_EXT_C_ENABLE
    assign decode_sched_if.is_rvc = decode_sched_is_rvc_r;
`endif

    assign fetch_if.ibuf_pop = decode_if.ibuf_pop;

`ifdef DBG_TRACE_PIPELINE
    always @(posedge clk) begin
        if (decode_if.valid && decode_if.ready) begin
            `TRACE(1, ("%t: %s decode: wid=%0d, cta_id=%0d, PC=0x%0h, ex=", $time, INSTANCE_ID, wfs_to_wid(decode_if.data.wid[FETCH_WFS_W-1:0], slice_id), decode_if.data.cta_id, to_fullPC(decode_if.data.PC)))
            VX_trace_pkg::trace_ex_type(1, decode_if.data.ex_type);
            `TRACE(1, (", op="))
            VX_trace_pkg::trace_ex_op(1, decode_if.data.ex_type, decode_if.data.op_type, decode_if.data.op_args, decode_if.data.bytesel);
            `TRACE(1, (", tmask=%b, wb=%b, rd_xregs=%b, wr_xregs=%b, used_rs=%b, rd=", decode_if.data.tmask, decode_if.data.wb, decode_if.data.rd_xregs, decode_if.data.wr_xregs, decode_if.data.used_rs))
            VX_trace_pkg::trace_reg_idx(1, decode_if.data.rd);
            `TRACE(1, (", rs1="))
            VX_trace_pkg::trace_reg_idx(1, decode_if.data.rs1);
            `TRACE(1, (", rs2="))
            VX_trace_pkg::trace_reg_idx(1, decode_if.data.rs2);
            `TRACE(1, (", rs3="))
            VX_trace_pkg::trace_reg_idx(1, decode_if.data.rs3);
            VX_trace_pkg::trace_op_args(1, decode_if.data.ex_type, decode_if.data.op_type, decode_if.data.op_args);
            `TRACE(1, (" (#%0d)\n", decode_if.data.uuid))
        end
    end
`endif

endmodule
