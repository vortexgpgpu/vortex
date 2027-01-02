#include <vx_spawn2.h>
#include "common.h"

// Runs insn under a local trap handler, after the setup instructions pre. The
// handler records mcause and mepc relative to insn, then returns past it.
// mtvec goes back to its old value afterwards. The handler is
// aligned with RVC on, which leaves its alignment to the linker: under norvc
// the assembler pads it itself, and relaxing the code before it (a 64-byte
// alignment in pre) can then leave the handler 2 bytes off.
#define TRAP_PROBE(pre, insn, cause, epc_offset)                           \
  __asm__ volatile(                                                     \
    ".option push\n\t"                                                  \
    ".option norvc\n\t"                                                 \
    "li %0, -1\n\t"                                                     \
    "li %1, -1\n\t"                                                     \
    "la t0, 1f\n\t"                                                     \
    "csrrw t1, mtvec, t0\n\t"                                           \
    pre                                                                 \
    "2:\n\t"                                                            \
    insn "\n\t"                                                         \
    "j 3f\n\t"                                                          \
    ".option rvc\n\t"                                                   \
    ".align 2\n"                                                        \
    "1:\n\t"                                                            \
    ".option norvc\n\t"                                                 \
    "csrr %0, mcause\n\t"                                               \
    "csrr t0, mepc\n\t"                                                 \
    "la t2, 2b\n\t"                                                     \
    "sub %1, t0, t2\n\t"                                                \
    "addi t0, t0, 4\n\t"                                                \
    "csrw mepc, t0\n\t"                                                 \
    "mret\n"                                                            \
    "3:\n\t"                                                            \
    "csrw mtvec, t1\n\t"                                                \
    ".option pop"                                                       \
    : "=&r"(cause), "=&r"(epc_offset)                                   \
    :                                                                   \
    : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "memory")

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto out = reinterpret_cast<trap_out_t*>(arg->dst_addr);

  long cause[NUM_PROBES], epc_offset[NUM_PROBES];
  for (int i = 0; i < NUM_PROBES; ++i) {
    cause[i] = epc_offset[i] = -1;
  }
#define FS_OFF "li t2, 0x6000\n\tcsrc mstatus, t2\n"
  TRAP_PROBE(FS_OFF, "fadd.s t5, t5, t5", cause[PROBE_FS_OFF_FADD], epc_offset[PROBE_FS_OFF_FADD]);
  TRAP_PROBE(FS_OFF, "csrr t0, fflags", cause[PROBE_FS_OFF_FFLAGS], epc_offset[PROBE_FS_OFF_FFLAGS]);
  // flw ft0, 0(sp) and fmv.x.w t0, ft0: no F registers under Zfinx, so encoded by hand
  TRAP_PROBE("", ".word 0x00012007", cause[PROBE_FLW], epc_offset[PROBE_FLW]);
  TRAP_PROBE("", ".word 0xe00002d3", cause[PROBE_FMV], epc_offset[PROBE_FMV]);
  // beq-form x0, x0, +8 with funct3 2 and 3
  TRAP_PROBE("", ".word 0x00002463", cause[PROBE_BRANCH_FUNCT3_2], epc_offset[PROBE_BRANCH_FUNCT3_2]);
  TRAP_PROBE("", ".word 0x00003463", cause[PROBE_BRANCH_FUNCT3_3], epc_offset[PROBE_BRANCH_FUNCT3_3]);
  // SYSTEM, funct3 0, imm12 0x7b2 (DRET, a debug-mode instruction)
  TRAP_PROBE("", ".word 0x7b200073", cause[PROBE_SYSTEM_RESERVED], epc_offset[PROBE_SYSTEM_RESERVED]);
  // SYSTEM, funct3 4 (HLV.B, a hypervisor load)
  TRAP_PROBE("", ".word 0x60004073", cause[PROBE_SYSTEM_FUNCT3_4], epc_offset[PROBE_SYSTEM_FUNCT3_4]);
  TRAP_PROBE("", "wfi", cause[PROBE_WFI], epc_offset[PROBE_WFI]);
  // A barrier arrive waits in the SFU for the LSU to drain three loads that
  // miss the data cache (they read three lines of code, which no load has
  // touched), and the csrw mcause queues behind it, so it fires after the
  // ecall resolves unless the trap waits for it: the handler must still read
  // the ecall's cause. The loads write registers nothing after them reads
  // before the handler, so they do not hold the arrive at issue; the sequence
  // and the ecall share one instruction-cache line, so the ecall is not held
  // by a miss.
#define MCAUSE_WRITE_QUEUED ".balign 64\n\tli t4, 1\n\tli t6, 7\n\tla t3, 2f\n\t" \
                            "lw t0, 64(t3)\n\tlw t2, 128(t3)\n\tlw t3, 0(t3)\n\t" \
                            ".insn r 0x0b, 6, 0, t5, x0, t4\n\tcsrw mcause, t6\n\t"
  TRAP_PROBE(MCAUSE_WRITE_QUEUED, "ecall", cause[PROBE_ECALL_MCAUSE], epc_offset[PROBE_ECALL_MCAUSE]);
  // Custom opcodes, all registers x0. Each traps whether or not the build has
  // the extension the space belongs to.
  // custom-0 funct7 4 (packed loads) with funct3 0
  TRAP_PROBE("", ".word 0x0800000b", cause[PROBE_CUSTOM0_PACK], epc_offset[PROBE_CUSTOM0_PACK]);
  // custom-0 funct7 7, which no build has (a UMMA build has 5 and 6)
  TRAP_PROBE("", ".word 0x0e00000b", cause[PROBE_CUSTOM0_FUNCT7], epc_offset[PROBE_CUSTOM0_FUNCT7]);
  // custom-1 funct3 2
  TRAP_PROBE("", ".word 0x0000202b", cause[PROBE_CUSTOM1_FUNCT3], epc_offset[PROBE_CUSTOM1_FUNCT3]);
  // custom-1 funct3 4 (fragment order) with funct2 2
  TRAP_PROBE("", ".word 0x0400402b", cause[PROBE_CUSTOM1_FRAG_ORDER], epc_offset[PROBE_CUSTOM1_FRAG_ORDER]);
  // custom-2 (TFU) function 7, one past tanh
  TRAP_PROBE("", ".word 0x0070005b", cause[PROBE_CUSTOM2_FN], epc_offset[PROBE_CUSTOM2_FN]);
  // custom-2 (TFU) funct3 1
  TRAP_PROBE("", ".word 0x0000105b", cause[PROBE_CUSTOM2_FUNCT3], epc_offset[PROBE_CUSTOM2_FUNCT3]);
  // custom-3 (wide and matrix loads and stores) funct3 1
  TRAP_PROBE("", ".word 0x0000107b", cause[PROBE_CUSTOM3_FUNCT3], epc_offset[PROBE_CUSTOM3_FUNCT3]);
  // custom-1 funct3 6 (RTU hit window) with funct2 1
  TRAP_PROBE("", ".word 0x0200602b", cause[PROBE_CUSTOM1_RTU_WINDOW], epc_offset[PROBE_CUSTOM1_RTU_WINDOW]);
  // custom-1 funct3 7 (RTU trace) with funct2 3
  TRAP_PROBE("", ".word 0x0600702b", cause[PROBE_CUSTOM1_RTU_TRACE], epc_offset[PROBE_CUSTOM1_RTU_TRACE]);
  // Encodings of the tensor core and of the wide and matrix loads and stores. They
  // run only where the build has the extension: without it a simulator stops on
  // them instead of trapping.
#ifdef VX_CFG_EXT_TCU_ENABLE
#if !defined(VX_CFG_TCU_WGMMA_ENABLE) || defined(VX_CFG_TCU_UMMA_ENABLE)
  // custom-0 funct7 2 with funct3 3 and 4 (WG_COMMIT and WG_WAIT where the
  // warp-group MMA is built)
  TRAP_PROBE("", ".word 0x0400300b", cause[PROBE_TCU_FUNCT3_3], epc_offset[PROBE_TCU_FUNCT3_3]);
  TRAP_PROBE("", ".word 0x0400400b", cause[PROBE_TCU_FUNCT3_4], epc_offset[PROBE_TCU_FUNCT3_4]);
#endif
#ifdef VX_CFG_TCU_WMMA_ENABLE
  // The MMAs name their register groups: custom-0 funct7 = {1, sparse, fmt_s},
  // funct3 0 vx_wmma, 1 vx_wgmma. The legal vx_wmma these probes start from
  // is fp16 with C/D at x20, A at x14 and B at x24 (0x85870a0b).
#ifndef VX_CFG_TCU_SPARSE_ENABLE
  // a vx_wmma with the sparse bit
  TRAP_PROBE("", ".word 0xc5870a0b", cause[PROBE_TCU_SPARSE], epc_offset[PROBE_TCU_SPARSE]);
#endif
  // the fixed-register vx_wmma (fp16 to fp32) and vx_wgmma (A in shared memory)
  TRAP_PROBE("", ".word 0x0401000b", cause[PROBE_TCU_OLD_WMMA], epc_offset[PROBE_TCU_OLD_WMMA]);
  TRAP_PROBE("", ".word 0x0481100b", cause[PROBE_TCU_OLD_WGMMA], epc_offset[PROBE_TCU_OLD_WGMMA]);
  // vx_wmma: format code 6, which no format has
  TRAP_PROBE("", ".word 0x8d870a0b", cause[PROBE_WMMA_FMT], epc_offset[PROBE_WMMA_FMT]);
  // C/D at x21 (not 0 mod 4), A at x12 (not 2 mod 4)
  TRAP_PROBE("", ".word 0x85870a8b", cause[PROBE_WMMA_C_ALIGN], epc_offset[PROBE_WMMA_C_ALIGN]);
  TRAP_PROBE("", ".word 0x85860a0b", cause[PROBE_WMMA_A_ALIGN], epc_offset[PROBE_WMMA_A_ALIGN]);
  // C/D at x28: its 8 registers leave the window at XLEN 32; at XLEN 64 the
  // dense group is 4 registers, x28-x31, and the vx_wmma runs
  TRAP_PROBE("", ".word 0x85870e0b", cause[PROBE_WMMA_C_X28], epc_offset[PROBE_WMMA_C_X28]);
  // A at x30: its 8 registers, or 4 at XLEN 64, leave the window
  TRAP_PROBE("", ".word 0x858f0a0b", cause[PROBE_WMMA_A_WINDOW], epc_offset[PROBE_WMMA_A_WINDOW]);
  // C/D, then B, at x0
  TRAP_PROBE("", ".word 0x8587000b", cause[PROBE_WMMA_C_X0], epc_offset[PROBE_WMMA_C_X0]);
  TRAP_PROBE("", ".word 0x84070a0b", cause[PROBE_WMMA_B_X0], epc_offset[PROBE_WMMA_B_X0]);
  // funct3 2, no MMA
  TRAP_PROBE("", ".word 0x85872a0b", cause[PROBE_MMA_FUNCT3_2], epc_offset[PROBE_MMA_FUNCT3_2]);
  // vx_wgmma (an illegal instruction where it is not built): rs1 1; C/D of
  // 16 registers at x8; cd_nregs 3
  TRAP_PROBE("", ".word 0x84809c0b", cause[PROBE_WGMMA_RS1], epc_offset[PROBE_WGMMA_RS1]);
  TRAP_PROBE("", ".word 0x84a0140b", cause[PROBE_WGMMA_C_ALIGN], epc_offset[PROBE_WGMMA_C_ALIGN]);
  TRAP_PROBE("", ".word 0x84e0180b", cause[PROBE_WGMMA_CD_NREGS], epc_offset[PROBE_WGMMA_CD_NREGS]);
#endif
#ifdef VX_CFG_TCU_UMMA_ENABLE
  // a vx_wgmma that breaks no rule (fp16, C/D of 8 registers at x8, A in
  // shared memory): a UMMA build has none
  TRAP_PROBE("", ".word 0x84801c0b", cause[PROBE_WGMMA_UMMA], epc_offset[PROBE_WGMMA_UMMA]);
  // vx_tmem_ld x28, (x0), 8 and vx_tmem_st x25, (x0), 8: the 8 registers
  // leave the window (the field plus the count passes 32)
  TRAP_PROBE("", ".word 0x0a700e0b", cause[PROBE_TMEM_LD_WINDOW], epc_offset[PROBE_TMEM_LD_WINDOW]);
  TRAP_PROBE("", ".word 0x0a701c8b", cause[PROBE_TMEM_ST_WINDOW], epc_offset[PROBE_TMEM_ST_WINDOW]);
#endif
#endif
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
  // vx_ldm and vx_stm with shapes 6 and 7
  TRAP_PROBE("", ".word 0x0060007b", cause[PROBE_LDM_SHAPE], epc_offset[PROBE_LDM_SHAPE]);
  TRAP_PROBE("", ".word 0x000023fb", cause[PROBE_STM_SHAPE], epc_offset[PROBE_STM_SHAPE]);
#endif
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
  // a register group that does not start at a multiple of its size
  TRAP_PROBE("", ".word 0x000030fb", cause[PROBE_FLW_D_REG], epc_offset[PROBE_FLW_D_REG]);
  TRAP_PROBE("", ".word 0x0000417b", cause[PROBE_FLW_Q_REG], epc_offset[PROBE_FLW_Q_REG]);
  TRAP_PROBE("", ".word 0x0010507b", cause[PROBE_FSW_D_REG], epc_offset[PROBE_FSW_D_REG]);
  TRAP_PROBE("", ".word 0x0020607b", cause[PROBE_FSW_Q_REG], epc_offset[PROBE_FSW_Q_REG]);
  // an offset that is not a multiple of the access size
  TRAP_PROBE("", ".word 0x0040307b", cause[PROBE_FLW_D_OFFSET], epc_offset[PROBE_FLW_D_OFFSET]);
  TRAP_PROBE("", ".word 0x0080407b", cause[PROBE_FLW_Q_OFFSET], epc_offset[PROBE_FLW_Q_OFFSET]);
  TRAP_PROBE("", ".word 0x0000527b", cause[PROBE_FSW_D_OFFSET], epc_offset[PROBE_FSW_D_OFFSET]);
  TRAP_PROBE("", ".word 0x0000647b", cause[PROBE_FSW_Q_OFFSET], epc_offset[PROBE_FSW_Q_OFFSET]);
#endif
#if VX_CFG_NUM_RV_REGS == 32
  // vx_rwin and vx_rpfx (custom-2 funct7 1 and 2), all windows 0: a device
  // without register windows does not decode them
  TRAP_PROBE("", ".word 0x0200005b", cause[PROBE_RWIN], epc_offset[PROBE_RWIN]);
  TRAP_PROBE("", ".word 0x0400005b", cause[PROBE_RPFX], epc_offset[PROBE_RPFX]);
#endif
  for (int i = 0; i < NUM_PROBES; ++i) {
    out->probes[i].cause = cause[i];
    out->probes[i].epc_offset = epc_offset[i];
  }

  long ms_initial, ms_dirty;
  __asm__ volatile(
    "li t0, 0x6000\n\t"
    "csrc mstatus, t0\n\t"
    "li t0, 0x2000\n\t"
    "csrs mstatus, t0\n\t"
    "csrr %0, mstatus\n\t"
    "fadd.s t5, t5, t5\n\t"
    "csrr %1, mstatus"
    : "=&r"(ms_initial), "=&r"(ms_dirty)
    :
    : "t0", "t5");
  out->mstatus_initial = (unsigned long)ms_initial;
  out->mstatus_dirty   = (unsigned long)ms_dirty;
}
