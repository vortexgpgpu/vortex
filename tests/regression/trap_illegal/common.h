#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// One result per probe: the trap cause (-1 if none) and the faulting pc
// relative to the probed instruction.
enum {
  PROBE_FS_OFF_FADD = 0,  // FP instructions with mstatus.FS cleared: Zfinx
  PROBE_FS_OFF_FFLAGS,    // has no FS gate, so these run
  PROBE_FLW,              // F-register encodings, illegal under Zfinx
  PROBE_FMV,
  PROBE_BRANCH_FUNCT3_2,  // reserved encodings
  PROBE_BRANCH_FUNCT3_3,
  PROBE_SYSTEM_RESERVED,
  PROBE_SYSTEM_FUNCT3_4,
  PROBE_WFI,              // runs as a no-op
  PROBE_ECALL_MCAUSE,     // an ecall behind a csrw mcause still queued in the SFU
  PROBE_CUSTOM0_PACK,     // encodings no custom-opcode arm decodes
  PROBE_CUSTOM0_FUNCT7,
  PROBE_CUSTOM1_FUNCT3,
  PROBE_CUSTOM1_FRAG_ORDER,
  PROBE_CUSTOM2_FN,
  PROBE_CUSTOM2_FUNCT3,
  PROBE_CUSTOM3_FUNCT3,
  PROBE_CUSTOM1_RTU_WINDOW,
  PROBE_CUSTOM1_RTU_TRACE,
  PROBE_TCU_FUNCT3_3,     // run only with the extension that owns them
  PROBE_TCU_FUNCT3_4,
  PROBE_TCU_SPARSE,       // only without sparse support
  PROBE_TCU_OLD_WMMA,     // the fixed-register MMAs (funct7 2, funct3 0 and 1)
  PROBE_TCU_OLD_WGMMA,
  PROBE_WMMA_FMT,         // register-named MMAs (funct7 64..127) that break a rule
  PROBE_WMMA_C_ALIGN,
  PROBE_WMMA_A_ALIGN,
  PROBE_WMMA_C_X28,       // traps at XLEN 32 only: a dense group is half as long at 64
  PROBE_WMMA_A_WINDOW,
  PROBE_WMMA_C_X0,
  PROBE_WMMA_B_X0,
  PROBE_MMA_FUNCT3_2,
  PROBE_WGMMA_RS1,
  PROBE_WGMMA_C_ALIGN,
  PROBE_WGMMA_CD_NREGS,
  PROBE_WGMMA_UMMA,       // a well-formed vx_wgmma, which a UMMA build does not have
  PROBE_TMEM_LD_WINDOW,   // TMEM transfers whose registers leave their window
  PROBE_TMEM_ST_WINDOW,
  PROBE_LDM_SHAPE,
  PROBE_STM_SHAPE,
  PROBE_FLW_D_REG,
  PROBE_FLW_Q_REG,
  PROBE_FSW_D_REG,
  PROBE_FSW_Q_REG,
  PROBE_FLW_D_OFFSET,
  PROBE_FLW_Q_OFFSET,
  PROBE_FSW_D_OFFSET,
  PROBE_FSW_Q_OFFSET,
  PROBE_RWIN,             // the window writes, illegal without register windows
  PROBE_RPFX,             // (32 registers)
  NUM_PROBES,
};

typedef struct {
  int64_t cause;
  int64_t epc_offset;
} probe_t;

typedef struct {
  probe_t probes[NUM_PROBES];
  uint64_t mstatus_initial; // after a write of FS=Initial
  uint64_t mstatus_dirty;   // after an FP write
} trap_out_t;

typedef struct {
  uint64_t dst_addr;
} kernel_arg_t;

#endif
