#ifndef _COMMON_H_
#define _COMMON_H_

// Per-thread result bits; zero means every check passed. Each names a CSR read
// that returned the value a younger trap wrote instead of the value before it.
#define WAR_BAD_MCAUSE    0x1u  // csrr mcause right before an ECALL
#define WAR_BAD_MEPC      0x2u  // csrr mepc right before an ECALL
#define WAR_BAD_MSTATUS   0x4u  // csrr mstatus right before an ECALL
#define WAR_BAD_TVEC      0x8u  // mtvec does not read back the block's handler
#define WAR_BAD_MCAUSE_BR 0x10u // csrr mcause right before a JALR that traps (no C)
#define WAR_BAD_MCAUSE_OFF 0x20u // the same before a JAL or branch whose offset has bit 1 set

typedef struct {
  uint32_t num_points;
  uint32_t iters;
  uint32_t flood;
  uint32_t pad;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
