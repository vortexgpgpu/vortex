#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

enum {
  CHK_FIELDS = 0,   // a + b through x37/x69, with rs1 and rs2 in different windows
  CHK_STICKY,       // (a + 1) + b * b through x102/x103 under vx_rwin
  CHK_X0,           // field 0 is x96 in window 3; x0 is zero in window 0
  CHK_FP,           // a through f225
  CHK_ISOLATED,     // a ^ 0x55 kept in x200 across compiler-generated code
  CHK_TRAP_HANDLER,    // a + 1: a trap under window 1 runs its handler in window 0
  CHK_TRAP_RESUME,     // b + 2: mret restores window 1 (window write fused with the trap)
  CHK_TRAP_HANDLER_HI, // the same with the window write at the fetch word's upper half
  CHK_TRAP_RESUME_HI,
  CHK_LIFE,            // 2.5f: each warp life (CTA launch) starts in window 0
  CHK_DIVERGE,         // a + 7 (odd lanes, x42) or a + 9 (even lanes, x74), written in divergent paths
  CHK_PFX_TRAP_HANDLER,    // a + 3: a vx_rpfx's windows end at the word it prefixes, a trap included
  CHK_PFX_TRAP_KEEP,       // b: so the handler and the word after the trap run in window 0
  CHK_PFX_TRAP_HANDLER_HI, // the same with the prefix at the fetch word's upper half
  CHK_PFX_TRAP_KEEP_HI,
  CHK_MRET_PFX_HANDLER,    // a + 1: a handler whose mret carries a vx_rpfx
  CHK_MRET_PFX_RESUME,     // b + 2: mret still restores the trap's windows
  CHK_COUNT
};

typedef struct {
  uint32_t num_points;
  uint32_t padding;
  uint64_t src_addr;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
