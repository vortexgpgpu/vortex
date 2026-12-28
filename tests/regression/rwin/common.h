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
  CHK_PFX_TRAP_MEPC,       // 0: a trap under a vx_rpfx has the prefix's PC in mepc
  CHK_PFX_TRAP_MEPC_HI,    // the same with the prefix at the fetch word's upper half
  CHK_PFX_RESTART,         // 1: returning to mepc runs the prefix and its instruction again
  CHK_PFX_RESTART_HI,      // the same with the prefix at the fetch word's upper half
  CHK_SB_FULL,             // SB_SUM: 21 writes to 21 register sectors, more than the scoreboard table holds
  CHK_COUNT,
  // Measured, not checked against a value: the cycles of the fusion probe's
  // two loops, the same window writes fused with their instruction and alone.
  OUT_FUSED_CYCLES = CHK_COUNT,
  OUT_ALONE_CYCLES,
  OUT_COUNT
};

// The fusion probe: iterations of 8 vx_rpfx + add pairs.
#define FUSION_ITERS 16
#define FUSION_PAIRS 8

// The scoreboard-table probe runs SB_PASSES passes; each multiplies 1.0f by
// itself SB_MULS times and loads SB_LOADS words, each from its own 128-byte
// line of the source buffer past the points (word k of all passes is
// SB_WORD(k)). The probe returns the sum of all.
#define SB_PASSES 2
#define SB_MULS 7
#define SB_LOADS 14
#define SB_ONE 0x3f800000u // 1.0f
#define SB_STRIDE 32 // words
#define SB_PASS_BYTES (SB_LOADS * SB_STRIDE * 4)
#define SB_WORDS (SB_PASSES * SB_LOADS)
#define SB_BASE(num_points) (((num_points) + SB_STRIDE - 1) / SB_STRIDE * SB_STRIDE)
#define SB_WORD(k) ((k) * 7u + 1u)
#define SB_SUM (7u * (SB_WORDS - 1) * SB_WORDS / 2 + SB_WORDS + SB_PASSES * SB_MULS * SB_ONE)

typedef struct {
  uint32_t num_points;
  uint32_t padding;
  uint64_t src_addr;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
