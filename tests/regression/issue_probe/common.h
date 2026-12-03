#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Front-end issue-rate probe: one CTA whose warps each run the same block of
// instructions, timed by mcycle.
enum {
  K_ALU = 0,  // 8 independent integer add chains, 64 per iteration
  K_FFMA,     // 8 independent fmadd.s chains (rne), 64 per iteration
  K_DEP,      // one dependent add chain, 64 per iteration
  K_LOOP,     // a 4-instruction loop body with a backward branch
  K_LDALU,    // an L1-hit load and 3 adds, repeated
  K_CTRL,     // 6 adds, a not-taken branch, a vx_tmc, repeated
  K_COLD,     // 512 independent adds run once, from a cold instruction cache
  K_COUNT
};

typedef struct {
  uint32_t kind;
  uint32_t iters;
  uint64_t line;   // an L1-resident line (K_LDALU)
  uint64_t out;    // per warp: block cycles, block + barrier cycles
} kernel_arg_t;

#endif
