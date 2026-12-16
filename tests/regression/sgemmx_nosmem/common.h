#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#ifndef TYPE
#define TYPE float
#endif

// The CTA tiling (SGN_*) and the FP32 main loop, generated for the build's
// configuration by gen_tile.py: WARPS, WARPS_M, UK, LM, QUAD and GEN=0
// override the derived defaults.
#include "sgemmx_nosmem_tile.h"

typedef struct {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  float    alpha;
  float    beta;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
