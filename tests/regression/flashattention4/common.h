#ifndef _FLASHATTENTION4_COMMON_H_
#define _FLASHATTENTION4_COMMON_H_

#include <stdint.h>

#ifndef WGMMA_NRC
  #define WGMMA_NRC 32
#endif

#ifndef ITYPE
  #define ITYPE fp16
#endif

#ifndef OTYPE
  #define OTYPE fp32
#endif

// Shared-memory pipeline stages.
#ifndef PIPE_N
  #define PIPE_N 2
#endif

// K-tiles per pipeline stage, one tc.mma each.
#ifndef KB
  #define KB 4
#endif

// Control warps per CTA: a producer warp stages the operands and an MMA warp
// issues tc.mma and tc.commit.
#define CTRL_WARPS 2

// One head over NB KV blocks of L keys: Q is [M][D], K_T is [NB*L][D], V_T is [N][NB*L].
// SWIZZLE, a mask of the staged operands in the swizzled shared-memory layout
// (VX_CFG_TCU_SWIZZLE_ENABLE), marked so in their descriptors: 1 Q, 2 K_T and
// V_T. A stage row (KB K-tiles) is then at most an LMEM bank row.
#ifndef SWIZZLE
  #define SWIZZLE 0
#endif

// Shared memory starts with the CTA's TMEM column, padded to keep the stages
// aligned, and on a period of the swizzle where a stage is swizzled.
#if SWIZZLE != 0
  #ifndef VX_CFG_TCU_SWIZZLE_ENABLE
    #error "SWIZZLE needs VX_CFG_TCU_SWIZZLE_ENABLE"
  #endif
  #include <lmem_slot.h>
  #define TMEM_SLOT_BYTES (vortex::lmem_slot_align())
#else
  #define TMEM_SLOT_BYTES 64
#endif

typedef struct {
  uint32_t L, N, D, NB;
  float scale;
  uint32_t pad;
  uint64_t O_addr;
} kernel_arg_t;

#endif
