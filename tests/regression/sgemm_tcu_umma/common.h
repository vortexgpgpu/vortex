#ifndef _SGEMM_TCU_UMMA_COMMON_H_
#define _SGEMM_TCU_UMMA_COMMON_H_

#include <stdint.h>

#ifndef WGMMA_NRC
  #define WGMMA_NRC 8
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

// Software-pipeline depth. Shared between kernel.cpp (loop structure) and main.cpp
// (SMEM sizing) so they can't drift out of sync. Each stage takes a full and an
// empty barrier, plus the done and load barriers: the default is the deepest
// pipeline, up to 4, that the configured barrier count holds.
#ifndef PIPE_N
#define PIPE_N ((VX_CFG_NUM_BARRIERS - 2) / 2 < 4 ? (VX_CFG_NUM_BARRIERS - 2) / 2 : 4)
#endif

// Accumulator chunks per CTA tile: an MMA covers TMEM_NCHUNK register-file
// tiles along N, drained through the registers one chunk at a time.
#ifndef TMEM_NCHUNK
  #define TMEM_NCHUNK 1
#endif

// K-tiles per pipeline stage (kernel.cpp: KB). 1 = one K-tile per
// stage (original behavior).
#ifndef KB
  #define KB 1
#endif

// SWIZZLE, a mask of the operands staged in the swizzled shared-memory layout
// (VX_CFG_TCU_SWIZZLE_ENABLE) and marked so in their descriptors: 1 A, 2 B. A
// stage row (KB K-tiles) is then at most an LMEM bank row: the engine refuses
// the stride of a longer one.
#ifndef SWIZZLE
  #define SWIZZLE 0
#endif
#if SWIZZLE != 0 && !defined(VX_CFG_TCU_SWIZZLE_ENABLE)
  #error "SWIZZLE needs VX_CFG_TCU_SWIZZLE_ENABLE"
#endif

// SWIZZLE_CHECK: the warps first read a stage the DXA wrote swizzled back with
// ordinary loads, and poison the result if it is not the operand.
#if defined(SWIZZLE_CHECK) && SWIZZLE == 0
  #error "SWIZZLE_CHECK needs a swizzled operand"
#endif

// Shared memory starts with the CTA's TMEM column, padded to keep the stages
// on an LMEM bank row (128 B with 16 XLEN=64 banks), 64 B at least, and on a
// period of the swizzle where a stage is swizzled.
#if SWIZZLE != 0 && !defined(TMEM_SLOT_BYTES)
  #include <lmem_slot.h>
  #define TMEM_SLOT_BYTES (vortex::lmem_slot_align())
#endif
#ifndef TMEM_SLOT_BYTES
  #define TMEM_BANK_ROW_BYTES (VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8))
  #define TMEM_SLOT_BYTES ((TMEM_BANK_ROW_BYTES > 64) ? TMEM_BANK_ROW_BYTES : 64)
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
  uint64_t meta_addr;
} kernel_arg_t;

#endif
