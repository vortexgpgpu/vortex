#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

// Accumulator registers of an epilogue transfer: 32 registers drain
// 32 * NT / M columns per tmem.ld.
#define UMMA_NRC 32

#define MODE_A_SMEM   0 // A row-major in shared memory, B K-major (prefetched)
#define MODE_A_TMEM   2 // A copied into TMEM by tc.cp, B K-major
#define MODE_CONTEND  3 // MODE_A_SMEM, while warp 1 issues one tc.mma and warp 2 one warp MMA

// SWIZZLE=1: the warps store A and B in the swizzled shared-memory layout
// (VX_CFG_TCU_SWIZZLE_ENABLE), and tc.mma reads them so. MODE_A_SMEM only.
#ifndef SWIZZLE
#define SWIZZLE 0
#endif

// Shared memory starts with the CTA's TMEM column, padded to a bank row.
#define TMEM_SLOT_BYTES 128

typedef struct {
  uint32_t mode;
  uint32_t N;        // tile width, columns of one tc.mma
  uint32_t iters;    // tc.mma ops per CTA, a multiple of slabs
  uint32_t slabs;    // distinct K steps staged, a power of two
  uint32_t cp_batch; // K steps of A one tc.cp copies (MODE_A_TMEM), divides slabs
  uint64_t src_addr; // per CTA: A of every slab, then B of every slab
  uint64_t C_addr;
  uint64_t x0_err_addr; // per thread: the TMEM x0-group check's errors
} kernel_arg_t;

#endif
