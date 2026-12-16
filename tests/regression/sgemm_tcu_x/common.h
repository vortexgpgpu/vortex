#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// sgemm_tcu_x: dense WMMA baseline GEMM. Each CTA is one warp computing one
// tileM x tileN tile of C; the warp loads its A and B fragments straight from
// global memory (no shared memory) and issues one WMMA per K tile into a
// single accumulator.

#ifndef VX_CFG_NUM_THREADS
#define VX_CFG_NUM_THREADS 4
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
