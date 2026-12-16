#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// sgemm_tcu_x_sp: 2:4 sparse WMMA baseline GEMM, the sparse twin of
// sgemm_tcu_x. Each CTA is one warp computing one tileM x tileN tile of C from
// the compressed A (K/2 per row), its metadata and B, all read straight from
// global memory, with one sparse WMMA per K tile into a single accumulator.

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
  uint64_t meta_sp_addr;
} kernel_arg_t;

#endif
