// Tensor store bandwidth. Each CTA fills an R x C fp32 tile in shared memory
// and writes it out T times, to T tiles stacked along the rows of the output.
#ifndef DXA_S2G_BENCH_COMMON_H
#define DXA_S2G_BENCH_COMMON_H
#include <stdint.h>

#define S2G_DESC_OUT 0   // the output tensor
#define S2G_DESC_IN  1   // the load tensor of the contention mode

typedef struct {
  uint64_t out_addr;   // float[Y * T * R][X * C], the tensor's dim 0 clipped to size0
  uint64_t in_addr;    // float[Y * L * R][X * C], read by the loads
  uint32_t R, C, T;    // tile rows, tile columns, stores per CTA
  uint32_t L;          // tile loads per CTA, issued between the stores
  uint32_t width;      // X * C
  uint32_t mode;       // 0: tensor stores, 1: thread stores, 2: tensor stores, one at a time
  uint32_t swizzle;    // the tile is held 128-byte swizzled
} kernel_arg_t;

#endif
