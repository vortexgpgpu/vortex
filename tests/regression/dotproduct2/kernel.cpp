#include <vx_spawn2.h>
#include "common.h"

#ifndef VX_CFG_NUM_THREADS
#define VX_CFG_NUM_THREADS 4
#endif

static inline size_t bits_from_f32(float x) { uint32_t u; __builtin_memcpy(&u, &x, 4); return u; }
static inline float f32_from_bits(size_t u) { uint32_t b = u; float x; __builtin_memcpy(&x, &b, 4); return x; }

static inline float warp_reduce_sum(float x, uint32_t warp_size) {
  int clamp   = warp_size - 1;
  int segmask = ~clamp & 0x3f;
  #pragma unroll
  for (uint32_t off = (warp_size >> 1); off > 0; off >>= 1) {
    size_t xb = bits_from_f32(x);
    size_t yb = vx_shfl_down(xb, off, clamp, segmask);
    x += f32_from_bits(yb);
  }
  return x;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto* __restrict src0 = reinterpret_cast<float*>(arg->src0_addr);
  auto* __restrict src1 = reinterpret_cast<float*>(arg->src1_addr);
  auto* __restrict dst  = reinterpret_cast<float*>(arg->dst_addr);
  uint32_t n = arg->num_points;

  auto tbuf = reinterpret_cast<float*>(__local_mem());

  uint32_t gid  = threadIdx.x + blockIdx.x * blockDim.x;
  uint32_t lane = threadIdx.x & (VX_CFG_NUM_THREADS - 1);
  uint32_t lwid = threadIdx.x / VX_CFG_NUM_THREADS;

  float acc = 0.0f;
  uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t i = gid; i < n; i += stride) {
    acc += src0[i] * src1[i];
  }

  acc = warp_reduce_sum(acc, VX_CFG_NUM_THREADS);

  if (lane == 0) {
    tbuf[lwid] = acc;
  }
  __syncthreads();

  if (lwid == 0) {
    // A block can hold more warps than a warp has lanes (64 warps of 8 threads):
    // each lane first sums every warp_size-th partial.
    uint32_t num_warps = (blockDim.x + VX_CFG_NUM_THREADS - 1) / VX_CFG_NUM_THREADS;
    float v = 0.0f;
    for (uint32_t w = lane; w < num_warps; w += VX_CFG_NUM_THREADS) {
      v += tbuf[w];
    }
    v = warp_reduce_sum(v, VX_CFG_NUM_THREADS);
    if (lane == 0) {
      dst[blockIdx.x] = v;
    }
  }
}
