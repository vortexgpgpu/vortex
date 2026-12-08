#include <vx_spawn2.h>

#include "common.h"
#include <vx_barrier.h>
#include <vx_dxa.h>
#include <vx_intrinsics.h>

// The tile's byte offset in shared memory, 128-byte swizzled or not.
static inline uint32_t tile_off(uint32_t byte, uint32_t swizzle) {
  return swizzle ? (byte ^ (((byte >> 7) & 7u) << 4)) : byte;
}

__kernel void kernel_main(kernel_arg_t *arg) {
  float *out = reinterpret_cast<float *>(arg->out_addr);
  const uint32_t R = arg->R, C = arg->C, T = arg->T, L = arg->L, W = arg->width;
  const uint32_t tid = threadIdx.x, nthr = blockDim.x;
  auto tile = reinterpret_cast<char *>(__local_mem());
  auto ltile = tile + R * C * sizeof(float); // the loads' destination
  vortex::barrier filled(0);
  vortex::barrier loaded(1, 1);
  const bool is_issuer = (get_sub_group_id() == 0);
  const uint32_t col0 = blockIdx.x * C;

  for (uint32_t i = tid; i < R * C; i += nthr) {
    const uint32_t r = i / C, c = i % C;
    *reinterpret_cast<float *>(tile + tile_off(i * 4, arg->swizzle)) = float(r * 1000 + col0 + c);
  }
  filled.arrive_and_wait();

  if (arg->mode == 1) {
    for (uint32_t t = 0; t < T; ++t) {
      const uint32_t row0 = (blockIdx.y * T + t) * R;
      for (uint32_t i = tid; i < R * C; i += nthr) {
        const uint32_t r = i / C, c = i % C;
        if (col0 + c < W) {
          out[(row0 + r) * W + col0 + c] = *reinterpret_cast<float *>(tile + tile_off(i * 4, arg->swizzle));
        }
      }
    }
    return;
  }
  if (!is_issuer) {
    return;
  }
  // every thread's tile store is in the banks before the first tensor store
  const void *src = vx_dxa_fence_smem(tile);
  vortex::dxa_store_groups<2> groups(2);
  if (L != 0) {
    loaded.expect_tx(L);
  }
  const uint32_t n = (T > L) ? T : L;
  for (uint32_t t = 0; t < n; ++t) {
    if (t < L) {
      vx_dxa_issue_2d_wg(S2G_DESC_IN, loaded.id(), ltile, col0, (blockIdx.y * L + t) * R);
    }
    if (t < T) {
      groups.store_2d(S2G_DESC_OUT, src, col0, (blockIdx.y * T + t) * R);
      if (arg->mode == 2) {
        groups.commit();
        groups.wait_read(0);
      }
    }
  }
  groups.commit();
  groups.wait_read(0);
  if (L != 0) {
    loaded.wait(loaded.arrive());
  }
}
