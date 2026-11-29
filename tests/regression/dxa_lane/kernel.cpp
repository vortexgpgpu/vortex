#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_dxa.h>
#include <vx_barrier.h>

#include "common.h"

// A DXA copy issued by one lane of a warp: the descriptor's lane 0 fields
// (LMEM address, coordinate 2) must not come from the masked lane 0.
__kernel void kernel_main(kernel_arg_t* arg) {
  auto shmem = reinterpret_cast<float*>(__local_mem());
  float* buf0 = shmem;
  float* buf1 = shmem + BUF_STRIDE;
  auto dst = reinterpret_cast<float*>(arg->dst_addr);
  const uint32_t tid = threadIdx.x;
  const uint32_t nthreads = blockDim.x;

  for (uint32_t i = tid; i < 2 * BUF_STRIDE; i += nthreads) {
    shmem[i] = -1.0f;
  }
  __syncthreads();

  vortex::barrier bar(0);

  // Full-warp copy of tile (0,0,0) into buf0: lane 0's descriptor registers
  // now hold buf0 and coordinate 0, which a copy reading a masked lane 0 reuses.
  bar.expect_tx(1);
  vx_dxa_issue_3d_wg(0, bar.id(), buf0, 0, 0, 0);
  bar.arrive_and_wait();

  bar.expect_tx(1);
  if (tid == arg->issue_lane) {
    vx_dxa_issue_3d_wg(0, bar.id(), buf1, arg->coord[0], arg->coord[1], arg->coord[2]);
  }
  bar.arrive_and_wait();

  for (uint32_t i = tid; i < 2 * BUF_STRIDE; i += nthreads) {
    dst[i] = shmem[i];
  }
}
