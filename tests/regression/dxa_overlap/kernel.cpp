#include <vx_spawn2.h>

#include <vx_barrier.h>
#include <vx_dxa.h>
#include <vx_intrinsics.h>

#include "common.h"

// What one issue takes. The unused coordinates of a 1-D or 2-D copy are zero, so
// every copy goes through the 3-D form, without a branch between two issues.
struct copy_t {
  uint32_t desc;
  uint32_t bar_id;
  float *buf;
  uint32_t coord[3];
};

// Each copy completes on a barrier of its own, and its buffer is read as soon
// as that barrier opens: a completion signalled early, or on another copy's
// barrier, leaves fill values in what the host checks.
__kernel void kernel_main(kernel_arg_t *arg) {
  auto shmem = reinterpret_cast<float *>(__local_mem());
  auto dst = reinterpret_cast<float *>(arg->dst_addr);
  const uint32_t cta = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t nthreads = blockDim.x;

  vortex::group_barrier group_bar(GROUP_BAR, arg->num_ctas);

  for (uint32_t round = 0; round < arg->num_rounds; ++round) {
    for (uint32_t i = tid; i < NUM_BUFFERS * BUF_ELEMS; i += nthreads) {
      shmem[i] = BUF_FILL;
    }

    // Work the copies out first, so that the warps issue them back to back: a
    // short copy would otherwise be over before the next one starts. Every
    // receiver expects the multicast before rank 0 issues it.
    copy_t copies[NUM_BUFFERS];
    for (uint32_t copy = 0; copy < NUM_BUFFERS; ++copy) {
      vortex::barrier bar(copy);
      bar.expect_tx(1);
      copies[copy].desc = copy_desc(cta, round, copy);
      copies[copy].bar_id = bar.id();
      copies[copy].buf = shmem + copy * BUF_ELEMS;
      copy_coord(cta, round, copy, copies[copy].coord);
    }
    const bool is_root = (get_cluster_rank() == 0);
    const uint32_t group_mask = vortex::vx_dxa_group_mask(arg->num_ctas);
    group_bar.arrive_and_wait();

#pragma clang loop unroll(full)
    for (uint32_t copy = 0; copy < NUM_COPIES; ++copy) {
      const copy_t &c = copies[copy];
      vx_dxa_issue_3d_wg(c.desc, c.bar_id, c.buf, c.coord[0], c.coord[1], c.coord[2]);
      if (copy == NUM_COPIES / 2 && is_root) {
        const copy_t &m = copies[MCAST_INDEX];
        vx_dxa_issue_2d_multicast_wg(m.desc, m.bar_id, m.buf, m.coord[0], m.coord[1], group_mask);
      }
    }

    for (uint32_t b = 0; b < NUM_BUFFERS; ++b) {
      vortex::barrier bar(b);
      bar.arrive_and_wait();
      float *out = dst + ((cta * arg->num_rounds + round) * NUM_BUFFERS + b) * BUF_ELEMS;
      for (uint32_t i = tid; i < BUF_ELEMS; i += nthreads) {
        out[i] = shmem[b * BUF_ELEMS + i];
      }
    }
  }
}
