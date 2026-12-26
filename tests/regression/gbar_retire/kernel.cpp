#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include "common.h"

// A global barrier waits for the core's active warps. Warp 1 arrives without
// waiting and exits while the generation is open: the generation must still need
// the arrival of every remaining warp, and must complete once they have arrived.
//
// The phase is sampled with arrive(), which does not block and may be repeated by
// a warp within a generation, so a lost or early completion is reported instead
// of hanging.

static inline void settle() {
  for (uint32_t i = 0; i < SETTLE_ITERS; ++i) {
    __asm__ volatile ("nop");
  }
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  vortex::gbarrier probe(GBAR_PROBE_ID);
  vortex::gbarrier sync(GBAR_SYNC_ID);

  auto open_ptr  = reinterpret_cast<uint32_t*>(arg->open_addr);
  auto early_ptr = reinterpret_cast<uint32_t*>(arg->early_addr);
  auto done_ptr  = reinterpret_cast<uint32_t*>(arg->done_addr);

  auto cid  = vx_core_id();
  auto tid  = vx_thread_id();
  auto rank = get_sub_group_id();

  __syncthreads();

  if (rank == 1) {
    probe.arrive();
    return;
  }

  // Wait for warp 1 to exit. The active-warps CSR is XLEN bits wide, so its
  // count misses warps past XLEN; warp 1's own bit is always in it.
  while (vx_active_warps() & 2);

  if (rank != 0) {
    // warp 0 has not arrived: the generation stays open
    uint32_t open = probe.arrive();
    settle();
    uint32_t early = probe.arrive();
    if (rank == 2 && tid == 0) {
      open_ptr[cid]  = open;
      early_ptr[cid] = early;
    }
  }

  sync.arrive_and_wait();
  if (rank == 0) {
    probe.arrive();
  }
  settle();
  sync.arrive_and_wait();

  uint32_t done = probe.arrive();
  if (rank == 2 && tid == 0) {
    done_ptr[cid] = done;
  }
}
