#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"
#include <vx_barrier.h>

// Cores added to the first barrier's count: a nonzero value is a count no
// device can complete, which both models must reject.
#ifndef GBAR_EXTRA_CORES
#define GBAR_EXTRA_CORES 0
#endif

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  vortex::gbarrier bar1(1, vx_num_cores() + GBAR_EXTRA_CORES), bar2(2);

  auto cid = vx_core_id();
  auto wid = vx_warp_id();
  auto tid = vx_thread_id();

  auto pre_ptr    = reinterpret_cast<uint32_t*>(arg->pre_addr);
  auto post_ptr   = reinterpret_cast<uint32_t*>(arg->post_addr);
  auto status_ptr = reinterpret_cast<uint32_t*>(arg->status_addr);

  bool leader = (wid == 0 && tid == 0);

  if (leader) {
    pre_ptr[cid] = cid + 1;
  }

  vx_fence();

  uint32_t phase = bar1.arrive();

  uint32_t overlap_work = ((cid + 1) * 0x9e3779b9u) ^ ((wid + 1) * 0x85ebca6bu) ^ (tid + 1);
  for (uint32_t i = 0; i < 1024; ++i) {
    overlap_work = overlap_work * 1664525u + 1013904223u;
    overlap_work ^= (overlap_work >> 13);
  }

  bar1.wait(phase);

  if (leader) {
    uint32_t sum = 0;
    for (uint32_t i = 0; i < arg->num_cores; ++i) {
      sum += pre_ptr[i];
    }
    if (overlap_work == 0xffffffffu) {
      post_ptr[cid] = sum + 1;
    } else {
      post_ptr[cid] = sum;
    }
  }

  vx_fence();

  bar2.arrive_and_wait();

  if (cid == 0 && leader) {
    uint32_t expected = (arg->num_cores * (arg->num_cores + 1)) / 2;
    uint32_t errors = 0;
    for (uint32_t i = 0; i < arg->num_cores; ++i) {
      if (post_ptr[i] != expected) {
        ++errors;
      }
    }
    status_ptr[0] = errors;
  }
}
