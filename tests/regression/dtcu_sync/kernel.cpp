#include "common.h"
#include <vx_spawn2.h>
#include <vx_dtensor.h>
#include <vx_intrinsics.h>

// One kernel per mode. With all modes in one kernel the compiler turned the choice of the
// mode into a switch, and its divergence pass then left every branch of the kernel without
// split and join: all threads of a warp followed one of them.

static inline uint32_t amo_read(const uint32_t* p) {
  return __atomic_fetch_or((uint32_t*)p, 0u, __ATOMIC_ACQUIRE);
}

static inline void start(uint32_t engine, uint64_t desc) {
  if (engine == DTCU_ENGINE_CLUSTER) {
    while (0 == dtensor_cluster_start(desc))
      ;
  } else {
    while (0 == dtensor_socket_start(desc))
      ;
  }
}

static inline bool wait_done(uint64_t desc, uint32_t limit) {
  for (uint32_t i = 0; i < limit; ++i)
    if (dtensor_check(desc))
      return true;
  return false;
}

static inline void linger() { // stay in the warp slot until every CTA of the grid has been placed
  for (uint32_t i = 0; i < 2000; ++i)
    __asm__ volatile("nop");
}

// Stores to lines that are in no cache, every thread its own line. They keep the fills
// of L2 busy, so requests wait in front of it.
static void store_pressure(const kernel_arg_t* arg, sync_ctl_t* ctl, uint32_t slot, uint32_t tid) {
  uint32_t* base = (uint32_t*)(uintptr_t)(arg->noise_addr + uint64_t(slot) * arg->noise_lines * VX_CFG_NUM_THREADS * 64);
  for (uint32_t i = 0; i < arg->noise_lines; ++i) {
    base[(uint64_t(i) * VX_CFG_NUM_THREADS + tid) * 16] = i + tid;
    if ((i & 7) == 7 && amo_read(&ctl->stop))
      break;
  }
}

// ORDER. One core submits to its socket engine. Core 0 observes: it polls the flag and
// then reads the last rows of D with plain loads; it has never touched D, so the loads go
// to L2. The warps of all remaining cores (and -N warps of the submitting core) store to
// cold lines.
__kernel void order_k(kernel_arg_t* __UNIFORM__ arg) {
  sync_ctl_t* ctl = (sync_ctl_t*)(uintptr_t)arg->ctl_addr;
  const uint32_t core = (uint32_t)vx_core_id();
  const uint32_t tid  = (uint32_t)vx_thread_id();
  const uint32_t wid  = (uint32_t)vx_warp_id();
  const uint32_t nw   = (uint32_t)vx_num_warps();
  const uint32_t cta  = core * nw + wid;

  if (core != 0 && core != arg->submit_core) {
    if (wid < arg->noise)
      store_pressure(arg, ctl, cta, tid);
    else
      linger();
    return;
  }
  if (core == arg->submit_core && wid != 0) {
    // threads 0..7 stay out of it: request lane 0 of the dcache is left to the D port
    if (wid <= arg->own_noise && tid >= 8)
      store_pressure(arg, ctl, cta, tid);
    else
      linger();
    return;
  }
  if (wid != 0 || tid != 0) {
    linger();
    return;
  }
  __atomic_fetch_or(&ctl->where[cta], core + 1u, __ATOMIC_RELEASE);

  const uint32_t* D = (const uint32_t*)(uintptr_t)arg->D_addr;
  const uint32_t words = arg->M * arg->N;
  for (uint32_t r = 0; r < arg->rounds; ++r) {
    const uint64_t desc = arg->desc_addr + uint64_t(r) * sizeof(dtensor_desc_t);
    if (core == arg->submit_core) {
      start(arg->engine, desc);
      // the observer says when it has read this round's D
      for (uint32_t i = 0; i < arg->spin_limit && amo_read(&ctl->observers[r]) == 0; ++i)
        for (uint32_t j = 0; j < 64; ++j)
          __asm__ volatile("nop");
    } else {
      uint32_t* w = (uint32_t*)(uintptr_t)arg->wit_addr + uint64_t(r) * SYNC_WITNESS;
      const int n = (int)arg->N;
      const uint32_t* last = D + uint64_t(r + 1) * words - n; // first word of the last row
      if (wait_done(desc, arg->spin_limit)) {
        // the rows stored last, newest first
        uint32_t v0 = last[0], v1 = last[-n], v2 = last[-2 * n], v3 = last[-3 * n];
        uint32_t v4 = last[-4 * n], v5 = last[-5 * n], v6 = last[-6 * n], v7 = last[-7 * n];
        uint32_t v8 = last[-8 * n], v9 = last[-9 * n], va = last[-10 * n], vb = last[-11 * n];
        uint32_t vc = last[-12 * n], vd = last[-13 * n], ve = last[-14 * n], vf = last[-15 * n];
        w[0] = v0; w[1] = v1; w[2] = v2; w[3] = v3; w[4] = v4; w[5] = v5; w[6] = v6; w[7] = v7;
        w[8] = v8; w[9] = v9; w[10] = va; w[11] = vb; w[12] = vc; w[13] = vd; w[14] = ve; w[15] = vf;
        __atomic_fetch_add(&ctl->seen[0], 1u, __ATOMIC_RELAXED);
      } else {
        __atomic_fetch_add(&ctl->gave_up, 1u, __ATOMIC_RELAXED);
      }
      __atomic_fetch_add(&ctl->observers[r], 1u, __ATOMIC_ACQ_REL);
    }
  }
  if (core == arg->submit_core)
    __atomic_fetch_or(&ctl->stop, 1u, __ATOMIC_RELEASE);
}

// STORM. Thread 0 of the first CTA of core 0 submits; every thread of every CTA polls.
__kernel void storm_k(kernel_arg_t* __UNIFORM__ arg) {
  sync_ctl_t* ctl = (sync_ctl_t*)(uintptr_t)arg->ctl_addr;
  const uint32_t cta = (uint32_t)vx_core_id() * (uint32_t)vx_num_warps() + (uint32_t)vx_warp_id();
  const uint32_t tid = (uint32_t)vx_thread_id();
  for (uint32_t r = 0; r < arg->rounds; ++r) {
    const uint64_t desc = arg->desc_addr + uint64_t(r) * sizeof(dtensor_desc_t);
    if (cta == 0 && tid == 0)
      start(arg->engine, desc);
    if (wait_done(desc, arg->spin_limit))
      __atomic_fetch_add(&ctl->seen[cta], 1u, __ATOMIC_RELAXED);
    else
      __atomic_fetch_add(&ctl->gave_up, 1u, __ATOMIC_RELAXED);
  }
}

// MIX. Thread 0 of the first CTA submits all descriptors as fast as the queues take them
// and waits for them. All other threads add 1 to one word in each of their own lines:
// the load misses in every cache and the store waits behind it in the dcache, while the
// engines use the same cache banks, request lanes and response paths.
__kernel void mix_k(kernel_arg_t* __UNIFORM__ arg) {
  sync_ctl_t* ctl = (sync_ctl_t*)(uintptr_t)arg->ctl_addr;
  const uint32_t cta = (uint32_t)vx_core_id() * (uint32_t)vx_num_warps() + (uint32_t)vx_warp_id();
  const uint32_t tid = (uint32_t)vx_thread_id();
  if (cta == 0 && tid == 0) {
    for (uint32_t r = 0; r < arg->rounds; ++r)
      start((arg->both && (r & 1)) ? (arg->engine ^ 1u) : arg->engine, arg->desc_addr + uint64_t(r) * sizeof(dtensor_desc_t));
    for (uint32_t r = 0; r < arg->rounds; ++r)
      if (!wait_done(arg->desc_addr + uint64_t(r) * sizeof(dtensor_desc_t), arg->spin_limit))
        __atomic_fetch_add(&ctl->gave_up, 1u, __ATOMIC_RELAXED);
  } else {
    volatile uint32_t* base = (volatile uint32_t*)(uintptr_t)(arg->noise_addr + uint64_t(cta) * arg->noise_lines * VX_CFG_NUM_THREADS * 64);
    for (uint32_t i = 0; i < arg->noise_lines; ++i)
      base[(uint64_t(i) * VX_CFG_NUM_THREADS + tid) * 16] += 1;
  }
}
