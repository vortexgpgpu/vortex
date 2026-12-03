#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// Retry bound for the local-memory LR/SC loop. High enough that genuine
// contention between the harts of a group always resolves, low enough that a
// store-conditional which never succeeds fails the case instead of hanging it.
static const uint32_t LRSC_MAX_RETRIES = 4096;

// All harts contend on a single shared word. Each test exercises a
// different RVA primitive; the host validates the closed-form expected
// final value against the post-run shared word, plus per-hart "observed
// old value" / "iterations completed" counters where applicable.

typedef void (*PFN_Kernel)(kernel_arg_t* __UNIFORM__ arg);

// Globally-unique hart id (mhartid): (cid * NUM_WARPS + wid) * NUM_THREADS
// + tid, matching the LLC reservation table's make_hart_id.
static inline uint32_t hart_id() {
  return (uint32_t)vx_hart_id();
}

// 1) AMOADD hammer.
//   each hart does N amoadd.w +1 → final = num_harts * iters.
void kernel_amoadd(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (int32_t*)arg->shared_addr;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    __atomic_fetch_add(shared, 1, __ATOMIC_SEQ_CST);
  }
}

// 2) AMOOR hammer.
//   each hart sets its own bit (mod 32). After all harts, every used
//   bit is set; verify final == ((1 << min(num_harts,32)) - 1) for ≤32
//   harts. With more harts, multiple harts share bits; final is just
//   any value with all those bits set (they're idempotent).
void kernel_amoor(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (uint32_t*)arg->shared_addr;
  uint32_t bit = 1u << (hart_id() & 31);
  for (uint32_t i = 0; i < arg->iters; ++i) {
    __atomic_fetch_or(shared, bit, __ATOMIC_SEQ_CST);
  }
}

// 3) AMOAND hammer.
//   start with all bits set; each hart clears its own bit (mod 32).
//   For num_harts ≥ 32, final = 0; for fewer, final = ~mask of cleared bits.
void kernel_amoand(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (uint32_t*)arg->shared_addr;
  uint32_t bit = ~(1u << (hart_id() & 31));
  for (uint32_t i = 0; i < arg->iters; ++i) {
    __atomic_fetch_and(shared, bit, __ATOMIC_SEQ_CST);
  }
}

// 4) AMOXOR hammer.
//   each hart XORs its bit twice (per iter). Net effect per iter = 0,
//   so final = initial value. Tests that XOR commit + return is sane
//   under contention even if final is invariant.
void kernel_amoxor(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (uint32_t*)arg->shared_addr;
  uint32_t bit = 1u << (hart_id() & 31);
  for (uint32_t i = 0; i < arg->iters; ++i) {
    __atomic_fetch_xor(shared, bit, __ATOMIC_SEQ_CST);
    __atomic_fetch_xor(shared, bit, __ATOMIC_SEQ_CST);
  }
}

// 5) AMOMAX hammer (signed).
//   each hart amomax.w with its hart_id. Final = num_harts - 1.
void kernel_amomax(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (int32_t*)arg->shared_addr;
  int32_t hid = (int32_t)hart_id();
  for (uint32_t i = 0; i < arg->iters; ++i) {
    int32_t expected = __atomic_load_n(shared, __ATOMIC_SEQ_CST);
    int32_t prev;
    asm volatile ("amomax.w %0, %2, (%1)"
                  : "=r"(prev)
                  : "r"(shared), "r"(hid)
                  : "memory");
    (void)expected; (void)prev;
  }
}

// 6) AMOMINU hammer (unsigned).
//   start with shared = 0xFFFFFFFF; each hart amominu.w with its hart_id.
//   Final = 0 (lowest hart_id wins).
void kernel_amominu(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (uint32_t*)arg->shared_addr;
  uint32_t hid = hart_id();
  for (uint32_t i = 0; i < arg->iters; ++i) {
    uint32_t prev;
    asm volatile ("amominu.w %0, %2, (%1)"
                  : "=r"(prev)
                  : "r"(shared), "r"(hid)
                  : "memory");
    (void)prev;
  }
}

// 7) AMOSWAP exchange.
//   each hart swaps in its hart_id repeatedly. The host accepts any
//   final value that is a valid hart_id. Per-hart buffer captures each
//   hart's last observed-old value to verify it's a previously-written
//   hart_id (not garbage).
void kernel_amoswap(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (uint32_t*)arg->shared_addr;
  auto observed = (uint32_t*)arg->per_hart_addr;
  uint32_t hid = hart_id();
  uint32_t last_old = hid;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    last_old = __atomic_exchange_n(shared, hid, __ATOMIC_SEQ_CST);
  }
  observed[hid] = last_old;
}

// 8) LR/SC counter (lock-free CAS-style increment).
//   each hart increments shared by 1 via LR/SC retry. Final =
//   num_harts * iters. Per-hart buffer captures retry count.
void kernel_lrsc_counter(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (int32_t*)arg->shared_addr;
  auto retries = (uint32_t*)arg->per_hart_addr;
  uint32_t hid = hart_id();
  uint32_t r = 0;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    int32_t old, sc_fail;
    do {
      asm volatile ("lr.w %0, (%1)"
                    : "=r"(old)
                    : "r"(shared)
                    : "memory");
      int32_t newv = old + 1;
      asm volatile ("sc.w %0, %2, (%1)"
                    : "=r"(sc_fail)
                    : "r"(shared), "r"(newv)
                    : "memory");
      if (sc_fail) ++r;
    } while (sc_fail);
  }
  retries[hid] = r;
}

// 8) AMOADD.W.AQRL hammer.
//   Same closed-form as kernel_amoadd, but the AMO carries the
//   acquire+release ordering bits. SimX is sequentially consistent,
//   so the result must be identical to the plain variant — this test
//   verifies the .aqrl encoding decodes correctly and that the bank
//   commits the RMW the same way it does for plain AMOADD.
//   Final = num_harts * iters.
void kernel_amoadd_aqrl(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (int32_t*)arg->shared_addr;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    int32_t one = 1;
    int32_t prev;
    asm volatile ("amoadd.w.aqrl %0, %2, (%1)"
                  : "=r"(prev)
                  : "r"(shared), "r"(one)
                  : "memory");
    (void)prev;
  }
}

// 9) LR.W.AQ / SC.W.RL counter (canonical acquire/release idiom).
//   Same lock-free CAS retry as kernel_lrsc_counter, but with the
//   acquire bit on LR and the release bit on SC. Functionally
//   equivalent under SimX's SC ordering; verifies the .aq/.rl
//   encoding paths through decode and the bank.
//   Final = num_harts * iters.
void kernel_lrsc_counter_aqrl(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (int32_t*)arg->shared_addr;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    int32_t old, sc_fail;
    do {
      asm volatile ("lr.w.aq %0, (%1)"
                    : "=r"(old)
                    : "r"(shared)
                    : "memory");
      int32_t newv = old + 1;
      asm volatile ("sc.w.rl %0, %2, (%1)"
                    : "=r"(sc_fail)
                    : "r"(shared), "r"(newv)
                    : "memory");
    } while (sc_fail);
  }
}

// 10) Atomic reduction.
//   Every hart reads one element from per_hart[] and atomicAdds it
//   into the single global accumulator at shared_addr. Final =
//   sum_{h=0..n-1} per_hart[h]. With per_hart[h] = h+1 (set by host),
//   final = n*(n+1)/2.
void kernel_atomic_reduction(kernel_arg_t* __UNIFORM__ arg) {
  auto shared = (int32_t*)arg->shared_addr;
  auto in     = (int32_t*)arg->per_hart_addr;
  uint32_t hid = hart_id();
  __atomic_fetch_add(shared, in[hid], __ATOMIC_SEQ_CST);
}

// 11) Atomic critical section (spinlock).
//   Uses amoswap.w to atomically swap 1 in and read back the prior value;
//   success when prior was 0. Release via amoswap.w with 0.
//
//   IMPORTANT — SIMD-lockstep gate: this pattern deadlocks within a
//   warp on architectures with strict warp-lockstep execution (Vortex,
//   pre-Volta CUDA): one thread acquires the lock and diverges into
//   the critical section, but the IPDOM stack stalls it until the
//   other threads in the warp leave the else-branch spin loop — which
//   they can't, because that requires the holder to release.
//   The workaround is to serialize at warp granularity: only one thread per warp
//   participates in the lock dance. Inter-warp contention still
//   exercises the AMO bank fully.
//   Final counter = num_active_harts * iters, where num_active_harts =
//   num_cores * num_warps (one thread per warp).
void kernel_atomic_critical(kernel_arg_t* __UNIFORM__ arg) {
  if (vx_thread_id() != 0) return;
  auto counter = (int32_t*)arg->shared_addr;
  auto lock    = (int32_t*)arg->per_hart_addr;  // [0] is the lock
  for (uint32_t i = 0; i < arg->iters; ++i) {
    // Acquire: amoswap.w with 1; succeeds when prior == 0.
    int32_t prev;
    do {
      asm volatile ("amoswap.w %0, %2, (%1)"
                    : "=r"(prev)
                    : "r"(lock), "r"(1)
                    : "memory");
    } while (prev != 0);

    // Critical section: non-atomic increment.
    int32_t v = *counter;
    *counter = v + 1;

    // Release: amoswap.w with 0 (atomicExch in CUDA).
    int32_t zero = 0, unused;
    asm volatile ("amoswap.w %0, %2, (%1)"
                  : "=r"(unused)
                  : "r"(lock), "r"(zero)
                  : "memory");
    (void)unused;
  }
}

// (LR/SC mutex omitted: a spin-lock acquire deadlocks under Vortex's
// SIMD-lockstep semantics. Same issue as kernel_atomic_critical but
// using LR/SC instead of amoswap; the warp-gated workaround used in
// kernel_atomic_critical is also the right way to write it.)

// 12) Issuer self-consistency.
//   Each hart operates on its OWN private word (no cross-hart sharing):
//   a plain load (which caches the line), an atomic +1, then a plain
//   load that MUST observe the increment — RISC-V same-hart program
//   order requires a hart to see its own prior atomic. The observed
//   value is recorded for the host. Fails when a non-LLC cache leaves
//   the issuer's cached copy un-invalidated after the AMO (the post-AMO
//   load then hits the stale line). Final per_hart[hid] == 1.
void kernel_self_consistency(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t hid = hart_id();
  // Each hart owns a private 64B cache line (no false sharing): shared + hid*64.
  volatile uint32_t* p = (volatile uint32_t*)((uint8_t*)arg->shared_addr + (size_t)hid * 64);
  uint32_t* per_hart = (uint32_t*)arg->per_hart_addr;
  (void)*p;  // plain load: bring this hart's line into the L1
  __atomic_fetch_add((uint32_t*)p, 1u, __ATOMIC_SEQ_CST);
  per_hart[hid] = *p;  // plain load after the AMO: must observe the +1
}

// 13) LMEM AMOADD hammer.
//   The same contention as test 0, moved onto local memory so the
//   read-modify-write is resolved by the LMEM banks instead of the dcache.
//   Local memory is per-workgroup and the host cannot read it, so each group's
//   leader publishes its group's final count into its own slot of the per-hart
//   buffer. Every hart contributes `iters` increments to exactly one group, so
//   the published values sum to num_harts * iters however the groups are
//   shaped -- a closed form that does not depend on the launch geometry.
void kernel_amoadd_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto lmem     = (int32_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();

  if (threadIdx.x == 0) {
    *lmem = 0;
  }
  __syncthreads();

  for (uint32_t i = 0; i < arg->iters; ++i) {
    __atomic_fetch_add(lmem, 1, __ATOMIC_SEQ_CST);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    per_hart[hid] = (uint32_t)*lmem;
  }
}

// 14) LMEM LR/SC counter.
//   The lock-free retry of test 7, moved onto local memory so the reservation
//   is resolved by the LMEM banks. Each group's leader publishes its group's
//   final count, so the published values sum to num_harts * iters whatever the
//   launch geometry -- the same closed form test 13 uses.
//
//   The retry is bounded. A store-conditional that never reports success would
//   otherwise spin forever, and a test that hangs reports nothing; with the
//   bound, the published total comes up short and the case fails.
void kernel_lrsc_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto lmem     = (int32_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  // Slot 1 (byte offset 4) sits in the upper lane of a 64-bit hart's lmem
  // bank word, so the contended loop exercises the sub-word LR/SC datapath
  // and the SC-outcome lane; on a 32-bit hart it is an ordinary word.
  auto counter  = &lmem[1];

  if (threadIdx.x == 0) {
    *counter = 0;
  }
  __syncthreads();

  for (uint32_t i = 0; i < arg->iters; ++i) {
    int32_t old, sc_fail;
    uint32_t guard = 0;
    do {
      asm volatile ("lr.w %0, (%1)"
                    : "=r"(old)
                    : "r"(counter)
                    : "memory");
      int32_t newv = old + 1;
      asm volatile ("sc.w %0, %2, (%1)"
                    : "=r"(sc_fail)
                    : "r"(counter), "r"(newv)
                    : "memory");
      ++guard;
    } while (sc_fail && guard < LRSC_MAX_RETRIES);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    per_hart[hid] = (uint32_t)*counter;
  }
}

// 15) LMEM AMO op sweep.
//   Every hart of a group applies swap, and, or, xor, min, max, minu and maxu
//   to one local-memory word per operation, all harts on the same words, so
//   the LMEM banks serialize every operation. The leader then rebuilds each
//   final word from the group's contributions, checks that the swapped-out
//   values and the final word sum to the initial word plus every value swapped
//   in, and publishes its mismatch count with the group marker.
#define AMO_LMEM(op, addr, val) ({                              \
    uint32_t _old;                                              \
    asm volatile (op " %0, %2, (%1)"                            \
                  : "=r"(_old) : "r"(addr), "r"(val) : "memory"); \
    _old; })

static inline uint32_t amo_ops_value(uint32_t t) {
  return t * 0x9E3779B1u + 0x01234567u;
}

void kernel_amo_ops_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto lmem     = (uint32_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  const uint32_t t   = threadIdx.x;
  const uint32_t n   = blockDim.x;
  // 0 swap, 1 and, 2 or, 3 xor, 4 min, 5 max, 6 minu, 7 maxu, then each
  // hart's swapped-out value
  auto olds = &lmem[8];

  if (t == 0) {
    lmem[0] = AMO_OPS_SWAP_INIT;
    lmem[1] = ~0u;
    lmem[2] = 0;
    lmem[3] = 0;
    lmem[4] = 0x7fffffffu;
    lmem[5] = 0x80000000u;
    lmem[6] = ~0u;
    lmem[7] = 0;
  }
  __syncthreads();

  uint32_t v   = amo_ops_value(t);
  uint32_t bit = 1u << (t % 32);
  olds[t] = AMO_LMEM("amoswap.w", &lmem[0], v);
  AMO_LMEM("amoand.w",  &lmem[1], ~bit);
  AMO_LMEM("amoor.w",   &lmem[2], bit);
  AMO_LMEM("amoxor.w",  &lmem[3], v);
  AMO_LMEM("amomin.w",  &lmem[4], v);
  AMO_LMEM("amomax.w",  &lmem[5], v);
  AMO_LMEM("amominu.w", &lmem[6], v);
  AMO_LMEM("amomaxu.w", &lmem[7], v);
  __syncthreads();

  uint32_t mismatches = 0;
  if (t == 0) {
    uint32_t and_e = ~0u, or_e = 0, xor_e = 0, minu_e = ~0u, maxu_e = 0, sum_in = 0, sum_out = 0;
    int32_t min_e = 0x7fffffff, max_e = (int32_t)0x80000000u;
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t vi = amo_ops_value(i);
      and_e &= ~(1u << (i % 32));
      or_e  |= 1u << (i % 32);
      xor_e ^= vi;
      min_e  = ((int32_t)vi < min_e) ? (int32_t)vi : min_e;
      max_e  = ((int32_t)vi > max_e) ? (int32_t)vi : max_e;
      minu_e = (vi < minu_e) ? vi : minu_e;
      maxu_e = (vi > maxu_e) ? vi : maxu_e;
      sum_in  += vi;
      sum_out += olds[i];
    }
    mismatches += (sum_out + lmem[0]) != (AMO_OPS_SWAP_INIT + sum_in);
    mismatches += lmem[1] != and_e;
    mismatches += lmem[2] != or_e;
    mismatches += lmem[3] != xor_e;
    mismatches += (int32_t)lmem[4] != min_e;
    mismatches += (int32_t)lmem[5] != max_e;
    mismatches += lmem[6] != minu_e;
    mismatches += lmem[7] != maxu_e;
  }
  per_hart[hid] = mismatches + ((t == 0) ? CAS_LMEM_GROUP_MARK : 0);
}

#if VX_CFG_EXT_ZACAS_ENABLED
// 16) Native compare-and-swap contention.
//   Every hart races to claim each slot of a ladder with its own id, so for
//   slot i exactly one hart sees the empty value and swaps, and the others see
//   that winner's id. Each hart records how many slots it won.
//
//   The point is the per-hart return value, not just the final memory: a
//   compare-and-swap that returned the wrong old word would still leave the
//   ladder looking plausible while every loser believed it had won. The host
//   checks that the wins across harts sum to exactly the number of slots.
void kernel_cas_ladder(kernel_arg_t* __UNIFORM__ arg) {
  auto shared   = (uint32_t*)arg->shared_addr;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  const uint32_t claim = hid + 1;   // 0 is the unclaimed marker
  uint32_t wins = 0;

  const uint32_t slots = (arg->iters < CAS_LADDER_SLOTS)
                       ? arg->iters : CAS_LADDER_SLOTS;
  for (uint32_t i = 0; i < slots; ++i) {
    uint32_t expected = 0;
    // Returns true only for the hart whose swap actually landed; `expected`
    // is updated with the observed word either way.
    if (__atomic_compare_exchange_n(&shared[i], &expected, claim, 0,
                                    __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
      ++wins;
    }
  }
  per_hart[hid] = wins;
}

// 17) LMEM compare-and-swap ladder.
//   The cas_ladder race moved onto local memory, so the swap and the old word
//   it returns come from the LMEM banks. Each group races for its own ladder
//   and exactly one of its harts wins each slot, so the win counts sum to
//   groups * slots. The host cannot read local memory or the launch shape, so
//   the group count rides with each leader's publish as a marker well above
//   any possible win count -- the same closed-form idea as tests 13/14.
void kernel_cas_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto lmem     = (uint32_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  const uint32_t claim = hid + 1;   // 0 is the unclaimed marker

  const uint32_t slots = (arg->iters < CAS_LMEM_SLOTS)
                       ? arg->iters : CAS_LMEM_SLOTS;
  if (threadIdx.x == 0) {
    for (uint32_t i = 0; i < slots; ++i) {
      lmem[i] = 0;
    }
  }
  __syncthreads();

  uint32_t wins = 0;
  for (uint32_t i = 0; i < slots; ++i) {
    uint32_t expected = 0;
    if (__atomic_compare_exchange_n(&lmem[i], &expected, claim, 0,
                                    __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
      ++wins;
    }
  }
  per_hart[hid] = wins + ((threadIdx.x == 0) ? CAS_LMEM_GROUP_MARK : 0);
}

// 18) Compare-and-swap increment on global memory.
//   The classic lock-free counter: read, then swap in read+1 until no other hart
//   intervened. Unlike the ladders, every swap after the first compares against
//   a nonzero word the hart observed, and the counter starts from a nonzero
//   base, so a comparand that does not reach the memory side is caught: the
//   swap would then compare against the wrong word and the count would fall
//   short of base + harts * iters.
void kernel_cas_counter(kernel_arg_t* __UNIFORM__ arg) {
  auto counter = (uint32_t*)arg->shared_addr;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    uint32_t expected = __atomic_load_n(counter, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(counter, &expected, expected + 1, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
    }
  }
}

// 19) Compare-and-swap increment on local memory.
//   Test 17 on a group's local-memory word, so the LMEM banks resolve the swap.
//   Each group's leader publishes how far its counter moved past the base, and
//   the published counts sum to harts * iters whatever the launch shape.
void kernel_cas_counter_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto counter  = (uint32_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  if (threadIdx.x == 0) {
    *counter = CAS_COUNTER_BASE;
  }
  __syncthreads();

  for (uint32_t i = 0; i < arg->iters; ++i) {
    uint32_t expected = __atomic_load_n(counter, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(counter, &expected, expected + 1, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    per_hart[hart_id()] = *counter - CAS_COUNTER_BASE;
  }
}
#endif


// Scattered atomics: each hart adds into a line of a region larger than the
// dcache, most of them missing.
void kernel_amoadd_scatter(kernel_arg_t* __UNIFORM__ arg) {
  auto lines = (uint32_t*)(arg->shared_addr + (uint64_t)arg->num_harts * 64);
  const uint32_t hid = hart_id();
  for (uint32_t i = 0; i < arg->iters; ++i) {
    __atomic_fetch_add(&lines[amo_scatter_line(hid, i, arg->num_harts) * 16], 1u,
                       __ATOMIC_RELAXED);
  }
}

// Atomics bursting into cold lines: each group of AMO_BURST_HARTS harts adds
// into one line per iteration, each hart its own word. The atomics that miss
// wait in the line's MSHR entry and replay back to back on its fill, each a
// store-bearing atomic to a distinct word, while other groups' fills arrive
// between them: a stream into the LLC's writeback queue that its drain has to
// keep up with.
void kernel_amo_line_burst(kernel_arg_t* __UNIFORM__ arg) {
  auto lines = (uint32_t*)(arg->shared_addr + (uint64_t)arg->num_harts * 64);
  const uint32_t hid = hart_id();
  for (uint32_t i = 0; i < arg->iters; ++i) {
    __atomic_fetch_add(&lines[amo_burst_line(i, hid / AMO_BURST_HARTS) * 16 + (hid % AMO_BURST_HARTS)],
                       1u, __ATOMIC_RELAXED);
  }
}


// Misaligned atomics trap precisely: store/AMO address misaligned (6), load
// address misaligned (4) for LR, mepc the atomic, mtval 0 (read-only zero).
// No instruction after the atomic runs before the handler: the handler
// records mcause in t1, mepc ^ mtval in t2 and the count of the instruction
// following the atomic in t6, and returns to mepc + 4, so that instruction
// runs exactly once, after it. A misaligned atomic writes no rd, and none of
// its lanes from the LSU packet holding its first misaligned lane on performs;
// lanes of earlier packets have gone to memory.
extern "C" void amo_misaligned_handler();
asm (".align 4\n"
     "amo_misaligned_handler:\n"
     "  csrr t0, mepc\n"
     "  csrr t2, mtval\n"
     "  xor  t2, t2, t0\n"
     "  csrr t1, mcause\n"
     "  mv   t6, t5\n"
     "  addi t0, t0, 4\n"
     "  csrw mepc, t0\n"
     "  mret\n");

// epc_ok: a trap's mepc is this atomic and its mtval is 0; precise: the
// instruction after the atomic ran once, and not before the trap
#define AMO_MIS_TRY(insn, cause, epc_ok, precise, ...)                        \
  do {                                                                        \
    register uintptr_t _c asm("t1") = 0;                                      \
    register uintptr_t _v asm("t2") = 0;                                      \
    register uintptr_t _p asm("t4") = 0;                                      \
    register uintptr_t _n asm("t5") = 0;                                      \
    register uintptr_t _s asm("t6") = 0;                                      \
    asm volatile ("la t4, 1f\n1: " insn "\n  addi t5, t5, 1\n"                 \
                  : "+r"(_c), "+r"(_v), "+r"(_p), "+r"(_n), "+r"(_s),          \
                    ##__VA_ARGS__);                                           \
    cause   = (uint32_t)_c;                                                   \
    epc_ok  = (_c == 0) || (_v == _p);                                        \
    precise = precise && (_n == 1) && (_s == 0);                              \
  } while (0)

void kernel_amo_misaligned(kernel_arg_t* __UNIFORM__ arg) {
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid  = hart_id();
  const uint32_t lane = hid % VX_CFG_NUM_THREADS;
  const uintptr_t base = (uintptr_t)arg->shared_addr + hid * AMO_MIS_BYTES;
  uintptr_t saved_mtvec;
  // mtvec is one per core and a block fills its core: every warp reads the
  // old value before any installs the handler, and restores it only once all
  // have trapped.
  asm volatile ("csrr %0, mtvec" : "=r"(saved_mtvec));
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(&amo_misaligned_handler));

  uint32_t ca = 0, cb = 0, cc = 0, cd = 0, cf = 0, cg = 0, ch = 0, cj = 0;
  bool ok = false, precise = true;
  uint32_t flags = 0;
  {
    register uintptr_t a asm("a4") = base + 2;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", ca, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 1u : 0u;
  }
  {
    register uintptr_t a asm("a4") = base + 5;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    AMO_MIS_TRY("lr.w a2, (a4)", cb, ok, precise, "+r"(rd) : "r"(a) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 2u : 0u;
  }
  {
    register uintptr_t a asm("a4") = base + 6;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 9;
    AMO_MIS_TRY("sc.w a2, a5, (a4)", cc, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 4u : 0u;
  }
#if VX_CFG_EXT_ZACAS_ENABLED
  {
    register uintptr_t a asm("a4") = base + 10;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 9;
    AMO_MIS_TRY(".insn r 0x2f, 2, 0x14, a2, a4, a5", cd, ok, precise, "+r"(rd) // amocas.w
                : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 8u : 0u;
  }
#else
  flags |= 8u;
#endif
  {
    // lane 1 alone misaligned: the whole warp traps, and lane 1's packet and
    // every later one perform nothing (word 4)
    register uintptr_t a asm("a4") = base + ((lane == 1) ? 18 : 16);
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", cf, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 16u : 0u;
  }
  {
    // aligned: performs (word 3) and does not trap
    register uintptr_t a asm("a4") = base + 12;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", cg, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == amo_mis_word(hid, 3)) ? 32u : 0u;
  }
  {
    // the misaligned lane opens the warp's second LSU packet: the first
    // packet's lanes perform (word 5), the rest do not (a warp of one packet
    // has no misaligned lane here)
    register uintptr_t a asm("a4") = base + ((lane == VX_CFG_NUM_LSU_LANES) ? 22 : 20);
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", ch, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    const bool done = (lane < VX_CFG_NUM_LSU_LANES);
    flags |= (ok && rd == (done ? amo_mis_word(hid, 5) : AMO_MIS_RD)) ? 64u : 0u;
  }
  {
    // the misaligned lane opens the warp's second SIMD slice: the first
    // slice's lanes perform (word 8), the rest do not (a warp of one slice
    // has no misaligned lane here)
    register uintptr_t a asm("a4") = base + ((lane == VX_CFG_SIMD_WIDTH) ? 34 : 32);
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", cj, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    const bool done = (lane < VX_CFG_SIMD_WIDTH);
    flags |= (ok && rd == (done ? amo_mis_word(hid, 8) : AMO_MIS_RD)) ? 128u : 0u;
  }
  flags |= precise ? 256u : 0u;
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(saved_mtvec));
  // causes in 4-bit fields: amoadd, lr, sc, amocas, lane 1, aligned, packet,
  // slice; the checks in the hart's last word
  per_hart[hid] = (ca & 15) | ((cb & 15) << 4) | ((cc & 15) << 8) | ((cd & 15) << 12)
                | ((cf & 15) << 16) | ((cg & 15) << 20) | ((ch & 15) << 24) | ((cj & 15) << 28);
  ((volatile uint32_t*)base)[AMO_MIS_BYTES / 4 - 1] = flags;
}

// 20) LR/SC reservations are per hart (16 without Zacas).
//   In every warp, thread 0 reserves its warp's word with an LR. Then every
//   other thread of the warp issues an SC to that word without ever having
//   reserved it: each must fail and leave the word alone. Thread 0's own SC
//   follows; it may succeed or (spuriously) fail, but its outcome must match
//   the word. Every thread records its SC result, thread 0 also the word.
//   Run on global memory (the LLC resolves it) and on local memory.
static void lrsc_hart_isolation(volatile int32_t *word, uint32_t *out_sc,
                                uint32_t *out_word) {
  const uint32_t tid = vx_thread_id();
  const int32_t mark = (int32_t)(LRSC_ISO_MARK + tid);
  if (tid == 0) {
    int32_t old;
    asm volatile("lr.w %0, (%1)" : "=r"(old) : "r"(word) : "memory");
    (void)old;
  }
  vx_fence(); // the reservation is in place before any SC issues
  int32_t sc_fail = 0;
  if (tid != 0) {
    asm volatile("sc.w %0, %2, (%1)" : "=r"(sc_fail) : "r"(word), "r"(mark) : "memory");
  }
  vx_fence();
  if (tid == 0) {
    asm volatile("sc.w %0, %2, (%1)" : "=r"(sc_fail) : "r"(word), "r"(mark) : "memory");
  }
  vx_fence();
  *out_sc = (uint32_t)sc_fail;
  if (tid == 0) {
    *out_word = (uint32_t)*word;
  }
}

void kernel_lrsc_hart_isolation(kernel_arg_t *__UNIFORM__ arg) {
  const uint32_t hid = hart_id();
  const uint32_t warp = hid - vx_thread_id(); // the warp's first hart id
  auto shared = (int32_t *)arg->shared_addr;
  auto per_hart = (uint32_t *)arg->per_hart_addr;
  // One 64-byte line per warp; the result word sits after all of them.
  lrsc_hart_isolation(&shared[warp * 16], &per_hart[hid],
                      (uint32_t *)&shared[warp * 16 + 1]);
}

void kernel_lrsc_hart_isolation_lmem(kernel_arg_t *__UNIFORM__ arg) {
  const uint32_t hid = hart_id();
  const uint32_t tid = vx_thread_id();
  auto lmem = (int32_t *)__local_mem();
  auto shared = (int32_t *)arg->shared_addr;
  auto per_hart = (uint32_t *)arg->per_hart_addr;
  const uint32_t lwarp = threadIdx.x - tid; // the warp's first thread in its group
  if (tid == 0) {
    lmem[lwarp] = 0;
  }
  vx_fence();
  const uint32_t warp = hid - tid;
  lrsc_hart_isolation(&lmem[lwarp], &per_hart[hid],
                      (uint32_t *)&shared[warp * 16 + 1]);
}

static const PFN_Kernel sc_tests[] = {
    kernel_amoadd,            // 0
    kernel_amoor,             // 1
    kernel_amoand,            // 2
    kernel_amoxor,            // 3
    kernel_amomax,            // 4
    kernel_amominu,           // 5
    kernel_amoswap,           // 6
    kernel_lrsc_counter,      // 7
    kernel_amoadd_aqrl,       // 8
    kernel_lrsc_counter_aqrl, // 9
    kernel_atomic_reduction,  // 10  CUDA-style reduction
    kernel_atomic_critical,   // 11  CUDA-style critical section
    kernel_self_consistency,  // 12  issuer self-consistency (load->AMO->load)
    kernel_amoadd_lmem,       // 13  AMOADD on local memory (LMEM banks)
    kernel_lrsc_lmem,         // 14  LR/SC on local memory (LMEM banks)
    kernel_amo_ops_lmem,      // 15  every other AMO op on local memory (LMEM banks)
#if VX_CFG_EXT_ZACAS_ENABLED
    kernel_cas_ladder,       // 16  native compare-and-swap (Zacas amocas)
    kernel_cas_lmem,         // 17  compare-and-swap on local memory (LMEM banks)
    kernel_cas_counter,      // 18  compare-and-swap increment, nonzero comparands
    kernel_cas_counter_lmem, // 19  the same on local memory (LMEM banks)
#endif
    kernel_lrsc_hart_isolation,      // 20 (16 without Zacas)  SC without a reservation fails
    kernel_lrsc_hart_isolation_lmem, // 21 (17 without Zacas)  the same on local memory
    kernel_amoadd_scatter,           // atomics spread over more lines than the dcache holds
    kernel_amo_line_burst,           // atomics to distinct words of cold lines, in bursts
    kernel_amo_misaligned,           // misaligned atomics trap precisely
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  sc_tests[arg->testid](arg);
}
