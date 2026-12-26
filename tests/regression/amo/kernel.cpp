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

#if AMO64_TESTS
// 64-bit atomic primitives. A 64-bit hart has the .D forms natively; a 32-bit
// hart names even-aligned register pairs ("R"), which the assembler only spells
// for amocas.d, so the read-modify-write forms are emitted as raw encodings
// (funct7 = funct5 << 2).
#if VX_CFG_XLEN == 32
#define AMO64_RMW(name, funct7)                                          \
  static inline uint64_t name(volatile uint64_t* p, uint64_t v) {        \
    uint64_t old;                                                        \
    asm volatile (".insn r 0x2f, 3, " #funct7 ", %0, %1, %2"             \
                  : "=R"(old) : "r"(p), "R"(v) : "memory");              \
    return old;                                                          \
  }
AMO64_RMW(amo64_add,  0x00)
AMO64_RMW(amo64_swap, 0x04)
AMO64_RMW(amo64_xor,  0x10)
AMO64_RMW(amo64_or,   0x20)
AMO64_RMW(amo64_and,  0x30)
AMO64_RMW(amo64_min,  0x40)
AMO64_RMW(amo64_max,  0x50)
AMO64_RMW(amo64_minu, 0x60)
AMO64_RMW(amo64_maxu, 0x70)
#if VX_CFG_EXT_ZACAS_ENABLED
// Returns the old value; the swap landed when it equals `expected`.
static inline uint64_t amo64_cas(volatile uint64_t* p, uint64_t expected, uint64_t v) {
  asm volatile ("amocas.d %0, %2, (%1)"
                : "+R"(expected) : "r"(p), "R"(v) : "memory");
  return expected;
}
#endif
#else
#define AMO64_RMW(name, insn)                                            \
  static inline uint64_t name(volatile uint64_t* p, uint64_t v) {        \
    uint64_t old;                                                        \
    asm volatile (insn " %0, %2, (%1)"                                   \
                  : "=r"(old) : "r"(p), "r"(v) : "memory");              \
    return old;                                                          \
  }
AMO64_RMW(amo64_add,  "amoadd.d")
AMO64_RMW(amo64_swap, "amoswap.d")
AMO64_RMW(amo64_xor,  "amoxor.d")
AMO64_RMW(amo64_or,   "amoor.d")
AMO64_RMW(amo64_and,  "amoand.d")
AMO64_RMW(amo64_min,  "amomin.d")
AMO64_RMW(amo64_max,  "amomax.d")
AMO64_RMW(amo64_minu, "amominu.d")
AMO64_RMW(amo64_maxu, "amomaxu.d")
#if VX_CFG_EXT_ZACAS_ENABLED
static inline uint64_t amo64_cas(volatile uint64_t* p, uint64_t expected, uint64_t v) {
  asm volatile ("amocas.d %0, %2, (%1)"
                : "+r"(expected) : "r"(p), "r"(v) : "memory");
  return expected;
}
#endif
#endif

// A value an add counter can hold after fewer than `total` steps from
// AMO64_ADD_BASE (see common.h).
static inline bool amo64_add_valid(uint64_t v, uint32_t total) {
  uint32_t k  = (uint32_t)v - (uint32_t)AMO64_ADD_BASE;
  uint32_t hi = k + ((k >= (uint32_t)(0u - (uint32_t)AMO64_ADD_BASE)) ? 1u : 0u);
  return (k < total) && ((uint32_t)(v >> 32) == hi);
}

static inline bool amo64_minmax_valid(uint64_t v, uint64_t init, uint32_t n) {
  uint32_t k = (uint32_t)v - 1;
  return (v == init) || ((k < n) && (amo64_minmax_value(k) == v));
}

static inline bool amo64_swap_valid(uint64_t v, uint32_t n) {
  uint32_t k = (uint32_t)(v >> 32) - 1;
  return (v == AMO64_SWAP_INIT) || ((k < n) && (amo64_swap_value(k) == v));
}

// Arithmetic atomics over five words: add, signed max/min, unsigned max/min.
// Every hart hammers every word; each returned old value must be one the word
// can hold, and the count of those that are not is the hart's error count.
static uint32_t amo64_arith(volatile uint64_t* w, uint32_t hid, uint32_t n,
                            uint32_t add_total, uint32_t iters) {
  const uint64_t v = amo64_minmax_value(hid);
  uint32_t bad = 0;
  for (uint32_t i = 0; i < iters; ++i) {
    bad += !amo64_add_valid(amo64_add(&w[0], AMO64_ADD_STEP), add_total);
    bad += !amo64_minmax_valid(amo64_max(&w[1], v),  (uint64_t)INT64_MIN, n);
    bad += !amo64_minmax_valid(amo64_min(&w[2], v),  (uint64_t)INT64_MAX, n);
    bad += !amo64_minmax_valid(amo64_maxu(&w[3], v), 0, n);
    bad += !amo64_minmax_valid(amo64_minu(&w[4], v), UINT64_MAX, n);
  }
  return bad;
}

static void amo64_arith_init(volatile uint64_t* w) {
  w[0] = AMO64_ADD_BASE;
  w[1] = (uint64_t)INT64_MIN;
  w[2] = (uint64_t)INT64_MAX;
  w[3] = 0;
  w[4] = UINT64_MAX;
}

// Bitwise atomics and exchange over four words: or, and, xor, swap.
static uint32_t amo64_bits(volatile uint64_t* w, uint32_t hid, uint32_t n, uint32_t iters) {
  const uint64_t b = amo64_bit_value(hid);
  const uint64_t s = amo64_swap_value(hid);
  uint32_t bad = 0;
  for (uint32_t i = 0; i < iters; ++i) {
    amo64_or(&w[0], b);
    amo64_and(&w[1], ~b);
    amo64_xor(&w[2], b);
    bad += !amo64_swap_valid(amo64_swap(&w[3], s), n);
  }
  // an odd number of xors per hart, so the result is the xor of every operand
  if ((iters & 1) == 0) {
    amo64_xor(&w[2], b);
  }
  return bad;
}

static void amo64_bits_init(volatile uint64_t* w) {
  w[0] = 0;
  w[1] = UINT64_MAX;
  w[2] = AMO64_XOR_INIT;
  w[3] = AMO64_SWAP_INIT;
}

// 64-bit arithmetic atomics on global memory, every hart on the same words.
void kernel_amo64_arith(kernel_arg_t* __UNIFORM__ arg) {
  auto w        = (volatile uint64_t*)arg->shared_addr;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  per_hart[hid] = amo64_arith(w, hid, arg->num_harts, arg->num_harts * arg->iters, arg->iters);
}

// The same on local memory. The host cannot read it, so each group's leader
// publishes the group's final words, tagged with the group size, into its own
// line of the shared region.
void kernel_amo64_arith_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto w        = (volatile uint64_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  auto out      = (volatile uint64_t*)arg->shared_addr;
  const uint32_t hid = hart_id();
  if (threadIdx.x == 0) {
    amo64_arith_init(w);
  }
  __syncthreads();
  per_hart[hid] = amo64_arith(w, hid, arg->num_harts, blockDim.x * arg->iters, arg->iters);
  __syncthreads();
  if (threadIdx.x == 0) {
    for (uint32_t i = 0; i < 5; ++i) {
      out[hid * 8 + i] = w[i];
    }
    out[hid * 8 + 7] = AMO64_LMEM_MARK | blockDim.x;
  }
}

void kernel_amo64_bits(kernel_arg_t* __UNIFORM__ arg) {
  auto w        = (volatile uint64_t*)arg->shared_addr;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  per_hart[hid] = amo64_bits(w, hid, arg->num_harts, arg->iters);
}

void kernel_amo64_bits_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto w        = (volatile uint64_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  auto out      = (volatile uint64_t*)arg->shared_addr;
  const uint32_t hid = hart_id();
  if (threadIdx.x == 0) {
    amo64_bits_init(w);
  }
  __syncthreads();
  per_hart[hid] = amo64_bits(w, hid, arg->num_harts, arg->iters);
  __syncthreads();
  if (threadIdx.x == 0) {
    for (uint32_t i = 0; i < 4; ++i) {
      out[hid * 8 + i] = w[i];
    }
    out[hid * 8 + 7] = AMO64_LMEM_MARK | blockDim.x;
  }
}

#if VX_CFG_EXT_ZACAS_ENABLED
// Compare-and-swap increment of a 64-bit counter whose low word wraps. The
// initial read is two loads on a 32-bit hart and may be torn; the swap then
// fails, returns the word it saw, and the retry carries on from there.
static void amo64_cas_count(volatile uint64_t* counter, uint32_t iters) {
  for (uint32_t i = 0; i < iters; ++i) {
    uint64_t expected = *counter;
    for (;;) {
      uint64_t seen = amo64_cas(counter, expected, expected + 1);
      if (seen == expected) {
        break;
      }
      expected = seen;
    }
  }
}

void kernel_amo64_cas_counter(kernel_arg_t* __UNIFORM__ arg) {
  amo64_cas_count((volatile uint64_t*)arg->shared_addr, arg->iters);
}

void kernel_amo64_cas_counter_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto counter  = (volatile uint64_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  if (threadIdx.x == 0) {
    *counter = AMO64_CAS_BASE;
  }
  __syncthreads();
  amo64_cas_count(counter, arg->iters);
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t moved = *counter - AMO64_CAS_BASE;
    // a count that does not fit the low word means the high word went wrong
    per_hart[hart_id()] = (moved >> 32) ? 0xffffffffu : (uint32_t)moved;
  }
}

// Every hart races for each slot of a 64-bit ladder; the per-hart win counts
// check the returned old value, which must equal the comparand exactly once
// per slot.
void kernel_amo64_cas_ladder(kernel_arg_t* __UNIFORM__ arg) {
  auto slots_p  = (volatile uint64_t*)arg->shared_addr;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  const uint32_t slots = (arg->iters < CAS_LADDER_SLOTS) ? arg->iters : CAS_LADDER_SLOTS;
  uint32_t wins = 0;
  for (uint32_t i = 0; i < slots; ++i) {
    if (amo64_cas(&slots_p[i], 0, amo64_claim_value(hid)) == 0) {
      ++wins;
    }
  }
  per_hart[hid] = wins;
}
#endif
#endif

// --- 64-bit atomic ordering hazards (register pairs on a 32-bit hart) -------
#if AMO64_TESTS && (VX_CFG_XLEN == 32)
// Write-after-write on rd+1. A 64-bit atomic writes rd and rd+1 with its old
// value. An older, still-pending write of rd+1 -- a slow load that missed in
// the cache -- must land before the atomic's high word, or it clobbers the
// high word or leaves rd+1 reserved forever (a hang). Here a9 (== the amoadd.d's rd+1, a8/a9 the rd pair) is
// written by a slow load one instruction before the atomic, so the atomic's
// old high word and a9 collide. The harness verifies both the final counter
// and that every returned old value was decodable.
static uint32_t amo64_war(volatile uint64_t* w, volatile uint32_t* slow,
                          uint32_t total, uint32_t iters) {
  uint32_t bad = 0;
  for (uint32_t i = 0; i < iters; ++i) {
    register uint64_t acc asm("a6"); // rd pair a6/a7
    register uintptr_t wp asm("a4") = (uintptr_t)w;
    register uint64_t step asm("a2") = AMO64_ADD_STEP; // operand pair a2/a3
    register uintptr_t sp asm("a5") = (uintptr_t)slow;
    // a7 (== the amoadd.d's rd+1) is written by a cache-missing load one
    // instruction before the atomic.
    asm volatile ("lw a7, 0(a5)\n"
                  ".insn r 0x2f, 3, 0x00, a6, a4, a2"
                  : "=r"(acc)
                  : "r"(wp), "r"(step), "r"(sp)
                  : "a7", "memory");
    bad += !amo64_add_valid(acc, total);
  }
  return bad;
}

// Write-after-write on rd+1 on global memory, every hart on the same counter. The per-hart slow word
// lives in the hart's own 64B line of the shared region (offset 16), clear of
// the counter in hart 0's line.
void kernel_amo64_war(kernel_arg_t* __UNIFORM__ arg) {
  auto w        = (volatile uint64_t*)arg->shared_addr;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  auto slow     = (volatile uint32_t*)arg->shared_addr;
  const uint32_t hid = hart_id();
  per_hart[hid] = amo64_war(w, &slow[hid * 16 + 4], arg->num_harts * arg->iters, arg->iters);
}

// Write-after-write on rd+1 with the atomic on local memory: its response
// returns long before the older global load that missed.
void kernel_amo64_war_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto w        = (volatile uint64_t*)__local_mem();
  auto slow     = (volatile uint32_t*)arg->per_hart_addr;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  auto out      = (volatile uint64_t*)arg->shared_addr;
  const uint32_t hid = hart_id();
  if (threadIdx.x == 0) {
    w[0] = AMO64_ADD_BASE;
  }
  __syncthreads();
  // the slow word is the hart's own result slot, zero until it is written below
  uint32_t bad = amo64_war(w, &slow[hid], blockDim.x * arg->iters, arg->iters);
  per_hart[hid] = bad;
  __syncthreads();
  if (threadIdx.x == 0) {
    out[hid * 8]     = w[0];
    out[hid * 8 + 7] = AMO64_LMEM_MARK | blockDim.x;
  }
}

// A thread's own store must precede its later atomic to the same word. Each
// thread stores 0 to its private 64-bit word, then does a 64-bit atomic add of
// 1 to it; the result must be 1. Bank contention (every thread on its own word
// in the same local-memory banks) opens the window, and threads past the first
// lane pair are the ones it reaches.
void kernel_amo64_store_amo_lmem(kernel_arg_t* __UNIFORM__ arg) {
  auto base     = (volatile uint64_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  volatile uint64_t* w = &base[threadIdx.x];
  uint32_t bad = 0;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    *w = 0;
    uint64_t old = amo64_add(w, 1);
    bad += (old != 0) + ((*w) != 1);
  }
  per_hart[hid] = bad;
}

// A pair atomic whose old value is discarded names x0 as rd, which names x0 for
// both halves: a store as amoswap.d into the zero pair, then an add whose old
// value is dropped. Nothing may wait on (or write) the destination, and the
// word must read back as the sum.
void kernel_amo64_x0(kernel_arg_t* __UNIFORM__ arg) {
  auto shared   = (volatile uint64_t*)arg->shared_addr;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  volatile uint64_t* w = &shared[hid * 8];
  uint32_t bad = 0;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    register uintptr_t wp asm("a4") = (uintptr_t)w;
    register uint64_t val asm("a2") = amo64_x0_value(hid, i); // pair a2/a3
    register uint64_t step asm("a6") = AMO64_ADD_STEP;        // pair a6/a7
    asm volatile (".insn r 0x2f, 3, 0x04, x0, a4, a2\n" // amoswap.d x0, a2, (a4)
                  ".insn r 0x2f, 3, 0x00, x0, a4, a6"    // amoadd.d x0, a6, (a4)
                  :: "r"(wp), "r"(val), "r"(step) : "memory");
    bad += (*w != amo64_x0_value(hid, i) + AMO64_ADD_STEP);
  }
  per_hart[hid] = bad;
}

// Store-then-atomic order on global memory. A warp's threads take words one
// bank stride apart, so the warp's store request queues on one dcache bank
// lane by lane while the thread's later atomic finds a free port.
#define AMO64_BANK_STRIDE (VX_CFG_DCACHE_NUM_BANKS * VX_CFG_L1_LINE_SIZE / 8)
void kernel_amo64_store_amo(kernel_arg_t* __UNIFORM__ arg) {
  auto base     = (volatile uint64_t*)arg->shared_addr;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid = hart_id();
  // a multiple of the bank stride that leaves room for every warp's word
  const uint32_t warps = arg->num_harts / VX_CFG_NUM_THREADS;
  uint32_t stride = AMO64_BANK_STRIDE;
  while (stride < warps) {
    stride += AMO64_BANK_STRIDE;
  }
  volatile uint64_t* w = &base[(hid % VX_CFG_NUM_THREADS) * stride
                               + hid / VX_CFG_NUM_THREADS];
  uint32_t bad = 0;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    *w = 0;
    uint64_t old = amo64_add(w, 1);
    bad += (old != 0) + ((*w) != 1);
  }
  per_hart[hid] = bad;
}
#endif

#if VX_CFG_XLEN == 32
// Encodings a 32-bit hart must refuse with an illegal-instruction trap: LR.D,
// which has no register-pair form, and a .D atomic naming an odd register (with
// AMO64) or any .D atomic (without it). The handler records mcause in t1 and
// resumes after the instruction; the word the instructions name must not change.
extern "C" void amo64_illegal_handler();
asm (".align 4\n"
     "amo64_illegal_handler:\n"
     "  csrr t0, mepc\n"
     "  addi t0, t0, 4\n"
     "  csrw mepc, t0\n"
     "  csrr t1, mcause\n"
     "  mret\n");

void kernel_amo64_illegal(kernel_arg_t* __UNIFORM__ arg) {
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  uintptr_t saved_mtvec;
  // mtvec is one per core and a block fills its core: every warp reads the
  // old value before any installs the handler, and restores it only once all
  // have trapped.
  asm volatile ("csrr %0, mtvec" : "=r"(saved_mtvec));
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(&amo64_illegal_handler));
  register uintptr_t addr asm("a4") = (uintptr_t)arg->shared_addr;
  // LR.D has no register-pair form.
  register uint32_t cause_lrd asm("t1") = 0;
  asm volatile (".insn r 0x2f, 3, 0x08, a2, a4, x0" // lr.d
                : "+r"(cause_lrd) : "r"(addr) : "t0", "a2", "a3", "memory");
  uint32_t c_lrd = cause_lrd;
#if VX_CFG_EXT_AMO64_ENABLED
  // With AMO64 a .D atomic naming an odd register in either pair is illegal.
  register uint32_t cause_ord asm("t1") = 0;
  asm volatile (".insn r 0x2f, 3, 0x00, a3, a4, a6" // amoadd.d, odd rd
                : "+r"(cause_ord) : "r"(addr) : "t0", "a3", "memory");
  register uint32_t cause_ors asm("t1") = 0;
  asm volatile (".insn r 0x2f, 3, 0x00, a2, a4, a5" // amoadd.d, odd rs2
                : "+r"(cause_ors) : "r"(addr) : "t0", "a2", "a3", "memory");
  uint32_t c2 = cause_ord, c3 = cause_ors;
#else
  // Without AMO64 every .D atomic is illegal.
  register uint32_t cause_addd asm("t1") = 0;
  asm volatile (".insn r 0x2f, 3, 0x00, a2, a4, a6" // amoadd.d
                : "+r"(cause_addd) : "r"(addr) : "t0", "a2", "a3", "memory");
  uint32_t c2 = cause_addd, c3 = cause_addd;
#endif
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(saved_mtvec));
  per_hart[hart_id()] = c_lrd | (c2 << 8) | (c3 << 16);
}

// A 32-bit hart has no LD, LWU or SD: each traps, and neither writes its rd nor
// touches memory. Bits 24/25 flag an LD/LWU destination that changed.
void kernel_ldst64_illegal(kernel_arg_t* __UNIFORM__ arg) {
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  uintptr_t saved_mtvec;
  // mtvec is one per core: as in amo64_illegal, every warp reads the old value
  // before any installs the handler, and restores it only once all have trapped.
  asm volatile ("csrr %0, mtvec" : "=r"(saved_mtvec));
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(&amo64_illegal_handler));
  register uintptr_t addr asm("a4") = (uintptr_t)arg->shared_addr;
  register uint32_t cause_ld asm("t1") = 0;
  register uint32_t rd_ld asm("a2") = LDST64_SENTINEL;
  asm volatile (".insn i 0x03, 3, a2, a4, 0" // ld
                : "+r"(cause_ld), "+r"(rd_ld) : "r"(addr) : "t0", "memory");
  uint32_t c_ld = cause_ld, v_ld = rd_ld;
  register uint32_t cause_lwu asm("t1") = 0;
  register uint32_t rd_lwu asm("a2") = LDST64_SENTINEL;
  asm volatile (".insn i 0x03, 6, a2, a4, 0" // lwu
                : "+r"(cause_lwu), "+r"(rd_lwu) : "r"(addr) : "t0", "memory");
  uint32_t c_lwu = cause_lwu, v_lwu = rd_lwu;
  register uint32_t cause_sd asm("t1") = 0;
  register uint32_t rs_sd asm("a2") = LDST64_SENTINEL;
  asm volatile (".insn s 0x23, 3, a2, 0(a4)" // sd
                : "+r"(cause_sd) : "r"(addr), "r"(rs_sd) : "t0", "memory");
  uint32_t c_sd = cause_sd;
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(saved_mtvec));
  per_hart[hart_id()] = c_ld | (c_lwu << 8) | (c_sd << 16)
                      | ((v_ld != LDST64_SENTINEL) << 24) | ((v_lwu != LDST64_SENTINEL) << 25);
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

// Atomics whose lanes split between local and global memory within one
// instruction: on each iteration, the lanes of one parity add into the shared
// global word and the others into a local word a lane pair shares, swapping
// every iteration. Before each atomic, two stores whose lanes all hit one local
// bank keep local memory busy for several passes, so the atomic's local part
// waits while its global part could go. Every hart adds `iters` on each side;
// it publishes 0 when its local word holds the count of its pair.
#define AMO_MIXED_BUSY_STRIDE (2 * VX_CFG_LMEM_NUM_BANKS)
void kernel_amoadd_mixed(kernel_arg_t* __UNIFORM__ arg) {
  auto shared   = (int32_t*)arg->shared_addr;
  auto lmem     = (int32_t*)__local_mem();
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t t = threadIdx.x;
  auto busy = (volatile int32_t*)&lmem[blockDim.x + (t % 8) * AMO_MIXED_BUSY_STRIDE];
  lmem[t] = 0;
  __syncthreads();
  for (uint32_t i = 0; i < 2 * arg->iters; ++i) {
    busy[0] = i;
    busy[0] = i;
    int32_t* p = ((t ^ i) & 1) ? shared : &lmem[t & ~1u];
    __atomic_fetch_add(p, 1, __ATOMIC_RELAXED);
  }
  __syncthreads();
  const uint32_t pair = ((t | 1u) < blockDim.x) ? 2u : 1u;
  per_hart[hart_id()] = (uint32_t)lmem[t & ~1u] != pair * arg->iters;
}

#if AMO64_TESTS
// Pair atomics streaming into local memory: each hart adds to four words of its
// own, back to back, so the local memory serves one pair after another and its
// bank hold after each (three cycles, a word atomic two) bounds the kernel. No
// word is shared, so every returned old value is known; a hart counts the ones
// that are not, and the final words that are not, into per_hart.
#define AMO64_STREAM_WORDS 4
void kernel_amo64_lmem_stream(kernel_arg_t* __UNIFORM__ arg) {
  auto w        = (volatile uint64_t*)__local_mem() + threadIdx.x * AMO64_STREAM_WORDS;
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  for (uint32_t k = 0; k < AMO64_STREAM_WORDS; ++k) {
    w[k] = AMO64_ADD_BASE + k;
  }
  uint32_t bad = 0;
  for (uint32_t i = 0; i < arg->iters; ++i) {
    const uint64_t want = AMO64_ADD_BASE + (uint64_t)i * AMO64_ADD_STEP;
    const uint64_t o0 = amo64_add(&w[0], AMO64_ADD_STEP);
    const uint64_t o1 = amo64_add(&w[1], AMO64_ADD_STEP);
    const uint64_t o2 = amo64_add(&w[2], AMO64_ADD_STEP);
    const uint64_t o3 = amo64_add(&w[3], AMO64_ADD_STEP);
    bad += (o0 != want) + (o1 != want + 1) + (o2 != want + 2) + (o3 != want + 3);
  }
  for (uint32_t k = 0; k < AMO64_STREAM_WORDS; ++k) {
    bad += w[k] != AMO64_ADD_BASE + k + (uint64_t)arg->iters * AMO64_ADD_STEP;
  }
  per_hart[hart_id()] = bad;
}
#endif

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

// An atomic to the I/O window traps with a store/AMO access fault (7) and
// performs nothing: its rd keeps its value. One lane in the window faults the
// whole instruction, and a misaligned lane anywhere in it takes the
// misaligned trap (6) instead. LR is a load: it reads the window without a
// trap. An aligned atomic to ordinary memory after them still performs
// (word 3). Where the window lane is in a later LSU packet, the packets ahead
// of it perform (word 6).
void kernel_amo_io(kernel_arg_t* __UNIFORM__ arg) {
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid  = hart_id();
  const uint32_t lane = hid % VX_CFG_NUM_THREADS;
  const uintptr_t base = (uintptr_t)arg->shared_addr + hid * AMO_MIS_BYTES;
  const uintptr_t io   = AMO_IO_ADDR;
  uintptr_t saved_mtvec;
  asm volatile ("csrr %0, mtvec" : "=r"(saved_mtvec));
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(&amo_misaligned_handler));

  uint32_t ca = 0, cb = 0, cc = 0, cd = 0, ce = 0, cf = 0, cl = 0, cg = 0, cp = 0;
  bool ok = false, precise = true;
  uint32_t flags = 0;
  {
    register uintptr_t a asm("a4") = io;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", ca, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 1u : 0u;
  }
  {
    register uintptr_t a asm("a4") = io;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 3;
    AMO_MIS_TRY("amoswap.w a2, a5, (a4)", cb, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 2u : 0u;
  }
  {
    register uintptr_t a asm("a4") = io;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 9;
    AMO_MIS_TRY("sc.w a2, a5, (a4)", cc, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 4u : 0u;
  }
#if VX_CFG_XLEN == 64
  {
    register uintptr_t a asm("a4") = io;
    register uint64_t rd asm("a2") = AMO_MIS_RD;
    register uint64_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.d a2, a5, (a4)", cd, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 8u : 0u;
  }
#else
  flags |= 8u;
#endif
  {
    // lane 0 alone in the window: the whole warp traps and no lane writes
    // (word 4)
    register uintptr_t a asm("a4") = (lane == 0) ? io : base + 16;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", ce, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 16u : 0u;
  }
  {
    // lane 0 in the window, lane 1 misaligned: the misaligned trap is taken,
    // and no lane writes (word 5)
    register uintptr_t a asm("a4") = (lane == 0) ? io : base + ((lane == 1) ? 22 : 20);
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", cf, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == AMO_MIS_RD) ? 32u : 0u;
  }
  {
    // LR reads the window without a trap
    register uintptr_t a asm("a4") = io;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    AMO_MIS_TRY("lr.w a2, (a4)", cl, ok, precise, "+r"(rd) : "r"(a) : "t0", "memory");
    flags |= ok ? 64u : 0u;
  }
  {
    register uintptr_t a asm("a4") = base + 12;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", cg, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    flags |= (ok && rd == amo_mis_word(hid, 3)) ? 128u : 0u;
  }
  {
    // the window lane opens the warp's second LSU packet: the first packet's
    // lanes perform (word 6), the rest do not; its cause is checked here (a
    // warp of one packet has no lane in the window and does not trap)
    const bool two = (VX_CFG_NUM_THREADS > VX_CFG_NUM_LSU_LANES);
    register uintptr_t a asm("a4") = (lane == VX_CFG_NUM_LSU_LANES) ? io : base + 24;
    register uint32_t rd asm("a2") = AMO_MIS_RD;
    register uint32_t rs asm("a5") = 1;
    AMO_MIS_TRY("amoadd.w a2, a5, (a4)", cp, ok, precise, "+r"(rd) : "r"(a), "r"(rs) : "t0", "memory");
    const bool done = (lane < VX_CFG_NUM_LSU_LANES);
    flags |= (ok && cp == (two ? AMO_ACC_CAUSE_AMO : 0u)
              && rd == (done ? amo_mis_word(hid, 6) : AMO_MIS_RD)) ? 512u : 0u;
  }
  flags |= precise ? 256u : 0u;
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(saved_mtvec));
  // causes in 4-bit fields: amoadd, amoswap, sc, amoadd.d, one lane, one lane
  // and a misaligned lane, lr, aligned
  per_hart[hid] = (ca & 15) | ((cb & 15) << 4) | ((cc & 15) << 8) | ((cd & 15) << 12)
                | ((ce & 15) << 16) | ((cf & 15) << 20) | ((cl & 15) << 24) | ((cg & 15) << 28);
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

// 22) A write into a reserved local-memory bank word breaks the reservation
//   (18 without Zacas). Thread 0 of each block reserves a word of its core's
//   local memory; per case, thread 1 of the block (thread 0 itself for its own
//   writes) stores a byte, a half-word or a word, or adds atomically, in the
//   first 16 bytes; then thread 0's store-conditional follows. The block's
//   barriers order the three steps, whichever warps the two threads are in: a
//   store is read back before the barrier, so it has reached the bank. Thread
//   0 records, per block, which store-conditionals failed, and in which cases
//   the word disagrees with the reported outcome.
void kernel_lrsc_word_lmem(kernel_arg_t *__UNIFORM__ arg) {
  auto per_hart = (uint32_t *)arg->per_hart_addr;
  auto lmem = (volatile uint8_t *)__local_mem();
  const uint32_t t = threadIdx.x;
  uint32_t fails = 0;
  uint32_t wrong = 0;
  for (uint32_t c = 0; c < LRSC_WORD_CASES; ++c) {
    const auto &k = lrsc_word_cases[c];
    auto word = (volatile int32_t *)(lmem + k.lr_off);
    const int32_t mark = (int32_t)(LRSC_WORD_MARK + c);
    if (t == 0) {
      for (uint32_t i = 0; i < 4; ++i) {
        ((volatile uint32_t *)lmem)[i] = LRSC_WORD_INIT + i;
      }
      int32_t old;
      asm volatile("lr.w %0, (%1)" : "=r"(old) : "r"(word) : "memory");
      (void)old;
    }
    vx_fence();
    __syncthreads(); // the reservation is in place before the write issues
    if (t == (k.writer == LRSC_WORD_OWN ? 0u : 1u)) {
      auto wr = lmem + k.wr_off;
      if (k.writer == LRSC_WORD_AMO) {
        uint32_t old;
        asm volatile("amoadd.w %0, %2, (%1)" : "=r"(old) : "r"(wr), "r"(LRSC_WORD_ADD) : "memory");
        (void)old;
      } else {
        if (k.wr_size == 1) {
          *wr = (uint8_t)LRSC_WORD_DATA;
        } else if (k.wr_size == 2) {
          *(volatile uint16_t *)wr = (uint16_t)LRSC_WORD_DATA;
        } else {
          *(volatile uint32_t *)wr = LRSC_WORD_DATA;
        }
        (void)*wr;
      }
    }
    vx_fence();
    __syncthreads();
    if (t == 0) {
      int32_t sc_fail;
      asm volatile("sc.w %0, %2, (%1)" : "=r"(sc_fail) : "r"(word), "r"(mark) : "memory");
      fails |= (sc_fail != 0) << c;
      wrong |= ((*word == mark) == (sc_fail != 0)) << c;
    }
    vx_fence();
    __syncthreads();
  }
  if (t == 0) {
    per_hart[blockIdx.x] = fails | (wrong << 16);
  }
}

// 23) The reserving hart's own write into its reserved line breaks the
//   reservation (19 without Zacas). Thread 0 of block 0 alone reserves a word
//   of global memory past the lines other cases reserve; per case it stores,
//   or adds atomically, inside or outside the word's last-level cache line,
//   then issues its store-conditional. It records which store-conditionals
//   failed, and in which cases the word disagrees with the reported outcome.
static uint32_t lrsc_own_line(volatile uint8_t *base) {
  auto word = (volatile int32_t *)base;
  uint32_t fails = 0;
  uint32_t wrong = 0;
  for (uint32_t c = 0; c < LRSC_LINE_CASES; ++c) {
    const auto &k = lrsc_line_cases[c];
    const int32_t mark = (int32_t)(LRSC_LINE_MARK + c);
    int32_t old;
    asm volatile("lr.w %0, (%1)" : "=r"(old) : "r"(word) : "memory");
    (void)old;
    auto wr = base + k.wr_off;
    if (k.amo) {
      uint32_t prev;
      asm volatile("amoadd.w %0, %2, (%1)" : "=r"(prev) : "r"(wr), "r"(LRSC_WORD_ADD) : "memory");
      (void)prev;
    } else if (k.wr_size == 1) {
      *wr = (uint8_t)LRSC_WORD_DATA;
    } else {
      *(volatile uint32_t *)wr = LRSC_WORD_DATA;
    }
    vx_fence(); // the write has reached the last-level cache
    int32_t sc_fail;
    asm volatile("sc.w %0, %2, (%1)" : "=r"(sc_fail) : "r"(word), "r"(mark) : "memory");
    fails |= (sc_fail != 0) << c;
    wrong |= ((*word == mark) == (sc_fail != 0)) << c;
  }
  return fails | (wrong << 16);
}

void kernel_lrsc_own_line(kernel_arg_t *__UNIFORM__ arg) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const uint64_t past_lines = arg->shared_addr + (uint64_t)arg->num_harts * 64;
    const uint64_t base = (past_lines + LRSC_LINE_FAR - 1) & ~(uint64_t)(LRSC_LINE_FAR - 1);
    ((uint32_t *)arg->per_hart_addr)[0] = lrsc_own_line((volatile uint8_t *)(uintptr_t)base);
  }
}

#if VX_CFG_XLEN == 32 && VX_CFG_EXT_AMO64_ENABLED
// Misaligned register-pair atomics (word aligned, not doubleword aligned) trap
// as a word atomic does, and their high-half uop retires exactly where the
// atomic did: neither half of rd changes for a faulted lane, and both get the
// old words for a lane of an LSU packet or SIMD slice ahead of the misaligned
// one. The handler and AMO_MIS_TRY are amo_misaligned's.
#define AMO64_MIS_TRY(addr, cause, ok, precise, lo, hi)                          \
  do {                                                                        \
    register uintptr_t _a asm("a4") = (addr);                                 \
    register uint32_t  _lo asm("a2") = AMO_MIS_RD;                            \
    register uint32_t  _hi asm("a3") = AMO_MIS_RD + 1;                        \
    register uint32_t  _r0 asm("a6") = 1;                                     \
    register uint32_t  _r1 asm("a7") = 0;                                     \
    AMO_MIS_TRY(".insn r 0x2f, 3, 0x00, a2, a4, a6", cause, ok, precise,      \
                "+r"(_lo), "+r"(_hi) : "r"(_a), "r"(_r0), "r"(_r1)            \
                : "t0", "memory"); /* amoadd.d */                             \
    lo = _lo;                                                                 \
    hi = _hi;                                                                 \
  } while (0)

void kernel_amo64_misaligned(kernel_arg_t* __UNIFORM__ arg) {
  auto per_hart = (uint32_t*)arg->per_hart_addr;
  const uint32_t hid  = hart_id();
  const uint32_t lane = hid % VX_CFG_NUM_THREADS;
  const uintptr_t base = (uintptr_t)arg->shared_addr + hid * AMO_MIS_BYTES;
  uintptr_t saved_mtvec;
  asm volatile ("csrr %0, mtvec" : "=r"(saved_mtvec));
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(&amo_misaligned_handler));

  uint32_t ca = 0, cb = 0, cc = 0, cd = 0;
  uint32_t lo = 0, hi = 0;
  bool ok = false, precise = true;
  uint32_t flags = 0;
  // every lane misaligned (words 1 and 2 stay)
  AMO64_MIS_TRY(base + 4, ca, ok, precise, lo, hi);
  flags |= (ok && lo == AMO_MIS_RD && hi == AMO_MIS_RD + 1) ? 1u : 0u;
  {
    // the misaligned lane opens the warp's second LSU packet: the first
    // packet's lanes perform (words 6 and 7), the rest do not
    AMO64_MIS_TRY(base + ((lane == VX_CFG_NUM_LSU_LANES) ? 20 : 24), cb, ok, precise, lo, hi);
    const bool done = (lane < VX_CFG_NUM_LSU_LANES);
    flags |= (ok && lo == (done ? amo_mis_word(hid, 6) : AMO_MIS_RD)
                 && hi == (done ? amo_mis_word(hid, 7) : AMO_MIS_RD + 1)) ? 2u : 0u;
  }
  {
    // the misaligned lane opens the warp's second SIMD slice: the first
    // slice's lanes perform (words 10 and 11), the rest do not
    AMO64_MIS_TRY(base + ((lane == VX_CFG_SIMD_WIDTH) ? 36 : 40), cc, ok, precise, lo, hi);
    const bool done = (lane < VX_CFG_SIMD_WIDTH);
    flags |= (ok && lo == (done ? amo_mis_word(hid, 10) : AMO_MIS_RD)
                 && hi == (done ? amo_mis_word(hid, 11) : AMO_MIS_RD + 1)) ? 4u : 0u;
  }
  {
    // even warps misaligned, odd warps aligned (words 12 and 13), side by side
    const bool odd = ((hid / VX_CFG_NUM_THREADS) & 1u) != 0;
    AMO64_MIS_TRY(base + (odd ? 48 : 44), cd, ok, precise, lo, hi);
    flags |= (ok && lo == (odd ? amo_mis_word(hid, 12) : AMO_MIS_RD)
                 && hi == (odd ? amo_mis_word(hid, 13) : AMO_MIS_RD + 1)) ? 8u : 0u;
  }
  // An aligned pair on the thread's stack: where the stack window interleaves
  // the threads' stacks word by word, its words are a row apart, so amoadd.d
  // faults (access fault) and changes nothing; elsewhere it performs.
  uint32_t ce = 0;
  {
    volatile uint64_t slot __attribute__((aligned(8))) = amo64_stack_value(hid);
    const uint64_t init = amo64_stack_value(hid);
    AMO64_MIS_TRY((uintptr_t)&slot, ce, ok, precise, lo, hi);
    const uint64_t v = slot;
    flags |= (ok && (AMO64_STACK_FAULTS ? (lo == AMO_MIS_RD && hi == AMO_MIS_RD + 1 && v == init)
                                        : (lo == (uint32_t)init && hi == (uint32_t)(init >> 32) && v == init + 1)))
           ? 32u : 0u;
  }
  flags |= precise ? 16u : 0u;
  __syncthreads();
  asm volatile ("csrw mtvec, %0" :: "r"(saved_mtvec));
  // causes in 4-bit fields: all lanes, packet, slice, even/odd warps, stack
  per_hart[hid] = (ca & 15) | ((cb & 15) << 4) | ((cc & 15) << 8) | ((cd & 15) << 12)
                | ((ce & 15) << 16);
  ((volatile uint32_t*)base)[AMO_MIS_BYTES / 4 - 1] = flags;
}
#endif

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
    kernel_lrsc_word_lmem,           // 22 (18 without Zacas)  a store into a reserved bank word
    kernel_lrsc_own_line,            // 23 (19 without Zacas)  the reserver's own write into its line
#if AMO64_TESTS
  kernel_amo64_arith,        // 64-bit add/min/max (global)
  kernel_amo64_arith_lmem,   // the same on local memory
  kernel_amo64_bits,         // 64-bit or/and/xor/swap (global)
  kernel_amo64_bits_lmem,    // the same on local memory
#if VX_CFG_EXT_ZACAS_ENABLED
  kernel_amo64_cas_counter,      // 64-bit compare-and-swap counter (global)
  kernel_amo64_cas_counter_lmem, // the same on local memory
  kernel_amo64_cas_ladder,       // 64-bit compare-and-swap ladder
#endif
#if VX_CFG_XLEN == 32
  kernel_amo64_war,              // write-after-write on rd+1 (global)
  kernel_amo64_war_lmem,         // the same on local memory
  kernel_amo64_store_amo,        // a thread's store orders before its atomic
  kernel_amo64_store_amo_lmem,   // the same on local memory
  kernel_amo64_x0,               // the zero pair as a discarded destination
#endif
#endif
#if VX_CFG_XLEN == 32
  kernel_amo64_illegal,      // refused .D encodings trap
  kernel_ldst64_illegal,     // LD/LWU/SD trap on a 32-bit hart, touching nothing
#endif
  kernel_amoadd_scatter,     // atomics spread over more lines than the dcache holds
  kernel_amo_line_burst,     // atomics to distinct words of cold lines, in bursts
  kernel_amoadd_mixed,       // lanes of one atomic split between local and global memory
  kernel_amo_misaligned,     // misaligned atomics trap precisely
  kernel_amo_io,             // atomics to the I/O window fault
#if AMO64_TESTS
  kernel_amo64_lmem_stream,  // pair atomics back to back into local memory
#endif
#if VX_CFG_XLEN == 32 && VX_CFG_EXT_AMO64_ENABLED
  kernel_amo64_misaligned,   // misaligned register-pair atomics trap precisely
#endif
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  sc_tests[arg->testid](arg);
}
