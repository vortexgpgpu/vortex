#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_cpa.h>
#include "common.h"

template <uint32_t SZ, bool CG>
static inline __attribute__((always_inline)) void cpa(uintptr_t dst, uintptr_t src) {
  vx_cp_async<SZ, CG>(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src));
}
static inline __attribute__((always_inline)) void commit() {
  vx_cp_commit();
}
// the wait's result joins the address of the reads that must follow it
template <uint32_t N>
static inline __attribute__((always_inline)) uintptr_t waitg() {
  return vx_cp_wait<N>();
}
template <typename T>
static inline __attribute__((always_inline)) void use(T& v) {
  __asm__ volatile ("add %0, %0, zero" : "+r"(v) :: "memory");
}
// the cycle counter's XLEN low bits: the spans measured are far below 2^32 cycles
static inline __attribute__((always_inline)) uint64_t clk() {
  uintptr_t t;
  __asm__ volatile ("csrr %0, %1" : "=r"(t) : "i"(VX_CSR_MCYCLE) : "memory");
  return t;
}
static inline __attribute__((always_inline)) uint32_t ldw(uintptr_t a) {
  uint32_t v;
#if __riscv_xlen == 64
  __asm__ volatile ("lwu %0, 0(%1)" : "=r"(v) : "r"(a) : "memory");
#else
  __asm__ volatile ("lw %0, 0(%1)" : "=r"(v) : "r"(a) : "memory");
#endif
  return v;
}
static inline __attribute__((always_inline)) void stw(uintptr_t a, uint32_t v) {
  __asm__ volatile ("sw %1, 0(%0)" :: "r"(a), "r"(v) : "memory");
}
// 16 B per lane (the LDS.128 / LDG.128 / STS.128 analog): two 8 B accesses, or
// four 4 B ones at XLEN 32
#if __riscv_xlen == 64
struct q16 { uint64_t x, y; };
static inline __attribute__((always_inline)) q16 ldq(uintptr_t a) {
  q16 v;
  __asm__ volatile ("ld %0, 0(%2)\n\tld %1, 8(%2)" : "=&r"(v.x), "=&r"(v.y) : "r"(a) : "memory");
  return v;
}
static inline __attribute__((always_inline)) void stq(uintptr_t a, q16 v) {
  __asm__ volatile ("sd %1, 0(%0)\n\tsd %2, 8(%0)" :: "r"(a), "r"(v.x), "r"(v.y) : "memory");
}
#else
struct q16 { uint32_t x, y, z, w; };
static inline __attribute__((always_inline)) q16 ldq(uintptr_t a) {
  q16 v;
  __asm__ volatile ("lw %0, 0(%4)\n\tlw %1, 4(%4)\n\tlw %2, 8(%4)\n\tlw %3, 12(%4)"
                    : "=&r"(v.x), "=&r"(v.y), "=&r"(v.z), "=&r"(v.w) : "r"(a) : "memory");
  return v;
}
static inline __attribute__((always_inline)) void stq(uintptr_t a, q16 v) {
  __asm__ volatile ("sw %1, 0(%0)\n\tsw %2, 4(%0)\n\tsw %3, 8(%0)\n\tsw %4, 12(%0)"
                    :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif

#define SYNC() vx_barrier(bar_id, bar_n)
#define RING_ (arg->ring)

// the copies of the issue, mix, block and stage tests (.cg 16 B), and of the bank
// test (.ca 4 B)
#define CZ 16
#define CG16 true
#define CZB 4

// ---------------------------------------------------------------- data
// The copy semantics, for any warp width: every form, a masked copy, ordering
// after the thread's earlier accesses, groups and wait N, and the fault bits.
// Thread t's results: out[t * DATA_WORDS + i] (see main.cpp).
static void k_data(kernel_arg_t* arg, uintptr_t sm) {
  const uint32_t t = threadIdx.x, nt = arg->K;
  const uintptr_t src = arg->src;
  auto sw_ = [&](uint32_t word) __attribute__((always_inline)) { return sm + uintptr_t(word) * 4; };
  auto gw_ = [&](uint32_t word) __attribute__((always_inline)) { return src + uintptr_t(word) * 4; };
  // this thread's slots, filled with the marker by plain stores
  stw(sw_(t), DATA_MARK);
  stw(sw_(nt + 2 * t), DATA_MARK);
  stw(sw_(nt + 2 * t + 1), DATA_MARK);
  stw(sw_(14 * nt + t), DATA_MARK);
  // a read of the first slot before the copy that overwrites it
  uint32_t war = ldw(sw_(t));
  // a global store the copy of the same word reads
  const uintptr_t scratch = arg->chase + uintptr_t(t) * 4;
  stw(scratch, DATA_RAW | t);
  cpa<4, false>(sw_(t), gw_(t));
  if ((t & 1) == 0) cpa<8, false>(sw_(nt + 2 * t), gw_(nt + 2 * t));
  cpa<16, false>(sw_(3 * nt + 4 * t), gw_(3 * nt + 4 * t));
  cpa<16, true>(sw_(7 * nt + 4 * t), gw_(7 * nt + 4 * t));
  cpa<4, true>(sw_(13 * nt + t), scratch);
  commit();
  cpa<4, false>(sw_(11 * nt + t), gw_(11 * nt + t));
  commit();
  cpa<4, true>(sw_(12 * nt + t), gw_(12 * nt + t));
  commit();
  auto out = reinterpret_cast<uint32_t*>(arg->out) + t * DATA_WORDS;
  uintptr_t tok0 = waitg<2>();
  out[0] = war;
  out[1] = ldw(sw_(t));
  out[2] = ldw(sw_(nt + 2 * t));
  out[3] = ldw(sw_(nt + 2 * t + 1));
  for (uint32_t i = 0; i < 4; ++i) {
    out[4 + i] = ldw(sw_(3 * nt + 4 * t + i));
    out[8 + i] = ldw(sw_(7 * nt + 4 * t + i));
  }
  out[14] = ldw(sw_(13 * nt + t));
  uintptr_t tok1 = waitg<1>();
  out[12] = ldw(sw_(11 * nt + t));
  uintptr_t tok2 = waitg<0>();
  out[13] = ldw(sw_(12 * nt + t));
  // faults: a misaligned source, then a destination outside shared memory
  cpa<4, false>(sw_(14 * nt + t), gw_(t) + 1);
  commit();
  uintptr_t fa = waitg<0>();
  cpa<4, false>(scratch, gw_(t));
  commit();
  uintptr_t fb = waitg<0>();
  out[15] = uint32_t(fa);
  out[16] = uint32_t(fb);
  out[17] = uint32_t(tok0 | tok1 | tok2);
  out[18] = ldw(sw_(14 * nt + t));
  out[19] = ldw(scratch);
}

// ---------------------------------------------------------------- lat
// mode 0 ld (warm or cold chain), 2 copy SZ .ca + wait + lds, 3 copy .cg 16 + wait + lds,
// 4 ld + sts + lds, 5 lds chase. A cold chain (elements != 0) walks an LCG over a
// region the host never wrote; the loaded value, masked to zero, joins the address.
template <uint32_t MODE, uint32_t SZ>
static void k_lat(kernel_arg_t* arg, uintptr_t sm) {
  // one thread, as on the A100 (a warp of lanes on one address would serialize the fills)
  if (threadIdx.x != 0)
    return;
  const bool cold = arg->elements != 0;
  const uintptr_t g = arg->chase;
  const uint32_t last = arg->elements - 1;
  uint64_t mask = 0;
  use(mask);
  if (MODE == 5) {
    for (uint32_t i = 0; i < 64; ++i) stw(sm + i * 4, (i * 37 + 11) % 64);
  }
  uint32_t p = 0, ci = 0;
  uint64_t t0 = 0;
  auto addr = [&]() __attribute__((always_inline)) -> uintptr_t {
    if (cold) {
      ci = (ci * LCG_A + LCG_C) & last;
      return g + uintptr_t(ci) * 4096 + (p & mask);
    }
    return g + uintptr_t(p) * LINE;
  };
  for (uint32_t pass = 0; pass < 2; ++pass) {
    uint32_t n = pass == 0 ? arg->warm : arg->iters;
    if (pass == 1) { use(p); t0 = clk(); }
    for (uint32_t i = 0; i < n; ++i) {
      if (MODE == 0) {
        p = ldw(addr());
      } else if constexpr (MODE == 2 || MODE == 3) {
        cpa<SZ, MODE == 3>(sm, addr());
        commit();
        uintptr_t tok = waitg<0>();
        p = ldw(sm | tok);
      } else if (MODE == 4) {
        uint32_t v = ldw(addr());
        stw(sm, v);
        p = ldw(sm);
      } else {
        p = ldw(sm + (p % 64) * 4);
      }
    }
  }
  use(p);
  uint64_t t1 = clk();
  auto out = reinterpret_cast<uint64_t*>(arg->out);
  if (threadIdx.x == 0) { out[0] = t1 - t0; out[1] = p; }
}

// ---------------------------------------------------------------- bw
// mode 0 copy SZ (CG: .cg), one commit + wait 6 per copy; 1 ld+sts 16 B, 4 in flight
// per thread. The source offset is reduced modulo the runtime span, as on the A100.
template <uint32_t MODE, uint32_t SZ, bool CG>
static void k_bw(kernel_arg_t* arg, uintptr_t base, uint32_t bar_id, uint32_t bar_n) {
  const uint32_t tid = threadIdx.x, nt = bar_n * 32;
  const uintptr_t src = arg->src;
  const uint64_t span = arg->span;
  const uint32_t iters = arg->iters;
  SYNC();
  uint64_t t0 = clk();
  if constexpr (MODE == 0) {
    uintptr_t tok = 0;
    for (uint32_t it = 0; it < iters; ++it) {
      uint64_t off = (uint64_t(it) * nt + tid) * SZ + tok;
      cpa<SZ, CG>(base + off % RING_, src + (off & (span - 1)));
      commit();
      tok = waitg<6>();
    }
    tok = waitg<0>();
    use(tok);
  } else {
    for (uint32_t it = 0; it < iters; it += 4) {
      q16 v[4];
      for (uint32_t j = 0; j < 4; ++j) {
        uint64_t off = (uint64_t(it + j) * nt + tid) * 16;
        v[j] = ldq(src + (off & (span - 1)));
      }
      for (uint32_t j = 0; j < 4; ++j) {
        uint64_t off = (uint64_t(it + j) * nt + tid) * 16;
        stq(base + off % RING_, v[j]);
      }
    }
  }
  SYNC();
  uint64_t t1 = clk();
  if (tid == 0) reinterpret_cast<uint64_t*>(arg->out)[0] = t1 - t0;
}

// ---------------------------------------------------------------- issue
// each thread issues 16 copies back to back; out: issue-loop cycles, cycles until landed
template <uint32_t KIND>  // 0 copy .cg 16, 1 copy .ca 4, 2 ld 16 B, 3 lw
static void k_issue(kernel_arg_t* arg, uintptr_t base, uint32_t bar_id, uint32_t bar_n) {
  const uint32_t tid = threadIdx.x, nt = bar_n * 32;
  const uintptr_t src = arg->src;
  q16 v[16];
  uint32_t warm = ldw(src - 4096);  // the source's translation (one line below it)
  use(warm);
  SYNC();
  uint64_t t0 = clk();
  #pragma unroll
  for (uint32_t j = 0; j < 16; ++j) {
    uint64_t off = (uint64_t(j) * nt + tid) * 16;
    if (KIND == 0) cpa<CZ, CG16>(base + off % RING_, src + off);
    else if (KIND == 1) cpa<CZB, false>(base + off % RING_, src + off);
    else if (KIND == 2) v[j] = ldq(src + off);
    else v[j].x = ldw(src + off);
  }
  uint64_t t1 = clk();
  uint64_t acc = 0;
  if (KIND <= 1) { commit(); acc = waitg<0>(); }
  if (KIND >= 2) {
    #pragma unroll
    for (uint32_t j = 0; j < 16; ++j) acc += v[j].x + (KIND == 2 ? v[j].y : 0);
  }
  use(acc);
  uint64_t t2 = clk();
  auto out = reinterpret_cast<uint64_t*>(arg->out);
  if (tid % 32 == 0) { out[2 * (tid / 32)] = t1 - t0; out[2 * (tid / 32) + 1] = t2 - t0; }
  if (acc == 0x12345678) out[1000] = acc;
}

// ---------------------------------------------------------------- mix
// warps [0, nr): 16 B-per-lane readers over 16 KB at the ring's top; the others copy
// (mode 1 .cg 16 from L2, one commit + wait 6 each; 2 ld+sts 16 B) into the bottom 32 KB.
template <uint32_t COPY>
static void k_mix(kernel_arg_t* arg, uintptr_t base, uint32_t bar_id, uint32_t bar_n) {
  const uint32_t tid = threadIdx.x, w = tid / 32, lane = tid % 32, nr = arg->nr;
  for (uint32_t i = tid; i < RING_ / 4; i += bar_n * 32) stw(base + i * 4, i);
  SYNC();
  uint64_t t0 = clk();
  uint64_t acc = 0;
  if (w < nr) {
    // four reads in flight per lane before their use, as the A100's scheduled SASS has
    uint32_t a = (w * 512 + lane * 16) % 16384;
    for (uint32_t it = 0; it < arg->riters; it += 4) {
      q16 r[4];
      #pragma unroll
      for (uint32_t j = 0; j < 4; ++j) r[j] = ldq(base + 32768 + ((a + j * 2048) % 16384));
      #pragma unroll
      for (uint32_t j = 0; j < 4; ++j) acc ^= r[j].x + r[j].y;
      a = (a + 4 * 2048) % 16384;
    }
  } else if (COPY != 0) {
    const uint32_t ct = tid - nr * 32, cn = bar_n * 32 - nr * 32;
    const uint64_t span = arg->span;
    uintptr_t tok = 0;
    for (uint32_t it = 0; it < arg->iters; ++it) {
      uint64_t off = (uint64_t(it) * cn + ct) * 16 + tok;
      uintptr_t d = base + off % 32768;
      if (COPY == 1) { cpa<CZ, CG16>(d, arg->src + (off & (span - 1))); commit(); tok = waitg<6>(); }
      else { q16 v = ldq(arg->src + (off & (span - 1))); stq(d, v); }
    }
    if (COPY == 1) acc = waitg<0>();
  }
  use(acc);
  uint64_t t1 = clk();
  auto out = reinterpret_cast<uint64_t*>(arg->out);
  if (lane == 0) out[w] = t1 - t0;
  if (acc == 0x12345678) out[1000] = acc;
}

// ---------------------------------------------------------------- bank
// copy .ca 4 B; lane l writes word l*STRIDE; coalesced source
static void k_bank(kernel_arg_t* arg, uintptr_t base, uint32_t bar_id, uint32_t bar_n) {
  const uint32_t tid = threadIdx.x, w = tid / 32, lane = tid % 32, stride = arg->K;
  SYNC();
  uint64_t t0 = clk();
  uintptr_t tok = 0;
  for (uint32_t it = 0; it < arg->iters; ++it) {
    uintptr_t d = base + (((w * 32 + lane * stride) * 4 + (it % 8) * 4) % RING_) + tok;
    cpa<CZB, false>(d, arg->src + ((uint64_t(it) * bar_n * 32 + tid) * 4) % (4u << 20));
    commit();
    tok = waitg<6>();
  }
  tok = waitg<0>();
  use(tok);
  SYNC();
  uint64_t t1 = clk();
  if (tid == 0) reinterpret_cast<uint64_t*>(arg->out)[0] = t1 - t0;
}

// ---------------------------------------------------------------- block
// one warp: K copies .cg 16 B per lane from distinct cold lines and pages, then a
// 32-step dependent chase of independent accesses (the timer costs more than one
// access): probe (mode & 3) 0 LDS chase, 1 L1-hit LD chase; copy (mode >> 2) 1 copy, 2 ld 16 B
static void k_block(kernel_arg_t* arg, uintptr_t base) {
  const uint32_t lane = threadIdx.x, K = arg->K;
  const uint32_t probe = arg->mode & 3, copy = arg->mode >> 2;
  const uintptr_t tab = base + RING_ - 512;
  if (lane == 0) {
    for (uint32_t i = 0; i < 64; ++i) stw(tab + i * 4, (i * 37 + 11) % 64);
  }
  uint32_t p = 0;
  for (uint32_t i = 0; i < 64; ++i) p = ldw(arg->l1line + uintptr_t(p) * LINE);  // warm the L1 chain
  use(p);
  q16 r[8];
  for (uint32_t k = 0; k < K; ++k) {
    uintptr_t s = arg->src + (uint64_t(k) * 32 + lane) * 4096;
    if (copy == 1) cpa<CZ, CG16>(base + ((k * 32 + lane) * 16) % (RING_ / 2), s);
    else r[k & 7] = ldq(s);
  }
  if (copy == 1) commit();
  uint64_t t0 = clk();
  for (uint32_t i = 0; i < 32; ++i) {
    if (probe == 0) p = ldw(tab + (p % 64) * 4);
    else if (probe == 1) p = ldw(arg->l1line + uintptr_t(p) * LINE);
    else { vx_barrier(get_local_group_id(), 1); p += 1; }  // bar.sync does not wait for copies
  }
  use(p);
  uint64_t t1 = clk();
  uint64_t acc = p;
  if (copy == 1) acc += waitg<0>();
  use(acc);
  uint64_t t2 = clk();
  if (copy == 2) for (uint32_t k = 0; k < 8 && k < K; ++k) acc += r[k].x;
  auto out = reinterpret_cast<uint64_t*>(arg->out);
  if (lane == 0) { out[0] = t1 - t0; out[1] = t2 - t0; }
  if (acc == 0x12345678) out[1000] = acc;
}

// ---------------------------------------------------------------- sync
static void k_sync(kernel_arg_t* arg, uint32_t bar_id, uint32_t bar_n) {
  const uint32_t iters = arg->iters;
  uint64_t t0 = clk();
  uintptr_t tok = 0;
  for (uint32_t i = 0; i < iters; ++i) { commit(); tok += waitg<0>(); use(tok); }
  uint64_t t1 = clk();
  for (uint32_t i = 0; i < iters; ++i) { tok += waitg<0>(); use(tok); }
  uint64_t t2 = clk();
  for (uint32_t i = 0; i < iters; ++i) { SYNC(); }
  uint64_t t3 = clk();
  auto out = reinterpret_cast<uint64_t*>(arg->out);
  if (threadIdx.x == 0) { out[0] = t1 - t0; out[1] = t2 - t1; out[2] = t3 - t2; out[3] = tok; }
}

// ---------------------------------------------------------------- stage
// 128 threads copy one 8 KB stage per iteration (4 copies .cg 16 B per thread), keeping S-1 groups in flight
template <uint32_t S>
static void k_stage(kernel_arg_t* arg, uintptr_t base, uint32_t bar_id, uint32_t bar_n) {
  const uint32_t tid = threadIdx.x;
  const uint64_t span = arg->span;
  SYNC();
  uint64_t t0 = clk();
  uintptr_t tok = 0;
  for (uint32_t it = 0; it < arg->iters; ++it) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      uint64_t off = uint64_t(it) * 8192 + (j * 128 + tid) * 16;
      cpa<CZ, CG16>(base + (it % S) * 8192 + (j * 128 + tid) * 16 + tok, arg->src + (off & (span - 1)));
    }
    commit();
    tok = waitg<S - 1>();
    vx_barrier(bar_id | tok, bar_n);
  }
  tok = waitg<0>();
  use(tok);
  SYNC();
  uint64_t t1 = clk();
  if (tid == 0) reinterpret_cast<uint64_t*>(arg->out)[0] = t1 - t0;
}

// ---------------------------------------------------------------- fe
// mode 0: 8 independent integer add chains, 1: 8 independent FP fmadd chains; 64 per iteration
static void k_fe(kernel_arg_t* arg, uint32_t bar_id, uint32_t bar_n) {
  uint64_t a0 = 1, a1 = 2, a2 = 3, a3 = 4, a4 = 5, a5 = 6, a6 = 7, a7 = 8;
  float f0 = 1, f1 = 2, f2 = 3, f3 = 4, f4 = 5, f5 = 6, f6 = 7, f7 = 8, x = 1.0001f, y = 0.5f;
  use(a0);
  SYNC();
  uint64_t t0 = clk();
  if (arg->mode == 0) {
    for (uint32_t i = 0; i < arg->iters; ++i) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        __asm__ volatile ("add %0,%0,%8\n\tadd %1,%1,%8\n\tadd %2,%2,%8\n\tadd %3,%3,%8\n\t"
                          "add %4,%4,%8\n\tadd %5,%5,%8\n\tadd %6,%6,%8\n\tadd %7,%7,%8"
                          : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(a4), "+r"(a5), "+r"(a6), "+r"(a7) : "r"(a0));
      }
    }
  } else {
    for (uint32_t i = 0; i < arg->iters; ++i) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        __asm__ volatile ("fmadd.s %0,%8,%9,%0\n\tfmadd.s %1,%8,%9,%1\n\tfmadd.s %2,%8,%9,%2\n\tfmadd.s %3,%8,%9,%3\n\t"
                          "fmadd.s %4,%8,%9,%4\n\tfmadd.s %5,%8,%9,%5\n\tfmadd.s %6,%8,%9,%6\n\tfmadd.s %7,%8,%9,%7"
                          : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3), "+f"(f4), "+f"(f5), "+f"(f6), "+f"(f7) : "f"(x), "f"(y));
      }
    }
  }
  SYNC();
  uint64_t t1 = clk();
  auto out = reinterpret_cast<uint64_t*>(arg->out);
  if (threadIdx.x == 0) out[0] = t1 - t0;
  if (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 == 0x12345678 || f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 == 1.2345f) out[1000] = 1;
}

// ---------------------------------------------------------------- bwu / burst
template <uint32_t U, uint32_t S>
static void k_bwu(kernel_arg_t* arg, uintptr_t base, uint32_t bar_id, uint32_t bar_n) {
  const uint32_t tid = threadIdx.x, nt = bar_n * 32;
  const uint64_t span = arg->span;
  SYNC();
  uint64_t t0 = clk();
  uintptr_t tok = 0;
  for (uint32_t it = 0; it < arg->iters; ++it) {
    #pragma unroll
    for (uint32_t u = 0; u < U; ++u) {
      uint64_t off = ((uint64_t(it) * U + u) * nt + tid) * 16 + tok;
      cpa<CZ, CG16>(base + (off & (RING_ - 1)), arg->src + (off & (span - 1)));
    }
    commit();
    tok = waitg<S - 1>();
  }
  tok = waitg<0>();
  use(tok);
  SYNC();
  uint64_t t1 = clk();
  if (tid == 0) reinterpret_cast<uint64_t*>(arg->out)[0] = t1 - t0;
}
template <uint32_t N>
static void k_burst(kernel_arg_t* arg, uintptr_t base, uint32_t bar_id, uint32_t bar_n) {
  const uint32_t tid = threadIdx.x, nt = bar_n * 32;
  SYNC();
  uint64_t t0 = clk();
  #pragma unroll
  for (uint32_t j = 0; j < N; ++j) {
    uint32_t off = (j * nt + tid) * 16;
    cpa<CZ, CG16>(base + (off & (RING_ - 1)), arg->src + off);
  }
  uint64_t t1 = clk();
  commit();
  uintptr_t tok = waitg<0>();
  use(tok);
  uint64_t t2 = clk();
  auto out = reinterpret_cast<uint64_t*>(arg->out);
  if (tid % 32 == 0) { out[2 * (tid / 32)] = t1 - t0; out[2 * (tid / 32) + 1] = t2 - t0; }
}

#define CP_SIZES(F) F(4, false) F(8, false) F(16, false) F(16, true)

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uintptr_t sm = reinterpret_cast<uintptr_t>(__local_mem());
  const uint32_t bar_id = get_local_group_id();
  const uint32_t bar_n  = get_num_sub_groups();
  const uint32_t m = arg->mode, sz = arg->size;
  switch (arg->test) {
  case T_DATA:
    k_data(arg, sm);
    break;
  case T_LAT:
    if (m == 0) k_lat<0, 4>(arg, sm);
    else if (m == 2 && sz == 4)  k_lat<2, 4>(arg, sm);
    else if (m == 2 && sz == 16) k_lat<2, 16>(arg, sm);
    else if (m == 3) k_lat<3, 16>(arg, sm);
    else if (m == 2 && sz == 8)  k_lat<2, 8>(arg, sm);
    else if (m == 4) k_lat<4, 4>(arg, sm);
    else k_lat<5, 4>(arg, sm);
    break;
  case T_BW:
    if (m == 1) { k_bw<1, 16, true>(arg, sm, bar_id, bar_n); break; }
#define BW_CASE(Z, G) if (sz == Z && (m == 2) == G) { k_bw<0, Z, G>(arg, sm, bar_id, bar_n); break; }
    CP_SIZES(BW_CASE)
    break;
  case T_ISSUE:
    switch (m) {
    case 0: k_issue<0>(arg, sm, bar_id, bar_n); break;
    case 1: k_issue<1>(arg, sm, bar_id, bar_n); break;
    case 2: k_issue<2>(arg, sm, bar_id, bar_n); break;
    default: k_issue<3>(arg, sm, bar_id, bar_n); break;
    }
    break;
  case T_MIX:
    if (m == 0) k_mix<0>(arg, sm, bar_id, bar_n);
    else if (m == 1) k_mix<1>(arg, sm, bar_id, bar_n);
    else k_mix<2>(arg, sm, bar_id, bar_n);
    break;
  case T_BANK:
    k_bank(arg, sm, bar_id, bar_n);
    break;
  case T_BLOCK:
    k_block(arg, sm);
    break;
  case T_STAGE:
    switch (arg->K) {
    case 1: k_stage<1>(arg, sm, bar_id, bar_n); break;
    case 2: k_stage<2>(arg, sm, bar_id, bar_n); break;
    case 3: k_stage<3>(arg, sm, bar_id, bar_n); break;
    case 4: k_stage<4>(arg, sm, bar_id, bar_n); break;
    default: k_stage<6>(arg, sm, bar_id, bar_n); break;
    }
    break;
  case T_SYNC:
    k_sync(arg, bar_id, bar_n);
    break;
  case T_FE:
    k_fe(arg, bar_id, bar_n);
    break;
  case T_BWU:
    switch (m) {
    case 12: k_bwu<1, 2>(arg, sm, bar_id, bar_n); break;
    case 42: k_bwu<4, 2>(arg, sm, bar_id, bar_n); break;
    case 44: k_bwu<4, 4>(arg, sm, bar_id, bar_n); break;
    case 84: k_bwu<8, 4>(arg, sm, bar_id, bar_n); break;
    default: k_bwu<4, 8>(arg, sm, bar_id, bar_n); break;
    }
    break;
  case T_BURST:
    switch (m) {
    case 16: k_burst<16>(arg, sm, bar_id, bar_n); break;
    case 32: k_burst<32>(arg, sm, bar_id, bar_n); break;
    case 64: k_burst<64>(arg, sm, bar_id, bar_n); break;
    default: k_burst<128>(arg, sm, bar_id, bar_n); break;
    }
    break;
  }
}
