#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_umma.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include <vx_print.h>

// The UMMA engine by itself: the CTA stages `slabs` K steps of A and
// B into shared memory once, and one warp then issues nothing but tc.mma, each
// a K step that reads its A and B from shared memory again and accumulates
// into the same TMEM columns. A tc.commit after the last op signals completion.
namespace vt = vortex::tensor;
namespace tm = vortex::tmem;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, UMMA_NRC>;
using wg_cfg = vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, UMMA_NRC>;

// One K step: fedpK words per A row and per B column.
constexpr uint32_t kStepBytes = wg_cfg::fedpK * 4;

// Where a warp stores the staged word at row-major address `p`.
static inline __attribute__((always_inline)) uint32_t* stage_word(uint32_t* p) {
#if SWIZZLE != 0
  return ctx::swizzle(p);
#else
  return p;
#endif
}

// The tc.commits on the done barrier, each one arrival beside the warps',
// and the count each carries (another count than the barrier's is a negative
// control for the tc.commit count check).
#ifndef UMMA_COMMITS
#define UMMA_COMMITS 1
#endif
#ifndef UMMA_COMMIT_COUNT
#define UMMA_COMMIT_COUNT (num_warps + UMMA_COMMITS)
#endif

// MODE_CONTEND: while warp 0 streams tc.mma, warp 1 issues one tc.mma of its
// own and warp 2 one warp MMA; each prints how long it waited.
using wctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE>;

static inline __attribute__((always_inline)) uint32_t cycle_now() {
  uint32_t t;
  __asm__ volatile("csrr %0, mcycle" : "=r"(t) : : "memory");
  return t;
}

// mcycle once `dep` is written: the move waits for it, and the read issues after the move.
static inline __attribute__((always_inline)) uint32_t cycle_after(float dep) {
  uint32_t t, x;
  __asm__ volatile("mv %1, %2\n\tcsrr %0, mcycle" : "=r"(t), "=&r"(x) : "r"(dep) : "memory");
  return t;
}

// A TMEM register group at x0 names x0 for each register, as the wide and
// matrix groups do: a tmem.ld into it writes nothing, and a tmem.st of it
// stores zeros. taddr is the warp's lanes at columns that hold C. Returns the
// thread's errors: x1..x7 changed by the load, or a loaded word not zero.
static inline __attribute__((always_inline)) uint32_t check_tmem_x0(uint32_t taddr) {
  // vx_tmem_ld.f x0, (taddr), 8 between two snapshots of x1..x7
  uintptr_t d, s1, s2, s3, s4;
  __asm__ volatile(
    "li t0, 0x51\n\t"
    "li t1, 0x52\n\t"
    "li t2, 0x53\n\t"
    "mv %[s1], ra\n\t"
    "mv %[s2], sp\n\t"
    "mv %[s3], gp\n\t"
    "mv %[s4], tp\n\t"
    ".insn r 0x0b, 4, 5, x0, %[ta], x7\n\t"
    "xor %[d], ra, %[s1]\n\t"
    "xor %[s1], sp, %[s2]\n\t"
    "or %[d], %[d], %[s1]\n\t"
    "xor %[s1], gp, %[s3]\n\t"
    "or %[d], %[d], %[s1]\n\t"
    "xor %[s1], tp, %[s4]\n\t"
    "or %[d], %[d], %[s1]\n\t"
    "addi %[s1], t0, -0x51\n\t"
    "or %[d], %[d], %[s1]\n\t"
    "addi %[s1], t1, -0x52\n\t"
    "or %[d], %[d], %[s1]\n\t"
    "addi %[s1], t2, -0x53\n\t"
    "or %[d], %[d], %[s1]"
    : [d] "=&r"(d), [s1] "=&r"(s1), [s2] "=&r"(s2), [s3] "=&r"(s3), [s4] "=&r"(s4)
    : [ta] "r"(taddr)
    : "x1", "t0", "t1", "t2", "memory");
  uint32_t errors = (d != 0);
  // vx_tmem_st.f x0, (taddr), 8 (x1..x7 hold nonzero values), then load back
  __asm__ volatile(
    "li t0, 0x51\n\t"
    "li t1, 0x52\n\t"
    "li t2, 0x53\n\t"
    ".insn r 0x0b, 5, 5, x0, %[ta], x7"
    :
    : [ta] "r"(taddr)
    : "t0", "t1", "t2", "memory");
  tm::wait_st();
  auto g = __builtin_riscv_vx_tmem_ld_8(taddr, 1);
  for (uint32_t r = 0; r < 8; ++r) {
    errors += (__builtin_bit_cast(uint32_t, float(g[r])) != 0);
  }
  return errors;
}

// The run itself. kContend adds MODE_CONTEND's two warps; the other modes
// branch on the mode once, at the kernel's entry.
template <bool kContend>
static inline __attribute__((always_inline)) void run(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t tid = threadIdx.x;
  const uint32_t num_threads = blockDim.x;
  const uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  const uint32_t num_warps = num_threads / VX_CFG_NUM_THREADS;
  const uint32_t cta = blockIdx.x;
  const uint32_t N = arg->N;
  const uint32_t slabs = arg->slabs;
  const uint32_t mode = arg->mode;

  const uint32_t cta_M = num_warps * ctx::xtileM;
  const uint32_t a_bytes = cta_M * kStepBytes;  // one slab of A
  const uint32_t b_bytes = N * kStepBytes;      // one slab of B
  const uint32_t src_words = slabs * (a_bytes + b_bytes) / 4;

  auto lmem = reinterpret_cast<uint8_t*>(__local_mem());
  auto tmem_slot = reinterpret_cast<volatile uint32_t*>(lmem);
  auto smem = reinterpret_cast<uint32_t*>(lmem + TMEM_SLOT_BYTES);
  auto src = reinterpret_cast<const uint32_t*>(arg->src_addr) + cta * src_words;

  const uint32_t cta_id = get_local_group_id();
  const uint32_t sync_bar = cta_id | (0 << 8);
  const uint32_t done_bar = cta_id | (1 << 8);

  const uint32_t a_cols = (mode == MODE_A_TMEM) ? slabs * wg_cfg::fedpK : 0;
  const uint32_t tmem_cols = tm::alloc_cols(kContend ? 2 * N : N + a_cols);
  if (warp_rank == 0) {
    uint32_t col = tm::alloc(tmem_cols);
    if (vx_thread_id() == 0) {
      *tmem_slot = col;
    }
  }
  // Stage the slabs four words per thread at a time: the four loads issue
  // before the first store, so their latencies overlap instead of each word
  // waiting for its own load.
  uint32_t i = tid;
  for (; i + 3 * num_threads < src_words; i += 4 * num_threads) {
    const uint32_t w0 = src[i];
    const uint32_t w1 = src[i + num_threads];
    const uint32_t w2 = src[i + 2 * num_threads];
    const uint32_t w3 = src[i + 3 * num_threads];
    *stage_word(&smem[i]) = w0;
    *stage_word(&smem[i + num_threads]) = w1;
    *stage_word(&smem[i + 2 * num_threads]) = w2;
    *stage_word(&smem[i + 3 * num_threads]) = w3;
  }
  for (; i < src_words; i += num_threads) {
    *stage_word(&smem[i]) = src[i];
  }
  vx_barrier(sync_bar, num_warps);
  const uint32_t taddr = *tmem_slot;
#ifdef TMEM_A_LAST
  const uint32_t a_col = taddr + tmem_cols - a_cols;
#else
  const uint32_t a_col = taddr + N;
#endif

  if (warp_rank == 0) {
    const uint32_t a_off = vt::smem_offset(smem);
    const uint32_t b_off = a_off + slabs * a_bytes;
    const uint32_t ldb = kStepBytes;
    const uint32_t b_step = b_bytes;
    const uint32_t n_frag = N / ctx::tcN;
    const uint32_t iters = arg->iters;
    const uint32_t cp_batch = arg->cp_batch;
    if (mode == MODE_A_TMEM) {
      for (uint32_t i = 0; i < iters; ++i) {
        uint32_t s = i & (slabs - 1);
        if ((s & (cp_batch - 1)) == 0) {
#ifdef UMMA_CP_OVERRUN
          const auto last_row = csr_read_nv(VX_CSR_LOCAL_MEM_BASE) + VX_CFG_LMEM_SIZE
                              - VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8);
          vortex::umma::cp(a_col, reinterpret_cast<void*>(last_row), wg_cfg::fedpK);
#else
          vortex::umma::cp(a_col + s * wg_cfg::fedpK, reinterpret_cast<uint8_t*>(smem) + s * a_bytes,
                 cp_batch * wg_cfg::fedpK);
#endif
        }
        vortex::umma::mma(vt::make_idesc<vt::ITYPE>(n_frag, taddr, i == 0),
                tm::tmem_col{a_col + s * wg_cfg::fedpK},
                vt::smem_desc(b_off + s * b_step, ldb));
      }
    } else {
      for (uint32_t i = 0; i < iters; ++i) {
        uint32_t s = i & (slabs - 1);
        vortex::umma::mma(vt::make_idesc<vt::ITYPE>(n_frag, taddr, i == 0),
                vt::smem_desc(a_off + s * a_bytes, kStepBytes, SWIZZLE != 0),
                vt::smem_desc(b_off + s * b_step, ldb, SWIZZLE != 0));
      }
    }
    for (uint32_t c = 0; c < UMMA_COMMITS; ++c)
      vortex::umma::commit(done_bar, UMMA_COMMIT_COUNT);
  }
  // Start once warp 0's stream fills the op queue.
  [[maybe_unused]] uint32_t contend_cycles = 0;
  if constexpr (kContend) {
    if (warp_rank == 1 || warp_rank == 2) {
      uint32_t t_start = cycle_now();
      while (cycle_now() - t_start < 512) {
      }
    }
    if (warp_rank == 1) {
      const uint32_t wait_bar = cta_id | (2 << 8);
      const uint32_t a_off = vt::smem_offset(smem);
      const uint32_t b_off = a_off + slabs * a_bytes;
      uint32_t t0 = cycle_now();
      vortex::umma::mma(vt::make_idesc<vt::ITYPE>(N / ctx::tcN, taddr + N, true),
              vt::smem_desc(a_off, kStepBytes), vt::smem_desc(b_off, kStepBytes));
      vortex::umma::commit(wait_bar, 2);
      vx_barrier(wait_bar, 2);
      contend_cycles = cycle_now() - t0;
    }
    if (warp_rank == 2) {
      wctx::fragment_a fA;
      wctx::fragment_b fB;
      wctx::fragment_acc fC;
      wctx::fill_fragment(fA, 0);
      wctx::fill_fragment(fB, 0);
      wctx::fill_fragment(fC, 1);
      uint32_t t0 = cycle_now();
      wctx::mma_sync(fC, fA, fB, fC);
      float all = 0;
      for (uint32_t r = 0; r < wctx::fragment_acc::NR; ++r) {
        all += fC.data[r];
      }
      contend_cycles = cycle_after(all) - t0;
    }
  }
  vx_barrier(done_bar, num_warps + UMMA_COMMITS);
  if constexpr (kContend) {
    if ((warp_rank == 1 || warp_rank == 2) && vx_thread_id() == 0) {
      vx_printf("UMMA_CONTEND: %s waited %d cycles\n", (warp_rank == 1) ? "tc.mma from block 1" : "warp MMA on block 2",
                int(contend_cycles));
    }
  }

  // Warp r drains its block's lanes, M rows [r*xtileM, (r+1)*xtileM).
  const uint32_t lane = tm::warp_lane();
  auto pC = reinterpret_cast<ctx::output_t*>(arg->C_addr) + (cta * cta_M + lane) * N;
  for (uint32_t c = 0; c < N; c += ctx::xtileN) {
    ctx::fragment_acc fragC;
    tm::load<tm::FRAGMENT>(fragC, tm::make_taddr(lane, taddr + c));
    ctx::store_matrix_sync(pC + c, fragC, N);
  }
  // The drained columns still hold C (nonzero): the x0-group check reuses them.
  reinterpret_cast<uint32_t*>(arg->x0_err_addr)[cta * num_threads + tid] = check_tmem_x0(tm::make_taddr(lane, taddr));

  vx_barrier(sync_bar, num_warps);
  if (warp_rank == 0) {
#ifdef TMEM_BAD_FREE
    tm::dealloc(taddr + TMEM_BAD_FREE, 32);
#elif !defined(TMEM_SKIP_FREE)
    tm::dealloc(taddr, tmem_cols);
#endif
  }
}

// Out of line, so that the other modes' path saves no registers for its call.
static __attribute__((noinline)) void run_contend(kernel_arg_t* __UNIFORM__ arg) {
  run<true>(arg);
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  if (arg->mode == MODE_CONTEND) {
    run_contend(arg);
    return;
  }
  run<false>(arg);
}
