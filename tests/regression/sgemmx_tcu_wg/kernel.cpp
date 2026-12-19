#include "common.h"
#include <vx_spawn2.h>

#include <vx_barrier.h>
#include <vx_dxa.h>
#include <vx_intrinsics.h>
#include <vx_tensor.h>

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC, vt::ldst_matrix_enabled>;

// DXA descriptor slots (programmed by the host).
#if USE_DXA
constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;
#endif

constexpr uint32_t kWG = VX_CFG_ISSUE_WIDTH;       // warps per warpgroup
static_assert(ctx::tileK == vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, WGMMA_NRC>::tileK,
              "common.h sizes kKSUB on the context's WGMMA tile");
constexpr uint32_t BK = kKSUB * ctx::tileK;         // K per stage
constexpr uint32_t kCtaM = kWG * ctx::xtileM;      // a consumer's tile
constexpr uint32_t kCtaN = ctx::xtileN;
constexpr uint32_t kStageA = kCtaM * BK;           // elements
constexpr uint32_t kStage = kStageA + kCtaN * BK;  // elements

// Barriers: full[s], stage s landed (the producer's arrival and its two
// transfers, PTX mbarrier.arrive.expect_tx); consumer c's commit-group ring,
// whose group per k-step completes once the step's WGMMAs have read their
// stage (the stage's release); order[c], consumer c may start its next
// tile's k loop (CUTLASS's OrderedSequenceBarrier), so the consumers' k loops
// alternate and a consumer never waits on a full barrier more than one
// generation ahead.
constexpr uint32_t kBarFull = 1;
constexpr uint32_t kBarRing = kBarFull + kSTAGES;
constexpr uint32_t kBarOrder = kBarRing + 2 * kSTAGES;
static_assert(kBarOrder + 2 <= VX_CFG_NUM_BARRIERS, "kSTAGES exceeds the barrier count");
static_assert((kSTAGES & (kSTAGES - 1)) == 0, "kSTAGES is a power of two");
constexpr uint32_t kProd = USE_DXA ? 1 : kProdWG * kWG; // producer warps
#if !USE_DXA
// the LSU producer's stage copy: producer thread p owns words p, p + kP, ...
// of the stage's A rows and of its B rows
constexpr uint32_t kRowW = BK * sizeof(ctx::input_t) / 4; // words per staged row
constexpr uint32_t kAw = kCtaM * kRowW;
constexpr uint32_t kBw = kCtaN * kRowW;
constexpr uint32_t kP = kProd * VX_CFG_NUM_THREADS;
#endif

using ring_t = ctx::commit_groups<kSTAGES>;

#if defined(SWIZZLE) && SWIZZLE && !defined(VX_CFG_TCU_SWIZZLE_ENABLE)
#error "SWIZZLE=1 needs VX_CFG_TCU_SWIZZLE_ENABLE"
#endif
static_assert(!kSwizzle || kSwizzleFits, "a swizzled operand's rows are at most an LMEM bank row apart");

#if !USE_DXA
// Where the LSU producer stores the staged word at row-major place `p`.
static inline __attribute__((always_inline)) uint32_t *stage_word(uint32_t *p) {
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  if constexpr (kSwizzle) {
    return ctx::swizzle(p);
  }
#endif
  return p;
}
// The swizzle's permutation repeats every period of bank rows: a lane's words,
// kP apart, then move alike, and one place per lane and operand serves them all.
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
constexpr uint32_t kSwizzlePeriod = ctx::swizzle_columns * ctx::swizzle_row_bytes;
#else
constexpr uint32_t kSwizzlePeriod = 4;
#endif
constexpr bool kLaneSwizzle = (kP * 4) % kSwizzlePeriod == 0;
#endif

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;
  const uint32_t warp_rank = threadIdx.x / VX_CFG_NUM_THREADS;
  const uint32_t wg = warp_rank / kWG;
  // warpgroups 1 and 2 consume; warpgroup 0 and, without DXA, warpgroup 3 produce
  const bool producer = wg == 0 || (!USE_DXA && wg > 2);
  const uint32_t prod_warp = (USE_DXA || wg == 0) ? warp_rank : warp_rank - 2 * kWG;
  if (producer && prod_warp >= kProd) {
    return;
  }
  constexpr uint32_t kUsers = kProd + 2 * kWG;  // warps that use the full barriers

  auto smem = reinterpret_cast<ctx::input_t *>(__local_mem());
  const uint32_t slot = get_local_group_id();
  auto bar_id = [=](uint32_t b) { return (b << 8) | slot; };

  // Output tiles: this CTA's own, or, persistent, cta_lin, cta_lin + ncta,
  // ... Global k-step g of the ring is tile g / psteps, k-step g % psteps,
  // on stage g % kSTAGES.
  const uint32_t tiles_x = N / kCtaN;
  const uint32_t psteps = K / BK;
#if PERSIST
  const uint32_t ntiles = tiles_x * (arg->M / kCtaM);
  const uint32_t cta_lin = blockIdx.y * gridDim.x + blockIdx.x;
  const uint32_t ncta = gridDim.x * gridDim.y;
  const uint32_t my_tiles = (cta_lin < ntiles) ? (ntiles - cta_lin + ncta - 1) / ncta : 0;
#else
  const uint32_t cta_lin = blockIdx.y * tiles_x + blockIdx.x;
  const uint32_t ncta = 1;
  const uint32_t my_tiles = 1;
#endif

  // bit s: the phase full[s]'s first generation opens in
  uint32_t full_ph = 0;
  for (uint32_t s = 0; s < kSTAGES; ++s) {
    full_ph |= vt::barrier_init(bar_id(kBarFull + s), kUsers) << s;
  }

  if (producer) {
    // the producer: both consumers' rings, which it waits on to refill a stage
    ring_t ring0(kBarRing, get_local_group_id(), kWG, kWG + kProd);
    ring_t ring1(kBarRing + kSTAGES, get_local_group_id(), kWG, kWG + kProd);
#if !USE_DXA
    const uint32_t prod_lane = prod_warp * VX_CFG_NUM_THREADS + vx_thread_id();
#endif
    uint32_t g = 0;
    for (uint32_t j = 0; j < my_tiles; ++j) {
      const uint32_t t = cta_lin + j * ncta;
      const uint32_t trow = (t / tiles_x) * kCtaM;
      const uint32_t tcol = (t % tiles_x) * kCtaN;
      for (uint32_t ks = 0; ks < psteps; ++ks, ++g) {
        const uint32_t s = g % kSTAGES;
        if (g >= kSTAGES) {
          // the stage's previous k-step: its consumer's group of it
          const uint32_t gp = g - kSTAGES;
          const uint32_t jp = gp / psteps;
          const uint32_t gl = (jp / 2) * psteps + gp % psteps;
          if (jp & 1) {
            ring1.wait(gl);
          } else {
            ring0.wait(gl);
          }
#if LATE
          // the stage is released: poison it, so a release before every
          // consumer warp's WGMMAs have read it gives a wrong result
          auto words = reinterpret_cast<volatile uint32_t *>(smem + s * kStage);
          for (uint32_t i = vx_thread_id(); i < kStage * sizeof(ctx::input_t) / 4; i += VX_CFG_NUM_THREADS) {
            words[i] = 0x5a5a5a5a;
          }
          vx_fence(); // before the reload
#endif
        }
#if USE_DXA
        const uint32_t full = bar_id(kBarFull + s);
        vx_barrier_arrive_expect_tx(full, 1, 2);
        auto stage = smem + s * kStage;
        vx_dxa_issue_2d_wg(kDescA, full, stage, ks * BK, trow);
        vx_dxa_issue_2d_wg(kDescB, full, stage + kStageA, ks * BK, tcol);
#else
        {
          const uint32_t ldw = K * sizeof(ctx::input_t) / 4; // words per global row
          auto gA = reinterpret_cast<const uint32_t *>(uintptr_t(arg->A_addr)) + trow * ldw + ks * kRowW;
          auto gB = reinterpret_cast<const uint32_t *>(uintptr_t(arg->B_addr)) + tcol * ldw + ks * kRowW;
          auto sw = reinterpret_cast<uint32_t *>(smem + s * kStage);
          auto dA = stage_word(sw + prod_lane);
          auto dB = stage_word(sw + kAw + prod_lane);
#pragma unroll
          for (uint32_t i = 0; i < (kAw + kP - 1) / kP; ++i) {
            const uint32_t w = prod_lane + i * kP;
            if (kAw % kP == 0 || w < kAw) {
              *(kLaneSwizzle ? dA + i * kP : stage_word(sw + w)) = gA[(w / kRowW) * ldw + (w % kRowW)];
            }
          }
        #pragma unroll
          for (uint32_t i = 0; i < (kBw + kP - 1) / kP; ++i) {
            const uint32_t w = prod_lane + i * kP;
            if (kBw % kP == 0 || w < kBw) {
              *(kLaneSwizzle ? dB + i * kP : stage_word(sw + kAw + w)) = gB[(w / kRowW) * ldw + (w % kRowW)];
            }
          }
          vx_fence(); // the stage's stores land before the arrival
          vx_barrier_arrive(bar_id(kBarFull + s), kProd);
        }
#endif
      }
    }
    // every release is waited for, so the next CTA finds the rings idle
    for (uint32_t gp = (g > kSTAGES) ? g - kSTAGES : 0; gp < g; ++gp) {
      const uint32_t jp = gp / psteps;
      const uint32_t gl = (jp / 2) * psteps + gp % psteps;
      if (jp & 1) {
        ring1.wait(gl);
      } else {
        ring0.wait(gl);
      }
    }
    return;
  }

  // a consumer: tiles j = c, c + 2, ... of the CTA's
  const uint32_t c = wg - 1;
  const uint32_t wm = warp_rank % kWG;
  ring_t ring(kBarRing + c * kSTAGES, get_local_group_id(), kWG, kWG + kProd);
  // bit c: the phase order[c]'s first generation opens in
  uint32_t order_ph = 0;
  for (uint32_t o = 0; o < 2; ++o) {
    order_ph |= vt::barrier_init(bar_id(kBarOrder + o), 2 * kWG) << o;
  }
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  const uint32_t a_off = wm * ctx::xtileM * BK;
  ctx::fragment_acc fragC;
  for (uint32_t j = c, i = 0; j < my_tiles; j += 2, ++i) {
    // the other consumer has issued tile j - 1's k loop
    if (c == 1) {
      vt::barrier_wait(bar_id(kBarOrder + 1), ((order_ph >> 1) ^ i) & 1);
    } else if (i >= 1) {
      vt::barrier_wait(bar_id(kBarOrder), (order_ph ^ (i - 1)) & 1);
    }
    // zeroed from x0: every FP register holds an accumulator, so a 0.0
    // constant would have to live on the stack
    #pragma unroll
    for (uint32_t r = 0; r < ctx::fragment_acc::NR; ++r) {
      __asm__ volatile("fmv.w.x %0, zero" : "=f"(fragC.data[r]));
    }
    for (uint32_t g = j * psteps; g < (j + 1) * psteps; ++g) {
      const uint32_t s = g % kSTAGES;
      vt::barrier_wait(bar_id(kBarFull + s), ((full_ph >> s) ^ (g / kSTAGES)) & 1);
      auto stage = smem + s * kStage;
#if LATE
      // one warp of the warpgroup starts the step late, so its group
      // completes only after that warp's WGMMAs have read the stage
      if (g % kWG == wm) {
        const uint32_t t0 = csr_read(VX_CSR_MCYCLE);
        while (uint32_t(csr_read(VX_CSR_MCYCLE)) - t0 < LATE) {
        }
      }
#endif
      vt::unroll_for<kKSUB>([&](auto kk_v) __attribute__((always_inline)) {
        constexpr uint32_t k = decltype(kk_v)::value * ctx::tileK;
        const auto desc_a = vt::vx_make_smem_desc(stage + a_off + k, BK * sizeof(ctx::input_t), kSwizzle);
        const auto desc_b = vt::vx_make_smem_desc(stage + kStageA + k, BK * sizeof(ctx::input_t), kSwizzle);
        ctx::mma_async(fragC, desc_a, desc_b, fragC);
      });
      // the step's group releases its stage once its WGMMAs have read it
      ring.commit_group();
      ring.wait_group<1>();
    }
    // the other consumer may start its next tile, j + 1: arrives once this
    // tile's WGMMAs have read their operands. With no tile j + 1 nobody waits,
    // so no arrival is left in flight when the CTA exits.
    const uint32_t o = 1 - c;
    if (j + 1 < my_tiles) {
      ctx::commit(vt::make_arrival(bar_id(kBarOrder + o), kWG, ((order_ph >> o) ^ i) & 1));
    }
    const uint32_t t = cta_lin + j * ncta;
    auto pT = pC + ((t / tiles_x) * kCtaM + wm * ctx::xtileM) * N + (t % tiles_x) * kCtaN;
    ctx::store_matrix_sync(pT, fragC, N);
  }
}
