#include "common.h"
#include <vx_spawn2.h>

#include <vx_barrier.h>
#include <vx_dxa.h>
#include <vx_intrinsics.h>
#include <vx_tensor.h>

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC, vt::ldst_matrix_enabled>;

// DXA descriptor slots (programmed by the host).
constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;

constexpr uint32_t BK = KSUB * ctx::tileK; // K per stage

static_assert(STAGES >= 1 && 2 * STAGES <= VX_CFG_NUM_BARRIERS, "STAGES exceeds the barrier count");

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  const uint32_t N = arg->N;

  // Warp 0 is the producer, the others are consumers.
  const uint32_t warp_rank = threadIdx.x / VX_CFG_NUM_THREADS;
  const uint32_t num_warps = get_num_sub_groups();
  const uint32_t num_consumers = num_warps - 1;

  // CTA tile
  const uint32_t cta_M = num_consumers * ctx::xtileM;
  const uint32_t tile_row = blockIdx.y * cta_M;
  const uint32_t tile_col = blockIdx.x * ctx::xtileN;

  // Stage s: A [cta_M x BK] row-major, then B, [BK x xtileN] block-major or
  // [xtileN x BK] K-major.
  auto smem = reinterpret_cast<ctx::input_t *>(__local_mem());
  const uint32_t a_elems = cta_M * BK;
  const uint32_t stage_elems = a_elems + BK * ctx::xtileN;
  auto stage_a = [=](uint32_t s) { return smem + s * stage_elems; };
  auto stage_b = [=](uint32_t s) { return smem + s * stage_elems + a_elems; };

  // k-step g uses stage g % STAGES. Barriers of a stage: full, its two
  // transfers landed; empty, every consumer is done with it.
  const uint32_t num_steps = arg->K / BK;
  constexpr uint32_t kFull = 0;
  constexpr uint32_t kEmpty = STAGES;
  auto bar_of = [](uint32_t kind, uint32_t g) { return ((kind + g % STAGES) << 8) | get_local_group_id(); };

#if ASYNC == 3
  // `empty` is a ring of WGMMA groups: the consumers' group g is k-step g.
  constexpr uint32_t kOwnBarriers = STAGES;
  vt::wg_groups<STAGES> groups(kEmpty, num_consumers, num_warps);
#else
  constexpr uint32_t kOwnBarriers = 2 * STAGES;
#endif

  // bit b: the phase barrier b's first generation opens in
  uint32_t phases = 0;
  for (uint32_t b = 0; b < kOwnBarriers; ++b) {
    phases |= vt::wg_barrier_init(bar_of(b, 0), num_warps) << b;
  }
  auto phase_of = [&](uint32_t kind, uint32_t g) { return ((phases >> (kind + g % STAGES)) ^ (g / STAGES)) & 1; };

  auto wait = [&](uint32_t kind, uint32_t g) {
#if ASYNC >= 2
    vt::wg_wait(bar_of(kind, g), phase_of(kind, g));
#else
    vx_barrier_wait(bar_of(kind, g), phase_of(kind, g));
#endif
  };
  auto wait_empty = [&](uint32_t g) {
#if ASYNC == 3
    groups.wait(g);
#else
    wait(kEmpty, g);
#endif
  };

  if (warp_rank == 0) {
    for (uint32_t g = 0; g < num_steps; ++g) {
      const uint32_t s = g % STAGES;
      const uint32_t k = g * BK;
      // Open the next `full` as soon as the stage's last transfers landed, so
      // the reload follows `empty` at once.
      const uint32_t full = bar_of(kFull, g);
      if (g >= STAGES) {
        wait(kFull, g - STAGES);
      }
      vx_barrier_expect_tx(full, 2);
      vx_barrier_arrive(full, 1);
      if (g >= STAGES) {
        wait_empty(g - STAGES);
#if LATE
        auto words = reinterpret_cast<volatile uint32_t *>(stage_a(s));
        const uint32_t count = stage_elems * sizeof(ctx::input_t) / sizeof(uint32_t);
        for (uint32_t i = threadIdx.x; i < count; i += VX_CFG_NUM_THREADS) {
          words[i] = 0x5a5a5a5a;
        }
        vx_fence(); // before the reload
#endif
      }
      vx_dxa_issue_2d_wg(kDescA, full, stage_a(s), k, tile_row);
#if B_KMAJOR
      vx_dxa_issue_2d_wg(kDescB, full, stage_b(s), k, tile_col);
#else
      vx_dxa_issue_2d_wg(kDescB, full, stage_b(s), tile_col, k);
#endif
    }
    // Every generation is waited for, so the next CTA finds the barriers idle.
    for (uint32_t g = (num_steps > STAGES) ? num_steps - STAGES : 0; g < num_steps; ++g) {
      wait_empty(g);
    }
    return;
  }

  const uint32_t rank = warp_rank - 1;

  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);

  for (uint32_t g = 0; g < num_steps; ++g) {
    const uint32_t s = g % STAGES;
#if ASYNC == 2
    const auto release = vt::wg_make_arrival(bar_of(kEmpty, g), num_consumers, phase_of(kEmpty, g));
#elif ASYNC < 2
    const uint32_t empty = bar_of(kEmpty, g);
#endif
    wait(kFull, g);

#if LATE
    if (g % num_consumers == rank) {
      const uint32_t t0 = csr_read(VX_CSR_MCYCLE);
      while (uint32_t(csr_read(VX_CSR_MCYCLE)) - t0 < LATE) {
      }
    }
#endif

    vt::detail::unroll_for<KSUB>([&](auto i) __attribute__((always_inline)) {
      constexpr uint32_t k = decltype(i)::value * ctx::tileK;
      auto desc_a = vt::vx_make_smem_desc(stage_a(s) + rank * ctx::xtileM * BK + k, BK * sizeof(ctx::input_t));
#if B_KMAJOR
      auto desc_b = vt::vx_make_smem_desc(stage_b(s) + k, BK * sizeof(ctx::input_t));
#else
      auto desc_b = vt::vx_make_smem_desc(stage_b(s) + k * ctx::xtileN, 0);
#endif
#if ASYNC
      ctx::wgmma_async(fragC, desc_a, desc_b, fragC);
#else
      ctx::wgmma_sync(fragC, desc_a, desc_b, fragC);
#endif
    });

    // Unconditional: a branch here would resolve, and the commit be fetched,
    // only after the WGMMA before it has issued.
#if ASYNC == 3
    groups.commit_group();
#if WAITN >= 0
    groups.wait_group<WAITN>();
#endif
#elif ASYNC == 2
    vt::wg_commit(release);
#else
    vx_barrier_arrive(empty, num_consumers);
#endif
  }

  auto pTileC = pC + (tile_row + rank * ctx::xtileM) * N + tile_col;
  ctx::store_matrix_sync(pTileC, fragC, N);
}
