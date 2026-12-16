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
#if S2G
constexpr uint32_t kDescC = 2; // the tensor stores' C
#endif

constexpr uint32_t BK = KSUB * ctx::tileK; // K per stage

// Committed groups (stages) a consumer keeps in flight.
constexpr uint32_t kWaitN = 1;

// Barrier numbers: full[s] = stage s landed, empty[s] = every consumer warp is
// done reading it, order[c] = consumer c may start its next tile's k loop.
// Only the producer arrives on full[s], right after it registers the stage's
// transfers (PTX mbarrier.arrive.expect_tx), so its phase completes when the
// transfers complete. The consumers arrive on empty[s] without blocking and
// only the producer waits on it. The order barriers are CUTLASS's
// OrderedSequenceBarrier: a consumer starts its next tile once the other has
// issued its tile's last k-step, so it never waits on a full barrier more than
// one generation ahead.
constexpr uint32_t kBarFull = 1;
constexpr uint32_t kBarEmpty = 1 + STAGES;
constexpr uint32_t kBarOrder = 1 + 2 * STAGES;
// Tensor-store epilogue: staged[c] = consumer c's warps wrote its staging
// tile, read[c] = consumer c's tensor store has read it.
constexpr uint32_t kBarStaged = kBarOrder + 2;
constexpr uint32_t kBarRead = kBarStaged + 2;
static_assert(STAGES > kWaitN && (S2G ? kBarRead + 2 : kBarOrder + 2) <= VX_CFG_NUM_BARRIERS,
              "STAGES exceeds the barrier count");
static_assert(!S2G || PPK, "S2G needs PPK");
static_assert(!PP_SYNC || (PPK && !S2G), "PP_SYNC needs PPK and no S2G");
static_assert(!PP_RS || (PP_SYNC && !SWZ && WGMMA_NRC <= 16), "PP_RS needs PP_SYNC, SWZ=0 and WGMMA_NRC <= 16");
#if S2G_SWZ
// the staging tile as 128-byte-wide swizzled panels, one tensor store each
constexpr uint32_t kPanelCols = 128 / sizeof(ctx::output_t);
constexpr uint32_t kPanels = ctx::xtileN / kPanelCols;
constexpr uint32_t kPanelBytes = VX_CFG_ISSUE_WIDTH * ctx::xtileM * 128;
static_assert(S2G && ctx::xtileN % kPanelCols == 0 && ctx::tcN * sizeof(ctx::output_t) <= 16 && ctx::tcM % 8 == 0 &&
                  sizeof(ctx::output_t) == sizeof(float),
              "S2G_SWZ needs 128-byte panels and 8-row lane blocks");
#endif
static_assert(!SWZ || (B_KMAJOR && BK * sizeof(ctx::input_t) == 128),
              "SWZ needs B_KMAJOR and 128-byte stage rows (BK = 64 fp16)");
static_assert(!PPK || (B_KMAJOR && (STAGES & (STAGES - 1)) == 0), "PPK needs B_KMAJOR and a power-of-two STAGES");

// The stages' shared-memory swizzle, named by every descriptor.
constexpr uint32_t kSwz = SWZ ? vt::smem_swizzle_128B : vt::smem_swizzle_none;
// B's descriptor: K-major rows of BK elements, or block-major.
constexpr uint32_t kLdB = B_KMAJOR ? BK * sizeof(ctx::input_t) : 0;

// Stage s: A [cta_M x BK] row-major, then B: [cta_N x BK] row-major with
// B_KMAJOR, else [BK x xtileN] block-major (KSUB tileK-slabs back to back).
struct stage_layout_t {
  ctx::input_t *smem;
  uint32_t a_elems;
  uint32_t stage_elems;
  ctx::input_t *A(uint32_t s) const { return smem + s * stage_elems; }
  ctx::input_t *B(uint32_t s) const { return smem + s * stage_elems + a_elems; }
};

#if !PP_SYNC
// One stage's KSUB WGMMAs into fragC; with zc the first reads no C.
template <bool zc>
static inline __attribute__((always_inline)) void mma_stage(ctx::fragment_acc &fragC,
                                                            ctx::input_t *A_warp,
                                                            ctx::input_t *B_stage) {
  // The stage's first descriptors; the later WGMMAs step them one tileK on
  // in the TCU.
  const auto da0 = vt::vx_make_smem_desc(A_warp, BK * sizeof(ctx::input_t), kSwz);
  const auto db0 = vt::vx_make_smem_desc(B_stage, kLdB, kSwz);
  // returns at the warpgroup's turn
  ctx::wgmma_arrive(da0, db0);
  vt::detail::unroll_for<KSUB>([&](auto kk_v) __attribute__((always_inline)) {
    constexpr uint32_t kk = decltype(kk_v)::value;
    // the last closes the stage's group
    if constexpr (kk == 0) {
      ctx::wgmma_async<kk + 1 == KSUB, zc>(fragC, da0, db0, fragC);
    } else {
      ctx::wgmma_async_step<kk + 1 == KSUB>(fragC, fragC);
    }
  });
}
#endif

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  constexpr uint32_t cta_M = VX_CFG_ISSUE_WIDTH * ctx::xtileM;
  constexpr uint32_t cta_N = ctx::xtileN;

  stage_layout_t L;
  L.smem = reinterpret_cast<ctx::input_t *>(__local_mem());
  L.a_elems = cta_M * BK;
  L.stage_elems = L.a_elems + BK * cta_N;

  const uint32_t slot = get_local_group_id();
  auto full_id = [=](uint32_t s) { return ((kBarFull + s) << 8) | slot; };
  auto empty_id = [=](uint32_t s) { return ((kBarEmpty + s) << 8) | slot; };
  auto order_id = [=](uint32_t w) { return ((kBarOrder + w) << 8) | slot; };

  // Output tiles: this CTA's own (one per CTA), or, persistent, cta_lin,
  // cta_lin + ncta, ... The ring step g runs on across tiles: tile g / psteps,
  // k-step g % psteps.
  const uint32_t tiles_x = N / cta_N;
  const uint32_t psteps = K / BK;
#if PERSIST
  const uint32_t ntiles = tiles_x * (arg->M / cta_M);
  const uint32_t cta_lin = blockIdx.y * gridDim.x + blockIdx.x;
  const uint32_t ncta = gridDim.x * gridDim.y;
  const uint32_t my_tiles = (cta_lin < ntiles) ? (ntiles - cta_lin + ncta - 1) / ncta : 0;
#else
  const uint32_t cta_lin = blockIdx.y * tiles_x + blockIdx.x;
  const uint32_t ncta = 1;
  const uint32_t my_tiles = 1;
#endif

#if PPK
  {
    constexpr uint32_t kStageBytes = (cta_M * BK + BK * cta_N) * sizeof(ctx::input_t);
    static_assert(kStageBytes % 256 == 0, "PPK: a stage is a multiple of 256 bytes");
    constexpr uint32_t kXs = kStageBytes / 256; // descriptor offset per x step
    constexpr uint32_t kXm = (STAGES - 1) << 8;  // x wraps over the ring
    const uint32_t __UNIFORM__ wr = warp_rank;
    const uint32_t __UNIFORM__ wgu = wr / VX_CFG_ISSUE_WIDTH;
    const uint32_t full0 = full_id(0);
    const uint32_t empty0 = empty_id(0);
    if (wgu == 0) {
      if (wr == 0) {
        // the producer: empty[s] of round R is waited at phase (R + 1) & 1,
        // which in round 0 is not the barrier's phase and returns at once
        auto *sa0 = reinterpret_cast<char *>(L.A(0));
        auto *sb0 = reinterpret_cast<char *>(L.B(0));
        uint32_t x = 0, p = 0;
        for (uint32_t tt = 0; tt < my_tiles; ++tt) {
          const uint32_t t = cta_lin + tt * ncta;
          const uint32_t trow = (t / tiles_x) * cta_M;
          const uint32_t tcol = (t % tiles_x) * cta_N;
          for (uint32_t k = 0; k < K; k += BK) {
            vx_barrier_wait(empty0 + x, p ^ 1);
            vx_barrier_expect_tx(full0 + x, 2);
            vx_barrier_arrive(full0 + x, 1); // the producer's arrival (arrive.expect_tx)
            const uint32_t off = x * kXs;
            vx_dxa_issue_2d_wg(kDescA, full0 + x, sa0 + off, k, trow);
            vx_dxa_issue_2d_wg(kDescB, full0 + x, sb0 + off, k, tcol);
            x = (x + 256) & kXm;
            p ^= (x == 0);
          }
        }
      }
      return;
    }
    // a consumer
    const uint32_t __UNIFORM__ c = wgu - 1;
    const uint32_t wm = wr % VX_CFG_ISSUE_WIDTH;
    const uint32_t da0 = vt::vx_make_smem_desc(L.A(0) + wm * ctx::xtileM * BK, BK * sizeof(ctx::input_t), kSwz).value;
    const uint32_t db0 = vt::vx_make_smem_desc(L.B(0), kLdB, kSwz).value;
#if PP_RS
    const uint32_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(BK);
#endif
    ctx::fragment_acc fragC;
    uint32_t j = c, i = 0;
    for (; j < my_tiles; j += 2, ++i) {
      if (c == 1) {
        vx_barrier_wait(order_id(1), i & 1);
      } else if (i >= 1) {
        vx_barrier_wait(order_id(0), (i - 1) & 1);
      }
      // psteps % STAGES == 0: every tile starts at stage 0
      uint32_t x = 0;
      uint32_t ph = ((j * psteps) / STAGES) & 1;
      auto step = [&](auto first_v) __attribute__((always_inline)) {
        constexpr bool first = decltype(first_v)::value;
        vx_barrier_wait(full0 + x, ph);
        const uint32_t off = x * kXs;
        const vt::smem_matrix_desc da{da0 + off};
#if PP_RS
        (void)da; // RS: A comes from registers
#endif
        const vt::smem_matrix_desc db{db0 + off};
#if PP_SYNC
        // Synchronous WGMMA: KSUB wgmma_sync per stage with the descriptors
        // stepped one tileK in software (as sgemm_tcu_wg_async with ASYNC=0),
        // the tile's first stage from a zeroed accumulator, and the stage
        // released after its WGMMAs have retired.
        if constexpr (first) {
          ctx::fill_fragment(fragC, 0);
        }
#if PP_RS
        // this warp's A rows of the stage (byte offset off from stage 0)
        const auto *a_rs = reinterpret_cast<const ctx::input_t *>(
            reinterpret_cast<const char *>(L.A(0) + wm * ctx::xtileM * BK) + off);
#endif
        vt::detail::unroll_for<KSUB>([&](auto kk_v) __attribute__((always_inline)) {
          constexpr uint32_t kk = decltype(kk_v)::value;
          const vt::smem_matrix_desc dbk{db.value + kk * ctx::tileK * uint32_t(sizeof(ctx::input_t))};
#if PP_RS
          ctx::fragment_a fa;
          ctx::load_matrix_sync(fa, a_rs + kk * ctx::tileK, BK, a_lane_off);
          ctx::wgmma_sync(fragC, fa, dbk, fragC);
#else
          const vt::smem_matrix_desc dak{da.value + kk * ctx::tileK * uint32_t(sizeof(ctx::input_t))};
          ctx::wgmma_sync(fragC, dak, dbk, fragC);
#endif
        });
        ctx::wgmma_sync_wait(fragC);
#else
        ctx::wgmma_arrive(da, db);
        vt::detail::unroll_for<KSUB>([&](auto kk_v) __attribute__((always_inline)) {
          constexpr uint32_t kk = decltype(kk_v)::value;
          if constexpr (kk == 0) {
            ctx::wgmma_async<kk + 1 == KSUB, first>(fragC, da, db, fragC);
          } else {
            ctx::wgmma_async_step<kk + 1 == KSUB>(fragC, fragC);
          }
        });
        ctx::wgmma_wait<kWaitN>();
#endif
        if constexpr (!first) {
          vx_barrier_arrive(empty0 + ((x - 256) & kXm), VX_CFG_ISSUE_WIDTH);
        }
        x = (x + 256) & kXm;
        ph ^= (x == 0);
      };
      step(std::true_type{});
      for (uint32_t ks = 1; ks < psteps; ++ks) {
        step(std::false_type{});
      }
      vx_barrier_arrive(order_id(1 - c), VX_CFG_ISSUE_WIDTH);
#if PP_SYNC
      ctx::wgmma_sync_wait(fragC);
#else
      ctx::wgmma_wait<0>(fragC);
#endif
      vx_barrier_arrive(empty0 + ((x - 256) & kXm), VX_CFG_ISSUE_WIDTH);
      {
        // re-read the CTA identity and the argument block (volatile reads)
        auto *a = reinterpret_cast<const kernel_arg_t *>(csr_read(VX_CSR_MSCRATCH));
        const uint32_t Nn = a->N;
        const uint32_t txs = Nn / cta_N;
#if PERSIST
        const uint32_t gx = (uint32_t)csr_read(VX_CSR_CTA_GRID_DIM_X);
        const uint32_t cl = (uint32_t)csr_read(VX_CSR_CTA_BLOCK_ID_Y) * gx + (uint32_t)csr_read(VX_CSR_CTA_BLOCK_ID_X);
        const uint32_t t = cl + j * gx * (uint32_t)csr_read(VX_CSR_CTA_GRID_DIM_Y);
#else
        const uint32_t t = cta_lin;
#endif
        const uint32_t wmr = ((uint32_t)csr_read(VX_CSR_CTA_THREAD_ID_X) / VX_CFG_NUM_THREADS) % VX_CFG_ISSUE_WIDTH;
#if S2G
        // the consumer's staging tile, behind the stage ring
        constexpr uint32_t kStageBytes = (cta_M * BK + BK * cta_N) * sizeof(ctx::input_t);
        constexpr uint32_t kStgBytes = cta_M * cta_N * sizeof(ctx::output_t);
        auto *stg = reinterpret_cast<char *>(__local_mem()) + STAGES * kStageBytes + c * kStgBytes;
        const uint32_t slot_id = (uint32_t)get_local_group_id();
        const uint32_t staged_id = ((kBarStaged + c) << 8) | slot_id;
        const uint32_t read_id = ((kBarRead + c) << 8) | slot_id;
        if (i != 0) {
          vx_barrier_wait(read_id, (i - 1) & 1);
        }
#if S2G_SWZ
        // 128-byte swizzled panels of kPanelCols columns: lane rows land in
        // distinct 16-byte chunks of the bank row, so a store packet is
        // conflict-free; the tensor stores name the same swizzle
        {
          const uint32_t lane = vx_thread_id();
          const uint32_t lrow = wmr * ctx::xtileM + lane / ctx::tcN;
          char *row0 = stg + lrow * 128 + (lane % ctx::tcN) * sizeof(ctx::output_t);
          vt::detail::unroll_for<ctx::fragment_acc::NR>([&](auto r_v) __attribute__((always_inline)) {
            constexpr uint32_t r = decltype(r_v)::value;
            constexpr uint32_t bm = r % ctx::m_steps, bn = r / ctx::m_steps;
            constexpr uint32_t col = bn * ctx::tcN;
            constexpr uint32_t panel = col / kPanelCols;
            constexpr uint32_t chunk = (col % kPanelCols) * sizeof(ctx::output_t) / 16;
            const uint32_t key = (lrow + bm * ctx::tcM) & 7;
            *reinterpret_cast<float *>(row0 + panel * kPanelBytes + bm * ctx::tcM * 128 + ((chunk ^ key) << 4)) = fragC.data[r];
          });
        }
#else
        ctx::store_matrix_sync(reinterpret_cast<ctx::output_t *>(stg) + wmr * ctx::xtileM * cta_N, fragC, cta_N);
#endif
        // every warp's rows are in the local memory's engine
        vx_barrier(staged_id, VX_CFG_ISSUE_WIDTH);
        if (wmr == 0) {
          const void *src = vx_dxa_fence_smem(stg);
#if S2G_SWZ
          vx_barrier_expect_tx(read_id, kPanels);
          vt::detail::unroll_for<kPanels>([&](auto p_v) __attribute__((always_inline)) {
            constexpr uint32_t p = decltype(p_v)::value;
            vx_dxa_store_2d_wg(kDescC, read_id, (const char *)src + p * kPanelBytes,
                               (t % txs) * cta_N + p * kPanelCols, (t / txs) * cta_M);
          });
#else
          vx_barrier_expect_tx(read_id, 1);
          vx_dxa_store_2d_wg(kDescC, read_id, src, (t % txs) * cta_N, (t / txs) * cta_M);
#endif
        }
        vx_barrier_arrive(read_id, VX_CFG_ISSUE_WIDTH);
#else
        auto pT = reinterpret_cast<ctx::output_t *>(a->C_addr) + ((t / txs) * cta_M + wmr * ctx::xtileM) * Nn + (t % txs) * cta_N;
        ctx::store_matrix_sync(pT, fragC, Nn);
#endif
      }
    }
#if S2G
    // the last tensor store has read the staging tile before the CTA's
    // shared memory is released
    if (i != 0) {
      vx_barrier_wait(((kBarRead + c) << 8) | get_local_group_id(), (i - 1) & 1);
    }
#endif
    return;
  }
#else
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  const uint32_t wg = warp_rank / VX_CFG_ISSUE_WIDTH;
  const uint32_t G = my_tiles * psteps;
  auto tile_of = [=](uint32_t g) { return cta_lin + (g / psteps) * ncta; };
  if (wg == 0) {
    // the producer: every stage of the ring, in order; a refill waits for the
    // consumers' release of the stage's previous step
    if (warp_rank == 0) {
      for (uint32_t g = 0; g < G; ++g) {
        const uint32_t s = g % STAGES;
        if (g >= STAGES) {
          vx_barrier_wait(empty_id(s), ((g - STAGES) / STAGES) & 1);
        }
        const uint32_t t = tile_of(g);
        const uint32_t trow = (t / tiles_x) * cta_M;
        const uint32_t tcol = (t % tiles_x) * cta_N;
        const uint32_t k = (g % psteps) * BK;
        vx_barrier_expect_tx(full_id(s), 2);
        vx_barrier_arrive(full_id(s), 1); // the producer's arrival (arrive.expect_tx)
        vx_dxa_issue_2d_wg(kDescA, full_id(s), L.A(s), k, trow);
#if B_KMAJOR
        vx_dxa_issue_2d_wg(kDescB, full_id(s), L.B(s), k, tcol);
#else
        vx_dxa_issue_2d_wg(kDescB, full_id(s), L.B(s), tcol, k);
#endif
      }
    }
    return;
  }
  {
    // a consumer: its warpgroup's tiles j = c, c + 2, ... of the CTA's
    const uint32_t c = wg - 1;
    const uint32_t wm = warp_rank % VX_CFG_ISSUE_WIDTH;
    ctx::fragment_acc fragC;
    auto pp_step = [&](uint32_t g, uint32_t g0, auto zc_v) __attribute__((always_inline)) {
      constexpr bool zc = decltype(zc_v)::value;
      const uint32_t s = g % STAGES;
      vx_barrier_wait(full_id(s), (g / STAGES) & 1);
      mma_stage<zc>(fragC, L.A(s) + wm * ctx::xtileM * BK, L.B(s));
      ctx::wgmma_wait<kWaitN>();
      if (g >= g0 + kWaitN) {
        vx_barrier_arrive(empty_id((g - kWaitN) % STAGES), VX_CFG_ISSUE_WIDTH);
      }
    };
    for (uint32_t j = c, i = 0; j < my_tiles; j += 2, ++i) {
      const uint32_t g0 = j * psteps;
      // the other consumer has issued tile j - 1's k loop
      if (c == 1) {
        vx_barrier_wait(order_id(1), i & 1);
      } else if (i >= 1) {
        vx_barrier_wait(order_id(0), (i - 1) & 1);
      }
      // a tile's first WGMMA computes D = A x B, reading no C
      pp_step(g0, g0, std::true_type{});
      for (uint32_t ks = 1; ks < psteps; ++ks) {
        pp_step(g0 + ks, g0, std::false_type{});
      }
      vx_barrier_arrive(order_id(1 - c), VX_CFG_ISSUE_WIDTH);
      ctx::wgmma_wait<0>(fragC);
      // the tile's last kWaitN stages are read
      for (uint32_t r = g0 + psteps - kWaitN; r < g0 + psteps; ++r) {
        vx_barrier_arrive(empty_id(r % STAGES), VX_CFG_ISSUE_WIDTH);
      }
      const uint32_t t = tile_of(g0);
      auto pT = pC + ((t / tiles_x) * cta_M + wm * ctx::xtileM) * N + (t % tiles_x) * cta_N;
      ctx::store_matrix_sync(pT, fragC, N);
    }
  }
#endif
}
