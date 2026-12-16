#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>
#include <vx_dxa.h>
#include <vx_barrier.h>

namespace vt = vortex::tensor;
// WGMMA accumulator; is_sparse=true (A is 2:4 compressed in smem)
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, true, WGMMA_NRC, vt::ldst_matrix_enabled>;

#if SP_PP
// Stage s: A [cta_M x BK/2] compressed row-major, B [cta_N x BK] K-major,
// both in the 128-byte swizzle, then each consumer warp's metadata for the
// stage's KSUB WGMMAs.
constexpr uint32_t kDescA    = 0;
constexpr uint32_t kDescB    = 1;
constexpr uint32_t kDescMeta = 2;
constexpr uint32_t kNW    = VX_CFG_ISSUE_WIDTH; // warps per warpgroup
constexpr uint32_t BK     = KSUB * ctx::tileK;
constexpr uint32_t cta_M  = kNW * ctx::xtileM;
constexpr uint32_t cta_N  = ctx::xtileN;
constexpr uint32_t kMetaBytes = ctx::wg_sp_meta_bytes; // per warp per WGMMA
constexpr uint32_t kABytes = cta_M * (BK / 2) * sizeof(ctx::input_t);
constexpr uint32_t kBBytes = cta_N * BK * sizeof(ctx::input_t);
constexpr uint32_t kMBytes = kNW * KSUB * kMetaBytes;
constexpr uint32_t kStageBytes = kABytes + kBBytes + kMBytes;
constexpr uint32_t kWaitN = 1;
constexpr uint32_t kBarFull  = 1;
constexpr uint32_t kBarEmpty = 1 + STAGES;
constexpr uint32_t kBarOrder = 1 + 2 * STAGES;
static_assert(kBarOrder + 2 <= VX_CFG_NUM_BARRIERS && STAGES > kWaitN, "STAGES exceeds the barrier count");
static_assert((BK / 2) * sizeof(ctx::input_t) == 128, "SP_PP: KSUB * tileK must be 128 fp16 (128-byte A rows, 256-byte B rows)");
static_assert((kABytes % 256) == 0 && (kBBytes % 256) == 0 && (kMBytes % 64) == 0, "stage parts must keep the swizzle's alignment");

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;
  const uint32_t warp_rank = threadIdx.x / VX_CFG_NUM_THREADS;
  constexpr uint32_t kSwz = vt::smem_swizzle_128B;

  auto smem = reinterpret_cast<uint8_t*>(__local_mem());
  auto A_s = [=](uint32_t s) { return smem + s * kStageBytes; };
  auto B_s = [=](uint32_t s) { return smem + s * kStageBytes + kABytes; };
  auto M_s = [=](uint32_t s) { return smem + s * kStageBytes + kABytes + kBBytes; };

  const uint32_t slot = get_local_group_id();
  auto full_id  = [=](uint32_t s) { return ((kBarFull + s) << 8) | slot; };
  auto empty_id = [=](uint32_t s) { return ((kBarEmpty + s) << 8) | slot; };
  auto order_id = [=](uint32_t w) { return ((kBarOrder + w) << 8) | slot; };

  const uint32_t tiles_x  = N / cta_N;
  const uint32_t ntiles   = tiles_x * (arg->M / cta_M);
  const uint32_t cta_lin  = blockIdx.y * gridDim.x + blockIdx.x;
  const uint32_t ncta     = gridDim.x * gridDim.y;
  const uint32_t my_tiles = (cta_lin < ntiles) ? (ntiles - cta_lin + ncta - 1) / ncta : 0;
  const uint32_t psteps   = K / BK;
  auto tile_of = [=](uint32_t g) { return cta_lin + (g / psteps) * ncta; };
  const uint32_t wg = warp_rank / kNW;

  if (wg == 0) {
    // the producer: every stage of the ring, in order
    if (warp_rank == 0) {
      const uint32_t G = my_tiles * psteps;
      for (uint32_t g = 0; g < G; ++g) {
        const uint32_t s = g % STAGES;
        if (g >= STAGES) {
          vx_barrier_wait(empty_id(s), ((g - STAGES) / STAGES) & 1);
        }
        const uint32_t t  = tile_of(g);
        const uint32_t ty = t / tiles_x;
        const uint32_t k  = (g % psteps) * BK;
        vx_barrier_expect_tx(full_id(s), 3);
        vx_barrier_arrive(full_id(s), 1);
        vx_dxa_issue_2d_wg(kDescA, full_id(s), A_s(s), k / 2, ty * cta_M);
        vx_dxa_issue_2d_wg(kDescB, full_id(s), B_s(s), k, (t % tiles_x) * cta_N);
        vx_dxa_issue_2d_wg(kDescMeta, full_id(s), M_s(s), (k / ctx::tileK) * (kMetaBytes / 4), ty * kNW);
      }
    }
    return;
  }

  // a consumer: its warpgroup's tiles j = c, c + 2, ... of the CTA's
  const uint32_t c = wg - 1;
  const uint32_t wm = warp_rank % kNW;
  ctx::fragment_acc fragC;
  auto pp_step = [&](uint32_t g, uint32_t g0, auto zc_v) __attribute__((always_inline)) {
    constexpr bool zc = decltype(zc_v)::value;
    const uint32_t s = g % STAGES;
    vx_barrier_wait(full_id(s), (g / STAGES) & 1);
    auto A_w = reinterpret_cast<ctx::input_t*>(A_s(s)) + wm * ctx::xtileM * (BK / 2);
    const auto da = vt::vx_make_smem_desc(A_w, (BK / 2) * sizeof(ctx::input_t), kSwz);
    const auto db = vt::vx_make_smem_desc(B_s(s), BK * sizeof(ctx::input_t), kSwz);
    // before WG_ARRIVE, which takes it for the turn's first WGMMA
    ctx::wgmma_sp_meta(M_s(s) + wm * KSUB * kMetaBytes);
    ctx::wgmma_arrive(da, db);
    vt::detail::unroll_for<KSUB>([&](auto kk_v) __attribute__((always_inline)) {
      constexpr uint32_t kk = decltype(kk_v)::value;
      if constexpr (kk == 0) {
        ctx::wgmma_async<kk + 1 == KSUB, zc>(fragC, da, db, fragC);
      } else {
        ctx::wgmma_async_step<kk + 1 == KSUB>(fragC, fragC);
      }
    });
    ctx::wgmma_wait<kWaitN>();
    if (g >= g0 + kWaitN) {
      vx_barrier_arrive(empty_id((g - kWaitN) % STAGES), kNW);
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
    pp_step(g0, g0, std::true_type{});
    for (uint32_t ks = 1; ks < psteps; ++ks) {
      pp_step(g0 + ks, g0, std::false_type{});
    }
    vx_barrier_arrive(order_id(1 - c), kNW);
    ctx::wgmma_wait<0>(fragC);
    for (uint32_t r = g0 + psteps - kWaitN; r < g0 + psteps; ++r) {
      vx_barrier_arrive(empty_id(r % STAGES), kNW);
    }
    const uint32_t t = tile_of(g0);
    auto pC = reinterpret_cast<ctx::output_t*>(arg->C_addr)
            + ((t / tiles_x) * cta_M + wm * ctx::xtileM) * N + (t % tiles_x) * cta_N;
    ctx::store_matrix_sync(pC, fragC, N);
  }
}

#elif SP_RING
// Stage s: A [cta_M x BK/2] compressed row-major, B [cta_N x BK] K-major,
// then each consumer warp's metadata for the stage's KSUB k-tiles.
constexpr uint32_t kDescA    = 0;
constexpr uint32_t kDescB    = 1;
constexpr uint32_t kDescMeta = 2;
constexpr uint32_t kNW    = VX_CFG_ISSUE_WIDTH; // consumer warps
constexpr uint32_t BK     = KSUB * ctx::tileK;
constexpr uint32_t cta_M  = kNW * ctx::xtileM;
constexpr uint32_t cta_N  = ctx::xtileN;
constexpr uint32_t kMetaWords = ctx::wg_meta_total_bytes / 4; // per warp per k-tile
constexpr uint32_t kABytes = cta_M * (BK / 2) * sizeof(ctx::input_t);
constexpr uint32_t kBBytes = cta_N * BK * sizeof(ctx::input_t);
constexpr uint32_t kMBytes = kNW * KSUB * kMetaWords * 4;
constexpr uint32_t kStageBytes = kABytes + kBBytes + kMBytes;
constexpr uint32_t kBarFull  = 1;
constexpr uint32_t kBarEmpty = 1 + STAGES;
static_assert(kBarEmpty + STAGES <= VX_CFG_NUM_BARRIERS, "STAGES exceeds the barrier count");
static_assert((kABytes % 64) == 0 && (kBBytes % 64) == 0 && (kMBytes % 64) == 0,
              "stage parts must stay line aligned");

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;
  const uint32_t warp_rank = threadIdx.x / VX_CFG_NUM_THREADS;

  auto smem = reinterpret_cast<uint8_t*>(__local_mem());
  auto A_s = [=](uint32_t s) { return smem + s * kStageBytes; };
  auto B_s = [=](uint32_t s) { return smem + s * kStageBytes + kABytes; };
  auto M_s = [=](uint32_t s) { return smem + s * kStageBytes + kABytes + kBBytes; };

  const uint32_t slot = get_local_group_id();
  auto full_id  = [=](uint32_t s) { return ((kBarFull + s) << 8) | slot; };
  auto empty_id = [=](uint32_t s) { return ((kBarEmpty + s) << 8) | slot; };

  // Persistent: tiles cta_lin, cta_lin + ncta, ...; ring step g is tile
  // g / psteps, k-step g % psteps.
  const uint32_t tiles_x  = N / cta_N;
  const uint32_t ntiles   = tiles_x * (arg->M / cta_M);
  const uint32_t cta_lin  = blockIdx.y * gridDim.x + blockIdx.x;
  const uint32_t ncta     = gridDim.x * gridDim.y;
  const uint32_t my_tiles = (cta_lin < ntiles) ? (ntiles - cta_lin + ncta - 1) / ncta : 0;
  const uint32_t psteps   = K / BK;
  auto tile_of = [=](uint32_t g) { return cta_lin + (g / psteps) * ncta; };

  if (warp_rank < kNW) {
    // the producer; a refill waits for the consumers' release of the stage
    if (warp_rank == 0) {
      const uint32_t G = my_tiles * psteps;
      for (uint32_t g = 0; g < G; ++g) {
        const uint32_t s = g % STAGES;
        if (g >= STAGES) {
          vx_barrier_wait(empty_id(s), ((g - STAGES) / STAGES) & 1);
        }
        const uint32_t t  = tile_of(g);
        const uint32_t ty = t / tiles_x;
        const uint32_t k  = (g % psteps) * BK;
        vx_barrier_expect_tx(full_id(s), 3);
        vx_barrier_arrive(full_id(s), 1);
        vx_dxa_issue_2d_wg(kDescA, full_id(s), A_s(s), k / 2, ty * cta_M);
#if SP_BFLAT
        vx_dxa_issue_2d_wg(kDescB, full_id(s), B_s(s), (t % tiles_x) * cta_N, k);
#else
        vx_dxa_issue_2d_wg(kDescB, full_id(s), B_s(s), k, (t % tiles_x) * cta_N);
#endif
        vx_dxa_issue_2d_wg(kDescMeta, full_id(s), M_s(s), (k / ctx::tileK) * kMetaWords, ty * kNW);
      }
    }
    return;
  }

  const uint32_t wm = warp_rank % kNW;
  ctx::fragment_acc fragC;
  for (uint32_t j = 0; j < my_tiles; ++j) {
    ctx::fill_fragment(fragC, 0);
    for (uint32_t p = 0; p < psteps; ++p) {
      const uint32_t g = j * psteps + p;
      const uint32_t s = g % STAGES;
      vx_barrier_wait(full_id(s), (g / STAGES) & 1);
      auto A_w = reinterpret_cast<ctx::input_t*>(A_s(s)) + wm * ctx::xtileM * (BK / 2);
      auto B_w = reinterpret_cast<ctx::input_t*>(B_s(s));
      auto M_w = reinterpret_cast<const uint32_t*>(M_s(s)) + wm * KSUB * kMetaWords;
      vt::detail::unroll_for<KSUB>([&](auto kk_v) __attribute__((always_inline)) {
        constexpr uint32_t kk = decltype(kk_v)::value;
        ctx::fragment_a fragA;
        ctx::load_sp_metadata(fragA, M_w + kk * kMetaWords);
        auto desc_a = vt::vx_make_smem_desc(A_w + kk * (ctx::tileK / 2), (BK / 2) * sizeof(ctx::input_t));
#if SP_BFLAT
        auto desc_b = vt::vx_make_smem_desc(B_w + kk * ctx::tileK * cta_N, 0);
#else
        auto desc_b = vt::vx_make_smem_desc(B_w + kk * ctx::tileK, BK * sizeof(ctx::input_t));
#endif
        ctx::wgmma_sync(fragC, desc_a, desc_b, fragC);
      });
      // the stage's operands are read before it is released
      ctx::wgmma_sync_wait(fragC);
      vx_barrier_arrive(empty_id(s), kNW);
    }
    const uint32_t t = tile_of(j * psteps);
    auto pC = reinterpret_cast<ctx::output_t*>(arg->C_addr)
            + ((t / tiles_x) * cta_M + wm * ctx::xtileM) * N + (t % tiles_x) * cta_N;
    ctx::store_matrix_sync(pC, fragC, N);
  }
}

#else

// Per-warp smem layout: [A_compressed][reserved metadata row], then shared B.
static constexpr uint32_t smem_a_elems     = ctx::xtileM * (ctx::tileK / 2);
static constexpr uint32_t smem_a_bytes     = smem_a_elems * sizeof(ctx::input_t);
//static constexpr uint32_t smem_b_elems     = ctx::tileK * ctx::xtileN;
//static constexpr uint32_t smem_b_bytes     = smem_b_elems * sizeof(ctx::input_t);
// SMEM bank-row width = NUM_THREADS × LSU_WORD_SIZE (= XLEN/8).
static constexpr uint32_t smem_bank_bytes  = VX_CFG_NUM_THREADS * (VX_CFG_XLEN / 8);
static constexpr uint32_t per_warp_section = ((smem_a_bytes + ctx::wg_meta_total_bytes + smem_bank_bytes - 1) / smem_bank_bytes) * smem_bank_bytes;

// DXA descriptor slots (programmed by host in main.cpp).
constexpr uint32_t kDescA    = 0;
constexpr uint32_t kDescB    = 1;
#if META_LMEM
constexpr uint32_t kDescMeta = 2;
#endif

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pC  = reinterpret_cast<ctx::output_t*>(arg->C_addr);

  uint32_t N = arg->N;
  uint32_t K = arg->K;

  uint32_t tid = threadIdx.x;
  uint32_t num_threads = blockDim.x;
  uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  uint32_t num_warps = num_threads / VX_CFG_NUM_THREADS;

  // CTA tile dimensions
  uint32_t cta_M = num_warps * ctx::xtileM;
  uint32_t tile_row = blockIdx.y * cta_M;
  uint32_t tile_col = blockIdx.x * ctx::xtileN;

  auto smem_base = reinterpret_cast<uint8_t*>(__local_mem());
  uint32_t smem_b_off = ((num_warps * per_warp_section + smem_bank_bytes - 1) / smem_bank_bytes) * smem_bank_bytes;
  auto B_smem = reinterpret_cast<ctx::input_t*>(smem_base + smem_b_off);

  // Initialize accumulator to zero
  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);

  // Transaction barrier for DXA completion + CTA synchronization.
  vortex::barrier bar(0);

  // Only the first warp in the CTA issues DXA commands.
  const bool is_dxa_warp = (get_sub_group_id() == 0);

#if !META_LMEM
  uint32_t num_k_tiles = K / ctx::tileK;
#endif
  uint32_t meta_words_per_tile = ctx::wg_meta_total_bytes / 4;

#if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
  size_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(ctx::tileK / 2);
#endif

  // Loop over K tiles
#if KUNROLL > 1
#pragma unroll KUNROLL
#endif
  for (uint32_t k = 0; k < K; k += ctx::tileK) {
    uint32_t k_tile = k / ctx::tileK;

    // DXA: load per-warp compressed A, plus shared B.
    if (is_dxa_warp) {
    #if META_LMEM
      bar.expect_tx(2 * num_warps + 1);
    #else
      bar.expect_tx(num_warps + 1);
    #endif
      for (uint32_t w = 0; w < num_warps; ++w) {
        auto A_smem_w = reinterpret_cast<ctx::input_t*>(smem_base + w * per_warp_section);
        vx_dxa_issue_2d_wg(kDescA, bar.id(), A_smem_w, k / 2, tile_row + w * ctx::xtileM);
      #if META_LMEM
        auto meta_smem_w = reinterpret_cast<uint32_t*>(smem_base + w * per_warp_section + smem_a_bytes);
        vx_dxa_issue_2d_wg(kDescMeta, bar.id(), meta_smem_w, k_tile * meta_words_per_tile, blockIdx.y * num_warps + w);
      #endif
      }
      vx_dxa_issue_2d_wg(kDescB, bar.id(), B_smem, tile_col, k);
    }

    auto A_warp = reinterpret_cast<ctx::input_t*>(smem_base + warp_rank * per_warp_section);
  #if META_LMEM
    auto meta_sp = smem_base + warp_rank * per_warp_section + smem_a_bytes;
  #else
    uint32_t tile_row_idx_w = blockIdx.y * num_warps + warp_rank;
    auto meta_sp = reinterpret_cast<const uint32_t*>(arg->meta_sp_addr)
        + (tile_row_idx_w * num_k_tiles + k_tile) * meta_words_per_tile;
  #endif
    // B in SMEM: flat candidate-pair (bbuf-native); stride field unused.
    auto desc_b = vt::vx_make_smem_desc(B_smem, 0);
    ctx::fragment_a fragA;

  #if META_EARLY && !META_LMEM
    // overlap the global metadata fetch with the DXA copy
    ctx::load_sp_metadata(fragA, meta_sp);
  #endif

    // Wait for DXA completion (all warps participate).
    bar.arrive_and_wait();

  #if !(META_EARLY && !META_LMEM)
    ctx::load_sp_metadata(fragA, meta_sp);
  #endif

  #if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
    // RS: A from registers, B from smem (NRC <= 16 only)
    ctx::load_matrix_sync(fragA, A_warp, ctx::tileK / 2, a_lane_off);
    ctx::wgmma_sync(fragC, fragA, desc_b, fragC);
  #else
    // SS: both A and B from smem descriptors
    auto desc_a = vt::vx_make_smem_desc(A_warp, (ctx::tileK / 2) * sizeof(ctx::input_t));
    ctx::wgmma_sync(fragC, desc_a, desc_b, fragC);
  #endif

    // Sync after WGMMA before next DXA overwrites smem.
    bar.arrive_and_wait();
  }

  // Store C tile to global memory
  auto pTileC = pC + (tile_row + warp_rank * ctx::xtileM) * N + tile_col;
  ctx::store_matrix_sync(pTileC, fragC, N);
}
#endif
