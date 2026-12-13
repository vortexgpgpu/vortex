#include "common.h"
#include <vx_spawn2.h>

#include <vx_barrier.h>
#include <vx_dxa.h>
#include <vx_intrinsics.h>
#include <vx_tensor.h>

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC, vt::ldst_matrix_enabled>;

#if !NOLOAD
// DXA descriptor slots (programmed by the host).
constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;
#endif

constexpr uint32_t BK = KSUB * ctx::tileK; // K per stage

#if REFILL
// how late the warpgroup's late warp starts each stage's WGMMAs, well past the
// other warps' WGMMA results
constexpr uint32_t kRefillLag = 512;
#endif

// Barrier numbers: full[s] = stage s landed, empty[s] = every warp is done
// reading it. Async: only the producer arrives on full[s], right after it
// registers the stage's transfers (PTX mbarrier.arrive.expect_tx), so its
// phase completes when the transfers complete; the other warps only wait on
// it. Every
// warp arrives on empty[s] without blocking and only the producer waits on
// it. Sync: both are CTA-wide barriers.
constexpr uint32_t kBarFull = 1;
constexpr uint32_t kBarEmpty = 1 + STAGES;
static_assert(STAGES >= 1 && 1 + 2 * STAGES <= VX_CFG_NUM_BARRIERS, "STAGES exceeds the barrier count");
static_assert(!ASYNC || (WAITN >= 0 && WAITN < STAGES), "WAITN must leave a stage to refill");
static_assert(!EPI_RP1 || ASYNC, "EPI_RP1 probes the async epilogue");
static_assert(!REFILL || ASYNC, "REFILL probes the async WG_WAIT");
static_assert(!NOLOAD || !REFILL, "REFILL needs the stage ring");
static_assert(WGN >= 1 && (WGS % WGN) == 0, "WGN must divide WGS");
static_assert(WGN == 1 || B_KMAJOR, "WGN > 1 needs B_KMAJOR (a warpgroup's B slice is its rows)");
static_assert(WGN == 1 || !REFILL, "REFILL addresses A by warp rank");
static_assert(!SWZ || (B_KMAJOR && BK * sizeof(ctx::input_t) == 128),
              "SWZ needs B_KMAJOR and 128-byte stage rows (BK = 64 fp16)");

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
  // NOLOAD: every stage is the one stage in shared memory.
  ctx::input_t *A(uint32_t s) const { return smem + (NOLOAD ? 0 : s) * stage_elems; }
  ctx::input_t *B(uint32_t s) const { return smem + (NOLOAD ? 0 : s) * stage_elems + a_elems; }
};

// One stage's KSUB WGMMAs into fragC; with zc the first reads no C.
template <bool zc>
static inline __attribute__((always_inline)) void mma_stage(ctx::fragment_acc &fragC,
                                                            ctx::input_t *A_warp,
                                                            ctx::input_t *B_stage,
                                                            bool lag) {
  // The stage's first descriptors; a later WGMMA's is one add away: the
  // descriptor's low field is the byte offset, and a step of tileK along K
  // stays inside it.
  const auto da0 = vt::vx_make_smem_desc(A_warp, BK * sizeof(ctx::input_t), kSwz);
  const auto db0 = vt::vx_make_smem_desc(B_stage, kLdB, kSwz);
#if ASYNC
  // returns at the warpgroup's turn
  ctx::wgmma_arrive(da0, db0);
#endif
#if REFILL
  // the warpgroup's late warp starts its WGMMAs kRefillLag cycles late
  if (lag) {
    const uint32_t t0 = csr_read(VX_CSR_MCYCLE);
    while (uint32_t(csr_read(VX_CSR_MCYCLE)) - t0 < kRefillLag) {
    }
  }
#else
  (void)lag;
#endif
  vt::detail::unroll_for<KSUB>([&](auto kk_v) __attribute__((always_inline)) {
    constexpr uint32_t kk = decltype(kk_v)::value;
#if ASYNC
    // the stage's first WGMMA takes the descriptors, the later ones step them
    // one tileK on in the TCU; the last closes the stage's group
    if constexpr (kk == 0) {
      ctx::wgmma_async<kk + 1 == KSUB, zc>(fragC, da0, db0, fragC);
    } else {
      ctx::wgmma_async_step<kk + 1 == KSUB>(fragC, fragC);
    }
#else
    const vt::smem_matrix_desc desc_a{da0.value + kk * ctx::tileK * uint32_t(sizeof(ctx::input_t))};
    const vt::smem_matrix_desc desc_b{db0.value + kk * ctx::tileK * (B_KMAJOR ? 1 : ctx::xtileN) * uint32_t(sizeof(ctx::input_t))};
    static_assert(!zc, "ZC is async");
    ctx::wgmma_sync(fragC, desc_a, desc_b, fragC);
#endif
  });
}

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  const uint32_t num_warps = blockDim.x / VX_CFG_NUM_THREADS;
  const uint32_t cta_M = num_warps / WGN * ctx::xtileM;
  constexpr uint32_t cta_N = WGN * ctx::xtileN;
  // This warp's A rows (its rank within its warpgroup row) and N slice.
  const uint32_t wg = warp_rank / VX_CFG_ISSUE_WIDTH;
  const uint32_t warp_m = (WGN == 1) ? warp_rank : (wg / WGN) * VX_CFG_ISSUE_WIDTH + warp_rank % VX_CFG_ISSUE_WIDTH;
  const uint32_t wg_n = (WGN == 1) ? 0 : wg % WGN;

  stage_layout_t L;
  L.smem = reinterpret_cast<ctx::input_t *>(__local_mem());
  L.a_elems = cta_M * BK;
  L.stage_elems = L.a_elems + BK * cta_N;

  const uint32_t slot = get_local_group_id();
  const uint32_t nwb = get_num_sub_groups();
  const bool is_dxa_warp = (get_sub_group_id() == 0);
  auto full_id = [=](uint32_t s) { return ((kBarFull + s) << 8) | slot; };
  auto empty_id = [=](uint32_t s) { return ((kBarEmpty + s) << 8) | slot; };
#if NOLOAD
  (void)full_id;
#endif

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
  const uint32_t G = my_tiles * psteps;
  auto tile_of = [=](uint32_t g) { return cta_lin + (g / psteps) * ncta; };

  auto load = [&](uint32_t g) {
#if NOLOAD
    (void)g;
#else
    const uint32_t s = g % STAGES;
    const uint32_t t = tile_of(g);
    const uint32_t trow = (t / tiles_x) * cta_M;
    const uint32_t tcol = (t % tiles_x) * cta_N;
    const uint32_t k = (g % psteps) * BK;
    vx_barrier_expect_tx(full_id(s), 2);
#if ASYNC
    vx_barrier_arrive(full_id(s), 1); // the producer's arrival (arrive.expect_tx)
#endif
    vx_dxa_issue_2d_wg(kDescA, full_id(s), L.A(s), k, trow);
#if B_KMAJOR
    vx_dxa_issue_2d_wg(kDescB, full_id(s), L.B(s), k, tcol);
#else
    vx_dxa_issue_2d_wg(kDescB, full_id(s), L.B(s), tcol, k);
#endif
#endif
  };

#if REFILL
  // The probe's roles go by the warp's issue slot, as the turn gate's
  // warpgroups do (a CTA's warps need not take the core's warps in rank
  // order): the last slot's warp starts late, and publishes its rank for the
  // slot-0 warp of its warpgroup.
  const uint32_t slot_w = vx_warp_id() % VX_CFG_ISSUE_WIDTH;
  const bool late_warp = (slot_w == VX_CFG_ISSUE_WIDTH - 1);
  auto *late_rank = reinterpret_cast<volatile uint32_t *>(L.smem + STAGES * L.stage_elems)
                  + vx_warp_id() / VX_CFG_ISSUE_WIDTH;
#else
  const bool late_warp = false;
#endif

  // With ZC each tile's first WGMMA restarts the accumulator, so fragC is
  // never zeroed: its first value comes from the first WGMMA.
  constexpr bool kZc = ASYNC && ZC;
  ctx::fragment_acc fragC;
  if (!kZc) {
    ctx::fill_fragment(fragC, 0);
  }

  if (is_dxa_warp) {
    for (uint32_t j = 0; j < STAGES && j < G; ++j) {
      load(j);
    }
  }

  // One k-step g of the ring, inlined at both calls (fragC stays in
  // registers).
  auto kstep = [&](uint32_t g, auto zc_v) __attribute__((always_inline)) {
    constexpr bool zc = decltype(zc_v)::value;
    const uint32_t s = g % STAGES;
#if !NOLOAD
#if ASYNC
    // stage g landed: generation g / STAGES of full[s] has completed
    vx_barrier_wait(full_id(s), (g / STAGES) & 1);
#else
    vx_barrier(full_id(s), nwb); // stage g landed
#endif
#endif
#if REFILL
    if (late_warp) {
      *late_rank = warp_rank;
      vx_fence(); // before its WG_ARRIVE
    }
#endif
    mma_stage<zc>(fragC, L.A(s) + warp_m * ctx::xtileM * BK, L.B(s) + wg_n * ctx::xtileN * BK, late_warp);

#if ASYNC
    // Stage g-WAITN's WGMMAs are done: its buffers may be refilled while the
    // later stages run.
    ctx::wgmma_wait<WAITN>();
    const uint32_t r = g - WAITN;
#if REFILL
    // Overwrite the late warp's A rows of stage r at once: every warp of the
    // warpgroup has finished reading the stage.
    if (g >= WAITN && slot_w == 0) {
      auto *a = reinterpret_cast<volatile uint32_t *>(L.A(r % STAGES) + *late_rank * ctx::xtileM * BK);
      const uint32_t words = ctx::xtileM * BK * sizeof(ctx::input_t) / sizeof(uint32_t);
      for (uint32_t i = tid % VX_CFG_NUM_THREADS; i < words; i += VX_CFG_NUM_THREADS) {
        a[i] = 0x5a5a5a5a;
      }
      vx_fence(); // before the stage's reload
    }
#endif
    if (!NOLOAD && g >= WAITN && r + STAGES < G) {
      // Every warp arrives without blocking; only the producer waits for
      // the last reader of stage r before refilling it.
      const int ph = vx_barrier_arrive(empty_id(r % STAGES), nwb);
      if (is_dxa_warp) {
        vx_barrier_wait(empty_id(r % STAGES), ph);
        load(r + STAGES);
      }
    }
#else
    if (!NOLOAD && g + STAGES < G) {
      ctx::wgmma_sync_wait(fragC);
      vx_barrier(empty_id(s), nwb); // every warp done reading stage g
      if (is_dxa_warp) {
        load(g + STAGES);
      }
    }
#endif
  };

  // A tile's k-steps. With ZC the first restarts the accumulator: it is
  // peeled off the loop so that no branch on the k-step sits between the
  // stages' WGMMAs.
  for (uint32_t ti = 0, g = 0; ti < my_tiles; ++ti) {
    kstep(g++, std::integral_constant<bool, kZc>{});
    for (uint32_t ks = 1; ks < psteps; ++ks) {
      kstep(g++, std::false_type{});
    }

    // Tile done: drain, store, restart the accumulator (or let ZC do it).
#if EPI_RP1
    // WG_WAIT 0 and, as the very next instruction, a read of the last register
    uint32_t rp1_early;
    __asm__ volatile(".insn r %2, 4, 2, x0, x0, x0\n\tfmv.x.w %0, %1"
                     : "=r"(rp1_early), "+f"(fragC.data[ctx::fragment_acc::NR - 1])
                     : "i"(RISCV_CUSTOM0) : "memory");
    ctx::fence_operand(fragC);
#elif ASYNC
    ctx::wgmma_wait<0>(fragC);
#endif
    const uint32_t t = tile_of(g - 1);
    auto pT = pC + ((t / tiles_x) * cta_M + warp_m * ctx::xtileM) * N + (t % tiles_x) * cta_N + wg_n * ctx::xtileN;
    ctx::store_matrix_sync(pT, fragC, N);
#if EPI_RP1
    uint32_t rp1_late;
    __asm__ volatile("fmv.x.w %0, %1" : "=r"(rp1_late) : "f"(fragC.data[ctx::fragment_acc::NR - 1]) : "memory");
    if (rp1_early != rp1_late) {
      *reinterpret_cast<volatile uint32_t *>(pT) = 0x7fc00000;
    }
#endif
    if (!kZc) {
      ctx::fill_fragment(fragC, 0);
    }
  }
}
