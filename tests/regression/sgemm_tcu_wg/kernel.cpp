#include "common.h"
#include <vx_spawn2.h>

#include <type_traits>
#include <vx_barrier.h>
#include <vx_dxa.h>
#include <vx_intrinsics.h>
#include <vx_tensor.h>

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, SPARSE != 0, WGMMA_NRC, vt::ldst_matrix_enabled>;
using in_t = ctx::input_t;

// DXA descriptor slots (programmed by the host).
#if USE_DXA
constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;
#endif

constexpr bool kMX = ctx::input_is_mx;
// nvfp4 and lnsf4 scale the result by the product of the per-tensor scales
constexpr bool kTensorScale = std::is_same<vt::ITYPE, vt::nvfp4>::value || std::is_same<vt::ITYPE, vt::lnsf4>::value;
constexpr bool kSwizzleA = (kSwizzle & 1) != 0;
constexpr bool kSwizzleB = (kSwizzle & 2) != 0;

static_assert(kTK == ctx::tileK && ctx::xtileM == sgemm_wg_tile::cfg::xtileM && ctx::xtileN == sgemm_wg_tile::cfg::xtileN,
              "common.h sizes the stages on the context's WGMMA tile");
static_assert(kMetaBytes == ctx::wg_meta_total_bytes, "common.h reserves the sparse metadata row");
static_assert((LMEM_PAD % kAlign) == 0, "LMEM_PAD keeps the stages aligned");
static_assert(N_TILES >= 1 && N_TILES * WGMMA_NRC <= 32, "N_TILES accumulators fit the FP registers");
static_assert(!kRS || WGMMA_NRC <= 16, "WGMMA_RS: a register A fragment needs WGMMA_NRC <= 16");
static_assert(!(kSparse && kABlock), "a sparse A is staged row-major");
static_assert(!(kSparse && kMX), "MX inputs are dense");
static_assert(!(USE_DXA && kABlock), "DXA stages A row-major");
static_assert(!(USE_DXA && (A_OFF_K != 0 || B_OFF_K != 0)), "DXA writes a row from its start: the offsets need the LSU producer");
static_assert(!(USE_DXA && kBBlock && N_TILES > 1), "a DXA block-major B is one WGMMA tile wide");
static_assert(!(kABlock && (A_PAD_K != 0 || A_OFF_K != 0)) && !(kBBlock && (B_PAD_K != 0 || B_OFF_K != 0 || B_PAD_E != 0)),
              "pads and offsets are for row-major rows");
static_assert(!(kSwizzleB && B_PAD_E != 0) && (kLdb * sizeof(sgemm_wg_tile::in_t)) % 4 == 0,
              "an element-padded B row is not swizzled and stays word aligned");
static_assert(!(kSparse && (A_PAD_K != 0 || A_OFF_K != 0)), "a sparse A row is unpadded");
static_assert(A_OFF_K <= A_PAD_K && B_OFF_K <= B_PAD_K, "an offset row fits its padded stride");
static_assert(!(kSwizzleA && (kABlock || kRS || kSparse)) && !(kSwizzleB && (kBBlock || kSparse)),
              "the swizzle is for a row-major A read from shared memory and a dense K-major B");
static_assert(sgemm_wg_tile::swizzle_rows(kKSUB, kSwizzle, A_PAD_K, B_PAD_K),
              "a swizzled row, padding included, is a power-of-two number of K-slices up to an LMEM bank row");
#if defined(SWIZZLE) && (SWIZZLE != 0) && !defined(VX_CFG_TCU_SWIZZLE_ENABLE)
#error "SWIZZLE needs VX_CFG_TCU_SWIZZLE_ENABLE"
#endif
static_assert(!(B_RELAYOUT || B_RELAUNCH) || (kSTAGES == 1 && !USE_DXA && !kSparse && N_TILES == 1),
              "the B residency checks take one stage, the LSU producer and a dense B");
static_assert(!B_RELAYOUT || !kBBlock, "B_RELAYOUT picks the B layout per k-step");
static_assert(!B_RELAUNCH || kBBlock, "B_RELAUNCH shifts a block-major B");
static_assert(kMcast >= 1 && (kMcast & (kMcast - 1)) == 0, "MCAST is a power of two");
static_assert(!kABAlias || (!kRS && !kABlock && !kBBlock && !kSparse && !kMX && !USE_DXA && N_TILES == 1
                            && A_PAD_K == B_PAD_K && B_PAD_E == 0 && A_OFF_K == B_OFF_K && kSwizzleA == kSwizzleB
                            && !B_RELAYOUT && !B_RELAUNCH && kMcast == 1 && kCtaN <= kCtaM),
              "WGMMA_AB_ALIAS needs both operands in shared memory, row-major A and K-major B with the same rows, "
              "through the LSU producer");
static_assert(kMcast == 1 || (USE_DXA != 0 && PERSIST != 0), "MCAST multicasts B through DXA to a persistent cluster");

// Barriers: full[s], stage s landed (the producer's arrival and its
// transfers, PTX mbarrier.arrive.expect_tx); consumer c's commit-group ring,
// whose group per k-step completes once the step's WGMMAs have read their
// stage (the stage's release); order[c], consumer c may start its next
// tile's k loop (CUTLASS's OrderedSequenceBarrier), so the consumers' k loops
// alternate and a consumer never waits on a full barrier more than one
// generation ahead. MCAST: the rings count the consumers of every member and
// live in rank 0's slot, and the members' producers meet on a rendezvous
// there before rank 0 multicasts a B stage, so it lands on armed full
// barriers.
constexpr uint32_t kBarFull = 1;
constexpr uint32_t kBarRing = kBarFull + kSTAGES;
constexpr uint32_t kBarOrder = kBarRing + kCons * kSTAGES;
constexpr uint32_t kBarRdv = kBarOrder + (kCons > 1 ? 2 : 0);
static_assert(kBarRdv + (kMcast > 1 ? 1 : 0) <= VX_CFG_NUM_BARRIERS, "kSTAGES exceeds the barrier count");
static_assert((kSTAGES & (kSTAGES - 1)) == 0, "kSTAGES is a power of two");
constexpr uint32_t kProd = USE_DXA ? 1 : kProdWG * kWG; // producer warps

using ring_t = ctx::commit_groups<kSTAGES>;

#if !USE_DXA
// The LSU producer's element offsets in a stage. A's (r, c), c < kAK:
static inline __attribute__((always_inline)) uint32_t a_place(uint32_t r, uint32_t c) {
  if constexpr (kSparse) {
    return (r / ctx::xtileM) * kSecElems + (r % ctx::xtileM) * kAK + c;
  } else if constexpr (kABlock) {
    return (c / kTK) * (kCtaM * kTK) + ctx::a_blockmajor_idx(r, c % kTK);
  } else {
    return r * kLda + kAOff + c;
  }
}
// B's (n, k), k < BK, from the stage's B base: K-major rows, or per WGMMA K
// and column tile the block-major (sparse: flat candidate-pair) layout.
static inline __attribute__((always_inline)) uint32_t b_place(uint32_t n, uint32_t k, bool block) {
  if (block) {
    const uint32_t kk = k / kTK, r = k % kTK, j = n / ctx::xtileN, c = n % ctx::xtileN;
    uint32_t in_tile;
    if constexpr (kSparse) {
      in_tile = ctx::b_sp_flat_idx(r, c);
    } else {
      in_tile = ctx::b_blockmajor_idx(r, c);
    }
    return kk * (kCtaN * kTK) + j * (kTK * ctx::xtileN) + in_tile;
  }
  return n * kLdb + kBOff + k;
}

// Where the LSU producer stores the word at stage place `p`.
template <bool kSwz>
static inline __attribute__((always_inline)) uint32_t *stage_word(in_t *p) {
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  if constexpr (kSwz) {
    return reinterpret_cast<uint32_t *>(ctx::swizzle(p));
  }
#endif
  return reinterpret_cast<uint32_t *>(p);
}
constexpr uint32_t kP = kProd * VX_CFG_NUM_THREADS;           // producer threads
constexpr uint32_t kEpw = 4 / sizeof(in_t);                   // elements per word
static_assert(kEpw >= 1 && (kTKA % kEpw) == 0, "a staged A row holds whole words");
// A plain layout stores word w of an operand at word w of its region: a
// lane's words, kP apart, then move alike, and one place per lane serves them.
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
constexpr uint32_t kSwizzlePeriod = ctx::swizzle_columns * ctx::swizzle_row_bytes;
#else
constexpr uint32_t kSwizzlePeriod = 4;
#endif
constexpr bool kLaneStep = (kP * 4) % kSwizzlePeriod == 0;
constexpr bool kAPlain = !kSparse && !kABlock && kLda == BK;
constexpr bool kBPlain = !kBBlock && kLdb == BK && !B_RELAYOUT;

// Copy an operand's stage rows: kRows rows of kRowW words, global rows ldw
// words apart, word cw of row r to stage place place(r, cw * kEpw).
template <uint32_t kRows, uint32_t kRowW, bool kPlain, bool kSwz, typename Place>
static inline __attribute__((always_inline)) void copy_rows(in_t *dst, const uint32_t *src, uint32_t ldw,
                                                            uint32_t lane, Place place) {
  constexpr uint32_t kWords = kRows * kRowW;
  [[maybe_unused]] auto d0 = stage_word<kSwz>(dst + lane * kEpw);
#pragma unroll
  for (uint32_t i = 0; i < (kWords + kP - 1) / kP; ++i) {
    const uint32_t w = lane + i * kP;
    if (kWords % kP == 0 || w < kWords) {
      const uint32_t r = w / kRowW, cw = w % kRowW;
      uint32_t *d;
      if constexpr (kPlain && kLaneStep) {
        d = d0 + i * kP;
      } else if constexpr (kPlain) {
        d = stage_word<kSwz>(dst + w * kEpw);
      } else {
        d = stage_word<kSwz>(dst + place(r, cw * kEpw));
      }
      *d = src[r * ldw + cw];
    }
  }
}
#endif

// Builds without the -s modes keep the GEMM as the kernel's own body: moving
// it into a function changes its code, and with it every existing case.
#if COLUMN_MODES
template <uint32_t store_mode>
static inline void run_tile(kernel_arg_t *__UNIFORM__ arg) {
#else
__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  constexpr uint32_t store_mode = 0;
#endif
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;
  const uint32_t warp_rank = threadIdx.x / VX_CFG_NUM_THREADS;
  const uint32_t wg = warp_rank / kWG;
  // warpgroups 1..kCons consume; warpgroup 0 and, without DXA, the one past
  // the consumers produce
  const bool producer = wg == 0 || wg > kCons;
  const uint32_t prod_warp = (wg == 0) ? warp_rank : warp_rank - kCons * kWG;
  if (producer && prod_warp >= kProd) {
    return;
  }
  constexpr uint32_t kUsers = kProd + kCons * kWG;  // warps that use the full barriers

  auto smem = reinterpret_cast<in_t *>(reinterpret_cast<uint8_t *>(__local_mem()) + LMEM_PAD);
  const uint32_t slot = get_local_group_id();
  auto bar_id = [=](uint32_t b) { return (b << 8) | slot; };
#if MCAST > 1
  const uint32_t rank = get_cluster_rank();
#else
  constexpr uint32_t rank = 0;
#endif
  const uint32_t slot0 = slot - rank; // the cluster's rank 0
#if B_RELAUNCH
  const uint32_t b_shift = arg->b_shift;
#else
  constexpr uint32_t b_shift = 0;
#endif

  // Output tiles: this CTA's own, or, persistent, cta_lin, cta_lin + ncta,
  // ... Global k-step g of the ring is tile g / psteps, k-step g % psteps,
  // on stage g % kSTAGES. MCAST: a tile is the cluster's, kMcast consumer
  // tiles in a column, rank r's on its rows r.
  const uint32_t tiles_x = N / kCtaN;
  const uint32_t psteps = K / BK;
  auto tile_row = [=](uint32_t t) { return (t / tiles_x) * (kMcast * kCtaM) + rank * kCtaM; };
#if PERSIST
  const uint32_t ntiles = tiles_x * (arg->M / (kMcast * kCtaM));
  const uint32_t cta_lin = (blockIdx.y * gridDim.x + blockIdx.x) / kMcast;
  const uint32_t ncta = gridDim.x * gridDim.y / kMcast;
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
    // the producer: the consumers' rings, which it waits on to refill a stage
    ring_t ring0(kBarRing, slot0, kMcast * kWG * RING_COMMITS, kMcast * (kWG + kProd));
#if WG_CONS > 1
    ring_t ring1(kBarRing + kSTAGES, slot0, kMcast * kWG * RING_COMMITS, kMcast * (kWG + kProd));
#endif
    // the release of global k-step gp: its consumer's group of it
    auto wait_release = [&](uint32_t gp) {
#if WG_CONS > 1
      const uint32_t jp = gp / psteps;
      const uint32_t gl = (jp / 2) * psteps + gp % psteps;
      if (jp & 1) {
        ring1.wait(gl);
      } else {
        ring0.wait(gl);
      }
#else
      ring0.wait(gp);
#endif
    };
#if !USE_DXA
    const uint32_t prod_lane = prod_warp * VX_CFG_NUM_THREADS + vx_thread_id();
#endif
    uint32_t g = 0;
    for (uint32_t j = 0; j < my_tiles; ++j) {
      const uint32_t t = cta_lin + j * ncta;
      const uint32_t trow = tile_row(t);
      const uint32_t tcol = (t % tiles_x) * kCtaN;
      for (uint32_t ks = 0; ks < psteps; ++ks, ++g) {
        const uint32_t s = g % kSTAGES;
        auto stage = smem + s * kStage;
        if (g >= kSTAGES) {
          wait_release(g - kSTAGES);
#if LATE
          // the stage is released: poison it, so a release before every
          // consumer warp's WGMMAs have read it gives a wrong result
          auto words = reinterpret_cast<volatile uint32_t *>(stage);
#if POISON_COLUMN
          constexpr uint32_t kLaneWords = kStageBytes / 4 / VX_CFG_NUM_THREADS;
          static_assert(kLaneWords % (VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 32)) == 0, "a lane's words start a bank");
          for (uint32_t i = 0; i < kLaneWords; ++i) {
            words[vx_thread_id() * kLaneWords + i] = 0x5a5a5a5a;
          }
#else
          for (uint32_t i = vx_thread_id(); i < kStageBytes / 4; i += VX_CFG_NUM_THREADS) {
            words[i] = 0x5a5a5a5a;
          }
#endif
          vx_fence(); // before the reload
#endif
        }
        const uint32_t full = bar_id(kBarFull + s);
#if USE_DXA
        auto stage_b = stage + kStageA;
        if constexpr (kSparse) {
          // one transfer per consumer warp, each into its aligned section
          vx_barrier_arrive_expect_tx(full, 1, kWG + 1);
          for (uint32_t w = 0; w < kWG; ++w) {
            vx_dxa_issue_2d_wg(kDescA, full, stage + w * kSecElems, ks * kAK, trow + w * ctx::xtileM);
          }
        } else {
          vx_barrier_arrive_expect_tx(full, 1, 2);
          vx_dxa_issue_2d_wg(kDescA, full, stage, ks * BK, trow);
        }
        // the block-major (sparse: flat) B comes from B [K][N]
        const uint32_t b0 = kBBlock ? tcol : ks * BK;
        const uint32_t b1 = kBBlock ? ks * BK : tcol;
#if MCAST > 1
        // every member's full[s] is armed: rank 0 sends B to the cluster
        vx_barrier((kBarRdv << 8) | slot0, kMcast);
        if (rank == 0) {
          vx_dxa_issue_2d_multicast_wg(kDescB, full, stage_b, b0, b1, vortex::vx_dxa_group_mask(kMcast));
        }
#else
        vx_dxa_issue_2d_wg(kDescB, full, stage_b, b0, b1);
#endif
#else
        {
          constexpr uint32_t kRowWA = kAK * sizeof(in_t) / 4;  // words per staged A row
          constexpr uint32_t kRowWB = BK * sizeof(in_t) / 4;
          const uint32_t ldwA = (kSparse ? K / 2 : K) * sizeof(in_t) / 4; // words per global row
          const uint32_t ldwB = K * sizeof(in_t) / 4;
          auto gA = reinterpret_cast<const uint32_t *>(uintptr_t(arg->A_addr)) + trow * ldwA + ks * kRowWA;
          auto gB = reinterpret_cast<const uint32_t *>(uintptr_t(arg->B_addr)) + tcol * ldwB + ks * kRowWB;
          copy_rows<kCtaM, kRowWA, kAPlain, kSwizzleA>(stage, gA, ldwA, prod_lane, a_place);
          auto stage_b = stage + kStageA + b_shift;
#if B_RELAYOUT
          if (ks & 1) {
            copy_rows<kCtaN, kRowWB, false, false>(stage_b + kRelayOff, gB, ldwB, prod_lane,
                                                   [](uint32_t n, uint32_t k) { return b_place(n, k, true); });
          } else
#endif
          if constexpr (!kABAlias) {
            copy_rows<kCtaN, kRowWB, kBPlain, kSwizzleB>(stage_b, gB, ldwB, prod_lane,
                                                         [](uint32_t n, uint32_t k) { return b_place(n, k, kBBlock); });
          }
          [[maybe_unused]] auto flags = reinterpret_cast<volatile uint32_t *>(uintptr_t(arg->flag_addr));
          // -s: each producer warp's lanes hit one bank, its own: a column of
          // the stage's first rows, one bank row per lane.
          [[maybe_unused]] auto col = reinterpret_cast<volatile uint32_t *>(stage)
              + (VX_CFG_NUM_THREADS - 1 - vx_thread_id()) * (kBankRowBytes / 4) + prod_warp * (VX_CFG_XLEN / 32);
          [[maybe_unused]] const bool last = (prod_warp == kProd - 1);
          if constexpr (store_mode != 0) {
            // The last producer warp, on the last LSU block, zeroes its word
            // of the first operand row and restores it last, so an early
            // tensor read sees zero. It starts once the other producer warps
            // have arrived, so a write of its block counted for another block
            // cannot hold their arrivals.
            if (last) {
              for (uint32_t w = 0; w + 1 < kProd; ++w) {
                while (flags[kProd + w] < g + 1) {
                  vx_fence();
                }
              }
              auto data = *col;
              #pragma unroll
              for (int i = 0; i < 4; ++i)
                *col = 0;
              *col = data;
            }
          }
          if constexpr (store_mode != 1)
            vx_fence();
          if constexpr (store_mode == 2) {
            // the release fence alone orders the stage before the flag
            if (vx_thread_id() == 0)
              flags[prod_warp] = g + 1;
          }
          [[maybe_unused]] const uint32_t arrived = vx_barrier_arrive(full, kProd);
          if constexpr (store_mode != 0 && kProd > 1) {
            if (!last) {
              // the flag's value waits for the arrival's phase
              if (vx_thread_id() == 0)
                flags[kProd + prod_warp] = g + 1 + (arrived >> 1);
              // Then store into a scratch column past the stages, in this
              // warp's bank, beside the last warp's stores, so multi-request
              // can pair the two blocks' requests. No one reads it.
              auto scratch = reinterpret_cast<volatile uint32_t *>(smem + kSTAGES * kStage)
                           + (VX_CFG_NUM_THREADS - 1 - vx_thread_id()) * (kBankRowBytes / 4) + prod_warp * (VX_CFG_XLEN / 32);
              #pragma unroll
              for (int i = 0; i < 5; ++i)
                *scratch = i;
            }
          }
        }
#endif
      }
    }
    // every release is waited for, so the next CTA finds the rings idle
    for (uint32_t gp = (g > kSTAGES) ? g - kSTAGES : 0; gp < g; ++gp) {
      wait_release(gp);
    }
    return;
  }

  // a consumer: tiles j = c, c + kCons, ... of the CTA's
  const uint32_t c = wg - 1;
  const uint32_t wm = warp_rank % kWG;
  ring_t ring(kBarRing + c * kSTAGES, slot0, kMcast * kWG * RING_COMMITS, kMcast * (kWG + kProd));
#if WG_CONS > 1
  // bit o: the phase order[o]'s first generation opens in
  uint32_t order_ph = 0;
  for (uint32_t o = 0; o < 2; ++o) {
    order_ph |= vt::barrier_init(bar_id(kBarOrder + o), 2 * kWG) << o;
  }
#endif
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  [[maybe_unused]] const uint32_t num_k_tiles = K / kTK;
  // this warp's A rows in a stage, and their stride for the descriptor
  constexpr uint32_t a_ldm = kSparse ? kAK : (kABlock ? 0 : kLda);
  const uint32_t a_warp = kSparse ? wm * kSecElems : (kABlock ? wm * ctx::a_warp_elems : wm * ctx::xtileM * kLda + kAOff);
  [[maybe_unused]] size_t a_lane_off = 0;
  if constexpr (kRS) {
    a_lane_off = ctx::lane_offset<ctx::fragment_a>(a_ldm);
  }
  ctx::fragment_acc fragC[N_TILES];
  for (uint32_t j = c, i = 0; j < my_tiles; j += kCons, ++i) {
#if WG_CONS > 1
    // the other consumer has issued tile j - 1's k loop
    if (c == 1) {
      vt::barrier_wait(bar_id(kBarOrder + 1), ((order_ph >> 1) ^ i) & 1);
    } else if (i >= 1) {
      vt::barrier_wait(bar_id(kBarOrder), (order_ph ^ (i - 1)) & 1);
    }
#endif
    const uint32_t t = cta_lin + j * ncta;
    const uint32_t trow = tile_row(t);
    [[maybe_unused]] const uint32_t tile_m = trow / ctx::xtileM + wm;   // this warp's WGMMA row tile
    [[maybe_unused]] const uint32_t tile_n = (t % tiles_x) * N_TILES;    // the first WGMMA column tile
    #pragma unroll
    for (uint32_t n = 0; n < N_TILES; ++n) {
      #pragma unroll
      for (uint32_t r = 0; r < ctx::fragment_acc::NR; ++r) {
        fragC[n].data[r] = 0.0f;
      }
    }
    for (uint32_t g = j * psteps; g < (j + 1) * psteps; ++g) {
      const uint32_t s = g % kSTAGES;
      // the -s rounds wait at their first WGMMA instead
      [[maybe_unused]] const uint32_t phase = (store_mode != 0) ? ((full_ph >> s) ^ (g / kSTAGES)) & 1 : 0;
      if constexpr (store_mode == 0)
        vt::barrier_wait(bar_id(kBarFull + s), ((full_ph >> s) ^ (g / kSTAGES)) & 1);
      auto stage = smem + s * kStage;
      auto stage_b = kABAlias ? stage : stage + kStageA + b_shift;
      [[maybe_unused]] const uint32_t ks = g - j * psteps;
      bool b_block = kBBlock;
#if B_RELAYOUT
      if (ks & 1) {
        stage_b += kRelayOff;
        b_block = true;
      }
#endif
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
        constexpr uint32_t kk = decltype(kk_v)::value;
        [[maybe_unused]] const uint32_t k_tile = ks * kKSUB + kk;
        ctx::fragment_a fragA;
        [[maybe_unused]] ctx::fragment_b fragB;
        if constexpr (kSparse) {
          ctx::load_sp_metadata(fragA, reinterpret_cast<const uint32_t *>(uintptr_t(arg->meta_A_addr))
                                           + (tile_m * num_k_tiles + k_tile) * (ctx::wg_meta_total_bytes / 4));
        }
        if constexpr (kMX) {
          ctx::load_mx_metadata(fragA, reinterpret_cast<const uint32_t *>(uintptr_t(arg->meta_A_addr))
                                           + (tile_m * num_k_tiles + k_tile) * VX_CFG_NUM_THREADS);
        }
        // A: this warp's rows, the WGMMA's K-slices in
        constexpr uint32_t a_kk = kABlock ? kk * kCtaM * kTK : kk * kTKA;
        auto a_ptr = stage + a_warp + a_kk;
        if constexpr (kRS) {
          ctx::load_matrix_sync<vt::row_major, int32_t(a_kk)>(fragA, stage + a_warp, a_ldm, a_lane_off);
        }
        [[maybe_unused]] const auto desc_a = vt::vx_make_smem_desc(a_ptr, a_ldm * sizeof(in_t), kSwizzleA);
        vt::unroll_for<N_TILES>([&](auto n_v) __attribute__((always_inline)) {
          constexpr uint32_t n = decltype(n_v)::value;
          if constexpr (kMX) {
            ctx::load_mx_metadata(fragB, reinterpret_cast<const uint32_t *>(uintptr_t(arg->meta_B_addr))
                                             + ((tile_n + n) * num_k_tiles + k_tile) * VX_CFG_NUM_THREADS);
          }
          const auto desc_b = b_block
              ? vt::vx_make_smem_desc(stage_b + kk * (kCtaN * kTK) + n * (kTK * ctx::xtileN), 0)
              : vt::vx_make_smem_desc(stage_b + n * ctx::xtileN * kLdb + kBOff + kk * kTK,
                                      kLdb * sizeof(in_t), kSwizzleB);
          if constexpr (kRS) {
            ctx::mma_async(fragC[n], fragA, desc_b, fragC[n]);
          } else {
            if constexpr (kk == 0 && n == 0) {
              if constexpr (store_mode != 0) {
                // Prepare both descriptors before waiting to issue immediately on release.
                asm volatile("" :: "r"(desc_a.value), "r"(desc_b.value) : "memory");
                if constexpr (store_mode == 2) {
                  // Each producer warp's flag. Producer w stores g + 1 only
                  // after step g - 1's release, which this warpgroup gives
                  // after its WGMMAs of step g - 1, so the two sides stay
                  // within one step of each other. All warps share one data
                  // cache: the store is seen without the fence, which only
                  // spaces the polls.
                  auto flags = reinterpret_cast<volatile uint32_t *>(uintptr_t(arg->flag_addr));
                  for (uint32_t w = 0; w < kProd; ++w) {
                    while (flags[w] < g + 1) {
                      vx_fence();
                    }
                  }
                } else {
                  vt::barrier_wait(bar_id(kBarFull + s), phase);
                }
              }
            }
            ctx::mma_async(fragC[n], desc_a, desc_b, fragC[n]);
          }
        });
      });
      // the step's group releases its stage once its WGMMAs have read it
      for (uint32_t r = 1; r < RING_COMMITS; ++r) {
        ring.commit_again();
      }
      ring.commit_group();
      ring.wait_group<(kSTAGES > 1) ? 1 : 0>();
    }
#if WG_CONS > 1
    // the other consumer may start its next tile, j + 1: arrives once this
    // tile's WGMMAs have read their operands. With no tile j + 1 nobody waits,
    // so no arrival is left in flight when the CTA exits.
    const uint32_t o = 1 - c;
    if (j + 1 < my_tiles) {
      ctx::commit(vt::make_arrival(bar_id(kBarOrder + o), kWG, ((order_ph >> o) ^ i) & 1));
    }
#endif
    if constexpr (kTensorScale) {
      const float ts = arg->tensor_scale;
      #pragma unroll
      for (uint32_t n = 0; n < N_TILES; ++n) {
        #pragma unroll
        for (uint32_t r = 0; r < ctx::fragment_acc::NR; ++r) {
          fragC[n].data[r] *= ts;
        }
      }
    }
    auto pT = pC + (trow + wm * ctx::xtileM) * N + (t % tiles_x) * kCtaN;
    #pragma unroll
    for (uint32_t n = 0; n < N_TILES; ++n) {
      ctx::store_matrix_sync(pT + n * ctx::xtileN, fragC[n], N);
    }
  }
}

#if COLUMN_MODES
__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  // Keep mode selection out of the interval between the store and arrival.
  if constexpr (kColumnFits) {
    if (arg->store_mode == 1)
      return run_tile<1>(arg);
    if (arg->store_mode == 2)
      return run_tile<2>(arg);
  }
  run_tile<0>(arg);
}
#endif
