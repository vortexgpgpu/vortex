#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_umma.h>
#include <vx_intrinsics.h>
#include <vx_dxa.h>
#include <vx_barrier.h>

namespace vt = vortex::tensor;
namespace tm = vortex::tmem;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC>;
using wg_cfg = vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, WGMMA_NRC>;

#ifdef UMMA_SPARSE
constexpr bool     kSparse = true;
constexpr uint32_t kTileK  = wg_cfg::tileK_sp;
#else
constexpr bool     kSparse = false;
constexpr uint32_t kTileK  = ctx::tileK;
#endif
#ifdef TMEM_A
constexpr bool kATmem = true;
#else
constexpr bool kATmem = false;
#endif
// The TCU copies the staged metadata into TMEM (tc.cp) instead of the warps.
#ifdef UMMA_CP
constexpr bool kCopyMeta = kSparse;
#else
constexpr bool kCopyMeta = false;
#endif

// Warp MMAs beside the tensor ops: the warps that neither load nor issue
// tc.mma run tcu.wmma on their blocks while the MMAs stream, and poison the
// result if theirs is wrong.
#ifdef UMMA_MIX_WMMA
using wctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE>;
constexpr uint32_t kMixIters = 64;
#endif

// DXA descriptor slots (programmed by host in main.cpp).
constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;
[[maybe_unused]] constexpr uint32_t kDescMeta = 2;

// B is K-major (B^T, [N][K] in memory): a DXA tile is (k, col).
static inline __attribute__((always_inline)) uint32_t b_coord0(uint32_t k, uint32_t col) {
  (void)col; return k;
}
static inline __attribute__((always_inline)) uint32_t b_coord1(uint32_t k, uint32_t col) {
  (void)k; return col;
}

static_assert(sizeof(ctx::output_t) == sizeof(float), "the TMEM epilogue stores fp32 lanes");

constexpr uint32_t kPipeN = PIPE_N;
constexpr uint32_t kTileN = ctx::xtileN * TMEM_NCHUNK;  // CTA tile N
constexpr uint32_t kBK    = KB * kTileK;  // K per pipeline stage
// tc.mma K-tiles (one FEDP width of A each) per kTileK: a dense tile spans
// k_steps of them, a sparse one exactly one.
constexpr uint32_t kKtPerTile = kSparse ? 1 : wg_cfg::k_steps;
constexpr uint32_t kAK    = kSparse ? (kBK / 2) : kBK;  // A is compressed along K
constexpr uint32_t kBLdmBytes = kBK * sizeof(ctx::input_t);

constexpr bool kSwizzleA = (SWIZZLE & 1) != 0;
constexpr bool kSwizzleB = (SWIZZLE & 2) != 0;
static_assert(SWIZZLE == 0 || (!kSparse && !(kATmem && kSwizzleA)), "the swizzle is for dense operands in shared memory");

// Full, empty, done and TMEM-load barriers of a CTA.
static_assert(2 * kPipeN + 2 <= VX_CFG_NUM_BARRIERS, "not enough barriers for PIPE_N");

constexpr uint32_t kThreadsPerLane = VX_CFG_NUM_THREADS / ctx::xtileM;
// tmem::lane_coords() maps the WGMMA tile's lanes (xtileM rows, tcN columns
// a fragment row).
static_assert(tm::block_lanes() == ctx::xtileM && tm::frag_cols() == wg_cfg::tcN,
              "TMEM lanes follow the WGMMA tile");
// A K step's metadata takes one fragment group of TMEM columns per lane.
constexpr uint32_t kFragCols = tm::frag_cols();
constexpr uint32_t kMetaCols = (wg_cfg::fedpK * 2 * (32 / vt::ITYPE::bits) + 31) / 32;
static_assert(kMetaCols <= kFragCols, "a K step's metadata fits a fragment group");
// One tc.mma K step: fedpK words of A (compressed when sparse) and of B per
// K-major row (twice that when sparse).
constexpr uint32_t kKtBytes = wg_cfg::fedpK * 4;
// tmem::store writes whole fragments.
constexpr uint32_t kStoreCols = ctx::fragment_acc::NR * kThreadsPerLane;

// Warp `lane` group: copy `cols` columns from global words [row][col] into TMEM.
[[maybe_unused]] static inline void load_tmem_cols(uint32_t lane, uint32_t col0, uint32_t cols,
                                  const float* src, uint32_t stride, uint32_t row0) {
  const uint32_t t = vx_thread_id();
  for (uint32_t c = 0; c < cols; c += kStoreCols) {
    ctx::fragment_acc frag;
    #pragma unroll
    for (uint32_t r = 0; r < ctx::fragment_acc::NR; ++r) {
      const auto at = tm::lane_coords<tm::LANE_PER_THREAD>(r, t);
      const uint32_t row = row0 + at.row;
      const uint32_t col = c + at.col;
      frag.data[r] = (col < stride) ? src[row * stride + col] : 0.0f;
    }
    tm::store<tm::LANE_PER_THREAD>(tm::make_taddr(lane, col0 + c), frag);
  }
  tm::wait_st();
}

// Warp `lane` group: copy `cols` columns of the CTA's [row][stride] words in
// shared memory into TMEM, a fragment per register. Columns past `stride`
// pick up the next row's words, which the MMA never reads.
[[maybe_unused]] static inline void smem_to_tmem_cols(uint32_t lane, uint32_t col0, uint32_t cols,
                                                      const float* src, uint32_t stride) {
  const uint32_t t = vx_thread_id();
  for (uint32_t c = 0; c < cols; c += kStoreCols) {
    ctx::fragment_acc frag;
    #pragma unroll
    for (uint32_t r = 0; r < ctx::fragment_acc::NR; ++r) {
      const auto at = tm::lane_coords<tm::FRAGMENT>(r, t);
      frag.data[r] = src[(lane + at.row) * stride + c + at.col];
    }
    tm::store<tm::FRAGMENT>(tm::make_taddr(lane, col0 + c), frag);
  }
  tm::wait_st();
}

#ifdef SWIZZLE_CHECK
// This thread's share of a swizzled stage of `rows` rows against the operand's
// rows at `src`, K elements apart.
static bool read_back(ctx::input_t* stage, const ctx::input_t* src, uint32_t rows, uint32_t K,
                      uint32_t tid, uint32_t num_threads) {
  bool ok = true;
  for (uint32_t i = tid; i < rows * kBK; i += num_threads) {
    ok &= (*ctx::swizzle(stage + i) == src[(i / kBK) * K + i % kBK]);
  }
  return ok;
}
#endif

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);

  uint32_t N = arg->N;
  uint32_t K = arg->K;

  uint32_t tid = threadIdx.x;
  uint32_t num_threads = blockDim.x;
  uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  uint32_t num_warps = num_threads / VX_CFG_NUM_THREADS;

  // One warp per TCU block: block b computes rows [b*xtileM, (b+1)*xtileM).
  uint32_t cta_M = num_warps * ctx::xtileM;
  uint32_t tile_row = blockIdx.y * cta_M;
  uint32_t tile_col = blockIdx.x * kTileN;

  auto lmem = reinterpret_cast<uint8_t*>(__local_mem());
  auto tmem_slot = reinterpret_cast<volatile uint32_t*>(lmem);
  auto smem = reinterpret_cast<ctx::input_t *>(lmem + TMEM_SLOT_BYTES);
  const uint32_t stage_a_elems = kATmem ? 0 : (cta_M * kAK);
  const uint32_t stage_elems = stage_a_elems + kBK * kTileN;
  auto stage_A = [&](uint32_t s) { return smem + s * stage_elems; };
  auto stage_B = [&](uint32_t s) { return smem + s * stage_elems + stage_a_elems; };

  const uint32_t cta_id = get_local_group_id();
  auto full_bar  = [&](uint32_t s) { return cta_id | (s << 8); };
  auto empty_bar = [&](uint32_t s) { return cta_id | ((kPipeN + s) << 8); };
  const uint32_t done_bar = cta_id | ((2 * kPipeN) << 8);
  const uint32_t load_bar = cta_id | ((2 * kPipeN + 1) << 8);

  const uint32_t num_steps = K / kBK;
  const uint32_t k_tiles   = K / kTileK;

  // TMEM: D, then A (a_tmem), then the metadata (sparse).
  auto round_store = [](uint32_t cols) { return ((cols + kStoreCols - 1) / kStoreCols) * kStoreCols; };
  const uint32_t a_cols     = k_tiles * kKtPerTile * wg_cfg::fedpK;
  const uint32_t meta_words = k_tiles * kFragCols;
  const uint32_t tmem_cols  = tm::alloc_cols(kTileN + (kATmem ? round_store(a_cols) : 0)
                                                    + (kSparse ? round_store(meta_words) : 0));
  if (warp_rank == 0) {
    uint32_t col = tm::alloc(tmem_cols);
    if (vx_thread_id() == 0) {
      *tmem_slot = col;
    }
  }
  vx_barrier(load_bar, num_warps);
  const uint32_t taddr    = *tmem_slot;
  const uint32_t a_col    = taddr + kTileN;
  const uint32_t meta_col = a_col + (kATmem ? round_store(a_cols) : 0);
  const uint32_t lane0   = tm::warp_lane();
  const uint32_t row0    = tile_row + lane0;
  // The metadata is staged through the pipeline stages, which no MMA uses yet:
  // for tc.cp pre-packed in TMEM storage order (one row of the CTA's blob),
  // else row by row, padded to NT words.
  const uint32_t meta_pitch = (meta_words + VX_CFG_NUM_THREADS - 1) / VX_CFG_NUM_THREADS * VX_CFG_NUM_THREADS;
  if constexpr (kSparse) {
    if (warp_rank == 0) {
      vx_barrier_expect_tx(load_bar, 1);
      vx_dxa_issue_2d_wg(kDescMeta, load_bar, smem, 0, kCopyMeta ? blockIdx.y : tile_row);
    }
  }
  if constexpr (kATmem) {
    const uint32_t a_stride = ((K * sizeof(ctx::input_t)) / (kSparse ? 2 : 1)) / 4;
    load_tmem_cols(lane0, a_col, a_cols, reinterpret_cast<const float*>(arg->A_addr), a_stride, row0);
  }
  if constexpr (kCopyMeta) {
    // With A in TMEM every warp meets on load_bar again, so all wait here too.
    if (kATmem || warp_rank == 0) {
      vx_barrier(load_bar, kATmem ? num_warps : 1);
    }
  } else if constexpr (kSparse) {
    vx_barrier(load_bar, num_warps);
    smem_to_tmem_cols(lane0, meta_col, meta_words, reinterpret_cast<const float*>(smem), meta_pitch);
  }
  if constexpr (kATmem || (kSparse && !kCopyMeta)) {
    vx_barrier(load_bar, num_warps);
  }

  auto fetch = [&](uint32_t i, uint32_t s) {
    uint32_t k = i * kBK;
    vx_barrier_expect_tx(full_bar(s), kATmem ? 1 : 2);
    if constexpr (!kATmem) {
      vx_dxa_issue_2d_wg(kDescA, full_bar(s), stage_A(s), i * kAK, tile_row);
    }
    vx_dxa_issue_2d_wg(kDescB, full_bar(s), stage_B(s), b_coord0(k, tile_col), b_coord1(k, tile_col));
  };

#ifdef SWIZZLE_CHECK
  static_assert(!kATmem, "the check stages both operands");
  if (warp_rank == 0) {
    vx_barrier_expect_tx(load_bar, 2);
    vx_dxa_issue_2d_wg(kDescA, load_bar, stage_A(0), 0, tile_row);
    vx_dxa_issue_2d_wg(kDescB, load_bar, stage_B(0), b_coord0(0, tile_col), b_coord1(0, tile_col));
  }
  vx_barrier(load_bar, num_warps);
  const bool swizzle_ok =
      (!kSwizzleA || read_back(stage_A(0), reinterpret_cast<const ctx::input_t*>(arg->A_addr) + tile_row * K,
                               cta_M, K, tid, num_threads))
      && (!kSwizzleB || read_back(stage_B(0), reinterpret_cast<const ctx::input_t*>(arg->B_addr) + tile_col * K,
                                  kTileN, K, tid, num_threads));
  vx_barrier(load_bar, num_warps);
#endif

  if (warp_rank == 0) {
    if constexpr (kCopyMeta) {
      // The copy runs ahead of every tc.mma; the stages that hold the staged
      // metadata are refilled only once it completes.
      vortex::umma::cp(meta_col, smem, meta_words);
      vortex::umma::commit(load_bar, 2);
      vx_barrier(load_bar, 2);
    }
  }
  if (warp_rank == 0 && num_warps > 1) {
    // Producer: this warp and the MMA warp are the two participants of every
    // full and empty barrier.
    for (uint32_t i = 0; i < num_steps; ++i) {
      uint32_t s = i % kPipeN;
      if (i >= kPipeN) {
        int phase = vx_barrier_arrive(empty_bar(s), 2);
        vx_barrier_wait(empty_bar(s), phase);
      }
      fetch(i, s);
      vx_barrier_arrive(full_bar(s), 2);
    }
    // Close the last generation of every empty barrier the MMA warp committed.
    uint32_t first = (num_steps > kPipeN) ? (num_steps - kPipeN) : 0;
    for (uint32_t i = first; i < num_steps; ++i) {
      uint32_t s = i % kPipeN;
      int phase = vx_barrier_arrive(empty_bar(s), 2);
      vx_barrier_wait(empty_bar(s), phase);
    }
  } else if (warp_rank == 1 || num_warps == 1) {
    // Per stage: wait for it, multiply, and commit it back to the producer;
    // the last commit completes the GEMM.
    // One tc.mma per K step, its descriptor in the instruction.
    constexpr uint32_t kSteps = KB * kKtPerTile;
    constexpr uint32_t kALd = kAK * sizeof(ctx::input_t);
    // B's K step: along a K-major row, or a block-major K-tile's n_frag blocks.
    constexpr uint32_t kBStepBytes = (kBLdmBytes != 0) ? (kKtBytes * (kSparse ? 2 : 1))
                                                       : (kTileN * kKtBytes);
    for (uint32_t i = 0; i < num_steps; ++i) {
      uint32_t s = i % kPipeN;
      // One block has no separate producer warp. Complete the stage
      // before reusing its input buffer.
      if (num_warps == 1)
        fetch(i, s);
      int phase = vx_barrier_arrive(full_bar(s), num_warps == 1 ? 1 : 2);
      vx_barrier_wait(full_bar(s), phase);
      const uint32_t a_off = vt::smem_offset(stage_A(s));
      const uint32_t b_off = vt::smem_offset(stage_B(s));
      for (uint32_t kt = 0; kt < kSteps; ++kt) {
        const uint32_t gk = i * kSteps + kt;
        const auto idesc = vt::make_idesc<vt::ITYPE>(kTileN / ctx::tcN, taddr, gk == 0,
                                                     kSparse, kSparse ? (meta_col + gk * kFragCols) : 0);
        const auto b = vt::smem_desc(b_off + kt * kBStepBytes, kBLdmBytes, kSwizzleB);
        if constexpr (kATmem) {
          vortex::umma::mma(idesc, tm::tmem_col{a_col + gk * wg_cfg::fedpK}, b);
        } else {
          vortex::umma::mma(idesc, vt::smem_desc(a_off + kt * kKtBytes, kALd, kSwizzleA), b);
        }
      }
      vortex::umma::commit(empty_bar(s), 2);
      if (num_warps == 1)
        vx_barrier(empty_bar(s), 2);
    }
  #ifdef UMMA_MARKER_COMMIT
    // Let the last op leave the engine, so the done commit posts on its own
    // (a marker) and arrives once every step loaded so far is written back.
    for (volatile uint32_t d = 0; d < 64; d = d + 1) {}
  #endif
    vortex::umma::commit(done_bar, num_warps + 1);
  }
#ifdef UMMA_MIX_WMMA
  bool mix_ok = true;
  if (warp_rank >= 2) {
    // A = B = 0 leaves C at its warp-specific start value.
    const float c0 = float(warp_rank + 2);
    wctx::fragment_a   fA;
    wctx::fragment_b   fB;
    wctx::fragment_acc fC;
    wctx::fill_fragment(fA, 0);
    wctx::fill_fragment(fB, 0);
    wctx::fill_fragment(fC, c0);
    for (uint32_t it = 0; it < kMixIters; ++it) {
      wctx::mma_sync(fC, fA, fB, fC);
    }
    #pragma unroll
    for (uint32_t r = 0; r < wctx::fragment_acc::NR; ++r) {
      mix_ok &= (fC.data[r] == c0);
    }
  }
#endif

  // Epilogue: wait for the MMAs; warp r drains TMEM lanes (M rows)
  // [r*xtileM, (r+1)*xtileM), xtileN columns per load.
  vx_barrier(done_bar, num_warps + 1);

  const uint32_t lane = tm::warp_lane();
  for (uint32_t c = 0; c < TMEM_NCHUNK; ++c) {
    ctx::fragment_acc fragC;
    uint32_t col = taddr + c * ctx::xtileN;
    auto pChunkC = pC + (tile_row + lane) * N + tile_col + c * ctx::xtileN;
  #ifdef TMEM_LANE_PER_THREAD
    // Thread t holds one M row; a store writes NT rows.
    const uint32_t t = vx_thread_id();
    tm::load<tm::LANE_PER_THREAD>(fragC, tm::make_taddr(lane, col));
    // Index from the thread's register 0, so each register's offset folds
    // to a constant. The offsets are signed: a layout may put a register
    // before register 0.
    const auto at0 = tm::lane_coords<tm::LANE_PER_THREAD>(0, t);
    auto pRowC = reinterpret_cast<float*>(pChunkC + at0.row * N + at0.col);
    #pragma unroll
    for (uint32_t r = 0; r < ctx::fragment_acc::NR; ++r) {
      const auto at = tm::lane_coords<tm::LANE_PER_THREAD>(r, t);
      const int32_t drow = int32_t(at.row) - int32_t(at0.row);
      const int32_t dcol = int32_t(at.col) - int32_t(at0.col);
      pRowC[drow * int32_t(N) + dcol] = fragC.data[r];
    }
  #else
    // The WGMMA accumulator layout: the WGMMA context stores it.
    tm::load<tm::FRAGMENT>(fragC, tm::make_taddr(lane, col));
    ctx::store_matrix_sync(pChunkC, fragC, N);
  #endif
  #ifdef SWIZZLE_CHECK
    if (!swizzle_ok) {
      reinterpret_cast<float*>(pChunkC)[0] = __builtin_nanf("");
    }
  #endif
  #ifdef UMMA_MIX_WMMA
    if (!mix_ok) {
      reinterpret_cast<float*>(pChunkC)[0] = __builtin_nanf("");
    }
  #endif
  }

  vx_barrier(load_bar, num_warps);
  if (warp_rank == 0) {
    tm::dealloc(taddr, tmem_cols);
  }
}
