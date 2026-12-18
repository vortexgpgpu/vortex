#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>

namespace vt = vortex::tensor;

using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC, vt::ldst_matrix_enabled>;

// Row-major A / K-major B rows padded by *_PAD_K K-slices (tileK elements),
// each operand starting *_OFF_K K-slices into its row: a descriptor advanced
// along K, whose base need not be bank-row aligned.
[[maybe_unused]] static constexpr uint32_t lda = ctx::tileK * (1 + A_PAD_K);
[[maybe_unused]] static constexpr uint32_t a_off = ctx::tileK * A_OFF_K + A_OFF_ELEMS;
[[maybe_unused]] static constexpr uint32_t ldb = ctx::tileK * (1 + B_PAD_K);
[[maybe_unused]] static constexpr uint32_t b_off = ctx::tileK * B_OFF_K;
static_assert(a_off + ctx::tileK <= lda && B_OFF_K <= B_PAD_K, "an offset row must fit its padded stride");
// Staging moves 32-bit words of K-adjacent elements; an A offset that is not
// word aligned (A_OFF_ELEMS) falls back to single elements.
static constexpr uint32_t kWordElems = 4 / sizeof(ctx::input_t);
static constexpr uint32_t kAWordElems = ((a_off % kWordElems) == 0 && (lda % kWordElems) == 0) ? kWordElems : 1;
static_assert((ctx::tileK % kWordElems) == 0, "a K tile holds whole words");
#if WGMMA_SWIZZLE
#if !defined(WGMMA_RMAJOR_A) || !defined(WGMMA_KMAJOR_B) || !defined(WGMMA_SS)
#error "WGMMA_SWIZZLE swizzles row-major A and K-major B of the SS form"
#endif
#endif
#if B_RELAYOUT
#ifdef WGMMA_KMAJOR_B
#error "B_RELAYOUT picks the B layout per K tile; do not combine it with WGMMA_KMAJOR_B"
#endif
// Odd K tiles: one bank row short of a B tile past the even tiles' base.
static constexpr uint32_t b_relayout_off = ctx::tileK * ctx::xtileN
    - (VX_CFG_NUM_THREADS * (__riscv_xlen / 8)) / sizeof(ctx::input_t);
#endif

// Where a staged row-major element goes: its swizzled place under WGMMA_SWIZZLE.
static inline __attribute__((always_inline)) ctx::input_t *stage_ptr(ctx::input_t *ptr) {
#if WGMMA_SWIZZLE
  return ctx::swizzle(ptr);
#else
  return ptr;
#endif
}

// WGMMA_AB_ALIAS: B is read out of the CTA's A tile, its column n being A's
// row n, so the first warp's A descriptor and the B descriptor are the same.
#ifdef WGMMA_AB_ALIAS
#if defined(WGMMA_RS) || !defined(WGMMA_RMAJOR_A) || !defined(WGMMA_KMAJOR_B) || (A_PAD_K != B_PAD_K) || (A_OFF_K != B_OFF_K)
#error "WGMMA_AB_ALIAS needs both operands in shared memory, row-major A and K-major B with the same rows"
#endif
#endif

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pA = reinterpret_cast<ctx::input_t *>(arg->A_addr);
  auto pB = reinterpret_cast<ctx::input_t *>(arg->B_addr);
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);

  uint32_t N = arg->N;
  uint32_t K = arg->K;

  // The CTA is one warp per issue slot (main.cpp): its shape is a compile-time
  // constant, so the staging loops below unroll with constant smem offsets.
  constexpr uint32_t num_warps = VX_CFG_ISSUE_WIDTH;
  constexpr uint32_t num_threads = num_warps * VX_CFG_NUM_THREADS;
  constexpr uint32_t cta_M = num_warps * ctx::xtileM;
  uint32_t tid = threadIdx.x;
  __builtin_assume(tid < num_threads);
  uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  uint32_t tile_row = blockIdx.y * cta_M;
  uint32_t tile_col = blockIdx.x * ctx::xtileN * N_TILES;

  // Shared memory layout: A [cta_M × lda] then B [tileK × per_warp_N]
  auto smem   = reinterpret_cast<ctx::input_t *>(__local_mem());
  auto A_smem = smem;
#ifdef WGMMA_AB_ALIAS
  auto B_smem = A_smem;
#else
  auto B_smem = smem + cta_M * lda;
#if B_RELAUNCH
  B_smem += arg->b_shift;
#endif
#endif

#if N_TILES > 1
  static_assert(!B_RELAYOUT && !B_RELAUNCH, "N_TILES takes the plain K-major B staging");
#ifndef WGMMA_KMAJOR_B
#error "N_TILES > 1 needs WGMMA_KMAJOR_B"
#endif
  ctx::fragment_acc fragCs[N_TILES];
  for (uint32_t j = 0; j < N_TILES; ++j) {
    ctx::fill_fragment(fragCs[j], 0);
  }
#else
  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);
#endif

#ifdef WGMMA_RMAJOR_A
  constexpr uint32_t a_ldm = lda;         // row-major A: ldm = row stride in elements
#else
  constexpr uint32_t a_ldm = 0;           // block-major A
#endif
#if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
  size_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(a_ldm);
#endif
  // One WGMMA group per K tile, on barrier 1 (__syncthreads uses 0).
  ctx::commit_groups<1> cg(1, get_local_group_id(), num_warps, num_warps);

#if KUNROLL > 1
#pragma unroll KUNROLL
#endif
  for (uint32_t k = 0; k < K; k += ctx::tileK) {
    // Cooperatively load A [cta_M × tileK] into smem.
    //   Default (block-major):  A_smem[a_blockmajor_idx(r, c)].
    //   WGMMA_RMAJOR_A:         A_smem[r * tileK + c] — row-major M-outer
    //   K-inner, matching the abuf row-major fetch (ldm = tileK). This is
    //   the same layout the DXA worker produces, used to isolate whether
    //   the abuf row-major path is correct independent of the DXA writer.
    // Both loops stage a 32-bit word of kWordElems K-adjacent elements per
    // store: K is contiguous within an smem row in every layout here.
  #ifdef WGMMA_RMAJOR_A
    auto a_at = [&](uint32_t r, uint32_t c) { return r * lda + a_off + c; };
  #else
    auto a_at = [&](uint32_t r, uint32_t c) { return ctx::a_blockmajor_idx(r, c); };
  #endif
    constexpr uint32_t a_words = cta_M * ctx::tileK / kAWordElems;
  #pragma unroll
    for (uint32_t i = 0; i < a_words; i += num_threads) {
      if ((a_words % num_threads) != 0 && i + tid >= a_words) {
        break;
      }
      uint32_t idx = (i + tid) * kAWordElems;
      uint32_t r = idx / ctx::tileK;
      uint32_t c = idx % ctx::tileK;
      auto src = pA + (tile_row + r) * K + (k + c);
      auto dst = stage_ptr(A_smem + a_at(r, c));
      if constexpr (kAWordElems > 1) {
        *reinterpret_cast<uint32_t *>(dst) = *reinterpret_cast<const uint32_t *>(src);
      } else {
        *dst = *src;
      }
    }

#ifndef WGMMA_AB_ALIAS
    // Cooperatively load B into smem:
    //   Default (block-major):  B_smem[(k_blk*N_STEPS + n_blk)*BW + n_in*tcK + k_in]
    //   WGMMA_KMAJOR_B:         B_smem[c * ldb + b_off + r] — N-outer, K-inner.
    // B is N-contiguous in memory: a thread loads kWordElems rows of one
    // column and stores them as one K-contiguous word.
  #if B_RELAYOUT
    bool b_kmajor = ((k / ctx::tileK) & 1) == 0;
    auto B_tile = b_kmajor ? B_smem : (B_smem + b_relayout_off);
  #endif
    auto b_at = [&](uint32_t r, uint32_t c) {
#ifdef WGMMA_KMAJOR_B
      return stage_ptr(B_smem + c * ldb + b_off + r);
#elif B_RELAYOUT
      return b_kmajor ? (B_tile + c * ctx::tileK + r) : (B_tile + ctx::b_blockmajor_idx(r, c));
    #else
      return B_smem + ctx::b_blockmajor_idx(r, c);
    #endif
    };
    constexpr uint32_t b_cols = ctx::xtileN * N_TILES;
    constexpr uint32_t b_words = ctx::tileK * b_cols / kWordElems;
  #pragma unroll
    for (uint32_t i = 0; i < b_words; i += num_threads) {
      if ((b_words % num_threads) != 0 && i + tid >= b_words) {
        break;
      }
      uint32_t idx = i + tid;
      uint32_t r = (idx / b_cols) * kWordElems;
      uint32_t c = idx % b_cols;
      auto src = pB + (k + r) * N + (tile_col + c);
      if constexpr (kWordElems > 1) {
        ctx::input_t e[kWordElems];
        for (uint32_t j = 0; j < kWordElems; ++j) {
          e[j] = src[j * N];
        }
        uint32_t word;
        __builtin_memcpy(&word, e, sizeof(word));
        *reinterpret_cast<uint32_t *>(b_at(r, c)) = word;
      } else {
        *b_at(r, c) = *src;
      }
    }
#else
    (void)pB;
#endif

    __syncthreads();

    // Each warp's A slice — base differs by layout:
    //   block-major: warp_rank * a_warp_elems (per a_blockmajor_idx packing).
    //   row-major:   warp_rank * xtileM * lda + a_off  (per kernel's m*lda + k).
  #ifdef WGMMA_RMAJOR_A
    auto A_warp = A_smem + warp_rank * ctx::xtileM * lda + a_off;
  #else
    auto A_warp = A_smem + warp_rank * ctx::a_warp_elems;
  #endif
  #ifdef WGMMA_KMAJOR_B
    auto desc_b = vt::vx_make_smem_desc(B_smem + b_off, ldb * sizeof(ctx::input_t), WGMMA_SWIZZLE);
#else
  #if B_RELAYOUT
    auto desc_b = vt::vx_make_smem_desc(B_tile, b_kmajor ? ctx::tileK * sizeof(ctx::input_t) : 0);
  #else
    auto desc_b = vt::vx_make_smem_desc(B_smem, 0); // block-major: stride field unused
  #endif
  #endif

  #if N_TILES > 1
  #if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
    ctx::fragment_a fragA;
    ctx::load_matrix_sync(fragA, A_warp, a_ldm, a_lane_off);
  #else
    auto desc_a = vt::vx_make_smem_desc(A_warp, a_ldm * sizeof(ctx::input_t));
  #endif
    for (uint32_t j = 0; j < N_TILES; ++j) {
      auto desc_bj = vt::vx_make_smem_desc(B_smem + j * ctx::xtileN * ldb + b_off, ldb * sizeof(ctx::input_t));
    #if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
      ctx::mma_async(fragCs[j], fragA, desc_bj, fragCs[j]);
    #else
      ctx::mma_async(fragCs[j], desc_a, desc_bj, fragCs[j]);
    #endif
    }
    (void)desc_b;
  #elif defined(WGMMA_RS) && (WGMMA_NRC <= 16)
    // RS: A from registers, B from smem (NRC <= 16 only).
    ctx::fragment_a fragA;
    ctx::load_matrix_sync(fragA, A_warp, a_ldm, a_lane_off);
    ctx::mma_async(fragC, fragA, desc_b, fragC);
  #else
    // SS: both from smem
    auto desc_a = vt::vx_make_smem_desc(A_warp, a_ldm * sizeof(ctx::input_t), WGMMA_SWIZZLE);
    ctx::mma_async(fragC, desc_a, desc_b, fragC);
  #endif
    // The next K tile overwrites this tile's operands: the group's wait
    // covers every warp's reads, so it also stands for the CTA barrier.
    cg.commit_group();
    cg.wait_group<0>();
  }

  // Store C tile using wgmma_context's n-major store
  auto out = pC + (tile_row + warp_rank * ctx::xtileM) * N + tile_col;
#if N_TILES > 1
  for (uint32_t j = 0; j < N_TILES; ++j) {
    ctx::store_matrix_sync(out + j * ctx::xtileN, fragCs[j], N);
  }
#else
  ctx::store_matrix_sync(out, fragC, N);
#endif
}
