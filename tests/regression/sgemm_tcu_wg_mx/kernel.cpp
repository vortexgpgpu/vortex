#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE,
                              false, WGMMA_NRC, vt::ldst_matrix_enabled>;

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  static_assert(sizeof(ctx::input_t) == 1, "MX WGMMA inputs use byte storage");
  auto pA = reinterpret_cast<const uint8_t *>(arg->A_addr);
  auto pB = reinterpret_cast<const uint8_t *>(arg->B_addr);
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  auto pMxA = reinterpret_cast<const uint32_t *>(arg->MX_A_addr);
  auto pMxB = reinterpret_cast<const uint32_t *>(arg->MX_B_addr);
#ifdef TCU_MX_TLS
  auto pATensorScale = reinterpret_cast<const float *>(arg->A_tensor_scale_addr);
  auto pBTensorScale = reinterpret_cast<const float *>(arg->B_tensor_scale_addr);
#endif

  size_t N = arg->N;
  size_t K = arg->K;
  // The CTA is one warp per issue slot (main.cpp): its shape is a compile-time
  // constant, so the staging loops below unroll with constant smem offsets.
  constexpr uint32_t num_warps = VX_CFG_ISSUE_WIDTH;
  constexpr uint32_t num_threads = num_warps * VX_CFG_NUM_THREADS;
  constexpr uint32_t cta_m = num_warps * ctx::xtileM;
  uint32_t tid = threadIdx.x;
  __builtin_assume(tid < num_threads);
  uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  size_t tile_row = blockIdx.y * cta_m;
  size_t tile_col = blockIdx.x * ctx::xtileN;
  uint32_t num_k_tiles = K / ctx::tileK;

  auto A_smem = reinterpret_cast<uint8_t *>(__local_mem());
  auto B_smem = A_smem + cta_m * ctx::tileK;
  ctx::fragment_a fragA;
  ctx::fragment_b fragB;
  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);

#if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
  size_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(ctx::tileK);
#endif

  // One WGMMA group per K tile, on barrier 1 (__syncthreads uses 0).
  ctx::commit_groups<1> cg(1, get_local_group_id(), num_warps, num_warps);

#if KUNROLL > 1
#pragma unroll KUNROLL
#endif
  for (size_t k = 0; k < K; k += ctx::tileK) {
    uint32_t k_tile = k / ctx::tileK;
    // Stage A (row-major) and B (K-major) a word at a time: both are
    // K-contiguous in memory and in smem, and K and tileK are word multiples.
    static_assert((ctx::tileK % 4) == 0, "a K tile holds whole words");
    constexpr uint32_t k_words = ctx::tileK / 4;
    constexpr uint32_t a_words = cta_m * k_words;
  #pragma unroll
    for (uint32_t idx = tid; idx < a_words; idx += num_threads) {
      uint32_t row = idx / k_words;
      uint32_t col = idx % k_words;
      reinterpret_cast<uint32_t *>(A_smem)[idx] =
          *reinterpret_cast<const uint32_t *>(pA + (tile_row + row) * K + k + col * 4);
    }
    constexpr uint32_t b_words = ctx::xtileN * k_words;
  #pragma unroll
    for (uint32_t idx = tid; idx < b_words; idx += num_threads) {
      uint32_t col = idx / k_words;
      uint32_t k_word = idx % k_words;
      reinterpret_cast<uint32_t *>(B_smem)[idx] =
          *reinterpret_cast<const uint32_t *>(pB + (tile_col + col) * K + k + k_word * 4);
    }
    __syncthreads();

    uint32_t tile_m = blockIdx.y * num_warps + warp_rank;
    auto pTileMxA = pMxA + (tile_m * num_k_tiles + k_tile) * VX_CFG_NUM_THREADS;
    auto pTileMxB = pMxB + (blockIdx.x * num_k_tiles + k_tile) * VX_CFG_NUM_THREADS;
    ctx::load_mx_metadata(fragA, pTileMxA);
    ctx::load_mx_metadata(fragB, pTileMxB);

    auto A_warp = A_smem + warp_rank * ctx::xtileM * ctx::tileK;
    auto desc_b = vt::vx_make_smem_desc(B_smem, ctx::tileK);
#if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
    ctx::load_matrix_sync(fragA, A_warp, ctx::tileK, a_lane_off);
    ctx::mma_async(fragC, fragA, desc_b, fragC);
#else
    auto desc_a = vt::vx_make_smem_desc(A_warp, ctx::tileK);
    ctx::mma_async(fragC, desc_a, desc_b, fragC);
#endif
    // The next K tile overwrites this tile's operands: the group's wait
    // covers every warp's reads, so it also stands for the CTA barrier.
    cg.commit_group();
    cg.wait_group<0>();
  }

#ifdef TCU_MX_TLS
  if constexpr (std::is_same<vt::ITYPE, vt::nvfp4>::value || std::is_same<vt::ITYPE, vt::lnsf4>::value) {
    float tensor_scale = (*pATensorScale) * (*pBTensorScale);
    for (uint32_t r = 0; r < ctx::fragment_acc::NR; ++r)
      fragC.data[r] *= tensor_scale;
  }
#endif
  auto out = pC + (tile_row + warp_rank * ctx::xtileM) * N + tile_col;
  ctx::store_matrix_sync(out, fragC, N);
}
