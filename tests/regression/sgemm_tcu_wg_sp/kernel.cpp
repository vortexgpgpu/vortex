#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>

namespace vt = vortex::tensor;

using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, true, WGMMA_NRC, vt::ldst_matrix_enabled>;

// Per-warp smem layout: [A_compressed][reserved metadata row], then shared B.
static constexpr uint32_t smem_a_elems     = ctx::xtileM * (ctx::tileK / 2);
static constexpr uint32_t smem_a_bytes     = smem_a_elems * sizeof(ctx::input_t);
static constexpr uint32_t smem_b_elems     = ctx::tileK * ctx::xtileN;
[[maybe_unused]] static constexpr uint32_t smem_b_bytes = smem_b_elems * sizeof(ctx::input_t);
// SMEM bank-row width = NUM_THREADS × LSU_WORD_SIZE (= XLEN/8).
// On XLEN=64 each LMEM bank is 8 bytes wide, so the bank-row is 2× wider than the
// XLEN=32 case. per_warp_section must be aligned to this width so warps 1+ A starts
// land on a fresh LMEM bank-row — otherwise abuf's single-row fetch on XLEN=64 NT=16
// NRC=32 sparse pulls the previous warp's meta into the next warp's A stripe.
static constexpr uint32_t smem_bank_bytes  = VX_CFG_NUM_THREADS * (VX_CFG_XLEN / 8);
static constexpr uint32_t per_warp_section =
    ((smem_a_bytes + ctx::wg_meta_total_bytes + smem_bank_bytes - 1)
     / smem_bank_bytes)
    * smem_bank_bytes;

// Staging moves 32-bit words of K-adjacent elements.
static constexpr uint32_t kWordElems = 4 / sizeof(ctx::input_t);
static_assert(((ctx::tileK / 2) % kWordElems) == 0, "a sparse A row holds whole words");

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pA  = reinterpret_cast<ctx::input_t *>(arg->A_addr);   // compressed A
  auto pB  = reinterpret_cast<ctx::input_t *>(arg->B_addr);   // dense B

  size_t N = arg->N;
  size_t K = arg->K;

  // The CTA is one warp per issue slot (main.cpp): its shape is a compile-time
  // constant, so the staging loops below unroll with constant smem offsets.
  constexpr uint32_t num_warps = VX_CFG_ISSUE_WIDTH;
  constexpr uint32_t num_threads = num_warps * VX_CFG_NUM_THREADS;
  constexpr uint32_t cta_M = num_warps * ctx::xtileM;
  uint32_t tid = threadIdx.x;
  __builtin_assume(tid < num_threads);
  uint32_t lane = tid % VX_CFG_NUM_THREADS;
  uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  size_t tile_row = blockIdx.y * cta_M;
  size_t tile_col = blockIdx.x * ctx::xtileN;

  auto smem_base = reinterpret_cast<uint8_t*>(__local_mem());
  uint32_t smem_b_off =
      ((num_warps * per_warp_section + smem_bank_bytes - 1)
       / smem_bank_bytes) * smem_bank_bytes;
  auto B_smem = reinterpret_cast<ctx::input_t*>(smem_base + smem_b_off);

  // Initialize accumulator to zero
  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);

  size_t a_sp_stride = K / 2;
  uint32_t num_k_tiles = K / ctx::tileK;
  uint32_t meta_words_per_tile = ctx::wg_meta_total_bytes / 4;

#if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
  size_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(ctx::tileK / 2);
#endif

  // One WGMMA group per K tile, on barrier 1 (__syncthreads uses 0).
  ctx::commit_groups<1> cg(1, get_local_group_id(), num_warps, num_warps);

#if KUNROLL > 1
#pragma unroll KUNROLL
#endif
  for (size_t k = 0; k < K; k += ctx::tileK) {
    uint32_t k_tile = k / ctx::tileK;

    // Each warp loads its compressed A tile into its private TBUF section.
    auto A_smem_w = reinterpret_cast<ctx::input_t*>(
        smem_base + warp_rank * per_warp_section);
    // Staging moves 32-bit words of K-adjacent elements: A rows are
    // K-contiguous in memory and in smem.
    constexpr uint32_t a_words = smem_a_elems / kWordElems;
  #pragma unroll
    for (uint32_t i = lane; i < a_words; i += VX_CFG_NUM_THREADS) {
      uint32_t idx = i * kWordElems;
      uint32_t r = idx / (ctx::tileK / 2);
      uint32_t c = idx % (ctx::tileK / 2);
      auto src = pA + (tile_row + warp_rank * ctx::xtileM + r) * a_sp_stride + (k / 2 + c);
      if constexpr (kWordElems > 1) {
        reinterpret_cast<uint32_t *>(A_smem_w)[i] = *reinterpret_cast<const uint32_t *>(src);
      } else {
        A_smem_w[i] = *src;
      }
    }

    // Cooperative load: K-major B, matching the TBUF's strided descriptor.
    // B is N-contiguous in memory: a thread loads kWordElems rows of one
    // column and stores them as one K-contiguous word.
    constexpr uint32_t b_words = smem_b_elems / kWordElems;
  #pragma unroll
    for (uint32_t i = tid; i < b_words; i += num_threads) {
      uint32_t r = (i / ctx::xtileN) * kWordElems;
      uint32_t c = i % ctx::xtileN;
      auto src = pB + (k + r) * N + (tile_col + c);
      if constexpr (kWordElems > 1) {
        ctx::input_t e[kWordElems];
        for (uint32_t j = 0; j < kWordElems; ++j) {
          e[j] = src[j * N];
        }
        uint32_t word;
        __builtin_memcpy(&word, e, sizeof(word));
        *reinterpret_cast<uint32_t *>(B_smem + c * ctx::tileK + r) = word;
      } else {
        B_smem[c * ctx::tileK + r] = *src;
      }
    }

    __syncthreads();

    // Each warp consumes its A section from smem and metadata from global memory.
    auto A_warp  = reinterpret_cast<ctx::input_t*>(smem_base + warp_rank * per_warp_section);
    uint32_t tile_row_idx_w = blockIdx.y * num_warps + warp_rank;
    auto pMetaSp = reinterpret_cast<const uint32_t*>(arg->meta_sp_addr);
    auto meta_sp = pMetaSp
        + (tile_row_idx_w * num_k_tiles + k_tile) * meta_words_per_tile;
    auto desc_b = vt::vx_make_smem_desc(
        B_smem, ctx::tileK * sizeof(ctx::input_t));

    // TCU_LD loads sparse metadata before the WGMMA dispatch (both RS and SS modes).
    ctx::fragment_a fragA;
    ctx::load_sp_metadata(fragA, meta_sp);

  #if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
    // RS: A from registers, B from smem (NRC <= 16 only).
    ctx::load_matrix_sync(fragA, A_warp, ctx::tileK / 2, a_lane_off);
    ctx::mma_async(fragC, fragA, desc_b, fragC);
  #else
    // SS: both A and B from smem descriptors
    auto desc_a = vt::vx_make_smem_desc(
        A_warp, (ctx::tileK / 2) * sizeof(ctx::input_t));
    ctx::mma_async(fragC, desc_a, desc_b, fragC);
  #endif

    // The next K tile overwrites this tile's operands: the group's wait
    // covers every warp's reads, so it also stands for the CTA barrier.
    cg.commit_group();
    cg.wait_group<0>();
  }

  // Store C tile to global memory
  auto pC = reinterpret_cast<ctx::output_t*>(arg->C_addr);
  auto pTileC = pC + (tile_row + warp_rank * ctx::xtileM) * N + tile_col;
  ctx::store_matrix_sync(pTileC, fragC, N);
}
