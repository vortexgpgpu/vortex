#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>

namespace vt = vortex::tensor;
using ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, true, 8, 0, vt::ldst_matrix_enabled>;
using in_t = ctx::input_t;

constexpr uint32_t NT = VX_CFG_NUM_THREADS;

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  auto pA = reinterpret_cast<const in_t *>(arg->A_addr);       // compressed A, M x K/2
  auto pB = reinterpret_cast<const in_t *>(arg->B_addr);       // column-major B: B^T rows, K contiguous
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  auto pMeta = reinterpret_cast<const uint32_t *>(arg->meta_sp_addr);
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;
  const uint32_t KA = K / 2;

  // one warp per CTA, one WMMA tile per warp
  const uint32_t warp = threadIdx.x / NT;
  const uint32_t m0 = blockIdx.y * ctx::tileM, n0 = blockIdx.x * ctx::tileN;
  const uint32_t mw = m0 + warp * ctx::tileM;

  ctx::fragment_acc acc;
  ctx::fill_fragment(acc, 0);

  // fragments straight from global memory; the lane offsets are computed once
  const uint32_t a_lane = ctx::lane_offset<ctx::fragment_a>(KA);
  const uint32_t b_lane = ctx::lane_offset<ctx::fragment_b, vt::col_major>(K);
  const in_t *aW = pA + mw * KA;
  const in_t *bW = pB + n0 * K;
  // metadata: one section of meta_stride words per (tileM row block, K tile), as the host packs it
  const uint32_t num_k_tiles = K / ctx::tileK;
  const uint32_t *mW = pMeta + (mw / ctx::tileM) * num_k_tiles * ctx::meta_stride;
  for (uint32_t k0 = 0; k0 < K; k0 += ctx::tileK) {
    ctx::fragment_a fa;
    ctx::fragment_b fb;
    ctx::load_matrix_sync<vt::row_major, 0>(fa, aW + k0 / 2, KA, a_lane);
    ctx::load_sp_metadata(fa, mW);
    ctx::load_matrix_sync<vt::col_major, 0>(fb, bW + k0, K, b_lane);
    ctx::mma_sync(acc, fa, fb, acc);
    mW += ctx::meta_stride;
  }

  auto pTile = pC + mw * N + n0;
  ctx::store_matrix_sync(pTile, acc, N);
}
