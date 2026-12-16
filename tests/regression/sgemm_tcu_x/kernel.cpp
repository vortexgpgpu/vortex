#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>

namespace vt = vortex::tensor;
using ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, 8, 0, vt::ldst_matrix_enabled>;
using in_t = ctx::input_t;

constexpr uint32_t NT = VX_CFG_NUM_THREADS;

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  auto pA = reinterpret_cast<const in_t *>(arg->A_addr);
  auto pB = reinterpret_cast<const in_t *>(arg->B_addr);     // column-major B: B^T rows, K contiguous
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;

  // one warp per CTA, one WMMA tile per warp
  const uint32_t warp = threadIdx.x / NT;
  const uint32_t m0 = blockIdx.y * ctx::tileM, n0 = blockIdx.x * ctx::tileN;

  ctx::fragment_acc acc;
  ctx::fill_fragment(acc, 0);

  // fragments straight from global memory; the lane offsets are computed once
  const uint32_t a_lane = ctx::lane_offset<ctx::fragment_a>(K);
  const uint32_t b_lane = ctx::lane_offset<ctx::fragment_b, vt::col_major>(K);
  const in_t *aW = pA + (m0 + warp * ctx::tileM) * K;
  const in_t *bW = pB + n0 * K;
  for (uint32_t k0 = 0; k0 < K; k0 += ctx::tileK) {
    ctx::fragment_a fa;
    ctx::fragment_b fb;
    ctx::load_matrix_sync<vt::row_major, 0>(fa, aW + k0, K, a_lane);
    // the warp's one N tile as an unroll_for step: this inlining order gives
    // the instruction schedule behind the cycle counts in README.md
    vt::unroll_for<1>([&](auto) {
      ctx::load_matrix_sync<vt::col_major, 0>(fb, bW + k0, K, b_lane);
      ctx::mma_sync(acc, fa, fb, acc);
    });
  }

  auto pTile = pC + (m0 + warp * ctx::tileM) * N + n0;
  ctx::store_matrix_sync(pTile, acc, N);
}
