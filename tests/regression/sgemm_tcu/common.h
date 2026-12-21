#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#ifndef VX_CFG_NUM_THREADS
#define VX_CFG_NUM_THREADS 4
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

// SPARSE=1 takes a 2:4 sparse A, compressed to K/2, and its metadata. MX
// input types (mxfp8, mxbf8, mxfp4, nvfp4, lnsf4) carry block scales, and
// nvfp4 and lnsf4 a per-tensor scale applied to the result.
#ifndef SPARSE
#define SPARSE 0
#endif

// The structure of CUTLASS's two-stage tensor-op GEMM (MmaPipelined, no
// cp.async): kWM x kWN warps, one WMMA tile each, cover a CTA tile of
// kWM * tileM x kWN * tileN. A K block of kKT K tiles goes through two
// shared-memory stages, rows padded by PAD elements against bank conflicts: the
// warps compute on one stage while the next block, fetched by 8 B global loads
// into registers, is stored to the other, with one barrier per K block.
// C = A x B with A M x K row-major, B N x K (K-contiguous), C row-major.
// OCC (host only): > 0 sets the resident CTAs per SM to exactly OCC by raising
// the CTA's local-memory request, with no hardware change.
#ifndef PAD
#define PAD 8
#endif
#ifndef OCC
#define OCC 0
#endif

#include <tensor_cfg.h>

// The tiling follows the WMMA tile, which changes with the warp size, toward
// CUTLASS's 64 x 64 x 32 CTA. The K block is 32 deep at every warp size (but see kKT). The
// CTA is 64 x 64 when its WMMA tiles fit the core's warps, one tile per warp
// (at 32-thread warps, 4 x 4 warps of 16 x 16 need 16 warps); otherwise the
// longer side is halved, M first on a tie, until they fit. A warp holds one
// accumulator: the TCU reads it from fixed registers, so a second would cost a
// register copy per MMA. -DWM, -DWN and -DKT override.
namespace sgemm_tile {
using cfg = vortex::tensor::wmma_config_t<VX_CFG_NUM_THREADS, vortex::tensor::ITYPE, vortex::tensor::OTYPE>;
constexpr uint32_t kCtaTarget = 64, kKTarget = 32;
constexpr uint32_t at_least_1(uint32_t x) { return x ? x : 1; }
// (WM << 16) | WN: halve the longer CTA side until WM x WN warps fit.
constexpr uint32_t fit(uint32_t wm, uint32_t wn, uint32_t warps) {
  return (wm * wn <= warps || (wm == 1 && wn == 1)) ? ((wm << 16) | wn)
       : (wn == 1 || (wm > 1 && wm * cfg::tileM >= wn * cfg::tileN)) ? fit(wm / 2, wn, warps)
       : fit(wm, wn / 2, warps);
}
constexpr uint32_t kFit = fit(at_least_1(kCtaTarget / cfg::tileM), at_least_1(kCtaTarget / cfg::tileN),
                              VX_CFG_NUM_WARPS);
} // namespace sgemm_tile

#ifdef WM
constexpr uint32_t kWM = WM;
#else
constexpr uint32_t kWM = sgemm_tile::kFit >> 16;
#endif
#ifdef WN
constexpr uint32_t kWN = WN;
#else
constexpr uint32_t kWN = sgemm_tile::kFit & 0xffff;
#endif
#ifdef KT
constexpr uint32_t kKT = KT;
#else
// Where the stage copy (8 B a thread and access) would not split a K block of
// 32 evenly over the CTA's threads in whole rows, as with a sparse A's half
// rows on few warps, the nearest K block that does: deeper first, then
// shallower.
namespace sgemm_tile {
constexpr uint32_t kThreads = kWM * kWN * VX_CFG_NUM_THREADS;
constexpr bool splits(uint32_t rows, uint32_t row_bytes) {
  return row_bytes % 8 == 0 && row_bytes >= 8 && kThreads % (row_bytes / 8) == 0
      && rows % (kThreads / (row_bytes / 8)) == 0;
}
constexpr bool kt_splits(uint32_t kt) {
  const uint32_t row_bytes = kt * cfg::tileK * uint32_t(sizeof(vortex::tensor::ITYPE::dtype));
  return splits(kWN * cfg::tileN, row_bytes) && splits(kWM * cfg::tileM, row_bytes / (SPARSE ? 2 : 1));
}
constexpr uint32_t fit_kt(uint32_t kt) {
  return kt_splits(kt) ? kt : kt_splits(2 * kt) ? 2 * kt : kt_splits(4 * kt) ? 4 * kt
       : (kt >= 2 && kt_splits(kt / 2)) ? kt / 2 : (kt >= 4 && kt_splits(kt / 4)) ? kt / 4 : kt;
}
} // namespace sgemm_tile
constexpr uint32_t kKT = sgemm_tile::fit_kt(sgemm_tile::at_least_1(sgemm_tile::kKTarget / sgemm_tile::cfg::tileK));
#endif

typedef struct {
  uint32_t M, N, K;     // K in stored elements (a 4-bit operand stores two per byte)
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
  uint64_t sp_meta_addr; // SPARSE: A's 2:4 metadata
  uint64_t mx_A_addr;    // MX: A's block scales
  uint64_t mx_B_addr;    // MX: B's block scales
  float tensor_scale;    // nvfp4, lnsf4: A's per-tensor scale x B's
  uint64_t cycles_addr;  // PROFILE_ENABLE: each CTA's main-loop cycles
} kernel_arg_t;

#endif
