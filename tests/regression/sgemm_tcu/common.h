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
// (at 32-thread warps, 4 x 4 warps of 16 x 16 need 16 warps), and its two
// shared-memory stages fit the core's local memory (64 warps of 8 threads have
// the warps for 64 x 64 but 16 KB of it); otherwise the longer side is halved,
// M first on a tie, until both fit. A warp holds one accumulator by default.
// -DWTM and -DWTN give each warp a WTM x WTN block of WMMA tiles (CUTLASS's
// warp tile): each A fragment serves WTN MMAs and each B fragment WTM, and
// sparse or MX metadata is reloaded per tile. Without register-named fragments
// (vx_wmma.r) every accumulator but one costs register copies around each MMA,
// and the extra fragments need more than 64 registers. -DWM, -DWN and -DKT
// override.
//
// Where the stage copy (8 B a thread and access) would not split a K block of
// 32 evenly over the CTA's threads in whole rows, as with a sparse A's half
// rows on few warps, the K block is the nearest one that does and fits: deeper
// first, then shallower.
#ifndef WTM
#define WTM 1
#endif
#ifndef WTN
#define WTN 1
#endif
constexpr uint32_t kTM = WTM, kTN = WTN;
namespace sgemm_tile {
using cfg = vortex::tensor::wmma_config_t<VX_CFG_NUM_THREADS, vortex::tensor::ITYPE, vortex::tensor::OTYPE>;
constexpr uint32_t kCtaTarget = 64, kKTarget = 32;
constexpr uint32_t kWarpM = kTM * cfg::tileM, kWarpN = kTN * cfg::tileN; // a warp's block
constexpr uint32_t at_least_1(uint32_t x) { return x ? x : 1; }
constexpr uint32_t kElemBytes = uint32_t(sizeof(vortex::tensor::ITYPE::dtype));
// The local memory a wm x wn CTA requests with K blocks of kt tiles: two
// stages of A's and B's rows, padded (main.cpp's smem_size).
constexpr uint32_t stage_bytes(uint32_t wm, uint32_t wn, uint32_t kt) {
  return 2 * (wm * kWarpM + wn * kWarpN) * (kt * cfg::tileK + PAD) * kElemBytes;
}
constexpr bool splits(uint32_t threads, uint32_t rows, uint32_t row_bytes) {
  return row_bytes % 8 == 0 && row_bytes >= 8 && threads % (row_bytes / 8) == 0 && rows % (threads / (row_bytes / 8)) == 0;
}
constexpr bool kt_fits(uint32_t wm, uint32_t wn, uint32_t kt) {
  const uint32_t threads = wm * wn * VX_CFG_NUM_THREADS;
  const uint32_t row_bytes = kt * cfg::tileK * kElemBytes;
  return splits(threads, wn * kWarpN, row_bytes) && splits(threads, wm * kWarpM, row_bytes / (SPARSE ? 2 : 1)) && stage_bytes(wm, wn, kt) <= VX_CFG_LMEM_SIZE;
}
constexpr uint32_t fit_kt(uint32_t wm, uint32_t wn, uint32_t kt) {
  return kt_fits(wm, wn, kt) ? kt : kt_fits(wm, wn, 2 * kt)            ? 2 * kt
                                : kt_fits(wm, wn, 4 * kt)              ? 4 * kt
                                : (kt >= 2 && kt_fits(wm, wn, kt / 2)) ? kt / 2
                                : (kt >= 4 && kt_fits(wm, wn, kt / 4)) ? kt / 4
                                                                       : kt;
}
constexpr uint32_t kKT0 = at_least_1(kKTarget / cfg::tileK);
// (WM << 16) | WN: halve the longer CTA side until WM x WN warps and the
// stages, at the K block they would take, fit.
constexpr uint32_t fit(uint32_t wm, uint32_t wn, uint32_t warps) {
  return ((wm * wn <= warps && stage_bytes(wm, wn, fit_kt(wm, wn, kKT0)) <= VX_CFG_LMEM_SIZE) || (wm == 1 && wn == 1))
             ? ((wm << 16) | wn)
         : (wn == 1 || (wm > 1 && wm * kWarpM >= wn * kWarpN)) ? fit(wm / 2, wn, warps)
                                                                       : fit(wm, wn / 2, warps);
}
constexpr uint32_t kFit = fit(at_least_1(kCtaTarget / kWarpM), at_least_1(kCtaTarget / kWarpN),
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
constexpr uint32_t kKT = sgemm_tile::fit_kt(kWM, kWN, sgemm_tile::kKT0);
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
