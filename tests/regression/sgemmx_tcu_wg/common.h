#ifndef _SGEMMX_TCU_WG_COMMON_H_
#define _SGEMMX_TCU_WG_COMMON_H_

#include <stdint.h>

// Warp-specialized ping-pong GEMM, the structure of CUTLASS's SM90
// KernelTmaWarpSpecializedPingpong. With USE_DXA, the CTA is three warpgroups
// and warpgroup 0 is the producer: its first warp issues every stage's DXA
// loads (TMA) once the stage is released; its other warps exit. Without DXA,
// up to two producer warpgroups (warpgroup 0 and warpgroup 3) copy each
// released stage through the LSU. Warpgroups 1 and 2 are
// consumers, each on its own output tile, taking the CTA's tiles in turn with
// asynchronous WGMMAs; their k loops alternate through two order barriers. The
// stage ring runs in tile order across both consumers. At 32-thread warps
// and four issue slices, a consumer's tile is CUTLASS's 64 x 64 x 64 (32
// accumulator registers). C = A x B with A M x K row-major, B N x K (K-contiguous), C
// row-major.
#ifndef WGMMA_NRC
#define WGMMA_NRC 32
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

// The stage: kKSUB WGMMAs of K, CUTLASS's 64 at every warp size (the WGMMA
// tile's K changes with it). The ring: as CUTLASS sizes its stage count from
// shared memory (StageCountAutoCarveout), the most stages, a power of two up
// to four, that the local memory holds; if it cannot hold two stages of 64,
// the stage halves until it can. -DKSUB and -DSTAGES override.
#include <tensor_cfg.h>
namespace sgemmx_wg_tile {
using cfg = vortex::tensor::wgmma_config_t<VX_CFG_NUM_THREADS, vortex::tensor::ITYPE,
                                           vortex::tensor::OTYPE, WGMMA_NRC>;
constexpr uint32_t stage_bytes(uint32_t ksub) {
  return (VX_CFG_ISSUE_WIDTH * cfg::xtileM + cfg::xtileN) * ksub * cfg::tileK
       * uint32_t(sizeof(vortex::tensor::ITYPE::dtype));
}
constexpr uint32_t fit_ksub(uint32_t ksub) {
  return (ksub <= 1 || 2 * stage_bytes(ksub) <= VX_CFG_LMEM_SIZE) ? ksub : fit_ksub(ksub / 2);
}
constexpr uint32_t fit_stages(uint32_t stages, uint32_t ksub) {
  return (stages <= 1 || stages * stage_bytes(ksub) <= VX_CFG_LMEM_SIZE) ? stages : fit_stages(stages / 2, ksub);
}
} // namespace sgemmx_wg_tile
#ifdef KSUB
constexpr uint32_t kKSUB = KSUB;
#else
constexpr uint32_t kKSUB = sgemmx_wg_tile::fit_ksub((64 / sgemmx_wg_tile::cfg::tileK) ? (64 / sgemmx_wg_tile::cfg::tileK) : 1);
#endif
#ifdef STAGES
constexpr uint32_t kSTAGES = STAGES;
#else
constexpr uint32_t kSTAGES = sgemmx_wg_tile::fit_stages(4, kKSUB);
#endif

// 0: producer warpgroups copy A and B into each stage through the LSU, as
// 32-bit words. 1: a producer warp stages them with DXA transfers.
#ifndef USE_DXA
#define USE_DXA 0
#endif

// SWIZZLE=1: A and B are staged in the WGMMA swizzled shared-memory layout
// (VX_CFG_TCU_SWIZZLE_ENABLE): the DXA writes it, or the LSU producer stores
// each word at its swizzled place, and the descriptors mark it, so the tile
// buffers read a bank row's worth of matrix rows per LMEM access. 0 stages
// them row-major. By default the DXA stages are swizzled where the
// configuration has the swizzle and a staged row fits an LMEM bank row; the
// LSU producer's are not: at 512^3 on h100 its swizzled stores cost more
// than the gather saves.
#include <lmem_slot.h>
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
constexpr bool kSwizzleFits =
    kKSUB * sgemmx_wg_tile::cfg::tileK * sizeof(vortex::tensor::ITYPE::dtype) <= vortex::lmem_bank_row_bytes();
#else
constexpr bool kSwizzleFits = false;
#endif
#ifdef SWIZZLE
constexpr bool kSwizzle = SWIZZLE;
#else
constexpr bool kSwizzle = USE_DXA && kSwizzleFits;
#endif

// Producer warpgroups: the DXA producer is one warp of one warpgroup; the LSU
// producer takes up to two, as many as the consumers, from the warpgroups
// they leave free.
constexpr uint32_t kProdWG = USE_DXA ? 1 : (VX_CFG_NUM_WARPS / VX_CFG_ISSUE_WIDTH - 2 < 2 ? VX_CFG_NUM_WARPS / VX_CFG_ISSUE_WIDTH - 2 : 2);
static_assert(kProdWG >= 1, "a producer and two consumer warpgroups fit the core");

// LATE = cycles: each k-step one warp of each consumer warpgroup starts late,
// and the producer poisons a released stage before its reload, so a stage
// released before all its readers have read it gives a wrong result. The delay
// spins on mcycle, so the instruction count follows timing.
#ifndef LATE
#define LATE 0
#endif
// The LSU producer never runs a stage ahead of its consumers, so an early
// release could not reach a poisoned stage: LATE checks the DXA producer only.
static_assert(!(LATE && !USE_DXA), "LATE needs USE_DXA=1");

// Persistent CTAs: 0 = one CTA per output tile; N = N CTAs per core, each
// looping over tiles with the stage ring running on across tiles.
#ifndef PERSIST
#define PERSIST 1
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
