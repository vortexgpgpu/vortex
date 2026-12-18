#ifndef _SGEMMX_TCU_WG_COMMON_H_
#define _SGEMMX_TCU_WG_COMMON_H_

#include <stdint.h>

// Warp-specialized ping-pong GEMM, the structure of CUTLASS's SM90
// KernelTmaWarpSpecializedPingpong: the CTA is three warpgroups. Warpgroup 0
// is the producer: its first warp issues every stage's DXA loads (TMA) once
// the stage is released; its other warps exit. Warpgroups 1 and 2 are
// consumers, each on its own output tile, taking the CTA's tiles in turn with
// asynchronous WGMMAs; their k loops alternate through two order barriers. The
// stage ring runs in tile order across both consumers. The defaults, at
// 32-thread warps, are CUTLASS's 64 x 64 x 64 tile (32 accumulator registers),
// four stages. C = A x B with A M x K row-major, B N x K (K-contiguous), C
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

// Shared-memory ring depth (stages of A and B in flight).
#ifndef STAGES
#define STAGES 4
#endif

// WGMMAs per stage: a stage holds KSUB x tileK of K.
#ifndef KSUB
#define KSUB 4
#endif

// LATE = cycles: each k-step one warp of each consumer warpgroup starts late,
// and the producer poisons a released stage before its reload, so a stage
// released before all its readers have read it gives a wrong result. The delay
// spins on mcycle, so the instruction count follows timing.
#ifndef LATE
#define LATE 0
#endif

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
