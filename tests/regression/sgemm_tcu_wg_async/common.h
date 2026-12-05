#ifndef _SGEMM_TCU_WG_ASYNC_COMMON_H_
#define _SGEMM_TCU_WG_ASYNC_COMMON_H_

#include <stdint.h>

#ifndef WGMMA_NRC
#define WGMMA_NRC 32
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

// 1: per stage, WG_ARRIVE, the stage's async WGMMAs (the last with the group
// commit bit) and WG_WAIT WAITN; 0: wgmma_sync, the same schedule otherwise.
#ifndef ASYNC
#define ASYNC 1
#endif

// Async: a tile's first WGMMA computes D = A x B (ZC), reading no C, so the
// accumulator needs no clearing between tiles.
#ifndef ZC
#define ZC 1
#endif

// Shared-memory ring depth (stages of A and B in flight).
#ifndef STAGES
#define STAGES 2
#endif

// WGMMAs per stage: a stage holds KSUB x tileK of K.
#ifndef KSUB
#define KSUB 2
#endif

// Async: committed groups (stages) a warp keeps in flight.
#ifndef WAITN
#define WAITN 1
#endif

// Warpgroups per CTA: 2 gives a CTA tile two warpgroups compute from one
// shared B stage.
#ifndef WGS
#define WGS 1
#endif

// Warpgroups along N: the CTA tile is WGS / WGN warpgroups high and WGN
// WGMMA tiles wide. The warpgroups of one row share its A rows, and each
// reads its own N slice of the B stage (needs B_KMAJOR).
#ifndef WGN
#define WGN 1
#endif

// Persistent CTAs: 0 = one CTA per output tile; N = N CTAs per core, each
// looping over tiles with the stage ring running on across tiles.
#ifndef PERSIST
#define PERSIST 0
#endif

// Refill probe (async): in each warpgroup of the core the last issue slot's
// warp starts each stage's WGMMAs late, and right after each WG_WAIT the slot-0
// warp overwrites the late warp's A rows in the stage the wait released,
// without a barrier, before the stage's reload. A WG_WAIT that releases before
// every block has read the operands of the covered WGMMAs lets the late warp
// read the overwritten rows.
#ifndef REFILL
#define REFILL 0
#endif

// Compute-only timing probe: no DXA loads and no stage barriers, so the
// WGMMAs run on whatever shared memory holds (the WG_ARRIVE, commit and wait
// sequence is kept). The stages share one stage's shared memory, so a CTA
// takes one stage's LMEM. The result is not checked.
#ifndef NOLOAD
#define NOLOAD 0
#endif

// B staged K-major: each of the tile's xtileN columns is a row of BK elements
// in shared memory, loaded from a B^T [N][K] global matrix (a TN GEMM). 0
// stages B block-major from B [K][N].
#ifndef B_KMAJOR
#define B_KMAJOR 0
#endif

// 128-byte shared-memory swizzle of the A and B stages (needs B_KMAJOR, a
// 128-byte stage row, BK = 64 fp16, and VX_CFG_TCU_SWIZZLE_ENABLE): DXA writes
// the stages swizzled and the WGMMA descriptors name the swizzle.
#ifndef SWZ
#define SWZ 0
#endif

// Completion probe (async): read the last accumulator register right after the
// final WG_WAIT and again after the C store; a mismatch writes NaN to the
// warp's first C element.
#ifndef EPI_RP1
#define EPI_RP1 0
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
