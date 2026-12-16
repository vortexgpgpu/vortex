#ifndef _SGEMM_TCU_WG_PP_COMMON_H_
#define _SGEMM_TCU_WG_PP_COMMON_H_

#include <stdint.h>

// Warp-specialized ping-pong GEMM (the shape of CUTLASS's
// KernelTmaWarpSpecializedPingpong): the CTA is three warpgroups. Warpgroup 0
// is the producer: its first warp issues every stage's DXA loads, waiting on
// the stage's empty barrier only; its other warps exit. Warpgroups 1 and 2 are
// consumers, each on its own output tile, taking the CTA's tiles in turn with
// async WGMMA; their k loops alternate through the math order barriers. The
// stage ring runs in tile order across both consumers.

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

// Persistent CTAs: 0 = one CTA per output tile; N = N CTAs per core, each
// looping over tiles with the stage ring running on across tiles.
#ifndef PERSIST
#define PERSIST 1
#endif

// B staged K-major: each of the tile's xtileN columns is a row of BK elements
// in shared memory, loaded from a B^T [N][K] global matrix (a TN GEMM). 0
// stages B block-major from B [K][N].
#ifndef B_KMAJOR
#define B_KMAJOR 1
#endif

// 128-byte shared-memory swizzle of the A and B stages (needs B_KMAJOR, a
// 128-byte stage row, BK = 64 fp16, and VX_CFG_TCU_SWIZZLE_ENABLE): DXA writes
// the stages swizzled and the WGMMA descriptors name the swizzle.
#ifndef SWZ
#define SWZ 0
#endif

// 1: strength-reduced loops with no stack traffic. One stage induction
// x = stage * 256 gives the barrier ids (+x) and the stage's shared-memory
// descriptors (+x * stage_bytes / 256); the role values are warp-uniform; the
// producer walks tiles and k with no division; a tile's first k-step is peeled;
// the epilogue re-reads the CTA identity and the argument block instead of
// keeping them live across the tile loop. Needs B_KMAJOR, a power-of-two
// STAGES and K / BK a multiple of STAGES. 0: the plain ring loops.
#ifndef PPK
#define PPK 1
#endif

// 1: the epilogue writes C with DXA tensor stores (VX_CFG_EXT_DXA_S2G_ENABLE):
// each consumer warp stores its accumulators to the consumer's staging tile in
// shared memory, and the warpgroup's first warp writes the cta_M x cta_N tile
// out with one tensor store, overlapped with the consumer's next tile; the
// staging tile is rewritten once the store has read it (wait_group.read).
// Needs PPK. 0: each warp stores its fragment with thread stores.
#ifndef S2G
#define S2G 0
#endif

// With S2G, 1 (the default): the staging tile is 128-byte-wide panels in the
// 128-byte swizzle, one tensor store per panel, so a store packet's rows hit
// distinct local-memory banks. 0: one row-major staging tile, one store.
#ifndef S2G_SWZ
#define S2G_SWZ S2G
#endif

// 1: synchronous WGMMA on the same schedule: each consumer warpgroup issues a
// stage's KSUB WGMMAs with wgmma_sync and waits for them to retire before it
// releases the stage (no async WGMMA hardware needed). Needs PPK and no S2G.
// 0 (the default): async WGMMA, one committed group per stage.
#ifndef PP_SYNC
#define PP_SYNC 0
#endif

// With PP_SYNC, 1: A from registers (RS): each consumer warp loads its A
// fragment from the stage and issues wgmma_sync with the B descriptor only.
// Needs SWZ=0 and WGMMA_NRC <= 16. 0 (the default): A and B from shared memory.
#ifndef PP_RS
#define PP_RS 0
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
