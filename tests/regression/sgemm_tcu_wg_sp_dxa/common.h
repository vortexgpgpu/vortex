#ifndef _SGEMM_TCU_WG_SP_DXA_COMMON_H_
#define _SGEMM_TCU_WG_SP_DXA_COMMON_H_

#include <stdint.h>

#ifndef WGMMA_NRC
  #define WGMMA_NRC 8
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

// K tiles per iteration of the K loop
#ifndef KUNROLL
#define KUNROLL 1
#endif

// TCU_LD the sparse metadata before the DXA wait instead of after it
#ifndef META_EARLY
#define META_EARLY 0
#endif

// DXA-copy the sparse metadata into LMEM and TCU_LD it from there
#ifndef META_LMEM
#define META_LMEM 0
#endif

// 1: warp-specialized ring. A producer warp DXA-loads each stage (compressed
// A, K-major B from B^T, and the metadata) into a STAGES-deep ring; the
// consumer warpgroup runs KSUB sync sparse WGMMAs per stage. 0: one k-tile
// per DXA round trip.
#ifndef SP_RING
#define SP_RING 0
#endif

// 1: warp-specialized ping-pong with async sparse WGMMA (the dense
// sgemm_tcu_wg_pp's shape): a producer warpgroup and two consumer warpgroups
// taking the CTA's tiles in turn. A and B are staged in the 128-byte swizzle
// (A rows 128 bytes, B rows 256 bytes: KSUB * tileK = 128 fp16) and each
// WGMMA reads its metadata from the stage. Implies SP_RING's host setup.
#ifndef SP_PP
#define SP_PP 0
#endif
#if SP_PP && !SP_RING
#undef SP_RING
#define SP_RING 1
#endif

// SP_RING: stages in flight, k-tiles per stage, and CTAs per core (persistent).
#ifndef STAGES
#define STAGES 4
#endif
#ifndef KSUB
#if SP_PP
#define KSUB 16
#else
#define KSUB 8
#endif
#endif
#ifndef PERSIST
#define PERSIST 2
#endif
// SP_RING B staging: 0 = K-major rows from B^T, 1 = the packed candidate-pair
// layout (DXA Flat scatter from B [K][N])
#ifndef SP_BFLAT
#define SP_BFLAT 0
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;    // compressed A in global memory (M x K/2 elements)
  uint64_t B_addr;    // dense B in global memory (K x N elements)
  uint64_t C_addr;    // output C in global memory (M x N elements)
  uint64_t meta_sp_addr; // smem-format sparse metadata per tile
} kernel_arg_t;

#endif
