#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// FP32 SIMT GEMM (FMA on the FPUs) after CUTLASS 2.x MmaPipelined (Sm50 arch
// tag): C = alpha * A * B with A M x K row-major, B N x K (K-contiguous) and C
// row-major. A CTA computes BM x BN through a two-stage shared-memory buffer of
// BK-deep K tiles, filled by global loads staged in registers; a warp computes
// WTM x WTN as an LM x LN lane grid (row-major, rows interleaved by ILV), each
// lane IM x IN sub-tiles of 4 x 4 spaced LM*4 rows and LN*4 columns apart.
#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 128
#endif
#ifndef BK
#define BK 8
#endif
#ifndef LM
#define LM 4
#endif
#ifndef LN
#define LN 8
#endif
#ifndef ILV
#define ILV 2
#endif
#ifndef IM
#define IM 2
#endif
#ifndef IN
#define IN 2
#endif
#define WTM (LM * IM * 4)
#define WTN (LN * IN * 4)
// shared-memory row padding (floats), as CUTLASS's SIMT transpose padding
#ifndef PAD
#define PAD 4
#endif
// fragments double-buffered in registers (the next k's loads ahead of this k's FMAs)
#ifndef FDB
#define FDB 1
#endif
// epilogue: 1 staged through shared memory row by row (CUTLASS's), 0 direct stores
#ifndef EPI
#define EPI 1
#endif

// CPA (with GEN): CUTLASS MmaMultistage, STAGES stages filled by 4 B cp.async.
// The main loop unrolls STAGES K tiles: 2 by default, as 4 adds code (842
// static instructions instead of 502) without saving cycles.
#ifndef CPA
#define CPA 0
#endif
#ifndef STAGES
#define STAGES 2
#endif

// GEN: the main loop is generated (gen_mainloop.py), hand-allocated registers
#ifndef GEN
#define GEN 0
#endif

typedef struct {
  uint32_t M, N, K;
  float    alpha;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
