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

// The structure of CUTLASS's two-stage tensor-op GEMM (MmaPipelined, no
// cp.async): WM x WN warps, one WMMA tile each, cover a CTA tile of
// WM * tileM x WN * tileN. A K block of KT K tiles goes through two
// shared-memory stages, rows padded by PAD elements against bank conflicts: the
// warps compute on one stage while the next block, fetched by 8 B global loads
// into registers, is stored to the other, with one barrier per K block. The
// defaults, at 32-thread warps, are CUTLASS's 64 x 64 x 32 CTA of 32 x 16 warp
// tiles. C = A x B with A M x K row-major, B N x K (K-contiguous), C row-major.
// OCC (host only): > 0 sets the resident CTAs per SM to exactly OCC by raising
// the CTA's local-memory request, with no hardware change.
#ifndef WM
#define WM 2
#endif
#ifndef WN
#define WN 4
#endif
#ifndef KT
#define KT 2
#endif
#ifndef PAD
#define PAD 8
#endif
#ifndef OCC
#define OCC 0
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
