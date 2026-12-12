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

// K tiles per iteration of the K loop
#ifndef KUNROLL
#define KUNROLL 1
#endif

// CTA-tiled kernel, selected by defining WM: the structure of CUTLASS's
// tensor-op MmaPipelined. WM x WN warps, one WMMA tile each, cover a CTA tile
// of WM * tileM x WN * tileN. A K block of KT K tiles goes through two
// shared-memory stages, rows padded by PAD elements against bank conflicts: the
// warps compute on one stage while the next block, fetched by 8 B global loads
// into registers, is stored to the other, with one barrier per K block.
// OCC (host only, with WM): > 0 sets the resident CTAs per SM to exactly OCC by
// raising the CTA's local-memory request, with no hardware change.
#ifdef WM
#ifndef WN
#define WN 1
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
#endif

typedef struct {
  uint32_t M, N, K;
  uint32_t cta_M;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
