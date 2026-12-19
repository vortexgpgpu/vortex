#ifndef _SGEMM_TCU_WG_DXA_COMMON_H_
#define _SGEMM_TCU_WG_DXA_COMMON_H_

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

// Bytes of local memory left unused below the tile buffers, so the tiles and
// their shared-memory descriptors can sit above a given LMEM offset.
#ifndef LMEM_PAD
#define LMEM_PAD 0
#endif

// B_KMAJOR: elements of padding after each staged B^T row, so a B row's
// stride in shared memory is tileK + B_LDM_PAD. It must keep the stride a
// multiple of the TCU's B K-slice (vx_make_smem_desc).
#ifndef B_LDM_PAD
#define B_LDM_PAD 0
#endif

// SWIZZLE, a mask of the operands that land in the WGMMA swizzled
// shared-memory layout (VX_CFG_TCU_SWIZZLE_ENABLE, dxa::Swizzle::Wgmma) and
// whose descriptors mark it: 1 A, 2 B (with B_KMAJOR), 3 both. The tile
// buffers then read a bank row's worth of its rows per access.
#ifndef SWIZZLE
#define SWIZZLE 0
#endif

// One warp of each CTA, a different one per K tile, starts its WGMMA this
// many cycles late, and the DXA warp overwrites a buffer released by the
// WGMMA group before it reloads it. A buffer released before every warp has
// read it gives a wrong result; a lost release hangs.
#ifndef LATE
#define LATE 0
#endif

// K tiles per iteration of the K loop
#ifndef KUNROLL
#define KUNROLL 1
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
