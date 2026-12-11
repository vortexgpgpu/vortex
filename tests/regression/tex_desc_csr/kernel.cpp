// Descriptor-mode TEX latch test: every trip writes VX_CSR_TEX_DESC and samples
// that descriptor at once, with no instruction consuming a texel between trips,
// so a later trip's csrw lands while earlier samples still wait at the TEX
// input. Each trip must return its own descriptor's texel. The handle sequence
// depends on the hardware warp id, so an aliased per-warp CSR index shows.
#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <VX_types.h>
#include "common.h"

#define TEX_DESC_TRIP(i) do { \
    __asm__ volatile ("csrw 0x800, %0" :: "r"(h[i])); \
    __asm__ volatile (".insn r4 %1, 5, %2, %0, %3, %4, %5" \
        : "=r"(r[i]) : "i"(RISCV_CUSTOM1), "i"(VX_TEX_FUNCT2_DESC), "r"(0), "r"(0), "r"(0)); \
  } while (0)

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto handles = reinterpret_cast<const uint64_t*>(arg->handles_addr);
  auto dst = reinterpret_cast<uint32_t*>(arg->dst_addr);
  auto wids = reinterpret_cast<uint32_t*>(arg->wid_addr);
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t wid = vx_warp_id();
  uintptr_t h[TRIPS];
  uint32_t r[TRIPS];
  for (uint32_t i = 0; i < TRIPS; ++i) {
    h[i] = (uintptr_t)handles[(wid * 5 + i) % HANDLES];
  }
  TEX_DESC_TRIP(0); TEX_DESC_TRIP(1); TEX_DESC_TRIP(2); TEX_DESC_TRIP(3);
  TEX_DESC_TRIP(4); TEX_DESC_TRIP(5); TEX_DESC_TRIP(6); TEX_DESC_TRIP(7);
  for (uint32_t i = 0; i < TRIPS; ++i) {
    dst[gid * TRIPS + i] = r[i];
  }
  wids[gid] = wid;
}
