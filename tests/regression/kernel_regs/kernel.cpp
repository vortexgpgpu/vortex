#include "common.h"
#include <vx_spawn2.h>

#define KR_STR_(x) #x
#define KR_STR(x) KR_STR_(x)

// Each thread passes its value through x31 of window KERNEL_WIN: x255 at the
// default window 7, the last register of a 256-register file. The literal
// windows of the vx_rpfx prefixes are what the compiler records in the
// kernel's register note. The asm writes that register, so it clobbers it:
// compiled with more than 32 registers, the kernel could otherwise keep a
// value there across the asm.
__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  auto src = reinterpret_cast<const uint32_t *>(arg->src_addr);
  auto dst = reinterpret_cast<uint32_t *>(arg->dst_addr);
  uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  // The warps of this kernel whose registers the register file holds, as the
  // CTA dispatcher counts them from the kernel's register count: the host
  // checks it against the runtime's occupancy query.
  if (gid == 0)
    dst[arg->num_points] = vx_resident_warps();
  if (gid >= arg->num_points)
    return;
  uint32_t a = src[gid];
  uint32_t r;
#if KERNEL_WIN == 0
  // Window 0 needs no prefix, which a device without windows does not decode.
  __asm__ volatile("addi %[r], %[a], 1" : [r] "=r"(r) : [a] "r"(a));
#else
  __asm__ volatile(".option push\n\t"
                   ".option norvc\n\t"
                   "vx_rpfx " KR_STR(KERNEL_WIN) ", 0, 0, 0\n\t"
                                                 "addi x31, %[a], 1\n\t"
                                                 "vx_rpfx 0, " KR_STR(KERNEL_WIN) ", 0, 0\n\t"
                                                                                  "addi %[r], x31, 0\n\t"
                                                                                  ".option pop"
                   : [r] "=&r"(r)
                   : [a] "r"(a)
                   : "x" KR_STR(KERNEL_X31));
#endif
  dst[gid] = r;
}
