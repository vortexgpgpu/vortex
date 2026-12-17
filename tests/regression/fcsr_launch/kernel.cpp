#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto dst = reinterpret_cast<uint32_t*>(arg->dst_addr);
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

  // Read fcsr before anything can rewrite it. The grid is far larger than
  // the warp pool, so most CTAs launch into a slot a previous CTA dirtied;
  // every launch must still see the reset fcsr.
  long fcsr;
  __asm__ volatile("csrr %0, fcsr" : "=r"(fcsr));
  if (vx_thread_id() == 0 && i < arg->count) {
    dst[i] = (uint32_t)fcsr;
  }

  // Dirty this warp's FP CSRs for the next occupant of the slot:
  // frm=RTZ and an inexact fadd (NX).
  float one, tiny, r;
  __asm__ volatile("fmv.w.x %0, %1" : "=f"(one) : "r"((long)0x3f800000));
  __asm__ volatile("fmv.w.x %0, %1" : "=f"(tiny) : "r"((long)0x2f800000));
  __asm__ volatile("csrwi frm, 1\n\t"
                   "fadd.s %0, %1, %2, rne"
                   : "=f"(r) : "f"(one), "f"(tiny));
  (void)r;
}
