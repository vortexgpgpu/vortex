#include "common.h"
#include <math.h>
#include <vx_spawn2.h>

// Both spellings of the fused multiply-add must compile to fmadd.s, with one
// rounding: the Makefile rejects a kernel that calls libm's fmaf, and the host
// checks every result bit-exact against a fused reference.
__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->num_points)
    return;
  auto src = reinterpret_cast<const float *>(arg->src_addr) + 3 * i;
  auto dst = reinterpret_cast<float *>(arg->dst_addr) + FMAF_FORMS * i;
  dst[0] = __builtin_fmaf(src[0], src[1], src[2]);
  dst[1] = fmaf(src[0], src[1], src[2]);
}
