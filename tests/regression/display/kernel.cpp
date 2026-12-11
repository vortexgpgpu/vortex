#include <vx_spawn2.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < arg->width && y < arg->height) {
    auto line = reinterpret_cast<uint32_t*>(arg->dst_addr + uint64_t(y) * arg->pitch);
    line[x] = gradient_pixel(x, y);
  }
}
