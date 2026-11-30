#include <vx_spawn2.h>
#include "common.h"

// Each thread reads one word of a fresh block and stores it, changed, into a
// block of its own: per round a read miss, a store miss and, once the cache is
// full, a dirty eviction for each thread of the grid.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  auto src = reinterpret_cast<volatile uint32_t*>(arg->src_addr);
  auto dst = reinterpret_cast<volatile uint32_t*>(arg->dst_addr);
  for (uint32_t r = 0; r < arg->rounds; ++r) {
    uint32_t block = r * arg->num_threads + gid;
    dst[block * BLOCK_WORDS] = src[block * BLOCK_WORDS] ^ 0x5A5A5A5Au;
  }
}
