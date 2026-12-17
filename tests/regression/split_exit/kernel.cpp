#include "common.h"
#include <vx_intrinsics.h>
#include <vx_spawn2.h>

// SPLIT returns the divergence-stack depth it found. Every warp then abandons
// the divergent region: TMC turns all its threads back on and the kernel
// returns without a JOIN, so the warp retires with the entry on its stack.
// One asm block, as code between the two would run on half of the threads.
__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  auto depth_ptr = reinterpret_cast<uint32_t *>(arg->depth_addr);
  uint32_t depth;
  __asm__ volatile(".insn r %1, 2, 0, %0, %2, x0\n\t" // split
                   ".insn r %1, 0, 0, x0, %3, x0"     // tmc
                   : "=&r"(depth)
                   : "i"(RISCV_CUSTOM0), "r"(vx_thread_id() & 1), "r"(-1)
                   : "memory");
  depth_ptr[blockIdx.x * blockDim.x + threadIdx.x] = depth;
}
