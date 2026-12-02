#include <vx_spawn2.h>
#include "common.h"

// The flag is read and written with AMOs, which the last-level cache
// resolves, so no core spins on a stale L1 copy.
static inline uint32_t amo_or(volatile uint32_t* addr, uint32_t value) {
  uint32_t prev;
  asm volatile("amoor.w %0, %2, (%1)" : "=r"(prev) : "r"(addr), "r"(value) : "memory");
  return prev;
}

// Every block but block 0, each on a core of its own, marks itself ready and
// spins on the flag with AMOs, streaming stores between the reads so its
// core's translation traffic never pauses; it records how many reads it took,
// giving up after spin_limit. Block 0 waits until one of them is ready, so its barrier
// runs while they spin, passes the barrier, then raises the flag; it records
// how long it waited for the ready mark.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto flag = reinterpret_cast<volatile uint32_t*>(arg->flag_addr);
  auto ready = reinterpret_cast<volatile uint32_t*>(arg->ready_addr);
  auto spins = reinterpret_cast<uint32_t*>(arg->spins_addr);
  if (blockIdx.x == 0) {
    uint32_t n = 0;
    while (n < arg->spin_limit && amo_or(ready, 0) == 0) {
      ++n;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      spins[0] = n;
      amo_or(flag, 1);
    }
  } else {
    amo_or(ready, 1);
    auto sink = reinterpret_cast<volatile uint32_t*>(arg->sink_addr) + blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n = 0;
    while (n < arg->spin_limit && amo_or(flag, 0) == 0) {
      for (uint32_t k = 0; k < 32; ++k) {
        *sink = k;
      }
      ++n;
    }
    if (threadIdx.x == 0) {
      spins[blockIdx.x] = n;
    }
  }
}
