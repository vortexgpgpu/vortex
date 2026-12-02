#include "common.h"
#include <vx_spawn2.h>

// The flag and the progress count are read and written with AMOs, which the
// last-level cache resolves, so no core spins on a stale L1 copy.
static inline uint32_t amo_or(volatile uint32_t *addr, uint32_t value) {
  uint32_t prev;
  asm volatile("amoor.w %0, %2, (%1)" : "=r"(prev) : "r"(addr), "r"(value) : "memory");
  return prev;
}

static inline uint32_t amo_add(volatile uint32_t *addr, uint32_t value) {
  uint32_t prev;
  asm volatile("amoadd.w %0, %2, (%1)" : "=r"(prev) : "r"(addr), "r"(value) : "memory");
  return prev;
}

// Progress the spinning blocks must have made before block 0's barrier.
static constexpr uint32_t kProgress = 64;

// Every block but block 0, each on a core of its own, spins on the flag with
// AMOs, streaming stores and counting its progress between the reads, so its
// core's translation traffic never pauses; it records how many reads it took,
// giving up after spin_limit. Block 0 waits until they have made kProgress
// steps, so its barrier runs while they spin, passes the barrier, then raises
// the flag; it records how long it waited.
__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  auto flag = reinterpret_cast<volatile uint32_t *>(arg->flag_addr);
  auto progress = reinterpret_cast<volatile uint32_t *>(arg->progress_addr);
  auto spins = reinterpret_cast<uint32_t *>(arg->spins_addr);
  if (blockIdx.x == 0) {
    amo_or(flag, 0);
    uint32_t n = 0;
    while (n < arg->spin_limit && amo_or(progress, 0) < kProgress) {
      ++n;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      spins[0] = n;
      amo_or(flag, 1);
    }
  } else {
    auto sink = reinterpret_cast<volatile uint32_t *>(arg->sink_addr) + blockIdx.x * blockDim.x + threadIdx.x;
    *sink = 0;
    uint32_t n = 0;
    while (n < arg->spin_limit && amo_or(flag, 0) == 0) {
      for (uint32_t k = 0; k < 32; ++k) {
        *sink = k;
      }
      amo_add(progress, 1);
      ++n;
    }
    if (threadIdx.x == 0) {
      spins[blockIdx.x] = n;
    }
  }
}
