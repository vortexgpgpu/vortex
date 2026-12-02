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

// Progress each spinning block must have made before block 0's barrier.
static constexpr uint32_t kProgress = 64;
// The spinning blocks' stores stride one 4 KiB page per store across more
// pages than a data TLB holds, so their translations keep missing.
static constexpr uint32_t kPageWords = 4096 / sizeof(uint32_t);
static constexpr uint32_t kSinkPages = 64;

// Every block but block 0, each on a core of its own, spins on the flag with
// AMOs, storing across kSinkPages pages and counting its progress between the
// reads, so its core's translation traffic and TLB misses never pause; it
// records how many reads it took, giving up after spin_limit. Block 0 waits
// until every other block has made kProgress steps, so its barrier runs while
// they spin, passes the barrier, then raises the flag; it records how long it
// waited.
__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  auto flag = reinterpret_cast<volatile uint32_t *>(arg->flag_addr);
  auto progress = reinterpret_cast<volatile uint32_t *>(arg->progress_addr);
  auto spins = reinterpret_cast<uint32_t *>(arg->spins_addr);
  if (blockIdx.x == 0) {
    uint32_t n = 0;
    for (uint32_t b = 1; b < arg->num_blocks; ++b) {
      while (n < arg->spin_limit && amo_or(&progress[b], 0) < kProgress) {
        ++n;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      spins[0] = n;
      amo_or(flag, 1);
    }
  } else {
    auto sink = reinterpret_cast<volatile uint32_t *>(arg->sink_addr) + blockIdx.x * kSinkPages * kPageWords + threadIdx.x;
    uint32_t n = 0;
    while (n < arg->spin_limit && amo_or(flag, 0) == 0) {
      for (uint32_t k = 0; k < 32; ++k) {
        sink[((n * 32 + k) % kSinkPages) * kPageWords] = k;
      }
      if (threadIdx.x == 0) {
        amo_add(&progress[blockIdx.x], 1);
      }
      ++n;
    }
    if (threadIdx.x == 0) {
      spins[blockIdx.x] = n;
    }
  }
}
