#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// One word of each 64-byte memory block: every load misses and every store
// dirties a line of its own, which a later fill evicts and writes back.
#define BLOCK_WORDS 16

typedef struct {
  uint64_t src_addr;
  uint64_t dst_addr;
  uint32_t rounds;
  uint32_t num_threads;  // threads in the grid
} kernel_arg_t;

static inline uint32_t src_value(uint32_t block) {
  return 0x9E3779B9u * (block + 1);
}

static inline uint32_t dst_value(uint32_t block) {
  return src_value(block) ^ 0x5A5A5A5Au;
}

#endif
