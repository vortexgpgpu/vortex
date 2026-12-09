#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// FS args of the primitive-order merge test (staged in device memory and
// handed to the raster work distributor as the fragment-dispatch parameter).
typedef struct {
  uint64_t chain_addr;   // one 32-bit word per pixel, row-major
  uint32_t width;        // pixels per row
  uint32_t spin;         // even layers spin this many steps before merging
} kernel_arg_t;

// The order-sensitive merge: c' = c * 31 + (layer + 1). Two fragments of one
// pixel merged the other way round give a word that differs by 30 * (a - b),
// never 0 mod 2^32 for distinct layers, so any out-of-order pair shows.
static inline uint32_t chain_step(uint32_t c, uint32_t layer) {
  return c * 31u + layer + 1u;
}

static inline uint32_t chain_seed(uint32_t x, uint32_t y) {
  return 0x9e3779b9u ^ (x * 0x10001u) ^ (y * 0x01000193u);
}

#endif
