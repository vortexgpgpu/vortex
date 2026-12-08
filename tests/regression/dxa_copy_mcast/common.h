#ifndef _DXA_COPY_MW_COMMON_H_
#define _DXA_COPY_MW_COMMON_H_

#include <stdint.h>

#ifndef TYPE
#define TYPE float
// Test modes (-m), absolute-rank masks:
//   0  rank 0 issues to every rank (dxa_multicast_2d helper)
//   1  rank 0 issues to the even ranks only (sparse mask)
//   2  the last rank issues to every rank
//   3  rank 1 issues to every rank except itself
// Ranks outside the mask must keep the sentinel the kernel pre-fills.
static inline uint32_t mc_issuer(uint32_t mode, uint32_t n) {
  return (mode == 2) ? (n - 1) : ((mode == 3) ? 1u : 0u);
}
static inline uint32_t mc_mask(uint32_t mode, uint32_t n) {
  uint32_t all = (n >= 32) ? ~0u : ((1u << n) - 1u);
  if (mode == 1) return all & 0x55555555u;
  if (mode == 3) return all & ~2u;
  return all;
}
#define MC_SENTINEL ((TYPE)-7)

#endif

// Intra-core multicast copy test arguments.
typedef struct {
  uint32_t tile_rows;
  uint32_t tile_cols;
  uint32_t src_row_stride;  // elements between source rows (descriptor stride)
  uint32_t num_recv;        // multicast group size (= CTAs sharing the tile)
  uint32_t mode;            // see mc_issuer() / mc_mask()
  uint64_t src_addr;
  uint64_t dst_addr;        // tightly packed: num_recv × tile_rows × tile_cols
} kernel_arg_t;

#endif
