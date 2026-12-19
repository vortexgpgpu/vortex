#ifndef _DXA_COPY_COMMON_H_
#define _DXA_COPY_COMMON_H_

#include <stdint.h>

#ifndef TYPE
#define TYPE float
#endif

#define DXA_MAX_DIMS 5

// Benchmark sample stride: one word of every 64-byte line, at a position that
// rotates with the line and the transfer, so a run checks every word slot.
#define BENCH_LINE_ELEMS (64 / sizeof(TYPE))

// Benchmark output: a header, then one record per CTA.
#define BENCH_HDR_WORDS 2  // DXA workers per socket, DXA contexts per worker
#define BENCH_CTA_WORDS 1  // the CTA's cycles from its first issue to its last tile

typedef struct {
  uint32_t ndim;               // number of dimensions (1-5)
  uint32_t sizes[DXA_MAX_DIMS];  // per-dimension array sizes
  uint32_t tiles[DXA_MAX_DIMS];  // per-dimension tile sizes
  uint32_t grids[DXA_MAX_DIMS];  // per-dimension grid sizes (sizes[d]/tiles[d])
  uint32_t num_tiles;          // tiles in the array
  uint32_t transfers;          // benchmark: tile transfers, over all CTAs (tile = transfer % num_tiles)
  uint32_t buffers;            // benchmark: shared-memory buffers per CTA (transfers in flight)
  uint32_t sample_stride;      // benchmark: tile elements per checked word
  uint64_t src_addr;
  uint64_t dst_addr;           // the copied tile(s), or the benchmark's checked words
  uint64_t stats_addr;         // benchmark: header and per-CTA records
} kernel_arg_t;

#endif
