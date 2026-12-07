#ifndef _GFX_OM_FIXED_COMMON_H_
#define _GFX_OM_FIXED_COMMON_H_

#include <stdint.h>

// One thread runs `cases` random merges per format of kFormats and counts the
// ones where a merge disagrees with the reference.
// A thread's texels live in memory rather than on its stack, whose words are
// interleaved across the threads and take no sub-word access: four 16-byte
// texels and a depth/stencil texel.
#define SCRATCH_WORDS 20

// The first mismatch a thread finds, for the host to print: kind (1 general,
// 2 built for the format, 3 attachment-level), format, blend modes, factors,
// write mask, dual, then the eight source lanes, the destination, the
// reference and the result.
#define REPORT_WORDS 32

typedef struct {
  uint32_t cases;      // merges per thread per format
  uint32_t seed;
  uint32_t num_tasks;  // threads launched
  uint32_t bad_ref;    // control: a deliberately wrong reference, which must be caught
  uint64_t out_addr;   // uint32_t[num_tasks * 4]: mismatches (general, fixed, wrapper,
                       // half-float conversions)
  uint64_t scratch_addr; // uint32_t[num_tasks * SCRATCH_WORDS]: each thread's texels
  uint64_t report_addr;  // uint32_t[num_tasks * REPORT_WORDS]: each thread's first mismatch

} kernel_arg_t;

#endif
