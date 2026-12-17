#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define SHFL_MASKS 5  // thread masks every case runs under
#define SHFL_CASES 16 // shuffles, see shfl_op()
#define SHFL_BURST 5  // four shuffles and a ballot back to back, and a scan

#define SHFL_WORDS (SHFL_MASKS * SHFL_CASES + SHFL_BURST + 1)

enum { SHFL_UP, SHFL_DOWN, SHFL_BFLY, SHFL_IDX };

typedef struct {
  uint64_t dst_addr; // num_warps * threads_per_warp * SHFL_WORDS uint64_t words
  uint32_t scans;    // times each warp repeats the scan
} kernel_arg_t;

// One shuffle: the mode and its three operands, as thread tid passes them.
typedef struct {
  int mode;
  int bval;
  int cval;
  int mask;
} shfl_op_t;

// A shuffle's lanes are grouped in segments: bits of the thread index in mask
// name the segment, cval bounds the index within it.
static inline shfl_op_t shfl_op(uint32_t c, uint32_t tid, uint32_t nt) {
  const int all = nt - 1;            // the whole warp
  const int half = nt / 2;
  const int half_seg = 0x3f & ~(half - 1);
  switch (c) {
  case 0:  return {SHFL_UP, 1, all, 0};
  case 1:  return {SHFL_UP, half, all, 0};
  case 2:  return {SHFL_DOWN, 1, all, 0};
  case 3:  return {SHFL_DOWN, half, all, 0};
  case 4:  return {SHFL_BFLY, 1, all, 0};
  case 5:  return {SHFL_BFLY, half, all, 0};
  case 6:  return {SHFL_BFLY, all, all, 0};
  case 7:  return {SHFL_IDX, 0, all, 0};
  case 8:  return {SHFL_IDX, all, all, 0};
  case 9:  return {SHFL_IDX, all - (int)tid, all, 0};
  case 10: return {SHFL_IDX, (int)(tid * 5 + 3) & all, all, 0};
  case 11: return {SHFL_UP, 1, half - 1, half_seg};
  case 12: return {SHFL_DOWN, 1, half - 1, half_seg};
  case 13: return {SHFL_IDX, 1, half - 1, half_seg};
  case 14: return {SHFL_BFLY, 2, 3, 0x3c};
  default: return {SHFL_DOWN, 1, half, 0};
  }
}

// The threads active in each mask: all, the odd ones, either half, which leaves
// the last or the first packets of a warp wider than the ALU all masked, and the
// second quarter, which leaves one packet when the ALU has that many lanes.
static inline uint64_t shfl_mask(uint32_t m, uint32_t nt) {
  const uint64_t full = (uint64_t(2) << (nt - 1)) - 1;
  const uint64_t low = (uint64_t(1) << (nt / 2)) - 1;
  switch (m) {
  case 0:  return full;
  case 1:  return full & 0xaaaaaaaaaaaaaaaaull;
  case 2:  return low;
  case 3:  return full & ~low;
  default: return low & ~(low >> (nt / 4));
  }
}

// Thread tid's value: distinct per warp and thread in both 32-bit halves.
static inline uint64_t shfl_value(uint32_t wid, uint32_t tid) {
  return (uint64_t(0xa5000000u + (wid << 8) + tid) << 32) | (0x5a000000u + (wid << 8) + tid);
}

#endif
