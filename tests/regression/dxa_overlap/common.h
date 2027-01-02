#ifndef _DXA_OVERLAP_COMMON_H_
#define _DXA_OVERLAP_COMMON_H_

#include <stdint.h>

// The source is one buffer of floats, read as 1-D, 2-D and 3-D arrays.
#define SRC_ELEMS 8192

// Every warp issues NUM_COPIES copies of its own before it waits for any of
// them; rank 0 also issues the multicast copy, in the middle of its own.
#define NUM_COPIES 6
#define MCAST_INDEX NUM_COPIES
#define NUM_BUFFERS (NUM_COPIES + 1)
#define GROUP_BAR (NUM_COPIES + 1)
#define BUF_ELEMS 128
#define BUF_FILL -1.0f

// One DXA descriptor: array size, tile size, and whether the tile is written
// transposed (K-major). `copy_coord` gives the tile each copy reads.
typedef struct {
  uint32_t rank;
  uint32_t size[3];
  uint32_t tile[3];
  bool kmajor;
} tile_desc_t;

static const tile_desc_t kTileDescs[NUM_BUFFERS] = {
    {1, {SRC_ELEMS, 1, 1}, {4, 1, 1}, false},   // one or two lines
    {2, {64, 128, 1}, {16, 8, 1}, false},       // eight rows
    {1, {SRC_ELEMS - 2, 1, 1}, {100, 1, 1}, false}, // one long unaligned row
    {3, {64, 16, 8}, {4, 4, 4}, false},         // sixteen short rows
    {2, {60, 128, 1}, {16, 4, 1}, true},        // transposed, row ends inside a line
    {2, {60, 64, 1}, {32, 4, 1}, false},        // rows past the array: fill value
    {2, {60, 128, 1}, {16, 6, 1}, false},       // multicast: runs alone
};

// The descriptor a warp's copy uses: each warp starts at another one, so short
// and long copies of different warps meet in every order.
static inline uint32_t copy_desc(uint32_t cta, uint32_t round, uint32_t copy) {
  return (copy == MCAST_INDEX) ? MCAST_INDEX : ((copy + cta + round) % NUM_COPIES);
}

static inline void copy_coord(uint32_t cta, uint32_t round, uint32_t copy, uint32_t coord[3]) {
  const uint32_t n = cta * 5 + round * 11 + copy * 3;
  coord[1] = coord[2] = 0;
  switch (copy_desc(cta, round, copy)) {
  case 0:
    coord[0] = n * 37 % (SRC_ELEMS - 4);
    break;
  case 1:
    coord[0] = n % 4 * 16;
    coord[1] = n % 15 * 8;
    break;
  case 2:
    coord[0] = round % 2 ? SRC_ELEMS - 50 : n * 61 % (SRC_ELEMS - 100); // ends inside a middle line
    break;
  case 3:
    coord[0] = n % 15 * 4 + 2;
    coord[1] = n % 4 * 4;
    coord[2] = n % 2 * 4;
    break;
  case 4:
    coord[0] = round % 2 ? 52 : n % 3 * 16 + 4;
    coord[1] = n % 31 * 4;
    break;
  case 5:
    coord[0] = round % 2 ? 64 : 48; // fully or partially past dimension 0, inside a line
    coord[1] = 61 + n % 4;
    break;
  default:
    coord[0] = round % 2 ? 48 : 0; // the second round ends inside a line
    coord[1] = round * 7 % 120;
    break;
  }
}

typedef struct {
  uint32_t num_rounds;
  uint32_t num_ctas; // co-resident single-warp CTAs of a core: one multicast group
  uint64_t dst_addr; // [cta][round][buffer][BUF_ELEMS]
} kernel_arg_t;

#endif
