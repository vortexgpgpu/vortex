#ifndef _DXA_LANE_COMMON_H_
#define _DXA_LANE_COMMON_H_

#include <stdint.h>

// 3-D source tile, 2x2x2 floats; the two LMEM tile buffers sit BUF_STRIDE floats apart.
#define TILE0 2
#define TILE1 2
#define TILE2 2
#define TILE_ELEMS (TILE0 * TILE1 * TILE2)
#define BUF_STRIDE 64

typedef struct {
  uint32_t issue_lane;  // the only lane that issues the copy under test
  uint32_t coord[3];    // element coordinates of the tile it copies
  uint64_t dst_addr;    // both LMEM buffers, copied out
} kernel_arg_t;

#endif
