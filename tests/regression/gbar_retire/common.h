#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define GBAR_PROBE_ID 1
#define GBAR_SYNC_ID  2

// cycles that cover a global barrier's round trip
#define SETTLE_ITERS 400

typedef struct {
  uint32_t num_cores;
  uint64_t open_addr;   // uint32_t per core: phase at the first arrivals
  uint64_t early_addr;  // uint32_t per core: phase with one warp still missing
  uint64_t done_addr;   // uint32_t per core: phase after the last arrival
} kernel_arg_t;

#endif // _COMMON_H_
