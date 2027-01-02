#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// What each core's warp times, in cycles between two reads of mcycle.
enum {
  LAT_CSR  = 0, // nothing between the reads
  LAT_SYNC = 1, // a count-1 barrier: its own arrival completes it and releases the warp
  LAT_WAIT = 2, // a wait on a phase that has already passed: released at once
  LAT_GBAR = 3, // a global barrier over every core, the cores aligned first
  LAT_COUNT
};

typedef struct {
  uint32_t num_cores;
  uint32_t rounds;
  uint64_t lat_addr; // uint32_t [core][LAT_COUNT], from the last round
} kernel_arg_t;

#endif // _COMMON_H_
