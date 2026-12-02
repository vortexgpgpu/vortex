#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint64_t flag_addr;
  uint64_t progress_addr;
  uint64_t spins_addr;
  uint64_t sink_addr;
  uint32_t spin_limit;
} kernel_arg_t;

#endif
