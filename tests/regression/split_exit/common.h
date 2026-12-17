#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint64_t depth_addr; // uint32_t per thread of the grid
} kernel_arg_t;

#endif // _COMMON_H_
