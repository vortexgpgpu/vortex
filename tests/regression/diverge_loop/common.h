#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define MAX_KEYS 8

#ifndef TYPE
#define TYPE float
#endif

typedef struct {
  uint32_t num_points;
  uint32_t num_samples;
  uint32_t num_shadows;
  uint64_t t_addr;
  uint64_t color_addr;
  uint64_t occl_addr;
  uint64_t dst_addr;
  uint64_t keys_addr;
  uint64_t sorted_addr;
} kernel_arg_t;

#endif
