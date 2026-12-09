#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Results per element: __builtin_fmaf and the libm fmaf.
#define FMAF_FORMS 2

typedef struct {
  uint32_t num_points;
  uint64_t src_addr; // num_points x {a, b, c}
  uint64_t dst_addr; // num_points x FMAF_FORMS
} kernel_arg_t;

#endif
