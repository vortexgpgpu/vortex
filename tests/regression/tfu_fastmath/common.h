#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Plain libm calls and FP operators that a -ffast-math build lowers to the TFU.
enum {
  OP_EXP2 = 0,
  OP_EXP,
  OP_EXP10,
  OP_LOG2,
  OP_LOG,
  OP_LOG10,
  OP_SIN,
  OP_COS,
  OP_TANH,
  OP_DIV,
  OP_DIV_SHARED,
  OP_RECIP,
  OP_RSQRT,
  OP_SQRT,
  OP_COUNT
};

typedef struct {
  uint32_t op;
  uint32_t num_points;
  uint64_t src_addr;
  uint64_t src2_addr;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
