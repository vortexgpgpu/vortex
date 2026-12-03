#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Register aliasings of FDIV.S / FSQRT.S, each a different micro-op sequence.
enum {
  OP_DIV,         // rd, rs1, rs2 distinct
  OP_DIV_RD_RS1,  // rd == rs1
  OP_DIV_RD_RS2,  // rd == rs2
  OP_DIV_SELF,    // rd == rs1 == rs2
  OP_DIV_SRC_EQ,  // rs1 == rs2, rd distinct
  OP_SQRT,        // rd, rs1 distinct
  OP_SQRT_SELF,   // rd == rs1
  OP_COUNT
};

typedef struct {
  uint32_t op;
  uint32_t num_points;
  uint64_t a_addr;
  uint64_t b_addr;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
