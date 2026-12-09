#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define VOTE_CASES 5 // predicates voted on, per thread
#define VOTE_WORDS 4 // all, any, uni, ballot (low 32 bits)

typedef struct {
  uint64_t dst_addr; // num_warps * threads_per_warp * VOTE_CASES * VOTE_WORDS uint32_t words
} kernel_arg_t;

#endif
