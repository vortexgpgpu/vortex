#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// The registers the test fills and reads back: caller-saved ones, which a kernel
// may use without restoring them. t3-t6, then x32-x63 (window 1), which a build
// with 32 registers does not have.
#define NUM_IREGS 4
#define NUM_WREGS 32
#define NUM_WORDS (NUM_IREGS + NUM_WREGS)

// The word that fill_k leaves in register r of its lane.
#define TAG(gid, r) (0xA5000000u | ((gid) << 8) | (r))
#define IS_TAG(v)   (((v) >> 24) == 0xA5u)

typedef struct {
  uint64_t dst_addr;
} kernel_arg_t;

#endif
