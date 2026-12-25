#ifndef _COMMON_H_
#define _COMMON_H_

#define NUM_LOADS 8

typedef struct {
  uint32_t num_tasks;
  uint32_t size;
  uint32_t stride;  
  uint64_t src0_addr;
  uint64_t src1_addr;
  uint64_t dst_addr;  
  uint32_t skip;
} kernel_arg_t;

// With -d, a lane sits out the iterations where this is false: a third of a
// coalescer group's lanes are masked, a different third each iteration.
static inline bool mstress_active(uint32_t gid, uint32_t i) {
  return ((gid * 5 + i) % 3) != 0;
}

#endif