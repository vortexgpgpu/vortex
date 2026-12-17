#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// One launch, grid far larger than the warp pool: each CTA reads fcsr at
// entry, then dirties frm/fflags. A warp launching into a reused slot must
// start from the reset fcsr (frm=0, fflags=0), not the previous CTA's.
typedef struct {
  uint32_t count;
  uint32_t pad;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
