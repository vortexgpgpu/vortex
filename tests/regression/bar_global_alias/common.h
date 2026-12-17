#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Both barriers use id 0 on purpose. vortex::barrier(0) packs
// rs1 = get_local_group_id(), which is 0 in CTA 0, and vortex::gbarrier(0)
// packs rs1 = 0x80000000: the handles differ only in the global bit, so the
// barrier unit must keep their state in separate entries.
#define BAR_ALIAS_ID 0

typedef struct {
  uint32_t num_cores;
  uint32_t num_groups;
  uint32_t group_size;
  uint64_t p0_addr;   // uint32_t per core: local phase at first arrival
  uint64_t p1_addr;   // uint32_t per core: local phase after one local
                      // generation and one global generation
} kernel_arg_t;

#endif // _COMMON_H_
