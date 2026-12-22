#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#ifndef NUM_THREADS
#define NUM_THREADS 4
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

#include <dtcu_cfg.h>   // DTCU_ENGINE_{SOCKET,CLUSTER}

// How the kernel orders its descriptor stores before the start instruction.
#define KDESC_ORDER_READBACK 1 // AMO done = 0, AMO read-back of the last words (the supported way)
#define KDESC_ORDER_NONE     0 // plain stores, then the start at once: breaks the rule and fails on the RTL

typedef struct {
  uint32_t M, N, K;
  uint32_t engine;     // DTCU_ENGINE_SOCKET or DTCU_ENGINE_CLUSTER
  uint32_t rounds;     // descriptors the kernel builds and runs, one after the other
  uint32_t order;      // KDESC_ORDER_*
  uint64_t tmpl_addr;  // rounds descriptors written by the host: what the kernel copies from
  uint64_t shape_addr; // rounds lines of 64 bytes, each starting with the round's M|N word
  uint64_t desc_addr;  // rounds descriptor slots the kernel fills (the host leaves a filler pattern in them)
} kernel_arg_t;

#endif
