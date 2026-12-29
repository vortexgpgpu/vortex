#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint32_t lmem_words;
  // 0: each CTA's out word is the sum of its local memory; 1: its local
  // memory base, the slot the dispatcher gave it
  uint32_t report_base;
  uint64_t out_addr;
} kernel_arg_t;

#endif
