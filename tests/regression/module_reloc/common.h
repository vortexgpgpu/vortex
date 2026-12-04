#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Words of thread-local scratch per hart: 1 KB, so the harts' TLS blocks run
// past the end of the image's last page. The prologue clears every hart's
// block; the kernel touches only its first and last words.
#define TLS_WORDS 256

#define CTOR_VALUE 0x100u
#define BIAS_VALUE 7u

typedef struct {
  uint32_t count;
  uint64_t src_addr;
  uint64_t dst_addr;
} kernel_arg_t;

static inline uint32_t op_ref(uint32_t sel, uint32_t x) {
  switch (sel % 3) {
  case 0:  return x + 0x11;
  case 1:  return x * 3;
  default: return x ^ 0x5a5a;
  }
}

static inline uint32_t tls_ref(uint32_t i) {
  // word 0 starts at its .tdata initializer 1, the last word at 0
  return 1 + 3 * i;
}

#endif
