#ifndef _COMMON_H_
#define _COMMON_H_

// Trips per thread, and the texstate handles they cycle through.
#define TRIPS    8
#define HANDLES  16

typedef struct {
  uint64_t handles_addr;   // HANDLES 64-bit device addresses of texstates
  uint64_t dst_addr;       // per thread: TRIPS texels
  uint64_t wid_addr;       // per thread: its hardware warp id
} kernel_arg_t;

#endif
