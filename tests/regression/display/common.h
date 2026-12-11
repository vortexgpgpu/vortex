#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint32_t width;
  uint32_t height;
  uint32_t pitch;
  uint64_t dst_addr;
} kernel_arg_t;

// XRGB8888 gradient: red along x, green along y, blue from both. The X byte
// is set so that a scanout that reads it would show in the CRC.
inline uint32_t gradient_pixel(uint32_t x, uint32_t y) {
  const uint32_t r = (x * 4) & 0xFF;
  const uint32_t g = (y * 8) & 0xFF;
  const uint32_t b = (x + 3 * y) & 0xFF;
  return 0xA5000000u | (r << 16) | (g << 8) | b;
}

#endif
