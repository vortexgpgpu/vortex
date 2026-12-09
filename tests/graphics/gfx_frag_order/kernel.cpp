// Primitive-order merge test kernel (RASTER push dispatch).
//
// Every layer is one primitive covering the whole target, so each pixel gets
// one fragment per layer, in different warps. The fragment's merge is an
// order-sensitive read-modify-write of the pixel's word through the LSU
// (chain_step), bracketed by vx_frag_order_wait/release: the result is exact
// only if every pixel's fragments merge in primitive order. Even layers spin
// before their merge and odd ones do not, so an odd layer's warp reaches its
// merge first whenever the two are resident together -- without the ordering
// it overtakes.

#include <vx_spawn2.h>
#include <vx_graphics.h>
#include "common.h"

using namespace vortex::graphics;

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  frag_payload_t p;
  vx_frag_load(p);
  uint32_t x = vx_frag_x(p);
  uint32_t y = vx_frag_y(p);
  uint32_t layer = p.pid;

  // Time without effect: the spin's value is consumed by an empty asm.
  uint32_t acc = x ^ (y << 8);
  uint32_t spins = (layer & 1) ? 0u : arg->spin;
  for (uint32_t i = 0; i < spins; ++i) {
    acc = acc * 1664525u + 1013904223u;
  }
  __asm__ volatile ("" :: "r"(acc));

  vx_frag_order_wait();
  if (vx_frag_covered(p)) {
    auto word = reinterpret_cast<volatile uint32_t*>(
        (uintptr_t)(arg->chain_addr + 4ull * (y * arg->width + x)));
    *word = chain_step(*word, layer);
  }
  vx_frag_order_release();
}
