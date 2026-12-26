#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>
#include <VX_types.h>

// KMU launch kernel-arg layout. Host pre-computes per-pixel stride and
// fixed-point deltas and passes them as scalar fields.
typedef struct {
  uint64_t dst_addr;
  uint32_t dst_width;
  uint32_t dst_height;
  uint32_t dst_pitch;
  uint8_t  dst_stride;
  uint8_t  filter;     // 0=POINT, 1=BILINEAR
  uint8_t  use_trilinear;     // software-composed: two vx_tex + kernel lerp
  uint32_t deltaX;     // (1 << TEX_FXD_FRAC) / dst_width
  uint32_t deltaY;     // (1 << TEX_FXD_FRAC) / dst_height
  uint32_t lod;        // chosen mip level
  uint32_t frac;       // trilinear interpolation weight (0..255)
  // Border mode only: a coordinate span wider than the texture, so the outer
  // margin of the destination lands outside [0,1) where a border wrap differs
  // from a clamp. Appended so the fields above keep their offsets and the
  // single-span shader keeps its instruction sequence.
  int32_t  uv_bias;
  int32_t  uv_delta;
  // -G mode only: the channel textureGather returns (0..3 = R,G,B,A).
  uint32_t gather_comp;
  // -X mode only (TEX-bound benchmark): the second (B,A) op of a four-channel
  // wide format with VX_TEX_ARG_PAIR, and the per-sample coordinate step.
  uint32_t bench_pair;
  int32_t  bench_step;
  // -F with -M: neighbouring pixels (the lanes of a quad) take different
  // layers and levels (fmt_tex_op), as at a cube edge or a level boundary.
  uint32_t fmt_mix;
  // -z with -Z on a device with descriptor-mode compare: the device address of
  // the depth texture's descriptor (gfx_sw_texstate_t); 0 samples stage 0.
  uint64_t cmp_desc;
} kernel_arg_t;

// The -a mode's lod operand for destination pixel (x, y) over base level `lod`:
// layer from an 8x8 checkerboard, bilinear on odd pixels, a two-level blend on
// alternate 16-pixel columns with a weight that varies along x.
static inline uint32_t lanes_tex_op(uint32_t x, uint32_t y, uint32_t lod) {
  const uint32_t layer = ((x >> 3) ^ (y >> 3)) & 1u;
  const uint32_t bilinear = (x + y) & 1u;
  const uint32_t mip = (x >> 4) & 1u;
  const uint32_t level = mip ? ((lod << VX_TEX_LOD_FRAC_BITS) | ((x * 37u) & 0xffu)) : lod;
  return level | (1u << VX_TEX_ARG_LANE_FILTER) | (bilinear << VX_TEX_ARG_BILINEAR)
       | (mip << VX_TEX_ARG_MIP_LINEAR) | (layer << VX_TEX_ARG_LAYER_SHIFT);
}

// -z mode: each pixel's array layer, tap filter and f32 reference, and the
// depth texture's texel at (x, y) of `layer` (a unorm code, or a float's bits
// for D32F) -- shared by the kernel and the host check.
// -F mode: each pixel's layer (0..2 of three), tap filter, level (0..2) and,
// on every other 16-pixel column, a blend with the level above.
static inline uint32_t fmt_tex_op(uint32_t x, uint32_t y, uint32_t mix = 0) {
  const uint32_t layer = mix ? ((x + 2u * y + (x >> 2)) % 3u) : (((x >> 3) + (y >> 3)) % 3u);
  const uint32_t bilinear = (x + y) & 1u;
  const uint32_t mip = (x >> 4) & 1u;
  const uint32_t lod = mix ? (((x >> 1) + y + (x >> 3)) % 3u) : ((y >> 3) % 3u);
  const uint32_t level = mip ? ((lod << VX_TEX_LOD_FRAC_BITS) | ((x * 37u + y * 11u) & 0xffu)) : lod;
  return level | (1u << VX_TEX_ARG_LANE_FILTER) | (bilinear << VX_TEX_ARG_BILINEAR)
       | (mip << VX_TEX_ARG_MIP_LINEAR) | (layer << VX_TEX_ARG_LAYER_SHIFT);
}

static inline uint32_t cmp_layer(uint32_t x, uint32_t y) {
  return ((x >> 2) ^ (y >> 2)) & 1u;
}
static inline uint32_t cmp_bilinear(uint32_t x, uint32_t y) {
  return ((x >> 1) + y) & 1u;
}
static inline uint32_t cmp_ref_bits(uint32_t x, uint32_t y) {
  const float r = (float)((x * 29u + y * 17u) & 0x1ffu) * (1.0f / 256.0f) - 0.5f;
  uint32_t b;
  __builtin_memcpy(&b, &r, 4);
  return b;
}
static inline uint32_t cmp_texel(uint32_t format, uint32_t x, uint32_t y, uint32_t layer) {
  const uint32_t h = x * 2654435761u ^ y * 40503u ^ layer * 0x9e3779b9u;
  if (format == VX_TEX_FORMAT_D32F) {
    const float f = (float)((h >> 8) & 0xffu) * (1.0f / 256.0f);
    uint32_t b;
    __builtin_memcpy(&b, &f, 4);
    return b;
  }
  return format == VX_TEX_FORMAT_D16 ? (h & 0xffffu) : (h & 0xffffffu);
}

#endif
