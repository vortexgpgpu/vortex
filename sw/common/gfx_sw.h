// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// gfx_v2 on-device SIMT software fallback.
//
// The always-correct path that runs on the SIMT cores when a fixed-function
// unit cannot represent a required feature — full residency forbids a host
// (llvmpipe) fallback, so the completeness path lives on the device. This
// header is the device-compilable `libgfx_sw`; it is ALSO included by the host
// FF models (sw/common/gfx_ff_model.cpp) so the per-fragment math has a single
// source of truth — the SW path matches the FF
// path bit-for-bit because it IS the same code.
//
// First component: the software output-merger — depth/stencil test,
// blend, logic-op, write-mask — replacing the vx_om fixed-function call site.
// Freestanding (no <algorithm>/<cmath>) so it compiles for the baremetal device.

#pragma once

#include "gfx_frag_tex.h" // shared tex-sampling math (FF model + SW path)
#include "gfx_sw_abi.h"
#include <VX_types.h>
#include <cocogfx/include/color.hpp>
#include <cocogfx/include/math.hpp>
#include <stdint.h>

namespace gfx_sw {

using cocogfx::ColorARGB;
using cocogfx::Div255;

// Local min/max so the header stays freestanding (device baremetal has no
// <algorithm>); identical results to std::min/std::max for the integer use here.
template <typename T> static inline __attribute__((always_inline)) T sw_min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline __attribute__((always_inline)) T sw_max(T a, T b) { return a > b ? a : b; }

// ── Pure per-fragment ops (single source of truth for FF model + SW path) ────

static inline __attribute__((always_inline)) bool DoCompare(uint32_t func, uint32_t a, uint32_t b) {
  switch (func) {
  case VX_OM_DEPTH_FUNC_NEVER:    return false;
  case VX_OM_DEPTH_FUNC_LESS:     return (a < b);
  case VX_OM_DEPTH_FUNC_EQUAL:    return (a == b);
  case VX_OM_DEPTH_FUNC_LEQUAL:   return (a <= b);
  case VX_OM_DEPTH_FUNC_GREATER:  return (a > b);
  case VX_OM_DEPTH_FUNC_NOTEQUAL: return (a != b);
  case VX_OM_DEPTH_FUNC_GEQUAL:   return (a >= b);
  case VX_OM_DEPTH_FUNC_ALWAYS:   default: return true;
  }
}

static inline __attribute__((always_inline)) uint32_t DoStencilOp(uint32_t op, uint32_t ref, uint32_t val) {
  switch (op) {
  case VX_OM_STENCIL_OP_ZERO:      return 0;
  case VX_OM_STENCIL_OP_REPLACE:   return ref;
  case VX_OM_STENCIL_OP_INCR:      return (val < 0xff) ? (val + 1) : val;
  case VX_OM_STENCIL_OP_DECR:      return (val > 0) ? (val - 1) : val;
  case VX_OM_STENCIL_OP_INVERT:    return ~val;
  case VX_OM_STENCIL_OP_INCR_WRAP: return (val + 1) & 0xff;
  case VX_OM_STENCIL_OP_DECR_WRAP: return (val - 1) & 0xff;
  case VX_OM_STENCIL_OP_KEEP:      default: return val;
  }
}

static inline __attribute__((always_inline)) uint32_t DoLogicOp(uint32_t op, uint32_t src, uint32_t dst) {
  switch (op) {
  case VX_OM_LOGIC_OP_CLEAR:        return 0;
  case VX_OM_LOGIC_OP_AND:          return src & dst;
  case VX_OM_LOGIC_OP_AND_REVERSE:  return src & ~dst;
  case VX_OM_LOGIC_OP_COPY:         return src;
  case VX_OM_LOGIC_OP_AND_INVERTED: return ~src & dst;
  case VX_OM_LOGIC_OP_NOOP:         return dst;
  case VX_OM_LOGIC_OP_XOR:          return src ^ dst;
  case VX_OM_LOGIC_OP_OR:           return src | dst;
  case VX_OM_LOGIC_OP_NOR:          return ~(src | dst);
  case VX_OM_LOGIC_OP_EQUIV:        return ~(src ^ dst);
  case VX_OM_LOGIC_OP_INVERT:       return ~dst;
  case VX_OM_LOGIC_OP_OR_REVERSE:   return src | ~dst;
  case VX_OM_LOGIC_OP_COPY_INVERTED:return ~src;
  case VX_OM_LOGIC_OP_OR_INVERTED:  return ~src | dst;
  case VX_OM_LOGIC_OP_NAND:         return ~(src & dst);
  case VX_OM_LOGIC_OP_SET:          default: return 0xffffffff;
  }
}

static inline __attribute__((always_inline)) ColorARGB DoBlendFunc(uint32_t func, ColorARGB src, ColorARGB dst, ColorARGB cst,
                                                                   ColorARGB src1 = ColorARGB(0u)) {
  switch (func) {
  case VX_OM_BLEND_FUNC_ZERO:               return ColorARGB(0, 0, 0, 0);
  case VX_OM_BLEND_FUNC_ONE:                return ColorARGB(0xff, 0xff, 0xff, 0xff);
  case VX_OM_BLEND_FUNC_SRC_RGB:            return src;
  case VX_OM_BLEND_FUNC_ONE_MINUS_SRC_RGB:  return ColorARGB(0xff - src.a, 0xff - src.r, 0xff - src.g, 0xff - src.b);
  case VX_OM_BLEND_FUNC_DST_RGB:            return dst;
  case VX_OM_BLEND_FUNC_ONE_MINUS_DST_RGB:  return ColorARGB(0xff - dst.a, 0xff - dst.r, 0xff - dst.g, 0xff - dst.b);
  case VX_OM_BLEND_FUNC_SRC_A:              return ColorARGB(src.a, src.a, src.a, src.a);
  case VX_OM_BLEND_FUNC_ONE_MINUS_SRC_A:    return ColorARGB(0xff - src.a, 0xff - src.a, 0xff - src.a, 0xff - src.a);
  case VX_OM_BLEND_FUNC_DST_A:              return ColorARGB(dst.a, dst.a, dst.a, dst.a);
  case VX_OM_BLEND_FUNC_ONE_MINUS_DST_A:    return ColorARGB(0xff - dst.a, 0xff - dst.a, 0xff - dst.a, 0xff - dst.a);
  case VX_OM_BLEND_FUNC_CONST_RGB:          return cst;
  case VX_OM_BLEND_FUNC_ONE_MINUS_CONST_RGB:return ColorARGB(0xff - cst.a, 0xff - cst.r, 0xff - cst.g, 0xff - cst.b);
  case VX_OM_BLEND_FUNC_CONST_A:            return ColorARGB(cst.a, cst.a, cst.a, cst.a);
  case VX_OM_BLEND_FUNC_ONE_MINUS_CONST_A:  return ColorARGB(0xff - cst.a, 0xff - cst.a, 0xff - cst.a, 0xff - cst.a);
  case VX_OM_BLEND_FUNC_ALPHA_SAT: {
    int factor = sw_min<int>(src.a, 0xff - dst.a);
    return ColorARGB(0xff, factor, factor, factor);
  }
  case VX_OM_BLEND_FUNC_SRC1_RGB:
    return src1;
  case VX_OM_BLEND_FUNC_ONE_MINUS_SRC1_RGB:
    return ColorARGB(0xff - src1.a, 0xff - src1.r, 0xff - src1.g, 0xff - src1.b);
  case VX_OM_BLEND_FUNC_SRC1_A:
    return ColorARGB(src1.a, src1.a, src1.a, src1.a);
  case VX_OM_BLEND_FUNC_ONE_MINUS_SRC1_A:
    return ColorARGB(0xff - src1.a, 0xff - src1.a, 0xff - src1.a, 0xff - src1.a);
  default:                                  return ColorARGB(0, 0, 0, 0);
  }
}

static inline __attribute__((always_inline)) ColorARGB DoBlendMode(uint32_t mode, uint32_t logic_op,
                                    ColorARGB src, ColorARGB dst, ColorARGB s, ColorARGB d) {
  switch (mode) {
  case VX_OM_BLEND_MODE_ADD:
    return ColorARGB(
      Div255(sw_min<int>(src.a * s.a + dst.a * d.a + 0x80, 0xFF00)),
      Div255(sw_min<int>(src.r * s.r + dst.r * d.r + 0x80, 0xFF00)),
      Div255(sw_min<int>(src.g * s.g + dst.g * d.g + 0x80, 0xFF00)),
      Div255(sw_min<int>(src.b * s.b + dst.b * d.b + 0x80, 0xFF00)));
  case VX_OM_BLEND_MODE_SUB:
    return ColorARGB(
      Div255(sw_max<int>(src.a * s.a - dst.a * d.a + 0x80, 0x0)),
      Div255(sw_max<int>(src.r * s.r - dst.r * d.r + 0x80, 0x0)),
      Div255(sw_max<int>(src.g * s.g - dst.g * d.g + 0x80, 0x0)),
      Div255(sw_max<int>(src.b * s.b - dst.b * d.b + 0x80, 0x0)));
  case VX_OM_BLEND_MODE_REV_SUB:
    return ColorARGB(
      Div255(sw_max<int>(dst.a * d.a - src.a * s.a + 0x80, 0x0)),
      Div255(sw_max<int>(dst.r * d.r - src.r * s.r + 0x80, 0x0)),
      Div255(sw_max<int>(dst.g * d.g - src.g * s.g + 0x80, 0x0)),
      Div255(sw_max<int>(dst.b * d.b - src.b * s.b + 0x80, 0x0)));
  case VX_OM_BLEND_MODE_MIN:
    return ColorARGB(sw_min(src.a, dst.a), sw_min(src.r, dst.r), sw_min(src.g, dst.g), sw_min(src.b, dst.b));
  case VX_OM_BLEND_MODE_MAX:
    return ColorARGB(sw_max(src.a, dst.a), sw_max(src.r, dst.r), sw_max(src.g, dst.g), sw_max(src.b, dst.b));
  case VX_OM_BLEND_MODE_LOGICOP:
    return ColorARGB(DoLogicOp(logic_op, src.value, dst.value));
  default:
    return src;
  }
}

// ── Resolved output-merger state (host fills from the same values it programs
//    into the OM DCRs; resolve_om_state() derives the enable flags / masks the
//    same way the fixed-function OM does) ─────────────────────────────────────
struct om_state_t {
  // depth/stencil (index 0 = front face, 1 = back face)
  uint32_t depth_func;
  uint32_t stencil_func[2], stencil_zpass[2], stencil_zfail[2], stencil_fail[2];
  uint32_t stencil_ref[2], stencil_mask[2], stencil_writemask[2];
  uint32_t depth_writemask;            // 0/1
  // blend
  uint32_t blend_mode_rgb, blend_mode_a;
  uint32_t blend_src_rgb, blend_src_a, blend_dst_rgb, blend_dst_a;
  uint32_t blend_const, logic_op;
  // framebuffer (device byte addresses)
  uint64_t zbuf_base, cbuf_base;
  uint32_t zbuf_pitch, cbuf_pitch;
  uint32_t cbuf_writemask4;            // 4-bit per-channel enable (as programmed)
  uint32_t color_format;               // VX_OM_COLOR_FORMAT_* (0 = A8R8G8B8)
  uint32_t depth_format;               // VX_OM_DEPTH_FORMAT_* (0 = D24S8)
  // resolved by resolve_om_state()
  uint32_t depth_enabled, stencil_enabled[2], blend_enabled;
  uint32_t cbuf_writemask;             // expanded 32-bit byte mask
  uint32_t color_read, color_write;
  // depth bounds test; min/max are encoded in the bound depth format's
  // value range (inclusive) so the compare stays integer on the device
  uint32_t depth_bounds_enable;
  uint32_t depth_bounds_min, depth_bounds_max;
  // the stencil reference is the fragment's own (shader stencil export),
  // passed with each merge, instead of stencil_ref
  uint32_t stencil_ref_export;
  // the blend constant at full precision (float bits, RGBA), for the formats
  // that blend in float
  uint32_t blend_constf[4];
  // bytes between a multisample attachment's sample planes
  uint32_t zbuf_sample_stride, cbuf_sample_stride;
  // bytes between a layered attachment's layers (see om_row_offset)
  uint32_t zbuf_layer_stride, cbuf_layer_stride;
  // a sparse attachment stored in tiles: its tile shape (0: rows of `pitch`)
  // and its width in blocks (see om_pixel_offset)
  uint32_t zbuf_tiles, cbuf_tiles;
  uint32_t zbuf_tiles_w, cbuf_tiles_w;
};

// The row a merge addresses: `y` holds the pixel row in its low half and, for a
// layered draw, the framebuffer layer in its high half, which the attachment's
// own layer stride places.
static constexpr uint32_t OM_LAYER_SHIFT = 16;
static inline __attribute__((always_inline)) uint64_t om_row_offset(
    uint32_t y, uint32_t pitch, uint32_t layer_stride) {
  return (uint64_t)(y >> OM_LAYER_SHIFT) * layer_stride + (uint64_t)(y & ((1u << OM_LAYER_SHIFT) - 1u)) * pitch;
}

// The byte offset of pixel (x, y) of an attachment, `y` as om_row_offset reads
// it: `bpp`-byte texels in rows of `pitch` bytes, or, for a sparse attachment
// stored in tiles, through the tiles of shape `tiles` across its `tiles_w`
// blocks. Layers are whole tiles, so they keep the layer stride either way.
static inline __attribute__((always_inline)) uint64_t om_pixel_offset(
    uint32_t x, uint32_t y, uint32_t bpp, uint32_t pitch, uint32_t layer_stride,
    uint32_t tiles, uint32_t tiles_w) {
  if (tiles) {
    return (uint64_t)(y >> OM_LAYER_SHIFT) * layer_stride + gfx_sparse_off(tiles, tiles_w, 0, x, y & ((1u << OM_LAYER_SHIFT) - 1u), 0);
  }
  return om_row_offset(y, pitch, layer_stride) + (uint64_t)x * bpp;
}

// Derive the enable flags + expanded color mask exactly as the FF unit does.
// Call host-side after filling the raw
// fields, before handing om_state_t to the device.
static inline __attribute__((always_inline)) void resolve_om_state(om_state_t& s) {
  s.depth_enabled = !((s.depth_func == VX_OM_DEPTH_FUNC_ALWAYS) && !(s.depth_writemask & 0x1));
  for (int f = 0; f < 2; ++f)
    s.stencil_enabled[f] = !((s.stencil_func[f]  == VX_OM_DEPTH_FUNC_ALWAYS)
                          && (s.stencil_zpass[f] == VX_OM_STENCIL_OP_KEEP)
                          && (s.stencil_zfail[f] == VX_OM_STENCIL_OP_KEEP));
  s.blend_enabled = !((s.blend_mode_rgb == VX_OM_BLEND_MODE_ADD)
                   && (s.blend_mode_a   == VX_OM_BLEND_MODE_ADD)
                   && (s.blend_src_rgb  == VX_OM_BLEND_FUNC_ONE)
                   && (s.blend_src_a    == VX_OM_BLEND_FUNC_ONE)
                   && (s.blend_dst_rgb  == VX_OM_BLEND_FUNC_ZERO)
                   && (s.blend_dst_a    == VX_OM_BLEND_FUNC_ZERO));
  uint32_t m4 = s.cbuf_writemask4 & 0xf;
  s.cbuf_writemask = (((m4 >> 0) & 1) * 0x000000ff) | (((m4 >> 1) & 1) * 0x0000ff00)
                   | (((m4 >> 2) & 1) * 0x00ff0000) | (((m4 >> 3) & 1) * 0xff000000);
  s.color_read  = (m4 != 0xf);
  s.color_write = (m4 != 0x0);
}

// ── attachment-format encode/decode (SW OM only) ─────────────────────────────
// The FF vx_om4 unit writes only A8R8G8B8 colour + packed D24S8 depth; every
// other colour/depth format is handled here in the software output-merger. The
// OM works internally in ARGB8888; colour is decoded from / encoded to the bound
// format on read/write (sRGB is blended in linear space per the Vulkan spec).

static inline __attribute__((always_inline)) uint32_t Linear8ToSrgb(uint32_t c) {
  static const uint8_t kLinToSrgb[256] = {
      0, 13, 22, 28, 34, 38, 42, 46, 50, 53, 56, 59, 61, 64, 66, 69,
     71, 73, 75, 77, 79, 81, 83, 85, 86, 88, 90, 92, 93, 95, 96, 98,
     99,101,102,104,105,106,108,109,110,112,113,114,115,117,118,119,
    120,121,122,124,125,126,127,128,129,130,131,132,133,134,135,136,
    137,138,139,140,141,142,143,144,145,146,147,148,148,149,150,151,
    152,153,154,155,155,156,157,158,159,159,160,161,162,163,163,164,
    165,166,167,167,168,169,170,170,171,172,173,173,174,175,175,176,
    177,178,178,179,180,180,181,182,182,183,184,185,185,186,187,187,
    188,189,189,190,190,191,192,192,193,194,194,195,196,196,197,197,
    198,199,199,200,200,201,202,202,203,203,204,205,205,206,206,207,
    208,208,209,209,210,210,211,212,212,213,213,214,214,215,215,216,
    216,217,218,218,219,219,220,220,221,221,222,222,223,223,224,224,
    225,226,226,227,227,228,228,229,229,230,230,231,231,232,232,233,
    233,234,234,235,235,236,236,237,237,238,238,238,239,239,240,240,
    241,241,242,242,243,243,244,244,245,245,246,246,246,247,247,248,
    248,249,249,250,250,251,251,251,252,252,253,253,254,254,255,255};
  return kLinToSrgb[c & 0xff];
}

// ── Wide colour attachments ──────────────────────────────────────────────────
// Formats past RG8 are described field by field: each present channel is a bit
// field of the texel (packed formats included) with a numeric kind. The merger
// carries a channel as a 32-bit lane: float bits for the float and unorm kinds,
// the integer itself (sign-extended) for the integer kinds.
enum : uint32_t { OM_KIND_FLOAT = 0,
                  OM_KIND_UNORM = 1,
                  OM_KIND_UINT = 2,
                  OM_KIND_SINT = 3,
                  OM_KIND_SNORM = 4,
                  OM_KIND_SRGB = 5 };

struct om_wide_fmt {
  uint32_t bpp;
  uint32_t nch;
  uint32_t kind;
  uint8_t off[4]; // bit offset of each channel (RGBA order) within the texel
  uint8_t width[4];
};

static inline __attribute__((always_inline)) bool om_is_wide(uint32_t fmt) {
  return fmt >= (uint32_t)VX_OM_COLOR_FORMAT_R16F && fmt != (uint32_t)VX_OM_COLOR_FORMAT_R5G6B5 &&
         fmt != (uint32_t)VX_OM_COLOR_FORMAT_A1R5G5B5;
}

static inline __attribute__((always_inline)) om_wide_fmt om_wide_geom(uint32_t fmt) {
  switch (fmt) {
  case VX_OM_COLOR_FORMAT_R16F:
    return {2, 1, OM_KIND_FLOAT, {0}, {16}};
  case VX_OM_COLOR_FORMAT_RG16F:
    return {4, 2, OM_KIND_FLOAT, {0, 16}, {16, 16}};
  case VX_OM_COLOR_FORMAT_RGBA16F:
    return {8, 4, OM_KIND_FLOAT, {0, 16, 32, 48}, {16, 16, 16, 16}};
  case VX_OM_COLOR_FORMAT_R32F:
    return {4, 1, OM_KIND_FLOAT, {0}, {32}};
  case VX_OM_COLOR_FORMAT_RG32F:
    return {8, 2, OM_KIND_FLOAT, {0, 32}, {32, 32}};
  case VX_OM_COLOR_FORMAT_RGBA32F:
    return {16, 4, OM_KIND_FLOAT, {0, 32, 64, 96}, {32, 32, 32, 32}};
  case VX_OM_COLOR_FORMAT_R11G11B10F:
    return {4, 3, OM_KIND_FLOAT, {0, 11, 22}, {11, 11, 10}};
  case VX_OM_COLOR_FORMAT_RGB10A2:
    return {4, 4, OM_KIND_UNORM, {0, 10, 20, 30}, {10, 10, 10, 2}};
  case VX_OM_COLOR_FORMAT_R8UI:
    return {1, 1, OM_KIND_UINT, {0}, {8}};
  case VX_OM_COLOR_FORMAT_R8I:
    return {1, 1, OM_KIND_SINT, {0}, {8}};
  case VX_OM_COLOR_FORMAT_RG8UI:
    return {2, 2, OM_KIND_UINT, {0, 8}, {8, 8}};
  case VX_OM_COLOR_FORMAT_RG8I:
    return {2, 2, OM_KIND_SINT, {0, 8}, {8, 8}};
  case VX_OM_COLOR_FORMAT_RGBA8UI:
    return {4, 4, OM_KIND_UINT, {0, 8, 16, 24}, {8, 8, 8, 8}};
  case VX_OM_COLOR_FORMAT_RGBA8I:
    return {4, 4, OM_KIND_SINT, {0, 8, 16, 24}, {8, 8, 8, 8}};
  case VX_OM_COLOR_FORMAT_R16UI:
    return {2, 1, OM_KIND_UINT, {0}, {16}};
  case VX_OM_COLOR_FORMAT_R16I:
    return {2, 1, OM_KIND_SINT, {0}, {16}};
  case VX_OM_COLOR_FORMAT_RG16UI:
    return {4, 2, OM_KIND_UINT, {0, 16}, {16, 16}};
  case VX_OM_COLOR_FORMAT_RG16I:
    return {4, 2, OM_KIND_SINT, {0, 16}, {16, 16}};
  case VX_OM_COLOR_FORMAT_RGBA16UI:
    return {8, 4, OM_KIND_UINT, {0, 16, 32, 48}, {16, 16, 16, 16}};
  case VX_OM_COLOR_FORMAT_RGBA16I:
    return {8, 4, OM_KIND_SINT, {0, 16, 32, 48}, {16, 16, 16, 16}};
  case VX_OM_COLOR_FORMAT_R32UI:
    return {4, 1, OM_KIND_UINT, {0}, {32}};
  case VX_OM_COLOR_FORMAT_R32I:
    return {4, 1, OM_KIND_SINT, {0}, {32}};
  case VX_OM_COLOR_FORMAT_RG32UI:
    return {8, 2, OM_KIND_UINT, {0, 32}, {32, 32}};
  case VX_OM_COLOR_FORMAT_RG32I:
    return {8, 2, OM_KIND_SINT, {0, 32}, {32, 32}};
  case VX_OM_COLOR_FORMAT_RGBA32UI:
    return {16, 4, OM_KIND_UINT, {0, 32, 64, 96}, {32, 32, 32, 32}};
  case VX_OM_COLOR_FORMAT_RGBA32I:
    return {16, 4, OM_KIND_SINT, {0, 32, 64, 96}, {32, 32, 32, 32}};
  case VX_OM_COLOR_FORMAT_RGB10A2UI:
    return {4, 4, OM_KIND_UINT, {0, 10, 20, 30}, {10, 10, 10, 2}};
  case VX_OM_COLOR_FORMAT_R8SN:
    return {1, 1, OM_KIND_SNORM, {0}, {8}};
  case VX_OM_COLOR_FORMAT_RG8SN:
    return {2, 2, OM_KIND_SNORM, {0, 8}, {8, 8}};
  case VX_OM_COLOR_FORMAT_RGBA8SN:
    return {4, 4, OM_KIND_SNORM, {0, 8, 16, 24}, {8, 8, 8, 8}};
  case VX_OM_COLOR_FORMAT_BGRA8SN:
    return {4, 4, OM_KIND_SNORM, {16, 8, 0, 24}, {8, 8, 8, 8}};
  case VX_OM_COLOR_FORMAT_BGRA8UI:
    return {4, 4, OM_KIND_UINT, {16, 8, 0, 24}, {8, 8, 8, 8}};
  case VX_OM_COLOR_FORMAT_BGRA8I:
    return {4, 4, OM_KIND_SINT, {16, 8, 0, 24}, {8, 8, 8, 8}};
  case VX_OM_COLOR_FORMAT_A2R10G10B10:
    return {4, 4, OM_KIND_UNORM, {20, 10, 0, 30}, {10, 10, 10, 2}};
  case VX_OM_COLOR_FORMAT_A2R10G10B10SN:
    return {4, 4, OM_KIND_SNORM, {20, 10, 0, 30}, {10, 10, 10, 2}};
  case VX_OM_COLOR_FORMAT_A2R10G10B10UI:
    return {4, 4, OM_KIND_UINT, {20, 10, 0, 30}, {10, 10, 10, 2}};
  case VX_OM_COLOR_FORMAT_A2B10G10R10SN:
    return {4, 4, OM_KIND_SNORM, {0, 10, 20, 30}, {10, 10, 10, 2}};
  case VX_OM_COLOR_FORMAT_R16:
    return {2, 1, OM_KIND_UNORM, {0}, {16}};
  case VX_OM_COLOR_FORMAT_R16SN:
    return {2, 1, OM_KIND_SNORM, {0}, {16}};
  case VX_OM_COLOR_FORMAT_RG16:
    return {4, 2, OM_KIND_UNORM, {0, 16}, {16, 16}};
  case VX_OM_COLOR_FORMAT_RG16SN:
    return {4, 2, OM_KIND_SNORM, {0, 16}, {16, 16}};
  case VX_OM_COLOR_FORMAT_RGBA16:
    return {8, 4, OM_KIND_UNORM, {0, 16, 32, 48}, {16, 16, 16, 16}};
  case VX_OM_COLOR_FORMAT_RGBA16SN:
    return {8, 4, OM_KIND_SNORM, {0, 16, 32, 48}, {16, 16, 16, 16}};
  case VX_OM_COLOR_FORMAT_RGB32F:
    return {12, 3, OM_KIND_FLOAT, {0, 32, 64}, {32, 32, 32}};
  case VX_OM_COLOR_FORMAT_RGB32UI:
    return {12, 3, OM_KIND_UINT, {0, 32, 64}, {32, 32, 32}};
  case VX_OM_COLOR_FORMAT_RGB32I:
    return {12, 3, OM_KIND_SINT, {0, 32, 64}, {32, 32, 32}};
  case VX_OM_COLOR_FORMAT_B4G4R4A4_PACK16:
    return {2, 4, OM_KIND_UNORM, {4, 8, 12, 0}, {4, 4, 4, 4}};
  case VX_OM_COLOR_FORMAT_B5G6R5_PACK16:
    return {2, 3, OM_KIND_UNORM, {0, 5, 11}, {5, 6, 5}};
  case VX_OM_COLOR_FORMAT_R5G5B5A1_PACK16:
    return {2, 4, OM_KIND_UNORM, {11, 6, 1, 0}, {5, 5, 5, 1}};
  case VX_OM_COLOR_FORMAT_B5G5R5A1_PACK16:
    return {2, 4, OM_KIND_UNORM, {1, 6, 11, 0}, {5, 5, 5, 1}};
  case VX_OM_COLOR_FORMAT_A4R4G4B4_PACK16:
    return {2, 4, OM_KIND_UNORM, {8, 4, 0, 12}, {4, 4, 4, 4}};
  case VX_OM_COLOR_FORMAT_A4B4G4R4_PACK16:
    return {2, 4, OM_KIND_UNORM, {0, 4, 8, 12}, {4, 4, 4, 4}};
  case VX_OM_COLOR_FORMAT_A1B5G5R5_PACK16:
    return {2, 4, OM_KIND_UNORM, {0, 5, 10, 15}, {5, 5, 5, 1}};
  case VX_OM_COLOR_FORMAT_A8:
    return {1, 4, OM_KIND_UNORM, {0, 0, 0, 0}, {0, 0, 0, 8}};
  case VX_OM_COLOR_FORMAT_R10X6:
    return {2, 1, OM_KIND_UNORM, {6}, {10}};
  case VX_OM_COLOR_FORMAT_R10X6G10X6:
    return {4, 2, OM_KIND_UNORM, {6, 22}, {10, 10}};
  case VX_OM_COLOR_FORMAT_R12X4:
    return {2, 1, OM_KIND_UNORM, {4}, {12}};
  case VX_OM_COLOR_FORMAT_R12X4G12X4:
    return {4, 2, OM_KIND_UNORM, {4, 20}, {12, 12}};
  // RGB sRGB-encoded, alpha unorm (om_chan_kind)
  case VX_OM_COLOR_FORMAT_SRGB8A8F:
    return {4, 4, OM_KIND_SRGB, {0, 8, 16, 24}, {8, 8, 8, 8}};
  case VX_OM_COLOR_FORMAT_SBGR8A8F:
    return {4, 4, OM_KIND_SRGB, {16, 8, 0, 24}, {8, 8, 8, 8}};
  default:
    return {4, 4, OM_KIND_UNORM, {0, 8, 16, 24}, {8, 8, 8, 8}};
  }
}

// The numeric kind of channel `ch` of a wide format: an sRGB format's alpha is
// linear unorm (Vulkan never sRGB-encodes A).
static inline __attribute__((always_inline)) uint32_t om_chan_kind(const om_wide_fmt &g, uint32_t ch) {
  return (g.kind == OM_KIND_SRGB && ch == 3u) ? (uint32_t)OM_KIND_UNORM : g.kind;
}

// Linear [0,1] -> 8-bit sRGB code, correctly rounded: the number of code
// boundaries -- the linear values whose encode lies halfway between two codes,
// computed in double and rounded to float -- at or below it. vortexpipe's
// fragment-shader encode (vp_nir_to_llvm.c emit_linear_to_srgb8) uses the same
// table, so a merge, a blit and a shader store agree bit for bit. NaN and
// negatives read 0.
static inline __attribute__((always_inline)) uint32_t om_linear_to_srgb8(float f) {
  static const float kBounds[255] = {
      0.000151763496f,
      0.000455290487f,
      0.000758817478f,
      0.00106234441f,
      0.0013658714f,
      0.00166939839f,
      0.00197292538f,
      0.00227645249f,
      0.00257997937f,
      0.00288350624f,
      0.00318830088f,
      0.00350925932f,
      0.00384831498f,
      0.00420574797f,
      0.00458183279f,
      0.00497683743f,
      0.00539102405f,
      0.00582465064f,
      0.00627796957f,
      0.00675122766f,
      0.00724466844f,
      0.00775853032f,
      0.00829304848f,
      0.00884845294f,
      0.00942497049f,
      0.0100228256f,
      0.010642237f,
      0.011283421f,
      0.0119465925f,
      0.0126319602f,
      0.0133397318f,
      0.0140701123f,
      0.0148233026f,
      0.0155995032f,
      0.0163989104f,
      0.0172217153f,
      0.0180681143f,
      0.0189382937f,
      0.0198324434f,
      0.0207507443f,
      0.0216933824f,
      0.0226605386f,
      0.0236523896f,
      0.0246691145f,
      0.0257108882f,
      0.0267778821f,
      0.0278702695f,
      0.0289882198f,
      0.0301319025f,
      0.0313014798f,
      0.0324971229f,
      0.0337189883f,
      0.0349672437f,
      0.0362420455f,
      0.0375435539f,
      0.0388719253f,
      0.04022732f,
      0.041609887f,
      0.0430197865f,
      0.0444571637f,
      0.0459221713f,
      0.0474149622f,
      0.0489356853f,
      0.0504844859f,
      0.0520615056f,
      0.0536668971f,
      0.055300802f,
      0.0569633618f,
      0.0586547181f,
      0.0603750125f,
      0.0621243827f,
      0.0639029741f,
      0.0657109171f,
      0.0675483495f,
      0.0694154128f,
      0.0713122338f,
      0.0732389539f,
      0.0751957074f,
      0.0771826133f,
      0.0791998208f,
      0.0812474415f,
      0.0833256245f,
      0.085434489f,
      0.0875741541f,
      0.089744769f,
      0.091946438f,
      0.0941793025f,
      0.0964434743f,
      0.098739095f,
      0.101066269f,
      0.10342513f,
      0.105815805f,
      0.108238399f,
      0.110693045f,
      0.113179862f,
      0.115698971f,
      0.118250482f,
      0.120834522f,
      0.123451203f,
      0.126100644f,
      0.128782958f,
      0.131498262f,
      0.134246677f,
      0.137028307f,
      0.13984327f,
      0.142691687f,
      0.145573661f,
      0.148489311f,
      0.151438728f,
      0.15442206f,
      0.157439381f,
      0.160490826f,
      0.163576499f,
      0.166696489f,
      0.169850931f,
      0.173039913f,
      0.176263571f,
      0.179521978f,
      0.182815254f,
      0.186143503f,
      0.189506829f,
      0.192905352f,
      0.196339145f,
      0.199808344f,
      0.203313038f,
      0.206853345f,
      0.210429341f,
      0.214041144f,
      0.217688844f,
      0.22137256f,
      0.225092396f,
      0.228848428f,
      0.232640758f,
      0.236469507f,
      0.240334779f,
      0.244236633f,
      0.248175204f,
      0.252150565f,
      0.256162852f,
      0.260212123f,
      0.264298469f,
      0.268422037f,
      0.272582889f,
      0.276781112f,
      0.281016797f,
      0.285290092f,
      0.289601028f,
      0.293949723f,
      0.298336297f,
      0.30276081f,
      0.30722335f,
      0.311724037f,
      0.31626296f,
      0.32084018f,
      0.325455844f,
      0.330109984f,
      0.334802747f,
      0.339534163f,
      0.344304383f,
      0.349113464f,
      0.353961498f,
      0.358848572f,
      0.363774776f,
      0.368740231f,
      0.373744965f,
      0.378789127f,
      0.383872777f,
      0.388996005f,
      0.3941589f,
      0.399361521f,
      0.404604018f,
      0.40988642f,
      0.415208817f,
      0.420571357f,
      0.425974041f,
      0.431417018f,
      0.436900347f,
      0.442424119f,
      0.447988421f,
      0.453593314f,
      0.459238917f,
      0.464925289f,
      0.470652521f,
      0.476420701f,
      0.482229918f,
      0.488080233f,
      0.493971765f,
      0.499904543f,
      0.505878687f,
      0.511894286f,
      0.517951429f,
      0.524050117f,
      0.530190527f,
      0.536372721f,
      0.542596757f,
      0.548862696f,
      0.555170655f,
      0.561520696f,
      0.567912877f,
      0.574347317f,
      0.580824137f,
      0.587343335f,
      0.593904972f,
      0.600509226f,
      0.607156098f,
      0.613845706f,
      0.62057811f,
      0.62735337f,
      0.634171605f,
      0.641032875f,
      0.647937238f,
      0.654884815f,
      0.661875665f,
      0.668909788f,
      0.675987363f,
      0.683108449f,
      0.690273106f,
      0.697481334f,
      0.704733372f,
      0.712029159f,
      0.719368815f,
      0.72675246f,
      0.734180033f,
      0.741651773f,
      0.749167681f,
      0.756727815f,
      0.764332294f,
      0.77198112f,
      0.779674411f,
      0.787412286f,
      0.795194745f,
      0.803021908f,
      0.810893834f,
      0.818810523f,
      0.826772213f,
      0.834778786f,
      0.842830479f,
      0.850927293f,
      0.859069228f,
      0.867256522f,
      0.875489056f,
      0.883767068f,
      0.892090559f,
      0.900459588f,
      0.908874214f,
      0.917334557f,
      0.925840616f,
      0.934392571f,
      0.942990363f,
      0.951634169f,
      0.960324049f,
      0.969060004f,
      0.977842152f,
      0.986670554f,
      0.995545268f,
  };
  uint32_t idx = 0;
  for (uint32_t step = 128; step; step >>= 1) {
    const uint32_t cand = idx + step;
    if (f >= kBounds[cand - 1]) {
      idx = cand;
    }
  }
  return idx;
}

static inline __attribute__((always_inline)) uint32_t om_color_bpp(uint32_t fmt) {
  switch (fmt) {
  case VX_OM_COLOR_FORMAT_A8R8G8B8:
  case VX_OM_COLOR_FORMAT_SRGB8A8:
    return 4;
  case VX_OM_COLOR_FORMAT_R8:
    return 1;
  case VX_OM_COLOR_FORMAT_RG8:
  case VX_OM_COLOR_FORMAT_R5G6B5:
  case VX_OM_COLOR_FORMAT_A1R5G5B5:
    return 2;
  default:
    return om_wide_geom(fmt).bpp;
  }
}
static inline __attribute__((always_inline)) uint32_t om_depth_bpp(uint32_t fmt) {
  switch (fmt) {
  case VX_OM_DEPTH_FORMAT_S8:
    return 1;
  case VX_OM_DEPTH_FORMAT_D16:
    return 2;
  case VX_OM_DEPTH_FORMAT_D32FS8:
    return 8; // the float, then the stencil word
  default:
    return 4; // D24S8 / D32F
  }
}

// Read/write `bpp` bytes at a byte address (LSU-style, no wider access than the
// attachment's texel so R8/RG8 packed rows are addressed exactly).
static inline __attribute__((always_inline)) uint32_t om_load(uintptr_t a, uint32_t bpp) {
  if (bpp == 4) return *reinterpret_cast<volatile uint32_t*>(a);
  if (bpp == 2) return *reinterpret_cast<volatile uint16_t*>(a);
  return *reinterpret_cast<volatile uint8_t*>(a);
}
static inline __attribute__((always_inline)) void om_store(uintptr_t a, uint32_t bpp, uint32_t v) {
  if (bpp == 4)      *reinterpret_cast<volatile uint32_t*>(a) = v;
  else if (bpp == 2) *reinterpret_cast<volatile uint16_t*>(a) = (uint16_t)v;
  else               *reinterpret_cast<volatile uint8_t*>(a)  = (uint8_t)v;
}

// An n-bit unorm channel widened to 8 bits by replicating its high bits.
static inline __attribute__((always_inline)) uint32_t om_widen8(uint32_t v, uint32_t n) {
  return (v << (8 - n)) | (v >> (2 * n - 8));
}

// An 8-bit unorm channel rounded to n bits.
static inline __attribute__((always_inline)) uint32_t om_narrow8(uint32_t v, uint32_t n) {
  return (v * ((1u << n) - 1) + 127) / 255;
}

// Decode a stored colour texel → ARGB8888 working colour (sRGB → linear so the
// blend runs in linear space).
static inline __attribute__((always_inline)) uint32_t om_decode_color(uint32_t fmt, uint32_t raw) {
  switch (fmt) {
  case VX_OM_COLOR_FORMAT_SRGB8A8: {
    uint32_t r = gfx_tex::SrgbToLinear8((raw >> 16) & 0xff);
    uint32_t g = gfx_tex::SrgbToLinear8((raw >> 8) & 0xff);
    uint32_t b = gfx_tex::SrgbToLinear8(raw & 0xff);
    return (raw & 0xff000000u) | (r << 16) | (g << 8) | b;   // alpha linear
  }
  case VX_OM_COLOR_FORMAT_R8:  return 0xff000000u | ((raw & 0xff) << 16);
  case VX_OM_COLOR_FORMAT_RG8: return 0xff000000u | ((raw & 0xff) << 16) | (((raw >> 8) & 0xff) << 8);
  case VX_OM_COLOR_FORMAT_R5G6B5:
    return 0xff000000u | (om_widen8((raw >> 11) & 0x1f, 5) << 16) | (om_widen8((raw >> 5) & 0x3f, 6) << 8) | om_widen8(raw & 0x1f, 5);
  case VX_OM_COLOR_FORMAT_A1R5G5B5:
    return ((raw & 0x8000u) ? 0xff000000u : 0u) | (om_widen8((raw >> 10) & 0x1f, 5) << 16) | (om_widen8((raw >> 5) & 0x1f, 5) << 8) | om_widen8(raw & 0x1f, 5);
  default:                     return raw;    // A8R8G8B8
  }
}

// Encode an ARGB8888 working colour → stored texel (linear → sRGB on write).
static inline __attribute__((always_inline)) uint32_t om_encode_color(uint32_t fmt, uint32_t argb) {
  switch (fmt) {
  case VX_OM_COLOR_FORMAT_SRGB8A8: {
    uint32_t r = Linear8ToSrgb((argb >> 16) & 0xff);
    uint32_t g = Linear8ToSrgb((argb >> 8) & 0xff);
    uint32_t b = Linear8ToSrgb(argb & 0xff);
    return (argb & 0xff000000u) | (r << 16) | (g << 8) | b;
  }
  case VX_OM_COLOR_FORMAT_R8:  return (argb >> 16) & 0xff;
  case VX_OM_COLOR_FORMAT_RG8: return ((argb >> 16) & 0xff) | (((argb >> 8) & 0xff) << 8);
  case VX_OM_COLOR_FORMAT_R5G6B5:
    return (om_narrow8((argb >> 16) & 0xff, 5) << 11) | (om_narrow8((argb >> 8) & 0xff, 6) << 5) | om_narrow8(argb & 0xff, 5);
  case VX_OM_COLOR_FORMAT_A1R5G5B5:
    return (((argb >> 24) >= 128) ? 0x8000u : 0u) | (om_narrow8((argb >> 16) & 0xff, 5) << 10) | (om_narrow8((argb >> 8) & 0xff, 5) << 5) | om_narrow8(argb & 0xff, 5);
  default:                     return argb;
  }
}

// The texel to store: the blend result where the write mask opens a channel,
// the destination elsewhere. An sRGB channel does not survive decode and
// re-encode (sRGB 1 is linear 0), so its destination keeps the stored bytes, as
// the fixed-function merger's byte enables keep them.
static inline __attribute__((always_inline)) uint32_t om_merge_color(
    uint32_t fmt, uint32_t dst_raw, uint32_t dst_argb, uint32_t blended, uint32_t mask) {
  if (fmt == VX_OM_COLOR_FORMAT_SRGB8A8) {
    return (dst_raw & ~mask) | (om_encode_color(fmt, blended) & mask);
  }
  return om_encode_color(fmt, (dst_argb & ~mask) | (blended & mask));
}

// The colour attachment formats the fixed-function merger stores. It blends in
// ARGB8888; om_decode_color and om_encode_color convert at the read and the
// write, for it and for the software merger alike.
static inline __attribute__((always_inline)) bool om_ff_color_format(uint32_t fmt) {
  return fmt == VX_OM_COLOR_FORMAT_A8R8G8B8 || fmt == VX_OM_COLOR_FORMAT_SRGB8A8 ||
         fmt == VX_OM_COLOR_FORMAT_R8 ||
         fmt == VX_OM_COLOR_FORMAT_RG8 || fmt == VX_OM_COLOR_FORMAT_R5G6B5 ||
         fmt == VX_OM_COLOR_FORMAT_A1R5G5B5;
}

// A float depth as every merger compares it: an unsigned key in the float's
// order, with -0 folded onto +0. A D32F texel stores the float itself.
static inline __attribute__((always_inline)) uint32_t om_float_depth_key(uint32_t bits) {
  if (bits == 0x80000000u) {
    bits = 0;
  }
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

static inline __attribute__((always_inline)) uint32_t om_float_depth_from_key(uint32_t key) {
  return key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu);
}

// A D16 texel as every merger compares it: the 24-bit key with the high byte
// replicated, an order-preserving widening whose top 16 bits are the texel.
static inline __attribute__((always_inline)) uint32_t om_d16_key(uint32_t v) {
  return (v << 8) | (v >> 8);
}

// Per-format depth geometry: comparison mask, stencil presence, and the bit
// offset of the stencil field within the packed depth/stencil word -- or, for a
// split texel, the stencil in the low byte of the word after the depth.
struct om_depth_desc {
  uint32_t dmask;
  uint32_t sshift;
  bool has_depth;
  bool has_stencil;
  bool split;
};
static inline __attribute__((always_inline)) om_depth_desc om_depth_geom(uint32_t fmt) {
  switch (fmt) {
  case VX_OM_DEPTH_FORMAT_D16:
    return {OM_DEPTH_MASK, 0, true, false, false}; // om_d16_key
  case VX_OM_DEPTH_FORMAT_D32F:
    return {0xffffffffu, 0, true, false, false}; // om_float_depth_key
  case VX_OM_DEPTH_FORMAT_D32FS8:
    return {0xffffffffu, 0, true, true, true};
  case VX_OM_DEPTH_FORMAT_S8:
    return {0u, 0, false, true, false};
  default:
    return {OM_DEPTH_MASK, VX_OM_DEPTH_BITS, true, true, false}; // D24S8
  }
}

// ── Per-fragment software ops (device + host) ────────────────────────────────

// Depth/stencil test of a fragment against the stored depth and stencil (zero
// for an aspect the format lacks). Returns whether the fragment passes the
// combined stencil+depth test, with the stencil op's result in *stencil_result.
// D32F compares ordered keys (om_float_depth_key).
static inline __attribute__((always_inline)) bool ds_test(const om_state_t &s, uint32_t face,
                                                          uint32_t depth_ref, uint32_t depth_val, uint32_t stencil_val,
                                                          uint32_t *stencil_result, uint32_t src_sref = 0) {
  const int f = face ? 1 : 0;
  om_depth_desc dd = om_depth_geom(s.depth_format);

  /* Depth bounds test. Vulkan orders it before the stencil test, and a fragment
   * it rejects is discarded outright -- no stencil op runs and the stored
   * values are left as they were found. The comparison is against the depth
   * ALREADY in the buffer, not the incoming fragment's, and the bounds are
   * inclusive. */
  if (s.depth_bounds_enable && dd.has_depth &&
      (depth_val < s.depth_bounds_min || depth_val > s.depth_bounds_max)) {
    *stencil_result = stencil_val;
    return false;
  }

  uint32_t sref = s.stencil_ref_export ? (src_sref & 0xffu) : s.stencil_ref[f];
  uint32_t smask = s.stencil_mask[f];
  uint32_t sref_m = sref & smask, sval_m = stencil_val & smask;

  uint32_t stencil_op;
  bool passed = dd.has_stencil ? DoCompare(s.stencil_func[f], sref_m, sval_m) : true;
  if (passed) {
    passed = dd.has_depth ? DoCompare(s.depth_func, depth_ref, depth_val) : true;
    stencil_op = passed ? s.stencil_zpass[f] : s.stencil_zfail[f];
  } else {
    stencil_op = s.stencil_fail[f];
  }
  *stencil_result = dd.has_stencil ? DoStencilOp(stencil_op, sref, stencil_val) : stencil_val;
  return passed;
}

// Blend.
static inline __attribute__((always_inline)) uint32_t blend(const om_state_t& s, uint32_t src_color, uint32_t dst_color) {
  ColorARGB src(src_color), dst(dst_color), cst(s.blend_const);
  ColorARGB s_rgb = DoBlendFunc(s.blend_src_rgb, src, dst, cst);
  ColorARGB s_a   = DoBlendFunc(s.blend_src_a,   src, dst, cst);
  ColorARGB d_rgb = DoBlendFunc(s.blend_dst_rgb, src, dst, cst);
  ColorARGB d_a   = DoBlendFunc(s.blend_dst_a,   src, dst, cst);
  ColorARGB rgb = DoBlendMode(s.blend_mode_rgb, s.logic_op, src, dst, s_rgb, d_rgb);
  ColorARGB a   = DoBlendMode(s.blend_mode_a,   s.logic_op, src, dst, s_a,   d_a);
  ColorARGB result(a.a, rgb.r, rgb.g, rgb.b);
  return result.value;
}

// One output-merge read-modify-write at explicit depth/color byte addresses
// (host + device): the LSU-based equivalent of one OM lane. Reads dst depth/
// stencil + color, runs the depth/stencil test + blend, applies the write-masks,
// and writes back — the single body shared by the single-sample om_fragment and
// the per-sample MSAA path (om_fragment_msaa), so both are bit-identical to the
// FF OM unit. Returns whether the depth/stencil test passed.
//
// Non-atomic RMW: correct when each (pixel, sample) is touched once. Per-sample
// ordering for overlapping fragments is the determinism open item, handled by
// the SW path's tile serialization.
// The depth/stencil half of one merge: test against the texel at z_addr and
// write back the bits the write-masks allow. Returns whether the test passed.
static inline __attribute__((always_inline)) bool ds_rmw(
    const om_state_t &s, uintptr_t z_addr, uint32_t face, uint32_t src_depth,
    uint32_t src_sref = 0) {
  const int f = face ? 1 : 0;
  if (!(s.depth_enabled || s.stencil_enabled[f])) {
    return true;
  }
  om_depth_desc dd = om_depth_geom(s.depth_format);
  const bool depth_write = s.depth_enabled && s.depth_writemask && dd.has_depth;
  const uint32_t stencil_wm = (s.stencil_enabled[f] && dd.has_stencil) ? (s.stencil_writemask[f] & 0xffu) : 0u;
  uint32_t stencil_result = 0;
  if (dd.split) {
    uint32_t dst_depth = om_float_depth_key(om_load(z_addr, 4));
    uint32_t dst_stencil = om_load(z_addr + 4, 1);
    bool ds_pass = ds_test(s, face, src_depth, dst_depth, dst_stencil, &stencil_result, src_sref);
    if (depth_write && ds_pass) {
      om_store(z_addr, 4, om_float_depth_from_key(src_depth));
    }
    if (stencil_wm) {
      om_store(z_addr + 4, 1, (dst_stencil & ~stencil_wm) | (stencil_result & stencil_wm));
    }
    return ds_pass;
  }
  uint32_t dbpp = om_depth_bpp(s.depth_format);
  const bool fdepth = s.depth_format == VX_OM_DEPTH_FORMAT_D32F;
  const bool d16 = s.depth_format == VX_OM_DEPTH_FORMAT_D16;
  uint32_t dst_ds = om_load(z_addr, dbpp);
  if (fdepth) {
    dst_ds = om_float_depth_key(dst_ds);
  } else if (d16) {
    dst_ds = om_d16_key(dst_ds);
  }
  uint32_t depth_ref = src_depth & dd.dmask;
  bool ds_pass = ds_test(s, face, depth_ref, dst_ds & dd.dmask,
                         dd.has_stencil ? ((dst_ds >> dd.sshift) & 0xffu) : 0u,
                         &stencil_result, src_sref);
  uint32_t merged = (stencil_result << dd.sshift) | depth_ref;
  uint32_t ds_wm = ((depth_write && ds_pass) ? dd.dmask : 0u) | (stencil_wm << dd.sshift);
  if (ds_wm) {
    const uint32_t out = (dst_ds & ~ds_wm) | (merged & ds_wm);
    om_store(z_addr, dbpp, fdepth ? om_float_depth_from_key(out) : d16 ? (out >> 8)
                                                                       : out);
  }
  return ds_pass;
}

static inline __attribute__((always_inline)) bool om_sample_rmw(
    const om_state_t &s, uintptr_t z_addr, uintptr_t c_addr,
    uint32_t face, uint32_t src_color, uint32_t src_depth, uint32_t src_sref = 0) {
  uint32_t cbpp = om_color_bpp(s.color_format);
  bool need_c_read = s.color_write && (s.color_read || s.blend_enabled);

  uint32_t dst_raw   = need_c_read ? om_load(c_addr, cbpp) : 0;
  uint32_t dst_color = om_decode_color(s.color_format, dst_raw);   // decode → blend in linear

  bool ds_pass = ds_rmw(s, z_addr, face, src_depth, src_sref);
  uint32_t blended = (s.blend_enabled && ds_pass) ? blend(s, src_color, dst_color) : src_color;

  if (s.color_write && ds_pass) {
    om_store(c_addr, cbpp, om_merge_color(s.color_format, dst_raw, dst_color, blended, s.cbuf_writemask));
  }
  return ds_pass;
}

// ── MSAA storage + resolve ───────────────────────────────────────────────────
// A multisample attachment keeps one whole image per sample: sample k of a
// pixel lies k sample strides past sample 0, at the same row and column, so each
// plane is laid out exactly as a single-sample image. Sample 0 is the texel of
// a single-sample attachment.
static inline __attribute__((always_inline)) uintptr_t msaa_color_addr(
    const om_state_t &s, uint32_t x, uint32_t y, uint32_t sample) {
  return (uintptr_t)(s.cbuf_base + (uint64_t)sample * s.cbuf_sample_stride + om_pixel_offset(x, y, om_color_bpp(s.color_format), s.cbuf_pitch, s.cbuf_layer_stride, s.cbuf_tiles, s.cbuf_tiles_w));
}
static inline __attribute__((always_inline)) uintptr_t msaa_depth_addr(
    const om_state_t &s, uint32_t x, uint32_t y, uint32_t sample) {
  return (uintptr_t)(s.zbuf_base + (uint64_t)sample * s.zbuf_sample_stride + om_pixel_offset(x, y, om_depth_bpp(s.depth_format), s.zbuf_pitch, s.zbuf_layer_stride, s.zbuf_tiles, s.zbuf_tiles_w));
}

// Box resolve of one pixel's S color samples → a single ARGB8888 value
// (per-channel average, round-to-nearest; sRGB in float linear space). Depth is not averaged (use sample 0
// or the multisample z-buffer directly), matching standard MSAA color resolve.
static inline __attribute__((always_inline)) uint32_t msaa_resolve_color(
    const om_state_t& s, uint32_t samples, uint32_t x, uint32_t y) {
  // Read each sample at its native texel width and decode to linear ARGB before
  // averaging, then re-encode — so R8/RG8 packing and sRGB gamma resolve
  // correctly. A8R8G8B8 decode/encode are identity (byte-identical fast path).
  uint32_t bpp = om_color_bpp(s.color_format);
  uint32_t half = samples >> 1;
  if (s.color_format == VX_OM_COLOR_FORMAT_SRGB8A8) {
    // sRGB averages the samples' exact linear values in float and encodes the
    // mean once, correctly rounded -- the encoder the float merger and the blit
    // use. Through 8-bit linear (om_decode_color) 73 of the 256 codes could not
    // come back, even with every sample of the pixel holding the same one.
    float lin[3] = {0.0f, 0.0f, 0.0f};
    uint32_t alpha = 0;
    for (uint32_t k = 0; k < samples; ++k) {
      uint32_t raw = om_load(msaa_color_addr(s, x, y, k), bpp);
      lin[0] += gfx_tex::SrgbToLinearF((raw >> 16) & 0xff);
      lin[1] += gfx_tex::SrgbToLinearF((raw >> 8) & 0xff);
      lin[2] += gfx_tex::SrgbToLinearF(raw & 0xff);
      alpha += raw >> 24; // alpha linear
    }
    const float inv = 1.0f / (float)samples;
    return ((((alpha + half) / samples) & 0xff) << 24) | (om_linear_to_srgb8(lin[0] * inv) << 16) | (om_linear_to_srgb8(lin[1] * inv) << 8) | om_linear_to_srgb8(lin[2] * inv);
  }
  uint32_t acc[4] = {0, 0, 0, 0};
  for (uint32_t k = 0; k < samples; ++k) {
    uint32_t raw = om_load(msaa_color_addr(s, x, y, k), bpp);
    uint32_t c   = om_decode_color(s.color_format, raw);
    acc[0] +=  c        & 0xff;
    acc[1] += (c >>  8) & 0xff;
    acc[2] += (c >> 16) & 0xff;
    acc[3] += (c >> 24) & 0xff;
  }
  uint32_t out = 0;
  for (uint32_t ch = 0; ch < 4; ++ch) {
    out |= (((acc[ch] + half) / samples) & 0xff) << (ch * 8);
  }
  return om_encode_color(s.color_format, out);
}

// ── SW texture sampler: on-device fallback for vx_tex4 ───────────────────────
// Reads texels straight from resident texture memory (no FF tcache) using the
// shared gfx_frag_tex.h math, so the result matches the FF unit (and the cocogfx
// oracle) bit-for-bit — it IS the same compute_request/apply_filter code. Works
// on host too (base_addr a plain pointer), so the FF model + a host parity test
// can exercise it as the SW oracle.
static inline __attribute__((always_inline)) uint32_t tex_load_texel(uint64_t addr, uint32_t stride) {
  if (stride == 4) return *(const uint32_t*)(uintptr_t)addr;
  if (stride == 2) return *(const uint16_t*)(uintptr_t)addr;
  return *(const uint8_t*)(uintptr_t)addr;
}

// Extended per-LOD sample (SW-path only): any format above the FF set and/or
// a CLAMP_TO_BORDER wrap. Reuses tex_compute_request for the tap offsets (base 0
// → offset*stride), decodes each tap to ARGB8888 via TexDecodeExtended, applies
// the border colour to out-of-range taps, and filters in the 8-bit ARGB working
// space (point → tap 0, bilinear → TexFilterLinear as A8R8G8B8), or takes the
// per-channel min/max of the nonzero-weight taps under a reduction.
static inline __attribute__((always_inline)) uint32_t tex_sample_ext_lod(
    uint64_t base_addr, uint32_t pitch, uint32_t logdim, uint32_t format, uint32_t filter,
    uint32_t wrap, int32_t u, int32_t v, uint32_t lod,
    uint32_t width, uint32_t height, uint32_t border,
    uint32_t reduce = VX_TEX_REDUCTION_AVG, uint32_t tiles = 0) {
  gfx_tex::TexelRequest req =
      gfx_tex::tex_compute_request(0, logdim, format, filter, wrap, u, v, lod, width, height,
                                   0, pitch, tiles);
  uint32_t stride = req.stride;
  uint32_t bmask = req.border_mask;
  if (req.filter == VX_TEX_FILTER_BILINEAR) {
    uint32_t argb[4];
    for (uint32_t i = 0; i < 4; ++i)
      argb[i] = ((bmask >> i) & 1u) ? border
                                    : gfx_tex::TexDecodeArgb8At(format, (const void *)(uintptr_t)(base_addr + req.addr[i]),
                                                                req.sub[i], stride);
    if (reduce) {
      uint32_t out = argb[0];
      for (uint32_t i = 1; i < 4; ++i) {
        if (!(((i & 1u) && req.alpha == 0) || ((i & 2u) && req.beta == 0))) {
          out = gfx_tex::TexReduce8888(out, argb[i], reduce);
        }
      }
      return out;
    }
    // filter as A8R8G8B8 (taps already linear 8-bit ARGB).
    return gfx_tex::TexFilterLinear(VX_TEX_FORMAT_A8R8G8B8, argb[0], argb[1], argb[2], argb[3],
                                    req.alpha, req.beta);
  }
  if (bmask & 1u) return border;
  return gfx_tex::TexDecodeArgb8At(format, (const void *)(uintptr_t)(base_addr + req.addr[0]),
                                   req.sub[0], stride);
}

// One LOD's sample (POINT or BILINEAR). `base_addr` is the mip's base for `lod`
// (mip_base + mip_off) and `pitch` its row pitch in bytes (0: rows packed back to
// back), or `tiles` its tile shape when it is stored in sparse tiles; `logdim` is
// mip 0's {log_h<<16|log_w}; u/v are
// TEX_FXD_FRAC fixed-point. Caller does trilinear by blending two LODs. The
// FF-format + non-border case keeps the exact bit-identical shared path; the
// extended-format or border case routes to tex_sample_ext_lod.
static inline __attribute__((always_inline)) uint32_t tex_sample_sw_lod(
    uint64_t base_addr, uint32_t pitch, uint32_t logdim, uint32_t format, uint32_t filter,
    uint32_t wrap, int32_t u, int32_t v, uint32_t lod,
    uint32_t width = 0, uint32_t height = 0, uint32_t border = 0,
    uint32_t reduce = VX_TEX_REDUCTION_AVG, uint32_t tiles = 0) {
  bool has_border = ((wrap & 0xffff) == VX_TEX_WRAP_BORDER) || ((wrap >> 16) == VX_TEX_WRAP_BORDER);
  if (!gfx_tex::TexIsFFFormat(format) || has_border)
    return tex_sample_ext_lod(base_addr, pitch, logdim, format, filter, wrap, u, v, lod,
                              width, height, border, reduce, tiles);
  // The request inlines here, as in tex_sample_f32_lod.
  gfx_tex::TexelRequest req =
      gfx_tex::tex_compute_request_inl(base_addr, logdim, format, filter, wrap, u, v, lod,
                                       width, height, 0, pitch, tiles);
  uint32_t texels[4] = {0, 0, 0, 0};
  texels[0] = tex_load_texel(req.addr[0], req.stride);
  if (req.filter == VX_TEX_FILTER_BILINEAR) {
    texels[1] = tex_load_texel(req.addr[1], req.stride);
    texels[2] = tex_load_texel(req.addr[2], req.stride);
    texels[3] = tex_load_texel(req.addr[3], req.stride);
  }
  if (reduce) {
    // tex_apply_reduce is a call: it takes a copy, so that req itself, never
    // taking an address, stays in registers on the common path.
    const gfx_tex::TexelRequest r = req;
    return gfx_tex::tex_apply_reduce(r, texels, reduce);
  }
  return gfx_tex::tex_apply_filter(req, texels);
}

// tex_sample_sw_lod as one shared call, for the paths that sample two levels or
// slices (see tex_sample_f32_lod_call).
static inline __attribute__((noinline)) uint32_t tex_sample_sw_lod_call(
    uint64_t base_addr, uint32_t pitch, uint32_t logdim, uint32_t format, uint32_t filter,
    uint32_t wrap, int32_t u, int32_t v, uint32_t lod, uint32_t width, uint32_t height,
    uint32_t border, uint32_t reduce, uint32_t tiles) {
  return tex_sample_sw_lod(base_addr, pitch, logdim, format, filter, wrap, u, v, lod, width,
                           height, border, reduce, tiles);
}

// Two levels' (or slices') samples combined: the blend, or under a reduction
// the per-channel min/max, which counts the second only at a nonzero weight.
static inline __attribute__((always_inline)) uint32_t tex_combine(
    uint32_t c0, uint32_t c1, uint32_t frac, uint32_t reduce) {
  return reduce ? gfx_tex::TexLodReduce(c0, c1, frac, reduce)
                : gfx_tex::TexLodLerp(c0, c1, frac);
}

static inline __attribute__((always_inline)) void tex_combine_f4(
    const float c0[4], const float c1[4], uint32_t frac, uint32_t reduce, float out[4]) {
  if (!reduce) {
    gfx_tex::TexLodLerpF4(c0, c1, frac, out);
    return;
  }
  for (uint32_t c = 0; c < 4; ++c) {
    const bool lo = c1[c] < c0[c];
    out[c] = (!(frac & 0xffu) || (reduce == VX_TEX_REDUCTION_MIN) != lo) ? c0[c] : c1[c];
  }
}

// Resident texture state for one stage (the SW mirror of the texture DCR state):
// mip base,
// per-LOD mip offsets, dims, format, full filter (incl the mip-linear bit), and
// wrap. The device fragment kernel fills this from the bound texture's resident
// descriptor; the host FF model fills it from the texture DCRs — both then drive
// tex_sample_sw, so the SW path matches vx_tex4 bit-for-bit.
struct TexState {
  uint64_t base;                          // mip 0 base (TEX_ADDR << 6)
  uint32_t mip_off[VX_TEX_LOD_MAX + 1];   // per-LOD byte offset from base
  uint32_t logdim;                        // {log_h << 16 | log_w} of mip 0
  uint32_t format;                        // VX_TEX_FORMAT_*
  uint32_t filter;                        // mag/min (bit 0) | mip-linear (bit 1)
  uint32_t wrap;                          // {wrap_v << 16 | wrap_u}
  uint32_t width;                         // mip-0 integer width  (0 => POT via logdim)
  uint32_t height;                        // mip-0 integer height (0 => POT via logdim)
  uint32_t border;                        // ARGB8888 border colour (WRAP_BORDER)
  uint32_t row_pitch[VX_TEX_LOD_MAX + 1]; // per-LOD bytes between rows (of 4x4 blocks if compressed)
  uint32_t slice_pitch[VX_TEX_LOD_MAX + 1]; // per-LOD bytes between array layers / cube faces / 3D slices
  uint32_t compare_func;                    // shadow compare op (VX_OM_DEPTH_FUNC_*); 0 is ALWAYS
  uint32_t swizzle;                       // view component map: r|g<<3|b<<6|a<<9 (0..3=RGBA, 4=0, 5=1)
  uint32_t min_lod;                       // sampler LOD clamp lower bound, Q(VX_TEX_LOD_FRAC_BITS)
  uint32_t max_lod;                       // sampler LOD clamp upper bound, Q(VX_TEX_LOD_FRAC_BITS)
  int32_t  lod_bias;                      // sampler LOD bias, signed Q(VX_TEX_LOD_FRAC_BITS)
  uint32_t depth;                         // sampler3D: mip-0 depth-slice count; samplerCubeArray: cube count; 0 otherwise
  uint32_t wrap_w;                        // VX_TEX_WRAP_* for the 3D depth (r) axis
  uint32_t levels;                        // mip levels the view exposes (textureQueryLevels)
  // A sparse texture, sampled where it lives in its tiles: its residency
  // bitmap, base's offset in the resource, and tile shape; bitmap 0 => not sparse.
  gfx_sparse_t sparse;
  // The border colour R,G,B,A in the format's channel type -- float bits for a
  // float or normalized format, the integer for an integer one -- for the paths
  // that sample at full precision; `border` is its ARGB8888 form.
  uint32_t border_t[4];
  uint32_t aniso;         // max anisotropy; 0 or 1 => isotropic
  uint32_t samples;       // samples per texel of a multisample image
  uint32_t sample_stride; // bytes between its sample planes
};

// The pitches of a packed chain: each level's rows back to back, `layer_stride`
// bytes between array layers, or for a 3D texture (layer_stride 0) one level
// image between its slices. Reads the dims and format already in `s`.
static inline void tex_packed_pitches(TexState &s, uint32_t layer_stride) {
  const uint32_t w0 = s.width ? s.width : (1u << (s.logdim & 0xffff));
  const uint32_t h0 = s.height ? s.height : (1u << (s.logdim >> 16));
  for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; ++l) {
    const uint32_t w = (uint32_t)gfx_tex::tex_imax((int32_t)(w0 >> l), 1);
    const uint32_t h = (uint32_t)gfx_tex::tex_imax((int32_t)(h0 >> l), 1);
    s.row_pitch[l] = (uint32_t)gfx_tex::TexImageBytes(s.format, w, 1);
    s.slice_pitch[l] = layer_stride ? layer_stride
                                    : (uint32_t)gfx_tex::TexImageBytes(s.format, w, h);
  }
}

// The extent of level `lod` in blocks of the format (texels, or 4x4 blocks).
static inline __attribute__((always_inline)) uint32_t tex_level_blocks(
    const TexState &s, uint32_t dim0, uint32_t logdim0, uint32_t lod) {
  const uint32_t d0 = dim0 ? dim0 : (1u << logdim0);
  const uint32_t n = (uint32_t)gfx_tex::tex_imax((int32_t)(d0 >> lod), 1);
  return gfx_tex::TexIsBlockFormat(s.format) ? (n + 3u) >> 2 : n;
}

// The first texel of array layer (or cube face, or 3D slice) `layer` at level `lod`.
// A sparse 3D level's slices lie inside its tiles; mip_off then reaches the
// tile-aligned slice the view's first slice shares a tile with, Z0 slices up.
static inline __attribute__((always_inline)) uint64_t tex_level_base(
    const TexState &s, uint32_t layer, uint32_t lod) {
  if (GFX_SPARSE_LD(s.sparse.shape)) {
    return s.base + s.mip_off[lod] + gfx_sparse_off(s.sparse.shape, tex_level_blocks(s, s.width, s.logdim & 0xffff, lod), tex_level_blocks(s, s.height, s.logdim >> 16, lod), 0, 0, layer + GFX_SPARSE_Z0(s.sparse.shape));
  }
  return s.base + s.mip_off[lod] + (uint64_t)layer * s.slice_pitch[lod];
}

// The sampler's reduction mode (VX_TEX_REDUCTION_*), held in the filter word.
static inline __attribute__((always_inline)) uint32_t tex_reduction(const TexState &s) {
  return (s.filter >> VX_TEX_FILTER_REDUCTION_SHIFT) & 0x3u;
}

// One axis of the texel offset packed in a resolved filter word.
static inline __attribute__((always_inline)) int32_t tex_filter_offset(uint32_t filter,
                                                                       uint32_t axis) {
  return (int32_t)(filter << (28u - GFX_SW_TEX_FILTER_OFFSET_SHIFT - 4u * axis)) >> 28;
}

// Shift a normalized S.23 coordinate by `off` texels of an axis `dim0` texels wide
// at the base level (`logdim0` its log2 when POT), as sampled at `level`.
static inline __attribute__((always_inline)) int32_t tex_offset_coord(
    int32_t c, int32_t off, uint32_t dim0, uint32_t logdim0, uint32_t level) {
  if (!off) {
    return c;
  }
  const int32_t lg = gfx_tex::tex_imax((int32_t)logdim0 - (int32_t)level, 0);
  const int32_t d = dim0 ? gfx_tex::tex_imax((int32_t)(dim0 >> level), 1) : (1 << lg);
  return c + (off * (1 << TEX_FXD_FRAC)) / d;
}

// (u, v) moved by the filter word's texel offset at `level`.
static inline __attribute__((always_inline)) void tex_offset_uv(
    const TexState &s, uint32_t filter, uint32_t level, int32_t *u, int32_t *v) {
  *u = tex_offset_coord(*u, tex_filter_offset(filter, 0), s.width, s.logdim & 0xffff, level);
  *v = tex_offset_coord(*v, tex_filter_offset(filter, 1), s.height, s.logdim >> 16, level);
}

// Full vx_tex4 SW fallback: a complete (u, v, lod) sample including the
// trilinear mip blend. Mirrors the FF texture sampler exactly (same per-LOD tap
// math via tex_sample_sw_lod, same two-mip combine -- TexLodLerp, or TexLodReduce
// under a reduction), so it is bit-identical
// to the FF unit. `lod` is fixed-point when the mip filter is linear.
static inline __attribute__((always_inline)) uint32_t tex_sample_sw_layer(
    const TexState& s, int32_t u, int32_t v, uint32_t lod, uint32_t layer,
    uint32_t filter) {
  // `filter` (tap in bit0, mip-linear in bit1) overrides s.filter: a fragment
  // shader resolves min-vs-mag per fragment and passes the result, since the one
  // descriptor holds both taps. mag/min selects the per-LOD tap pattern.
  uint32_t tap_filter = filter & TEX_FILTER_MAGMIN_MASK;
  if (filter & VX_TEX_FILTER_MIP_LINEAR) {
    uint32_t li   = lod >> VX_TEX_LOD_FRAC_BITS;
    uint32_t lj   = (li + 1 < (uint32_t)VX_TEX_LOD_MAX) ? li + 1 : (uint32_t)VX_TEX_LOD_MAX;
    uint32_t frac = lod & ((1u << VX_TEX_LOD_FRAC_BITS) - 1);
    int32_t ui = u, vi = v, uj = u, vj = v;
    tex_offset_uv(s, filter, li, &ui, &vi);
    tex_offset_uv(s, filter, lj, &uj, &vj);
    uint32_t c0 = tex_sample_sw_lod_call(tex_level_base(s, layer, li), s.row_pitch[li],
                                         s.logdim, s.format, tap_filter,
                                         s.wrap, ui, vi, li, s.width, s.height, s.border,
                                         tex_reduction(s), s.sparse.shape);
    uint32_t c1 = tex_sample_sw_lod_call(tex_level_base(s, layer, lj), s.row_pitch[lj],
                                         s.logdim, s.format, tap_filter,
                                         s.wrap, uj, vj, lj, s.width, s.height, s.border,
                                         tex_reduction(s), s.sparse.shape);
    return tex_combine(c0, c1, frac, tex_reduction(s));
  }
  tex_offset_uv(s, filter, lod, &u, &v);
  return tex_sample_sw_lod(tex_level_base(s, layer, lod), s.row_pitch[lod],
                           s.logdim, s.format, tap_filter, s.wrap,
                           u, v, lod, s.width, s.height, s.border, tex_reduction(s),
                           s.sparse.shape);
}

// Tap i of a float-format request, decoded: its texel, or the border colour.
static inline __attribute__((always_inline)) void tex_sample_f32_tap(
    float t[4], uint32_t i, uint32_t bmask, const float bf[4], uint32_t format,
    uint64_t base_addr, const gfx_tex::TexelRequest &req) {
  if ((bmask >> i) & 1u) {
    for (uint32_t c = 0; c < 4; ++c) {
      t[c] = bf[c];
    }
  } else {
    gfx_tex::TexDecodeFloat4At(format, (const void *)(uintptr_t)(base_addr + req.addr[i]),
                               req.sub[i], req.stride, t);
  }
}

// One LOD's sample of a float-format texture, as four float channels. Mirrors
// tex_sample_ext_lod tap for tap -- same tex_compute_request addressing, same
// border mask, same blend weights -- but decodes each tap with TexDecodeFloat4
// and blends in float, so a texel outside [0,1] keeps its magnitude instead of
// being clamped by the 8-bit working space.
static inline __attribute__((always_inline)) void tex_sample_f32_lod(
    uint64_t base_addr, uint32_t pitch, uint32_t logdim, uint32_t format, uint32_t filter,
    uint32_t wrap, int32_t u, int32_t v, uint32_t lod,
    uint32_t width, uint32_t height, const uint32_t border_t[4], float out[4],
    uint32_t reduce = VX_TEX_REDUCTION_AVG, uint32_t tiles = 0) {
  // The request and the taps inline here, and the taps are spelled out rather
  // than looped over a run-time count: this runs once a texel, and as calls and
  // memory arrays it cost a frame per helper plus the stack traffic of the
  // request, which under SIMT dominated a sample.
  gfx_tex::TexelRequest req =
      gfx_tex::tex_compute_request_inl(0, logdim, format, filter, wrap, u, v, lod, width,
                                       height, 0, pitch, tiles);
  uint32_t bmask = req.border_mask;
  float bf[4];
  __builtin_memcpy(bf, border_t, sizeof bf);
  float t[4][4];
  tex_sample_f32_tap(t[0], 0, bmask, bf, format, base_addr, req);
  if (req.filter == VX_TEX_FILTER_BILINEAR) {
    tex_sample_f32_tap(t[1], 1, bmask, bf, format, base_addr, req);
    tex_sample_f32_tap(t[2], 2, bmask, bf, format, base_addr, req);
    tex_sample_f32_tap(t[3], 3, bmask, bf, format, base_addr, req);
  }
  if (req.filter == VX_TEX_FILTER_BILINEAR && reduce) {
    for (uint32_t c = 0; c < 4; ++c) {
      out[c] = t[0][c];
    }
    for (uint32_t i = 1; i < 4; ++i) {
      if (((i & 1u) && req.alpha == 0) || ((i & 2u) && req.beta == 0)) {
        continue;
      }
      for (uint32_t c = 0; c < 4; ++c) {
        const bool lo = t[i][c] < out[c];
        out[c] = ((reduce == VX_TEX_REDUCTION_MIN) == lo) ? t[i][c] : out[c];
      }
    }
    return;
  }
  if (req.filter == VX_TEX_FILTER_BILINEAR) {
    gfx_tex::TexFilterLinearF4(t[0], t[1], t[2], t[3], req.alpha, req.beta, out);
    return;
  }
  for (uint32_t c = 0; c < 4; ++c) out[c] = t[0][c];
}

// tex_sample_f32_lod as one shared call, for the paths that sample two levels or
// slices: inlined there it would be copied into every entry point several times
// over (each copy decoding every word format at every tap) for a path that pays
// for two samples anyway.
static inline __attribute__((noinline)) void tex_sample_f32_lod_call(
    uint64_t base_addr, uint32_t pitch, uint32_t logdim, uint32_t format, uint32_t filter,
    uint32_t wrap, int32_t u, int32_t v, uint32_t lod, uint32_t width, uint32_t height,
    const uint32_t border_t[4], float out[4], uint32_t reduce, uint32_t tiles) {
  tex_sample_f32_lod(base_addr, pitch, logdim, format, filter, wrap, u, v, lod, width, height,
                     border_t, out, reduce, tiles);
}

// Full sample returning four float channels -- the float twin of
// tex_sample_sw_layer, including the mip blend.
//
// A TexFiltersInFloat format decodes and filters natively (tex_sample_f32_lod). EVERY
// OTHER format delegates to tex_sample_sw_layer and expands the packed word, so its
// result stays bit-identical to the 8-bit path: same byte positions, same
// multiply-by-reciprocal the shader's own unpack uses (a divide by 255.0f differs
// in the last bit for 126 of the 256 byte values).
static inline __attribute__((always_inline)) void tex_sample_f32_layer(
    const TexState& s, int32_t u, int32_t v, uint32_t lod, uint32_t layer,
    uint32_t filter, float out[4]) {
  if (!gfx_tex::TexFiltersInFloat(s.format)) {
    uint32_t argb = tex_sample_sw_layer(s, u, v, lod, layer, filter);
    const float inv255 = 1.0f / 255.0f;
    out[0] = (float)((argb >> 16) & 0xff) * inv255;
    out[1] = (float)((argb >> 8) & 0xff) * inv255;
    out[2] = (float)(argb & 0xff) * inv255;
    out[3] = (float)(argb >> 24) * inv255;
    return;
  }
  uint32_t tap_filter = filter & TEX_FILTER_MAGMIN_MASK;
  if (filter & VX_TEX_FILTER_MIP_LINEAR) {
    uint32_t li   = lod >> VX_TEX_LOD_FRAC_BITS;
    uint32_t lj   = (li + 1 < (uint32_t)VX_TEX_LOD_MAX) ? li + 1 : (uint32_t)VX_TEX_LOD_MAX;
    uint32_t frac = lod & ((1u << VX_TEX_LOD_FRAC_BITS) - 1);
    float c0[4], c1[4];
    int32_t ui = u, vi = v, uj = u, vj = v;
    tex_offset_uv(s, filter, li, &ui, &vi);
    tex_offset_uv(s, filter, lj, &uj, &vj);
    tex_sample_f32_lod_call(tex_level_base(s, layer, li), s.row_pitch[li], s.logdim,
                            s.format, tap_filter, s.wrap, ui, vi, li, s.width, s.height,
                            s.border_t, c0, tex_reduction(s), s.sparse.shape);
    tex_sample_f32_lod_call(tex_level_base(s, layer, lj), s.row_pitch[lj], s.logdim,
                            s.format, tap_filter, s.wrap, uj, vj, lj, s.width, s.height,
                            s.border_t, c1, tex_reduction(s), s.sparse.shape);
    tex_combine_f4(c0, c1, frac, tex_reduction(s), out);
    return;
  }
  tex_offset_uv(s, filter, lod, &u, &v);
  tex_sample_f32_lod(tex_level_base(s, layer, lod), s.row_pitch[lod], s.logdim, s.format,
                     tap_filter, s.wrap,
                     u, v, lod, s.width, s.height, s.border_t, out, tex_reduction(s),
                     s.sparse.shape);
}

// Sample using the descriptor's own filter (the fixed single-filter path).
static inline __attribute__((always_inline)) uint32_t tex_sample_sw(
    const TexState& s, int32_t u, int32_t v, uint32_t lod) {
  return tex_sample_sw_layer(s, u, v, lod, 0, s.filter);
}

// Sample with a caller-resolved filter (tap in bit0, mip-linear in bit1): a
// fragment shader picks the min or mag tap per fragment from the sign of its LOD,
// since the one descriptor holds both taps.
static inline __attribute__((always_inline)) uint32_t tex_sample_sw(
    const TexState& s, int32_t u, int32_t v, uint32_t lod, uint32_t filter) {
  return tex_sample_sw_layer(s, u, v, lod, 0, filter);
}

// Bound an array layer to the descriptor's slice count so a coordinate past the
// last layer reads the last one rather than memory beyond the resource.
static inline __attribute__((always_inline)) uint32_t array_layer_clamp(
    const TexState& s, uint32_t layer) {
  return (s.depth && layer >= s.depth) ? s.depth - 1u : layer;
}

// 2D-array view: integer layer index selects the slice at layer*slice_pitch.
// `filter` is the tap and mip mode the shader resolved, as for tex_sample_sw.
static inline __attribute__((always_inline)) uint32_t tex_sample_sw_array(
    const TexState &s, int32_t u, int32_t v, uint32_t layer, uint32_t lod, uint32_t filter) {
  return tex_sample_sw_layer(s, u, v, lod, array_layer_clamp(s, layer), filter);
}

// An anisotropic sample: `n` probes at (u, v) + (k + 1/2 - n/2) / n * (du, dv),
// k = 0..n-1, each a full sample of slice `layer` at `lod`, averaged -- the
// footprint's major axis walked at the minor axis's level.
static inline __attribute__((always_inline)) void tex_sample_aniso_f32(
    const TexState &s, int32_t u, int32_t v, int32_t du, int32_t dv, uint32_t n,
    uint32_t layer, uint32_t lod, uint32_t filter, float out[4]) {
  n = n ? n : 1u;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k = 0; k < n; ++k) {
    const int64_t num = 2 * (int64_t)k + 1 - (int64_t)n;
    const int32_t pu = u + (int32_t)(((int64_t)du * num) / (2 * (int64_t)n));
    const int32_t pv = v + (int32_t)(((int64_t)dv * num) / (2 * (int64_t)n));
    float c[4];
    tex_sample_f32_layer(s, pu, pv, lod, layer, filter, c);
    for (uint32_t i = 0; i < 4; ++i) {
      acc[i] += c[i];
    }
  }
  const float inv = 1.0f / (float)n;
  for (uint32_t i = 0; i < 4; ++i) {
    out[i] = acc[i] * inv;
  }
}

// Float twin of tex_sample_sw_array, for a texture whose texels leave [0,1].
static inline __attribute__((always_inline)) void tex_sample_f32_array(
    const TexState &s, int32_t u, int32_t v, uint32_t layer, uint32_t lod, uint32_t filter,
    float out[4]) {
  tex_sample_f32_layer(s, u, v, lod, array_layer_clamp(s, layer), filter, out);
}

// Pick the cube face from the major axis of the (sc,tc,rc) direction and project
// to the face's [0,1] uv (returned as S.23 fixed-point in *u,*v). Face order
// matches Vulkan/GL cube layers: +X,-X,+Y,-Y,+Z,-Z = 0..5. Shared by the colour
// and shadow cube samplers.
static inline __attribute__((always_inline)) uint32_t cube_face_uv(
    float sc, float tc, float rc, int32_t* u, int32_t* v) {
  float asx = sc < 0 ? -sc : sc, asy = tc < 0 ? -tc : tc, asz = rc < 0 ? -rc : rc;
  uint32_t face; float ma, uc, vc;
  if (asx >= asy && asx >= asz) {
    ma = asx; face = (sc >= 0) ? 0u : 1u; uc = (sc >= 0) ? -rc : rc; vc = -tc;
  } else if (asy >= asz) {
    ma = asy; face = (tc >= 0) ? 2u : 3u; uc = sc; vc = (tc >= 0) ? rc : -rc;
  } else {
    ma = asz; face = (rc >= 0) ? 4u : 5u; uc = (rc >= 0) ? sc : -sc; vc = -tc;
  }
  float inv = (ma != 0.0f) ? (0.5f / ma) : 0.0f;
  float fu = uc * inv + 0.5f, fv = vc * inv + 0.5f;
  const int32_t ONE = 1 << TEX_FXD_FRAC;
  *u = (int32_t)(fu * (float)ONE);
  *v = (int32_t)(fv * (float)ONE);
  return face;
}

// The direction through face coordinates (uc, vc) in [-1,1] of `face`: the
// inverse of cube_face_uv's projection.
static inline __attribute__((always_inline)) void cube_face_dir(
    uint32_t face, float uc, float vc, float d[3]) {
  switch (face) {
  case 0:
    d[0] = 1.0f;
    d[1] = -vc;
    d[2] = -uc;
    break;
  case 1:
    d[0] = -1.0f;
    d[1] = -vc;
    d[2] = uc;
    break;
  case 2:
    d[0] = uc;
    d[1] = 1.0f;
    d[2] = vc;
    break;
  case 3:
    d[0] = uc;
    d[1] = -1.0f;
    d[2] = -vc;
    break;
  case 4:
    d[0] = uc;
    d[1] = -vc;
    d[2] = 1.0f;
    break;
  default:
    d[0] = -uc;
    d[1] = -vc;
    d[2] = -1.0f;
    break;
  }
}

// Texel (i, j) of `face` at `level` of the cube starting at layer `layer0`, as four
// float channels. A texel one past an edge is the adjacent face's: its centre's
// direction, on the face's plane extended, projects onto that face's edge texel.
// A corner texel -- past both edges -- is the average of the three that meet
// there, as Vulkan defines the seamless corner. `decode` turns a texel's address
// into its four channels.
template <typename Decode>
static inline __attribute__((always_inline)) void tex_cube_texel(
    const TexState &s, uint32_t layer0, uint32_t face, int32_t i, int32_t j,
    uint32_t level, const Decode &decode, float out[4]) {
  const uint32_t w0 = s.width ? s.width : (1u << (s.logdim & 0xffff)); // 0 => POT via logdim
  const int32_t n = gfx_tex::tex_imax((int32_t)(w0 >> level), 1);
  const uint32_t stride = gfx_tex::FormatStride(s.format);
  auto read = [&](uint32_t f, int32_t x, int32_t y, float t[4]) {
    x = x < 0 ? 0 : (x >= n ? n - 1 : x);
    y = y < 0 ? 0 : (y >= n ? n - 1 : y);
    uint32_t sub;
    const uint64_t a = tex_level_base(s, layer0 + f, level) + gfx_tex::TexTexelOffset(s.format, (uint32_t)n, (uint32_t)x, (uint32_t)y, &sub,
                                                                                      s.row_pitch[level], s.sparse.shape);
    decode((const void *)(uintptr_t)a, sub, stride, t);
  };
  auto across = [&](int32_t x, int32_t y, float t[4]) {
    float d[3];
    cube_face_dir(face, (2.0f * (float)x + 1.0f) / (float)n - 1.0f,
                  (2.0f * (float)y + 1.0f) / (float)n - 1.0f, d);
    int32_t u, v;
    const uint32_t f = cube_face_uv(d[0], d[1], d[2], &u, &v);
    read(f, (int32_t)(((int64_t)u * n) >> TEX_FXD_FRAC), (int32_t)(((int64_t)v * n) >> TEX_FXD_FRAC), t);
  };
  const bool xo = (i < 0 || i >= n), yo = (j < 0 || j >= n);
  if (!xo && !yo) {
    read(face, i, j, out);
  } else if (xo != yo) {
    across(i, j, out);
  } else {
    const int32_t ic = i < 0 ? 0 : n - 1, jc = j < 0 ? 0 : n - 1;
    float t0[4], t1[4], t2[4];
    read(face, ic, jc, t0);
    across(i, jc, t1);
    across(ic, j, t2);
    for (uint32_t c = 0; c < 4; ++c) {
      out[c] = (t0[c] + t1[c] + t2[c]) * (1.0f / 3.0f);
    }
  }
}

// The bilinear footprint of a cube direction at `level`: the face it selects,
// the footprint's first texel (i0, j0) in that face's texel space -- possibly one
// past an edge -- and the 8-bit weights of the second column and row.
struct CubeFootprint {
  uint32_t face;
  int32_t i0, j0;
  uint32_t alpha, beta;
};

static inline __attribute__((always_inline)) CubeFootprint tex_cube_footprint(
    const TexState &s, float sc, float tc, float rc, uint32_t level) {
  int32_t u, v;
  CubeFootprint fp;
  fp.face = cube_face_uv(sc, tc, rc, &u, &v);
  const uint32_t w0 = s.width ? s.width : (1u << (s.logdim & 0xffff)); // 0 => POT via logdim
  const int32_t n = gfx_tex::tex_imax((int32_t)(w0 >> level), 1);
  const int64_t half = 1 << (VX_TEX_SUBPIXEL_BITS - 1);
  const int64_t xq = (((int64_t)u * n) >> (TEX_FXD_FRAC - VX_TEX_SUBPIXEL_BITS)) - half;
  const int64_t yq = (((int64_t)v * n) >> (TEX_FXD_FRAC - VX_TEX_SUBPIXEL_BITS)) - half;
  fp.i0 = (int32_t)(xq >> VX_TEX_SUBPIXEL_BITS);
  fp.j0 = (int32_t)(yq >> VX_TEX_SUBPIXEL_BITS);
  fp.alpha = (uint32_t)(xq & ((1 << VX_TEX_SUBPIXEL_BITS) - 1));
  fp.beta = (uint32_t)(yq & ((1 << VX_TEX_SUBPIXEL_BITS) - 1));
  return fp;
}

// The colour decode of a cube texel: four float channels, (0,0,0,1) where the
// format has none.
static inline __attribute__((always_inline)) void tex_cube_decode(
    const TexState &s, const void *p, uint32_t sub, uint32_t stride, float t[4]) {
  t[0] = t[1] = t[2] = 0.0f;
  t[3] = 1.0f;
  gfx_tex::TexDecodeFloat4At(s.format, p, sub, stride, t);
}

// One level of a seamless bilinear cube sample, in float: the footprint is taken
// in the selected face's texel space and a tap off the face reads its neighbour.
// The weights are the 8-bit ones every other bilinear sample uses.
static inline __attribute__((always_inline)) void tex_cube_seamless_level(
    const TexState &s, uint32_t layer0, float sc, float tc, float rc, uint32_t level,
    float out[4]) {
  const CubeFootprint fp = tex_cube_footprint(s, sc, tc, rc, level);
  const uint32_t face = fp.face, alpha = fp.alpha, beta = fp.beta;
  const int32_t i0 = fp.i0, j0 = fp.j0;
  float t[4][4];
  for (uint32_t k = 0; k < 4; ++k) {
    tex_cube_texel(s, layer0, face, i0 + (int32_t)(k & 1u), j0 + (int32_t)(k >> 1), level, [&](const void *a, uint32_t sub, uint32_t st, float *c) { tex_cube_decode(s, a, sub, st, c); }, t[k]);
  }
  const uint32_t reduce = tex_reduction(s);
  if (!reduce) {
    gfx_tex::TexFilterLinearF4(t[0], t[1], t[2], t[3], alpha, beta, out);
    return;
  }
  for (uint32_t c = 0; c < 4; ++c) {
    out[c] = t[0][c];
  }
  for (uint32_t k = 1; k < 4; ++k) {
    if (((k & 1u) && alpha == 0) || ((k & 2u) && beta == 0)) {
      continue;
    }
    for (uint32_t c = 0; c < 4; ++c) {
      const bool lo = t[k][c] < out[c];
      out[c] = ((reduce == VX_TEX_REDUCTION_MIN) == lo) ? t[k][c] : out[c];
    }
  }
}

// A seamless bilinear cube sample with its mip blend, in float.
static inline __attribute__((always_inline)) void tex_cube_seamless(
    const TexState &s, uint32_t layer0, float sc, float tc, float rc, uint32_t lod,
    uint32_t filter, float out[4]) {
  if (!(filter & VX_TEX_FILTER_MIP_LINEAR)) {
    tex_cube_seamless_level(s, layer0, sc, tc, rc, lod, out);
    return;
  }
  const uint32_t li = lod >> VX_TEX_LOD_FRAC_BITS;
  const uint32_t lj = (li + 1 < (uint32_t)VX_TEX_LOD_MAX) ? li + 1 : (uint32_t)VX_TEX_LOD_MAX;
  float c0[4], c1[4];
  tex_cube_seamless_level(s, layer0, sc, tc, rc, li, c0);
  tex_cube_seamless_level(s, layer0, sc, tc, rc, lj, c1);
  tex_combine_f4(c0, c1, lod & ((1u << VX_TEX_LOD_FRAC_BITS) - 1), tex_reduction(s), out);
}

// Whether a cube sample takes the seamless path: a bilinear tap on a seamless cube.
static inline __attribute__((always_inline)) bool tex_cube_seamless_bilinear(
    const TexState &s, uint32_t filter) {
  return (s.filter & GFX_SW_TEX_FILTER_SEAMLESS) &&
         (filter & TEX_FILTER_MAGMIN_MASK) == VX_TEX_FILTER_BILINEAR;
}

// A float sample packed to the 8-bit ARGB word the packed samplers return.
static inline __attribute__((always_inline)) uint32_t tex_pack_argb_f4(const float c[4]) {
  auto b = [](float f) {
    f = f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
    return (uint32_t)(f * 255.0f + 0.5f);
  };
  return (b(c[3]) << 24) | (b(c[0]) << 16) | (b(c[1]) << 8) | b(c[2]);
}

// Cube view: pick the face + project, then sample that face's slice (face index
// is the layer). Coordinates are floats (the FS supplies the interpolated
// direction vector).
static inline __attribute__((always_inline)) uint32_t tex_sample_sw_cube(
    const TexState &s, float sc, float tc, float rc, uint32_t lod, uint32_t filter) {
  if (tex_cube_seamless_bilinear(s, filter)) {
    float c[4];
    tex_cube_seamless(s, 0, sc, tc, rc, lod, filter, c);
    return tex_pack_argb_f4(c);
  }
  int32_t u, v;
  uint32_t face = cube_face_uv(sc, tc, rc, &u, &v);
  return tex_sample_sw_layer(s, u, v, lod, face, filter);
}

// Float twin of tex_sample_sw_cube, for a texture whose texels leave [0,1]. It
// picks the face with the same cube_face_uv, so both twins sample the same texels.
static inline __attribute__((always_inline)) void tex_sample_f32_cube(
    const TexState &s, float sc, float tc, float rc, uint32_t lod, uint32_t filter,
    float out[4]) {
  if (tex_cube_seamless_bilinear(s, filter)) {
    tex_cube_seamless(s, 0, sc, tc, rc, lod, filter, out);
    return;
  }
  int32_t u, v;
  uint32_t face = cube_face_uv(sc, tc, rc, &u, &v);
  tex_sample_f32_layer(s, u, v, lod, face, filter, out);
}

// Clamp a cube-array cube index to the resident range [0, s.depth-1] (s.depth is
// the cube count for a cube-array; 0 => unknown, no clamp). Matches the reference
// selectLayer upper clamp; the FS emit already clamps the lower bound to >= 0.
static inline __attribute__((always_inline)) uint32_t cube_array_clamp(
    const TexState& s, uint32_t array_index) {
  return (s.depth && array_index >= s.depth) ? s.depth - 1u : array_index;
}

// samplerCubeArray: `array_index` selects the cube, the (sc,tc,rc) direction the
// face; the 6*N faces stack as slices, so the slice is array_index*6 + face.
static inline __attribute__((always_inline)) uint32_t tex_sample_cube_array_sw(
    const TexState &s, float sc, float tc, float rc, uint32_t array_index,
    uint32_t lod, uint32_t filter) {
  if (tex_cube_seamless_bilinear(s, filter)) {
    float c[4];
    tex_cube_seamless(s, cube_array_clamp(s, array_index) * 6u, sc, tc, rc, lod, filter, c);
    return tex_pack_argb_f4(c);
  }
  int32_t u, v;
  uint32_t face = cube_face_uv(sc, tc, rc, &u, &v);
  return tex_sample_sw_layer(s, u, v, lod,
                             cube_array_clamp(s, array_index) * 6u + face, filter);
}

// Float twin of tex_sample_cube_array_sw, for a texture whose texels leave [0,1].
// It resolves the face and the cube index exactly as the packed twin does.
static inline __attribute__((always_inline)) void tex_sample_f32_cube_array(
    const TexState &s, float sc, float tc, float rc, uint32_t array_index,
    uint32_t lod, uint32_t filter, float out[4]) {
  if (tex_cube_seamless_bilinear(s, filter)) {
    tex_cube_seamless(s, cube_array_clamp(s, array_index) * 6u, sc, tc, rc, lod, filter, out);
    return;
  }
  int32_t u, v;
  uint32_t face = cube_face_uv(sc, tc, rc, &u, &v);
  tex_sample_f32_layer(s, u, v, lod,
                       cube_array_clamp(s, array_index) * 6u + face, filter, out);
}

// One 3D mip level: `w` (S.23 depth coord) selects the slice within level `lod`.
// A linear tap (filter bit0) blends the two bracketing slices by the depth
// fraction; nearest picks the closest slice. The in-slice (u,v) filter is
// `filter`, as for 2D/array. Trilinear (inter-level) is layered on top by
// tex_sample_sw_3d.
// The depth-slice addressing of one 3D mip level, shared by the packed and float
// samplers so the two cannot drift: level `lod` starts at s.mip_off[lod] and holds
// d_l = max(depth>>lod,1) slices, slice z at tex_level_base(s, z, lod).
// The slices are the depth axis's two taps (tex_axis_taps, as for u and v); a
// nearest sample reads only z0.
struct Tex3DSlices {
  uint32_t pitch;
  gfx_tex::TexAxisTaps z;
};

static inline __attribute__((always_inline)) Tex3DSlices tex_3d_slices(
    const TexState &s, int32_t w, uint32_t lod, uint32_t tap) {
  uint32_t depth = s.depth ? s.depth : 1u;
  uint32_t d_l = (uint32_t)gfx_tex::tex_imax((int32_t)(depth >> lod), 1);

  Tex3DSlices sl{};
  sl.pitch = s.row_pitch[lod];
  sl.z = gfx_tex::tex_axis_taps(w, d_l, s.wrap_w, tap == VX_TEX_FILTER_BILINEAR);
  return sl;
}

// `inl`: as for tex_sample_f32_3d_slice.
static inline __attribute__((always_inline)) uint32_t tex_sample_sw_3d_slice(
    const TexState &s, const Tex3DSlices &sl, uint32_t z, bool border,
    int32_t u, int32_t v, uint32_t lod, uint32_t tap, bool inl) {
  if (border) {
    return s.border;
  }
  if (inl) {
    return tex_sample_sw_lod(tex_level_base(s, z, lod), sl.pitch, s.logdim, s.format,
                             tap, s.wrap, u, v, lod, s.width, s.height, s.border,
                             tex_reduction(s), s.sparse.shape);
  }
  return tex_sample_sw_lod_call(tex_level_base(s, z, lod), sl.pitch, s.logdim, s.format,
                                tap, s.wrap, u, v, lod, s.width, s.height, s.border,
                                tex_reduction(s), s.sparse.shape);
}

static inline __attribute__((always_inline)) uint32_t tex_sample_sw_3d_level(
    const TexState &s, int32_t u, int32_t v, int32_t w, uint32_t lod, uint32_t filter,
    bool inl = true) {
  uint32_t tap = filter & TEX_FILTER_MAGMIN_MASK;
  tex_offset_uv(s, filter, lod, &u, &v);
  w = tex_offset_coord(w, tex_filter_offset(filter, 2), s.depth, 0u, lod);
  Tex3DSlices sl = tex_3d_slices(s, w, lod, tap);
  uint32_t c0 = tex_sample_sw_3d_slice(s, sl, sl.z.i0, sl.z.b0, u, v, lod, tap, inl);
  if (tap == 0) {
    return c0;
  }
  uint32_t c1 = tex_sample_sw_3d_slice(s, sl, sl.z.i1, sl.z.b1, u, v, lod, tap, false);
  return tex_combine(c0, c1, sl.z.frac, tex_reduction(s));
}

// `inl`: the one slice of a single-level nearest-slice sample is sampled inline,
// any other through the shared call (see tex_sample_f32_lod_call).
static inline __attribute__((always_inline)) void tex_sample_f32_3d_slice(
    const TexState &s, const Tex3DSlices &sl, uint32_t z, bool border,
    int32_t u, int32_t v, uint32_t lod, uint32_t tap, float out[4], bool inl) {
  if (border) {
    __builtin_memcpy(out, s.border_t, 4 * sizeof(float));
    return;
  }
  if (inl) {
    tex_sample_f32_lod(tex_level_base(s, z, lod), sl.pitch, s.logdim, s.format, tap, s.wrap,
                       u, v, lod, s.width, s.height, s.border_t, out, tex_reduction(s),
                       s.sparse.shape);
    return;
  }
  tex_sample_f32_lod_call(tex_level_base(s, z, lod), sl.pitch, s.logdim, s.format, tap,
                          s.wrap, u, v, lod, s.width, s.height, s.border_t, out,
                          tex_reduction(s), s.sparse.shape);
}

// Float twin of tex_sample_sw_3d_level, for a texture whose texels leave [0,1].
static inline __attribute__((always_inline)) void tex_sample_f32_3d_level(
    const TexState &s, int32_t u, int32_t v, int32_t w, uint32_t lod, uint32_t filter,
    float out[4], bool inl = true) {
  uint32_t tap = filter & TEX_FILTER_MAGMIN_MASK;
  tex_offset_uv(s, filter, lod, &u, &v);
  w = tex_offset_coord(w, tex_filter_offset(filter, 2), s.depth, 0u, lod);
  Tex3DSlices sl = tex_3d_slices(s, w, lod, tap);
  float c0[4];
  tex_sample_f32_3d_slice(s, sl, sl.z.i0, sl.z.b0, u, v, lod, tap, c0, inl);
  if (tap == 0) {
    for (uint32_t c = 0; c < 4; ++c) out[c] = c0[c];
    return;
  }
  float c1[4];
  tex_sample_f32_3d_slice(s, sl, sl.z.i1, sl.z.b1, u, v, lod, tap, c1, false);
  tex_combine_f4(c0, c1, sl.z.frac, tex_reduction(s), out);
}

// 3D view with the full mip resolution. A mip-linear sampler (filter bit1)
// splits the Q(VX_TEX_LOD_FRAC_BITS) `lod` into floor level `li`, `lj=li+1`, and
// blends the two per-level 3D samples by the level fraction -- full trilinear is
// then 2 levels x 2 slices x bilinear. Otherwise `lod` is an integer level and
// this is the single per-level sample (nearest-mip / single-level), unchanged.
static inline __attribute__((always_inline)) uint32_t tex_sample_sw_3d(
    const TexState &s, int32_t u, int32_t v, int32_t w, uint32_t lod, uint32_t filter) {
  if (filter & VX_TEX_FILTER_MIP_LINEAR) {
    uint32_t li = lod >> VX_TEX_LOD_FRAC_BITS;
    uint32_t lj = (li + 1 < (uint32_t)VX_TEX_LOD_MAX) ? li + 1 : (uint32_t)VX_TEX_LOD_MAX;
    uint32_t frac = lod & ((1u << VX_TEX_LOD_FRAC_BITS) - 1);
    uint32_t c0 = tex_sample_sw_3d_level(s, u, v, w, li, filter & ~VX_TEX_FILTER_MIP_LINEAR,
                                         false);
    uint32_t c1 = tex_sample_sw_3d_level(s, u, v, w, lj, filter & ~VX_TEX_FILTER_MIP_LINEAR,
                                         false);
    return tex_combine(c0, c1, frac, tex_reduction(s));
  }
  return tex_sample_sw_3d_level(s, u, v, w, lod, filter);
}

// Float twin of tex_sample_sw_3d: the same slice-then-level blend order, in float.
// A format outside TexFiltersInFloat delegates to the packed sampler and expands the
// result, so it stays bit-identical (see tex_sample_f32_layer).
static inline __attribute__((always_inline)) void tex_sample_f32_3d(
    const TexState& s, int32_t u, int32_t v, int32_t w, uint32_t lod, uint32_t filter,
    float out[4]) {
  if (!gfx_tex::TexFiltersInFloat(s.format)) {
    uint32_t argb = tex_sample_sw_3d(s, u, v, w, lod, filter);
    const float inv255 = 1.0f / 255.0f;
    out[0] = (float)((argb >> 16) & 0xff) * inv255;
    out[1] = (float)((argb >> 8) & 0xff) * inv255;
    out[2] = (float)(argb & 0xff) * inv255;
    out[3] = (float)(argb >> 24) * inv255;
    return;
  }
  if (filter & VX_TEX_FILTER_MIP_LINEAR) {
    uint32_t li = lod >> VX_TEX_LOD_FRAC_BITS;
    uint32_t lj = (li + 1 < (uint32_t)VX_TEX_LOD_MAX) ? li + 1 : (uint32_t)VX_TEX_LOD_MAX;
    uint32_t frac = lod & ((1u << VX_TEX_LOD_FRAC_BITS) - 1);
    float c0[4], c1[4];
    tex_sample_f32_3d_level(s, u, v, w, li, filter & ~VX_TEX_FILTER_MIP_LINEAR, c0, false);
    tex_sample_f32_3d_level(s, u, v, w, lj, filter & ~VX_TEX_FILTER_MIP_LINEAR, c1, false);
    tex_combine_f4(c0, c1, frac, tex_reduction(s), out);
    return;
  }
  tex_sample_f32_3d_level(s, u, v, w, lod, filter, out);
}

// Whether texel (x,y) of `layer` and level `lod` lies inside the view: x and y
// within the level, the layer within the array's layers or the level's 3D
// slices, the level within the view's. *w receives the level's width.
static inline __attribute__((always_inline)) bool tex_fetch_in_view(
    const TexState &s, int32_t x, int32_t y, uint32_t layer, uint32_t lod, uint32_t *w) {
  const uint32_t levels = s.levels ? s.levels : 1u;
  if (lod >= levels || lod > (uint32_t)VX_TEX_LOD_MAX) {
    return false;
  }
  uint32_t log_width  = (uint32_t)gfx_tex::tex_imax((int32_t)(s.logdim & 0xffff) - (int32_t)lod, 0);
  uint32_t log_height = (uint32_t)gfx_tex::tex_imax((int32_t)(s.logdim >> 16) - (int32_t)lod, 0);
  *w = s.width ? (uint32_t)gfx_tex::tex_imax((int32_t)(s.width >> lod), 1) : (1u << log_width);
  uint32_t h = s.height ? (uint32_t)gfx_tex::tex_imax((int32_t)(s.height >> lod), 1) : (1u << log_height);
  const uint32_t depth = s.depth ? s.depth : 1u;
  const uint32_t layers = (s.filter & GFX_SW_TEX_FILTER_3D)
                              ? (uint32_t)gfx_tex::tex_imax((int32_t)(depth >> lod), 1)
                              : depth;
  return (uint32_t)x < *w && (uint32_t)y < h && layer < layers;
}

// What a fetch outside the view decodes, as robust image access asks: zero in
// every channel, alpha included for a format that has it and 1 for one that
// does not. A texel of zeros decodes so in every format but BC1's, whose zero
// block is opaque black; its block of all-3 indices is transparent black.
alignas(16) static const uint8_t kTexZeroTexel[16] = {};
static const uint8_t kTexBc1Transparent[8] = {0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff};

static inline __attribute__((always_inline)) uint64_t tex_fetch_oob(const TexState &s) {
  switch (gfx_tex::TexBlockLinear(s.format)) {
  case VX_TEX_FORMAT_BC1:
  case VX_TEX_FORMAT_BC1A:
    return (uint64_t)(uintptr_t)kTexBc1Transparent;
  default:
    return (uint64_t)(uintptr_t)kTexZeroTexel;
  }
}

// texelFetch addressing: byte address of the texel at integer (x,y) of `layer`
// and `lod`, plus the texel stride. Each level is laid out row-major,
// row_pitch[lod] bytes a row and slice_pitch[lod] bytes a layer. A texel
// outside the view has no address: the fetch decodes tex_fetch_oob's instead.
static inline __attribute__((always_inline)) uint64_t tex_fetch_addr(
    const TexState &s, int32_t x, int32_t y, uint32_t layer, uint32_t lod,
    uint32_t *stride, uint32_t *sub) {
  *stride = gfx_tex::FormatStride(s.format);
  *sub = 0;
  uint32_t w;
  if (!tex_fetch_in_view(s, x, y, layer, lod, &w)) {
    return tex_fetch_oob(s);
  }
  return tex_level_base(s, layer, lod) + gfx_tex::TexTexelOffset(s.format, w, (uint32_t)x, (uint32_t)y, sub, s.row_pitch[lod],
                                                                 s.sparse.shape);
}

// texelFetch: the four channels of the exact texel at (x,y) of integer `lod`, as
// floats in RGBA order -- no wrap, no filter, no mip blend. Floats, not packed
// 8-bit ARGB, because a float-format texture holds values well outside [0,1]; a
// non-float format decodes to the same [0,1] channels the shader unpack would
// produce.
static inline __attribute__((always_inline)) void tex_fetch_f32(
    const TexState& s, int32_t x, int32_t y, uint32_t lod, float out[4]) {
  uint32_t stride, sub;
  uint64_t addr = tex_fetch_addr(s, x, y, 0, lod, &stride, &sub);
  gfx_tex::TexDecodeFloat4At(s.format, (const void *)(uintptr_t)addr, sub, stride, out);
}

// texelFetch for an integer sampler: the four channels of the texel at (x,y) of
// integer `lod`, as the stored integers (sign-extended for a signed format); an
// absent alpha reads 1.
static inline __attribute__((always_inline)) void tex_fetch_i32(
    const TexState& s, int32_t x, int32_t y, uint32_t lod, uint32_t layer,
    int32_t out[4]) {
  uint32_t stride, sub;
  uint64_t addr = tex_fetch_addr(s, x, y, layer, lod, &stride, &sub);
  float lanes[4];
  gfx_tex::TexDecodeFloat4At(s.format, (const void *)(uintptr_t)addr, sub, stride, lanes);
  __builtin_memcpy(out, lanes, sizeof(lanes));
}

// texelFetch on a 2D array: the texel at (x,y) of integer `layer` (slice at
// layer*slice_pitch) and `lod` (see tex_fetch_f32).
static inline __attribute__((always_inline)) void tex_fetch_array_f32(
    const TexState& s, int32_t x, int32_t y, uint32_t layer, uint32_t lod,
    float out[4]) {
  uint32_t stride, sub;
  uint64_t addr = tex_fetch_addr(s, x, y, layer, lod, &stride, &sub);
  gfx_tex::TexDecodeFloat4At(s.format, (const void *)(uintptr_t)addr, sub, stride, out);
}

// The software sampler's fast path, for what robust-access and compute shaders
// mostly sample: a texture of a word format (gfx_tex::TexWordFormat), not
// sparse, fetched, or sampled with a point tap at one level. It computes what
// the general path does -- the same level base, the same axis taps
// (tex_request_axes), the same linear texel offset with the format's
// 4-bytes-a-word stride, the same decode -- in code that makes no call and keeps
// its frame to a few saved registers, where the general sampler's frames (and
// the calls inside it) cost more than the texel: under SIMT each stack word of a
// lone lane takes a cache line. False (nothing written) sends the caller to the
// general path.
//
// tex_fetch_array_f32 / tex_fetch_i32 (whose integers are the same bits).
static inline __attribute__((always_inline)) bool tex_fetch_words(
    const TexState &s, int32_t x, int32_t y, uint32_t layer, uint32_t lod, float out[4]) {
  uint32_t one;
  const uint32_t n = gfx_tex::TexWordFormat(s.format, &one);
  if (n == 0 || s.sparse.shape) {
    return false;
  }
  uint32_t w;
  const void *p = kTexZeroTexel;
  if (tex_fetch_in_view(s, x, y, layer, lod, &w)) {
    p = (const void *)(uintptr_t)(tex_level_base(s, layer, lod) + gfx_tex::TexLinearTexelOffset(4u * n, w, (uint32_t)x, (uint32_t)y,
                                                                                                s.row_pitch[lod]));
  }
  gfx_tex::TexDecodeWords4(s.format, p, out);
  return true;
}

// The point tap at (u, v) of slice `layer` (array layer or 3D slice) of level
// `lod`, for a word format of `n` words: tex_sample_f32_lod's single tap.
static inline __attribute__((always_inline)) void tex_sample_words_tap(
    const TexState &s, int32_t u, int32_t v, uint32_t layer, uint32_t lod, uint32_t n,
    float out[4]) {
  const gfx_tex::TexRequestAxes ax =
      gfx_tex::tex_request_axes(s.logdim, s.wrap, u, v, lod, s.width, s.height, false);
  if (ax.u.b0 || ax.v.b0) {
    __builtin_memcpy(out, s.border_t, 4 * sizeof(float));
    return;
  }
  const uint64_t addr = tex_level_base(s, layer, lod) + gfx_tex::TexLinearTexelOffset(4u * n, ax.width, ax.u.i0, ax.v.i0,
                                                                                      s.row_pitch[lod]);
  gfx_tex::TexDecodeWords4(s.format, (const void *)(uintptr_t)addr, out);
}

// The word formats of the fast path that a point sample at one level takes: the
// word count, or 0 when the general path must run.
static inline __attribute__((always_inline)) uint32_t tex_sample_words_n(
    const TexState &s, uint32_t filter) {
  uint32_t one;
  const uint32_t n = gfx_tex::TexWordFormat(s.format, &one);
  if (s.sparse.shape || (filter & (VX_TEX_FILTER_MIP_LINEAR | TEX_FILTER_MAGMIN_MASK)) != VX_TEX_FILTER_POINT) {
    return 0;
  }
  return n;
}

// tex_sample_f32_array (and tex_sample_f32_layer at layer 0, which the clamp
// keeps), point-sampled at one level. Every word format filters in float, so
// this is the general path's float branch with one tap.
static inline __attribute__((always_inline)) bool tex_sample_words(
    const TexState &s, int32_t u, int32_t v, uint32_t layer, uint32_t lod, uint32_t filter,
    float out[4]) {
  const uint32_t n = tex_sample_words_n(s, filter);
  if (n == 0) {
    return false;
  }
  layer = array_layer_clamp(s, layer);
  tex_offset_uv(s, filter, lod, &u, &v);
  tex_sample_words_tap(s, u, v, layer, lod, n, out);
  return true;
}

// tex_sample_f32_3d, point-sampled at one level: tex_sample_f32_3d_level with
// the one slice of a point tap.
static inline __attribute__((always_inline)) bool tex_sample_words_3d(
    const TexState &s, int32_t u, int32_t v, int32_t w, uint32_t lod, uint32_t filter,
    float out[4]) {
  const uint32_t n = tex_sample_words_n(s, filter);
  if (n == 0) {
    return false;
  }
  tex_offset_uv(s, filter, lod, &u, &v);
  w = tex_offset_coord(w, tex_filter_offset(filter, 2), s.depth, 0u, lod);
  const Tex3DSlices sl = tex_3d_slices(s, w, lod, VX_TEX_FILTER_POINT);
  if (sl.z.b0) {
    __builtin_memcpy(out, s.border_t, 4 * sizeof(float));
    return true;
  }
  tex_sample_words_tap(s, u, v, sl.z.i0, lod, n, out);
  return true;
}

// textureGather: channel `comp` of the 2x2 texel footprint at (u,v) of the base
// level, unfiltered, packed in GL gather order {(i0,j1),(i1,j1),(i1,j0),(i0,j0)} as
// bytes x | y<<8 | z<<16 | w<<24. The footprint is the bilinear tap footprint, so
// reuse tex_compute_request (BILINEAR taps + wrap); gather order maps to taps
// {2,3,1,0} (tap order is (u-,v-),(u+,v-),(u-,v+),(u+,v+)). A tap outside a
// border-wrapped texture takes the border colour's channel, as the TEX unit's does.
// `layer` selects the slice for an array view and is 0 for a plain 2D one.
static inline __attribute__((always_inline)) uint32_t tex_gather_sw(
    const TexState& s, int32_t u, int32_t v, uint32_t comp, uint32_t layer = 0) {
  // Apply the view's component swizzle: the requested output component maps to a
  // source channel (0..3 = R,G,B,A) or a constant (4 = 0, 5 = 1). Identity
  // (r|g<<3|b<<6|a<<9 = X,Y,Z,W) reproduces the un-swizzled channel select.
  uint32_t map = (s.swizzle >> ((comp & 3) * 3)) & 0x7u;
  if (map == 4u) {
    return 0x00000000u;   // PIPE_SWIZZLE_0 -> all four taps 0
  }
  if (map == 5u) {
    return 0xffffffffu;   // PIPE_SWIZZLE_1 -> all four taps 255
  }
  gfx_tex::TexelRequest req = gfx_tex::tex_compute_request(
      tex_level_base(s, array_layer_clamp(s, layer), 0), s.logdim, s.format,
      VX_TEX_FILTER_BILINEAR, s.wrap, u, v, 0,
      s.width, s.height, 0, s.row_pitch[0], s.sparse.shape);
  const uint32_t argb_shift[4] = { 16, 8, 0, 24 };   // R,G,B,A within ARGB8888
  const uint32_t order[4]      = { 2, 3, 1, 0 };      // GL gather order over the taps
  uint32_t sh = argb_shift[map & 3];
  uint32_t packed = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t t = order[i] ^ req.flip;
    uint32_t argb = ((req.border_mask >> t) & 1u)
                        ? s.border
                        : gfx_tex::TexDecodeArgb8At(s.format, (const void *)(uintptr_t)req.addr[t],
                                                    req.sub[t], req.stride);
    packed |= ((argb >> sh) & 0xffu) << (i * 8);
  }
  return packed;
}

// textureGather at full precision: channel `comp` of the 2x2 footprint, the same
// taps and GL order as tex_gather_sw, each tap decoded by TexDecodeFloat4 -- float
// bits for a float or normalized format, the stored integer for an integer one.
// A constant swizzle arm gives 0 or `one_bits`, the caller's encoding of 1; a
// border tap gives the border colour's channel in the format's type.
static inline __attribute__((always_inline)) void tex_gather_f32(
    const TexState &s, int32_t u, int32_t v, uint32_t comp, uint32_t layer,
    uint32_t one_bits, uint32_t out[4]) {
  uint32_t map = (s.swizzle >> ((comp & 3) * 3)) & 0x7u;
  if (map >= 4u) {
    const uint32_t c = (map == 5u) ? one_bits : 0u;
    out[0] = out[1] = out[2] = out[3] = c;
    return;
  }
  gfx_tex::TexelRequest req = gfx_tex::tex_compute_request(
      tex_level_base(s, array_layer_clamp(s, layer), 0), s.logdim, s.format,
      VX_TEX_FILTER_BILINEAR, s.wrap, u, v, 0,
      s.width, s.height, 0, s.row_pitch[0], s.sparse.shape);
  const uint32_t order[4] = {2, 3, 1, 0};
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t t = order[i] ^ req.flip;
    if ((req.border_mask >> t) & 1u) {
      out[i] = s.border_t[map];
      continue;
    }
    float lanes[4];
    gfx_tex::TexDecodeFloat4At(s.format, (const void *)(uintptr_t)req.addr[t],
                               req.sub[t], req.stride, lanes);
    __builtin_memcpy(&out[i], &lanes[map], 4);
  }
}

// Cube textureGather: the face the direction selects, the footprint taken from
// that face's slice (cube `array_index` of a cube array) and clamped at its
// edges, as a cube's addressing is.
static inline __attribute__((always_inline)) void tex_gather_cube_f32(
    const TexState &s, float sc, float tc, float rc, uint32_t array_index, uint32_t comp,
    uint32_t one_bits, uint32_t out[4]) {
  const uint32_t map = (s.swizzle >> ((comp & 3) * 3)) & 0x7u;
  if (map >= 4u) {
    const uint32_t c = (map == 5u) ? one_bits : 0u;
    out[0] = out[1] = out[2] = out[3] = c;
    return;
  }
  if (!(s.filter & GFX_SW_TEX_FILTER_SEAMLESS)) {
    int32_t u, v;
    const uint32_t face = cube_face_uv(sc, tc, rc, &u, &v);
    TexState cs = s;
    cs.wrap = (VX_TEX_WRAP_CLAMP << 16) | VX_TEX_WRAP_CLAMP;
    cs.depth = 0;
    tex_gather_f32(cs, u, v, comp, cube_array_clamp(s, array_index) * 6u + face, one_bits, out);
    return;
  }
  const CubeFootprint fp = tex_cube_footprint(s, sc, tc, rc, 0);
  const uint32_t layer0 = cube_array_clamp(s, array_index) * 6u;
  // GL gather order: (i0,j1), (i1,j1), (i1,j0), (i0,j0)
  const int32_t di[4] = {0, 1, 1, 0}, dj[4] = {1, 1, 0, 0};
  for (uint32_t k = 0; k < 4; ++k) {
    float t[4];
    tex_cube_texel(s, layer0, fp.face, fp.i0 + di[k], fp.j0 + dj[k], 0, [&](const void *a, uint32_t sub, uint32_t st, float *c) { tex_cube_decode(s, a, sub, st, c); }, t);
    __builtin_memcpy(&out[k], &t[map], 4);
  }
}

// Whether the texel at integer (x, y) of slice or layer z of `level` lies on a
// bound tile: the bitmap bit of its byte offset in the resource.
static inline __attribute__((always_inline)) bool tex_page_resident(
    const TexState &s, uint32_t x, uint32_t y, uint32_t z, uint32_t level) {
  const uint32_t w = (uint32_t)gfx_tex::tex_imax((int32_t)(s.width >> level), 1);
  uint32_t sub;
  const uint64_t addr = tex_level_base(s, z, level) + gfx_tex::TexTexelOffset(s.format, w, x, y, &sub, s.row_pitch[level],
                                                                              s.sparse.shape);
  return gfx_sparse_resident(s.sparse.bitmap, s.sparse.view_base + (uint32_t)(addr - s.base));
}

// The sparse residency code of a sample: nonzero when every texel the sample reads
// lies on a bound page, on every level it reads. The footprint is the sample's own:
// the same taps and wrap as tex_compute_request, a border tap reading no memory.
// (u, v) and, for 3D, w are S.23 coordinates, or texel coordinates for a fetch
// (`fetch`); `z` is the array layer otherwise.
static inline __attribute__((always_inline)) uint32_t tex_residency(
    const TexState &s, int32_t u, int32_t v, int32_t w, uint32_t z, uint32_t lod,
    uint32_t filter, bool is3d, bool fetch) {
  if (!s.sparse.bitmap) {
    return 1u;
  }
  // A fetch outside the view reads no memory, so no page of it can be missing.
  uint32_t wv;
  if (fetch && !tex_fetch_in_view(s, u, v, is3d ? (uint32_t)w : z, lod, &wv)) {
    return 1u;
  }
  uint32_t lv[2] = {lod, lod};
  if (!fetch && (filter & VX_TEX_FILTER_MIP_LINEAR)) {
    lv[0] = lod >> VX_TEX_LOD_FRAC_BITS;
    lv[1] = (lod & ((1u << VX_TEX_LOD_FRAC_BITS) - 1u)) ? lv[0] + 1u : lv[0];
  }
  const uint32_t last = s.levels ? s.levels - 1u : 0u;
  const bool linear = !fetch && (filter & TEX_FILTER_MAGMIN_MASK) == VX_TEX_FILTER_BILINEAR;
  for (uint32_t k = 0; k < 2; ++k) {
    const uint32_t l = lv[k] < last ? lv[k] : last;
    const uint32_t wl = (uint32_t)gfx_tex::tex_imax((int32_t)(s.width >> l), 1);
    const uint32_t hl = (uint32_t)gfx_tex::tex_imax((int32_t)(s.height >> l), 1);
    const uint32_t dl = (uint32_t)gfx_tex::tex_imax((int32_t)(s.depth >> l), 1);
    gfx_tex::TexAxisTaps tx, ty, tz;
    if (fetch) {
      auto texel = [](int32_t c, uint32_t n) {
        gfx_tex::TexAxisTaps t{};
        t.i0 = t.i1 = (uint32_t)(c < 0 ? 0 : (c >= (int32_t)n ? (int32_t)n - 1 : c));
        return t;
      };
      tx = texel(u, wl);
      ty = texel(v, hl);
      tz = texel(is3d ? w : 0, dl);
    } else {
      tx = gfx_tex::tex_axis_taps(u, wl, s.wrap & 0xffffu, linear);
      ty = gfx_tex::tex_axis_taps(v, hl, s.wrap >> 16, linear);
      tz = gfx_tex::tex_axis_taps(w, dl, s.wrap_w, linear);
    }
    const uint32_t xs[2] = {tx.i0, tx.i1}, ys[2] = {ty.i0, ty.i1}, zs[2] = {tz.i0, tz.i1};
    const bool bx[2] = {tx.b0, tx.b1}, by[2] = {ty.b0, ty.b1}, bz[2] = {tz.b0, tz.b1};
    const uint32_t nx = linear ? 2u : 1u, nz = (linear && is3d) ? 2u : 1u;
    for (uint32_t iz = 0; iz < nz; ++iz) {
      for (uint32_t iy = 0; iy < nx; ++iy) {
        for (uint32_t ix = 0; ix < nx; ++ix) {
          if (bx[ix] || by[iy] || (is3d && bz[iz])) {
            continue;
          }
          const uint32_t zz = is3d ? zs[iz] : z;
          if (!tex_page_resident(s, xs[ix], ys[iy], zz, l)) {
            return 0u;
          }
        }
      }
    }
  }
  return 1u;
}

// One depth tap of a shadow sample at `p`: 1 when `ref <compare_func> texel`
// holds, else 0, by the exact compare the TEX unit's compare stage makes
// (gfx_tex::TexDepthCompare).
static inline __attribute__((always_inline)) float shadow_tap(
    const TexState &s, uint32_t ref_bits, const void *p) {
  uint32_t word = 0;
  const uint32_t n = gfx_tex::FormatStride(s.format);
  __builtin_memcpy(&word, p, n < 4 ? n : 4);
  return gfx_tex::TexDepthCompare(s.compare_func, ref_bits,
                                  gfx_tex::TexDepthFromWord(s.format, word))
             ? 1.0f
             : 0.0f;
}

// sampler2DShadow: sample the depth texture at (u,v), compare each tap against
// `ref` with s.compare_func, and return the result as a float in [0,1]. A point
// (mag=POINT) sampler compares one texel (0/1); a bilinear (mag=BILINEAR)
// sampler does PCF — the four 2x2 taps' 0/1 results bilinearly blended by the
// footprint's alpha/beta fractions. Base level only (non-mipmapped). Returns the
// float bit-pattern so the C ABI stays uint32_t like the other samplers.
// Depth compare at one mip `level`: point (1 tap) or PCF (2x2 taps blended by the
// footprint alpha/beta) of array slice (or cube face) `layer`.
static inline __attribute__((always_inline)) float tex_shadow_level(
    const TexState &s, int32_t u, int32_t v, uint32_t ref_bits, uint32_t filter,
    uint32_t layer, uint32_t level) {
  bool pcf = (filter & TEX_FILTER_MAGMIN_MASK) == VX_TEX_FILTER_BILINEAR;
  tex_offset_uv(s, filter, level, &u, &v);
  gfx_tex::TexelRequest req = gfx_tex::tex_compute_request(
      tex_level_base(s, layer, level), s.logdim, s.format,
      pcf ? VX_TEX_FILTER_BILINEAR : VX_TEX_FILTER_POINT,
      s.wrap, u, v, level, s.width, s.height, s.border_t[0], s.row_pitch[level],
      s.sparse.shape);
  // The TEX unit's compare stage (vx_tex_cmp) computes the same Q16 result.
  uint32_t texels[4] = {};
  const uint32_t n = req.stride < 4 ? req.stride : 4;
  for (uint32_t i = 0; i < (pcf ? 4u : 1u); ++i) {
    __builtin_memcpy(&texels[i], (const void *)(uintptr_t)req.addr[i], n);
  }
  return (float)gfx_tex::tex_apply_compare(req, texels, s.compare_func, ref_bits) * (1.0f / 65536.0f);
}

// `lod` selects the mip level (mip-nearest = integer level; mip-linear = Q(LOD_FRAC)
// blend of the two bracketing levels), mirroring tex_sample_sw_layer. layer=0,lod=0
// is the base-level 2D shadow.
static inline __attribute__((always_inline)) uint32_t tex_shadow_sw(
    const TexState &s, int32_t u, int32_t v, uint32_t ref_bits, uint32_t filter,
    uint32_t layer = 0, uint32_t lod = 0) {
  float result;
  if (filter & VX_TEX_FILTER_MIP_LINEAR) {
    uint32_t li = lod >> VX_TEX_LOD_FRAC_BITS;
    uint32_t lj = (li + 1 < (uint32_t)VX_TEX_LOD_MAX) ? li + 1 : (uint32_t)VX_TEX_LOD_MAX;
    float frac = (float)(lod & ((1u << VX_TEX_LOD_FRAC_BITS) - 1))
               * (1.0f / (float)(1u << VX_TEX_LOD_FRAC_BITS));
    float r0 = tex_shadow_level(s, u, v, ref_bits, filter, layer, li);
    float r1 = tex_shadow_level(s, u, v, ref_bits, filter, layer, lj);
    result = r0 * (1.0f - frac) + r1 * frac;
  } else {
    result = tex_shadow_level(s, u, v, ref_bits, filter, layer, lod);
  }
  uint32_t out; __builtin_memcpy(&out, &result, 4);
  return out;
}

// samplerCubeShadow: pick the cube face + project (cube_face_uv), then compare
// against `ref_bits` at that face's slice (face index is the layer, as for the
// colour cube path).
static inline __attribute__((always_inline)) uint32_t tex_shadow_cube_sw(
    const TexState& s, float sc, float tc, float rc, uint32_t ref_bits,
    uint32_t filter, uint32_t lod = 0) {
  int32_t u, v;
  uint32_t face = cube_face_uv(sc, tc, rc, &u, &v);
  return tex_shadow_sw(s, u, v, ref_bits, filter, face, lod);
}

// samplerCubeArrayShadow: array_index selects the cube, (sc,tc,rc) the face;
// compare against ref at slice array_index*6 + face.
static inline __attribute__((always_inline)) uint32_t tex_shadow_cube_array_sw(
    const TexState& s, float sc, float tc, float rc, uint32_t array_index,
    uint32_t ref_bits, uint32_t filter, uint32_t lod = 0) {
  int32_t u, v;
  uint32_t face = cube_face_uv(sc, tc, rc, &u, &v);
  return tex_shadow_sw(s, u, v, ref_bits, filter,
                       cube_array_clamp(s, array_index) * 6u + face, lod);
}

// textureGatherCmp: compare each of the 2x2 depth taps at (u,v) against `ref_bits`
// with s.compare_func, packing the 0/1 result (0xff pass / 0x00 fail) per tap in
// GL gather order {2,3,1,0} (same footprint + order as tex_gather_sw). The FS
// unpacks /255 -> 0.0/1.0, the same unpack the colour gather uses.
static inline __attribute__((always_inline)) uint32_t tex_gather_cmp_sw(
    const TexState &s, int32_t u, int32_t v, uint32_t ref_bits, uint32_t layer = 0) {
  // Array shadow gather: the layer selects the slice; s.depth bounds it.
  uint32_t ly = (s.depth && layer >= s.depth) ? s.depth - 1u : layer;
  gfx_tex::TexelRequest req = gfx_tex::tex_compute_request(
      tex_level_base(s, ly, 0), s.logdim, s.format,
      VX_TEX_FILTER_BILINEAR, s.wrap, u, v, 0,
      s.width, s.height, s.border_t[0], s.row_pitch[0], s.sparse.shape);
  const uint32_t order[4] = { 2, 3, 1, 0 };
  uint32_t packed = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t t = order[i] ^ req.flip;
    uint32_t word = 0;
    __builtin_memcpy(&word, (const void *)(uintptr_t)req.addr[t],
                     req.stride < 4 ? req.stride : 4);
    const uint32_t p = gfx_tex::tex_compare_tap(req, t, word, s.compare_func, ref_bits);
    packed |= (p ? 0xffu : 0x00u) << (i * 8);
  }
  return packed;
}

// Cube textureGatherCmp: the footprint of the face the direction selects, in
// cube `array_index`, a tap off the face reading its neighbour (as
// tex_gather_cube_f32), each compared against the reference.
static inline __attribute__((always_inline)) uint32_t tex_gather_cmp_cube_sw(
    const TexState &s, float sc, float tc, float rc, uint32_t array_index,
    uint32_t ref_bits) {
  if (!(s.filter & GFX_SW_TEX_FILTER_SEAMLESS)) {
    int32_t u, v;
    const uint32_t face = cube_face_uv(sc, tc, rc, &u, &v);
    TexState cs = s;
    cs.wrap = (VX_TEX_WRAP_CLAMP << 16) | VX_TEX_WRAP_CLAMP;
    cs.depth = 0;
    return tex_gather_cmp_sw(cs, u, v, ref_bits, cube_array_clamp(s, array_index) * 6u + face);
  }
  const CubeFootprint fp = tex_cube_footprint(s, sc, tc, rc, 0);
  const uint32_t layer0 = cube_array_clamp(s, array_index) * 6u;
  const int32_t di[4] = {0, 1, 1, 0}, dj[4] = {1, 1, 0, 0};
  uint32_t packed = 0;
  for (uint32_t k = 0; k < 4; ++k) {
    float t[4];
    tex_cube_texel(s, layer0, fp.face, fp.i0 + di[k], fp.j0 + dj[k], 0, [&](const void *a, uint32_t, uint32_t, float *c) { c[0] = shadow_tap(s, ref_bits, a); }, t);
    packed |= (t[0] != 0.0f ? 0xffu : 0x00u) << (k * 8);
  }
  return packed;
}

// libgfx_sw build contract: om_fragment's full depth+blend+ROP merge (below)
// inflates the fragment kernel past the Vortex divergence pass's default 100-BB
// guard. If the guard trips, the pass silently skips StructurizeCFG + split/join
// and miscompiles the kernel (unselectable uniform markers, unmasked divergent
// control flow). The fix is a *build* flag (-mllvm -vortex-divergence-max-bbs),
// not a source change, so it can't be enforced in the header alone — encapsulate
// it in sw/gfx/libgfx_sw.mk, which raises the guard AND defines
// GFX_SW_DIVERGENCE_OK. Fail loudly here if a DEVICE kernel pulls in om_fragment
// without it, rather than miscompiling silently. (Host builds — the FF model and
// the gfx_msaa parity test — compile the merge normally; there is no divergence
// pass on the host, so no flag is required there.)
#if defined(__VORTEX__) && !defined(GFX_SW_DIVERGENCE_OK)
#error "gfx_sw.h om_fragment needs the divergence-bbs build flag: include sw/gfx/libgfx_sw.mk and add $(LIBGFX_SW_VX_CFLAGS) to the kernel VX_CFLAGS"
#endif
// Software output-merger for one fragment: the LSU-based
// equivalent of vx_om(). Reads dst depth/stencil + color from resident memory,
// runs the test + blend, applies the write-masks, and writes back — mirroring
// the FF OM compute+write sequence exactly. Caller supplies the same
// (x, y, face, src_color, src_depth) it would pass to vx_om.
//
// NOTE: like a single OM lane this is a non-atomic read-modify-write; it is
// correct when each pixel is touched once (no concurrent same-pixel fragments).
// Per-pixel ordering/atomicity for overlapping fragments is the determinism
// open item, handled with the SW path's tile
// serialization / MSAA work.
//
// TOOLCHAIN NOTE: inline this whole merge into the fragment kernel
// (always_inline) and build the kernel with -mllvm -vortex-divergence-max-bbs=N
// (N large enough to cover the kernel). The full depth+blend+ROP merge inflates
// the kernel past the Vortex divergence pass's default 100-BB guard; if the
// guard trips, the pass skips StructurizeCFG + split/join, leaving the kernel's
// uniform OM-state reads as unselectable llvm.riscv.vx.uniform markers and its
// divergent control flow unmasked. With the guard raised the kernel is processed
// normally and the merge is bit-exact vs the FF OM unit (validated, all configs).
static inline __attribute__((always_inline)) uint32_t om_fragment(const om_state_t &s, uint32_t x, uint32_t y,
                                                                  uint32_t face, uint32_t src_color, uint32_t src_depth,
                                                                  uint32_t src_sref = 0) {
  return om_sample_rmw(s, msaa_depth_addr(s, x, y, 0), msaa_color_addr(s, x, y, 0), face,
                       src_color, src_depth, src_sref)
             ? 1u
             : 0u;
}

// Per-sample MSAA output-merge for one fragment into the om_state_t's packed
// attachment, every sample at one depth: run the OM merge at each covered
// sample's storage slot. `samples` is the sample count (1/2/4), `sample_mask` the
// per-pixel coverage from rast_sample_mask (bit k = sample k covered). Each
// covered sample gets its own depth-test + blend + ROP against its own
// per-sample depth/color slot -- equivalent to S independent OM lanes for this
// pixel. The fragment kernel merges through om_fragment_ms, which takes a depth
// per sample and any attachment set.
static inline __attribute__((always_inline)) void om_fragment_msaa(
    const om_state_t &s, uint32_t samples, uint32_t x, uint32_t y, uint32_t face,
    uint32_t sample_mask, uint32_t src_color, uint32_t src_depth, uint32_t src_sref = 0) {
  for (uint32_t k = 0; k < samples; ++k) {
    if (!((sample_mask >> k) & 1u)) continue;
    om_sample_rmw(s, msaa_depth_addr(s, x, y, k),
                  msaa_color_addr(s, x, y, k), face, src_color, src_depth, src_sref);
  }
}

// Early fragment tests: the depth/stencil test and write of the samples in
// `sample_mask`, ahead of the shader. Returns the samples that passed, which are
// the ones the shader then runs for and the merge after it writes.
static inline __attribute__((always_inline)) uint32_t ds_early(
    const om_state_t &s, uint32_t samples, uint32_t x, uint32_t y, uint32_t face,
    uint32_t sample_mask, const uint32_t *src_depth) {
  uint32_t passed = 0;
  for (uint32_t k = 0; k < samples; ++k) {
    if (((sample_mask >> k) & 1u) && ds_rmw(s, msaa_depth_addr(s, x, y, k), face, src_depth[k])) {
      passed |= 1u << k;
    }
  }
  return passed;
}

// ── Multiple render targets ──────────────────────────────────────────────────
// The depth/stencil test is shared across all colour attachments (single depth
// buffer), so MRT keeps om_state_t as the depth/stencil + shared framebuffer
// geometry and adds a per-attachment colour descriptor. Vulkan requires
// maxColorAttachments >= 4.

// One colour attachment's blend/write configuration (mirror of the per-RT slice
// of the OM blend DCRs). Depth/stencil is not here — it is shared in om_state_t.
struct om_color_t {
  uint64_t cbuf_base;                  // attachment byte base
  uint32_t cbuf_pitch;                 // attachment row stride (bytes)
  uint32_t blend_mode_rgb, blend_mode_a;
  uint32_t blend_src_rgb, blend_src_a, blend_dst_rgb, blend_dst_a;
  uint32_t blend_const, logic_op;
  uint32_t cbuf_writemask4;            // 4-bit per-channel enable (as programmed)
  uint32_t color_format;               // VX_OM_COLOR_FORMAT_* (0 = A8R8G8B8)
  // resolved by resolve_om_color()
  uint32_t blend_enabled;
  uint32_t cbuf_writemask;             // expanded 32-bit byte mask
  uint32_t color_read, color_write;
  uint32_t blend_constf[4];          // float bits, RGBA
  uint32_t cbuf_sample_stride;       // bytes between its sample planes
  uint32_t cbuf_layer_stride;        // bytes between its layers (om_row_offset)
  uint32_t cbuf_tiles, cbuf_tiles_w; // a tiled sparse attachment (om_pixel_offset)
};

// Sample `sample` of attachment `c` at pixel (x, y), y as om_row_offset reads it.
static inline __attribute__((always_inline)) uintptr_t om_color_addr(
    const om_color_t &c, uint32_t x, uint32_t y, uint32_t sample) {
  return (uintptr_t)(c.cbuf_base + (uint64_t)sample * c.cbuf_sample_stride + om_pixel_offset(x, y, om_color_bpp(c.color_format), c.cbuf_pitch, c.cbuf_layer_stride, c.cbuf_tiles, c.cbuf_tiles_w));
}

// Derive a colour attachment's enable flags + expanded mask exactly as
// resolve_om_state() does for the single-RT fields.
static inline __attribute__((always_inline)) void resolve_om_color(om_color_t& c) {
  c.blend_enabled = !((c.blend_mode_rgb == VX_OM_BLEND_MODE_ADD)
                   && (c.blend_mode_a   == VX_OM_BLEND_MODE_ADD)
                   && (c.blend_src_rgb  == VX_OM_BLEND_FUNC_ONE)
                   && (c.blend_src_a    == VX_OM_BLEND_FUNC_ONE)
                   && (c.blend_dst_rgb  == VX_OM_BLEND_FUNC_ZERO)
                   && (c.blend_dst_a    == VX_OM_BLEND_FUNC_ZERO));
  uint32_t m4 = c.cbuf_writemask4 & 0xf;
  c.cbuf_writemask = (((m4 >> 0) & 1) * 0x000000ff) | (((m4 >> 1) & 1) * 0x0000ff00)
                   | (((m4 >> 2) & 1) * 0x00ff0000) | (((m4 >> 3) & 1) * 0xff000000);
  c.color_read  = (m4 != 0xf);
  c.color_write = (m4 != 0x0);
}

// Blend for an explicit per-attachment colour descriptor (the MRT twin of
// blend(); both go through the same free DoBlendFunc/DoBlendMode ops so an
// attachment's result matches the single-RT path bit-for-bit).
static inline __attribute__((always_inline)) uint32_t blend_rt(const om_color_t &c, uint32_t src_color, uint32_t dst_color,
                                                               uint32_t src1_color = 0) {
  ColorARGB src(src_color), dst(dst_color), cst(c.blend_const), src1(src1_color);
  ColorARGB s_rgb = DoBlendFunc(c.blend_src_rgb, src, dst, cst, src1);
  ColorARGB s_a = DoBlendFunc(c.blend_src_a, src, dst, cst, src1);
  ColorARGB d_rgb = DoBlendFunc(c.blend_dst_rgb, src, dst, cst, src1);
  ColorARGB d_a = DoBlendFunc(c.blend_dst_a, src, dst, cst, src1);
  ColorARGB rgb = DoBlendMode(c.blend_mode_rgb, c.logic_op, src, dst, s_rgb, d_rgb);
  ColorARGB a   = DoBlendMode(c.blend_mode_a,   c.logic_op, src, dst, s_a,   d_a);
  return ColorARGB(a.a, rgb.r, rgb.g, rgb.b).value;
}

// Software output-merger for one fragment writing N colour attachments: the
// depth/stencil test + write-back runs ONCE against the shared z-buffer, then
// each attachment k does its own blend + colour write of src_colors[k] at its
// own base/pitch (matching a real MRT OM: one depth op, N colour ops). Bit-
// identical to N single-RT om_fragment calls that share one depth result.
static inline __attribute__((always_inline)) uint32_t om_fragment_mrt(
    const om_state_t &s, const om_color_t *colors, uint32_t num_color,
    uint32_t x, uint32_t y, uint32_t face,
    const uint32_t *src_colors, uint32_t src_depth, uint32_t src_sref = 0) {
  // clamp the attachment count to the hardware bound so a stale/short
  // colors[] or an over-large num_color can never read past colors[]/src_colors[].
  if (num_color > VX_OM_MAX_RT) num_color = VX_OM_MAX_RT;
  if (!ds_rmw(s, msaa_depth_addr(s, x, y, 0), face, src_depth, src_sref)) {
    return 0;
  }

  for (uint32_t k = 0; k < num_color; ++k) {
    const om_color_t& c = colors[k];
    if (!c.color_write) continue;
    uint32_t cbpp = om_color_bpp(c.color_format);
    uintptr_t c_addr = om_color_addr(c, x, y, 0);
    bool need_c_read = c.color_read || c.blend_enabled;
    uint32_t dst_raw = need_c_read ? om_load(c_addr, cbpp) : 0;
    uint32_t dst_color = om_decode_color(c.color_format, dst_raw);
    uint32_t blended = c.blend_enabled ? blend_rt(c, src_colors[k], dst_color) : src_colors[k];
    om_store(c_addr, cbpp, om_merge_color(c.color_format, dst_raw, dst_color, blended, c.cbuf_writemask));
  }
  return 1;
}

// ── Wide-format merge ────────────────────────────────────────────────────────

static inline __attribute__((always_inline)) float om_bits_f(uint32_t v) {
  float f;
  __builtin_memcpy(&f, &v, 4);
  return f;
}
static inline __attribute__((always_inline)) uint32_t om_f_bits(float f) {
  uint32_t v;
  __builtin_memcpy(&v, &f, 4);
  return v;
}
static inline __attribute__((always_inline)) float om_clamp01(float f) {
#if defined(__VORTEX__)
  // The same value as below as two instructions and no branch: RISC-V fmax
  // takes the number over a NaN and orders -0 below +0, so a NaN and every
  // f <= 0 come out +0. As selects the clamp is a branch per lane-varying value,
  // which the divergence pass brackets with a split and a join.
  return __builtin_fminf(__builtin_fmaxf(f, 0.0f), 1.0f);
#else
  return (f > 0.0f) ? ((f < 1.0f) ? f : 1.0f) : 0.0f; // NaN -> 0
#endif
}
static inline __attribute__((always_inline)) float om_clamp_snorm(float f) {
  return f < -1.0f ? -1.0f : (f > 1.0f ? 1.0f : f);
}

// float -> IEEE half, round to nearest even.
#if defined(__VORTEX__)
// On the device the same half as the branching form below, without a branch on
// the lane's value (each one a split/join under SIMT): the cases are integer
// selects, a normal number rounds in integer arithmetic (add 0xfff and the
// mantissa's low kept bit, then truncate), and a subnormal one rounds in the
// FPU, whose round-to-nearest-even add of 0.5 leaves the half's mantissa in the
// low bits. NaN keeps its sign and becomes the quiet 0x7e00; at or past 65536 a
// number is infinity, and the normal rounding carries [65520, 65536) there too.
static inline __attribute__((always_inline)) uint32_t om_float_to_half(float f) {
  const uint32_t x = om_f_bits(f);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t a = x & 0x7fffffffu;
  // subnormal half (|f| < 2^-14): the FPU rounds |f| + 0.5 at 2^-24
  const uint32_t sub = om_f_bits(om_bits_f(a) + 0.5f) - 0x3f000000u;
  // normal half
  const uint32_t nrm = (a + 0xc8000fffu + ((a >> 13) & 1u)) >> 13;
  uint32_t h = (a < 0x38800000u) ? sub : nrm;
  h = (a >= 0x47800000u) ? ((a > 0x7f800000u) ? 0x7e00u : 0x7c00u) : h;
  return sign | h;
}
#else
static inline __attribute__((always_inline)) uint32_t om_float_to_half(float f) {
  uint32_t x = om_f_bits(f);
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t exp = (x >> 23) & 0xffu;
  uint32_t man = x & 0x7fffffu;
  if (exp == 0xffu) {
    return sign | 0x7c00u | (man ? 0x200u : 0u);
  }
  int32_t e = (int32_t)exp - 127 + 15;
  if (e >= 0x1f) {
    return sign | 0x7c00u;
  }
  if (e <= 0) {
    if (e < -10) {
      return sign;
    }
    man |= 0x800000u;
    uint32_t shift = (uint32_t)(14 - e);
    uint32_t h = man >> shift;
    uint32_t rem = man & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (h & 1u))) {
      h++;
    }
    return sign | h;
  }
  uint32_t h = ((uint32_t)e << 10) | (man >> 13);
  uint32_t rem = man & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
    h++;
  }
  return sign | h;
}
#endif

// float -> unsigned small float (5-bit exponent, `mbits` mantissa), round to
// nearest even; negatives go to zero and overflow saturates to the largest
// finite value.
static inline __attribute__((always_inline)) uint32_t om_float_to_ufloat(float f, uint32_t mbits) {
  uint32_t x = om_f_bits(f);
  uint32_t exp = (x >> 23) & 0xffu;
  uint32_t man = x & 0x7fffffu;
  if (exp == 0xffu && man) {
    return (0x1fu << mbits) | 1u;
  }
  if (x & 0x80000000u) {
    return 0;
  }
  if (exp == 0xffu) {
    return 0x1fu << mbits;
  }
  const uint32_t mshift = 23u - mbits;
  const uint32_t maxv = (0x1eu << mbits) | ((1u << mbits) - 1u);
  int32_t e = (int32_t)exp - 127 + 15;
  uint32_t v, rem, half;
  if (e <= 0) {
    uint32_t shift = mshift + 1u - (uint32_t)e;
    if (shift > 31u) {
      return 0;
    }
    man |= 0x800000u;
    v = man >> shift;
    rem = man & ((1u << shift) - 1u);
    half = 1u << (shift - 1u);
  } else {
    v = ((uint32_t)e << mbits) | (man >> mshift);
    rem = man & ((1u << mshift) - 1u);
    half = 1u << (mshift - 1u);
  }
  if (rem > half || (rem == half && (v & 1u))) {
    v++;
  }
  return (v > maxv) ? maxv : v;
}

// IEEE half -> float bits, gfx_tex::HalfToFloat's value. On the device without
// a branch on the lane's value: the half's exponent and mantissa shifted into
// place and rebiased, infinity/NaN given the float's all-ones exponent, and a
// subnormal (or zero) normalised by the FPU: as the normal number 2^-14 *
// (1 + m/1024) minus 2^-14, which is exactly m * 2^-24.
static inline __attribute__((always_inline)) uint32_t om_half_to_float_bits(uint32_t v) {
#if defined(__VORTEX__)
  const uint32_t sign = (v & 0x8000u) << 16;
  const uint32_t em = (v & 0x7fffu) << 13; // exponent and mantissa
  const uint32_t e = em & 0x0f800000u;
  const uint32_t nrm = em + 0x38000000u; // rebias 15 -> 127
  const uint32_t sub = om_f_bits(om_bits_f(nrm + 0x00800000u) - om_bits_f(0x38800000u));
  uint32_t r = (e == 0u) ? sub : nrm;
  r = (e == 0x0f800000u) ? (nrm + 0x38000000u) : r; // inf/NaN: exponent all ones
  return sign | r;
#else
  return om_f_bits(gfx_tex::HalfToFloat((uint16_t)v));
#endif
}

static inline __attribute__((always_inline)) uint32_t om_field_get(const uint32_t w[4], uint32_t off, uint32_t width) {
  uint32_t v = w[off >> 5] >> (off & 31u);
  return (width >= 32u) ? v : (v & ((1u << width) - 1u));
}
static inline __attribute__((always_inline)) void om_field_set(uint32_t w[4], uint32_t off, uint32_t width, uint32_t v) {
  uint32_t m = (width >= 32u) ? 0xffffffffu : ((1u << width) - 1u);
  uint32_t sh = off & 31u;
  w[off >> 5] = (w[off >> 5] & ~(m << sh)) | ((v & m) << sh);
}

// Stored field -> lane. A zero-width field is a channel the format lacks.
static inline __attribute__((always_inline)) uint32_t om_field_decode(uint32_t kind, uint32_t width, uint32_t v) {
  if (width == 0) {
    return 0;
  }
  switch (kind) {
  case OM_KIND_FLOAT:
    if (width == 32u) {
      return v;
    }
    if (width == 16u) {
      return om_half_to_float_bits(v);
    }
    return om_f_bits(gfx_tex::UFloatToFloat(v, width - 5u));
  case OM_KIND_UNORM:
    return om_f_bits((float)v / (float)((1u << width) - 1u));
  case OM_KIND_SRGB:
    return om_f_bits(gfx_tex::SrgbToLinearF(v & 0xffu));
  case OM_KIND_SNORM: {
    const float f = (float)((int32_t)(v << (32u - width)) >> (32u - width)) / (float)((1u << (width - 1u)) - 1u);
    return om_f_bits(f < -1.0f ? -1.0f : f);
  }
  case OM_KIND_SINT:
    return (width >= 32u) ? v : (uint32_t)(((int32_t)(v << (32u - width))) >> (32u - width));
  default:
    return v;
  }
}

// Lane -> stored field.
static inline __attribute__((always_inline)) uint32_t om_field_encode(uint32_t kind, uint32_t width, uint32_t lane) {
  switch (kind) {
  case OM_KIND_FLOAT:
    if (width == 32u) {
      return lane;
    }
    if (width == 16u) {
      return om_float_to_half(om_bits_f(lane));
    }
    return om_float_to_ufloat(om_bits_f(lane), width - 5u);
  case OM_KIND_UNORM:
    return (uint32_t)(om_clamp01(om_bits_f(lane)) * (float)((1u << width) - 1u) + 0.5f);
  case OM_KIND_SRGB:
    return om_linear_to_srgb8(om_bits_f(lane));
  case OM_KIND_SNORM: {
    // Round to nearest, away from zero at the half.
    const float s = om_clamp_snorm(om_bits_f(lane)) * (float)((1u << (width - 1u)) - 1u);
    return (uint32_t)(int32_t)(s + (s < 0.0f ? -0.5f : 0.5f));
  }
  case OM_KIND_UINT: {
    // Saturate to the field, as the reference rasterizer's format pack does: a
    // value that does not fit must not wrap into its low bits.
    if (width >= 32u) {
      return lane;
    }
    const uint32_t max = (1u << width) - 1u;
    return (lane > max) ? max : lane;
  }
  case OM_KIND_SINT: {
    if (width >= 32u) {
      return lane;
    }
    const int32_t max = (int32_t)((1u << (width - 1u)) - 1u);
    const int32_t min = -max - 1;
    int32_t v = (int32_t)lane;
    v = (v > max) ? max : ((v < min) ? min : v);
    return (uint32_t)v;
  }
  default:
    return lane;
  }
}

static inline __attribute__((always_inline)) void om_wide_load_raw(uintptr_t a, uint32_t bpp, uint32_t w[4]) {
  w[0] = w[1] = w[2] = w[3] = 0;
  if (bpp >= 4u) {
    for (uint32_t i = 0; i < bpp / 4u; ++i) {
      w[i] = reinterpret_cast<volatile uint32_t *>(a)[i];
    }
  } else {
    w[0] = om_load(a, bpp);
  }
}
static inline __attribute__((always_inline)) void om_wide_store_raw(uintptr_t a, uint32_t bpp, const uint32_t w[4]) {
  if (bpp >= 4u) {
    for (uint32_t i = 0; i < bpp / 4u; ++i) {
      reinterpret_cast<volatile uint32_t *>(a)[i] = w[i];
    }
  } else {
    om_store(a, bpp, w[0]);
  }
}

// One blend factor, per channel, in float (Vulkan VkBlendFactor semantics).
static inline __attribute__((always_inline)) float om_blend_factor_f(
    uint32_t func, uint32_t ch, const float src[4], const float dst[4], const float cst[4],
    const float src1[4]) {
  switch (func) {
  case VX_OM_BLEND_FUNC_ZERO:
    return 0.0f;
  case VX_OM_BLEND_FUNC_ONE:
    return 1.0f;
  case VX_OM_BLEND_FUNC_SRC_RGB:
    return src[ch];
  case VX_OM_BLEND_FUNC_ONE_MINUS_SRC_RGB:
    return 1.0f - src[ch];
  case VX_OM_BLEND_FUNC_DST_RGB:
    return dst[ch];
  case VX_OM_BLEND_FUNC_ONE_MINUS_DST_RGB:
    return 1.0f - dst[ch];
  case VX_OM_BLEND_FUNC_SRC_A:
    return src[3];
  case VX_OM_BLEND_FUNC_ONE_MINUS_SRC_A:
    return 1.0f - src[3];
  case VX_OM_BLEND_FUNC_DST_A:
    return dst[3];
  case VX_OM_BLEND_FUNC_ONE_MINUS_DST_A:
    return 1.0f - dst[3];
  case VX_OM_BLEND_FUNC_CONST_RGB:
    return cst[ch];
  case VX_OM_BLEND_FUNC_ONE_MINUS_CONST_RGB:
    return 1.0f - cst[ch];
  case VX_OM_BLEND_FUNC_CONST_A:
    return cst[3];
  case VX_OM_BLEND_FUNC_ONE_MINUS_CONST_A:
    return 1.0f - cst[3];
  case VX_OM_BLEND_FUNC_ALPHA_SAT: {
    if (ch == 3u) {
      return 1.0f;
    }
    float b = 1.0f - dst[3];
    return (src[3] < b) ? src[3] : b;
  }
  case VX_OM_BLEND_FUNC_SRC1_RGB:
    return src1[ch];
  case VX_OM_BLEND_FUNC_ONE_MINUS_SRC1_RGB:
    return 1.0f - src1[ch];
  case VX_OM_BLEND_FUNC_SRC1_A:
    return src1[3];
  case VX_OM_BLEND_FUNC_ONE_MINUS_SRC1_A:
    return 1.0f - src1[3];
  default:
    return 0.0f;
  }
}

static inline __attribute__((always_inline)) float om_blend_op_f(uint32_t mode, float s, float d, float sf, float df) {
  switch (mode) {
  case VX_OM_BLEND_MODE_SUB:
    return s * sf - d * df;
  case VX_OM_BLEND_MODE_REV_SUB:
    return d * df - s * sf;
  case VX_OM_BLEND_MODE_MIN:
    return (s < d) ? s : d;
  case VX_OM_BLEND_MODE_MAX:
    return (s > d) ? s : d;
  default:
    return s * sf + d * df;
  }
}

// The blend factors of channels 0-2 (from `func_rgb`) and 3 (from `func_a`),
// each the value om_blend_factor_f gives it. The colour factor is decided once
// for the three channels: under SIMT the factor is the same for every lane, and
// deciding it per channel costs a dispatch for each.
static inline __attribute__((always_inline)) void om_blend_factors_f(
    uint32_t func_rgb, uint32_t func_a, const float src[4], const float dst[4],
    const float cst[4], const float src1[4], float out[4]) {
#define OM_BLEND_FACTOR3(F)                                 \
  case F:                                                   \
    out[0] = om_blend_factor_f(F, 0u, src, dst, cst, src1); \
    out[1] = om_blend_factor_f(F, 1u, src, dst, cst, src1); \
    out[2] = om_blend_factor_f(F, 2u, src, dst, cst, src1); \
    break;
  switch (func_rgb) {
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ZERO)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_SRC_RGB)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE_MINUS_SRC_RGB)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_DST_RGB)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE_MINUS_DST_RGB)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_SRC_A)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE_MINUS_SRC_A)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_DST_A)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE_MINUS_DST_A)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_CONST_RGB)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE_MINUS_CONST_RGB)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_CONST_A)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE_MINUS_CONST_A)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ALPHA_SAT)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_SRC1_RGB)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE_MINUS_SRC1_RGB)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_SRC1_A)
    OM_BLEND_FACTOR3(VX_OM_BLEND_FUNC_ONE_MINUS_SRC1_A)
  default:
    out[0] = out[1] = out[2] = 0.0f; // om_blend_factor_f's default
    break;
  }
#undef OM_BLEND_FACTOR3
  out[3] = om_blend_factor_f(func_a, 3u, src, dst, cst, src1);
}

// The blended value of channels 0 to `nch` - 1, each the value om_blend_op_f
// gives it, the colour equation decided once for channels 0-2 as above.
static inline __attribute__((always_inline)) void om_blend_ops_f(
    uint32_t mode_rgb, uint32_t mode_a, uint32_t nch, const float s[4], const float d[4],
    const float sf[4], const float df[4], float out[4]) {
  const uint32_t ncol = (nch < 3u) ? nch : 3u;
#define OM_BLEND_OP3(M)                                    \
  case M:                                                  \
    out[0] = om_blend_op_f(M, s[0], d[0], sf[0], df[0]);   \
    if (ncol > 1u)                                         \
      out[1] = om_blend_op_f(M, s[1], d[1], sf[1], df[1]); \
    if (ncol > 2u)                                         \
      out[2] = om_blend_op_f(M, s[2], d[2], sf[2], df[2]); \
    break;
  switch (mode_rgb) {
    OM_BLEND_OP3(VX_OM_BLEND_MODE_ADD)
    OM_BLEND_OP3(VX_OM_BLEND_MODE_SUB)
    OM_BLEND_OP3(VX_OM_BLEND_MODE_REV_SUB)
    OM_BLEND_OP3(VX_OM_BLEND_MODE_MIN)
    OM_BLEND_OP3(VX_OM_BLEND_MODE_MAX)
  default: // om_blend_op_f's default
    out[0] = om_blend_op_f(VX_OM_BLEND_MODE_ADD, s[0], d[0], sf[0], df[0]);
    if (ncol > 1u) {
      out[1] = om_blend_op_f(VX_OM_BLEND_MODE_ADD, s[1], d[1], sf[1], df[1]);
    }
    if (ncol > 2u) {
      out[2] = om_blend_op_f(VX_OM_BLEND_MODE_ADD, s[2], d[2], sf[2], df[2]);
    }
    break;
  }
#undef OM_BLEND_OP3
  if (nch == 4u) {
    out[3] = om_blend_op_f(mode_a, s[3], d[3], sf[3], df[3]);
  }
}

// Read-modify-write of one wide colour texel. `src` is the shader's output, one
// lane per RGBA channel, and `src1` its second output under dual-source
// blending (null otherwise).
static inline __attribute__((always_inline)) void om_wide_color_rmw(const om_color_t &c, uintptr_t c_addr,
                                                                    const uint32_t src[4],
                                                                    const uint32_t *src1 = nullptr) {
  const om_wide_fmt g = om_wide_geom(c.color_format);
  const bool is_int = (g.kind == OM_KIND_UINT || g.kind == OM_KIND_SINT);
  const bool logic = (c.blend_mode_rgb == VX_OM_BLEND_MODE_LOGICOP) && g.kind != OM_KIND_FLOAT &&
                     g.kind != OM_KIND_SRGB;
  const bool blending = c.blend_enabled && !is_int && !logic;
  uint32_t m4 = c.cbuf_writemask4 & ((1u << g.nch) - 1u);
  if (m4 == 0) {
    return;
  }
  uint32_t raw[4];
  const bool full = (m4 == ((1u << g.nch) - 1u));
  if (!full || blending || logic) {
    om_wide_load_raw(c_addr, g.bpp, raw);
  } else {
    raw[0] = raw[1] = raw[2] = raw[3] = 0;
  }

  float sf[4], df[4], cf[4], s1f[4];
  if (blending) {
    for (uint32_t ch = 0; ch < 4; ++ch) {
      cf[ch] = om_bits_f(c.blend_constf[ch]);
      s1f[ch] = src1 ? om_bits_f(src1[ch]) : 0.0f;
      sf[ch] = om_bits_f(src[ch]);
      if (ch < g.nch) {
        df[ch] = om_bits_f(om_field_decode(om_chan_kind(g, ch), g.width[ch], om_field_get(raw, g.off[ch], g.width[ch])));
      } else {
        df[ch] = (ch == 3u) ? 1.0f : 0.0f;
      }
      // a fixed-point attachment clamps every blend input to its range
      if (g.kind == OM_KIND_UNORM || g.kind == OM_KIND_SRGB) {
        sf[ch] = om_clamp01(sf[ch]);
        s1f[ch] = om_clamp01(s1f[ch]);
        cf[ch] = om_clamp01(cf[ch]);
      } else if (g.kind == OM_KIND_SNORM) {
        sf[ch] = om_clamp_snorm(sf[ch]);
        s1f[ch] = om_clamp_snorm(s1f[ch]);
        cf[ch] = om_clamp_snorm(cf[ch]);
      }
    }
  }

  float bf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (blending) {
    float fs[4], fd[4];
    om_blend_factors_f(c.blend_src_rgb, c.blend_src_a, sf, df, cf, s1f, fs);
    om_blend_factors_f(c.blend_dst_rgb, c.blend_dst_a, sf, df, cf, s1f, fd);
    om_blend_ops_f(c.blend_mode_rgb, c.blend_mode_a, g.nch, sf, df, fs, fd, bf);
  }

  for (uint32_t ch = 0; ch < g.nch; ++ch) {
    if (!((m4 >> ch) & 1u)) {
      continue;
    }
    uint32_t lane = src[ch];
    if (blending) {
      float r = bf[ch];
      if (g.kind == OM_KIND_UNORM || g.kind == OM_KIND_SRGB) {
        r = om_clamp01(r);
      } else if (g.kind == OM_KIND_SNORM) {
        r = om_clamp_snorm(r);
      }
      lane = om_f_bits(r);
    }
    uint32_t v = om_field_encode(om_chan_kind(g, ch), g.width[ch], lane);
    if (logic) {
      v = DoLogicOp(c.logic_op, v, om_field_get(raw, g.off[ch], g.width[ch]));
    }
    om_field_set(raw, g.off[ch], g.width[ch], v);
  }
  om_wide_store_raw(c_addr, g.bpp, raw);
}

// The single-attachment descriptor of an om_state_t, so the one-target merge
// shares the per-attachment code.
static inline __attribute__((always_inline)) om_color_t om_state_color(const om_state_t &s) {
  om_color_t c;
  c.cbuf_base = s.cbuf_base;
  c.cbuf_pitch = s.cbuf_pitch;
  c.blend_mode_rgb = s.blend_mode_rgb;
  c.blend_mode_a = s.blend_mode_a;
  c.blend_src_rgb = s.blend_src_rgb;
  c.blend_src_a = s.blend_src_a;
  c.blend_dst_rgb = s.blend_dst_rgb;
  c.blend_dst_a = s.blend_dst_a;
  c.blend_const = s.blend_const;
  c.logic_op = s.logic_op;
  c.cbuf_writemask4 = s.cbuf_writemask4;
  c.color_format = s.color_format;
  c.blend_enabled = s.blend_enabled;
  c.cbuf_writemask = s.cbuf_writemask;
  c.color_read = s.color_read;
  c.color_write = s.color_write;
  for (uint32_t ch = 0; ch < 4; ++ch) {
    c.blend_constf[ch] = s.blend_constf[ch];
  }
  c.cbuf_sample_stride = s.cbuf_sample_stride;
  c.cbuf_layer_stride = s.cbuf_layer_stride;
  c.cbuf_tiles = s.cbuf_tiles;
  c.cbuf_tiles_w = s.cbuf_tiles_w;
  return c;
}

// Colour half of a lane-ABI merge into one attachment: a wide attachment takes
// the four lanes as its RGBA channels, any other one lane 0 as the packed ARGB8
// word. `src1` is the second source under dual-source blending, or null.
static inline __attribute__((always_inline)) void om_lanes_color_rmw_at(
    const om_color_t &c, uintptr_t c_addr, const uint32_t *lanes, const uint32_t *src1) {
  if (!c.color_write) {
    return;
  }
  uint32_t cbpp = om_color_bpp(c.color_format);
  if (om_is_wide(c.color_format)) {
    om_wide_color_rmw(c, c_addr, lanes, src1);
    return;
  }
  bool need_c_read = c.color_read || c.blend_enabled;
  uint32_t dst_raw = need_c_read ? om_load(c_addr, cbpp) : 0;
  uint32_t dst_color = om_decode_color(c.color_format, dst_raw);
  uint32_t blended = c.blend_enabled ? blend_rt(c, lanes[0], dst_color, src1 ? src1[0] : 0u) : lanes[0];
  uint32_t out_argb = (dst_color & ~c.cbuf_writemask) | (blended & c.cbuf_writemask);
  om_store(c_addr, cbpp, om_encode_color(c.color_format, out_argb));
}

static inline __attribute__((always_inline)) void om_lanes_color_rmw(
    const om_color_t &c, uint32_t x, uint32_t y, const uint32_t *lanes, const uint32_t *src1) {
  om_lanes_color_rmw_at(c, om_color_addr(c, x, y, 0), lanes, src1);
}

// MRT merge where the shader hands four lanes per attachment: a wide attachment
// takes them as its RGBA channels, any other attachment takes lane 0 as the
// packed ARGB8 word the 8-bit merge expects, so those stay bit-identical to
// om_fragment_mrt.
static inline __attribute__((always_inline)) uint32_t om_fragment_mrt_wide(
    const om_state_t &s, const om_color_t *colors, uint32_t num_color,
    uint32_t x, uint32_t y, uint32_t face,
    const uint32_t *src_lanes, uint32_t src_depth, uint32_t src_sref = 0) {
  if (num_color > VX_OM_MAX_RT) {
    num_color = VX_OM_MAX_RT;
  }
  if (!ds_rmw(s, msaa_depth_addr(s, x, y, 0), face, src_depth, src_sref)) {
    return 0;
  }

  for (uint32_t k = 0; k < num_color; ++k) {
    om_lanes_color_rmw(colors[k], x, y, src_lanes + 4u * k, nullptr);
  }
  return 1;
}

// Single-attachment wide merge: the om_state_t colour fields as one attachment.
static inline __attribute__((always_inline)) uint32_t om_fragment_wide(
    const om_state_t &s, uint32_t x, uint32_t y, uint32_t face,
    const uint32_t src_lanes[4], uint32_t src_depth, uint32_t src_sref = 0) {
  const om_color_t c = om_state_color(s);
  return om_fragment_mrt_wide(s, &c, 1, x, y, face, src_lanes, src_depth, src_sref);
}

// Dual-source merge into the single attachment: lanes 0-3 are the first source
// and lanes 4-7 the second, which only the SRC1 blend factors read.
static inline __attribute__((always_inline)) uint32_t om_fragment_dual(
    const om_state_t &s, uint32_t x, uint32_t y, uint32_t face,
    const uint32_t src_lanes[8], uint32_t src_depth, uint32_t src_sref = 0) {
  if (!ds_rmw(s, msaa_depth_addr(s, x, y, 0), face, src_depth, src_sref)) {
    return 0;
  }
  om_lanes_color_rmw(om_state_color(s), x, y, src_lanes, src_lanes + 4);
  return 1;
}

// ── Merges built for known attachment formats ────────────────────────────────
// A kernel compiled for the formats of its attachments names them as template
// arguments (OM_FMT_ANY for one it does not know): the merge below is the same
// code as the general one with the format a constant, so the format's decisions
// fold away and a wide texel's fields stay in registers instead of an indexed
// stack array. An attachment whose descriptor holds a format other than the one
// built for takes the general merge, so the result never rests on the two
// agreeing.
static constexpr uint32_t OM_FMT_ANY = 0xffffffffu;

template <uint32_t F>
static inline __attribute__((always_inline)) om_color_t om_color_as(const om_color_t &c) {
  om_color_t f = c;
  f.color_format = F;
  return f;
}

// Whether attachment descriptor `c` may take the merge built for F: always
// for one built for no format, which takes the general merge.
template <uint32_t F>
static inline __attribute__((always_inline)) bool om_color_fits(const om_color_t &c) {
  return F == OM_FMT_ANY || c.color_format == F;
}

// The general colour merge of one attachment, kept out of line so a kernel
// built for its other attachments' formats carries one copy of it.
static inline __attribute__((noinline)) void om_lanes_color_rmw_any(
    const om_color_t &c, uint32_t x, uint32_t y, const uint32_t *lanes) {
  om_lanes_color_rmw(c, x, y, lanes, nullptr);
}

template <uint32_t K, uint32_t F>
static inline __attribute__((always_inline)) void om_lanes_color_rmw_fixed(
    const om_color_t *colors, uint32_t num_color, uint32_t x, uint32_t y,
    const uint32_t *src_lanes) {
  if (K < num_color) {
    if constexpr (F != OM_FMT_ANY) {
      om_lanes_color_rmw(om_color_as<F>(colors[K]), x, y, src_lanes + 4u * K, nullptr);
    } else {
      om_lanes_color_rmw_any(colors[K], x, y, src_lanes + 4u * K);
    }
  }
}

// om_fragment_mrt_wide for attachments 0-3 built as F0-F3.
template <uint32_t F0, uint32_t F1, uint32_t F2, uint32_t F3>
static inline __attribute__((always_inline)) uint32_t om_fragment_mrt_wide_fixed(
    const om_state_t &s, const om_color_t *colors, uint32_t num_color,
    uint32_t x, uint32_t y, uint32_t face,
    const uint32_t *src_lanes, uint32_t src_depth, uint32_t src_sref = 0) {
  if constexpr (F0 == OM_FMT_ANY && F1 == OM_FMT_ANY && F2 == OM_FMT_ANY &&
                F3 == OM_FMT_ANY) {
    return om_fragment_mrt_wide(s, colors, num_color, x, y, face, src_lanes, src_depth, src_sref);
  } else {
    const bool fixed = num_color <= 4 && (num_color < 1 || om_color_fits<F0>(colors[0])) && (num_color < 2 || om_color_fits<F1>(colors[1])) && (num_color < 3 || om_color_fits<F2>(colors[2])) && (num_color < 4 || om_color_fits<F3>(colors[3]));
    if (!fixed) {
      return om_fragment_mrt_wide(s, colors, num_color, x, y, face, src_lanes, src_depth,
                                  src_sref);
    }
    if (!ds_rmw(s, msaa_depth_addr(s, x, y, 0), face, src_depth, src_sref)) {
      return 0;
    }
    om_lanes_color_rmw_fixed<0, F0>(colors, num_color, x, y, src_lanes);
    om_lanes_color_rmw_fixed<1, F1>(colors, num_color, x, y, src_lanes);
    om_lanes_color_rmw_fixed<2, F2>(colors, num_color, x, y, src_lanes);
    om_lanes_color_rmw_fixed<3, F3>(colors, num_color, x, y, src_lanes);
    return 1;
  }
}

// om_fragment_wide for the om_state_t's attachment built as F.
template <uint32_t F>
static inline __attribute__((always_inline)) uint32_t om_fragment_wide_fixed(
    const om_state_t &s, uint32_t x, uint32_t y, uint32_t face,
    const uint32_t src_lanes[4], uint32_t src_depth, uint32_t src_sref = 0) {
  const om_color_t c = om_state_color(s);
  return om_fragment_mrt_wide_fixed<F, OM_FMT_ANY, OM_FMT_ANY, OM_FMT_ANY>(
      s, &c, 1, x, y, face, src_lanes, src_depth, src_sref);
}

// om_fragment_dual for the om_state_t's attachment built as F.
template <uint32_t F>
static inline __attribute__((always_inline)) uint32_t om_fragment_dual_fixed(
    const om_state_t &s, uint32_t x, uint32_t y, uint32_t face,
    const uint32_t src_lanes[8], uint32_t src_depth, uint32_t src_sref = 0) {
  if constexpr (F == OM_FMT_ANY) {
    return om_fragment_dual(s, x, y, face, src_lanes, src_depth, src_sref);
  } else {
    if (s.color_format != F) {
      return om_fragment_dual(s, x, y, face, src_lanes, src_depth, src_sref);
    }
    if (!ds_rmw(s, msaa_depth_addr(s, x, y, 0), face, src_depth, src_sref)) {
      return 0;
    }
    om_lanes_color_rmw(om_color_as<F>(om_state_color(s)), x, y, src_lanes, src_lanes + 4);
    return 1;
  }
}

// Resolve of one pixel of a wide attachment (om_is_wide), straight between raw
// texels: each channel averaged in float over the S samples and re-encoded, the
// way a box filter over the decoded values reads; an integer format has no
// average and takes sample 0, as Vulkan requires.
static inline __attribute__((always_inline)) void msaa_resolve_wide(
    uint32_t color_format, uint32_t samples, uint32_t sample_stride, uintptr_t src,
    uintptr_t dst) {
  const om_wide_fmt g = om_wide_geom(color_format);
  uint32_t raw[4];
  om_wide_load_raw(src, g.bpp, raw);
  if (g.kind != OM_KIND_UINT && g.kind != OM_KIND_SINT && samples > 1) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = 0; k < samples; ++k) {
      uint32_t r[4];
      om_wide_load_raw(src + (uintptr_t)k * sample_stride, g.bpp, r);
      for (uint32_t ch = 0; ch < g.nch; ++ch) {
        acc[ch] += om_bits_f(om_field_decode(om_chan_kind(g, ch), g.width[ch], om_field_get(r, g.off[ch], g.width[ch])));
      }
    }
    for (uint32_t ch = 0; ch < g.nch; ++ch) {
      om_field_set(raw, g.off[ch], g.width[ch],
                   om_field_encode(om_chan_kind(g, ch), g.width[ch], om_f_bits(acc[ch] / (float)samples)));
    }
  }
  om_wide_store_raw(dst, g.bpp, raw);
}

// Multisample merge of one fragment, for every attachment format and count: each
// sample in `sample_mask` runs its own depth/stencil test at its own depth
// (`src_depth[k]`, the depth plane evaluated at sample k) against its own slot,
// then, if it passed, the lane-ABI colour merge into slot k of every attachment.
// Sample k of a pixel lives in the k-th sample plane of each attachment.
// `src_lanes` holds four lanes per attachment, as for
// om_fragment_mrt_wide; with `dual` the single attachment's second source is
// lanes 4-7. A null `colors` merges into the om_state_t's own attachment.
static inline __attribute__((always_inline)) uint32_t om_fragment_ms(
    const om_state_t &s, const om_color_t *colors, uint32_t num_color, uint32_t samples,
    uint32_t sample_mask, uint32_t x, uint32_t y, uint32_t face,
    const uint32_t *src_lanes, const uint32_t *src_depth, uint32_t src_sref, bool dual) {
  om_color_t own;
  if (!colors) {
    own = om_state_color(s);
    colors = &own;
    num_color = 1;
  }
  if (num_color > VX_OM_MAX_RT) {
    num_color = VX_OM_MAX_RT;
  }
  uint32_t passed = 0;
  for (uint32_t k = 0; k < samples; ++k) {
    if (!((sample_mask >> k) & 1u)) {
      continue;
    }
    if (!ds_rmw(s, msaa_depth_addr(s, x, y, k), face, src_depth[k], src_sref)) {
      continue;
    }
    ++passed;
    for (uint32_t j = 0; j < num_color; ++j) {
      const om_color_t &c = colors[j];
      const uintptr_t c_addr = om_color_addr(c, x, y, k);
      om_lanes_color_rmw_at(c, c_addr, src_lanes + 4u * j,
                            (dual && j == 0) ? src_lanes + 4 : nullptr);
    }
  }
  return passed;
}

} // namespace gfx_sw
