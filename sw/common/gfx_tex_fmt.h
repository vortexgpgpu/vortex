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

// TEX format extension (VX_CFG_EXT_TEX_FMT_ENABLE, VX_ISA_EXT_TEX_FMT): which
// formats the unit decodes and in which class, and the canonical layout rule
// (VX_DCR_TEX_LAYOUT). Freestanding and dependency-free (VX_types.h only), so
// the driver, the SimX model (through gfx_frag_tex.h) and the tests share one
// table.

#pragma once

#include <VX_types.h>
#include <stdint.h>

namespace gfx_tex {

// NARROW formats decode to A8R8G8B8 and filter in the 8-bit lerps, one op per
// sample. WIDE formats decode to IEEE halves and return two channels per op:
// WIDE2 formats need one op, WIDE4 formats two (the second with VX_TEX_ARG_PAIR).
enum : uint32_t {
  TEX_FMT_CLASS_NONE = 0,
  TEX_FMT_CLASS_NARROW = 1,
  TEX_FMT_CLASS_WIDE2 = 2,
  TEX_FMT_CLASS_WIDE4 = 3,
};

static inline uint32_t TexFmtClass(uint32_t format) {
  switch (format) {
  case VX_TEX_FORMAT_R8:
  case VX_TEX_FORMAT_RG8:
  case VX_TEX_FORMAT_RGBA8:
  case VX_TEX_FORMAT_BGRA8:
  case VX_TEX_FORMAT_RGBX8:
  case VX_TEX_FORMAT_BGRX8:
  case VX_TEX_FORMAT_B5G6R5_PACK16:
  case VX_TEX_FORMAT_R5G6B5_PACK16:
  case VX_TEX_FORMAT_R5G5B5A1_PACK16:
  case VX_TEX_FORMAT_B5G5R5A1_PACK16:
  case VX_TEX_FORMAT_A1B5G5R5_PACK16:
  case VX_TEX_FORMAT_A1R5G5B5_PACK16:
  case VX_TEX_FORMAT_A4R4G4B4_PACK16:
  case VX_TEX_FORMAT_A4B4G4R4_PACK16:
  case VX_TEX_FORMAT_B4G4R4A4_PACK16:
  case VX_TEX_FORMAT_A8_UNORM:
  case VX_TEX_FORMAT_BC1:
  case VX_TEX_FORMAT_BC1A:
  case VX_TEX_FORMAT_BC2:
  case VX_TEX_FORMAT_BC3:
  case VX_TEX_FORMAT_BC7:
    return TEX_FMT_CLASS_NARROW;
  case VX_TEX_FORMAT_R16F:
  case VX_TEX_FORMAT_RG16F:
  case VX_TEX_FORMAT_BC4:
  case VX_TEX_FORMAT_BC4SN:
  case VX_TEX_FORMAT_BC5:
  case VX_TEX_FORMAT_BC5SN:
  case VX_TEX_FORMAT_R8SN:
  case VX_TEX_FORMAT_RG8SN:
    return TEX_FMT_CLASS_WIDE2;
  case VX_TEX_FORMAT_RGBA16F:
  case VX_TEX_FORMAT_R11G11B10F:
  case VX_TEX_FORMAT_RGB9E5:
  case VX_TEX_FORMAT_BC6UF:
  case VX_TEX_FORMAT_BC6SF:
  case VX_TEX_FORMAT_SRGB8:
  case VX_TEX_FORMAT_SRGB8A8:
  case VX_TEX_FORMAT_SRGBA8:
  case VX_TEX_FORMAT_SBGRA8:
  case VX_TEX_FORMAT_SRGBX8:
  case VX_TEX_FORMAT_SBGRX8:
  case VX_TEX_FORMAT_BC1_SRGB:
  case VX_TEX_FORMAT_BC1A_SRGB:
  case VX_TEX_FORMAT_BC2_SRGB:
  case VX_TEX_FORMAT_BC3_SRGB:
  case VX_TEX_FORMAT_BC7_SRGB:
  case VX_TEX_FORMAT_RGBA8SN:
    return TEX_FMT_CLASS_WIDE4;
  default:
    return TEX_FMT_CLASS_NONE;
  }
}

// The canonical layout of level `lod` of a format of `bytes` per texel (or,
// `block`, per 4x4 block): its row pitch in bytes and the rows -- of texels, or
// of blocks -- one array layer spans.
static inline void TexLayoutLevelB(uint32_t layout, bool block, uint32_t bytes, uint32_t w0,
                                   uint32_t h0, uint32_t lod, uint32_t *pitch, uint32_t *rows) {
  const uint32_t w = (w0 >> lod) ? (w0 >> lod) : 1u;
  const uint32_t h = (h0 >> lod) ? (h0 >> lod) : 1u;
  uint32_t ux, uy;
  if (block) {
    ux = (w + 3u) >> 2;
    uy = (h + 3u) >> 2;
  } else {
    ux = (layout & VX_TEX_LAYOUT_ALIGN_X) ? ((w + 3u) & ~3u) : w;
    uy = (layout & VX_TEX_LAYOUT_ALIGN_Y) ? ((h + 3u) & ~3u) : h;
  }
  const uint32_t m = (1u << (layout & ((1u << VX_TEX_LAYOUT_ROW_ALIGN_BITS) - 1u))) - 1u;
  *pitch = (ux * bytes + m) & ~m;
  *rows = uy;
}

} // namespace gfx_tex
