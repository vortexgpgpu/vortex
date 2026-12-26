// Copyright © 2019-2026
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

// Descriptor-mode TEX (every TEX build, VX_ISA_EXT_TEX_DESC): what
// the unit reads from a texture's in-memory descriptor when a `vx_tex` names a
// descriptor (VX_CSR_TEX_DESC) instead of a DCR stage.
//
// The descriptor is the resident software-sampler texture state itself,
// gfx_sw_texstate_t (gfx_sw_abi.h), which every shader stage already reaches
// through its bindless handle. The unit reads a prefix of it through the
// tcache and loads it into one of its descriptor slots (stages
// VX_TEX_STAGE_COUNT and up) as the register values a DCR stage holds:
//
//   ADDR    = base >> 6; every level offset adds base & 63 (the RTL keeps the
//             full base in the slot and the raw offsets: the same sum, no
//             adder per level)
//   DIM     = width | height << 16 (from logdim where a dim is 0)
//   FORMAT  = format (the VX_TEX_FORMAT_* code, as VX_DCR_TEX_FORMAT and the
//             TEX format extension number it: 7 bits)
//   FILTER  = filter's tap and mip-linear bits and reduction [9:8] (the
//             VX_DCR_TEX_FILTER encoding), and with VX_CFG_TEX_DESC_CMP_ENABLE
//             the compare function from the HW_CMP bits, for a vx_tex_cmp
//   WRAP    = wrap ({wrap_v << 16 | wrap_u}, the VX_DCR_TEX_WRAP encoding)
//   BORDER  = border
//   MIPOFF  = mip_off[l] + (base & 63)
//   LAYOUT  = the canonical VX_DCR_TEX_LAYOUT the filter word's HW_LAYOUT
//             index names (gfx_tex_desc_layout): the format extension's
//             LAYOUT rule then derives each level's row pitch and layer size
//             from DIM and FORMAT, as for a DCR stage.
//
// That is bytes [0, GFX_TEX_DESC_LAYOUT_BYTES) of the texstate -- base through
// border, 25 words, 2 or 3 tcache lines -- the LAYOUT form, which the RTL
// builds. The explicit form (HW_LAYOUT index 0) also reads the per-level row
// and layer pitches, bytes [0, GFX_TEX_DESC_EXPLICIT_BYTES), 4 or 5 lines, and
// addresses any layout; SimX models it for comparison only (the driver uses it
// with VORTEXPIPE_TEX_DESC_EXPLICIT=1).
//
// The driver marks a descriptor the unit may read with
// GFX_SW_TEX_FILTER_HW_DESC in `filter` (with HW_WIDE/HW_WIDE4 for its result
// class and the HW_LAYOUT index); the shader samples it on the unit only then.
//
// Freestanding (VX_types.h and gfx_sw_abi.h only): the driver, the SimX model
// and the tests share it.

#pragma once

#include "gfx_sw_abi.h"
#include <VX_types.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The bytes of gfx_sw_texstate_t the unit reads: base through border (LAYOUT
// form), or through the layer pitches (explicit form).
#define GFX_TEX_DESC_LAYOUT_BYTES ((uint32_t)(offsetof(gfx_sw_texstate_t, border) + 4u))
#define GFX_TEX_DESC_EXPLICIT_BYTES ((uint32_t)offsetof(gfx_sw_texstate_t, compare_func))
#define GFX_TEX_DESC_BYTES GFX_TEX_DESC_EXPLICIT_BYTES

// Descriptor-mode TEX: the texstate's filter bit that marks it readable by the
// unit (see gfx_sw_abi.h's other routing bits; the software sampler ignores it).
#ifndef GFX_SW_TEX_FILTER_HW_DESC
#define GFX_SW_TEX_FILTER_HW_DESC (1u << 14)
#endif

// The canonical layouts a HW_LAYOUT index names (index 0: none): the candidates
// the driver's vp_tex_fmt_layout tries, in its order.
#define GFX_TEX_DESC_NUM_LAYOUTS 4u
static inline uint32_t gfx_tex_desc_layout(uint32_t index) {
  switch (index & 3u) {
  case 1u:
    return VX_TEX_LAYOUT_CANONICAL | VX_TEX_LAYOUT_ALIGN_X | VX_TEX_LAYOUT_ALIGN_Y | 6u;
  case 2u:
    return VX_TEX_LAYOUT_CANONICAL | VX_TEX_LAYOUT_ALIGN_X | 6u;
  case 3u:
    return VX_TEX_LAYOUT_CANONICAL;
  default:
    return 0u;
  }
}

static inline uint32_t gfx_tex_desc_layout_index(uint32_t filter) {
  return (filter & GFX_SW_TEX_FILTER_HW_LAYOUT_MASK) >> GFX_SW_TEX_FILTER_HW_LAYOUT_SHIFT;
}

// The bytes the fill reads for a descriptor of this form.
static inline uint32_t gfx_tex_desc_bytes(uint32_t layout_index) {
  return layout_index ? GFX_TEX_DESC_LAYOUT_BYTES : GFX_TEX_DESC_EXPLICIT_BYTES;
}

// The DCR stage image a descriptor loads, plus the explicit form's pitches.
typedef struct {
  uint32_t addr, dim, format, filter, wrap, border, layout;
  uint32_t explicit_pitch; // explicit form: row_pitch/slice_pitch address each level
  uint32_t mipoff[VX_TEX_LOD_MAX + 1];
  uint32_t row_pitch[VX_TEX_LOD_MAX + 1];
  uint32_t slice_pitch[VX_TEX_LOD_MAX + 1];
} gfx_tex_desc_state_t;

// Decode the descriptor's first gfx_tex_desc_bytes(index) bytes (`ts`; the
// rest is not read).
static inline void gfx_tex_desc_decode(const gfx_sw_texstate_t *ts, gfx_tex_desc_state_t *s) {
  const uint32_t rem = (uint32_t)(ts->base & 63u);
  const uint32_t w = ts->width ? ts->width : (1u << (ts->logdim & 0xffffu));
  const uint32_t h = ts->height ? ts->height : (1u << (ts->logdim >> 16));
  const uint32_t li = gfx_tex_desc_layout_index(ts->filter);
  s->addr = (uint32_t)(ts->base >> 6);
  s->dim = (w & 0xffffu) | (h << 16);
  s->format = ts->format & 0x7fu;
  s->filter = (ts->filter & (VX_TEX_FILTER_BILINEAR | VX_TEX_FILTER_MIP_LINEAR)) | (ts->filter & (3u << VX_TEX_FILTER_REDUCTION_SHIFT));
#ifdef VX_CFG_TEX_DESC_CMP_ENABLE
  // the descriptor carries the sampler's compare function (three
  // filter-word bits, gfx_sw_tex_filter_hw_cmp_pack) into the slot's FILTER
  // compare field, so a vx_tex_cmp may name a descriptor.
  s->filter |= gfx_sw_tex_filter_hw_cmp_unpack(ts->filter) << VX_TEX_FILTER_COMPARE_SHIFT;
#endif
  s->wrap = ts->wrap;
  s->border = ts->border;
  s->layout = gfx_tex_desc_layout(li);
  s->explicit_pitch = li == 0u;
  for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; ++l) {
    s->mipoff[l] = ts->mip_off[l] + rem;
    s->row_pitch[l] = li ? 0u : ts->row_pitch[l];
    s->slice_pitch[l] = li ? 0u : ts->slice_pitch[l];
  }
}

#ifdef __cplusplus
}
#endif
