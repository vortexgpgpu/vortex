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

// Host-side software models of the fixed-function TEX / OM / RASTER units.
// Consumed by simx. Lives in sw/common/ (shared across sw/ and sim/);
// must not include from sw/kernel/include/ or sw/runtime/include/.
//
// The on-wire ABI types (fixed_t<F>, vec3e_t, rast_prim_t, ...) come from
// <vx_gfx_abi.h>, shared with sw/kernel/include/vx_graphics.h.
// Do not redefine them here.

#pragma once

#include <cassert>
#include <cstdint>
#include "vx_gfx_abi.h"
#include "gfx_frag_tex.h"   // single source of truth for the tex-sampling math
#include "gfx_dcr.h"      // DCR address → state-index helpers (shared w/ graphics.h)
#include "gfx_sw.h"       // the per-fragment compare early-Z shares with the OM
#include "gfx_sw_abi.h"   // the 4x sample pattern
#include <VX_types.h>

// DCR-state counts derived locally from the state windows (VX_types keeps the
// BEGIN/END leaves); these size the per-unit FF state arrays below.
#ifndef VX_DCR_TEX_STATE_COUNT
#define VX_DCR_TEX_STATE_COUNT    (VX_DCR_TEX_STATE_END - VX_DCR_TEX_STATE_BEGIN)
#endif
#ifndef VX_DCR_RASTER_STATE_COUNT
#define VX_DCR_RASTER_STATE_COUNT (VX_DCR_RASTER_STATE_END - VX_DCR_RASTER_STATE_BEGIN)
#endif
#ifndef VX_DCR_OM_STATE_COUNT
#define VX_DCR_OM_STATE_COUNT     (VX_DCR_OM_STATE_END - VX_DCR_OM_STATE_BEGIN)
#endif

namespace vortex {

// Pull the on-wire types into vortex:: so the host class declarations
// below stay free of `graphics::` prefixes.
using namespace graphics;

class RasterDCRS {
public:
  RasterDCRS() {
    this->clear();
  }

  void clear() {
    for (auto& state : states_) {
      state = 0;
    }
  }

  uint32_t read(uint32_t addr) const {
    uint32_t state = VX_DCR_RASTER_STATE(addr);
    assert(state < VX_DCR_RASTER_STATE_COUNT);
    return states_[state];
  }

  void write(uint32_t addr, uint32_t value) {
    uint32_t state = VX_DCR_RASTER_STATE(addr);
    assert(state < VX_DCR_RASTER_STATE_COUNT);
    states_[state] = value;
  }

private:
  uint32_t states_[VX_DCR_RASTER_STATE_COUNT];
};

///////////////////////////////////////////////////////////////////////////////

class OMDCRS {
public:
  OMDCRS() {
    this->clear();
  }

  void clear() {
    for (auto& rt : states_) {
      for (auto& state : rt) {
        state = 0;
      }
    }
    rt_ = 0;
  }

  uint32_t read(uint32_t rt, uint32_t addr) const {
    assert(rt < VX_OM_MAX_RT);
    uint32_t state = VX_DCR_OM_STATE(addr);
    assert(state < VX_DCR_OM_STATE_COUNT);
    return states_[rt][state];
  }

  uint32_t read(uint32_t addr) const {
    return this->read(0, addr);
  }

  void write(uint32_t addr, uint32_t value) {
    if (addr == VX_DCR_OM_RT_SELECT) {
      assert(value < VX_OM_MAX_RT);
      rt_ = value;
      return;
    }
    uint32_t state = VX_DCR_OM_STATE(addr);
    assert(state < VX_DCR_OM_STATE_COUNT);
    // A shared register is stored in every attachment's copy so that reading it
    // back never depends on which attachment happened to be selected last.
    if (is_per_rt(addr)) {
      states_[rt_][state] = value;
    } else {
      for (auto& rt : states_) {
        rt[state] = value;
      }
    }
  }

private:
  static bool is_per_rt(uint32_t addr) {
    switch (addr) {
    case VX_DCR_OM_CBUF_ADDR:
    case VX_DCR_OM_CBUF_PITCH:
    case VX_DCR_OM_CBUF_SAMPLE_STRIDE:
    case VX_DCR_OM_CBUF_FORMAT:
    case VX_DCR_OM_CBUF_WRITEMASK:
    case VX_DCR_OM_BLEND_MODE:
    case VX_DCR_OM_BLEND_FUNC:
    case VX_DCR_OM_BLEND_CONST:
    case VX_DCR_OM_LOGIC_OP:
      return true;
    default:
      return false;
    }
  }

  uint32_t states_[VX_OM_MAX_RT][VX_DCR_OM_STATE_COUNT];
  uint32_t rt_;
};

///////////////////////////////////////////////////////////////////////////////

class TexDCRS {
public:
  // The DCR stages and, after them, the descriptor-mode TEX slots
  // (VX_TEX_DESC_SLOTS, or more for a VX_DBG_TEX_DESC_SLOTS sensitivity run),
  // which the unit loads from memory (load_slot).
#if defined(VX_DBG_TEX_DESC_SLOTS) && (VX_DBG_TEX_DESC_SLOTS > VX_TEX_DESC_SLOTS)
  static constexpr uint32_t kDescSlots = VX_DBG_TEX_DESC_SLOTS;
#else
  static constexpr uint32_t kDescSlots = VX_TEX_DESC_SLOTS;
#endif
  static constexpr uint32_t kStages = VX_TEX_STAGE_COUNT + kDescSlots;

  uint32_t read(uint32_t stage, uint32_t addr) const {
    uint32_t state = VX_DCR_TEX_STATE(addr-1);
    assert(stage < kStages);
    assert(state < VX_DCR_TEX_STATE_COUNT);
    return states_[stage][state];
  }

  uint32_t read(uint32_t addr) const {
    if (addr == VX_DCR_TEX_STAGE)
      return stage_;
    uint32_t state = VX_DCR_TEX_STATE(addr-1);
    assert(state < VX_DCR_TEX_STATE_COUNT);
    return states_[stage_][state];
  }

  void write(uint32_t addr, uint32_t value) {
    if (addr == VX_DCR_TEX_STAGE) {
      assert(value < VX_TEX_STAGE_COUNT);
      stage_ = value;
      return;
    }
    uint32_t state = VX_DCR_TEX_STATE(addr-1);
    assert(state < VX_DCR_TEX_STATE_COUNT);
    // The unit keeps the formats it decodes -- the FF colour set and the depth
    // formats its compare stage reads, plus the extended set when it has the
    // format extension -- and takes any other as A8R8G8B8, as the device does.
    if (addr == VX_DCR_TEX_FORMAT && value > VX_TEX_FORMAT_FF_MAX && value != VX_TEX_FORMAT_D16 && value != VX_TEX_FORMAT_D24 && value != VX_TEX_FORMAT_D32F && !(ext_formats_ && gfx_tex::TexFmtClass(value) != gfx_tex::TEX_FMT_CLASS_NONE && (bptc_ || !TexIsBptc(value)))) {
      value = VX_TEX_FORMAT_A8R8G8B8;
    }
    // Without the extension there is no layout register: the chain is packed.
    if (addr == VX_DCR_TEX_LAYOUT && !ext_formats_) {
      value = 0;
    }
    states_[stage_][state] = value;
  }

  // The TEX format extension (VX_CFG_EXT_TEX_FMT_ENABLE): the unit's owner
  // says whether it is built in; sw/common sees no build configuration.
  void set_ext_formats(bool on) { ext_formats_ = on; }
  bool ext_formats() const { return ext_formats_; }
  // With the extension, whether it decodes BC6H and BC7 (VX_CFG_TEX_FMT_BPTC_ENABLE).
  void set_bptc(bool on) { bptc_ = on; }
  static bool TexIsBptc(uint32_t f) {
    return f == VX_TEX_FORMAT_BC6UF || f == VX_TEX_FORMAT_BC6SF || f == VX_TEX_FORMAT_BC7 || f == VX_TEX_FORMAT_BC7_SRGB;
  }

  // Descriptor-mode TEX: load slot `stage` (>= VX_TEX_STAGE_COUNT) with a
  // descriptor's register values, through write() as a DCR write would. In
  // the LAYOUT form the slot's VX_DCR_TEX_LAYOUT derives every level's pitches,
  // as for a DCR stage; the explicit form (`explicit_pitch`, a SimX comparison
  // model) addresses level l at row_pitch[l] per row and slice_pitch[l] per
  // layer instead.
  void load_slot(uint32_t stage, const uint32_t (&dcr)[VX_DCR_TEX_STATE_COUNT - 1],
                 bool explicit_pitch, const uint32_t *row_pitch, const uint32_t *slice_pitch) {
    assert(stage >= VX_TEX_STAGE_COUNT && stage < kStages);
    const uint32_t saved = stage_;
    stage_ = stage;
    for (uint32_t i = 0; i < VX_DCR_TEX_STATE_COUNT - 1; ++i) {
      this->write(VX_DCR_TEX_STATE_BEGIN + 1 + i, dcr[i]);
    }
    stage_ = saved;
    const uint32_t k = stage - VX_TEX_STAGE_COUNT;
    explicit_[k] = explicit_pitch;
    for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; ++l) {
      row_pitch_[k][l] = row_pitch[l];
      slice_pitch_[k][l] = slice_pitch[l];
    }
  }
  bool explicit_pitch(uint32_t stage) const {
    return stage >= VX_TEX_STAGE_COUNT && explicit_[stage - VX_TEX_STAGE_COUNT];
  }
  uint32_t row_pitch(uint32_t stage, uint32_t lod) const {
    return row_pitch_[stage - VX_TEX_STAGE_COUNT][lod];
  }
  uint32_t slice_pitch(uint32_t stage, uint32_t lod) const {
    return slice_pitch_[stage - VX_TEX_STAGE_COUNT][lod];
  }

private:
  // Zeroed: a register the driver never writes (VX_DCR_TEX_LAYOUT on a driver
  // that predates it) reads as its reset value.
  uint32_t states_[kStages][VX_DCR_TEX_STATE_COUNT - 1] = {};
  bool explicit_[kDescSlots] = {};
  uint32_t row_pitch_[kDescSlots][VX_TEX_LOD_MAX + 1] = {};
  uint32_t slice_pitch_[kDescSlots][VX_TEX_LOD_MAX + 1] = {};
  uint32_t stage_ = 0;
  bool ext_formats_ = false;
  bool bptc_ = true;
};

///////////////////////////////////////////////////////////////////////////////

// Address/filter descriptor for one (u, v, lod) sample: per-sample byte
// addresses, stride, blend fractions, and format/filter selectors for
// VX_tex_sampler.
// The address/filter descriptor + the sampling math live in gfx_frag_tex.h (the
// single source of truth shared with the device SW fallback); alias it here so
// existing call sites (TextureSampler, tex_core) are unchanged.
using TexelRequest = gfx_tex::TexelRequest;

class TextureSampler {
public:
  typedef void (*MemoryCB)(
    uint32_t* out,
    const uint64_t* addr,
    uint32_t stride,
    uint32_t size,
    void* cb_arg
  );

  TextureSampler(const MemoryCB& mem_cb, void* cb_arg);
  ~TextureSampler();

  void configure(const TexDCRS& dcrs);

  uint32_t read(uint32_t stage, int32_t u, int32_t v, uint32_t lod) const;

  // Pure: produce the TexelRequest for a (stage, u, v, lod) without touching
  // memory. Caller fetches the texels at req.addr[0..k-1] (k=4 for BILINEAR,
  // k=1 for POINT) and feeds them to apply_filter().
  // `layer` selects the array slice (LAYER_STRIDE apart), and `tap_filter`, when
  // not ~0u, replaces the stage's mag/min filter (the lane's own decision).
  TexelRequest compute_request(uint32_t stage, int32_t u, int32_t v, uint32_t lod,
                               uint32_t layer = 0, uint32_t tap_filter = ~0u) const;

  // Pure: apply the format-decode + bilinear/point filter to fetched texels.
  static uint32_t apply_filter(const TexelRequest& req, const uint32_t texels[4]);

  // is the mip filter trilinear (blend two LODs) for this stage?
  bool mip_linear(uint32_t stage) const {
    return (dcrs_.read(stage, VX_DCR_TEX_FILTER) & VX_TEX_FILTER_MIP_LINEAR) != 0;
  }

  uint32_t reduction(uint32_t stage) const {
    return (dcrs_.read(stage, VX_DCR_TEX_FILTER) >> VX_TEX_FILTER_REDUCTION_SHIFT) & 0x3u;
  }

  // The stage's VX_DCR_TEX_FORMAT as the unit holds it (the extended codes only
  // with the TEX format extension; any other reads as A8R8G8B8).
  uint32_t format(uint32_t stage) const {
    return dcrs_.read(stage, VX_DCR_TEX_FORMAT);
  }

  // vx_tex_cmp's compare function for this stage (VX_OM_DEPTH_FUNC_*).
  uint32_t compare_func(uint32_t stage) const {
    return (dcrs_.read(stage, VX_DCR_TEX_FILTER) >> VX_TEX_FILTER_COMPARE_SHIFT) & ((1u << VX_TEX_FILTER_COMPARE_BITS) - 1u);
  }

protected:
  TexDCRS  dcrs_;
  MemoryCB mem_cb_;
  void*    cb_arg_;
};

// Trilinear LOD blend lives in gfx_frag_tex.h (single source of truth shared with
// the device SW fallback); alias it so existing call sites are unchanged.
using gfx_tex::TexLodLerp;

///////////////////////////////////////////////////////////////////////////////

class DepthTencil {
public:
  DepthTencil();
  ~DepthTencil();

  void configure(const OMDCRS& dcrs);

  bool test(uint32_t is_backface,
            uint32_t depth,
            uint32_t depthstencil_val,
            uint32_t* depthstencil_result) const;

  // The same test on a depth and a stencil stored apart (D32F_S8).
  bool test_split(uint32_t is_backface,
                  uint32_t depth_ref,
                  uint32_t depth_val,
                  uint32_t stencil_val,
                  uint32_t *stencil_result) const;

  bool depth_enabled() const {
    return depth_enabled_;
  }

  // Test with another function than the configured one (an owned draw's
  // read-only re-test); the enables stay the configured ones.
  void set_depth_func(uint32_t func) {
    depth_func_ = func;
  }

  // Drop the depth test (an owned draw merged in primitive order).
  void disable_depth() {
    depth_enabled_ = false;
  }

  bool stencil_enabled(bool is_backface) const {
    return is_backface ? stencil_back_enabled_ : stencil_front_enabled_;
  }

  // D32F: the word holds the float, compared as its ordered key, with no
  // stencil. D32F_S8 keeps the stencil in the texel's next word.
  bool depth_float() const {
    return depth_float_;
  }

  bool depth_stencil_word() const {
    return depth_stencil_word_;
  }

  // D16: a 2-byte texel holding the key's top 16 bits; it reads back widened
  // by replicating its high byte.
  bool depth_d16() const {
    return depth_d16_;
  }

  // S8: a 1-byte texel holding the stencil alone.
  bool depth_s8() const {
    return depth_s8_;
  }

protected:

  uint32_t depth_func_;
  uint32_t stencil_front_func_;
  uint32_t stencil_front_zpass_;
  uint32_t stencil_front_zfail_;
  uint32_t stencil_front_fail_;
  uint32_t stencil_front_mask_;
  uint32_t stencil_front_ref_;
  uint32_t stencil_back_func_;
  uint32_t stencil_back_zpass_;
  uint32_t stencil_back_zfail_;
  uint32_t stencil_back_fail_;
  uint32_t stencil_back_mask_;
  uint32_t stencil_back_ref_;

  bool depth_enabled_;
  bool stencil_front_enabled_;
  bool stencil_back_enabled_;
  bool depth_float_;
  bool depth_stencil_word_;
  bool depth_d16_;
  bool depth_s8_;
};

///////////////////////////////////////////////////////////////////////////////

class Blender {
public:
  Blender();
  ~Blender();

  void configure(const OMDCRS& dcrs, uint32_t rt);

  uint32_t blend(uint32_t srcColor, uint32_t dstColor) const;

  bool enabled() const {
    return enabled_;
  }

protected:

  uint32_t blend_mode_rgb_;
  uint32_t blend_mode_a_;
  uint32_t blend_src_rgb_;
  uint32_t blend_src_a_;
  uint32_t blend_dst_rgb_;
  uint32_t blend_dst_a_;
  uint32_t blend_const_;
  uint32_t logic_op_;

  bool enabled_;
};

///////////////////////////////////////////////////////////////////////////////

class Rasterizer {
public:
  typedef void (*ShaderCB)(
    uint32_t  pos_mask,
    vec3e_t   bcoords[4],
    uint32_t  pid,
    void*     cb_arg
  );

  Rasterizer(const ShaderCB& shader_cb,
             void* cb_arg,
             uint32_t tile_logsize);
  ~Rasterizer();

  void configure(const RasterDCRS& dcrs);

  void renderPrimitive(uint32_t x,
                       uint32_t y,
                       uint32_t pid,
                       const graphics::rast_prim_t &prim) const;

protected:

  // The recursive tile→quad coverage walk lives in gfx_frag_rast.h (single source of
  // truth shared with the device SW fallback); renderPrimitive forwards to
  // it with this class's ShaderCB as the emit sink.
  ShaderCB shader_cb_;
  void*    cb_arg_;
  uint32_t tile_logsize_;
  uint32_t scissor_left_;
  uint32_t scissor_top_;
  uint32_t scissor_right_;
  uint32_t scissor_bottom_;
};

///////////////////////////////////////////////////////////////////////////////
// Early-Z: the per-sample depth test the raster unit runs before shading.

// The plane's move from a pixel's centre to sample k of the 4x pattern, in
// 64 bits as the fragment shader's late-Z computes it.
inline int32_t earlyz_sample_offset(const rast_attrib_t& zp, uint32_t k) {
  static constexpr int dx16[4] = GFX_MSAA4_SAMPLE_DX16;
  static constexpr int dy16[4] = GFX_MSAA4_SAMPLE_DY16;
  return int32_t(((int64_t)zp.x.data() * dx16[k] + (int64_t)zp.y.data() * dy16[k]) >> 4);
}

// The 24-bit depth a fragment carries at pixel centre (X, Y) moved by `zoff`
// to one of its samples: the Q7.24 plane MAC, saturated to the depth range,
// bit-identical to the fragment shader's late-Z.
inline uint32_t earlyz_depth(const rast_attrib_t& zp, int X, int Y, int32_t zoff = 0) {
  int32_t zbits = (int32_t)((int64_t)zp.x.data() * X + (int64_t)zp.y.data() * Y + (int64_t)zp.z.data() + zoff);
  if (zbits < 0) {
    return 0;
  }
  return (uint32_t(zbits) > OM_DEPTH_MASK) ? uint32_t(OM_DEPTH_MASK) : uint32_t(zbits);
}

// Whether a candidate depth passes `func` against the stored one: the compare
// VX_om_compare makes.
inline bool earlyz_pass(uint32_t func, uint32_t cand, uint32_t stored) {
  return gfx_sw::DoCompare(func, cand, stored);
}

// A monotone function relaxed to keep everything not strictly behind; ALWAYS
// for any other function.
inline uint32_t earlyz_relaxed_func(uint32_t func) {
  switch (func) {
  case VX_OM_DEPTH_FUNC_LESS:
  case VX_OM_DEPTH_FUNC_LEQUAL:  return VX_OM_DEPTH_FUNC_LEQUAL;
  case VX_OM_DEPTH_FUNC_GREATER:
  case VX_OM_DEPTH_FUNC_GEQUAL:  return VX_OM_DEPTH_FUNC_GEQUAL;
  default:                       return VX_OM_DEPTH_FUNC_ALWAYS;
  }
}

// A VX_DCR_OM_DEPTH_FORMAT code the merger stores as D24S8: every code but the
// four other formats.
inline bool earlyz_depth_d24(uint32_t format) {
  switch (format & 0x7) {
  case VX_OM_DEPTH_FORMAT_D16:
  case VX_OM_DEPTH_FORMAT_D32F:
  case VX_OM_DEPTH_FORMAT_S8:
  case VX_OM_DEPTH_FORMAT_D32FS8: return false;
  default:                        return true;
  }
}

// What early-Z does in a draw, from its VX_DCR_OM_EARLYZ_SAFE mode and depth
// state (VX_types.toml [om_const]).
struct EarlyZMode {
  bool     enabled = false; // test the draw's waves
  bool     owns = false;    // the test of record: write depth, the OM writes none
  bool     ordered = false; // owns, and the merge is in primitive order: the OM tests no depth
  uint32_t func = VX_OM_DEPTH_FUNC_ALWAYS; // the function tested with
};

inline EarlyZMode earlyz_mode(uint32_t mode, bool depth_d24, uint32_t depth_func,
                              bool depth_writemask, bool stencil) {
  const bool test  = (mode == VX_OM_EARLYZ_TEST);
  // early-Z runs no stencil test, so it never owns a draw that has one
  const bool owned = (mode == VX_OM_EARLYZ_OWNED || mode == VX_OM_EARLYZ_OWNED_ORDERED) && !stencil;
  const uint32_t relaxed = earlyz_relaxed_func(depth_func);
  EarlyZMode m;
  m.owns = owned && depth_d24 && (relaxed != VX_OM_DEPTH_FUNC_ALWAYS) && depth_writemask;
  m.ordered = m.owns && (mode == VX_OM_EARLYZ_OWNED_ORDERED);
  const bool exact = (test || owned) && !depth_writemask;
  const bool relax = test && depth_writemask;
  m.func = (m.owns || exact) ? depth_func : relaxed;
  m.enabled = depth_d24 && (m.owns || exact || relax) && (m.func != VX_OM_DEPTH_FUNC_ALWAYS);
  return m;
}

// A draw's fragments as the raster unit walks them: its bins (headers, then the
// pid lists they index), its primitive records and the walk's configuration.
struct EarlyZDraw {
  const uint8_t*     tilebuf = nullptr;
  uint32_t           num_bins = 0;
  const rast_prim_t* prims = nullptr;
  uint32_t           tile_logsize = 0;
  uint32_t           scissor_left = 0, scissor_top = 0, scissor_right = 0, scissor_bottom = 0;
  uint32_t           samples = 1;
  uint32_t           depth_func = VX_OM_DEPTH_FUNC_ALWAYS;
  bool               depth_write = false;
};

// The covered samples an in-order depth test examines and rejects.
struct EarlyZCount {
  uint64_t tested = 0;
  uint64_t culled = 0;
};

// The exact early-Z outcome of a draw: every covered sample, in primitive order
// per sample, tested with the draw's function against the depth every earlier
// update left; a passing sample writes its depth when `depth_write` is set. The
// D24S8 buffer `zbuf` (`zpitch` words a row, sample k's image `zsample_stride`
// words past sample 0's) starts as the depth the draw finds and ends as the
// depth it leaves. A pure function of the draw stream, so it is what the
// hardware's early-Z cull count must equal whenever early-Z owns the test.
EarlyZCount earlyz_ordered(const EarlyZDraw& draw, uint32_t* zbuf, uint32_t zpitch,
                           uint32_t zsample_stride);

} // namespace vortex
