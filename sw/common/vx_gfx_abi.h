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

// On-wire graphics ABI: the host↔device serialized layout shared by
// every layer of the graphics stack. Edits here change the binding
// contract — they must land in lock-step on:
//   - sw/runtime (host-side serializers — sw/runtime/graphics.cpp Binning)
//   - sw/kernel  (device-side consumers — gfx_draw3d/gfx_raster kernels)
//   - sim/simx   (host hardware mirror  — sw/common/gfx_ff_model.cpp)
//   - hw/rtl     (RTL packed types)
//
// Single source of truth: both sw/kernel/include/vx_graphics.h (public
// SDK kernel header) and sw/common/gfx_ff_model.h (simx-internal mirror)
// include this file. Lives in sw/common/ because the isolation rule
// forbids simx from reaching into sw/kernel/include/; installed
// alongside the public kernel headers because vx_graphics.h depends on it.

#pragma once

#include <stdint.h>
#include <type_traits>
#include <VX_types.h>

// Graphics-ABI helper values derived from the VX_types leaves. The leaves
// (dim/subpixel/depth/stencil widths) are the contract; these coordinate/mask
// derivatives live with the ABI types rather than being exported as generated
// macros. The RTL derives the same values in VX_tex_define.vh / VX_om_pkg.
#define TEX_FXD_FRAC    (VX_TEX_DIM_BITS + VX_TEX_SUBPIXEL_BITS)
#define OM_DEPTH_MASK   ((1u << VX_OM_DEPTH_BITS) - 1)
#define OM_STENCIL_MASK ((1u << VX_OM_STENCIL_BITS) - 1)

namespace vortex {
namespace graphics {

///////////////////////////////////////////////////////////////////////////////
// On-wire fixed-point type. F is the number of fractional bits.
// Trivially-copyable: the ABI is just the int32_t bits. Includes full
// arithmetic so host/device code can compute directly in fixed-point
// (matches cocogfx::TFixed<F> semantics, but self-contained — no external
// header dependency).
///////////////////////////////////////////////////////////////////////////////

template <int F>
struct fixed_t {
  static constexpr int     FRAC = F;
  static constexpr int32_t ONE  = int32_t(1) << F;
  static constexpr int32_t HALF = int32_t(1) << (F - 1);
  static constexpr int32_t MASK = ONE - 1;

  int32_t bits;

  constexpr fixed_t() : bits(0) {}
  constexpr explicit fixed_t(int v)
      : bits(shl(v, F)) {}
  constexpr explicit fixed_t(float f)
    : bits(static_cast<int32_t>(f * static_cast<float>(ONE))) {}

  // Q-format conversion from a different fractional-bit-count fixed_t.
  // Right-shift loses precision (intentional, matches cocogfx::TFixed's
  // converting-ctor behaviour); left-shift extends precision losslessly.
  template <int F2>
  constexpr explicit fixed_t(fixed_t<F2> other)
      : bits(F >= F2 ? shl(other.bits, F - F2)
                     : (other.bits >> (F2 - F))) {}

  // A left shift of the two's-complement bits: shifting a negative int32_t
  // is undefined, its unsigned bits are not.
  static constexpr int32_t shl(int32_t v, int n) {
    return static_cast<int32_t>(static_cast<uint32_t>(v) << n);
  }

  static constexpr fixed_t make(int32_t raw) {
    fixed_t x; x.bits = raw; return x;
  }
  constexpr int32_t data() const { return bits; }

  // Explicit float conversion (Q?.F → float). Used by kernel-side
  // reciprocal math where the bcoord CSR readback feeds a 1/(F0+F1+F2)
  // reciprocal.
  constexpr explicit operator float() const {
    return static_cast<float>(bits) / static_cast<float>(ONE);
  }

  // Explicit integral conversion (Q?.F → integer, integer-part only).
  // Drops the F fractional bits. Used by kernel-side OM writes that
  // pack interpolated color/depth into uint8_t/uint32_t output words.
  template <typename T,
            typename = std::enable_if_t<std::is_integral_v<T>>>
  constexpr explicit operator T() const {
    return static_cast<T>(bits >> F);
  }

  // Arithmetic
  constexpr fixed_t operator+(fixed_t r) const { return make(bits + r.bits); }
  constexpr fixed_t operator-(fixed_t r) const { return make(bits - r.bits); }
  constexpr fixed_t operator-()           const { return make(-bits); }
  constexpr fixed_t operator*(int r)      const { return make(bits * r); }
  constexpr fixed_t operator*(fixed_t r)  const {
    return make(static_cast<int32_t>(
        (static_cast<int64_t>(bits) * r.bits) >> F));
  }
  constexpr fixed_t operator/(fixed_t r) const {
    return make(static_cast<int32_t>(
        static_cast<int64_t>(static_cast<uint64_t>(static_cast<int64_t>(bits)) << F) / r.bits));
  }

  // Shifts
  constexpr fixed_t operator<<(int n) const { return make(shl(bits, n)); }
  constexpr fixed_t operator>>(int n) const { return make(bits >> n); }

  // Compound
  fixed_t& operator+=(fixed_t r) { bits += r.bits; return *this; }
  fixed_t& operator-=(fixed_t r) { bits -= r.bits; return *this; }

  // Comparison
  constexpr bool operator==(fixed_t r) const { return bits == r.bits; }
  constexpr bool operator!=(fixed_t r) const { return bits != r.bits; }
  constexpr bool operator< (fixed_t r) const { return bits <  r.bits; }
  constexpr bool operator<=(fixed_t r) const { return bits <= r.bits; }
  constexpr bool operator> (fixed_t r) const { return bits >  r.bits; }
  constexpr bool operator>=(fixed_t r) const { return bits >= r.bits; }
};

template <int F>
constexpr fixed_t<F> operator*(int l, fixed_t<F> r) { return r * l; }

// RASTER uses Q15.16 for edge equations and Q7.24 for attribute deltas.
using fixed16_t = fixed_t<16>;
using fixed24_t = fixed_t<24>;

using FloatE = fixed16_t;
using FloatA = fixed24_t;

struct vec2e_t { FloatE x, y; };
struct vec3e_t { FloatE x, y, z; };

///////////////////////////////////////////////////////////////////////////////
// On-wire RASTER buffer layout (host writes, hardware reads)
///////////////////////////////////////////////////////////////////////////////

struct rast_bbox_t {
  uint32_t left, right, top, bottom;
};

struct rast_tile_header_t {
  uint16_t tile_x, tile_y, pids_offset, pids_count;
};

// gfx_v2 coarse-bin header. On-device binning groups prims into 128 px
// bins (VX_CFG_RASTER_BIN_LOG_SIZE) and the RASTER front end descends
// bin -> block -> quad. One header per bin, in bin_id order (bin_x/bin_y
// decoded so the front end needs no divide). pids_offset is an absolute index
// into the sorted_pids array that follows the dense header block
// (pid_addr = tbuf + num_bins*sizeof(rast_bin_header_t) + pids_offset*4); the
// 32-bit fields lift the 16-bit tile-header limits the coarse bins would hit.
struct rast_bin_header_t {
  uint16_t bin_x, bin_y;     // bin coords (x BIN_SIZE = pixel origin fed to te)
  uint32_t pids_offset;      // start index into the sorted pid array
  uint32_t pids_count;       // prims overlapping this bin
};

// Primitives one RASTER pass can address. The unit carries a primitive's index
// in VX_RASTER_PID_BITS bits from the bin's pid list to the fragment payload, so
// a pass's pids lie in [0, GFX_RASTER_MAX_PRIMS) and no bin lists more than
// GFX_RASTER_MAX_PRIMS of them. A draw with more primitives runs as consecutive
// passes, each binned over its own primitive records.
#define GFX_RASTER_MAX_PRIMS (1u << VX_RASTER_PID_BITS)

struct rast_attrib_t {
  FloatA x, y, z;
};

// Attribute planes carried per primitive (Q7.24 barycentric deltas {a0-a2,
// a1-a2, a2}). Depth `z` is a screen-space affine plane (correct as-is). The
// generic varying planes r,g,b,a,u,v,w0..w5 carry the *perspective-premultiplied*
// attribute a·(1/w); `rhw` carries the (max-normalized) 1/w plane. The FS
// interpolates all planes affinely in screen space, then divides the varying
// planes by the interpolated 1/w to recover the perspective-correct attribute.
// The 1/w values are normalized by their per-triangle max in setup so the
// stored fixed-point stays in range (the scale cancels in the FS divide); when
// w is constant this reduces exactly to plain affine interpolation. Setup also
// folds an extra common power-of-2 downscale into 1/w when a premultiplied
// varying would exceed FloatA's Q7.24 range (large tiling/wrap UV), which
// likewise cancels in the FS divide — so tiled UV well beyond 1.0 stays exact.
//
// These planes carry the native (setup_vertex_t) path's varyings. A draw fed from
// VS output records leaves them unset, except r.x, which holds the depth bias
// (SETUP_PRIM_DEPTH_BIAS): its fragment stage interpolates the records directly
// through rast_vary_t (gfx_frontend_abi.h). `z` is always set.
struct rast_attribs_t {
  rast_attrib_t z, r, g, b, a, u, v, rhw, w0, w1, w2, w3, w4, w5;
};

// The rectangle the primitive's coverage is confined to, in pixels, packed as the
// VX_DCR_RASTER_SCISSOR_X/Y registers are: {right[31:16], left[15:0]} and
// {bottom[31:16], top[15:0]}, right and bottom exclusive. RASTER tests every pixel
// against its intersection with the DCR rectangle, so per-primitive viewport and
// scissor selection costs no register table.
#define RAST_SCISSOR_PACK(lo, hi) ((((uint32_t)(hi) & 0xffffu) << 16) | ((uint32_t)(lo) & 0xffffu))
#define RAST_SCISSOR_LO(w) ((w) & 0xffffu)
#define RAST_SCISSOR_HI(w) ((w) >> 16)

// Per-primitive scalars the fragment shader needs but the raster hardware does
// not. They sit AFTER the attribute planes on purpose: RASTER fetches only words
// 0..13 (the scissor rectangle, the three edges and the depth plane) and finds
// primitive N through the VX_DCR_RASTER_PBUF_STRIDE DCR, so trailing fields cost
// stride and nothing else.
//
//   facing    1 = the source triangle wound backwards, 0 = forwards. EdgeEquation
//             flips the edges so the interior is positive either way, which
//             destroys the winding; gl_FrontFacing is this bit, recorded before
//             the flip.
//   rhw_scale the combined factor the `rhw` plane is premultiplied by (the
//             per-triangle max normalization times the power-of-2 range fold).
//             It cancels in the FS's interp(a*rhw)/interp(rhw) divide, so a
//             varying never needs it -- but gl_FragCoord.w reads the rhw plane
//             ALONE and must undo it: 1/w = interp(rhw) / rhw_scale. Zero when
//             every vertex w was zero.
struct rast_prim_t {
  uint32_t scissor_x;
  uint32_t scissor_y;
  vec3e_t        edges[3];
  rast_attribs_t attribs;
  uint32_t       facing;
  float          rhw_scale;
};

///////////////////////////////////////////////////////////////////////////////
// Fragment-wave payload.
//
// One lane is one pixel, and a 2x2 pixel quad is four adjacent lanes. Each lane
// gets its OWN pixel position and the primitive it belongs to; it recomputes the
// per-corner edge values from the primitive edges and its position.
//
// A lane whose pixel the primitive misses is a HELPER: it runs the shader anyway,
// so that its covered neighbours in the quad have a value to shuffle when they
// take a derivative (vx_quad_ddx/ddy, and hence the texture LOD). `covered` is
// what says whether the lane may export its result — never the thread mask.
///////////////////////////////////////////////////////////////////////////////
// A quad is 2x2 pixels, so a quad group is four adjacent lanes. Lane l holds
// sub-pixel sub = l & (VX_FRAG_QUAD_LANES-1), at (2*qx + (sub&1), 2*qy + (sub>>1)).
// The quad SHFL that carries a derivative permutes within this group, so a warp
// must be a whole number of groups.
#define VX_FRAG_QUAD_LANES 4

#define VX_FRAG_POS_X(pos)       ((pos) & 0xffff)
#define VX_FRAG_POS_Y(pos)       (((pos) >> 16) & 0x7fff)
#define VX_FRAG_POS_COVERED(pos) (((pos) >> 31) & 1)

struct frag_payload_t {
  uint32_t pos;                 // x[15:0] | y[30:16] | covered[31]
  uint32_t pid;                 // primitive id
};

///////////////////////////////////////////////////////////////////////////////
// 8-bit-per-channel pixel helpers (kernel FS color packing + host blending)
///////////////////////////////////////////////////////////////////////////////

static inline void Unpack8888(uint32_t texel, uint32_t* lo, uint32_t* hi) {
  *lo = texel & 0x00ff00ff;
  *hi = (texel >> 8) & 0x00ff00ff;
}

static inline uint32_t Pack8888(uint32_t lo, uint32_t hi) {
  return (hi << 8) | lo;
}

// Texel blend by an 8-bit subtexel fraction: the weight is f/256 (Vulkan
// subTexelPrecisionBits = 8), rounded to nearest. A lane peaks at
// 255*256 + 128 < 2^16, so the two packed lanes never carry into each other.
static inline uint32_t Lerp8888(uint32_t a, uint32_t b, uint32_t f) {
  uint32_t p = a * (0x100 - f) + b * f + 0x00800080;
  return (p >> 8) & 0x00ff00ff;
}

} // namespace graphics
} // namespace vortex
