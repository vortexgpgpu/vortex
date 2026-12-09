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

// gfx_v2 rasterizer coverage math — the single source of truth shared by the
// host fixed-function RASTER model (sw/common/gfx_ff_model.cpp) and the
// on-device SIMT software fallback (sw/common/gfx_sw.h rast_walk_sw). The
// recursive tile→quad edge-equation walk here produces the exact same covered
// quads (pos_mask + per-fragment edge values) on both sides, so the SW path
// matches the FF unit bit-for-bit because it IS the same code.
//
// Freestanding: edge coefficients are vx_gfx_abi.h fixed_t<16> (self-contained,
// no <cmath>), so this compiles for the baremetal device. The emit callback is a
// template so the FF model forwards to its shader callback while the device path stages
// quads into the graphics register window — no shared allocation/ABI coupling.

#pragma once

#include <VX_types.h>
#include <gfx_sw_abi.h> // GFX_MSAA4_SAMPLE_DX16/DY16
#include <stdint.h>
#include <vx_gfx_abi.h> // vec3e_t / FloatE (fixed_t<16>)

namespace gfx_rast {

using vortex::graphics::vec3e_t;
using vortex::graphics::FloatE;

// Cached scissor + tile geometry for one primitive walk (the SW mirror of
// the raster DCR scissor + the RASTER tile/block log sizes).
struct RastConfig {
  uint32_t tile_logsize;     // top-level tile = 1 << tile_logsize pixels per side
  uint32_t scissor_left;
  uint32_t scissor_top;
  uint32_t scissor_right;
  uint32_t scissor_bottom;
};

// The walk's rectangle narrowed to a primitive's own (rast_prim_t::scissor_x/y),
// as RASTER intersects its DCR rectangle with the record's.
static inline RastConfig rast_prim_config(const RastConfig &cfg, uint32_t scissor_x,
                                          uint32_t scissor_y) {
  RastConfig c = cfg;
  const uint32_t l = RAST_SCISSOR_LO(scissor_x), r = RAST_SCISSOR_HI(scissor_x);
  const uint32_t t = RAST_SCISSOR_LO(scissor_y), b = RAST_SCISSOR_HI(scissor_y);
  c.scissor_left = c.scissor_left > l ? c.scissor_left : l;
  c.scissor_right = c.scissor_right < r ? c.scissor_right : r;
  c.scissor_top = c.scissor_top > t ? c.scissor_top : t;
  c.scissor_bottom = c.scissor_bottom < b ? c.scissor_bottom : b;
  return c;
}

// Per-edge dx/dy steps and trivial-reject extents for a primitive.
struct delta_t {
  vec3e_t dx;
  vec3e_t dy;
  vec3e_t extents;
};

static inline FloatE fx_zero() { return FloatE(0); }

// Edge function value at pixel (x, y): e.x*x + e.y*y + e.z (fixed-point).
static inline FloatE EvalEdgeFunction(const vec3e_t& e, int x, int y) {
  return (e.x * x) + (e.y * y) + e.z;
}

// Largest positive corner contribution of one edge over a unit step — used to
// trivially reject a tile when even its best corner is outside the edge.
static inline FloatE CalcEdgeExtents(const vec3e_t& e) {
  FloatE z = fx_zero();
  return (e.y >= z) ? ((e.x >= z) ? (e.x + e.y) : e.y)
                    : ((e.x >= z) ? e.x : z);
}

static inline FloatE ShiftLeft(const FloatE& value, uint32_t dist) {
  return value << static_cast<int>(dist);
}

// Edge values at a pixel's top-left corner from those at its centre. Multisample
// positions lie up to half a pixel either side of the centre, so an MSAA reject
// test bounds the footprint from the corner. Halving rounds down, which only
// loosens the test.
static inline vec3e_t rast_msaa_corner(const vec3e_t &centre, const delta_t &delta) {
  return {centre.x - ((delta.dx.x + delta.dy.x) >> 1),
          centre.y - ((delta.dx.y + delta.dy.y) >> 1),
          centre.z - ((delta.dx.z + delta.dy.z) >> 1)};
}

// Emit one covered 2x2 quad. mask = per-fragment coverage (frag p = j*2+i);
// bcoords[p] = edge values at that fragment. quad origin in pixels = (x, y).
template <typename Emit>
static inline void rast_emit_quad(const RastConfig& cfg, uint32_t x, uint32_t y,
                                  uint32_t pid, const vec3e_t& edges,
                                  const delta_t& delta, Emit&& emit) {
  FloatE z = fx_zero();
  // Trivial-reject the quad.
  if ((edges.x + ShiftLeft(delta.extents.x, 1)) < z
   || (edges.y + ShiftLeft(delta.extents.y, 1)) < z
   || (edges.z + ShiftLeft(delta.extents.z, 1)) < z)
    return;

  vec3e_t bcoords[4];
  uint32_t mask = 0;
  // Vulkan top-left fill rule: a sample exactly on an edge is covered only if
  // that edge is a top or left edge (gradient A > 0, or A == 0 && B > 0);
  // otherwise the boundary sample belongs to the abutting triangle. Per-edge
  // gradients are (dx, dy); classify once. Guarantees shared edges are covered
  // exactly once (the two triangles see opposite-sign edge gradients).
  bool tl0 = (delta.dx.x > z) || (delta.dx.x == z && delta.dy.x > z);
  bool tl1 = (delta.dx.y > z) || (delta.dx.y == z && delta.dy.y > z);
  bool tl2 = (delta.dx.z > z) || (delta.dx.z == z && delta.dy.z > z);
  for (uint32_t j = 0; j < 2; ++j) {
    for (uint32_t i = 0; i < 2; ++i) {
      FloatE ee0 = edges.x + (delta.dx.x * int(i)) + (delta.dy.x * int(j));
      FloatE ee1 = edges.y + (delta.dx.y * int(i)) + (delta.dy.y * int(j));
      FloatE ee2 = edges.z + (delta.dx.z * int(i)) + (delta.dy.z * int(j));
      bool in0 = tl0 ? (ee0 >= z) : (ee0 > z);
      bool in1 = tl1 ? (ee1 >= z) : (ee1 > z);
      bool in2 = tl2 ? (ee2 >= z) : (ee2 > z);
      bool coverage = (in0 && in1 && in2
                    && (x + i) >= cfg.scissor_left && (x + i) < cfg.scissor_right
                    && (y + j) >= cfg.scissor_top  && (y + j) < cfg.scissor_bottom);
      uint32_t p = j * 2 + i;
      mask |= (uint32_t(coverage) << p);
      bcoords[p].x = ee0;
      bcoords[p].y = ee1;
      bcoords[p].z = ee2;
    }
  }
  if (mask) {
    uint32_t quad_x = x / 2;
    uint32_t quad_y = y / 2;
    uint32_t pos_mask = (quad_y << (4 + VX_RASTER_DIM_BITS - 1)) | (quad_x << 4) | mask;
    emit(pos_mask, bcoords, pid);
  }
}

// ── MSAA: 4x multisample coverage ────────────────────────────────────────────
// 4x rotated-grid sample pattern (the D3D/GL-standard 4X positions), expressed
// as sub-sample offsets in fixed_t<16> (1/16-pixel grid) from the pixel centre:
// setup folds the half-pixel offset into the edge constants, so the per-pixel
// edge values from the walk are already evaluated at the centre.
//   s0 (6,2) s1 (14,6) s2 (2,10) s3 (10,14)  [from the pixel corner, 1/16 px]
static constexpr int RAST_MSAA_SAMPLES = 4;

struct SampleOff { FloatE dx, dy; };

static inline const SampleOff* rast_msaa_offsets() {
  // n/16 in fixed_t<16> is raw n<<12.
  static constexpr int dx16[RAST_MSAA_SAMPLES] = GFX_MSAA4_SAMPLE_DX16;
  static constexpr int dy16[RAST_MSAA_SAMPLES] = GFX_MSAA4_SAMPLE_DY16;
  static const SampleOff k[RAST_MSAA_SAMPLES] = {
      {FloatE::make(dx16[0] * (1 << 12)), FloatE::make(dy16[0] * (1 << 12))},
      {FloatE::make(dx16[1] * (1 << 12)), FloatE::make(dy16[1] * (1 << 12))},
      {FloatE::make(dx16[2] * (1 << 12)), FloatE::make(dy16[2] * (1 << 12))},
      {FloatE::make(dx16[3] * (1 << 12)), FloatE::make(dy16[3] * (1 << 12))},
  };
  return k;
}

// Per-pixel MSAA coverage mask: bit k set iff sample k is inside all three
// edges. `edges` are the primitive's edge coefficients ({a,b,c} each); `base`
// is the edge-function values at the pixel centre (i.e. the bcoords entry the
// walk emits). The sub-sample value is
// base_i + a_i*dx + b_i*dy = f_i(x+dx, y+dy).
//
// The offsets are whole sixteenths, so a*dx + b*dy is (a*DX16 + b*DY16) / 16:
// a 32-bit multiply by a small constant and one flooring shift. Setup
// normalizes |a|,|b| <= 1.0, so the sum stays below 2^20.
// WORKAROUND: the fixed_t*fixed_t form widens to a 64-bit multiply that
// llvm-vortex's RISC-V SelectionDAG miscompiles on rv32 at -O1 and above (the
// -2/16 terms are dropped).
// Proper fix: correct the rv32 lowering of that 64-bit multiply in llvm-vortex.
static inline uint32_t rast_sample_mask(const vec3e_t edges[3], const vec3e_t& base) {
  FloatE z = fx_zero();
  static constexpr int dx16[RAST_MSAA_SAMPLES] = GFX_MSAA4_SAMPLE_DX16;
  static constexpr int dy16[RAST_MSAA_SAMPLES] = GFX_MSAA4_SAMPLE_DY16;
  // top-left fill rule (mirror of rast_emit_quad's single-sample path): a
  // sample exactly on an edge is covered only if that edge is a top/left edge
  // (gradient A > 0, or A == 0 && B > 0); otherwise the boundary sample belongs
  // to the abutting triangle. Per-edge gradients are (a, b) = (edges[i].x,
  // edges[i].y). Applying the same test per-sample keeps a shared edge covered
  // exactly once under 4x (the two triangles see opposite-sign gradients).
  bool tl0 = (edges[0].x > z) || (edges[0].x == z && edges[0].y > z);
  bool tl1 = (edges[1].x > z) || (edges[1].x == z && edges[1].y > z);
  bool tl2 = (edges[2].x > z) || (edges[2].x == z && edges[2].y > z);
  uint32_t mask = 0;
  for (int k = 0; k < RAST_MSAA_SAMPLES; ++k) {
    FloatE e0 = base.x + ((edges[0].x * dx16[k] + edges[0].y * dy16[k]) >> 4);
    FloatE e1 = base.y + ((edges[1].x * dx16[k] + edges[1].y * dy16[k]) >> 4);
    FloatE e2 = base.z + ((edges[2].x * dx16[k] + edges[2].y * dy16[k]) >> 4);
    bool in0 = tl0 ? (e0 >= z) : (e0 > z);
    bool in1 = tl1 ? (e1 >= z) : (e1 > z);
    bool in2 = tl2 ? (e2 >= z) : (e2 > z);
    if (in0 && in1 && in2)
      mask |= (1u << k);
  }
  return mask;
}

// MSAA leaf: emit a quad whenever ANY sample of ANY fragment is covered (so a
// pixel whose center is outside the triangle but whose samples are inside is not
// dropped — the conservative-coverage requirement). Calls
// emit(pos_mask, bcoords[4], sample_masks[4], pid) — sample_masks[p] = the 4-bit
// MSAA coverage of fragment p (0 for uncovered fragments).
template <typename Emit>
static inline void rast_emit_quad_msaa(const RastConfig& cfg, uint32_t x, uint32_t y,
                                       uint32_t pid, const vec3e_t& edges,
                                       const delta_t& delta, Emit&& emit) {
  FloatE z = fx_zero();
  // Conservative trivial-reject over the quad's footprint [x,x+2), which holds
  // every sample position.
  const vec3e_t corner = rast_msaa_corner(edges, delta);
  if ((corner.x + ShiftLeft(delta.extents.x, 1)) < z || (corner.y + ShiftLeft(delta.extents.y, 1)) < z || (corner.z + ShiftLeft(delta.extents.z, 1)) < z) {
    return;
  }

  // Reconstruct the edge coefficients ({a,b}) from the deltas for sampling.
  vec3e_t ecoef[3] = {
    { delta.dx.x, delta.dy.x, z },
    { delta.dx.y, delta.dy.y, z },
    { delta.dx.z, delta.dy.z, z }
  };

  vec3e_t bcoords[4];
  uint32_t sample_masks[4];
  uint32_t any = 0;
  for (uint32_t j = 0; j < 2; ++j) {
    for (uint32_t i = 0; i < 2; ++i) {
      uint32_t p = j * 2 + i;
      vec3e_t base{ edges.x + (delta.dx.x * int(i)) + (delta.dy.x * int(j)),
                    edges.y + (delta.dx.y * int(i)) + (delta.dy.y * int(j)),
                    edges.z + (delta.dx.z * int(i)) + (delta.dy.z * int(j)) };
      bcoords[p] = base;
      bool in_scissor = (x + i) >= cfg.scissor_left && (x + i) < cfg.scissor_right
                     && (y + j) >= cfg.scissor_top  && (y + j) < cfg.scissor_bottom;
      uint32_t m = in_scissor ? rast_sample_mask(ecoef, base) : 0u;
      sample_masks[p] = m;
      any |= m;
    }
  }
  if (any) {
    uint32_t quad_x = x / 2, quad_y = y / 2;
    uint32_t pos_mask = (quad_y << (4 + VX_RASTER_DIM_BITS - 1)) | (quad_x << 4);
    emit(pos_mask, bcoords, sample_masks, pid);
  }
}

// Recursive Morton-DFS tile subdivision: reject tiles outside the primitive,
// recurse to four sub-tiles, and run `leaf(cfg, x, y, pid, edges, delta)` at each
// 2x2-quad leaf. The leaf decides per-quad coverage (single-sample or MSAA).
// `msaa` bounds each tile from its corner instead of its first pixel centre.
template <typename Leaf>
static inline void rast_walk_tile(const RastConfig &cfg, uint32_t tileLogSize,
                                  uint32_t x, uint32_t y, uint32_t pid,
                                  const vec3e_t &edges, const delta_t &delta,
                                  Leaf &&leaf, bool msaa = false) {
  FloatE z = fx_zero();
  // Trivial-reject the whole tile.
  const vec3e_t lo = msaa ? rast_msaa_corner(edges, delta) : edges;
  if ((lo.x + ShiftLeft(delta.extents.x, tileLogSize)) < z || (lo.y + ShiftLeft(delta.extents.y, tileLogSize)) < z || (lo.z + ShiftLeft(delta.extents.z, tileLogSize)) < z) {
    return;
  }

  if (tileLogSize > 1) {
    --tileLogSize;
    uint32_t subTileSize = 1u << tileLogSize;
    // top-left
    rast_walk_tile(cfg, tileLogSize, x, y, pid, edges, delta, leaf, msaa);
    // top-right
    {
      vec3e_t s{ edges.x + ShiftLeft(delta.dx.x, tileLogSize),
                 edges.y + ShiftLeft(delta.dx.y, tileLogSize),
                 edges.z + ShiftLeft(delta.dx.z, tileLogSize) };
      rast_walk_tile(cfg, tileLogSize, x + subTileSize, y, pid, s, delta, leaf, msaa);
    }
    // bottom-left
    {
      vec3e_t s{ edges.x + ShiftLeft(delta.dy.x, tileLogSize),
                 edges.y + ShiftLeft(delta.dy.y, tileLogSize),
                 edges.z + ShiftLeft(delta.dy.z, tileLogSize) };
      rast_walk_tile(cfg, tileLogSize, x, y + subTileSize, pid, s, delta, leaf, msaa);
    }
    // bottom-right
    {
      vec3e_t s{ edges.x + ShiftLeft(delta.dx.x, tileLogSize) + ShiftLeft(delta.dy.x, tileLogSize),
                 edges.y + ShiftLeft(delta.dx.y, tileLogSize) + ShiftLeft(delta.dy.y, tileLogSize),
                 edges.z + ShiftLeft(delta.dx.z, tileLogSize) + ShiftLeft(delta.dy.z, tileLogSize) };
      rast_walk_tile(cfg, tileLogSize, x + subTileSize, y + subTileSize, pid, s, delta, leaf, msaa);
    }
  } else {
    leaf(cfg, x, y, pid, edges, delta);
  }
}

// Walk one primitive: build the per-edge deltas + start values at the tile
// origin (x, y), then recurse. `edges[i]` = {a, b, c} of edge i. `emit` is
// called once per covered quad as emit(pos_mask, const vec3e_t bcoords[4], pid).
template <typename Emit>
static inline void rast_walk_primitive(const RastConfig& cfg, uint32_t x, uint32_t y,
                                       uint32_t pid, const vec3e_t edges[3], Emit&& emit) {
  delta_t delta{
    { edges[0].x, edges[1].x, edges[2].x },
    { edges[0].y, edges[1].y, edges[2].y },
    { CalcEdgeExtents(edges[0]), CalcEdgeExtents(edges[1]), CalcEdgeExtents(edges[2]) }
  };
  vec3e_t value{
    EvalEdgeFunction(edges[0], x, y),
    EvalEdgeFunction(edges[1], x, y),
    EvalEdgeFunction(edges[2], x, y)
  };
  rast_walk_tile(cfg, cfg.tile_logsize, x, y, pid, value, delta,
    [&](const RastConfig& c, uint32_t qx, uint32_t qy, uint32_t qpid,
        const vec3e_t& e, const delta_t& d) {
      rast_emit_quad(c, qx, qy, qpid, e, d, emit);
    });
}

// MSAA walk: same tile recursion, but the leaf emits per-sample coverage (a quad
// survives if any sample is covered). `emit` is called as
// emit(pos_mask, const vec3e_t bcoords[4], const uint32_t sample_masks[4], pid).
template <typename Emit>
static inline void rast_walk_primitive_msaa(const RastConfig& cfg, uint32_t x, uint32_t y,
                                            uint32_t pid, const vec3e_t edges[3], Emit&& emit) {
  delta_t delta{
    { edges[0].x, edges[1].x, edges[2].x },
    { edges[0].y, edges[1].y, edges[2].y },
    { CalcEdgeExtents(edges[0]), CalcEdgeExtents(edges[1]), CalcEdgeExtents(edges[2]) }
  };
  vec3e_t value{
    EvalEdgeFunction(edges[0], x, y),
    EvalEdgeFunction(edges[1], x, y),
    EvalEdgeFunction(edges[2], x, y)
  };
  rast_walk_tile(cfg, cfg.tile_logsize, x, y, pid, value, delta, [&](const RastConfig &c, uint32_t qx, uint32_t qy, uint32_t qpid, const vec3e_t &e, const delta_t &d) { rast_emit_quad_msaa(c, qx, qy, qpid, e, d, emit); }, true);
}

} // namespace gfx_rast
