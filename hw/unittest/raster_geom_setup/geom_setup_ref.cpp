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

// C reference and constrained-random stimulus for the geometry front end's
// triangle setup engine (VX_raster_geom_setup). The reference is the setup
// source itself (gfx_setup::setup_triangle, coverage only, then setup_scissor),
// built as the SimX model builds it: binary32, no contraction, conversions
// saturating as the device's (GFX_SETUP_DEVICE_CVT), divisions as the engine's
// (setup_div_geom). Shared by the Verilator
// testbench (main.cpp) and the generator's own transcription check
// (hw/scripts/geom_setup_gen.py --check, through ctypes).

#define GFX_SETUP_DEVICE_CVT 1
#define GFX_SETUP_GEOM_DIV 1
#include "geom_setup_ref.h"
#include <gfx_setup.h>

#include <cmath>
#include <cstring>
#include <random>

using namespace gfx_setup;

namespace {

float f(uint32_t b) {
  float x;
  std::memcpy(&x, &b, 4);
  return x;
}
uint32_t u(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return b;
}

} // namespace

extern "C" void geom_setup_ref(const uint32_t *in, uint32_t *out) {
  setup_vertex_t v[3];
  std::memset(v, 0, sizeof(v));
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < 4; ++c) {
      v[k].pos[c] = f(in[GS_IN_V0X + 4 * k + c]);
    }
  }
  setup_viewport_t vp;
  vp.sx = f(in[GS_IN_VP_SX]);
  vp.tx = f(in[GS_IN_VP_TX]);
  vp.sy = f(in[GS_IN_VP_SY]);
  vp.ty = f(in[GS_IN_VP_TY]);
  vp.minz = f(in[GS_IN_VP_MINZ]);
  vp.maxz = f(in[GS_IN_VP_MAXZ]);
  vp.halfz = in[GS_IN_VP_HALFZ];
  setup_depth_bias_t b;
  b.enable = in[GS_IN_BIAS_EN];
  b.float_depth = in[GS_IN_BIAS_FLOAT];
  b.constant = f(in[GS_IN_BIAS_CONST]);
  b.slope = f(in[GS_IN_BIAS_SLOPE]);
  b.clamp = f(in[GS_IN_BIAS_CLAMP]);
  rast_prim_t prim{}; // all zero bits, as pipe_zero leaves a record
  setup_bbox_t bb{};
  bool kept = setup_triangle<setup_div_geom>(
      v[0], v[1], v[2], (int)in[GS_IN_WIDTH], (int)in[GS_IN_HEIGHT], SETUP_NEAR, SETUP_FAR, prim, bb,
      in[GS_IN_CULL], in[GS_IN_VP_EN] ? &vp : nullptr,
      in[GS_IN_FRONT_NEG] ? SETUP_FRONT_NEGATIVE : SETUP_FRONT_POSITIVE, true, &b, f(in[GS_IN_ZBIAS]));
  if (kept) {
    kept = setup_scissor(prim, bb, in[GS_IN_SCISSOR_X], in[GS_IN_SCISSOR_Y]);
  }
  std::memset(out, 0, GS_OUT_COUNT * sizeof(uint32_t));
  out[GS_OUT_KEPT] = kept;
  out[GS_OUT_FACING] = prim.facing;
  out[GS_OUT_BBL] = bb.bbL;
  out[GS_OUT_BBR] = bb.bbR;
  out[GS_OUT_BBT] = bb.bbT;
  out[GS_OUT_BBB] = bb.bbB;
  for (int i = 0; i < 3; ++i) {
    out[GS_OUT_EDGE0_X + 3 * i + 0] = (uint32_t)prim.edges[i].x.data();
    out[GS_OUT_EDGE0_X + 3 * i + 1] = (uint32_t)prim.edges[i].y.data();
    out[GS_OUT_EDGE0_X + 3 * i + 2] = (uint32_t)prim.edges[i].z.data();
  }
  out[GS_OUT_Z_A] = (uint32_t)prim.attribs.z.x.data();
  out[GS_OUT_Z_B] = (uint32_t)prim.attribs.z.y.data();
  out[GS_OUT_Z_C] = (uint32_t)prim.attribs.z.z.data();
  out[GS_OUT_ZBIAS_Q] = (uint32_t)SETUP_PRIM_DEPTH_BIAS(prim).data();
  out[GS_OUT_ZF_A] = (uint32_t)SETUP_PRIM_ZFLOAT_PLANE(prim).x.data();
  out[GS_OUT_ZF_B] = (uint32_t)SETUP_PRIM_ZFLOAT_PLANE(prim).y.data();
  out[GS_OUT_ZF_C] = (uint32_t)SETUP_PRIM_ZFLOAT_PLANE(prim).z.data();
  out[GS_OUT_ZO_X] = (uint32_t)SETUP_PRIM_ZFLOAT_ORIGIN(prim).x.data();
  out[GS_OUT_ZO_Y] = (uint32_t)SETUP_PRIM_ZFLOAT_ORIGIN(prim).y.data();
}

// The engine's reciprocal and fused multiply-adds on bit patterns, for the
// generator's numpy evaluation (geom_setup_vectors.golden).
extern "C" uint32_t geom_setup_rcp(uint32_t a) { return u(setup_div_geom::rcp(f(a))); }
extern "C" uint32_t geom_setup_fmadd(uint32_t a, uint32_t b, uint32_t c) {
  return u(__builtin_fmaf(f(a), f(b), f(c)));
}
extern "C" uint32_t geom_setup_fnmsub(uint32_t a, uint32_t b, uint32_t c) {
  return u(__builtin_fmaf(-f(a), f(b), f(c)));
}

// Which outputs differ (bit i set for output i), with float outputs compared as
// equal when both are NaN: the host propagates NaN payloads and signs where the
// device and the RTL return the canonical NaN. A culled triangle compares its
// kept bit alone.
extern "C" uint32_t geom_setup_diff(const uint32_t *ref, const uint32_t *dut) {
  if (ref[GS_OUT_KEPT] != dut[GS_OUT_KEPT]) {
    return 1u << GS_OUT_KEPT;
  }
  if (!ref[GS_OUT_KEPT]) {
    return 0;
  }
  uint32_t d = 0;
  for (int i = 0; i < GS_OUT_COUNT; ++i) {
    bool fl = i >= GS_OUT_ZF_A;
    if (fl && std::isnan(f(ref[i])) && std::isnan(f(dut[i]))) {
      continue;
    }
    if (ref[i] != dut[i]) {
      d |= 1u << i;
    }
  }
  return d;
}

namespace {

struct Gen {
  std::mt19937_64 r;
  explicit Gen(uint64_t s)
      : r(s) {}
  uint32_t bits() { return (uint32_t)r(); }
  double uni() { return std::uniform_real_distribution<double>(0.0, 1.0)(r); }
  double range(double a, double b) { return a + (b - a) * uni(); }
  bool chance(double p) { return uni() < p; }
  int pick(int n) { return (int)(r() % (uint64_t)n); }
  float special() {
    static const uint32_t s[] = {
        0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000,
        0x7fc00000, 0xffc00000, 0x7fa00000, 0x00000001, 0x80000001, 0x007fffff,
        0x807fffff, 0x00800000, 0x7f7fffff, 0xff7fffff, 0x35800000 /* 2^-20 */,
        0x358637bd /* 1e-6 */, 0x4b000000 /* 2^23 */, 0x47000000 /* 32768 */};
    return f(s[pick(sizeof(s) / sizeof(s[0]))]);
  }
  float subnormal() { return f((bits() & 0x807fffffu) | (chance(0.1) ? 1u : 0u)); }
};

// One clip-space vertex for a target of W x H pixels whose screen position is
// around (px, py) pixels, at clip w.
void place(float *p, double px, double py, double z, double w, int W, int H) {
  p[0] = (float)((px / W * 2.0 - 1.0) * w);
  p[1] = (float)((py / H * 2.0 - 1.0) * w);
  p[2] = (float)(z * w);
  p[3] = (float)w;
}

} // namespace

// Stimulus vector `idx` of stream `seed` (see the categories below).
extern "C" uint32_t geom_setup_vector(uint64_t seed, uint64_t idx, uint32_t *in) {
  Gen g(seed * 0x9e3779b97f4a7c15ull + idx * 0xbf58476d1ce4e5b9ull + 1);
  std::memset(in, 0, GS_IN_COUNT * sizeof(uint32_t));
  static const int sizes[][2] = {{64, 64}, {128, 128}, {256, 256}, {1920, 1080}, {128, 16}, {256, 1}, {16, 256}, {4096, 4096}, {65535, 65535}, {33, 17}};
  int W, H;
  if (g.chance(0.7)) {
    const int k = g.pick(sizeof(sizes) / sizeof(sizes[0]));
    W = sizes[k][0];
    H = sizes[k][1];
  } else {
    W = 1 + g.pick(8192);
    H = 1 + g.pick(8192);
  }
  in[GS_IN_WIDTH] = W;
  in[GS_IN_HEIGHT] = H;
  in[GS_IN_SCISSOR_X] = g.chance(0.7) ? (0xffffu << 16) : ((uint32_t)g.pick(65536) << 16) | (uint32_t)g.pick(W + 1);
  in[GS_IN_SCISSOR_Y] = g.chance(0.7) ? (0xffffu << 16) : ((uint32_t)g.pick(65536) << 16) | (uint32_t)g.pick(H + 1);
  in[GS_IN_CULL] = g.chance(0.6) ? 0 : (uint32_t)g.pick(4);
  in[GS_IN_FRONT_NEG] = g.pick(2);
  if (g.chance(0.5)) {
    in[GS_IN_VP_EN] = 1;
    const bool flip = g.chance(0.3);
    float sx = (float)(W * 0.5 * (g.chance(0.8) ? 1.0 : g.range(0.1, 3.0)));
    float sy = (float)(H * 0.5 * (g.chance(0.8) ? 1.0 : g.range(0.1, 3.0))) * (flip ? -1.0f : 1.0f);
    float tx = (float)(W * 0.5 + (g.chance(0.8) ? 0.0 : g.range(-W, W)));
    float ty = (float)(H * 0.5 + (g.chance(0.8) ? 0.0 : g.range(-H, H)));
    if (g.chance(0.2)) {
      sx = (float)g.range(-1e5, 1e5) + 0.25f;
      tx = (float)g.range(-1e5, 1e5);
    }
    in[GS_IN_VP_SX] = u(sx);
    in[GS_IN_VP_TX] = u(tx);
    in[GS_IN_VP_SY] = u(sy);
    in[GS_IN_VP_TY] = u(ty);
    const int zk = g.pick(4);
    float mz = zk == 0 ? 0.0f : (float)g.uni(), Mz = zk == 0 ? 0.0f : (zk == 1 ? 1.0f : (float)g.uni());
    in[GS_IN_VP_MINZ] = u(mz);
    in[GS_IN_VP_MAXZ] = u(Mz);
    in[GS_IN_VP_HALFZ] = g.chance(0.7);
  }
  if (g.chance(0.4)) {
    in[GS_IN_BIAS_EN] = 1;
    in[GS_IN_BIAS_FLOAT] = g.pick(2);
    in[GS_IN_BIAS_CONST] = u((float)g.range(-4.0, 4.0) * (g.chance(0.5) ? 1.0f : 1.0f / 16777216.0f));
    in[GS_IN_BIAS_SLOPE] = u((float)g.range(-4.0, 4.0));
    in[GS_IN_BIAS_CLAMP] = u(g.chance(0.4) ? 0.0f : (float)g.range(-1e-3, 1e-3));
  }
  in[GS_IN_ZBIAS] = u(g.chance(0.8) ? 0.0f : (float)g.range(-1e-3, 1e-3));

  float P[3][4];
  uint32_t cat = (uint32_t)g.pick(GS_CAT_COUNT);
  auto zr = [&]() { return g.range(0.0, 1.0); };
  switch (cat) {
  case GS_CAT_ONSCREEN: { // ordinary triangles, from sub-pixel to the whole target
    const double s = std::pow(2.0, g.range(-4.0, std::log2((double)std::max(W, H)) + 1.0));
    const double cx = g.range(0, W), cy = g.range(0, H);
    for (int k = 0; k < 3; ++k) {
      place(P[k], cx + g.range(-s, s), cy + g.range(-s, s), zr(), g.range(0.5, 4.0), W, H);
    }
  } break;
  case GS_CAT_SNAP: { // vertices on and next to the 1/256 grid's rounding points
    for (int k = 0; k < 3; ++k) {
      double px = std::floor(g.range(0, W)) + (g.pick(512) + (g.chance(0.5) ? 0.5 : 0.0)) / 512.0;
      double py = std::floor(g.range(0, H)) + (g.pick(512) + (g.chance(0.5) ? 0.5 : 0.0)) / 512.0;
      place(P[k], px, py, zr(), g.chance(0.5) ? 1.0 : g.range(0.5, 2.0), W, H);
    }
  } break;
  case GS_CAT_WNEAR0: { // a vertex at or near w = 0 (the near clip leaves w >= 0; also beyond)
    const double cx = g.range(0, W), cy = g.range(0, H), s = g.range(1, W);
    for (int k = 0; k < 3; ++k) {
      place(P[k], cx + g.range(-s, s), cy + g.range(-s, s), zr(), g.range(0.5, 4.0), W, H);
    }
    const int k = g.pick(3);
    const double wk[] = {0.0, 1e-6, 1e-3, 1e-12, -1e-6, 1e-38, 2e-45};
    const double w = wk[g.pick(7)] * (g.chance(0.2) ? -1.0 : 1.0);
    P[k][0] = (float)g.range(-1, 1);
    P[k][1] = (float)g.range(-1, 1);
    P[k][2] = (float)(g.chance(0.5) ? 0.0 : g.range(-1, 1) * 1e-6);
    P[k][3] = (float)w;
  } break;
  case GS_CAT_FAR: { // vertices past +-32K px (the snapped edges' float fallback) and far beyond
    for (int k = 0; k < 3; ++k) {
      const double m = std::pow(10.0, g.range(4.0, 9.0)) * (g.chance(0.5) ? 1 : -1);
      place(P[k], g.chance(0.5) ? m : g.range(0, W), g.chance(0.5) ? m * g.range(-1, 1) : g.range(0, H),
            zr(), g.range(0.5, 4.0), W, H);
    }
    if (g.chance(0.3)) { // one vertex in, two out: a sliver crossing the target
      place(P[0], g.range(0, W), g.range(0, H), zr(), 1.0, W, H);
    }
  } break;
  case GS_CAT_SUBNORMAL: { // subnormal coordinates, w, or viewport terms
    const double cx = g.range(0, W), cy = g.range(0, H), s = g.range(1, 64);
    for (int k = 0; k < 3; ++k) {
      place(P[k], cx + g.range(-s, s), cy + g.range(-s, s), zr(), g.range(0.5, 4.0), W, H);
    }
    const int n = 1 + g.pick(4);
    for (int i = 0; i < n; ++i) {
      P[g.pick(3)][g.pick(4)] = g.subnormal();
    }
    if (g.chance(0.3)) {
      in[GS_IN_VP_EN] = 1;
      in[GS_IN_VP_SY] = u(g.subnormal());
      in[GS_IN_VP_SX] = u((float)W * 0.5f);
      in[GS_IN_VP_TX] = u((float)W * 0.5f);
    }
    if (g.chance(0.3)) {
      in[GS_IN_BIAS_EN] = 1;
      in[GS_IN_BIAS_CONST] = u(g.subnormal());
      in[GS_IN_BIAS_SLOPE] = u(g.subnormal());
    }
  } break;
  case GS_CAT_SPECIAL: { // NaN, Inf, zero, extreme finite values
    const double cx = g.range(0, W), cy = g.range(0, H), s = g.range(1, W);
    for (int k = 0; k < 3; ++k) {
      place(P[k], cx + g.range(-s, s), cy + g.range(-s, s), zr(), g.range(0.5, 4.0), W, H);
    }
    const int n = 1 + g.pick(3);
    for (int i = 0; i < n; ++i) {
      P[g.pick(3)][g.pick(4)] = g.special();
    }
    if (g.chance(0.2)) {
      in[GS_IN_ZBIAS] = u(g.special());
    }
    if (g.chance(0.2)) {
      in[GS_IN_BIAS_EN] = 1;
      in[GS_IN_BIAS_SLOPE] = u(g.special());
    }
  } break;
  case GS_CAT_DEGENERATE: { // repeated vertices, collinear, zero area once snapped
    const double cx = g.range(0, W), cy = g.range(0, H), s = g.range(0.001, 100);
    place(P[0], cx, cy, zr(), 1.0, W, H);
    const int kind = g.pick(3);
    const double dx = g.range(-s, s), dy = g.range(-s, s), t = g.range(-2, 2);
    if (kind == 0) {
      place(P[1], cx, cy, zr(), 1.0, W, H);
      place(P[2], cx + dx, cy + dy, zr(), 1.0, W, H);
    } else if (kind == 1) {
      place(P[1], cx + dx, cy + dy, zr(), 1.0, W, H);
      place(P[2], cx + t * dx, cy + t * dy, zr(), 1.0, W, H);
    } else {
      place(P[1], cx + 1.0 / 1024, cy, zr(), 1.0, W, H);
      place(P[2], cx, cy + 1.0 / 1024, zr(), 1.0, W, H);
    }
  } break;
  case GS_CAT_LINE:
  case GS_CAT_POINT: { // one of the two triangles a line's or a point's quad sets up (pipe_setup_quad)
    setup_rect_t rc = setup_rect(nullptr, W, H, SETUP_NEAR, SETUP_FAR);
    if (in[GS_IN_VP_EN]) {
      setup_viewport_t vp{f(in[GS_IN_VP_SX]), f(in[GS_IN_VP_TX]), f(in[GS_IN_VP_SY]), f(in[GS_IN_VP_TY]),
                          f(in[GS_IN_VP_MINZ]), f(in[GS_IN_VP_MAXZ]), in[GS_IN_VP_HALFZ]};
      rc = setup_rect(&vp, W, H, SETUP_NEAR, SETUP_FAR);
    }
    setup_vertex_t a{}, b{};
    place(a.pos, g.range(0, W), g.range(0, H), zr(), g.range(0.5, 4.0), W, H);
    place(b.pos, g.range(0, W), g.range(0, H), zr(), g.range(0.5, 4.0), W, H);
    setup_vertex_t q[4];
    if (cat == GS_CAT_POINT) {
      const float hs = 0.5f * (float)(g.chance(0.3) ? 1.0 : g.range(0.1, 64.0));
      q[0] = clip_offset(a, -hs, -hs, rc);
      q[1] = clip_offset(a, hs, -hs, rc);
      q[2] = clip_offset(a, -hs, hs, rc);
      q[3] = clip_offset(a, hs, hs, rc);
    } else {
      const vec4f sa = clip_to_screen(a, rc), sb = clip_to_screen(b, rc);
      const float dx = sb.x - sa.x, dy = sb.y - sa.y;
      const float len = std::sqrt(dx * dx + dy * dy);
      const float width = (float)(g.chance(0.5) ? 1.0 : g.range(0.1, 16.0));
      if (len == 0.0f || g.chance(0.5)) { // Bresenham
        const line_ends_t e = bresenham_line_ends(sa.x, sa.y, sb.x, sb.y);
        const float hw = 0.5f * (float)GFX_F2I32(width + 0.5f);
        const float ox = e.xmajor ? 0.0f : hw, oy = e.xmajor ? hw : 0.0f;
        const float adx = e.first_is_a ? e.first_dx : e.last_dx, ady = e.first_is_a ? e.first_dy : e.last_dy;
        const float bdx = e.first_is_a ? e.last_dx : e.first_dx, bdy = e.first_is_a ? e.last_dy : e.first_dy;
        q[0] = clip_offset(a, adx + ox, ady + oy, rc);
        q[1] = clip_offset(a, adx - ox, ady - oy, rc);
        q[2] = clip_offset(b, bdx + ox, bdy + oy, rc);
        q[3] = clip_offset(b, bdx - ox, bdy - oy, rc);
      } else {
        const float ux = dx / len, uy = dy / len, hw = 0.5f * width;
        const float ox = -uy * hw, oy = ux * hw;
        q[0] = clip_offset(a, ox, oy, rc);
        q[1] = clip_offset(a, -ox, -oy, rc);
        q[2] = clip_offset(b, ox, oy, rc);
        q[3] = clip_offset(b, -ox, -oy, rc);
      }
    }
    const int s = g.pick(2); // tri[0] = (a0, a1, b0), tri[1] = (b0, a1, b1)
    const setup_vertex_t *t[3] = {s ? &q[2] : &q[0], &q[1], s ? &q[3] : &q[2]};
    for (int k = 0; k < 3; ++k) {
      std::memcpy(P[k], t[k]->pos, sizeof(P[k]));
    }
    in[GS_IN_CULL] = SETUP_CULL_NONE;
    in[GS_IN_FRONT_NEG] = 0;
    in[GS_IN_BIAS_EN] = 0;
  } break;
  default: { // raw random bit patterns, now and then a NaN/Inf/subnormal
    for (int k = 0; k < 3; ++k) {
      for (int c = 0; c < 4; ++c) {
        P[k][c] = g.chance(0.1) ? g.special() : f(g.bits());
      }
    }
  } break;
  }
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < 4; ++c) {
      in[GS_IN_V0X + 4 * k + c] = u(P[k][c]);
    }
  }
  return cat;
}
