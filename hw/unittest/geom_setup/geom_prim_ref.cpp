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

// Primitive-level C reference and stimulus for the geometry front end's
// preparation + setup engines: gfx_pipe::pipe_prim_setup (coverage only) and
// pipe_prim_scissor, the source the SimX model and the SIMT kernel run, for
// triangles (clipped by the near and far planes), lines (Bresenham,
// rectangular, smooth), points, and polygons drawn filled, as lines and as
// points.

#define GFX_SETUP_DEVICE_CVT 1
#define GFX_SETUP_GEOM_DIV 1
#include "geom_prim_ref.h"
#include <cstddef>
#include <gfx_prim_setup.h>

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

// The rast_prim_t words a record carries (head and read set), as the writer takes them.
const int kRecWords[GP_REC_WORDS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, // head
                                     14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                                     29, 30, 31, 35, 36, 37, 38, 39, 53};

} // namespace

extern "C" const int *geom_prim_rec_words() { return kRecWords; }

extern "C" void geom_prim_ref(const uint32_t *in, uint32_t *out) {
  setup_vertex_t v[3];
  std::memset(v, 0, sizeof(v));
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < 4; ++c) {
      v[k].pos[c] = f(in[GP_IN_V0X + 4 * k + c]);
    }
  }
  pipe_arg_t arg{};
  arg.prim_type = in[GP_IN_PRIM_TYPE];
  arg.poly_front = in[GP_IN_POLY_FRONT];
  arg.poly_back = in[GP_IN_POLY_BACK];
  arg.provoke_last = in[GP_IN_PROVOKE_LAST];
  arg.cull_mode = in[GP_IN_CULL];
  arg.front_face = in[GP_IN_FRONT_NEG] ? SETUP_FRONT_NEGATIVE : SETUP_FRONT_POSITIVE;
  arg.depth_bias.enable = in[GP_IN_BIAS_EN];
  arg.depth_bias.float_depth = in[GP_IN_BIAS_FLOAT];
  arg.depth_bias.constant = f(in[GP_IN_BIAS_CONST]);
  arg.depth_bias.slope = f(in[GP_IN_BIAS_SLOPE]);
  arg.depth_bias.clamp = f(in[GP_IN_BIAS_CLAMP]);
  arg.line_mode = in[GP_IN_LINE_MODE];
  arg.line_width = f(in[GP_IN_LINE_WIDTH]);
  arg.near_clip_off = in[GP_IN_NEAR_OFF];
  setup_viewport_t vp;
  vp.sx = f(in[GP_IN_VP_SX]);
  vp.tx = f(in[GP_IN_VP_TX]);
  vp.sy = f(in[GP_IN_VP_SY]);
  vp.ty = f(in[GP_IN_VP_TY]);
  vp.minz = f(in[GP_IN_VP_MINZ]);
  vp.maxz = f(in[GP_IN_VP_MAXZ]);
  vp.halfz = in[GP_IN_VP_HALFZ];
  gfx_pipe::pipe_prim_ref ref{};
  for (int k = 0; k < 3; ++k) {
    ref.rec[k] = in[GP_IN_REC0 + k];
  }
  ref.sub = in[GP_IN_SUB];
  rast_prim_t pr[SETUP_MAX_SUB];
  setup_bbox_t bb[SETUP_MAX_SUB];
  rast_vary_t vr;
  uint32_t kept = gfx_pipe::pipe_prim_setup(v, ref, f(in[GP_IN_PSIZE]), f(in[GP_IN_STIPPLE]),
                                            (int)in[GP_IN_WIDTH], (int)in[GP_IN_HEIGHT], &arg,
                                            in[GP_IN_VP_EN] ? &vp : nullptr, true, pr, bb, &vr);
  gfx_pipe::pipe_prim_view view{};
  view.scissor_x = in[GP_IN_SCISSOR_X];
  view.scissor_y = in[GP_IN_SCISSOR_Y];
  kept = gfx_pipe::pipe_prim_scissor(pr, bb, kept, view);
  std::memset(out, 0, GP_OUT_COUNT * sizeof(uint32_t));
  out[GP_OUT_KEPT] = kept;
  for (uint32_t s = 0; s < kept; ++s) {
    const uint32_t *w = reinterpret_cast<const uint32_t *>(&pr[s]);
    uint32_t *o = out + GP_OUT_REC0 + s * GP_REC_STRIDE;
    for (int i = 0; i < GP_REC_WORDS; ++i) {
      o[i] = w[kRecWords[i]];
    }
    o[GP_REC_WORDS + 0] = bb[s].bbL;
    o[GP_REC_WORDS + 1] = bb[s].bbR;
    o[GP_REC_WORDS + 2] = bb[s].bbT;
    o[GP_REC_WORDS + 3] = bb[s].bbB;
  }
  if (kept) {
    for (int i = 0; i < 3; ++i) {
      for (int c = 0; c < 3; ++c) {
        out[GP_OUT_BARY + 3 * i + c] = u(vr.bary[i][c]);
      }
    }
    for (int i = 0; i < 3; ++i) {
      out[GP_OUT_VREC + i] = vr.vrec[i];
    }
  }
  // the strip's stipple steps (pipe_stipple_steps(v0, v1))
  if (arg.prim_type == SETUP_PRIM_LINE) {
    out[GP_OUT_STEPS] = gfx_pipe::pipe_stipple_steps(v[0], v[1], (int)in[GP_IN_WIDTH], (int)in[GP_IN_HEIGHT],
                                                     &arg, in[GP_IN_VP_EN] ? &vp : nullptr);
  }
}

// Bit i set for each output word that differs; a float word matches when both
// are NaN (the host keeps NaN payloads the device canonicalises).
extern "C" uint32_t geom_prim_diff(const uint32_t *ref, const uint32_t *dut, uint32_t *where) {
  uint32_t n = 0;
  if (ref[GP_OUT_KEPT] != dut[GP_OUT_KEPT]) {
    if (where) {
      where[n] = GP_OUT_KEPT;
    }
    return 1;
  }
  const uint32_t kept = ref[GP_OUT_KEPT];
  auto is_float = [](int i) { // record words that hold raw floats: 14.. (planes), not the head, facing or bbox
    if (i < GP_OUT_REC0 || i >= GP_OUT_BARY) {
      return i >= GP_OUT_BARY && i < GP_OUT_VREC;
    }
    const int k = (i - GP_OUT_REC0) % GP_REC_STRIDE;
    return k >= 15 && k < GP_REC_WORDS - 1; // point .. zorigin
  };
  for (int i = 0; i < GP_OUT_COUNT; ++i) {
    if (i >= GP_OUT_REC0 && i < GP_OUT_BARY && (uint32_t)((i - GP_OUT_REC0) / GP_REC_STRIDE) >= kept) {
      continue;
    }
    if (!kept && i >= GP_OUT_BARY && i < GP_OUT_STEPS) {
      continue;
    }
    if (ref[i] == dut[i]) {
      continue;
    }
    if (is_float(i) && std::isnan(f(ref[i])) && std::isnan(f(dut[i]))) {
      continue;
    }
    if (where && n < 64) {
      where[n] = i;
    }
    ++n;
  }
  return n;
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
    static const uint32_t s[] = {0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000,
                                 0x00000001, 0x807fffff, 0x7f7fffff, 0x358637bd};
    return f(s[pick(sizeof(s) / sizeof(s[0]))]);
  }
};

void place(float *p, double px, double py, double z, double w, int W, int H) {
  p[0] = (float)((px / W * 2.0 - 1.0) * w);
  p[1] = (float)((py / H * 2.0 - 1.0) * w);
  p[2] = (float)(z * w);
  p[3] = (float)w;
}

} // namespace

extern "C" uint32_t geom_prim_vector(uint64_t seed, uint64_t idx, uint32_t *in) {
  Gen g(seed * 0x9e3779b97f4a7c15ull + idx * 0xd1b54a32d192ed03ull + 7);
  std::memset(in, 0, GP_IN_COUNT * sizeof(uint32_t));
  static const int sizes[][2] = {{64, 64}, {256, 256}, {1920, 1080}, {128, 16}, {33, 17}, {4096, 4096}};
  const int k = g.pick(6);
  const int W = sizes[k][0], H = sizes[k][1];
  in[GP_IN_WIDTH] = W;
  in[GP_IN_HEIGHT] = H;
  in[GP_IN_SCISSOR_X] = g.chance(0.8) ? (0xffffu << 16) : ((uint32_t)g.pick(W + 1) << 16) | (uint32_t)g.pick(W / 2 + 1);
  in[GP_IN_SCISSOR_Y] = g.chance(0.8) ? (0xffffu << 16) : ((uint32_t)g.pick(H + 1) << 16) | (uint32_t)g.pick(H / 2 + 1);
  const uint32_t cat = (uint32_t)g.pick(GP_CAT_COUNT);
  uint32_t type = SETUP_PRIM_TRIANGLE;
  switch (cat) {
  case GP_CAT_TRI:
  case GP_CAT_CLIP:
    type = SETUP_PRIM_TRIANGLE;
    break;
  case GP_CAT_LINE:
    type = SETUP_PRIM_LINE;
    break;
  case GP_CAT_POINT:
    type = SETUP_PRIM_POINT;
    break;
  default:
    type = SETUP_PRIM_POLYGON;
    break;
  }
  in[GP_IN_PRIM_TYPE] = type;
  in[GP_IN_SUB] = type == SETUP_PRIM_POLYGON ? g.pick(3) : 0;
  in[GP_IN_POLY_FRONT] = g.pick(3);
  in[GP_IN_POLY_BACK] = g.chance(0.7) ? in[GP_IN_POLY_FRONT] : g.pick(3);
  in[GP_IN_PROVOKE_LAST] = g.pick(2);
  in[GP_IN_CULL] = g.chance(0.6) ? 0 : g.pick(4);
  in[GP_IN_FRONT_NEG] = g.pick(2);
  if (g.chance(0.4)) {
    in[GP_IN_BIAS_EN] = 1;
    in[GP_IN_BIAS_FLOAT] = g.pick(2);
    in[GP_IN_BIAS_CONST] = u((float)g.range(-4, 4) / (g.chance(0.5) ? 1.0f : 16777216.0f));
    in[GP_IN_BIAS_SLOPE] = u((float)g.range(-4, 4));
    in[GP_IN_BIAS_CLAMP] = u(g.chance(0.5) ? 0.0f : (float)g.range(-1e-3, 1e-3));
  }
  in[GP_IN_LINE_MODE] = g.pick(3);
  in[GP_IN_LINE_WIDTH] = u(g.chance(0.4) ? 1.0f : (float)g.range(0.1, 12.0));
  in[GP_IN_PSIZE] = u(g.chance(0.1) ? (g.chance(0.5) ? 0.0f : -1.0f) : (float)g.range(0.1, 40.0));
  in[GP_IN_NEAR_OFF] = g.chance(0.2);
  in[GP_IN_STIPPLE] = u(g.chance(0.5) ? 0.0f : (float)g.pick(1000));
  if (g.chance(0.5)) {
    in[GP_IN_VP_EN] = 1;
    const bool flip = g.chance(0.3);
    in[GP_IN_VP_SX] = u((float)(W * 0.5));
    in[GP_IN_VP_TX] = u((float)(W * 0.5 + (g.chance(0.8) ? 0 : g.range(-W, W))));
    in[GP_IN_VP_SY] = u((float)(H * 0.5) * (flip ? -1.0f : 1.0f));
    in[GP_IN_VP_TY] = u((float)(H * 0.5));
    in[GP_IN_VP_MINZ] = u(g.chance(0.3) ? 0.0f : (float)g.uni());
    in[GP_IN_VP_MAXZ] = u(g.chance(0.3) ? 0.0f : 1.0f);
    in[GP_IN_VP_HALFZ] = g.chance(0.7);
  }
  for (int i = 0; i < 3; ++i) {
    in[GP_IN_REC0 + i] = g.bits() & 0xfffff;
  }
  float P[3][4];
  const double cx = g.range(0, W), cy = g.range(0, H);
  const double s = std::pow(2.0, g.range(-2.0, std::log2((double)std::max(W, H)) + 1.0));
  for (int v = 0; v < 3; ++v) {
    place(P[v], cx + g.range(-s, s), cy + g.range(-s, s), g.uni(), g.range(0.5, 4.0), W, H);
  }
  if (cat == GP_CAT_CLIP || g.chance(0.25)) {
    // one or two vertices behind the near plane, beyond the far plane, or at w ~ 0
    const int n = 1 + g.pick(2);
    for (int i = 0; i < n; ++i) {
      const int v = g.pick(3);
      switch (g.pick(4)) {
      case 0:
        P[v][2] = -P[v][3] * (float)g.range(0.01, 3.0);
        break; // in front of near (z < 0)
      case 1:
        P[v][2] = P[v][3] * (float)g.range(1.01, 5.0);
        break; // beyond far
      case 2:
        P[v][3] = (float)g.range(-2.0, 0.0);
        P[v][2] = (float)g.range(-1, 1);
        break; // behind the eye
      default:
        P[v][3] = (float)(g.chance(0.5) ? 0.0 : 1e-6);
        break;
      }
    }
  }
  if (cat == GP_CAT_RAW || g.chance(0.05)) {
    P[g.pick(3)][g.pick(4)] = g.special();
  }
  for (int v = 0; v < 3; ++v) {
    for (int c = 0; c < 4; ++c) {
      in[GP_IN_V0X + 4 * v + c] = u(P[v][c]);
    }
  }
  return cat;
}
