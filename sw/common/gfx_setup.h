#pragma once

// gfx_v2 on-device triangle setup — shared host/device math.
//
// A freestanding port of host Binning()'s per-triangle setup
// (sw/runtime/graphics.cpp): clip->HDC edge equations, half-pixel offset,
// Q15.16 edge fixed-point, Q7.24 affine attribute deltas, and the screen-space
// bbox. Identical source on both sides, so the kernel test isolates exactly
// the codegen/FP-rounding axis; the host reference is in turn anchored against
// the real Binning() (main.cpp), proving this math faithful to the gfx-v1
// oracle. No <cmath>/<algorithm> so the device (baremetal) can include it.

#include <stdint.h>
#include <vx_gfx_abi.h>        // vortex::graphics::{rast_prim_t, vec3e_t, FloatE, FloatA}
#include <gfx_frontend_abi.h>  // setup_vertex_t, setup_bbox_t, clip_tri_t, SETUP_*
#ifdef GFX_SETUP_GEOM_DIV
#include <tfu.h> // vortex::tfu::eval (setup_div_geom)
#endif

// A parameter every lane of a warp passes the same value for: the draw's
// target size, depth range, cull and winding modes and depth bias. Out of line,
// a setup function otherwise takes its parameters as lane-varying, and the
// divergence pass brackets each branch on them with a split and a join.
#if defined(__clang__) && defined(__VORTEX__)
#define GFX_SETUP_UNIFORM __attribute__((annotate("vortex.uniform")))
#else
#define GFX_SETUP_UNIFORM
#endif

// A float to int32 conversion, truncating, as the device performs it: RISC-V's
// fcvt.w.s saturates (NaN gives INT32_MAX), where a plain cast outside the int32
// range is undefined and x86 gives INT32_MIN. A host model that must decide
// exactly as the device does (the SimX geometry front end) defines
// GFX_SETUP_DEVICE_CVT; every other build keeps the plain cast.
#if defined(GFX_SETUP_DEVICE_CVT) && !defined(__VORTEX__)
static inline int32_t gfx_setup_f2i32(float f) {
  if (!(f == f) || f >= 2147483648.0f) {
    return 0x7fffffff;
  }
  if (f < -2147483648.0f) {
    return (int32_t)0x80000000u;
  }
  return (int32_t)f;
}
#define GFX_F2I32(f) gfx_setup_f2i32(f)
#else
#define GFX_F2I32(f) ((int32_t)(f))
#endif

// A float to the Q15.16 edge and Q7.24 attribute fixed point, as fixed_t's
// float constructor converts (f * 2^F, truncated), but through GFX_F2I32: on the
// device the same conversion, in a device-exact host model (and the RTL setup
// engine it is checked against) saturating as the device does, where the
// constructor's plain cast gives INT32_MIN on x86 for a NaN or an out-of-range
// value.
#define GFX_FIXED_E(f) vortex::graphics::FloatE::make(GFX_F2I32((f) * 65536.0f))
#define GFX_FIXED_A(f) vortex::graphics::FloatA::make(GFX_F2I32((f) * 16777216.0f))

namespace gfx_setup {

using vortex::graphics::rast_prim_t;
using vortex::graphics::rast_attrib_t;
using vortex::graphics::vec3e_t;
using vortex::graphics::FloatE;
using vortex::graphics::FloatA;

struct vec4f { float x, y, z, w; };
struct vec3f { float x, y, z; };

// Near-plane clip distance. GL's near plane is z_clip + w_clip >= 0; Vulkan's,
// whose clip z already starts at 0, is z_clip >= 0. A kept vertex projects to
// screen-z = near with finite x/y for w > 0. When the near plane does not clip
// (depth clamp), only w must stay positive, and the cut moves to w >= eps; the
// depth such a vertex projects to can be huge, which the saturated depth plane
// and the clamp absorb.
static inline float near_dist(const setup_vertex_t &v, bool halfz = false,
                              bool near_clip_off = false) {
  if (near_clip_off) {
    return v.pos[3] - SETUP_W_EPS;
  }
  return halfz ? v.pos[2] : (v.pos[2] + v.pos[3]);
}

// Far-plane clip distance, w_clip - z_clip >= 0 in both clip-z conventions. The
// near plane alone does not bound w: under a reversed-depth projection a vertex
// behind the eye has z > 0 > w and passes it, and would project through the
// eye. Clipping the far plane as well keeps 0 <= z <= w (GL: -w <= z <= w), so
// every kept vertex has w >= 0 and a depth in range, as the Vulkan clip volume
// does. Cutting at w = eps instead would keep the vertex's depth z/w unbounded,
// which saturates the depth plane. When the near plane does not clip (depth
// clamp), the far one does not either, and near_dist already cuts at w.
static inline float far_dist(const setup_vertex_t &v) {
  return v.pos[3] - v.pos[2];
}

// Whether a vertex is on the kept side of every plane setup clips against.
static inline bool clip_inside(const setup_vertex_t &v, bool halfz = false,
                               bool near_clip_off = false) {
  return near_dist(v, halfz, near_clip_off) >= 0.0f &&
         (near_clip_off || far_dist(v) >= 0.0f);
}

// Linear (clip-space) interpolation of a vertex's position and varyings.
static inline setup_vertex_t vertex_lerp(const setup_vertex_t& a,
                                         const setup_vertex_t& b, float t) {
  setup_vertex_t r;
  for (int i = 0; i < 4; ++i) r.pos[i]      = a.pos[i]      + t * (b.pos[i]      - a.pos[i]);
  for (int i = 0; i < 4; ++i) r.color[i]    = a.color[i]    + t * (b.color[i]    - a.color[i]);
  for (int i = 0; i < 2; ++i) r.texcoord[i] = a.texcoord[i] + t * (b.texcoord[i] - a.texcoord[i]);
  for (int i = 0; i < 6; ++i) r.varying2[i] = a.varying2[i] + t * (b.varying2[i] - a.varying2[i]);
  return r;
}

// The planes clip_near clips a triangle against, near and far. Each adds at
// most one vertex to a polygon whose distances to it change sign at most twice
// around it, so the clipped triangle has at most CLIP_MAX_VERTS vertices and
// fans into SETUP_MAX_SUB subtriangles.
constexpr int CLIP_PLANES = 2;
constexpr int CLIP_MAX_VERTS = 3 + CLIP_PLANES;
static_assert(CLIP_MAX_VERTS - 2 == SETUP_MAX_SUB,
              "the clipped triangle's fan is SETUP_MAX_SUB subtriangles");

// A vertex of the polygon being clipped, with its signed distance to the far
// plane.
struct clip_vertex_t {
  setup_vertex_t v;
  float far;
};

// The far distance of v, cut from edge (a, b) whose ends' far distances are fa
// and fb, on the side of the far plane both ends are on when they share one.
// From v's rounded position alone, v can land on the other side, and the
// near-clipped triangle's far distances then change sign four times: the far
// clip yields 6 vertices. On its ends' side, v keeps the sign changes of the
// triangle's own vertices, at most two.
static inline float far_dist_cut(const setup_vertex_t &v, float fa, float fb) {
  const float f = far_dist(v);
  if (fa >= 0.0f && fb >= 0.0f) {
    return f >= 0.0f ? f : 0.0f;
  }
  if (!(fa >= 0.0f) && !(fb >= 0.0f)) {
    return f < 0.0f ? f : -__FLT_MIN__;
  }
  return f;
}

// Sutherland-Hodgman clip of polygon in[0..n) against one plane, the signed
// distance of a vertex being dist(v); writes out[] and returns its size, at
// most n + 1 when the distances change sign at most twice around the polygon.
template <typename Dist>
static inline int clip_poly_plane(const clip_vertex_t *in, int n, clip_vertex_t *out,
                                  Dist dist) {
  int pn = 0;
  for (int i = 0; i < n; ++i) {
    const clip_vertex_t &cur = in[i];
    const clip_vertex_t &nxt = in[(i + 1) % n];
    float fc = dist(cur), fn = dist(nxt);
    bool cur_in = fc >= 0.0f, nxt_in = fn >= 0.0f;
    if (cur_in) {
      out[pn++] = cur;
    }
    if (cur_in != nxt_in) {
      const setup_vertex_t v = vertex_lerp(cur.v, nxt.v, fc / (fc - fn)); // crossing: dist == 0
      out[pn++] = {v, far_dist_cut(v, cur.far, nxt.far)};
    }
  }
  return pn;
}

// Sutherland-Hodgman clip of triangle (a,b,c) against the near plane and, when
// that clips, the far plane (far_dist), then fan-triangulate the result
// (3 to CLIP_MAX_VERTS vertices). Writes up to SETUP_MAX_SUB subtriangles to
// out[] and returns the count (0 to 3). Vertex order is preserved so winding is
// consistent (setup_triangle normalizes it anyway).
static inline int clip_near(const setup_vertex_t &a, const setup_vertex_t &b,
                            const setup_vertex_t &c, clip_tri_t out[SETUP_MAX_SUB],
                            bool halfz = false, bool near_clip_off = false) {
  const clip_vertex_t in[3] = {{a, far_dist(a)}, {b, far_dist(b)}, {c, far_dist(c)}};
  clip_vertex_t poly0[CLIP_MAX_VERTS - 1];
  clip_vertex_t poly[CLIP_MAX_VERTS];
  int pn = clip_poly_plane(in, 3, poly0, [&](const clip_vertex_t &cv) {
    return near_dist(cv.v, halfz, near_clip_off);
  });
  if (near_clip_off) {
    for (int i = 0; i < pn; ++i) {
      poly[i] = poly0[i];
    }
  } else {
    pn = clip_poly_plane(poly0, pn, poly, [](const clip_vertex_t &cv) { return cv.far; });
  }
  int k = 0;
  for (int i = 1; i + 1 < pn; ++i) { // fan from poly[0]: pn=3 -> 1, 4 -> 2, 5 -> 3
    out[k].v[0] = poly[0].v;
    out[k].v[1] = poly[i].v;
    out[k].v[2] = poly[i + 1].v;
    ++k;
  }
  return k;
}

static inline float fmin2(float a, float b) { return a < b ? a : b; }
static inline float fmax2(float a, float b) { return a > b ? a : b; }
static inline int   imin2(int a, int b)     { return a < b ? a : b; }
// Clamp to what FloatA (Q7.24) represents.
static inline float fsat_a(float v) { return fmax2(fmin2(v, 127.99999f), -127.99999f); }
static inline int   imax2(int a, int b)     { return a > b ? a : b; }

// How setup_triangle divides: rcp(x) is 1/x, div(a, b) a quotient, div_rn(a, b)
// a quotient that must come out exact whenever it is representable.
// setup_div_ieee is the C operators, what the SIMT front end and every host
// build run.
struct setup_div_ieee {
  static inline float rcp(float x) { return 1.0f / x; }
  static inline float div(float a, float b) { return a / b; }
  static inline float div_rn(float a, float b) { return a / b; }
};

// The geometry unit's setup engine, which builds no divider: a reciprocal is
// the TFU's table one (within 0.834 ULP, tfu::eval FN_RCP), a quotient
// a * rcp(b), and div_rn one Newton step on it with fused multiply-adds, which
// lands on a representable quotient exactly. Host models of that engine define
// GFX_SETUP_GEOM_DIV and link tfu.cpp.
#ifdef GFX_SETUP_GEOM_DIV
struct setup_div_geom {
  static inline float rcp(float x) {
    return __builtin_bit_cast(float, vortex::tfu::eval(vortex::tfu::FN_RCP,
                                                       __builtin_bit_cast(uint32_t, x)));
  }
  static inline float div(float a, float b) { return a * rcp(b); }
  static inline float div_rn(float a, float b) {
    const float r = rcp(b);
    const float q = a * r;
    return __builtin_fmaf(__builtin_fmaf(-b, q, a), r, q);
  }
};
#endif

// The sub-pixel grid the Vulkan driver advertises
// (VkPhysicalDeviceLimits::subPixelPrecisionBits, llvmpipe's 8). A triangle the
// device front end sets up for coverage alone (vortexpipe, coverage_only) has
// its vertices snapped to it before anything is computed from them, as Vulkan's
// rasterization rules require: its facing, coverage edges, bbox and depth plane
// all see the snapped vertex. Round half away from zero, like the reference
// rasterizer (rr toSubpixelCoord). A coordinate too large to carry sub-pixel
// bits in a float is left alone. Edges that also carry barycentrics (host
// Binning()) keep the unsnapped vertices their references were made with.
#define SETUP_SUBPIXEL_BITS 8

// The RASTER unit's bin, the granularity it walks and evaluates edges over
// (snapped_edges_fixed). VX_CFG_RASTER_BIN_LOG_SIZE comes as a -D in the kernel
// build; the fallback is gfx_frontend_k.h's, which asserts the two agree.
#ifdef VX_CFG_RASTER_BIN_LOG_SIZE
#define SETUP_RASTER_BIN_LOG VX_CFG_RASTER_BIN_LOG_SIZE
#else
#define SETUP_RASTER_BIN_LOG 7
#endif
static inline float snap_subpixel(float s) {
  const float one = (float)(1 << SETUP_SUBPIXEL_BITS);
  const float t = s * one;
  if (!(__builtin_fabsf(t) < 8388608.0f)) {
    return s;
  }
  return (float)(int32_t)(t + (t < 0.0f ? -0.5f : 0.5f)) * (1.0f / one);
}

// Clip-space (x,y,z,w) -> homogeneous-device-coordinate; W preserved so edge
// equations stay perspective-correct (graphics.cpp ClipToHDC).
// Viewport bounds are float so a fractional / y-flipped (top>bottom) app
// viewport transforms exactly; a full-framebuffer viewport passes integer
// bounds unchanged.
template <typename D = setup_div_ieee>
static inline vec4f ClipToHDC(const vec4f &in, float left, float right,
                              float top, float bottom, float near, float far,
                              bool halfz = false, bool snap = false) {
  float minX   = (left + right) * 0.5f;
  float scaleX = (right - left) * 0.5f;
  float minY   = (top + bottom) * 0.5f;
  float scaleY = (bottom - top) * 0.5f;
  // GL maps [-1,1] onto [near,far]; Vulkan's clip z is already 0-based.
  float minZ   = halfz ? near : (near + far) * 0.5f;
  float scaleZ = halfz ? (far - near) : (far - near) * 0.5f;
  float hx = in.x * scaleX + in.w * minX;
  float hy = in.y * scaleY + in.w * minY;
  // With `snap`, the screen position hx/w, hy/w on the sub-pixel grid. Only a
  // vertex in front of the eye has one; the near clip leaves no other here.
  if (snap && in.w > 0.0f) {
    const float rw = D::rcp(in.w);
    hx = snap_subpixel(hx * rw) * in.w;
    hy = snap_subpixel(hy * rw) * in.w;
  }
  return {hx, hy, in.z * scaleZ + in.w * minZ, in.w};
}

// Clip-space -> screen space (perspective divide then viewport).
template <typename D = setup_div_ieee>
static inline vec4f ClipToScreen(const vec4f &in, float left, float right,
                                 float top, float bottom, float near, float far,
                                 bool halfz = false, bool snap = false) {
  float rhw = (in.w != 0.0f) ? D::rcp(in.w) : 0.0f;
  float nx = in.x * rhw, ny = in.y * rhw, nz = in.z * rhw;
  float minX   = (left + right) * 0.5f;
  float scaleX = (right - left) * 0.5f;
  float minY   = (top + bottom) * 0.5f;
  float scaleY = (bottom - top) * 0.5f;
  float minZ   = halfz ? near : (near + far) * 0.5f;
  float scaleZ = halfz ? (far - near) : (far - near) * 0.5f;
  float sx = nx * scaleX + minX, sy = ny * scaleY + minY;
  if (snap && in.w > 0.0f) {
    sx = snap_subpixel(sx);
    sy = snap_subpixel(sy);
  }
  return {sx, sy, nz * scaleZ + minZ, rhw};
}

// Edge functions (a,b,c) per edge in HDC; winding flipped so interior is
// positive. Returns false for the degenerate (det==0) triangle, and — under a
// face-cull mode (SETUP_CULL_*) — for the culled facing. front_face (SETUP_FRONT_*)
// says which area sign is front-facing; cull_mode defaults to two-sided.
//
// out_back receives the facing the flip is about to erase (true = back-facing),
// which is the only place gl_FrontFacing can come from: after the flip both
// windings look identical to every downstream consumer. Optional — pass nullptr
// when the caller only wants coverage.
static inline bool EdgeEquation(vec3f edges[3], const vec4f &v0,
                                const vec4f &v1, const vec4f &v2,
                                uint32_t cull_mode = SETUP_CULL_NONE,
                                bool *out_back = nullptr,
                                uint32_t front_face = SETUP_FRONT_POSITIVE) {
  float a0 = (v1.y * v2.w) - (v2.y * v1.w);
  float a1 = (v2.y * v0.w) - (v0.y * v2.w);
  float a2 = (v0.y * v1.w) - (v1.y * v0.w);
  float b0 = (v2.x * v1.w) - (v1.x * v2.w);
  float b1 = (v0.x * v2.w) - (v2.x * v0.w);
  float b2 = (v1.x * v0.w) - (v0.x * v1.w);
  float c0 = (v1.x * v2.y) - (v2.x * v1.y);
  float c1 = (v2.x * v0.y) - (v0.x * v2.y);
  float c2 = (v0.x * v1.y) - (v1.x * v0.y);
  edges[0] = {a0, b0, c0};
  edges[1] = {a1, b1, c1};
  edges[2] = {a2, b2, c2};
  float det = c0 * v0.w + c1 * v1.w + c2 * v2.w;
  if (det == 0.0f)
    return false;                          // degenerate (zero area)
  const bool neg = (det < 0.0f);           // winding that needs a flip
  const bool back = (front_face == SETUP_FRONT_NEGATIVE) ? !neg : neg;
  if ((cull_mode == SETUP_CULL_BACK && back) ||
      (cull_mode == SETUP_CULL_FRONT && !back) ||
      cull_mode == SETUP_CULL_ALL) {
    return false; // face-culled
  }
  if (out_back != nullptr) {
    *out_back = back;
  }
  if (neg) {
    for (int i = 0; i < 3; ++i) {
      edges[i].x *= -1.0f; edges[i].y *= -1.0f; edges[i].z *= -1.0f;
    }
  }
  return true;
}

// Normalize the edge matrix by 1/maxVal and convert to Q15.16. A shared scale
// keeps the three edge values proportional to the barycentrics, which a consumer
// reading barycentrics off the edges needs. Coverage alone does not: scaling each
// edge by its own 1/max(|a|,|b|) instead makes an edge shared by two triangles
// convert to exactly negated fixed-point coefficients in both (they see the same
// |a|,|b|, and the conversion truncates symmetrically), so the top-left rule
// assigns every sample on it to exactly one of them.
template <typename D = setup_div_ieee>
static inline void EdgeToFixed(vec3e_t out[3], const vec3f in[3], bool per_edge = false) {
  if (per_edge) {
    for (int i = 0; i < 3; ++i) {
      float m = fmax2(__builtin_fabsf(in[i].x), __builtin_fabsf(in[i].y));
      float scale = (m != 0.0f) ? D::rcp(m) : 1.0f;
      out[i].x = GFX_FIXED_E(in[i].x * scale);
      out[i].y = GFX_FIXED_E(in[i].y * scale);
      out[i].z = GFX_FIXED_E(in[i].z * scale);
    }
    return;
  }
  float maxVal = __builtin_fabsf(in[0].x);
  maxVal = fmax2(maxVal, __builtin_fabsf(in[1].x));
  maxVal = fmax2(maxVal, __builtin_fabsf(in[2].x));
  maxVal = fmax2(maxVal, __builtin_fabsf(in[0].y));
  maxVal = fmax2(maxVal, __builtin_fabsf(in[1].y));
  maxVal = fmax2(maxVal, __builtin_fabsf(in[2].y));
  float scale = (maxVal != 0.0f) ? D::rcp(maxVal) : 1.0f;
  for (int i = 0; i < 3; ++i) {
    out[i].x = GFX_FIXED_E(in[i].x * scale);
    out[i].y = GFX_FIXED_E(in[i].y * scale);
    out[i].z = GFX_FIXED_E(in[i].z * scale);
  }
}

// Viewport rect in screen pixels (left,right,top,bottom) and depth mapping. From
// the app transform (screen = ndc*scale + bias => bounds = bias +- scale) when
// bound; else the default full-framebuffer y-down mapping. A y-flip (sy<0) yields
// top>bottom, which flips screen-space Y -- and hence the signed-area sign the
// face cull reads -- exactly as the app's negative-height viewport intends.
// Without a viewport the near/far arguments apply under the GL convention; a
// viewport whose depth range is all zero never had one set, so it falls back to
// them too rather than collapsing every fragment onto one plane.
struct setup_rect_t {
  float L, R, T, B, zn, zf;
  bool halfz;
};

static inline setup_rect_t setup_rect(const setup_viewport_t *vp, int width, int height,
                                      float near, float far) {
  setup_rect_t r;
  r.L = vp ? (vp->tx - vp->sx) : 0.0f;
  r.R = vp ? (vp->tx + vp->sx) : (float)width;
  r.T = vp ? (vp->ty - vp->sy) : 0.0f;
  r.B = vp ? (vp->ty + vp->sy) : (float)height;
  r.halfz = vp && vp->halfz;
  const bool vp_has_z = vp && (vp->minz != 0.0f || vp->maxz != 0.0f);
  r.zn = vp_has_z ? vp->minz : near;
  r.zf = vp_has_z ? vp->maxz : far;
  return r;
}

// A clip-space vertex moved by (dx, dy) window pixels under rect r: the
// offset scales with w, so it stays that many pixels after the divide.
static inline setup_vertex_t clip_offset(const setup_vertex_t &v, float dx, float dy,
                                         const setup_rect_t &r) {
  setup_vertex_t o = v;
  o.pos[0] += dx * v.pos[3] / ((r.R - r.L) * 0.5f);
  o.pos[1] += dy * v.pos[3] / ((r.B - r.T) * 0.5f);
  return o;
}

static inline vec4f clip_to_screen(const setup_vertex_t &v, const setup_rect_t &r) {
  return ClipToScreen({v.pos[0], v.pos[1], v.pos[2], v.pos[3]},
                      r.L, r.R, r.T, r.B, r.zn, r.zf, r.halfz);
}

// Clip the segment (a, b) against one plane (signed distances da, db), in place.
// False when none of it is on the kept side.
static inline bool clip_line_plane(setup_vertex_t &a, setup_vertex_t &b, float da, float db) {
  if (da < 0.0f && db < 0.0f) {
    return false;
  }
  if (da < 0.0f) {
    a = vertex_lerp(a, b, da / (da - db));
  } else if (db < 0.0f) {
    b = vertex_lerp(b, a, db / (db - da));
  }
  return true;
}

static inline bool clip_line_near(setup_vertex_t &a, setup_vertex_t &b, bool halfz,
                                  bool near_clip_off) {
  if (!clip_line_plane(a, b, near_dist(a, halfz, near_clip_off), near_dist(b, halfz, near_clip_off))) {
    return false;
  }
  // and the far plane, which keeps an end behind the eye out (far_dist)
  return near_clip_off || clip_line_plane(a, b, far_dist(a), far_dist(b));
}

// Bresenham line ends by the diamond-exit rule: the
// line becomes a parallelogram across its minor axis, its two ends moved along
// the major axis so that it covers exactly the pixels whose diamond
// (|x - xc| + |y - yc| < 1/2) the segment exits. a and b are the window
// positions of the ends; the offsets come back for the end drawn first
// (`first_is_a` says which) and the other.
struct line_ends_t {
  bool xmajor, first_is_a;
  float first_dx, first_dy, last_dx, last_dy;
};

// floor() through a round-down conversion: a float floor lowers to a branchy
// sequence the divergent code generator does not take, and window
// coordinates fit an int.
static inline float floor_w(float f) { return (float)GFX_F2I32(__builtin_floorf(f)); }
static inline float fracf_pos(float f) { return f - floor_w(f); }

static inline line_ends_t bresenham_line_ends(float ax, float ay, float bx, float by) {
  auto sgn = [](float x) { return x >= 0.0f; };
  line_ends_t e{};
  const float dx = ax - bx, dy = ay - by;
  float x1diff = ax - floor_w(ax) - 0.5f, y1diff = ay - floor_w(ay) - 0.5f;
  float x2diff = bx - floor_w(bx) - 0.5f, y2diff = by - floor_w(by) - 0.5f;
  bool draw_start, draw_end, will_start, will_end;
  float xo = 0.0f, yo = 0.0f, xoe = 0.0f, yoe = 0.0f;
  e.xmajor = __builtin_fabsf(dx) >= __builtin_fabsf(dy);
  if (e.xmajor) {
    const float dydx = dy / dx;
    if (y2diff == -0.5f && dy < 0.0f) {
      y2diff = 0.5f;
    }
    if (__builtin_fabsf(x1diff) + __builtin_fabsf(y1diff) < 0.5f) {
      draw_start = true;
    } else if (sgn(x1diff) == sgn(-dx)) {
      draw_start = false;
    } else if (sgn(-y1diff) != sgn(dy)) {
      draw_start = true;
    } else {
      const float yi = fracf_pos(ay) + x1diff * dydx;
      draw_start = yi < 1.0f && yi > 0.0f;
    }
    if (__builtin_fabsf(x2diff) + __builtin_fabsf(y2diff) < 0.5f) {
      draw_end = false;
    } else if (sgn(x2diff) != sgn(-dx)) {
      draw_end = false;
    } else if (sgn(-y2diff) == sgn(dy)) {
      draw_end = true;
    } else {
      const float yi = fracf_pos(by) + x2diff * dydx;
      draw_end = yi < 1.0f && yi > 0.0f;
    }
    if (dx < 0.0f) {
      e.first_is_a = false;
      will_start = x1diff <= 0.0f;
      if (will_start != draw_start) {
        xoe = -x1diff - 0.5f;
        yoe = xoe * dydx;
      }
      will_end = x2diff > 0.0f;
      if (will_end != draw_end) {
        xo = -x2diff - 0.5f;
        yo = xo * dydx;
      }
    } else {
      e.first_is_a = true;
      will_start = x1diff > 0.0f;
      if (will_start != draw_start) {
        xo = -x1diff + 0.5f;
        yo = xo * dydx;
      }
      will_end = x2diff <= 0.0f;
      if (will_end != draw_end) {
        xoe = -x2diff + 0.5f;
        yoe = xoe * dydx;
      }
    }
  } else {
    const float dxdy = dx / dy;
    if (x2diff == -0.5f && dx < 0.0f) {
      x2diff = 0.5f;
    }
    if (__builtin_fabsf(x1diff) + __builtin_fabsf(y1diff) < 0.5f) {
      draw_start = true;
    } else if (sgn(-y1diff) == sgn(dy)) {
      draw_start = false;
    } else if (sgn(x1diff) != sgn(-dx)) {
      draw_start = true;
    } else {
      const float xi = fracf_pos(ax) + y1diff * dxdy;
      draw_start = xi < 1.0f && xi > 0.0f;
    }
    if (__builtin_fabsf(x2diff) + __builtin_fabsf(y2diff) < 0.5f) {
      draw_end = false;
    } else if (sgn(-y2diff) != sgn(dy)) {
      draw_end = false;
    } else if (sgn(x2diff) == sgn(-dx)) {
      draw_end = true;
    } else {
      const float xi = fracf_pos(bx) + y2diff * dxdy;
      draw_end = xi < 1.0f && xi >= 0.0f;
    }
    if (dy > 0.0f) {
      e.first_is_a = false;
      will_start = y1diff > 0.0f;
      will_end = y2diff <= 0.0f;
      if (will_start != draw_start) {
        yoe = -y1diff + 0.5f;
        xoe = yoe * dxdy;
      }
      if (will_end != draw_end) {
        yo = -y2diff + 0.5f;
        xo = yo * dxdy;
      }
    } else {
      e.first_is_a = true;
      will_start = y1diff <= 0.0f;
      will_end = y2diff > 0.0f;
      if (will_start != draw_start) {
        yo = -y1diff - 0.5f;
        xo = yo * dxdy;
      }
      if (will_end != draw_end) {
        yoe = -y2diff - 0.5f;
        xoe = yoe * dxdy;
      }
    }
  }
  e.first_dx = xo;
  e.first_dy = yo;
  e.last_dx = xoe;
  e.last_dy = yoe;
  return e;
}

// The facing of triangle (v0, v1, v2) as EdgeEquation decides it: 0 front,
// 1 back, -1 when it is culled or has no area. A polygon drawn as lines or
// points is culled and faced as the triangle it is.
static inline int triangle_facing(const setup_vertex_t &v0, const setup_vertex_t &v1,
                                  const setup_vertex_t &v2, const setup_rect_t &r,
                                  uint32_t cull_mode, uint32_t front_face) {
  const vec4f p0 = ClipToHDC({v0.pos[0], v0.pos[1], v0.pos[2], v0.pos[3]},
                             r.L, r.R, r.T, r.B, r.zn, r.zf, r.halfz);
  const vec4f p1 = ClipToHDC({v1.pos[0], v1.pos[1], v1.pos[2], v1.pos[3]},
                             r.L, r.R, r.T, r.B, r.zn, r.zf, r.halfz);
  const vec4f p2 = ClipToHDC({v2.pos[0], v2.pos[1], v2.pos[2], v2.pos[3]},
                             r.L, r.R, r.T, r.B, r.zn, r.zf, r.halfz);
  vec3f edges[3];
  bool back = false;
  if (!EdgeEquation(edges, p0, p1, p2, cull_mode, &back, front_face)) {
    return -1;
  }
  return back ? 1 : 0;
}

// Barycentric planes of a source triangle (rast_vary_t). The 2DH edge functions
// evaluated at a pixel are proportional to its perspective-correct barycentrics,
// whatever their common scale and sign, so no winding flip or normalization is
// needed -- only the half-pixel centre offset, folded in like the coverage edges.
static inline void setup_vary_planes(const setup_vertex_t &v0, const setup_vertex_t &v1,
                                     const setup_vertex_t &v2, const setup_rect_t &r,
                                     float bary[3][3]) {
  const vec4f p0 = ClipToHDC({v0.pos[0], v0.pos[1], v0.pos[2], v0.pos[3]},
                             r.L, r.R, r.T, r.B, r.zn, r.zf, r.halfz);
  const vec4f p1 = ClipToHDC({v1.pos[0], v1.pos[1], v1.pos[2], v1.pos[3]},
                             r.L, r.R, r.T, r.B, r.zn, r.zf, r.halfz);
  const vec4f p2 = ClipToHDC({v2.pos[0], v2.pos[1], v2.pos[2], v2.pos[3]},
                             r.L, r.R, r.T, r.B, r.zn, r.zf, r.halfz);
  const vec4f *p[3] = {&p0, &p1, &p2};
  for (int i = 0; i < 3; ++i) {
    const vec4f &a = *p[(i + 1) % 3];
    const vec4f &b = *p[(i + 2) % 3];
    const float ex = (a.y * b.w) - (b.y * a.w);
    const float ey = (b.x * a.w) - (a.x * b.w);
    const float ez = (a.x * b.y) - (b.x * a.y);
    bary[i][0] = ex;
    bary[i][1] = ey;
    bary[i][2] = ez + 0.5f * (ex + ey);
  }
}

// The window-depth gradients (dz/dx, dz/dy) of the plane through three screen
// vertices; zero for a degenerate triangle.
template <typename D = setup_div_ieee>
static inline void depth_plane_slopes(const vec4f &ps0, const vec4f &ps1, const vec4f &ps2,
                                      float &za, float &zb) {
  const float twice_area = (ps1.x - ps0.x) * (ps2.y - ps0.y) - (ps2.x - ps0.x) * (ps1.y - ps0.y);
  const float inv = (twice_area != 0.0f) ? D::rcp(twice_area) : 0.0f;
  za = ((ps1.z - ps0.z) * (ps2.y - ps0.y) - (ps2.z - ps0.z) * (ps1.y - ps0.y)) * inv;
  zb = ((ps2.z - ps0.z) * (ps1.x - ps0.x) - (ps1.z - ps0.z) * (ps2.x - ps0.x)) * inv;
}

// The window-depth plane z = ka*X + kb*Y + kc of a triangle given by its
// homogeneous device coordinates (ClipToHDC: X*w, Y*w, z*w, w), solved in
// 2D-homogeneous form: z is affine in the screen, z = (z0 z1 z2) M^-1 (X Y 1)^T
// with M's columns the vertices' (X*w, Y*w, w). No vertex is divided by its w,
// so a vertex the near/far clip leaves at a tiny w -- which projects tens of
// thousands of pixels off screen -- costs no precision, where the plane through
// the three screen vertices cancels its large gradient terms against that
// vertex's depth and misses the depth on screen by up to 1e-3. kc is the plane
// at the screen origin, inside the viewport. False, with nothing written, when
// the system is singular or out of float range.
template <typename D = setup_div_ieee>
static inline bool depth_plane_homogeneous(const vec4f &h0, const vec4f &h1, const vec4f &h2,
                                           float &ka, float &kb, float &kc) {
  // Adjugate columns: c_i = (vertex j) x (vertex k), (i, j, k) cyclic.
  const float c0x = h1.y * h2.w - h1.w * h2.y, c0y = h1.w * h2.x - h1.x * h2.w,
              c0w = h1.x * h2.y - h1.y * h2.x;
  const float c1x = h2.y * h0.w - h2.w * h0.y, c1y = h2.w * h0.x - h2.x * h0.w,
              c1w = h2.x * h0.y - h2.y * h0.x;
  const float c2x = h0.y * h1.w - h0.w * h1.y, c2y = h0.w * h1.x - h0.x * h1.w,
              c2w = h0.x * h1.y - h0.y * h1.x;
  const float det = h0.x * c0x + h0.y * c0y + h0.w * c0w;
  if (!(det != 0.0f) || !__builtin_isfinite(det)) {
    return false;
  }
  // Solve for the depth relative to a reference vertex's, that of the vertex
  // with the largest |w| (the one division is well conditioned). The w row of
  // M^-1 sums to zero against the vertices' w, so the plane is the same, but a
  // primitive of constant depth now leaves no residual and gets exactly its
  // depth: solving with the full depths over a rounded 1/det stored 0.49999997
  // for a 25x19 quad at 0.5 (tests/vulkan/rtinplace, unittest gfx_depth_plane).
  const vec4f &hr = (__builtin_fabsf(h1.w) > __builtin_fabsf(h0.w))
                        ? ((__builtin_fabsf(h2.w) > __builtin_fabsf(h1.w)) ? h2 : h1)
                        : ((__builtin_fabsf(h2.w) > __builtin_fabsf(h0.w)) ? h2 : h0);
  const float zr = D::div_rn(hr.z, hr.w);
  const float r0 = h0.z - zr * h0.w, r1 = h1.z - zr * h1.w, r2 = h2.z - zr * h2.w;
  const float a = D::div(r0 * c0x + r1 * c1x + r2 * c2x, det);
  const float b = D::div(r0 * c0y + r1 * c1y + r2 * c2y, det);
  const float c = zr + D::div(r0 * c0w + r1 * c1w + r2 * c2w, det);
  if (!__builtin_isfinite(a) || !__builtin_isfinite(b) || !__builtin_isfinite(c)) {
    return false;
  }
  ka = a;
  kb = b;
  kc = c;
  return true;
}

// The bias setup_depth_bias_t describes, for a depth plane of gradients za, zb
// over a primitive whose window depths are z0..z2.
static inline float depth_bias_offset(const setup_depth_bias_t &b, float za, float zb,
                                      float z0, float z1, float z2) {
  float r = 1.0f;
  if (b.float_depth) {
    // 2^(e - 23), e the unbiased exponent of the largest magnitude depth; at
    // least the smallest normal, so a tiny depth still gets a non-zero bias.
    const float zm = fmax2(__builtin_fabsf(z0), fmax2(__builtin_fabsf(z1), __builtin_fabsf(z2)));
    const int32_t e = (int32_t)((__builtin_bit_cast(uint32_t, zm) >> 23) & 0xff) - 127;
    const int32_t be = e - 23 + 127;
    r = __builtin_bit_cast(float, (uint32_t)(be > 1 ? be : 1) << 23);
  }
  float o = b.constant * r + b.slope * fmax2(__builtin_fabsf(za), __builtin_fabsf(zb));
  if (b.clamp > 0.0f) {
    o = fmin2(o, b.clamp);
  } else if (b.clamp < 0.0f) {
    o = fmax2(o, b.clamp);
  }
  return o;
}

// An edge whose line misses the render target is the same sign over every
// point the rasterizer can sample, so it is replaced by a constant: kept (inside)
// or the whole primitive dropped (outside). The region has to be the render
// target, not the primitive's bbox: the rasterizer walks whole bins, so an edge
// outside the bbox can still be the one that bounds the primitive in its bin.
// It spans the pixels' corners, not their centres, since multisample positions
// lie anywhere inside a pixel. What is left of the edges crosses the render
// target, which keeps their constant term within the fixed-point range however
// far the vertices lie outside it. Coverage-only: the edges no longer carry
// barycentrics.
static inline bool trivialize_edges(vec3f edges[3], int width, int height) {
  const float x0 = 0.0f, x1 = (float)width;
  const float y0 = 0.0f, y1 = (float)height;
  for (int i = 0; i < 3; ++i) {
    const vec3f &e = edges[i];
    const float c00 = e.x * x0 + e.y * y0 + e.z, c10 = e.x * x1 + e.y * y0 + e.z;
    const float c01 = e.x * x0 + e.y * y1 + e.z, c11 = e.x * x1 + e.y * y1 + e.z;
    if (c00 > 0.0f && c10 > 0.0f && c01 > 0.0f && c11 > 0.0f) {
      edges[i] = {0.0f, 0.0f, 1.0f};
    } else if (c00 < 0.0f && c10 < 0.0f && c01 < 0.0f && c11 < 0.0f) {
      return false; // no point of the render target is inside it
    }
  }
  return true;
}

// Exact coverage edges of a triangle whose screen vertices s0..s2 lie on the
// sub-pixel grid (snap_subpixel). In units of 1/2^SETUP_SUBPIXEL_BITS pixel the
// vertices are integers, so each edge's gradients are integers and its constant
// an integer in 1/2^(2*SETUP_SUBPIXEL_BITS) -- Q16 exactly, half-pixel centre
// offset included. The RASTER unit evaluates the edges with integer adds, so a
// pixel centre at any distance from an edge, on it included, is decided as the
// reference rasterizer decides it. An edge `triv` replaced by a constant
// (trivialize_edges) stays that constant. Only when an edge's values over the
// region the RASTER unit evaluates do not fit Q15.16 is it scaled down by a
// power of two, which rounds. That region is every bin the render target
// touches, not the target itself: the unit walks whole bins
// (1 << VX_CFG_RASTER_BIN_LOG_SIZE px, aligned) and tests one against an edge
// as its value at the bin origin plus extents << VX_CFG_RASTER_BIN_LOG_SIZE, in
// 32 bits (the rasterizer's tile overlap test).
// Bounded by the target alone, a short target (128x16, 256x1, 16x256) kept a
// gradient of 2^24 or more, since its constant term stays small; shifted by the
// bin size it wrapped negative, every bin was rejected and nothing was drawn.
// Returns 0 when the snapped triangle has no area (no fragments), -1 when a
// vertex is too far out to carry sub-pixel bits (the caller keeps the float
// edges), 1 otherwise.
static inline int snapped_edges_fixed(vec3e_t out[3], const vec4f &s0, const vec4f &s1,
                                      const vec4f &s2, const vec3f triv[3],
                                      int width, int height) {
  static_assert(2 * SETUP_SUBPIXEL_BITS == 16, "edge constants are Q16");
  // The bin-aligned extent the RASTER unit evaluates the edges over.
  const int64_t bin = (int64_t)1 << SETUP_RASTER_BIN_LOG;
  const int64_t walk_w = ((int64_t)width + bin - 1) / bin * bin;
  const int64_t walk_h = ((int64_t)height + bin - 1) / bin * bin;
  const float one = (float)(1 << SETUP_SUBPIXEL_BITS);
  const vec4f *s[3] = {&s0, &s1, &s2};
  int64_t X[3], Y[3];
  for (int i = 0; i < 3; ++i) {
    const float fx = s[i]->x * one, fy = s[i]->y * one;
    if (!(__builtin_fabsf(fx) < 8388608.0f) || !(__builtin_fabsf(fy) < 8388608.0f)) {
      return -1;
    }
    X[i] = (int64_t)fx;
    Y[i] = (int64_t)fy;
  }
  int64_t A[3], B[3], C[3];
  for (int i = 0; i < 3; ++i) {
    const int j = (i + 1) % 3, k = (i + 2) % 3;
    A[i] = Y[j] - Y[k];
    B[i] = X[k] - X[j];
    C[i] = X[j] * Y[k] - X[k] * Y[j];
  }
  // Every edge evaluates to the same twice-area at its opposite vertex.
  const int64_t D = A[0] * X[0] + B[0] * Y[0] + C[0];
  if (D == 0) {
    return 0;
  }
  const int64_t sg = D < 0 ? -1 : 1;
  for (int i = 0; i < 3; ++i) {
    if (triv[i].x == 0.0f && triv[i].y == 0.0f) {
      out[i].x = FloatE(0);
      out[i].y = FloatE(0);
      out[i].z = FloatE(1);
      continue;
    }
    int64_t a = sg * A[i] * (int64_t)(1 << (16 - SETUP_SUBPIXEL_BITS));
    int64_t b = sg * B[i] * (int64_t)(1 << (16 - SETUP_SUBPIXEL_BITS));
    int64_t c = sg * C[i] + (a + b) / 2; // a + b is even: the centre offset is exact
    auto mag = [](int64_t v) { return v < 0 ? -v : v; };
    int64_t m = mag(a) > mag(b) ? mag(a) : mag(b);
    for (int cy = 0; cy < 2; ++cy) {
      for (int cx = 0; cx < 2; ++cx) {
        const int64_t e = c + a * (cx ? walk_w : 0) + b * (cy ? walk_h : 0);
        m = mag(e) > m ? mag(e) : m;
      }
    }
    int sh = 0;
    while ((m >> sh) >= ((int64_t)1 << 30)) {
      ++sh;
    }
    out[i].x = FloatE::make((int32_t)(a >> sh));
    out[i].y = FloatE::make((int32_t)(b >> sh));
    out[i].z = FloatE::make((int32_t)(c >> sh));
  }
  return 1;
}

// Full per-triangle setup. Fills out_prim (edges + attrib deltas) and out_bbox
// (screen bbox clamped to the render target). Returns false when the triangle
// is culled (degenerate or empty bbox) — matching Binning()'s two `continue`s.
// `zbias` is a depth bias computed elsewhere (a polygon drawn as lines or points
// takes its source triangle's), added to the one `bias` describes.
// vp carries the app viewport transform; nullptr => the default full-framebuffer
// y-down viewport (screen = ndc mapped onto [0,width] x [0,height], y-down).
template <typename D = setup_div_ieee>
static inline bool setup_triangle(const setup_vertex_t &v0,
                                  const setup_vertex_t &v1,
                                  const setup_vertex_t &v2,
                                  int GFX_SETUP_UNIFORM width, int GFX_SETUP_UNIFORM height,
                                  float GFX_SETUP_UNIFORM near, float GFX_SETUP_UNIFORM far,
                                  rast_prim_t &out_prim, setup_bbox_t &out_bbox,
                                  uint32_t GFX_SETUP_UNIFORM cull_mode = SETUP_CULL_NONE,
                                  const setup_viewport_t *vp = nullptr,
                                  uint32_t GFX_SETUP_UNIFORM front_face = SETUP_FRONT_POSITIVE,
                                  bool GFX_SETUP_UNIFORM coverage_only = false,
                                  const setup_depth_bias_t *GFX_SETUP_UNIFORM bias = nullptr,
                                  float zbias = 0.0f) {
  vec4f p0 = { v0.pos[0], v0.pos[1], v0.pos[2], v0.pos[3] };
  vec4f p1 = { v1.pos[0], v1.pos[1], v1.pos[2], v1.pos[3] };
  vec4f p2 = { v2.pos[0], v2.pos[1], v2.pos[2], v2.pos[3] };

  const setup_rect_t rc = setup_rect(vp, width, height, near, far);
  const float L = rc.L, R = rc.R, T = rc.T, B = rc.B;
  const bool halfz = rc.halfz;
  const float zn = rc.zn, zf = rc.zf;

  // Edge equations in HDC.
  vec3f edges[3];
  bool back = false;
  const vec4f ph0 = ClipToHDC<D>(p0, L, R, T, B, zn, zf, halfz, coverage_only);
  const vec4f ph1 = ClipToHDC<D>(p1, L, R, T, B, zn, zf, halfz, coverage_only);
  const vec4f ph2 = ClipToHDC<D>(p2, L, R, T, B, zn, zf, halfz, coverage_only);
  if (!EdgeEquation(edges, ph0, ph1, ph2, cull_mode, &back, front_face)) {
    return false; // degenerate or face-culled
  }
  out_prim.facing = back ? 1u : 0u;
  out_prim.scissor_x = RAST_SCISSOR_PACK(0, width);
  out_prim.scissor_y = RAST_SCISSOR_PACK(0, height);

  // Screen-space bbox (clamped to render target).
  vec4f ps0 = ClipToScreen<D>(p0, L, R, T, B, zn, zf, halfz, coverage_only);
  vec4f ps1 = ClipToScreen<D>(p1, L, R, T, B, zn, zf, halfz, coverage_only);
  vec4f ps2 = ClipToScreen<D>(p2, L, R, T, B, zn, zf, halfz, coverage_only);
  {
    float left   = fmin2(ps0.x, fmin2(ps1.x, ps2.x));
    float right  = fmax2(ps0.x, fmax2(ps1.x, ps2.x));
    float top    = fmin2(ps0.y, fmin2(ps1.y, ps2.y));
    float bottom = fmax2(ps0.y, fmax2(ps1.y, ps2.y));
    int l = GFX_F2I32(__builtin_floorf(left));
    int r = GFX_F2I32(__builtin_ceilf(right));
    int t = GFX_F2I32(__builtin_floorf(top));
    int b = GFX_F2I32(__builtin_ceilf(bottom));
    out_bbox.bbL = (uint32_t)imax2(l, 0);
    out_bbox.bbR = (uint32_t)imin2(r, width);
    out_bbox.bbT = (uint32_t)imax2(t, 0);
    out_bbox.bbB = (uint32_t)imin2(b, height);
    if ((int)out_bbox.bbR <= (int)out_bbox.bbL ||
        (int)out_bbox.bbB <= (int)out_bbox.bbT)
      return false;  // empty
    // The primitive's own rectangle is its bbox: no sample outside it can be
    // inside the triangle, and the rasterizer tests every pixel of the bins the
    // bbox touches against the edges alone. A near-degenerate triangle's edges
    // need not close it there: two vertices a fraction of a pixel apart leave
    // the short edge between them a few bits of direction after the shared
    // Q15.16 scaling (EdgeToFixed), the two long edges are then nearly one line
    // facing both ways, and the coverage ran on along that line's extension
    // across the whole bin. setup_scissor narrows this further by the app's.
    out_prim.scissor_x = RAST_SCISSOR_PACK(out_bbox.bbL, out_bbox.bbR);
    out_prim.scissor_y = RAST_SCISSOR_PACK(out_bbox.bbT, out_bbox.bbB);
  }

  if (coverage_only && !trivialize_edges(edges, width, height)) {
    return false;
  }

  // Coverage alone is decided exactly on the snapped vertices; edges that also
  // carry barycentrics keep the homogeneous ones, normalized.
  int exact = -1;
  if (coverage_only) {
    exact = snapped_edges_fixed(out_prim.edges, ps0, ps1, ps2, edges, width, height);
    if (exact == 0) {
      return false; // no area once snapped
    }
#ifdef GFX_SETUP_DBG_NO_EDGE_FALLBACK
    if (exact < 0) {
      return false; // known-bad control (SimX geometry front end only): no float fallback
    }
#endif
  }
  if (exact < 0) {
    // Half-pixel sampling offset, then Q15.16 edges.
    edges[0].z += edges[0].x * 0.5f + edges[0].y * 0.5f;
    edges[1].z += edges[1].x * 0.5f + edges[1].y * 0.5f;
    edges[2].z += edges[2].x * 0.5f + edges[2].y * 0.5f;
    EdgeToFixed<D>(out_prim.edges, edges, coverage_only);
  }

  // Affine attribute deltas (a0-a2, a1-a2, a2) in Q7.24.
  auto delta = [](rast_attrib_t &d, float a0, float a1, float a2) {
    d.x = GFX_FIXED_A(a0 - a2);
    d.y = GFX_FIXED_A(a1 - a2);
    d.z = GFX_FIXED_A(a2);
  };
  // Depth is a fixed-function screen-space plane: post-projection Z is affine in
  // the screen (x,y) of a planar triangle, so the FF path interpolates it as a
  // plane Z = A'*x + B'*y + C' rather than a per-pixel perspective barycentric
  // (which is not affine when w varies). The plane is solved directly from the
  // three screen vertices; the raster early-Z and the FS evaluate the identical
  // fixed-point MAC, so early-Z and late-Z agree bit-for-bit. attribs.z carries
  // {x:A', y:B', z:C'} (not the {a0-a2,a1-a2,a2} deltas used by the other attrs).
  {
    float za, zb;
    // The device front end (coverage_only) solves the plane from the snapped
    // homogeneous vertices (depth_plane_homogeneous), which keeps its precision
    // when the clip leaves a vertex far off screen; z0 is then the plane at the
    // centre of the bbox's first pixel, the float plane's origin. Host
    // Binning() keeps the plane through the screen vertices, relative to vertex 0.
    float kc = 0.0f;
    const bool hom = coverage_only && depth_plane_homogeneous<D>(ph0, ph1, ph2, za, zb, kc);
    if (!hom) {
      depth_plane_slopes<D>(ps0, ps1, ps2, za, zb);
    }
    const float ox = hom ? (float)out_bbox.bbL : ps0.x - 0.5f;
    const float oy = hom ? (float)out_bbox.bbT : ps0.y - 0.5f;
    const float z0 = hom ? za * (ox + 0.5f) + zb * (oy + 0.5f) + kc : ps0.z;
    // C' evaluated so an integer-pixel MAC samples Z at the pixel center
    // (X+0.5, Y+0.5) — matching the +0.5 half-pixel offset the coverage edges use.
    float zc = hom ? kc + 0.5f * (za + zb)
                   : ps0.z - za * ps0.x - zb * ps0.y + 0.5f * (za + zb);
    float zo = zbias;
    if (bias && bias->enable) {
      zo += depth_bias_offset(*bias, za, zb, ps0.z, ps1.z, ps2.z);
    }
    zc += zo;
    // A vertex just past w = 0 (no near clip) projects to an enormous depth,
    // and a steep plane puts C' far outside Q7.24; the coefficients saturate
    // rather than wrap, as the fragment shader evaluates the plane in 64 bits
    // and saturates it, and so the conversion is defined on every target.
    out_prim.attribs.z.x = GFX_FIXED_A(fsat_a(za));
    out_prim.attribs.z.y = GFX_FIXED_A(fsat_a(zb));
    out_prim.attribs.z.z = GFX_FIXED_A(fsat_a(zc));
    if (coverage_only) {
      SETUP_PRIM_DEPTH_BIAS(out_prim) = GFX_FIXED_A(fsat_a(zo));
      // The pixel at integer (x, y) is sampled at its centre (x + 0.5, y + 0.5).
      rast_attrib_t &zf = SETUP_PRIM_ZFLOAT_PLANE(out_prim);
      rast_attrib_t &zo0 = SETUP_PRIM_ZFLOAT_ORIGIN(out_prim);
      zf.x = FloatA::make(__builtin_bit_cast(int32_t, za));
      zf.y = FloatA::make(__builtin_bit_cast(int32_t, zb));
      zf.z = FloatA::make(__builtin_bit_cast(int32_t, z0 + zo));
      zo0.x = FloatA::make(__builtin_bit_cast(int32_t, ox));
      zo0.y = FloatA::make(__builtin_bit_cast(int32_t, oy));
      zo0.z = FloatA::make(0);
    }
  }
  if (coverage_only) {
    return true;
  }
  // Perspective-correct varyings: premultiply each colour/texcoord by the
  // vertex's 1/w and carry a separate 1/w plane; the FS interpolates every plane
  // affinely in screen space then divides the colour/uv planes by the
  // interpolated 1/w to recover the perspective-correct attribute. 1/w is
  // constant across a screen-aligned triangle, so this reduces exactly to affine
  // interpolation there. Depth (attribs.z) stays a pure screen-space plane.
  float rhw0 = (p0.w != 0.0f) ? D::rcp(p0.w) : 0.0f;
  float rhw1 = (p1.w != 0.0f) ? D::rcp(p1.w) : 0.0f;
  float rhw2 = (p2.w != 0.0f) ? D::rcp(p2.w) : 0.0f;
  // Normalize the three 1/w by their max magnitude before storing: 1/w is
  // unbounded as w->0 (the near clip bounds z+w, not w), so raw a·(1/w) / (1/w)
  // would overflow the Q7.24 range for near geometry. The common scale cancels
  // in the FS divide interp(a/w)/interp(1/w), so this is exact — not lossy.
  float rhw_max = fmax2(fmax2(__builtin_fabsf(rhw0), __builtin_fabsf(rhw1)),
                        __builtin_fabsf(rhw2));
  float rhw_scale = (rhw_max != 0.0f) ? D::rcp(rhw_max) : 0.0f;
  rhw0 *= rhw_scale; rhw1 *= rhw_scale; rhw2 *= rhw_scale;
  // Guard the fixed-point range of the premultiplied planes. Colours are <=1, but
  // texcoords (tiling/wrap UV well beyond 1.0) can drive a*(1/w) past FloatA's
  // ~+-128 Q7.24 range, silently wrapping to garbage UV. Every perspective plane
  // (r,g,b,a,u,v,rhw) carries the SAME rhw scale and the FS recovers the attribute
  // as interp(a*rhw)/interp(rhw), so an extra common power-of-2 downscale on
  // rhw0/1/2 cancels exactly in that divide — exact, not lossy. Fold in the
  // smallest power of 2 that keeps the emitted deltas (up to 2x a vertex value) in
  // range; when the UV is already in range no scaling is applied (byte-identical to
  // the un-guarded path, so in-range colour/UV and the perspective goldens are
  // untouched). Only the texcoords are probed: colour is [0,1], and the current
  // varying2 users (cube textureGrad coord/gradients) stay well inside range, so
  // probing texcoords alone keeps native/host draws (which may leave varying2
  // unset) bit-identical — the unread w0..w5 planes never reach the framebuffer.
  {
    float attr_max = 0.0f;
    attr_max = fmax2(attr_max, __builtin_fabsf(v0.texcoord[0] * rhw0));
    attr_max = fmax2(attr_max, __builtin_fabsf(v1.texcoord[0] * rhw1));
    attr_max = fmax2(attr_max, __builtin_fabsf(v2.texcoord[0] * rhw2));
    attr_max = fmax2(attr_max, __builtin_fabsf(v0.texcoord[1] * rhw0));
    attr_max = fmax2(attr_max, __builtin_fabsf(v1.texcoord[1] * rhw1));
    attr_max = fmax2(attr_max, __builtin_fabsf(v2.texcoord[1] * rhw2));
    // Keep a single vertex value <= 32 so the delta a0-a2 (<= 2x) stays <= 64,
    // half of FloatA's +-128 range — headroom for rounding and the direct a2 plane.
    for (int g = 0; g < 24 && attr_max > 32.0f; ++g) {
      rhw0 *= 0.5f; rhw1 *= 0.5f; rhw2 *= 0.5f; attr_max *= 0.5f;
      rhw_scale *= 0.5f;   // the fold is part of the scale gl_FragCoord.w undoes
    }
  }
  // Record the total premultiplier so a consumer that reads the rhw plane on its
  // own can recover 1/w. Every varying divides it out implicitly and never needs
  // this; gl_FragCoord.w is the one reader that does.
  out_prim.rhw_scale = rhw_scale;
  delta(out_prim.attribs.r,   v0.color[0]    * rhw0, v1.color[0]    * rhw1, v2.color[0]    * rhw2);
  delta(out_prim.attribs.g,   v0.color[1]    * rhw0, v1.color[1]    * rhw1, v2.color[1]    * rhw2);
  delta(out_prim.attribs.b,   v0.color[2]    * rhw0, v1.color[2]    * rhw1, v2.color[2]    * rhw2);
  delta(out_prim.attribs.a,   v0.color[3]    * rhw0, v1.color[3]    * rhw1, v2.color[3]    * rhw2);
  delta(out_prim.attribs.u,   v0.texcoord[0] * rhw0, v1.texcoord[0] * rhw1, v2.texcoord[0] * rhw2);
  delta(out_prim.attribs.v,   v0.texcoord[1] * rhw0, v1.texcoord[1] * rhw1, v2.texcoord[1] * rhw2);
  delta(out_prim.attribs.w0,  v0.varying2[0] * rhw0, v1.varying2[0] * rhw1, v2.varying2[0] * rhw2);
  delta(out_prim.attribs.w1,  v0.varying2[1] * rhw0, v1.varying2[1] * rhw1, v2.varying2[1] * rhw2);
  delta(out_prim.attribs.w2,  v0.varying2[2] * rhw0, v1.varying2[2] * rhw1, v2.varying2[2] * rhw2);
  delta(out_prim.attribs.w3,  v0.varying2[3] * rhw0, v1.varying2[3] * rhw1, v2.varying2[3] * rhw2);
  delta(out_prim.attribs.w4,  v0.varying2[4] * rhw0, v1.varying2[4] * rhw1, v2.varying2[4] * rhw2);
  delta(out_prim.attribs.w5,  v0.varying2[5] * rhw0, v1.varying2[5] * rhw1, v2.varying2[5] * rhw2);
  delta(out_prim.attribs.rhw, rhw0, rhw1, rhw2);
  return true;
}

// Confine a set-up primitive to the window rectangle (scissor_x, scissor_y),
// packed as rast_prim_t's: the record keeps the intersection for the
// rasterizer's per-pixel test, and the bbox shrinks to it so binning skips the
// bins it excludes. False when nothing of the primitive's bbox is left.
static inline bool setup_scissor(rast_prim_t &prim, setup_bbox_t &bbox,
                                 uint32_t scissor_x, uint32_t scissor_y) {
  auto umax = [](uint32_t a, uint32_t b) { return a > b ? a : b; };
  auto umin = [](uint32_t a, uint32_t b) { return a < b ? a : b; };
  const uint32_t l = umax(RAST_SCISSOR_LO(prim.scissor_x), RAST_SCISSOR_LO(scissor_x));
  const uint32_t r = umin(RAST_SCISSOR_HI(prim.scissor_x), RAST_SCISSOR_HI(scissor_x));
  const uint32_t t = umax(RAST_SCISSOR_LO(prim.scissor_y), RAST_SCISSOR_LO(scissor_y));
  const uint32_t b = umin(RAST_SCISSOR_HI(prim.scissor_y), RAST_SCISSOR_HI(scissor_y));
  bbox.bbL = umax(bbox.bbL, l);
  bbox.bbR = umin(bbox.bbR, r);
  bbox.bbT = umax(bbox.bbT, t);
  bbox.bbB = umin(bbox.bbB, b);
  if (bbox.bbR <= bbox.bbL || bbox.bbB <= bbox.bbT) {
    return false;
  }
  prim.scissor_x = RAST_SCISSOR_PACK(l, r);
  prim.scissor_y = RAST_SCISSOR_PACK(t, b);
  return true;
}

} // namespace gfx_setup
