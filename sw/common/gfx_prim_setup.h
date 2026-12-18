#pragma once

// The per-primitive setup of the geometry front end, as a pure function of a
// primitive's vertices and the draw's pipe_arg_t: clip, cull, viewport and
// triangle/line/point setup into rast_prim_t records and the varying record
// they share. Moved verbatim out of gfx_frontend_k.h so that two producers run
// the identical source: the SIMT front-end kernels (gfx_frontend_k.h, which
// add the memory-reading helpers and the scan/bin stages around it) and the
// SimX model of the fixed-function geometry front end (sim/simx/raster), which
// builds with GFX_SETUP_DEVICE_CVT so float-to-integer conversions saturate as
// RISC-V's do, and with GFX_SETUP_GEOM_DIV so a setup job divides as the unit's
// setup engine does (pipe_setup_div). The setup math reads no memory. The
// per-primitive fetch helpers at the end (primitive assembly, the vertex words
// setup takes, the viewport slot) read through a memory accessor each producer
// supplies: the kernel's dereferences device pointers, the model's reads its
// vertex line buffer.

#include <gfx_frontend_abi.h> // pipe_arg_t, setup types, SETUP_*
#include <gfx_setup.h>        // gfx_setup::{clip_near, setup_triangle}
#include <stdint.h>
#include <stddef.h>

#ifndef __UNIFORM__
#define __UNIFORM__
#endif

namespace gfx_pipe {

using gfx_setup::clip_near;
using gfx_setup::rast_prim_t;
using gfx_setup::setup_triangle;
using vortex::graphics::FloatA;
using vortex::graphics::rast_bin_header_t;

// How the setup jobs (setup_triangle) divide: the C operators, or in a host
// model of the geometry unit (GFX_SETUP_GEOM_DIV) its setup engine's table
// reciprocal (gfx_setup.h).
#ifdef GFX_SETUP_GEOM_DIV
using pipe_setup_div = gfx_setup::setup_div_geom;
#else
using pipe_setup_div = gfx_setup::setup_div_ieee;
#endif

static inline uint32_t pipe_umin(uint32_t a, uint32_t b) { return a < b ? a : b; }

// A record zeroed or copied whole, as straight-line word stores: the front end
// runs a small draw on one warp, where a memset or memcpy call costs more in its
// loop's branches and divergence bookkeeping than the record's words. (Every
// record here is a plain aggregate whose value-initialisation is all zero bits.)
template <typename T>
static inline __attribute__((always_inline)) void pipe_zero(T &x) {
#if __has_builtin(__builtin_memset_inline)
  __builtin_memset_inline(&x, 0, sizeof(T));
#else
  x = T{};
#endif
}

template <typename T>
static inline __attribute__((always_inline)) void pipe_copy(T &dst, const T &src) {
#if __has_builtin(__builtin_memcpy_inline)
  __builtin_memcpy_inline(&dst, &src, sizeof(T));
#else
  dst = src;
#endif
}

// The VS records draw primitive t reads, by prim_type (see pipe_arg_t): a
// triangle's three vertices, a line's two ends (the second repeated), a point's
// one vertex three times, or a polygon's triangle with the edge or vertex
// t % 3 it stands for.
struct pipe_prim_ref {
  uint32_t rec[3];
  uint32_t sub;
  uint32_t id; // gl_PrimitiveID, or with PIPE_LIST_AUX_PRIMREC its primitive record
};

// Clip + setup of one triangle into at most SETUP_MAX_SUB records.
static uint32_t
pipe_setup_triangle(const setup_vertex_t &a, const setup_vertex_t &b, const setup_vertex_t &c,
                    int W, int H, const pipe_arg_t *arg, const setup_viewport_t *vp,
                    bool coverage_only, rast_prim_t *prim_out, setup_bbox_t *bbox_out) {
  // Each subtriangle is set up in the next free output slot, which a rejected
  // one leaves for the next: nothing reads a slot past the count returned.
  uint32_t kept = 0;
  auto setup_sub = [&](const setup_vertex_t &p0, const setup_vertex_t &p1,
                       const setup_vertex_t &p2) {
    rast_prim_t &prim = prim_out[kept];
    setup_bbox_t &bb = bbox_out[kept];
    pipe_zero(prim);
    pipe_zero(bb);
    if (setup_triangle<pipe_setup_div>(p0, p1, p2, W, H, SETUP_NEAR, SETUP_FAR, prim, bb,
                                       arg->cull_mode, vp, arg->front_face, coverage_only,
                                       &arg->depth_bias)) {
      ++kept;
    }
  };
  // The near plane the clip uses and the depth range setup maps onto have to
  // come from the same convention, so both read it off the bound viewport.
  const bool halfz = vp && vp->halfz, near_off = arg->near_clip_off != 0;
  // A triangle wholly on the kept side of the clip planes is its own single
  // subtriangle -- clip_near would hand back (a, b, c) unchanged -- so it is
  // set up from the vertices themselves, not from copies of them.
  if (gfx_setup::clip_inside(a, halfz, near_off) &&
      gfx_setup::clip_inside(b, halfz, near_off) &&
      gfx_setup::clip_inside(c, halfz, near_off)) {
    setup_sub(a, b, c);
    return kept;
  }
  clip_tri_t sub[SETUP_MAX_SUB];
  int ns = clip_near(a, b, c, sub, halfz, near_off);
  for (int s = 0; s < ns; ++s) {
    setup_sub(sub[s].v[0], sub[s].v[1], sub[s].v[2]);
  }
  return kept;
}

// A quad (a0, a1, b0, b1) as the two triangles the rasterizer takes, every one
// with the given facing and depth bias; a line or point is never culled by
// winding.
static uint32_t
pipe_setup_quad(const setup_vertex_t &a0, const setup_vertex_t &a1,
                const setup_vertex_t &b0, const setup_vertex_t &b1, uint32_t facing, float zbias,
                int W, int H, const setup_viewport_t *vp,
                rast_prim_t *prim_out, setup_bbox_t *bbox_out) {
  uint32_t kept = 0;
  const setup_vertex_t *tri[2][3] = {{&a0, &a1, &b0}, {&b0, &a1, &b1}};
  for (int s = 0; s < 2; ++s) {
    rast_prim_t prim{};
    setup_bbox_t bb{};
    if (setup_triangle<pipe_setup_div>(*tri[s][0], *tri[s][1], *tri[s][2], W, H, SETUP_NEAR,
                                       SETUP_FAR, prim, bb, SETUP_CULL_NONE, vp,
                                       SETUP_FRONT_POSITIVE, true, nullptr, zbias)) {
      prim.facing = facing;
      prim_out[kept] = prim;
      bbox_out[kept] = bb;
      ++kept;
    }
  }
  return kept;
}

// Three floats in a record word triple a coverage-only primitive leaves unused.
static inline void pipe_plane_set(vortex::graphics::rast_attrib_t &p, float x, float y, float z) {
  p.x = FloatA::make(__builtin_bit_cast(int32_t, x));
  p.y = FloatA::make(__builtin_bit_cast(int32_t, y));
  p.z = FloatA::make(__builtin_bit_cast(int32_t, z));
}

// Varying planes that weight record slot `at` by plane `f` alone.
static inline void pipe_vary_set(rast_vary_t &vr, int at, const float f[3]) {
  for (int i = 0; i < 3; ++i) {
    vr.bary[at][i] = f[i];
  }
}

// A line's length in stipple steps: Euclidean for a rectangular line, along the
// major axis for a Bresenham one.
static inline float pipe_stipple_length(const gfx_setup::vec4f &sa, const gfx_setup::vec4f &sb,
                                        uint32_t line_mode) {
  const float dx = __builtin_fabsf(sb.x - sa.x), dy = __builtin_fabsf(sb.y - sa.y);
  if (line_mode == SETUP_LINE_BRESENHAM) {
    return dx > dy ? dx : dy;
  }
  return __builtin_sqrtf(dx * dx + dy * dy);
}

// Line a-b's length in whole stipple steps, as drawn after the near clip: how
// far the counter runs on past it to the next segment.
static inline uint32_t pipe_stipple_steps(setup_vertex_t a, setup_vertex_t b, int W, int H,
                                          const pipe_arg_t *arg, const setup_viewport_t *vp) {
  const gfx_setup::setup_rect_t r = gfx_setup::setup_rect(vp, W, H, SETUP_NEAR, SETUP_FAR);
  if (!gfx_setup::clip_line_near(a, b, r.halfz, arg->near_clip_off != 0)) {
    return 0;
  }
  const float len = pipe_stipple_length(gfx_setup::clip_to_screen(a, r),
                                        gfx_setup::clip_to_screen(b, r), arg->line_mode);
  return (uint32_t)GFX_F2I32(__builtin_ceilf(len)); // ceil through the conversion, as floor_w
}

// A line from a to b, `width` pixels wide, as SETUP_LINE_* shapes it. Its
// varying planes come from the unclipped ends: attributes run from a to b
// along it and stay constant across it. `lo` and `hi` are the record slots
// that take the start and end planes; the third stays zero.
static uint32_t
pipe_setup_line(setup_vertex_t a, setup_vertex_t b, float width, uint32_t facing, float zbias,
                float stipple,
                int W, int H, const pipe_arg_t *arg, const setup_viewport_t *vp,
                rast_prim_t *prim_out, setup_bbox_t *bbox_out, rast_vary_t *vr, int lo, int hi) {
  const gfx_setup::setup_rect_t r = gfx_setup::setup_rect(vp, W, H, SETUP_NEAR, SETUP_FAR);
  const setup_vertex_t a_src = a, b_src = b;
  if (!gfx_setup::clip_line_near(a, b, r.halfz, arg->near_clip_off != 0)) {
    return 0;
  }
  const gfx_setup::vec4f sa = gfx_setup::clip_to_screen(a, r);
  const gfx_setup::vec4f sb = gfx_setup::clip_to_screen(b, r);
  const float dx = sb.x - sa.x, dy = sb.y - sa.y;
  const float len = __builtin_sqrtf(dx * dx + dy * dy);
  if (len == 0.0f) {
    return 0;
  }
  float ox, oy;
  uint32_t kept;
  if (arg->line_mode == SETUP_LINE_BRESENHAM) {
    // A parallelogram a whole number of pixels across the minor axis, its ends
    // moved along the major axis by the diamond-exit rule.
    const gfx_setup::line_ends_t e = gfx_setup::bresenham_line_ends(sa.x, sa.y, sb.x, sb.y);
    const float hw = 0.5f * (float)GFX_F2I32(width + 0.5f);
    ox = e.xmajor ? 0.0f : hw;
    oy = e.xmajor ? hw : 0.0f;
    const float adx = e.first_is_a ? e.first_dx : e.last_dx;
    const float ady = e.first_is_a ? e.first_dy : e.last_dy;
    const float bdx = e.first_is_a ? e.last_dx : e.first_dx;
    const float bdy = e.first_is_a ? e.last_dy : e.first_dy;
    kept = pipe_setup_quad(gfx_setup::clip_offset(a, adx + ox, ady + oy, r),
                           gfx_setup::clip_offset(a, adx - ox, ady - oy, r),
                           gfx_setup::clip_offset(b, bdx + ox, bdy + oy, r),
                           gfx_setup::clip_offset(b, bdx - ox, bdy - oy, r),
                           facing, zbias, W, H, vp, prim_out, bbox_out);
  } else {
    // A smooth line is drawn half a pixel larger all round, at least a pixel
    // each side of its centre, and fades out over that margin.
    const bool smooth = arg->line_mode == SETUP_LINE_SMOOTH;
    const float ux = dx / len, uy = dy / len;
    const float hw = smooth ? (width > 1.0f ? 0.5f * width + 0.5f : 1.0f) : 0.5f * width;
    const float ex = smooth ? 0.5f * ux : 0.0f, ey = smooth ? 0.5f * uy : 0.0f;
    ox = -uy * hw;
    oy = ux * hw;
    kept = pipe_setup_quad(gfx_setup::clip_offset(a, ox - ex, oy - ey, r),
                           gfx_setup::clip_offset(a, -ox - ex, -oy - ey, r),
                           gfx_setup::clip_offset(b, ox + ex, oy + ey, r),
                           gfx_setup::clip_offset(b, -ox + ex, -oy + ey, r),
                           facing, zbias, W, H, vp, prim_out, bbox_out);
    if (smooth) {
      const float mx = 0.5f * (sa.x + sb.x), my = 0.5f * (sa.y + sb.y);
      for (uint32_t s = 0; s < kept; ++s) {
        pipe_plane_set(SETUP_PRIM_SMOOTH_ACROSS(prim_out[s]), -uy, ux, uy * mx - ux * my);
        pipe_plane_set(SETUP_PRIM_SMOOTH_ALONG(prim_out[s]), ux, uy, -(ux * mx + uy * my));
        pipe_plane_set(SETUP_PRIM_SMOOTH_SIZE(prim_out[s]), hw, 0.5f * len + 0.5f, len);
      }
    }
  }
  // The stipple counter as a plane over the window, starting at the drawn start.
  float sx, sy;
  if (arg->line_mode == SETUP_LINE_BRESENHAM) {
    const bool xmajor = __builtin_fabsf(dx) >= __builtin_fabsf(dy);
    sx = xmajor ? (dx >= 0.0f ? 1.0f : -1.0f) : 0.0f;
    sy = xmajor ? 0.0f : (dy >= 0.0f ? 1.0f : -1.0f);
  } else {
    sx = dx / len;
    sy = dy / len;
  }
  const float sc = stipple - (sx * sa.x + sy * sa.y);
  for (uint32_t s = 0; s < kept; ++s) {
    pipe_plane_set(SETUP_PRIM_STIPPLE_PLANE(prim_out[s]), sx, sy, sc);
  }
  if (kept && vr) {
    // A virtual triangle (a, b, b + offset): its first barycentric is the line
    // parameter's complement, the other two together its value.
    float planes[3][3];
    gfx_setup::setup_vary_planes(a_src, b_src, gfx_setup::clip_offset(b_src, ox, oy, r),
                                 r, planes);
    const float end[3] = {planes[1][0] + planes[2][0], planes[1][1] + planes[2][1],
                          planes[1][2] + planes[2][2]};
    pipe_vary_set(*vr, lo, planes[0]);
    pipe_vary_set(*vr, hi, end);
  }
  return kept;
}

// A point at v, `size` pixels square; dropped when its centre lies outside the
// clip volume, as Vulkan clips points. Its record carries the centre and size
// for gl_PointCoord. The varying plane in slot `at` is constant.
static uint32_t
pipe_setup_point(const setup_vertex_t &v, float size, uint32_t facing, float zbias,
                 int W, int H, const pipe_arg_t *arg, const setup_viewport_t *vp,
                 rast_prim_t *prim_out, setup_bbox_t *bbox_out, rast_vary_t *vr, int at) {
  const gfx_setup::setup_rect_t r = gfx_setup::setup_rect(vp, W, H, SETUP_NEAR, SETUP_FAR);
  const float w = v.pos[3];
  if (gfx_setup::near_dist(v, r.halfz, arg->near_clip_off != 0) < 0.0f ||
      v.pos[0] < -w || v.pos[0] > w || v.pos[1] < -w || v.pos[1] > w || size <= 0.0f) {
    return 0;
  }
  const float hs = 0.5f * size;
  const uint32_t kept = pipe_setup_quad(gfx_setup::clip_offset(v, -hs, -hs, r),
                                        gfx_setup::clip_offset(v, hs, -hs, r),
                                        gfx_setup::clip_offset(v, -hs, hs, r),
                                        gfx_setup::clip_offset(v, hs, hs, r),
                                        facing, zbias, W, H, vp, prim_out, bbox_out);
  const gfx_setup::vec4f c = gfx_setup::clip_to_screen(v, r);
  for (uint32_t s = 0; s < kept; ++s) {
    pipe_plane_set(SETUP_PRIM_POINT_PLANE(prim_out[s]), c.x, c.y, size);
    // Full coverage, for a draw whose other face draws smooth lines.
    if (arg->line_mode == SETUP_LINE_SMOOTH) {
      pipe_plane_set(SETUP_PRIM_SMOOTH_SIZE(prim_out[s]), 1.0f, 1.0f, 1.0f);
    }
  }
  if (kept && vr) {
    const float one[3] = {0.0f, 0.0f, 1.0f};
    pipe_vary_set(*vr, at, one);
  }
  return kept;
}

// Clip + setup of primitive t, out-of-line so the FP math does not bloat the
// entry (the merged 9-stage function otherwise overruns the uniform pass).
// Fills `vr` (when non-null) with the varying record every emitted
// subprimitive shares. A line's stipple counter starts at `stipple`.
static uint32_t __attribute__((noinline))
pipe_prim_setup(const setup_vertex_t *v, const pipe_prim_ref &ref, float psize, float stipple,
                int __UNIFORM__ W, int __UNIFORM__ H, const pipe_arg_t *__UNIFORM__ arg,
                const setup_viewport_t *vp, bool __UNIFORM__ coverage_only,
                rast_prim_t *prim_out, setup_bbox_t *bbox_out, rast_vary_t *vr) {
  if (vr) {
    pipe_zero(*vr);
  }
  uint32_t type = arg->prim_type;
  if (type == SETUP_PRIM_POLYGON) {
    const gfx_setup::setup_rect_t r = gfx_setup::setup_rect(vp, W, H, SETUP_NEAR, SETUP_FAR);
    const int facing = gfx_setup::triangle_facing(v[0], v[1], v[2], r, arg->cull_mode,
                                                  arg->front_face);
    if (facing < 0) {
      return 0;
    }
    const uint32_t mode = facing ? arg->poly_back : arg->poly_front;
    if (mode == SETUP_POLY_FILL) {
      if (ref.sub != 0) {
        return 0; // the triangle is drawn once, by its first primitive
      }
      type = SETUP_PRIM_TRIANGLE;
    } else {
      // Its edges and vertices keep the bias of the triangle they come from.
      float zbias = 0.0f;
      if (arg->depth_bias.enable) {
        const gfx_setup::vec4f p0 = gfx_setup::clip_to_screen(v[0], r);
        const gfx_setup::vec4f p1 = gfx_setup::clip_to_screen(v[1], r);
        const gfx_setup::vec4f p2 = gfx_setup::clip_to_screen(v[2], r);
        float za, zb;
        gfx_setup::depth_plane_slopes(p0, p1, p2, za, zb);
        zbias = gfx_setup::depth_bias_offset(arg->depth_bias, za, zb, p0.z, p1.z, p2.z);
      }
      // Flat inputs take the triangle's provoking vertex, which sits in the
      // slot the fragment stage reads and gets a zero plane.
      const uint32_t flat = ref.rec[arg->provoke_last ? 2 : 0];
      const int fs = arg->provoke_last ? 2 : 0;
      const int s0 = arg->provoke_last ? 0 : 1, s1 = arg->provoke_last ? 1 : 2;
      const uint32_t e0 = ref.sub, e1 = (ref.sub + 1) % 3;
      if (vr) {
        vr->vrec[fs] = flat;
        vr->vrec[s0] = ref.rec[e0];
        vr->vrec[s1] = ref.rec[e1];
      }
      if (mode == SETUP_POLY_LINE) {
        // The stipple counter starts once per triangle and runs on over its
        // edges in the order v2-v0, v0-v1, v1-v2.
        float start = 0.0f;
        if (ref.sub != 2) {
          uint32_t steps = pipe_stipple_steps(v[2], v[0], W, H, arg, vp);
          if (ref.sub == 1) {
            steps += pipe_stipple_steps(v[0], v[1], W, H, arg, vp);
          }
          start = (float)steps;
        }
        return pipe_setup_line(v[e0], v[e1], arg->line_width, (uint32_t)facing, zbias, start,
                               W, H, arg, vp, prim_out, bbox_out, vr, s0, s1);
      }
      if (vr) {
        vr->vrec[s1] = ref.rec[e0];
      }
      return pipe_setup_point(v[e0], psize, (uint32_t)facing, zbias, W, H, arg, vp,
                              prim_out, bbox_out, vr, s0);
    }
  }
  if (vr) {
    vr->vrec[0] = ref.rec[0];
    vr->vrec[1] = ref.rec[1];
    vr->vrec[2] = ref.rec[2];
  }
  switch (type) {
  case SETUP_PRIM_LINE:
    return pipe_setup_line(v[0], v[1], arg->line_width, 0, 0.0f, stipple, W, H, arg, vp,
                           prim_out, bbox_out, vr, 0, 1);
  case SETUP_PRIM_POINT:
    return pipe_setup_point(v[0], psize, 0, 0.0f, W, H, arg, vp, prim_out, bbox_out, vr, 0);
  default: {
    const uint32_t kept = pipe_setup_triangle(v[0], v[1], v[2], W, H, arg, vp, coverage_only,
                                              prim_out, bbox_out);
    // Every subtriangle of a clipped triangle shares the source triangle's
    // varying record: its barycentrics are those of the source triangle.
    if (kept && vr) {
      gfx_setup::setup_vary_planes(v[0], v[1], v[2],
                                   gfx_setup::setup_rect(vp, W, H, SETUP_NEAR, SETUP_FAR),
                                   vr->bary);
    }
    return kept;
  }
  }
}

// The viewport slot and layer primitive t is drawn with: the ViewportIndex and
// Layer its provoking vertex wrote, or its primitive record holds, an index past
// the array taking slot 0 and a layer past the framebuffer its last layer.
struct pipe_prim_view {
  const setup_viewport_t *vp;
  uint32_t scissor_x, scissor_y;
  uint32_t index, layer;
};

// Confine the kept subprimitives to the primitive's viewport rectangle,
// compacting out those it excludes.
static inline uint32_t pipe_prim_scissor(rast_prim_t *pr, setup_bbox_t *bb, uint32_t kept,
                                         const pipe_prim_view &view) {
  uint32_t n = 0;
  for (uint32_t s = 0; s < kept; ++s) {
    if (!gfx_setup::setup_scissor(pr[s], bb[s], view.scissor_x, view.scissor_y)) {
      continue;
    }
    if (n != s) {
      pipe_copy(pr[n], pr[s]);
      pipe_copy(bb[n], bb[s]);
    }
    ++n;
  }
  return n;
}

// ---- Per-primitive fetch, through a memory accessor ----
//
// What a producer reads for draw primitive t before its setup, as one source
// for the SIMT front end (gfx_frontend_k.h) and the SimX model of the
// fixed-function front end. M is the producer's memory accessor; a pointer
// into device memory is an M::ptr<T>:
//   M::template ptr<T>                  a device pointer to T, with + (elements)
//   m.template cast<T>(uint64_t addr)   from a pipe_arg_t address field
//   m.template recast<T>(ptr<U>)        reinterpret_cast
//   M::template null<T>(), m.nonnull(p)
//   const T* m.at(ptr<T> p, i)          &p[i]; the caller dereferences it, as p[i] does
//   uint32_t m.count(uint64_t addr)     a count another launch wrote (a volatile read on the device)
//   const setup_vp_slot_t* m.vp_slot(const pipe_arg_t*, uint32_t index)
// The kernel's accessor is the plain pointer, so its code is the original
// pointer code; the model's reads its line buffer, noting each line it lacks
// (the model then retries the step once the line has arrived).
#define PIPE_PTR(M, T) typename M::template ptr<T>

// The draw's primitive counts as a launch takes them. Without an input assembly
// they are the arguments'; with one, its own, which the arguments only bound.
template <typename M>
struct pipe_draw_counts_t {
  uint32_t prims;
  uint32_t inst_prims;
  uint32_t inst_verts;
  uint32_t per; // vertices per assembled primitive
  PIPE_PTR(M, gfx_ia_prim_t)
  map;
};

template <typename M>
static inline pipe_draw_counts_t<M> pipe_arg_counts(const M &, const pipe_arg_t *arg) {
  return pipe_draw_counts_t<M>{0xffffffffu, arg->inst_prims, arg->inst_verts, 0u,
                               M::template null<gfx_ia_prim_t>()};
}

template <typename M>
static inline pipe_draw_counts_t<M> pipe_counts(const M &m, const pipe_arg_t *arg) {
  const gfx_ia_t &ia = *m.at(m.template cast<gfx_ia_t>(arg->ia_addr), 0);
  const uint32_t ip = ia.prims * (arg->prim_type == SETUP_PRIM_POLYGON ? 3u : 1u);
  pipe_draw_counts_t<M> c{ip * ia.instances, arg->inst_prims, arg->inst_verts, ia.per,
                          m.template cast<gfx_ia_prim_t>(ia.map_addr)};
  if (arg->inst_prims) {
    c.inst_prims = ip;
    c.inst_verts = ia.prims * ia.per;
  }
  return c;
}

template <typename M>
static inline pipe_prim_ref pipe_prim_records(const M &m, const pipe_arg_t *arg,
                                              const pipe_draw_counts_t<M> &c, uint32_t t) {
  pipe_prim_ref r{};
  if (arg->prim_index_addr) {
    // A polygon drawn as lines or points still takes three primitives per
    // triangle, so the list entry is the triangle's.
    uint32_t e = t;
    if (arg->prim_type == SETUP_PRIM_POLYGON) {
      e = t / 3;
      r.sub = t % 3;
    }
    const pipe_list_entry_t &w = *m.at(m.template cast<pipe_list_entry_t>(arg->prim_index_addr), e);
    r.id = arg->list_aux != PIPE_LIST_AUX_NONE ? (w.aux & PIPE_LIST_AUX_MASK) : e;
    switch (arg->prim_type) {
    case SETUP_PRIM_LINE:
      r.rec[0] = w.rec[0];
      r.rec[1] = r.rec[2] = w.rec[1];
      break;
    case SETUP_PRIM_POINT:
      r.rec[0] = r.rec[1] = r.rec[2] = w.rec[0];
      break;
    default:
      r.rec[0] = w.rec[0];
      r.rec[1] = w.rec[1];
      r.rec[2] = w.rec[2];
      break;
    }
    return r;
  }
  uint32_t base = 0;
  if (c.inst_prims) {
    const uint32_t i = t / c.inst_prims;
    t -= i * c.inst_prims;
    base = i * c.inst_verts;
  }
  // The primitive counts from 0 in each instance; a polygon's three
  // primitives are one triangle's.
  r.id = arg->prim_type == SETUP_PRIM_POLYGON ? t / 3 : t;
  // An adjacency group's primitive is its odd-numbered line ends or its
  // even-numbered triangle corners.
  const uint32_t adj = arg->adjacency;
  switch (arg->prim_type) {
  case SETUP_PRIM_LINE:
    if (adj) {
      r.rec[0] = 4 * t + 1;
      r.rec[1] = r.rec[2] = 4 * t + 2;
    } else {
      r.rec[0] = 2 * t;
      r.rec[1] = r.rec[2] = 2 * t + 1;
    }
    break;
  case SETUP_PRIM_POINT:
    r.rec[0] = r.rec[1] = r.rec[2] = t;
    break;
  case SETUP_PRIM_POLYGON: {
    const uint32_t tri = t / 3;
    for (uint32_t k = 0; k < 3; ++k) {
      r.rec[k] = adj ? 6 * tri + 2 * k : 3 * tri + k;
    }
    r.sub = t % 3;
  } break;
  default:
    for (uint32_t k = 0; k < 3; ++k) {
      r.rec[k] = adj ? 6 * t + 2 * k : 3 * t + k;
    }
    break;
  }
  for (uint32_t k = 0; k < 3; ++k) {
    r.rec[k] += base;
  }
  return r;
}

// The primitives this pass sets up: num_tris, or with a device-side count the
// part of the list from prim_base on, up to num_tris. A polygon drawn as lines
// or points takes three primitives per list entry.
template <typename M>
static inline uint32_t pipe_prim_count(const M &m, const pipe_arg_t *arg) {
  if (!arg->num_tris_addr) {
    return arg->num_tris;
  }
  const uint32_t per = arg->prim_type == SETUP_PRIM_POLYGON ? 3u : 1u;
  const uint32_t total = per * m.count(arg->num_tris_addr);
  const uint32_t left = total > arg->prim_base ? total - arg->prim_base : 0u;
  return left < arg->num_tris ? left : arg->num_tris;
}

// Whether draw segment i of a stippled strip begins a run: each instance starts
// one, and so does each segment a restart begins.
template <typename M>
static inline bool pipe_strip_head(const M &m, const pipe_arg_t *arg, const pipe_draw_counts_t<M> &c,
                                   uint32_t i) {
  if (arg->prim_index_addr) {
    return (m.at(m.template cast<pipe_list_entry_t>(arg->prim_index_addr), i)->aux & PIPE_LIST_HEAD) != 0;
  }
  if (c.inst_prims) {
    i %= c.inst_prims;
    if (i == 0) {
      return true;
    }
  }
  // The map holds only the primitives the assembly made; when it made none the
  // reduction above is skipped and i spans every instance.
  return m.nonnull(c.map) && i < c.prims && m.at(c.map, i)->last == m.at(c.map, i)->run + c.per - 1u;
}

// Draw primitive t's vertices: from the VS output records when the draw
// supplies them (positions only -- varyings stay in the records for the fragment
// stage), else from the setup_vertex_t stream (triangles only). Returns the
// point size a point primitive is drawn at.
template <typename M>
static inline float pipe_load_prim(const M &m, const pipe_arg_t *arg, uint32_t t,
                                   const pipe_prim_ref &ref, setup_vertex_t v[3]) {
  float psize = arg->point_size;
  if (arg->vsrec_addr) {
    auto recs = m.template cast<uint8_t>(arg->vsrec_addr);
    for (uint32_t k = 0; k < 3; ++k) {
      auto pos = m.template recast<float>(recs + (size_t)ref.rec[k] * arg->vstride);
      setup_vertex_t &o = v[k];
      pipe_zero(o);
      o.pos[0] = (*m.at(pos, 0));
      o.pos[1] = (*m.at(pos, 1));
      o.pos[2] = (*m.at(pos, 2));
      o.pos[3] = (*m.at(pos, 3));
    }
    if (arg->psize_off &&
        (arg->prim_type == SETUP_PRIM_POINT || arg->prim_type == SETUP_PRIM_POLYGON)) {
      // A polygon's point takes the size its own vertex wrote.
      const uint32_t at = (arg->prim_type == SETUP_PRIM_POLYGON) ? ref.rec[ref.sub] : ref.rec[0];
      psize = *m.at(m.template recast<float>(recs + (size_t)at * arg->vstride + arg->psize_off), 0);
    }
    if (arg->point_size_max > 0.0f) {
      psize = psize > arg->point_size_max ? arg->point_size_max : psize;
    }
  } else {
    auto verts = m.template cast<setup_vertex_t>(arg->verts_addr);
    v[0] = (*m.at(verts, 3 * t));
    v[1] = (*m.at(verts, 3 * t + 1));
    v[2] = (*m.at(verts, 3 * t + 2));
  }
  return psize;
}

// Whether a primitive's VS records all have one cull distance negative.
template <typename M>
static inline bool pipe_cull_distance(const M &m, const pipe_arg_t *arg, const pipe_prim_ref &ref) {
  const uint32_t n = SETUP_CULL_DIST_COUNT(arg->cull_dist);
  if (n == 0 || !arg->vsrec_addr) {
    return false;
  }
  auto recs = m.template cast<uint8_t>(arg->vsrec_addr) + SETUP_CULL_DIST_OFF(arg->cull_dist);
  PIPE_PTR(M, float)
  d[3];
  for (uint32_t k = 0; k < 3; ++k) {
    d[k] = m.template recast<float>(recs + (size_t)ref.rec[k] * arg->vstride);
  }
  for (uint32_t i = 0; i < n; ++i) {
    if ((*m.at(d[0], i)) < 0.0f && (*m.at(d[1], i)) < 0.0f && (*m.at(d[2], i)) < 0.0f) {
      return true;
    }
  }
  return false;
}

// The viewport slot and layer primitive t is drawn with (pipe_prim_view).
template <typename M>
static inline pipe_prim_view pipe_prim_viewport(const M &m, const pipe_arg_t *arg,
                                                const pipe_prim_ref &ref, const setup_viewport_t *vp) {
  pipe_prim_view v{vp, RAST_SCISSOR_PACK(0, 0xffff), RAST_SCISSOR_PACK(0, 0xffff), 0, 0};
  auto pv = M::template null<uint8_t>();
  if (arg->view_rec_addr) {
    const uint32_t i = arg->view_by_id ? ref.id : ref.rec[arg->provoke_last ? 2 : 0];
    pv = m.template cast<uint8_t>(arg->view_rec_addr) + (size_t)i * arg->view_rec_stride;
  }
  if (arg->vp_table_addr) {
    if (m.nonnull(pv) && arg->vpi_off) {
      v.index = *m.at(m.template recast<uint32_t>(pv + arg->vpi_off), 0);
      v.index = v.index < arg->vp_count ? v.index : 0u;
    }
    const setup_vp_slot_t &slot = *m.vp_slot(arg, v.index);
    v.vp = &slot.vp;
    v.scissor_x = slot.scissor_x;
    v.scissor_y = slot.scissor_y;
  }
  if (m.nonnull(pv) && arg->layer_off) {
    v.layer = *m.at(m.template recast<uint32_t>(pv + arg->layer_off), 0);
    v.layer = v.layer < arg->layer_max ? v.layer : arg->layer_max;
  }
  return v;
}

} // namespace gfx_pipe
