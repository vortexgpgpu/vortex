// Near/far clip unit test: gfx_setup::clip_near, the clip of every triangle
// the front end sets up with a vertex outside the near or the far plane.
//
// The near and the far plane each add at most one vertex to the triangle, so
// the clipped polygon has at most 5 and fans into SETUP_MAX_SUB subtriangles.
// A vertex the near plane cuts from an edge has a rounded position, and its far
// distance computed from that position alone can put it on the other side of
// the far plane than both ends of its edge: the far plane then crosses the
// polygon four times, the clip makes 6 vertices and the fan a fourth
// subtriangle, past out[].
//
// 1. Triangles that do so: the geometry unit's primitive vectors' seed 1,
//    index 79652 (a vertex at w = inf), and a finite one.
// 2. Random triangles whose z and w span 60 binary orders of magnitude, in
//    both clip-z conventions and with the near plane off: every clip stays
//    within out[] and makes at most SETUP_MAX_SUB subtriangles. Where every
//    cut vertex is on the far side its edge's ends share, or they share none,
//    the subtriangles are those of the clip that takes each cut vertex's side
//    from its own position, bit for bit.
//
// Control: check 2's triangles must include ones whose cut vertices, each on
// the far side its own position gives, cross the far plane more than twice,
// or check 2 guards nothing.
//
// Build/run: make -C tests/unittest/gfx_clip run

#include "gfx_setup.h"
#include <cstdint>
#include <cstdio>
#include <cstring>

using gfx_setup::clip_near;
using gfx_setup::far_dist;
using gfx_setup::near_dist;
using gfx_setup::vertex_lerp;

namespace {

uint32_t g_fail = 0;
uint32_t g_checks = 0;

uint32_t g_rng = 0x2545f491u;
uint32_t urand() {
  g_rng = g_rng * 1664525u + 1013904223u;
  return g_rng;
}
float frand(float lo, float hi) {
  return lo + (hi - lo) * (float)(urand() >> 8) * (1.0f / 16777216.0f);
}

setup_vertex_t vertex(float x, float y, float z, float w) {
  setup_vertex_t v;
  std::memset(&v, 0, sizeof(v));
  v.pos[0] = x;
  v.pos[1] = y;
  v.pos[2] = z;
  v.pos[3] = w;
  return v;
}

// clip_near into out[SETUP_MAX_SUB] followed by a guard it must not touch.
void check_clip(const setup_vertex_t v[3], bool halfz, bool near_off, const char *what) {
  struct {
    clip_tri_t sub[SETUP_MAX_SUB];
    clip_tri_t guard;
  } out;
  std::memset(&out, 0xa5, sizeof(out));
  clip_tri_t guard;
  std::memcpy(&guard, &out.guard, sizeof(guard));
  const int n = clip_near(v[0], v[1], v[2], out.sub, halfz, near_off);
  ++g_checks;
  if (n < 0 || n > SETUP_MAX_SUB || std::memcmp(&guard, &out.guard, sizeof(guard)) != 0) {
    if (g_fail < 8) {
      std::printf("FAILED: %s (halfz %d, near off %d): %d subtriangles, out[] %s; "
                  "(%a %a %a %a) (%a %a %a %a) (%a %a %a %a)\n",
                  what, halfz, near_off, n,
                  std::memcmp(&guard, &out.guard, sizeof(guard)) ? "overrun" : "intact",
                  v[0].pos[0], v[0].pos[1], v[0].pos[2], v[0].pos[3],
                  v[1].pos[0], v[1].pos[1], v[1].pos[2], v[1].pos[3],
                  v[2].pos[0], v[2].pos[1], v[2].pos[2], v[2].pos[3]);
    }
    ++g_fail;
  }
}

// Sutherland-Hodgman clip of in[0..n) against one plane, each vertex's
// distance taken from its own position.
template <typename Dist>
int clip_own_side(const setup_vertex_t *in, int n, setup_vertex_t *out, Dist dist) {
  int pn = 0;
  for (int i = 0; i < n; ++i) {
    const setup_vertex_t &cur = in[i];
    const setup_vertex_t &nxt = in[(i + 1) % n];
    const float fc = dist(cur), fn = dist(nxt);
    if (fc >= 0.0f) {
      out[pn++] = cur;
    }
    if ((fc >= 0.0f) != (fn >= 0.0f)) {
      out[pn++] = vertex_lerp(cur, nxt, fc / (fc - fn));
    }
  }
  return pn;
}

struct own_side_clip_t {
  int far_crossings;  // of the near-clipped polygon
  bool off_edge_side; // a cut vertex is not on the far side its edge's ends share
  int nsub;
  clip_tri_t sub[4];
};

// The near and far clip with each vertex the near plane cuts on the far side
// its own position gives, fanned like clip_near.
own_side_clip_t own_side_clip(const setup_vertex_t v[3], bool halfz) {
  own_side_clip_t r{};
  setup_vertex_t poly0[4], poly[6];
  const int n0 = clip_own_side(v, 3, poly0, [&](const setup_vertex_t &x) { return near_dist(x, halfz); });
  for (int i = 0, k = 0; i < 3; ++i) {
    const setup_vertex_t &cur = v[i];
    const setup_vertex_t &nxt = v[(i + 1) % 3];
    k += near_dist(cur, halfz) >= 0.0f;
    if ((near_dist(cur, halfz) >= 0.0f) != (near_dist(nxt, halfz) >= 0.0f)) {
      const bool a = far_dist(cur) >= 0.0f, b = far_dist(nxt) >= 0.0f;
      r.off_edge_side |= a == b && (far_dist(poly0[k]) >= 0.0f) != a;
      ++k;
    }
  }
  for (int i = 0; i < n0; ++i) {
    r.far_crossings += (far_dist(poly0[i]) >= 0.0f) != (far_dist(poly0[(i + 1) % n0]) >= 0.0f);
  }
  const int pn = clip_own_side(poly0, n0, poly, [](const setup_vertex_t &x) { return far_dist(x); });
  for (int i = 1; i + 1 < pn; ++i) {
    r.sub[r.nsub].v[0] = poly[0];
    r.sub[r.nsub].v[1] = poly[i];
    r.sub[r.nsub].v[2] = poly[i + 1];
    ++r.nsub;
  }
  return r;
}

// Where every cut vertex is on its edge's far side, clip_near's subtriangles
// are the own-side clip's, bit for bit.
void check_unchanged(const setup_vertex_t v[3], bool halfz, const own_side_clip_t &ref) {
  clip_tri_t sub[SETUP_MAX_SUB];
  std::memset(sub, 0, sizeof(sub));
  const int n = clip_near(v[0], v[1], v[2], sub, halfz, false);
  ++g_checks;
  if (n != ref.nsub || std::memcmp(sub, ref.sub, n * sizeof(clip_tri_t)) != 0) {
    if (g_fail < 8) {
      std::printf("FAILED: random triangle (halfz %d): %d subtriangles, %d with each cut vertex on its own "
                  "far side, or different vertices\n",
                  halfz, n, ref.nsub);
    }
    ++g_fail;
  }
}

} // namespace

int main() {
  // 1. The vectors' seed 1, index 79652 (halfz): the near plane cuts (v0, v1)
  //    at w = inf, on the far plane's kept side, and (v1, v2) at w = NaN, on
  //    its clipped side, though v1 and v2 are both on the kept side.
  const float inf = __builtin_inff();
  const setup_vertex_t vec79652[3] = {
      vertex(0x1.5edcacp-1f, -0x1.267c74p-1f, 0x1.fdb564p+0f, 0x1.636b08p-1f),
      vertex(0x1.30d74ep+1f, -0x1.a368aap+0f, -0x1.cb0326p+2f, inf),
      vertex(0x1.4bf168p-1f, -0x1.248be2p-1f, 0x1.b274f2p-3f, 0x1.62a8b8p-1f)};
  check_clip(vec79652, true, false, "vector 79652");
  //    A finite one, a vertex at w ~ 1e-8 and one at w ~ -1e5.
  const setup_vertex_t finite6[3] = {
      vertex(-0x1.0d3b48p-2f, 0x1.37c854p-1f, 0x1.54cbcp-2f, 0x1.209b9p-1f),
      vertex(0x1.d9ded8p-2f, 0x1.b6431p-1f, -0x1.08e07p+15f, -0x1.88594cp+16f),
      vertex(0x1.b954acp-1f, -0x1.30c3dp-1f, 0x1.2141ap-24f, 0x1.189d2p-25f)};
  for (int halfz = 0; halfz < 2; ++halfz) {
    check_clip(finite6, halfz, false, "finite triangle");
  }

  // 2. Random triangles, z and w scaled by 2^-30 .. 2^29.
  const uint32_t kTriangles = 1000000;
  uint32_t own_side_overflows = 0;
  for (uint32_t t = 0; t < kTriangles; ++t) {
    setup_vertex_t v[3];
    for (int k = 0; k < 3; ++k) {
      const float s = (float)(1ull << (urand() % 60)) * 0x1p-30f;
      v[k] = vertex(frand(-1, 1), frand(-1, 1), frand(-1, 1) * s, frand(-1, 1) * s);
    }
    for (int halfz = 0; halfz < 2; ++halfz) {
      const own_side_clip_t ref = own_side_clip(v, halfz);
      own_side_overflows += ref.far_crossings > 2;
      check_clip(v, halfz, false, "random triangle");
      if (!ref.off_edge_side) {
        check_unchanged(v, halfz, ref);
      }
    }
    check_clip(v, false, true, "random triangle");
  }

  std::printf("control: %u of %u random clips cross the far plane more than twice "
              "with each cut vertex on its own far side\n",
              own_side_overflows, 2 * kTriangles);
  if (own_side_overflows == 0) {
    std::printf("FAILED: gfx_clip: no random triangle reaches a 6-vertex far clip; the check guards nothing\n");
    ++g_fail;
  }
  if (g_fail) {
    std::printf("FAILED: gfx_clip: %u of %u checks\n", g_fail, g_checks);
    return 1;
  }
  std::printf("PASSED: gfx_clip: %u checks\n", g_checks);
  return 0;
}
