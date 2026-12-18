// Depth plane unit test: gfx_setup::depth_plane_homogeneous, the window-depth
// plane the device front end solves for every triangle it sets up.
//
// 1. A triangle of constant depth gets exactly that depth: zero gradients and
//    the plane constant equal to the depth, bit for bit. A D32_SFLOAT target
//    stores the plane's value unrounded, so an ulp off is a wrong texel
//    (tests/vulkan/rtinplace: a 25x19 quad at 0.5 stored 0.49999997 when the
//    plane was solved with the full depths over a rounded 1/det).
// 2. Every plane stays within a tight bound of the same system solved in
//    double (a few float ulps of a depth in [0, 1]), including a triangle whose third vertex the far clip left at a
//    tiny w, tens of thousands of pixels off screen (the case the homogeneous
//    form exists for).
//
// Both under the C operators (setup_div_ieee, the SIMT front end) and under
// the geometry unit's table reciprocal (setup_div_geom, whose div_rn must land
// on a representable quotient exactly). A policy whose div_rn is the plain
// product a * rcp(b) must fail check 1, or the check does not discriminate.
//
// Build/run: make -C tests/unittest/gfx_depth_plane run

#define GFX_SETUP_GEOM_DIV 1
#include "gfx_setup.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <initializer_list>
#include <string>

using gfx_setup::setup_div_geom;
using gfx_setup::setup_div_ieee;
using gfx_setup::vec4f;

// Known-bad: the table quotient without its Newton step.
struct plain_div : setup_div_geom {
  static inline float div_rn(float a, float b) { return a * rcp(b); }
};

namespace {

uint32_t g_fail = 0;
uint32_t g_checks = 0;

uint32_t g_rng = 0x2545f491u;
float frand(float lo, float hi) {
  g_rng = g_rng * 1664525u + 1013904223u;
  return lo + (hi - lo) * (float)(g_rng >> 8) * (1.0f / 16777216.0f);
}

// On the 8-bit sub-pixel grid, as the front end snaps vertices.
float snap(float s) { return gfx_setup::snap_subpixel(s); }

// The plane of the same homogeneous system, solved in double.
void plane_double(const vec4f& h0, const vec4f& h1, const vec4f& h2,
                  double& a, double& b, double& c) {
  const double c0x = (double)h1.y * h2.w - (double)h1.w * h2.y, c0y = (double)h1.w * h2.x - (double)h1.x * h2.w,
               c0w = (double)h1.x * h2.y - (double)h1.y * h2.x;
  const double c1x = (double)h2.y * h0.w - (double)h2.w * h0.y, c1y = (double)h2.w * h0.x - (double)h2.x * h0.w,
               c1w = (double)h2.x * h0.y - (double)h2.y * h0.x;
  const double c2x = (double)h0.y * h1.w - (double)h0.w * h1.y, c2y = (double)h0.w * h1.x - (double)h0.x * h1.w,
               c2w = (double)h0.x * h1.y - (double)h0.y * h1.x;
  const double det = (double)h0.x * c0x + (double)h0.y * c0y + (double)h0.w * c0w;
  a = ((double)h0.z * c0x + (double)h1.z * c1x + (double)h2.z * c2x) / det;
  b = ((double)h0.z * c0y + (double)h1.z * c1y + (double)h2.z * c2y) / det;
  c = ((double)h0.z * c0w + (double)h1.z * c1w + (double)h2.z * c2w) / det;
}

// Constant depth z over a screen triangle with homogeneous weight w (X*w, Y*w
// and z*w exact, as the clip-space values are).
template <typename D>
void check_constant(float x0, float y0, float x1, float y1, float x2, float y2,
                    float z, float w, bool report = true) {
  const vec4f h0 = { snap(x0) * w, snap(y0) * w, z * w, w };
  const vec4f h1 = { snap(x1) * w, snap(y1) * w, z * w, w };
  const vec4f h2 = { snap(x2) * w, snap(y2) * w, z * w, w };
  float a = 1, b = 1, c = 0;
  if (!gfx_setup::depth_plane_homogeneous<D>(h0, h1, h2, a, b, c)) {
    return;  // degenerate: no plane, nothing drawn
  }
  ++g_checks;
  if (a != 0.0f || b != 0.0f || c != z) {
    if (report && g_fail < 8) {
      std::printf("FAILED: constant depth %.9g (w %g) over (%g,%g) (%g,%g) (%g,%g): "
                  "plane a=%.9g b=%.9g c=%.9g\n", z, w, x0, y0, x1, y1, x2, y2, a, b, c);
    }
    ++g_fail;
  }
}

// A general plane, checked at on-screen pixel centres against double.
template <typename D>
void check_accuracy(const vec4f& h0, const vec4f& h1, const vec4f& h2,
                    uint32_t width, uint32_t height, double bound, const char* what) {
  float a, b, c;
  if (!gfx_setup::depth_plane_homogeneous<D>(h0, h1, h2, a, b, c)) {
    std::printf("FAILED: %s: no plane\n", what);
    ++g_fail;
    return;
  }
  double ad, bd, cd;
  plane_double(h0, h1, h2, ad, bd, cd);
  double worst = 0.0;
  for (uint32_t y = 0; y < height; y += 7) {
    for (uint32_t x = 0; x < width; x += 7) {
      const double px = x + 0.5, py = y + 0.5;
      const double zf = (double)(a * (float)px + b * (float)py + c);
      const double zd = ad * px + bd * py + cd;
      worst = std::fmax(worst, std::fabs(zf - zd));
    }
  }
  ++g_checks;
  std::printf("%s: worst %.3g against double (bound %.3g)\n", what, worst, bound);
  if (!(worst <= bound)) {
    std::printf("FAILED: %s: plane off by %.3g (bound %.3g)\n", what, worst, bound);
    ++g_fail;
  }
}

// Constant depths k/256 at weights w of 15 significant bits, so 1/w is not a
// float and the table's rcp(w) is off by up to 0.834 ULP. Integer screen
// coordinates below 32 keep X*w, Y*w and z*w exact, so z = (z*w)/w is
// representable, which div_rn must hit.
template <typename D>
void check_constant_weights(bool report = true) {
  uint32_t rng = 0x9e3779b9u;
  for (int i = 0; i < 2000; ++i) {
    rng = rng * 1664525u + 1013904223u;
    const float w = (float)((rng >> 17) | 0x4000u) * 0x1p-14f;   // [1, 2), 15 bits
    const float z = (float)((rng >> 9) & 0xffu) / 256.0f;
    check_constant<D>(0, 0, 25, 0, 0, 19, z, w, report);
    check_constant<D>(3, 1, 31, 7, 12, 29, z, w, report);
  }
}

template <typename D>
void run_suite(const char* name) {
  g_rng = 0x2545f491u;
  // The rtinplace quads: 25x19, depths 0.25 and 0.5, two triangles each.
  for (float z : { 0.25f, 0.5f }) {
    check_constant<D>(0, 0, 25, 0, 0, 19, z, 1.0f);
    check_constant<D>(25, 0, 25, 19, 0, 19, z, 1.0f);
  }
  // Random screen triangles at random depths in [0, 1], w a power of two.
  for (int i = 0; i < 20000; ++i) {
    const float wscale = (float)(1u << (i % 5));
    check_constant<D>(frand(0, 1920), frand(0, 1080), frand(0, 1920), frand(0, 1080),
                   frand(0, 1920), frand(0, 1080), frand(0, 1), wscale);
  }
  check_constant_weights<D>();
  // Full-screen quads at every depth a D16/D24 clear-and-draw test tends to use.
  for (int k = 0; k <= 64; ++k) {
    const float z = (float)k / 64.0f;
    check_constant<D>(0, 0, 1280, 0, 0, 720, z, 1.0f);
    check_constant<D>(1280, 0, 1280, 720, 0, 720, z, 1.0f);
  }

  // Accuracy: a sloped triangle on screen, and one whose third vertex the far
  // clip left at w = 1e-4, its screen position ~3e6 pixels away.
  {
    const vec4f h0 = { 100.0f, 50.0f, 0.2f, 1.0f };
    const vec4f h1 = { 900.0f, 80.0f, 0.6f, 1.0f };
    const vec4f h2 = { 300.0f, 700.0f, 0.9f, 1.0f };
    check_accuracy<D>(h0, h1, h2, 1024, 768, 4e-7, (std::string(name) + ": sloped triangle").c_str());
  }
  {
    const vec4f h0 = { 200.0f * 2.0f, 300.0f * 2.0f, 0.0010f * 2.0f, 2.0f };
    const vec4f h1 = { 700.0f * 1.5f, 350.0f * 1.5f, 0.0012f * 1.5f, 1.5f };
    const vec4f h2 = { 300.0f, -150.0f, 1.0e-4f * 0.9f, 1.0e-4f };
    check_accuracy<D>(h0, h1, h2, 1024, 768, 4e-7, (std::string(name) + ": far-clipped vertex").c_str());
  }
}

// The constant-depth checks under the known-bad policy: how many fail.
uint32_t plain_failures() {
  const uint32_t fail0 = g_fail, checks0 = g_checks;
  g_rng = 0x2545f491u;
  for (float z : { 0.25f, 0.5f }) {
    check_constant<plain_div>(0, 0, 25, 0, 0, 19, z, 1.0f, false);
    check_constant<plain_div>(25, 0, 25, 19, 0, 19, z, 1.0f, false);
  }
  for (int i = 0; i < 20000; ++i) {
    const float wscale = (float)(1u << (i % 5));
    check_constant<plain_div>(frand(0, 1920), frand(0, 1080), frand(0, 1920), frand(0, 1080),
                              frand(0, 1920), frand(0, 1080), frand(0, 1), wscale, false);
  }
  check_constant_weights<plain_div>(false);
  const uint32_t bad = g_fail - fail0;
  g_fail = fail0;
  g_checks = checks0;
  return bad;
}

}  // namespace

int main() {
  run_suite<setup_div_ieee>("ieee");
  run_suite<setup_div_geom>("geom");
  const uint32_t bad = plain_failures();
  std::printf("control: %u constant planes wrong with div_rn = a * rcp(b)\n", bad);
  if (bad == 0) {
    std::printf("FAILED: gfx_depth_plane: the constant-depth check does not catch a plain table quotient\n");
    ++g_fail;
  }
  if (g_fail) {
    std::printf("FAILED: gfx_depth_plane: %u of %u planes wrong\n", g_fail, g_checks);
    return 1;
  }
  std::printf("PASSED: gfx_depth_plane: %u planes (constant depths exact, general planes "
              "within bound)\n", g_checks);
  return 0;
}
