// Copyright © 2026  Vortex GPGPU
// SPDX-License-Identifier: MIT
//
// The TEX format extension's golden model (sw/common/gfx_frag_tex.h), checked on
// the host:
//  1. decode: TexFmtDecodeNarrow/Wide against tests/vulkan/tex_fmt's format
//     definitions (tex_fmt_ref.h: the exact value of every texel from the format's
//     definition, BC6H/BC7 through Mesa's BPTC decoder) on the test's generators,
//     every format the unit decodes: bit-exact to the test's golden values and
//     within the a-priori representation bound of the exact value;
//  2. wide filter: tex_wide_apply against an exact 128-bit weighted sum, taps
//     with subnormals, zeros, infinities and NaNs, zero and nonzero weights, one
//     and two levels, against the contract tex_wide_channel states.
// Known-bad controls: built with -DVX_DBG_TEX_FMT_BAD=2 or 3 (the BC7 p-bit, a
// partition entry) the decode check fails, with 4 (the level blend truncated) the
// wide-filter check fails.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include "gfx_frag_tex.h"
// The format table is C (tests/vulkan/tex_fmt), with partial initializers.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
extern "C" {
#include "tex_fmt_ref.h"
}
#pragma GCC diagnostic pop
using namespace gfx_tex;

struct vxmap { const char* name; uint32_t vx; };
static const vxmap VX[] = {
  {"rgba8", VX_TEX_FORMAT_RGBA8}, {"bgra8", VX_TEX_FORMAT_BGRA8}, {"r8", 50}, {"rg8", VX_TEX_FORMAT_RG8},
  {"a8", VX_TEX_FORMAT_A8_UNORM}, {"r5g6b5", VX_TEX_FORMAT_R5G6B5_PACK16},
  {"b5g6r5", VX_TEX_FORMAT_B5G6R5_PACK16}, {"r5g5b5a1", VX_TEX_FORMAT_R5G5B5A1_PACK16},
  {"b5g5r5a1", VX_TEX_FORMAT_B5G5R5A1_PACK16}, {"a1r5g5b5", VX_TEX_FORMAT_A1R5G5B5_PACK16},
  {"a1b5g5r5", VX_TEX_FORMAT_A1B5G5R5_PACK16}, {"b4g4r4a4", VX_TEX_FORMAT_B4G4R4A4_PACK16},
  {"a4r4g4b4", VX_TEX_FORMAT_A4R4G4B4_PACK16}, {"a4b4g4r4", VX_TEX_FORMAT_A4B4G4R4_PACK16},
  {"bc1", VX_TEX_FORMAT_BC1}, {"bc1a", VX_TEX_FORMAT_BC1A}, {"bc2", VX_TEX_FORMAT_BC2},
  {"bc3", VX_TEX_FORMAT_BC3}, {"bc7", VX_TEX_FORMAT_BC7},
  {"r16f", VX_TEX_FORMAT_R16F}, {"rg16f", VX_TEX_FORMAT_RG16F}, {"r8sn", VX_TEX_FORMAT_R8SN},
  {"rg8sn", VX_TEX_FORMAT_RG8SN}, {"bc4", VX_TEX_FORMAT_BC4}, {"bc4sn", VX_TEX_FORMAT_BC4SN},
  {"bc5", VX_TEX_FORMAT_BC5}, {"bc5sn", VX_TEX_FORMAT_BC5SN}, {"rgba16f", VX_TEX_FORMAT_RGBA16F},
  {"b10g11r11", VX_TEX_FORMAT_R11G11B10F}, {"e5b9g9r9", VX_TEX_FORMAT_RGB9E5},
  {"rgba8sn", VX_TEX_FORMAT_RGBA8SN}, {"srgba8", VX_TEX_FORMAT_SRGBA8}, {"sbgra8", VX_TEX_FORMAT_SBGRA8},
  {"bc1_srgb", VX_TEX_FORMAT_BC1_SRGB}, {"bc1a_srgb", VX_TEX_FORMAT_BC1A_SRGB},
  {"bc2_srgb", VX_TEX_FORMAT_BC2_SRGB}, {"bc3_srgb", VX_TEX_FORMAT_BC3_SRGB},
  {"bc7_srgb", VX_TEX_FORMAT_BC7_SRGB}, {"bc6uf", VX_TEX_FORMAT_BC6UF}, {"bc6sf", VX_TEX_FORMAT_BC6SF},
};

static bool same_half(uint32_t a, uint32_t b) {
  const bool na = (a & 0x7c00) == 0x7c00 && (a & 0x3ff), nb = (b & 0x7c00) == 0x7c00 && (b & 0x3ff);
  return (na || nb) ? (na && nb) : a == b;
}

static int golden_check(int iters) {
  int bad_total = 0;
  for (const fcase& c : CASES) {
    uint32_t vx = 0;
    for (const vxmap& m : VX) if (!strcmp(m.name, c.name)) vx = m.vx;
    if (!vx) { printf("%-10s no VX code (not decodable by the unit)\n", c.name); continue; }
    if (TexFmtClass(vx) == TEX_FMT_CLASS_NONE) { printf("%-10s VX %u has no class\n", c.name, vx); continue; }
    const bool wide = TexFmtClass(vx) >= TEX_FMT_CLASS_WIDE2;
    if (wide != (c.cls == WIDE)) printf("%-10s CLASS MISMATCH test %d unit %u\n", c.name, (int)c.cls, TexFmtClass(vx));
    rng_state = 12345;
    mode_next = 0; memset(mode_count, 0, sizeof mode_count);
    int bad = 0, rbad = 0; long n = 0;
    for (int it = 0; it < iters; ++it) {
      uint32_t w[4] = {0, 0, 0, 0};
      uint8_t* p = (uint8_t*)w;
      const uint32_t nt = c.bk ? 16 : 1;
      if (c.bk) gen_block(&c, p); else gen_plain(&c, p, (it & 1) != 0);
      for (uint32_t t = 0; t < nt; ++t) {
        struct tv o;
        if (c.bk) texel_block(&c, p, t, &o); else texel_plain(&c, p, &o);
        uint32_t g[4];
        if (!wide) {
          const uint32_t a = TexFmtDecodeNarrow(vx, w, t);
          g[0] = (a >> 16) & 255; g[1] = (a >> 8) & 255; g[2] = a & 255; g[3] = a >> 24;
        } else {
          const uint32_t a = TexFmtDecodeWide(vx, w, t, 0), b = TexFmtDecodeWide(vx, w, t, 1);
          g[0] = a & 0xffff; g[1] = a >> 16; g[2] = b & 0xffff; g[3] = b >> 16;
        }
        for (int ch = 0; ch < 4; ++ch) {
          ++n;
          const bool ok = wide ? same_half(g[ch], o.gd[ch]) : g[ch] == o.gd[ch];
          if (!ok && bad++ < 4)
            printf("%-10s MISMATCH it %d t %u ch %d: model 0x%x test 0x%x (bytes %08x %08x %08x %08x)\n",
                   c.name, it, t, ch, g[ch], o.gd[ch], w[0], w[1], w[2], w[3]);
          const double gv = wide ? half_value((uint16_t)g[ch]) : g[ch] / 255.0;
          if (std::isfinite(o.ex[ch]) && fabs(gv - o.ex[ch]) > o.rp[ch] + 1e-9 * fabs(o.ex[ch]) + 1e-12 && rbad++ < 4)
            printf("%-10s BOUND it %d t %u ch %d: model %.9g exact %.9g R %.3g\n", c.name, it, t, ch, gv, o.ex[ch], o.rp[ch]);
        }
      }
    }
    bad_total += bad + rbad;
  }
  printf("golden decode: %d mismatch(es) or bound violation(s)\n", bad_total);
  return bad_total;
}

__extension__ typedef __int128 i128;
__extension__ typedef unsigned __int128 u128;

static double hval(uint16_t h) {
  const uint32_t e = (h >> 10) & 31, m = h & 1023;
  double v = e == 31 ? (m ? NAN : INFINITY) : (e ? ldexp((double)(m | 1024), (int)e - 25) : ldexp((double)m, -24));
  return (h & 0x8000) ? -v : v;
}
// the half's value in units of 2^-24 (finite halves only)
static int64_t hunits(uint16_t h) {
  const uint32_t e = (h >> 10) & 31, m = h & 1023;
  int64_t a = e ? (int64_t)(m | 1024) << (e - 1) : m;
  return (h & 0x8000) ? -a : a;
}
// N * 2^-k as a half, round to nearest even: an independent routine (bit loop)
static uint16_t rne(i128 N, int k) {
  if (N == 0) return 0;
  const bool neg = N < 0;
  u128 a = neg ? -(u128)N : (u128)N;
  int p = 127; while (!((a >> p) & 1)) --p;          // value = a * 2^-k, msb at 2^(p-k)
  int E = p - k;                                     // unbiased exponent of the value
  int lsb = (E >= -14) ? E - 10 : -24;               // the half's unit at this value
  // q = a * 2^-k / 2^lsb = a >> (k + lsb)  (or << if negative shift)
  int sh = k + lsb;
  u128 q, rem = 0, half = 0;
  if (sh <= 0) q = a << (-sh);
  else if (sh >= 128) { q = 0; rem = a; half = 0; }
  else { q = a >> sh; rem = a & (((u128)1 << sh) - 1); half = (u128)1 << (sh - 1); }
  if (sh > 0 && sh < 128 && (rem > half || (rem == half && (q & 1)))) ++q;
  // assemble
  uint32_t bits;
  if (lsb == -24 && q < 1024) bits = (uint32_t)q;            // subnormal (or rounds to normal min)
  else {
    int e = lsb + 25;                                         // biased exponent for q in [1024, 2048)
    while (q >= 2048) { q >>= 1; ++e; }
    while (q < 1024) { q <<= 1; --e; }
    if (e >= 31) bits = 0x7c00; else bits = (uint32_t)(e << 10) | (uint32_t)(q & 1023);
  }
  return (uint16_t)((neg ? 0x8000 : 0) | bits);
}
static double ulp_of(double x) {
  double a = fabs(x); if (a < ldexp(1.0, -14)) return ldexp(1.0, -24);
  int e; frexp(a, &e); return ldexp(1.0, e - 11);
}
static uint16_t rnd_half(std::mt19937& g, int mode, bool special) {
  const uint32_t s = (mode >= 2) ? (g() & 1) << 15 : 0, m = g() & 1023, k = g() % 32;
  if (special && k == 0) return (uint16_t)(s | 0x7c00);
  if (special && k == 1) return (uint16_t)(s | 0x7c00 | (m ? m : 1));
  if (k == 2) return (uint16_t)s;                               // zero
  if (k == 3 || k == 4) return (uint16_t)(s | (m ? m : 1));     // subnormal
  int e = (mode == 0 || mode == 2) ? 10 + (int)(g() % 5) : 1 + (int)(g() % 30);
  return (uint16_t)(s | (e << 10) | m);
}

static int wide_check(long N) {
  std::mt19937 g(7);
  long cnt[2] = {0, 0}, bad[2] = {0, 0}, sp = 0, spbad = 0, zw = 0, zwbad = 0;
  double worst[2] = {0, 0}, worst_mixed[2] = {0, 0}, worst_lvl[2] = {0, 0};
  for (long it = 0; it < N; ++it) {
    const int mode = (int)(it % 4);            // 0 close exps, 1 any exps (one sign); 2, 3 mixed signs
    const bool special = (it % 8) == 7;
    TexelRequest req[2] = {};
    const uint32_t levels = (g() & 1) ? 2 : 1;
    uint32_t frac = levels == 2 ? (g() & 0xff) : 0;
    uint32_t taps[8], need = 0;
    for (int i = 0; i < 8; ++i) taps[i] = rnd_half(g, mode, special) | ((uint32_t)rnd_half(g, mode, special) << 16);
    for (uint32_t k = 0; k < 2; ++k) {
      req[k].filter = VX_TEX_FILTER_BILINEAR;
      req[k].alpha = (g() % 4 == 0) ? 0 : (g() & 0xff);   // zero weights often
      req[k].beta = (g() % 4 == 0) ? 0 : (g() & 0xff);
    }
    // need: usually what the unit fetches (nonzero bilinear weights); 1 in 4 all
    // eight corners, to check that a zero-weight tap in `need` has no effect
    const bool all = (g() % 4) == 0;
    for (uint32_t k = 0; k < levels; ++k)
      for (uint32_t j = 0; j < 4; ++j)
        if (all || !(((j & 1) && req[k].alpha == 0) || ((j & 2) && req[k].beta == 0)))
          need |= 1u << (k * 4 + j);
    if (levels == 2 && frac == 0 && !all) need &= 0xf;
    const uint32_t got = tex_wide_apply(req, taps, need, levels, frac);
    for (int ch = 0; ch < 2; ++ch) {
      const uint16_t gh = (uint16_t)(got >> (16 * ch));
      // participating taps and their integer weights (bilinear * level)
      bool nan = false, pinf = false, ninf = false, zw_special = false;
      double M = 0;
      i128 S[2] = {0, 0};
      int64_t W[8];
      for (uint32_t k = 0; k < levels; ++k) {
        const uint32_t a = req[k].alpha, b = req[k].beta;
        const uint32_t wb[4] = { (256 - a) * (256 - b), a * (256 - b), (256 - a) * b, a * b };
        const uint32_t wl = levels == 2 ? (k ? frac : 256 - frac) : 256;
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t i = k * 4 + j;
          const uint16_t h = (uint16_t)(taps[i] >> (16 * ch));
          W[i] = (int64_t)wb[j] * wl;
          const bool part = ((need >> i) & 1) && W[i] != 0;
          const bool spc = ((h >> 10) & 31) == 31;
          if (!part) { if (spc && ((need >> i) & 1)) zw_special = true; continue; }
          if (spc) { if (h & 1023) nan = true; else if (h & 0x8000) ninf = true; else pinf = true; continue; }
          S[k] += (i128)hunits(h) * W[i];
          M = fmax(M, fabs(hval(h)));
        }
      }
      if (zw_special) ++zw;
      if (nan || pinf || ninf) {
        ++sp;
        const bool ok = (nan || (pinf && ninf)) ? (((gh >> 10) & 31) == 31 && (gh & 1023))
                                                : gh == (pinf ? 0x7c00 : 0xfc00);
        if (!ok) { if (spbad++ < 5) printf("SPECIAL got %04x nan %d +inf %d -inf %d\n", gh, nan, pinf, ninf); }
        continue;
      }
      if (((gh >> 10) & 31) == 31) {   // finite inputs must give a finite result
        if (zw_special) ++zwbad;
        if (bad[levels - 1]++ < 5) printf("NONFINITE got %04x from finite taps (zero-weight special %d)\n", gh, zw_special);
        continue;
      }
      // exact: sum over levels of S_k, units 2^-24 * 2^-16 * 2^-8
      const i128 tot = S[0] + S[1];
      const int k = 24 + 16 + 8;
      const double exact = (double)tot * ldexp(1.0, -k);          // for the bound (double is ample here)
      const double gv = hval(gh);
      double lmax = 0;
      if (levels == 2) for (int l = 0; l < 2; ++l) {
        const uint32_t wl = l ? frac : 256 - frac;
        if (wl) lmax = fmax(lmax, fabs((double)S[l] / wl * ldexp(1.0, -40)));
      }
      const double err = fabs(gv - exact);
      const double bound = 0.5 * ulp_of(exact) + ldexp(M, -28) +
                           (levels == 2 ? ldexp(lmax, -16) + ldexp(lmax, -26) : 0.0);
      const double eu = err / ulp_of(exact);
      ++cnt[levels - 1];
      const bool mixed = mode >= 2;
      if (eu > (mixed ? worst_mixed : worst)[levels - 1]) (mixed ? worst_mixed : worst)[levels - 1] = eu;
      if (levels == 2 && lmax > 0 && err > 0.5 * ulp_of(exact)) worst_lvl[1] = fmax(worst_lvl[1], (err - 0.5 * ulp_of(exact)) / lmax);
      if (err > bound * (1 + 1e-12)) {
        if (bad[levels - 1]++ < 8)
          printf("BOUND levels %u got %.10g exact %.10g err %.3g bound %.3g (ulp %.3g lmax %.3g) rne %04x got %04x\n",
                 levels, gv, exact, err, bound, ulp_of(exact), lmax, rne(tot, k), gh);
      }
    }
  }
  printf("exact-reference wide filter check, %ld samples (2 channels each):\n", N);
  printf("  one level : %ld finite results, %ld outside the bound; worst %.4f ulp (one sign), %.4f ulp (mixed signs)\n",
         cnt[0], bad[0], worst[0], worst_mixed[0]);
  printf("  two levels: %ld finite results, %ld outside the bound; worst %.4f ulp (one sign), %.4f ulp (mixed);"
         " excess over 0.5 ulp up to 2^%.1f of the larger level\n",
         cnt[1], bad[1], worst[1], worst_mixed[1], worst_lvl[1] > 0 ? log2(worst_lvl[1]) : -999.0);
  printf("  specials  : %ld NaN/inf results, %ld wrong; %ld channels had an inf/NaN tap of zero weight in need (%ld non-finite outputs among them)\n",
         sp, spbad, zw, zwbad);
  // the one-off identity check of the independent rounding routine
  long rb = 0;
  for (uint32_t h = 0; h < 0x7c00; ++h) { if (rne((i128)hunits((uint16_t)h) << 8, 32) != h) ++rb; }
  printf("  rne self-check over every finite positive half: %ld mismatches\n", rb);
  return (int)(bad[0] + bad[1] + spbad + rb);
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 4000;
  const long samples = argc > 2 ? atol(argv[2]) : 1000000;
  const int a = golden_check(iters);
  const int b = wide_check(samples);
  if (a || b) {
    printf("FAILED\n");
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
