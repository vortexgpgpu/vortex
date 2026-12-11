/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * tests/vulkan/tex_fmt's format definitions: each format's texel layout, the
 * exact value of every texel from the format's definition, the TEX unit's
 * golden working value (sw/common/gfx_frag_tex.h) and the representation bound
 * between them, and the random texel and block generators. Plain C with no
 * Vulkan calls, so a host program can check the golden values against the
 * golden model itself (hosttest).
 */

#ifndef TEX_FMT_REF_H
#define TEX_FMT_REF_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <vulkan/vulkan_core.h>

/* VK_KHR_maintenance5's formats, for a host check built against Vulkan headers
 * that predate the extension. */
#ifndef VK_KHR_maintenance5
#define VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR ((VkFormat)1000470000)
#define VK_FORMAT_A8_UNORM_KHR              ((VkFormat)1000470001)
#endif

#include "tex_fmt_bptc.h"

enum cls { NARROW, WIDE };
enum bk { B_NONE, B_BC1, B_BC1A, B_BC2, B_BC3, B_BC4, B_BC5, B_BC6, B_BC7 };
enum ty { T_UNORM, T_SNORM, T_SRGB, T_HALF, T_UF11, T_UF10, T_E5 };

/* An uncompressed channel: bits [shift, shift + bits) of the texel's
 * little-endian word, channel ch (0..3 = R, G, B, A). */
struct field { int ch, shift, bits; enum ty ty; };

struct fcase {
   const char  *name;
   VkFormat     fmt;
   enum cls     cls;
   uint32_t     bytes;   /* per texel, or per 4x4 block */
   enum bk      bk;
   bool         sn;      /* BC4/5/6: signed */
   bool         srgb;    /* block: colour sRGB-encoded */
   int          nf;
   struct field f[4];
};

#define F(c, s, b, t) { c, s, b, t }
static const struct fcase CASES[] = {
   /* narrow: 8-bit working value, the 8-bit lerps */
   { "rgba8",     VK_FORMAT_R8G8B8A8_UNORM,       NARROW, 4, B_NONE, 0, 0, 4,
     { F(0, 0, 8, T_UNORM), F(1, 8, 8, T_UNORM), F(2, 16, 8, T_UNORM), F(3, 24, 8, T_UNORM) } },
   { "bgra8",     VK_FORMAT_B8G8R8A8_UNORM,       NARROW, 4, B_NONE, 0, 0, 4,
     { F(2, 0, 8, T_UNORM), F(1, 8, 8, T_UNORM), F(0, 16, 8, T_UNORM), F(3, 24, 8, T_UNORM) } },
   { "r8",        VK_FORMAT_R8_UNORM,             NARROW, 1, B_NONE, 0, 0, 1, { F(0, 0, 8, T_UNORM) } },
   { "rg8",       VK_FORMAT_R8G8_UNORM,           NARROW, 2, B_NONE, 0, 0, 2,
     { F(0, 0, 8, T_UNORM), F(1, 8, 8, T_UNORM) } },
   { "a8",        VK_FORMAT_A8_UNORM_KHR,         NARROW, 1, B_NONE, 0, 0, 1, { F(3, 0, 8, T_UNORM) } },
   { "r5g6b5",    VK_FORMAT_R5G6B5_UNORM_PACK16,  NARROW, 2, B_NONE, 0, 0, 3,
     { F(0, 11, 5, T_UNORM), F(1, 5, 6, T_UNORM), F(2, 0, 5, T_UNORM) } },
   { "b5g6r5",    VK_FORMAT_B5G6R5_UNORM_PACK16,  NARROW, 2, B_NONE, 0, 0, 3,
     { F(2, 11, 5, T_UNORM), F(1, 5, 6, T_UNORM), F(0, 0, 5, T_UNORM) } },
   { "r5g5b5a1",  VK_FORMAT_R5G5B5A1_UNORM_PACK16, NARROW, 2, B_NONE, 0, 0, 4,
     { F(0, 11, 5, T_UNORM), F(1, 6, 5, T_UNORM), F(2, 1, 5, T_UNORM), F(3, 0, 1, T_UNORM) } },
   { "b5g5r5a1",  VK_FORMAT_B5G5R5A1_UNORM_PACK16, NARROW, 2, B_NONE, 0, 0, 4,
     { F(2, 11, 5, T_UNORM), F(1, 6, 5, T_UNORM), F(0, 1, 5, T_UNORM), F(3, 0, 1, T_UNORM) } },
   { "a1r5g5b5",  VK_FORMAT_A1R5G5B5_UNORM_PACK16, NARROW, 2, B_NONE, 0, 0, 4,
     { F(3, 15, 1, T_UNORM), F(0, 10, 5, T_UNORM), F(1, 5, 5, T_UNORM), F(2, 0, 5, T_UNORM) } },
   { "a1b5g5r5",  VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR, NARROW, 2, B_NONE, 0, 0, 4,
     { F(3, 15, 1, T_UNORM), F(2, 10, 5, T_UNORM), F(1, 5, 5, T_UNORM), F(0, 0, 5, T_UNORM) } },
   { "r4g4b4a4",  VK_FORMAT_R4G4B4A4_UNORM_PACK16, NARROW, 2, B_NONE, 0, 0, 4,
     { F(0, 12, 4, T_UNORM), F(1, 8, 4, T_UNORM), F(2, 4, 4, T_UNORM), F(3, 0, 4, T_UNORM) } },
   { "b4g4r4a4",  VK_FORMAT_B4G4R4A4_UNORM_PACK16, NARROW, 2, B_NONE, 0, 0, 4,
     { F(2, 12, 4, T_UNORM), F(1, 8, 4, T_UNORM), F(0, 4, 4, T_UNORM), F(3, 0, 4, T_UNORM) } },
   { "a4r4g4b4",  VK_FORMAT_A4R4G4B4_UNORM_PACK16, NARROW, 2, B_NONE, 0, 0, 4,
     { F(3, 12, 4, T_UNORM), F(0, 8, 4, T_UNORM), F(1, 4, 4, T_UNORM), F(2, 0, 4, T_UNORM) } },
   { "a4b4g4r4",  VK_FORMAT_A4B4G4R4_UNORM_PACK16, NARROW, 2, B_NONE, 0, 0, 4,
     { F(3, 12, 4, T_UNORM), F(2, 8, 4, T_UNORM), F(1, 4, 4, T_UNORM), F(0, 0, 4, T_UNORM) } },
   { "bc1",       VK_FORMAT_BC1_RGB_UNORM_BLOCK,  NARROW, 8,  B_BC1,  0, 0, 0, { { 0, 0, 0, T_UNORM } } },
   { "bc1a",      VK_FORMAT_BC1_RGBA_UNORM_BLOCK, NARROW, 8,  B_BC1A, 0, 0, 0, { { 0, 0, 0, T_UNORM } } },
   { "bc2",       VK_FORMAT_BC2_UNORM_BLOCK,      NARROW, 16, B_BC2,  0, 0, 0, { { 0, 0, 0, T_UNORM } } },
   { "bc3",       VK_FORMAT_BC3_UNORM_BLOCK,      NARROW, 16, B_BC3,  0, 0, 0, { { 0, 0, 0, T_UNORM } } },
   { "bc7",       VK_FORMAT_BC7_UNORM_BLOCK,      NARROW, 16, B_BC7,  0, 0, 0, { { 0, 0, 0, T_UNORM } } },
   /* wide: halves, the wide filter */
   { "r16f",      VK_FORMAT_R16_SFLOAT,           WIDE, 2, B_NONE, 0, 0, 1, { F(0, 0, 16, T_HALF) } },
   { "rg16f",     VK_FORMAT_R16G16_SFLOAT,        WIDE, 4, B_NONE, 0, 0, 2,
     { F(0, 0, 16, T_HALF), F(1, 16, 16, T_HALF) } },
   { "r8sn",      VK_FORMAT_R8_SNORM,             WIDE, 1, B_NONE, 0, 0, 1, { F(0, 0, 8, T_SNORM) } },
   { "rg8sn",     VK_FORMAT_R8G8_SNORM,           WIDE, 2, B_NONE, 0, 0, 2,
     { F(0, 0, 8, T_SNORM), F(1, 8, 8, T_SNORM) } },
   { "bc4",       VK_FORMAT_BC4_UNORM_BLOCK,      WIDE, 8,  B_BC4, 0, 0, 0, { { 0, 0, 0, T_UNORM } } },
   { "bc4sn",     VK_FORMAT_BC4_SNORM_BLOCK,      WIDE, 8,  B_BC4, 1, 0, 0, { { 0 } } },
   { "bc5",       VK_FORMAT_BC5_UNORM_BLOCK,      WIDE, 16, B_BC5, 0, 0, 0, { { 0, 0, 0, T_UNORM } } },
   { "bc5sn",     VK_FORMAT_BC5_SNORM_BLOCK,      WIDE, 16, B_BC5, 1, 0, 0, { { 0 } } },
   { "rgba16f",   VK_FORMAT_R16G16B16A16_SFLOAT,  WIDE, 8, B_NONE, 0, 0, 4,
     { F(0, 0, 16, T_HALF), F(1, 16, 16, T_HALF), F(2, 32, 16, T_HALF), F(3, 48, 16, T_HALF) } },
   { "b10g11r11", VK_FORMAT_B10G11R11_UFLOAT_PACK32, WIDE, 4, B_NONE, 0, 0, 3,
     { F(0, 0, 11, T_UF11), F(1, 11, 11, T_UF11), F(2, 22, 10, T_UF10) } },
   { "e5b9g9r9",  VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, WIDE, 4, B_NONE, 0, 0, 3,
     { F(0, 0, 9, T_E5), F(1, 9, 9, T_E5), F(2, 18, 9, T_E5) } },
   { "rgba8sn",   VK_FORMAT_R8G8B8A8_SNORM,       WIDE, 4, B_NONE, 0, 0, 4,
     { F(0, 0, 8, T_SNORM), F(1, 8, 8, T_SNORM), F(2, 16, 8, T_SNORM), F(3, 24, 8, T_SNORM) } },
   { "srgba8",    VK_FORMAT_R8G8B8A8_SRGB,        WIDE, 4, B_NONE, 0, 0, 4,
     { F(0, 0, 8, T_SRGB), F(1, 8, 8, T_SRGB), F(2, 16, 8, T_SRGB), F(3, 24, 8, T_UNORM) } },
   { "sbgra8",    VK_FORMAT_B8G8R8A8_SRGB,        WIDE, 4, B_NONE, 0, 0, 4,
     { F(2, 0, 8, T_SRGB), F(1, 8, 8, T_SRGB), F(0, 16, 8, T_SRGB), F(3, 24, 8, T_UNORM) } },
   { "bc1_srgb",  VK_FORMAT_BC1_RGB_SRGB_BLOCK,   WIDE, 8,  B_BC1,  0, 1, 0, { { 0 } } },
   { "bc1a_srgb", VK_FORMAT_BC1_RGBA_SRGB_BLOCK,  WIDE, 8,  B_BC1A, 0, 1, 0, { { 0 } } },
   { "bc2_srgb",  VK_FORMAT_BC2_SRGB_BLOCK,       WIDE, 16, B_BC2,  0, 1, 0, { { 0 } } },
   { "bc3_srgb",  VK_FORMAT_BC3_SRGB_BLOCK,       WIDE, 16, B_BC3,  0, 1, 0, { { 0 } } },
   { "bc7_srgb",  VK_FORMAT_BC7_SRGB_BLOCK,       WIDE, 16, B_BC7,  0, 1, 0, { { 0 } } },
   { "bc6uf",     VK_FORMAT_BC6H_UFLOAT_BLOCK,    WIDE, 16, B_BC6,  0, 0, 0, { { 0, 0, 0, T_UNORM } } },
   { "bc6sf",     VK_FORMAT_BC6H_SFLOAT_BLOCK,    WIDE, 16, B_BC6,  1, 0, 0, { { 0 } } },
};
#undef F
#define NUM_CASES (sizeof(CASES) / sizeof(CASES[0]))

/* ---- numbers ----------------------------------------------------------- */

static uint32_t rng_state;
static uint32_t rnd(void)
{
   rng_state = rng_state * 1664525u + 1013904223u;
   return rng_state >> 8;
}

static double srgb_eotf(double x)
{
   return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}

static double half_value(uint16_t h)
{
   const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
   double v;
   if (e == 31)
      v = m ? NAN : INFINITY;
   else
      v = e ? ldexp((double)(m | 0x400), (int)e - 25) : ldexp((double)m, -24);
   return (h & 0x8000) ? -v : v;
}

/* Round a double to the nearest half, ties to even (IEEE), as its bits. */
static uint16_t half_rne(double v)
{
   if (isnan(v))
      return 0x7e00;
   uint16_t s = signbit(v) ? 0x8000 : 0;
   double a = fabs(v);
   if (a >= 65520.0)
      return s | 0x7c00;
   int e;
   frexp(a, &e);            /* a = f * 2^e, f in [0.5, 1) */
   int q = e - 11;           /* the half's unit at this binade */
   if (q < -24)
      q = -24;               /* subnormal range: unit 2^-24 */
   double m = a / ldexp(1.0, q);
   double r = nearbyint(m);  /* round-half-even (default mode) */
   uint32_t mi = (uint32_t)r;
   if (mi == 0)
      return s;
   /* rebuild: value = mi * 2^q */
   uint32_t ex = (uint32_t)(q + 25);  /* biased exponent if mi in [1024, 2048) */
   while (mi >= 2048) { mi >>= 1; ex++; }
   if (q == -24 && mi < 1024)
      return s | (uint16_t)mi;         /* subnormal */
   while (mi < 1024) { mi <<= 1; ex--; }
   if (ex >= 31)
      return s | 0x7c00;
   return s | (uint16_t)((ex << 10) | (mi & 0x3ff));
}

static double ufloat_value(uint32_t v, uint32_t mbits)
{
   const uint32_t e = v >> mbits, m = v & ((1u << mbits) - 1u);
   if (e == 31)
      return m ? NAN : INFINITY;
   return e ? ldexp((double)(m | (1u << mbits)), (int)e - 15 - (int)mbits)
            : ldexp((double)m, -14 - (int)mbits);
}

/* ---- texel values -------------------------------------------------------
 * Each texel channel has its exact value `ex`, the TEX unit's golden working
 * value `gd` (an 8-bit code for a narrow format, half bits for a wide one) and
 * the representation bound `rp` between them, fixed by the format. */
struct tv { double ex[4], rp[4]; uint32_t gd[4]; };

static void tv_default(struct tv *o, enum cls cls)
{
   for (int c = 0; c < 4; c++) {
      o->ex[c] = c == 3 ? 1.0 : 0.0;
      o->rp[c] = 0.0;
      o->gd[c] = cls == NARROW ? (c == 3 ? 255u : 0u) : (c == 3 ? 0x3c00u : 0u);
   }
}

/* A value of the wide class: its golden half is the correctly rounded half. */
static void tv_wide(struct tv *o, int c, double x, double rp)
{
   o->ex[c] = x;
   o->gd[c] = half_rne(x);
   o->rp[c] = rp;
}

static double half_rp(double x)
{
   return isfinite(x) ? fmax(ldexp(fabs(x), -11), ldexp(1.0, -25)) : 0.0;
}

static uint64_t le_word(const uint8_t *p, uint32_t n)
{
   uint64_t w = 0;
   for (uint32_t i = 0; i < n; i++)
      w |= (uint64_t)p[i] << (8 * i);
   return w;
}

static void texel_plain(const struct fcase *c, const uint8_t *p, struct tv *o)
{
   tv_default(o, c->cls);
   const uint64_t w = le_word(p, c->bytes);
   uint32_t e5 = (uint32_t)(w >> 27) & 31u;
   for (int i = 0; i < c->nf; i++) {
      const struct field *f = &c->f[i];
      const uint32_t v = (uint32_t)((w >> f->shift) & ((1ull << f->bits) - 1u));
      const int ch = f->ch;
      switch (f->ty) {
      case T_UNORM: {
         const uint32_t mx = (1u << f->bits) - 1u;
         const double x = (double)v / mx;
         if (c->cls == NARROW) {
            o->ex[ch] = x;
            /* the unit's 8-bit value: exact for 8 bits, else rounded */
            o->gd[ch] = f->bits == 8 ? v : (uint32_t)floor(x * 255.0 + 0.5);
            o->rp[ch] = (f->bits == 5 || f->bits == 6) ? 0.5 / 255.0 : 0.0;
         } else {
            tv_wide(o, ch, x, half_rp(x));   /* an sRGB format's linear alpha */
         }
         break;
      }
      case T_SNORM: {
         const int32_t s = (int32_t)(v << (32 - f->bits)) >> (32 - f->bits);
         const double x = fmax((double)s / ((1 << (f->bits - 1)) - 1), -1.0);
         tv_wide(o, ch, x, half_rp(x));
         break;
      }
      case T_SRGB: {
         const double x = srgb_eotf((double)v / 255.0);
         tv_wide(o, ch, x, half_rp(x));
         break;
      }
      case T_HALF:
         o->ex[ch] = half_value((uint16_t)v);
         o->gd[ch] = v;
         o->rp[ch] = 0.0;
         break;
      case T_UF11:
      case T_UF10:
         o->ex[ch] = ufloat_value(v, f->ty == T_UF11 ? 6 : 5);
         o->gd[ch] = isnan(o->ex[ch]) ? 0x7e00u : half_rne(o->ex[ch]);   /* exact */
         o->rp[ch] = 0.0;
         break;
      case T_E5:
         o->ex[ch] = ldexp((double)v, (int)e5 - 24);
         o->gd[ch] = half_rne(o->ex[ch]);   /* exact: a 9-bit significand */
         o->rp[ch] = 0.0;
         break;
      }
   }
}

/* BC1-3's colour block (S3TC): texel t's exact R, G, B (normalized, the
 * endpoints c/31, c/63 and their thirds or half) and the unit's 8-bit values
 * (gfx_tex_bc.h: endpoints by bit replication, ratios truncated). */
static void s3tc_colour(const uint8_t *p, uint32_t t, bool punch, bool punch_alpha,
                        double ex[4], uint32_t gd[4])
{
   const uint32_t c0 = p[0] | (p[1] << 8), c1 = p[2] | (p[3] << 8);
   const uint32_t idx = le_word(p + 4, 4);
   const uint32_t i = (idx >> (2 * t)) & 3u;
   const uint32_t cc[2] = { c0, c1 };
   double E[2][3];
   uint32_t e8[2][3];
   for (int k = 0; k < 2; k++) {
      const uint32_t r = cc[k] >> 11, g = (cc[k] >> 5) & 63u, b = cc[k] & 31u;
      E[k][0] = r / 31.0; E[k][1] = g / 63.0; E[k][2] = b / 31.0;
      e8[k][0] = (r << 3) | (r >> 2); e8[k][1] = (g << 2) | (g >> 4); e8[k][2] = (b << 3) | (b >> 2);
   }
   ex[3] = 1.0;
   gd[3] = 255;
   for (int ch = 0; ch < 3; ch++) {
      if (i < 2) {
         ex[ch] = E[i][ch];
         gd[ch] = e8[i][ch];
      } else if (!punch || c0 > c1) {
         const uint32_t k = i - 1;   /* 1 or 2 thirds of the way */
         ex[ch] = (E[0][ch] * (3 - k) + E[1][ch] * k) / 3.0;
         gd[ch] = (e8[0][ch] * (3 - k) + e8[1][ch] * k) / 3;
      } else if (i == 2) {
         ex[ch] = (E[0][ch] + E[1][ch]) / 2.0;
         gd[ch] = (e8[0][ch] + e8[1][ch]) / 2;
      } else {
         ex[ch] = 0.0;
         gd[ch] = 0;
      }
   }
   if (punch && c0 <= c1 && i == 3 && punch_alpha) {
      ex[3] = 0.0;
      gd[3] = 0;
   }
}

/* BC3/BC4/BC5's 8-bit endpoint ramp: texel t's index and the exact value as
 * a ratio num/den of the endpoint integers (signed endpoints -128 -> -127). */
static double rgtc_ramp(const uint8_t *p, uint32_t t, bool sn, uint32_t *gd8)
{
   const uint64_t bits = le_word(p, 8);
   const uint32_t i = (uint32_t)(bits >> (16 + 3 * t)) & 7u;
   int32_t e0, e1;
   double den;
   if (sn) {
      e0 = (int8_t)p[0] < -127 ? -127 : (int8_t)p[0];
      e1 = (int8_t)p[1] < -127 ? -127 : (int8_t)p[1];
      den = 127.0;
   } else {
      e0 = p[0];
      e1 = p[1];
      den = 255.0;
   }
   double x;
   uint32_t g = 0;
   if (i < 2) {
      x = (i ? e1 : e0) / den;
      g = (uint32_t)(i ? e1 : e0);
   } else if (e0 > e1) {
      x = (e0 * (8.0 - i) + e1 * (i - 1.0)) / (7.0 * den);
      g = (uint32_t)((e0 * (8 - (int32_t)i) + e1 * ((int32_t)i - 1)) / 7);
   } else if (i == 6) {
      x = sn ? -1.0 : 0.0;
      g = 0;
   } else if (i == 7) {
      x = 1.0;
      g = 255;
   } else {
      x = (e0 * (6.0 - i) + e1 * (i - 1.0)) / (5.0 * den);
      g = (uint32_t)((e0 * (6 - (int32_t)i) + e1 * ((int32_t)i - 1)) / 5);
   }
   if (gd8)
      *gd8 = g;
   return x;
}

/* The sRGB EOTF's change over an 8-bit nonlinear error of `d`/255 around x. */
static double eotf_err(double x, double d)
{
   const double lo = fmax(x - d / 255.0, 0.0), hi = fmin(x + d / 255.0, 1.0);
   return fmax(fabs(srgb_eotf(hi) - srgb_eotf(x)), fabs(srgb_eotf(x) - srgb_eotf(lo)));
}

static void texel_block(const struct fcase *c, const uint8_t *blk, uint32_t t, struct tv *o)
{
   tv_default(o, c->cls);
   switch (c->bk) {
   case B_BC1: case B_BC1A: case B_BC2: case B_BC3: {
      const bool bc1 = c->bk == B_BC1 || c->bk == B_BC1A;
      double ex[4];
      uint32_t gd[4];
      s3tc_colour(bc1 ? blk : blk + 8, t, bc1, c->bk == B_BC1A, ex, gd);
      const uint32_t i = (le_word(bc1 ? blk + 4 : blk + 12, 4) >> (2 * t)) & 3u;
      /* An endpoint's bit replication is within max_c |rep8(c) - 255c/(2^b-1)|
       * = 0.714/255 (b = 6; 0.677 for b = 5) of its exact value; an interpolant
       * adds the truncation of a division by 3 (< 2/3) or 2 (<= 1/2). */
      const double crp = i < 2 ? 0.72 / 255.0 : 1.39 / 255.0;
      if (c->bk == B_BC2) {
         const uint32_t a = (blk[t >> 1] >> (4 * (t & 1))) & 15u;
         ex[3] = a / 15.0;
         gd[3] = a * 17u;
      } else if (c->bk == B_BC3) {
         uint32_t g8;
         ex[3] = rgtc_ramp(blk, t, false, &g8);
         gd[3] = g8;
      }
      const uint32_t ai = (c->bk == B_BC3) ? ((uint32_t)(le_word(blk, 8) >> (16 + 3 * t)) & 7u) : 0u;
      const double arp = (c->bk == B_BC3 && ai >= 2) ? 1.0 / 255.0 : 0.0;
      for (int ch = 0; ch < 4; ch++) {
         const bool colour = ch < 3;
         if (!c->srgb) {
            o->ex[ch] = ex[ch];
            o->gd[ch] = gd[ch];
            o->rp[ch] = colour ? (ex[ch] == 0.0 && gd[ch] == 0 ? 0.0 : crp) : arp;
         } else if (colour) {
            /* decoded to 8 bits, then linearised (the 8-bit sRGB table) */
            const double x = srgb_eotf(ex[ch]);
            o->ex[ch] = x;
            o->gd[ch] = half_rne(srgb_eotf(gd[ch] / 255.0));
            o->rp[ch] = eotf_err(ex[ch], crp * 255.0) + half_rp(x);
         } else {
            tv_wide(o, ch, ex[ch], half_rp(ex[ch]) + arp);
            o->gd[ch] = half_rne(gd[ch] / 255.0);
         }
      }
      break;
   }
   case B_BC4: case B_BC5: {
      const int n = c->bk == B_BC5 ? 2 : 1;
      for (int ch = 0; ch < n; ch++) {
         const double x = rgtc_ramp(blk + 8 * ch, t, c->sn, NULL);
         tv_wide(o, ch, x, half_rp(x));
      }
      break;
   }
   case B_BC6: {
      uint16_t h[4];
      fetch_rgb_half_from_block(blk, h, (int)t, c->sn);
      for (int ch = 0; ch < 3; ch++) {
         o->ex[ch] = half_value(h[ch]);
         o->gd[ch] = h[ch];
         o->rp[ch] = 0.0;
      }
      break;
   }
   case B_BC7: {
      uint8_t r[4];
      fetch_rgba_unorm_from_block(blk, r, (int)t);
      for (int ch = 0; ch < 4; ch++) {
         const double x = r[ch] / 255.0;
         if (c->cls == NARROW) {
            o->ex[ch] = x;
            o->gd[ch] = r[ch];
            o->rp[ch] = 0.0;
         } else if (ch < 3) {
            tv_wide(o, ch, srgb_eotf(x), half_rp(srgb_eotf(x)));
         } else {
            tv_wide(o, ch, x, half_rp(x));
         }
      }
      break;
   }
   default:
      break;
   }
}

/* ---- data generation ----------------------------------------------------- */

/* A random half: normal over the whole exponent range, or (1 in 8 each) a
 * subnormal or a zero of either sign; with `special`, also infinities and
 * NaNs (1 in 16 each). */
static uint16_t gen_half(bool special)
{
   const uint32_t k = rnd() % 16, s = (rnd() & 1u) << 15, m = rnd() & 0x3ffu;
   if (special && k == 0) return (uint16_t)(s | 0x7c00u);
   if (special && k == 1) return (uint16_t)(s | 0x7c00u | (m ? m : 1u));
   if (k == 2 || k == 3) return (uint16_t)(s | (m ? m : 1u));
   if (k == 4 || k == 5) return (uint16_t)s;
   return (uint16_t)(s | ((1u + rnd() % 30u) << 10) | m);
}

static void gen_plain(const struct fcase *c, uint8_t *p, bool special)
{
   for (uint32_t i = 0; i < c->bytes; i++)
      p[i] = (uint8_t)rnd();
   uint64_t w = le_word(p, c->bytes);
   for (int i = 0; i < c->nf; i++) {
      const struct field *f = &c->f[i];
      uint64_t v;
      if (f->ty == T_HALF) {
         v = gen_half(special);
      } else if (f->ty == T_UF11 || f->ty == T_UF10) {
         const uint32_t mb = f->ty == T_UF11 ? 6 : 5, k = rnd() % 16;
         const uint32_t e = (special && k < 2) ? 31u : (k < 4 ? 0u : rnd() % 31u);
         uint32_t m = rnd() & ((1u << mb) - 1u);
         if (special && k == 1 && !m) m = 1;   /* NaN */
         if (special && k == 0) m = 0;         /* infinity */
         v = (e << mb) | m;
      } else {
         continue;
      }
      w = (w & ~(((1ull << f->bits) - 1u) << f->shift)) | (v << f->shift);
   }
   for (uint32_t i = 0; i < c->bytes; i++)
      p[i] = (uint8_t)(w >> (8 * i));
}

static void put_bits(uint8_t *blk, uint32_t pos, uint32_t n, uint32_t v)
{
   for (uint32_t i = 0; i < n; i++, pos++) {
      blk[pos >> 3] = (uint8_t)(blk[pos >> 3] & ~(1u << (pos & 7u)));
      if ((v >> i) & 1u)
         blk[pos >> 3] |= (uint8_t)(1u << (pos & 7u));
   }
}

/* BC6H mode codes in block order (bit 0 first): the fourteen modes and the
 * four reserved codes. Two-region modes keep their partition in bits 77..81. */
static const uint8_t BC6_MODES[18] = {
   0x00, 0x01, 0x02, 0x06, 0x0a, 0x0e, 0x12, 0x16, 0x1a, 0x1e,   /* two regions */
   0x03, 0x07, 0x0b, 0x0f,                                       /* one region */
   0x13, 0x17, 0x1b, 0x1f,                                       /* reserved */
};
static const uint8_t BC7_PART_BITS[8] = { 4, 6, 6, 6, 0, 0, 0, 6 };

static uint32_t mode_next, mode_count[18];

/* A random block of `c`: BPTC formats take their modes (BC7: 0..7 and the
 * reserved byte 0 = 0; BC6H: every code) in turn, and each mode its partitions
 * in order, so every two-subset partition -- and its anchor -- comes up. */
static void gen_block(const struct fcase *c, uint8_t *blk)
{
   for (uint32_t i = 0; i < c->bytes; i++)
      blk[i] = (uint8_t)rnd();
   if (c->bk == B_BC7) {
      const uint32_t m = mode_next++ % 9;
      if (m == 8) {
         blk[0] = 0;   /* reserved: decodes to transparent black */
         return;
      }
      blk[0] = (uint8_t)((blk[0] & ~((2u << m) - 1u)) | (1u << m));
      if (BC7_PART_BITS[m])
         put_bits(blk, m + 1, BC7_PART_BITS[m], mode_count[m] % (1u << BC7_PART_BITS[m]));
      mode_count[m]++;
   } else if (c->bk == B_BC6) {
      const uint32_t k = mode_next++ % 18;
      const uint32_t code = BC6_MODES[k];
      put_bits(blk, 0, code < 2 ? 2 : 5, code);
      if (k < 10)
         put_bits(blk, 77, 5, mode_count[k] % 32u);
      mode_count[k]++;
   }
}

#endif
