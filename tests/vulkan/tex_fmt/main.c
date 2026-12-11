/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Sampling of the formats the TEX format extension decodes, for the vortexpipe
 * driver: BC1-7 (every BC7 mode, all fourteen BC6H modes signed and unsigned,
 * the reserved modes, every partition of the two-subset tables), the half and
 * packed floats, sRGB (RGBA and BGRA, BC1-3 and BC7), snorm 8-bit, the 8-bit
 * and packed 16-bit formats and A8 -- 41 formats. Runs on any device: without
 * the extension the software sampler serves them.
 *
 * Which formats: an argument names a format, a group of them (GROUPS below:
 * nine class groups that together hold all 41, one per CI case) or "all"; with
 * none, the "smoke" group runs. Every format selected runs every pass.
 *
 * Each format runs seven passes over three textures:
 *   A  32x32, two levels, REPEAT, a 2D view, finite texels
 *      1  bilinear at LOD 0       (64x64 fragments)
 *      2  trilinear at LOD 0.5    (64x64)
 *   A' 128x128, one level, every special value the format has (half and
 *      packed-float subnormals, zeros of both signs, infinities, NaNs), and
 *      for BC6H/BC7 every (mode, partition) pair (1024 blocks)
 *      3  nearest, every texel    (128x128)
 *   B  30x22 (NPOT; a block format's last block column and row partial),
 *      three levels, three layers, sampled through a 2D-array view with
 *      baseMipLevel 1 (levels 15x11 and 7x5), layer 2, CLAMP_TO_EDGE
 *      4  bilinear at LOD 0 over uv in [-0.1, 1.1]  (32x32)
 *      5  trilinear at LOD 0.5                      (32x32)
 *      6  nearest at LOD 0, every texel             (16x16)
 *      7  nearest at LOD 1, every texel             (8x8)
 *
 * References come from the format definitions (Vulkan "Fixed-Point Data
 * Conversions", the KHR_DF_TRANSFER_SRGB EOTF, IEEE halves, the Khronos Data
 * Format Specification's S3TC/RGTC/BPTC chapters; BC6H and BC7 through Mesa's
 * BPTC decoder, tex_fmt_bptc.h, the decoder lavapipe samples with).
 *
 * Nearest passes (3, 6, 7): every channel within the format's representation
 * bound R of its exact value -- 0 where the unit's working value is exact (8-bit
 * channels, BC7, the half and packed-float formats, BC6H, 1- and 4-bit
 * channels), 0.5/255 for 5- and 6-bit channels (rounded to 8 bits), 0.72/255
 * for BC1-3 endpoints (bit replication: max |rep8(c) - 255c/63| = 0.714),
 * 1.39/255 for BC1-3 colour interpolants and 1/255 for BC3 alpha interpolants
 * (both truncated to 8 bits), 2^-11 relative (2^-25 absolute below 2^-14) for a
 * value rounded to a half (sRGB, snorm, BC4/5), plus the EOTF of the 8-bit
 * interpolant error for BC1-3 sRGB. With -g (the Makefile adds it under
 * TEX_FMT=1) each channel must also equal the TEX unit's golden decode
 * (sw/common/gfx_frag_tex.h) bit for bit: the 8-bit code of a narrow format,
 * the half of a wide one, NaN for NaN.
 *
 * Filtered passes (1, 2, 4, 5): the exact weighted average of the exact texel
 * values, with the weights Vulkan defines -- fractions of subTexelPrecisionBits
 * (8) bits; where a coordinate is not on that grid both the exact fraction and
 * the 8-bit one are allowed -- and the level weight 0.5 (exact under
 * mipmapPrecisionBits). Allowed error: the taps' representation bounds, weighted,
 * plus the class's arithmetic bound: narrow (8-bit lerps, each rounded to
 * nearest) 1/255 per bilinear sample and 1/255 more for the truncating level
 * blend; wide (gfx_frag_tex.h tex_wide_channel) 2^-11 of the result (half an
 * fp16 ulp), 2^-28 of the largest tap (the aligned products' truncation),
 * (2^-16 + 2^-26) of the larger level when two are blended (each level rounded
 * to a 16-bit significand, the blend truncated) and 2^-25 absolute (half the
 * smallest subnormal). The software sampler (fp32)
 * meets these by orders of magnitude; they are the TEX unit's precision
 * contract, stated before any run.
 *
 * Implicit-LOD passes (-i, instead of the seven): every pass above samples at an
 * explicit LOD, which vortexpipe keeps on its plain TEX route. A 2D implicit-LOD
 * sample instead takes the route that composes anisotropic filtering on the unit
 * (VORTEXPIPE_TEX_ANISO, default a_lazy): its isotropic arm when the sampler's
 * maxAnisotropy is 1, N probes along the footprint's major axis, averaged, when
 * it is above 1 -- the route through which a wide format (two halves per
 * operation) must read the unit's wide results. Five passes on A and A':
 *      1i bilinear at LOD 0, 2i trilinear at LOD 0.5, 3i A' nearest (isotropic arm)
 *      4i, 5i  maxAnisotropy 16, du/dx 4 texels, dv/dy 1 texel (32x32): N = 4,
 *          level log2(4/4) = 0, plus a bias of 0 (bilinear) or 0.5 (trilinear);
 *          probes at u + (2k + 1 - N) / 2N of the 4-texel major axis, i.e.
 *          u - 1.5, - 0.5, + 0.5, + 1.5 texels
 * Each sample's bias puts the level on the pass's LOD; every derivative is a
 * power of two, so the footprint, the level and every probe coordinate are exact
 * (vortexpipe's log2 is exact on powers of two and its LOD is fixed point). The
 * references and bounds are the filtered passes' -- an anisotropic pass averages
 * its four probes' references and bounds -- so a wide format composed through the
 * A8R8G8B8 expansion instead of the unit's halves fails them.
 *
 *   tex_fmt <vert.spv> <frag.spv> <frag_arr.spv> <frag_imp.spv> [case] [-g] [-i] [-k] [-n NS] [-r RT]
 *   -g  also bit-exact against the TEX unit's golden decode (TEX_FMT=1)
 *   -i  the implicit-LOD passes (1i-5i) instead of 1-7; needs samplerAnisotropy
 *   -b  the unit has no BC6H/BC7 decoders (TEX_FMT_BPTC=0, misa bit 32+20
 *       clear): vortexpipe samples those formats in software (fp32), so -g
 *       does not apply to them; their bounds still do
 *   -k  known-bad control: the reference reads one texel to the right, so every
 *       case must FAIL
 *   -n  NS samples per fragment, a sixteenth of a texel apart, on texture A
 *       only (passes 1 and 2): the TEX-bound timing benchmark; the target holds
 *       their sum, checked against the summed bounds
 *   -r  render target side for passes 1 and 2 (8..128, default 64; the timing
 *       benchmark uses 64 or 128)
 *
 * Run against lavapipe with GALLIUM_DRIVER=vortexpipe.
 */

#include <vulkan/vulkan.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tex_fmt_ref.h"

#define RT_MAX    128u
#define FB_FORMAT VK_FORMAT_R32G32B32A32_SFLOAT
#define MAXLV     3u
#define MAXLAYER  3u


/* ---- textures ------------------------------------------------------------ */

struct level { uint32_t w, h; struct tv *t; /* [layer][y][x] */ };
struct image {
   uint32_t w0, h0, levels, layers;
   struct level lv[MAXLV];
   uint8_t *mem;
   size_t   off[MAXLV], size;
};

static uint32_t lv_dim(uint32_t d, uint32_t l) { return (d >> l) ? (d >> l) : 1u; }

static void image_gen(const struct fcase *c, struct image *im, uint32_t w0, uint32_t h0,
                      uint32_t levels, uint32_t layers, bool special)
{
   memset(im, 0, sizeof *im);
   im->w0 = w0; im->h0 = h0; im->levels = levels; im->layers = layers;
   size_t total = 0;
   for (uint32_t l = 0; l < levels; l++) {
      const uint32_t w = lv_dim(w0, l), h = lv_dim(h0, l);
      im->off[l] = total;
      total += c->bk ? (size_t)((w + 3) / 4) * ((h + 3) / 4) * c->bytes * layers
                     : (size_t)w * h * c->bytes * layers;
   }
   im->size = total;
   im->mem = calloc(1, total);
   for (uint32_t l = 0; l < levels; l++) {
      const uint32_t w = lv_dim(w0, l), h = lv_dim(h0, l);
      struct level *lv = &im->lv[l];
      lv->w = w; lv->h = h;
      lv->t = calloc((size_t)w * h * layers, sizeof *lv->t);
      uint8_t *p = im->mem + im->off[l];
      for (uint32_t L = 0; L < layers; L++) {
         struct tv *tl = lv->t + (size_t)L * w * h;
         if (c->bk) {
            const uint32_t bw = (w + 3) / 4, bh = (h + 3) / 4;
            for (uint32_t by = 0; by < bh; by++)
               for (uint32_t bx = 0; bx < bw; bx++, p += c->bytes) {
                  gen_block(c, p);
                  for (uint32_t t = 0; t < 16; t++) {
                     const uint32_t x = bx * 4 + t % 4, y = by * 4 + t / 4;
                     if (x < w && y < h)
                        texel_block(c, p, t, &tl[y * w + x]);
                  }
               }
         } else {
            for (uint32_t i = 0; i < w * h; i++, p += c->bytes) {
               gen_plain(c, p, special);
               texel_plain(c, p, &tl[i]);
            }
         }
      }
   }
}

static void image_free(struct image *im)
{
   for (uint32_t l = 0; l < im->levels; l++)
      free(im->lv[l].t);
   free(im->mem);
}

static const struct tv *texel_at(const struct image *im, uint32_t level, uint32_t layer,
                                 int x, int y)
{
   const struct level *lv = &im->lv[level];
   return &lv->t[((size_t)layer * lv->h + (uint32_t)y) * lv->w + (uint32_t)x];
}

static int wrap_i(int i, int n, bool repeat)
{
   if (repeat)
      return ((i % n) + n) % n;
   return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

/* ---- references ---------------------------------------------------------- */

/* One level's bilinear sample at (u, v): the interval of exact weighted sums
 * over the allowed fractions (exact, and the 8-bit one when they differ), the
 * weighted representation bound, and the largest magnitude. */
struct lref { double lo[4], hi[4], rp[4], mag[4]; };

static void axis_cands(double x, int *i0, double *fr, int *n)
{
   const double f0 = floor(x);
   i0[0] = (int)f0;
   fr[0] = x - f0;
   const double f8 = floor(fr[0] * 256.0) / 256.0;
   *n = 1;
   if (f8 != fr[0]) {
      i0[1] = i0[0];
      fr[1] = f8;
      *n = 2;
   }
}

static void ref_level(const struct image *im, uint32_t level, uint32_t layer, double u, double v,
                      bool repeat, int shift, struct lref *r)
{
   const struct level *lv = &im->lv[level];
   int iu[2], iv[2], nu, nv;
   double au[2], av[2];
   axis_cands(u * lv->w - 0.5, iu, au, &nu);
   axis_cands(v * lv->h - 0.5, iv, av, &nv);
   for (int c = 0; c < 4; c++) {
      r->lo[c] = INFINITY; r->hi[c] = -INFINITY; r->rp[c] = 0.0; r->mag[c] = 0.0;
   }
   for (int a = 0; a < nu; a++)
      for (int b = 0; b < nv; b++) {
         double s[4] = { 0, 0, 0, 0 }, rp[4] = { 0, 0, 0, 0 };
         for (int j = 0; j < 4; j++) {
            const double wt = ((j & 1) ? au[a] : 1.0 - au[a]) * ((j & 2) ? av[b] : 1.0 - av[b]);
            const int x = wrap_i(iu[a] + (j & 1) + shift, (int)lv->w, repeat);
            const int y = wrap_i(iv[b] + (j >> 1), (int)lv->h, repeat);
            const struct tv *t = texel_at(im, level, layer, x, y);
            for (int c = 0; c < 4; c++) {
               s[c] += wt * t->ex[c];
               rp[c] += wt * t->rp[c];
               if (wt > 0.0 && fabs(t->ex[c]) > r->mag[c])
                  r->mag[c] = fabs(t->ex[c]);
            }
         }
         for (int c = 0; c < 4; c++) {
            r->lo[c] = fmin(r->lo[c], s[c]);
            r->hi[c] = fmax(r->hi[c], s[c]);
            r->rp[c] = fmax(r->rp[c], rp[c]);
         }
      }
}

/* A filtered sample (one level, or two blended half and half): its interval
 * and allowed error per channel. */
static void ref_filtered(const struct fcase *fc, const struct image *im, uint32_t lv0,
                         uint32_t layer, double u, double v, bool tri, bool repeat, int shift,
                         double lo[4], double hi[4], double tol[4])
{
   struct lref r0, r1;
   ref_level(im, lv0, layer, u, v, repeat, shift, &r0);
   if (tri)
      ref_level(im, lv0 + 1, layer, u, v, repeat, shift, &r1);
   for (int c = 0; c < 4; c++) {
      double rp, lmax;
      const double mag = tri ? fmax(r0.mag[c], r1.mag[c]) : r0.mag[c];
      if (tri) {
         lo[c] = 0.5 * (r0.lo[c] + r1.lo[c]);
         hi[c] = 0.5 * (r0.hi[c] + r1.hi[c]);
         rp = 0.5 * (r0.rp[c] + r1.rp[c]);
         lmax = fmax(fmax(fabs(r0.lo[c]), fabs(r0.hi[c])), fmax(fabs(r1.lo[c]), fabs(r1.hi[c])));
      } else {
         lo[c] = r0.lo[c];
         hi[c] = r0.hi[c];
         rp = r0.rp[c];
         lmax = 0.0;
      }
      double ar;
      if (fc->cls == NARROW)
         ar = (tri ? 2.0 : 1.0) / 255.0;
      else
         ar = ldexp(fmax(fabs(lo[c]), fabs(hi[c])), -11) + ldexp(mag, -28) +
              (tri ? ldexp(lmax, -16) + ldexp(lmax, -26) : 0.0) + ldexp(1.0, -25);
      tol[c] = rp + ar + 1e-6 * fmax(fabs(lo[c]), fabs(hi[c])) + 1e-7;
   }
}

/* ---- Vulkan plumbing ------------------------------------------------------ */

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      exit(1);                                                     \
   }                                                               \
} while (0)

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mp;

static uint32_t *
read_spirv(const char *path, size_t *out_size)
{
   FILE *f = fopen(path, "rb");
   if (!f) { fprintf(stderr, "FAILED: cannot open %s\n", path); return NULL; }
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint32_t *buf = malloc((size_t)sz);
   if (buf && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); buf = NULL; }
   fclose(f);
   if (out_size) *out_size = (size_t)sz;
   return buf;
}

static uint32_t
find_mem(uint32_t bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
         return i;
   return UINT32_MAX;
}

static VkShaderModule
load_module(const char *path)
{
   size_t sz = 0;
   uint32_t *spv = read_spirv(path, &sz);
   if (!spv) return VK_NULL_HANDLE;
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = spv,
   };
   VkShaderModule sm = VK_NULL_HANDLE;
   if (vkCreateShaderModule(dev, &smci, NULL, &sm) != VK_SUCCESS)
      sm = VK_NULL_HANDLE;
   free(spv);
   return sm;
}

static const VkMemoryPropertyFlags HV =
   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

static void
make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *buf, VkDeviceMemory *mem)
{
   VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage };
   CHECK(vkCreateBuffer(dev, &bci, NULL, buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, *buf, &mr);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = find_mem(mr.memoryTypeBits, HV),
   };
   CHECK(vkAllocateMemory(dev, &mai, NULL, mem));
   CHECK(vkBindBufferMemory(dev, *buf, *mem, 0));
}

/* A device texture holding `im`, and a view of it. */
struct gtex { VkImage img; VkDeviceMemory mem; VkImageView view; VkBuffer sbuf; VkDeviceMemory smem; };

static void
gtex_make(const struct fcase *c, const struct image *im, VkImageViewType vt, uint32_t base_level,
          uint32_t view_levels, VkCommandBuffer cmd, struct gtex *g)
{
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = c->fmt,
      .extent = { im->w0, im->h0, 1 }, .mipLevels = im->levels, .arrayLayers = im->layers,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK(vkCreateImage(dev, &ici, NULL, &g->img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, g->img, &mr);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = find_mem(mr.memoryTypeBits, 0),
   };
   CHECK(vkAllocateMemory(dev, &mai, NULL, &g->mem));
   CHECK(vkBindImageMemory(dev, g->img, g->mem, 0));
   VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = g->img, .viewType = vt, .format = c->fmt,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, base_level, view_levels, 0, im->layers },
   };
   CHECK(vkCreateImageView(dev, &vci, NULL, &g->view));
   make_buffer(im->size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &g->sbuf, &g->smem);
   void *sp;
   CHECK(vkMapMemory(dev, g->smem, 0, im->size, 0, &sp));
   memcpy(sp, im->mem, im->size);
   vkUnmapMemory(dev, g->smem);
   VkImageMemoryBarrier b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = g->img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, im->levels, 0, im->layers },
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 0, NULL, 0, NULL, 1, &b);
   VkBufferImageCopy reg[MAXLV];
   for (uint32_t l = 0; l < im->levels; l++) {
      memset(&reg[l], 0, sizeof reg[l]);
      reg[l].bufferOffset = im->off[l];
      reg[l].imageSubresource = (VkImageSubresourceLayers){ VK_IMAGE_ASPECT_COLOR_BIT, l, 0, im->layers };
      reg[l].imageExtent = (VkExtent3D){ im->lv[l].w, im->lv[l].h, 1 };
   }
   vkCmdCopyBufferToImage(cmd, g->sbuf, g->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, im->levels, reg);
   b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        0, 0, NULL, 0, NULL, 1, &b);
}

static void
gtex_free(struct gtex *g)
{
   vkDestroyImageView(dev, g->view, NULL);
   vkDestroyImage(dev, g->img, NULL);
   vkFreeMemory(dev, g->mem, NULL);
   vkDestroyBuffer(dev, g->sbuf, NULL);
   vkFreeMemory(dev, g->smem, NULL);
}

/* ---- passes -------------------------------------------------------------- */

struct pass {
   const char *name;
   int   tex;        /* 0: A, 1: A' (specials), 2: B */
   bool  linear;
   float lod;
   uint32_t rt;
   float uv0, duv;
   /* -i only: n > 0 samples with the anisotropic sampler, the footprint's N
    * probes along u (n = 0: the isotropic sampler); duvy and v0 the v step and
    * origin when non-zero (else duv and uv0) */
   uint32_t n;
   float duvy, v0;
};

/* Case groups. One group runs in one CI case (each within vkgate's 1800 s
 * on SimX); together the nine class groups hold all 41 formats, every pass
 * of each unchanged. "smoke" (the default, which the suite and isa runs take)
 * is one format from each of three decode paths; "all" is the full run. */
static const struct { const char *name, *cases; } GROUPS[] = {
   { "narrow8",  " rgba8 bgra8 r8 rg8 a8 " },
   { "pack565",  " r5g6b5 b5g6r5 r5g5b5a1 b5g5r5a1 a1r5g5b5 " },
   { "pack4444", " a1b5g5r5 r4g4b4a4 b4g4r4a4 a4r4g4b4 a4b4g4r4 " },
   { "bc123",    " bc1 bc1a bc2 bc3 " },
   { "bc123s",   " bc1_srgb bc1a_srgb bc2_srgb bc3_srgb " },
   { "bc45",     " bc4 bc4sn bc5 bc5sn " },
   { "half",     " r16f rg16f rgba16f b10g11r11 e5b9g9r9 " },
   { "srgbsn",   " srgba8 sbgra8 r8sn rg8sn rgba8sn " },
   { "bptc",     " bc7 bc7_srgb bc6uf bc6sf " },
   { "smoke",    " rgba8 bc1 rgba16f " },
};

/* only: NULL (all), a group name, or a format name. */
static bool
selected(const char *only, const char *name)
{
   if (!only)
      return true;
   for (size_t g = 0; g < sizeof GROUPS / sizeof GROUPS[0]; g++) {
      if (strcmp(only, GROUPS[g].name))
         continue;
      char key[32];
      snprintf(key, sizeof key, " %s ", name);
      return strstr(GROUPS[g].cases, key) != NULL;
   }
   return !strcmp(only, name);
}

int
main(int argc, char **argv)
{
   const char *spv[4] = { "tex_fmt.vert.spv", "tex_fmt.frag.spv", "tex_fmt_arr.frag.spv",
                          "tex_fmt_imp.frag.spv" };
   int nspv = 0;
   const char *only = "smoke";
   int ns = 1;
   uint32_t RT = 64;
   bool control = false, golden = false, no_bptc = false, implicit = false;
   for (int i = 1; i < argc; i++) {
      const size_t n = strlen(argv[i]);
      if (n > 4 && !strcmp(argv[i] + n - 4, ".spv") && nspv < 4)
         spv[nspv++] = argv[i];
      else if (!strcmp(argv[i], "-n") && i + 1 < argc)
         ns = atoi(argv[++i]);
      else if (!strcmp(argv[i], "-r") && i + 1 < argc)
         RT = (uint32_t)atoi(argv[++i]);
      else if (!strcmp(argv[i], "-k"))
         control = true;
      else if (!strcmp(argv[i], "-g"))
         golden = true;
      else if (!strcmp(argv[i], "-b"))
         no_bptc = true;
      else if (!strcmp(argv[i], "-i"))
         implicit = true;
      else if (!strcmp(argv[i], "all"))
         only = NULL;
      else
         only = argv[i];
   }
   if (ns < 1)
      ns = 1;
   if (RT != 8 && RT != 16 && RT != 32 && RT != 64 && RT != 128) {
      printf("FAILED: -r takes 8, 16, 32, 64 or 128\n");
      return 1;
   }
   const bool perf = ns > 1;
   if (perf && implicit) {
      printf("FAILED: -i and -n are exclusive\n");
      return 1;
   }

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-tex_fmt", .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo inci = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
   VkInstance inst;
   CHECK(vkCreateInstance(&inci, NULL, &inst));
   uint32_t npd = 1;
   VkPhysicalDevice pd;
   CHECK(vkEnumeratePhysicalDevices(inst, &npd, &pd));
   if (npd == 0) { fprintf(stderr, "FAILED: no physical device\n"); return 1; }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s\n", props.deviceName);
   if (props.limits.subTexelPrecisionBits < 8) {
      printf("FAILED: subTexelPrecisionBits %u < 8 (the reference's weight grid)\n",
             props.limits.subTexelPrecisionBits);
      return 1;
   }

   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
   VkQueueFamilyProperties *qfp = calloc(nqf, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp);
   uint32_t qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++)
      if (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qf = i; break; }
   free(qfp);
   if (qf == UINT32_MAX) { fprintf(stderr, "FAILED: no graphics queue\n"); return 1; }
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceFeatures avail;
   vkGetPhysicalDeviceFeatures(pd, &avail);
   if (!avail.textureCompressionBC) {
      printf("FAILED: textureCompressionBC is not supported\n");
      return 1;
   }
   /* A8_UNORM and A1B5G5R5 come with VK_KHR_maintenance5. */
   uint32_t next = 0;
   vkEnumerateDeviceExtensionProperties(pd, NULL, &next, NULL);
   VkExtensionProperties *exts = calloc(next, sizeof *exts);
   vkEnumerateDeviceExtensionProperties(pd, NULL, &next, exts);
   bool m5 = false;
   for (uint32_t i = 0; i < next; i++)
      m5 = m5 || !strcmp(exts[i].extensionName, VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
   free(exts);
   const char *ext_names[1] = { VK_KHR_MAINTENANCE_5_EXTENSION_NAME };
   VkPhysicalDeviceMaintenance5FeaturesKHR m5f = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, .maintenance5 = VK_TRUE,
   };
   if (implicit && !avail.samplerAnisotropy) {
      printf("FAILED: -i needs samplerAnisotropy\n");
      return 1;
   }
   VkPhysicalDeviceFeatures feats = { .textureCompressionBC = VK_TRUE,
                                      .samplerAnisotropy = implicit ? VK_TRUE : VK_FALSE };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = m5 ? &m5f : NULL,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
      .enabledExtensionCount = m5 ? 1u : 0u, .ppEnabledExtensionNames = ext_names,
      .pEnabledFeatures = &feats,
   };
   CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, qf, 0, &queue);
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);

   /* --- render target and readback ------------------------------------- */
   VkImageCreateInfo imci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = FB_FORMAT,
      .extent = { RT_MAX, RT_MAX, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img;
   CHECK(vkCreateImage(dev, &imci, NULL, &img));
   VkMemoryRequirements imr;
   vkGetImageMemoryRequirements(dev, img, &imr);
   VkMemoryAllocateInfo imai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = imr.size, .memoryTypeIndex = find_mem(imr.memoryTypeBits, 0),
   };
   VkDeviceMemory imem;
   CHECK(vkAllocateMemory(dev, &imai, NULL, &imem));
   CHECK(vkBindImageMemory(dev, img, imem, 0));
   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = FB_FORMAT,
      .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1 },
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &ivci, NULL, &view));
   VkAttachmentDescription att = {
      .format = FB_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
   };
   VkAttachmentReference attref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1, .pColorAttachments = &attref,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sub,
   };
   VkRenderPass rp;
   CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp, .attachmentCount = 1, .pAttachments = &view,
      .width = RT_MAX, .height = RT_MAX, .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));
   const VkDeviceSize rb_bytes = (VkDeviceSize)RT_MAX * RT_MAX * 16;
   VkBuffer rb;
   VkDeviceMemory bmem;
   make_buffer(rb_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb, &bmem);

   /* --- shaders, pipelines, samplers ------------------------------------ */
   VkShaderModule vs = load_module(spv[0]);
   VkShaderModule fs2 = load_module(spv[1]);
   VkShaderModule fsa = load_module(spv[2]);
   VkShaderModule fsi = load_module(spv[3]);
   if (!vs || !fs2 || !fsa || !fsi) return 1;
   VkDescriptorSetLayoutBinding dslb = {
      .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &dslb,
   };
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
   VkPushConstantRange pcr = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32 };
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
   /* [repeat][linear] */
   VkSampler samp[2][2];
   for (int r = 0; r < 2; r++)
      for (int l = 0; l < 2; l++) {
         const VkSamplerAddressMode am = r ? VK_SAMPLER_ADDRESS_MODE_REPEAT
                                           : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
         VkSamplerCreateInfo sci = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = l ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
            .minFilter = l ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
            .mipmapMode = l ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = am, .addressModeV = am, .addressModeW = am,
            .minLod = 0.0f, .maxLod = 1.0f,
         };
         CHECK(vkCreateSampler(dev, &sci, NULL, &samp[r][l]));
      }
   /* -i, passes 4i and 5i: the repeat/linear sampler with maxAnisotropy 16 */
   VkSampler samp_aniso = VK_NULL_HANDLE;
   if (implicit) {
      VkSamplerCreateInfo sci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
         .anisotropyEnable = VK_TRUE, .maxAnisotropy = 16.0f,
         .minLod = 0.0f, .maxLod = 1.0f,
      };
      CHECK(vkCreateSampler(dev, &sci, NULL, &samp_aniso));
   }
   VkCommandPoolCreateInfo cmpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qf,
   };
   VkCommandPool cp;
   CHECK(vkCreateCommandPool(dev, &cmpci, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

   VkSpecializationMapEntry sme = { 0, 0, sizeof(int) };
   VkSpecializationInfo spi = { 1, &sme, sizeof(int), &ns };
   VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo msi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState cba = { .blendEnable = VK_FALSE, .colorWriteMask = 0xf };
   VkPipelineColorBlendStateCreateInfo cbs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &cba,
   };
   const VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
   VkPipelineDynamicStateCreateInfo dys = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn,
   };
   /* 0: 2D, 1: 2D array, 2: 2D implicit LOD (-i) */
   VkPipeline pipe[3];
   for (int k = 0; k < 3; k++) {
      VkPipelineShaderStageCreateInfo stages[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = k == 2 ? fsi : k ? fsa : fs2, .pName = "main",
           .pSpecializationInfo = &spi },
      };
      VkGraphicsPipelineCreateInfo gpci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = 2, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &msi, .pColorBlendState = &cbs, .pDynamicState = &dys,
         .layout = pl, .renderPass = rp, .subpass = 0,
      };
      CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe[k]));
   }
   VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 16 };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 16, .poolSizeCount = 1, .pPoolSizes = &dps,
   };
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));

   /* The passes. Texture A (32x32): uv = (x + 0.5) / RT, on the 1/256 grid at
    * both levels. Texture B through its view (15x11 and 7x5 from base level 1):
    * uv over [-0.105, 1.105] in steps of 5/128, off the grid -- the reference
    * takes the exact and the 8-bit fractions. Nearest passes centre one
    * fragment on each texel (or close: a 1/16 step over 15 texels). */
   const struct pass PASSES[] = {
      { "A bilinear",   0, true,  0.0f, RT, 0.5f / RT, 1.0f / RT, 0, 0.0f, 0.0f },
      { "A trilinear",  0, true,  0.5f, RT, 0.5f / RT, 1.0f / RT, 0, 0.0f, 0.0f },
      { "A' nearest",   1, false, 0.0f, 128, 0.5f / 128, 1.0f / 128, 0, 0.0f, 0.0f },
      { "B bilinear",   2, true,  0.0f, 32, -27.0f / 256, 5.0f / 128, 0, 0.0f, 0.0f },
      { "B trilinear",  2, true,  0.5f, 32, -27.0f / 256, 5.0f / 128, 0, 0.0f, 0.0f },
      { "B nearest",    2, false, 0.0f, 16, 0.5f / 16, 1.0f / 16, 0, 0.0f, 0.0f },
      { "B nearest l1", 2, false, 1.0f, 8,  0.5f / 8,  1.0f / 8, 0, 0.0f, 0.0f },
   };
   /* -i: the same LODs through implicit-LOD samples. 1i/2i: duv 1/RT is half a
    * texel of A per fragment, level -1 before the bias. 4i/5i: du/dx 1/8 (4
    * texels), dv/dy 1/32 (1 texel) -- N = 4, level 0 before the bias; the origin
    * (3/256, 5/256) and the probes (+-1/64, +-3/64) sit on the 1/256 grid. */
   const struct pass IPASSES[] = {
      { "A bilinear imp",   0, true,  0.0f, RT, 0.5f / RT, 1.0f / RT, 0, 0.0f, 0.0f },
      { "A trilinear imp",  0, true,  0.5f, RT, 0.5f / RT, 1.0f / RT, 0, 0.0f, 0.0f },
      { "A' nearest imp",   1, false, 0.0f, 128, 0.5f / 128, 1.0f / 128, 0, 0.0f, 0.0f },
      { "A aniso4 bilinear",  0, true, 0.0f, 32, 3.0f / 256, 1.0f / 8, 4, 1.0f / 32, 5.0f / 256 },
      { "A aniso4 trilinear", 0, true, 0.5f, 32, 3.0f / 256, 1.0f / 8, 4, 1.0f / 32, 5.0f / 256 },
   };
   const struct pass *passes = implicit ? IPASSES : PASSES;
   const uint32_t npass = perf ? 2u : implicit ? (uint32_t)(sizeof IPASSES / sizeof IPASSES[0])
                                               : (uint32_t)(sizeof PASSES / sizeof PASSES[0]);
   const float step = 1.0f / 512.0f;   /* perf: a sixteenth of a level-0 texel of A */

   static float got[RT_MAX * RT_MAX][4];
   unsigned failed = 0, ran = 0, skipped = 0;
   for (uint32_t ci = 0; ci < NUM_CASES; ci++) {
      const struct fcase *c = &CASES[ci];
      if (!selected(only, c->name))
         continue;
      VkFormatProperties fp;
      vkGetPhysicalDeviceFormatProperties(pd, c->fmt, &fp);
      const bool need_m5 = c->fmt == VK_FORMAT_A8_UNORM_KHR || c->fmt == VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR;
      if ((need_m5 && !m5) ||
          !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
         printf("%s: skip (the device does not advertise it as linear-filterable)\n", c->name);
         skipped++;
         continue;
      }
      ran++;
      /* -g: bit-exact to the unit's decode -- only for a format the unit decodes */
      const bool golden_c = golden && !(no_bptc && (c->bk == B_BC6 || c->bk == B_BC7));
      rng_state = 0x9e3779b9u * (ci + 1u);
      mode_next = 0;
      memset(mode_count, 0, sizeof mode_count);
      struct image ims[3];
      image_gen(c, &ims[0], 32, 32, 2, 1, false);
      /* A' is read texel by texel: its BPTC blocks restart the mode and partition
       * cycles, so every (mode, partition) pair -- 64 for each two- and
       * three-subset BC7 mode, 32 for each two-region BC6H mode -- is in it. */
      mode_next = 0;
      memset(mode_count, 0, sizeof mode_count);
      image_gen(c, &ims[1], 128, 128, 1, 1, true);
      image_gen(c, &ims[2], 30, 22, 3, 3, false);
      struct gtex gt[3];
      VkCommandBufferBeginInfo cbbi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK(vkBeginCommandBuffer(cmd, &cbbi));
      gtex_make(c, &ims[0], VK_IMAGE_VIEW_TYPE_2D, 0, 2, cmd, &gt[0]);
      gtex_make(c, &ims[1], VK_IMAGE_VIEW_TYPE_2D, 0, 1, cmd, &gt[1]);
      gtex_make(c, &ims[2], VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, 2, cmd, &gt[2]);
      CHECK(vkEndCommandBuffer(cmd));
      VkSubmitInfo usi = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
      CHECK(vkQueueSubmit(queue, 1, &usi, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));

      unsigned case_bad = 0, internal = 0;
      char worst[256] = "";
      size_t wl = 0;
      for (uint32_t pi = 0; pi < npass; pi++) {
         const struct pass *ps = &passes[pi];
         const bool arr = ps->tex == 2;
         const bool repeat = ps->tex != 2;
         const uint32_t lv0 = arr ? 1u : 0u;      /* the view's level 0 in the image */
         const uint32_t layer = arr ? 2u : 0u;
         const struct image *im = &ims[ps->tex];
         CHECK(vkResetDescriptorPool(dev, dpool, 0));
         VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl,
         };
         VkDescriptorSet dset;
         CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
         VkDescriptorImageInfo dii = {
            .sampler = ps->n ? samp_aniso : samp[repeat][ps->linear], .imageView = gt[ps->tex].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         };
         VkWriteDescriptorSet wds = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 0,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dii,
         };
         vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);
         const uint32_t rt = ps->rt;
         const float duvy = ps->duvy != 0.0f ? ps->duvy : ps->duv;
         const float v0 = ps->duvy != 0.0f ? ps->v0 : ps->uv0;
         /* -i: the bias that puts the level on ps->lod -- the footprint's level is
          * log2(major / N) texels (N = 1 isotropic), exact for powers of two */
         float lod_or_bias = ps->lod;
         if (implicit) {
            const double major = fmax((double)ps->duv * im->lv[0].w, (double)duvy * im->lv[0].h);
            lod_or_bias = ps->lod - (float)log2(major / (ps->n ? ps->n : 1u));
         }
         const float pc[8] = { ps->uv0, v0, ps->duv, duvy, step, 3.0f * step,
                               lod_or_bias, (float)layer };
         CHECK(vkBeginCommandBuffer(cmd, &cbbi));
         VkClearValue clear = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } } };
         VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp, .framebuffer = fb, .renderArea = { { 0, 0 }, { RT_MAX, RT_MAX } },
            .clearValueCount = 1, .pClearValues = &clear,
         };
         vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[implicit ? 2 : arr]);
         VkViewport vp = { 0, 0, (float)rt, (float)rt, 0.0f, 1.0f };
         VkRect2D sc = { { 0, 0 }, { rt, rt } };
         vkCmdSetViewport(cmd, 0, 1, &vp);
         vkCmdSetScissor(cmd, 0, 1, &sc);
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, NULL);
         vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, pc);
         vkCmdDraw(cmd, 3, 1, 0, 0);
         vkCmdEndRenderPass(cmd);
         VkBufferImageCopy region = {
            .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1 },
            .imageExtent = { rt, rt, 1 },
         };
         vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &region);
         CHECK(vkEndCommandBuffer(cmd));
         CHECK(vkQueueSubmit(queue, 1, &usi, VK_NULL_HANDLE));
         CHECK(vkQueueWaitIdle(queue));
         float *px;
         CHECK(vkMapMemory(dev, bmem, 0, rb_bytes, 0, (void **)&px));
         memcpy(got, px, (size_t)rt * rt * 16);
         vkUnmapMemory(dev, bmem);

         unsigned pass_bad = 0;
         double pass_worst = 0.0;
         for (uint32_t y = 0; y < rt; y++)
            for (uint32_t x = 0; x < rt; x++) {
               const float *g = got[y * rt + x];
               if (ps->linear) {
                  double lo[4] = { 0, 0, 0, 0 }, hi[4] = { 0, 0, 0, 0 }, tol[4] = { 0, 0, 0, 0 };
                  /* perf: NS samples summed; an anisotropic pass: its N probes,
                   * u + (2i + 1 - N) / 2N of the major axis (du/dx), averaged */
                  const int nsum = perf ? ns : (ps->n ? (int)ps->n : 1);
                  for (int i = 0; i < nsum; i++) {
                     const float u = ps->n ? (float)x * ps->duv + ps->uv0 +
                                                (float)(2 * i + 1 - (int)ps->n) * ps->duv / (float)(2 * ps->n)
                                           : (float)x * ps->duv + ps->uv0 + (float)i * step;
                     const float v = ps->n ? (float)y * duvy + v0
                                           : (float)y * ps->duv + ps->uv0 + (float)i * 3.0f * step;
                     double l1[4], h1[4], t1[4];
                     ref_filtered(c, im, lv0, layer, u, v, ps->lod > 0.0f, repeat,
                                  control ? 1 : 0, l1, h1, t1);
                     for (int ch = 0; ch < 4; ch++) {
                        lo[ch] += l1[ch]; hi[ch] += h1[ch]; tol[ch] += t1[ch];
                     }
                  }
                  if (ps->n)
                     for (int ch = 0; ch < 4; ch++) {
                        lo[ch] /= ps->n; hi[ch] /= ps->n; tol[ch] /= ps->n;
                     }
                  for (int ch = 0; ch < 4; ch++) {
                     const double e = g[ch] < lo[ch] ? lo[ch] - g[ch] : (g[ch] > hi[ch] ? g[ch] - hi[ch] : 0.0);
                     if (e / tol[ch] > pass_worst || isnan(g[ch]))
                        pass_worst = isnan(g[ch]) ? INFINITY : e / tol[ch];
                     if (!(e <= tol[ch])) {
                        if (pass_bad++ < 3)
                           printf("  %s %s (%u,%u) channel %d: %.9g, expected [%.9g, %.9g] +- %.3g\n",
                                  c->name, ps->name, x, y, ch, g[ch], lo[ch], hi[ch], tol[ch]);
                     }
                  }
               } else {
                  const struct level *lv = &im->lv[lv0 + (uint32_t)ps->lod];
                  const float u = (float)x * ps->duv + ps->uv0, v = (float)y * ps->duv + ps->uv0;
                  const int tx = wrap_i((int)floor((double)u * lv->w) + (control ? 1 : 0), (int)lv->w, repeat);
                  const int ty = wrap_i((int)floor((double)v * lv->h), (int)lv->h, repeat);
                  const struct tv *t = texel_at(im, lv0 + (uint32_t)ps->lod, layer, tx, ty);
                  for (int ch = 0; ch < 4; ch++) {
                     const double ex = t->ex[ch];
                     bool ok;
                     double e = 0.0;
                     if (isnan(ex) || isinf(ex)) {
                        ok = isnan(ex) ? isnan(g[ch]) : (double)g[ch] == ex;
                     } else {
                        const double tol = t->rp[ch] + 1e-6 * fabs(ex) + 1e-7;
                        e = fabs((double)g[ch] - ex) / tol;
                        ok = e <= 1.0;
                     }
                     /* the golden working value: bit for bit */
                     double gv;
                     if (c->cls == NARROW) {
                        gv = t->gd[ch] / 255.0;
                        if (golden_c) {
                           const double k = (double)g[ch] * 255.0;
                           ok = ok && fabs(k - nearbyint(k)) < 1e-3 && (uint32_t)nearbyint(k) == t->gd[ch];
                        }
                     } else {
                        gv = half_value((uint16_t)t->gd[ch]);
                        if (golden_c)
                           ok = ok && (isnan(gv) ? isnan(g[ch]) : (double)g[ch] == gv);
                     }
                     /* the a priori bound covers the golden value (self-check) */
                     if (isfinite(ex) && fabs(gv - ex) > t->rp[ch] + 1e-9 * fabs(ex) + 1e-12) {
                        if (internal++ < 3)
                           printf("  %s INTERNAL: golden %.9g vs exact %.9g beyond R %.3g (texel %d,%d ch %d)\n",
                                  c->name, gv, ex, t->rp[ch], tx, ty, ch);
                     }
                     if (e > pass_worst)
                        pass_worst = e;
                     if (!ok) {
                        if (pass_bad++ < 3)
                           printf("  %s %s (%u,%u) texel (%d,%d) channel %d: %.9g, expected %.9g"
                                  " (golden %.9g, R %.3g)\n", c->name, ps->name, x, y, tx, ty, ch,
                                  g[ch], ex, gv, t->rp[ch]);
                     }
                  }
               }
            }
         case_bad += pass_bad;
         wl += (size_t)snprintf(worst + wl, sizeof worst - wl, " %s%.2f", pi ? "/" : "", pass_worst);
      }
      printf("%s: %s (%u channel(s) outside the bounds, %u internal; worst of the bound per pass:%s)\n",
             c->name, (case_bad || internal) ? "FAIL" : "pass", case_bad, internal, worst);
      if (case_bad || internal)
         failed++;
      for (int k = 0; k < 3; k++) {
         gtex_free(&gt[k]);
         image_free(&ims[k]);
      }
   }

   for (int k = 0; k < 3; k++)
      vkDestroyPipeline(dev, pipe[k], NULL);
   if (samp_aniso)
      vkDestroySampler(dev, samp_aniso, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyCommandPool(dev, cp, NULL);
   for (int r = 0; r < 2; r++)
      for (int l = 0; l < 2; l++)
         vkDestroySampler(dev, samp[r][l], NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyDescriptorSetLayout(dev, dsl, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, fs2, NULL);
   vkDestroyShaderModule(dev, fsa, NULL);
   vkDestroyShaderModule(dev, fsi, NULL);
   vkDestroyFramebuffer(dev, fb, NULL);
   vkDestroyRenderPass(dev, rp, NULL);
   vkFreeMemory(dev, bmem, NULL);
   vkDestroyBuffer(dev, rb, NULL);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, imem, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);

   if (!ran && skipped) {
      printf("PASSED (no format checked: %u skipped as unsupported)\n", skipped);
      return 0;
   }
   if (!ran) {
      printf("FAILED (no case named %s)\n", only ? only : "");
      return 1;
   }
   if (failed) {
      printf("FAILED (%u of %u case(s); %u skipped)\n", failed, ran, skipped);
      return 1;
   }
   printf("PASSED (%u format(s) within their bounds%s, NS=%d, %u skipped as unsupported)\n", ran,
          golden ? " and bit-exact to the golden decode" : "", ns, skipped);
   return 0;
}
