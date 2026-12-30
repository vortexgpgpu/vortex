/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Bindless textureLod in a compute shader: the samples descriptor-mode TEX
 * (VX_ISA_EXT_TEX_DESC) serves on the TEX unit, naming each texture by the
 * address of its resident descriptor. Runs on any device: without the
 * extension (or with VORTEXPIPE_NO_TEX_DESC) the software sampler serves them.
 *
 * Textures: 32 sampler2D (binding 0), five formats in turn -- R8G8B8A8_UNORM
 * (the narrow class), R8G8B8A8_SRGB and R16G16B16A16_SFLOAT (wide, four
 * channels), R16G16_SFLOAT (wide, two), BC1_RGB_UNORM (a block format) -- in
 * three shapes, 16x16, 24x12 and 32x8 (NPOT), three levels each, REPEAT on the
 * square ones and CLAMP_TO_EDGE on the others; and two 2D-array views (binding
 * 1: RGBA8 and RGBA16F, 8x8, two levels, three layers); and four D32_SFLOAT
 * sampler2DShadow (binding 4, 16x16, one level, CLAMP_TO_EDGE, linear), each
 * with its own compare op (LESS, GREATER, NEVER, ALWAYS). Every texture holds
 * its own texels, so a sample of the wrong texture -- a descriptor-cache hit on
 * another handle, a stale or evicted slot, a trip that samples another trip's
 * handle -- lands far outside the bounds below.
 *
 * Cases (each a dispatch of N invocations, 16 per workgroup -- the suite device's
 * 4 warps of 4 threads):
 *   h1     one handle per 32 invocations (one per warp at any warp width)
 *   h2     two handles per warp: index by lane parity
 *   h4     four: index by lane & 3
 *   h32    up to 32 distinct handles per warp (32 at 32 threads per warp)
 *   nest   nested divergence: the handle loop in divergent branches and in a
 *          loop of per-lane trip count
 *   array  2D-array views, per-lane texture and layer
 *   uni    a dynamically uniform index (no nonuniformEXT)
 *   uniloop a dynamically uniform index that changes on every trip of a loop
 *          (uniform, non-constant trip count), each trip also sampling a
 *          loop-invariant index: a compiler that moves the changing index's
 *          descriptor work out of the loop samples one texture every trip
 *   rewrite update-after-bind: the descriptors are rewritten between
 *          submissions of the same command buffer (three permutations of the
 *          32 bindings), so each submission's resident descriptors land where
 *          the last one's were -- a descriptor cache that keeps a slot across
 *          launches samples the old texture
 *   rewrite4 the same with 4 handles (fewer than the cache's slots): the
 *          rewrite case touches all 32, so an LRU cache evicts every slot of
 *          the last submission before it reuses one and a missing invalidation
 *          goes unseen; with 4 the slots stay resident across the submissions
 *   alias  lanes alternate bindings k and k+16, whose descriptors differ only
 *          above handle bit 6, so a cache that compares fewer tag bits hits
 *          on the other texture
 *   lvl    views that start at level 1 or 2 (and two 20x12 textures at level
 *          2), so descriptor bases sit at 0, 16, 32 and 48 bytes past a
 *          64-byte boundary: the sub-line part of the base reaches every tap
 *   shadow depth compare: four handles per warp (lane & 3), each a depth
 *          texture with a different compare op, so a slot that loses its
 *          own op -- or takes another slot's -- fails; 4-tap PCF at LOD 0
 *          against the bilinear weights of the per-tap compare results
 *
 * LODs sit on quarter steps (exact level weights) and coordinates at k/1024,
 * which is on the 8-bit subtexel grid of the square textures' levels but not of
 * every NPOT level (6 or 3 texels); so the reference -- the weighted average of
 * the exact texel values with the weights Vulkan defines, two levels blended by
 * the LOD fraction -- allows, as Vulkan does (subTexelPrecisionBits = 8), the
 * exact weight fractions or the 8-bit ones (truncated or rounded): a channel
 * passes when it is within the bound of any of the three. Allowed error per
 * channel, the TEX unit's precision
 * classes (as tests/vulkan/tex_fmt states them): narrow 2/255 (one 8-bit lerp
 * rounding per bilinear sample, one truncating level blend), plus 0.72/255 for
 * a BC1 endpoint (bit replication); wide 2^-10 of the largest tap plus 2^-24.
 *
 *   tex_desc <comp.spv> [case] [-k]
 *   -k  known-bad control: the reference reads the next texture of the array,
 *       so every case must FAIL
 */

#include <vulkan/vulkan.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
   printf("FAILED: %s -> VkResult %d\n", #x, (int)_r); exit(1); } } while (0)

#define NTEX 32u
#define NARR 2u
#define LAYERS 3u
#define N 2048u
#define NX 2u            /* the lvl case's 20x12 textures */
#define NALL (NTEX + NARR + NX)
#define NSH 4u           /* the shadow case's depth textures */
#define SHW 16u

enum { F_RGBA8, F_SRGB, F_RGBA16F, F_RG16F, F_BC1, F_COUNT };
static const VkFormat vkfmt[F_COUNT] = {
   VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R16G16B16A16_SFLOAT,
   VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_BC1_RGB_UNORM_BLOCK };

typedef struct {
   uint32_t fmt, w, h, levels, layers;
   bool repeat;
   float *texel;          /* decoded: [layer][level] planes of w_l*h_l RGBA floats */
   size_t lvoff[4];       /* float offsets of each level within a layer */
   size_t layer_floats;
   uint8_t *raw;          /* the bytes uploaded: [layer][level] */
   size_t raw_lvoff[4], raw_layer_bytes;
} Tex;

static uint32_t rs = 0x2545f491u;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static float half_to_float(uint16_t h) {
   const uint32_t s = h >> 15, e = (h >> 10) & 31u, m = h & 1023u;
   float v = e ? ldexpf((float)(m | 1024u), (int)e - 25) : ldexpf((float)m, -24);
   return s ? -v : v;
}
static float srgb_to_linear(float c) {
   return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
}

static uint32_t lw(const Tex *t, uint32_t l) { return t->w >> l ? t->w >> l : 1u; }
static uint32_t lh(const Tex *t, uint32_t l) { return t->h >> l ? t->h >> l : 1u; }

/* Build a texture's bytes and its decoded texels; `seed` makes it unique. */
static void make_tex(Tex *t, uint32_t fmt, uint32_t w, uint32_t h, uint32_t levels, uint32_t layers,
                     bool repeat, uint32_t seed) {
   memset(t, 0, sizeof *t);
   t->fmt = fmt; t->w = w; t->h = h; t->levels = levels; t->layers = layers; t->repeat = repeat;
   size_t fo = 0, ro = 0;
   for (uint32_t l = 0; l < levels; l++) {
      const uint32_t W = lw(t, l), H = lh(t, l);
      t->lvoff[l] = fo; fo += (size_t)W * H * 4;
      t->raw_lvoff[l] = ro;
      ro += fmt == F_BC1 ? (size_t)((W + 3) / 4) * ((H + 3) / 4) * 8
          : (size_t)W * H * (fmt == F_RGBA16F ? 8 : 4);
   }
   t->layer_floats = fo; t->raw_layer_bytes = ro;
   t->texel = calloc(fo * layers, sizeof(float));
   t->raw = calloc(ro * layers, 1);
   rs = 0x9e3779b9u * (seed + 1);
   for (uint32_t z = 0; z < layers; z++) {
      for (uint32_t l = 0; l < levels; l++) {
         const uint32_t W = lw(t, l), H = lh(t, l);
         float *d = t->texel + z * fo + t->lvoff[l];
         uint8_t *r = t->raw + z * ro + t->raw_lvoff[l];
         if (fmt == F_BC1) {
            const uint32_t bw = (W + 3) / 4, bh = (H + 3) / 4;
            for (uint32_t by = 0; by < bh; by++) for (uint32_t bx = 0; bx < bw; bx++) {
               uint16_t c0 = (uint16_t)rnd(), c1 = (uint16_t)rnd();
               if (c0 == c1) c0 ^= 0x0841;
               if (c0 < c1) { uint16_t s = c0; c0 = c1; c1 = s; }
               const uint32_t idx = rnd() & 0x55555555u;   /* every index 0 or 1: an endpoint */
               uint8_t *b = r + (by * bw + bx) * 8;
               memcpy(b, &c0, 2); memcpy(b + 2, &c1, 2); memcpy(b + 4, &idx, 4);
               for (uint32_t k = 0; k < 16; k++) {
                  const uint32_t x = bx * 4 + k % 4, y = by * 4 + k / 4;
                  if (x >= W || y >= H) continue;
                  const uint16_t c = ((idx >> (2 * k)) & 1u) ? c1 : c0;
                  float *o = d + ((size_t)y * W + x) * 4;
                  o[0] = (float)(c >> 11) / 31.0f; o[1] = (float)((c >> 5) & 63u) / 63.0f;
                  o[2] = (float)(c & 31u) / 31.0f; o[3] = 1.0f;
               }
            }
            continue;
         }
         for (uint32_t k = 0; k < W * H; k++) {
            float *o = d + (size_t)k * 4;
            if (fmt == F_RGBA16F || fmt == F_RG16F) {
               uint16_t hv[4];
               for (int c = 0; c < 4; c++) {
                  /* positive halves in [2^-6, 4): distinct, finite, normal */
                  hv[c] = (uint16_t)(((9u + rnd() % 8u) << 10) | (rnd() & 1023u));
               }
               if (fmt == F_RGBA16F) {
                  memcpy(r + (size_t)k * 8, hv, 8);
                  for (int c = 0; c < 4; c++) o[c] = half_to_float(hv[c]);
               } else {
                  memcpy(r + (size_t)k * 4, hv, 4);
                  o[0] = half_to_float(hv[0]); o[1] = half_to_float(hv[1]); o[2] = 0; o[3] = 1;
               }
            } else {
               uint8_t b[4];
               for (int c = 0; c < 4; c++) b[c] = (uint8_t)rnd();
               memcpy(r + (size_t)k * 4, b, 4);
               for (int c = 0; c < 4; c++) {
                  const float v = b[c] / 255.0f;
                  o[c] = (fmt == F_SRGB && c < 3) ? srgb_to_linear(v) : v;
               }
            }
         }
      }
   }
}

static bool is_wide(uint32_t f) { return f == F_SRGB || f == F_RGBA16F || f == F_RG16F; }

/* The weight fraction as the reference takes it: exact, or on the 8-bit
 * subtexel grid (truncated or rounded). */
static int wmode;
static double qfrac(double f) {
   return wmode == 1 ? floor(f * 256.0) / 256.0 : wmode == 2 ? floor(f * 256.0 + 0.5) / 256.0 : f;
}

/* One level's bilinear sample of layer z: value and largest tap magnitude. */
static void bilinear(const Tex *t, uint32_t z, uint32_t l, float u, float v, double out[4], double *maxtap) {
   const uint32_t W = lw(t, l), H = lh(t, l);
   const double x = (double)u * W - 0.5, y = (double)v * H - 0.5;
   const double fx = floor(x), fy = floor(y);
   const double a = qfrac(x - fx), b = qfrac(y - fy);
   const float *d = t->texel + z * t->layer_floats + t->lvoff[l];
   for (int c = 0; c < 4; c++) out[c] = 0;
   for (int j = 0; j < 4; j++) {
      long xi = (long)fx + (j & 1), yi = (long)fy + (j >> 1);
      if (t->repeat) { xi = ((xi % (long)W) + W) % W; yi = ((yi % (long)H) + H) % H; }
      else { xi = xi < 0 ? 0 : xi >= (long)W ? (long)W - 1 : xi; yi = yi < 0 ? 0 : yi >= (long)H ? (long)H - 1 : yi; }
      const double wgt = ((j & 1) ? a : 1 - a) * ((j >> 1) ? b : 1 - b);
      const float *p = d + ((size_t)yi * W + xi) * 4;
      for (int c = 0; c < 4; c++) {
         out[c] += wgt * p[c];
         if (fabs(p[c]) > *maxtap) *maxtap = fabs(p[c]);
      }
   }
}

/* textureLod reference and its per-channel bound (accumulated into ref/tol). */
static void sample_ref(const Tex *t, uint32_t z, float u, float v, float lod, double scale,
                       double ref[4], double tol[4]) {
   if (lod < 0) lod = 0;
   if (lod > (float)(t->levels - 1)) lod = (float)(t->levels - 1);
   const uint32_t l0 = (uint32_t)floorf(lod);
   const double f = lod - (float)l0;
   double s0[4], s1[4] = { 0, 0, 0, 0 }, mt = 0;
   bilinear(t, z, l0, u, v, s0, &mt);
   if (f > 0 && l0 + 1 < t->levels) bilinear(t, z, l0 + 1, u, v, s1, &mt);
   for (int c = 0; c < 4; c++) {
      const double val = (f > 0 && l0 + 1 < t->levels) ? (1 - f) * s0[c] + f * s1[c] : s0[c];
      ref[c] += scale * val;
      const double e = is_wide(t->fmt) ? ldexp(mt, -10) + ldexp(1.0, -24)
                     : (2.0 + (t->fmt == F_BC1 ? 0.72 : 0.0)) / 255.0;
      tol[c] += fabs(scale) * e;
   }
}

/* shadow: D32_SFLOAT texels (multiples of 2^-12, never equal to a reference)
 * and each texture's compare op */
static float shtx[NSH][SHW * SHW];
static const VkCompareOp shop[NSH] = { VK_COMPARE_OP_LESS, VK_COMPARE_OP_GREATER,
                                       VK_COMPARE_OP_NEVER, VK_COMPARE_OP_ALWAYS };
static double cmp_pass(VkCompareOp op, double ref, double d) {
   switch (op) {
   case VK_COMPARE_OP_LESS:    return ref < d;
   case VK_COMPARE_OP_GREATER: return ref > d;
   case VK_COMPARE_OP_ALWAYS:  return 1;
   default:                    return 0;
   }
}
/* textureLod(sampler2DShadow, (u, v, ref), 0): the bilinear weights (qfrac)
 * of the four taps' compare results, CLAMP_TO_EDGE */
static double shadow_ref(uint32_t t, float u, float v, float ref) {
   const double x = (double)u * SHW - 0.5, y = (double)v * SHW - 0.5;
   const double fx = floor(x), fy = floor(y), a = qfrac(x - fx), b = qfrac(y - fy);
   double r = 0;
   for (int j = 0; j < 4; j++) {
      long xi = (long)fx + (j & 1), yi = (long)fy + (j >> 1);
      xi = xi < 0 ? 0 : xi >= (long)SHW ? (long)SHW - 1 : xi;
      yi = yi < 0 ? 0 : yi >= (long)SHW ? (long)SHW - 1 : yi;
      r += ((j & 1) ? a : 1 - a) * ((j >> 1) ? b : 1 - b) * cmp_pass(shop[t], ref, shtx[t][yi * SHW + xi]);
   }
   return r;
}

static VkPhysicalDeviceMemoryProperties mp;
static uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want) {
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
   printf("FAILED: no memory type\n"); exit(1);
}

typedef struct { VkImage img; VkImageView view, lv[3]; VkDeviceMemory mem; } GpuTex;

int main(int argc, char **argv) {
   if (argc < 2) { printf("usage: tex_desc <comp.spv> [case] [-k]\n"); return 1; }
   const char *only = NULL; bool ctl = false;
   for (int a = 2; a < argc; a++) {
      if (!strcmp(argv[a], "-k")) ctl = true; else only = argv[a];
   }

   VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
   VkInstance inst; CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t npd = 1; VkPhysicalDevice pd;
   CHECK(vkEnumeratePhysicalDevices(inst, &npd, &pd));
   if (!npd) { printf("FAILED: no physical device\n"); return 1; }
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);
   VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s\n", props.deviceName);
   VkPhysicalDeviceVulkan12Features have12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
   VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &have12 };
   vkGetPhysicalDeviceFeatures2(pd, &f2);
   if (!have12.shaderSampledImageArrayNonUniformIndexing || !f2.features.shaderSampledImageArrayDynamicIndexing ||
       !f2.features.textureCompressionBC) {
      printf("FAILED: sampled-image array indexing or BC textures unsupported\n"); return 1;
   }
   const bool uab = have12.descriptorBindingSampledImageUpdateAfterBind;
   float prio = 1;
   VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio };
   VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .shaderSampledImageArrayNonUniformIndexing = VK_TRUE, .descriptorBindingSampledImageUpdateAfterBind = uab };
   VkPhysicalDeviceFeatures feats = { .shaderSampledImageArrayDynamicIndexing = VK_TRUE, .textureCompressionBC = VK_TRUE };
   VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f12, .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci, .pEnabledFeatures = &feats };
   VkDevice dev; CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

   /* textures */
   static Tex tx[NALL], tlv[NTEX];
   static const uint32_t shp[3][2] = { { 16, 16 }, { 24, 12 }, { 32, 8 } };
   for (uint32_t t = 0; t < NTEX; t++)
      make_tex(&tx[t], t % F_COUNT, shp[t % 3][0], shp[t % 3][1], 3, 1, t % 3 == 0, t);
   make_tex(&tx[NTEX], F_RGBA8, 8, 8, 2, LAYERS, true, 100);
   make_tex(&tx[NTEX + 1], F_RGBA16F, 8, 8, 2, LAYERS, false, 101);
   make_tex(&tx[NTEX + NARR], F_RGBA8, 20, 12, 3, 1, false, 200);
   make_tex(&tx[NTEX + NARR + 1], F_RG16F, 20, 12, 3, 1, true, 201);

   rs = 0x5eed5eedu;
   for (uint32_t t = 0; t < NSH; t++)
      for (uint32_t k = 0; k < SHW * SHW; k++) shtx[t][k] = (float)(rnd() % 4096u) / 4096.0f;

   size_t stg_bytes = 0, stg_off[NALL];
   for (uint32_t t = 0; t < NALL; t++) { stg_off[t] = stg_bytes; stg_bytes += tx[t].raw_layer_bytes * tx[t].layers; }
   const size_t stg_sh = stg_bytes;
   stg_bytes += sizeof shtx;
   const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = stg_bytes, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
   VkBuffer stg; CHECK(vkCreateBuffer(dev, &bci, NULL, &stg));
   VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, stg, &mr);
   VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = find_mem(mr.memoryTypeBits, hv) };
   VkDeviceMemory stgm; CHECK(vkAllocateMemory(dev, &mai, NULL, &stgm)); CHECK(vkBindBufferMemory(dev, stg, stgm, 0));
   uint8_t *sp; CHECK(vkMapMemory(dev, stgm, 0, VK_WHOLE_SIZE, 0, (void **)&sp));
   for (uint32_t t = 0; t < NALL; t++) memcpy(sp + stg_off[t], tx[t].raw, tx[t].raw_layer_bytes * tx[t].layers);
   memcpy(sp + stg_sh, shtx, sizeof shtx);
   vkUnmapMemory(dev, stgm);

   GpuTex gt[NALL];
   for (uint32_t t = 0; t < NALL; t++) {
      const bool arr = t >= NTEX && t < NTEX + NARR;
      VkImageCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = vkfmt[tx[t].fmt],
         .extent = { tx[t].w, tx[t].h, 1 }, .mipLevels = tx[t].levels, .arrayLayers = tx[t].layers, .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT };
      CHECK(vkCreateImage(dev, &ci, NULL, &gt[t].img));
      vkGetImageMemoryRequirements(dev, gt[t].img, &mr);
      VkMemoryAllocateInfo ia = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = find_mem(mr.memoryTypeBits, 0) };
      CHECK(vkAllocateMemory(dev, &ia, NULL, &gt[t].mem)); CHECK(vkBindImageMemory(dev, gt[t].img, gt[t].mem, 0));
      VkImageViewCreateInfo vci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = gt[t].img,
         .viewType = arr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, .format = vkfmt[tx[t].fmt],
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, tx[t].levels, 0, tx[t].layers } };
      CHECK(vkCreateImageView(dev, &vci, NULL, &gt[t].view));
      for (uint32_t b = 1; !arr && b < tx[t].levels; b++) {
         vci.subresourceRange.baseMipLevel = b; vci.subresourceRange.levelCount = tx[t].levels - b;
         CHECK(vkCreateImageView(dev, &vci, NULL, &gt[t].lv[b]));
      }
   }
   GpuTex gs[NSH];
   for (uint32_t t = 0; t < NSH; t++) {
      VkImageCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_D32_SFLOAT,
         .extent = { SHW, SHW, 1 }, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT };
      CHECK(vkCreateImage(dev, &ci, NULL, &gs[t].img));
      vkGetImageMemoryRequirements(dev, gs[t].img, &mr);
      VkMemoryAllocateInfo ia = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = find_mem(mr.memoryTypeBits, 0) };
      CHECK(vkAllocateMemory(dev, &ia, NULL, &gs[t].mem)); CHECK(vkBindImageMemory(dev, gs[t].img, gs[t].mem, 0));
      VkImageViewCreateInfo vci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = gs[t].img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_D32_SFLOAT, .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 } };
      CHECK(vkCreateImageView(dev, &vci, NULL, &gs[t].view));
   }
   /* lvl: binding slot k samples texture lvt(k) from level lvb(k); tlv[k] is
    * that view's reference (its level 0 = the texture's level lvb(k)) */
#define LVT(k) ((k) < NX ? NTEX + NARR + (k) : (k))
#define LVB(k) ((k) < NX || !((k) & 1u) ? 2u : 1u)
   for (uint32_t k = 0; k < NTEX; k++) {
      const Tex *t = &tx[LVT(k)]; const uint32_t b = LVB(k);
      tlv[k] = *t; tlv[k].w = lw(t, b); tlv[k].h = lh(t, b); tlv[k].levels = t->levels - b;
      for (uint32_t l = 0; l < tlv[k].levels; l++) tlv[k].lvoff[l] = t->lvoff[l + b];
   }

   VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
   VkCommandPool cp; CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .commandBufferCount = 1 };
   VkCommandBuffer cb; CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
   VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
   CHECK(vkBeginCommandBuffer(cb, &bi));
   for (uint32_t t = 0; t < NALL; t++) {
      VkImageMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .image = gt[t].img,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, tx[t].levels, 0, tx[t].layers } };
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
      VkBufferImageCopy reg[4 * LAYERS]; uint32_t nr = 0;
      for (uint32_t z = 0; z < tx[t].layers; z++)
         for (uint32_t l = 0; l < tx[t].levels; l++)
            reg[nr++] = (VkBufferImageCopy){ .bufferOffset = stg_off[t] + z * tx[t].raw_layer_bytes + tx[t].raw_lvoff[l],
               .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, l, z, 1 }, .imageExtent = { lw(&tx[t], l), lh(&tx[t], l), 1 } };
      vkCmdCopyBufferToImage(cb, stg, gt[t].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, nr, reg);
      b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
   }
   for (uint32_t t = 0; t < NSH; t++) {
      VkImageMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .image = gs[t].img,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 } };
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
      VkBufferImageCopy reg = { .bufferOffset = stg_sh + t * sizeof shtx[0],
         .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 }, .imageExtent = { SHW, SHW, 1 } };
      vkCmdCopyBufferToImage(cb, stg, gs[t].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
      b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
   }
   CHECK(vkEndCommandBuffer(cb));
   CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(q));

   /* buffers: results, parameters */
   VkBuffer ob, pb; VkDeviceMemory om, pm;
   bci.size = (VkDeviceSize)N * 16; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &ob)); vkGetBufferMemoryRequirements(dev, ob, &mr);
   mai.allocationSize = mr.size; mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, hv);
   CHECK(vkAllocateMemory(dev, &mai, NULL, &om)); CHECK(vkBindBufferMemory(dev, ob, om, 0));
   CHECK(vkCreateBuffer(dev, &bci, NULL, &pb)); vkGetBufferMemoryRequirements(dev, pb, &mr);
   mai.allocationSize = mr.size; mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, hv);
   CHECK(vkAllocateMemory(dev, &mai, NULL, &pm)); CHECK(vkBindBufferMemory(dev, pb, pm, 0));
   float *of; uint32_t *pp;
   CHECK(vkMapMemory(dev, om, 0, VK_WHOLE_SIZE, 0, (void **)&of));
   CHECK(vkMapMemory(dev, pm, 0, VK_WHOLE_SIZE, 0, (void **)&pp));

   /* pipeline */
   FILE *f = fopen(argv[1], "rb");
   if (!f) { printf("FAILED: cannot open %s\n", argv[1]); return 1; }
   fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
   uint32_t *code = malloc(sz);
   if (fread(code, 1, sz, f) != (size_t)sz) { printf("FAILED: read %s\n", argv[1]); return 1; }
   fclose(f);
   VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code };
   VkShaderModule sm; CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
   VkDescriptorSetLayoutBinding lb[5] = {
      { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NTEX, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NARR, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NSH, VK_SHADER_STAGE_COMPUTE_BIT, NULL } };
   const VkDescriptorBindingFlags bfl[5] = { uab ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0, 0, 0, 0, 0 };
   VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 5, .pBindingFlags = bfl };
   VkDescriptorSetLayoutCreateInfo dlci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = &bfci,
      .flags = uab ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0, .bindingCount = 5, .pBindings = lb };
   VkDescriptorSetLayout dsl; CHECK(vkCreateDescriptorSetLayout(dev, &dlci, NULL, &dsl));
   VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 12 };
   VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
   VkPipelineLayout pl; CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
   VkComputePipelineCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
      .layout = pl };
   VkPipeline pipe; CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe));
   VkSamplerCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT, .maxLod = 16 };
   VkSampler smp_rep, smp_clamp; CHECK(vkCreateSampler(dev, &sci, NULL, &smp_rep));
   sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
   CHECK(vkCreateSampler(dev, &sci, NULL, &smp_clamp));
   VkSampler smp_sh[NSH];
   sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST; sci.maxLod = 0; sci.compareEnable = VK_TRUE;
   for (uint32_t t = 0; t < NSH; t++) { sci.compareOp = shop[t]; CHECK(vkCreateSampler(dev, &sci, NULL, &smp_sh[t])); }
   VkDescriptorPoolSize ps[2] = { { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NTEX + NARR + NSH }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 } };
   VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = uab ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = ps };
   VkDescriptorPool dp; CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
   VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl };
   VkDescriptorSet ds; CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

   /* binding 0 slot k holds texture perm[k] */
   uint32_t perm[NTEX];
   VkDescriptorImageInfo dii[NTEX + NARR + NSH];
   VkDescriptorBufferInfo dbo = { ob, 0, VK_WHOLE_SIZE }, dbp = { pb, 0, VK_WHOLE_SIZE };
#define WRITE_TEX() do { \
      for (uint32_t k = 0; k < NTEX; k++) \
         dii[k] = (VkDescriptorImageInfo){ tx[perm[k]].repeat ? smp_rep : smp_clamp, gt[perm[k]].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }; \
      VkWriteDescriptorSet w0 = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = NTEX, \
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = dii }; \
      vkUpdateDescriptorSets(dev, 1, &w0, 0, NULL); } while (0)
   for (uint32_t k = 0; k < NTEX; k++) perm[k] = k;
   WRITE_TEX();
   for (uint32_t k = 0; k < NARR; k++)
      dii[NTEX + k] = (VkDescriptorImageInfo){ tx[NTEX + k].repeat ? smp_rep : smp_clamp, gt[NTEX + k].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   for (uint32_t t = 0; t < NSH; t++)
      dii[NTEX + NARR + t] = (VkDescriptorImageInfo){ smp_sh[t], gs[t].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkWriteDescriptorSet wd[4] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 1, .descriptorCount = NARR,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = dii + NTEX },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 2, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbo },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 3, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbp },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 4, .descriptorCount = NSH,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = dii + NTEX + NARR } };
   vkUpdateDescriptorSets(dev, 4, wd, 0, NULL);

   static const char *names[] = { "h1", "h2", "h4", "h32", "nest", "array", "uni", "rewrite", "rewrite4", "alias", "lvl", "shadow", "uniloop" };
   const uint32_t ncase = sizeof names / sizeof names[0];
   uint32_t failed = 0, ran = 0;
   for (uint32_t cs = 0; cs < ncase; cs++) {
      if (only && strcmp(only, names[cs])) continue;
      ran++;
      const uint32_t mode = cs == 12 ? 5u : cs == 11 ? 4u : cs <= 3 || cs >= 7 ? 0u : cs == 4 ? 1u : cs == 5 ? 2u : 3u;
      /* uniloop's three trips from base 15 (textures 28, 9, 22) change shape,
       * format, wrap and sampler on every trip */
      const uint32_t base = cs == 12 ? 15u : 7u;
      rs = 0xabcdu + cs * 7919u;
      for (uint32_t i = 0; i < N; i++) {
         const uint32_t g = i / 32u;
         uint32_t idx;
         switch (cs) {
         case 0:  idx = (g * 5u) % NTEX; break;
         case 1:  idx = (g * 5u + (i & 1u) * 7u) % NTEX; break;
         case 2:  idx = (g * 5u + (i & 3u) * 9u) % NTEX; break;
         case 3:  idx = (i * 13u + g) % NTEX; break;
         case 5:  idx = rnd() % (NARR * LAYERS); break;
         case 7:  idx = (g * 3u + (i & 3u) * 9u) % NTEX; break;
         case 8:  idx = ((i & 3u) * 9u) % NTEX; break;
         case 9:  idx = (g * 5u + (i & 1u) * 16u) % NTEX; break;
         case 10: idx = (g * 7u + (i & 3u) * 8u) % NTEX; break;
         case 11: idx = (g + (i & 3u)) % NSH; break;
         default: idx = rnd() % NTEX; break;
         }
         pp[i * 4 + 0] = idx;
         pp[i * 4 + 1] = rnd() % 1024u;
         pp[i * 4 + 2] = rnd() % 1024u;
         pp[i * 4 + 3] = cs == 11 ? rnd() % 1024u   /* shadow: the reference */
                                  : rnd() % 11u;   /* LOD 0 .. 2.5 in quarter steps */
      }
      const bool rw = cs == 7 || cs == 8;
      const uint32_t subs = rw ? 3u : 1u;
      const Tex *rt = cs == 10 ? tlv : tx;
      uint32_t bad = 0; double worst = 0;
      for (uint32_t s = 0; s < subs; s++) {
         if (rw) {
            /* rewrite the bindings: slot k -> texture (k * (2s+1) + s) mod 32 */
            for (uint32_t k = 0; k < NTEX; k++) perm[k] = (k * (2u * s + 1u) + s) % NTEX;
            WRITE_TEX();
         } else if (cs == 10) {
            for (uint32_t k = 0; k < NTEX; k++) {
               perm[k] = k;
               dii[k] = (VkDescriptorImageInfo){ tlv[k].repeat ? smp_rep : smp_clamp, gt[LVT(k)].lv[LVB(k)], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            }
            VkWriteDescriptorSet w0 = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = NTEX,
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = dii };
            vkUpdateDescriptorSets(dev, 1, &w0, 0, NULL);
         }
         if (s == 0 || !uab) {
            CHECK(vkResetCommandBuffer(cb, 0));
            CHECK(vkBeginCommandBuffer(cb, &bi));
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
            const uint32_t pc[3] = { N, mode, base };
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
            vkCmdDispatch(cb, N / 16u, 1, 1);
            CHECK(vkEndCommandBuffer(cb));
         }
         memset(of, 0xff, (size_t)N * 16);
         CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(q));
         for (uint32_t i = 0; i < N; i++) {
            const uint32_t idx = pp[i * 4], lane = i % 16u;
            const float u = pp[i * 4 + 1] / 1024.0f, v = pp[i * 4 + 2] / 1024.0f, lod = pp[i * 4 + 3] / 4.0f;
            const uint32_t sh = ctl ? 1u : 0u;   /* -k: the next texture */
            double refs[3][4], tol[4] = { 0, 0, 0, 0 };
            for (wmode = 0; wmode < 3; wmode++) {
               double *ref = refs[wmode], t4[4] = { 0, 0, 0, 0 };
               for (int c = 0; c < 4; c++) ref[c] = 0;
               if (mode == 0) {
                  sample_ref(&rt[perm[(idx + sh) % NTEX]], 0, u, v, lod, 1, ref, t4);
               } else if (mode == 1) {
                  if (lane & 1u) {
                     if (lane & 2u) sample_ref(&tx[perm[(idx + sh) % NTEX]], 0, u, v, lod, 1, ref, t4);
                     else for (uint32_t k = 0; k < (lane >> 2) % 3u + 1u; k++)
                        sample_ref(&tx[perm[((idx + 5u * k) + sh) % NTEX]], 0, u, v, lod, 1, ref, t4);
                  } else {
                     sample_ref(&tx[perm[(idx + sh) % NTEX]], 0, u, v, lod, 0.5, ref, t4);
                  }
               } else if (mode == 2) {
                  sample_ref(&tx[NTEX + ((idx & 1u) ^ sh)], idx >> 1, u, v, lod, 1, ref, t4);
               } else if (mode == 4) {
                  /* one channel; 8-bit weights, as the narrow class */
                  ref[0] = shadow_ref((idx + sh) % NSH, u, v, (float)pp[i * 4 + 3] / 1024.0f + 1.0f / 8192.0f);
                  t4[0] = 2.0 / 255.0; t4[1] = t4[2] = t4[3] = 1e-30;   /* exact 0 */
               } else if (mode == 5) {
                  for (uint32_t k = 0; k < base % 4u; k++) {
                     sample_ref(&tx[perm[(base + 13u * (k + 1u) + sh) % NTEX]], 0, u, v, lod, 1, ref, t4);
                     sample_ref(&tx[perm[(base + sh) % NTEX]], 0, u, v, lod + 0.25f * (float)k, 0.25, ref, t4);
                  }
               } else {
                  sample_ref(&tx[perm[(base + sh) % NTEX]], 0, u, v, lod, 1, ref, t4);
               }
               for (int c = 0; c < 4; c++) if (t4[c] > tol[c]) tol[c] = t4[c];
            }
            for (int c = 0; c < 4; c++) {
               const double g = of[i * 4 + c];
               double e = fabs(g - refs[0][c]), want = refs[0][c];
               for (int m = 1; m < 3; m++) if (fabs(g - refs[m][c]) < e) { e = fabs(g - refs[m][c]); want = refs[m][c]; }
               const double r = e / tol[c];
               if (!(r <= worst)) worst = isnan(r) ? INFINITY : r;
               if (!(e <= tol[c])) {
                  if (bad < 4)
                     printf("  %s sub %u inv %u ch %d: got %.6f want %.6f (tol %.2g, texture %u, uv %.4f %.4f lod %.2f)\n",
                            names[cs], s, i, c, g, want, tol[c], mode == 3 || mode == 5 ? base : idx, u, v, lod);
                  bad++;
               }
            }
         }
      }
      if (cs == 10) {
         /* binding 0 back to the plain textures for the cases after lvl */
         for (uint32_t k = 0; k < NTEX; k++) perm[k] = k;
         WRITE_TEX();
      }
      printf("%s: %s (%u channel(s) outside the bounds; worst %.3g of the bound)\n", names[cs], bad ? "FAIL" : "pass", bad, worst);
      if (bad) failed++;
   }
   if (!ran) { printf("FAILED (no case named %s)\n", only ? only : ""); return 1; }
   if (failed) { printf("FAILED (%u of %u case(s))\n", failed, ran); return 1; }
   printf("PASSED (%u case(s) within their bounds%s)\n", ran, uab ? ", update-after-bind" : "");
   vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
   return 0;
}
