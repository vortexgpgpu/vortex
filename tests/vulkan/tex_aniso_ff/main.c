/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Anisotropic filtering composed on the TEX unit, byte-equal to the software
 * route.
 *
 * vortexpipe can walk an anisotropic footprint two ways for a texture the TEX
 * unit reads: the software sampler (VORTEXPIPE_TEX_ANISO=sw), or N vx_tex probes
 * the shader issues and averages (a, a_lazy). Both share the footprint (N, major
 * axis, level) and the composition repeats the software sampler's arithmetic,
 * so the images must be identical byte for byte. This program renders every case
 * once per route, each route in its own child process run concurrently (the route
 * is chosen when the driver loads), and compares:
 *
 *   - probe counts N = 2, 3, 4, 5, 6, 7, 8, 12 and 16 (maxAnisotropy 5.5 among
 *     them), divergent within a warp across an oblique plane;
 *   - trilinear, mip-nearest, mag/min nearest and mixed filters;
 *   - repeat, mirror, clamp-to-edge and clamp-to-border wraps, with texture
 *     coordinates and probes far outside [0, 1) and [0, 2);
 *   - POT and NPOT textures, RGBA8 and R5G6B5;
 *   - textureBias, and the sampler's minLod, maxLod and mipLodBias;
 *   - an edge-on plane whose major axis reaches the 64-unit bound;
 *   - isotropic samplers, which a_lazy routes differently too.
 *
 * Equality cannot see a bug the two routes share, so three cases also have an
 * absolute answer that does not depend on where probes go (as tests/vulkan/
 * tex_aniso): level 0 alternates black and white columns and the upper levels
 * are solid colours, drawn with footprints whose N and level are exact.
 *
 * The sequenced sampler (ff_aniso_hw prototype: h1, h2) keeps one footprint per
 * quad and averages in integers, so it is a different algorithm with its own
 * byte-exact reference, hq: the same footprint and mean composed in the shader
 * from vx_tex probes. With -r hq an anisotropic case compares against hq and an
 * isotropic one still against sw (where the TEX unit's own trilinear blend meets
 * the software sampler's).
 *
 *   ./tex_aniso_ff vert.spv frag.spv bias.frag.spv [-q] [-s size] [-m modes] [-r ref] [-c cases] [-k]
 *     -s        target edge in pixels (default 64)
 *     -q        the rtlsim subset (9 cases) at 32x32; the full set is the default
 *     -m a,b    the routes compared against the reference (default a_lazy)
 *     -r hq     the reference route of the anisotropic cases (default sw)
 *     -c 0,5    only these cases
 *     -k        keep the per-route image dumps
 */
#include "../vkmini.h"
#include <math.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define MAX_SIZE 128u

enum tex_kind { TK_NOISE, TK_COLS_RED, TK_COLS_RGB };

typedef struct {
   uint32_t w, h;
   VkFormat fmt;
   enum tex_kind kind;
} tex_desc_t;

static const tex_desc_t g_tex[] = {
   { 64, 64, VK_FORMAT_R8G8B8A8_UNORM,      TK_NOISE },    /* 0: POT RGBA8 */
   { 48, 40, VK_FORMAT_R8G8B8A8_UNORM,      TK_NOISE },    /* 1: NPOT RGBA8 */
   { 64, 64, VK_FORMAT_R5G6B5_UNORM_PACK16, TK_NOISE },    /* 2: POT R5G6B5 */
   { 40, 24, VK_FORMAT_R5G6B5_UNORM_PACK16, TK_NOISE },    /* 3: NPOT R5G6B5 */
   { 64, 64, VK_FORMAT_R8G8B8A8_UNORM,      TK_COLS_RED }, /* 4: columns, red above */
   { 64, 64, VK_FORMAT_R8G8B8A8_UNORM,      TK_COLS_RGB }, /* 5: columns, red, green, blue */
};
#define NUM_TEX (sizeof g_tex / sizeof g_tex[0])

/* A quad as four corners, (x, y) in NDC, w its clip w, and (u, v): corner 0 and
 * 1 the near edge, 2 and 3 the far one. */
typedef struct {
   float x, y, w, u, v;
} corner_t;

enum scene {
   S_GROUND,   /* receding up the screen, texture repeated 3 x 10 */
   S_SIDE,     /* receding to the right, texture rotated 37 degrees */
   S_EDGE,     /* nearly edge-on: the major axis reaches the 64-unit bound */
   S_FULL,     /* full screen, affine (the absolute cases) */
};

enum oracle { OR_NONE, OR_GREY, OR_RED };

typedef struct {
   const char *desc;
   uint32_t tex;
   enum scene scene;
   VkFilter mag, min;
   VkSamplerMipmapMode mip;
   VkSamplerAddressMode wrap;
   float aniso;               /* maxAnisotropy; 1 = isotropic */
   float min_lod, max_lod, lod_bias;
   VkBorderColor border;
   bool txb;
   float bias;
   float fu, fv;              /* S_FULL: texels per pixel along u and v */
   enum oracle oracle;
   bool quick;                /* in the rtlsim subset */
} case_t;

#define FL VK_FILTER_LINEAR
#define FN VK_FILTER_NEAREST
#define ML VK_SAMPLER_MIPMAP_MODE_LINEAR
#define MN VK_SAMPLER_MIPMAP_MODE_NEAREST
#define REP VK_SAMPLER_ADDRESS_MODE_REPEAT
#define MIR VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT
#define CLE VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
#define CLB VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
#define NOLOD 0.0f, VK_LOD_CLAMP_NONE, 0.0f
#define WHITE VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
#define CLEAR VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK

static const case_t g_cases[] = {
   { "N16 trilinear repeat",                      0, S_GROUND, FL, FL, ML, REP, 16.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, true },
   { "N2 trilinear repeat, rotated",              0, S_SIDE,   FL, FL, ML, REP,  2.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "N3 trilinear repeat",                       0, S_GROUND, FL, FL, ML, REP,  3.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "N4 trilinear repeat, rotated",              0, S_SIDE,   FL, FL, ML, REP,  4.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "N8 trilinear repeat",                       0, S_GROUND, FL, FL, ML, REP,  8.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "N16 mip-nearest, rotated",                  0, S_SIDE,   FL, FL, MN, REP, 16.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "N8 nearest, mip-nearest",                   0, S_GROUND, FN, FN, MN, REP,  8.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "N6 nearest, mip-linear, rotated",           0, S_SIDE,   FN, FN, ML, REP,  6.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "N12 mirror",                                0, S_GROUND, FL, FL, ML, MIR, 12.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, true },
   { "N5 clamp-to-edge, rotated",                 0, S_SIDE,   FL, FL, ML, CLE,  5.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, true },
   { "N16 border (white), mipmapped",             0, S_GROUND, FL, FL, ML, CLB, 16.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "N16 border (clear), base level, rotated",   0, S_SIDE,   FL, FL, MN, CLB, 16.0f, 0.0f, 0.0f, 0.0f, CLEAR, false, 0, 0, 0, OR_NONE, true },
   { "N7 mag linear, min nearest",                0, S_GROUND, FL, FN, ML, REP,  7.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "NPOT RGBA8 N16 repeat, rotated",            1, S_SIDE,   FL, FL, ML, REP, 16.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "NPOT RGBA8 N4 clamp, mip-nearest",          1, S_GROUND, FL, FL, MN, CLE,  4.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "R5G6B5 N16 repeat",                         2, S_GROUND, FL, FL, ML, REP, 16.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, true },
   { "R5G6B5 N3 mirror, rotated",                 2, S_SIDE,   FL, FL, ML, MIR,  3.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "NPOT R5G6B5 N8 repeat, rotated",            3, S_SIDE,   FL, FL, ML, REP,  8.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "textureBias +1.5, N16",                     0, S_GROUND, FL, FL, ML, REP, 16.0f, NOLOD, WHITE, true, 1.5f, 0, 0, OR_NONE, true },
   { "textureBias -2, N4, rotated",               0, S_SIDE,   FL, FL, ML, REP,  4.0f, NOLOD, WHITE, true, -2.0f, 0, 0, OR_NONE, false },
   { "minLod 2, N8",                              0, S_GROUND, FL, FL, ML, REP,  8.0f, 2.0f, VK_LOD_CLAMP_NONE, 0.0f, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "maxLod 1, N16, rotated",                    0, S_SIDE,   FL, FL, ML, REP, 16.0f, 0.0f, 1.0f, 0.0f, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "mipLodBias +1.25, N16",                     0, S_GROUND, FL, FL, ML, REP, 16.0f, 0.0f, VK_LOD_CLAMP_NONE, 1.25f, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "mipLodBias -1.5, lod [0.5, 3.5], N12, rot", 0, S_SIDE,   FL, FL, ML, REP, 12.0f, 0.5f, 3.5f, -1.5f, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "maxAnisotropy 5.5",                         0, S_GROUND, FL, FL, ML, REP,  5.5f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "edge-on, axis at its bound, N16",           0, S_EDGE,   FL, FL, ML, REP, 16.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, true },
   { "edge-on mirror, nearest, N16",              0, S_EDGE,   FN, FN, ML, MIR, 16.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "isotropic trilinear",                       0, S_GROUND, FL, FL, ML, REP,  1.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "isotropic R5G6B5, rotated",                 2, S_SIDE,   FL, FL, ML, REP,  1.0f, NOLOD, WHITE, false, 0, 0, 0, OR_NONE, false },
   { "absolute: 4:1 footprint x16 is grey",       4, S_FULL,   FL, FL, ML, REP, 16.0f, NOLOD, WHITE, false, 0, 4, 1, OR_GREY, true },
   { "absolute: 8:1 footprint x4 is level 1, red", 5, S_FULL,  FL, FL, ML, REP,  4.0f, NOLOD, WHITE, false, 0, 8, 1, OR_RED, true },
   { "absolute: 4:1 isotropic is red",            4, S_FULL,   FL, FL, ML, REP,  1.0f, NOLOD, WHITE, false, 0, 4, 1, OR_RED, false },
};
#define NUM_CASES (sizeof g_cases / sizeof g_cases[0])
#undef FL
#undef FN
#undef ML
#undef MN
#undef REP
#undef MIR
#undef CLE
#undef CLB
#undef NOLOD
#undef WHITE
#undef CLEAR

/* Push constants: the four corners' clip positions and texture coordinates for
 * the vertex stage, the textureBias for the fragment stage. */
typedef struct {
   float pos[4][4];
   float uv[4][2];
   float bias;
   float pad[3];
} push_t;

static void
scene_corners(const case_t *c, uint32_t size, corner_t k[4])
{
   switch (c->scene) {
   case S_GROUND: {
      const corner_t g[4] = {
         { -0.95f,  0.95f, 1.0f, -1.25f,  0.0f }, {  0.95f,  0.95f, 1.0f, 1.75f,  0.0f },
         {  0.40f, -0.80f, 6.0f,  1.75f, 10.0f }, { -0.40f, -0.80f, 6.0f, -1.25f, 10.0f },
      };
      memcpy(k, g, sizeof g);
      break;
   }
   case S_SIDE: {
      static const float st[4][2] = { { 0, 0 }, { 3, 0 }, { 3, 9 }, { 0, 9 } };
      const corner_t g[4] = {
         { -0.95f, -0.90f, 1.0f, 0, 0 }, { -0.95f,  0.90f, 1.0f, 0, 0 },
         {  0.85f,  0.30f, 5.0f, 0, 0 }, {  0.85f, -0.30f, 5.0f, 0, 0 },
      };
      memcpy(k, g, sizeof g);
      const float a = 37.0f * 3.14159265f / 180.0f, cs = cosf(a), sn = sinf(a);
      for (unsigned i = 0; i < 4; i++) {
         k[i].u = cs * st[i][0] - sn * st[i][1] + 0.3f;
         k[i].v = sn * st[i][0] + cs * st[i][1] - 0.7f;
      }
      break;
   }
   case S_EDGE: {
      const corner_t g[4] = {
         { -1.0f, 1.0f,  1.0f, 0.0f,    0.0f }, { 1.0f, 1.0f,  1.0f, 2.0f,    0.0f },
         {  1.0f, -0.2f, 60.0f, 2.0f, 3000.0f }, { -1.0f, -0.2f, 60.0f, 0.0f, 3000.0f },
      };
      memcpy(k, g, sizeof g);
      break;
   }
   case S_FULL: {
      /* fu (fv) texels of the 64-texel texture per pixel along u (v), shifted 0.3
       * texel along u: unshifted, every pixel centre sits on a column boundary,
       * where even a walk along the wrong axis blends black and white to grey */
      const float U = c->fu * (float)size / 64.0f, V = c->fv * (float)size / 64.0f;
      const float u0 = 0.3f / 64.0f;
      const corner_t g[4] = {
         { -1.0f, -1.0f, 1.0f, u0, 0 }, { 1.0f, -1.0f, 1.0f, u0 + U, 0 },
         {  1.0f,  1.0f, 1.0f, u0 + U, V }, { -1.0f, 1.0f, 1.0f, u0, V },
      };
      memcpy(k, g, sizeof g);
      break;
   }
   }
}

static uint32_t
hash32(uint32_t x)
{
   x ^= x >> 16; x *= 0x7feb352du;
   x ^= x >> 15; x *= 0x846ca68bu;
   x ^= x >> 16;
   return x;
}

static uint32_t
tex_levels(const tex_desc_t *t)
{
   uint32_t n = 0;
   for (uint32_t s = t->w > t->h ? t->w : t->h; s; s >>= 1) n++;
   return n;
}

static uint32_t lvl_dim(uint32_t d, uint32_t l) { return (d >> l) ? (d >> l) : 1u; }

/* One texel of level l at (x, y) in the texture's format (4 or 2 bytes). */
static void
texel(const tex_desc_t *t, uint32_t ti, uint32_t l, uint32_t x, uint32_t y, uint8_t *out)
{
   uint8_t rgba[4];
   if (t->kind == TK_NOISE) {
      const uint32_t h = hash32(x * 73856093u ^ y * 19349663u ^ (l + 1u) * 83492791u ^ ti * 2654435761u);
      if (t->fmt == VK_FORMAT_R5G6B5_UNORM_PACK16) {
         out[0] = (uint8_t)h; out[1] = (uint8_t)(h >> 8);
         return;
      }
      memcpy(rgba, &h, 4);
   } else {
      static const uint8_t solid[3][4] = { { 255, 0, 0, 255 }, { 0, 255, 0, 255 }, { 0, 0, 255, 255 } };
      if (l == 0) {
         const uint8_t c = (x & 1u) ? 255 : 0;
         rgba[0] = rgba[1] = rgba[2] = c; rgba[3] = 255;
      } else {
         const uint32_t s = t->kind == TK_COLS_RED ? 0 : (l - 1 < 2 ? l - 1 : 2);
         memcpy(rgba, solid[s], 4);
      }
   }
   memcpy(out, rgba, 4);
}

static int
make_texture(vkm_t *m, uint32_t ti, vkm_image_t *im)
{
   const tex_desc_t *t = &g_tex[ti];
   const uint32_t levels = tex_levels(t), bpp = t->fmt == VK_FORMAT_R5G6B5_UNORM_PACK16 ? 2 : 4;
   VkFormatProperties fp;
   vkGetPhysicalDeviceFormatProperties(m->pd, t->fmt, &fp);
   const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                     VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
   if ((fp.optimalTilingFeatures & need) != need) {
      fprintf(stderr, "FAILED: texture format %d cannot be sampled with linear filtering\n", (int)t->fmt);
      return -1;
   }
   if (vkm_image(m, im, t->fmt, t->w, t->h, levels,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return -1;
   VkDeviceSize off[16], total = 0;
   for (uint32_t l = 0; l < levels; l++) {
      off[l] = total;
      total += ((VkDeviceSize)lvl_dim(t->w, l) * lvl_dim(t->h, l) * bpp + 15u) & ~(VkDeviceSize)15u;
   }
   VkBuffer buf; VkDeviceMemory mem; void *map;
   if (vkm_hostbuf(m, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &buf, &mem, &map))
      return -1;
   VkBufferImageCopy reg[16];
   for (uint32_t l = 0; l < levels; l++) {
      const uint32_t w = lvl_dim(t->w, l), h = lvl_dim(t->h, l);
      uint8_t *p = (uint8_t *)map + off[l];
      for (uint32_t y = 0; y < h; y++)
         for (uint32_t x = 0; x < w; x++)
            texel(t, ti, l, x, y, p + ((size_t)y * w + x) * bpp);
      reg[l] = (VkBufferImageCopy){
         .bufferOffset = off[l],
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1 },
         .imageExtent = { w, h, 1 },
      };
   }
   VkCommandBuffer cmd;
   if (vkm_begin(m, &cmd)) return -1;
   vkm_barrier(cmd, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   vkCmdCopyBufferToImage(cmd, buf, im->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, levels, reg);
   vkm_barrier(cmd, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   if (vkm_submit(m, cmd)) return -1;
   vkUnmapMemory(m->dev, mem);
   vkDestroyBuffer(m->dev, buf, NULL);
   vkFreeMemory(m->dev, mem, NULL);
   return 0;
}

/* vkm_device with samplerAnisotropy enabled. */
static int
device_aniso(vkm_t *m)
{
   uint32_t npd = 1;
   if (vkEnumeratePhysicalDevices(m->inst, &npd, &m->pd) < 0 || npd == 0) {
      fprintf(stderr, "FAILED: no physical device\n");
      return -1;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(m->pd, &props);
   memcpy(m->name, props.deviceName, sizeof m->name);
   printf("device: %s\n", m->name);
   VkPhysicalDeviceFeatures feat;
   vkGetPhysicalDeviceFeatures(m->pd, &feat);
   if (!feat.samplerAnisotropy || props.limits.maxSamplerAnisotropy < 16.0f) {
      fprintf(stderr, "FAILED: no samplerAnisotropy (max %.1f)\n", props.limits.maxSamplerAnisotropy);
      return -1;
   }
   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(m->pd, &nqf, NULL);
   VkQueueFamilyProperties qfp[16];
   if (nqf > 16) nqf = 16;
   vkGetPhysicalDeviceQueueFamilyProperties(m->pd, &nqf, qfp);
   m->qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++)
      if (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { m->qf = i; break; }
   if (m->qf == UINT32_MAX) { fprintf(stderr, "FAILED: no graphics queue\n"); return -1; }
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = m->qf, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceFeatures en = { .samplerAnisotropy = VK_TRUE };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .pEnabledFeatures = &en,
   };
   VKM_CHECK(vkCreateDevice(m->pd, &dci, NULL, &m->dev));
   vkGetDeviceQueue(m->dev, m->qf, 0, &m->q);
   vkGetPhysicalDeviceMemoryProperties(m->pd, &m->mp);
   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = m->qf,
   };
   VKM_CHECK(vkCreateCommandPool(m->dev, &cpci, NULL, &m->cp));
   return 0;
}

typedef struct {
   const char *spv[3];
   uint32_t size;
   bool sel[NUM_CASES];
} opts_t;

/* The child: render every selected case on the route its environment chose and
 * write the images to `dump` (case index, then size*size RGBA8, per case). */
static int
render_all(const opts_t *o, const char *dump)
{
   vkm_t m;
   if (vkm_instance(&m, "vortexpipe-tex_aniso_ff") <= 0 || device_aniso(&m)) return 1;
   vkm_image_t tex[NUM_TEX];
   bool made[NUM_TEX] = { false };
   vkm_image_t rt;
   if (vkm_image(&m, &rt, VK_FORMAT_R8G8B8A8_UNORM, o->size, o->size, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return 1;
   VkShaderModule vs = vkm_module(&m, o->spv[0]), fs = vkm_module(&m, o->spv[1]);
   VkShaderModule fsb = vkm_module(&m, o->spv[2]);
   if (!vs || !fs || !fsb) return 1;
   FILE *f = fopen(dump, "wb");
   if (!f) { fprintf(stderr, "FAILED: cannot write %s\n", dump); return 1; }
   const size_t bytes = (size_t)o->size * o->size * 4;
   uint8_t *px = malloc(bytes);
   for (uint32_t ci = 0; ci < NUM_CASES; ci++) {
      if (!o->sel[ci]) continue;
      const case_t *c = &g_cases[ci];
      if (!made[c->tex]) {
         if (make_texture(&m, c->tex, &tex[c->tex])) return 1;
         made[c->tex] = true;
      }
      VkSamplerCreateInfo sci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = c->mag, .minFilter = c->min, .mipmapMode = c->mip,
         .addressModeU = c->wrap, .addressModeV = c->wrap, .addressModeW = c->wrap,
         .mipLodBias = c->lod_bias,
         .anisotropyEnable = c->aniso > 1.0f, .maxAnisotropy = c->aniso,
         .minLod = c->min_lod, .maxLod = c->max_lod, .borderColor = c->border,
      };
      VkSampler smp;
      if (vkCreateSampler(m.dev, &sci, NULL, &smp) != VK_SUCCESS) {
         fprintf(stderr, "FAILED: vkCreateSampler (case %u)\n", ci);
         return 1;
      }
      corner_t k[4];
      scene_corners(c, o->size, k);
      push_t pc = { .bias = c->bias };
      for (unsigned i = 0; i < 4; i++) {
         pc.pos[i][0] = k[i].x * k[i].w; pc.pos[i][1] = k[i].y * k[i].w;
         pc.pos[i][2] = 0.0f;            pc.pos[i][3] = k[i].w;
         pc.uv[i][0] = k[i].u;           pc.uv[i][1] = k[i].v;
      }
      vkm_draw_t d = {
         .vs = vs, .fs = c->txb ? fsb : fs,
         .ncolor = 1, .color = { &rt },
         .cull = VK_CULL_MODE_NONE, .front = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .push = &pc, .push_size = sizeof pc,
         .tex_view = tex[c->tex].view, .sampler = smp,
         .vertex_count = 6,
         .clear = { .float32 = { 0.1f, 0.2f, 0.3f, 1.0f } },
      };
      if (vkm_draw(&m, &d) || vkm_read(&m, &rt, 4, px)) return 1;
      vkDestroySampler(m.dev, smp, NULL);
      fwrite(&ci, sizeof ci, 1, f);
      fwrite(px, 1, bytes, f);
   }
   fclose(f);
   free(px);
   vkDestroyShaderModule(m.dev, vs, NULL);
   vkDestroyShaderModule(m.dev, fs, NULL);
   vkDestroyShaderModule(m.dev, fsb, NULL);
   for (uint32_t t = 0; t < NUM_TEX; t++)
      if (made[t]) vkm_image_free(&m, &tex[t]);
   vkm_image_free(&m, &rt);
   vkm_fini(&m);
   return 0;
}

/* Start this program as a child that renders on `mode`; returns its pid (or -1). */
static pid_t
spawn_child(const opts_t *o, const char *mode, const char *dump, const char *sel)
{
   fflush(stdout);
   pid_t pid = fork();
   if (pid < 0) { perror("fork"); return -1; }
   if (pid == 0) {
      setenv("VORTEXPIPE_TEX_ANISO", mode, 1);
      char size[16];
      snprintf(size, sizeof size, "%u", o->size);
      char *const av[] = { (char *)"tex_aniso_ff", (char *)"--child", (char *)dump, size, (char *)sel,
                           (char *)o->spv[0], (char *)o->spv[1], (char *)o->spv[2], NULL };
      execv("/proc/self/exe", av);
      perror("execv");
      _exit(127);
   }
   return pid;
}

static int
wait_child(pid_t pid, const char *mode)
{
   int st = 0;
   if (pid < 0 || waitpid(pid, &st, 0) < 0) { perror("waitpid"); return -1; }
   if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      fprintf(stderr, "FAILED: the %s route exited %d\n", mode, WIFEXITED(st) ? WEXITSTATUS(st) : -1);
      return -1;
   }
   return 0;
}

static uint8_t *
load_dump(const char *path, const opts_t *o)
{
   const size_t bytes = (size_t)o->size * o->size * 4;
   uint8_t *all = calloc(NUM_CASES, bytes);
   FILE *f = fopen(path, "rb");
   if (!f) { fprintf(stderr, "FAILED: cannot read %s\n", path); free(all); return NULL; }
   uint32_t ci;
   while (fread(&ci, sizeof ci, 1, f) == 1) {
      if (ci >= NUM_CASES || fread(all + ci * bytes, 1, bytes, f) != bytes) {
         fprintf(stderr, "FAILED: %s is truncated\n", path);
         fclose(f); free(all); return NULL;
      }
   }
   fclose(f);
   return all;
}

/* Pixels that read as the case's absolute answer (95% must). Red is strict: a
 * level that is right reads (255, 0, 0); lambda a fraction of a level off blends
 * in level 0's grey or level 2's green and moves G or B well past 8. */
static bool
oracle_ok(const case_t *c, const uint8_t *px, uint32_t npx, uint32_t *good)
{
   *good = 0;
   for (uint32_t i = 0; i < npx; i++) {
      const uint8_t *p = px + (size_t)i * 4;
      const bool red = p[0] > 245 && p[1] < 8 && p[2] < 8;
      const bool grey = abs((int)p[0] - 128) < 20 && abs((int)p[1] - 128) < 20 &&
                        abs((int)p[2] - 128) < 20;
      *good += c->oracle == OR_RED ? red : grey;
   }
   return *good >= npx * 95u / 100u;
}

int
main(int argc, char **argv)
{
   opts_t o = { .spv = { "tex_aniso_ff.vert.spv", "tex_aniso_ff.frag.spv",
                         "tex_aniso_ff_bias.frag.spv" }, .size = 64 };
   if (argc >= 8 && !strcmp(argv[1], "--child")) {
      o.size = (uint32_t)atoi(argv[3]);
      for (const char *p = argv[4]; *p; ) {
         char *e;
         unsigned long ci = strtoul(p, &e, 10);
         if (e == p) break;
         if (ci < NUM_CASES) o.sel[ci] = true;
         p = *e ? e + 1 : e;
      }
      o.spv[0] = argv[5]; o.spv[1] = argv[6]; o.spv[2] = argv[7];
      return render_all(&o, argv[2]);
   }

   const char *modes = "a_lazy", *cases = NULL, *aref = "sw";
   bool quick = false, keep = false, sized = false;
   unsigned nspv = 0;
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "-q")) quick = true;
      else if (!strcmp(argv[i], "-k")) keep = true;
      else if (!strcmp(argv[i], "-s") && i + 1 < argc) { o.size = (uint32_t)atoi(argv[++i]); sized = true; }
      else if (!strcmp(argv[i], "-m") && i + 1 < argc) modes = argv[++i];
      else if (!strcmp(argv[i], "-r") && i + 1 < argc) aref = argv[++i];
      else if (!strcmp(argv[i], "-c") && i + 1 < argc) cases = argv[++i];
      else if (nspv < 3) o.spv[nspv++] = argv[i];
   }
   if (quick && !sized) o.size = 32;
   if (o.size < 8 || o.size > MAX_SIZE) { fprintf(stderr, "FAILED: size %u\n", o.size); return 1; }
   char sel[4 * NUM_CASES + 1] = "";
   for (uint32_t ci = 0; ci < NUM_CASES; ci++) {
      bool on = quick ? g_cases[ci].quick : true;
      if (cases) {
         on = false;
         for (const char *p = cases; *p; ) {
            char *e;
            unsigned long v = strtoul(p, &e, 10);
            if (e == p) break;
            on |= v == ci;
            p = *e ? e + 1 : e;
         }
      }
      o.sel[ci] = on;
      if (on) snprintf(sel + strlen(sel), sizeof sel - strlen(sel), "%u,", ci);
   }

   /* Every route renders at once, each in its own child (and device). */
   char mbuf[64], *mlist[8];
   unsigned nm = 0;
   snprintf(mbuf, sizeof mbuf, "%s", modes);
   for (char *m = strtok(mbuf, ","); m && nm < 8; m = strtok(NULL, ","))
      mlist[nm++] = m;
   char ref_path[64], aref_path[96], paths[8][96];
   pid_t ref_pid, aref_pid = -1, pids[8];
   const bool has_aref = strcmp(aref, "sw") != 0;
   snprintf(ref_path, sizeof ref_path, "tex_aniso_ff.%d.sw.dump", (int)getpid());
   ref_pid = spawn_child(&o, "sw", ref_path, sel);
   if (has_aref) {
      snprintf(aref_path, sizeof aref_path, "tex_aniso_ff.%d.%s.ref.dump", (int)getpid(), aref);
      aref_pid = spawn_child(&o, aref, aref_path, sel);
   }
   for (unsigned k = 0; k < nm; k++) {
      snprintf(paths[k], sizeof paths[k], "tex_aniso_ff.%d.%s.dump", (int)getpid(), mlist[k]);
      pids[k] = spawn_child(&o, mlist[k], paths[k], sel);
   }
   int werr = wait_child(ref_pid, "sw");
   if (has_aref)
      werr |= wait_child(aref_pid, aref);
   for (unsigned k = 0; k < nm; k++)
      werr |= wait_child(pids[k], mlist[k]);
   if (werr) return 1;
   uint8_t *ref = load_dump(ref_path, &o);
   if (!ref) return 1;
   if (!keep) unlink(ref_path);
   uint8_t *aref_img = ref;
   if (has_aref) {
      aref_img = load_dump(aref_path, &o);
      if (!aref_img) return 1;
      if (!keep) unlink(aref_path);
   }

   const uint32_t npx = o.size * o.size;
   const size_t bytes = (size_t)npx * 4;
   unsigned failed = 0, compared = 0;
   for (unsigned k = 0; k < nm; k++) {
      const char *mode = mlist[k], *path = paths[k];
      uint8_t *img = load_dump(path, &o);
      if (!img) return 1;
      if (!keep) unlink(path);
      for (uint32_t ci = 0; ci < NUM_CASES; ci++) {
         if (!o.sel[ci]) continue;
         const case_t *c = &g_cases[ci];
         const bool vs_aref = has_aref && c->aniso > 1.0f;
         const char *rname = vs_aref ? aref : "sw";
         const uint8_t *a = (vs_aref ? aref_img : ref) + ci * bytes, *b = img + ci * bytes;
         uint32_t ndiff = 0, maxd = 0;
         for (uint32_t i = 0; i < npx; i++) {
            bool d = false;
            for (unsigned ch = 0; ch < 4; ch++) {
               const uint32_t dd = (uint32_t)abs((int)a[i * 4 + ch] - (int)b[i * 4 + ch]);
               if (dd) { d = true; if (dd > maxd) maxd = dd; }
            }
            ndiff += d;
         }
         bool ok = ndiff == 0;
         char extra[96] = "";
         if (c->oracle != OR_NONE) {
            uint32_t gs, gm;
            const bool os = oracle_ok(c, a, npx, &gs), om = oracle_ok(c, b, npx, &gm);
            snprintf(extra, sizeof extra, "; %s on %u (%s) / %u (%s) of %u px",
                     c->oracle == OR_RED ? "red" : "grey", gs, rname, gm, mode, npx);
            ok = ok && os && om;
         }
         if (has_aref)
            printf("case %2u %-44s %s vs %s: %s", ci, c->desc, mode, rname, ndiff ? "DIFFERS" : "equal");
         else
            printf("case %2u %-44s %s: %s", ci, c->desc, mode, ndiff ? "DIFFERS" : "equal");
         if (ndiff) printf(" (%u of %u px, max %u)", ndiff, npx, maxd);
         printf("%s%s\n", extra, ok ? "" : "  <-- FAIL");
         failed += !ok;
         compared++;
      }
      free(img);
   }
   if (has_aref) free(aref_img);
   free(ref);
   if (failed) {
      printf("FAILED (%u of %u case comparisons)\n", failed, compared);
      return 1;
   }
   printf("PASSED (%u case comparisons: %s)\n", compared,
          has_aref ? "each route equals its reference route"
                   : "composed anisotropic filtering equals the software route");
   return 0;
}
