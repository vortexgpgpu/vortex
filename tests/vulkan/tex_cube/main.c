/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Cube-map test for the vortexpipe driver.
 *
 * A 4x4 cube whose six faces are distinct solid colours, sampled over a
 * full-screen quad on a 32x32 target. The fragment shader samples every
 * face through a direction vector and checks all six colours in-shader,
 * writing green on match / red on mismatch.
 *
 *   cube_faces     -- NEAREST, each face's centre
 *   cube_seamless  -- LINEAR on face edges and a corner: a cube filters
 *                     seamlessly, so an edge blends its two faces half and half
 *                     and a corner averages the three that meet there
 *   cube_texels    -- the same filter on an 8x8 cube with two levels and a
 *                     distinct colour per texel, at LODs 0, 1/2 and 1:
 *                     directions whose footprint crosses each face edge and
 *                     corner, and inside. The host computes the seamless
 *                     result of each (cube_ref_lod) and passes directions and
 *                     results in a uniform buffer; a neighbour texel from the
 *                     wrong face, row or end of the edge fails the check, and
 *                     so does a corner other than the mean of its three
 *                     texels (the spec's recommended rule, which vortexpipe
 *                     implements).
 *   cube_array_texels -- cube_texels on an array of two cubes (sample k reads
 *                     cube k mod 2), at LODs 0 and 1/2
 *   cube_lod_seam  -- the implicit LOD (textureQueryLod) of a 128x128 cube
 *                     where every 2x2 quad straddles two faces: it must carry
 *                     the direction's derivatives onto each lane's face, not
 *                     difference the lanes' face projections (two or more
 *                     levels too coarse here). TEX_CUBE_BITE=1 shifts
 *                     the shader's expectation by a level (specialization
 *                     constant 0): the known-bad control.
 */

#include <vulkan/vulkan.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIDTH   32u
#define HEIGHT  32u
#define FB_FORMAT VK_FORMAT_R8G8B8A8_UNORM

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      return 1;                                                    \
   }                                                               \
} while (0)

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
find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
         VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
      if ((bits & (1u << i)) &&
          (mp->memoryTypes[i].propertyFlags & want) == want)
         return i;
   return UINT32_MAX;
}

static VkShaderModule
load_module(VkDevice dev, const char *path)
{
   size_t sz = 0;
   uint32_t *spv = read_spirv(path, &sz);
   if (!spv) return VK_NULL_HANDLE;
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sz, .pCode = spv,
   };
   VkShaderModule sm = VK_NULL_HANDLE;
   if (vkCreateShaderModule(dev, &smci, NULL, &sm) != VK_SUCCESS)
      sm = VK_NULL_HANDLE;
   free(spv);
   return sm;
}

/* One test case: a texture description + the fragment shader that
 * fetches from it and self-checks. */
struct texcase {
   const char *name;
   const char *fs_default;      /* SPIR-V path when argv does not supply one */
   VkFormat    fmt;
   uint32_t    w, h, layers;
   VkImageViewType viewtype;
   const void *data;
   VkDeviceSize bytes;
   VkImageCreateFlags flags;
   VkFilter    filter;
   float       max_lod;         /* sampler maxLod (0 for a single-level case) */
   uint32_t    levels;          /* mip levels (at most 2), packed level by level */
   VkSamplerMipmapMode mipmode;
   const void *ubo;             /* binding 1 (NULL: not used by the shader) */
   VkDeviceSize ubo_bytes;
};

/* Six solid faces, mirrored by the fragment shader. */
static uint8_t face_texels[6][4 * 4][4];
/* cube_lod_seam queries the LOD only: the size matters, not the texels. */
static uint8_t seam_texels[6][128 * 128][4];

/* cube_texels / cube_array_texels: an 8x8 cube with a 4x4 second level, one
 * or two cubes. A texel's colour names it: red its cube and face, green its
 * column, blue its row, alpha its level. Along an edge, the texel a wrong
 * neighbour mapping reads instead (another face, the other end of the edge,
 * another row) differs by at least 20/255 in one channel. */
#define TX_N      8u
#define TX_CUBES  2u
#define TX_NS     256u
#define TX_TEXELS (6 * (TX_N * TX_N + (TX_N / 2) * (TX_N / 2)))
static uint8_t texel_cube[TX_TEXELS][4], texel_arr[TX_CUBES * TX_TEXELS][4];

struct cube_samples {          /* std140: the shaders' `Samples` block */
   uint32_t count[4];
   float dir[TX_NS][4];
   float want[TX_NS][4];
};
static struct cube_samples cube_samp, cube_arr_samp;

static void
texel_rgba(uint32_t cube, uint32_t face, uint32_t l, uint32_t x, uint32_t y, uint8_t p[4])
{
   const uint32_t step = 256u / (TX_N >> l);
   p[0] = (uint8_t)(20 * (6 * cube + face) + 10);
   p[1] = (uint8_t)(x * step + step / 2);
   p[2] = (uint8_t)(y * step + step / 2);
   p[3] = (uint8_t)(255 - 100 * l);
}

/* level-major, as the upload copies it: level l of all layers, then l + 1 */
static void
fill_texels(uint8_t (*dst)[4], uint32_t cubes)
{
   uint32_t n = 0;
   for (uint32_t l = 0; l < 2; l++)
      for (uint32_t layer = 0; layer < 6 * cubes; layer++)
         for (uint32_t y = 0; y < (TX_N >> l); y++)
            for (uint32_t x = 0; x < (TX_N >> l); x++)
               texel_rgba(layer / 6, layer % 6, l, x, y, dst[n++]);
}

/* Vulkan cube face selection: face f's direction at face coordinates
 * (sc, tc), |ma| = 1 (layers +X, -X, +Y, -Y, +Z, -Z) */
static void
face_dir(int f, double sc, double tc, double d[3])
{
   switch (f) {
   case 0: d[0] = 1;   d[1] = -tc; d[2] = -sc; break;
   case 1: d[0] = -1;  d[1] = -tc; d[2] = sc;  break;
   case 2: d[0] = sc;  d[1] = 1;   d[2] = tc;  break;
   case 3: d[0] = sc;  d[1] = -1;  d[2] = -tc; break;
   case 4: d[0] = sc;  d[1] = -tc; d[2] = 1;   break;
   default: d[0] = -sc; d[1] = -tc; d[2] = -1; break;
   }
}

/* the face of direction d (its major axis; axis `skip` excluded when >= 0)
 * and the face coordinates s, t in [0, 1]; on a tie z wins over y over x, the
 * spec's recommended order (no sample or tap here lands on one) */
static int
dir_face(const double d[3], int skip, double *s, double *t)
{
   int a = -1;
   for (int k = 2; k >= 0; k--)
      if (k != skip && (a < 0 || fabs(d[k]) > fabs(d[a])))
         a = k;
   const int f = 2 * a + (d[a] < 0);
   const double m = fabs(d[a]);
   double sc, tc;
   switch (f) {
   case 0: sc = -d[2]; tc = -d[1]; break;
   case 1: sc = d[2];  tc = -d[1]; break;
   case 2: sc = d[0];  tc = d[2];  break;
   case 3: sc = d[0];  tc = -d[2]; break;
   case 4: sc = d[0];  tc = -d[1]; break;
   default: sc = -d[0]; tc = -d[1]; break;
   }
   *s = 0.5 * (sc / m + 1.0);
   *t = 0.5 * (tc / m + 1.0);
   return f;
}

static void
texel_f(uint32_t cube, int face, uint32_t l, int32_t x, int32_t y, double o[4])
{
   uint8_t p[4];
   texel_rgba(cube, (uint32_t)face, l, (uint32_t)x, (uint32_t)y, p);
   for (int c = 0; c < 4; c++) o[c] = p[c] / 255.0;
}

/* The reference's neighbour rule: 0 the seamless one; for the check that the
 * samples tell it from wrong ones (cube_samples_sensitive), 1 clamps the tap
 * into its own face, 2 reads the other end of the neighbour's edge, 3 takes
 * the face's own corner texel for a corner tap and 4 the mean of the two
 * neighbours' corner texels. */
static int ref_mode;
static uint32_t ref_out;    /* taps past an edge the reference has read */
static uint32_t ref_corner; /* of them, taps past two edges (a corner) */

/* seamless tap (i, j) of face f, level l: a tap one past an edge is the texel
 * of the neighbouring face that holds the point of the shared edge at the
 * tap's position along it (found by direction, not by a table); a tap past
 * two edges is the mean of the three texels that meet at the corner -- the
 * spec's recommended corner rule (it allows others), which vortexpipe
 * implements */
static void
cube_tap_ref(uint32_t cube, int f, uint32_t l, int32_t i, int32_t j, double o[4])
{
   const int32_t n = (int32_t)(TX_N >> l);
   const bool iout = i < 0 || i >= n, jout = j < 0 || j >= n;
   if (!iout && !jout) { texel_f(cube, f, l, i, j, o); return; }
   ref_out++;
   if (ref_mode == 1) {
      texel_f(cube, f, l, i < 0 ? 0 : i >= n ? n - 1 : i, j < 0 ? 0 : j >= n ? n - 1 : j, o);
      return;
   }
   if (iout && jout) {
      ref_corner++;
      const int32_t ic = i < 0 ? 0 : n - 1, jc = j < 0 ? 0 : n - 1;
      double a[4], b[4], c[4];
      texel_f(cube, f, l, ic, jc, a);
      cube_tap_ref(cube, f, l, i, jc, b);
      cube_tap_ref(cube, f, l, ic, j, c);
      for (int k = 0; k < 4; k++)
         o[k] = ref_mode == 3 ? a[k] : ref_mode == 4 ? (b[k] + c[k]) / 2.0
                                                     : (a[k] + b[k] + c[k]) / 3.0;
      return;
   }
   const double sc = iout ? (i < 0 ? -1.0 : 1.0) : 2.0 * (i + 0.5) / n - 1.0;
   const double tc = jout ? (j < 0 ? -1.0 : 1.0) : 2.0 * (j + 0.5) / n - 1.0;
   double d[3], s2, t2;
   face_dir(f, sc, tc, d);
   const int f2 = dir_face(d, f / 2, &s2, &t2);
   int32_t i2 = (int32_t)floor(s2 * n), j2 = (int32_t)floor(t2 * n);
   i2 = i2 < 0 ? 0 : i2 >= n ? n - 1 : i2;
   j2 = j2 < 0 ? 0 : j2 >= n ? n - 1 : j2;
   if (ref_mode == 2) {
      /* the neighbour's coordinate across the edge is 0 or 1 exactly */
      if (s2 == 0.0 || s2 == 1.0) j2 = n - 1 - j2;
      else i2 = n - 1 - i2;
   }
   texel_f(cube, f2, l, i2, j2, o);
}

static void
cube_ref_level(uint32_t cube, int f, uint32_t l, double s, double t, double o[4])
{
   const double n = (double)(TX_N >> l), x = s * n - 0.5, y = t * n - 0.5;
   const int32_t i0 = (int32_t)floor(x), j0 = (int32_t)floor(y);
   const double a = x - i0, b = y - j0;
   for (int c = 0; c < 4; c++) o[c] = 0.0;
   for (int jj = 0; jj < 2; jj++)
      for (int ii = 0; ii < 2; ii++) {
         double tt[4];
         cube_tap_ref(cube, f, l, i0 + ii, j0 + jj, tt);
         const double w = (ii ? a : 1 - a) * (jj ? b : 1 - b);
         for (int c = 0; c < 4; c++) o[c] += w * tt[c];
      }
}

/* LINEAR, mipmap LINEAR, at the explicit LOD `lod` in [0, 1] */
static void
cube_ref_lod(uint32_t cube, const float dir[3], float lod, double o[4])
{
   const double d[3] = { dir[0], dir[1], dir[2] };
   double s, t, o1[4];
   const int f = dir_face(d, -1, &s, &t);
   cube_ref_level(cube, f, 0, s, t, o);
   if (lod > 0.0f) {
      cube_ref_level(cube, f, 1, s, t, o1);
      for (int c = 0; c < 4; c++) o[c] = (1.0 - lod) * o[c] + lod * o1[c];
   }
}

/* Every sample whose footprint leaves its face must fail the shader's check
 * (0.02 a channel) under either wrong neighbour rule, and every sample whose
 * footprint reaches a corner under either wrong corner rule, with a margin:
 * else the case could not tell a wrong neighbour table or corner rule from
 * the right one. The margin is 0.03, and 0.025 for the two-neighbour mean:
 * it moves the result by a third of what the own-texel rule does (at most
 * 0.029 with these texels, the corner tap at its heaviest), still above the
 * tolerance plus the filter's worst weight and LOD rounding (about 0.004). */
static bool
cube_samples_sensitive(const struct cube_samples *cs, uint32_t cubes)
{
   bool ok = true;
   for (uint32_t k = 0; k < cs->count[0]; k++) {
      double want[4], alt[4];
      ref_mode = 0;
      ref_out = ref_corner = 0;
      cube_ref_lod(k % cubes, cs->dir[k], cs->dir[k][3], want);
      if (!ref_out)
         continue;
      const int modes = ref_corner ? 4 : 2;
      for (int m = 1; m <= modes; m++) {
         ref_mode = m;
         cube_ref_lod(k % cubes, cs->dir[k], cs->dir[k][3], alt);
         double e = 0.0;
         for (int c = 0; c < 4; c++) e = fmax(e, fabs(alt[c] - want[c]));
         if (e < (m == 4 ? 0.025 : 0.03)) {
            fprintf(stderr, "FAILED: sample %u cannot tell %s rule %d (%.4f)\n", k,
                    m <= 2 ? "neighbour" : "corner", m, e);
            ok = false;
         }
      }
   }
   ref_mode = 0;
   return ok;
}

/* Face positions (in level-0 texels) whose footprint crosses each edge --
 * 0.05 texel inside it, so the footprint reaches 0.45 of a texel past it (the
 * outside tap weighs 0.45 at level 0, 0.475 at level 1) --
 * at two places along it; each corner, close to it so that the corner tap
 * weighs about 0.19 at level 0 (the corner rules differ in that tap only),
 * but off its diagonal (on it, the two edge taps weigh the same and a swapped
 * pair of neighbours would cancel); and two inside points. */
static const float edge_pos[][2] = {
   { 0.05f, 1.55f }, { 0.05f, 5.55f }, { 7.95f, 1.55f }, { 7.95f, 5.55f },
   { 1.55f, 0.05f }, { 5.55f, 0.05f }, { 1.55f, 7.95f }, { 5.55f, 7.95f },
   { 0.01f, 0.12f }, { 7.88f, 0.01f }, { 0.12f, 7.99f }, { 7.99f, 7.88f },
   { 2.95f, 3.70f }, { 4.30f, 5.15f },
};
_Static_assert(3 * 6 * sizeof(edge_pos) / sizeof(edge_pos[0]) <= TX_NS,
               "cube_texels needs more samples than the Samples block holds");

/* The sample list: every face position on every face at each LOD, sample k
 * on cube k mod `cubes`. */
static void
fill_samples(struct cube_samples *cs, uint32_t cubes, const float *lods, uint32_t nlods)
{
   const uint32_t npos = (uint32_t)(sizeof(edge_pos) / sizeof(edge_pos[0]));
   uint32_t k = 0;
   for (uint32_t li = 0; li < nlods; li++)
      for (int f = 0; f < 6; f++)
         for (uint32_t q = 0; q < npos; q++, k++) {
            if (k >= TX_NS) {
               fprintf(stderr, "FAILED: more than %u cube samples\n", TX_NS);
               exit(1);
            }
            double d[3];
            face_dir(f, 2.0 * edge_pos[q][0] / TX_N - 1.0, 2.0 * edge_pos[q][1] / TX_N - 1.0, d);
            float *dir = cs->dir[k];
            for (int c = 0; c < 3; c++) dir[c] = (float)d[c];
            dir[3] = lods[li];
            double o[4];
            cube_ref_lod(k % cubes, dir, lods[li], o);
            for (int c = 0; c < 4; c++) cs->want[k][c] = (float)o[c];
         }
   cs->count[0] = k;
}

static void
fill_patterns(void)
{
   for (uint32_t f = 0; f < 6; f++)
      for (uint32_t i = 0; i < 16; i++) {
         uint8_t *p = face_texels[f][i];
         p[0] = (uint8_t)(40 * f + 30);
         p[1] = (uint8_t)(25 * f + 5);
         p[2] = (uint8_t)(200 - 30 * f);
         p[3] = 255;
      }
   fill_texels(texel_cube, 1);
   fill_texels(texel_arr, TX_CUBES);
   static const float lods[] = { 0.0f, 0.5f, 1.0f };
   fill_samples(&cube_samp, 1, lods, 3);
   fill_samples(&cube_arr_samp, TX_CUBES, lods, 2);
}

int
main(int argc, char **argv)
{
   fill_patterns();
   if (!cube_samples_sensitive(&cube_samp, 1) ||
       !cube_samples_sensitive(&cube_arr_samp, TX_CUBES))
      return 1;

   struct texcase cases[] = {
      { "cube_faces", "cube_faces.frag.spv", VK_FORMAT_R8G8B8A8_UNORM,
        4, 4, 6, VK_IMAGE_VIEW_TYPE_CUBE, face_texels, sizeof(face_texels),
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_FILTER_NEAREST, 0.0f, 1, VK_SAMPLER_MIPMAP_MODE_NEAREST, NULL, 0 },
      { "cube_seamless", "cube_seamless.frag.spv", VK_FORMAT_R8G8B8A8_UNORM,
        4, 4, 6, VK_IMAGE_VIEW_TYPE_CUBE, face_texels, sizeof(face_texels),
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_FILTER_LINEAR, 0.0f, 1, VK_SAMPLER_MIPMAP_MODE_NEAREST, NULL, 0 },
      { "cube_lod_seam", "cube_lod_seam.frag.spv", VK_FORMAT_R8G8B8A8_UNORM,
        128, 128, 6, VK_IMAGE_VIEW_TYPE_CUBE, seam_texels, sizeof(seam_texels),
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_FILTER_LINEAR, 1000.0f, 1, VK_SAMPLER_MIPMAP_MODE_NEAREST, NULL, 0 },
      { "cube_texels", "cube_texels.frag.spv", VK_FORMAT_R8G8B8A8_UNORM,
        TX_N, TX_N, 6, VK_IMAGE_VIEW_TYPE_CUBE, texel_cube,
        sizeof(texel_cube), VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        VK_FILTER_LINEAR, 1.0f, 2, VK_SAMPLER_MIPMAP_MODE_LINEAR,
        &cube_samp, sizeof(cube_samp) },
      { "cube_array_texels", "cube_array_texels.frag.spv", VK_FORMAT_R8G8B8A8_UNORM,
        TX_N, TX_N, 6 * TX_CUBES, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, texel_arr,
        sizeof(texel_arr), VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        VK_FILTER_LINEAR, 1.0f, 2, VK_SAMPLER_MIPMAP_MODE_LINEAR,
        &cube_arr_samp, sizeof(cube_arr_samp) },
   };
   const char *bite_env = getenv("TEX_CUBE_BITE");
   const float bite = (bite_env && atoi(bite_env)) ? 1.0f : 0.0f;
   const VkSpecializationMapEntry bite_entry = { 0, 0, sizeof(float) };
   const VkSpecializationInfo bite_spec = { 1, &bite_entry, sizeof(float), &bite };
   const uint32_t ncases = (uint32_t)(sizeof(cases) / sizeof(cases[0]));

   const char *vs_path = (argc > 1) ? argv[1] : "tex_cube.vert.spv";
   for (uint32_t i = 0; i < ncases; i++)
      if ((uint32_t)argc > 2 + i)
         cases[i].fs_default = argv[2 + i];

   /* --- instance / device / queue --------------------------------- */
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-tex_cube",
      .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));

   uint32_t npd = 1;
   VkPhysicalDevice pd;
   CHECK(vkEnumeratePhysicalDevices(inst, &npd, &pd));
   if (npd == 0) { fprintf(stderr, "FAILED: no physical device\n"); return 1; }

   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s\n", props.deviceName);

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
   /* cube_array_texels samples a cube array */
   VkPhysicalDeviceFeatures have;
   vkGetPhysicalDeviceFeatures(pd, &have);
   if (!have.imageCubeArray) { fprintf(stderr, "FAILED: no imageCubeArray\n"); return 1; }
   VkPhysicalDeviceFeatures feats = { .imageCubeArray = VK_TRUE };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
      .pEnabledFeatures = &feats,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, qf, 0, &queue);

   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);

   /* --- shared render target / pass / readback -------------------- */
   VkImageCreateInfo imci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = FB_FORMAT,
      .extent = { WIDTH, HEIGHT, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img;
   CHECK(vkCreateImage(dev, &imci, NULL, &img));
   VkMemoryRequirements imr;
   vkGetImageMemoryRequirements(dev, img, &imr);
   uint32_t imt = find_mem(&mp, imr.memoryTypeBits, 0);
   if (imt == UINT32_MAX) { fprintf(stderr, "FAILED: no image memory\n"); return 1; }
   VkMemoryAllocateInfo imai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = imr.size, .memoryTypeIndex = imt,
   };
   VkDeviceMemory imem;
   CHECK(vkAllocateMemory(dev, &imai, NULL, &imem));
   CHECK(vkBindImageMemory(dev, img, imem, 0));

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = FB_FORMAT,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1, .layerCount = 1,
      },
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &ivci, NULL, &view));

   VkAttachmentDescription att = {
      .format = FB_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
   };
   VkAttachmentReference attref = {
      .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1, .pColorAttachments = &attref,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &att,
      .subpassCount = 1, .pSubpasses = &sub,
   };
   VkRenderPass rp;
   CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));

   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp, .attachmentCount = 1, .pAttachments = &view,
      .width = WIDTH, .height = HEIGHT, .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));

   const VkDeviceSize rb_bytes = (VkDeviceSize)WIDTH * HEIGHT * 4;
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = rb_bytes, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer rb;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &rb));
   VkMemoryRequirements bmr;
   vkGetBufferMemoryRequirements(dev, rb, &bmr);
   uint32_t bmt = find_mem(&mp, bmr.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   if (bmt == UINT32_MAX) { fprintf(stderr, "FAILED: no host memory\n"); return 1; }
   VkMemoryAllocateInfo bmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = bmr.size, .memoryTypeIndex = bmt,
   };
   VkDeviceMemory bmem;
   CHECK(vkAllocateMemory(dev, &bmai, NULL, &bmem));
   CHECK(vkBindBufferMemory(dev, rb, bmem, 0));

   /* --- shared vertex module, layout, command pool ------------------- */
   VkShaderModule vs = load_module(dev, vs_path);
   if (!vs) return 1;

   VkDescriptorSetLayoutBinding dslb[2] = {
      { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
      { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2, .pBindings = dslb,
   };
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

   VkCommandPoolCreateInfo cmpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = qf,
   };
   VkCommandPool cp;
   CHECK(vkCreateCommandPool(dev, &cmpci, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

   /* --- run every case -------------------------------------------- */
   unsigned failed = 0;
   for (uint32_t ci = 0; ci < ncases; ci++) {
      const struct texcase *c = &cases[ci];
      const uint32_t nlev = c->levels;

      VkSamplerCreateInfo sci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = c->filter, .minFilter = c->filter,
         .mipmapMode = c->mipmode,
         .maxLod = c->max_lod,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      };
      VkSampler sampler;
      CHECK(vkCreateSampler(dev, &sci, NULL, &sampler));

      VkImageCreateInfo tci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .format = c->fmt,
         .extent = { c->w, c->h, 1 }, .mipLevels = nlev, .arrayLayers = c->layers,
         .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .flags = c->flags,
      };
      VkImage tex;
      CHECK(vkCreateImage(dev, &tci, NULL, &tex));
      VkMemoryRequirements tmr;
      vkGetImageMemoryRequirements(dev, tex, &tmr);
      uint32_t tmt = find_mem(&mp, tmr.memoryTypeBits, 0);
      if (tmt == UINT32_MAX) { fprintf(stderr, "FAILED: no texture memory\n"); return 1; }
      VkMemoryAllocateInfo tmai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = tmr.size, .memoryTypeIndex = tmt,
      };
      VkDeviceMemory tmem;
      CHECK(vkAllocateMemory(dev, &tmai, NULL, &tmem));
      CHECK(vkBindImageMemory(dev, tex, tmem, 0));

      VkImageViewCreateInfo tvci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = tex, .viewType = c->viewtype, .format = c->fmt,
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = nlev, .layerCount = c->layers,
         },
      };
      VkImageView texview;
      CHECK(vkCreateImageView(dev, &tvci, NULL, &texview));

      VkBufferCreateInfo sbci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = c->bytes, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      VkBuffer sbuf;
      CHECK(vkCreateBuffer(dev, &sbci, NULL, &sbuf));
      VkMemoryRequirements smr;
      vkGetBufferMemoryRequirements(dev, sbuf, &smr);
      uint32_t smt = find_mem(&mp, smr.memoryTypeBits,
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      if (smt == UINT32_MAX) { fprintf(stderr, "FAILED: no staging memory\n"); return 1; }
      VkMemoryAllocateInfo smai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = smr.size, .memoryTypeIndex = smt,
      };
      VkDeviceMemory smem;
      CHECK(vkAllocateMemory(dev, &smai, NULL, &smem));
      CHECK(vkBindBufferMemory(dev, sbuf, smem, 0));
      void *sp;
      CHECK(vkMapMemory(dev, smem, 0, c->bytes, 0, &sp));
      memcpy(sp, c->data, c->bytes);
      vkUnmapMemory(dev, smem);

      /* binding 1: the sample list, when the case's shader reads one */
      VkBuffer ubuf = VK_NULL_HANDLE;
      VkDeviceMemory umem = VK_NULL_HANDLE;
      if (c->ubo) {
         VkBufferCreateInfo ubci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = c->ubo_bytes, .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
         };
         CHECK(vkCreateBuffer(dev, &ubci, NULL, &ubuf));
         VkMemoryRequirements umr;
         vkGetBufferMemoryRequirements(dev, ubuf, &umr);
         uint32_t umt = find_mem(&mp, umr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
         if (umt == UINT32_MAX) { fprintf(stderr, "FAILED: no uniform memory\n"); return 1; }
         VkMemoryAllocateInfo umai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = umr.size, .memoryTypeIndex = umt,
         };
         CHECK(vkAllocateMemory(dev, &umai, NULL, &umem));
         CHECK(vkBindBufferMemory(dev, ubuf, umem, 0));
         void *up;
         CHECK(vkMapMemory(dev, umem, 0, c->ubo_bytes, 0, &up));
         memcpy(up, c->ubo, c->ubo_bytes);
         vkUnmapMemory(dev, umem);
      }

      VkDescriptorPoolSize dps[2] = {
         { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1 },
         { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
      };
      VkDescriptorPoolCreateInfo dpci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = dps,
      };
      VkDescriptorPool dpool;
      CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl,
      };
      VkDescriptorSet dset;
      CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
      VkDescriptorImageInfo dii = {
         .sampler = sampler, .imageView = texview,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      VkDescriptorBufferInfo dbi = { .buffer = ubuf, .offset = 0, .range = c->ubo_bytes };
      VkWriteDescriptorSet wds[2] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
           .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
           .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
           .pImageInfo = &dii },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
           .dstSet = dset, .dstBinding = 1, .descriptorCount = 1,
           .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
           .pBufferInfo = &dbi },
      };
      vkUpdateDescriptorSets(dev, c->ubo ? 2 : 1, wds, 0, NULL);

      VkShaderModule fs = load_module(dev, c->fs_default);
      if (!fs) return 1;

      VkPipelineShaderStageCreateInfo stages[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main",
           .pSpecializationInfo = &bite_spec },
      };
      VkPipelineVertexInputStateCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      };
      VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      VkViewport vp = { 0, 0, (float)WIDTH, (float)HEIGHT, 0.0f, 1.0f };
      VkRect2D sc = { { 0, 0 }, { WIDTH, HEIGHT } };
      VkPipelineViewportStateCreateInfo vps = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1, .pViewports = &vp,
         .scissorCount = 1, .pScissors = &sc,
      };
      VkPipelineRasterizationStateCreateInfo rs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
         .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
      };
      VkPipelineMultisampleStateCreateInfo ms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      VkPipelineColorBlendAttachmentState cba = {
         .blendEnable = VK_FALSE,
         .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
      };
      VkPipelineColorBlendStateCreateInfo cb = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1, .pAttachments = &cba,
      };
      VkGraphicsPipelineCreateInfo gpci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = 2, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &ms, .pColorBlendState = &cb,
         .layout = pl, .renderPass = rp, .subpass = 0,
      };
      VkPipeline pipe;
      CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

      /* record: upload texture, render, copy out */
      VkCommandBufferBeginInfo cbbi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK(vkBeginCommandBuffer(cmd, &cbbi));

      VkImageMemoryBarrier to_dst = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = tex,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, nlev, 0, c->layers },
         .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                           0, NULL, 0, NULL, 1, &to_dst);

      /* the texels are packed level by level, each level's layers in order */
      VkBufferImageCopy tcopy[2];
      VkDeviceSize toff = 0;
      for (uint32_t l = 0; l < nlev; l++) {
         const uint32_t lw = c->w >> l, lh = c->h >> l;
         tcopy[l] = (VkBufferImageCopy) {
            .bufferOffset = toff,
            .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                  .mipLevel = l, .layerCount = c->layers },
            .imageExtent = { lw, lh, 1 },
         };
         toff += (VkDeviceSize)lw * lh * 4 * c->layers;
      }
      vkCmdCopyBufferToImage(cmd, sbuf, tex,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, nlev, tcopy);

      VkImageMemoryBarrier to_read = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = tex,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, nlev, 0, c->layers },
         .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
      };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                           0, NULL, 0, NULL, 1, &to_read);

      VkClearValue clear = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } };
      VkRenderPassBeginInfo rpbi = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb,
         .renderArea = { { 0, 0 }, { WIDTH, HEIGHT } },
         .clearValueCount = 1, .pClearValues = &clear,
      };
      vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl,
                              0, 1, &dset, 0, NULL);
      vkCmdDraw(cmd, 6, 1, 0, 0);
      vkCmdEndRenderPass(cmd);

      VkBufferImageCopy region = {
         .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                               .layerCount = 1 },
         .imageExtent = { WIDTH, HEIGHT, 1 },
      };
      vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             rb, 1, &region);
      CHECK(vkEndCommandBuffer(cmd));

      VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1, .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));

      uint8_t *px;
      CHECK(vkMapMemory(dev, bmem, 0, rb_bytes, 0, (void **)&px));
      unsigned green = 0, red = 0;
      for (uint32_t i = 0; i < WIDTH * HEIGHT; i++) {
         const uint8_t *p = px + (size_t)i * 4;
         if (p[1] > 200 && p[0] < 80 && p[2] < 80) green++;
         else if (p[0] > 200 && p[1] < 80 && p[2] < 80) red++;
      }
      vkUnmapMemory(dev, bmem);

      bool ok = (red == 0) && (green >= WIDTH * HEIGHT * 95u / 100u);
      printf("%s: %s (green=%u red=%u of %u)\n",
             c->name, ok ? "pass" : "FAIL", green, red, WIDTH * HEIGHT);
      if (!ok) failed++;

      vkDestroyPipeline(dev, pipe, NULL);
      vkDestroyShaderModule(dev, fs, NULL);
      vkDestroyDescriptorPool(dev, dpool, NULL);
      if (c->ubo) {
         vkFreeMemory(dev, umem, NULL);
         vkDestroyBuffer(dev, ubuf, NULL);
      }
      vkFreeMemory(dev, smem, NULL);
      vkDestroyBuffer(dev, sbuf, NULL);
      vkDestroyImageView(dev, texview, NULL);
      vkFreeMemory(dev, tmem, NULL);
      vkDestroyImage(dev, tex, NULL);
      vkDestroySampler(dev, sampler, NULL);
   }

   /* cleanup (best-effort; a smoke test exits anyway) */
   vkDestroyCommandPool(dev, cp, NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyDescriptorSetLayout(dev, dsl, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyFramebuffer(dev, fb, NULL);
   vkDestroyRenderPass(dev, rp, NULL);
   vkFreeMemory(dev, bmem, NULL);
   vkDestroyBuffer(dev, rb, NULL);
   vkFreeMemory(dev, imem, NULL);
   vkDestroyImage(dev, img, NULL);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);

   if (failed) {
      printf("FAILED (%u case(s))\n", failed);
      return 1;
   }
   printf("PASSED (cube map: all cases green)\n");
   return 0;
}
