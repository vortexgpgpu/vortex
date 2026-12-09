/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Signed quad derivatives at EVERY pixel.
 *
 * The device takes dFdx/dFdy by swapping values between the lanes of a pixel
 * quad; the lane holding the far pixel of a pair subtracts the other way, so the
 * derivative points the same way across the quad. Which pixel of its quad a lane
 * holds is its SIMD lane id. vortexpipe read it from the CTA thread index
 * instead, and a fragment warp the RASTER unit pushes is not a CTA: on the RTL
 * that CSR returns bits of the warp's fragment stamp, so the sign of the
 * derivative followed the pixel position and half the screen came out negated.
 * SimX gives a pushed fragment warp a thread index equal to its lane (modulo a
 * whole-quad block), which is why no SimX run ever saw it; this test has to run
 * on rtlsim too.
 *
 * deriv checks three points; this checks every pixel, fine and coarse, and the
 * consumers of the same shuffle that do not see the sign (fwidth, implicit LOD).
 */
#include "../vkmini.h"

#define SIZE 32u        /* target is SIZE x SIZE */
#define TEX  (2u * SIZE) /* level 0: two texels per pixel -> implicit LOD 1 */
#define TOL  1

int
main(int argc, char **argv)
{
   const char *vs_path = argc > 1 ? argv[1] : "quadderiv.vert.spv";
   const char *fs_path = argc > 2 ? argv[2] : "quadderiv.frag.spv";
   vkm_t m;
   if (vkm_init(&m, "vortexpipe-quadderiv")) return 1;

   vkm_image_t rt, tex;
   if (vkm_image(&m, &rt, VK_FORMAT_R8G8B8A8_UNORM, SIZE, SIZE, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return 1;
   uint32_t levels = 0;
   for (uint32_t s = TEX; s; s >>= 1) levels++;
   if (vkm_image(&m, &tex, VK_FORMAT_R8G8B8A8_UNORM, TEX, TEX, levels,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return 1;
   VkClearColorValue lv[16];
   for (uint32_t l = 0; l < levels; l++) {
      float v = 0.2f * (float)(l + 1);
      if (v > 1.0f) v = 1.0f;
      lv[l] = (VkClearColorValue){ .float32 = { v, v, v, 1.0f } };
   }
   if (vkm_clear_levels(&m, &tex, lv)) return 1;
   VkSampler smp;
   if (vkm_sampler(&m, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, &smp)) return 1;

   float size = (float)SIZE;
   vkm_draw_t d = {
      .vs = vkm_module(&m, vs_path), .fs = vkm_module(&m, fs_path),
      .ncolor = 1, .color = { &rt },
      .cull = VK_CULL_MODE_NONE, .front = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .push = &size, .push_size = sizeof size,
      .tex_view = tex.view, .sampler = smp,
      .vertex_count = 6,
   };
   if (!d.vs || !d.fs || vkm_draw(&m, &d)) return 1;
   static uint8_t px[SIZE * SIZE * 4];
   if (vkm_read(&m, &rt, 4, px)) return 1;

   /* 0.75 -> 191, 0.5 -> 127/128, level 1 = 0.4 -> 102 */
   const int want[4] = { 191, 191, 128, 102 };
   const char *what[4] = { "dFdx", "dFdy", "fwidth", "implicit-LOD texel" };
   long bad[4] = { 0, 0, 0, 0 }, negated[2] = { 0, 0 };
   int first[4][2];
   for (uint32_t y = 0; y < SIZE; y++) {
      for (uint32_t x = 0; x < SIZE; x++) {
         const uint8_t *p = px + ((size_t)y * SIZE + x) * 4;
         for (int c = 0; c < 4; c++) {
            int dv = (int)p[c] - want[c];
            if (dv < -TOL || dv > TOL) {
               if (!bad[c]) { first[c][0] = (int)x; first[c][1] = (int)y; }
               bad[c]++;
               if (c < 2 && p[c] >= 63 && p[c] <= 65) negated[c]++;
            }
         }
      }
   }
   bool ok = !bad[0] && !bad[1] && !bad[2] && !bad[3];
   if (ok) {
      printf("PASSED (quadderiv: dFdx/dFdy fine+coarse +1, fwidth 1, implicit LOD 1 "
             "at all %u px)\n", SIZE * SIZE);
   } else {
      for (int c = 0; c < 4; c++) {
         if (!bad[c]) continue;
         const uint8_t *p = px + ((size_t)first[c][1] * SIZE + first[c][0]) * 4;
         printf("   %s: %ld of %u px wrong%s, first (%d,%d) = %u, want %d\n", what[c],
                bad[c], SIZE * SIZE,
                (c < 2 && negated[c] == bad[c]) ? " (all of them NEGATED: the near/far "
                                                  "lane of the quad pair was chosen wrong)" : "",
                first[c][0], first[c][1], p[c], want[c]);
      }
      printf("FAILED (quadderiv)\n");
   }
   vkDestroySampler(m.dev, smp, NULL);
   vkDestroyShaderModule(m.dev, d.vs, NULL);
   vkDestroyShaderModule(m.dev, d.fs, NULL);
   vkm_image_free(&m, &tex);
   vkm_image_free(&m, &rt);
   vkm_fini(&m);
   return ok ? 0 : 1;
}
