/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * UNORM8 colour store rounding. The fragment
 * wrapper converts each float channel to its byte before the fixed-function
 * merger stores it; Vulkan rounds that conversion to the nearest code. The issue
 * found it truncating (q*255 >> 24), which loses one code on every value whose
 * fraction is >= 1/2 -- invisible in most images, an LSB shift against lavapipe
 * everywhere. Every code 0..254 is written here with fractions on both sides of
 * one half, on the output merger (FF_OM), so that conversion is the one under
 * test.
 */
#include "../vkmini.h"

#define W 64u
#define H 4u

int
main(int argc, char **argv)
{
   const char *vs_path = argc > 1 ? argv[1] : "unorm_round.vert.spv";
   const char *fs_path = argc > 2 ? argv[2] : "unorm_round.frag.spv";
   vkm_t m;
   if (vkm_init(&m, "vortexpipe-unorm_round")) return 1;
   vkm_image_t rt;
   if (vkm_image(&m, &rt, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return 1;
   vkm_draw_t d = {
      .vs = vkm_module(&m, vs_path), .fs = vkm_module(&m, fs_path),
      .ncolor = 1, .color = { &rt },
      .cull = VK_CULL_MODE_NONE, .front = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .vertex_count = 3,
   };
   if (!d.vs || !d.fs || vkm_draw(&m, &d)) return 1;
   static uint8_t px[W * H * 4];
   if (vkm_read(&m, &rt, 4, px)) return 1;
   static const char ch[4] = { 'R', 'G', 'B', 'A' };
   static const int up[4] = { 0, 1, 0, 1 };   /* fraction above one half */
   long bad[4] = { 0, 0, 0, 0 }, low[4] = { 0, 0, 0, 0 };
   int first[4] = { -1, -1, -1, -1 };
   for (uint32_t y = 0; y < H; y++) {
      for (uint32_t x = 0; x < W; x++) {
         int c = (int)(4 * x + y); if (c > 254) c = 254;
         const uint8_t *p = px + ((size_t)y * W + x) * 4;
         for (int k = 0; k < 4; k++) {
            const int want = c + up[k];
            if (p[k] != want) {
               if (!bad[k]) first[k] = c;
               bad[k]++;
               if (p[k] == want - 1) low[k]++;
            }
         }
      }
   }
   const bool ok = !bad[0] && !bad[1] && !bad[2] && !bad[3];
   if (ok) {
      printf("PASSED (unorm_round: codes 0..254 with fractions .30/.70/.45/.55 all "
             "rounded to nearest)\n");
   } else {
      for (int k = 0; k < 4; k++) {
         if (bad[k])
            printf("   %c: %ld of %u px wrong%s, first at code %d\n", ch[k], bad[k], W * H,
                   low[k] == bad[k] ? " (each one code low: truncated, not rounded)" : "",
                   first[k]);
      }
      printf("FAILED (unorm_round)\n");
   }
   vkDestroyShaderModule(m.dev, d.vs, NULL);
   vkDestroyShaderModule(m.dev, d.fs, NULL);
   vkm_image_free(&m, &rt);
   vkm_fini(&m);
   return ok ? 0 : 1;
}
