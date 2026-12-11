/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Primitive order through the RASTER unit's record fetch. On a 1024x16 target
 * (eight 128-pixel bins in a row) one draw lays one coloured quad into each
 * bin, bin by bin, then one white quad over the whole target. With no
 * depth and no blending the last primitive wins, so every pixel must come out
 * white.
 *
 * The hazard this pins: the unit walks the bins in order and fetches each
 * bin's primitive records through the rcache. The white quad's records are
 * fetched in bin 0 and stay cached; in every later bin the coloured quad's two
 * records are fetched for the first time (misses) while the white quad's hit
 * (all four pids fit the unit's window of seven in flight), so a
 * record buffer that forwards records in completion order hands the white quad
 * to the rasterizer first and the coloured quad lands on top of it. The unit must
 * deliver a bin's records in pid order (the record buffer is a reorder buffer:
 * SimX raster_core, RTL VX_raster_mem); VX_DBG_RASTER_OOO restores arrival
 * order, the known-bad control, under which this test fails.
 */
#include "../vkmini.h"

#define W 1024u
#define H 16u
#define BIN 128u

int
main(int argc, char **argv)
{
   const char *vs_path = argc > 1 ? argv[1] : "rastorder.vert.spv";
   const char *fs_path = argc > 2 ? argv[2] : "rastorder.frag.spv";
   vkm_t m;
   if (vkm_init(&m, "vortexpipe-rastorder")) return 1;
   vkm_image_t rt;
   if (vkm_image(&m, &rt, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return 1;
   VkShaderModule vs = vkm_module(&m, vs_path), fs = vkm_module(&m, fs_path);
   if (!vs || !fs) return 1;

   static uint8_t px[W * H * 4];
   vkm_draw_t d = { .vs = vs, .fs = fs, .ncolor = 1, .color = { &rt }, .vertex_count = 9 * 6 };
   if (vkm_draw(&m, &d) || vkm_read(&m, &rt, 4, px)) return 1;

   unsigned bad = 0, bad_bin[W / BIN] = { 0 };
   int fx = -1, fy = -1;
   for (unsigned y = 0; y < H; y++) {
      for (unsigned x = 0; x < W; x++) {
         const uint8_t *p = px + ((size_t)y * W + x) * 4;
         if (p[0] != 255 || p[1] != 255 || p[2] != 255 || p[3] != 255) {
            if (!bad) { fx = (int)x; fy = (int)y; }
            bad++; bad_bin[x / BIN]++;
         }
      }
   }
   for (unsigned b = 0; b < W / BIN; b++)
      printf("bin %u: %u px not white\n", b, bad_bin[b]);
   if (!bad) {
      printf("PASSED (rastorder: %u px, the last primitive wins in all %u bins)\n", W * H, W / BIN);
   } else {
      const uint8_t *p = px + ((size_t)fy * W + fx) * 4;
      printf("FAILED (rastorder: %u of %u px not white; first (%d,%d) = %u,%u,%u,%u: an earlier "
             "primitive landed on top of the last)\n", bad, W * H, fx, fy, p[0], p[1], p[2], p[3]);
   }
   vkDestroyShaderModule(m.dev, vs, NULL);
   vkDestroyShaderModule(m.dev, fs, NULL);
   vkm_image_free(&m, &rt);
   vkm_fini(&m);
   return bad ? 1 : 0;
}
