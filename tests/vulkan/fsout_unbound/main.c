/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Fragment colour outputs with no attachment behind them. Vulkan discards an
 * output whose location has no colour attachment; the outputs that do have one
 * must still render, on the device.
 *
 *   pass 1: one attachment + depth (test LESS, write on); the shader writes
 *           outputs 0 and 3. Counted as 4 colour outputs, this would be a
 *           "multi-attachment, depth-writing" draw, which merges in software,
 *           so every depth-writing draw of a shader that declares an extra
 *           output (zink does) would lose the output merger; and an output at
 *           or past the merger's limit must not fail the whole shader (under
 *           STRICT every draw with it would be a no-op).
 *   pass 2: two attachments, the shader writes outputs 0, 1 and 2: 2 is past the
 *           attachment count.
 *   pass 3: the same shader with all three attachments bound (the merger's
 *           three-attachment export, for comparison with pass 2).
 *   pass 4: attachments 0, 1, unused, 3; the shader writes outputs 0..3: the
 *           discarded output sits between bound ones.
 *
 * FF_OM (Makefile) fails the run if any draw merges in software; the pixels and
 * the depth are checked here: far quad left, near quad right, overlap = near.
 * Passes 2-4 test (LESS_OR_EQUAL, no write) against the depth pass 1 left, so
 * the overlap is decided by depth, not by the order the two quads arrive in --
 * this test is about which outputs are exported, and primitive order is
 * gfx-iaasm's subject.
 */
#include "../vkmini.h"
#include <math.h>

#define W 32u
#define H 16u

/* Which quad covers column x: far = [0, 3W/4), near = [W/4, W); near wins. */
static int
expect_id(uint32_t x)
{
   return x >= W / 4 ? 1 : 0;
}

static bool
check_rgba(const uint8_t *px, const uint8_t want[2][4], const char *label)
{
   long bad = 0; int fx = -1, fy = -1;
   int x0 = W, x1 = -1, y0 = H, y1 = -1;
   for (uint32_t y = 0; y < H; y++) {
      for (uint32_t x = 0; x < W; x++) {
         const uint8_t *p = px + ((size_t)y * W + x) * 4;
         const uint8_t *e = want[expect_id(x)];
         if (memcmp(p, e, 4)) {
            if (!bad) { fx = (int)x; fy = (int)y; }
            bad++;
            if ((int)x < x0) x0 = (int)x;
            if ((int)x > x1) x1 = (int)x;
            if ((int)y < y0) y0 = (int)y;
            if ((int)y > y1) y1 = (int)y;
         }
      }
   }
   if (bad) {
      const uint8_t *p = px + ((size_t)fy * W + fx) * 4;
      const uint8_t *e = want[expect_id((uint32_t)fx)];
      printf("   %s: %ld px wrong in x %d..%d y %d..%d, first (%d,%d) = %u,%u,%u,%u "
             "want %u,%u,%u,%u\n", label, bad, x0, x1, y0, y1, fx, fy,
             p[0], p[1], p[2], p[3], e[0], e[1], e[2], e[3]);
      /* the wrong rows as a map: '#' wrong, '.' right */
      for (int y = y0; y <= y1; y++) {
         char row[W + 1];
         for (uint32_t x = 0; x < W; x++) {
            const uint8_t *q = px + ((size_t)y * W + x) * 4;
            row[x] = memcmp(q, want[expect_id(x)], 4) ? '#' : '.';
         }
         row[W] = 0;
         printf("     y=%2d %s\n", y, row);
      }
   }
   return bad == 0;
}

int
main(int argc, char **argv)
{
   const char *vs_path  = argc > 1 ? argv[1] : "fsout_unbound.vert.spv";
   const char *fs1_path = argc > 2 ? argv[2] : "fsout_one.frag.spv";
   const char *fs2_path = argc > 3 ? argv[3] : "fsout_two.frag.spv";
   const char *fs4_path = argc > 4 ? argv[4] : "fsout_four.frag.spv";
   vkm_t m;
   if (vkm_init(&m, "vortexpipe-fsout_unbound")) return 1;
   const VkImageUsageFlags cu = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   vkm_image_t c0, c1, c2, z;
   if (vkm_image(&m, &c0, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1, cu, VK_IMAGE_ASPECT_COLOR_BIT) ||
       vkm_image(&m, &c1, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1, cu, VK_IMAGE_ASPECT_COLOR_BIT) ||
       vkm_image(&m, &c2, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1, cu, VK_IMAGE_ASPECT_COLOR_BIT) ||
       vkm_image(&m, &z, VK_FORMAT_D32_SFLOAT, W, H, 1,
                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT))
      return 1;
   VkShaderModule vs = vkm_module(&m, vs_path);
   VkShaderModule fs1 = vkm_module(&m, fs1_path);
   VkShaderModule fs2 = vkm_module(&m, fs2_path);
   VkShaderModule fs4 = vkm_module(&m, fs4_path);
   if (!vs || !fs1 || !fs2 || !fs4) return 1;

   static const uint8_t red_green[2][4]  = { { 255, 0, 0, 255 }, { 0, 255, 0, 255 } };
   static const uint8_t blue_yellow[2][4] = { { 0, 0, 255, 255 }, { 255, 255, 0, 255 } };
   static const uint8_t constant[2][4]    = { { 51, 102, 153, 204 }, { 51, 102, 153, 204 } };
   static const uint8_t magenta_cyan[2][4] = { { 255, 0, 255, 255 }, { 0, 255, 255, 255 } };
   static uint8_t px[W * H * 4];
   static float zd[W * H];
   bool ok = true;

   /* pass 1: attachment 0 + depth, outputs 0 and 3 */
   vkm_draw_t d1 = {
      .vs = vs, .fs = fs1, .ncolor = 1, .color = { &c0 }, .depth = &z,
      .depth_test = true, .depth_write = true,
      .cull = VK_CULL_MODE_NONE, .front = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .vertex_count = 12, .clear_depth = 1.0f,
   };
   if (vkm_draw(&m, &d1) || vkm_read(&m, &c0, 4, px) || vkm_read(&m, &z, 4, zd)) return 1;
   ok &= check_rgba(px, red_green, "pass 1 (outputs 0+3, attachment 0) colour");
   long zbad = 0;
   for (uint32_t i = 0; i < W * H; i++) {
      float want = expect_id(i % W) ? 0.25f : 0.75f;
      if (fabsf(zd[i] - want) > 1e-6f) zbad++;
   }
   if (zbad) {
      printf("   pass 1 depth: %ld px wrong (want 0.75 far / 0.25 near)\n", zbad);
      ok = false;
   }

   /* pass 2: attachments 0 and 1, outputs 0, 1, 2 */
   vkm_draw_t d2 = {
      .vs = vs, .fs = fs2, .ncolor = 2, .color = { &c0, &c1 }, .depth = &z,
      .depth_test = true, .depth_write = false, .depth_lequal = true, .depth_load = true,
      .cull = VK_CULL_MODE_NONE, .front = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .vertex_count = 12,
   };
   if (vkm_draw(&m, &d2) || vkm_read(&m, &c0, 4, px)) return 1;
   /* against pass 1's depth: each quad passes exactly where it is the nearest,
    * so the near quad covers the overlap whatever order the quads merge in */
   ok &= check_rgba(px, red_green, "pass 2 (outputs 0+1+2, attachments 0+1) attachment 0");
   if (vkm_read(&m, &c1, 4, px)) return 1;
   ok &= check_rgba(px, blue_yellow, "pass 2 attachment 1");

   /* pass 3: attachments 0, 1, 2 all bound, outputs 0, 1, 2 */
   vkm_draw_t d3 = d2;
   d3.ncolor = 3; d3.color[2] = &c2;
   if (vkm_draw(&m, &d3) || vkm_read(&m, &c0, 4, px)) return 1;
   ok &= check_rgba(px, red_green, "pass 3 (outputs 0+1+2, attachments 0+1+2) attachment 0");
   if (vkm_read(&m, &c1, 4, px)) return 1;
   ok &= check_rgba(px, blue_yellow, "pass 3 attachment 1");
   if (vkm_read(&m, &c2, 4, px)) return 1;
   ok &= check_rgba(px, constant, "pass 3 attachment 2");

   /* pass 4: attachments 0, 1, unused, 3 (c2 in slot 3), outputs 0..3 */
   vkm_draw_t d4 = d2;
   d4.fs = fs4; d4.ncolor = 4; d4.color[2] = NULL; d4.color[3] = &c2;
   if (vkm_draw(&m, &d4) || vkm_read(&m, &c0, 4, px)) return 1;
   ok &= check_rgba(px, red_green, "pass 4 (outputs 0..3, slot 2 unused) attachment 0");
   if (vkm_read(&m, &c1, 4, px)) return 1;
   ok &= check_rgba(px, blue_yellow, "pass 4 attachment 1");
   if (vkm_read(&m, &c2, 4, px)) return 1;
   ok &= check_rgba(px, magenta_cyan, "pass 4 attachment 3");

   printf(ok ? "PASSED (fsout_unbound: outputs without an attachment discarded, the "
               "rest merged; depth exact)\n"
             : "FAILED (fsout_unbound)\n");
   vkDestroyShaderModule(m.dev, vs, NULL);
   vkDestroyShaderModule(m.dev, fs1, NULL);
   vkDestroyShaderModule(m.dev, fs2, NULL);
   vkDestroyShaderModule(m.dev, fs4, NULL);
   vkm_image_free(&m, &z);
   vkm_image_free(&m, &c2);
   vkm_image_free(&m, &c1);
   vkm_image_free(&m, &c0);
   vkm_fini(&m);
   return ok ? 0 : 1;
}
