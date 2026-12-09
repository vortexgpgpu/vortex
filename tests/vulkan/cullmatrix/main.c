/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Face culling and gl_FrontFacing over every state that decides them: cull
 * mode none / front / back, front face counter-clockwise / clockwise, viewport
 * height positive / negative (the y-flip that reverses every winding on screen). Each draw holds two triangles of
 * opposite winding, so each of the 12 combinations decides both facings.
 *
 * The expectation is the Vulkan rule itself, computed here: the signed area
 * a = -1/2 * sum(x_i*y_(i+1) - x_(i+1)*y_i) of the triangle in framebuffer
 * coordinates, after the viewport transform; a > 0 is front-facing for
 * VK_FRONT_FACE_COUNTER_CLOCKWISE, a < 0 for CLOCKWISE. The existing cull test
 * covers one triangle with one front face; a device that ignored the front face
 * (cull and facing on the area sign alone, the issue's report) passes half of
 * these and fails the other half.
 */
#include "../vkmini.h"

#define W 32u
#define H 32u

static const float NDC[6][2] = {
   { -0.9f, -0.6f }, { -0.1f, -0.6f }, { -0.5f, 0.6f },
   {  0.1f, -0.6f }, {  0.5f,  0.6f }, {  0.9f, -0.6f },
};

int
main(int argc, char **argv)
{
   const char *vs_path = argc > 1 ? argv[1] : "cullmatrix.vert.spv";
   const char *fs_path = argc > 2 ? argv[2] : "cullmatrix.frag.spv";
   vkm_t m;
   if (vkm_init(&m, "vortexpipe-cullmatrix")) return 1;
   vkm_image_t rt;
   if (vkm_image(&m, &rt, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return 1;
   VkShaderModule vs = vkm_module(&m, vs_path), fs = vkm_module(&m, fs_path);
   if (!vs || !fs) return 1;

   static const VkCullModeFlags culls[3] = { VK_CULL_MODE_NONE, VK_CULL_MODE_FRONT_BIT,
                                             VK_CULL_MODE_BACK_BIT };
   static const char *cname[3] = { "none", "front", "back" };
   static const VkFrontFace fronts[2] = { VK_FRONT_FACE_COUNTER_CLOCKWISE,
                                          VK_FRONT_FACE_CLOCKWISE };
   static const char *fname[2] = { "ccw", "cw" };
   static uint8_t px[W * H * 4];
   int bad = 0, total = 0;
   for (int vflip = 0; vflip < 2; vflip++) {
      for (int fi = 0; fi < 2; fi++) {
         for (int ci = 0; ci < 3; ci++) {
            VkViewport vp = vflip ? (VkViewport){ 0, (float)H, (float)W, -(float)H, 0, 1 }
                                  : (VkViewport){ 0, 0, (float)W, (float)H, 0, 1 };
            vkm_draw_t d = {
               .vs = vs, .fs = fs, .ncolor = 1, .color = { &rt },
               .cull = culls[ci], .front = fronts[fi], .viewport = vp, .vertex_count = 6,
            };
            if (vkm_draw(&m, &d) || vkm_read(&m, &rt, 4, px)) return 1;
            for (int t = 0; t < 2; t++) {
               float fx[3], fy[3], cx = 0, cy = 0;
               for (int k = 0; k < 3; k++) {
                  /* framebuffer = ndc * (extent/2) + (offset + extent/2) */
                  fx[k] = NDC[3 * t + k][0] * (vp.width * 0.5f) + (vp.x + vp.width * 0.5f);
                  fy[k] = NDC[3 * t + k][1] * (vp.height * 0.5f) + (vp.y + vp.height * 0.5f);
                  cx += fx[k] / 3.0f; cy += fy[k] / 3.0f;
               }
               float a = 0;
               for (int k = 0; k < 3; k++)
                  a += fx[k] * fy[(k + 1) % 3] - fx[(k + 1) % 3] * fy[k];
               a *= -0.5f;
               const bool front = (fronts[fi] == VK_FRONT_FACE_COUNTER_CLOCKWISE) ? a > 0 : a < 0;
               const bool culled = (culls[ci] == VK_CULL_MODE_FRONT_BIT && front) ||
                                   (culls[ci] == VK_CULL_MODE_BACK_BIT && !front);
               uint8_t want[3] = { 0, 0, 0 };
               if (!culled) {
                  want[0] = front ? 0 : 255;
                  want[1] = front ? 255 : 0;
                  want[2] = t == 0 ? 64 : 191;
               }
               /* the centroid and its four neighbours, all well inside */
               static const int off[5][2] = { { 0, 0 }, { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
               int wrong = 0; const uint8_t *got = NULL;
               for (int s = 0; s < 5; s++) {
                  const int x = (int)cx + off[s][0], y = (int)cy + off[s][1];
                  const uint8_t *p = px + ((size_t)y * W + x) * 4;
                  int db = (int)p[2] - want[2];
                  if (p[0] != want[0] || p[1] != want[1] || db < -1 || db > 1) {
                     wrong++; if (!got) got = p;
                  }
               }
               total++;
               if (wrong) {
                  bad++;
                  printf("   viewport %s, front %s, cull %s, triangle %d (area %+.0f): "
                         "want %s, got %u,%u,%u\n", vflip ? "y-flipped" : "normal", fname[fi],
                         cname[ci], t, a, culled ? "culled" : front ? "front (green)" : "back (red)",
                         got[0], got[1], got[2]);
               }
            }
         }
      }
   }
   if (!bad)
      printf("PASSED (cullmatrix: %d triangle cases, cull x front face x viewport sign)\n", total);
   else
      printf("FAILED (cullmatrix: %d of %d triangle cases wrong)\n", bad, total);
   vkDestroyShaderModule(m.dev, vs, NULL);
   vkDestroyShaderModule(m.dev, fs, NULL);
   vkm_image_free(&m, &rt);
   vkm_fini(&m);
   return bad ? 1 : 0;
}
