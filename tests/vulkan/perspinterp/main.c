/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Perspective-correct interpolation under a large w spread.
 *
 * The device's barycentric planes are the source triangle's 2D-homogeneous edge
 * functions (gfx_setup.h setup_vary_planes): evaluated at a pixel, F_i / sum(F)
 * is the PERSPECTIVE-CORRECT barycentric of that pixel. The issue proposed
 * rebuilding those planes from the screen-space (divided) vertices, which makes
 * them affine in the screen: right for coverage, wrong for every smooth varying
 * and texture coordinate the moment the three w differ. This test pins the
 * design: with w = 1, 8, 2 the affine weights miss the correct ones by up to
 * almost half the range (119 of 255 codes).
 *
 * Reference, per pixel centre: screen-affine weights l_i, then
 * b_i = (l_i / w_i) / sum_j (l_j / w_j) -- what lavapipe computes. Checked: the
 * varying itself (R, G = b1, b2) and a texture coordinate (B = a linearly
 * filtered 64-texel ramp sampled at u = b1), at every pixel at least one pixel
 * inside every edge.
 */
#include "../vkmini.h"
#include <math.h>

#define W 64u
#define H 64u
#define RAMP 64u
#define TOL_V 2   /* R8 quantisation + interpolation rounding */
#define TOL_T 3   /* plus the filter's fixed-point weights */

static const float P[3][2] = { { -0.9f, -0.9f }, { 0.9f, -0.9f }, { -0.9f, 0.9f } };
static const float WC[3] = { 1.0f, 8.0f, 2.0f };

int
main(int argc, char **argv)
{
   const char *vs_path = argc > 1 ? argv[1] : "perspinterp.vert.spv";
   const char *fs_path = argc > 2 ? argv[2] : "perspinterp.frag.spv";
   vkm_t m;
   if (vkm_init(&m, "vortexpipe-perspinterp")) return 1;
   vkm_image_t rt, ramp;
   if (vkm_image(&m, &rt, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT) ||
       vkm_image(&m, &ramp, VK_FORMAT_R8G8B8A8_UNORM, RAMP, 1, 1,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return 1;
   uint8_t texels[RAMP * 4];
   for (uint32_t i = 0; i < RAMP; i++) {
      texels[4 * i + 0] = (uint8_t)(4 * i); texels[4 * i + 1] = 0;
      texels[4 * i + 2] = 0;                texels[4 * i + 3] = 255;
   }
   if (vkm_upload(&m, &ramp, texels, 4)) return 1;
   VkSampler smp;
   if (vkm_sampler(&m, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, &smp)) return 1;
   vkm_draw_t d = {
      .vs = vkm_module(&m, vs_path), .fs = vkm_module(&m, fs_path),
      .ncolor = 1, .color = { &rt },
      .cull = VK_CULL_MODE_NONE, .front = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .tex_view = ramp.view, .sampler = smp, .vertex_count = 3,
   };
   if (!d.vs || !d.fs || vkm_draw(&m, &d)) return 1;
   static uint8_t px[W * H * 4];
   if (vkm_read(&m, &rt, 4, px)) return 1;

   float sx[3], sy[3];
   for (int k = 0; k < 3; k++) {
      sx[k] = (P[k][0] + 1.0f) * 0.5f * W;
      sy[k] = (P[k][1] + 1.0f) * 0.5f * H;
   }
   const float area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0]);
   long checked = 0, badv = 0, badt = 0; int maxv = 0, maxt = 0;
   int fx = -1, fy = -1, ftx = -1, fty = -1;
   for (uint32_t y = 0; y < H; y++) {
      for (uint32_t x = 0; x < W; x++) {
         const float cx = x + 0.5f, cy = y + 0.5f;
         float l[3];
         bool inner = true;
         for (int k = 0; k < 3; k++) {
            const int a = (k + 1) % 3, b = (k + 2) % 3;
            const float e = (sx[b] - sx[a]) * (cy - sy[a]) - (sy[b] - sy[a]) * (cx - sx[a]);
            l[k] = e / area;
            const float len = sqrtf((sx[b] - sx[a]) * (sx[b] - sx[a]) +
                                    (sy[b] - sy[a]) * (sy[b] - sy[a]));
            if (e / (area > 0 ? 1.0f : -1.0f) / len < 1.0f) inner = false;
         }
         if (!inner) continue;
         const float q0 = l[0] / WC[0], q1 = l[1] / WC[1], q2 = l[2] / WC[2];
         const float b1 = q1 / (q0 + q1 + q2), b2 = q2 / (q0 + q1 + q2);
         const uint8_t *p = px + ((size_t)y * W + x) * 4;
         checked++;
         const int dv = (int)fmaxf(fabsf(p[0] - b1 * 255.0f), fabsf(p[1] - b2 * 255.0f));
         if (dv > maxv) maxv = dv;
         if (dv > TOL_V) { if (!badv) { fx = (int)x; fy = (int)y; } badv++; }
         const float t = b1 * RAMP - 0.5f;
         if (t >= 0.0f && t <= RAMP - 1.0f) {
            const int dt = (int)fabsf(p[2] - 4.0f * t);
            if (dt > maxt) maxt = dt;
            if (dt > TOL_T) { if (!badt) { ftx = (int)x; fty = (int)y; } badt++; }
         }
      }
   }
   const bool ok = checked > 100 && !badv && !badt;
   if (ok) {
      printf("PASSED (perspinterp: %ld px, varying max err %d, texture max err %d codes, "
             "w = 1/8/2)\n", checked, maxv, maxt);
   } else {
      if (badv) {
         const uint8_t *p = px + ((size_t)fy * W + fx) * 4;
         printf("   varying: %ld of %ld px off by > %d (max %d), first (%d,%d) = %u,%u\n",
                badv, checked, TOL_V, maxv, fx, fy, p[0], p[1]);
      }
      if (badt)
         printf("   texture coordinate: %ld px off by > %d (max %d), first (%d,%d)\n",
                badt, TOL_T, maxt, ftx, fty);
      printf("FAILED (perspinterp: %ld px checked; an affine (screen-linear) "
             "interpolation misses the reference by up to ~120 codes here)\n", checked);
   }
   vkDestroySampler(m.dev, smp, NULL);
   vkDestroyShaderModule(m.dev, d.vs, NULL);
   vkDestroyShaderModule(m.dev, d.fs, NULL);
   vkm_image_free(&m, &ramp);
   vkm_image_free(&m, &rt);
   vkm_fini(&m);
   return ok ? 0 : 1;
}
