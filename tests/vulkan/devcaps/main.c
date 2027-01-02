/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Which Vortex devices vortexpipe offers: every vortexpipe kernel is compiled for rv32ima_zfinx / rv64ima_zdinx, so a
 * device built without the RISC-V A extension cannot run them -- SimX stops at
 * the first AMO, and the RTL retires it as something else and renders wrong
 * pixels without a word. vortexpipe must refuse such a device when it opens it:
 * no physical device, and an error that says why.
 *
 *   default (A on, no VM -- the suite's own configuration): a vortexpipe device
 *     is offered and draws a triangle correctly. VM is not required: nothing in
 *     vortexpipe assumes an MMU, and the whole suite runs without one.
 *   --expect-refusal (Makefile NO_A=1, a device without A): no physical device
 *     is offered, and the log names the missing extension.
 *
 * The refusal is a mesa_loge; the log goes to a file (MESA_LOG_FILE) so that the
 * expected error is checked here instead of failing the harness, which treats
 * any "MESA: error" in a run's output as a failure.
 */
#include "../vkmini.h"
#include <math.h>

#define W 32u
#define H 32u
#define LOG "devcaps_mesa.log"
#define WANT "has no RISC-V A extension"

static bool
log_has(const char *needle, char *line, size_t n)
{
   FILE *f = fopen(LOG, "r");
   if (!f) return false;
   bool hit = false;
   while (fgets(line, (int)n, f)) {
      if (strstr(line, needle)) { hit = true; break; }
   }
   fclose(f);
   if (hit) {
      char *nl = strchr(line, '\n');
      if (nl) *nl = 0;
   }
   return hit;
}

/* Signed distance-ish edge function of the triangle in pixel units. */
static float
edge(float ax, float ay, float bx, float by, float px, float py)
{
   return ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) /
          sqrtf((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
}

static int
draw_and_check(vkm_t *m, const char *vs_path, const char *fs_path, long *wrong)
{
   vkm_image_t rt;
   if (vkm_image(m, &rt, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT))
      return -1;
   vkm_draw_t d = {
      .vs = vkm_module(m, vs_path), .fs = vkm_module(m, fs_path),
      .ncolor = 1, .color = { &rt },
      .cull = VK_CULL_MODE_NONE, .front = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .vertex_count = 3,
   };
   if (!d.vs || !d.fs || vkm_draw(m, &d)) return -1;
   static uint8_t px[W * H * 4];
   if (vkm_read(m, &rt, 4, px)) return -1;
   /* screen vertices of the shader's triangle (NDC*W/2 + W/2) */
   const float vx[3] = { 0.125f * W, 0.875f * W, 0.5f * W };
   const float vy[3] = { 0.125f * H, 0.125f * H, 0.875f * H };
   *wrong = 0;
   for (uint32_t y = 0; y < H; y++) {
      for (uint32_t x = 0; x < W; x++) {
         const float cx = x + 0.5f, cy = y + 0.5f;
         float e0 = edge(vx[0], vy[0], vx[1], vy[1], cx, cy);
         float e1 = edge(vx[1], vy[1], vx[2], vy[2], cx, cy);
         float e2 = edge(vx[2], vy[2], vx[0], vy[0], cx, cy);
         float in = fminf(e0, fminf(e1, e2)), out = -fmaxf(e0, fmaxf(e1, e2));
         const uint8_t *p = px + ((size_t)y * W + x) * 4;
         bool green = p[0] == 0 && p[1] == 255 && p[2] == 0;
         bool black = !p[0] && !p[1] && !p[2];
         /* all three edge functions agree in sign inside; skip the half-pixel
          * band around the edges, where the fill rule decides */
         bool inside = (e0 > 0 && e1 > 0 && e2 > 0) || (e0 < 0 && e1 < 0 && e2 < 0);
         if (inside && fabsf(in) >= 0.5f && fabsf(fmaxf(e0, fmaxf(e1, e2))) >= 0.5f && !green)
            (*wrong)++;
         else if (!inside && fminf(fabsf(e0), fminf(fabsf(e1), fabsf(e2))) >= 0.5f && !black)
            (*wrong)++;
         (void)out;
      }
   }
   vkDestroyShaderModule(m->dev, d.vs, NULL);
   vkDestroyShaderModule(m->dev, d.fs, NULL);
   vkm_image_free(m, &rt);
   return 0;
}

int
main(int argc, char **argv)
{
   const char *vs_path = argc > 1 ? argv[1] : "devcaps.vert.spv";
   const char *fs_path = argc > 2 ? argv[2] : "devcaps.frag.spv";
   const bool expect_refusal = argc > 3 && !strcmp(argv[3], "--expect-refusal");
   /* Mesa opens the log file only when it first logs: a run that logs nothing
    * (a full-featured device, e.g. the rtx5080 profile) leaves the file as the
    * last run in this directory wrote it -- after a NO_A=1 run, a stale refusal
    * that fails the default check. Start from no file. */
   remove(LOG);
   setenv("MESA_LOG_FILE", LOG, 1);
   vkm_t m;
   int n = vkm_instance(&m, "vortexpipe-devcaps");
   /* With the only driver refusing its device, the enumeration either reports
    * zero devices or (the loader, when no driver offers one) fails with
    * VK_ERROR_INITIALIZATION_FAILED; both mean no device to use. */
   const bool none = n == 0 || (n < 0 && expect_refusal && m.inst);
   if (n < 0 && !none) return 1;
   char line[512] = "";
   const bool refused_logged = log_has(WANT, line, sizeof line);
   bool ok;
   if (expect_refusal) {
      if (none && refused_logged) {
         /* the harness wants a "device:" line naming Vortex */
         printf("device: none -- the Vortex device was refused\n");
         printf("refusal logged: %s\n", strstr(line, "vortexpipe:") ? strstr(line, "vortexpipe:") : line);
         ok = true;
      } else {
         ok = false;
         printf("   %u physical device(s) offered by a device without the A extension%s\n",
                (unsigned)n, refused_logged ? "" : ", and no refusal logged");
         if (n > 0 && !vkm_device(&m)) {
            long wrong = -1;
            int r = draw_and_check(&m, vs_path, fs_path, &wrong);
            printf("   a triangle drawn on it anyway: %s%ld px wrong\n",
                   r ? "the draw failed; " : "", wrong);
         }
      }
   } else {
      ok = n > 0 && !refused_logged;
      if (!ok) {
         printf("   %d physical device(s); refusal logged: %s\n", n, refused_logged ? line : "no");
      } else if (vkm_device(&m)) {
         ok = false;
      } else {
         long wrong = 0;
         if (draw_and_check(&m, vs_path, fs_path, &wrong)) {
            ok = false;
         } else if (wrong) {
            printf("   triangle: %ld px wrong\n", wrong);
            ok = false;
         }
         ok = ok && strstr(m.name, "ortex") != NULL;
      }
   }
   printf(ok ? (expect_refusal ? "PASSED (devcaps: a device without the A extension is refused)\n"
                               : "PASSED (devcaps: the A-extension device without VM is offered "
                                 "and draws correctly)\n")
             : "FAILED (devcaps)\n");
   vkm_fini(&m);
   return ok ? 0 : 1;
}
