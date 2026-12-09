/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * mode 0: the flat vertex colour.
 * mode 1: a colour hashed from gl_PrimitiveID (geomff main.c primid_color), so
 *         a fragment that reads another primitive's record shows it.
 * mode 2: the flat vertex colour; even primitives spin first, so without an
 *         ordered merge a later layer's warp overtakes an earlier one's. The
 *         spin's result is folded in through a step that is always zero. */
#version 450

layout(location = 0) flat in vec4 v_col;
layout(location = 0) out vec4 out_color;

layout(push_constant) uniform PC { uint mode; } pc;

void main()
{
   if (pc.mode == 1u) {
      uint h = uint(gl_PrimitiveID) * 2654435761u;
      h ^= h >> 15;
      out_color = vec4(float(h & 0xffu), float((h >> 8) & 0xffu), float((h >> 16) & 0xffu), 255.0) / 255.0;
      return;
   }
   vec4 c = v_col;
   if (pc.mode == 2u) {
      float acc = gl_FragCoord.x * 0.001;
      int spins = ((gl_PrimitiveID & 1) == 0) ? 256 : 0;
      for (int i = 0; i < spins; i++)
         acc = fract(acc * 1.37 + 0.11);
      c.r += step(2.0, acc);
   }
   out_color = c;
}
