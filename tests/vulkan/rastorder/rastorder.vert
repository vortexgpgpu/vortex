/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * 9 quads (two triangles each) as one triangle list, positions from the
 * vertex index on a 1024x16 target (eight 128-pixel bins in a row). Quads 0..7:
 * one coloured quad inside each bin, bin by bin. Quad 8: white, covering the
 * whole target, drawn last. */
#version 450

layout(location = 0) flat out vec4 v_color;

void main()
{
   const vec2 extent = vec2(1024.0, 16.0);
   const vec2 corner[6] = vec2[](vec2(0, 0), vec2(1, 0), vec2(0, 1),
                                 vec2(1, 0), vec2(1, 1), vec2(0, 1));
   const int q = gl_VertexIndex / 6;
   vec2 lo, hi;
   if (q < 8) {
      lo = vec2(float(128 * q + 16), 2.0);
      hi = lo + vec2(96.0, 12.0);
      v_color = vec4(float(q + 1) / 16.0, 0.0, 0.25, 1.0);
   } else {
      lo = vec2(0.0);
      hi = extent;
      v_color = vec4(1.0);
   }
   const vec2 p = mix(lo, hi, corner[gl_VertexIndex % 6]);
   gl_Position = vec4(p / extent * 2.0 - 1.0, 0.0, 1.0);
}
