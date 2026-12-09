/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Two overlapping quads at different depths, far one first: vertices 0..5 are
 * the far quad (left 3/4, depth 0.75, id 0), 6..11 the near one (right 3/4,
 * depth 0.25, id 1). */
#version 450

layout(location = 0) flat out int v_id;

void main()
{
   const vec2 p[6] = vec2[](vec2(0, 0), vec2(1, 0), vec2(0, 1),
                            vec2(0, 1), vec2(1, 0), vec2(1, 1));
   int q = gl_VertexIndex / 6;
   vec2 c = p[gl_VertexIndex % 6];
   float x0 = q == 0 ? -1.0 : -0.5;
   gl_Position = vec4(x0 + c.x * 1.5, -1.0 + c.y * 2.0, q == 0 ? 0.75 : 0.25, 1.0);
   v_id = q;
}
