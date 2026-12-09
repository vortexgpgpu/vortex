/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * One triangle whose vertices carry very different clip w (1, 8, 2): the same
 * screen triangle as w = 1 everywhere, but every attribute must now be
 * interpolated perspective-correctly. v_uv is (b1, b2) at the vertices, so the
 * interpolated value IS the perspective-correct barycentric pair. */
#version 450

layout(location = 0) out vec2 v_uv;

void main()
{
   const vec2 p[3] = vec2[](vec2(-0.9, -0.9), vec2(0.9, -0.9), vec2(-0.9, 0.9));
   const float w[3] = float[](1.0, 8.0, 2.0);
   const vec2 uv[3] = vec2[](vec2(0, 0), vec2(1, 0), vec2(0, 1));
   gl_Position = vec4(p[gl_VertexIndex] * w[gl_VertexIndex], 0.5 * w[gl_VertexIndex],
                      w[gl_VertexIndex]);
   v_uv = uv[gl_VertexIndex];
}
