/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Two triangles covering the whole target; v_uv is the pixel position over the
 * target size (0..1), so it is exactly linear in screen space. */
#version 450

layout(location = 0) out vec2 v_uv;

void main()
{
   const vec2 p[6] = vec2[](vec2(-1, -1), vec2( 1, -1), vec2(-1,  1),
                            vec2(-1,  1), vec2( 1, -1), vec2( 1,  1));
   vec2 q = p[gl_VertexIndex];
   v_uv = q * 0.5 + 0.5;
   gl_Position = vec4(q, 0.0, 1.0);
}
