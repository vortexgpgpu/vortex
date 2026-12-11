/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Two triangles over exactly the 16x16 target (no vertex outside it). */
#version 450

void main()
{
   const vec2 p[6] = vec2[](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
                            vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0));
   gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
}
