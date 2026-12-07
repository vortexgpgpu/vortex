/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT */
#version 450

void main()
{
   const vec2 p[3] = vec2[](vec2(-0.75, -0.75), vec2(0.75, -0.75), vec2(0.0, 0.75));
   gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
}
