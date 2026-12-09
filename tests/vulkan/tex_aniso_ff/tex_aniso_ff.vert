/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * A quad from four corners in push constants (clip position, texture
 * coordinate), as two triangles; per-corner w gives a perspective plane. */
#version 450

layout(push_constant) uniform PC {
   vec4 pos[4];
   vec2 uv[4];
} pc;

layout(location = 0) out vec2 v_uv;

const int corner[6] = int[](0, 1, 2, 0, 2, 3);

void main()
{
   int c = corner[gl_VertexIndex];
   gl_Position = pc.pos[c];
   v_uv = pc.uv[c];
}
