/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * A ground plane in perspective: the near edge spans the bottom of the frame at
 * w = 1, the far edge a horizon line 80% of the way up at w = 8, so the
 * perspective-correct texture coordinates compress toward the top. u runs over
 * one repeat across the near edge, v over 16 repeats into the distance: on a
 * 128-pixel frame and a 512-texel texture the footprint's anisotropy is about 2
 * at the bottom and far past 16 near the horizon. */
#version 450

layout(location = 0) out vec2 v_uv;

const float WF = 8.0;
const float HZ = -0.6;
vec4 pos[4] = vec4[](
   vec4(-1.0, 1.0, 0.5, 1.0), vec4(1.0, 1.0, 0.5, 1.0),
   vec4(1.0 * WF, HZ * WF, 0.5 * WF, WF), vec4(-1.0 * WF, HZ * WF, 0.5 * WF, WF));
vec2 uvs[4] = vec2[](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(WF, 16.0), vec2(0.0, 16.0));
int idx[6] = int[](0, 1, 2, 0, 2, 3);

void main()
{
   int i = idx[gl_VertexIndex];
   gl_Position = pos[i];
   v_uv = uvs[i];
}
