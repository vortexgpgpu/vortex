/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * One triangle whose three clip-space positions come from the push constants. */
#version 450

layout(push_constant) uniform PC {
   vec4 pos[3];
} pc;

void main()
{
   gl_Position = pc.pos[gl_VertexIndex];
}
