/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT */
#version 450

layout(location = 0) in float v_w;
layout(location = 0) out vec4 out_color;

void main()
{
   out_color = vec4(1.0, clamp(v_w / 256.0, 0.0, 1.0), 0.0, 1.0);
}
