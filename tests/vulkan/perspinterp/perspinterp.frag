/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT */
#version 450

layout(location = 0) in  vec2 v_uv;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0) uniform sampler2D u_ramp;

void main()
{
   o_color = vec4(v_uv, texture(u_ramp, v_uv).r, 1.0);
}
