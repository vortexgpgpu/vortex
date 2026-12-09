/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * textureBias: one implicit-LOD sample with the shader's bias. */
#version 450

layout(push_constant) uniform PC {
   layout(offset = 96) float bias;
} pc;

layout(location = 0) in  vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D tex;

void main()
{
   out_color = texture(tex, v_uv, pc.bias);
}
