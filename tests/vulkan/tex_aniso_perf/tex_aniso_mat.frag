/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * A Q2RTX-style material lookup on the ground plane: albedo and a tangent-space
 * normal map, both anisotropic, the normal map at twice the frequency, lit by a
 * directional light with an ambient term. */
#version 450

layout(location = 0) in  vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D albedo;
layout(set = 0, binding = 1) uniform sampler2D normalmap;

void main()
{
   vec3 a = texture(albedo, v_uv).rgb;
   vec3 n = normalize(texture(normalmap, v_uv * 2.0).xyz * 2.0 - 1.0);
   vec3 l = normalize(vec3(0.4, 0.5, 0.75));
   float d = max(dot(n, l), 0.0);
   out_color = vec4(a * (0.25 + 0.85 * d), 1.0);
}
