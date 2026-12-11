/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * gl_FragCoord as exact UNORM8 codes: R = x & 255, G = y & 255, B = x >> 8 | (y >> 8) << 4, A = 255. */
#version 450

layout(location = 0) out vec4 out_color;

void main()
{
   const uvec2 p = uvec2(gl_FragCoord.xy);
   out_color = vec4(float(p.x & 255u), float(p.y & 255u), float(((p.x >> 8) & 15u) | ((p.y >> 8) << 4)), 255.0) / 255.0;
}
