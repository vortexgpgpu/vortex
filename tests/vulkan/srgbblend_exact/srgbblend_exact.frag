/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Texel x = 16 * row + column writes the linear values of sRGB codes x, 255 - x and 7x mod 256
 * (exact, from the host's table), or zero when `zero` is set; alpha is x/255. */
#version 450

layout(set = 0, binding = 0, std430) readonly buffer Lin { float lin[256]; };
layout(push_constant) uniform PC { uint zero; } pc;
layout(location = 0) out vec4 out_color;

void main()
{
   uint x = uint(gl_FragCoord.x) + 16u * uint(gl_FragCoord.y);
   vec4 c = vec4(lin[x], lin[255u - x], lin[(x * 7u) & 255u], float(x) / 255.0);
   out_color = pc.zero != 0u ? vec4(0.0) : c;
}
