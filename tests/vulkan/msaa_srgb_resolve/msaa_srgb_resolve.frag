/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Texel x (16 * row + column) holds codes x, 255-x, 7x mod 256 (alpha x, linear).
 * mode 0 writes the sRGB codes' linear values (lin[] = EOTF on the host), for
 * an sRGB attachment; mode 2 writes the codes / 255, for the UNORM control. */
#version 450

layout(set = 0, binding = 0, std430) readonly buffer Lin { float lin[256]; };
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) out vec4 out_color;

void main()
{
   uint x = uint(gl_FragCoord.x) + 16u * uint(gl_FragCoord.y);
   uint g = 255u - x, b = (x * 7u) & 255u;
   out_color = pc.mode == 0u ? vec4(lin[x], lin[g], lin[b], float(x) / 255.0)
                             : vec4(float(x), float(g), float(b), float(x)) / 255.0;
}
