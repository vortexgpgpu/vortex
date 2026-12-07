/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Pixel (x, y) stores code c = 4x + y plus a fraction per channel, as a float:
 * (c + f) / 255 with f = 0.30, 0.70, 0.45, 0.55. A UNORM8 store rounds to the
 * nearest code (Vulkan "Conversion from Floating-Point to Normalized Fixed-Point"),
 * so R and B store c, G and A store c + 1; a truncating store gives c for all. */
#version 450

layout(location = 0) out vec4 o_color;

void main()
{
   float c = min(4.0 * floor(gl_FragCoord.x) + floor(gl_FragCoord.y), 254.0);
   o_color = (vec4(c) + vec4(0.30, 0.70, 0.45, 0.55)) / 255.0;
}
