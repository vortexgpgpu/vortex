/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Quad derivatives at every pixel, with their SIGN. v_uv steps by 1/SIZE per pixel on each axis, so scaled by SIZE every
 * derivative below is exactly +1 (or 0 for a cross term).
 *
 *   R  dFdxFine(u) and dFdxCoarse(u), averaged     -> 0.5 + 0.25*1 = 0.75
 *   G  dFdyFine(v) and dFdyCoarse(v), averaged     -> 0.75
 *   B  fwidth(u) (|dFdx| + |dFdy| = 1 + 0)         -> 0.5
 *   A  texture() with implicit LOD: the sampled uv steps by 2 texels per pixel,
 *      so the derivative-selected level is 1, which holds 0.4 (level 0 holds 0.2)
 *
 * A derivative whose near/far lane is picked wrong comes back negated: R or G
 * reads 0.25 where 0.75 belongs. The magnitude, fwidth and the LOD do not
 * change with the sign, so B and A pass either way; they are here because
 * they share the shuffle and must keep working. */
#version 450

layout(location = 0) in  vec2 v_uv;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(push_constant) uniform PC { float size; } pc;

void main()
{
   float dx = 0.5 * (dFdxFine(v_uv.x) + dFdxCoarse(v_uv.x)) * pc.size;
   float dy = 0.5 * (dFdyFine(v_uv.y) + dFdyCoarse(v_uv.y)) * pc.size;
   float fw = fwidth(v_uv.x) * pc.size;
   float lod1 = texture(u_tex, v_uv).r;
   o_color = vec4(0.5 + 0.25 * dx, 0.5 + 0.25 * dy, 0.5 * fw, lod1);
}
