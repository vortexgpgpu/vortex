/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * NS samples per fragment at the explicit LOD the push constant gives, the
 * first at uv = (pixel) * duv + uv0 and each next one `step` further; the
 * target holds their sum. The host picks uv0, duv and step as short binary
 * fractions, so every coordinate is exact in float and in the unit's fixed
 * point and the reference knows the filter weights. */
#version 450

layout(constant_id = 0) const int NS = 1;

layout(location = 0) out vec4 out_color;
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(push_constant) uniform PC { vec2 uv0; vec2 duv; vec2 step; float lod; float layer; } pc;

void main()
{
   vec2 uv = (gl_FragCoord.xy - 0.5) * pc.duv + pc.uv0;
   vec4 acc = vec4(0.0);
   for (int i = 0; i < NS; i++)
      acc += textureLod(tex, uv + float(i) * pc.step, pc.lod);
   out_color = acc;
}
