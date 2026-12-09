/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * tex_fmt.frag for a 2D array view: the same samples on layer `layer`. */
#version 450

layout(constant_id = 0) const int NS = 1;

layout(location = 0) out vec4 out_color;
layout(set = 0, binding = 0) uniform sampler2DArray tex;
layout(push_constant) uniform PC { vec2 uv0; vec2 duv; vec2 step; float lod; float layer; } pc;

void main()
{
   vec2 uv = (gl_FragCoord.xy - 0.5) * pc.duv + pc.uv0;
   vec4 acc = vec4(0.0);
   for (int i = 0; i < NS; i++)
      acc += textureLod(tex, vec3(uv + float(i) * pc.step, pc.layer), pc.lod);
   out_color = acc;
}
