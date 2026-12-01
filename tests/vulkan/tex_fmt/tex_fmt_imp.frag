/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * -i: one implicit-LOD sample per fragment (texture() with a bias), at
 * uv = (pixel) * duv + uv0 -- the 2D implicit-LOD route vortexpipe composes on
 * the TEX unit (VORTEXPIPE_TEX_ANISO, default a_lazy): its isotropic arm for an
 * isotropic sampler, N probes for an anisotropic one. The host picks duv as
 * powers of two, so the derivatives, the footprint (N, level) and every probe
 * coordinate are exact, and the bias so the level equals the pass's LOD. */
#version 450

layout(location = 0) out vec4 out_color;
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(push_constant) uniform PC { vec2 uv0; vec2 duv; vec2 step; float bias; float layer; } pc;

void main()
{
   vec2 uv = (gl_FragCoord.xy - 0.5) * pc.duv + pc.uv0;
   out_color = texture(tex, uv, pc.bias);
}
