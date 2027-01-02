/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * LINEAR samples of an 8x8 cube with two levels and a distinct colour per
 * texel (cube_texels), at the explicit LODs 0, 1/2 and 1: directions one
 * footprint across each face edge and corner, and inside. The host lists the
 * directions and the seamless result it expects of each (main.c); pixel p
 * checks sample p mod count. */
#version 450

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform samplerCube tex;

/* dir[k]: direction in xyz, LOD in w; want[k]: the expected colour */
layout(std140, set = 0, binding = 1) uniform Samples {
   uvec4 count;
   vec4 dir[256];
   vec4 want[256];
};

void main()
{
   uint p = uint(gl_FragCoord.y) * 32u + uint(gl_FragCoord.x);
   uint k = p % count.x;
   vec4 got = textureLod(tex, dir[k].xyz, dir[k].w);
   bool ok = all(lessThan(abs(got - want[k]), vec4(0.02)));
   out_color = ok ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);
}
