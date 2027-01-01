/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * cube_texels on a two-cube array (cube_array_texels): sample k reads cube
 * k mod 2, whose texels differ from the other cube's. The host lists the
 * directions and the seamless result it expects of each (main.c); pixel p
 * checks sample p mod count. */
#version 450

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform samplerCubeArray tex;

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
   vec4 got = textureLod(tex, vec4(dir[k].xyz, float(k & 1u)), dir[k].w);
   bool ok = all(lessThan(abs(got - want[k]), vec4(0.02)));
   out_color = ok ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);
}
