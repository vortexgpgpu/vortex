/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Two triangles of opposite winding: 0..2 on the left, 3..5 on the right (the
 * same NDC positions the host's expectation uses). */
#version 450

layout(location = 0) flat out int v_id;

void main()
{
   const vec2 p[6] = vec2[](vec2(-0.9, -0.6), vec2(-0.1, -0.6), vec2(-0.5, 0.6),
                            vec2( 0.1, -0.6), vec2( 0.5,  0.6), vec2( 0.9, -0.6));
   gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
   v_id = gl_VertexIndex / 3;
}
