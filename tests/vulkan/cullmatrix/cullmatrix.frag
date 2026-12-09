/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Green for a front-facing fragment, red for a back-facing one; blue carries
 * which triangle it is. */
#version 450

layout(location = 0) flat in int v_id;
layout(location = 0) out vec4 o_color;

void main()
{
   o_color = vec4(gl_FrontFacing ? 0.0 : 1.0, gl_FrontFacing ? 1.0 : 0.0,
                  v_id == 0 ? 0.25 : 0.75, 1.0);
}
