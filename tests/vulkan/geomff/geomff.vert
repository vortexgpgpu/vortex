/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Clip-space position and a flat colour per vertex. */
#version 450

layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec4 a_col;

layout(location = 0) flat out vec4 v_col;

void main()
{
   gl_Position = a_pos;
   v_col = a_col;
}
