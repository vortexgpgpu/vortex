/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT */
#version 450

layout(location = 0) flat in vec4 v_color;
layout(location = 0) out vec4 o_color;

void main()
{
   o_color = v_color;
}
