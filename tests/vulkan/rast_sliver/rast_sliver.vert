/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * The PowerVR SDK Shadows mesh transform (MeshVertShader.vsh): world = M * p,
 * clip = VP * world, in that order, so the device rounds the Shadows sliver's
 * vertices as the app does. The slivers given in clip space use identity
 * matrices, which pass them through exactly. One varying: a fragment shader
 * that reads none is set up for coverage alone, on exactly snapped edges, and
 * would not take the homogeneous edges under test. */
#version 450

layout(location = 0) in vec4 in_pos;
layout(location = 0) out float v_w;

layout(push_constant) uniform PC { mat4 M; mat4 VP; } pc;

void main()
{
   vec4 world = pc.M * in_pos;
   gl_Position = pc.VP * world;
   v_w = gl_Position.w;
}
