/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Writes colour outputs 0 and 3; the pass binds attachment 0 only, so Vulkan
 * discards output 3 (zink declares outputs past the bound attachments). */
#version 450

layout(location = 0) flat in int v_id;
layout(location = 0) out vec4 o_c0;
layout(location = 3) out vec4 o_c3;

void main()
{
   o_c0 = v_id == 0 ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 1.0, 0.0, 1.0);
   o_c3 = vec4(0.2, 0.4, 0.6, 0.8);
}
