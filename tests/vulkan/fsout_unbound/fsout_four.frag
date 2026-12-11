/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Writes colour outputs 0..3; the pass leaves slot 2 unused
 * (VK_ATTACHMENT_UNUSED), so output 2 is discarded between two bound ones. */
#version 450

layout(location = 0) flat in int v_id;
layout(location = 0) out vec4 o_c0;
layout(location = 1) out vec4 o_c1;
layout(location = 2) out vec4 o_c2;
layout(location = 3) out vec4 o_c3;

void main()
{
   o_c0 = v_id == 0 ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 1.0, 0.0, 1.0);
   o_c1 = v_id == 0 ? vec4(0.0, 0.0, 1.0, 1.0) : vec4(1.0, 1.0, 0.0, 1.0);
   o_c2 = vec4(0.2, 0.4, 0.6, 0.8);
   o_c3 = v_id == 0 ? vec4(1.0, 0.0, 1.0, 1.0) : vec4(0.0, 1.0, 1.0, 1.0);
}
