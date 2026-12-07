/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Writes colour outputs 0, 1 and 2; the pass binds attachments 0 and 1, so
 * output 2 is past the attachment count and discarded. */
#version 450

layout(location = 0) flat in int v_id;
layout(location = 0) out vec4 o_c0;
layout(location = 1) out vec4 o_c1;
layout(location = 2) out vec4 o_c2;

void main()
{
   o_c0 = v_id == 0 ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 1.0, 0.0, 1.0);
   o_c1 = v_id == 0 ? vec4(0.0, 0.0, 1.0, 1.0) : vec4(1.0, 1.0, 0.0, 1.0);
   o_c2 = vec4(0.2, 0.4, 0.6, 0.8);
}
