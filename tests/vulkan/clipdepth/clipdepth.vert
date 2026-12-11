/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * A full-screen quad whose depth runs from z.x at the left edge to z.y at the
 * right. Mode 1 clips at x = 0 with gl_ClipDistance; mode 2 culls the quad's
 * second triangle with gl_CullDistance.
 *
 * Modes 3 and 4 put vertices behind the eye (w < 0) with z > 0, as a
 * reversed-depth projection does, so the near plane z >= 0 alone keeps them:
 * mode 3 is the whole quad behind the eye, and mode 4 a floor whose far edge
 * (w = 10) projects to the horizon y = 0 while its near edge is behind the eye
 * (w = -1). Only the part in front of the eye is drawn: nothing for mode 3, and
 * for mode 4 the bottom half, bounded by the horizon and by the lines
 * |x| = 1 + 2y, which lie outside the viewport. Its depth 0.5 / w stays below
 * 0.6 on screen. */
#version 450

layout(push_constant) uniform PC {
   vec2 z;
   int  mode;
} pc;

out gl_PerVertex {
   vec4  gl_Position;
   float gl_ClipDistance[1];
   float gl_CullDistance[1];
};

const vec2 quad[6] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(-1, 1),
                            vec2(-1,  1), vec2(1, -1), vec2( 1, 1));

void main()
{
   vec2 p = quad[gl_VertexIndex];
   gl_Position = vec4(p, mix(pc.z.x, pc.z.y, p.x * 0.5 + 0.5), 1.0);
   if (pc.mode == 3)
      gl_Position = vec4(p, 0.5, -1.0);
   else if (pc.mode == 4)
      gl_Position = (p.y < 0.0) ? vec4(10.0 * p.x, 0.0, 0.5, 10.0)
                                : vec4(p.x, 1.0, 0.5, -1.0);
   gl_ClipDistance[0] = (pc.mode == 1) ? p.x : 1.0;
   /* The second triangle has the distance negative at all three vertices and
    * is culled; the first has it negative at one, which keeps it. */
   gl_CullDistance[0] = (pc.mode == 2 && (gl_VertexIndex >= 3 || gl_VertexIndex == 0))
                      ? -1.0 : 1.0;
}
