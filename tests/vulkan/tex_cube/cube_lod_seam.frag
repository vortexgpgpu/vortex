/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * The implicit level of detail of a cube sample whose 2x2 quad straddles
 * faces (textureQueryLod on a 128x128 cube). Each horizontal pixel pair
 * (x = 2j, 2j+1) samples two directions on faces facing apart -- +X/-X, +Y/-Y
 * or +Z/-Z -- whose minor components agree, and every row is the same, so the
 * direction's y derivative is 0 and coarse and fine derivatives agree.
 *
 * The specification's lambda (computeCubeLodFromDerivates; llvmpipe's
 * lp_build_cube_lookup): carry the direction's derivative onto the lane's own
 * face with the quotient rule d(s/ma) = (ds*ma - s*dma)/ma^2. Here that is
 * 2 * minor / 1 per pixel, so lambda = log2(128 * |minor|): 3, 4, 5 and 3.5.
 * Differencing each lane's projection on its own face instead (d / |ma|, the
 * cube-surface point) steps a whole cube width between the two faces and
 * gives lambda 7 in every pixel, two to four levels too coarse. (Faces that
 * merely share an edge cannot show it: there the surface chord is at most
 * sqrt(2) shorter than the derivative, half a level.)
 *
 * The accepted window allows for the norm an implementation may use
 * (max(|du|,|dv|) .. |du|+|dv| around sqrt(du^2+dv^2): half a level each
 * way) and for one lambda per 2x2 quad (both lanes of a pair give the same
 * value by symmetry), and nothing more. BITE (specialization constant 0,
 * TEX_CUBE_BITE=1) shifts the expectation by one level: the known-bad
 * control of the check itself. */
#version 450

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform samplerCube tex;

const float FACE = 128.0;     /* texels on a face edge */
layout(constant_id = 0) const float BITE = 0.0;

/* Lane (x parity) h of pair j: the two directions face apart, so every quad
 * straddles a pair of opposite faces. */
vec3 dir_at(int j, int h)
{
   float sg = (h == 0) ? 1.0 : -1.0;
   switch (j & 3) {
   case 0:  return vec3(sg, 0.0, 0.0625);         /* +-X, lambda 3   */
   case 1:  return vec3(0.0, sg, 0.125);          /* +-Y, lambda 4   */
   case 2:  return vec3(0.25, 0.0, sg);           /* +-Z, lambda 5   */
   default: return vec3(sg, 0.0625, 0.0625);      /* +-X, lambda 3.5 */
   }
}

/* The specification's lambda (sqrt norm) of direction d whose x step to its
 * quad neighbour is dd (the y step is 0): the face selection x, then y, then
 * z major, then the quotient rule, half a face per unit, in texels. */
float lambda_spec(vec3 d, vec3 dd)
{
   vec3 a = abs(d);
   float m, s, r, dm, ds, dr;
   if (a.x >= a.y && a.x >= a.z) {
      m = d.x; s = d.y; r = d.z; dm = dd.x; ds = dd.y; dr = dd.z;
   } else if (a.y >= a.z) {
      m = d.y; s = d.x; r = d.z; dm = dd.y; ds = dd.x; dr = dd.z;
   } else {
      m = d.z; s = d.x; r = d.y; dm = dd.z; ds = dd.x; dr = dd.y;
   }
   float k = 0.5 * FACE / (m * m);
   vec2 duv = vec2(ds * m - s * dm, dr * m - r * dm) * k;
   return log2(length(duv));
}

void main()
{
   int x = int(gl_FragCoord.x);
   int j = x >> 1, h = x & 1;
   vec3 dir = dir_at(j, h);
   vec3 nb = dir_at(j, h ^ 1);

   float lam_e = lambda_spec(dir, nb - dir);
   float lam_n = lambda_spec(nb, dir - nb);
   float lam_hi = max(lam_e, lam_n) + 0.5 + BITE;
   float lam_lo = min(lam_e, lam_n) - 0.5 + BITE;
   float lam = textureQueryLod(tex, dir).y;
   bool ok = lam >= lam_lo - 0.05 && lam <= lam_hi + 0.05;
   out_color = ok ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);
}
