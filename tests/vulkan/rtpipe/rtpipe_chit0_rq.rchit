/* Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * rtpipe_chit0.rchit holding five ray queries open at once, cast away from
 * the scene so they miss: more traces than a warp may hold. vortexpipe has to
 * refuse the launch, and it runs on llvmpipe with lavapipe's software
 * traversal. The payload is chit0's. */
#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_query : require
#extension GL_GOOGLE_include_directive : require
#include "rtpipe.glsl"
#include "rtpipe_hit.glsl"

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(location = 0) rayPayloadInEXT Payload pl;
layout(location = 1) rayPayloadEXT Payload sec;
layout(shaderRecordEXT, std430) buffer Sbt { uint sbt_data; };
hitAttributeEXT vec2 bary;

void main()
{
   record_hit(pl, K_CHIT0, sbt_data, bary);

   rayQueryEXT qa, qb, qc, qd, qe;
   vec3 away = gl_WorldRayOriginEXT + vec3(0.0, 0.0, 1000.0);
   rayQueryInitializeEXT(qa, tlas, gl_RayFlagsNoneEXT, 0xFFu, away, 0.0,
                         vec3(0.0, 0.0, 1.0), 10.0);
   rayQueryInitializeEXT(qb, tlas, gl_RayFlagsNoneEXT, 0xFFu, away, 0.0,
                         vec3(0.0, 1.0, 0.0), 10.0);
   rayQueryInitializeEXT(qc, tlas, gl_RayFlagsNoneEXT, 0xFFu, away, 0.0,
                         vec3(1.0, 0.0, 0.0), 10.0);
   rayQueryInitializeEXT(qd, tlas, gl_RayFlagsNoneEXT, 0xFFu, away, 0.0,
                         vec3(0.0, -1.0, 0.0), 10.0);
   rayQueryInitializeEXT(qe, tlas, gl_RayFlagsNoneEXT, 0xFFu, away, 0.0,
                         vec3(-1.0, 0.0, 0.0), 10.0);
   bool a = true, b = true, c = true, d = true, e = true;
   while (a || b || c || d || e) {
      if (a) a = rayQueryProceedEXT(qa);
      if (b) b = rayQueryProceedEXT(qb);
      if (c) c = rayQueryProceedEXT(qc);
      if (d) d = rayQueryProceedEXT(qd);
      if (e) e = rayQueryProceedEXT(qe);
   }
   if (rayQueryGetIntersectionTypeEXT(qa, true) != gl_RayQueryCommittedIntersectionNoneEXT ||
       rayQueryGetIntersectionTypeEXT(qb, true) != gl_RayQueryCommittedIntersectionNoneEXT ||
       rayQueryGetIntersectionTypeEXT(qc, true) != gl_RayQueryCommittedIntersectionNoneEXT ||
       rayQueryGetIntersectionTypeEXT(qd, true) != gl_RayQueryCommittedIntersectionNoneEXT ||
       rayQueryGetIntersectionTypeEXT(qe, true) != gl_RayQueryCommittedIntersectionNoneEXT)
      pl.w[P_KIND] = 0xdeadu;

   if ((pl.w[P_LAUNCH] >> 16) == ROW_RECURSE) {
      for (uint i = 0u; i < P_WORDS; i++)
         sec.w[i] = 0u;
      sec.w[P_LAUNCH] = pl.w[P_LAUNCH];
      vec3 o = gl_WorldRayOriginEXT + vec3(20.0, 0.0, 0.0);
      traceRayEXT(tlas, gl_RayFlagsNoneEXT, 0xff, 0, 1, 0, o, 0.0,
                  vec3(0.0, 0.0, -1.0), 100.0, 1);
      pl.w[P_SEC_KIND] = sec.w[P_KIND];
      pl.w[P_SEC_T]    = sec.w[P_T];
      pl.w[P_SEC_CUST] = sec.w[P_CUSTOM];
      pl.w[P_THIRD]    = sec.w[P_THIRD];
   }
}
