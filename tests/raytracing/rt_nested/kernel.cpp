// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <vx_spawn2.h>
#include <vx_raytrace.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* arg) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= arg->num_lanes) return;

  vx_ray_t ray;
  ray.origin[0] = arg->ray_origin[0];
  ray.origin[1] = arg->ray_origin[1];
  ray.origin[2] = arg->ray_origin[2];
  ray.dir[0]    = arg->ray_direction[0];
  ray.dir[1]    = arg->ray_direction[1];
  ray.dir[2]    = arg->ray_direction[2];
  ray.tmin      = arg->tmin;
  ray.tmax      = arg->tmax;

  uint32_t outer = (uint32_t)(arg->outer_scene & 0xffffffffu);
  uint32_t inner = (uint32_t)(arg->inner_scene & 0xffffffffu);

  // How far past the candidate a lane looks for the occluder.
  float reach = (tid % 3 == 0) ? 0.5f : ((tid % 3 == 1) ? 1.f : 2.f);

  vx_hit_t hit;
  uint32_t ahs = 0, inner_hits = 0;
  uint32_t h = vx_rt_wtrace(outer, 0u, 0u, 0xffu, &ray);
  uint32_t sts = vx_rt_wait(h, &hit);
  while (vx_rt_sts_is_yield(sts)) {
    uint32_t action = VX_RT_CB_IGNORE;
    if (vx_rt_sts_has_candidate(sts)) {
      ++ahs;
      float cand_t = hit.t;
      vx_ray_t probe = ray;
      probe.tmax = cand_t * reach;
      vx_hit_t ihit;
      uint32_t hi = vx_rt_wtrace(inner, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &probe);
      uint32_t ists = vx_rt_wait(hi, &ihit);
      if (ists == VX_RT_STS_DONE_HIT) {
        ++inner_hits;
        action = VX_RT_CB_ACCEPT;
      }
    }
    sts = vx_rt_continue(h, action, hit.t, 0u, &hit);
  }

  rt_nested_result_t* results = (rt_nested_result_t*)((uintptr_t)arg->results_addr);
  results[tid].status     = sts;
  results[tid].hit_t      = hit.t;
  results[tid].ahs        = ahs;
  results[tid].inner_hits = inner_hits;

  uint32_t a_scene = (uint32_t)(arg->a_scene & 0xffffffffu);
  uint32_t b_scene = (uint32_t)(arg->b_scene & 0xffffffffu);
  uint32_t ha = vx_rt_wtrace(a_scene, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &ray);
  for (volatile uint32_t i = 0; i < arg->delay; i = i + 1) {}
  uint32_t hb = vx_rt_wtrace(b_scene, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &ray);
  vx_hit_t bhit, ahit;
  uint32_t bsts = vx_rt_wait(hb, &bhit);
  uint32_t asts = vx_rt_wait(ha, &ahit);
  results[tid].a_status = asts;
  results[tid].a_t      = ahit.t;
  results[tid].b_status = bsts;
  results[tid].b_t      = bhit.t;
}
