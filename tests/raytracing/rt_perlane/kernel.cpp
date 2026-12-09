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
  if (tid < 64 && ((arg->inactive >> tid) & 1u)) return;

  const rt_pl_cfg_t* cfgs = (const rt_pl_cfg_t*)((uintptr_t)arg->cfg_addr);
  rt_pl_cfg_t cfg = cfgs[tid];

  vx_ray_t ray;
  ray.origin[0] = arg->ray_origin[0];
  ray.origin[1] = arg->ray_origin[1];
  ray.origin[2] = arg->ray_origin[2];
  ray.dir[0]    = arg->ray_direction[0];
  ray.dir[1]    = arg->ray_direction[1];
  ray.dir[2]    = arg->ray_direction[2];
  ray.tmin      = arg->tmin;
  ray.tmax      = arg->tmax;

  uintptr_t scene = (uintptr_t)arg->scene_addr[cfg.scene];
  uint32_t h = arg->uniform
             ? vx_rt_wtrace(scene, 0u, cfg.flags, cfg.cull, &ray)
             : vx_rt_wtrace_pl(scene, 0u, cfg.flags, cfg.cull, &ray);

  vx_hit_t hit;
  uint32_t ahs = 0, chs = 0, miss = 0;
  uint32_t sts = vx_rt_wait(h, &hit);
  while (vx_rt_sts_is_yield(sts)) {
    uint32_t action = VX_RT_CB_IGNORE;
    if (vx_rt_sts_has_candidate(sts)) {
      uint32_t type = vx_rt_get_attr(VX_RT_CB_TYPE, sts);
      if (type == VX_RT_CB_TYPE_ANYHIT) {
        ++ahs;
        action = ((cfg.behaviour & RT_PL_IGNORE_FIRST) && ahs == 1)
               ? VX_RT_CB_IGNORE : VX_RT_CB_ACCEPT;
      } else if (type == VX_RT_CB_TYPE_CHS) {
        ++chs;
        action = VX_RT_CB_DONE;
      } else if (type == VX_RT_CB_TYPE_MISS) {
        ++miss;
        action = VX_RT_CB_DONE;
      }
    }
    sts = vx_rt_continue(h, action, hit.t, 0u, &hit);
  }

  rt_pl_result_t* results = (rt_pl_result_t*)((uintptr_t)arg->results_addr);
  results[tid].status      = sts;
  results[tid].hit_t       = hit.t;
  results[tid].instance_id = hit.instance_id;
  results[tid].ahs         = ahs;
  results[tid].chs         = chs;
  results[tid].miss        = miss;
  results[tid].ran         = 1;
}
