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
//
// One workgroup over every warp of the core. Each warp holds a trace open
// across the barrier: a terminal record it has not asked for yet, or a
// candidate awaiting its CONTINUE. The RTU slots fill with the first warps'
// traces while the later warps' traces wait to be admitted, and no warp passes
// the barrier until every warp has traced.

#include <vx_spawn2.h>
#include <vx_raytrace.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* arg) {
  uint32_t tid = threadIdx.x;

  // Workgroup g starts its rays g units further back, so its hits land at
  // t = 5 + g: a trace restored from another workgroup's spill record (on
  // another core) shows up as a wrong t.
  vx_ray_t ray = {
    {arg->ray_origin[0], arg->ray_origin[1], arg->ray_origin[2] - (float)blockIdx.x},
    {arg->ray_direction[0], arg->ray_direction[1], arg->ray_direction[2]},
    arg->tmin,
    arg->tmax,
  };
  uint32_t scene_lo = (uint32_t)(arg->scene_addr & 0xffffffffu);
  vx_hit_t hit;
  uint32_t sts;

  if (arg->mode == RTU_EVICT_MODE_HELD) {
    // hb, issued first, launches first: its record is held while the warp
    // waits on ha, and the slot is needed for the other warps' traces
    uint32_t hb = vx_rt_wtrace(scene_lo, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &ray);
    uint32_t ha = vx_rt_wtrace(scene_lo, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &ray);
    vx_hit_t hit_a;
    uint32_t sts_a = vx_rt_wait(ha, &hit_a);
    __syncthreads();
    sts = vx_rt_wait(hb, &hit);
    if (sts_a != sts || hit_a.t != hit.t) sts = ~0u;
  } else {
    uint32_t action = (arg->cb_decision == RTU_AHS_DECISION_ACCEPT)
                    ? VX_RT_CB_ACCEPT : VX_RT_CB_IGNORE;
    uint32_t h = vx_rt_wtrace(scene_lo, 0u, 0u, 0xffu, &ray);
    sts = vx_rt_wait(h, &hit);
    __syncthreads();
    while (vx_rt_sts_is_yield(sts)) {
      sts = vx_rt_continue(h, action, hit.t, 0u, &hit);
    }
  }

  if (tid >= arg->num_lanes) return;
  rtu_result_t* results = (rtu_result_t*)((uintptr_t)arg->results_addr)
                        + blockIdx.x * arg->num_lanes;
  results[tid].status       = sts;
  results[tid].hit_t        = hit.t;
  results[tid].hit_u        = hit.u;
  results[tid].hit_v        = hit.v;
  results[tid].primitive_id = hit.primitive_id;
  results[tid].pad          = 0;
}
