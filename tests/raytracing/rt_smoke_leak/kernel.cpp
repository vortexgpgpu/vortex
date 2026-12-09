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
// With ray_pattern = 1 every warp takes all VX_CFG_RTU_TRACE_DEPTH of its
// trace handles and its odd lanes leave before reading their terminals, so no
// trace is ever consumed; with ray_pattern = 0 each lane traces once.

#include <vx_spawn2.h>
#include <vx_raytrace.h>
#include "../rt_smoke/common.h"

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

  uint32_t scene_lo = (uint32_t)(arg->scene_addr & 0xffffffffu);
  vx_hit_t hit;
  uint32_t sts;
  if (arg->ray_pattern) {
    uint32_t h[VX_CFG_RTU_TRACE_DEPTH];
    for (uint32_t d = 0; d < VX_CFG_RTU_TRACE_DEPTH; ++d) {
      h[d] = vx_rt_wtrace(scene_lo, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &ray);
    }
    if (tid & 1) return;
    sts = 0;
    for (uint32_t d = 0; d < VX_CFG_RTU_TRACE_DEPTH; ++d) {
      sts = vx_rt_wait(h[d], &hit);
    }
  } else {
    uint32_t h = vx_rt_wtrace(scene_lo, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &ray);
    sts = vx_rt_wait(h, &hit);
  }

  rtu_result_t* results = (rtu_result_t*)((uintptr_t)arg->results_addr);
  results[tid].status       = sts;
  results[tid].hit_t        = hit.t;
  results[tid].hit_u        = hit.u;
  results[tid].hit_v        = hit.v;
  results[tid].primitive_id = hit.primitive_id;
  results[tid].pad          = 0;
}
