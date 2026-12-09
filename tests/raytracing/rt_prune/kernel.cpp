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
// One ray per CTA through a stack of triangles. Every candidate comes back to
// the any-hit loop, which accepts it, ignores the ray's own triangle
// (primitive == ray index) so the ray goes on up the stack, or ignores them all.

#include <vx_spawn2.h>
#include <vx_raytrace.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* arg) {
  uint32_t tid = blockIdx.x;
  if (tid >= arg->num_rays) return;

  const float* r = (const float*)((uintptr_t)arg->rays_addr) + tid * 8;
  vx_ray_t ray = { { r[0], r[1], r[2] },
                   { r[3], r[4], r[5] },
                   r[6], r[7] };

  uintptr_t scene_ptr = arg->scene_addr;
  uint32_t h   = vx_rt_wtrace(scene_ptr, 0u, 0u, 0xffu, &ray);
  vx_hit_t hit;
  uint32_t sts = vx_rt_wait(h, &hit);
  uint32_t callbacks = 0;
  while (vx_rt_sts_is_yield(sts)) {
    const bool ignore = (arg->mode == RT_PRUNE_IGNORE_ALL)
                     || (arg->mode == RT_PRUNE_IGNORE_OWN && hit.primitive_id == tid);
    uint32_t action = ignore ? VX_RT_CB_IGNORE : VX_RT_CB_ACCEPT;
    ++callbacks;
    sts = vx_rt_continue(h, action, hit.t, 0u, &hit);
  }

  rtu_result_t* results = (rtu_result_t*)((uintptr_t)arg->results_addr);
  results[tid].status       = sts;
  results[tid].hit_t        = hit.t;
  results[tid].primitive_id = hit.primitive_id;
  results[tid].callbacks    = callbacks;
}
