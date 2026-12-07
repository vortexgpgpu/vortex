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
// RTU BLAS-by-address smoke kernel: one ray per thread, any block shape.

#include <vx_spawn2.h>
#include <vx_raytrace.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* arg) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const ray_desc_t& r = arg->rays[i];
  vx_ray_t ray = { { r.origin[0], r.origin[1], r.origin[2] },
                   { r.dir[0], r.dir[1], r.dir[2] }, 0.001f, 1e30f };
  const uint32_t scene = (uint32_t)(arg->tlas_addr[r.tlas] & 0xffffffffu);
  uint32_t h = vx_rt_wtrace(scene, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &ray);
  vx_hit_t hit;
  uint32_t sts = vx_rt_wait(h, &hit);

  rtu_result_t* res = (rtu_result_t*)((uintptr_t)arg->results_addr) + i;
  res->status          = sts;
  res->hit_t           = hit.t;
  res->instance_id     = hit.instance_id;
  res->instance_custom = hit.instance_custom;
  res->prim            = hit.primitive_id;
}
