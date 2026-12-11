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
// One warp per workgroup, two shapes.
//
// One open trace (-t 1): each round, an opaque trace the warp asks for late
// (its terminal is written unasked and waits, delivered, for the WAIT), then
// a trace against a stack of non-opaque triangles whose candidates the warp
// answers as soon as they land. Under eager eviction the CONTINUE then meets
// every point of an eviction: before its SPILLED notice reaches the unit,
// between the notice and its CONTINUE's beats, while the rows go out; and the
// candidate trace takes the handle of a terminal that was evicted and
// consumed where it was spilled.
//
// Several open traces (-t 2..4): the warp opens them all and answers their
// candidates in turn, so while it waits on one its others sit parked in the
// core's slots and the other warps' traces wait to be admitted: the RTU
// evicts parked candidates and brings them back for their CONTINUEs. The
// delay before each CONTINUE moves with the warp, the round and the
// candidate.

#include <vx_spawn2.h>
#include <vx_raytrace.h>
#include "common.h"

static inline void spin(uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    __asm__ volatile ("nop");
  }
}

__kernel void kernel_main(kernel_arg_t* arg) {
  const uint32_t lane = threadIdx.x;
  const uint32_t wid  = blockIdx.x;
  const uint32_t gid  = wid * blockDim.x + lane;
  // the arguments live in registers: the shader between a record and its
  // CONTINUE touches no memory
  const uint32_t T      = arg->traces;
  const uint32_t iters  = arg->iters;
  const uint32_t spread = arg->spread;
  const uint32_t step   = arg->step;
  const uint32_t late   = arg->late;
  const uint32_t scene_lo = (uint32_t)(arg->scene_addr & 0xffffffffu);
  race_result_t* results = (race_result_t*)((uintptr_t)arg->results_addr);

  for (uint32_t it = 0; it < iters; ++it) {
    if (T == 1) {
      // one trace: the warp answers each candidate as soon as it lands, so
      // its CONTINUE follows the record by the shortest gap the core allows
      vx_ray_t ray = {
        {0.05f + 0.02f * float(lane & 7u), 0.1f, 0.0f},
        {0.0f, 0.0f, 1.0f},
        0.001f,
        1e30f,
      };
      vx_hit_t hit;
      // first an opaque trace the warp asks for late: its terminal is
      // written unasked and waits, delivered, for the WAIT (it may be
      // evicted and consumed where it was spilled), and the candidate trace
      // below takes its handle next
      uint32_t hp = vx_rt_wtrace(scene_lo, 0u, VX_RT_FLAG_OPAQUE, 0xffu, &ray);
      spin(late);
      uint32_t pre_sts = vx_rt_wait(hp, &hit);
      uint32_t pre_prim = hit.primitive_id;
      uint32_t n = 0;
      uint32_t h = vx_rt_wtrace(scene_lo, 0u, 0u, 0xffu, &ray);
      uint32_t sts = vx_rt_wait(h, &hit);
      while (vx_rt_sts_is_yield(sts)) {
        if (spread != 0) {
          spin(((wid * 5u + it * 3u + n * 7u) % spread) * step);
        }
        uint32_t action = race_accepts(hit.primitive_id, gid, it, 0)
                        ? VX_RT_CB_ACCEPT : VX_RT_CB_IGNORE;
        sts = vx_rt_continue(h, action, hit.t, 0u, &hit);
        ++n;
      }
      race_result_t& r = results[gid * iters + it];
      r.status       = sts;
      r.hit_t        = hit.t;
      r.primitive_id = hit.primitive_id;
      r.cands        = n;
      r.pre_status   = pre_sts;
      r.pre_prim     = pre_prim;
      continue;
    }

    uint32_t h[RACE_MAX_TRACES];
    uint32_t sts[RACE_MAX_TRACES];
    uint32_t n[RACE_MAX_TRACES];
    vx_hit_t hit[RACE_MAX_TRACES];

    for (uint32_t k = 0; k < T; ++k) {
      vx_ray_t ray = {
        {0.05f + 0.02f * float((lane + k) & 7u), 0.1f, 0.0f},
        {0.0f, 0.0f, 1.0f},
        0.001f,
        1e30f,
      };
      h[k] = vx_rt_wtrace(scene_lo, 0u, 0u, 0xffu, &ray);
      n[k] = 0;
    }
    for (uint32_t k = 0; k < T; ++k) {
      sts[k] = vx_rt_wait(h[k], &hit[k]);
    }

    bool more = true;
    while (more) {
      more = false;
      for (uint32_t k = 0; k < T; ++k) {
        if (!vx_rt_sts_is_yield(sts[k])) continue;
        if (spread != 0) {
          spin(((wid * 5u + it * 3u + n[k] * 7u + k * 11u) % spread) * step);
        }
        uint32_t action = race_accepts(hit[k].primitive_id, gid, it, k)
                        ? VX_RT_CB_ACCEPT : VX_RT_CB_IGNORE;
        sts[k] = vx_rt_continue(h[k], action, hit[k].t, 0u, &hit[k]);
        ++n[k];
        more = more || vx_rt_sts_is_yield(sts[k]);
      }
    }

    for (uint32_t k = 0; k < T; ++k) {
      race_result_t& r = results[(gid * iters + it) * T + k];
      r.status       = sts[k];
      r.hit_t        = hit[k].t;
      r.primitive_id = hit[k].primitive_id;
      r.cands        = n[k];
    }
  }
}
