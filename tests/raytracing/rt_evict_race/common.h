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
// Lazy-eviction races: several traces per warp, each in its own candidate
// loop, with the CONTINUEs spread over the cycles an eviction takes.

#ifndef _RTU_EVICT_RACE_COMMON_H_
#define _RTU_EVICT_RACE_COMMON_H_

#include <stdint.h>

#define RTU_SCENE_HDR_BYTES   16
#define RTU_TRI_STRIDE_BYTES  40
#define RTU_TRI_FLAGS_OFFSET  36

#define RACE_NUM_TRIS    8   // non-opaque, stacked along the ray, far one first
#define RACE_MAX_TRACES  4   // open traces per warp (VX_CFG_RTU_TRACE_DEPTH)
#define RACE_ACCEPT_MOD  3   // a lane accepts a candidate one time in three

typedef struct {
  uint32_t status;
  float    hit_t;
  uint32_t primitive_id;
  uint32_t cands;      // candidates the lane answered
  uint32_t pre_status; // the opaque trace before it (one open trace only)
  uint32_t pre_prim;
} race_result_t;

typedef struct {
  uint64_t scene_addr;
  uint64_t results_addr;
  uint32_t traces;     // open traces per warp
  uint32_t iters;      // rounds of them per warp
  uint32_t spread;     // CONTINUE delays cycle through this many steps (0: none)
  uint32_t step;       // spin iterations per delay step
  uint32_t late;       // spin iterations before the opaque trace's WAIT
} kernel_arg_t;

// The candidate prim at distance t: the far one comes first.
static inline float race_tri_z(uint32_t prim) {
  return 2.0f + float(RACE_NUM_TRIS - 1 - prim);
}

static inline bool race_accepts(uint32_t prim, uint32_t gid, uint32_t it, uint32_t k) {
  return ((prim + gid + it + k) % RACE_ACCEPT_MOD) == 0;
}

#endif // _RTU_EVICT_RACE_COMMON_H_
