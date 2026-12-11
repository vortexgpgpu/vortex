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
// Nested and interleaved traces, every warp of the core at once.
//
// Nested: each lane walks an outer ray through two non-opaque triangles. For
// each any-hit candidate it opens an inner trace — a ray query inside the
// any-hit shader — through an opaque occluder, and accepts the candidate only
// if the occluder lies in front of it within the lane's reach. The warp holds
// two traces while the inner one runs, so with every warp doing it at once the
// RTU must evict the parked outer traces to admit the inner ones, or every
// warp waits for a slot only another warp's CONTINUE could free.
//
// Interleaved: each lane then opens trace A, lets it finish while it is the
// warp's only open trace (so its record is written to the hit window at once),
// opens trace B, waits on B first and on A second. B's record overwrites A's
// in the window, so A's must be written again when its WAIT names it.

#ifndef _RT_NESTED_COMMON_H_
#define _RT_NESTED_COMMON_H_

#include <stdint.h>

#define RTU_SCENE_HDR_BYTES   16
#define RTU_TRI_STRIDE_BYTES  40
#define RTU_TRI_FLAGS_OFFSET  36
#define RTU_TRI_FLAG_OPAQUE   0x1u

#define RT_NESTED_MAX_LANES   1024

// outer candidates and the inner occluder, by depth
#define RT_NESTED_CAND0_Z     2.f
#define RT_NESTED_CAND1_Z     4.f
#define RT_NESTED_OCCL_Z      3.f
// the interleaved pair's targets
#define RT_NESTED_A_Z         6.f
#define RT_NESTED_B_Z         7.f

typedef struct {
  uint32_t status;       // outer trace
  float    hit_t;
  uint32_t ahs;          // outer any-hit candidates
  uint32_t inner_hits;   // inner traces that hit the occluder
  uint32_t a_status;     // interleaved pair
  float    a_t;
  uint32_t b_status;
  float    b_t;
} rt_nested_result_t;

typedef struct {
  uint64_t outer_scene;
  uint64_t inner_scene;
  uint64_t a_scene;
  uint64_t b_scene;
  uint64_t results_addr;
  uint32_t num_lanes;
  uint32_t delay;        // spin iterations between trace A and trace B
  float    ray_origin[3];
  float    ray_direction[3];
  float    tmin;
  float    tmax;
} kernel_arg_t;

#endif // _RT_NESTED_COMMON_H_
