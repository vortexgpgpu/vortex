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
// Per-lane ray configuration. Every lane of a warp traces with its own scene,
// ray flags and cull mask in one vx_rt_wtrace_pl, and each of the three reaches
// a different part of the RTU:
//   scene  — where the walk starts (two TLASes whose instances sit at
//            different depths)
//   cull   — which instances a lane sees
//   flags  — opacity (OPAQUE: no any-hit), SKIP_TRIANGLES, the walk's
//            TERMINATE_ON_FIRST_HIT (instances are listed far one first, so an
//            opaque lane stops on the farther hit), and the record's closest-hit
//            and miss callbacks (ENABLE_CHS / ENABLE_MISS)
// Some warps also run with lane 0, or the config-gather lanes 1..3, inactive.
// The host checks every lane against a CPU oracle. Run with -u, the kernel
// traces with the warp-uniform vx_rt_wtrace instead, which must fail.
// On a 64-bit device scene 0 sits above 4 GiB and scene 1 below, so one warp's
// lanes carry scenes with different high words, and the 32-bit alias of scene
// 0's address holds a copy of scene 1: a TRACE.PL that narrows a lane's scene
// to 32 bits walks the wrong scene and misses the oracle.

#ifndef _RT_PERLANE_COMMON_H_
#define _RT_PERLANE_COMMON_H_

#include <stdint.h>

#define RT_PL_NUM_SCENES          2
#define RT_PL_NUM_INSTANCES       2
#define RT_PL_MAX_LANES           128

#define RTU_SCENE_HDR_BYTES       16
#define RTU_TRI_STRIDE_BYTES      40
#define RTU_TRI_FLAGS_OFFSET      36
#define RTU_SCENE_KIND_TLAS       1
#define RTU_INSTANCE_STRIDE       64
#define RTU_INSTANCE_BLAS_OFF_OFF 48

// Kernel-side behaviour of a lane, beside its ray config: ignore the first
// any-hit candidate and accept the next.
#define RT_PL_IGNORE_FIRST        0x1u

typedef struct {
  uint32_t scene;        // index into kernel_arg_t.scene_addr
  uint32_t flags;        // VX_RT_FLAG_*
  uint32_t cull;
  uint32_t behaviour;    // RT_PL_*
} rt_pl_cfg_t;

typedef struct {
  uint32_t status;
  float    hit_t;
  uint32_t instance_id;
  uint32_t ahs;          // any-hit candidates seen
  uint32_t chs;          // closest-hit callbacks seen
  uint32_t miss;         // miss callbacks seen
  uint32_t ran;          // the lane traced at all
  uint32_t pad;
} rt_pl_result_t;

typedef struct {
  uint64_t scene_addr[RT_PL_NUM_SCENES];
  uint64_t cfg_addr;
  uint64_t results_addr;
  uint32_t num_lanes;
  uint32_t uniform;      // control: trace with the warp-uniform form
  uint64_t inactive;     // lanes (by global index, < 64) that do not trace
  float    ray_origin[3];
  float    ray_direction[3];
  float    tmin;
  float    tmax;
} kernel_arg_t;

#endif // _RT_PERLANE_COMMON_H_
