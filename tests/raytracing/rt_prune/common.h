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
// RTU box pruning against the held candidate, on a stacked scene.

#ifndef _RTU_PRUNE_COMMON_H_
#define _RTU_PRUNE_COMMON_H_

#include <stdint.h>

// What the any-hit loop answers.
#define RT_PRUNE_ACCEPT_ALL  0u   // every candidate accepted
#define RT_PRUNE_IGNORE_OWN  1u   // the ray's own triangle (primitive == ray) ignored
#define RT_PRUNE_IGNORE_ALL  2u   // every candidate ignored

typedef struct {
  uint32_t status;
  float    hit_t;
  uint32_t primitive_id;
  uint32_t callbacks;     // candidates the any-hit loop decided
} rtu_result_t;

typedef struct {
  uint64_t scene_addr;
  uint64_t rays_addr;     // float[num_rays * 8]: origin3, dir3, tmin, tmax
  uint64_t results_addr;  // rtu_result_t[num_rays]
  uint32_t num_rays;
  uint32_t mode;          // RT_PRUNE_*
} kernel_arg_t;

#endif // _RTU_PRUNE_COMMON_H_
