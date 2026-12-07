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
// RTU BLAS-by-address smoke: two TLASes and two BLASes, each in a buffer of its
// own, the instances naming their BLASes by device address.

#ifndef _RTU_SMOKE_BLAS_ADDR_COMMON_H_
#define _RTU_SMOKE_BLAS_ADDR_COMMON_H_

#include <stdint.h>

#define NUM_RAYS 8

typedef struct {
  uint32_t status;
  float    hit_t;
  uint32_t instance_id;
  uint32_t instance_custom;
  uint32_t prim;
  uint32_t pad[3];
} rtu_result_t;

typedef struct {
  float    origin[3];
  float    dir[3];
  uint32_t tlas;      // which TLAS the ray traces
  uint32_t pad;
} ray_desc_t;

typedef struct {
  uint64_t   tlas_addr[2];
  uint64_t   results_addr;
  ray_desc_t rays[NUM_RAYS];
} kernel_arg_t;

#endif // _RTU_SMOKE_BLAS_ADDR_COMMON_H_
