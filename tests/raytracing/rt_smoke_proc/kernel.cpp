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
// PRISM RTU procedural intersection-shader smoke kernel (ray-sphere) —
// candidate-return loop.
//
// A procedural primitive returns a candidate to the warp (YIELD_PROC).
// The kernel reads the object-space ray the RTU staged into
// VX_RT_OBJECT_RAY_*, runs the ray-sphere test, and on a hit stages the
// computed VX_RT_HIT_T + a hitAttribute sentinel before ACCEPTing (or
// IGNOREs on a miss). vx_rt_continue resumes traversal until a terminal
// status ends it. It also reads the ray again into a register group that
// runs past the file's last register, to check the wrap.

#include <vx_spawn2.h>
#include <vx_raytrace.h>
#include "common.h"

#define GW_STR_(x) #x
#define GW_STR(x) GW_STR_(x)

// The last two registers of the file, x(N-2) and x(N-1), are fields 30 and 31
// of the last window, GW_WIN. A 32-register file has no windows.
#if VX_CFG_NUM_RV_REGS == 32
#define GW_X30 "x30"
#define GW_X31 "x31"
#elif VX_CFG_NUM_RV_REGS == 64
#define GW_WIN 1
#define GW_X30 "x62"
#define GW_X31 "x63"
#elif VX_CFG_NUM_RV_REGS == 128
#define GW_WIN 3
#define GW_X30 "x126"
#define GW_X31 "x127"
#elif VX_CFG_NUM_RV_REGS == 256
#define GW_WIN 7
#define GW_X30 "x254"
#define GW_X31 "x255"
#else
#error "unsupported VX_CFG_NUM_RV_REGS"
#endif
#ifdef GW_WIN
#define GW_PFX_RD "vx_rpfx " GW_STR(GW_WIN) ", 0, 0, 0\n\t"
#define GW_PFX_RS1 "vx_rpfx 0, " GW_STR(GW_WIN) ", 0, 0\n\t"
#else
#define GW_PFX_RD ""
#define GW_PFX_RS1 ""
#endif

static inline uint32_t f32_bits(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, sizeof(u));
  return u;
}

// A windowed read whose register group runs past the file's last register
// wraps to x0 and on, and the element that lands on x0 is not written: four
// object-ray floats read into x(N-2) fill x(N-2) and x(N-1), skip x0, and put
// the fourth (dir.x) in x1. Returns a bit per element in the wrong register.
static inline uint32_t getw_wrap_errors(const vx_objray_t& objray) {
  uintptr_t v0, v1, v3;
  __asm__ volatile(".option push\n\t"
                   ".option norvc\n\t"
                   GW_PFX_RD
                   ".insn r %[op], 6, %[f7], x30, x0, x4\n\t"
                   GW_PFX_RS1
                   "addi %[v0], x30, 0\n\t"
                   GW_PFX_RS1
                   "addi %[v1], x31, 0\n\t"
                   "addi %[v3], x1, 0\n\t"
                   ".option pop"
                   : [v0] "=&r"(v0), [v1] "=&r"(v1), [v3] "=&r"(v3)
                   : [op] "i"(RISCV_CUSTOM1), [f7] "i"(((VX_RT_OBJECT_RAY_ORIGIN) << 2) | 2)
                   : GW_X30, GW_X31, "ra");
  uint32_t err = 0;
  err |= (uint32_t(v0) != f32_bits(objray.origin[0])) << 0;
  err |= (uint32_t(v1) != f32_bits(objray.origin[1])) << 1;
  err |= (uint32_t(v3) != f32_bits(objray.dir[0])) << 3;
  return err;
}

__kernel void kernel_main(kernel_arg_t* arg) {
  uint32_t tid = blockIdx.x;
  if (tid != 0) return;

  vx_ray_t ray = {
    { arg->ray_origin[0],    arg->ray_origin[1],    arg->ray_origin[2] },
    { arg->ray_direction[0], arg->ray_direction[1], arg->ray_direction[2] },
    arg->tmin, arg->tmax
  };

  uintptr_t scene_ptr = arg->scene_addr;
  // procedural primitive → IS decides (flags = 0), no payload.
  uint32_t h   = vx_rt_wtrace(scene_ptr, 0u, 0u, 0xffu, &ray);
  vx_hit_t hit;
  uint32_t sts = vx_rt_wait(h, &hit);
  uint32_t wrap_err = 0;
  while (vx_rt_sts_is_yield(sts)) {
    uint32_t action;
    float    hit_t = 0.0f;
    uint32_t attr  = 0;
    // one windowed read pulls the whole object-space ray into the f0..f5 FP window
    vx_objray_t objray;
    vx_rt_get_objray(&objray);
    wrap_err |= getw_wrap_errors(objray);
    float ox = objray.origin[0], oy = objray.origin[1], oz = objray.origin[2];
    float dx = objray.dir[0],    dy = objray.dir[1],    dz = objray.dir[2];

    // |o + t d - C|^2 = r^2  →  a t^2 + b t + c = 0
    float ocx = ox - RTU_SPHERE_CX, ocy = oy - RTU_SPHERE_CY, ocz = oz - RTU_SPHERE_CZ;
    float a = dx*dx + dy*dy + dz*dz;
    float b = 2.0f * (ocx*dx + ocy*dy + ocz*dz);
    float c = ocx*ocx + ocy*ocy + ocz*ocz - RTU_SPHERE_R*RTU_SPHERE_R;
    float disc = b*b - 4.0f*a*c;

    if (disc < 0.0f) {
      action = VX_RT_CB_IGNORE;
    } else {
      hit_t  = (-b - __builtin_sqrtf(disc)) / (2.0f * a);   // near root
      attr   = RTU_IS_ATTR_MAGIC;
      action = VX_RT_CB_ACCEPT;
    }
    // the verdict carries its own t and attribute -- no RTU state written here
    sts = vx_rt_continue(h, action, hit_t, attr, &hit);
  }

  uint32_t hit_attr   = vx_rt_get_attr(VX_RT_HIT_ATTR_0, sts);

  rtu_result_t* results = (rtu_result_t*)((uintptr_t)arg->results_addr);
  results[0].status              = sts;
  results[0].hit_t               = hit.t;
  results[0].hit_attr            = hit_attr;
  results[0].wrap_err            = wrap_err;
}
