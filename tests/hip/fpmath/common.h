// Copyright © 2026  Vortex GPGPU
// SPDX-License-Identifier: Apache-2.0

// The kernels of the fpmath test, one per operation, named <PREFIX>_<operation>.
// main.cpp includes this file as std and fast_math.cpp, which is compiled with
// --use_fast_math, as fast.

#pragma once

#include <hip/hip_runtime.h>

struct Kernel {
  const char *name;
  void (*launch)(int blocks, int block, const float *x, const float *y, float *out, int n);
};

extern const Kernel std_kernels[], fast_kernels[];

#ifdef PREFIX

#define CONCAT_(a, b) a##b
#define CONCAT(a, b) CONCAT_(a, b)

// Both results of a sincos, chosen by the sign of y.
#define SINCOS(f)                                                              \
  ({                                                                           \
    float s, c;                                                                \
    f(a, &s, &c);                                                              \
    b < 0.0f ? s : c;                                                          \
  })

#define KERNELS(_)                                                             \
  /* Fast intrinsics, and rsqrtf. */                                           \
  _(__expf, __expf(a))                                                         \
  _(__exp10f, __exp10f(a))                                                     \
  _(__logf, __logf(a))                                                         \
  _(__log2f, __log2f(a))                                                       \
  _(__log10f, __log10f(a))                                                     \
  _(__sinf, __sinf(a))                                                         \
  _(__cosf, __cosf(a))                                                         \
  _(__sincosf, SINCOS(__sincosf))                                              \
  _(__tanf, __tanf(a))                                                         \
  _(__powf, __powf(a, b))                                                      \
  _(__fdividef, __fdividef(a, b))                                              \
  _(rsqrtf, rsqrtf(a))                                                         \
  /* Operators and math functions. */                                          \
  _(div, a / b)                                                                \
  _(sqrtf, sqrtf(a))                                                           \
  _(invsqrt, 1.0f / sqrtf(a))                                                  \
  _(expf, expf(a))                                                             \
  _(logf, logf(a))                                                             \
  _(sinf, sinf(a))                                                             \
  _(sincosf, SINCOS(sincosf))                                                  \
  _(powf, powf(a, b))                                                          \
  /* Not narrowable to a float divide: the divisor is no float. */             \
  _(div_f64, (float)((double)a / ((double)b + 0x1p-40)))                       \
  /* Intrinsics with a stated rounding. */                                     \
  _(__fadd_rn, __fadd_rn(a, b))                                                \
  _(__fadd_rn_error, __fsub_rn(__fadd_rn(a, b), a))                            \
  _(__fmul_rn, __fmul_rn(a, b))                                                \
  _(__fmaf_rn, __fmaf_rn(a, b, a))                                             \
  _(__fdiv_rn, __fdiv_rn(a, b))                                                \
  _(__frcp_rn, __frcp_rn(a))                                                   \
  _(__fsqrt_rn, __fsqrt_rn(a))                                                 \
  _(__frsqrt_rn, __frsqrt_rn(a))

#define DEFINE_KERNEL(name, expr)                                              \
  extern "C" __global__ void CONCAT(PREFIX, _##name)(const float *x, const float *y, float *out, int n) { \
    const int i = blockIdx.x * blockDim.x + threadIdx.x;                       \
    if (i < n) {                                                               \
      const float a = x[i];                                                    \
      [[maybe_unused]] const float b = y[i];                                   \
      out[i] = expr;                                                           \
    }                                                                          \
  }

#define TABLE_ENTRY(name, expr)                                                \
  {#name, [](int blocks, int block, const float *x, const float *y, float *out, int n) { \
     CONCAT(PREFIX, _##name)<<<blocks, block>>>(x, y, out, n);                 \
   }},

KERNELS(DEFINE_KERNEL)

#ifndef __HIP_DEVICE_COMPILE__
const Kernel CONCAT(PREFIX, _kernels)[] = {KERNELS(TABLE_ENTRY){nullptr, nullptr}};
#endif

#endif
