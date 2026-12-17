// Copyright © 2026  Vortex GPGPU
// SPDX-License-Identifier: Apache-2.0

// The kernels of the fpmath test, one per operation, named <prefix>_<operation>:
// PREFIX for operators and math functions, TRIG_PREFIX for the ones that are
// slowest in software, INTRINSIC_PREFIX for CUDA's intrinsics. main.cpp includes
// this file, and so does fast_math.cpp, which is compiled with --use_fast_math.

#pragma once

#include <hip/hip_runtime.h>

struct Kernel {
  const char *prefix, *name;
  void (*launch)(int blocks, int block, const float *x, const float *y, float *out, int n);
};

extern const Kernel std_kernels[], fast_kernels[];

#ifdef PREFIX

#define CONCAT_(a, b) a##b
#define CONCAT(a, b) CONCAT_(a, b)
#define STRING_(a) #a
#define STRING(a) STRING_(a)

// Both results of a sincos, chosen by the sign of y.
#define SINCOS(f)                                                              \
  ({                                                                           \
    float s, c;                                                                \
    f(a, &s, &c);                                                              \
    b < 0.0f ? s : c;                                                          \
  })

#define INTRINSICS(_)                                                          \
  /* Fast. */                                                                  \
  _(INTRINSIC_PREFIX, __expf, __expf(a))                                       \
  _(INTRINSIC_PREFIX, __exp10f, __exp10f(a))                                   \
  _(INTRINSIC_PREFIX, __logf, __logf(a))                                       \
  _(INTRINSIC_PREFIX, __log2f, __log2f(a))                                     \
  _(INTRINSIC_PREFIX, __log10f, __log10f(a))                                   \
  _(INTRINSIC_PREFIX, __sinf, __sinf(a))                                       \
  _(INTRINSIC_PREFIX, __cosf, __cosf(a))                                       \
  _(INTRINSIC_PREFIX, __sincosf, SINCOS(__sincosf))                            \
  _(INTRINSIC_PREFIX, __tanf, __tanf(a))                                       \
  _(INTRINSIC_PREFIX, __powf, __powf(a, b))                                    \
  _(INTRINSIC_PREFIX, __fdividef, __fdividef(a, b))                            \
  /* With a stated rounding. */                                                \
  _(INTRINSIC_PREFIX, __fadd_rn, __fadd_rn(a, b))                              \
  _(INTRINSIC_PREFIX, __fadd_rn_error, __fsub_rn(__fadd_rn(a, b), a))          \
  _(INTRINSIC_PREFIX, __fmul_rn, __fmul_rn(a, b))                              \
  _(INTRINSIC_PREFIX, __fmaf_rn, __fmaf_rn(a, b, a))                           \
  _(INTRINSIC_PREFIX, __fdiv_rn, __fdiv_rn(a, b))                              \
  _(INTRINSIC_PREFIX, __frcp_rn, __frcp_rn(a))                                 \
  _(INTRINSIC_PREFIX, __fsqrt_rn, __fsqrt_rn(a))                               \
  _(INTRINSIC_PREFIX, __frsqrt_rn, __frsqrt_rn(a))

#define FUNCTIONS(_)                                                           \
  _(PREFIX, div, a / b)                                                        \
  _(PREFIX, fdividef, fdividef(a, b))                                          \
  _(PREFIX, sqrtf, sqrtf(a))                                                   \
  _(PREFIX, rsqrtf, rsqrtf(a))                                                 \
  _(PREFIX, invsqrt, 1.0f / sqrtf(a))                                          \
  _(PREFIX, expf, expf(a))                                                     \
  _(PREFIX, exp2f, exp2f(a))                                                   \
  _(PREFIX, exp10f, exp10f(a))                                                 \
  _(PREFIX, logf, logf(a))                                                     \
  _(PREFIX, log2f, log2f(a))                                                   \
  _(PREFIX, log10f, log10f(a))                                                 \
  _(PREFIX, sincosf, SINCOS(sincosf))                                          \
  _(PREFIX, powf, powf(a, b))                                                  \
  /* Not narrowable to a float divide: the divisor is no float. */             \
  _(PREFIX, div_f64, (float)((double)a / ((double)b + 0x1p-40)))

#define TRIG_FUNCTIONS(_)                                                      \
  _(TRIG_PREFIX, sinf, sinf(a))                                                \
  _(TRIG_PREFIX, cosf, cosf(a))                                                \
  _(TRIG_PREFIX, tanf, tanf(a))

#define DEFINE_KERNEL(prefix, name, expr)                                      \
  extern "C" __global__ void CONCAT(prefix, _##name)(const float *x, const float *y, float *out, int n) { \
    const int i = blockIdx.x * blockDim.x + threadIdx.x;                       \
    if (i < n) {                                                               \
      const float a = x[i];                                                    \
      [[maybe_unused]] const float b = y[i];                                   \
      out[i] = expr;                                                           \
    }                                                                          \
  }

#define TABLE_ENTRY(prefix, name, expr)                                        \
  {STRING(prefix), #name, [](int blocks, int block, const float *x, const float *y, float *out, int n) { \
     CONCAT(prefix, _##name)<<<blocks, block>>>(x, y, out, n);                 \
   }},

INTRINSICS(DEFINE_KERNEL)
FUNCTIONS(DEFINE_KERNEL)
TRIG_FUNCTIONS(DEFINE_KERNEL)

#ifndef __HIP_DEVICE_COMPILE__
const Kernel CONCAT(PREFIX, _kernels)[] = {
    INTRINSICS(TABLE_ENTRY) FUNCTIONS(TABLE_ENTRY) TRIG_FUNCTIONS(TABLE_ENTRY){nullptr, nullptr, nullptr}};
#endif

#endif
