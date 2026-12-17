// Copyright © 2026  Vortex GPGPU
// SPDX-License-Identifier: Apache-2.0

// Single-precision math in HIP, one kernel per operation, as compiled by default
// (std_, stdtrig_, and intr_ for CUDA's intrinsics) and with --use_fast_math
// (fast_, fasttrig_, fastintr_). Each result is checked against:
//   fast intrinsics        the error of OpenCL's native_* on Vortex, and where it
//                          is smaller CUDA's: __fdividef and rsqrtf 2 ULP
//   / and sqrtf            correct rounding; the fast divide as __fdividef, the
//                          fast 1 / sqrtf 2.5 ULP
//   expf, logf, sinf, ...  the limits of OpenCL; the fast ones as the intrinsics
//   64-bit divide          correct rounding; the fast one 0.6 ULP of the float result
//   rounded intrinsics     correct rounding in both; __frsqrt_rn is 1 / sqrt,
//                          each correctly rounded
// The Makefile checks which of them run on the TFU.

#define PREFIX std
#define TRIG_PREFIX stdtrig
#define INTRINSIC_PREFIX intr
#include "common.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <unistd.h>

#include "fp_accuracy.h"

using namespace fp_accuracy;

#define HIP_CHECK(_expr)                                                       \
  do {                                                                         \
    hipError_t _err = (_expr);                                                 \
    if (_err != hipSuccess) {                                                  \
      fprintf(stderr, "FAILED: '%s' returned %d (%s)\n", #_expr, (int)_err, hipGetErrorString(_err)); \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct Check {
  Reference ref;
  Bound bound, fast_bound;
};

static double fdividef(double, double b, double r) {
  return std::fabs(b) >= 0x1p-126 && std::fabs(b) <= 0x1p126 ? 2.0 * ulp(r) : kUnbounded;
}

static double ref_sincos(double a, double b) { return b < 0.0 ? std::sin(a) : std::cos(a); }
static double ref_div_f64(double a, double b) { return a / (b + 0x1p-40); }
static double ref_add(double a, double b) { return a + b; }
static double ref_add_error(double a, double b) { return (float)(a + b) - a; }
static double ref_mul(double a, double b) { return a * b; }
static double ref_frsqrt_rn(double a, double) { return 1.0 / (float)std::sqrt(a); }
static double ref_fma(double a, double b) { return std::fma((float)a, (float)b, (float)a); }

static const std::map<std::string, Check> kChecks = {
    {"__expf", {ref_exp, native_exp<1>, native_exp<1>}},
    {"__exp10f", {ref_exp10, native_exp<10>, native_exp<10>}},
    {"__logf", {ref_log, native_log<1>, native_log<1>}},
    {"__log2f", {ref_log2, native_log<2>, native_log<2>}},
    {"__log10f", {ref_log10, native_log<10>, native_log<10>}},
    {"__sinf", {ref_sin, native_trig, native_trig}},
    {"__cosf", {ref_cos, native_trig, native_trig}},
    {"__sincosf", {ref_sincos, native_trig, native_trig}},
    {"__tanf", {ref_tan, native_tan, native_tan}},
    {"__powf", {ref_pow, native_pow, native_pow}},
    {"__fdividef", {ref_div, fdividef, fdividef}},
    {"rsqrtf", {ref_rsqrt, ulps<20>, ulps<20>}},
    {"div", {ref_div, exact, fdividef}},
    {"fdividef", {ref_div, exact, fdividef}},
    {"sqrtf", {ref_sqrt, exact, exact}},
    {"invsqrt", {ref_frsqrt_rn, exact, ulps<25>}},
    {"expf", {ref_exp, ulps<30>, native_exp<1>}},
    {"exp2f", {ref_exp2, ulps<30>, native_exp<2>}},
    {"exp10f", {ref_exp10, ulps<30>, native_exp<10>}},
    {"logf", {ref_log, ulps<30>, native_log<1>}},
    {"log2f", {ref_log2, ulps<30>, native_log<2>}},
    {"log10f", {ref_log10, ulps<30>, native_log<10>}},
    {"sinf", {ref_sin, ulps<40>, native_trig}},
    {"cosf", {ref_cos, ulps<40>, native_trig}},
    {"tanf", {ref_tan, ulps<50>, native_tan}},
    {"sincosf", {ref_sincos, ulps<40>, native_trig}},
    {"powf", {ref_pow, ulps<160>, native_pow}},
    {"div_f64", {ref_div_f64, exact, ulps<6>}},
    {"__fadd_rn", {ref_add, exact, exact}},
    {"__fadd_rn_error", {ref_add_error, exact, exact}},
    {"__fmul_rn", {ref_mul, exact, exact}},
    {"__fmaf_rn", {ref_fma, exact, exact}},
    {"__fdiv_rn", {ref_div, exact, exact}},
    {"__frcp_rn", {ref_recip, exact, exact}},
    {"__fsqrt_rn", {ref_sqrt, exact, exact}},
    {"__frsqrt_rn", {ref_frsqrt_rn, exact, exact}},
};

int main(int argc, char **argv) {
  int n = 720, c;
  while ((c = getopt(argc, argv, "n:")) != -1) {
    if (c != 'n') {
      fprintf(stderr, "Usage: %s [-n inputs] [prefix...]\n", argv[0]);
      return 1;
    }
    n = atoi(optarg);
  }
  const std::set<std::string> prefixes(argv + optind, argv + argc); // empty: all

  std::vector<float> a, b, out(n);
  inputs(n, &a, &b);
  const size_t bytes = n * sizeof(float);
  float *d_a, *d_b, *d_out;
  HIP_CHECK(hipMalloc((void **)&d_a, bytes));
  HIP_CHECK(hipMalloc((void **)&d_b, bytes));
  HIP_CHECK(hipMalloc((void **)&d_out, bytes));
  HIP_CHECK(hipMemcpy(d_a, a.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_b, b.data(), bytes, hipMemcpyHostToDevice));

  int device;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  const int block = std::min(64, props.maxThreadsPerBlock);

  int failed = 0;
  for (const bool fast : {false, true}) {
    for (const Kernel *k = fast ? fast_kernels : std_kernels; k->name != nullptr; ++k) {
      if (!prefixes.empty() && prefixes.count(k->prefix) == 0)
        continue;
      const std::string name = std::string(k->prefix) + "_" + k->name;
      const Check &want = kChecks.at(k->name);
      const Bound bound = fast ? want.fast_bound : want.bound;
      // --use_fast_math assumes that infinities are absent.
      const int rules = (fast ? kFiniteOnly : 0) | (bound == exact ? 0 : kFlush);
      k->launch((n + block - 1) / block, block, d_a, d_b, d_out, n);
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(out.data(), d_out, bytes, hipMemcpyDeviceToHost));
      failed += check(name.c_str(), want.ref, bound, rules, n, a.data(), b.data(), out.data()) != 0;
    }
  }

  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipFree(d_out));

  if (failed != 0) {
    printf("FAILED: %d function(s)\n", failed);
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
