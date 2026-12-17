// Copyright © 2026  Vortex GPGPU
// SPDX-License-Identifier: Apache-2.0

// Checks single-precision math results against the error an API or a driver
// states for them. Shared by the OpenCL and HIP fpmath tests.

#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace fp_accuracy {

// The smaller gap between floats next to v (the one below a power of two).
inline double ulp(double v) {
  v = std::fmin(std::fabs(v), 0x1p128);
  if (v < FLT_MIN)
    return 0x1p-149;
  int e;
  const double m = std::frexp(v, &e);
  return std::ldexp(1.0, e - (m == 0.5 ? 25 : 24));
}

// The largest absolute error allowed at (a, b), whose exact result is r, or
// kUnbounded where nothing is stated. kExact asks for the correctly rounded result.
using Bound = double (*)(double a, double b, double r);
constexpr double kUnbounded = -1.0;
constexpr double kExact = 0.0;

using Reference = double (*)(double a, double b);

enum Rules {
  kIeee = 0,
  kFlush = 1,      // a subnormal operand or result may read as zero
  kFiniteOnly = 2, // nothing is stated for infinities and NaN
};

inline bool subnormal(double v) { return v != 0.0 && std::fabs(v) < FLT_MIN; }

inline bool within(float got, double r, double bound, int rules) {
  if (std::isnan(r) || std::isnan(got))
    return std::isnan(r) && std::isnan(got);
  if (bound == kExact)
    return got == (float)r && std::signbit(got) == std::signbit(r);
  if (std::isinf(r))
    return got == r;
  if ((rules & kFlush) && subnormal(r) && std::fabs(got) <= FLT_MIN)
    return true;
  // Infinity stands for 2^128, the next value after FLT_MAX.
  const auto clamp = [](double v) { return std::fmax(-0x1p128, std::fmin(v, 0x1p128)); };
  return std::fabs(clamp(got) - clamp(r)) <= bound;
}

// Checks n results of one function; prints and returns the number out of bounds.
inline int check(const char *name, Reference ref, Bound bound, int rules, int n,
                 const float *a, const float *b, const float *got) {
  int checked = 0, bad = 0;
  double worst = 0.0;
  for (int i = 0; i < n; ++i) {
    const double x = a[i], y = b[i], r = ref(x, y);
    if ((rules & kFiniteOnly) && !(std::isfinite(x) && std::isfinite(y) && std::isfinite((float)r)))
      continue;
    const double limit = bound(x, y, r);
    if (limit == kUnbounded)
      continue;
    ++checked;
    bool ok = within(got[i], r, limit, rules);
    if (ok && limit > 0.0 && std::isfinite(r) && std::isfinite(got[i]) && !subnormal(r))
      worst = std::fmax(worst, std::fabs(got[i] - r) / limit);
    // Either subnormal operand may have been flushed without the other.
    for (int flush = 1; !ok && (rules & kFlush) && flush < 4; ++flush) {
      const double fx = (flush & 1) && subnormal(x) ? std::copysign(0.0, x) : x;
      const double fy = (flush & 2) && subnormal(y) ? std::copysign(0.0, y) : y;
      if (fx == x && fy == y)
        continue;
      const double fr = ref(fx, fy);
      ok = within(got[i], fr, std::fmax(bound(fx, fy, fr), 0.0), rules);
    }
    if (!ok && bad++ < 4)
      printf("  %s(%a, %a) = %a, expected %a\n", name, a[i], b[i], got[i], (double)(float)r);
  }
  if (bad != 0 || checked == 0)
    printf("%s: FAIL (%d of %d out of bounds)\n", name, bad, checked);
  else
    printf("%s: pass (%d checked, worst %.3f of the bound)\n", name, checked, worst);
  return checked == 0 ? 1 : bad;
}

// Operands that reach every range the bounds distinguish.
inline void inputs(int n, std::vector<float> *a, std::vector<float> *b) {
  static const float special[] = {
      0.0f, -0.0f, INFINITY, -INFINITY, NAN, 1.0f, -1.0f, FLT_MAX, FLT_MIN, -FLT_MIN,
      0x1p-127f, 0x1p-140f, -0x1p-149f, 0x1p126f, 0x1.8p126f, -0x1p127f, 0x1p-126f, 0x1.000002p0f,
  };
  const int nspecial = sizeof(special) / sizeof(special[0]);
  const double pi = 3.14159265358979323846;
  std::mt19937 gen(2026);
  const auto real = [&gen]() { return gen() * 0x1p-32; };
  const auto any = [&gen]() {
    const uint32_t bits = gen();
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
  };
  const auto scaled = [&](int range) {
    const double m = (1.0 + real()) * (gen() & 1 ? 1.0 : -1.0);
    return (float)std::ldexp(m, (int)(gen() % (2 * range)) - range);
  };
  a->resize(n);
  b->resize(n);
  for (int i = 0; i < n; ++i) {
    float x;
    switch (i % 8) {
    case 0: x = any(); break;
    case 1: x = scaled(30); break;
    case 2: x = (float)(1.0 + std::ldexp(2.0 * real() - 1.0, -(int)(gen() % 24))); break;
    case 3: x = (float)(((int)(gen() % 83443) - 41721) * (pi / 2) + (real() - 0.5) * 0x1p-8); break;
    case 4: x = (float)((2.0 * real() - 1.0) * pi); break;
    case 5: x = (float)((2.0 * real() - 1.0) * 100.0); break;
    case 6: x = (float)(0.5 + 1.5 * real()); break;
    default: x = special[(i / 8) % nspecial]; break;
    }
    (*a)[i] = x;
    switch ((i / 8) % 5) {
    case 0: (*b)[i] = any(); break;
    case 1: (*b)[i] = (float)((2.0 * real() - 1.0) * 20.0); break;
    case 2: (*b)[i] = scaled(126); break;
    case 3: (*b)[i] = scaled(4); break;
    default: (*b)[i] = special[(i / 40) % nspecial]; break;
    }
  }
}

// ---- References ------------------------------------------------------------

inline double ref_div(double a, double b) { return a / b; }
inline double ref_recip(double a, double) { return 1.0 / a; }
inline double ref_sqrt(double a, double) { return std::sqrt(a); }
inline double ref_rsqrt(double a, double) { return 1.0 / std::sqrt(a); }
inline double ref_exp(double a, double) { return std::exp(a); }
inline double ref_exp2(double a, double) { return std::exp2(a); }
inline double ref_exp10(double a, double) { return std::pow(10.0, a); }
inline double ref_log(double a, double) { return std::log(a); }
inline double ref_log2(double a, double) { return std::log2(a); }
inline double ref_log10(double a, double) { return std::log10(a); }
inline double ref_sin(double a, double) { return std::sin(a); }
inline double ref_cos(double a, double) { return std::cos(a); }
inline double ref_tan(double a, double) { return std::tan(a); }
inline double ref_tanh(double a, double) { return std::tanh(a); }
inline double ref_pow(double a, double b) { return std::pow(a, b); }

// ---- Bounds ----------------------------------------------------------------

inline double exact(double, double, double) { return kExact; }

// N / 10 ULP.
template <int N> double ulps(double, double, double r) { return N / 10.0 * ulp(r); }

// OpenCL's native_* on Vortex.
// ex2(t), t = a * log2(base) with a rounded constant and product: the error of t
// adds at most |t| ULP.
template <int Base> double native_exp(double a, double, double r) {
  const double t = Base == 2 ? 0.0 : a * std::log2(Base == 10 ? 10.0 : std::exp(1.0));
  return (1.0 + std::fabs(t)) * ulp(r);
}
// lg2(a) * log_Base(2), and Base = 1 for e: absolute where the result nears 0.
// log10 is at the limit CUDA states for __log10f there, the others below theirs.
template <int Base> double native_log(double a, double, double r) {
  if (a >= 0.5 && a <= 2.0)
    return Base == 10 ? 0x1p-24 : 0x1p-23;
  return (Base == 2 ? 1.5 : 2.5) * ulp(r);
}
// sinpi, cospi of a * (1 / pi): the error of the argument, then the TFU's own.
// On [-pi, pi] the limit CUDA states for __sinf and __cosf.
inline double native_trig(double a, double, double) {
  if (std::fabs(a) <= 3.1415927)
    return std::exp2(-21.41);
  return std::fabs(a) * std::exp2(-23.25) + std::exp2(-22.33);
}
inline double native_tan(double a, double, double r) {
  const double e = native_trig(a, 0.0, 0.0), c = std::fabs(std::cos(a));
  return c > 2.0 * e ? (1.0 + std::fabs(r)) * e / (c - e) + 2.5 * ulp(r) : kUnbounded;
}
// ex2(b * lg2(a)) for a normal a.
inline double native_pow(double a, double b, double r) {
  if (!(a >= FLT_MIN && std::isfinite(a) && std::isfinite(b)))
    return kUnbounded;
  const double l = std::log2(a), t = b * l;
  if (std::fabs(t) > 126.0)
    return kUnbounded;
  const double dt = std::fabs(b) * (a >= 0.5 && a <= 2.0 ? std::exp2(-23.25) : 1.093 * ulp(l)) + ulp(t);
  return ulp(r) + r * (std::exp2(dt) - 1.0);
}

} // namespace fp_accuracy
