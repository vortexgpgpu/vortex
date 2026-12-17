// Exhaustive accuracy sweep of the instruction sequences the compiler emits
// for f32 fast math on the TFU, evaluated on the PE's bit-exact model
// (sw/common/tfu.cpp) against a long double reference, over every f32 input
// of each operation's domain. It prints the bounds that main.cpp checks and
// floating_point_unit.md §7.8 lists. A NaN or infinity where the exact result
// is in range is a failure, and so is anything but +inf where exp or exp10
// overflows without ninf: it is listed with its smallest input, and the exit
// status is 1. Host only; from the repository root:
//
//   S=tests/regression/tfu_fastmath/sweep_bounds.cpp
//   g++ -std=c++17 -O2 -ffp-contract=off -Isw/common $S sw/common/tfu.cpp
//       -lpthread -o sweep_bounds && ./sweep_bounds [threads]
//
// The sequences, with IEEE denormal inputs (s, b: the subnormal-input scale):
//   exp, exp10  t = x*Hi; c = fma(x, Lo, fma(x, Hi, -t)); e = ex2(t);
//               r = fma(e, min(c, ln2)*ln2, e) (Hi + Lo = log2 e or log2 10)
//               without ninf, c is not bounded and r = e where e is +-0, +-inf
//               or NaN
//   log2        lg2(x*s) - b                   (s = 2^24, b = 24 if subnormal)
//   log, log10  log2(x) * ln2; fma(l, Hi, l*Lo) (Hi + Lo = log10 2)
//   sin, cos    sinpi/cospi(fma(x, Hi, x*Lo))  (Hi + Lo = 1/pi)
//   1/x         (1 * rcp(x*s)) * s             (s = 2^24, 2^-24 or 1)
//   rsqrt       rsqrt(x*s) * s'                (s = 2^24, s' = 2^12)
#include "tfu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace vortex::tfu;

static float as_float(uint32_t u) {
  float x;
  memcpy(&x, &u, 4);
  return x;
}
static uint32_t as_bits(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  return u;
}
static float tfu(uint32_t fn, float x) { return as_float(eval(fn, as_bits(x))); }

static long double ulp_of(long double r) {
  if (r == 0) {
    return ldexpl(1.0L, -149);
  }
  int ex;
  frexpl(r, &ex);
  return ldexpl(1.0L, std::max(ex, -125) - 24);
}

// hi is c rounded toward zero, as the compiler splits it, so lo has its sign.
struct Split {
  float hi, lo;
  explicit Split(long double c) {
    hi = float(c);
    if (fabsl(hi) > fabsl(c)) {
      hi = std::nextafter(hi, 0.0f);
    }
    lo = float(c - hi);
  }
};

static const long double kPi = 3.141592653589793238462643383279502884L;
static const Split kLog2E(1.442695040888963407359924681001892137L);
static const Split kLog2Ten(3.321928094887362347870319429489390175L);
static const Split kLog10Two(0.301029995663981195213738894724493026L);
static const Split kInvPi(1 / kPi);
static const float kLn2 = float(0.693147180559945309417232121458176568L);

static float exp_seq(float x, const Split &l, bool ninf) {
  float t = x * l.hi;
  float c = std::fmaf(x, l.lo, std::fmaf(x, l.hi, -t));
  float e = tfu(FN_EX2, t);
  float r = std::fmaf(e, (ninf ? std::fmin(c, kLn2) : c) * kLn2, e);
  return (!ninf && (as_bits(e) & 0x7fffffffu) - 1u >= 0x7f7fffffu) ? e : r;
}

static float log2_seq(float x) {
  bool sub = (as_bits(x) & 0x7f800000) == 0;
  return tfu(FN_LG2, x * (sub ? 0x1p24f : 1.0f)) - (sub ? 24.0f : 0.0f);
}

static float recip_seq(float x) {
  uint32_t e = as_bits(x) & 0x7f800000;
  float s = (e == 0) ? 0x1p24f : (e >= 0x7e800000) ? 0x1p-24f
                                                   : 1.0f;
  return (1.0f * tfu(FN_RCP, x * s)) * s;
}

static float rsqrt_seq(float x) {
  bool sub = (as_bits(x) & 0x7f800000) == 0;
  return tfu(FN_RSQRT, x * (sub ? 0x1p24f : 1.0f)) * (sub ? 0x1p12f : 1.0f);
}

enum {
  EXP_ULP,
  EXP_RATIO,
  EXP_AFN_ULP,
  EXP10_ULP,
  EXP10_RATIO,
  EXP10_AFN_ULP,
  LOG2_ABS,
  LOG2_ULP,
  LOG_ABS,
  LOG_ULP,
  LOG10_ABS,
  LOG10_ULP,
  SIN_ABS,
  COS_ABS,
  RECIP_ULP,
  RSQRT_ULP,
  NUM_METRICS
};
static const char *kNames[NUM_METRICS] = {
    "exp ulp", "exp ulp / (3+2|x|)", "exp ulp, no ninf", "exp10 ulp",
    "exp10 ulp / (3+2|x|)", "exp10 ulp, no ninf",
    "log2 abs [0.5,2]", "log2 ulp elsewhere", "log abs [0.5,2]", "log ulp elsewhere",
    "log10 abs [0.5,2]", "log10 ulp elsewhere", "sin abs [-pi,pi]", "cos abs [-pi,pi]",
    "1/x ulp", "rsqrt ulp"};

struct Worst {
  long double err = 0;
  float x = 0;
  uint64_t failures = 0;
  float fail_x = 0;
  float fail_y = 0;

  // y: the computed result at x = at; r: the exact one, in range; unit: the
  // error's unit.
  void check(float y, long double r, long double unit, float at) {
    if (!std::isfinite(y)) {
      add_failures(1, at, y);
      return;
    }
    update(fabsl(y - r) / unit, at);
  }
  // The exact result r is above FLT_MAX. Next to 2^128 the sequence's error may
  // leave y finite.
  void check_overflow(float y, long double r, float at) {
    bool near = r < 0x1p128L * (1 + 0x1p-22L) && y >= 0x1.fffff8p127f;
    if (y != INFINITY && !near) {
      add_failures(1, at, y);
    }
  }
  void merge(const Worst &w) {
    update(w.err, w.x);
    if (w.failures != 0) {
      add_failures(w.failures, w.fail_x, w.fail_y);
    }
  }

private:
  void update(long double e, float at) {
    if (e > err) {
      err = e;
      x = at;
    }
  }
  void add_failures(uint64_t n, float at, float y) {
    if (failures == 0 || std::fabs(at) < std::fabs(fail_x)) {
      fail_x = at;
      fail_y = y;
    }
    failures += n;
  }
};

static void sweep(uint32_t first, uint32_t step, std::vector<Worst> &w) {
  const long double kMax = 3.40282346638528859811704183484516925e38L;
  for (uint64_t u = first; u <= 0x7f800000u; u += step) {
    for (uint32_t sign : {0u, 0x80000000u}) {
      float x = as_float(uint32_t(u) | sign);
      long double xl = x;
      long double bound = 3 + 2 * fabsl(xl);
      long double r = expl(xl);
      if (r <= kMax) {
        float y = exp_seq(x, kLog2E, true);
        w[EXP_ULP].check(y, r, ulp_of(r), x);
        w[EXP_RATIO].check(y, r, ulp_of(r) * bound, x);
        w[EXP_AFN_ULP].check(exp_seq(x, kLog2E, false), r, ulp_of(r), x);
      } else {
        w[EXP_AFN_ULP].check_overflow(exp_seq(x, kLog2E, false), r, x);
      }
      r = powl(10.0L, xl);
      if (r <= kMax) {
        float y = exp_seq(x, kLog2Ten, true);
        w[EXP10_ULP].check(y, r, ulp_of(r), x);
        w[EXP10_RATIO].check(y, r, ulp_of(r) * bound, x);
        w[EXP10_AFN_ULP].check(exp_seq(x, kLog2Ten, false), r, ulp_of(r), x);
      } else {
        w[EXP10_AFN_ULP].check_overflow(exp_seq(x, kLog2Ten, false), r, x);
      }
      if (x > 0 && std::isfinite(x)) {
        float l = log2_seq(x);
        float ln = l * kLn2;
        float lg = std::fmaf(l, kLog10Two.hi, l * kLog10Two.lo);
        long double r2 = log2l(xl), re = logl(xl), r10 = log10l(xl);
        if (x >= 0.5f && x <= 2.0f) {
          w[LOG2_ABS].check(l, r2, 1, x);
          w[LOG_ABS].check(ln, re, 1, x);
          w[LOG10_ABS].check(lg, r10, 1, x);
        } else {
          w[LOG2_ULP].check(l, r2, ulp_of(r2), x);
          w[LOG_ULP].check(ln, re, ulp_of(re), x);
          w[LOG10_ULP].check(lg, r10, ulp_of(r10), x);
        }
      }
      if (x > 0) {
        r = 1 / sqrtl(xl);
        w[RSQRT_ULP].check(rsqrt_seq(x), r, ulp_of(r), x);
      }
      r = 1 / xl;
      if (fabsl(r) <= kMax) {
        w[RECIP_ULP].check(recip_seq(x), r, ulp_of(r), x);
      }
      if (fabsl(xl) <= kPi) {
        float t = std::fmaf(x, kInvPi.hi, x * kInvPi.lo);
        w[SIN_ABS].check(tfu(FN_SINPI, t), sinl(xl), 1, x);
        w[COS_ABS].check(tfu(FN_COSPI, t), cosl(xl), 1, x);
      }
    }
  }
}

int main(int argc, char **argv) {
  unsigned n = (argc > 1) ? unsigned(atoi(argv[1])) : std::thread::hardware_concurrency();
  n = std::max(1u, n);
  std::vector<std::vector<Worst>> worst(n, std::vector<Worst>(NUM_METRICS));
  std::vector<std::thread> threads;
  for (unsigned i = 0; i < n; ++i) {
    threads.emplace_back(sweep, i, n, std::ref(worst[i]));
  }
  for (auto &t : threads) {
    t.join();
  }
  bool failed = false;
  for (int m = 0; m < NUM_METRICS; ++m) {
    Worst w;
    for (auto &v : worst) {
      w.merge(v[m]);
    }
    printf("%-22s %.6Lg at %a\n", kNames[m], w.err, w.x);
    if (w.failures != 0) {
      printf("*** error: %s: %llu results wrongly NaN, infinite or finite, the smallest at x=%a (0x%08x): %a\n",
             kNames[m], (unsigned long long)w.failures, w.fail_x, as_bits(w.fail_x), w.fail_y);
      failed = true;
    }
  }
  return failed ? 1 : 0;
}
