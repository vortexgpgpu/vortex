// Exhaustive accuracy sweep of the instruction sequences the compiler emits
// for f32 fast math on the TFU, evaluated on the PE's bit-exact model
// (sw/common/tfu.cpp) against a long double reference, over every f32 input
// of each operation's domain. It prints the bounds that main.cpp checks and
// floating_point_unit.md §7.8 lists. Host only; from the repository root:
//
//   S=tests/regression/tfu_fastmath/sweep_bounds.cpp
//   g++ -std=c++17 -O2 -ffp-contract=off -Isw/common $S sw/common/tfu.cpp
//       -lpthread -o sweep_bounds && ./sweep_bounds [threads]
//
// The sequences, with IEEE denormal inputs (s, b: the subnormal-input scale):
//   exp, exp10  t = x*Hi; c = fma(x, Lo, fma(x, Hi, -t)); e = ex2(t);
//               r = fma(e, c*ln2, e)           (Hi + Lo = log2 e or log2 10)
//               without ninf, r = e where e is +-0, +-inf or NaN
//   log2        lg2(x*s) - b                   (s = 2^24, b = 24 if subnormal)
//   log, log10  log2(x) * ln2; fma(l, Hi, l*Lo) (Hi + Lo = log10 2)
//   sin, cos    sinpi/cospi(fma(x, Hi, x*Lo))  (Hi + Lo = 1/pi)
//   1/x         (1 * rcp(x*s)) * s             (s = 2^24, 2^-24 or 1)
//   rsqrt       rsqrt(x*s) * s'                (s = 2^24, s' = 2^12)
//   sqrt        (x*s) * rsqrt(x*s) * s'        (s = 2^24, s' = 2^-12)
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
  float r = std::fmaf(e, c * kLn2, e);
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

static float sqrt_seq(float x) {
  bool sub = (as_bits(x) & 0x7f800000) == 0;
  float xs = x * (sub ? 0x1p24f : 1.0f);
  return (xs * tfu(FN_RSQRT, xs)) * (sub ? 0x1p-12f : 1.0f);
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
  SQRT_ULP,
  NUM_METRICS
};
static const char *kNames[NUM_METRICS] = {
    "exp ulp", "exp ulp / (3+2|x|)", "exp ulp, no ninf", "exp10 ulp",
    "exp10 ulp / (3+2|x|)", "exp10 ulp, no ninf",
    "log2 abs [0.5,2]", "log2 ulp elsewhere", "log abs [0.5,2]", "log ulp elsewhere",
    "log10 abs [0.5,2]", "log10 ulp elsewhere", "sin abs [-pi,pi]", "cos abs [-pi,pi]",
    "1/x ulp", "rsqrt ulp", "sqrt ulp"};

struct Worst {
  long double err = 0;
  float x = 0;
  void update(long double e, float at) {
    if (e > err) {
      err = e;
      x = at;
    }
  }
};

static void sweep(uint32_t first, uint32_t step, std::vector<Worst> &w) {
  const long double kMax = 3.40282346638528859811704183484516925e38L;
  for (uint64_t u = first; u < 0x7f800000u; u += step) {
    for (uint32_t sign : {0u, 0x80000000u}) {
      float x = as_float(uint32_t(u) | sign);
      long double xl = x;
      long double bound = 3 + 2 * fabsl(xl);
      long double r = expl(xl);
      if (r <= kMax) {
        long double e = fabsl(exp_seq(x, kLog2E, true) - r) / ulp_of(r);
        w[EXP_ULP].update(e, x);
        w[EXP_RATIO].update(e / bound, x);
        w[EXP_AFN_ULP].update(fabsl(exp_seq(x, kLog2E, false) - r) / ulp_of(r), x);
      }
      r = powl(10.0L, xl);
      if (r <= kMax) {
        long double e = fabsl(exp_seq(x, kLog2Ten, true) - r) / ulp_of(r);
        w[EXP10_ULP].update(e, x);
        w[EXP10_RATIO].update(e / bound, x);
        w[EXP10_AFN_ULP].update(fabsl(exp_seq(x, kLog2Ten, false) - r) / ulp_of(r), x);
      }
      if (x > 0) {
        float l = log2_seq(x);
        float ln = l * kLn2;
        float lg = std::fmaf(l, kLog10Two.hi, l * kLog10Two.lo);
        long double r2 = log2l(xl), re = logl(xl), r10 = log10l(xl);
        if (x >= 0.5f && x <= 2.0f) {
          w[LOG2_ABS].update(fabsl(l - r2), x);
          w[LOG_ABS].update(fabsl(ln - re), x);
          w[LOG10_ABS].update(fabsl(lg - r10), x);
        } else {
          w[LOG2_ULP].update(fabsl(l - r2) / ulp_of(r2), x);
          w[LOG_ULP].update(fabsl(ln - re) / ulp_of(re), x);
          w[LOG10_ULP].update(fabsl(lg - r10) / ulp_of(r10), x);
        }
        long double rs = 1 / sqrtl(xl);
        w[RSQRT_ULP].update(fabsl(rsqrt_seq(x) - rs) / ulp_of(rs), x);
        long double sq = sqrtl(xl);
        w[SQRT_ULP].update(fabsl(sqrt_seq(x) - sq) / ulp_of(sq), x);
      }
      r = 1 / xl;
      if (fabsl(r) <= kMax) {
        w[RECIP_ULP].update(fabsl(recip_seq(x) - r) / ulp_of(r), x);
      }
      if (fabsl(xl) <= kPi) {
        float t = std::fmaf(x, kInvPi.hi, x * kInvPi.lo);
        w[SIN_ABS].update(fabsl(tfu(FN_SINPI, t) - sinl(xl)), x);
        w[COS_ABS].update(fabsl(tfu(FN_COSPI, t) - cosl(xl)), x);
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
  for (int m = 0; m < NUM_METRICS; ++m) {
    Worst w;
    for (auto &v : worst) {
      w.update(v[m].err, v[m].x);
    }
    printf("%-22s %.6Lg at %a\n", kNames[m], w.err, w.x);
  }
  return 0;
}
