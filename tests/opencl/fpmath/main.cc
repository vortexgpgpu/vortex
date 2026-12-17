// Copyright © 2026  Vortex GPGPU
// SPDX-License-Identifier: Apache-2.0

// Single-precision math in OpenCL C, one kernel per operation, under the build
// options that decide whether it may be approximate. Each result is checked
// against the error the OpenCL C specification allows, or for native_*, which
// it leaves to the implementation, the error pocl's Vortex driver documents:
//   std_     no options: OpenCL C 1.2 §7.4 (ULP); divide and square root are
//            fdiv.s and fsqrt.s, so correctly rounded
//   native_  the error of the TFU sequence each is made of (fp_accuracy.h)
//   half_    8192 ULP (§6.12.2), sin, cos and tan within +-2^16
//   fast_    -cl-fast-relaxed-math: the smaller of the limits in OpenCL C 3.0
//            §7.4's relaxed table (1.2 states none) and the driver's maximum
//            errors
//   vec_     the same for calls on vectors, *_<N> on float<N>
//   cr_      -cl-fp32-correctly-rounded-divide-sqrt, crfast_ with both options
// The Makefile checks which of them the driver put on the TFU.

#include <CL/cl.h>
#include <fstream>
#include <iterator>
#include <random>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

#include "fp_accuracy.h"

using namespace fp_accuracy;

#define CL_CHECK(_expr)                                                        \
  do {                                                                         \
    cl_int _err = _expr;                                                       \
    if (_err != CL_SUCCESS) {                                                  \
      fprintf(stderr, "FAILED: '%s' returned %d\n", #_expr, (int)_err);        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CL_CHECK_ERR(_expr)                                                    \
  ({                                                                           \
    cl_int _err = CL_INVALID_VALUE;                                            \
    decltype(_expr) _ret = _expr;                                              \
    if (_err != CL_SUCCESS) {                                                  \
      fprintf(stderr, "FAILED: '%s' returned %d\n", #_expr, (int)_err);        \
      exit(1);                                                                 \
    }                                                                          \
    _ret;                                                                      \
  })

struct Op {
  const char *name;
  Reference ref;
  Bound bound;
  int width = 1;
};

static double half_bound(double, double, double r) { return 8192.0 * ulp(r); }
static double half_trig(double a, double, double r) {
  return std::fabs(a) <= 0x1p16 ? 8192.0 * ulp(r) : std::isfinite(a) ? kUnbounded : 0x1p-149;
}
static double half_powr(double a, double b, double r) {
  return a >= 0.0 && std::isfinite(a) && std::isfinite(b) && (a != 0.0 || b != 0.0) ? 8192.0 * ulp(r) : kUnbounded;
}

// Maxima over all f32 inputs, for pow and powr over a sample, rounded up.
static double relaxed_exp(double, double, double r) { return 1.45 * ulp(r); }
static double relaxed_exp2(double, double, double r) { return 0.9645 * ulp(r); }
template <int Base> static double relaxed_log(double a, double, double r) {
  if (!(a > 0.0))
    return kUnbounded;
  if (a >= 0.5 && a <= 2.0)
    return 1.0005e-7;
  return (Base == 2 ? 1.1 : Base == 10 ? 1.8 : 2.0145) * ulp(r);
}
static double relaxed_trig(double a, double, double) {
  return std::fabs(a) <= (double)(float)M_PI ? 2.83e-7 : kUnbounded;
}
// sin(a) / cos(a), each with the error above.
static double relaxed_tan(double a, double, double r) {
  const double e = relaxed_trig(a, 0.0, 0.0), c = std::fabs(std::cos(a));
  return e != kUnbounded && c > 2.0 * e ? (1.0 + std::fabs(r)) * e / (c - e) + 2.5 * ulp(r) : kUnbounded;
}
// The table leaves x = y = 0 undefined, and for x < 0 any y but an integer up to 2^24.
static double relaxed_pow(double a, double b, double r) {
  const bool undefined = a == 0.0 ? b == 0.0 : a < 0.0 && (std::rint(b) != b || std::fabs(b) > 0x1p24);
  return undefined ? kUnbounded : 823.0 * ulp(r);
}
static double relaxed_powr(double a, double b, double r) {
  return a > 0.0 || (a == 0.0 && b != 0.0) ? 821.0 * ulp(r) : kUnbounded;
}
static double relaxed_tanh(double, double, double r) { return std::fabs(r) * std::exp2(-11.58); }
static double relaxed_div(double a, double b, double r) {
  const auto in_range = [](double v) { return std::fabs(v) >= 0x1p-62 && std::fabs(v) <= 0x1p62; };
  return in_range(a) && in_range(b) ? 2.5 * ulp(r) : kUnbounded;
}
static double relaxed_recip(double a, double, double r) {
  return std::fabs(a) >= 0x1p-126 && std::fabs(a) <= 0x1p126 ? 2.5 * ulp(r) : kUnbounded;
}

static const std::vector<Op> kDivSqrt = {
    {"div", ref_div, exact},
    {"recip", ref_recip, exact},
    {"sqrt", ref_sqrt, exact},
    {"rsqrt", ref_rsqrt, ulps<20>},
    {"invsqrt", ref_rsqrt, ulps<20>},
};

static const std::vector<Op> kDivSqrtRelaxed = {
    {"div", ref_div, relaxed_div},
    {"recip", ref_recip, relaxed_recip},
    {"sqrt", ref_sqrt, exact},
    {"rsqrt", ref_rsqrt, ulps<20>},
    {"invsqrt", ref_rsqrt, ulps<20>},
};

static const std::vector<Op> kElementary = {
    {"exp", ref_exp, ulps<30>},     {"exp2", ref_exp2, ulps<30>},
    {"exp10", ref_exp10, ulps<30>}, {"log", ref_log, ulps<30>},
    {"log2", ref_log2, ulps<30>},   {"log10", ref_log10, ulps<30>},
    {"sin", ref_sin, ulps<40>},     {"cos", ref_cos, ulps<40>},
    {"tanh", ref_tanh, ulps<50>},
};

// exp10 at software's maximum error, 3.88 ULP, for a device without the TFU.
static const std::vector<Op> kElementaryRelaxed = {
    {"exp", ref_exp, relaxed_exp},      {"exp2", ref_exp2, relaxed_exp2},
    {"exp10", ref_exp10, ulps<39>},     {"log", ref_log, relaxed_log<1>},
    {"log2", ref_log2, relaxed_log<2>}, {"log10", ref_log10, relaxed_log<10>},
    {"sin", ref_sin, relaxed_trig},     {"cos", ref_cos, relaxed_trig},
    {"tanh", ref_tanh, relaxed_tanh},
};

static const std::vector<Op> kPowerRelaxed = {
    {"tan", ref_tan, relaxed_tan},
    {"pow", ref_pow, relaxed_pow},
    {"powr", ref_pow, relaxed_powr},
};

static const std::vector<Op> kVectorRelaxed = {
    {"exp_2", ref_exp, relaxed_exp, 2},
    {"exp2_4", ref_exp2, relaxed_exp2, 4},
    {"exp10_8", ref_exp10, relaxed_exp, 8},
    {"log_2", ref_log, relaxed_log<1>, 2},
    {"log2_4", ref_log2, relaxed_log<2>, 4},
    {"log10_8", ref_log10, relaxed_log<10>, 8},
    {"sin_2", ref_sin, relaxed_trig, 2},
    {"cos_4", ref_cos, relaxed_trig, 4},
    {"tanh_8", ref_tanh, relaxed_tanh, 8},
    {"tan_2", ref_tan, relaxed_tan, 2},
    {"pow_4", ref_pow, relaxed_pow, 4},
    {"powr_8", ref_pow, relaxed_powr, 8},
};

static const std::vector<Op> kNative = {
    {"native_exp", ref_exp, native_exp<1>},
    {"native_exp2", ref_exp2, native_exp<2>},
    {"native_exp10", ref_exp10, native_exp<10>},
    {"native_log", ref_log, native_log<1>},
    {"native_log2", ref_log2, native_log<2>},
    {"native_log10", ref_log10, native_log<10>},
    {"native_sin", ref_sin, native_trig},
    {"native_cos", ref_cos, native_trig},
    {"native_tan", ref_tan, native_tan},
    {"native_powr", ref_pow, native_pow},
    {"native_recip", ref_recip, ulps<25>},
    {"native_divide", ref_div, ulps<25>},
    {"native_rsqrt", ref_rsqrt, ulps<20>},
    {"native_sqrt", ref_sqrt, exact},
};

static const std::vector<Op> kHalf = {
    {"half_exp", ref_exp, half_bound},     {"half_exp2", ref_exp2, half_bound},
    {"half_exp10", ref_exp10, half_bound}, {"half_log", ref_log, half_bound},
    {"half_log2", ref_log2, half_bound},   {"half_log10", ref_log10, half_bound},
    {"half_sin", ref_sin, half_trig},      {"half_cos", ref_cos, half_trig},
    {"half_tan", ref_tan, half_trig},      {"half_powr", ref_pow, half_powr},
    {"half_recip", ref_recip, half_bound}, {"half_divide", ref_div, half_bound},
    {"half_rsqrt", ref_rsqrt, half_bound}, {"half_sqrt", ref_sqrt, exact},
};

struct Group {
  const char *define;
  const std::vector<Op> *ops;
  int rules;
  bool relaxed_operands = false; // those of relaxed_operands()
};

struct Program {
  const char *prefix;
  const char *options;
  std::vector<Group> groups;
};

// Appends the inputs where the TFU sequences of log, log2, log10, sin, exp2, exp
// and exp10 err most, and the most negative float. Then changes b so that a^b is
// finite and not near 1 where a is near 1, which takes a large exponent, and
// where a is negative, which takes an integer one.
static void relaxed_operands(std::vector<float> *pa, std::vector<float> *pb) {
  std::vector<float> &a = *pa, &b = *pb;
  static const float worst[8] = {0x1.02ea6cp+1f, 0x1.00c70ap-1f,  0x1.02cfb6p+1f, 0x1.8fcaaep+1f,
                                 -0x1.ec04p-16f, -0x1.7a88b8p+3f, 0x1.3dbcb8p+3f, -FLT_MAX};
  a.insert(a.end(), worst, worst + 8);
  b.resize(a.size(), 1.0f);
  std::mt19937 gen(2027);
  for (size_t i = 0; i < a.size(); ++i) {
    const double t = (gen() * 0x1p-31 - 1.0) * 126.0, l = std::log2(std::fabs(a[i]));
    const double y = l != 0.0 ? t / l : t;
    if (a[i] < 0.0f)
      b[i] = (float)std::rint(y);
    else if (a[i] != 1.0f && std::fabs(a[i] - 1.0f) < 0.125f)
      b[i] = (float)y;
  }
}

int main(int argc, char **argv) {
  int n = 720, c;
  while ((c = getopt(argc, argv, "n:")) != -1) {
    if (c != 'n') {
      fprintf(stderr, "Usage: %s [-n inputs] [prefix...]\n", argv[0]);
      return 1;
    }
    n = (atoi(optarg) + 7) & ~7; // whole vectors
  }
  const std::set<std::string> prefixes(argv + optind, argv + argc); // empty: all

  cl_platform_id platform;
  cl_device_id device;
  CL_CHECK(clGetPlatformIDs(1, &platform, NULL));
  CL_CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_DEFAULT, 1, &device, NULL));
  cl_context context = CL_CHECK_ERR(clCreateContext(NULL, 1, &device, NULL, NULL, &_err));
  cl_command_queue queue = CL_CHECK_ERR(clCreateCommandQueue(context, device, 0, &_err));

  std::vector<Program> programs = {
      {"std", "", {{"DIVSQRT", &kDivSqrt, kIeee}, {"ELEMENTARY", &kElementary, kIeee}}},
      {"native", "", {{"NATIVE", &kNative, kFlush}}},
      {"half", "", {{"HALF", &kHalf, kFlush}}},
      {"fast", "-cl-fast-relaxed-math",
       {{"DIVSQRT", &kDivSqrtRelaxed, kFlush | kFiniteOnly},
        {"ELEMENTARY", &kElementaryRelaxed, kFlush | kFiniteOnly, true},
        {"POWER", &kPowerRelaxed, kFlush | kFiniteOnly, true}}},
      {"vec", "-cl-fast-relaxed-math", {{"VECTOR", &kVectorRelaxed, kFlush | kFiniteOnly, true}}},
      {"cr", "-cl-fp32-correctly-rounded-divide-sqrt",
       {{"DIVSQRT", &kDivSqrt, kIeee}, {"NATIVE", &kNative, kFlush}}},
      {"crfast", "-cl-fp32-correctly-rounded-divide-sqrt -cl-fast-relaxed-math",
       {{"DIVSQRT", &kDivSqrt, kFiniteOnly}}},
  };

  std::vector<float> a, b;
  inputs(n, &a, &b);
  std::vector<float> relaxed_a = a, relaxed_b = b;
  relaxed_operands(&relaxed_a, &relaxed_b);
  std::vector<float> out(relaxed_a.size());
  const size_t bytes = n * sizeof(float), relaxed_bytes = out.size() * sizeof(float);
  cl_mem buffers[5];
  buffers[0] = CL_CHECK_ERR(clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, a.data(), &_err));
  buffers[1] = CL_CHECK_ERR(clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, b.data(), &_err));
  buffers[2] = CL_CHECK_ERR(clCreateBuffer(context, CL_MEM_WRITE_ONLY, relaxed_bytes, NULL, &_err));
  buffers[3] = CL_CHECK_ERR(clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, relaxed_bytes, relaxed_a.data(), &_err));
  buffers[4] = CL_CHECK_ERR(clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, relaxed_bytes, relaxed_b.data(), &_err));

  std::ifstream file("kernel.cl");
  const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  const char *text = source.c_str();

  int failed = 0;
  for (const Program &p : programs) {
    if (!prefixes.empty() && prefixes.count(p.prefix) == 0)
      continue;
    std::string options = std::string(p.options) + " -DPREFIX=" + p.prefix;
    for (const Group &g : p.groups)
      options += std::string(" -D") + g.define;
    printf("%s: %s\n", p.prefix, p.options);
    cl_program program = CL_CHECK_ERR(clCreateProgramWithSource(context, 1, &text, NULL, &_err));
    if (clBuildProgram(program, 1, &device, options.c_str(), NULL, NULL) != CL_SUCCESS) {
      std::vector<char> log(65536);
      clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log.size(), log.data(), NULL);
      printf("FAILED: build with '%s'\n%s\n", options.c_str(), log.data());
      ++failed;
      continue;
    }
    for (const Group &g : p.groups) {
      const std::vector<float> &x = g.relaxed_operands ? relaxed_a : a;
      const std::vector<float> &y = g.relaxed_operands ? relaxed_b : b;
      const cl_mem args[] = {buffers[g.relaxed_operands ? 3 : 0], buffers[g.relaxed_operands ? 4 : 1], buffers[2]};
      for (const Op &op : *g.ops) {
        const std::string name = std::string(p.prefix) + "_" + op.name;
        cl_kernel kernel = CL_CHECK_ERR(clCreateKernel(program, name.c_str(), &_err));
        for (int i = 0; i < 3; ++i)
          CL_CHECK(clSetKernelArg(kernel, i, sizeof(cl_mem), &args[i]));
        const size_t global = x.size() / op.width;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, NULL, 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(queue, buffers[2], CL_TRUE, 0, x.size() * sizeof(float), out.data(), 0, NULL, NULL));
        CL_CHECK(clReleaseKernel(kernel));
        failed += check(name.c_str(), op.ref, op.bound, g.rules, (int)x.size(), x.data(), y.data(), out.data()) != 0;
      }
    }
    CL_CHECK(clReleaseProgram(program));
  }

  for (cl_mem m : buffers)
    CL_CHECK(clReleaseMemObject(m));
  CL_CHECK(clReleaseCommandQueue(queue));
  CL_CHECK(clReleaseContext(context));

  if (failed != 0) {
    printf("FAILED: %d function(s)\n", failed);
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
