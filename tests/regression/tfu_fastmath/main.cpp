#include <iostream>
#include <unistd.h>
#include <string.h>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

///////////////////////////////////////////////////////////////////////////////

static const char* kOpNames[OP_COUNT] = {
  "exp2", "exp", "exp10", "log2", "log", "log10", "sin", "cos", "tanh", "div", "div_shared", "recip", "rsqrt", "sqrt"
};

// Inputs whose result the lowering's fixups decide: zeros, infinities and
// subnormals, which the TFU itself reads as zero. Fast math waives most of
// these results (ninf, nnan, nsz); they pin the values the lowering chooses,
// so a failure after a compiler change is a compiler change to triage.
static const uint32_t kSpecials[] = {
  0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x00000001, 0x00400000,
  0x007fffff, 0x80000001, 0x807fffff, 0x00200001,
};

// Divisors the lowering scales into range: zero and subnormal ones, which the
// TFU reads as zero, and |b| >= 2^126, whose reciprocal is subnormal. With a
// zero, a tiny and a huge dividend.
static const uint32_t kDivSpecials[][2] = {
  {0x35800000, 0x09800000}, // 2^-20 / 2^-140 = 2^120
  {0x00000000, 0x09800000}, // 0 / 2^-140 = 0
  {0x80000000, 0x00000001}, // -0 / 2^-149 = -0
  {0x00000000, 0x00000000}, // 0 / 0 = NaN
  {0x3f800000, 0x00000001}, // 1 / 2^-149 overflows
  {0x2f800000, 0x00000003}, // 2^-32 / (3 * 2^-149)
  {0x40400000, 0x807fffff}, // 3 / -(2^-126 - 2^-149)
  {0x72000000, 0x7f000000}, // 2^101 / 2^127 = 2^-26
  {0x3fc00000, 0x7f7fffff}, // 1.5 / FLT_MAX, subnormal
  {0x00000001, 0x7e800000}, // 2^-149 / 2^126 = 0
  {0x40000000, 0x7f800000}, // 2 / inf = 0
};

// Negative inputs whose exp and exp10 are 0, up to those where x * log2(e) or
// x * log2(10) overflows.
static const float kExpSpecials[] = {
    -200.0f,
    -1.1e38f,
    -2.4e38f,
    -0x1.fffffep127f,
    -INFINITY,
};

const char* kernel_file = "kernel.vxbin";
uint32_t num_points = 4096;
int selected_op = -1;

vx_device_h device = nullptr;
vx_buffer_h src_buffer = nullptr;
vx_buffer_h src2_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;

static void show_usage() {
  std::cout << "Vortex TFU fast-math test." << std::endl;
  std::cout << "Usage: [-k: kernel] [-n points] [-t op] [-h: help]" << std::endl;
  std::cout << "  ops:";
  for (auto name : kOpNames) {
    std::cout << " " << name;
  }
  std::cout << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:t:k:h")) != -1) {
    switch (c) {
    case 'n':
      num_points = atoi(optarg);
      break;
    case 't':
      for (int i = 0; i < OP_COUNT; ++i) {
        if (strcmp(optarg, kOpNames[i]) == 0) {
          selected_op = i;
        }
      }
      if (selected_op < 0) {
        show_usage();
        exit(-1);
      }
      break;
    case 'k':
      kernel_file = optarg;
      break;
    case 'h':
      show_usage();
      exit(0);
      break;
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (src_buffer) {
      vx_buffer_release(src_buffer);
    }
    if (src2_buffer) {
      vx_buffer_release(src2_buffer);
    }
    if (dst_buffer) {
      vx_buffer_release(dst_buffer);
    }
    if (kernel) {
      vx_kernel_release(kernel);
    }
    if (module_) {
      vx_module_release(module_);
    }
    if (queue) {
      vx_queue_release(queue);
    }
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

///////////////////////////////////////////////////////////////////////////////

static float as_float(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static uint32_t as_bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

static float rand_range(std::mt19937& rng, float lo, float hi) {
  return std::uniform_real_distribution<float>(lo, hi)(rng);
}

// Log-uniform magnitude in [2^lo, 2^hi], random sign when `sign`.
static float rand_log(std::mt19937& rng, float lo, float hi, bool sign) {
  float m = std::exp2(rand_range(rng, lo, hi));
  return (sign && (rng() & 1)) ? -m : m;
}

static void gen_input(int op, std::mt19937& rng, float* x, float* x2) {
  *x2 = 1.0f;
  switch (op) {
  case OP_EXP2:  *x = rand_range(rng, -125.0f, 127.0f); break;
  case OP_EXP:   *x = rand_range(rng, -87.0f, 88.0f); break;
  case OP_EXP10: *x = rand_range(rng, -37.0f, 38.0f); break;
  case OP_LOG2:
  case OP_LOG:
  case OP_LOG10: *x = (rng() & 1) ? rand_range(rng, 0.5f, 2.0f) : rand_log(rng, -125, 125, false); break;
  case OP_SIN:
  case OP_COS:   *x = rand_range(rng, -3.14159265f, 3.14159265f); break;
  case OP_TANH:  *x = (rng() & 1) ? rand_range(rng, -10.0f, 10.0f) : rand_log(rng, -20, 3, true); break;
  case OP_DIV:
  case OP_DIV_SHARED: *x = rand_log(rng, -60, 60, true); *x2 = rand_log(rng, -60, 60, true); break;
  case OP_RECIP: *x = rand_log(rng, -125.9f, 125.9f, true); break;
  case OP_RSQRT: *x = rand_log(rng, -125, 125, false); break;
  case OP_SQRT:  *x = rand_log(rng, -125, 127, false); break;
  default:       *x = 0.0f; break;
  }
}

// The ulp of an exact result r: the spacing of floats at its exponent.
static double ulp_of(double r) {
  if (r == 0.0) {
    return std::ldexp(1.0, -149);
  }
  int ex;
  std::frexp(r, &ex);
  return std::ldexp(1.0, std::max(ex, -125) - 24);
}

static double ulps(double y, double r) {
  return std::fabs(y - r) / ulp_of(r);
}

// An exp or exp10 result below half the smallest subnormal must be +0: the
// relative bounds in accurate() accept any small y for a large |x|.
static bool exp_accurate(float y, double r, double bound) {
  return (r < 0x1p-150) ? as_bits(y) == 0 : ulps(y, r) <= bound;
}

// The worst case of each lowering over all its inputs (sweep_bounds.cpp;
// floating_point_unit.md §7.8), or the published contract where cited, with
// 1e-6 of slack for the double-precision reference.
static bool accurate(int op, float x, float x2, float y) {
  const double s = 1.0 + 1e-6;
  double xd = x;
  bool sub = (x != 0.0f) && !std::isnormal(x) && std::isfinite(x);
  switch (op) {
  case OP_EXP2:  return ulps(y, std::exp2(xd)) <= 0.964 * s;
  case OP_EXP:
    return exp_accurate(y, std::exp(xd), 0.61 * (3.0 + 2.0 * std::fabs(xd)));
  // OpenCL C 3.0 §7.4 Table 67 (relaxed math): exp10 <= 3 + floor(2|x|) ulp.
  case OP_EXP10:
    return exp_accurate(y, std::pow(10.0, xd), 3.0 + std::floor(2.0 * std::fabs(xd)));
  case OP_LOG2: {
    if (std::isinf(x)) {
      return (x > 0) ? (as_bits(y) == as_bits(x)) : std::isnan(y);
    }
    if (x == 0.0f || (sub && x < 0)) {
      return (x == 0.0f) ? (std::isinf(y) && y < 0) : std::isnan(y);
    }
    double r = std::log2(xd);
    return (x >= 0.5f && x <= 2.0f) ? std::fabs(y - r) <= 1.0005e-7 * s : ulps(y, r) <= 1.093 * s;
  }
  case OP_LOG: {
    double r = std::log(xd);
    return (x >= 0.5f && x <= 2.0f) ? std::fabs(y - r) <= 9.97e-8 * s : ulps(y, r) <= 2.0145 * s;
  }
  case OP_LOG10: {
    double r = std::log10(xd);
    return (x >= 0.5f && x <= 2.0f) ? std::fabs(y - r) <= 4.473e-8 * s : ulps(y, r) <= 1.798 * s;
  }
  case OP_SIN:   return std::fabs(y - std::sin(xd)) <= 2.829e-7 * s;
  case OP_COS:   return std::fabs(y - std::cos(xd)) <= 2.362e-7 * s;
  case OP_TANH:
    if (sub || x == 0.0f) {
      return as_bits(y) == as_bits(x);
    }
    return std::fabs(y - std::tanh(xd)) <= 3.255e-4 * s * std::fabs(std::tanh(xd));
  case OP_DIV:
  case OP_DIV_SHARED: {
    double r = xd / x2;
    if (std::isnan(r)) {
      return std::isnan(y);
    }
    if (std::fabs(r) > 0x1.fffffep127) {
      return std::isinf(y) && std::signbit(y) == std::signbit(r);
    }
    if (r == 0.0) {
      return y == 0.0f && std::signbit(y) == std::signbit(r);
    }
    return ulps(y, r) <= 2.0 * s;
  }
  case OP_RECIP:
    if (std::isinf(x)) {
      return y == 0.0f && std::signbit(y) == std::signbit(x);
    }
    if (x == 0.0f || std::fabs(xd) < 0x1p-128) {
      return std::isinf(y) && (std::signbit(y) == std::signbit(x));
    }
    return ulps(y, 1.0 / xd) <= 0.834 * s;
  case OP_RSQRT:
    if (x == 0.0f) {
      return std::isinf(y) && (std::signbit(y) == std::signbit(x));
    }
    if (x < 0.0f) {
      return std::isnan(y);
    }
    if (std::isinf(x)) {
      return y == 0.0f;
    }
    return ulps(y, 1.0 / std::sqrt(xd)) <= 1.257 * s;
  case OP_SQRT: // fsqrt.s, correctly rounded
    if (x == 0.0f || (std::isinf(x) && x > 0)) {
      return as_bits(y) == as_bits(x);
    }
    if (x < 0.0f) {
      return std::isnan(y);
    }
    return ulps(y, std::sqrt(xd)) <= 0.5 * s;
  default:
    return false;
  }
}

// The specials each lowering defines (fixups): see kSpecials.
static bool has_specials(int op) {
  return op == OP_LOG2 || op == OP_TANH || op == OP_RECIP || op == OP_RSQRT || op == OP_SQRT;
}

static int run_op(int op, std::mt19937& rng, uint64_t src_addr, uint64_t src2_addr, uint64_t dst_addr) {
  std::vector<float> h_src(num_points);
  std::vector<float> h_src2(num_points);
  std::vector<float> h_dst(num_points);
  size_t ns = has_specials(op) ? std::min<size_t>(num_points, sizeof(kSpecials) / sizeof(kSpecials[0])) : 0;
  for (uint32_t i = 0; i < num_points; ++i) {
    gen_input(op, rng, &h_src[i], &h_src2[i]);
    if (i < ns) {
      h_src[i] = as_float(kSpecials[i]);
    }
    if ((op == OP_DIV || op == OP_DIV_SHARED) && i < sizeof(kDivSpecials) / sizeof(kDivSpecials[0])) {
      h_src[i] = as_float(kDivSpecials[i][0]);
      h_src2[i] = as_float(kDivSpecials[i][1]);
    }
    if ((op == OP_EXP || op == OP_EXP10) && i < sizeof(kExpSpecials) / sizeof(kExpSpecials[0])) {
      h_src[i] = kExpSpecials[i];
    }
  }

  kernel_arg_t arg = {};
  arg.op = op;
  arg.num_points = num_points;
  arg.src_addr = src_addr;
  arg.src2_addr = src2_addr;
  arg.dst_addr = dst_addr;

  uint32_t buf_size = num_points * sizeof(float);
  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), buf_size, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, src2_buffer, 0, h_src2.data(), buf_size, 0, nullptr, nullptr));

  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  {
    uint32_t grid_dim[1], block_dim[1];
    RT_CHECK(vx_device_max_occupancy_grid(device, 1, &num_points, grid_dim, block_dim));
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &arg;
    li.args_size    = sizeof(arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid_dim[0];
    li.block_dim[0] = block_dim[0];
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }
  RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, buf_size, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  for (uint32_t i = 0; i < num_points; ++i) {
    float x = h_src[i], x2 = h_src2[i], y = h_dst[i];
    if (!accurate(op, x, x2, y)) {
      if (errors < 20) {
        printf("*** error: %s[%u] x=%a (0x%08x) x2=%a: actual=%a (0x%08x)\n",
               kOpNames[op], i, x, as_bits(x), x2, y, as_bits(y));
      }
      ++errors;
    }
  }
  std::cout << kOpNames[op] << ": " << num_points << " points, "
            << errors << " errors" << std::endl;
  return errors;
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t isa_flags;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if ((isa_flags & VX_ISA_EXT_TFU) == 0) {
    std::cout << "TFU extension not supported!" << std::endl;
    cleanup();
    return -1;
  }

  uint32_t buf_size = num_points * sizeof(float);
  uint64_t src_addr, src2_addr, dst_addr;
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ, &src_buffer));
  RT_CHECK(vx_buffer_address(src_buffer, &src_addr));
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ, &src2_buffer));
  RT_CHECK(vx_buffer_address(src2_buffer, &src2_addr));
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &dst_addr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::mt19937 rng(0x66617374);
  int errors = 0;
  for (int op = 0; op < OP_COUNT; ++op) {
    if (selected_op >= 0 && op != selected_op) {
      continue;
    }
    errors += run_op(op, rng, src_addr, src2_addr, dst_addr);
  }

  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << std::dec << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
