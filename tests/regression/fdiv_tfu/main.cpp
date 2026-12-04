#include <iostream>
#include <unistd.h>
#include <string.h>
#include <cmath>
#include <random>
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

// FDIV/FSQRT run as TFU micro-ops and are not correctly rounded. kMaxUlp holds
// for inputs and results in [2^-126, 2^126]; kMaxUlpExt holds elsewhere in the
// domain in_domain() describes.
static const double kMaxUlp[OP_COUNT]    = {2.0, 3.0, 2.0, 0.0, 2.0, 2.0, 2.0};
static const double kMaxUlpExt[OP_COUNT] = {4.5, 5.0, 4.5, 0.0, 4.5, 2.0, 2.0};

static const char* kOpNames[OP_COUNT] = {
  "div", "div_rd_rs1", "div_rd_rs2", "div_self", "div_src_eq", "sqrt", "sqrt_self"
};

// (a, b) special pairs; b is ignored by sqrt
static const uint32_t kSpecials[][2] = {
  {0x3f800000, 0x00000000}, {0xbf800000, 0x00000000}, {0x00000000, 0x00000000},
  {0x7f800000, 0x7f800000}, {0x40400000, 0x7f800000}, {0x7f800000, 0x40400000},
  {0x00000000, 0x40400000}, {0x7fc00000, 0x3f800000}, {0x3f800000, 0x7fc00000},
  {0xbf800000, 0x3f800000}, {0x80000000, 0x3f800000},
};

// (a, b) pairs at the ends of the range: large divisors, subnormal operands
static const uint32_t kEdges[][2] = {
  {0x7e967699, 0x7e967699}, {0x7ee1b1e6, 0x41200000}, {0x40400000, 0x7ee1b1e6},
  {0x7f7fffff, 0x7f7fffff}, {0x00000400, 0x3f800000}, {0x00800000, 0x00000400},
  {0x00000001, 0x3f800000}, {0x007fffff, 0x00400000}, {0x00200000, 0x7f000000},
};

const char* kernel_file = "kernel.vxbin";
uint32_t num_points = 1024;
int selected_op = -1;

vx_device_h device = nullptr;
vx_buffer_h a_buffer = nullptr;
vx_buffer_h b_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;

static float as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t as_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void show_usage() {
  std::cout << "Usage: [-k: kernel] [-n points] [-t op] [-h: help]" << std::endl;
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
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (a_buffer) vx_buffer_release(a_buffer);
    if (b_buffer) vx_buffer_release(b_buffer);
    if (dst_buffer) vx_buffer_release(dst_buffer);
    if (kernel) vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue) vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

static bool is_sqrt(int op) { return op == OP_SQRT || op == OP_SQRT_SELF; }

static double reference(int op, float a, float b) {
  if (is_sqrt(op)) return std::sqrt((double)a);
  if (op == OP_DIV_SELF || op == OP_DIV_SRC_EQ) return (double)a / (double)a;
  return (double)a / (double)b;
}

static double ulp_error(float got, double exact) {
  if (std::isnan(exact)) return std::isnan(got) ? 0 : INFINITY;
  if (std::isnan(got)) return INFINITY;
  if (std::isinf(exact) || std::isinf(got) || exact == 0) {
    return (got == (float)exact && std::signbit(got) == std::signbit(exact)) ? 0 : INFINITY;
  }
  float ref = (float)exact;
  double ulp = std::nextafter(std::fabs(ref), INFINITY) - std::fabs(ref);
  return std::fabs((double)got - exact) / ulp;
}

static float gen_normal(std::mt19937& rng, int exp_range) {
  std::uniform_int_distribution<uint32_t> man(0, (1u << 23) - 1), sign(0, 1);
  std::uniform_int_distribution<int> ex(127 - exp_range, 127 + exp_range);
  return as_float((sign(rng) << 31) | (uint32_t(ex(rng)) << 23) | man(rng));
}

// any nonzero finite value, subnormals included
static float gen_finite(std::mt19937& rng) {
  std::uniform_int_distribution<uint32_t> bits(1, 0x7f7fffff), sign(0, 1);
  return as_float((sign(rng) << 31) | bits(rng));
}

// Where the sequences give a finite approximation. The TFU flushes subnormal
// inputs, so each reciprocal, rsqrt or lg2 input must be normal: the divisor,
// rs1 for x/x and sqrt, and for rd == rs1 both rs1 and the intermediate b/a,
// which is a rounded product, so it keeps a small margin above 2^-126.
static bool in_domain(int op, float a, float b) {
  const double lo = std::ldexp(1.0, -126), hi = std::ldexp(1.0, 128);
  double aa = std::fabs((double)a), ab = std::fabs((double)b);
  switch (op) {
  case OP_DIV:
  case OP_DIV_RD_RS2: return ab >= lo;
  case OP_DIV_RD_RS1: return aa >= lo && ab / aa > lo * (1 + std::ldexp(1.0, -20)) && ab / aa < hi;
  default:            return aa >= lo;
  }
}

static bool in_core_range(double x) {
  double m = std::fabs(x);
  return m >= std::ldexp(1.0, -126) && m <= std::ldexp(1.0, 126);
}

static int run_op(int op, std::mt19937& rng, uint64_t a_addr, uint64_t b_addr, uint64_t dst_addr) {
  std::vector<float> h_a(num_points), h_b(num_points), h_dst(num_points);
  const uint32_t ns = sizeof(kSpecials) / sizeof(kSpecials[0]);
  const uint32_t ne = sizeof(kEdges) / sizeof(kEdges[0]);
  for (uint32_t i = 0; i < num_points; ++i) {
    if (i < ns) {
      h_a[i] = as_float(kSpecials[i][0]);
      h_b[i] = as_float(kSpecials[i][1]);
    } else if (i < ns + ne) {
      h_a[i] = as_float(kEdges[i - ns][0]);
      h_b[i] = as_float(kEdges[i - ns][1]);
    } else if (i % 2) {
      h_a[i] = gen_normal(rng, 60);
      h_b[i] = gen_normal(rng, 60);
    } else {
      h_a[i] = gen_finite(rng);
      h_b[i] = gen_finite(rng);
    }
    if (is_sqrt(op) && i >= ns) h_a[i] = std::fabs(h_a[i]);
  }

  kernel_arg_t arg = {};
  arg.op = op;
  arg.num_points = num_points;
  arg.a_addr = a_addr;
  arg.b_addr = b_addr;
  arg.dst_addr = dst_addr;

  uint32_t buf_size = num_points * sizeof(float);
  RT_CHECK(vx_enqueue_write(queue, a_buffer, 0, h_a.data(), buf_size, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, b_buffer, 0, h_b.data(), buf_size, 0, nullptr, nullptr));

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

  int errors = 0, skipped = 0;
  double max_err = 0;
  for (uint32_t i = 0; i < num_points; ++i) {
    double exact = reference(op, h_a[i], h_b[i]);
    double bound = kMaxUlp[op];
    if (i >= ns) {
      if (!in_domain(op, h_a[i], h_b[i]) || std::isinf((float)exact)) {
        ++skipped;
        continue;
      }
      bool core = in_core_range(h_a[i]) && in_core_range(exact)
               && (is_sqrt(op) || in_core_range(h_b[i]));
      if (!core) bound = kMaxUlpExt[op];
    }
    double err = ulp_error(h_dst[i], exact);
    if (err > bound) {
      if (errors < 20) {
        printf("*** error: %s[%u] a=%a b=%a: actual=%a (0x%08x) expected=%a (%.2f ulp)\n",
               kOpNames[op], i, h_a[i], h_b[i], h_dst[i], as_bits(h_dst[i]), exact, err);
      }
      ++errors;
    } else if (err > max_err) {
      max_err = err;
    }
  }
  printf("%s: max %.2f ulp, %d errors, %d outside the domain\n", kOpNames[op], max_err, errors, skipped);
  return errors;
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint32_t buf_size = num_points * sizeof(float);
  uint64_t a_addr, b_addr, dst_addr;
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ, &a_buffer));
  RT_CHECK(vx_buffer_address(a_buffer, &a_addr));
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ, &b_buffer));
  RT_CHECK(vx_buffer_address(b_buffer, &b_addr));
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &dst_addr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::mt19937 rng(0x66646976);
  int errors = 0;
  for (int op = 0; op < OP_COUNT; ++op) {
    if (selected_op >= 0 && op != selected_op) {
      continue;
    }
    errors += run_op(op, rng, a_addr, b_addr, dst_addr);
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
