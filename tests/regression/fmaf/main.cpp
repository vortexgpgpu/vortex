#include "common.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <unistd.h>
#include <vector>
#include <vortex2.h>

#define RT_CHECK(_expr)                                      \
  do {                                                       \
    int _ret = _expr;                                        \
    if (0 == _ret)                                           \
      break;                                                 \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
    cleanup();                                               \
    exit(-1);                                                \
  } while (false)

const char *kernel_file = "kernel.vxbin";
uint32_t num_points = 256;

vx_device_h device = nullptr;
vx_buffer_h src_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex fused multiply-add test." << std::endl;
  std::cout << "Usage: [-k kernel] [-n num_points] [-h help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:k:h")) != -1) {
    switch (c) {
    case 'n':
      num_points = atoi(optarg);
      break;
    case 'k':
      kernel_file = optarg;
      break;
    case 'h':
      show_usage();
      exit(0);
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (src_buffer)
      vx_buffer_release(src_buffer);
    if (dst_buffer)
      vx_buffer_release(dst_buffer);
    if (kernel)
      vx_kernel_release(kernel);
    if (module_)
      vx_module_release(module_);
    if (queue)
      vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

static uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return u;
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  // Inputs. Every other point cancels the rounded product (c = -(a*b) rounded),
  // so a fused multiply-add returns the product's rounding error and an
  // unfused one returns 0. The rest are random.
  std::mt19937 rng(521);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  std::vector<float> h_src(3 * num_points);
  for (uint32_t i = 0; i < num_points; ++i) {
    float a = dist(rng), b = dist(rng);
    volatile float prod = a * b; // rounded, not contracted
    float c = (i & 1) ? dist(rng) : -prod;
    h_src[3 * i + 0] = a;
    h_src[3 * i + 1] = b;
    h_src[3 * i + 2] = c;
  }
  // (1 + 2^-13)^2 - (1 + 2^-12) = 2^-26 fused, 0 unfused.
  if (num_points > 0) {
    h_src[0] = 1.0f + 0x1p-13f;
    h_src[1] = 1.0f + 0x1p-13f;
    h_src[2] = -(1.0f + 0x1p-12f);
  }

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  uint32_t nt = (uint32_t)num_threads;

  uint32_t src_size = 3 * num_points * sizeof(float);
  uint32_t dst_size = FMAF_FORMS * num_points * sizeof(float);
  RT_CHECK(vx_buffer_create(device, src_size, VX_MEM_READ, &src_buffer));
  RT_CHECK(vx_buffer_create(device, dst_size, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(src_buffer, &kernel_arg.src_addr));
  RT_CHECK(vx_buffer_address(dst_buffer, &kernel_arg.dst_addr));
  kernel_arg.num_points = num_points;

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  vx_event_h write_ev = nullptr;
  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), src_size, 0, nullptr, &write_ev));

  vx_event_h launch_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size = sizeof(li);
    li.kernel = kernel;
    li.args_host = &kernel_arg;
    li.args_size = sizeof(kernel_arg);
    li.ndim = 1;
    li.grid_dim[0] = (num_points + nt - 1) / nt;
    li.block_dim[0] = nt;
    RT_CHECK(vx_enqueue_launch(queue, &li, 1, &write_ev, &launch_ev));
  }

  std::vector<float> h_dst(FMAF_FORMS * num_points);
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, dst_size, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);
  vx_event_release(write_ev);

  static const char *const kForms[FMAF_FORMS] = {"__builtin_fmaf", "fmaf"};
  int errors = 0;
  uint32_t fused_only = 0; // points where one rounding and two differ
  for (uint32_t i = 0; i < num_points; ++i) {
    float a = h_src[3 * i + 0], b = h_src[3 * i + 1], c = h_src[3 * i + 2];
    float ref = std::fma(a, b, c);
    volatile float prod = a * b;
    if (bits(ref) != bits(prod + c))
      ++fused_only;
    for (uint32_t k = 0; k < FMAF_FORMS; ++k) {
      float actual = h_dst[FMAF_FORMS * i + k];
      if (bits(actual) != bits(ref)) {
        if (errors < 20) {
          printf("*** %s error: i=%u a=%a b=%a c=%a expected=%a actual=%a\n",
                 kForms[k], i, a, b, c, ref, actual);
        }
        ++errors;
      }
    }
  }
  std::cout << "points=" << num_points << " fused-only=" << fused_only << std::endl;

  cleanup();

  if (fused_only == 0) {
    std::cout << "No input tells a fused result from an unfused one!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  if (errors != 0) {
    std::cout << "Found " << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
