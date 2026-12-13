#include "common.h"
#include <dxa.h>
#include <iostream>
#include <unistd.h>
#include <vector>
#include <vortex.h>
#include <vortex2.h>

#define RT_CHECK(_expr)                               \
  do {                                                \
    int _r = _expr;                                   \
    if (_r == 0)                                      \
      break;                                          \
    printf("Error: '%s' returned %d!\n", #_expr, _r); \
    cleanup();                                        \
    exit(-1);                                         \
  } while (0)

static vx_device_h device = nullptr;
static vx_queue_h queue = nullptr;
static vx_module_h module_ = nullptr;
static vx_kernel_h kernel = nullptr;
static vx_buffer_h out_buffer = nullptr;
static vx_buffer_h in_buffer = nullptr;
static uint32_t R = 16, C = 32, T = 8, L = 0, X = 4, Y = 4, mode = 0, warps = 4;
static uint32_t swizzle = 0, edge = 0;

static void cleanup() {
  if (device) {
    if (out_buffer)
      vx_buffer_release(out_buffer);
    if (in_buffer)
      vx_buffer_release(in_buffer);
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

static void show_usage() {
  std::cout << "Usage: [-r rows] [-c cols] [-t stores] [-l loads] [-x X] [-y Y] [-w warps]"
               " [-m 0=tensor stores 1=thread stores 2=tensor stores one at a time]"
               " [-s (128B swizzle)] [-e clipped columns]\n";
}

int main(int argc, char *argv[]) {
  int c;
  while ((c = getopt(argc, argv, "r:c:t:l:x:y:m:w:se:h")) != -1) {
    switch (c) {
    case 'r':
      R = atoi(optarg);
      break;
    case 'c':
      C = atoi(optarg);
      break;
    case 't':
      T = atoi(optarg);
      break;
    case 'l':
      L = atoi(optarg);
      break;
    case 'x':
      X = atoi(optarg);
      break;
    case 'y':
      Y = atoi(optarg);
      break;
    case 'm':
      mode = atoi(optarg);
      break;
    case 'w':
      warps = atoi(optarg);
      break;
    case 's':
      swizzle = 1;
      break;
    case 'e':
      edge = atoi(optarg);
      break;
    default:
      show_usage();
      return 0;
    }
  }
  if (swizzle && C * sizeof(float) != 128) {
    std::cout << "the 128-byte swizzle needs 128-byte tile rows (-c 32)\n";
    return 1;
  }
  if (mode == 1 && L != 0) {
    std::cout << "loads (-l) run beside tensor stores only\n";
    return 1;
  }

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));
  uint64_t nt = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &nt));

  // T = 0 times the launch and the loads alone: one row keeps the buffer non-empty
  const uint32_t W = X * C, H = Y * T * R, Hb = H ? H : 1;
  const uint32_t size0 = W - edge;
  std::cout << "dxa_s2g_bench: tile " << R << "x" << C << " fp32, " << T << " stores + " << L
            << " loads per CTA, grid " << X << "x" << Y << ", mode=" << mode
            << ", swizzle=" << swizzle << ", size0=" << size0 << std::endl;

  RT_CHECK(vx_buffer_create(device, uint64_t(W) * Hb * sizeof(float), VX_MEM_READ_WRITE, &out_buffer));
  kernel_arg_t ka = {};
  RT_CHECK(vx_buffer_address(out_buffer, &ka.out_addr));
  if (L != 0) {
    RT_CHECK(vx_buffer_create(device, uint64_t(W) * Y * L * R * sizeof(float), VX_MEM_READ, &in_buffer));
    RT_CHECK(vx_buffer_address(in_buffer, &ka.in_addr));
  }
  ka.R = R;
  ka.C = C;
  ka.T = T;
  ka.L = L;
  ka.width = W;
  ka.mode = mode;
  ka.swizzle = swizzle;

  const uint32_t swz = swizzle ? 3 : 0;
  RT_CHECK(vortex::dxa::program_2d(device, S2G_DESC_OUT, ka.out_addr, size0, Hb, W * sizeof(float), C, R, sizeof(float)));
  if (swz) {
    RT_CHECK(vortex::dxa::set_layout(device, S2G_DESC_OUT, vortex::dxa::Layout::RowMajor, 2, sizeof(float), swz));
  }
  if (L != 0) {
    RT_CHECK(vortex::dxa::program_2d(device, S2G_DESC_IN, ka.in_addr, W, Y * L * R, W * sizeof(float), C, R, sizeof(float)));
  }

  // every element starts as a sentinel: clipped columns must keep it
  std::vector<float> h(uint64_t(W) * Hb, -1.0f);
  vx_event_h wev = nullptr;
  RT_CHECK(vx_enqueue_write(queue, out_buffer, 0, h.data(), h.size() * sizeof(float), 0, nullptr, &wev));

  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));
  vx_event_h ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size = sizeof(li);
    li.kernel = kernel;
    li.args_host = &ka;
    li.args_size = sizeof(ka);
    li.ndim = 2;
    li.grid_dim[0] = X;
    li.grid_dim[1] = Y;
    li.block_dim[0] = warps * (uint32_t)nt;
    li.block_dim[1] = 1;
    li.lmem_size = R * C * sizeof(float) * (L != 0 ? 2 : 1);
    RT_CHECK(vx_enqueue_launch(queue, &li, 1, &wev, &ev));
  }
  // the queued write reads h when it runs, so the result lands in its own vector
  std::vector<float> res(h.size(), 0.0f);
  vx_event_h rev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, res.data(), out_buffer, 0, res.size() * sizeof(float), 1, &ev, &rev));
  RT_CHECK(vx_event_wait_value(rev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(rev);
  vx_event_release(ev);
  vx_event_release(wev);

  int errors = 0;
  for (uint32_t r = 0; r < H; ++r) {
    for (uint32_t col = 0; col < W; ++col) {
      const float ref = (col < size0) ? float((r % R) * 1000 + col) : -1.0f;
      const float v = res[uint64_t(r) * W + col];
      if (v != ref) {
        if (errors < 8) {
          printf("*** [%u,%u] expected=%f actual=%f\n", r, col, ref, v);
        }
        ++errors;
      }
    }
  }
  cleanup();
  if (errors) {
    std::cout << "FAILED (" << errors << " errors)" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
