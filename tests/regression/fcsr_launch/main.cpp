// Regression test: per-warp frm/fflags must reset at warp launch. One grid
// far larger than the warp pool; each CTA reads fcsr at entry, then sets
// frm=RTZ and raises NX. Without the launch clear, CTAs reusing a warp
// slot inherit the previous CTA's fcsr.
#include <vortex2.h>
#include "common.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

int main(int argc, char** argv) {
  const char* kernel_file = "kernel.vxbin";
  int c;
  while ((c = getopt(argc, argv, "k:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    default:
      std::cout << "Usage: [-k kernel] [-h]" << std::endl;
      return (c == 'h') ? 0 : -1;
    }
  }

  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));

  uint32_t count = 8192;
  std::vector<uint32_t> out(count, 0xdeadbeef);

  vx_queue_h q = nullptr;
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  vx_kernel_h kern = nullptr;
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, "main", &kern));

  uint64_t out_size = count * sizeof(uint32_t);
  vx_buffer_h dst = nullptr;
  kernel_arg_t arg{};
  arg.count = count;
  CHECK(vx_buffer_create(dev, out_size, VX_MEM_WRITE, &dst));
  CHECK(vx_buffer_address(dst, &arg.dst_addr));

  uint32_t grid[1], block[1];
  CHECK(vx_device_max_occupancy_grid(dev, 1, &count, grid, block));

  std::fill(out.begin(), out.end(), 0xdeadbeef);
  CHECK(vx_enqueue_write(q, dst, 0, out.data(), out_size, 0, nullptr, nullptr));
  vx_launch_info_t li{};
  li.struct_size = sizeof(li);
  li.kernel      = kern;
  li.args_host   = &arg;
  li.args_size   = sizeof(arg);
  li.ndim        = 1;
  li.grid_dim[0] = grid[0];
  li.block_dim[0]= block[0];
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
  CHECK(vx_enqueue_read(q, out.data(), dst, 0, out_size, 1, &launch_ev, &read_ev));
  CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  // Only warp leaders write; every written entry must be the reset fcsr.
  int errors = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (out[i] != 0xdeadbeef && out[i] != 0) {
      std::printf("*** thread %u: fcsr=0x%x (frm=%u fflags=0x%x)\n",
                  i, out[i], out[i] >> 5, out[i] & 0x1f);
      ++errors;
    }
  }

  vx_buffer_release(dst);
  vx_kernel_release(kern);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);

  if (errors) {
    std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
