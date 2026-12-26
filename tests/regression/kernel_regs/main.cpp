// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// kernel_regs — a kernel built for more registers than the device has.
//
// The kernel names x31 of register window KERNEL_WIN, so it needs KERNEL_REGS
// = 32 x (KERNEL_WIN + 1) registers per thread, which the compiler records in
// the image. On a device with at least that many (VX_CAPS_NUM_RV_REGS) it
// loads and runs, each thread returning its input plus one. On a smaller
// device loading it must fail with VX_ERR_KERNEL_REGS, before anything runs.
// An image without the register record (a compiler that predates it) loads
// anywhere; on a smaller device the test then stops before the launch.
//
// Where it runs, the kernel also reports the warps the CTA dispatcher keeps
// resident for its register count (VX_CSR_RESIDENT_WARPS), which must equal
// the runtime's occupancy query (vx_kernel_get_max_block_size): what the
// runtime sizes launches by is what the hardware holds.

#include "common.h"
#include <vortex2.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                  \
  do {                                                               \
    vx_result_t _r = (expr);                                         \
    if (_r != VX_SUCCESS) {                                          \
      std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n",         \
                   __FILE__, __LINE__, #expr, vx_result_string(_r)); \
      std::exit(1);                                                  \
    }                                                                \
  } while (0)

namespace {
const char *kernel_file = "kernel.vxbin";
uint32_t size = 64;

void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:k:h")) != -1) {
    switch (c) {
    case 'n':
      size = std::atoi(optarg);
      break;
    case 'k':
      kernel_file = optarg;
      break;
    default:
      std::cout << "Usage: [-k kernel] [-n threads] [-h]" << std::endl;
      std::exit(c == 'h' ? 0 : -1);
    }
  }
}

// Whether the image carries the register record: a version-2 header and a
// VXREGS trailer (sw/common/vxbin.h).
bool image_has_regs(const char *path) {
  std::ifstream ifs(path, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  return b.size() >= 28 && std::memcmp(b.data(), "VXBIN\0\2\0", 8) == 0 && std::memcmp(b.data() + b.size() - 8, "VXREGS\0\0", 8) == 0;
}
} // namespace

int main(int argc, char **argv) {
  parse_args(argc, argv);

  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));

  uint64_t dev_regs = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_RV_REGS, &dev_regs));
  const bool has_regs = image_has_regs(kernel_file);
  std::printf("kernel names %u registers per thread (%s), device has %llu\n",
              KERNEL_REGS, has_regs ? "recorded" : "not recorded",
              (unsigned long long)dev_regs);

  vx_module_h mod = nullptr;
  auto lr = vx_module_load_file(dev, kernel_file, &mod);
  if (dev_regs < KERNEL_REGS) {
    int rc = 1;
    if (lr == VX_ERR_KERNEL_REGS) {
      std::printf("load refused: %s\nPASSED!\n", vx_result_string(lr));
      rc = 0;
    } else if (lr == VX_SUCCESS && !has_regs) {
      std::printf("image has no register record, so it loads; not launched\nPASSED!\n");
      rc = 0;
    } else {
      std::printf("load returned %s, expected VX_ERR_KERNEL_REGS\nFAILED!\n", vx_result_string(lr));
    }
    if (mod)
      vx_module_release(mod);
    vx_device_release(dev);
    return rc;
  }
  CHECK(lr);

  const uint32_t num_points = size;
  const uint64_t buf_size = num_points * sizeof(uint32_t);

  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));

  vx_buffer_h src_buf = nullptr, dst_buf = nullptr;
  CHECK(vx_buffer_create(dev, buf_size, VX_MEM_READ, &src_buf));
  // one more word for the resident-warp count the kernel reports
  CHECK(vx_buffer_create(dev, buf_size + sizeof(uint32_t), VX_MEM_WRITE, &dst_buf));

  kernel_arg_t kernel_arg{};
  kernel_arg.num_points = num_points;
  CHECK(vx_buffer_address(src_buf, &kernel_arg.src_addr));
  CHECK(vx_buffer_address(dst_buf, &kernel_arg.dst_addr));

  vx_kernel_h kern = nullptr;
  CHECK(vx_module_get_kernel(mod, "main", &kern));

  std::vector<uint32_t> h_src(num_points), h_dst(num_points + 1, 0);
  for (uint32_t i = 0; i < num_points; ++i) {
    h_src[i] = 0x1000u * i + 7;
  }
  CHECK(vx_enqueue_write(q, src_buf, 0, h_src.data(), buf_size, 0, nullptr, nullptr));

  uint32_t grid[1], block[1];
  CHECK(vx_device_max_occupancy_grid(dev, 1, &num_points, grid, block));

  vx_launch_info_t li{};
  li.struct_size = sizeof(li);
  li.kernel = kern;
  li.args_host = &kernel_arg;
  li.args_size = sizeof(kernel_arg);
  li.ndim = 1;
  li.grid_dim[0] = grid[0];
  li.block_dim[0] = block[0];

  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
  CHECK(vx_enqueue_read(q, h_dst.data(), dst_buf, 0, buf_size + sizeof(uint32_t), 1, &launch_ev, &read_ev));
  CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));

  int errors = 0;
  for (uint32_t i = 0; i < num_points; ++i) {
    if (h_dst[i] != h_src[i] + 1) {
      if (errors < 16) {
        std::printf("*** [%u] got 0x%08x, expected 0x%08x\n", i, h_dst[i], h_src[i] + 1);
      }
      ++errors;
    }
  }

  // The runtime's occupancy for this kernel against the dispatcher's.
  uint32_t bx = 0, fit = 0, bz = 0;
  CHECK(vx_kernel_get_max_block_size(kern, &bx, &fit, &bz));
  const uint32_t resident = h_dst[num_points];
  std::printf("resident warps: runtime %u, hardware %u (%u registers per thread)\n",
              fit, resident, KERNEL_REGS);
  if (resident != fit) {
    std::printf("*** the runtime reports %u resident warps, the dispatcher holds %u\n", fit, resident);
    ++errors;
  }

  // Admission: a CTA, or the CTAs of a cluster together, with more warps than
  // the fit can never be resident at once, so vx_enqueue_launch and a command
  // batch alike refuse it (VX_ERR_INVALID_VALUE) before anything runs.
  uint64_t dev_threads = 0, dev_warps = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &dev_threads));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &dev_warps));
  auto refused = [&](const char *what, uint32_t grid, uint32_t cluster, uint32_t cta_warps) {
    vx_launch_info_t bad = li;
    bad.grid_dim[0] = grid;
    bad.cluster_dim[0] = cluster;
    bad.block_dim[0] = cta_warps * (uint32_t)dev_threads;
    vx_command_t cmd = {};
    cmd.type = VX_COMMAND_LAUNCH;
    cmd.data.launch = &bad;
    vx_event_h ev = nullptr;
    auto rl = vx_enqueue_launch(q, &bad, 0, nullptr, &ev);
    if (ev) vx_event_release(ev);
    ev = nullptr;
    auto rc = vx_enqueue_commands(q, &cmd, 1, 0, nullptr, &ev);
    if (ev) vx_event_release(ev);
    std::printf("%s (%u warps): launch %s, command batch %s\n", what, cta_warps * cluster,
                vx_result_string(rl), vx_result_string(rc));
    if (rl != VX_ERR_INVALID_VALUE || rc != VX_ERR_INVALID_VALUE) {
      std::printf("*** %s past the %u-warp fit was not refused\n", what, fit);
      ++errors;
    }
  };
  if (fit < dev_warps) {
    refused("a CTA", 1, 1, fit + 1);
  }
  if (fit >= 2) {
    refused("a cluster of 2 CTAs", 2, 2, fit / 2 + 1);
  }

  vx_event_release(read_ev);
  vx_event_release(launch_ev);
  vx_buffer_release(src_buf);
  vx_buffer_release(dst_buf);
  vx_kernel_release(kern);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);

  if (errors) {
    std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
