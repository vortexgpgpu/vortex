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
// The image must carry that record (the VXREGS trailer) naming KERNEL_REGS:
// without it the device could not refuse the kernel, so the test fails.
//
// Where it runs, the kernel also reports the warps the CTA dispatcher keeps
// resident for its register count (VX_CSR_RESIDENT_WARPS), which must equal
// the runtime's occupancy query (vx_kernel_get_max_block_size): what the
// runtime sizes launches by is what the hardware holds. The same image without
// its symbol table, whose "main" the loader makes at the count the image
// names, must fit as many warps.

#include "common.h"
#include <vortex2.h>

#include <algorithm>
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

// The byte offsets of the regs fields of the image's VXSYMTAB entries
// (sw/common/vxbin.h), none if it has no symbol table.
std::vector<size_t> symtab_regs_fields(const std::vector<uint8_t> &b) {
  std::vector<size_t> out;
  if (b.size() < 28 || std::memcmp(b.data(), "VXBIN\0", 6) != 0)
    return out;
  size_t end = b.size();
  if (b[6] == 3)
    end -= 20; // the VXREGS trailer
  if (end < 12 || std::memcmp(b.data() + end - 8, "VXSYMTAB", 8) != 0)
    return out;
  uint32_t n = 0;
  std::memcpy(&n, b.data() + end - 12, 4);
  const size_t entries = end - 12 - size_t(n) * 16;
  for (uint32_t i = 0; i < n; ++i)
    out.push_back(entries + size_t(i) * 16 + 6);
  return out;
}

// The image without its VXSYMTAB footer (sw/common/vxbin.h): the loader's
// fallback "main" at the image base. Empty if it has no symbol table.
std::vector<uint8_t> without_symtab(const std::vector<uint8_t> &b) {
  if (b.size() < 28 || std::memcmp(b.data(), "VXBIN\0", 6) != 0)
    return {};
  const size_t trailer = (b[6] == 3) ? 20 : 0; // the VXREGS trailer
  size_t end = b.size() - trailer;
  if (end < 12 || std::memcmp(b.data() + end - 8, "VXSYMTAB", 8) != 0)
    return {};
  uint32_t n = 0;
  std::memcpy(&n, b.data() + end - 12, 4);
  size_t names = 0;
  const size_t entries = end - 12 - size_t(n) * 16;
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t off = 0;
    uint16_t len = 0;
    std::memcpy(&off, b.data() + entries + size_t(i) * 16, 4);
    std::memcpy(&len, b.data() + entries + size_t(i) * 16 + 4, 2);
    names = std::max(names, size_t(off) + len);
  }
  std::vector<uint8_t> out(b.begin(), b.begin() + (entries - names));
  out.insert(out.end(), b.end() - trailer, b.end());
  return out;
}

// The registers the image's record names: a version-3 header and a VXREGS
// trailer (sw/common/vxbin.h), 0 if it has none.
uint32_t image_regs_named(const char *path) {
  std::ifstream ifs(path, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (b.size() < 28 || std::memcmp(b.data(), "VXBIN\0\3\0", 8) != 0 ||
      std::memcmp(b.data() + b.size() - 8, "VXREGS\0\0", 8) != 0)
    return 0;
  uint32_t named = 0;
  std::memcpy(&named, b.data() + b.size() - 20, 4);
  return named;
}
} // namespace

int main(int argc, char **argv) {
  parse_args(argc, argv);

  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));

  uint64_t dev_regs = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_RV_REGS, &dev_regs));
  const uint32_t named = image_regs_named(kernel_file);
  std::printf("kernel names %u registers per thread (image records %u), device has %llu\n",
              KERNEL_REGS, named, (unsigned long long)dev_regs);
  if (named != KERNEL_REGS) {
    if (named == 0)
      std::printf("*** the image has no register record (VXREGS trailer)\nFAILED!\n");
    else
      std::printf("*** the image records %u registers, expected %u\nFAILED!\n", named, KERNEL_REGS);
    vx_device_release(dev);
    return 1;
  }

  vx_module_h mod = nullptr;
  auto lr = vx_module_load_file(dev, kernel_file, &mod);
  if (dev_regs < KERNEL_REGS) {
    int rc = 1;
    if (lr == VX_ERR_KERNEL_REGS) {
      std::printf("load refused: %s\nPASSED!\n", vx_result_string(lr));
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

  // The same image without its symbol table: the loader's fallback "main"
  // runs at the count the image names, so it keeps as many warps resident.
  {
    std::ifstream ifs(kernel_file, std::ios::binary);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const auto bare = without_symtab(bytes);
    if (bare.empty()) {
      std::printf("no symbol table: the image has none, skipped\n");
    } else {
      vx_module_h bmod = nullptr;
      vx_kernel_h bkern = nullptr;
      CHECK(vx_module_load_bytes(dev, bare.data(), bare.size(), &bmod));
      CHECK(vx_module_get_kernel(bmod, "main", &bkern));
      uint32_t x = 0, bfit = 0, z = 0;
      CHECK(vx_kernel_get_max_block_size(bkern, &x, &bfit, &z));
      std::printf("no symbol table: %u resident warps\n", bfit);
      if (bfit != fit) {
        std::printf("*** without a symbol table %u warps fit, with it %u\n", bfit, fit);
        ++errors;
      }
      CHECK(vx_kernel_release(bkern));
      CHECK(vx_module_release(bmod));
    }
  }

  // Admission: a CTA, or the CTAs of a cluster together, with more warps than
  // the fit can never be resident at once, so vx_enqueue_launch and a command
  // batch alike refuse it (VX_ERR_OUT_OF_RESOURCES) before anything runs.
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
    if (rl != VX_ERR_OUT_OF_RESOURCES || rc != VX_ERR_OUT_OF_RESOURCES) {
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

  // Back to back: the same code loaded as images of different register
  // counts (the symbol table's regs field rewritten: the kernel's own count,
  // and every register), launched one after another without waiting, as
  // separate launches and as one command batch. Each launch changes the
  // register layout, which must take effect only once the previous kernel has
  // drained, so every launch's results and resident count are its own.
  {
    std::ifstream ifs(kernel_file, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const auto fields = symtab_regs_fields(bytes);
    if (fields.empty()) {
      std::printf("back to back: the image has no symbol table, skipped\n");
    } else {
      const uint16_t own = (KERNEL_REGS <= 252) ? (uint16_t)(KERNEL_REGS / 4) : 0;
      const uint16_t counts[2] = {own, 0};
      vx_module_h bmod[2] = {};
      vx_kernel_h bkern[2] = {};
      uint32_t bfit[2] = {}, bgrid[2] = {}, bblock[2] = {};
      for (int m = 0; m < 2; ++m) {
        std::vector<uint8_t> img = bytes;
        for (size_t f : fields)
          std::memcpy(img.data() + f, &counts[m], 2);
        CHECK(vx_module_load_bytes(dev, img.data(), img.size(), &bmod[m]));
        CHECK(vx_module_get_kernel(bmod[m], "main", &bkern[m]));
        uint32_t x = 0, z = 0;
        CHECK(vx_kernel_get_max_block_size(bkern[m], &x, &bfit[m], &z));
        CHECK(vx_kernel_max_occupancy_grid(bkern[m], 1, &num_points, 0, &bgrid[m], &bblock[m]));
      }
      std::printf("back to back: %u registers fit %u warps, every register %u\n",
                  counts[0] * 4, bfit[0], bfit[1]);
      constexpr int NL = 4; // launches per round, alternating the images
      std::vector<vx_buffer_h> bdst(2 * NL);
      for (auto &b : bdst)
        CHECK(vx_buffer_create(dev, buf_size + sizeof(uint32_t), VX_MEM_WRITE, &b));
      std::vector<kernel_arg_t> bargs(2 * NL, kernel_arg);
      std::vector<vx_launch_info_t> bli(2 * NL, li);
      for (int i = 0; i < 2 * NL; ++i) {
        const int m = i % 2;
        CHECK(vx_buffer_address(bdst[i], &bargs[i].dst_addr));
        bli[i].kernel = bkern[m];
        bli[i].args_host = &bargs[i];
        bli[i].grid_dim[0] = bgrid[m];
        bli[i].block_dim[0] = bblock[m];
      }
      // round 1: separate launches, none waited for
      std::vector<vx_event_h> evs;
      for (int i = 0; i < NL; ++i) {
        vx_event_h ev = nullptr;
        CHECK(vx_enqueue_launch(q, &bli[i], 0, nullptr, &ev));
        evs.push_back(ev);
      }
      // round 2: one command batch
      std::vector<vx_command_t> cmds(NL);
      for (int i = 0; i < NL; ++i) {
        cmds[i].type = VX_COMMAND_LAUNCH;
        cmds[i].data.launch = &bli[NL + i];
      }
      vx_event_h bev = nullptr;
      CHECK(vx_enqueue_commands(q, cmds.data(), NL, 0, nullptr, &bev));
      evs.push_back(bev);
      CHECK(vx_event_wait_value(bev, 1, VX_TIMEOUT_INFINITE));
      std::vector<uint32_t> out(num_points + 1);
      for (int i = 0; i < 2 * NL; ++i) {
        const int m = i % 2;
        vx_event_h rev = nullptr;
        CHECK(vx_enqueue_read(q, out.data(), bdst[i], 0, buf_size + sizeof(uint32_t), 0, nullptr, &rev));
        CHECK(vx_event_wait_value(rev, 1, VX_TIMEOUT_INFINITE));
        vx_event_release(rev);
        int bad = 0;
        for (uint32_t j = 0; j < num_points; ++j)
          bad += (out[j] != h_src[j] + 1);
        if (bad || out[num_points] != bfit[m]) {
          std::printf("*** back-to-back launch %d (%u registers): %d wrong results, %u resident warps, expected %u\n",
                      i, counts[m] * 4, bad, out[num_points], bfit[m]);
          ++errors;
        }
      }
      std::printf("back to back: %d launches checked\n", 2 * NL);

      // A launch without a kernel handle runs the PC the previous launch
      // programmed (the legacy escape hatch) with every register, the
      // runtime knowing nothing of its code: after a launch at the kernel's
      // own count it must not inherit that count.
      {
        CHECK(vx_enqueue_launch(q, &bli[0], 0, nullptr, nullptr));
        vx_launch_info_t nk = bli[1];
        nk.kernel = nullptr;
        vx_event_h nev = nullptr, rev = nullptr;
        CHECK(vx_enqueue_launch(q, &nk, 0, nullptr, &nev));
        CHECK(vx_enqueue_read(q, out.data(), bdst[1], 0, buf_size + sizeof(uint32_t), 1, &nev, &rev));
        CHECK(vx_event_wait_value(rev, 1, VX_TIMEOUT_INFINITE));
        int bad = 0;
        for (uint32_t j = 0; j < num_points; ++j)
          bad += (out[j] != h_src[j] + 1);
        std::printf("no kernel handle after %u registers: %u resident warps, expected %u\n",
                    counts[0] * 4, out[num_points], bfit[1]);
        if (bad || out[num_points] != bfit[1]) {
          std::printf("*** the launch without a kernel handle: %d wrong results, %u resident warps, expected %u\n",
                      bad, out[num_points], bfit[1]);
          ++errors;
        }
        vx_event_release(rev);
        vx_event_release(nev);
      }
      for (auto ev : evs)
        vx_event_release(ev);
      for (auto &b : bdst)
        vx_buffer_release(b);
      for (int m = 0; m < 2; ++m) {
        vx_kernel_release(bkern[m]);
        vx_module_release(bmod[m]);
      }
    }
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
