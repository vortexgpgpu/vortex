// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// cp_host_alias — device memory at the same address as the command
// processor's host memory is still device memory.
//
// On the backends whose command processor shares the host process (simx,
// rtlsim), its host memory (the command ring, the head and completion lines,
// transfer staging) is process heap. In a position-dependent host the heap
// sits in the low addresses device buffers are allocated from, so a device
// buffer can have the address of the ring. The test records where the ring
// is allocated (it interposes aligned_alloc, which the backends allocate
// CP-visible host memory with), reserves device memory at that address,
// writes a pattern there, has a kernel copy it to a second buffer, and checks
// the copy: a write served from host memory never reaches the device.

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

namespace {
const char* kernel_file = "kernel.vxbin";
constexpr uint64_t kRingBytes  = 64 << 10;  // CP_RING_SIZE: main fails if no ring of it is seen
constexpr uint64_t kPage       = 64 << 10;
constexpr uint64_t kTimeoutNs  = 120ull * 1000000000ull;
uintptr_t g_ring = 0;                        // the first ring-sized aligned allocation

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "k:h")) != -1) {
        switch (c) {
            case 'k': kernel_file = optarg; break;
            default:
                std::cout << "Usage: [-k kernel] [-h]" << std::endl;
                std::exit(c == 'h' ? 0 : -1);
        }
    }
}
} // namespace

extern "C" void* aligned_alloc(size_t alignment, size_t size) {
    void* p = nullptr;
    if (posix_memalign(&p, (alignment < sizeof(void*)) ? sizeof(void*) : alignment, size) != 0) {
        return nullptr;
    }
    if (size == kRingBytes && g_ring == 0) {
        g_ring = reinterpret_cast<uintptr_t>(p);
    }
    return p;
}

int main(int argc, char** argv) {
    parse_args(argc, argv);

    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));
    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    if (g_ring == 0) {
        std::fprintf(stderr, "FAIL: the device allocated no command ring through aligned_alloc\n");
        return 1;
    }
    const uint64_t lo = g_ring & ~(kPage - 1);
    const uint64_t size = kRingBytes + kPage;
    std::printf("cp_host_alias: host ring at 0x%llx, device range [0x%llx, 0x%llx)\n",
                (unsigned long long)g_ring, (unsigned long long)lo,
                (unsigned long long)(lo + size));

    vx_buffer_h alias_buf = nullptr, dst_buf = nullptr;
    if (vx_buffer_reserve(dev, lo, size, VX_MEM_READ_WRITE, &alias_buf) != VX_SUCCESS) {
        std::fprintf(stderr, "FAIL: device memory at the host heap's address could not be reserved\n");
        return 1;
    }
    CHECK(vx_buffer_create(dev, size, VX_MEM_WRITE, &dst_buf));

    const uint32_t num_words = uint32_t(size / sizeof(uint32_t));
    std::vector<uint32_t> pattern(num_words), h_dst(num_words, 0);
    for (uint32_t i = 0; i < num_words; ++i) {
        pattern[i] = 0xA5000000u ^ (i * 2654435761u);
    }
    CHECK(vx_enqueue_write(q, alias_buf, 0, pattern.data(), size, 0, nullptr, nullptr));

    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    kernel_arg_t kernel_arg{};
    kernel_arg.num_words = num_words;
    CHECK(vx_buffer_address(alias_buf, &kernel_arg.src_addr));
    CHECK(vx_buffer_address(dst_buf, &kernel_arg.dst_addr));

    uint32_t grid[1], block[1];
    CHECK(vx_device_max_occupancy_grid(dev, 1, &num_words, grid, block));
    vx_launch_info_t li{};
    li.struct_size  = sizeof(li);
    li.kernel       = kern;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid[0];
    li.block_dim[0] = block[0];

    vx_event_h launch_ev = nullptr, read_ev = nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(q, h_dst.data(), dst_buf, 0, size, 1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, kTimeoutNs));

    int errors = 0;
    for (uint32_t i = 0; i < num_words; ++i) {
        if (h_dst[i] != pattern[i]) {
            if (errors < 16) {
                std::printf("*** [0x%llx] expected=0x%08x actual=0x%08x\n",
                            (unsigned long long)(lo + 4ull * i), pattern[i], h_dst[i]);
            }
            ++errors;
        }
    }

    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(dst_buf);
    vx_buffer_release(alias_buf);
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
