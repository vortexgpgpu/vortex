// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// code_window — a module still loads at its link address after the buffer heap
// has grown past it.
//
// A kernel image is linked at a fixed address (STARTUP_ADDR) and reserves that
// range only when it is loaded. A program whose buffers pass the link address
// before its first module load -- a Vulkan scene of a few GB on rv32, whose
// heap starts at the user base far below 0x80000000 -- must still find the
// range free, so the device keeps the code window out of the heap. Without
// that, the buffers take the range and the load is refused as an overlap.
//
// The test allocates buffers until one ends past the image's link range, keeps
// them all allocated, then loads, launches and verifies, so a pass proves the
// image at its link address ran with the heap already past it.

#include <vortex2.h>
#include "common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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

#define STEP(msg) do { std::printf("[code_window] %s\n", (msg)); std::fflush(stdout); } while (0)

namespace {
const char* kernel_file = "kernel.vxbin";
uint32_t    size        = 64;

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "n:k:h")) != -1) {
        switch (c) {
            case 'n': size        = std::atoi(optarg); break;
            case 'k': kernel_file = optarg;            break;
            default:
                std::cout << "Usage: [-k kernel] [-n words] [-h]" << std::endl;
                std::exit(c == 'h' ? 0 : -1);
        }
    }
}

// The image's link range, from the .vxbin header (min VMA, max VMA).
bool image_range(uint64_t* lo, uint64_t* hi) {
    std::ifstream f(kernel_file, std::ios::binary);
    uint64_t h[2] = {0, 0};
    if (!f.read(reinterpret_cast<char*>(h), sizeof(h)))
        return false;
    *lo = h[0];
    *hi = h[1];
    return h[1] > h[0];
}
} // namespace

int main(int argc, char** argv) {
    parse_args(argc, argv);

    const uint32_t num_points = size;
    const uint64_t buf_size   = num_points * sizeof(uint32_t);

    uint64_t img_lo = 0, img_hi = 0;
    if (!image_range(&img_lo, &img_hi)) {
        std::fprintf(stderr, "FAIL: cannot read the link range of %s\n", kernel_file);
        return 1;
    }
    std::printf("code_window: image links at [0x%llx, 0x%llx)\n",
                (unsigned long long)img_lo, (unsigned long long)img_hi);

    STEP("device_open");
    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));

    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    vx_buffer_h dst_buf = nullptr;
    CHECK(vx_buffer_create(dev, buf_size, VX_MEM_WRITE, &dst_buf));

    // Grow the heap past the image's link range before any module is loaded.
    // The fillers are never touched, so they cost address space, not memory.
    STEP("fill heap past the link address");
    const uint64_t chunk = 256ull << 20;
    std::vector<vx_buffer_h> fillers;
    uint64_t top = 0;
    while (top < img_hi) {
        vx_buffer_h b = nullptr;
        if (vx_buffer_create(dev, chunk, VX_MEM_READ_WRITE, &b) != VX_SUCCESS)
            break;   // heap exhausted below the image: nothing left to take its place
        fillers.push_back(b);
        uint64_t a = 0;
        CHECK(vx_buffer_address(b, &a));
        if (a + chunk > top) top = a + chunk;
    }
    std::printf("code_window: %zu x %llu MB fillers, heap top 0x%llx\n", fillers.size(),
                (unsigned long long)(chunk >> 20), (unsigned long long)top);
    if (top < img_hi) {
        std::fprintf(stderr, "FAIL: the heap could not be grown past the link range\n");
        return 1;
    }

    STEP("module_load");
    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    kernel_arg_t kernel_arg{};
    kernel_arg.num_points = num_points;
    CHECK(vx_buffer_address(dst_buf, &kernel_arg.dst_addr));

    std::vector<uint32_t> h_src(num_points, 0xDEADBEEFu);
    std::vector<uint32_t> h_dst(num_points, 0xDEADBEEFu);
    CHECK(vx_enqueue_write(q, dst_buf, 0, h_src.data(), buf_size, 0, nullptr, nullptr));

    uint32_t grid[1], block[1];
    CHECK(vx_device_max_occupancy_grid(dev, 1, &num_points, grid, block));
    vx_launch_info_t li{};
    li.struct_size  = sizeof(li);
    li.kernel       = kern;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid[0];
    li.block_dim[0] = block[0];

    STEP("launch");
    vx_event_h launch_ev = nullptr, read_ev = nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(q, h_dst.data(), dst_buf, 0, buf_size, 1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));

    STEP("verify");
    int errors = 0;
    for (uint32_t i = 0; i < num_points; ++i) {
        const uint32_t ref = CODE_WINDOW_MAGIC | i;
        if (h_dst[i] != ref) {
            if (errors < 16)
                std::printf("*** [%u] expected=0x%08x actual=0x%08x\n", i, ref, h_dst[i]);
            ++errors;
        }
    }

    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    for (auto b : fillers) vx_buffer_release(b);
    vx_buffer_release(dst_buf);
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
