// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// module_reloc — a relocatable kernel image runs wherever the loader places it.
//
// The image is linked at one address, but the loader puts it there only when
// that range is free. Rounds:
//   1. first load: the link address is free, and the image runs there;
//   2. a second load of the same image while the first stays resident: it
//      must land elsewhere, and both copies must run;
//   3. buffers fill the heap past the link address before a load: the image
//      must land in the heap, and run. Skipped where no buffer can reach the
//      link address (under VM on rv64, or past the device's memory).
// A failed load is reported and the next round still runs.
// The kernel reads through a read-only function-pointer table, a data pointer
// and a global constructor, so a copy whose address words were not rebased
// computes wrong values or jumps into the other copy. Each relocated copy
// also gets a small guard buffer allocated right after it: the harts' TLS
// blocks follow the image's end, so a loader that does not reserve them lets
// the kernel overwrite the guard.

#include <vortex2.h>
#include <VX_types.h>
#include <vxbin.h>
#include "common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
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
uint32_t    count       = 256;

constexpr uint32_t kGuardWords = 16;
constexpr uint32_t kGuardFill  = 0xA5A5A5A5u;

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "n:k:h")) != -1) {
        switch (c) {
        case 'n': count = std::atoi(optarg); break;
        case 'k': kernel_file = optarg;      break;
        default:
            std::cout << "Usage: [-k kernel] [-n points] [-h]" << std::endl;
            std::exit(c == 'h' ? 0 : -1);
        }
    }
}

// The image's link range, from the .vxbin header.
bool link_range(uint64_t* lo, uint64_t* hi) {
    std::ifstream f(kernel_file, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
    vortex::VxImage img;
    if (!vortex::parse_vx_image(bytes.data(), bytes.size(), &img)) {
        return false;
    }
    *lo = img.link_base;
    *hi = img.link_base + img.mem_size;
    return true;
}

struct Ctx {
    vx_device_h dev = nullptr;
    vx_queue_h  q   = nullptr;
    vx_buffer_h src = nullptr;
    vx_buffer_h dst = nullptr;
    uint64_t    src_addr = 0;
    uint64_t    dst_addr = 0;
};

struct Loaded {
    vx_module_h mod  = nullptr;
    vx_kernel_h kern = nullptr;
    uint64_t    entry = 0;
};

// A load that fails is reported and leaves `l` empty, so the remaining rounds
// still run.
bool load(Ctx& c, Loaded* l, const char* name) {
    *l = Loaded();
    vx_result_t r = vx_module_load_file(c.dev, kernel_file, &l->mod);
    if (r != VX_SUCCESS) {
        std::printf("*** %s: load failed: %s\n", name, vx_result_string(r));
        l->mod = nullptr;
        return false;
    }
    CHECK(vx_module_get_kernel(l->mod, "main", &l->kern));
    CHECK(vx_kernel_address(l->kern, &l->entry));
    return true;
}

void unload(Loaded& l) {
    if (l.mod) {
        vx_kernel_release(l.kern);
        vx_module_release(l.mod);
    }
    l = Loaded();
}

// Launches `l` over fresh inputs and checks every output.
int run(Ctx& c, const Loaded& l, const char* name, uint32_t nonce) {
    std::vector<uint32_t> h_src(count), h_dst(count, 0);
    for (uint32_t i = 0; i < count; ++i) {
        h_src[i] = nonce ^ (i * 0x9e3779b9u);
    }
    CHECK(vx_enqueue_write(c.q, c.src, 0, h_src.data(), count * 4, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(c.q, c.dst, 0, h_dst.data(), count * 4, 0, nullptr, nullptr));

    kernel_arg_t arg{};
    arg.count    = count;
    arg.src_addr = c.src_addr;
    arg.dst_addr = c.dst_addr;

    uint32_t grid[1], block[1];
    CHECK(vx_device_max_occupancy_grid(c.dev, 1, &count, grid, block));
    vx_launch_info_t li{};
    li.struct_size  = sizeof(li);
    li.kernel       = l.kern;
    li.args_host    = &arg;
    li.args_size    = sizeof(arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid[0];
    li.block_dim[0] = block[0];

    vx_event_h launch_ev = nullptr, read_ev = nullptr;
    CHECK(vx_enqueue_launch(c.q, &li, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(c.q, h_dst.data(), c.dst, 0, count * 4, 1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(read_ev);
    vx_event_release(launch_ev);

    int errors = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t ref = op_ref(i / block[0], h_src[i]) + BIAS_VALUE + CTOR_VALUE + tls_ref(i);
        if (h_dst[i] != ref) {
            if (errors < 8) {
                std::printf("*** %s: [%u] expected=0x%08x actual=0x%08x\n", name, i, ref, h_dst[i]);
            }
            ++errors;
        }
    }
    std::printf("%s: entry 0x%llx, %s\n", name, (unsigned long long)l.entry,
                errors ? "FAILED" : "verified");
    return errors;
}

// Small buffers until one lands past `base`: allocations fill the heap's
// holes in address order, so that one sits right after the image's
// allocation. The hole fillers are returned in *fill for release.
vx_buffer_h make_guard(Ctx& c, uint64_t base, std::vector<vx_buffer_h>* fill) {
    for (int n = 0; n < 4096; ++n) {
        vx_buffer_h g = nullptr;
        CHECK(vx_buffer_create(c.dev, kGuardWords * 4, VX_MEM_READ_WRITE, &g));
        uint64_t addr = 0;
        CHECK(vx_buffer_address(g, &addr));
        if (addr < base) {
            fill->push_back(g);
            continue;
        }
        std::vector<uint32_t> words(kGuardWords, kGuardFill);
        vx_event_h ev = nullptr;
        CHECK(vx_enqueue_write(c.q, g, 0, words.data(), kGuardWords * 4, 0, nullptr, &ev));
        CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
        vx_event_release(ev);
        return g;
    }
    std::fprintf(stderr, "FAIL: no buffer landed past 0x%llx\n", (unsigned long long)base);
    std::exit(1);
}

int check_guard(Ctx& c, vx_buffer_h g, const char* name) {
    std::vector<uint32_t> back(kGuardWords, 0);
    vx_event_h ev = nullptr;
    CHECK(vx_enqueue_read(c.q, back.data(), g, 0, kGuardWords * 4, 0, nullptr, &ev));
    CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
    uint64_t addr = 0;
    CHECK(vx_buffer_address(g, &addr));
    std::printf("%s: guard at 0x%llx\n", name, (unsigned long long)addr);
    int errors = 0;
    for (uint32_t i = 0; i < kGuardWords; ++i) {
        if (back[i] != kGuardFill) {
            if (errors < 4) {
                std::printf("*** %s: guard at 0x%llx word %u overwritten: 0x%08x\n", name,
                            (unsigned long long)addr, i, back[i]);
            }
            ++errors;
        }
    }
    return errors;
}

} // namespace

int main(int argc, char** argv) {
    parse_args(argc, argv);

    uint64_t link_lo = 0, link_hi = 0;
    if (!link_range(&link_lo, &link_hi)) {
        std::fprintf(stderr, "FAIL: cannot read the link range of %s\n", kernel_file);
        return 1;
    }
    std::printf("image links at [0x%llx, 0x%llx)\n",
                (unsigned long long)link_lo, (unsigned long long)link_hi);

    Ctx c;
    CHECK(vx_device_open(0, &c.dev));
    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    CHECK(vx_queue_create(c.dev, &qi, &c.q));
    CHECK(vx_buffer_create(c.dev, count * 4, VX_MEM_READ, &c.src));
    CHECK(vx_buffer_create(c.dev, count * 4, VX_MEM_WRITE, &c.dst));
    CHECK(vx_buffer_address(c.src, &c.src_addr));
    CHECK(vx_buffer_address(c.dst, &c.dst_addr));

    int errors = 0;
    std::vector<vx_buffer_h> fill;

    // Round 1: the link address is free.
    Loaded a;
    uint64_t entry_off = 0;
    if (load(c, &a, "round 1")) {
        errors += run(c, a, "round 1 (at link address)", 0x1234u);
        if (a.entry < link_lo || a.entry >= link_hi) {
            std::printf("*** round 1: entry 0x%llx is not at the link address\n",
                        (unsigned long long)a.entry);
            ++errors;
        }
        // The entry's offset in the image, from the copy at the link address.
        entry_off = a.entry - link_lo;
    } else {
        ++errors;
    }

    // Round 2: a second copy while the first is resident.
    Loaded b;
    if (load(c, &b, "round 2")) {
        vx_buffer_h guard_b = make_guard(c, b.entry - entry_off, &fill);
        if (b.entry == a.entry) {
            std::printf("*** round 2: both copies report entry 0x%llx\n",
                        (unsigned long long)a.entry);
            ++errors;
        }
        errors += run(c, b, "round 2 (second copy)", 0x5678u);
        if (a.mod) {
            errors += run(c, a, "round 2 (first copy again)", 0x9abcu);
        }
        errors += check_guard(c, guard_b, "round 2");
        vx_buffer_release(guard_b);
    } else {
        ++errors;
    }
    unload(b);
    unload(a);

    // Round 3: buffers take the link range before the load. The fillers are
    // never touched, so they cost address space, not memory. Under VM on rv64
    // the link address lies in the identity-mapped system region, above every
    // buffer VA, so no buffer can take it and the round has nothing to test.
    uint64_t mem_size = 0, vm = 0;
    CHECK(vx_device_query(c.dev, VX_CAPS_GLOBAL_MEM_SIZE, &mem_size));
    CHECK(vx_device_query(c.dev, VX_CAPS_VM_SUPPORT, &vm));
    if (vm && link_lo >= VX_MEM_PAGE_TABLE_BASE_ADDR) {
        std::printf("round 3: skipped, no buffer VA reaches the link range under VM\n");
    } else if (link_hi > mem_size) {
        std::printf("round 3: skipped, the link range lies past device memory (0x%llx)\n",
                    (unsigned long long)mem_size);
    } else {
        const uint64_t chunk = 256ull << 20;
        std::vector<vx_buffer_h> fillers;
        uint64_t top = 0;
        while (top < link_hi) {
            vx_buffer_h f = nullptr;
            if (vx_buffer_create(c.dev, chunk, VX_MEM_READ_WRITE, &f) != VX_SUCCESS) {
                break;
            }
            fillers.push_back(f);
            uint64_t addr = 0;
            CHECK(vx_buffer_address(f, &addr));
            if (addr + chunk > top) {
                top = addr + chunk;
            }
        }
        std::printf("round 3: %zu x %llu MB buffers, heap top 0x%llx\n", fillers.size(),
                    (unsigned long long)(chunk >> 20), (unsigned long long)top);
        if (top < link_hi) {
            std::printf("*** round 3: the heap could not be grown past the link range\n");
            ++errors;
        }
        Loaded d;
        if (load(c, &d, "round 3")) {
            vx_buffer_h guard_d = make_guard(c, d.entry - entry_off, &fill);
            errors += run(c, d, "round 3 (heap past link address)", 0xdef0u);
            errors += check_guard(c, guard_d, "round 3");
            vx_buffer_release(guard_d);
        } else {
            ++errors;
        }
        unload(d);
        for (auto f : fillers) {
            vx_buffer_release(f);
        }
    }
    for (auto f : fill) {
        vx_buffer_release(f);
    }

    vx_buffer_release(c.src);
    vx_buffer_release(c.dst);
    vx_queue_release(c.q);
    vx_device_release(c.dev);

    if (errors != 0) {
        std::printf("Found %d errors!\nFAILED!\n", errors);
        return 1;
    }
    std::printf("PASSED!\n");
    return 0;
}
