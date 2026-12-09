// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// ============================================================================
// test_import_reuse.cpp
//
// An import (VX_MEM_IMPORT_HOST) placed on device pages an earlier buffer
// used must not meet that buffer's lines in the last-level cache:
//   - before any import exists a launch leaves its writes there dirty (the
//     cache is the point of coherence between kernels); the import of a host
//     page onto the same pages must see the host's bytes, and no later
//     write-back may land over them
//   - while an import is live a CP read leaves the lines it fetched there
//     clean, with no flush after it; a CP read of an import onto those pages
//     must not be served them (where the CP DMA is a last-level cache client)
//
// The allocator places a buffer first-fit at the lowest page-aligned hole,
// so the import of a range the size of the buffer just released lands on its
// pages; the test checks that it did. Under VM both are identity-mapped
// (VX_MEM_PHYS), so the device address shows the pages.
//
// Uses the `basic` regression kernel (dst[i] = src[i]); VX_TEST_VXBIN names
// its image. Backends that cannot import report a skip.
//
// PASS: exit code 0 and "PASSED!" on stdout.
// ============================================================================

#include <vortex2.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK_VX(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        fprintf(stderr, "FAILED at %s:%d: '%s' returned %s\n", \
                __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        return 1; \
    } \
} while (0)

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED at %s:%d: %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

namespace {

constexpr uint32_t kPage  = 4096;
constexpr uint32_t kCount = 2048;   // two whole pages
constexpr uint32_t kBytes = kCount * sizeof(int32_t);

struct kernel_arg_t {
    uint32_t count;
    uint64_t src_addr;
    uint64_t dst_addr;
};

struct Ctx {
    vx_device_h dev    = nullptr;
    vx_queue_h  q      = nullptr;
    vx_module_h module = nullptr;
    vx_kernel_h kernel = nullptr;
    uint32_t    flags  = VX_MEM_READ_WRITE;
};

int32_t word(uint32_t seed, uint32_t i) {
    return int32_t(seed * 2654435761u + i * 40503u);
}

void fill(int32_t* p, uint32_t seed) {
    for (uint32_t i = 0; i < kCount; ++i) {
        p[i] = word(seed, i);
    }
}

int check(const int32_t* p, uint32_t seed, const char* what) {
    for (uint32_t i = 0; i < kCount; ++i) {
        if (p[i] != word(seed, i)) {
            fprintf(stderr, "FAILED: %s: word %u is 0x%08x, expected 0x%08x\n",
                    what, i, uint32_t(p[i]), uint32_t(word(seed, i)));
            return 1;
        }
    }
    return 0;
}

int copy(Ctx& c, vx_buffer_h src, vx_buffer_h dst) {
    kernel_arg_t arg = {};
    arg.count = kCount;
    CHECK_VX(vx_buffer_address(src, &arg.src_addr));
    CHECK_VX(vx_buffer_address(dst, &arg.dst_addr));
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = c.kernel;
    li.args_host    = &arg;
    li.args_size    = sizeof(arg);
    li.ndim         = 1;
    li.grid_dim[0]  = 1;
    li.block_dim[0] = 1;
    CHECK_VX(vx_enqueue_launch(c.q, &li, 0, nullptr, nullptr));
    CHECK_VX(vx_queue_finish(c.q, VX_TIMEOUT_INFINITE));
    return 0;
}

int dev_write(Ctx& c, vx_buffer_h b, uint32_t seed, int32_t* tmp) {
    fill(tmp, seed);
    CHECK_VX(vx_enqueue_write(c.q, b, 0, tmp, kBytes, 0, nullptr, nullptr));
    CHECK_VX(vx_queue_finish(c.q, VX_TIMEOUT_INFINITE));
    return 0;
}

int dev_read(Ctx& c, vx_buffer_h b, int32_t* tmp) {
    CHECK_VX(vx_enqueue_read(c.q, tmp, b, 0, kBytes, 0, nullptr, nullptr));
    CHECK_VX(vx_queue_finish(c.q, VX_TIMEOUT_INFINITE));
    return 0;
}

// Release `x` and import `host` (holding `seed`) onto its pages.
int reimport(Ctx& c, vx_buffer_h x, int32_t* host, uint32_t seed,
             vx_buffer_h* out, bool* skipped) {
    uint64_t x_addr = 0;
    CHECK_VX(vx_buffer_address(x, &x_addr));
    CHECK_VX(vx_buffer_release(x));
    fill(host, seed);
    vx_buffer_h h = host;
    vx_result_t r = vx_buffer_create(c.dev, kBytes, c.flags | VX_MEM_IMPORT_HOST, &h);
    if (r == VX_ERR_NOT_SUPPORTED) {
        *skipped = true;
        return 0;
    }
    CHECK_VX(r);
    uint64_t h_addr = 0;
    CHECK_VX(vx_buffer_address(h, &h_addr));
    if (h_addr != x_addr) {
        fprintf(stderr, "FAILED: the import landed at 0x%llx, not on the "
                "released buffer's pages at 0x%llx\n",
                (unsigned long long)h_addr, (unsigned long long)x_addr);
        return 1;
    }
    *out = h;
    return 0;
}

int run(Ctx& c) {
    auto* h1  = static_cast<int32_t*>(std::aligned_alloc(kPage, kBytes));
    auto* h2  = static_cast<int32_t*>(std::aligned_alloc(kPage, kBytes));
    auto* tmp = static_cast<int32_t*>(std::malloc(kBytes));
    EXPECT(h1 && h2 && tmp, "host allocation");

    // y first, so that x is the last range the allocator placed.
    vx_buffer_h y = nullptr, x = nullptr, i1 = nullptr, i2 = nullptr;
    CHECK_VX(vx_buffer_create(c.dev, kBytes, c.flags, &y));
    CHECK_VX(vx_buffer_create(c.dev, kBytes, c.flags, &x));

    // 1) No import yet: the kernel's writes to x stay in the cache, dirty.
    if (dev_write(c, y, 1, tmp)) return 1;
    if (copy(c, y, x)) return 1;
    bool skipped = false;
    if (reimport(c, x, h1, 2, &i1, &skipped)) return 1;
    if (skipped) {
        printf("       (skipped — this backend does not import host memory)\n");
        CHECK_VX(vx_buffer_release(y));
        std::free(h1);
        std::free(h2);
        std::free(tmp);
        return 0;
    }
    if (copy(c, i1, y)) return 1;
    if (dev_read(c, y, tmp)) return 1;
    if (check(tmp, 2, "kernel read of an import on a written buffer's pages")) return 1;
    if (check(h1, 2, "host bytes of an import on a written buffer's pages")) return 1;

    // 2) An import is live: a CP read of x leaves its lines in the cache,
    // clean.
    CHECK_VX(vx_buffer_create(c.dev, kBytes, c.flags, &x));
    if (dev_write(c, x, 3, tmp)) return 1;
    if (dev_read(c, x, tmp)) return 1;
    if (check(tmp, 3, "CP read of a device buffer")) return 1;
    if (reimport(c, x, h2, 4, &i2, &skipped)) return 1;
    EXPECT(!skipped, "the second import was refused");
    // A CP read of the import, ahead of any launch: a launch's argument
    // write is followed by a full flush while an import is live.
    if (dev_read(c, i2, tmp)) return 1;
    if (check(tmp, 4, "CP read of an import on a CP-read buffer's pages")) return 1;
    if (copy(c, i2, y)) return 1;
    if (dev_read(c, y, tmp)) return 1;
    if (check(tmp, 4, "kernel read of an import on a CP-read buffer's pages")) return 1;
    if (check(h2, 4, "host bytes of an import on a CP-read buffer's pages")) return 1;

    CHECK_VX(vx_buffer_release(i2));
    CHECK_VX(vx_buffer_release(i1));
    CHECK_VX(vx_buffer_release(y));
    std::free(h1);
    std::free(h2);
    std::free(tmp);
    return 0;
}

} // namespace

int main() {
    const char* vxbin = std::getenv("VX_TEST_VXBIN");
    if (!vxbin || !*vxbin) {
        fprintf(stderr, "FAILED: VX_TEST_VXBIN is not set\n");
        return 1;
    }
    Ctx c;
    CHECK_VX(vx_device_open(0, &c.dev));
    uint64_t vm = 0;
    CHECK_VX(vx_device_query(c.dev, VX_CAPS_VM_SUPPORT, &vm));
    if (vm) {
        c.flags |= VX_MEM_PHYS;
    }
    vx_queue_info_t qi = {};
    qi.struct_size = sizeof(qi);
    qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
    CHECK_VX(vx_queue_create(c.dev, &qi, &c.q));
    CHECK_VX(vx_module_load_file(c.dev, vxbin, &c.module));
    CHECK_VX(vx_module_get_kernel(c.module, "main", &c.kernel));

    const int rc = run(c);

    vx_kernel_release(c.kernel);
    vx_module_release(c.module);
    vx_queue_release(c.q);
    vx_device_release(c.dev);
    if (rc == 0) {
        printf("PASSED!\n");
    }
    return rc;
}
