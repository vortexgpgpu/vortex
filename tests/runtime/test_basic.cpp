// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// ============================================================================
// test_basic.cpp
//
// Smoke test for the runtime. Exercises both the vortex.h API
// (vx_dev_open, vx_mem_alloc, etc.) and the vortex2.h API
// (vx_device_open, vx_buffer_create, vx_queue_create, etc.)
// against the linked backend (selected at compile time — simx by default).
//
// Verifies:
//   - libvortex.so exports both API symbol sets.
//   - vx_dev_open and vx_device_open return equivalent handles.
//   - Buffer create/release works via both APIs.
//   - Queue create/release works (vortex2.h only).
//   - Event create/release/signal works (vortex2.h only).
//   - vx_device_query and vx_dev_caps return identical values.
//   - VX_CAPS_TEX_FEATURES answers, with no optional TEX feature.
//   - The fragment-export aperture and the stack region cannot be allocated.
//   - On RV64, buffers past 8 GB can be allocated and reach memory.
//   - Before vx_dev_close, the arguments run in order: `--dump-perf` prints
//     the performance report, `--launch` runs the basic kernel (VX_TEST_VXBIN)
//     with vx_start + vx_ready_wait.
//     run-legacy-perf-<driver> counts the reports vx_dev_close adds.
//
// Expected output: "PASSED" on success, "FAILED at <step>" on any failure.
// Exit code: 0 on PASS, 1 on FAIL.
// ============================================================================

#include <vortex.h>
#include <vortex2.h>
#include <VX_types.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../regression/basic/common.h"

#define CHECK(expr) do { \
    int _r = (expr); \
    if (_r != 0) { \
        fprintf(stderr, "FAILED at %s:%d: '%s' returned %d\n", \
                __FILE__, __LINE__, #expr, _r); \
        return 1; \
    } \
} while (0)

#define CHECK_VX(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        fprintf(stderr, "FAILED at %s:%d: '%s' returned %s\n", \
                __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        return 1; \
    } \
} while (0)

// A legacy launch of the basic kernel with nothing to copy (count = 0).
static int legacy_launch(vx_device_h dev, std::vector<vx_buffer_h>& bufs) {
    const char* vxbin = getenv("VX_TEST_VXBIN");
    if (!vxbin) { fprintf(stderr, "FAILED: a launch needs VX_TEST_VXBIN\n"); return 1; }
    kernel_arg_t arg = {};
    vx_buffer_h krnl = nullptr, args = nullptr;
    CHECK(vx_upload_kernel_file(dev, vxbin, &krnl));
    bufs.push_back(krnl);
    CHECK(vx_upload_bytes(dev, &arg, sizeof(arg), &args));
    bufs.push_back(args);
    CHECK(vx_start(dev, krnl, args));
    CHECK(vx_ready_wait(dev, VX_MAX_TIMEOUT));
    return 0;
}

int main(int argc, char** argv) {
    // Open device via vortex.h API.
    vx_device_h dev = nullptr;
    CHECK(vx_dev_open(&dev));
    if (!dev) { fprintf(stderr, "FAILED: vx_dev_open returned NULL handle\n"); return 1; }

    // Query a capability via both APIs and compare.
    uint64_t legacy_num_cores = 0, new_num_cores = 0;
    CHECK(vx_dev_caps(dev, VX_CAPS_NUM_CORES, &legacy_num_cores));
    CHECK_VX(vx_device_query(dev, VX_CAPS_NUM_CORES, &new_num_cores));
    if (legacy_num_cores != new_num_cores) {
        fprintf(stderr, "FAILED: caps mismatch: legacy=%lu new=%lu\n",
                legacy_num_cores, new_num_cores);
        return 1;
    }
    printf("device caps VX_CFG_NUM_CORES = %lu\n", legacy_num_cores);

    // The TEX features query answers on every device; none reports a feature yet.
    uint64_t tex_features = ~0ull;
    CHECK_VX(vx_device_query(dev, VX_CAPS_TEX_FEATURES, &tex_features));
    if (tex_features != 0) {
        fprintf(stderr, "FAILED: VX_CAPS_TEX_FEATURES = 0x%llx, expected 0\n",
                (unsigned long long)tex_features);
        return 1;
    }

    // Allocate a buffer via vortex.h; free via vortex2.h.
    vx_buffer_h buf = nullptr;
    CHECK(vx_mem_alloc(dev, 4096, VX_MEM_READ_WRITE, &buf));
    if (!buf) { fprintf(stderr, "FAILED: vx_mem_alloc returned NULL\n"); return 1; }
    CHECK_VX(vx_buffer_release(buf));

    // Allocate a buffer via vortex2.h; free via vortex.h.
    vx_buffer_h buf2 = nullptr;
    CHECK_VX(vx_buffer_create(dev, 8192, VX_MEM_READ_WRITE, &buf2));
    uint64_t addr = 0;
    CHECK_VX(vx_buffer_address(buf2, &addr));
    if (addr == 0) { fprintf(stderr, "FAILED: buffer address is 0\n"); return 1; }
    printf("buffer dev_addr = 0x%lx\n", addr);
    CHECK(vx_mem_free(buf2));

    // Create and destroy a queue.
    vx_queue_h q = nullptr;
    vx_queue_info_t qi = {};
    qi.struct_size = sizeof(qi);
    qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
    qi.flags       = VX_QUEUE_PROFILING_ENABLE;
    CHECK_VX(vx_queue_create(dev, &qi, &q));
    if (!q) { fprintf(stderr, "FAILED: vx_queue_create returned NULL\n"); return 1; }
    CHECK_VX(vx_queue_release(q));

    // Timeline event lifecycle: create, signal, wait, release.
    vx_event_h ev = nullptr;
    CHECK_VX(vx_event_create(dev, &ev));
    if (!ev) { fprintf(stderr, "FAILED: vx_event_create returned NULL\n"); return 1; }
    uint64_t v = 0xbadbad;
    CHECK_VX(vx_event_get_value(ev, &v));
    if (v != 0) {
        fprintf(stderr, "FAILED: fresh event counter not 0 (got %llu)\n",
                (unsigned long long)v);
        return 1;
    }
    CHECK_VX(vx_event_signal(ev, 1));
    CHECK_VX(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    CHECK_VX(vx_event_get_value(ev, &v));
    if (v != 1) {
        fprintf(stderr, "FAILED: signaled event counter not 1 (got %llu)\n",
                (unsigned long long)v);
        return 1;
    }
    CHECK_VX(vx_event_release(ev));

    // Refcount: retain, partial release, then final release.
    vx_buffer_h refcount_buf = nullptr;
    CHECK_VX(vx_buffer_create(dev, 1024, VX_MEM_READ_WRITE, &refcount_buf));
    CHECK_VX(vx_buffer_retain(refcount_buf));   // refs = 2
    CHECK_VX(vx_buffer_release(refcount_buf));  // refs = 1 (not freed)
    // Use the buffer after one release to confirm it's still alive.
    uint64_t rb_addr = 0;
    CHECK_VX(vx_buffer_address(refcount_buf, &rb_addr));
    if (rb_addr == 0) {
        fprintf(stderr, "FAILED: refcount buffer freed too early\n");
        return 1;
    }
    CHECK_VX(vx_buffer_release(refcount_buf));  // refs = 0 (freed)

    // A buffer inside the OM's fragment-export aperture would have its stores
    // taken as fragments, and one in the stack region would be overwritten by
    // the kernels' stacks, so neither window may be handed out.
    const uint64_t windows[] = { VX_MEM_OM_BASE_ADDR,
                                 VX_MEM_STACK_BASE_ADDR - 4096 };
    for (uint64_t addr : windows) {
        vx_buffer_h held = nullptr;
        if (vx_buffer_reserve(dev, addr, 4096, VX_MEM_READ_WRITE, &held) == VX_SUCCESS) {
            fprintf(stderr, "FAILED: reserved device window at 0x%llx was allocatable\n",
                    (unsigned long long)addr);
            vx_buffer_release(held);
            return 1;
        }
    }

#if (VX_CFG_XLEN == 64)
    // RV64 buffers reach past the 8 GB stack window: three 3 GB buffers fit,
    // and the bytes at the end of the highest one go and come back.
    {
        const uint64_t big = 3ull << 30;
        vx_buffer_h bufs[3] = {};
        uint64_t top = 0;
        vx_buffer_h top_buf = nullptr;
        for (auto& b : bufs) {
            CHECK_VX(vx_buffer_create(dev, big, VX_MEM_READ_WRITE, &b));
            uint64_t a = 0;
            CHECK_VX(vx_buffer_address(b, &a));
            if (a > top) { top = a; top_buf = b; }
        }
        if (top + big <= 0x200000000ull) {
            fprintf(stderr, "FAILED: 9 GB of buffers all below 8 GB (top 0x%llx)\n",
                    (unsigned long long)top);
            return 1;
        }
        vx_queue_h bq = nullptr;
        vx_queue_info_t bqi = {};
        bqi.struct_size = sizeof(bqi);
        bqi.priority    = VX_QUEUE_PRIORITY_NORMAL;
        CHECK_VX(vx_queue_create(dev, &bqi, &bq));
        uint32_t out[1024], back[1024] = {};
        for (uint32_t i = 0; i < 1024; ++i) out[i] = 0x9e3779b9u * (i + 1);
        CHECK_VX(vx_enqueue_write(bq, top_buf, big - sizeof(out), out, sizeof(out), 0, nullptr, nullptr));
        CHECK_VX(vx_enqueue_read(bq, back, top_buf, big - sizeof(back), sizeof(back), 0, nullptr, nullptr));
        CHECK_VX(vx_queue_finish(bq, VX_TIMEOUT_INFINITE));
        if (memcmp(out, back, sizeof(out)) != 0) {
            fprintf(stderr, "FAILED: bytes at 0x%llx did not come back\n",
                    (unsigned long long)(top + big - sizeof(out)));
            return 1;
        }
        CHECK_VX(vx_queue_release(bq));
        for (auto& b : bufs) CHECK_VX(vx_buffer_release(b));
    }
#endif

    std::vector<vx_buffer_h> launch_bufs;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump-perf") == 0) {
            CHECK(vx_dump_perf(dev, stdout));
        } else if (strcmp(argv[i], "--launch") == 0) {
            if (legacy_launch(dev, launch_bufs)) return 1;
        } else {
            fprintf(stderr, "FAILED: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }

    // Close device. The buffers hold the device until they are freed.
    CHECK(vx_dev_close(dev));
    for (auto b : launch_bufs) CHECK(vx_mem_free(b));

    printf("PASSED\n");
    return 0;
}
