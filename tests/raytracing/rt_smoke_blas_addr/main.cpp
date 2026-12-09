// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// RTU BLAS-by-address smoke. Two BLASes and two TLASes, each in a buffer of its
// own with an unused buffer between the BLASes, so no BLAS sits at an offset of
// any TLAS: every instance names its BLAS by device address. BLAS A (a 2x2 grid
// of tiles, eight triangles) is shared by both TLASes and BLAS B (one triangle)
// too. Rays check that each instance walks its own BLAS from that BLAS's
// address -- the hit distance, instance, custom index and primitive id.
//
// On a 64-bit device BLAS A, the shared one, moves above 4 GiB and a copy of
// BLAS B sits at its 32-bit alias, so every instance of BLAS A in both TLASes
// carries address bits 47..32 (the top half of its cull word): a model that
// narrows the BLAS address walks BLAS B there and misses or hits the wrong
// primitive.

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <unistd.h>

#include <vortex2.h>
#include <VX_types.h>
#include <raytrace.h>
#include "common.h"

#define RT_CHECK(_expr)                                       \
   do {                                                       \
     int _ret = _expr;                                        \
     if (0 == _ret) break;                                    \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
     cleanup();                                               \
     exit(-1);                                                \
   } while (false)

const char* kernel_file = "kernel.vxbin";

vx_device_h device = nullptr;
vx_queue_h  queue  = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
std::vector<vx_buffer_h> buffers;
kernel_arg_t kernel_arg = {};
// Rays per block: NUM_RAYS (default) runs one block of NUM_RAYS threads; 1 runs
// NUM_RAYS one-thread blocks (one CTA per ray, the multi-CTA dispatch shape).
uint32_t block_size = NUM_RAYS;

static void show_usage() {
  std::cout << "Vortex Test." << std::endl;
  std::cout << "Usage: [-b rays per block (divides " << NUM_RAYS << ")] [-h: help]" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "b:h")) != -1) {
    switch (c) {
    case 'b': block_size = atoi(optarg); break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
  if (block_size == 0 || NUM_RAYS % block_size != 0) {
    show_usage();
    exit(-1);
  }
}

void cleanup() {
  if (device) {
    for (vx_buffer_h b : buffers) {
      vx_buffer_release(b);
    }
    if (kernel) {
      vx_kernel_release(kernel);
    }
    if (module_) {
      vx_module_release(module_);
    }
    if (queue) {
      vx_queue_release(queue);
    }
    vx_device_release(device);
  }
}

static uint64_t upload(const std::vector<uint8_t>& bytes) {
  vx_buffer_h b = nullptr;
  uint64_t addr = 0;
  RT_CHECK(vx_buffer_create(device, (uint32_t)bytes.size(), VX_MEM_READ, &b));
  buffers.push_back(b);
  RT_CHECK(vx_buffer_address(b, &addr));
  RT_CHECK(vx_enqueue_write(queue, b, 0, bytes.data(), (uint32_t)bytes.size(),
                            0, nullptr, nullptr));
  return addr;
}

struct inst_t { uint64_t blas; float tx, tz; uint32_t custom; };

// 64-bit device: BLAS A above 4 GiB, BLAS B again at its 32-bit alias.
constexpr uint64_t HIGH_BLAS_ADDR  = 0x140000000ull;
constexpr uint64_t ALIAS_BLAS_ADDR = HIGH_BLAS_ADDR & 0xffffffffull;

// A TLAS whose root is one LEAF_INST leaf of translated instances.
static std::vector<uint8_t> make_tlas(const inst_t* in, uint32_t n) {
  const uint32_t bytes = RTU_BVH_SCENE_HDR_BYTES + RTU_BVH_LEAF_HDR_BYTES
                       + n * RTU_BVH_INSTANCE_STRIDE;
  std::vector<uint8_t> s(bytes, 0);
  const uint32_t hdr[4] = { RTU_BVH_SCENE_HDR_BYTES, RTU_SCENE_KIND_BVH4, bytes, n };
  std::memcpy(s.data(), hdr, sizeof(hdr));
  const uint32_t kind = RTU_BVH_KIND_LEAF_INST | (n << RTU_BVH_COUNT_SHIFT);
  std::memcpy(s.data() + RTU_BVH_SCENE_HDR_BYTES, &kind, 4);
  for (uint32_t i = 0; i < n; ++i) {
    uint8_t* rec = s.data() + RTU_BVH_SCENE_HDR_BYTES + RTU_BVH_LEAF_HDR_BYTES
                 + i * RTU_BVH_INSTANCE_STRIDE;
    // world->object: the inverse translation
    const float wto[12] = { 1, 0, 0, -in[i].tx,  0, 1, 0, 0,  0, 0, 1, -in[i].tz };
    std::memcpy(rec, wto, sizeof(wto));
    const uint32_t cull = 0xffu;
    std::memcpy(rec + RTU_BVH_INSTANCE_CUSTOM_OFF, &in[i].custom, 4);
    std::memcpy(rec + RTU_BVH_INSTANCE_ID_OFF, &i, 4);
    std::memcpy(rec + RTU_BVH_INSTANCE_CULL_OFF, &cull, 4);
    vortex::raytrace::set_instance_blas(rec, in[i].blas);
  }
  return s;
}

int main(int argc, char* argv[]) {
  using namespace vortex::raytrace;
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  // BLAS A: tile (x, y) of a 2x2 grid at z=0 is triangles x+2y (lower-left)
  // and 4+x+2y (upper-right).
  std::vector<host_tri_t> tris_a;
  for (uint32_t half = 0; half < 2; ++half) {
    for (uint32_t k = 0; k < 4; ++k) {
      const float x = float(k % 2), y = float(k / 2);
      host_tri_t t = {};
      if (half == 0) {
        const float v[9] = { x, y, 0, x + 1, y, 0, x, y + 1, 0 };
        std::memcpy(t.v0, v, 12); std::memcpy(t.v1, v + 3, 12); std::memcpy(t.v2, v + 6, 12);
      } else {
        const float v[9] = { x + 1, y, 0, x + 1, y + 1, 0, x, y + 1, 0 };
        std::memcpy(t.v0, v, 12); std::memcpy(t.v1, v + 3, 12); std::memcpy(t.v2, v + 6, 12);
      }
      t.flags = RTU_BVH_FLAG_OPAQUE;
      tris_a.push_back(t);
    }
  }
  host_tri_t tri_b = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, RTU_BVH_FLAG_OPAQUE };

  std::vector<uint8_t> img_a, img_b;
  uint64_t root = 0;
  if (!build_bvh_scene<4>({ tris_a.data(), (uint32_t)tris_a.size(), 0 }, img_a, root) ||
      !build_bvh_scene<4>({ &tri_b, 1, 1 }, img_b, root)) {
    std::cout << "build_bvh_scene failed" << std::endl;
    cleanup();
    return 1;
  }
  uint64_t blas_a = upload(img_a);
  // The uploads read their bytes when the queue runs them.
  const std::vector<uint8_t> gap(64 * 1024, 0);
  upload(gap);
  const uint64_t blas_b = upload(img_b);

  uint64_t isa_flags = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if (VX_ISA_ARCH(isa_flags) == 64) {
    vx_buffer_h high = nullptr, alias = nullptr;
    RT_CHECK(vx_buffer_reserve(device, HIGH_BLAS_ADDR, (uint32_t)img_a.size(), VX_MEM_READ, &high));
    buffers.push_back(high);
    RT_CHECK(vx_enqueue_write(queue, high, 0, img_a.data(), (uint32_t)img_a.size(),
                              0, nullptr, nullptr));
    RT_CHECK(vx_buffer_reserve(device, ALIAS_BLAS_ADDR, (uint32_t)img_b.size(), VX_MEM_READ, &alias));
    buffers.push_back(alias);
    RT_CHECK(vx_enqueue_write(queue, alias, 0, img_b.data(), (uint32_t)img_b.size(),
                              0, nullptr, nullptr));
    blas_a = HIGH_BLAS_ADDR;
  }

  const inst_t t1[3] = { { blas_a, 0.f, 5.f, 0x100 }, { blas_b, 10.f, 3.f, 0x101 },
                         { blas_a, 20.f, 7.f, 0x102 } };
  const inst_t t2[2] = { { blas_b, 0.f, 2.f, 0x200 }, { blas_a, 10.f, 4.f, 0x201 } };
  const std::vector<uint8_t> tlas1 = make_tlas(t1, 3), tlas2 = make_tlas(t2, 2);
  kernel_arg.tlas_addr[0] = upload(tlas1);
  kernel_arg.tlas_addr[1] = upload(tlas2);

  struct expect_t { float x, y; uint32_t tlas, status; float t; uint32_t inst, custom, prim; };
  const expect_t exp[NUM_RAYS] = {
    {  0.25f, 0.25f, 0, VX_RT_STS_DONE_HIT,  5.f, 0, 0x100, 0 },
    {  1.25f, 1.25f, 0, VX_RT_STS_DONE_HIT,  5.f, 0, 0x100, 3 },
    { 10.25f, 0.25f, 0, VX_RT_STS_DONE_HIT,  3.f, 1, 0x101, 0 },
    { 21.25f, 0.25f, 0, VX_RT_STS_DONE_HIT,  7.f, 2, 0x102, 1 },
    {  0.25f, 0.25f, 1, VX_RT_STS_DONE_HIT,  2.f, 0, 0x200, 0 },
    { 10.25f, 1.25f, 1, VX_RT_STS_DONE_HIT,  4.f, 1, 0x201, 2 },
    { 21.25f, 0.25f, 1, VX_RT_STS_DONE_MISS, 0.f, 0, 0,     0 },
    {  5.f,   5.f,   0, VX_RT_STS_DONE_MISS, 0.f, 0, 0,     0 },
  };
  for (uint32_t i = 0; i < NUM_RAYS; ++i) {
    ray_desc_t& r = kernel_arg.rays[i];
    r.origin[0] = exp[i].x; r.origin[1] = exp[i].y; r.origin[2] = 0.f;
    r.dir[0] = 0.f; r.dir[1] = 0.f; r.dir[2] = 1.f;
    r.tlas = exp[i].tlas;
  }

  vx_buffer_h res_buffer = nullptr;
  const uint32_t res_size = NUM_RAYS * sizeof(rtu_result_t);
  RT_CHECK(vx_buffer_create(device, res_size, VX_MEM_WRITE, &res_buffer));
  buffers.push_back(res_buffer);
  RT_CHECK(vx_buffer_address(res_buffer, &kernel_arg.results_addr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &kernel_arg;
  li.args_size    = sizeof(kernel_arg);
  li.ndim         = 1;
  li.grid_dim[0]  = NUM_RAYS / block_size;
  li.block_dim[0] = block_size;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));

  rtu_result_t res[NUM_RAYS] = {};
  RT_CHECK(vx_enqueue_read(queue, res, res_buffer, 0, res_size, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  vx_device_dump_perf(device, stdout);

  int errors = 0;
  for (uint32_t i = 0; i < NUM_RAYS; ++i) {
    const expect_t& e = exp[i];
    bool ok = res[i].status == e.status;
    if (ok && e.status == VX_RT_STS_DONE_HIT) {
      ok = std::fabs(res[i].hit_t - e.t) < 1e-4f && res[i].instance_id == e.inst
        && res[i].instance_custom == e.custom && res[i].prim == e.prim;
    }
    if (!ok) {
      std::cout << "ray " << i << ": status=" << res[i].status << " t=" << res[i].hit_t
                << " inst=" << res[i].instance_id << " custom=0x" << std::hex
                << res[i].instance_custom << std::dec << " prim=" << res[i].prim
                << " (expected status=" << e.status << " t=" << e.t << " inst=" << e.inst
                << " custom=0x" << std::hex << e.custom << std::dec << " prim=" << e.prim
                << ")" << std::endl;
      ++errors;
    }
  }

  cleanup();
  if (errors != 0) {
    std::cout << "FAILED with " << errors << " errors" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
