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
// RTU box pruning against the held candidate -- host driver.
//
// The dEQP-VK.ray_query.stress geometry, scaled down: N non-opaque triangles
// stacked along +z, one per unit of z, each rotated a third of a turn from the
// one below, so triangles i, i+3, i+6, ... share a footprint. Ray i starts
// just below triangle i, through its centroid, toward +z with an unbounded
// tmax: it meets its own triangle first, then every third triangle above it.
//
// Every candidate is handed to the any-hit loop. A walk offers candidates in
// ascending (t, key) order, so the first one -- the ray's own triangle -- is
// held while the walk looks for anything nearer; the boxes past it hold
// nothing nearer and are pruned.
//
//   default  the loop accepts: each ray hits its own triangle at t = 0.1.
//            -b <max> also bounds the RTU's box tests per ray: a walker that
//            visits every box the ray enters, up to tmax, before offering its
//            first candidate does work that grows with the stack's height.
//   -i       the loop ignores the ray's own triangle: the ray must go on to the
//            next triangle with its footprint, three units up (t = 3.1), or
//            miss at the top of the stack. A walker that, after the ignore,
//            still bounds its boxes by the ignored candidate never sees it.
//   -p       with -i: every triangle in an odd row of three (j / 3 odd) is
//            opaque. A ray whose own triangle is opaque commits it with no
//            callback; one whose own triangle is not must, once it is ignored,
//            commit the opaque one three units up -- the hit its first walk
//            pruned while it held the candidate.
//   -d       every triangle has a coplanar twin in a leaf of its own, and the
//            loop ignores every candidate: each ray must be offered both of
//            every pair with its footprint (equal t, the key breaks the tie),
//            then miss. A bound that drops a box entered at the held
//            candidate's own t loses a twin.
//   -o <off> the whole scene and the rays moved by <off> on every axis, so the
//            box tests round origin - ro at that magnitude.

#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>
#include <cmath>
#include <cstring>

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
uint32_t num_tris   = 96;
uint32_t num_rays   = 32;
bool     ignore_own = false;
bool     opaque_rows = false;
bool     twins      = false;
float    offset     = 0.f;
uint32_t box_bound  = 0;      // max box tests per ray; 0 = unchecked

vx_device_h device       = nullptr;
vx_buffer_h scene_buffer = nullptr;
vx_buffer_h rays_buffer  = nullptr;
vx_buffer_h res_buffer   = nullptr;
vx_queue_h  queue        = nullptr;
vx_module_h module_      = nullptr;
vx_kernel_h kernel       = nullptr;
kernel_arg_t kernel_arg  = {};

void cleanup() {
  if (device) {
    if (scene_buffer) vx_buffer_release(scene_buffer);
    if (rays_buffer)  vx_buffer_release(rays_buffer);
    if (res_buffer)   vx_buffer_release(res_buffer);
    if (kernel)       vx_kernel_release(kernel);
    if (module_)      vx_module_release(module_);
    if (queue)        vx_queue_release(queue);
    vx_device_release(device);
    device = nullptr;
  }
}

static void show_usage() {
  std::cout << "Usage: [-k kernel] [-t tris] [-r rays] [-i [-p]] [-d] [-o offset]"
               " [-b max_box_tests_per_ray] [-h]" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:t:r:ipdo:b:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 't': num_tris = atoi(optarg); break;
    case 'r': num_rays = atoi(optarg); break;
    case 'i': ignore_own = true; break;
    case 'p': opaque_rows = true; break;
    case 'd': twins = true; break;
    case 'o': offset = (float)atof(optarg); break;
    case 'b': box_bound = atoi(optarg); break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
  if (num_rays > num_tris) num_rays = num_tris;
  if ((opaque_rows && !ignore_own) || (twins && ignore_own)) {
    show_usage();
    exit(-1);
  }
}

static bool row_opaque(uint32_t j) {
  return opaque_rows && ((j / 3) & 1u);
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  // The stack (vktRayQueryStressTests geometry): triangle i at z = i, a fan
  // blade about the z axis rotated 120 degrees per step. Twins follow the
  // stack, triangle N + i the same as triangle i.
  const uint32_t N = num_tris;
  std::vector<vortex::raytrace::host_tri_t> tris(twins ? 2 * N : N);
  std::vector<float> rays(num_rays * 8);
  {
    const float alfa = 2.0f * 3.14159265358979f / 3.0f;
    const float ca = std::cos(alfa), sa = std::sin(alfa);
    const float t2 = std::fabs(std::tan(alfa / 2.0f));
    float p1x = t2, p1y = 1.0f, p2x = -t2, p2y = 1.0f;
    for (uint32_t i = 0; i < N; ++i) {
      float x = p1x * ca - p1y * sa, y = p1x * sa + p1y * ca; p1x = x; p1y = y;
      x = p2x * ca - p2y * sa; y = p2x * sa + p2y * ca; p2x = x; p2y = y;
      const float z = (float)i + offset;
      vortex::raytrace::host_tri_t& t = tris[i];
      t.v0[0] = offset;       t.v0[1] = offset;       t.v0[2] = z;
      t.v1[0] = p1x + offset; t.v1[1] = p1y + offset; t.v1[2] = z;
      t.v2[0] = p2x + offset; t.v2[1] = p2y + offset; t.v2[2] = z;
      t.flags = row_opaque(i) ? RTU_BVH_FLAG_OPAQUE : 0u;
      if (twins) {
        tris[N + i] = t;
      }
      if (i < num_rays) {
        float* r = &rays[i * 8];
        r[0] = (p1x + p2x) / 3.f + offset; r[1] = (p1y + p2y) / 3.f + offset;
        r[2] = z - 0.1f;
        r[3] = 0.f; r[4] = 0.f; r[5] = 1.f;
        r[6] = 0.f; r[7] = 1e7f;
      }
    }
  }

  vortex::raytrace::host_bvh_t src = { tris.data(), (uint32_t)tris.size(),
                                       /*geometry_index*/ 0 };
  std::vector<uint8_t> scene;
  uint64_t root_offset = 0;
  if (!vortex::raytrace::build_bvh_scene<4>(src, scene, root_offset)) {
    std::cout << "build_bvh_scene failed" << std::endl;
    cleanup();
    return 1;
  }

  RT_CHECK(vx_buffer_create(device, (uint32_t)scene.size(), VX_MEM_READ, &scene_buffer));
  RT_CHECK(vx_buffer_address(scene_buffer, &kernel_arg.scene_addr));
  RT_CHECK(vx_buffer_create(device, (uint32_t)(rays.size() * sizeof(float)),
                            VX_MEM_READ, &rays_buffer));
  RT_CHECK(vx_buffer_address(rays_buffer, &kernel_arg.rays_addr));
  RT_CHECK(vx_buffer_create(device, (uint32_t)(num_rays * sizeof(rtu_result_t)),
                            VX_MEM_WRITE, &res_buffer));
  RT_CHECK(vx_buffer_address(res_buffer, &kernel_arg.results_addr));
  kernel_arg.num_rays = num_rays;
  kernel_arg.mode = twins ? RT_PRUNE_IGNORE_ALL
                  : (ignore_own ? RT_PRUNE_IGNORE_OWN : RT_PRUNE_ACCEPT_ALL);

  vortex::raytrace::config_t cfg;
  cfg.scene_kind    = RTU_SCENE_KIND_BVH4;
  cfg.bvh_width     = 4;
  cfg.cull_defaults = 0xff;
  RT_CHECK(vortex::raytrace::program(device, cfg));

  RT_CHECK(vx_enqueue_write(queue, scene_buffer, 0, scene.data(),
                            (uint32_t)scene.size(), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, rays_buffer, 0, rays.data(),
                            (uint32_t)(rays.size() * sizeof(float)), 0, nullptr, nullptr));
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  uint64_t box0 = 0, rays0 = 0;
  RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_BOX_TESTS, 0, &box0));
  RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_RAYS, 0, &rays0));

  std::cout << N << " stacked triangles" << (twins ? " with twins" : "")
            << ", " << num_rays << " rays"
            << (ignore_own ? ", own triangle ignored" : "")
            << (opaque_rows ? ", odd rows opaque" : "")
            << (twins ? ", every candidate ignored" : "")
            << ", offset " << offset << std::endl;
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = num_rays;
    li.block_dim[0] = 1;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }
  std::vector<rtu_result_t> results(num_rays);
  RT_CHECK(vx_enqueue_read(queue, results.data(), res_buffer, 0,
                           (uint32_t)(num_rays * sizeof(rtu_result_t)),
                           1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  for (uint32_t i = 0; i < num_rays; ++i) {
    const rtu_result_t& r = results[i];
    // Triangles with ray i's footprint above it: i, i+3, ... below N.
    const uint32_t footprint = (N - i + 2) / 3;
    uint32_t exp_prim = i;
    float    exp_t    = 0.1f;
    bool     exp_hit  = true;
    uint32_t exp_cbs  = 1;
    if (twins) {
      exp_hit = false;
      exp_cbs = 2 * footprint;
    } else if (ignore_own && row_opaque(i)) {
      exp_cbs = 0;
    } else if (ignore_own) {
      exp_prim = i + 3;
      exp_t    = 3.1f;
      exp_hit  = exp_prim < N;
      exp_cbs  = (exp_hit && row_opaque(exp_prim)) ? 1u : (exp_hit ? 2u : 1u);
    }
    bool ok = exp_hit ? (r.status == VX_RT_STS_DONE_HIT && r.primitive_id == exp_prim
                         && std::fabs(r.hit_t - exp_t) < 1e-3f)
                      : (r.status == VX_RT_STS_DONE_MISS);
    ok = ok && (r.callbacks == exp_cbs);
    if (!ok) {
      if (errors < 8)
        std::cout << "ray " << i << ": status=" << r.status << " prim=" << r.primitive_id
                  << " t=" << r.hit_t << " callbacks=" << r.callbacks << " (expected "
                  << (exp_hit ? "hit prim " + std::to_string(exp_prim) : std::string("miss"))
                  << " t=" << exp_t << ", " << exp_cbs << " callbacks)" << std::endl;
      ++errors;
    }
  }

  uint64_t box1 = 0, rays1 = 0;
  RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_BOX_TESTS, 0, &box1));
  RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_RAYS, 0, &rays1));
  const uint64_t boxes = box1 - box0;
  const double per_ray = (double)boxes / (double)num_rays;
  std::cout << "rtu box tests=" << boxes << " (" << per_ray << " per ray), rays traced="
            << (rays1 - rays0) << std::endl;
  if (box_bound != 0) {
    // the bound means nothing on counters that do not count (a build without
    // PERF_ENABLE reads zeros)
    if (rays1 - rays0 != num_rays || boxes == 0) {
      std::cout << "rtu counters not live: " << (rays1 - rays0) << " rays, " << boxes
                << " box tests" << std::endl;
      ++errors;
    } else if (per_ray > (double)box_bound) {
      std::cout << "box tests per ray " << per_ray << " exceed the bound " << box_bound
                << std::endl;
      ++errors;
    }
  }

  vx_device_dump_perf(device, stdout);
  cleanup();

  if (errors != 0) {
    std::cout << "FAILED with " << errors << " errors" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
