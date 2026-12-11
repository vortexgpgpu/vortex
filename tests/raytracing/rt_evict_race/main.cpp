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
// Lazy-eviction races — host driver. Several traces per warp in candidate
// loops, more open traces than the core has slots: parked candidates are
// evicted and brought back for their CONTINUEs while those CONTINUEs land at
// every point of the eviction.

#include <iostream>
#include <unistd.h>
#include <string.h>
#include <vector>
#include <cmath>
#include <cstring>

#include <vortex2.h>
#include <raytrace.h>   // wrap_flat_scene
#include <VX_types.h>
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
uint32_t num_groups  = 1;    // warps per hardware warp of the device
uint32_t traces      = 2;
uint32_t iters       = 2;
uint32_t spread      = 16;
uint32_t step        = 3;
uint32_t late        = 200;
bool     check_ctrs  = false;

vx_device_h device       = nullptr;
vx_buffer_h scene_buffer = nullptr;
vx_buffer_h res_buffer   = nullptr;
vx_queue_h  queue        = nullptr;
vx_module_h module_      = nullptr;
vx_kernel_h kernel       = nullptr;
kernel_arg_t kernel_arg  = {};

static void show_usage() {
  std::cout << "Lazy-eviction races: several traces per warp in candidate loops." << std::endl;
  std::cout << "Usage: [-k kernel] [-g groups] [-t traces] [-i iters] [-s spread] [-w step] [-l late] [-c] [-h]" << std::endl;
  std::cout << "  -g n  warps launched per hardware warp (default 1)" << std::endl;
  std::cout << "  -t n  open traces per warp, 1.." << RACE_MAX_TRACES << " (default 2)" << std::endl;
  std::cout << "  -i n  rounds of them per warp (default 2)" << std::endl;
  std::cout << "  -s n  CONTINUE delays cycle through n steps, 0 = none (default 16)" << std::endl;
  std::cout << "  -w n  spin iterations per delay step (default 3)" << std::endl;
  std::cout << "  -l n  with one trace, spin iterations before an opaque trace's WAIT (default 200)" << std::endl;
  std::cout << "  -c    require the RTU counters to show traces evicted and restored" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:g:t:i:s:w:l:ch")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'g': num_groups  = atoi(optarg); break;
    case 't': traces      = atoi(optarg); break;
    case 'i': iters       = atoi(optarg); break;
    case 's': spread      = atoi(optarg); break;
    case 'w': step        = atoi(optarg); break;
    case 'l': late        = atoi(optarg); break;
    case 'c': check_ctrs  = true; break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
  if (traces < 1 || traces > RACE_MAX_TRACES || iters < 1 || num_groups < 1) {
    show_usage();
    exit(-1);
  }
}

void cleanup() {
  if (device) {
    if (scene_buffer) vx_buffer_release(scene_buffer);
    if (res_buffer)   vx_buffer_release(res_buffer);
    if (kernel)       vx_kernel_release(kernel);
    if (module_)      vx_module_release(module_);
    if (queue)        vx_queue_release(queue);
    vx_device_release(device);
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  // Flat scene: RACE_NUM_TRIS non-opaque triangles across the ray, the far
  // one first, so every one is a candidate whatever the lane accepted before.
  uint32_t scene_bytes_sz = RTU_SCENE_HDR_BYTES + RACE_NUM_TRIS * RTU_TRI_STRIDE_BYTES;
  std::vector<uint8_t> scene_bytes(scene_bytes_sz, 0);
  reinterpret_cast<uint32_t*>(scene_bytes.data())[0] = RACE_NUM_TRIS;
  for (uint32_t p = 0; p < RACE_NUM_TRIS; ++p) {
    uint8_t* tri = scene_bytes.data() + RTU_SCENE_HDR_BYTES + p * RTU_TRI_STRIDE_BYTES;
    float* v = reinterpret_cast<float*>(tri);
    float z = race_tri_z(p);
    v[0] = 0.f; v[1] = 0.f; v[2] = z;
    v[3] = 1.f; v[4] = 0.f; v[5] = z;
    v[6] = 0.f; v[7] = 1.f; v[8] = z;
    *reinterpret_cast<uint32_t*>(tri + RTU_TRI_FLAGS_OFFSET) = 0;   // not opaque
  }
  vortex::raytrace::wrap_flat_scene(scene_bytes);
  scene_bytes_sz = (uint32_t)scene_bytes.size();
  RT_CHECK(vx_buffer_create(device, scene_bytes_sz, VX_MEM_READ, &scene_buffer));
  RT_CHECK(vx_buffer_address(scene_buffer, &kernel_arg.scene_addr));

  uint64_t nt = 0, nw = 0, nc = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &nt));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &nw));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &nc));
  uint32_t num_warps = uint32_t(nc * nw) * num_groups;
  uint32_t num_lanes = num_warps * uint32_t(nt);
  uint32_t num_res   = num_lanes * iters * traces;
  uint32_t res_size  = num_res * sizeof(race_result_t);
  RT_CHECK(vx_buffer_create(device, res_size, VX_MEM_WRITE, &res_buffer));
  RT_CHECK(vx_buffer_address(res_buffer, &kernel_arg.results_addr));

  kernel_arg.traces = traces;
  kernel_arg.iters  = iters;
  kernel_arg.spread = spread;
  kernel_arg.step   = step;
  kernel_arg.late   = late;

  std::cout << "warps=" << num_warps << ", lanes=" << num_lanes << ", traces=" << traces
            << ", iters=" << iters << ", spread=" << spread << "x" << step << std::endl;

  RT_CHECK(vx_enqueue_write(queue, scene_buffer, 0, scene_bytes.data(),
                            scene_bytes_sz, 0, nullptr, nullptr));
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::cout << "launch kernel" << std::endl;
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = num_warps;
    li.block_dim[0] = uint32_t(nt);
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::vector<race_result_t> results(num_res);
  RT_CHECK(vx_enqueue_read(queue, results.data(), res_buffer, 0, res_size,
                           1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  // Oracle: the nearest triangle the lane accepted (the highest prim, since
  // the far one comes first), or a miss if it accepted none.
  int errors = 0;
  uint64_t cands = 0;
  for (uint32_t gid = 0; gid < num_lanes; ++gid) {
    for (uint32_t it = 0; it < iters; ++it) {
      for (uint32_t k = 0; k < traces; ++k) {
        const race_result_t& r = results[(gid * iters + it) * traces + k];
        int32_t exp_prim = -1;
        for (uint32_t p = 0; p < RACE_NUM_TRIS; ++p) {
          if (race_accepts(p, gid, it, k)) exp_prim = int32_t(p);
        }
        bool ok;
        if (exp_prim < 0) {
          ok = (r.status == VX_RT_STS_DONE_MISS);
        } else {
          ok = (r.status == VX_RT_STS_DONE_HIT)
            && (r.primitive_id == uint32_t(exp_prim))
            && (std::fabs(r.hit_t - race_tri_z(uint32_t(exp_prim))) < 1e-4f);
        }
        // one open trace: an opaque one before it hits the near triangle
        if (traces == 1) {
          ok = ok && (r.pre_status == VX_RT_STS_DONE_HIT)
                  && (r.pre_prim == RACE_NUM_TRIS - 1);
        }
        cands += r.cands;
        if (!ok) {
          if (errors < 16) {
            std::cout << "lane " << gid << " round " << it << " trace " << k
                      << ": status=" << r.status << " prim=" << r.primitive_id
                      << " t=" << r.hit_t << " cands=" << r.cands
                      << " pre=" << r.pre_status << "/" << r.pre_prim
                      << " (expected prim " << exp_prim << ")" << std::endl;
          }
          ++errors;
        }
      }
    }
  }
  std::cout << "candidates answered=" << cands << std::endl;

  uint64_t evictions = 0, restores = 0;
  if (vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_EVICTS, 0, &evictions) == 0
   && vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_RESTORES, 0, &restores) == 0) {
    std::cout << "rtu evictions=" << evictions << ", restores=" << restores << std::endl;
  }
  if (check_ctrs && (evictions == 0 || restores == 0)) {
    std::cout << "expected traces evicted and restored" << std::endl;
    ++errors;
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
