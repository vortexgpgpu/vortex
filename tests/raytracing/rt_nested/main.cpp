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
// Nested and interleaved traces — host driver and CPU oracle (see common.h).

#include <iostream>
#include <unistd.h>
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
uint32_t num_warps = 0;   // 0 = every warp of the core
bool check_ctrs = false;  // the RTU counters must show the path taken
bool no_evict = false;    // every trace must find a slot without an eviction
uint32_t delay = 1000;

vx_device_h device     = nullptr;
vx_buffer_h scene_buf  = nullptr;
vx_buffer_h res_buf    = nullptr;
vx_queue_h  queue      = nullptr;
vx_module_h module_    = nullptr;
vx_kernel_h kernel     = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "RTU nested and interleaved traces test." << std::endl;
  std::cout << "Usage: [-k kernel] [-w warps] [-d delay] [-c] [-n] [-h]" << std::endl;
  std::cout << "  -c  require a record written again for a later WAIT" << std::endl;
  std::cout << "  -n  require no eviction: a warp's nested and second traces take" << std::endl;
  std::cout << "      slots of their own (one warp over two or more slots per core)" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "w:d:k:cnh")) != -1) {
    switch (c) {
    case 'w': num_warps = atoi(optarg); break;
    case 'd': delay = atoi(optarg); break;
    case 'k': kernel_file = optarg; break;
    case 'c': check_ctrs = true; break;
    case 'n': no_evict = true; break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (scene_buf) vx_buffer_release(scene_buf);
    if (res_buf)   vx_buffer_release(res_buf);
    if (kernel)    vx_kernel_release(kernel);
    if (module_)   vx_module_release(module_);
    if (queue)     vx_queue_release(queue);
    vx_device_release(device);
  }
}

// One flat triangle-list scene: triangles in z planes at the given depths.
static void put_scene(uint8_t* base, const std::vector<float>& zs, uint32_t flags) {
  uint32_t* hdr = reinterpret_cast<uint32_t*>(base);
  hdr[0] = uint32_t(zs.size());
  for (uint32_t i = 0; i < zs.size(); ++i) {
    uint8_t* rec = base + RTU_SCENE_HDR_BYTES + i * RTU_TRI_STRIDE_BYTES;
    float* v = reinterpret_cast<float*>(rec);
    v[0] = 0.f; v[1] = 0.f; v[2] = zs[i];
    v[3] = 1.f; v[4] = 0.f; v[5] = zs[i];
    v[6] = 0.f; v[7] = 1.f; v[8] = zs[i];
    *reinterpret_cast<uint32_t*>(rec + RTU_TRI_FLAGS_OFFSET) = flags;
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_threads = 0, warps_per_core = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &warps_per_core));
  if (num_warps == 0) num_warps = uint32_t(warps_per_core);
  const uint32_t nt = uint32_t(num_threads);
  const uint32_t num_lanes = num_warps * nt;
  if (num_lanes > RT_NESTED_MAX_LANES) {
    std::cout << "Error: at most " << RT_NESTED_MAX_LANES << " lanes" << std::endl;
    cleanup();
    return -1;
  }

  // four 256-B scenes: outer (two non-opaque candidates), inner (the opaque
  // occluder), and the interleaved pair's targets
  constexpr uint32_t kStride = 256;
  std::vector<uint8_t> bytes(4 * kStride, 0);
  auto put = [&](uint32_t i, const std::vector<float>& zs, uint32_t flags) {
    std::vector<uint8_t> scene(128, 0);
    put_scene(scene.data(), zs, flags);
    vortex::raytrace::wrap_flat_scene(scene);
    std::memcpy(bytes.data() + i * kStride, scene.data(), scene.size());
  };
  put(0, {RT_NESTED_CAND0_Z, RT_NESTED_CAND1_Z}, 0);
  put(1, {RT_NESTED_OCCL_Z}, RTU_TRI_FLAG_OPAQUE);
  put(2, {RT_NESTED_A_Z}, RTU_TRI_FLAG_OPAQUE);
  put(3, {RT_NESTED_B_Z}, RTU_TRI_FLAG_OPAQUE);
  RT_CHECK(vx_buffer_create(device, bytes.size(), VX_MEM_READ, &scene_buf));
  uint64_t base = 0;
  RT_CHECK(vx_buffer_address(scene_buf, &base));
  RT_CHECK(vx_enqueue_write(queue, scene_buf, 0, bytes.data(), bytes.size(), 0, nullptr, nullptr));
  kernel_arg.outer_scene = base + 0 * kStride;
  kernel_arg.inner_scene = base + 1 * kStride;
  kernel_arg.a_scene     = base + 2 * kStride;
  kernel_arg.b_scene     = base + 3 * kStride;

  uint32_t res_size = num_lanes * sizeof(rt_nested_result_t);
  RT_CHECK(vx_buffer_create(device, res_size, VX_MEM_WRITE, &res_buf));
  RT_CHECK(vx_buffer_address(res_buf, &kernel_arg.results_addr));

  kernel_arg.num_lanes        = num_lanes;
  kernel_arg.delay            = delay;
  kernel_arg.ray_origin[0]    = 0.25f;
  kernel_arg.ray_origin[1]    = 0.25f;
  kernel_arg.ray_origin[2]    = 0.0f;
  kernel_arg.ray_direction[0] = 0.0f;
  kernel_arg.ray_direction[1] = 0.0f;
  kernel_arg.ray_direction[2] = 1.0f;
  kernel_arg.tmin             = 0.001f;
  kernel_arg.tmax             = 100.f;

  std::cout << "warps=" << num_warps << ", threads=" << nt << ", delay=" << delay << std::endl;

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = num_warps;   // one block per warp
    li.block_dim[0] = nt;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }
  std::vector<rt_nested_result_t> results(num_lanes);
  RT_CHECK(vx_enqueue_read(queue, results.data(), res_buf, 0, res_size,
                           1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  for (uint32_t l = 0; l < num_lanes; ++l) {
    const auto& got = results[l];
    // the oracle: a candidate is accepted when the occluder lies within the
    // lane's reach of it; candidates come back nearest first
    float reach = (l % 3 == 0) ? 0.5f : ((l % 3 == 1) ? 1.f : 2.f);
    uint32_t exp_status = VX_RT_STS_DONE_MISS, exp_ahs = 0, exp_inner = 0;
    float exp_t = kernel_arg.tmax;
    for (float z : {RT_NESTED_CAND0_Z, RT_NESTED_CAND1_Z}) {
      ++exp_ahs;
      if (z * reach >= RT_NESTED_OCCL_Z) {
        ++exp_inner;
        exp_status = VX_RT_STS_DONE_HIT;
        exp_t = z;
        break;
      }
    }
    bool ok = got.status == exp_status && std::fabs(got.hit_t - exp_t) < 1e-4f
           && got.ahs == exp_ahs && got.inner_hits == exp_inner
           && got.a_status == VX_RT_STS_DONE_HIT && std::fabs(got.a_t - RT_NESTED_A_Z) < 1e-4f
           && got.b_status == VX_RT_STS_DONE_HIT && std::fabs(got.b_t - RT_NESTED_B_Z) < 1e-4f;
    if (!ok) {
      std::cout << "lane " << l << ": got status=" << got.status << " t=" << got.hit_t
                << " ahs=" << got.ahs << " inner=" << got.inner_hits
                << " A=(" << got.a_status << ", " << got.a_t << ")"
                << " B=(" << got.b_status << ", " << got.b_t << ")"
                << "; expected status=" << exp_status << " t=" << exp_t
                << " ahs=" << exp_ahs << " inner=" << exp_inner
                << " A=(0, " << RT_NESTED_A_Z << ") B=(0, " << RT_NESTED_B_Z << ")" << std::endl;
      ++errors;
    }
  }

  // A nested trace's record overwrites its outer trace's in the window, so the
  // outer one is written again.
  if (check_ctrs) {
    uint64_t refetches = 0, evictions = 0;
    RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_REFETCHES, 0, &refetches));
    RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_EVICTS, 0, &evictions));
    std::cout << "rtu refetches=" << refetches << ", evictions=" << evictions << std::endl;
    if (refetches == 0) {
      ++errors;
    }
  }

  // With a second slot per core and a single warp, the reservation rule admits
  // the warp's nested trace (its outer one parked in the first slot) and its
  // second open trace into the other slot: nothing is evicted. One slot per
  // core evicts for each (and four warps over two slots evict as often as one
  // slot does: a warp holding no slot is admitted only onto both, so every
  // parked trace is evicted for another warp's before its own nested one).
  if (no_evict) {
    uint64_t evictions = 0;
    RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_EVICTS, 0, &evictions));
    std::cout << "rtu evictions=" << evictions << " (none expected)" << std::endl;
    if (evictions != 0) {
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
