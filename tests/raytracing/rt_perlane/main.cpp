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
// Per-lane ray configuration — host driver and CPU oracle (see common.h).

#include <iostream>
#include <unistd.h>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

#include <vortex2.h>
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
uint32_t num_warps = 4;
bool     check_ctrs = false;   // -c: require per-lane traces evicted and restored
bool uniform = false;

vx_device_h device     = nullptr;
vx_buffer_h scene_buf  = nullptr;
vx_buffer_h high_buf   = nullptr;   // 64-bit device: scene 0, above 4 GiB
vx_buffer_h alias_buf  = nullptr;   // ... and scene 1 again at its 32-bit alias
vx_buffer_h cfg_buf    = nullptr;
vx_buffer_h res_buf    = nullptr;
vx_queue_h  queue      = nullptr;
vx_module_h module_    = nullptr;
vx_kernel_h kernel     = nullptr;
kernel_arg_t kernel_arg = {};

// Instance depths and masks of the two TLASes, far instance first.
static const float    kInstZ[RT_PL_NUM_SCENES][RT_PL_NUM_INSTANCES]    = {{10.f, 5.f}, {8.f, 3.f}};
static const uint32_t kInstMask[RT_PL_NUM_SCENES][RT_PL_NUM_INSTANCES] = {{0x01, 0x03}, {0x02, 0x04}};

static const rt_pl_cfg_t kCfgs[] = {
  {0, VX_RT_FLAG_OPAQUE,                                          0xff, 0},
  {1, VX_RT_FLAG_OPAQUE,                                          0xff, 0},
  {0, VX_RT_FLAG_OPAQUE | VX_RT_FLAG_TERMINATE_ON_FIRST_HIT,      0xff, 0},
  {1, VX_RT_FLAG_OPAQUE,                                          0x02, 0},
  {0, 0,                                                          0xff, 0},
  {1, 0,                                                          0xff, RT_PL_IGNORE_FIRST},
  {0, VX_RT_FLAG_SKIP_TRIANGLES | VX_RT_FLAG_ENABLE_MISS,         0xff, 0},
  {1, VX_RT_FLAG_OPAQUE | VX_RT_FLAG_ENABLE_CHS,                  0x04, 0},
  {0, VX_RT_FLAG_OPAQUE,                                          0x02, 0},
  {1, VX_RT_FLAG_OPAQUE | VX_RT_FLAG_ENABLE_MISS,                 0x01, 0},
  {0, VX_RT_FLAG_ENABLE_CHS,                                      0x01, 0},
  {1, VX_RT_FLAG_OPAQUE | VX_RT_FLAG_TERMINATE_ON_FIRST_HIT | VX_RT_FLAG_ENABLE_CHS, 0xff, 0},
  {0, 0,                                                          0x03, RT_PL_IGNORE_FIRST},
  {1, VX_RT_FLAG_TERMINATE_ON_FIRST_HIT,                          0x06, 0},
  {0, VX_RT_FLAG_OPAQUE | VX_RT_FLAG_ENABLE_CHS | VX_RT_FLAG_SKIP_CLOSEST_HIT, 0xff, 0},
  {1, VX_RT_FLAG_ENABLE_MISS,                                     0x01, 0},
};
static const uint32_t kNumCfgs = sizeof(kCfgs) / sizeof(kCfgs[0]);

// 64-bit device: scene 0's address, and the address it narrows to in 32 bits.
constexpr uint64_t HIGH_SCENE_ADDR  = 0x140000000ull;
constexpr uint64_t ALIAS_SCENE_ADDR = HIGH_SCENE_ADDR & 0xffffffffull;

static void show_usage() {
  std::cout << "RTU per-lane ray configuration test." << std::endl;
  std::cout << "Usage: [-k kernel] [-w warps] [-u] [-c] [-h]" << std::endl;
  std::cout << "  -u  trace with the warp-uniform form (a control that must fail)" << std::endl;
  std::cout << "  -c  require the RTU counters to show traces evicted and restored, so a" << std::endl;
  std::cout << "      restored per-lane trace's config (refilled from staging) is checked" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "w:k:uch")) != -1) {
    switch (c) {
    case 'w': num_warps = atoi(optarg); break;
    case 'k': kernel_file = optarg; break;
    case 'u': uniform = true; break;
    case 'c': check_ctrs = true; break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (scene_buf) vx_buffer_release(scene_buf);
    if (high_buf)  vx_buffer_release(high_buf);
    if (alias_buf) vx_buffer_release(alias_buf);
    if (cfg_buf)   vx_buffer_release(cfg_buf);
    if (res_buf)   vx_buffer_release(res_buf);
    if (kernel)    vx_kernel_release(kernel);
    if (module_)   vx_module_release(module_);
    if (queue)     vx_queue_release(queue);
    vx_device_release(device);
  }
}

static rt_pl_result_t oracle(const rt_pl_cfg_t& c, float tmax) {
  rt_pl_result_t r = {};
  r.ran = 1;
  struct cand_t { uint32_t inst; float t; };
  std::vector<cand_t> vis;
  for (uint32_t i = 0; i < RT_PL_NUM_INSTANCES; ++i) {
    if (kInstMask[c.scene][i] & c.cull) vis.push_back({i, kInstZ[c.scene][i]});
  }
  if (c.flags & VX_RT_FLAG_SKIP_TRIANGLES) vis.clear();
  int32_t hit = -1;
  if (!vis.empty()) {
    if (c.flags & VX_RT_FLAG_OPAQUE) {
      // the walk visits instances in order; TERMINATE_ON_FIRST_HIT keeps the first
      hit = (c.flags & VX_RT_FLAG_TERMINATE_ON_FIRST_HIT) ? 0 : -2;
    } else {
      // any-hit candidates come back nearest first
      std::stable_sort(vis.begin(), vis.end(),
                       [](const cand_t& a, const cand_t& b) { return a.t < b.t; });
      if (c.behaviour & RT_PL_IGNORE_FIRST) {
        r.ahs = std::min<uint32_t>(2, uint32_t(vis.size()));
        hit = (vis.size() >= 2) ? 1 : -1;
      } else {
        r.ahs = 1;
        hit = 0;
      }
    }
    if (hit == -2) {
      hit = 0;
      for (uint32_t i = 1; i < vis.size(); ++i) {
        if (vis[i].t < vis[hit].t) hit = int32_t(i);
      }
    }
  }
  if (hit >= 0) {
    r.status      = VX_RT_STS_DONE_HIT;
    r.hit_t       = vis[hit].t;
    r.instance_id = vis[hit].inst;
    r.chs = ((c.flags & VX_RT_FLAG_ENABLE_CHS) && !(c.flags & VX_RT_FLAG_SKIP_CLOSEST_HIT)) ? 1 : 0;
  } else {
    r.status = VX_RT_STS_DONE_MISS;
    r.hit_t  = tmax;
    r.miss   = (c.flags & VX_RT_FLAG_ENABLE_MISS) ? 1 : 0;
  }
  return r;
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  // The trace depth the driver bounds its shaders by, and a neighbouring cap
  // that must keep its own meaning.
  uint64_t trace_depth = 0, pinned_size = 0, pinned_free = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_RTU_TRACE_DEPTH, &trace_depth));
  RT_CHECK(vx_device_query(device, VX_CAPS_VM_PINNED_SIZE, &pinned_size));
  RT_CHECK(vx_device_query(device, VX_CAPS_VM_PINNED_FREE, &pinned_free));
  if (trace_depth != VX_CFG_RTU_TRACE_DEPTH || pinned_free > pinned_size) {
    std::cout << "FAILED: caps trace_depth=" << trace_depth << " (expected "
              << VX_CFG_RTU_TRACE_DEPTH << "), pinned free=" << pinned_free
              << " of " << pinned_size << std::endl;
    cleanup();
    return 1;
  }

  uint64_t num_threads = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  const uint32_t nt = uint32_t(num_threads);
  const uint32_t num_lanes = num_warps * nt;
  if (nt < 4 || num_lanes > RT_PL_MAX_LANES) {
    std::cout << "Error: needs 4..32 threads per warp and at most "
              << RT_PL_MAX_LANES << " lanes" << std::endl;
    cleanup();
    return -1;
  }

  // Two flat TLASes back to back, each over its own copy of one BLAS: a
  // non-opaque triangle in the object-space z=0 plane, which each instance
  // moves to its own depth.
  constexpr uint32_t kBlasOff  = RTU_SCENE_HDR_BYTES + RT_PL_NUM_INSTANCES * RTU_INSTANCE_STRIDE;
  constexpr uint32_t kSceneSz  = kBlasOff + RTU_SCENE_HDR_BYTES + RTU_TRI_STRIDE_BYTES;
  constexpr uint32_t kSceneStr = (kSceneSz + 63) & ~63u;
  std::vector<uint8_t> bytes(RT_PL_NUM_SCENES * kSceneStr, 0);
  for (uint32_t s = 0; s < RT_PL_NUM_SCENES; ++s) {
    uint8_t* base = bytes.data() + s * kSceneStr;
    uint32_t* hdr = reinterpret_cast<uint32_t*>(base);
    hdr[0] = RT_PL_NUM_INSTANCES;
    hdr[1] = RTU_SCENE_KIND_TLAS;
    for (uint32_t i = 0; i < RT_PL_NUM_INSTANCES; ++i) {
      uint8_t* inst = base + RTU_SCENE_HDR_BYTES + i * RTU_INSTANCE_STRIDE;
      float* xf = reinterpret_cast<float*>(inst);
      xf[0] = 1.f; xf[1] = 0.f; xf[2]  = 0.f; xf[3]  = 0.f;
      xf[4] = 0.f; xf[5] = 1.f; xf[6]  = 0.f; xf[7]  = 0.f;
      xf[8] = 0.f; xf[9] = 0.f; xf[10] = 1.f; xf[11] = -kInstZ[s][i];   // world->object
      uint32_t* tail = reinterpret_cast<uint32_t*>(inst + RTU_INSTANCE_BLAS_OFF_OFF);
      tail[0] = kBlasOff;
      tail[1] = 0xC0DE0000u + i;
      tail[2] = kInstMask[s][i];
    }
    uint32_t* blas = reinterpret_cast<uint32_t*>(base + kBlasOff);
    blas[0] = 1;
    float* tri = reinterpret_cast<float*>(base + kBlasOff + RTU_SCENE_HDR_BYTES);
    tri[0] = 0.f; tri[1] = 0.f; tri[2] = 0.f;
    tri[3] = 1.f; tri[4] = 0.f; tri[5] = 0.f;
    tri[6] = 0.f; tri[7] = 1.f; tri[8] = 0.f;
    uint32_t* tri_flags = reinterpret_cast<uint32_t*>(
        base + kBlasOff + RTU_SCENE_HDR_BYTES + RTU_TRI_FLAGS_OFFSET);
    *tri_flags = 0;   // non-opaque: a lane without OPAQUE sees any-hit candidates
  }
  RT_CHECK(vx_buffer_create(device, bytes.size(), VX_MEM_READ, &scene_buf));
  uint64_t scene_base = 0;
  RT_CHECK(vx_buffer_address(scene_buf, &scene_base));
  for (uint32_t s = 0; s < RT_PL_NUM_SCENES; ++s) {
    kernel_arg.scene_addr[s] = scene_base + s * kSceneStr;
  }
  RT_CHECK(vx_enqueue_write(queue, scene_buf, 0, bytes.data(), bytes.size(), 0, nullptr, nullptr));

  // On a 64-bit device scene 0 moves above 4 GiB, and its 32-bit alias gets a
  // copy of scene 1 (a scene whose instances sit at other depths and masks).
  uint64_t isa_flags = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  const bool high_mem = (VX_ISA_ARCH(isa_flags) == 64);
  if (high_mem) {
    RT_CHECK(vx_buffer_reserve(device, HIGH_SCENE_ADDR, kSceneStr, VX_MEM_READ, &high_buf));
    RT_CHECK(vx_enqueue_write(queue, high_buf, 0, bytes.data(), kSceneStr, 0, nullptr, nullptr));
    RT_CHECK(vx_buffer_reserve(device, ALIAS_SCENE_ADDR, kSceneStr, VX_MEM_READ, &alias_buf));
    RT_CHECK(vx_enqueue_write(queue, alias_buf, 0, bytes.data() + kSceneStr, kSceneStr,
                              0, nullptr, nullptr));
    kernel_arg.scene_addr[0] = HIGH_SCENE_ADDR;
  }

  std::vector<rt_pl_cfg_t> cfgs(num_lanes);
  for (uint32_t l = 0; l < num_lanes; ++l) {
    cfgs[l] = kCfgs[l % kNumCfgs];
  }
  RT_CHECK(vx_buffer_create(device, num_lanes * sizeof(rt_pl_cfg_t), VX_MEM_READ, &cfg_buf));
  RT_CHECK(vx_buffer_address(cfg_buf, &kernel_arg.cfg_addr));
  RT_CHECK(vx_enqueue_write(queue, cfg_buf, 0, cfgs.data(),
                            num_lanes * sizeof(rt_pl_cfg_t), 0, nullptr, nullptr));

  uint32_t res_size = num_lanes * sizeof(rt_pl_result_t);
  std::vector<rt_pl_result_t> results(num_lanes);
  RT_CHECK(vx_buffer_create(device, res_size, VX_MEM_READ_WRITE, &res_buf));
  RT_CHECK(vx_buffer_address(res_buf, &kernel_arg.results_addr));
  RT_CHECK(vx_enqueue_write(queue, res_buf, 0, results.data(), res_size, 0, nullptr, nullptr));

  // Warp 1 without lane 0, warp 2 without the config-gather lanes 1..3, and
  // warp 3 without lane 2.
  uint64_t inactive = 0;
  auto off = [&](uint32_t w, uint32_t lane) {
    uint32_t g = w * nt + lane;
    if (w < num_warps && g < 64) inactive |= (1ull << g);
  };
  off(1, 0);
  off(2, 1); off(2, 2); off(2, 3);
  off(3, 2);

  kernel_arg.num_lanes        = num_lanes;
  kernel_arg.uniform          = uniform ? 1 : 0;
  kernel_arg.inactive         = inactive;
  kernel_arg.ray_origin[0]    = 0.25f;
  kernel_arg.ray_origin[1]    = 0.25f;
  kernel_arg.ray_origin[2]    = 0.0f;
  kernel_arg.ray_direction[0] = 0.0f;
  kernel_arg.ray_direction[1] = 0.0f;
  kernel_arg.ray_direction[2] = 1.0f;
  kernel_arg.tmin             = 0.001f;
  kernel_arg.tmax             = 100.f;

  std::cout << "warps=" << num_warps << ", threads=" << nt
            << ", form=" << (uniform ? "uniform (control)" : "per-lane")
            << ", scene0=0x" << std::hex << kernel_arg.scene_addr[0]
            << ", scene1=0x" << kernel_arg.scene_addr[1] << std::dec << std::endl;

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
  RT_CHECK(vx_enqueue_read(queue, results.data(), res_buf, 0, res_size,
                           1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  for (uint32_t l = 0; l < num_lanes; ++l) {
    const auto& got = results[l];
    if (l < 64 && ((inactive >> l) & 1u)) {
      if (got.ran != 0) {
        std::cout << "lane " << l << ": inactive lane traced" << std::endl;
        ++errors;
      }
      continue;
    }
    rt_pl_result_t exp = oracle(cfgs[l], kernel_arg.tmax);
    bool ok = got.ran == 1
           && got.status == exp.status
           && std::fabs(got.hit_t - exp.hit_t) < 1e-4f
           && (exp.status != VX_RT_STS_DONE_HIT || got.instance_id == exp.instance_id)
           && got.ahs == exp.ahs && got.chs == exp.chs && got.miss == exp.miss;
    if (!ok) {
      std::cout << "lane " << l << " (cfg " << (l % kNumCfgs) << "): got status="
                << got.status << " t=" << got.hit_t << " inst=" << got.instance_id
                << " ahs=" << got.ahs << " chs=" << got.chs << " miss=" << got.miss
                << "; expected status=" << exp.status << " t=" << exp.hit_t
                << " inst=" << exp.instance_id << " ahs=" << exp.ahs
                << " chs=" << exp.chs << " miss=" << exp.miss << std::endl;
      ++errors;
    }
  }

  // The warps' candidates park on the single slot, so traces are evicted and
  // brought back for their CONTINUEs: a restored trace refills each lane's
  // flags, cull mask and scene (on RV64 its high word too) from staging, and
  // the oracle above checks what it then walked.
  uint64_t evictions = 0, restores = 0;
  if (vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_EVICTS, 0, &evictions) == 0
   && vx_device_mpm_query(device, VX_DCR_MPM_CLASS_RTU, VX_CSR_MPM_RTU_RESTORES, 0, &restores) == 0) {
    std::cout << "rtu evictions=" << evictions << ", restores=" << restores << std::endl;
  }
  if (check_ctrs && (evictions == 0 || restores == 0)) {
    std::cout << "expected per-lane traces evicted and restored" << std::endl;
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
