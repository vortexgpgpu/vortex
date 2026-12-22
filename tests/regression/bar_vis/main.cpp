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

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <algorithm>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                       \
  do {                                                        \
    int _ret = _expr;                                         \
    if (0 == _ret)                                            \
      break;                                                  \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);  \
    exit(-1);                                                 \
  } while (false)

int main(int argc, char** argv) {
  // A CTA of 128 threads is 32 warps of 4: two LSU blocks. It must hold an even
  // number of warps; by default it is the largest such CTA up to 128 threads
  // that the device can hold.
  uint32_t grid = 1, block = 0, rounds = 64, shared = 0, junk = 0, mode = 0;
#ifdef BAR_VIS_SCOPE
  uint32_t warps = 0, sweep = 4, step = 16, loads = 64, words = 1u << 20;
  bool split = false;
  grid = 0;
  rounds = 16;
  const char* options = "g:w:r:s:d:l:n:b";
#else
  const char* options = "g:b:r:sj:m:";
#endif
  int c;
  while ((c = getopt(argc, argv, options)) != -1) {
    switch (c) {
    case 'g': grid = atoi(optarg); break;
#ifdef BAR_VIS_SCOPE
    case 'b': split = true; break;
    case 'w': warps = atoi(optarg); break;
    case 's': sweep = atoi(optarg); break;
    case 'd': step = atoi(optarg); break;
    case 'l': loads = atoi(optarg); break;
    case 'n': words = atoi(optarg); break;
#else
    case 'b': block = atoi(optarg); break;
    case 's': shared = 1; break;
    case 'j': junk = atoi(optarg); break;
    case 'm': mode = atoi(optarg); break;
#endif
    case 'r': rounds = atoi(optarg); break;
    default: return -1;
    }
  }
  vx_device_h dev;
  vx_queue_h q;
  vx_buffer_h buf, err, jb;
  vx_module_h mod;
  vx_kernel_h k;
  kernel_arg_t arg = {};
  RT_CHECK(vx_device_open(0, &dev));
#ifdef BAR_VIS_SCOPE
  uint64_t nw, nt, nc;
  RT_CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  RT_CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  RT_CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &nc));
  if (!grid) {
    grid = 4 * nc;
  }
  if (!warps) {
    warps = std::max<uint32_t>(2, nw / 2);
  }
  block = warps * nt;
  const uint32_t cold_lines = (words - words / 2) / BAR_TEST_LINE_WORDS;
  if (warps < 2 || warps > nw || !rounds || !sweep || !words
      || uint64_t(grid) * block > UINT32_MAX / 8
      || (split && uint64_t(grid) * block > cold_lines / rounds)) {
    printf("Invalid CTA size, delay sweep, round count or read buffer size\n");
    vx_device_release(dev);
    return 1;
  }
  shared = 1;
  arg.delay_sweep = sweep;
  arg.delay_step = step;
  arg.noise_loads = loads;
  arg.noise_words = words;
  arg.split_load = split;
#else
  if (block == 0) {
    uint64_t num_warps, num_threads;
    RT_CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &num_warps));
    RT_CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &num_threads));
    const uint64_t pair = 2 * num_threads;
    block = (uint32_t)((std::min<uint64_t>(128, num_warps * num_threads) / pair) * pair);
    if (block == 0) {
      printf("bar_vis needs at least two warps per core\nFAILED!\n");
      return 1;
    }
  }
#endif
  const uint32_t n = grid * block;
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(dev, &qi, &q));
  RT_CHECK(vx_buffer_create(dev, (uint64_t)n * 8 + (mode == 1 ? 1024ull * (junk + 2) + n * 8 : 0), VX_MEM_READ_WRITE, &buf));
  RT_CHECK(vx_buffer_create(dev, n * 4, VX_MEM_READ_WRITE, &err));
  RT_CHECK(vx_buffer_address(buf, &arg.buf_addr));
  RT_CHECK(vx_buffer_address(err, &arg.err_addr));
#ifdef BAR_VIS_SCOPE
  std::vector<uint32_t> noise(words);
  for (uint32_t i = 0; i < words; ++i) {
    noise[i] = i;
  }
  RT_CHECK(vx_buffer_create(dev, noise.size() * sizeof(uint32_t), VX_MEM_READ, &jb));
  RT_CHECK(vx_enqueue_write(q, jb, 0, noise.data(), noise.size() * sizeof(uint32_t), 0, nullptr, nullptr));
#else
  RT_CHECK(vx_buffer_create(dev, (uint64_t)n * 64 * (junk ? junk : 1), VX_MEM_READ_WRITE, &jb));
#endif
  RT_CHECK(vx_buffer_address(jb, &arg.junk_addr));
  arg.junk = junk;
  arg.rounds = rounds;
  arg.shared = shared;
  arg.mode = mode;
  std::vector<uint32_t> h(2 * n, 0);
  RT_CHECK(vx_enqueue_write(q, buf, 0, h.data(), n * 8, 0, nullptr, nullptr));
#ifdef BAR_VIS_SCOPE
  std::vector<uint32_t> untouched(n, UINT32_MAX);
  RT_CHECK(vx_enqueue_write(q, err, 0, untouched.data(), n * 4, 0, nullptr, nullptr));
#endif
  RT_CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  RT_CHECK(vx_module_get_kernel(mod, "main", &k));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = k;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = grid;
  li.block_dim[0] = block;
  li.lmem_size = (mode == 2) ? block * 4 + 64 * 4 : shared ? block * 8 : 0;
  RT_CHECK(vx_enqueue_launch(q, &li, 0, nullptr, nullptr));
  RT_CHECK(vx_queue_finish(q, VX_TIMEOUT_INFINITE));
  RT_CHECK(vx_enqueue_read(q, h.data(), err, 0, n * 4, 0, nullptr, nullptr));
  RT_CHECK(vx_queue_finish(q, VX_TIMEOUT_INFINITE));
  uint64_t stale = 0;
  for (uint32_t i = 0; i < n; ++i) {
#ifdef BAR_VIS_SCOPE
    if (!split && ((i / block) & 1)) {
      continue;
    }
    if (h[i] && stale < 16) {
      printf("CTA %u thread %u error mask %#x (1 shared, 2 global)\n", i / block, i % block, h[i]);
    }
    stale += h[i] != 0;
#else
    stale += h[i];
#endif
  }
  printf("grid=%u block=%u rounds=%u shared=%u junk=%u mode=%u stale_reads=%llu\n", grid, block, rounds, shared, junk, mode,
         (unsigned long long)stale);
  vx_device_dump_perf(dev, stdout);
  vx_buffer_release(buf);
  vx_buffer_release(err);
  vx_buffer_release(jb);
  vx_kernel_release(k);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  if (stale != 0) {
    printf("Found %llu stale reads!\nFAILED!\n", (unsigned long long)stale);
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
