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

// The cache's walk after reset: each bank invalidates its tag store one line
// per cycle before it takes a request, and reset_busy covers exactly that
// walk, so a parent's busy (up to the device's) does not read idle while the
// cache cannot take a request.

#include "VVX_cache_top.h"
#include "vl_simulator.h"

#include <VX_config.h>
#include <cstdint>
#include <cstdio>

// VX_cache_top's geometry: the dcache's, over its 4 banks and 4 request ports.
static constexpr int NUM_BANKS = 4;
static constexpr int NUM_REQS = 4;
// every byte of a word
static constexpr uint64_t WORD_BYTEEN =
    (VX_CFG_DCACHE_WORD_SIZE >= 64) ? ~0ull : ((1ull << VX_CFG_DCACHE_WORD_SIZE) - 1);
static constexpr int LINES_PER_BANK =
    VX_CFG_DCACHE_SIZE / (VX_CFG_DCACHE_LINE_SIZE * VX_CFG_DCACHE_NUM_WAYS * NUM_BANKS);

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

static int errors = 0;

#define CHECK(cond, ...)               \
  do {                                 \
    if (!(cond)) {                     \
      if (errors < 16) {               \
        printf("ERROR: " __VA_ARGS__); \
        printf("\n");                  \
      }                                \
      ++errors;                        \
    }                                  \
  } while (0)

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  vl_simulator<VVX_cache_top> sim;

  // A read on every port, held from reset on: the ports' input buffers may
  // take it, but no bank serves it for as long as the walk runs.
  for (int i = 0; i < NUM_REQS; ++i) {
    sim->core_req_valid[i] = 1;
    sim->core_req_rw[i] = 0;
    sim->core_req_byteen[i] = WORD_BYTEEN;
    sim->core_req_addr[i] = i;
    sim->core_req_attr[i] = 0;
    sim->core_req_tag[i] = i;
    sim->core_rsp_ready[i] = 1;
  }
  sim->mem_req_ready[0] = 1;
  sim->mem_rsp_valid[0] = 0;

  uint64_t ticks = sim.reset(0);
  sim->eval();
  CHECK(sim->reset_busy, "reset_busy is low on the first cycle after reset");

  // Count the walk's cycles; no request may be served during it.
  int walk = 0;
  while (sim->reset_busy && walk <= 4 * LINES_PER_BANK) {
    CHECK(!sim->mem_req_valid[0], "a memory request %d cycles into the walk", walk);
    for (int i = 0; i < NUM_REQS; ++i) {
      CHECK(!sim->core_rsp_valid[i], "port %d answers %d cycles into the walk", i, walk);
    }
    ticks = sim.step(ticks, 2);
    sim->eval();
    ++walk;
  }
  CHECK(walk == LINES_PER_BANK, "the walk took %d cycles, the cache has %d lines per bank", walk,
        LINES_PER_BANK);

  // Once the walk is done the reads miss and go to memory.
  bool served = false;
  for (int c = 0; c < 64 && !served; ++c) {
    served = sim->mem_req_valid[0];
    ticks = sim.step(ticks, 2);
    sim->eval();
  }
  CHECK(served, "no memory request in the 64 cycles after the walk");
  CHECK(!sim->reset_busy, "reset_busy rose again after the walk");

  timestamp = ticks;
  if (errors != 0) {
    printf("FAILED: %d errors\n", errors);
    return 1;
  }
  printf("PASSED: the walk after reset took %d cycles (%d lines per bank)\n", walk, LINES_PER_BANK);
  return 0;
}
