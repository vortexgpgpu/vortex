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

// The socket's DXA-lane arbiter (DXA_ISSUE_WIDTH 2) on random stimulus, checked combinationally each cycle:
// a dcache request passes in the cycle it comes, with the same address and tag, whatever the DXA lane does (no
// added latency, priority); the DXA lane passes only in a cycle with no dcache request; each response returns to
// the input its select bit names, with its tag, in the same cycle. Also requires both inputs to have been served.

#include "VVX_dxa_lane_arb_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <random>

double sc_time_stamp() { return 0; }

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  uint64_t cycles = (argc > 1) ? strtoull(argv[1], nullptr, 0) : 200000;
  auto *t = new VVX_dxa_lane_arb_top;
  std::mt19937_64 rng(2026);
  const uint32_t TW = 12, TMASK = (1u << TW) - 1;
  t->reset = 1;
  for (int i = 0; i < 4; ++i) {
    t->clk = 0;
    t->eval();
    t->clk = 1;
    t->eval();
  }
  t->reset = 0;
  uint64_t served[2] = {0, 0}, rsps[2] = {0, 0};
  for (uint64_t c = 0; c < cycles; ++c) {
    uint32_t phase = (c / 8192) % 3; // dcache load: heavy, light, idle
    bool v0 = phase == 0 ? (rng() % 8) != 0 : phase == 1 ? (rng() % 4) == 0
                                                         : false;
    bool v1 = (rng() % 3) != 0;
    t->in_valid = (v0 ? 1 : 0) | (v1 ? 2 : 0);
    uint32_t a[2] = {(uint32_t)rng(), (uint32_t)rng()};
    uint32_t g[2] = {(uint32_t)rng() & TMASK, (uint32_t)rng() & TMASK};
    t->in_addr = ((uint64_t)a[1] << 32) | a[0]; // packed [1:0][31:0]
    t->in_tag = (g[1] << TW) | g[0];            // packed [1:0][TW-1:0]
    t->out_ready = (rng() % 5) != 0;
    uint32_t rsel = rng() % 2, rtag = (uint32_t)rng() & TMASK;
    t->rsp_valid = (rng() % 2) != 0;
    t->rsp_tag = (rtag << 1) | rsel; // the select bit sits at TAG_SEL_IDX 0
    t->in_rsp_ready = (uint32_t)rng() & 3;
    t->clk = 0;
    t->eval();
    // requests
    if (v0) {
      if (!t->out_valid || t->out_addr != a[0] || (t->out_tag >> 1) != g[0] || (t->out_tag & 1) != 0) {
        printf("FAILED: cycle %lu: the dcache request did not pass in its cycle\n", (unsigned long)c);
        return 1;
      }
      if (((t->in_ready >> 0) & 1) != t->out_ready || ((t->in_ready >> 1) & 1)) {
        printf("FAILED: cycle %lu: readies under a dcache request\n", (unsigned long)c);
        return 1;
      }
    } else if (v1) {
      if (!t->out_valid || t->out_addr != a[1] || (t->out_tag >> 1) != g[1] || (t->out_tag & 1) != 1) {
        printf("FAILED: cycle %lu: the DXA lane did not pass in an idle cycle\n", (unsigned long)c);
        return 1;
      }
    } else if (t->out_valid) {
      printf("FAILED: cycle %lu: a request with none in\n", (unsigned long)c);
      return 1;
    }
    for (int i = 0; i < 2; ++i) {
      if (((t->in_valid >> i) & (t->in_ready >> i) & 1))
        ++served[i];
    }
    // responses
    for (int i = 0; i < 2; ++i) {
      bool want = t->rsp_valid && rsel == (uint32_t)i;
      if (((t->in_rsp_valid >> i) & 1) != (want ? 1 : 0) || (want && ((t->in_rsp_tag >> (i * TW)) & TMASK) != rtag)) {
        printf("FAILED: cycle %lu: response routing to input %d\n", (unsigned long)c, i);
        return 1;
      }
      if (want && ((t->in_rsp_ready >> i) & 1))
        ++rsps[i];
    }
    if (t->rsp_valid && t->rsp_ready != ((t->in_rsp_ready >> rsel) & 1)) {
      printf("FAILED: cycle %lu: response ready\n", (unsigned long)c);
      return 1;
    }
    t->clk = 1;
    t->eval();
  }
  if (!served[0] || !served[1] || !rsps[0] || !rsps[1]) {
    printf("FAILED: an input was never served\n");
    return 1;
  }
  printf("dcache=%lu dxa=%lu rsp0=%lu rsp1=%lu\nPASSED!\n", (unsigned long)served[0], (unsigned long)served[1],
         (unsigned long)rsps[0], (unsigned long)rsps[1]);
  delete t;
  return 0;
}
