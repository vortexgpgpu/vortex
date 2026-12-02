// Copyright © 2019-2026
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

// Equivalence test for VX_cache_init: the module and its previous
// implementation (VX_cache_init_ref) under the same random inputs (tokens
// appearing and leaving, banks ending their walks, memory and response
// handshakes, pending answers loaded and taken as the module asks), every
// output compared in every cycle. MUTANT=1 builds a mutated VX_cache_init,
// which must fail.

#include "VVX_cache_init_eq_top.h"
#include "vl_simulator.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef NR
#define NR 4
#endif

#ifndef XBAR_SIZE
#define XBAR_SIZE 0
#endif

// keep at most `limit` set bits of w, lowest first; returns how many remain
static int cap_bits(std::vector<uint32_t> &w, int n, int limit) {
  int kept = 0;
  for (int i = 0; i < n; ++i) {
    uint32_t m = 1u << (i % 32);
    if (w[i / 32] & m) {
      if (kept < limit) {
        ++kept;
      } else {
        w[i / 32] &= ~m;
      }
    }
  }
  return kept;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    size_t cycles = 1000000;
    if (argc > 1) {
        long v = std::strtol(argv[1], nullptr, 10);
        if (v > 0) cycles = static_cast<size_t>(v);
    }
    vl_simulator<VVX_cache_init_eq_top> sim;
    std::mt19937_64 rng(0xC1u);
    auto bits = [&](int n, int pct) {
      std::vector<uint32_t> w((n + 31) / 32, 0);
      for (int i = 0; i < n; ++i) {
        if (int(rng() % 100) < pct) {
          w[i / 32] |= 1u << (i % 32);
        }
      }
      return w;
    };
    auto put = [&](auto &port, const std::vector<uint32_t> &w) {
      if constexpr (sizeof(port) <= 8) {
        uint64_t v = 0;
        for (size_t i = 0; i < w.size() && i < 2; ++i) {
          v |= uint64_t(w[i]) << (32 * i);
        }
        port = v;
      } else {
        for (size_t i = 0; i < sizeof(port) / 4; ++i) {
          port[i] = i < w.size() ? w[i] : 0;
        }
      }
    };
    auto set = [&](auto &port, int n, int pct) { put(port, bits(n, pct)); };
    // requests held in the bank arbiters: they take at most XBAR_SIZE, and a
    // bank takes only one they hold
    int xbar_held = 0;
    sim->flush_req_mask = 0;
    uint64_t ticks = sim.reset(0);
    size_t differ = 0, respond = 0, last1 = 0, several = 0, states[8] = {0};
    for (size_t c = 0; c < cycles; ++c) {
      const int phase = (c / 512) % 3;
      set(sim->flush_req_mask, NR, phase == 0 ? 30 : 3);
      set(sim->flush_walk_mask, NR, phase == 1 ? 1 : 40);
      set(sim->flush_work_mask, NR, phase == 1 ? 5 : 60);
      set(sim->flush_req_op, 4 * NR, 50);
      set(sim->req_tag, NR, 50); // (the tags only pass through: a bit each)
      sim->req_stage_empty = rng() % 2;
      if (XBAR_SIZE != 0) {
        auto bf = bits(2, 30);
        const int out = cap_bits(bf, 2, xbar_held);
        // while tokens are frequent the inputs are held and the arbiters
        // drain, as a token holds every input in the cache
        auto xf = bits(NR, phase == 0 ? 0 : 30);
        const int in = cap_bits(xf, NR, XBAR_SIZE - (xbar_held - out));
        xbar_held += in - out;
        put(sim->xbar_req_fire, xf);
        put(sim->bank_req_fire, bf);
      } else {
        set(sim->xbar_req_fire, NR, 30);
        set(sim->bank_req_fire, 2, 30);
      }
      set(sim->bank_req_held, 2, 10);
      set(sim->flush_end, 2, 50);
      sim->mem_req_empty = rng() % 4 != 0;
      sim->nc_req_empty = rng() % 4 != 0;
      set(sim->mem_flush_ready, 2, 60);
      set(sim->mem_flush_rsp_valid, 2, 40);
      sim->flush_rsp_ready = rng() % 3 != 0;
      // few tokens, many, or one: the answers end with one or several left
      const int k = int(rng() % 3);
      set(sim->tokens, NR, k == 0 ? 0 : (k == 1 ? 50 : 100 / NR + 1));
      sim->clk = 0;
      sim->eval();
      const bool same = std::memcmp(&sim->out, &sim->out_ref, sizeof(sim->out)) == 0;
      if (!same) {
        if (differ < 16) {
          printf("DIFFERS cycle %zu\n", c);
        }
        ++differ;
      }
      respond += sim->responding;
      last1 += sim->responding && sim->npending == 1 && !sim->flush_rsp_ready;
      several += sim->responding && sim->npending > 1;
      ++states[sim->state_ref & 7];
      ticks = sim.step(ticks, 2);
    }
    for (int i = 0; i < 8; ++i) {
      if (states[i]) {
        printf("state %d: %zu\n", i, states[i]);
      }
    }
    // a run that never reaches the end of the answers must not pass silently
    const bool covered = respond && last1 && (NR == 1 || several);
    const bool bad = differ || !covered;
    printf("cache_init_eq NR=%d: cycles=%zu responding=%zu (one left unanswered %zu, several %zu) differ=%zu%s\n%s\n",
           NR, cycles, respond, last1, several, differ, covered ? "" : " NOT COVERED", bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
