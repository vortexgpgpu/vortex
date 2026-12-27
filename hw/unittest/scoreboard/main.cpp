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

// One warp's scoreboard table against a reference model, on random
// instruction streams with random issue grants and writeback latencies.
//
// The reference holds the registers with a write in flight. The staged
// instruction is ready when none of the registers it reads or writes (with
// register groups, every register of its destination group) is in flight.
// The test checks the table's operands_ready against that every cycle an
// instruction is staged, so it checks both that no hazard issues and that
// the table stalls only on one.

#include "VVX_scoreboard_table_top.h"
#include "VX_config.h"
#include "vl_simulator.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <vector>

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif
#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

static uint64_t timestamp = 0;
static bool trace_en = false;

double sc_time_stamp() { return timestamp; }
bool sim_trace_enabled() { return trace_en; }
void sim_trace_enable(bool e) { trace_en = e; }

// the integer registers, and the FP ones after them
static constexpr uint32_t kRegs = 32 * (1 + VX_CFG_EXT_F_ENABLED);
#if VX_CFG_EXT_LDST_WIDE_ENABLED
static constexpr bool kGroups = true; // wide loads write 2- and 4-register groups
#else
static constexpr bool kGroups = false;
#endif

struct instr_t {
  bool wb;
  uint32_t used; // used_rs bits (rs1, rs2, rs3)
  uint32_t rd;
  uint32_t grp; // log2 of the registers rd names (a register group)
  uint32_t rs[3];
};

struct inflight_t {
  uint32_t rd;
  uint32_t grp;
  uint64_t due;
};

static vl_simulator<VVX_scoreboard_table_top> sim;
static uint64_t tick = 0;
static std::mt19937 rng;
static std::vector<bool> pend(kRegs);
static std::deque<inflight_t> inflight;
static uint64_t ready_cycles = 0, stall_cycles = 0, issued = 0, group_issued = 0;

static uint32_t rnd(uint32_t n) { return std::uniform_int_distribution<uint32_t>(0, n - 1)(rng); }

// whether the instruction may issue with the registers in flight now
static bool model_ready(const instr_t &in) {
  if (in.wb) {
    for (uint32_t k = 0; k < (1u << in.grp); ++k) {
      if (pend[in.rd + k]) {
        return false;
      }
    }
  }
  for (uint32_t i = 0; i < 3; ++i) {
    if (((in.used >> i) & 1) && pend[in.rs[i]]) {
      return false;
    }
  }
  return true;
}

// A register near the recent writes most of the time, so that instructions
// depend on each other (and on registers of a group in flight), or spread
// over the registers.
static uint32_t pick_reg(uint32_t spread) {
  if (!inflight.empty() && rnd(2)) {
    auto &f = inflight[rnd(inflight.size())];
    return (f.rd + rnd(4)) % kRegs;
  }
  return rnd(spread);
}

// Independent writes (no source operands, destinations spread out) keep the
// warp issuing, so that many writes are in flight at once.
static bool indep = false;

static instr_t random_instr(uint32_t spread) {
  instr_t in{};
  in.wb = indep || rnd(8) != 0;
  in.grp = (kGroups && rnd(4) == 0) ? 1 + rnd(2) : 0;
  in.rd = (indep ? rnd(spread) : pick_reg(spread)) & ~((1u << in.grp) - 1);
  in.used = indep ? 0 : rnd(8);
  for (auto &r : in.rs) {
    r = pick_reg(spread);
  }
  return in;
}

static int run(uint32_t seed, uint64_t cycles, uint32_t spread, uint32_t max_lat) {
  rng.seed(seed);
  std::fill(pend.begin(), pend.end(), false);
  inflight.clear();
  sim->in_valid = 0;
  sim->grant = 0;
  sim->wb_valid = 0;
  tick = sim.reset(tick);

  bool staged = false;
  instr_t stg{};
  instr_t head = random_instr(spread);
  bool head_valid = false;

  for (uint64_t c = 0; c < cycles; ++c) {
    // one writeback per cycle, the earliest due
    int wb = -1;
    for (size_t i = 0; i < inflight.size(); ++i) {
      if (inflight[i].due <= c && (wb < 0 || inflight[i].due < inflight[wb].due)) {
        wb = (int)i;
      }
    }
    if (!head_valid) {
      head_valid = rnd(8) != 0;
    }
    sim->in_valid = head_valid;
    sim->in_wb = head.wb;
    sim->in_used_rs = head.used;
    sim->in_rd = head.rd;
    sim->in_grp = head.grp;
    sim->in_rs1 = head.rs[0];
    sim->in_rs2 = head.rs[1];
    sim->in_rs3 = head.rs[2];
    sim->grant = rnd(4) != 0;
    sim->wb_valid = (wb >= 0);
    sim->wb_rd = (wb >= 0) ? inflight[wb].rd : 0;
    sim->wb_grp = (wb >= 0) ? inflight[wb].grp : 0;
    sim->eval();

    if (sim->stg_valid != staged) {
      std::printf("seed %u cycle %lu: staging valid %d, model %d\n", seed, (unsigned long)c, sim->stg_valid, staged);
      return 1;
    }
    if (staged) {
      bool ready = model_ready(stg);
      ready_cycles += ready;
      stall_cycles += !ready;
      if (sim->operands_ready != ready) {
        std::printf("seed %u cycle %lu: operands_ready %d, model %d (rd=%u grp=%u wb=%d used=%u rs=%u,%u,%u, %zu writes in flight)\n",
                    seed, (unsigned long)c, sim->operands_ready, ready,
                    stg.rd, stg.grp, stg.wb, stg.used, stg.rs[0], stg.rs[1], stg.rs[2], inflight.size());
        return 1;
      }
    }

    // the clock edge: writeback, issue, staging
    if (wb >= 0) {
      for (uint32_t k = 0; k < (1u << inflight[wb].grp); ++k) {
        pend[inflight[wb].rd + k] = false;
      }
      inflight.erase(inflight.begin() + wb);
    }
    if (sim->stg_fire) {
      ++issued;
      if (stg.wb) {
        group_issued += (stg.grp != 0);
        for (uint32_t k = 0; k < (1u << stg.grp); ++k) {
          pend[stg.rd + k] = true;
        }
        uint32_t lat = 1 + ((rnd(16) == 0) ? rnd(max_lat * 4) : rnd(max_lat));
        inflight.push_back({stg.rd, stg.grp, c + lat});
      }
    }
    if (sim->in_ready) {
      staged = head_valid;
      stg = head;
      if (head_valid) {
        head = random_instr(spread);
        head_valid = false;
      }
    }
    tick = sim.step(tick, 2);
  }
  return 0;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::printf("scoreboard table: %u registers%s\n", kRegs, kGroups ? ", register groups" : "");
  int errors = 0;
  // spread: the registers the writes go to; latency: the writeback delay
  const uint32_t spreads[] = {kRegs, kRegs / 2, 16};
  const uint32_t lats[] = {4, 16, 64};
  uint32_t seed = 1;
  for (auto spread : spreads) {
    for (auto lat : lats) {
      errors += run(seed++, 50000, spread, lat);
    }
  }
  indep = true;
  for (auto lat : lats) {
    errors += run(seed++, 50000, kRegs, lat);
  }
  std::printf("  %lu instructions issued (%lu writing a register group), %lu ready and %lu stalled staged cycles\n",
              (unsigned long)issued, (unsigned long)group_issued, (unsigned long)ready_cycles, (unsigned long)stall_cycles);
  if (kGroups && group_issued == 0) {
    std::printf("no register group issued: the test does not reach the group path\n");
    ++errors;
  }
  if (errors) {
    std::printf("FAILED\n");
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
