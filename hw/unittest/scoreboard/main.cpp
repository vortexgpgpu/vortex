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
// instruction is ready when none of the registers it reads or writes is in
// flight and, with an in-flight table (entries of an aligned sector of
// registers that do not cover every register), its
// write finds an entry: its sector already has one (a register of the sector
// in flight), or fewer sectors than entries have one. The test checks the
// table's operands_ready against that every cycle an instruction is staged,
// so it checks both that no hazard issues and that the table stalls only
// when it is full.

#include "VVX_scoreboard_table_top.h"
#include "VX_config.h"
#include "vl_simulator.h"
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

static constexpr uint32_t kRegs = VX_CFG_NUM_RV_REGS;
// the table's shape, read from the testbench (its SB_ENTRIES and SB_SECTOR)
static uint32_t sb_entries = 0;
static uint32_t sb_sector = 1;
static bool sb_table = false;
#if VX_CFG_EXT_LDST_WIDE_ENABLED
static constexpr bool kWide = true;
#else
static constexpr bool kWide = false;
#endif

struct instr_t {
  bool wb;
  uint32_t used; // used_rs bits (rs1, rs2, rs3)
  uint32_t rd;
  uint32_t grp; // log2 of the registers rd names (wide loads)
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
static uint64_t full_cycles = 0, ready_cycles = 0, issued = 0;

static uint32_t rnd(uint32_t n) { return std::uniform_int_distribution<uint32_t>(0, n - 1)(rng); }

static uint32_t live_sectors() {
  uint32_t n = 0;
  for (uint32_t s = 0; s < kRegs / sb_sector; ++s) {
    for (uint32_t k = 0; k < sb_sector; ++k) {
      if (pend[s * sb_sector + k]) {
        ++n;
        break;
      }
    }
  }
  return n;
}

static bool sector_live(uint32_t r) {
  uint32_t b = r & ~(sb_sector - 1);
  for (uint32_t k = 0; k < sb_sector; ++k) {
    if (pend[b + k]) {
      return true;
    }
  }
  return false;
}

// whether the instruction may issue with the registers in flight now, and
// whether only a full table holds it
static bool model_ready(const instr_t &in, bool *full) {
  *full = false;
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
  if (sb_table && in.wb && !sector_live(in.rd) && live_sectors() >= sb_entries) {
    *full = true;
    return false;
  }
  return true;
}

// A register near the recent writes most of the time, so that instructions
// depend on each other and writes in flight crowd into few sectors, or
// spread over many.
static uint32_t pick_reg(uint32_t spread) {
  if (!inflight.empty() && rnd(2)) {
    auto &f = inflight[rnd(inflight.size())];
    return (f.rd + rnd(4)) % kRegs;
  }
  return rnd(spread);
}

// Independent writes (no source operands, destinations spread out) keep the
// warp issuing until its writes in flight hold as many sectors as the table
// has entries: they reach the full path of a table sized for real code.
static bool indep = false;

static instr_t random_instr(uint32_t spread) {
  instr_t in{};
  in.wb = indep || rnd(8) != 0;
  in.grp = (kWide && rnd(4) == 0) ? 1 + rnd(2) : 0;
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
      bool full;
      bool ready = model_ready(stg, &full);
      full_cycles += full;
      ready_cycles += ready;
      if (sim->operands_ready != ready) {
        std::printf("seed %u cycle %lu: operands_ready %d, model %d%s (rd=%u grp=%u wb=%d used=%u rs=%u,%u,%u, %u sectors live)\n",
                    seed, (unsigned long)c, sim->operands_ready, ready, full ? " (table full)" : "",
                    stg.rd, stg.grp, stg.wb, stg.used, stg.rs[0], stg.rs[1], stg.rs[2], live_sectors());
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

// One cycle of the table under the given inputs, evaluated before the edge.
static void drive(const instr_t *head, bool grant, const inflight_t *wb) {
  sim->in_valid = (head != nullptr);
  sim->in_wb = head ? head->wb : 0;
  sim->in_used_rs = head ? head->used : 0;
  sim->in_rd = head ? head->rd : 0;
  sim->in_grp = head ? head->grp : 0;
  sim->in_rs1 = head ? head->rs[0] : 0;
  sim->in_rs2 = head ? head->rs[1] : 0;
  sim->in_rs3 = head ? head->rs[2] : 0;
  sim->grant = grant;
  sim->wb_valid = (wb != nullptr);
  sim->wb_rd = wb ? wb->rd : 0;
  sim->wb_grp = wb ? wb->grp : 0;
  sim->eval();
}

// A wide load reserves its whole register group, rd .. rd + 2^grp - 1, and
// its writeback releases the whole group: an instruction that reads (rs1,
// rs2, rs3) or writes any register of the group waits for that writeback and
// issues with it, and one that names the register after the group issues at
// once. Directed, for groups of 2 and 4 registers at the start, the middle
// and the end of the register file, with the user entering staging as the
// wide load issues (its busy bits then come from the issuing instruction) or
// two cycles later (from the table).
static int run_wide_groups() {
  int errors = 0;
  const uint32_t bases[] = {8, kRegs / 2 + 4, kRegs - 4};
  for (uint32_t grp = 1; grp <= 2; ++grp) {
    for (auto base : bases) {
      for (uint32_t k = 0; k <= (1u << grp) && base + k < kRegs; ++k) {
        for (uint32_t role = 0; role < 8; ++role) {
          uint32_t gap = (role & 4) ? 2 : 0;
          instr_t wl{};
          wl.wb = true;
          wl.rd = base;
          wl.grp = grp;
          instr_t use{};
          use.rd = base + k;
          if ((role & 3) < 3) {
            use.used = 1u << (role & 3);
            use.rs[role & 3] = base + k;
            use.rd = 0;
          } else {
            use.wb = true;
          }
          bool in_group = (k < (1u << grp));
          const char *what[] = {"rs1", "rs2", "rs3", "rd"};
          auto fail = [&](const char *msg) {
            std::printf("wide group: rd=%u grp=%u, %s = %u, %u cycles later: %s\n", base, grp, what[role & 3], base + k, gap, msg);
            ++errors;
          };
          tick = sim.reset(tick);
          // stage the wide load, issue it while the user enters staging
          drive(&wl, false, nullptr);
          if (!sim->in_ready) {
            fail("the wide load is not staged");
            continue;
          }
          tick = sim.step(tick, 2);
          drive(gap ? nullptr : &use, true, nullptr);
          if (!sim->stg_fire) {
            fail("the wide load does not issue");
            continue;
          }
          tick = sim.step(tick, 2);
          for (uint32_t g = 0; g < gap; ++g) {
            drive(nullptr, true, nullptr);
            tick = sim.step(tick, 2);
          }
          if (gap) {
            drive(&use, true, nullptr);
            if (!sim->in_ready) {
              fail("the user is not staged");
              continue;
            }
            tick = sim.step(tick, 2);
          }
          // the user waits for the group's writeback, or issues at once
          bool fired = false;
          for (int c = 0; c < 4 && !fired; ++c) {
            drive(nullptr, true, nullptr);
            if (!sim->stg_valid) {
              fail("the user is not staged");
              break;
            }
            if (sim->operands_ready != !in_group) {
              fail(in_group ? "issues while the group's write is in flight" : "waits on a register outside the group");
            }
            fired = sim->stg_fire;
            tick = sim.step(tick, 2);
          }
          if (in_group && !fired) {
            inflight_t w{wl.rd, wl.grp, 0};
            drive(nullptr, true, &w);
            fired = sim->stg_fire;
            tick = sim.step(tick, 2);
            if (!fired) {
              drive(nullptr, true, nullptr);
              fired = sim->stg_fire;
              tick = sim.step(tick, 2);
            }
            if (!fired) {
              fail("still waits after the group's writeback");
            }
          }
        }
      }
    }
  }
  std::printf("  wide-load groups: %s\n", errors ? "FAILED" : "passed");
  return errors;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  tick = sim.reset(tick);
  sb_entries = sim->sb_entries;
  sb_sector = sim->sb_sector;
  sb_table = (sb_entries != 0) && (sb_entries * sb_sector < kRegs);
  std::printf("scoreboard table: %u registers, %s\n", kRegs,
              sb_table ? "in-flight table" : "in-use bits");
  if (sb_table) {
    std::printf("  %u entries of %u registers\n", sb_entries, sb_sector);
  }
  int errors = 0;
  // spread: the registers the writes go to; latency: the writeback delay
  const uint32_t spreads[] = {kRegs, kRegs / 2, 32, 16};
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
  if (kWide) {
    errors += run_wide_groups();
  }
  std::printf("  %lu instructions issued, %lu ready and %lu table-full staged cycles\n",
              (unsigned long)issued, (unsigned long)ready_cycles, (unsigned long)full_cycles);
  if (sb_table && full_cycles == 0) {
    std::printf("the table never filled: the test does not reach its full path\n");
    ++errors;
  }
  if (errors) {
    std::printf("FAILED\n");
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
