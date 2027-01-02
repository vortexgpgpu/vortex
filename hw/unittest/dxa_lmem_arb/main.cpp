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

// DXA row-packing arbiter behind its workers' registered buffers,
// buffers, against a cycle model of the same rule:
// workers form groups of four (the last group smaller), a round-robin picks
// a group, and in it a round-robin lead goes with the first beat after it that
// covers other parts, has the same tag value, and neither completes a
// transfer. A held beat (one its worker keeps for more of its row) never
// leads but may go as the partner.
// Random beats (one part, several parts, completing or not) arrive at random
// times and the output stalls at random, so writes back up through every
// buffer. Every cycle the model's ready, valid and write must equal the RTL's,
// and every beat must leave exactly once. Directed shots first pin the order
// on their own: the lead, its partner and each part's writer, written out.

#include "VVX_dxa_lmem_arb_top.h"
#include "vl_simulator.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <utility>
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

// The arbiter's inputs and row parts, as built (ARB_INPUTS, ARB_PARTS in the
// Makefile); the other widths match the VX_dxa_lmem_arb_top defaults.
static constexpr uint32_t kInputs = ARB_INPUTS;
static constexpr uint32_t kParts = ARB_PARTS;
static constexpr uint32_t kDataSize = 8;
static constexpr uint32_t kPartSize = kDataSize / kParts;
static constexpr uint32_t kAddrW = 8;
static constexpr uint32_t kDoneW = 2;
static constexpr uint32_t kGroup = 4;
static constexpr uint32_t kGroups = (kInputs + kGroup - 1) / kGroup;
static constexpr uint32_t kBeats = 3000; // per input

struct Beat {
  uint32_t addr = 0;
  uint64_t data = 0;
  uint32_t byteen = 0;
  uint32_t done = 0; // {last, bar}
  uint32_t value = 0;
  uint32_t mask() const {
    uint32_t m = 0;
    for (uint32_t p = 0; p < kParts; ++p) {
      if ((byteen >> (p * kPartSize)) & ((1u << kPartSize) - 1)) {
        m |= 1u << p;
      }
    }
    return m;
  }
  bool last() const { return (done >> (kDoneW - 1)) & 1; }
};

struct Write {
  uint32_t addr = 0;
  uint64_t data = 0;
  uint32_t byteen = 0;
  uint32_t attr = 0;
  uint32_t value = 0;
  uint32_t sel = 0;
  uint32_t beats = 0;
};

static vl_simulator<VVX_dxa_lmem_arb_top> sim;
static uint64_t tick = 0;
static uint32_t errors = 0;

// A two-entry buffer with a registered output: ready while it holds fewer
// than two; a pushed entry shows the next cycle.
template <typename T>
struct RegBuf {
  std::deque<T> q;
  bool ready() const { return q.size() < 2; }
};

// Directed shots that pin the arbitration order, independent of the model
// below: beats arrive together at inputs of the first group (and the second
// one's first input), and the writes must name the expected lead and take
// each part from the expected beat. The round-robins carry from shot to shot.
struct Shot {
  struct In {
    uint32_t in, parts;
    bool last;
    uint32_t value;
    bool hold;
  };
  std::vector<In> beats;
  std::vector<std::pair<uint32_t, int>> writes; // {lead, partner or -1}
};

static uint64_t beat_data(uint32_t in) { return 0x0101010101010101ull * (in + 1); }

static uint32_t part_byteen(uint32_t parts) {
  uint32_t b = 0;
  for (uint32_t p = 0; p < kParts; ++p) {
    if ((parts >> p) & 1) {
      b |= ((1u << kPartSize) - 1) << (p * kPartSize);
    }
  }
  return b;
}

static void run_shot(const Shot &shot, uint32_t n) {
  uint32_t valid = 0, hold = 0;
  uint64_t byteen = 0;
  uint32_t done = 0, value = 0;
  uint32_t parts_of[kInputs] = {};
  for (uint32_t i = 0; i < kInputs; ++i) {
    sim->in_data[2 * i] = 0;
    sim->in_data[2 * i + 1] = 0;
  }
  for (const auto &b : shot.beats) {
    valid |= 1u << b.in;
    hold |= uint32_t(b.hold) << b.in;
    byteen |= uint64_t(part_byteen(b.parts)) << (b.in * kDataSize);
    done |= (b.last ? 2u : 0u) << (b.in * kDoneW);
    value |= b.value << (b.in * 2);
    sim->in_data[2 * b.in] = uint32_t(beat_data(b.in));
    sim->in_data[2 * b.in + 1] = uint32_t(beat_data(b.in) >> 32);
    parts_of[b.in] = b.parts;
  }
  sim->in_valid = valid;
  sim->in_addr = 0;
  sim->in_byteen = byteen;
  sim->in_done = done;
  sim->in_value = value;
  sim->in_hold = hold;
  sim->out_ready = 1;
  sim->eval();
  tick = sim.step(tick, 2);
  sim->in_valid = 0;
  std::vector<std::pair<uint32_t, uint64_t>> got; // {lead, data}
  for (uint32_t c = 0; c < 12; ++c) {
    sim->eval();
    if (sim->out_valid) {
      got.emplace_back(uint32_t(sim->out_sel), uint64_t(sim->out_data));
    }
    tick = sim.step(tick, 2);
  }
  sim->in_hold = 0;
  bool ok = (got.size() == shot.writes.size());
  for (size_t w = 0; ok && w < got.size(); ++w) {
    const uint32_t lead = shot.writes[w].first;
    const int partner = shot.writes[w].second;
    uint64_t data = beat_data(lead);
    if (partner >= 0) {
      for (uint32_t p = 0; p < kParts; ++p) {
        if ((parts_of[partner] >> p) & 1) {
          const uint64_t m = ((1ull << (kPartSize * 8)) - 1) << (p * kPartSize * 8);
          data = (data & ~m) | (beat_data(partner) & m);
        }
      }
    }
    ok = (got[w].first == lead) && (got[w].second == data);
  }
  if (!ok) {
    std::printf("directed shot %u: writes", n);
    for (auto &g : got) {
      std::printf(" {lead %u data %016lx}", g.first, (unsigned long)g.second);
    }
    std::printf(", expected");
    for (auto &w : shot.writes) {
      std::printf(" {lead %u partner %d}", w.first, w.second);
    }
    std::printf("\n");
    ++errors;
  }
}

static void run_directed() {
  if (kInputs < 4) {
    return;
  }
  // parts: 1 = part 0, 2 = part 1
  const std::vector<Shot> shots = {
      // the reset lead is input 0; its partner is the first beat after it
      // that covers other parts (2, not 3); then 1 leads, with 3
      {{{0, 1, false, 0, false}, {1, 1, false, 0, false}, {2, 2, false, 0, false}, {3, 2, false, 0, false}},
       {{0, 2}, {1, 3}}},
      // the lead follows the last one (2); its partner search wraps past the
      // overlapping 3 to 0; then 3 alone
      {{{0, 2, false, 0, false}, {2, 1, false, 0, false}, {3, 1, false, 0, false}},
       {{2, 0}, {3, -1}}},
      // a held beat never leads but goes as the partner
      {{{1, 1, false, 0, true}, {2, 2, false, 0, false}},
       {{2, 1}}},
      // a beat completing a transfer goes alone
      {{{0, 1, true, 0, false}, {1, 2, false, 0, false}},
       {{0, -1}, {1, -1}}},
      // a partner targets the lead's core: 3 targets another, 0 goes
      {{{2, 1, false, 0, false}, {3, 2, false, 1, false}, {0, 2, false, 0, false}},
       {{2, 0}, {3, -1}}},
      // the search skips a beat that overlaps the lead: 1 does, so 3 goes
      {{{0, 2, false, 0, false}, {1, 2, false, 0, false}, {3, 1, false, 0, false}},
       {{0, 3}, {1, -1}}},
  };
  uint32_t n = 0;
  for (const auto &shot : shots) {
    run_shot(shot, n++);
  }
  if (kInputs > kGroup) {
    // the groups take turns: the second group's input goes before input 0
    run_shot({{{kGroup, 1, false, 0, false}, {0, 1, false, 0, false}}, {{kGroup, -1}, {0, -1}}}, n++);
  }
  std::printf("%u directed shots\n", n);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::mt19937 rng(7);
  auto chance = [&](uint32_t pct) { return (rng() % 100) < pct; };

  // The beats each worker will send.
  std::deque<Beat> todo[kInputs];
  for (uint32_t i = 0; i < kInputs; ++i) {
    for (uint32_t n = 0; n < kBeats; ++n) {
      Beat b;
      b.addr = rng() & ((1u << kAddrW) - 1);
      b.data = (uint64_t(rng()) << 32) | rng();
      // any non-empty set of parts: one part, or a line across part boundaries
      uint32_t parts = 0;
      while (parts == 0) {
        parts = rng() & ((1u << kParts) - 1);
      }
      for (uint32_t p = 0; p < kParts; ++p) {
        if ((parts >> p) & 1) {
          b.byteen |= ((rng() % ((1u << kPartSize) - 1)) + 1) << (p * kPartSize);
        }
      }
      b.done = (chance(8) ? 2u : 0u) | (rng() & 1);
      b.value = chance(85) ? 0 : 1; // mostly the same core
      todo[i].push_back(b);
    }
  }

  sim->in_valid = 0;
  sim->out_ready = 0;
  tick = sim.reset(tick);
  tick = sim.step(tick, 2);

  run_directed();
  sim->in_valid = 0;
  sim->in_hold = 0;
  sim->out_ready = 0;
  tick = sim.reset(tick);
  tick = sim.step(tick, 2);

  RegBuf<Beat> ibuf[kInputs];
  RegBuf<Write> obuf;
  // The round-robins hold the last one granted; the reset seed is the last.
  uint32_t group_rr = kGroups - 1;
  uint32_t lead_rr[kGroups];
  for (uint32_t g = 0; g < kGroups; ++g) {
    lead_rr[g] = std::min(kGroup, kInputs - g * kGroup) - 1;
  }
  bool presenting[kInputs] = {};
  uint64_t delivered = 0, merged = 0, written = 0, stalled = 0, held_partners = 0;
  const uint64_t total = uint64_t(kBeats) * kInputs;

  for (uint64_t cycle = 0; cycle < 400000 && written < total; ++cycle) {
    // Phases: saturated, sparse, heavy backpressure.
    const uint32_t phase = (cycle / 2000) % 3;
    const uint32_t p_start = (phase == 1) ? 20 : 90;
    const uint32_t p_ready = (phase == 2) ? 25 : 85;

    // Drive the inputs: a presented beat holds until taken.
    uint32_t valid = 0;
    for (uint32_t i = 0; i < kInputs; ++i) {
      if (!presenting[i] && !todo[i].empty() && chance(p_start)) {
        presenting[i] = true;
      }
      if (presenting[i]) {
        valid |= 1u << i;
      }
    }
    sim->in_valid = valid;
    uint64_t addr = 0, byteen = 0;
    uint32_t done = 0, value = 0;
    for (uint32_t i = 0; i < kInputs; ++i) {
      const Beat b = presenting[i] ? todo[i].front() : Beat();
      addr |= uint64_t(b.addr) << (i * kAddrW);
      byteen |= uint64_t(b.byteen) << (i * kDataSize);
      done |= b.done << (i * kDoneW);
      value |= b.value << (i * 2);
      sim->in_data[2 * i] = uint32_t(b.data);
      sim->in_data[2 * i + 1] = uint32_t(b.data >> 32);
    }
    sim->in_addr = addr;
    sim->in_byteen = byteen;
    sim->in_done = done;
    sim->in_value = value;
    // hold a buffered head now and then; a beat completing a transfer is
    // never held, as in the row buffer
    bool held[kInputs] = {};
    uint32_t hold = 0;
    for (uint32_t i = 0; i < kInputs; ++i) {
      held[i] = !ibuf[i].q.empty() && !ibuf[i].q.front().last() && chance(30);
      hold |= uint32_t(held[i]) << i;
    }
    sim->in_hold = hold;
    const bool out_ready = chance(p_ready);
    sim->out_ready = out_ready;
    sim->eval();

    // Ready and output against the model, at the cycle start.
    for (uint32_t i = 0; i < kInputs; ++i) {
      if (((sim->in_ready >> i) & 1) != ibuf[i].ready()) {
        std::printf("cycle %lu: input %u ready %u, expected %u\n", (unsigned long)cycle, i,
                    unsigned((sim->in_ready >> i) & 1), unsigned(ibuf[i].ready()));
        ++errors;
      }
    }
    if (bool(sim->out_valid) != !obuf.q.empty()) {
      std::printf("cycle %lu: output valid %u, expected %u\n", (unsigned long)cycle,
                  unsigned(sim->out_valid), unsigned(!obuf.q.empty()));
      ++errors;
    } else if (sim->out_valid) {
      const Write &w = obuf.q.front();
      if (sim->out_addr != w.addr || sim->out_data != w.data || sim->out_byteen != w.byteen || sim->out_attr != w.attr || sim->out_value != w.value || sim->out_sel != w.sel) {
        std::printf("cycle %lu: write addr %x data %016lx byteen %x attr %x value %u sel %u,"
                    " expected %x %016lx %x %x %u %u\n",
                    (unsigned long)cycle,
                    unsigned(sim->out_addr), (unsigned long)sim->out_data, unsigned(sim->out_byteen),
                    unsigned(sim->out_attr), unsigned(sim->out_value), unsigned(sim->out_sel),
                    w.addr, (unsigned long)w.data, w.byteen, w.attr, w.value, w.sel);
        ++errors;
      }
    }
    if (errors > 10) {
      break;
    }

    // The arbiter on the buffered beats.
    const bool arb_ready = obuf.ready();
    for (uint32_t j = 1; j <= kGroups; ++j) {
      const uint32_t g = (group_rr + j) % kGroups;
      const uint32_t base = g * kGroup;
      const uint32_t size = std::min(kGroup, kInputs - base);
      uint32_t lead = UINT32_MAX;
      for (uint32_t k = 1; k <= size; ++k) {
        const uint32_t a = (lead_rr[g] + k) % size;
        if (!ibuf[base + a].q.empty() && !held[base + a]) {
          lead = a;
          break;
        }
      }
      if (lead == UINT32_MAX) {
        continue;
      }
      if (!arb_ready) {
        ++stalled;
        break;
      }
      const Beat *bl = &ibuf[base + lead].q.front();
      uint32_t partner = UINT32_MAX;
      for (uint32_t d = 1; d < size; ++d) {
        const uint32_t b = (lead + d) % size;
        if (ibuf[base + b].q.empty()) {
          continue;
        }
        const Beat *bb = &ibuf[base + b].q.front();
        if ((bl->mask() & bb->mask()) == 0 && bl->value == bb->value && !bl->last() && !bb->last()) {
          partner = b;
          break;
        }
      }
      const Beat *bp = (partner != UINT32_MAX) ? &ibuf[base + partner].q.front() : nullptr;
      Write w;
      w.attr = bl->done;
      w.value = bl->value;
      w.sel = base + lead;
      for (uint32_t p = 0; p < kParts; ++p) {
        const Beat *src = (bp && ((bp->mask() >> p) & 1)) ? bp : bl;
        const uint64_t bmask = ((1ull << kPartSize) - 1) << (p * kPartSize);
        w.byteen |= uint32_t(src->byteen & bmask);
        w.data |= src->data & (((1ull << (kPartSize * 8)) - 1) << (p * kPartSize * 8));
        if (p == 0) {
          w.addr = src->addr;
        } else {
          w.attr |= src->addr << (kDoneW + (p - 1) * kAddrW);
        }
      }
      w.beats = bp ? 2 : 1;
      ibuf[base + lead].q.pop_front();
      if (bp) {
        ibuf[base + partner].q.pop_front();
      }
      merged += (bp != nullptr);
      held_partners += (bp != nullptr) && held[base + partner];
      lead_rr[g] = lead;
      group_rr = g;
      obuf.q.push_back(w);
      // The pushed write shows the next cycle: not poppable below.
      break;
    }

    // Output and input transfers.
    if (out_ready && obuf.q.size() > 0 && sim->out_valid) {
      written += obuf.q.front().beats;
      obuf.q.pop_front();
    }
    for (uint32_t i = 0; i < kInputs; ++i) {
      if (presenting[i] && ((sim->in_ready >> i) & 1)) {
        ibuf[i].q.push_back(todo[i].front());
        todo[i].pop_front();
        presenting[i] = false;
        ++delivered;
      }
    }
    tick = sim.step(tick, 2);
  }

  if (written != total || delivered != total) {
    std::printf("%lu of %lu beats taken, %lu written\n", (unsigned long)delivered,
                (unsigned long)total, (unsigned long)written);
    ++errors;
  }
  if (held_partners == 0) {
    std::printf("no held beat went as a partner: the stimulus misses a case\n");
    ++errors;
  }
  if (merged == 0 || stalled == 0) {
    std::printf("no packed write (%lu) or no stall (%lu): the stimulus misses a case\n",
                (unsigned long)merged, (unsigned long)stalled);
    ++errors;
  }
  std::printf("%lu beats, %lu packed writes (%lu with a held partner), %lu stalled arbitrations\n",
              (unsigned long)total, (unsigned long)merged, (unsigned long)held_partners,
              (unsigned long)stalled);
  if (errors) {
    std::printf("FAILED: %u errors\n", errors);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
