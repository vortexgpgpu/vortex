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

// DXA worker row buffer against a cycle model of its rule: two entries; a
// lone head waits up to HOLD cycles unless it fills the row (seen a cycle
// late), completes a transfer or its newest beat ends the row; a beat to the same row and core merges into
// the newest entry, its bytes replacing the entry's, unless that entry is a
// lone head that may leave or is taken this cycle. A held head is taken now
// and then, as the arbiter takes it to pair with another worker's beat; the
// ready comes only with a head. Beats come as tile-row pieces of a few rows, so most rows can fill,
// with random gaps, completions and output stalls. Every cycle the model's
// ready, valid and write must equal the RTL's. At the end the rows written
// must equal the beats applied in order, a completion must leave only after
// every beat accepted before it, and merges, hold expiries, row ends and full
// rows, held heads taken, and beats that a taken head turns away from merging
// must all have happened.

#include "VVX_dxa_row_buf_top.h"
#include "vl_simulator.h"
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>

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

static constexpr uint32_t kHold = ROW_HOLD;
static constexpr uint32_t kDepth = 2;
static constexpr uint32_t kRows = 16;
static constexpr uint32_t kBeats = 20000;

struct Beat {
  uint32_t addr = 0;
  uint64_t data = 0;
  uint32_t byteen = 0;
  uint32_t done = 0; // {last, bar}
  uint32_t meta = 0; // low 2 bits: core
  uint64_t seq = 0;  // newest input beat it carries
  bool row_end = false; // no more of the row follows (the newest beat's)
  bool last() const { return (done >> 1) & 1; }
  bool full() const { return byteen == 0xff; }
};

static vl_simulator<VVX_dxa_row_buf_top> sim;

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::mt19937 rng(11);
  auto chance = [&](uint32_t pct) { return (rng() % 100) < pct; };

  // Tile-row pieces: a 2-byte piece of one of a few rows, a whole row now
  // and then, mostly to core 0.
  std::deque<Beat> todo;
  uint32_t row = 0, piece = 0;
  for (uint64_t n = 0; n < kBeats; ++n) {
    Beat b;
    if (piece == 4 || chance(10)) {
      row = rng() % kRows;
      piece = 0;
    }
    b.addr = row;
    b.data = (uint64_t(rng()) << 32) | rng();
    b.byteen = chance(5) ? 0xffu : (0x3u << (2 * piece));
    // the row's last piece ends it, as a row-major beat that reaches the
    // row's end does; now and then a beat ends its row early
    b.row_end = (piece == 3) || chance(5);
    ++piece;
    b.done = (chance(4) ? 2u : 0u) | (rng() & 1);
    b.meta = (chance(90) ? 0u : 1u) | ((rng() & 1) << 2);
    b.seq = n;
    todo.push_back(b);
  }

  sim->in_valid = 0;
  sim->out_ready = 0;
  uint64_t tick = 0;
  tick = sim.reset(tick);
  tick = sim.step(tick, 2);

  std::deque<Beat> q; // the model's entries, head first
  uint32_t age = 0;
  uint32_t head_be = 0; // the head's byte enables, kept when it leaves
  bool full_r = false;  // the head filled its row, a cycle late
  uint8_t ref[kRows][8] = {}, got[kRows][8] = {};
  uint64_t accepted = 0, written = 0, merges = 0, expiries = 0, fulls = 0, row_ends = 0;
  uint64_t takes = 0, turned = 0; // held heads taken; beats a taken head turned away
  uint64_t done_in = 0, done_out = 0; // completions applied and written
  uint64_t out_seq_max = 0;
  bool any_out = false;
  uint32_t errors = 0, gap = 0;

  for (uint64_t cycle = 0; cycle < 200000 && (!todo.empty() || !q.empty()); ++cycle) {
    // inputs: a beat now and then, long gaps sometimes so a head expires
    if (gap) {
      --gap;
    } else if (chance(3)) {
      gap = kHold + (rng() % 4);
    }
    bool in_valid = !todo.empty() && !gap && chance(70);
    // the model, from the state at the start of the cycle
    bool head_go = !q.empty() && (q.size() >= 2 || q.front().last() || q.front().row_end || full_r || age == kHold);
    bool m_valid = !q.empty() && head_go;
    bool m_head = !q.empty();
    // a going head is taken most cycles, a held one now and then (as a
    // partner); no ready without a head
    bool out_ready = m_head && (m_valid ? chance(75) : chance(10));
    Beat in = in_valid ? todo.front() : Beat();
    sim->in_valid = in_valid;
    sim->in_addr = in.addr;
    sim->in_data = in.data;
    sim->in_byteen = in.byteen;
    sim->in_done = in.done;
    sim->in_meta = in.meta;
    sim->in_row_end = in.row_end;
    sim->out_ready = out_ready;
    sim->eval();

    bool m_ready = q.size() < kDepth;
    if (sim->in_ready != m_ready || sim->out_valid != m_valid || sim->out_head != m_head) {
      std::printf("cycle %lu: ready %d/%d valid %d/%d head %d/%d (rtl/model)\n", (unsigned long)cycle,
                  sim->in_ready, m_ready, sim->out_valid, m_valid, sim->out_head, m_head);
      if (++errors > 10) break;
    }
    if (out_ready) {
      const Beat &h = q.front();
      if (sim->out_addr != h.addr || sim->out_byteen != h.byteen || sim->out_done != h.done
          || sim->out_meta != h.meta || ((sim->out_data ^ h.data) & [&] {
               uint64_t m = 0;
               for (uint32_t b = 0; b < 8; ++b)
                 if ((h.byteen >> b) & 1) m |= 0xffull << (8 * b);
               return m;
             }())) {
        std::printf("cycle %lu: write differs (addr %x/%x byteen %02x/%02x done %x/%x)\n",
                    (unsigned long)cycle, sim->out_addr, h.addr, sim->out_byteen, h.byteen,
                    sim->out_done, h.done);
        if (++errors > 10) break;
      }
    }
    // completions are conserved: each one applied is written exactly once
    // (the RTL's own writes, whatever the model says)
    if (out_ready && ((sim->out_done >> 1) & 1)) ++done_out;
    bool pop = out_ready;
    bool accept = in_valid && m_ready;
    bool same_row = !q.empty() && q.back().addr == in.addr && (q.back().meta & 3) == (in.meta & 3);
    bool merge = accept && !(q.size() == 1 && (head_go || pop)) && same_row;
    if (pop && !m_valid) ++takes;
    if (accept && same_row && q.size() == 1 && !head_go && pop) ++turned;

    const size_t pre_size = q.size();
    const uint32_t pre_head_be = head_be;
    const bool push = accept && !merge;
    const bool shift = pop && pre_size >= 2;
    const bool push_head = push && (pre_size == 0 || (pop && pre_size == 1));
    if (pop) {
      const Beat &h = q.front();
      for (uint32_t b = 0; b < 8; ++b)
        if ((h.byteen >> b) & 1) got[h.addr][b] = uint8_t(h.data >> (8 * b));
      // writes leave in input order, so a completion follows every beat
      // accepted before it
      if (any_out && h.seq <= out_seq_max) {
        std::printf("cycle %lu: beat %lu written after beat %lu\n", (unsigned long)cycle,
                    (unsigned long)h.seq, (unsigned long)out_seq_max);
        ++errors;
      }
      if (!h.last() && !h.row_end && !full_r && q.size() == 1 && age == kHold) ++expiries;
      if (!h.last() && h.row_end && !full_r && q.size() == 1 && age < kHold) ++row_ends;
      if (h.full()) ++fulls;
      out_seq_max = std::max(out_seq_max, h.seq);
      any_out = true;
      ++written;
      q.pop_front();
    }
    if (accept) {
      for (uint32_t b = 0; b < 8; ++b)
        if ((in.byteen >> b) & 1) ref[in.addr][b] = uint8_t(in.data >> (8 * b));
      todo.pop_front();
      ++accepted;
      if (in.last()) ++done_in;
      if (merge) {
        Beat &h = q.back();
        for (uint32_t b = 0; b < 8; ++b) {
          if ((in.byteen >> b) & 1) {
            h.data = (h.data & ~(0xffull << (8 * b))) | (in.data & (0xffull << (8 * b)));
          }
        }
        h.byteen |= in.byteen;
        if (in.last()) h.done = in.done;
        h.row_end = in.row_end;
        h.seq = in.seq;
        ++merges;
      } else {
        q.push_back(in);
      }
    }
    if (!q.empty()) {
      head_be = q.front().byteen;
    }
    // the age restarts whenever a new entry becomes the head
    if (shift || push_head) {
      age = 0;
    } else if (pre_size != 0 && age != kHold) {
      ++age;
    }
    full_r = !(shift || push_head) && pre_size != 0 && pre_head_be == 0xff;
    tick = sim.step(tick, 2);
  }

  for (uint32_t r = 0; r < kRows; ++r) {
    for (uint32_t b = 0; b < 8; ++b) {
      if (ref[r][b] != got[r][b]) {
        std::printf("row %u byte %u: wrote %02x, expected %02x\n", r, b, got[r][b], ref[r][b]);
        ++errors;
      }
    }
  }
  if (accepted != kBeats || !q.empty()) {
    std::printf("%lu of %u beats taken, %zu left\n", (unsigned long)accepted, kBeats, q.size());
    ++errors;
  }
  if (done_out != done_in) {
    std::printf("%lu completions applied, %lu written\n", (unsigned long)done_in, (unsigned long)done_out);
    ++errors;
  }
  if (takes == 0 || turned == 0) {
    std::printf("no held head taken (%lu) or beat turned away by one (%lu): the stimulus misses a case\n",
                (unsigned long)takes, (unsigned long)turned);
    ++errors;
  }
  if (merges == 0 || expiries == 0 || fulls == 0 || row_ends == 0) {
    std::printf("no merge (%lu), hold expiry (%lu), full row (%lu) or early row end (%lu): the stimulus misses a case\n",
                (unsigned long)merges, (unsigned long)expiries, (unsigned long)fulls, (unsigned long)row_ends);
    ++errors;
  }
  std::printf("%lu beats, %lu writes, %lu completions, %lu merges, %lu hold expiries, %lu row ends, %lu full rows, "
              "%lu held heads taken, %lu beats turned away\n",
              (unsigned long)accepted, (unsigned long)written, (unsigned long)done_out, (unsigned long)merges,
              (unsigned long)expiries, (unsigned long)row_ends, (unsigned long)fulls,
              (unsigned long)takes, (unsigned long)turned);
  if (errors) {
    std::printf("FAILED: %u errors\n", errors);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
