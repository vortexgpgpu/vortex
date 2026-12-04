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

#include "vl_simulator.h"
#include "VVX_cta_dispatch_top.h"
#include <cstdio>
#include <deque>
#include <map>
#include <random>
#include <type_traits>
#include <vector>
#include "VX_config.h"
#include "VX_types.h"

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif

#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

static uint64_t timestamp = 0;
static bool trace_enabled = false;
static uint64_t trace_start_time = TRACE_START_TIME;
static uint64_t trace_stop_time  = TRACE_STOP_TIME;

double sc_time_stamp() {
  return timestamp;
}

bool sim_trace_enabled() {
  if (timestamp >= trace_start_time
   && timestamp < trace_stop_time)
    return true;
  return trace_enabled;
}

void sim_trace_enable(bool enable) {
  trace_enabled = enable;
}

static constexpr uint32_t clog2(uint32_t x) {
  uint32_t n = 0;
  while ((1u << n) < x) ++n;
  return n;
}

static constexpr uint32_t NT = VX_CFG_NUM_THREADS;
static constexpr uint32_t NW = VX_CFG_NUM_WARPS;
static constexpr uint32_t NL = VX_CFG_FETCH_WIDTH;
static constexpr uint32_t NW_WIDTH = clog2(NW) ? clog2(NW) : 1;
static constexpr uint32_t CTA_TID_WIDTH = (clog2(NW) + clog2(NT)) ? (clog2(NW) + clog2(NT)) : 1;
#ifdef KMU_LANE_PAYLOAD_ENABLE
static constexpr uint32_t PAYLOAD_BITS = KMU_LANE_PAYLOAD_BITS;
#else
static constexpr uint32_t PAYLOAD_BITS = 0;
#endif
static constexpr uint32_t LANE_BITS = (PAYLOAD_BITS > 3 * CTA_TID_WIDTH) ? PAYLOAD_BITS : 3 * CTA_TID_WIDTH;

// A bit range of a port, whether Verilator holds it as an integer or as a
// VlWide array of 32-bit words.
template <typename W>
static uint32_t word_of(const W& w, uint32_t k) {
  if constexpr (std::is_integral_v<W>) {
    return (k < sizeof(W) / 4 + (sizeof(W) < 4)) ? uint32_t(uint64_t(w) >> (32 * k)) : 0;
  } else {
    return w[k];
  }
}

template <typename W>
static uint32_t get_bits(const W& w, uint32_t off, uint32_t width) {
  uint64_t v = 0;
  for (uint32_t b = 0; b < width; ++b) {
    uint32_t i = off + b;
    v |= uint64_t((word_of(w, i / 32) >> (i % 32)) & 1) << b;
  }
  return uint32_t(v);
}

template <typename W>
static void set_bits(W& w, uint32_t off, uint32_t width, uint32_t value) {
  for (uint32_t b = 0; b < width; ++b) {
    uint32_t i = off + b;
    uint32_t bit = (value >> b) & 1;
    if constexpr (std::is_integral_v<W>) {
      w = W((uint64_t(w) & ~(uint64_t(1) << i)) | (uint64_t(bit) << i));
    } else {
      w[i / 32] = (w[i / 32] & ~(1u << (i % 32))) | (bit << (i % 32));
    }
  }
}

// A launch: a 1-D CTA of `lanes` threads, one warp or several, or, with a lane
// payload, one warp whose lanes start with `words`.
struct Launch {
  bool payload;
  uint32_t lanes;
  std::vector<uint32_t> words;
  uint32_t warps() const { return (lanes + NT - 1) / NT; }
};

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);

  vl_simulator<VVX_cta_dispatch_top> sim;
  std::mt19937 rng(7);

  uint64_t tick = 0;
  tick = sim.reset(tick);

  sim->in_PC          = 0x12345678;
  sim->in_cta_id      = 0;
  sim->in_block_idx_x = 0;
  sim->in_block_idx_y = 0;
  sim->in_block_idx_z = 0;
  sim->in_block_dim_y = 1;
  sim->in_block_dim_z = 1;
  sim->in_grid_dim_x  = 1;
  sim->in_grid_dim_y  = 1;
  sim->in_grid_dim_z  = 1;
  sim->in_param       = 0x87654321;
  sim->in_lmem_size   = 0;
  sim->in_warp_step_x = NT;
  sim->in_warp_step_y = 0;
  sim->in_warp_step_z = 0;
  sim->task_in_valid  = 0;
  sim->active_warps   = 0;
  sim->warp_done      = 0;
  sim->warp_done_wid  = 0;

  // Launches back to back: with a lane payload, a header then its payload
  // beat; payload and compute launches interleave, so a record is checked both
  // against a later launch's words and against a computed thread index. A
  // compute CTA of several warps fires them on several launch lanes.
  constexpr int NUM_LAUNCHES = 400;
  std::deque<Launch> to_send;
  for (int i = 0; i < NUM_LAUNCHES; ++i) {
    Launch l;
  #ifdef KMU_LANE_PAYLOAD_ENABLE
    l.payload = (rng() % 3) != 0;
  #else
    l.payload = false;
  #endif
    if (l.payload) {
      l.lanes = 4 * (1 + rng() % (NT / 4));
      for (uint32_t t = 0; t < NT; ++t) {
        l.words.push_back(t < l.lanes ? (rng() & ((1u << PAYLOAD_BITS) - 1)) : 0);
      }
    } else {
      l.lanes = 1 + rng() % (3 * NT);
    }
    to_send.push_back(l);
  }

  std::deque<std::pair<Launch, uint32_t>> accepted;  // launches accepted, warps left to fire
  std::map<uint32_t, std::deque<Launch>> expect;  // wid -> launches whose record is owed
  std::vector<int> warp_timer(NW, 0);
  bool payload_beat = false;
  int total_warps = 0;
  for (const auto& l : to_send) {
    total_warps += int(l.warps());
  }
  int records = 0, payload_records = 0;

  for (int cycle = 0; cycle < 200000 && (!to_send.empty() || !accepted.empty() || records < total_warps); ++cycle) {
    // drive the bus
    if (!to_send.empty()) {
      const Launch& l = to_send.front();
      sim->task_in_valid  = 1;
      sim->in_block_dim_x = l.lanes;
      sim->in_block_size  = l.lanes;
    #ifdef KMU_LANE_PAYLOAD_ENABLE
      sim->in_has_payload  = l.payload;
      sim->in_payload_beat = payload_beat;
      for (uint32_t t = 0; t < NT; ++t) {
        set_bits(sim->in_payload, t * PAYLOAD_BITS, PAYLOAD_BITS, l.payload ? l.words[t] : 0);
      }
    #endif
    } else {
      sim->task_in_valid = 0;
    }

    // warp retirement: a fired warp runs 20-80 cycles, and at most one warp
    // retires per cycle (the others that are due wait)
    sim->warp_done = 0;
    uint32_t active = 0;
    for (uint32_t w = 0; w < NW; ++w) {
      if (warp_timer[w] == 1 && !sim->warp_done) {
        warp_timer[w] = 0;
        sim->warp_done = 1;
        sim->warp_done_wid = w;
      } else if (warp_timer[w] > 1) {
        --warp_timer[w];
      }
      if (warp_timer[w] > 0) {
        active |= (1u << w);
      }
    }
    sim->active_warps = active;

    sim->eval();
    bool fire = sim->task_in_valid && sim->task_in_ready;

    for (uint32_t ln = 0; ln < NL; ++ln) {
      if (!((uint32_t(sim->cta_fire) >> ln) & 1))
        continue;
      uint32_t wid = get_bits(sim->cta_wid, ln * NW_WIDTH, NW_WIDTH);
      if (accepted.empty()) {
        std::printf("FAILED: cycle %d: warp %u fired with no accepted launch\n", cycle, wid);
        return 1;
      }
      expect[wid].push_back(accepted.front().first);
      if (--accepted.front().second == 0) {
        accepted.pop_front();
      }
      warp_timer[wid] = 20 + int(rng() % 60);
    }

    for (uint32_t ln = 0; ln < NL; ++ln) {
      if (!((uint32_t(sim->rec_write) >> ln) & 1))
        continue;
      uint32_t wid  = get_bits(sim->rec_wid, ln * NW_WIDTH, NW_WIDTH);
      uint32_t rank = get_bits(sim->rec_rank, ln * NW_WIDTH, NW_WIDTH);
      auto& q = expect[wid];
      if (q.empty()) {
        std::printf("FAILED: cycle %d: record for warp %u with no launch\n", cycle, wid);
        return 1;
      }
      Launch l = q.front();
      q.pop_front();
      uint32_t base = (ln * NT) * LANE_BITS;
      uint32_t first = rank * NT;
      for (uint32_t t = 0; t < NT && first + t < l.lanes; ++t) {
        if (l.payload) {
          uint32_t got = get_bits(sim->rec_lane, base + t * LANE_BITS, PAYLOAD_BITS);
          if (got != l.words[t]) {
            std::printf("FAILED: cycle %d: warp %u lane %u launch word 0x%x, expected 0x%x\n",
                        cycle, wid, t, got, l.words[t]);
            return 1;
          }
        } else {
          uint32_t got = get_bits(sim->rec_lane, base + t * LANE_BITS, CTA_TID_WIDTH);
          if (got != first + t) {
            std::printf("FAILED: cycle %d: warp %u (rank %u) lane %u thread index %u, expected %u\n",
                        cycle, wid, rank, t, got, first + t);
            return 1;
          }
        }
      }
      ++records;
      payload_records += l.payload;
    }

    if (fire) {
      const Launch& l = to_send.front();
      if (l.payload && !payload_beat) {
        payload_beat = true;      // the header: its payload beat follows
      } else {
        accepted.push_back({l, l.warps()});
        to_send.pop_front();
        payload_beat = false;
      }
    }

    tick = sim.step(tick, 2);
    timestamp = tick;
  }

#ifdef KMU_LANE_PAYLOAD_ENABLE
  if (payload_records == 0) {
    std::printf("FAILED: no launch with a lane payload was checked\n");
    return 1;
  }
#endif
  if (records != total_warps) {
    std::printf("FAILED: %d of %d warps wrote their record\n", records, total_warps);
    return 1;
  }
  std::printf("PASSED: %d launches, %d warp records (%d with a lane payload) on %u launch lane(s), every lane checked\n",
              NUM_LAUNCHES, records, payload_records, NL);
  return 0;
}
