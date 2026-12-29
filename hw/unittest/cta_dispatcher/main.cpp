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

// CTA dispatcher test: random CTAs (1D/2D blocks, partial last warps, shared
// memory footprints, context switches) against random warp lifetimes, with
// every launch checked against a model of the dispatch rules:
//  - a launched warp is free (not active) and belongs to its lane (wid % lanes);
//  - a CTA launches ceil(block_size / NUM_THREADS) warps, ranks 0..n-1 once,
//    rank r full unless it is the last of a partial block;
//  - each lane's thread indices are the rank's, linearized over block_dim;
//  - a CTA's rank r runs on issue slice (s0 + r) % ISSUE_WIDTH, s0 the slice
//    of its rank 0, and its ranks launch in order: the ranks launched in a
//    cycle are consecutive, and none launches before a lower rank;
//  - a warp asks for the startup stub exactly when its mask holds a lane the
//    slot has not run in this context;
//  - kernels of random register counts (VX_DCR_KMU_NUM_REGS: 0, above the set,
//    or 1..NUM_RV_REGS) run one after another on a drained core, as the
//    command processor runs them; a launched warp's slot is one whose register
//    set fits (the first min(NUM_WARPS, GPR_ROWS / R * collectors), R rounded
//    up to whole rows of every bank), each CTA fits, and the layout and the
//    resident count are the kernel's;
//  - with a lane payload (KMU_LANE_PAYLOAD_ENABLE), payload launches (a header
//    beat, then its payload beat) interleave with the compute ones, and each
//    lane of a payload launch's warp starts with its launch word instead;
//  - every CTA completes.

#include "VVX_cta_dispatch_top.h"
#include "VX_config.h"
#include "VX_types.h"
#include "vl_simulator.h"
#include <algorithm>
#include <deque>
#include <iostream>
#include <map>
#include <random>
#include <vector>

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

static constexpr int clog2(int n) {
  int r = 0;
  while ((1 << r) < n) {
    ++r;
  }
  return r;
}

static constexpr int NW = VX_CFG_NUM_WARPS;
static constexpr int NT = VX_CFG_NUM_THREADS;
static constexpr int NL = VX_CFG_FETCH_WIDTH;
static constexpr int NS = VX_CFG_ISSUE_WIDTH;
static constexpr int NW_WIDTH = clog2(NW) > 0 ? clog2(NW) : 1;
static constexpr int TID_W = (clog2(NW) + clog2(NT)) > 0 ? (clog2(NW) + clog2(NT)) : 1;
#ifdef KMU_LANE_PAYLOAD_ENABLE
static constexpr int PAYLOAD_BITS = KMU_LANE_PAYLOAD_BITS;
#else
static constexpr int PAYLOAD_BITS = 0;
#endif
// a lane's launch word: its thread indices {z, y, x}, or a lane payload word
static constexpr int LANE_BITS = (PAYLOAD_BITS > 3 * TID_W) ? PAYLOAD_BITS : 3 * TID_W;

// Register-file occupancy (VX_cta_dispatch warp_fits): warps interleave over
// the operand collectors, and a warp's set is its register count rounded up to
// whole rows of every bank (at least 4).
static constexpr int GPR_NC = VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS;
static constexpr int SET_REGS = VX_CFG_NUM_RV_REGS;
static constexpr int GPR_ALIGN = (VX_CFG_NUM_GPR_BANKS > 4) ? VX_CFG_NUM_GPR_BANKS : 4;
// the register count the KMU latches from a VX_DCR_KMU_NUM_REGS value
static int kmu_regs(uint32_t dcr) {
  return (dcr == 0 || dcr > uint32_t(SET_REGS)) ? SET_REGS : int(dcr);
}
static int set_regs(int regs) {
  return (regs + GPR_ALIGN - 1) / GPR_ALIGN * GPR_ALIGN;
}
// the warp slots whose register sets fit: the first this many
static int fit_warps(int regs) {
  return std::min(NW, int(VX_CFG_GPR_ROWS / set_regs(regs)) * GPR_NC);
}

// bit field of a Verilator signal, scalar or wide
template <typename T>
static uint64_t bits(const T &v, int lo, int w) {
  return (uint64_t(v) >> lo) & ((w >= 64) ? ~0ull : ((1ull << w) - 1));
}
template <std::size_t N>
static uint64_t bits(const VlWide<N> &v, int lo, int w) {
  uint64_t r = 0;
  for (int i = 0; i < w; ++i) {
    int b = lo + i;
    r |= uint64_t((v[b / 32] >> (b % 32)) & 1) << i;
  }
  return r;
}
template <typename T>
static void set_bits(T &v, int lo, int w, uint64_t x) {
  for (int i = 0; i < w; ++i) {
    int b = lo + i;
    if ((x >> i) & 1) {
      v |= T(1) << b;
    } else {
      v &= ~(T(1) << b);
    }
  }
}
template <std::size_t N>
static void set_bits(VlWide<N> &v, int lo, int w, uint64_t x) {
  for (int i = 0; i < w; ++i) {
    int b = lo + i;
    uint32_t m = 1u << (b % 32);
    v[b / 32] = ((x >> i) & 1) ? (v[b / 32] | m) : (v[b / 32] & ~m);
  }
}

struct Cta {
  int bs, bdx, bdy, nwarps, launched = 0, recorded = 0;
  std::vector<int> rank_seen;
  // the launch cycle of each rank
  std::vector<int> rank_group;
  bool payload = false; // one warp whose lanes start with `words`
  std::vector<uint32_t> words;
};

static int errors = 0;
#define CHECK(cond, msg)                                            \
  do {                                                              \
    if (!(cond)) {                                                  \
      if (errors < 20) {                                            \
        std::cout << "cycle " << cycle << ": " << msg << std::endl; \
      }                                                             \
      ++errors;                                                     \
    }                                                               \
  } while (0)

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  unsigned seed = 1;
  int num_ctas = 2000;
  for (int i = 1; i < argc; ++i) {
    std::string a(argv[i]);
    if (a.rfind("--seed=", 0) == 0) {
      seed = std::stoul(a.substr(7));
    }
    if (a.rfind("--ctas=", 0) == 0) {
      num_ctas = std::stoi(a.substr(7));
    }
  }
  std::mt19937 rng(seed);

  vl_simulator<VVX_cta_dispatch_top> sim;
  uint64_t tick = 0;

  sim->task_in_valid = 0;
  sim->in_PC          = 0x12345678;
  sim->in_cta_id      = 0;
  sim->in_block_idx_x = 0;
  sim->in_block_idx_y = 0;
  sim->in_block_idx_z = 0;
  sim->in_block_dim_z = 1;
  sim->in_grid_dim_x = 1;
  sim->in_grid_dim_y = 1;
  sim->in_grid_dim_z  = 1;
  sim->in_param = 0x87654321;
  sim->in_warp_step_z = 0;
  sim->in_ctx_id = 0;
  sim->in_num_regs = 0;
  sim->active_warps   = 0;
  sim->warp_done      = 0;
  sim->warp_done_wid  = 0;
  tick = sim.reset(tick);

  // warp state: 0 free, >0 cycles to live, -1 retired but not yet reported
  std::vector<int> life(NW, 0);
  // launched last cycle: active from the next
  std::vector<bool> fresh(NW, false);
  std::deque<int> done_q;
  std::vector<int> warp_cta(NW, -1);
  std::vector<uint64_t> warp_tmask(NW, 0);
  std::vector<int> fire_group(NW, -1);
  std::vector<uint64_t> init_lanes(NW, 0);
  std::vector<Cta> ctas;
  // per launch cycle: its warps; checked once every rank of the group is
  // recorded
  std::map<int, std::vector<int>> groups;
  std::map<int, int> group_left;
  int next_group = 0;
  int cur_ctx = 0, req_ctx = 0;
  bool pending = false;
  bool payload_beat = false; // the header of a payload launch was taken
  int payload_ctas = 0;
  int accepted = 0, completed_warps = 0, total_warps = 0;
  // the last admitted CTA's warps and register fit, the fitting warps free in
  // the last cycle, and the cycles the idle ready was high
  int last_nwarps = 0, last_fit = NW, prev_free = NW, idle_ready_cycles = 0, quiet_cycles = 0;
  const uint64_t all_t = (NT >= 64) ? ~0ull : ((1ull << NT) - 1);
  // the running kernel: its DCR register count, the count the dispatcher
  // takes from it, the warps that fit, and the CTAs it has left
  uint32_t k_dcr = 0;
  int k_regs = SET_REGS, k_fit = fit_warps(SET_REGS), k_left = 0, kernels = 0;
  std::map<int, int> fit_kernels; // fit -> kernels run with it

  int cycle = 0;
  for (; cycle < 4000000; ++cycle) {
    if (!pending && accepted < num_ctas && k_left == 0) {
      // a new kernel starts on a drained core
      bool drained = !sim->busy && done_q.empty() && groups.empty();
      for (int w = 0; w < NW; ++w) {
        drained &= (life[w] == 0);
      }
      if (drained) {
        switch (rng() % 6) {
        case 0:
          k_dcr = 0;
          break; // every register
        case 1:
          k_dcr = SET_REGS + 1 + rng() % 64;
          break; // saturates to every register
        default:
          k_dcr = 1 + rng() % SET_REGS;
          break;
        }
        k_regs = kmu_regs(k_dcr);
        k_fit = fit_warps(k_regs);
        k_left = 1 + rng() % 60;
        ++kernels;
        ++fit_kernels[k_fit];
      }
    }
    if (!pending && accepted < num_ctas && k_left > 0 && (rng() % 3 == 0)) {
      Cta c;
#ifdef KMU_LANE_PAYLOAD_ENABLE
      c.payload = (NT >= 4) && (rng() % 3 == 0);
#endif
      int bs;
      switch (c.payload ? 4 : (rng() % 4)) {
      case 4:
        bs = 4 * (1 + rng() % (NT / 4));
        break;
      case 0:
        bs = 1 + rng() % NT;
        break;
      case 1:
        bs = 1 + rng() % (NL * NT * 2);
        break;
      case 2:
        bs = 1 + rng() % (k_fit * NT);
        break;
      default:
        bs = NT * (1 + rng() % k_fit);
        break;
      }
      // a CTA's warps are resident at once: it fits the register file
      if (bs > k_fit * NT) {
        bs = k_fit * NT;
      }
      int bdx = bs, bdy = 1;
      if (!c.payload && rng() % 3 == 0) {
        for (int d = 2; d <= 16; ++d) {
          if (bs % d == 0 && (rng() % 2)) {
            bdx = bs / d;
            bdy = d;
            break;
          }
        }
      }
      sim->in_block_dim_x = bdx;
      sim->in_block_dim_y = bdy;
      sim->in_block_size = bs;
      sim->in_warp_step_x = NT % bdx;
      sim->in_warp_step_y = (NT / bdx) % bdy;
      sim->in_lmem_size = (rng() % 3 == 0) ? (rng() % (1 << VX_CFG_LMEM_LOG_SIZE)) : 0;
      if (rng() % 40 == 0) {
        req_ctx = (req_ctx + 1) & 0xff;
      }
      sim->in_ctx_id = req_ctx;
      sim->in_num_regs = k_dcr;
      --k_left;
#ifdef KMU_LANE_PAYLOAD_ENABLE
      sim->in_has_payload = c.payload;
      sim->in_payload_beat = 0;
      for (int t = 0; t < NT; ++t) {
        uint32_t word = (c.payload && t < bs) ? uint32_t(rng() & ((1u << PAYLOAD_BITS) - 1)) : 0;
        c.words.push_back(word);
        set_bits(sim->in_payload, t * PAYLOAD_BITS, PAYLOAD_BITS, word);
      }
#endif
      sim->task_in_valid = 1;
      pending = true;
      c.bs = bs;
      c.bdx = bdx;
      c.bdy = bdy;
      c.nwarps = (bs + NT - 1) / NT;
      c.rank_seen.assign(c.nwarps, -1);
      c.rank_group.assign(c.nwarps, -1);
      ctas.push_back(c);
    }

    // one retirement per cycle; a warp stays active until it is reported
    sim->warp_done = 0;
    if (!done_q.empty() && (rng() % 4 != 0)) {
      int w = done_q.front();
      done_q.pop_front();
      sim->warp_done = 1;
      sim->warp_done_wid = w;
      life[w] = 0;
      ++completed_warps;
    }
    // as in the core, a launched warp shows active two cycles after its pick:
    // not in the cycle its launch is seen
    for (int w = 0; w < NW; ++w) {
      set_bits(sim->active_warps, w, 1, (life[w] != 0) && !fresh[w]);
      fresh[w] = false;
    }

    sim->eval();
    bool accept = sim->task_in_valid && sim->task_in_ready;
    // With nothing presented, ready is the idle ready a launch router binds a
    // grid's tail CTA by: it may be high only where a CTA of the last admitted
    // size could start now. The dispatcher registers its free-warp count, so
    // it answers from the last cycle's free fitting warps.
    if (!sim->task_in_valid && sim->task_in_ready) {
      CHECK(prev_free >= last_nwarps, "idle ready with " << prev_free << " free warps for a CTA of " << last_nwarps);
      ++idle_ready_cycles;
    }
    // and a drained core, every warp exited and reported a few cycles ago,
    // can start one
    bool quiet = !sim->busy && done_q.empty();
    for (int w = 0; w < NW; ++w) {
      quiet &= (life[w] == 0);
    }
    quiet_cycles = quiet ? (quiet_cycles + 1) : 0;
    if (!sim->task_in_valid && quiet_cycles > 8) {
      CHECK(sim->task_in_ready, "a drained core's idle ready is low");
    }
    prev_free = 0;
    for (int w = 0; w < last_fit; ++w) {
      prev_free += (life[w] == 0);
    }
    tick = sim.step(tick, 2);
    ++timestamp;
    if (accept && ctas.back().payload && !payload_beat) {
      // the header was taken: its payload beat follows
      payload_beat = true;
#ifdef KMU_LANE_PAYLOAD_ENABLE
      sim->in_payload_beat = 1;
#endif
      accept = false;
    }
    if (accept) {
      payload_beat = false;
#ifdef KMU_LANE_PAYLOAD_ENABLE
      sim->in_has_payload = 0;
      sim->in_payload_beat = 0;
#endif
      sim->task_in_valid = 0;
      pending = false;
      ++accepted;
      last_nwarps = ctas.back().nwarps;
      last_fit = k_fit;
      if (req_ctx != cur_ctx) {
        cur_ctx = req_ctx;
        std::fill(init_lanes.begin(), init_lanes.end(), 0);
      }
    }

    for (int w = 0; w < NW; ++w) {
      if (life[w] > 0 && --life[w] == 0) {
        life[w] = -1;
        done_q.push_back(w);
      }
    }

    // launches (registered outputs, visible after the edge)
    std::vector<int> fired;
    for (int l = 0; l < NL; ++l) {
      if (!bits(sim->cta_fire, l, 1)) {
        continue;
      }
      int w = int(bits(sim->cta_wid, l * NW_WIDTH, NW_WIDTH));
      uint64_t tm = bits(sim->cta_tmask, l * NT, NT);
      int c = accepted - 1;
      CHECK(c >= 0, "launch before any CTA");
      CHECK(w % NL == l, "lane " << l << " launched warp " << w);
      CHECK(life[w] == 0, "warp " << w << " launched while active");
      CHECK(w < k_fit, "warp " << w << " launched past the " << k_fit << " warps that fit " << k_regs << " registers");
      CHECK(int(sim->layout_size4) * 4 == set_regs(k_regs),
            "layout of " << int(sim->layout_size4) * 4 << " registers, expected " << set_regs(k_regs));
      CHECK(int(sim->resident_warps) == k_fit, "resident warps " << int(sim->resident_warps) << ", expected " << k_fit);
      for (int v = 0; v < NW; ++v) {
        CHECK(bits(sim->resident_mask, v, 1) == uint64_t(v < k_fit), "resident mask bit " << v);
      }
      CHECK(tm != 0 && ((tm & (tm + 1)) == 0), "tmask not a prefix mask");
      bool need_init = (tm & ~init_lanes[w]) != 0;
      CHECK(bool(bits(sim->cta_init, l, 1)) == need_init, "warp " << w << " init " << bits(sim->cta_init, l, 1) << " expected " << need_init);
      init_lanes[w] |= tm;
      // a warp outlives its record's write (TID_STAGES <= NUM_THREADS cycles)
      life[w] = NT + 2 + rng() % ((rng() % 4 == 0) ? 300 : 40);
      fresh[w] = true;
      warp_cta[w] = c;
      warp_tmask[w] = tm;
      fire_group[w] = next_group;
      fired.push_back(w);
      if (c >= 0) {
        ++ctas[c].launched;
      }
      ++total_warps;
    }
    if (!fired.empty()) {
      groups[next_group] = fired;
      group_left[next_group] = int(fired.size());
      ++next_group;
    }

    // warp records
    for (int l = 0; l < NL; ++l) {
      if (!bits(sim->rec_write, l, 1)) {
        continue;
      }
      int w = int(bits(sim->rec_wid, l * NW_WIDTH, NW_WIDTH));
      int r = int(bits(sim->rec_rank, l * NW_WIDTH, NW_WIDTH));
      int c = warp_cta[w];
      CHECK(c >= 0 && fire_group[w] >= 0, "record of warp " << w << " never launched");
      if (c < 0 || fire_group[w] < 0) {
        continue;
      }
      Cta &cta = ctas[c];
      CHECK(r < cta.nwarps, "rank " << r << " of " << cta.nwarps);
      if (r < cta.nwarps) {
        CHECK(cta.rank_seen[r] < 0, "rank " << r << " launched twice");
        cta.rank_seen[r] = w;
        cta.rank_group[r] = fire_group[w];
      }
      bool full = (r < cta.bs / NT);
      uint64_t exp_tm = full ? all_t : ((1ull << (cta.bs % NT)) - 1);
      CHECK(warp_tmask[w] == exp_tm, "rank " << r << " tmask " << std::hex << warp_tmask[w] << " expected " << exp_tm << std::dec);
      for (int i = 0; i < NT; ++i) {
        if (!((exp_tm >> i) & 1)) {
          continue;
        }
        int lane_lo = (l * NT + i) * LANE_BITS;
        if (cta.payload) {
          uint64_t word = bits(sim->rec_lane, lane_lo, PAYLOAD_BITS);
          CHECK(word == cta.words[i], "payload warp " << w << " lane " << i << " word 0x" << std::hex << word
                                                      << " expected 0x" << cta.words[i] << std::dec);
          continue;
        }
        int lin = r * NT + i;
        int x = lin % cta.bdx, y = (lin / cta.bdx) % cta.bdy, z = lin / (cta.bdx * cta.bdy);
        uint64_t tid = bits(sim->rec_lane, lane_lo, 3 * TID_W);
        uint64_t m = (1ull << TID_W) - 1;
        CHECK((tid & m) == uint64_t(x) && ((tid >> TID_W) & m) == uint64_t(y) && ((tid >> (2 * TID_W)) & m) == uint64_t(z),
              "rank " << r << " thread " << i << " index");
      }
      ++cta.recorded;
      bool ranked = std::find(cta.rank_seen.begin(), cta.rank_seen.end(), -1) == cta.rank_seen.end();
      if (cta.recorded == cta.nwarps && ranked) {
        // rank r on slice (s0 + r) % ISSUE_WIDTH, ranks launched in order
        int s0 = cta.rank_seen[0] % NS;
        for (int k = 0; k < cta.nwarps; ++k) {
          CHECK(cta.rank_seen[k] % NS == (s0 + k) % NS,
                "rank " << k << " on slice " << cta.rank_seen[k] % NS << " expected " << (s0 + k) % NS);
          CHECK(k == 0 || cta.rank_group[k] >= cta.rank_group[k - 1], "rank " << k << " launched before rank " << k - 1);
        }
      }
      payload_ctas += cta.payload;
      int g = fire_group[w];
      if (--group_left[g] == 0) {
        // the ranks launched in one cycle are consecutive
        std::vector<int> rk;
        for (int gw : groups[g]) {
          for (int k = 0; k < cta.nwarps; ++k) {
            if (cta.rank_seen[k] == gw && cta.rank_group[k] == g) {
              rk.push_back(k);
            }
          }
        }
        CHECK(rk.size() == groups[g].size(), "launch group warp has no rank in its CTA");
        std::sort(rk.begin(), rk.end());
        for (size_t k = 1; k < rk.size(); ++k) {
          CHECK(rk[k] == rk[k - 1] + 1, "launch group ranks not consecutive");
        }
        groups.erase(g);
        group_left.erase(g);
      }
      fire_group[w] = -1;
    }

    if (accepted == num_ctas && !pending && !sim->busy && done_q.empty()) {
      bool idle = true;
      for (int w = 0; w < NW; ++w) {
        idle &= (life[w] == 0);
      }
      if (idle && groups.empty()) {
        break;
      }
    }
  }

  CHECK(accepted == num_ctas, "only " << accepted << " of " << num_ctas << " CTAs accepted");
  CHECK(idle_ready_cycles > 0, "the idle ready was never high");
  // a register file that holds fewer warps of a full set than of a small one
  // ran kernels at more than one fit
  if (fit_warps(SET_REGS) < fit_warps(1)) {
    CHECK(fit_kernels.size() > 1, "every kernel ran at one register fit");
  }
#ifdef KMU_LANE_PAYLOAD_ENABLE
  CHECK(NT < 4 || payload_ctas > 0, "no launch with a lane payload was checked");
#endif
  for (size_t c = 0; c < ctas.size() && c < size_t(accepted); ++c) {
    CHECK(ctas[c].launched == ctas[c].nwarps, "CTA " << c << " launched " << ctas[c].launched << " of " << ctas[c].nwarps);
    CHECK(ctas[c].recorded == ctas[c].nwarps, "CTA " << c << " recorded " << ctas[c].recorded << " of " << ctas[c].nwarps);
  }

  std::cout << "lanes " << NL << ", warps " << NW << ", threads " << NT << ", seed " << seed
            << ", rows " << VX_CFG_GPR_ROWS << ", banks " << VX_CFG_NUM_GPR_BANKS
            << ": " << accepted << " CTAs (" << payload_ctas << " with a lane payload), " << total_warps << " warps, "
            << kernels << " kernels (fits:";
  for (auto &f : fit_kernels) {
    std::cout << " " << f.first << "x" << f.second;
  }
  std::cout << "), " << cycle << " cycles, " << errors << " errors" << std::endl;
  if (errors) {
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
