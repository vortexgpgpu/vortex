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
#include "VVX_kmu_top.h"
#include <iostream>
#include "VX_config.h"
#include "VX_types.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <algorithm>
#include <lmem_slot.h>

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

template <typename T>
int write_dcr(vl_simulator<T>& sim, const int addr, const int value, int tick) {
    sim->dcr_req_valid = 1;
    sim->dcr_req_rw    = 1;
    sim->dcr_req_addr  = addr;
    sim->dcr_req_data  = value;
    tick = sim.step(tick, 2);
    sim->dcr_req_valid = 0;
    sim->dcr_req_rw    = 0;
    return tick;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);

  vl_simulator<VVX_kmu_top> sim;
  int tick = 0;

  int dummy_pc    = 0x12345678;
  int dummy_param = 0x87654321;
  int dummy_grid[3]  = {3, 3, 3};
  int dummy_block[3] = {5, 5, 6};

  // Reset first so all internal state initializes cleanly
  tick = sim.reset(tick);
  sim->start         = 0;
  sim->dcr_req_valid = 0;
  sim->dcr_req_rw    = 0;

  // Write kernel configuration DCRs after reset
  tick = write_dcr(sim, VX_DCR_KMU_STARTUP_ADDR0, dummy_pc,       tick);
  tick = write_dcr(sim, VX_DCR_KMU_STARTUP_ARG0,  dummy_param,    tick);
  tick = write_dcr(sim, VX_DCR_KMU_GRID_DIM_X,    dummy_grid[0],  tick);
  tick = write_dcr(sim, VX_DCR_KMU_GRID_DIM_Y,    dummy_grid[1],  tick);
  tick = write_dcr(sim, VX_DCR_KMU_GRID_DIM_Z,    dummy_grid[2],  tick);
  tick = write_dcr(sim, VX_DCR_KMU_BLOCK_DIM_X,   dummy_block[0], tick);
  tick = write_dcr(sim, VX_DCR_KMU_BLOCK_DIM_Y,   dummy_block[1], tick);
  tick = write_dcr(sim, VX_DCR_KMU_BLOCK_DIM_Z,   dummy_block[2], tick);
  tick = write_dcr(sim, VX_DCR_KMU_BLOCK_SIZE,     dummy_block[0] * dummy_block[1] * dummy_block[2], tick);
  tick = write_dcr(sim, VX_DCR_KMU_WARP_STEP_X,   VX_CFG_NUM_THREADS, tick);

  sim->kick_ready = 1;
  sim->pm_valid   = 0;
  sim->pm_eop     = 0;
  sim->pm_tag     = 0;
  sim->out_ready  = 1;

  // Pulse start for one cycle to arm KMU dispatch
  sim->start = 1;
  tick = sim.step(tick, 2);
  sim->start = 0;

  // Run enough cycles to observe full CTA dispatch
  tick = sim.step(tick, 200);
  if (sim->busy) {
    std::printf("FAILED: the first launch did not drain\n");
    return 1;
  }

  // Every launch, compute or draw, takes the next 8-bit context: VX_cta_dispatch
  // keys a slot's startup record on it, so no two consecutive launches may share
  // one, through the wrap. A draw (grid-less start) hands its context to the
  // raster engines with its kick; their fragment launches belong to that draw.
  // As the host does, each launch starts once the previous one has drained; a
  // compute launch is one CTA, and every other draw's kick is held off a while.
  tick = write_dcr(sim, VX_DCR_KMU_GRID_DIM_Y, 1, tick);
  tick = write_dcr(sim, VX_DCR_KMU_GRID_DIM_Z, 1, tick);
  int prev = sim->ctx_id;
  int draws = 0;
  for (int i = 0; i < 600; ++i) {
    const bool draw = (i % 3) == 1;
    const bool stall = draw && (i % 2) == 0;
    tick = write_dcr(sim, VX_DCR_KMU_GRID_DIM_X, draw ? 0 : 1, tick);
    sim->kick_ready = stall ? 0 : 1;
    sim->start = 1;
    tick = sim.step(tick, 2);
    sim->start = 0;
    const int ctx = sim->ctx_id;
    if (ctx != ((prev + 1) & 0xff)) {
      std::printf("FAILED: launch %d: context %d after %d\n", i, ctx, prev);
      return 1;
    }
    if (draw) {
      ++draws;
      for (int c = 0; c < (stall ? 6 : 1); ++c) {
        if (!sim->kick_valid || sim->kick_ctx_id != ctx) {
          std::printf("FAILED: launch %d: draw kick valid=%d context %d, launch context %d\n",
                      i, sim->kick_valid, sim->kick_ctx_id, ctx);
          return 1;
        }
        if (stall) {
          tick = sim.step(tick, 2);
        }
      }
      sim->kick_ready = 1;
    } else if (sim->kick_valid) {
      std::printf("FAILED: launch %d: compute launch raised a draw kick\n", i);
      return 1;
    }
    for (int c = 0; sim->busy; ++c) {
      if (c == 100) {
        std::printf("FAILED: launch %d (%s) did not drain\n", i, draw ? "draw" : "compute");
        return 1;
      }
      tick = sim.step(tick, 2);
    }
    prev = ctx;
  }
  // The merge's message lock: a second master sends header-then-payload
  // messages while the KMU streams a 64-CTA grid, under a random output ready.
  // A header must be followed on the merged stream by its own payload beat,
  // with nothing between them, and every beat of both masters must arrive.
  {
    std::mt19937 rng(11);
    sim->kick_ready = 1;
    tick = write_dcr(sim, VX_DCR_KMU_GRID_DIM_X, 64, tick);
    sim->start = 1;
    tick = sim.step(tick, 2);
    sim->start = 0;
    const int num_msgs = 200;
    int sent = 0;          // master beats accepted
    int got_master = 0, got_kmu = 0;
    bool open_msg = false; // a header was output; its payload beat must be next
    int open_tag = 0;
    for (int c = 0; c < 20000 && (sent < 2 * num_msgs || sim->busy || sim->out_valid); ++c) {
      // the master holds valid from a header through its payload beat
      bool mid = (sent % 2) == 1;
      sim->pm_valid  = (sent < 2 * num_msgs) && (mid || (rng() % 3) != 0);
      sim->pm_eop    = mid;
      sim->pm_tag    = sent;
      sim->out_ready = (rng() % 4) != 0;
      sim->eval();
      if (sim->pm_valid && sim->pm_ready) {
        ++sent;
      }
      if (sim->out_valid && sim->out_ready) {
        bool master = (sim->out_kind != 0);
        if (open_msg) {
          if (!master || !sim->out_eop || sim->out_tag != open_tag + 1) {
            std::printf("FAILED: a %s beat (tag %d, eop %d) came between header %d and its payload beat\n",
                        master ? "master" : "KMU", int(sim->out_tag), int(sim->out_eop), open_tag);
            return 1;
          }
          open_msg = false;
        } else if (master) {
          if (sim->out_eop || (sim->out_tag % 2) != 0) {
            std::printf("FAILED: master beat %d (eop %d) out of order\n", int(sim->out_tag), int(sim->out_eop));
            return 1;
          }
          open_msg = true;
          open_tag = sim->out_tag;
        }
        if (master) {
          ++got_master;
        } else {
          ++got_kmu;
        }
      }
      tick = sim.step(tick, 2);
    }
    if (got_master != 2 * num_msgs || got_kmu != 64) {
      std::printf("FAILED: merged stream carried %d master beats (of %d) and %d CTAs (of 64)\n",
                  got_master, 2 * num_msgs, got_kmu);
      return 1;
    }
  }

  // The launch tail is the grid's last wave: the cores times the CTAs a core
  // holds at once, by LMEM slots and by the warps whose registers fit (every
  // warp slot if a CTA fits none). Each grid's CTAs carry `tail` exactly from
  // that many before its end; a start right after a wave DCR write marks the
  // whole grid.
  int waves = 0;
  {
    sim->pm_valid  = 0;
    sim->out_ready = 1;
    sim->kick_ready = 1;
    const int nc = VX_CFG_NUM_CLUSTERS * VX_CFG_NUM_CORES;
    const int nw = VX_CFG_NUM_WARPS, nt = VX_CFG_NUM_THREADS;
    const int gpr_nc = VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS;
    const int align = (VX_CFG_NUM_GPR_BANKS > 4) ? VX_CFG_NUM_GPR_BANKS : 4;
    const int rv_regs = VX_CFG_NUM_RV_REGS;
    std::mt19937 rng(5);
    for (int t = 0; t < 40; ++t) {
      int regs  = (t % 5 == 0) ? 0 : 1 + int(rng() % rv_regs);
      int warps = 1 + int(rng() % ((t % 7 == 0) ? 2 * nw : nw));
      int bsize = (warps - 1) * nt + 1 + int(rng() % nt);
      int lmem  = (t % 3 == 0) ? 0 : int(rng() % VX_CFG_LMEM_SIZE);
      int grid  = 1 + int(rng() % (3 * nw));
      bool hurry = (t % 11 == 10);
      tick = write_dcr(sim, VX_DCR_KMU_GRID_DIM_X, grid, tick);
      tick = write_dcr(sim, VX_DCR_KMU_NUM_REGS, regs, tick);
      tick = write_dcr(sim, VX_DCR_KMU_LMEM_SIZE, lmem, tick);
      tick = write_dcr(sim, VX_DCR_KMU_BLOCK_SIZE, bsize, tick);
      if (!hurry) {
        tick = sim.step(tick, 2 * (nw + 8));
      }
      int r = (regs == 0 || regs > rv_regs) ? rv_regs : regs;
      int set = (r + align - 1) / align * align;
      int fit = std::min(nw, int(VX_CFG_GPR_ROWS / set) * gpr_nc);
      uint32_t stride = vortex::lmem_slot_pitch(lmem);
      int slots = (stride == 0) ? nw : std::max(1, std::min(nw, int(VX_CFG_LMEM_SIZE / stride)));
      int cta_warps = (bsize + nt - 1) / nt;
      int ctas = std::min(slots, fit / cta_warps);
      int wave = hurry ? grid : nc * ((ctas == 0) ? nw : ctas);
      sim->start = 1;
      tick = sim.step(tick, 2);
      sim->start = 0;
      int seen = 0;
      for (int c = 0; c < 10 * grid + 100 && seen < grid; ++c) {
        sim->eval();
        if (sim->out_valid && sim->out_ready && sim->out_kind == 0) {
          bool exp = (grid - seen) <= wave;
          if (bool(sim->out_tail) != exp) {
            std::printf("FAILED: grid %d, %d regs, %d warps, %d B: CTA %d tail %d, expected %d (wave %d)\n",
                        grid, regs, cta_warps, lmem, seen, int(sim->out_tail), int(exp), wave);
            return 1;
          }
          ++seen;
        }
        tick = sim.step(tick, 2);
      }
      if (seen != grid) {
        std::printf("FAILED: grid %d sent %d CTAs\n", grid, seen);
        return 1;
      }
      ++waves;
    }
  }

  std::printf("PASSED: 600 launches (%d draws, half held off), each in the next context; "
              "200 header-payload messages merged with a 64-CTA grid, never split; "
              "%d grids tail-marked from their last wave\n", draws, waves);
  return 0;
}