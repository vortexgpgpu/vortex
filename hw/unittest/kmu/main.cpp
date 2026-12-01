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
  std::printf("PASSED: 600 launches (%d draws, half held off), each in the next context\n", draws);
  return 0;
}