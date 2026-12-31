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

// The local memory's arbitration between warp passes and DMA row accesses.
// A DMA row read is kept valid every cycle (a tensor unit refilling its
// operands) while block 0 lane 0 loads:
// - one load must return within a few cycles: a pass ready to go takes the
//   banks before a waiting DMA request;
// - with loads back to back, the DMA must still get the banks at least once
//   every PASS_BOUND (4) passes, and the loads must keep flowing.
// Only block 0 lane 0 is driven, so the test holds at any core shape.

#include "VVX_lmem_unit_top.h"
#include "vl_simulator.h"
#include <cstdint>
#include <cstdio>
#include <type_traits>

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

// Bit 0 of a port of any width: block 0's (lane 0's) bit of a packed array.
template <typename T>
static void set_bit0(T &sig, bool v) {
  if constexpr (std::is_integral_v<T>) {
    sig = T((sig & ~T(1)) | T(v));
  } else {
    sig[0] = (sig[0] & ~1u) | uint32_t(v);
  }
}
template <typename T>
static bool get_bit0(const T &sig) {
  if constexpr (std::is_integral_v<T>) {
    return sig & 1;
  } else {
    return sig[0] & 1;
  }
}
template <typename T>
static void set_all(T &sig) {
  if constexpr (std::is_integral_v<T>) {
    sig = T(~T(0));
  } else {
    for (auto &w : sig.m_storage) {
      w = ~0u;
    }
  }
}

static vl_simulator<VVX_lmem_unit_top> sim;
static uint64_t ticks = 0;

// One clock: inputs set before the rising edge, outputs sampled before it.
static void cycle() {
  ticks = sim.step(ticks, 2);
  timestamp = ticks;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);

  set_bit0(sim->req_valid, 0);
  set_bit0(sim->req_rw, 0);
  set_bit0(sim->req_mask, 1);
  set_all(sim->rsp_ready);
  sim->dma_wr_valid = 0;
  sim->dma_req_valid = 0;
  sim->dma_req_rw = 0;
  sim->dma_req_addr = 1;
  sim->dma_rsp_ready = 1;
  ticks = sim.reset(ticks);
  cycle();
  cycle();

  int errors = 0;

  // 1. One load beside a DMA read that never stops.
  sim->dma_req_valid = 1;
  for (int i = 0; i < 8; ++i) {
    cycle();
  }
  set_bit0(sim->req_valid, 1);
  int latency = -1;
  for (int c = 0; c < 300; ++c) {
    sim->eval();
    bool accepted = get_bit0(sim->req_valid) && get_bit0(sim->req_ready);
    bool rsp = get_bit0(sim->rsp_valid);
    cycle();
    if (accepted) {
      set_bit0(sim->req_valid, 0);
    }
    if (rsp) {
      latency = c;
      break;
    }
  }
  std::printf("load beside a DMA read stream: %d cycles\n", latency);
  if (latency < 0 || latency > 16) {
    std::printf("FAILED: a ready pass must go before a waiting DMA request\n");
    ++errors;
  }

  // 2. Loads back to back beside the DMA read stream.
  set_bit0(sim->req_valid, 1);
  int dma_accepts = 0, rsps = 0, longest = 0, gap = 0;
  const int kCycles = 400;
  for (int c = 0; c < kCycles; ++c) {
    sim->eval();
    bool dma = sim->dma_req_valid && sim->dma_req_ready;
    bool rsp = get_bit0(sim->rsp_valid);
    cycle();
    dma_accepts += dma;
    rsps += rsp;
    gap = dma ? 0 : gap + 1;
    longest = (gap > longest) ? gap : longest;
  }
  set_bit0(sim->req_valid, 0);
  sim->dma_req_valid = 0;
  for (int i = 0; i < 16; ++i) {
    cycle();
  }
  std::printf("loads back to back: %d DMA reads, %d responses in %d cycles, longest DMA wait %d\n",
              dma_accepts, rsps, kCycles, longest);
  // PASS_BOUND passes, then the DMA's booking cycle and its access.
  if (longest > 4 + 3) {
    std::printf("FAILED: a waiting DMA request must get the banks after at most 4 passes\n");
    ++errors;
  }
  if (rsps < kCycles / 4) {
    std::printf("FAILED: the loads must keep flowing beside the DMA reads\n");
    ++errors;
  }

  if (errors) {
    std::printf("FAILED\n");
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
