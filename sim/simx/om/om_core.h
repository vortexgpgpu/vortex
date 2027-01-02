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

#pragma once

#include "constants.h"
#include "types.h"
#include <array>
#include <memory>

namespace vortex {

class Cluster;

// OmReq -- a request on the OM bus, as the ingress forms it from aperture stores.
struct OmReq {
  uint64_t uuid = 0;
  uint32_t tag = 0;                                    // routing tag (set by submitter; arb prepends input idx)
  uint64_t tmask_bits = 0;                             // active-thread bitmask (VX_CFG_NUM_THREADS lsbs)
  std::array<uint32_t, VX_CFG_NUM_THREADS> pos_x = {}; // VX_OM_DIM_BITS
  std::array<uint32_t, VX_CFG_NUM_THREADS> pos_y = {};
  std::array<uint8_t, VX_CFG_NUM_THREADS> face = {};   // 1-bit back-face flag
  std::array<uint32_t, VX_CFG_NUM_THREADS> color = {}; // ARGB8888 source
  std::array<uint32_t, VX_CFG_NUM_THREADS> depth = {}; // VX_OM_DEPTH_BITS source
  // Colour attachment the export targets. One per request: a record names one
  // attachment however many lanes it covers.
  uint32_t rt = 0;

  // The fragment's aperture address, decoded into a position when accepted.
  bool from_aperture = false;
  std::array<uint64_t, VX_CFG_NUM_THREADS> addr = {};
  uint32_t export_mask = 0; // bit0=colour, bit1=depth

  OmReq() = default;
};

// Cluster-shared OM (output-merger) engine.
// Takes the aperture stores each socket->L2 trunk's OM steer peels off, turns
// them back into fragments, drives R-M-W against the ocache through
// MemReq/MemRsp, and applies the depth/stencil + blend pipelines from
// graphics::DepthTencil + graphics::Blender on response arrival.
class OmCore : public SimObject<OmCore> {
public:
  using Ptr = std::shared_ptr<OmCore>;

  struct PerfStats {
    uint64_t mem_reads    = 0;
    uint64_t mem_writes   = 0;
    uint64_t mem_latency  = 0;
    uint64_t stall_cycles = 0;

    PerfStats& operator+=(const PerfStats& rhs) {
      mem_reads    += rhs.mem_reads;
      mem_writes   += rhs.mem_writes;
      mem_latency  += rhs.mem_latency;
      stall_cycles += rhs.stall_cycles;
      return *this;
    }
  };

  // Per trunk input: its steer's aperture stores (posted), and the flush
  // handshake that holds the trunk's flush tokens (their fence operation)
  // until the OM side has been flushed.
  SimPortInArray<MemReq> aperture_in;
  SimPortInArray<uint32_t> flush_req_in;
#if VX_CFG_RASTER_EARLYZ_ENABLED
  // The raster engine's early-Z write leg is busy (sent on change).
  SimPortIn<bool> earlyz_wr_busy_in;
#endif
  SimPortOutArray<bool> flush_ack_out;

  // Memory ports to the ocache. Size = OCACHE_NUM_REQS.
  SimPortOutArray<MemReq> ocache_req_out;
  SimPortInArray<MemRsp> ocache_rsp_in;

  OmCore(const SimContext& ctx, const char* name, Cluster* cluster);
  virtual ~OmCore();

  int dcr_write(uint32_t addr, uint32_t value);

  // Fragments that passed the depth/stencil test while occlusion counting was
  // enabled. Free-running: only a device reset clears it, not a launch.
  uint32_t occ_count() const;

  const PerfStats& perf_stats() const;

  // A fragment in a slot between memory accesses holds no port packet, so
  // launch completion asks the unit directly, as it folds the RTL OM's busy.
  // (Not busy(): the unit ticks every cycle, as its cycle counter requires.)
  bool holds_work() const;

protected:
  void on_reset();
  void on_tick();

private:
  class Impl;
  Impl* impl_;

  friend class SimObject<OmCore>;
};

} // namespace vortex
