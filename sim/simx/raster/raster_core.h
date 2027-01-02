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

#include "kmu.h"
#include "raster_unit.h"
#include "types.h"
#include <memory>
#ifdef VX_CFG_EXT_GEOM_ENABLE
#include "geom_core.h"
#endif

namespace vortex {

class Cluster;

// Cluster-shared RASTER engine. On the draw's kick, streams the host-built
// bin/primitive buffers through the rcache (MemReq/MemRsp) into a cycle-stepped
// tile walker and block evaluator, packs the covered quads into fragment warps,
// and launches each on its owner core as a CTA whose lanes start with their
// stamp slices.
class RasterCore : public SimObject<RasterCore> {
public:
  using Ptr = std::shared_ptr<RasterCore>;

  struct PerfStats {
    uint64_t mem_reads    = 0;
    uint64_t mem_latency  = 0;
    uint64_t stall_cycles = 0;
    uint64_t raster_cycles = 0;   // cycles the tile walker is busy
    uint64_t earlyz_tested = 0;   // P3: covered pixels tested by early-Z
    uint64_t earlyz_culled = 0;   // P3: covered pixels culled before shading

    PerfStats& operator+=(const PerfStats& rhs) {
      mem_reads    += rhs.mem_reads;
      mem_latency  += rhs.mem_latency;
      stall_cycles += rhs.stall_cycles;
      raster_cycles += rhs.raster_cycles;
      earlyz_tested += rhs.earlyz_tested;
      earlyz_culled += rhs.earlyz_culled;
      return *this;
    }
  };

  // Fragment launches, one lane per core of the cluster: a launch goes to the
  // core that owns its quads' screen bin.
  SimPortOutArray<kmu_req_t> launch_out;

  // Memory ports to the rcache. Size = RCACHE_NUM_REQS.
  SimPortOutArray<MemReq>     rcache_req_out;
  SimPortInArray<MemRsp>     rcache_rsp_in;

#ifdef VX_CFG_EXT_GEOM_ENABLE
  // The cluster's geometry front end (GeomCore): its released records, through
  // this engine's two-entry output buffer in the unit, and its busy level.
  SimPortIn<GeomRec> geom_rec_in;
  SimPortIn<bool> geom_busy_in;
#endif

#if VX_CFG_RASTER_EARLYZ_ENABLED
  // Early-Z committed-depth reads, through the ocache it shares with the OM.
  // Size = OCACHE_NUM_REQS.
  SimPortOutArray<MemReq> earlyz_req_out;
  SimPortInArray<MemRsp> earlyz_rsp_in;
  // A depth write is still on its way to the ocache (sent on change): the
  // OM-side ocache flush waits for it.
  SimPortOut<bool> earlyz_wr_busy_out;
#endif

  // The KMU's draw kick (a grid-less launch), carrying the draw's launch
  // context. It arrives after the draw's DCR sequence and after the per-launch
  // reset, and starts the draw.
  SimEventLink<FrameKick>             kick_in;

  RasterCore(const SimContext& ctx, const char* name, Cluster* cluster);
  virtual ~RasterCore();

  // Writing the RASTER config resets the producer; the next frame kick starts
  // the walk over the new configuration (no separate begin op).
  int dcr_write(uint32_t addr, uint32_t value);

  // Snoop OM depth DCRs (shared depth-buffer config) for the early-Z stage.
  // Called by Cluster::dcr_write on OM-range writes; unlike dcr_write it does
  // not re-arm the producer.
  void om_dcr_snoop(uint32_t addr, uint32_t value);

  // Fragment-shader dispatch descriptor (RASTER_FRAG_* DCRs). Stored here
  // because it must persist across the per-launch SimPlatform reset (like the
  // KMU descriptor); consumed when the delegated launch arms the frame.
  void set_frag_descriptor(uint64_t frag_entry, uint64_t frag_param);

  const PerfStats& perf_stats() const;

#ifdef VX_CFG_EXT_GEOM_ENABLE
  // VX_DCR_GEOM_ARG_LO/HI: a non-zero argument makes the next frame walk the
  // geometry front end's records instead of the bin lists.
  void geom_dcr_write(uint32_t addr, uint32_t value);
#endif

  // True while the draw's fragment launches are still being produced, packed
  // or sent: state outside any port that the device's completion must see.
  bool running() const;

protected:
  void on_reset();
  void on_tick();

private:
  void on_frame_kick(const FrameKick& msg);

  class Impl;
  Impl* impl_;

  friend class SimObject<RasterCore>;
};

} // namespace vortex
