// Copyright © 2019-2026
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

// Mirrors: VX_geom_core
//
// The cluster's geometry front end unit (VX_CFG_EXT_GEOM_ENABLE): one per
// cluster, beside the raster engines. On the draw's kick with VX_DCR_GEOM_ARG
// non-zero it runs the pass (GeomFrontEnd) and hands each released record, in
// primitive order, to the raster engine's walk.
//
// SimX models one raster engine per cluster. The record port is that engine's
// two-entry output buffer (VX_stream_fork OUT_BUF=3): a record sent with
// latency 1, the port's capacity 2, a freed slot reusable the next cycle.

#include "geom_frontend.h"
#include "types.h"
#include <cstdint>
#include <memory>

namespace vortex {

// One record to the walk, with the pass's dense bin-grid width.
struct GeomRec {
  GeomPrim prim;
  uint32_t bin_cols;
};

class GeomCore : public SimObject<GeomCore> {
public:
  using Ptr = std::shared_ptr<GeomCore>;

  // Line-wide port(s) into the cluster's L2 arbiter: vertex-line reads and
  // record writes, each write acknowledged by the L2. Size = GEOM_MEM_PORTS.
  SimPortOutArray<MemReq> mem_req_out;
  SimPortInArray<MemRsp> mem_rsp_in;

  // Released records to the raster engine's walk (bind with latency 0; this
  // unit is created before the raster engine).
  SimPortOut<GeomRec> rec_out;

  // The busy level (a pass in flight or a record not yet released), sent on
  // change; latency 0, read by the raster engine's completion test.
  SimPortOut<bool> busy_out;

  // The KMU's draw kick, as the raster engine gets it.
  SimEventLink<FrameKick> kick_in;

  GeomCore(const SimContext &ctx, const char *name, uint32_t cluster_id);
  virtual ~GeomCore();

  // VX_DCR_GEOM_ARG_LO/HI, and the RASTER DCRs the small-primitive cull mirrors
  // (RASTER_SAMPLES, SCISSOR_X/Y). Any other address is ignored.
  void dcr_write(uint32_t addr, uint32_t value);

  const GeomFrontEnd::PerfStats &perf_stats() const;

protected:
  void on_reset();
  void on_tick();

private:
  void on_kick(const FrameKick &msg);

  class Impl;
  std::unique_ptr<Impl> impl_;

  friend class SimObject<GeomCore>;
};

} // namespace vortex
