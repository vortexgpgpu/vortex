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
//
// RtuCore.
//
// Cluster-scope SimObject that consumes RtuReq packets from per-core RtuUnits
// and produces RtuRsp packets on completion. The walker (a flat TLAS over
// triangle-list BLASes when VX_CFG_RTU_BVH_WIDTH == 0, BVH4 traversal
// otherwise) issues dcache
// loads for the scene, runs ray intersection, picks the closest accepted
// hit, and emits an RtuRsp with VX_RT_STS_DONE_HIT (with hit_t /
// barycentrics / primitive_id) or VX_RT_STS_DONE_MISS.

#pragma once

#include "rtu_types.h" // vortex::rtu::PerfStats
#include "types.h"
#include <memory>

namespace vortex {

class Socket;

class RtuCore : public SimObject<RtuCore> {
public:
  using Ptr = std::shared_ptr<RtuCore>;

  // PerfStats lives in rtu_types.h (vortex::rtu::PerfStats); this alias
  // keeps Cluster::PerfStats::rtu typed as RtuCore::PerfStats.
  using PerfStats = ::vortex::rtu::PerfStats;

  // Inputs from per-socket RtuBus arbiter (cluster collapses sockets → 1).
  SimPortInArray<RtuReq>  rtu_req_in;
  SimPortOutArray<RtuRsp>  rtu_rsp_out;

  // Memory ports to the cluster dcache cluster. Size = NUM_RTU_BLOCKS.
  SimPortOutArray<MemReq>  dcache_req_out;
  SimPortInArray<MemRsp>  dcache_rsp_in;

  RtuCore(const SimContext& ctx, const char* name, Socket* socket);
  virtual ~RtuCore();

  const PerfStats& perf_stats() const;

  int dcr_write(uint32_t addr, uint32_t value);

protected:
  void on_reset();
  void on_tick();

private:
  class Impl;
  Impl* impl_;

  friend class SimObject<RtuCore>;
};

} // namespace vortex
