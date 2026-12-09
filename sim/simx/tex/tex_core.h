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

#include <memory>
#include "types.h"
#include "tex_unit.h"

namespace vortex {

class Socket;

// Socket-resident TEX engine: socket-level arbitration feeds the texture
// address/memory/sampler pipeline. All texel reads flow through the tcache
// via MemReq/MemRsp; functional and timing are resolved at MemRsp arrival.
class TexCore : public SimObject<TexCore> {
public:
  using Ptr = std::shared_ptr<TexCore>;

  struct PerfStats {
    uint64_t mem_reads     = 0;
    uint64_t mem_latency   = 0;
    uint64_t stall_cycles  = 0;

    PerfStats& operator+=(const PerfStats& rhs) {
      mem_reads    += rhs.mem_reads;
      mem_latency  += rhs.mem_latency;
      stall_cycles += rhs.stall_cycles;
      return *this;
    }
  };

  // Inputs from the per-socket TexBus arbiter; size = VX_CFG_NUM_TEX_CORES.
  SimPortInArray<TexReq>  tex_req_in;
  SimPortOutArray<TexRsp>  tex_rsp_out;

  // Memory ports to the tcache. Size = TCACHE_NUM_REQS.
  SimPortOutArray<MemReq>  tcache_req_out;
  SimPortInArray<MemRsp>  tcache_rsp_in;

  TexCore(const SimContext& ctx, const char* name, Socket* socket);
  virtual ~TexCore();

  int dcr_write(uint32_t addr, uint32_t value);

  // Descriptor-mode TEX: the tcache flush empties the descriptor cache.
  void desc_flush();

  const PerfStats& perf_stats() const;

protected:
  void on_reset();
  void on_tick();

private:
  class Impl;
  Impl* impl_;

  friend class SimObject<TexCore>;
};

} // namespace vortex
