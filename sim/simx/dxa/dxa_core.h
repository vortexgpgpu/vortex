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
#include "dxa_unit.h"

namespace vortex {

class Core;
class Socket;

// Socket-resident DXA engine. Aggregates DxaReq packets from per-core
// DxaUnits, dispatches to VX_CFG_NUM_DXA_CORES workers, and drives GMEM reads
// (through L2) and LMEM writes (per-core direct channels carrying real
// MemReq packets with TLM payload + completion flag).
class DxaCore : public SimObject<DxaCore> {
public:
  using Ptr = std::shared_ptr<DxaCore>;

  struct PerfStats {
    uint64_t transfers      = 0;
    uint64_t gmem_reads     = 0;
    uint64_t gmem_dedup     = 0;
    uint64_t lmem_writes    = 0;
    uint64_t total_latency  = 0;
    uint64_t noslot_stalls  = 0;
    uint64_t active         = 0;  // worker-cycles with a transfer running
    uint64_t port_stalls    = 0;  // worker-cycles a ready read is refused by its port
    uint64_t drain_stalls   = 0;  // worker-cycles a returned line waits for the LMEM writer
    uint64_t outstanding    = 0;  // sum over worker-cycles of the GMEM reads in flight

    PerfStats& operator+=(const PerfStats& rhs) {
      transfers     += rhs.transfers;
      gmem_reads    += rhs.gmem_reads;
      gmem_dedup    += rhs.gmem_dedup;
      lmem_writes   += rhs.lmem_writes;
      total_latency += rhs.total_latency;
      noslot_stalls += rhs.noslot_stalls;
      active        += rhs.active;
      port_stalls   += rhs.port_stalls;
      drain_stalls  += rhs.drain_stalls;
      outstanding   += rhs.outstanding;
      return *this;
    }
  };

  // Per-core DxaReq inputs (size = VX_CFG_SOCKET_SIZE). The socket binds
  // each core's DxaUnit::req_out here.
  SimPortInArray<DxaReq>  dxa_req_in;

  // GMEM ports to L2 (size = kDxaMemPorts). Internally fed by gmem_arb_
  // from VX_CFG_NUM_DXA_CORES worker outputs.
  std::vector<SimPortOut<MemReq>*>  gmem_req_out;
  std::vector<SimPortIn<MemRsp>*>   gmem_rsp_in;
  std::vector<MemArbiter::Ptr>     gmem_arbs_;
  std::vector<MemReqSlice::Ptr>    gmem_out_regs_;

  // Each worker's GMEM requests into gmem_arb_, and its responses back.
  SimPortOutArray<MemReq>  worker_req_out;
  SimPortInArray<MemRsp>   worker_rsp_in;

  // LMEM row width the RTL drains per cycle: one DXA write beat covers the
  // full banked row (DXA_LMEM_WORD_SIZE = LMEM_NUM_BANKS * XLEN/8). The
  // LocalMem model's byteen scope is one VX_CFG_MEM_BLOCK_SIZE block, so a
  // row beat is emitted as LMEM_PORTS_PER_CORE same-cycle block writes on
  // adjacent LMEM DMA channels (one per row half).
  static constexpr uint32_t LMEM_ROW_SIZE =
      VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8);
  static constexpr uint32_t LMEM_PORTS_PER_CORE =
      (LMEM_ROW_SIZE > VX_CFG_MEM_BLOCK_SIZE)
          ? (LMEM_ROW_SIZE / VX_CFG_MEM_BLOCK_SIZE) : 1;

  // Per-core LMEM write ports (size = VX_CFG_SOCKET_SIZE *
  // LMEM_PORTS_PER_CORE, core-major). The socket binds each core's
  // LocalMem::DmaInputs[p] here. Write-only — no rsp.
  SimPortOutArray<MemReq>  lmem_req_out;
  static constexpr uint32_t LMEM_WRITE_DELAY = 1;

  // Per-core barrier release (size = VX_CFG_SOCKET_SIZE): the raw barrier id
  // of a transfer's notify_done write, delivered as LMEM receives the write.
  std::vector<SimEventLink<uint32_t>> bar_release_out;

  DxaCore(const SimContext& ctx, const char* name, Socket* socket);
  virtual ~DxaCore();

  int dcr_write(uint32_t addr, uint32_t value);

  const PerfStats& perf_stats() const;

protected:
  void on_reset();
  void on_tick();

private:
  class Impl;
  Impl* impl_;

  friend class SimObject<DxaCore>;
};

} // namespace vortex
