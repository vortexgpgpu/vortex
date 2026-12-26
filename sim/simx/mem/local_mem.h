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

#include "types.h"

namespace vortex {

// The shared engine takes one warp request per cycle (two with multi-request).
// Row engines take one each and claim disjoint banks. A pass gives each
// bank to its lowest pending lane and broadcasts reads of the same word.
// Leftover lanes replay before the engine starts the next request.
class LocalMem : public SimObject<LocalMem> {
public:
  // A DMA access covers one full bank row. A row wider than a mem_block
  // arrives as same-cycle block accesses on DMA_PORTS adjacent channels.
  static constexpr uint32_t DMA_ROW_SIZE = VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8);
  static constexpr uint32_t DMA_PORTS =
      (DMA_ROW_SIZE > VX_CFG_MEM_BLOCK_SIZE) ? (DMA_ROW_SIZE / VX_CFG_MEM_BLOCK_SIZE) : 1;
  static constexpr uint32_t DMA_PORT_BYTES = DMA_ROW_SIZE / DMA_PORTS;
  // A dedicated read port arbitrates one bank row at a time, even when
  // multiple rows share a memory block.
  static constexpr uint32_t TCU_READ_BYTES = VX_CFG_LMEM_TCU_RDPORT_ENABLED && VX_CFG_TCU_WGMMA_ENABLED
                                           ? DMA_PORT_BYTES : VX_CFG_MEM_BLOCK_SIZE;
  // The DMA ports (TCU reads, DXA writes) and independent row engines reach
  // the banks around a block's request queue: each store or atomic then
  // reports its last pass, and the LSU block counts it until then.
  static constexpr bool WRITE_DRAIN = (VX_CFG_LMEM_WR_ROW_ENABLED && VX_CFG_NUM_LSU_BLOCKS > 1) || VX_CFG_TCU_WGMMA_ENABLED || VX_CFG_EXT_DXA_ENABLED;

  struct Config {
    uint32_t capacity;
    uint32_t word_size;
    uint32_t num_blocks;  // LSU blocks, one warp request port each
    uint32_t num_lanes;   // lanes of a warp request
    uint32_t B;           // log2 number of banks
    uint32_t dma_clients; // row-wide DMA agents, each only writing or only reading
  };

  struct PerfStats {
    uint64_t reads = 0;
    uint64_t writes = 0;
    uint64_t bank_stalls = 0;
    // bank-row sharing: rows each agent got, and cycles it waited on another
    uint64_t pass_rows = 0;
    uint64_t pass_dma_stalls = 0;
    uint64_t dma_wr_rows = 0;
    uint64_t dma_wr_stalls = 0;
    uint64_t dma_rd_rows = 0;
    uint64_t dma_rd_stalls = 0;

    PerfStats& operator+=(const PerfStats& rhs) {
      this->reads += rhs.reads;
      this->writes += rhs.writes;
      this->bank_stalls += rhs.bank_stalls;
      this->pass_rows += rhs.pass_rows;
      this->pass_dma_stalls += rhs.pass_dma_stalls;
      this->dma_wr_rows += rhs.dma_wr_rows;
      this->dma_wr_stalls += rhs.dma_wr_stalls;
      this->dma_rd_rows += rhs.dma_rd_rows;
      this->dma_rd_stalls += rhs.dma_rd_stalls;
      return *this;
    }
  };

  SimPortInArray<LsuReq> ReqIn;
  SimPortOutArray<LsuRsp> RspOut;

  // Per block: the ready of the request the block's switch buffer holds, a
  // level sent when it changes. The engine takes that request in the next
  // cycle if the arbiter chose the block and stage 0 has room, both
  // registers, so the level leaves at the end of the tick.
  SimPortOutArray<bool> ReqReadyOut;
  // One completion for each store or atomic, after its last pass.
  SimPortOutArray<bool> WriteDoneOut;

  // DMA port: client c uses channels [c * DMA_PORTS, (c + 1) * DMA_PORTS).
  SimPortInArray<MemReq> DmaInputs;
  SimPortOutArray<MemRsp> DmaOutputs;
#ifdef VX_CFG_EXT_DXA_ENABLE
  // The barrier of a DXA transfer whose last row was just written to the
  // banks: the transfer completes when its data is visible.
  SimEventLink<uint32_t> DxaReleaseOut;
#endif

  LocalMem(const SimContext& ctx, const char* name, const Config& config);
  virtual ~LocalMem();

  const PerfStats& perf_stats() const;

protected:

  void on_reset();
  void on_tick();
  bool busy() const;

  class Impl;
  Impl* impl_;

  friend class SimObject<LocalMem>;
};

}
