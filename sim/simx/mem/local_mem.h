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
#include <bitmanip.h>
#include "tensor_cfg.h"

namespace vortex {

// Warp-wide local memory, single-ported banks. It takes whole warp requests
// from the LSU blocks, one per cycle, and serves
// each in passes: each pass gives every bank to the lowest pending lane that
// maps to it, and every pending read lane of the same word rides along. Lanes
// left over replay in later passes, one every other cycle, and a request
// retires before the next one starts, so the banks see every lane in program
// order.
class LocalMem : public SimObject<LocalMem> {
public:
  // A DMA access covers one full bank row. A row wider than a mem_block
  // arrives as same-cycle block accesses on DMA_PORTS adjacent channels.
  static constexpr uint32_t DMA_ROW_SIZE = VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8);
  static constexpr uint32_t DMA_PORTS =
      (DMA_ROW_SIZE > VX_CFG_MEM_BLOCK_SIZE) ? (DMA_ROW_SIZE / VX_CFG_MEM_BLOCK_SIZE) : 1;

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  // A gather row read (flags.gather) takes a row address per bank, so one
  // access returns segments of different rows when they sit in different
  // bank columns. A segment is the swizzle's chunk, one TCU K-slice of at
  // most 16 bytes (tensor_cfg.h smem_swizzle), and a bank row holds
  // GATHER_ROWS of them. Its request on a channel carries up to
  // GATHER_SEGS_PER_PORT segment byte addresses as 64-bit words in `data`,
  // their count in `byteen`; the response holds segment i at byte
  // GATHER_SEG_BYTES * i of its `data`. The segments of one access go on its
  // channels in the same cycle, like a row read's blocks.
  static constexpr uint32_t TCU_SLICE_BYTES =
      (4u << (log2floor(VX_CFG_NUM_THREADS) / 2))
#ifdef VX_CFG_TCU_FEDP2K
      * 2
#endif
      ;
  static constexpr uint32_t GATHER_SEG_BYTES = tensor::smem_swizzle_seg_bytes(TCU_SLICE_BYTES);
  static constexpr uint32_t GATHER_ROWS = DMA_ROW_SIZE / GATHER_SEG_BYTES;
  static constexpr uint32_t GATHER_SEGS_PER_PORT =
      ((DMA_ROW_SIZE < VX_CFG_MEM_BLOCK_SIZE) ? DMA_ROW_SIZE : VX_CFG_MEM_BLOCK_SIZE) / GATHER_SEG_BYTES;
  static_assert(DMA_ROW_SIZE <= 128 && GATHER_ROWS >= 2 && DMA_PORTS * GATHER_SEGS_PER_PORT == GATHER_ROWS,
                "VX_CFG_TCU_SWIZZLE_ENABLE needs an LMEM bank row of 2 to 128 / K-slice K-slices");
#ifdef VX_CFG_TCU_FEDP2K
  static_assert(DMA_ROW_SIZE == 128, "the swizzle under FEDP2K needs a 128-byte LMEM bank row");
#endif

  // The swizzled address of `addr` on this LMEM.
  static constexpr uint64_t swizzle(uint64_t addr, uint32_t mode) {
    return tensor::smem_swizzle(addr, mode, GATHER_SEG_BYTES, GATHER_ROWS);
  }
#else
  static constexpr uint64_t swizzle(uint64_t addr, uint32_t mode) {
    return tensor::smem_swizzle(addr, mode);
  }
#endif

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

    PerfStats& operator+=(const PerfStats& rhs) {
      this->reads += rhs.reads;
      this->writes += rhs.writes;
      this->bank_stalls += rhs.bank_stalls;
      return *this;
    }
  };

  SimPortInArray<LsuReq> ReqIn;
  SimPortOutArray<LsuRsp> RspOut;

  // DMA port: client c uses channels [c * DMA_PORTS, (c + 1) * DMA_PORTS).
  SimPortInArray<MemReq> DmaInputs;
  SimPortOutArray<MemRsp> DmaOutputs;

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
