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
#include "local_mem.h"

namespace vortex {

// TCU tile-buffer subsystem.
//
// Holds the WGMMA operand storage and fetches it from LMEM:
//
//   abuf × Q   per-block A k-stripe
//   bbuf × 1   B bank row, shared by all Q blocks
//
// The consumer (TcuUnit) owns the refill keys: it decides when a buffer
// refills and hands over the refill as a list of LMEM reads. Each read is
// one bank-row request on the hardware port and covers one or more
// mem_block lines here, sent together on parallel ports. A buffer keeps one
// read in flight (the B buffer may keep more); buffers share the port at
// fixed priority, abuf[0] first and bbuf last.
//
// With VX_CFG_TCU_STREAM_ENABLE the streaming buffers sit beside them:
//
//   stream B × 1   ring of STREAM_B_SLOTS slots, shared by all Q blocks
//   stream A × Q   STREAM_A_SLOTS slots per block
//
// A slot is filled like a buffer, but all of its reads may be in flight at
// once. Each streaming buffer presents one read at a time, from its slot of
// lowest priority value; the port takes the abuf/bbuf first, then the
// stream B buffer, then the stream A buffers.
//
// Sparse metadata is preloaded into the TcuUnit's per-warp `sparse_meta_`
// SRAM via TCU_LD ahead of the MMA dispatch; it does not flow through here.
class TcuTbuf : public SimObject<TcuTbuf> {
public:
  using Ptr = std::shared_ptr<TcuTbuf>;

  // A bank row wider than a mem_block is read as same-cycle block reads on
  // adjacent LMEM DMA channels.
  static constexpr uint32_t LMEM_PORTS = LocalMem::DMA_PORTS;

  // Lines of one bank-row read. A gather read (VX_CFG_TCU_SWIZZLE_ENABLE)
  // lists instead the byte addresses of its 16-byte row segments, which the
  // LMEM returns in one access (LocalMem::GATHER_SEG_BYTES).
  struct LmemRead : std::vector<uint64_t> {
    bool gather = false;
  };

  SimPortOutArray<MemReq> lmem_req_out;
  SimPortInArray<MemRsp> lmem_rsp_in;

  TcuTbuf(const SimContext& ctx, const char* name);
  virtual ~TcuTbuf();

  // Drop the buffer's contents and fetch `reads` in order. `b` indexes the
  // per-block A buffer.
  void fill_a(uint32_t b, std::vector<LmemRead> reads);
  // max_inflight: reads the B buffer keeps outstanding (a dense K-major
  // block issues its row reads back to back).
  void fill_b(std::vector<LmemRead> reads, uint32_t max_inflight = 1);

  bool filling_a(uint32_t b) const;
  bool filling_b() const;

  std::shared_ptr<mem_block_t> read_a(uint32_t b, uint64_t line_addr) const;
  std::shared_ptr<mem_block_t> read_b(uint64_t line_addr) const;

  // Drop the buffer's contents and abandon a fill in progress.
  void invalidate_a(uint32_t b);
  void invalidate_b();

#ifdef VX_CFG_TCU_STREAM_ENABLE
  // A k-stripe slots per block and B unit slots in the ring (VX_tcu_pkg)
  static constexpr uint32_t STREAM_A_SLOTS = 2;
  static constexpr uint32_t STREAM_B_SLOTS = 2;

  // Drop a streaming slot's contents and fetch `reads`; `prio` orders the
  // buffer's slots for issue, lowest first.
  void stream_fill_a(uint32_t b, uint32_t slot, std::vector<LmemRead> reads, uint32_t prio);
  void stream_fill_b(uint32_t slot, std::vector<LmemRead> reads, uint32_t prio);
  void stream_prio_a(uint32_t b, uint32_t slot, uint32_t prio);
  void stream_prio_b(uint32_t slot, uint32_t prio);
  // Block b's stream A slot against the other blocks' this cycle: its key,
  // and whether it is live with reads left (called at the cycle's start).
  void stream_key_a(uint32_t b, uint32_t slot, bool live, uint32_t key);
  // Drop a slot's unsent reads; reads in flight still return.
  void stream_drop_a(uint32_t b, uint32_t slot);
  void stream_drop_b(uint32_t slot);

  // Reads not yet returned (pending or in flight), and reads in flight.
  bool stream_filling_a(uint32_t b, uint32_t slot) const;
  bool stream_filling_b(uint32_t slot) const;
  bool stream_inflight_a(uint32_t b, uint32_t slot) const;
  bool stream_inflight_b(uint32_t slot) const;

  std::shared_ptr<mem_block_t> stream_read_a(uint32_t b, uint32_t slot, uint64_t line_addr) const;
  std::shared_ptr<mem_block_t> stream_read_b(uint32_t slot, uint64_t line_addr) const;
#endif

  // Bank-row reads issued since the last reset (perf counter).
  uint64_t reads() const;

protected:
  void on_reset();
  void on_tick();

private:
  class Impl;
  Impl* impl_;

  friend class SimObject<TcuTbuf>;
};

} // namespace vortex
