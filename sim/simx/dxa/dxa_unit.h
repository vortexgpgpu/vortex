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

#include "instr_trace.h"
#include "types.h"
#include <array>

namespace vortex {

class Core;

// DxaReq — per-SFU dispatch packet. The SFU owns the outbound SimPortOut;
// DxaUnit is a plain helper sub-class of SfuUnit that decodes lanes and
// pushes onto that channel.
struct DxaReq {
  Core*    core;          // routes barrier-release back at completion
  uint64_t uuid;
  uint32_t wid;
  uint32_t desc_slot;     // descriptor table index
  uint32_t bar_id;        // RAW (pre bar_decode_id) — kept raw so that
                          // multicast offset arithmetic (bar_id + cta_idx)
                          // increments cta_no in the encoded low byte.
                          // Decoded only at the release call site.
  uint32_t cta_mask;      // multicast mask: bit r = absolute cluster rank r
  uint32_t mc_rank;       // issuer's cluster rank q (receiver r = slot + r - q)
  uint64_t smem_addr;
  uint32_t coords[5];
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
  bool is_s2g = false; // a tensor store: the tile is read from LMEM, written to GMEM
#endif
};

// DXA sub-unit of the SFU. Plain (non-SimObject) class owned by SfuUnit;
// lane-decodes a DxaType trace and forwards it onto the SFU's outbound
// DxaReq channel.
class DxaUnit {
public:
  // The outbound channel lives on SfuUnit (which is the SimObject).
  // bus_delay: extra cycles a request spends merging with other SFU blocks'
  // requests onto the core's DXA bus.
  DxaUnit(Core* core, SimPortOut<DxaReq>& req_out, uint32_t bus_delay = 0)
    : core_(core), req_out_(req_out), bus_delay_(bus_delay) {}

  // Decode lanes 0..3 from the trace's source operands and try to push a
  // DxaReq on the SFU's outbound channel (SFU block `block`). Returns the
  // trace on success (caller falls through to writeback) or nullptr on
  // backpressure (caller retries next cycle without side effects).
  instr_trace_t *process(instr_trace_t *trace, uint32_t block);

#if VX_CFG_DXA_COMPACT
  // Copy forms 3 and 4 post one barrier request (expect_tx 1, form 4 also an
  // arrival) into a two-entry buffer toward the block's warp-shared port,
  // which it shares with the warp-control unit, round robin. A copy leaves
  // for the engine only once no barrier request is pending in its block, so
  // its completion cannot reach the barrier first; copies behind it wait in
  // order in the block's two-entry request buffer.

  // A barrier request is visible at the port this cycle.
  bool bar_ready(uint32_t block) const;
  // The port's round-robin state: the request last granted while both asked
  // was the DXA's.
  bool bar_last(uint32_t block) const { return posted_.at(block).last_dxa; }
  void set_bar_last(uint32_t block, bool dxa) { posted_.at(block).last_dxa = dxa; }
  // The port granted the oldest barrier request: send it to the barrier unit.
  void bar_grant(uint32_t block, SimPortOut<BarReq> &bar_out);
  // End of cycle: the oldest held copy leaves once no barrier request is
  // pending in its block.
  void release(uint32_t block);
  // A barrier request or a copy is still held.
  bool posted() const;
  void reset();
#endif

private:
  Core*               core_;
  SimPortOut<DxaReq>& req_out_;
  uint32_t            bus_delay_;
#if VX_CFG_DXA_COMPACT
  static constexpr uint32_t kBufSize = 2;
  struct PostedBar {
    uint32_t bar_id;
    uint32_t wid;
    bool arrive;
    uint64_t ready; // the cycle the buffer's output register shows it
  };
  struct Posted {
    std::array<PostedBar, kBufSize> bars;
    std::array<DxaReq, kBufSize> copies;
    uint32_t bar_head = 0, bar_n = 0;
    uint32_t copy_head = 0, copy_n = 0;
    bool last_dxa = false;
  };
  std::array<Posted, VX_CFG_NUM_SFU_BLOCKS> posted_{};
#endif
};

} // namespace vortex
