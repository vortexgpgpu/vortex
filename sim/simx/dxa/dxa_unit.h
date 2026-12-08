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
#include "instr_trace.h"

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
  // DxaReq on the SFU's outbound channel. Returns the trace on success
  // (caller falls through to writeback) or nullptr on backpressure
  // (caller retries next cycle without side effects).
  instr_trace_t* process(instr_trace_t* trace);

private:
  Core*               core_;
  SimPortOut<DxaReq>& req_out_;
  uint32_t            bus_delay_;
};

} // namespace vortex
