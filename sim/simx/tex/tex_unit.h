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

#include <array>
#include "types.h"
#include "instr_trace.h"
#include "constants.h"

namespace vortex {

class Core;

// TexReq — per-issue texture sample packet on the cluster TEX bus.
// The simulator-only fields (`trace`, `block_id`) ride alongside and
// round-trip via TexRsp so the SfuUnit can route the completed trace
// back to its writeback output lane.
struct TexReq {
  uint64_t                                uuid       = 0;
  uint32_t                                tag        = 0;     // {core_local, queue_slot} routing tag
  uint32_t                                stage      = 0;
  uint64_t                                tmask_bits = 0;     // active-thread bitmask (VX_CFG_NUM_THREADS lsbs)
  std::array<int32_t,  VX_CFG_NUM_THREADS>       u          = {};    // s32 fixed-point coord (TEX_FXD_FRAC bits)
  std::array<int32_t,  VX_CFG_NUM_THREADS>       v          = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS>       lod        = {};
  // vx_tex_cmp: the f32 reference each lane compares its taps against.
  bool cmp = false;
  std::array<uint32_t, VX_CFG_NUM_THREADS> ref = {};
  // TEX format extension: VX_TEX_ARG_PAIR set (the B,A halves of a wide format).
  bool pair = false;

  // SimX-only: routing back to the per-core SfuUnit writeback.
  instr_trace_t* trace    = nullptr;
  uint32_t       block_id = 0;
  uint32_t wid = 0; // issuing warp (the timing model's pair buffer)
  // Descriptor-mode TEX: the texture is the descriptor at `handle` (the warp's
  // VX_CSR_TEX_DESC); the TEX core resolves it to a descriptor slot (`stage`).
  bool desc = false;
  uint64_t handle = 0;
#ifdef VX_DBG_TEX_DESC_LATE_LATCH
  // known-bad control: the TEX core reads the warp's VX_CSR_TEX_DESC at the
  // head's compare instead of taking the value latched at issue (the RTL's
  // VX_DBG_TEX_DESC_LATE_LATCH); a control only, it reads across the channel
  const Word *late_handle = nullptr;
#endif

  TexReq() = default;

  // Required by TxRxArbiter's DT(4, ... << req) trace at simx/types.h.
  friend std::ostream& operator<<(std::ostream& os, const TexReq& req) {
    os << "tag=0x" << std::hex << req.tag << std::dec
       << ", stage=" << req.stage << ", tmask=0x" << std::hex << req.tmask_bits
       << std::dec << " (#" << req.uuid << ")";
    return os;
  }
};

// TexRsp — final filtered texels for an in-flight TexReq. Carries `trace`
// and `block_id` back through the arbiter so SfuUnit can land the trace
// on the correct writeback output.
struct TexRsp {
  uint64_t                            uuid     = 0;
  uint32_t                            tag      = 0;
  std::array<uint32_t, VX_CFG_NUM_THREADS>   texels   = {};
  instr_trace_t*                      trace    = nullptr;
  uint32_t                            block_id = 0;

  TexRsp() = default;
  // Allow Req → Rsp copy in TxRxArbiter's bypass binding.
  TexRsp(const TexReq& req)
    : uuid(req.uuid), tag(req.tag), texels{}, trace(req.trace), block_id(req.block_id) {}

  // Required by TxRxArbiter's DT(4, ... << rsp) trace at simx/types.h.
  friend std::ostream& operator<<(std::ostream& os, const TexRsp& rsp) {
    os << "tag=0x" << std::hex << rsp.tag << std::dec
       << " (#" << rsp.uuid << ")";
    return os;
  }
};

using TexBusArbiter = TxRxArbiter<TexReq, TexRsp>;

class TexCore;

// Per-core SFU PE for vx_tex. Plain (non-SimObject) helper owned by SfuUnit.
// Decodes (u, v, lod) per active thread plus the TEX stage from
// `IntrTexArgs`, allocates a tag-store slot, and sends a TexReq onto the
// SFU's outbound TexBus channel. Returns the trace on success, nullptr on
// backpressure (SfuUnit retries idempotently next cycle).
class TexUnit {
public:
  // bus_delay: extra cycles a request spends merging with other SFU blocks'
  // requests onto the core's texture bus.
  TexUnit(Core* core, SimPortOut<TexReq>& req_out, uint32_t bus_delay = 0)
    : core_(core), req_out_(req_out), bus_delay_(bus_delay) {}

  // Submit one sample request: u/v/lod ride src_data[0..2], the texel returns in
  // rd. Returns the trace if accepted, or nullptr on full output channel.
  instr_trace_t* process(instr_trace_t* trace, uint32_t block_id);

#ifdef VX_SIMX_TEX_DESC
  // The warps' VX_CSR_TEX_DESC words, owned by the SFU that owns this unit.
  void set_tex_desc(const std::array<Word, VX_CFG_NUM_WARPS> *tex_desc) { tex_desc_ = tex_desc; }
#endif

private:
#ifdef VX_SIMX_TEX_DESC
  const std::array<Word, VX_CFG_NUM_WARPS> *tex_desc_ = nullptr;
#endif
  Core*               core_;
  SimPortOut<TexReq>& req_out_;
  uint32_t            bus_delay_;
};

} // namespace vortex
