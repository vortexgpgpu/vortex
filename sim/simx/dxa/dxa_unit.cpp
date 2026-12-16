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

#include "dxa_unit.h"
#include "core.h"
#include "constants.h"
#include "debug.h"
#include <algorithm>

using namespace vortex;

static_assert(VX_CFG_NUM_ALU_LANES >= 4,
              "the DXA descriptor is packed by WGATHER, which gathers within groups of 4 lanes, "
              "so the ALU must hold a whole group in one packet");
static_assert(VX_CFG_NUM_SFU_LANES == VX_CFG_NUM_THREADS,
              "the DXA issues a whole warp's copy per instruction, so it requires "
              "VX_CFG_NUM_SFU_LANES == VX_CFG_NUM_THREADS");

// The first lane of the first ALU packet with an active lane. WGATHER writes
// every lane of each packet the ALU executes, and the ALU does not execute an
// all-masked packet, so that packet holds the gathered arguments.
static uint32_t wgather_arg_base(const ThreadMask &tmask) {
  if (VX_CFG_NUM_ALU_LANES >= VX_CFG_NUM_THREADS) {
    return 0;
  }
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (tmask.test(t)) {
      return (t / VX_CFG_NUM_ALU_LANES) * VX_CFG_NUM_ALU_LANES;
    }
  }
  return 0;
}

instr_trace_t *DxaUnit::process(instr_trace_t *trace, uint32_t block) {
#if VX_CFG_DXA_COMPACT
  auto &p = posted_.at(block);
  const uint8_t form = std::get<IntrDxaArgs>(trace->instr_ptr->get_args()).form;
  const bool bar_form = (form >= 3);
  // a copy goes straight to the engine only with nothing posted ahead of it
  const bool hold = bar_form || (p.bar_n != 0) || (p.copy_n != 0);
  if ((bar_form && p.bar_n == kBufSize) || (hold ? (p.copy_n == kBufSize) : req_out_.full())) {
    return nullptr;
  }
#else
  __unused(block);
  if (req_out_.full()) {
    return nullptr;
  }
#endif

  // 4-lane wgather encoding, from lane b = wgather_arg_base():
  //   Lane b+0: rs1=smem_addr, rs2=coord2
  //   Lane b+1: rs1=meta,      rs2=coord3
  //   Lane b+2: rs1=coord0,    rs2=coord4
  //   Lane b+3: rs1=coord1,    rs2=cta_mask (its low min(NUM_WARPS, 32) bits)
  auto& rs1 = trace->src_data[0];
  auto& rs2 = trace->src_data[1];
  const uint32_t b = wgather_arg_base(trace->tmask);

  uint64_t smem_addr = static_cast<uint64_t>(rs1.at(b + 0).u);
  uint32_t meta = rs1.at(b + 1).u;
  uint32_t coords[5] = {
      static_cast<uint32_t>(rs1.at(b + 2).u),
      static_cast<uint32_t>(rs1.at(b + 3).u),
      static_cast<uint32_t>(rs2.at(b + 0).u),
      static_cast<uint32_t>(rs2.at(b + 1).u),
      static_cast<uint32_t>(rs2.at(b + 2).u),
  };
  // The multicast mask is a 32-bit field of the issue ABI, as meta and the coordinates are.
  constexpr uint32_t kMaskBits = std::min<uint32_t>(VX_CFG_NUM_WARPS, 32);
  uint32_t cta_mask = static_cast<uint32_t>(rs2.at(b + 3).u) & static_cast<uint32_t>((uint64_t(1) << kMaskBits) - 1);
#if VX_CFG_DXA_COMPACT
  static_assert(VX_CFG_XLEN == 64, "the compact copy forms need XLEN 64");
  if (std::get<IntrDxaArgs>(trace->instr_ptr->get_args()).form != 0) {
    // the first active lane's two registers carry a 2D unicast copy
    uint32_t t = 0;
    while (t + 1 < VX_CFG_NUM_THREADS && !trace->tmask.test(t)) {
      ++t;
    }
    const uint64_t a = rs1.at(t).u;
    const uint64_t c = rs2.at(t).u;
    smem_addr = a & 0xffffffffull;
    meta = uint32_t(a >> 32);
    coords[0] = uint32_t(c);
    coords[1] = uint32_t(c >> 32);
    coords[2] = coords[3] = coords[4] = 0;
    cta_mask = 0;
  }
#endif
  static_assert(VX_DCR_DXA_DESC_COUNT == 16, "the 4-bit slot field addresses every descriptor slot");
  // The issuer's cluster rank rides in meta[31:27] (VX_dxa_pkg DXA_MC_RANK_LSB);
  // the barrier payload keeps meta[26:4].
  uint32_t mc_rank = meta >> 27;
  uint32_t desc_slot = meta & 0x0fu;
  uint32_t raw_bar = (meta >> 4) & 0x007fffffu;

  DxaReq req;
  req.core      = core_;
  req.uuid      = trace->uuid;
  req.wid       = trace->wid;
  req.desc_slot = desc_slot;
  // Keep raw bar_id; multicast offset arithmetic relies on encoded form
  // (cta_no in low 8 bits → bar_id + cta_idx targets next CTA's same bar).
  // Release call site decodes via bar_decode_id().
  req.bar_id    = raw_bar;
  req.cta_mask  = cta_mask;
  req.mc_rank = mc_rank;
  req.smem_addr = smem_addr;
  for (int i = 0; i < 5; ++i) req.coords[i] = coords[i];
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
  req.is_s2g = std::get<IntrDxaArgs>(trace->instr_ptr->get_args()).s2g;
#endif

  // Barrier pre-registration is the kernel's responsibility via
  // vx_barrier_expect_tx(). The DXA pipeline only emits release events on
  // completion; pre-registration happens explicitly per-CTA so multicast
  // destinations correctly wait.

#if VX_CFG_DXA_COMPACT
  if (hold) {
    p.copies[(p.copy_head + p.copy_n) % kBufSize] = req;
    ++p.copy_n;
    if (bar_form) {
      const uint64_t now = SimPlatform::instance().cycles();
      p.bars[(p.bar_head + p.bar_n) % kBufSize] = {bar_decode_id(raw_bar, VX_CFG_NUM_BARRIERS), trace->wid, form == 4, now + 1};
      ++p.bar_n;
    }
    return trace;
  }
#endif
  req_out_.send(req, 1 + bus_delay_);
  DT(4, "dxa-unit submit: core=" << core_->id() << ", wid=" << trace->wid
     << ", slot=" << desc_slot << ", bar=" << raw_bar
     << ", cta_mask=0x" << std::hex << cta_mask << std::dec);
  return trace;
}

#if VX_CFG_DXA_COMPACT
bool DxaUnit::bar_ready(uint32_t block) const {
  const auto &p = posted_.at(block);
  return (p.bar_n != 0) && (p.bars[p.bar_head].ready <= SimPlatform::instance().cycles());
}

void DxaUnit::bar_grant(uint32_t block, SimPortOut<BarReq> &bar_out) {
  auto &p = posted_.at(block);
  const auto &b = p.bars[p.bar_head];
  // one request: the barrier unit attaches the transaction, then arrives
  bar_out.send({BarReq::ATTACH, b.bar_id, 1, b.wid, false}, 1);
  if (b.arrive) {
    bar_out.send({BarReq::ARRIVE, b.bar_id, 1, b.wid, false}, 1);
  }
  p.bar_head = (p.bar_head + 1) % kBufSize;
  --p.bar_n;
}

void DxaUnit::release(uint32_t block) {
  auto &p = posted_.at(block);
  if (p.copy_n == 0 || p.bar_n != 0 || req_out_.full()) {
    return;
  }
  req_out_.send(p.copies[p.copy_head], 1 + bus_delay_);
  p.copy_head = (p.copy_head + 1) % kBufSize;
  --p.copy_n;
}

bool DxaUnit::posted() const {
  for (const auto &p : posted_) {
    if (p.bar_n != 0 || p.copy_n != 0) {
      return true;
    }
  }
  return false;
}

void DxaUnit::reset() {
  posted_.fill(Posted{});
}
#endif
