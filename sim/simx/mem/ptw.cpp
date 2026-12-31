// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#include <VX_config.h>

#ifdef VX_CFG_VM_ENABLE

#include "ptw.h"
#include "debug.h"
#include <cstring>
#include <util.h>

using namespace vortex;

Ptw::Ptw(const SimContext& ctx, const char* name)
  : SimObject(ctx, name)
  , ReqIn(this)
  , RspOut(this)
  , MemReqOut(this)
  , MemRspIn(this)
  , walkers_(VX_CFG_PTW_NUM_WALKERS)
  , walk_cache_(VX_CFG_PTW_WALK_CACHE_SIZE)
{}

Ptw::~Ptw() {}

void Ptw::on_reset() {
  for (auto& w : walkers_) {
    w = Walker();
  }
  pte_stage_ = PteStage();
  wc_write_ = WcWrite();
  mem_rr_ = 0;
  rsp_rr_ = 0;
  // The walk cache outlives a launch, as the RTL's does; a satp commit
  // flushes it.
  if (!SimPlatform::instance().launch_resetting()) {
    for (auto &e : walk_cache_) {
      e = WcEntry();
    }
  }
  // fault_ deliberately survives: a launch is reset per dispatch, and a
  // fault raised by one launch of a batch must still be readable after the
  // next one starts. It clears when the host reads the report.
}

void Ptw::set_satp(uint64_t satp) {
  satp_ = std::make_unique<SATP_t>(satp);
  this->flush_walk_cache();
}

void Ptw::clear_fault() {
  fault_ = FaultInfo();
}

void Ptw::flush_walk_cache() {
  for (auto& e : walk_cache_) {
    e.valid = false;
  }
  wc_write_ = WcWrite();
}

bool Ptw::busy() const {
  if (pte_stage_.valid) {
    return true;
  }
  for (auto& w : walkers_) {
    if (w.state != W_IDLE) {
      return true;
    }
  }
  return false;
}

void Ptw::raise_fault(const Walker& w) {
  if (!fault_.valid) {
    fault_.valid = true;
    fault_.va = w.vpn << VX_VM_PAGE_LOG2_SIZE;
    fault_.access = (uint8_t)w.access;
    fault_.amo = w.amo;
  }
}

void Ptw::on_pte_response(Walker& w, const MemRsp& rsp) {
  uint64_t pte_bytes = 0;
  if (rsp.data) {
    uint32_t byte_off = (uint32_t)(w.pte_addr & (VX_CFG_MEM_BLOCK_SIZE - 1));
    std::memcpy(&pte_bytes,
                reinterpret_cast<const uint8_t*>(rsp.data->data()) + byte_off,
                VX_VM_PTE_SIZE);
  }
  PTE_t pte(pte_bytes);

  // Validity per the RISC-V privileged spec (Sv32/Sv39).
  bool invalid = (pte.v == 0) | ((pte.r == 0) & (pte.w == 1));
  if (invalid) {
    w.fault = true;
    w.state = W_FILL;
    return;
  }

  bool is_leaf = (pte.r != 0) | (pte.w != 0) | (pte.x != 0);
  if (is_leaf) {
    // Superpage PPN low bits must be zero (misaligned superpage).
    uint32_t shift = w.level * TLB_VPN_LEVEL_BITS;
    uint64_t low_mask = (uint64_t(1) << shift) - 1;
    bool misaligned = (pte.ppn & low_mask) != 0;
    // Only structural faults are raised here. Permissions belong to the
    // requester: a walk is shared by requests of differing intent, so a
    // check here would judge them all by whichever one allocated it.
    if (misaligned) {
      w.fault = true;
      w.state = W_FILL;
      return;
    }
    w.final_ppn = pte.ppn;
    w.flags = pte.tlb_flags();
    w.leaf_level = w.level;
    w.state = W_FILL;
    return;
  }

  // Interior node: a non-leaf at level 0 exhausts the walk.
  if (w.level == 0) {
    w.fault = true;
    w.state = W_FILL;
    return;
  }
  w.cur_ppn = pte.ppn;
  --w.level;
  if (w.level == 0) {
    // Cache the last-level table so spatially-adjacent walks skip the
    // non-leaf fetches.
    wc_write_.valid = true;
    wc_write_.tag = w.vpn >> TLB_VPN_LEVEL_BITS;
    wc_write_.table_ppn = w.cur_ppn;
  }
  w.state = W_REQ;
}

void Ptw::on_tick() {
  const uint64_t now = SimPlatform::instance().cycles();

  // 1) A walker takes its PTE response (demuxed by the request tag) the
  // cycle it reaches it: a cycle after the port, through the PTE port
  // arbiter's response register, with several walkers; at the port with
  // one. Its next state, the next level's fetch or the result, is
  // registered and acts from the following cycle.
  if (pte_stage_.valid) {
    auto &w = walkers_.at(pte_stage_.wid);
    on_pte_response(w, pte_stage_.rsp);
    w.act_at = now + 1;
    pte_stage_.valid = false;
  }
  if (!MemRspIn.empty()) {
    const MemRsp& rsp = MemRspIn.peek();
    uint32_t wid = rsp.tag;
    // A PTE response that matches no waiting walker cannot be recovered:
    // the walker it belonged to would wait forever and hang the launch.
    VX_ASSERT(wid < walkers_.size() && walkers_[wid].state == W_WAIT,
             "PTE response does not match a waiting walker");
    if (RSP_BUF != 0) {
      pte_stage_.valid = true;
      pte_stage_.wid = wid;
      pte_stage_.rsp = rsp;
    } else {
      auto &w = walkers_[wid];
      on_pte_response(w, rsp);
      w.act_at = now + 1;
    }
    MemRspIn.pop();
  }

  // 2) The PTE port arbiter takes one fetch a cycle, round-robin over the
  // walkers whose request is up.
  for (uint32_t n = 0; n < walkers_.size(); ++n) {
    uint32_t i = (mem_rr_ + n) % walkers_.size();
    auto& w = walkers_[i];
    if (w.state != W_REQ || w.act_at > now) {
      continue;
    }
    uint32_t shift = VX_VM_PAGE_LOG2_SIZE + w.level * TLB_VPN_LEVEL_BITS;
    uint64_t idx = (w.vpn << VX_VM_PAGE_LOG2_SIZE) >> shift;
    idx &= (uint64_t(1) << TLB_VPN_LEVEL_BITS) - 1;
    w.pte_addr = (w.cur_ppn * VX_VM_PT_SIZE) + (idx * VX_VM_PTE_SIZE);
    MemReq req(MemOp::LD, w.pte_addr, nullptr, 0, i, 0, 0);
    if (MemReqOut.try_send(req)) {
      DT(4, this->name() << " pte-req: level=" << (int)w.level
                         << ", addr=0x" << std::hex << w.pte_addr << std::dec);
      w.state = W_WAIT;
      mem_rr_ = i + 1;
    }
    break;
  }

  // 3) The result arbiter takes one walker's result a cycle, round-robin,
  // into its output register, the link's one-cycle send; the walker is idle
  // from the next cycle. With one walker the arbiter is a wire: the result
  // leaves in the cycle the walker enters its result state, so it is sent
  // a cycle ahead, and the walker idles the cycle after it leaves.
  constexpr uint64_t lead = 1 - RSP_BUF;
  for (uint32_t n = 0; n < walkers_.size(); ++n) {
    uint32_t i = (rsp_rr_ + n) % walkers_.size();
    auto &w = walkers_[i];
    if (w.state != W_FILL || w.act_at > now + lead) {
      continue;
    }
    if (RspOut.full()) {
      break;
    }
    TlbRsp rsp;
    rsp.slot = w.mshr_slot;
    if (w.fault) {
      // The first fault latches the report the host reads back; the
      // response carries no translation, so the requester kills the
      // access rather than installing one.
      raise_fault(w);
      rsp.fault = true;
    } else {
      uint32_t shift = w.leaf_level * TLB_VPN_LEVEL_BITS;
      uint64_t low_mask = (uint64_t(1) << shift) - 1;
      rsp.ppn = (w.final_ppn & ~low_mask) | (w.vpn & low_mask);
      rsp.flags = w.flags;
      rsp.level = w.leaf_level;
      DT(4, this->name() << " walk-fill: " << rsp);
    }
    RspOut.send(rsp, 1);
    perf_.walk_latency += (now - w.start_cycle);
    w.state = W_IDLE;
    w.idle_at = now + 1 + lead;
    rsp_rr_ = i + 1;
    break;
  }

  // 4) A report carries a fault caught against a cached translation: latch
  // it and retire the request, no walk and no response.
  if (!ReqIn.empty() && ReqIn.peek().report_only) {
    const TlbReq& req = ReqIn.peek();
    Walker w;
    w.vpn = req.vpn;
    w.access = req.access;
    w.amo = req.amo;
    raise_fault(w);
    ReqIn.pop();
  } else if (!ReqIn.empty()) {
    // 5) Dispatch a new walk to the lowest idle walker; it fetches from the
    // next cycle.
    // Without a root there is nothing to walk and the request would sit
    // here forever, stalling the miss station that owns it.
    VX_ASSERT(satp_ != nullptr, "walk requested before the page-table root was set");
    for (auto& w : walkers_) {
      if (w.state != W_IDLE || w.idle_at > now) {
        continue;
      }
      const TlbReq& req = ReqIn.peek();
      w.vpn = req.vpn;
      w.access = req.access;
      w.amo = req.amo;
      w.mshr_slot = req.slot;
      w.fault = false;
      w.level = VX_VM_PT_LEVEL - 1;
      w.cur_ppn = satp_->get_base_ppn();
      w.start_cycle = now;
      w.act_at = now + 1;
      ++perf_.walks;
      // Walk-cache probe: a hit skips straight to the last-level table.
      uint64_t tag = req.vpn >> TLB_VPN_LEVEL_BITS;
      auto& e = walk_cache_.at(tag % walk_cache_.size());
      if (e.valid && e.tag == tag && VX_VM_PT_LEVEL > 1) {
        w.level = 0;
        w.cur_ppn = e.table_ppn;
        ++perf_.wc_hits;
      }
      w.state = W_REQ;
      ReqIn.pop();
      break;
    }
  }

  // 6) A walk-cache write lands at the end of its cycle: this cycle's
  // dispatch probed the table as the cycle started.
  if (wc_write_.valid) {
    auto &e = walk_cache_.at(wc_write_.tag % walk_cache_.size());
    e.valid = true;
    e.tag = wc_write_.tag;
    e.table_ppn = wc_write_.table_ppn;
    wc_write_.valid = false;
  }
}

///////////////////////////////////////////////////////////////////////////////

PtwMux::PtwMux(const SimContext& ctx, const char* name, uint32_t num_inputs)
  : SimObject(ctx, name)
  , ReqIn(this, num_inputs, 2)
  , RspOut(this, num_inputs)
  , ReqOut(this)
  , RspIn(this)
  , num_inputs_(num_inputs)
{}

PtwMux::~PtwMux() {}

void PtwMux::on_reset() {
  grant_rr_ = 0;
}

void PtwMux::on_tick() {
  // Fills route back by the input index carried in the slot's high bits.
  if (!RspIn.empty()) {
    TlbRsp rsp = RspIn.peek();
    uint32_t input = rsp.slot >> SLOT_BITS;
    VX_ASSERT(input < num_inputs_, "PtwMux fill routes to a missing input");
    if (!RspOut.at(input).full()) {
      rsp.slot &= (1u << SLOT_BITS) - 1;
      RspOut.at(input).send(rsp, 1);
      RspIn.pop();
    }
  }

  // One request per tick, round-robin over the clusters.
  if (ReqOut.full()) {
    return;
  }
  for (uint32_t i = 0; i < num_inputs_; ++i) {
    uint32_t g = (grant_rr_ + i) % num_inputs_;
    if (ReqIn.at(g).empty()) {
      continue;
    }
    TlbReq req = ReqIn.at(g).peek();
    VX_ASSERT(req.slot < (1u << SLOT_BITS), "L2-TLB slot overflows the mux id space");
    req.slot |= g << SLOT_BITS;   // report_only fills nothing; encoding is harmless
    ReqOut.send(req, 1);
    ReqIn.at(g).pop();
    grant_rr_ = g + 1;
    break;
  }
}

#endif // VX_CFG_VM_ENABLE
