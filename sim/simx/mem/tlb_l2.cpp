// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#include <VX_config.h>

#ifdef VX_CFG_VM_ENABLE

#include "debug.h"
#include "tlb_l2.h"
#include <algorithm>

using namespace vortex;

L2Tlb::L2Tlb(const SimContext &ctx, const char *name, const std::vector<uint32_t> &client_ports)
    : SimObject(ctx, name)
    // Room for a miss per entry of a client's miss station, all it can have in
    // flight: the link's two-entry stages take a miss a cycle, so the credits
    // never hold one.
    , ReqIn(this, client_ports.size(), VX_CFG_L1_TLB_MSHR_SIZE)
    , RspOut(this, client_ports.size())
    , PtwReqOut(this)
    , PtwRspIn(this)
    , num_clients_(client_ports.size())
    , num_sets_(VX_CFG_L2_TLB_SIZE / VX_CFG_L2_TLB_NUM_WAYS)
    , client_port_(client_ports)
    , port_clients_(VX_CFG_L2_TLB_NUM_PORTS)
    , rr_client_(VX_CFG_L2_TLB_NUM_PORTS, 0)
    , sets_(num_sets_, std::vector<Entry>(VX_CFG_L2_TLB_NUM_WAYS))
    , mega_(VX_CFG_L2_TLB_MEGA_SIZE)
    , mshr_(VX_CFG_L2_TLB_MSHR_SIZE)
    , pipe_(VX_CFG_L2_TLB_NUM_PORTS)
    , rsp_q_(VX_CFG_L2_TLB_NUM_PORTS)
    , rsp_room_(VX_CFG_L2_TLB_NUM_PORTS)
    , rsp_last_(VX_CFG_L2_TLB_NUM_PORTS, 1) {
  for (uint32_t c = 0; c < num_clients_; ++c) {
    port_clients_.at(client_port_.at(c)).push_back(c);
  }
}

L2Tlb::~L2Tlb() {}

void L2Tlb::on_reset() {
  // Translations outlive a launch, as the RTL's do; a satp commit flushes
  // them.
  if (!SimPlatform::instance().launch_resetting()) {
    this->flush();
  }
  for (auto& e : mshr_) {
    e = MshrEntry();
  }
  for (auto &q : pipe_) {
    q = {};
  }
  for (auto &q : rsp_q_) {
    q = {};
  }
  std::fill(rr_client_.begin(), rr_client_.end(), 0);
  // The arbiters start as if the drain was granted last: a hit goes first.
  std::fill(rsp_last_.begin(), rsp_last_.end(), 1);
  rr_miss_ = 0;
  rr_walk_ = 0;
  rr_drain_ = 0;
  drain_sel_ = -1;
}

void L2Tlb::flush() {
  for (auto &set : sets_) {
    for (auto &e : set) {
      e = Entry();
    }
  }
  mega_.flush();
}

bool L2Tlb::busy() const {
  for (uint32_t p = 0; p < VX_CFG_L2_TLB_NUM_PORTS; ++p) {
    if (!pipe_[p].empty() || !rsp_q_[p].empty()) {
      return true;
    }
  }
  for (auto& e : mshr_) {
    if (e.valid) {
      return true;
    }
  }
  return false;
}

bool L2Tlb::lookup(uint64_t vpn, uint64_t *ppn, uint16_t *flags, uint8_t *level, Entry **bump) {
  *bump = nullptr;
  // Megapage side array first (one entry covers the whole range).
  {
    auto res = mega_.lookup(vpn);
    if (res.hit) {
      *ppn = res.ppn;
      *flags = res.flags;
      *level = res.level;
      return true;
    }
  }
  auto& set = sets_.at(vpn % num_sets_);
  for (auto& e : set) {
    if (e.valid && e.level == 0 && e.vpn == vpn) {
      *bump = &e;
      *ppn = e.ppn;
      *flags = e.flags;
      *level = 0;
      return true;
    }
  }
  // 2 MB entries in the set array: indexed and tagged by the 2 MB page
  // number, probed in parallel with the 4 KB set (a second read port).
  if (VX_CFG_L2_TLB_MEGA_IN_SET) {
    const uint64_t mvpn = vpn >> TLB_VPN_LEVEL_BITS;
    for (auto &e : sets_.at(mvpn % num_sets_)) {
      if (e.valid && e.level == 1 && e.vpn == mvpn) {
        *bump = &e;
        *ppn = e.ppn | (vpn & ((uint64_t(1) << TLB_VPN_LEVEL_BITS) - 1));
        *flags = e.flags;
        *level = 1;
        return true;
      }
    }
  }
  return false;
}

void L2Tlb::fill(uint64_t vpn, uint64_t ppn, uint16_t flags, uint8_t level) {
  if (level != 0) {
    mega_.fill(vpn, ppn, flags, level);
    if (VX_CFG_L2_TLB_MEGA_IN_SET && level == 1) {
      fill_set(vpn >> TLB_VPN_LEVEL_BITS, ppn & ~((uint64_t(1) << TLB_VPN_LEVEL_BITS) - 1), flags, 1);
    }
    return;
  }
  fill_set(vpn, ppn, flags, 0);
}

void L2Tlb::fill_set(uint64_t vpn, uint64_t ppn, uint16_t flags, uint8_t level) {
  auto& set = sets_.at(vpn % num_sets_);
  int victim = -1;
  for (size_t w = 0; w < set.size(); ++w) {
    if (!set[w].valid) {
      victim = (int)w;
      break;
    }
  }
  if (victim < 0) {
    for (size_t w = 0; w < set.size(); ++w) {
      if (!set[w].mru) {
        victim = (int)w;
        break;
      }
    }
  }
  if (victim < 0) {
    for (auto& e : set) {
      e.mru = false;
    }
    victim = 0;
  }
  if (set[victim].valid) {
    ++perf_.evictions;
  }
  set[victim].valid = true;
  set[victim].mru = true;
  set[victim].vpn = vpn;
  set[victim].ppn = ppn;
  set[victim].flags = flags;
  set[victim].level = level;
}

void L2Tlb::on_tick() {
  uint64_t cycle = SimPlatform::instance().cycles();
  constexpr uint32_t NO_PORT = VX_CFG_L2_TLB_NUM_PORTS;

  // Last cycle's megapage install lands before this cycle's lookups: the
  // side array's entries and match vector are registered.
  mega_.commit();

  // 1) Consume a walker fill: install it (a fault installs nothing) and mark
  // its entry filled. Its requesters drain from the next cycle (2).
  if (!PtwRspIn.empty()) {
    const TlbRsp& rsp = PtwRspIn.peek();
    uint32_t id = rsp.slot;
    // Dropping a fill would strand every L1 miss station attached to it.
    VX_ASSERT(id < mshr_.size() && mshr_[id].valid,
             "walker fill does not match an outstanding entry");
    auto &e = mshr_[id];
    if (!rsp.fault) {
      fill(e.vpn, rsp.ppn, rsp.flags, rsp.level);
    }
    e.filled = true;
    e.fault = rsp.fault;
    e.ppn = rsp.ppn;
    e.flags = rsp.flags;
    e.level = rsp.level;
    PtwRspIn.pop();
  }

  // Each response buffer's ready, as this cycle starts.
  for (uint32_t p = 0; p < VX_CFG_L2_TLB_NUM_PORTS; ++p) {
    rsp_room_[p] = (rsp_q_[p].size() < RSP_BUF_SIZE);
  }

  // Each port's response buffer sends its head through the client link's
  // response switches (its bound latency).
  for (auto &q : rsp_q_) {
    if (!q.empty()) {
      const TlbRsp &out = q.front();
      if (!RspOut.at(out.client_id).full()) {
        RspOut.at(out.client_id).send(out);
        q.pop();
      }
    }
  }

  // 2) The drain: the entry selected last cycle offers its oldest requester's
  // response to that requester's port. The port's arbiter takes it or the
  // port's ready lookup hit, round-robin, while its buffer has room; one
  // requester drains a cycle at most. The selection is re-made every cycle
  // from the lagging pointer (after step 3), so a drain that is not taken
  // can lose it to a newer filled entry. A selected entry with an empty
  // queue is a dead cycle.
  int drain_sel = drain_sel_;
  uint32_t drain_port = NO_PORT;
  if (drain_sel >= 0 && !mshr_[drain_sel].requesters.empty()) {
    drain_port = client_port_.at(mshr_[drain_sel].requesters.front().first);
  }
  bool drain_go = false;
  if (drain_port != NO_PORT && rsp_room_[drain_port]) {
    bool hit_ready = false;
    const auto &pipe = pipe_[drain_port];
    if (!pipe.empty() && pipe.front().first <= cycle && !pipe.front().second.report_only) {
      uint64_t ppn;
      uint16_t flags;
      uint8_t level;
      Entry *bump;
      hit_ready = lookup(pipe.front().second.vpn, &ppn, &flags, &level, &bump);
    }
    drain_go = !(hit_ready && rsp_last_[drain_port]);
  }
  int drained = -1;
  if (drain_go) {
    auto &e = mshr_[drain_sel];
    auto [client, slot] = e.requesters.front();
    e.requesters.pop_front();
    TlbRsp out;
    out.ppn = e.ppn;
    out.flags = e.flags;
    out.level = e.level;
    out.fault = e.fault;
    out.client_id = client;
    out.slot = slot;
    rsp_q_[drain_port].push(out);
    rsp_last_[drain_port] = 1;
    drained = drain_sel;
  }

  // 3) Retire each port's lookup-pipe head once its latency has elapsed. A
  // hit takes its port's response buffer when the arbiter grants it. A miss
  // needs an MSHR slot (or a same-VPN entry to attach to, a filled one still
  // draining included); one miss per tick may allocate, granted round-robin
  // over the ports, and a head that is not granted or finds neither stalls.
  bool miss_granted = false;
  bool report_sent = false;
  int joined = -1;
  int allocated = -1;
  for (uint32_t n = 0; n < VX_CFG_L2_TLB_NUM_PORTS; ++n) {
    uint32_t p = (rr_miss_ + n) % VX_CFG_L2_TLB_NUM_PORTS;
    auto &pipe = pipe_[p];
    if (pipe.empty() || pipe.front().first > cycle) {
      continue;
    }
    const TlbReq &req = pipe.front().second;
    if (req.report_only) {
      // Pure fault report: no lookup, no MSHR, no response — forward it
      // to the walker, which owns the latch the host reads.
      if (!PtwReqOut.full()) {
        PtwReqOut.send(req, 1);
        pipe.pop();
      }
      report_sent = true;
      break;
    }
    uint64_t ppn;
    uint16_t flags;
    uint8_t level;
    Entry *bump;
    if (lookup(req.vpn, &ppn, &flags, &level, &bump)) {
      if (!rsp_room_[p] || (p == drain_port && drain_go)) {
        continue;
      }
      ++perf_.hits;
      if (bump != nullptr) {
        bump->mru = true;
      }
      TlbRsp out;
      out.ppn = ppn;
      out.flags = flags;
      out.level = level;
      out.client_id = req.client_id;
      out.slot = req.slot;
      rsp_q_[p].push(out);
      rsp_last_[p] = 0;
      pipe.pop();
    } else {
      if (miss_granted) {
        continue;
      }
      miss_granted = true;
      ++perf_.misses;
      int id = -1;
      for (size_t i = 0; i < mshr_.size(); ++i) {
        if (mshr_[i].valid && mshr_[i].vpn == req.vpn) {
          id = (int)i;
          ++perf_.mshr_dedups;
          break;
        }
      }
      if (id < 0) {
        for (size_t i = 0; i < mshr_.size(); ++i) {
          if (!mshr_[i].valid) {
            id = (int)i;
            allocated = id;
            mshr_[i] = MshrEntry();
            mshr_[i].valid = true;
            mshr_[i].vpn = req.vpn;
            mshr_[i].access = req.access;
            mshr_[i].amo = req.amo;
            break;
          }
        }
      }
      // The queue's room is its count as the cycle started: a drain this
      // cycle frees its slot for the next one.
      if (id >= 0 && mshr_[id].requesters.size() + (id == drained ? 1 : 0) < MAX_REQUESTERS_PER_ENTRY) {
        mshr_[id].requesters.emplace_back(req.client_id, req.slot);
        joined = id;
        pipe.pop();
        rr_miss_ = (p + 1) % VX_CFG_L2_TLB_NUM_PORTS;
      }
    }
  }

  // Next cycle's drain selection: the filled entries, this cycle's fill
  // included, round-robin from a pointer that moves past each drained entry
  // a cycle late, so an entry can win two drains in a row. An entry freeing
  // this cycle still counts, as in the RTL.
  int next_sel = -1;
  for (size_t n = 0; n < mshr_.size(); ++n) {
    size_t i = (rr_drain_ + n) % mshr_.size();
    if (mshr_[i].valid && mshr_[i].filled) {
      next_sel = (int)i;
      break;
    }
  }
  if (drained >= 0) {
    rr_drain_ = uint32_t((drained + 1) % mshr_.size());
  }
  drain_sel_ = next_sel;

  // The entry selected for this cycle's drain frees once its queue is empty
  // and no request joined it this cycle; its slot takes a new miss from the
  // next cycle.
  if (drain_sel >= 0 && drain_sel != joined) {
    auto &e = mshr_[drain_sel];
    if (e.valid && e.filled && e.requesters.empty()) {
      e = MshrEntry();
    }
  }

  if (report_sent) {
    return;
  }

  // 4) Issue one pending walk request, round-robin from the entry after the
  // last issued one so a pending entry cannot be passed over indefinitely.
  // An entry is pending from the cycle after its allocation (its valid bit
  // is registered); the send's cycle is the miss station's issue register.
  for (size_t n = 0; n < mshr_.size(); ++n) {
    size_t i = (rr_walk_ + n) % mshr_.size();
    auto& e = mshr_[i];
    if (!e.valid || e.issued || (int)i == allocated) {
      continue;
    }
    if (PtwReqOut.full()) {
      break;
    }
    TlbReq walk;
    walk.vpn = e.vpn;
    walk.access = e.access;
    walk.amo = e.amo;
    walk.client_id = 0;
    walk.slot = (uint32_t)i;
    PtwReqOut.send(walk, 1);
    DT(4, this->name() << " walk-req: " << walk);
    e.issued = true;
    rr_walk_ = uint32_t((i + 1) % mshr_.size());
    break;
  }

  // 5) Accept one new lookup per port (round-robin over its clients).
  for (uint32_t p = 0; p < VX_CFG_L2_TLB_NUM_PORTS; ++p) {
    const auto &clients = port_clients_[p];
    for (uint32_t n = 0; n < clients.size(); ++n) {
      uint32_t i = (rr_client_[p] + n) % clients.size();
      uint32_t c = clients[i];
      if (ReqIn.at(c).empty()) {
        continue;
      }
      ++perf_.reads;
      pipe_[p].emplace(cycle + VX_CFG_L2_TLB_LATENCY, ReqIn.at(c).peek());
      ReqIn.at(c).pop();
      rr_client_[p] = i + 1;
      break;
    }
  }
}

#endif // VX_CFG_VM_ENABLE
