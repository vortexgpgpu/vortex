// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#include <VX_config.h>

#ifdef VX_CFG_VM_ENABLE

#include "mmu.h"
#include "debug.h"

using namespace vortex;

Mmu::Mmu(const SimContext &ctx,
         const char *name,
         uint32_t num_ports,
         uint32_t tlb_size,
         uint32_t client_id,
         bool exec_side,
         bool rsp_reg,
         bool write_enable,
         bool always_join,
         bool flush_order,
         uint32_t num_clients)
    : SimObject(ctx, name)
    , ReqIn(this, num_ports, REQ_IN_SIZE)
    , RspOut(this, num_ports)
    , ReqOut(this, num_ports)
    , RspIn(this, num_ports, 2)
    , TlbMissOut(this)
    // Room for a fill per miss-station entry: the miss station takes a fill
    // every cycle, so the link never holds one.
    , TlbFillIn(this, VX_CFG_L1_TLB_MSHR_SIZE)
    , ClientIdleOut(this, num_clients)
    , num_ports_(num_ports)
    , ports_per_client_((num_clients != 0) ? (num_ports / num_clients) : num_ports)
    , client_id_(client_id)
    , exec_side_(exec_side)
    , rsp_reg_(rsp_reg)
    , write_enable_(write_enable)
    , always_join_(always_join)
    , flush_order_(write_enable && flush_order)
    , reserved_port_(num_ports)
    , tlb_(tlb_size)
    , mshr_(VX_CFG_L1_TLB_MSHR_SIZE)
    , stage_(num_ports)
    , stage_ready_(num_ports)
    , fault_rsp_(num_ports)
    , kill_room_(num_ports)
    , pf_slot_(num_ports)
    , client_idle_sent_(num_clients, true) {
  VX_ASSERT(num_clients <= 64 && (num_clients == 0 || num_ports % num_clients == 0),
            this->name() << " cannot split " << num_ports << " ports among " << num_clients << " clients");
  for (auto& in : ReqIn) {
    in.set_registered_ready(true);
  }
  for (auto &q : stage_) {
    q.reserve(STAGE_SIZE);
  }
}

Mmu::~Mmu() {}

void Mmu::on_reset() {
  for (auto& e : mshr_) {
    e = MshrEntry();
  }
  for (auto &q : stage_) {
    q.clear();
  }
  for (auto& q : fault_rsp_) {
    q = {};
  }
  for (auto& s : pf_slot_) {
    s.reset();
  }
  next_park_port_ = 0;
  rr_miss_ = 0;
  rr_drain_ = 0;
  drain_sel_ = -1;
  reserved_port_ = num_ports_;
  reports_.clear();
  client_idle_sent_.assign(client_idle_sent_.size(), true);
  for (auto &out : ReqOut) {
    if (out.endpoint() != nullptr) {
      out.track_taken();
    }
  }
  // Translations outlive a launch, as the RTL TLBs do: the runtime commits
  // satp after every page-table change, and that commit flushes them.
  if (!SimPlatform::instance().launch_resetting()) {
    tlb_.flush();
  }
}

void Mmu::set_satp(uint64_t satp) {
  // Every commit flushes, the same satp included: the runtime re-commits it
  // after a page-table change to drop the stale translations.
  satp_ = std::make_unique<SATP_t>(satp);
  tlb_.flush(); // sfence.vma
}

bool Mmu::empty() const {
  for (auto& e : mshr_) {
    if (e.valid) {
      return false;
    }
  }
  for (auto &q : stage_) {
    if (!q.empty()) {
      return false;
    }
  }
  for (auto& q : fault_rsp_) {
    if (!q.empty()) {
      return false;
    }
  }
  for (auto& s : pf_slot_) {
    if (s) {
      return false;
    }
  }
  return reports_.empty();
}

bool Mmu::client_idle(uint32_t client) const {
  uint32_t first = client * ports_per_client_;
  for (uint32_t p = first; p < first + ports_per_client_; ++p) {
    if (!fault_rsp_.at(p).empty() || pf_slot_.at(p)) {
      return false;
    }
    // A request in the input stage, or in the output register (a hit, a
    // bypass or a replay) until the cycle the next stage takes it, is still
    // held here.
    if (ReqIn.at(p).size() != 0 || !stage_.at(p).empty() || ReqOut.at(p).held()) {
      return false;
    }
  }
  // An entry counts for a client while the client has requests parked on it.
  for (auto &e : mshr_) {
    if (e.valid && ((e.clients >> client) & 1)) {
      return false;
    }
  }
  for (auto &r : reports_) {
    if (r.first == client) {
      return false;
    }
  }
  return true;
}

bool Mmu::needs_translation(const MemReq& req) const {
  // The runtime installs identity PTEs at boot for every PA-addressed
  // region (kernel image, page table, stacks), so a plain access
  // post-SATP-set walks the page table — no address-range bypass is
  // needed. BARE mode (SATP unprogrammed) skips translation, covering
  // the few instruction fetches between reset and the kernel's csrw
  // satp. IO-flagged requests skip it too: the IO/OM apertures carry
  // device registers or encoded coordinates, not virtual addresses. So do
  // flush tokens, which carry no address.
  if (!satp_ || satp_->get_mode() == BARE) {
    return false;
  }
  if (req.flags.io || req.flags.flush) {
    return false;
  }
  return true;
}

int Mmu::mshr_find(uint64_t vpn) const {
  for (size_t i = 0; i < mshr_.size(); ++i) {
    // A faulted entry is not joined: a new request to its page re-walks.
    if (mshr_[i].valid && !mshr_[i].fault && mshr_[i].vpn == vpn) {
      return (int)i;
    }
  }
  return -1;
}

int Mmu::mshr_alloc(uint64_t vpn) {
  for (size_t i = 0; i < mshr_.size(); ++i) {
    if (!mshr_[i].valid) {
      mshr_[i] = MshrEntry();
      mshr_[i].valid = true;
      mshr_[i].vpn = vpn;
      return (int)i;
    }
  }
  return -1;
}

TlbAccess Mmu::access_of(const MemReq& req) const {
  if (exec_side_) {
    return TlbAccess::Exec;
  }
  return req.is_write() ? TlbAccess::Write : TlbAccess::Read;
}

void Mmu::kill_request(uint32_t port, const MemReq& req) {
  // A killed access never reaches memory. The data side still owes the
  // pipeline whatever response the caches would have produced, or the warp
  // waits on it forever; the fetch side is left dangling on purpose,
  // because a fabricated instruction word would be decoded as real.
  if (exec_side_) {
    return;
  }
  if (needs_kill_rsp(req)) {
    auto data = std::make_shared<mem_block_t>();
    data->fill(0);
    fault_rsp_.at(port).push(MemRsp(req.tag, req.hart_id, req.uuid, data));
  }
}

bool Mmu::needs_kill_rsp(const MemReq& req) const {
  // Same rule the caches apply: only a plain store retires without one.
  return !exec_side_ && (req.op != MemOp::ST || req.flags.strsp);
}

bool Mmu::port_parked(uint32_t port) const {
  for (auto& e : mshr_) {
    if (!e.valid) {
      continue;
    }
    for (auto& pr : e.parked) {
      if (pr.first == port) {
        return true;
      }
    }
  }
  return false;
}

Mmu::DrainOutcome Mmu::drain_parked(uint32_t port, const MemReq &req, const MshrEntry &e) {
  // Requests of differing intent chain onto one entry, so the walk's own
  // check covers only the request that allocated it. Each parked request is
  // re-checked against the flags the walk brought back. A faulted walk, a
  // failed check or an unbound sparse page (a load or an atomic reads 0,
  // nothing is written, nothing is reported) tears the access down.
  bool perm_ok = e.fault || tlb_perm_ok(e.flags, access_of(req), memop_is_amo(req.op));
  if (e.fault || !perm_ok || tlb_null(e.flags)) {
    // The kill waits for the lane's kill-response buffer when it owes a
    // response.
    if (needs_kill_rsp(req) && !kill_room_.at(port)) {
      return DrainOutcome::Held;
    }
    kill_request(port, req);
    if (!perm_ok) {
      report_fault(port, req);
      DT(3, this->name() << " perm-fault: vpn=0x" << std::hex
                         << (req.addr >> VX_VM_PAGE_LOG2_SIZE) << std::dec);
    }
    return DrainOutcome::Killed;
  }
  // The replay waits for the lane's output stage, which it takes ahead of
  // the lane's new input.
  uint64_t page_mask = (uint64_t(1) << VX_VM_PAGE_LOG2_SIZE) - 1;
  uint64_t low_mask = (uint64_t(1) << (e.level * TLB_VPN_LEVEL_BITS)) - 1;
  uint64_t vpn = req.addr >> VX_VM_PAGE_LOG2_SIZE;
  MemReq translated = req;
  translated.addr = (((e.ppn & ~low_mask) | (vpn & low_mask)) << VX_VM_PAGE_LOG2_SIZE) | (req.addr & page_mask);
  return ReqOut.at(port).try_send(translated) ? DrainOutcome::Replayed : DrainOutcome::Held;
}

void Mmu::report_fault(uint32_t port, const MemReq &req) {
  TlbReq report;
  report.vpn = req.addr >> VX_VM_PAGE_LOG2_SIZE;
  report.access = access_of(req);
  report.amo = memop_is_amo(req.op);
  report.client_id = client_id_;
  report.report_only = true;
  reports_.emplace_back(client_of(port), report);
}

void Mmu::on_tick() {
  // Last cycle's TLB install lands before this cycle's lookups.
  tlb_.commit();

  // Each kill-response buffer's ready, as this cycle starts.
  for (uint32_t p = 0; p < num_ports_; ++p) {
    kill_room_.at(p) = (fault_rsp_.at(p).size() < KILL_BUF_SIZE);
  }

  // 1) Forward downstream responses upstream unchanged. Kill responses go
  // first: they belong to accesses that will never reach the cache, and the
  // warps waiting on them cannot drain until they land.
  uint64_t rsp_delay = rsp_reg_ ? 1 : 0;
  for (uint32_t p = 0; p < num_ports_; ++p) {
    if (RspOut.at(p).full()) {
      continue;
    }
    if (!fault_rsp_.at(p).empty()) {
      RspOut.at(p).send(fault_rsp_.at(p).front(), rsp_delay);
      fault_rsp_.at(p).pop();
      continue;
    }
    if (pf_slot_.at(p)) {
      RspOut.at(p).send(*pf_slot_.at(p), rsp_delay);
      pf_slot_.at(p).reset();
      continue;
    }
    if (RspIn.at(p).empty()) {
      continue;
    }
    // Responses pass straight through, through the port's response stage
    // when registered: the translation is charged on the request path.
    RspOut.at(p).send(RspIn.at(p).peek(), rsp_delay);
    RspIn.at(p).pop();
  }

  // 2) The miss station. A filled entry stays live while requests remain
  // parked on it, so a same-page miss that arrives meanwhile joins it and
  // takes its result rather than walking again. A client stays on an entry
  // until the cycle after its last parked request there drains, as the RTL's
  // per-lane parked count does.
  for (auto &e : mshr_) {
    e.clients = 0;
    for (auto &pr : e.parked) {
      e.clients |= uint64_t(1) << client_of(pr.first);
    }
  }
  // 2b) Drain one parked request a cycle from the entry selected last cycle:
  // a translation replays, a fault or an unbound page kills. The selection
  // and the payload reads are registered, so an entry drains from the cycle
  // after its fill, and a selected entry with an empty queue is a dead cycle.
  // The drain waits until the request's lane takes it, holding the entry
  // and the pointer meanwhile; the selection is recomputed every cycle, so a
  // fill on an entry nearer the pointer takes it next, as in the RTL.
  int drained = -1;
  uint32_t drained_port = num_ports_;
  uint32_t replayed_port = num_ports_;
  int drain_sel = drain_sel_;
  if (drain_sel >= 0 && !mshr_[drain_sel].parked.empty()) {
    auto &e = mshr_[drain_sel];
    auto [port, req] = e.parked.front();
    auto outcome = this->drain_parked(port, req, e);
    if (outcome != DrainOutcome::Held) {
      e.parked.pop_front();
      drained = drain_sel;
      drained_port = port;
      if (outcome == DrainOutcome::Replayed) {
        replayed_port = port;
      }
    }
  }

  // 2c) Consume a fill: install the translation and mark its entry filled.
  // A fault installs nothing and kills its parked accesses instead: memory is
  // never touched, but every access that owes the pipeline a response still
  // gets one, so the warp can drain and the launch can be torn down. The
  // fault itself is reported out of band.
  if (!TlbFillIn.empty()) {
    const TlbRsp& rsp = TlbFillIn.peek();
    int id = (int)rsp.slot;
    // Dropping a fill would leave its parked requests waiting forever.
    VX_ASSERT(id >= 0 && id < (int)mshr_.size() && mshr_[id].valid,
             "TLB fill does not match an outstanding miss");
    // A null translation is never cached here: its accesses are answered
    // as kills, so keeping it would need a response path off the hit path.
    if (!rsp.fault && !tlb_null(rsp.flags)) {
      tlb_.fill(mshr_[id].vpn, rsp.ppn, rsp.flags, rsp.level);
    }
    auto &e = mshr_[id];
    e.filled = true;
    e.fault = rsp.fault;
    e.ppn = rsp.ppn;
    e.flags = rsp.flags;
    e.level = rsp.level;
    TlbFillIn.pop();
  }

  // 2d) Next cycle's drain selection: the filled entries, the fill landing
  // this cycle included, round-robin from a pointer that moves past each
  // drained entry a cycle late, so an entry can win two drains in a row.
  // An entry freeing this cycle still counts, as in the RTL.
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

  // 3) Issue pending miss requests (one per tick over the shared link),
  // round-robin from the entry after the last issued one: while the link
  // backs up, a fixed lowest-first order would keep issuing refilled low
  // entries ahead of a pending high one.
  for (size_t n = 0; n < mshr_.size(); ++n) {
    size_t i = (rr_miss_ + n) % mshr_.size();
    auto& e = mshr_[i];
    if (!e.valid || e.issued) {
      continue;
    }
    if (TlbMissOut.full()) {
      break;
    }
    const MemReq& head = e.parked.front().second;
    TlbReq miss;
    miss.vpn = e.vpn;
    miss.access = access_of(head);
    miss.amo = memop_is_amo(head.op);
    miss.client_id = client_id_;
    miss.slot = (uint32_t)i;
    TlbMissOut.send(miss);
    DT(4, this->name() << " tlb-miss: " << miss);
    e.issued = true;
    rr_miss_ = uint32_t((i + 1) % mshr_.size());
    break;
  }

  // 3b) Drain fault reports on the same link. These carry no slot and
  // expect no fill, so they cannot be folded into the miss station.
  if (!reports_.empty() && !TlbMissOut.full()) {
    TlbMissOut.send(reports_.front().second);
    reports_.pop_front();
  }

  // 4) Forward requests. This is a hit-under-miss stage: a hit issues
  // while older requests are still parked, so only same-address order is
  // guaranteed — those share a VPN, hence one entry and its arrival-order
  // parked list. A new request spends one cycle in the RTL's input stage (the
  // TLB tag compare), then is looked up at the port's head: a hit or bypass
  // takes the output register that cycle and a miss bids to park. A replay
  // takes the output register first, so the hit it displaces follows a cycle
  // later, but a miss can still park.
  const uint64_t now = SimPlatform::instance().cycles();
  // The stage's ready, as this cycle starts.
  for (uint32_t p = 0; p < num_ports_; ++p) {
    stage_ready_.at(p) = (stage_.at(p).size() < STAGE_SIZE);
  }
  uint32_t selected = num_ports_;
  bool reserved_miss = false;
  for (uint32_t p = 0; p < num_ports_; ++p) {
    // A replay drained into the port's output register this cycle (2b).
    bool replaying = (p == replayed_port);

    auto &stage = stage_.at(p);
    if (stage.empty() || stage.front().cycle + INPUT_STAGE_LATENCY > now) {
      continue;
    }
    MemReq req = stage.front().req;
    // The port's parked state as the cycle started, as the RTL's registered
    // per-lane count: a request draining this cycle still counts.
    bool lane_parked = (p == drained_port) || port_parked(p);

    if (!needs_translation(req)) {
      // A flush token reaches the cache behind its port's parked requests
      // (data-side clients that write and forward flush tokens only: an
      // overtaken read is still correct).
      if (req.flags.flush && flush_order_ && !exec_side_ && lane_parked) {
        continue;
      }
      if (!replaying && ReqOut.at(p).try_send(req)) {
        stage.erase(stage.begin());
      }
      continue;
    }

    uint64_t vpn = req.addr >> VX_VM_PAGE_LOG2_SIZE;
    auto res = tlb_.lookup(vpn);
    // A hit on a page with a live miss-station entry parks behind it when the
    // port has requests parked (or always, with always_join), so it cannot
    // overtake an older same-page request: a superpage fill for another page
    // can make the entry's page hit before its own fill lands.
    bool ordered = !exec_side_ && (always_join_ || (write_enable_ && lane_parked));
    if (res.hit && !(ordered && mshr_find(vpn) >= 0)) {
      // A cached translation still has to satisfy the access: the entry
      // was installed for whichever intent first missed on this page.
      if (!tlb_perm_ok(res.flags, access_of(req), memop_is_amo(req.op))) {
        bool needs_rsp = needs_kill_rsp(req);
        if (needs_rsp && pf_slot_.at(p)) {
          continue;  // the port's fault slot is still owed out
        }
        DT(3, this->name() << " perm-fault: vpn=0x" << std::hex << vpn << std::dec);
        if (needs_rsp) {
          auto data = std::make_shared<mem_block_t>();
          data->fill(0);
          pf_slot_.at(p) = MemRsp(req.tag, req.hart_id, req.uuid, data);
        }
        report_fault(p, req);
        stage.erase(stage.begin());
        continue;
      }
      MemReq translated = req;
      translated.addr = (res.ppn << VX_VM_PAGE_LOG2_SIZE) |
                        (req.addr & ((1ULL << VX_VM_PAGE_LOG2_SIZE) - 1));
      if (!replaying && ReqOut.at(p).try_send(translated)) {
        tlb_.hit(res.index);
        stage.erase(stage.begin());
      }
    } else {
      if (selected == num_ports_ || (selected < next_park_port_ && p >= next_park_port_)) {
        selected = p;
      }
      if (reserved_port_ == p) {
        reserved_miss = true;
      }
    }
  }

  const bool reserve = num_ports_ > 1;
  uint32_t port = selected;
  if (reserve) {
    port = reserved_miss ? reserved_port_ : num_ports_;
  }
  // A miss no entry can take holds the arbitration for the next cycle.
  bool held = false;
  int parked_into = -1;
  if (port != num_ports_) {
    const auto &req = stage_.at(port).front().req;
    uint64_t vpn = req.addr >> VX_VM_PAGE_LOG2_SIZE;
    int id = mshr_find(vpn);
    if (id < 0) {
      id = mshr_alloc(vpn);
    }
    // The queue's room is its count as the cycle started: a drain this
    // cycle frees its slot for the next one.
    held = (id < 0 || mshr_[id].parked.size() + (id == drained ? 1 : 0) >= MAX_PARKED_PER_ENTRY);
    if (!held) {
      parked_into = id;
      mshr_[id].parked.emplace_back(port, req);
      mshr_[id].clients |= uint64_t(1) << client_of(port);
      tlb_.miss();
      // The RTL's read-only MMU parks no write data.
      VX_ASSERT(write_enable_ || !req.is_write(),
                this->name() << " read-only MMU parked a write, addr=0x" << std::hex << req.addr << std::dec);
      stage_.at(port).erase(stage_.at(port).begin());
    }
  }
  if (!held) {
    if (selected != num_ports_) {
      next_park_port_ = selected + 1 == num_ports_ ? 0 : selected + 1;
    }
    if (reserve) {
      reserved_port_ = selected;
    }
  }

  // 4b) The entry selected for this cycle's drain frees once its queue is
  // empty and no request parked on it this cycle; its slot takes a new miss
  // from the next cycle.
  if (drain_sel >= 0 && drain_sel != parked_into) {
    auto &e = mshr_[drain_sel];
    if (e.valid && e.filled && e.parked.empty()) {
      e = MshrEntry();
    }
  }

  // 5) Each client's output buffer moves its head into the input stage when
  // the stage had room as the cycle started.
  for (uint32_t p = 0; p < num_ports_; ++p) {
    if (stage_ready_.at(p) && !ReqIn.at(p).empty()) {
      stage_.at(p).push_back({ReqIn.at(p).pop(), now});
    }
  }

  // 6) Each client's idle level, as this cycle leaves it.
  for (uint32_t c = 0; c < ClientIdleOut.size(); ++c) {
    bool idle = this->client_idle(c);
    if (idle != client_idle_sent_.at(c)) {
      ClientIdleOut.at(c).send(idle);
      client_idle_sent_.at(c) = idle;
    }
  }
}

#endif // VX_CFG_VM_ENABLE
