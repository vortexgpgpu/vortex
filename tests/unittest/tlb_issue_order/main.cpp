// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Issue order of the two TLB miss stations (the per-core L1 TLB's misses to
// the shared TLB, the shared TLB's walks to the walker). Each station
// allocates the lowest free entry and issues one pending entry whenever its
// output takes one. With the output backed up, a freed low entry is refilled
// before the next issue, so a station that always issues its lowest pending
// entry keeps reissuing the same low entries while a higher one waits for as
// long as new misses arrive. Both stations must issue round-robin: with every
// entry pending, any MSHR_SIZE consecutive issues cover every entry.
//
// A system run barely shows the core-side order: a run that backs a core's
// misses up is bound by walker throughput, which the order does not change.
//
// An L1 TLB lane also forwards one hit a cycle, as the RTL's does: its
// two-entry input stage, whose ready is a register, feeds a two-entry output
// buffer. A request that held an output slot through its input-stage cycle
// would let the lane forward only two hits in three cycles.
//
// The L1 TLB's miss station drains one parked request a cycle, from an entry
// selected a cycle ahead by a round-robin pointer that moves past each drain
// a cycle late, as the RTL's does: an entry that is selected again before
// the pointer moves drains twice in a row.
//
// A shared-TLB superpage fill lands in the megapage array: a later lookup of
// another page inside it hits without a walk.
//
// Both TLBs keep their translations across a kernel launch, as the RTL's do,
// and a satp commit flushes them, the same root included: the runtime commits
// satp again after every page-table change, and that commit is what drops the
// stale translations.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <VX_types.h>
#include <vm_types.h>
#include "mem/mmu.h"
#include "mem/tlb_l2.h"
#include "simobject.h"

using namespace vortex;

namespace {

constexpr uint8_t PTE_FLAGS = 0xdf;  // V R W X U A D: any access is permitted
constexpr uint64_t FIRST_VPN = 0x10000;
constexpr uint32_t ROUNDS_PER_ENTRY = 4;

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAILED: " << message << std::endl;
  std::exit(1);
}

void tick(uint32_t cycles = 1) {
  for (uint32_t i = 0; i < cycles; ++i) {
    SimPlatform::instance().tick();
  }
}

// Takes whatever the unit under test sends it.
template <typename T>
class Sink : public SimObject<Sink<T>> {
public:
  SimPortIn<T> in{this, 4, &Sink::take};
  using SimObject<Sink<T>>::SimObject;
  bool take(T &) {
    ++count;
    return true;
  }
  uint64_t count = 0;
};

// The next stage after an L1 TLB lane, as the socket's arbiter is: a two-entry
// input read in its own tick, one request a cycle, so a slot it frees is seen
// free a cycle later.
class Drain : public SimObject<Drain> {
public:
  SimPortIn<MemReq> in{this, 2};
  using SimObject<Drain>::SimObject;
  void on_tick() {
    if (in.empty()) {
      return;
    }
    in.pop();
    uint64_t cycle = SimPlatform::instance().cycles();
    if (count++ == 0) {
      first_cycle = cycle;
    }
    last_cycle = cycle;
  }
  uint64_t count = 0;
  uint64_t first_cycle = 0;
  uint64_t last_cycle = 0;
};

// A core that offers the lane `pending` accesses to one page from its own
// tick, one whenever the lane's input has room.
class Source : public SimObject<Source> {
public:
  SimPortOut<MemReq> req_out{this};
  SimPortOut<MemRsp> rsp_out{this};
  using SimObject<Source>::SimObject;
  void on_tick() {
    if (pending != 0 && !req_out.full()) {
      req_out.send(MemReq(MemOp::LD, FIRST_VPN << VX_VM_PAGE_LOG2_SIZE, nullptr, 0xf, pending));
      --pending;
    }
  }
  uint32_t pending = 0;
};

// The unit's request output ends here, in a one-entry port the test drains
// when it chooses, so the output stays backed up between drains. Responses
// for the unit go back through `rsp_out`.
template <typename Req, typename Rsp>
class Stub : public SimObject<Stub<Req, Rsp>> {
public:
  SimPortOut<Req> req_out{this};
  SimPortIn<Req> held{this, 1};
  SimPortOut<Rsp> rsp_out{this};
  using SimObject<Stub<Req, Rsp>>::SimObject;
  // A port without a handler belongs to a ticking unit; the test reads `held`
  // between cycles.
  void on_tick() {}
};

template <typename Req>
Req wait_issue(SimPortIn<Req> &held, const char *what) {
  for (uint32_t i = 0; i < 64; ++i) {
    if (!held.empty()) {
      return held.pop();
    }
    tick();
  }
  fail(std::string(what) + ": no request issued");
}

// With every entry pending throughout, a fair station issues each entry
// once in every window of `size` consecutive issues.
void check_rotation(const std::vector<uint32_t> &order, uint32_t size,
                    const char *what) {
  for (size_t i = 0; i + size <= order.size(); ++i) {
    std::set<uint32_t> window(order.begin() + i, order.begin() + i + size);
    if (window.size() != size) {
      std::string seq;
      for (auto slot : order) {
        seq += std::to_string(slot) + " ";
      }
      fail(std::string(what) + ": a pending entry was passed over; issue order: " + seq);
    }
  }
  std::cout << what << ": " << order.size() << " issues rotate over "
            << size << " entries" << std::endl;
}

TlbRsp fill_for(uint32_t slot, uint64_t vpn) {
  TlbRsp rsp;
  rsp.ppn = vpn;
  rsp.flags = PTE_FLAGS;
  rsp.level = 0;
  rsp.client_id = 0;
  rsp.slot = slot;
  return rsp;
}

// The L1 TLB's miss station, its link to the shared TLB held by the test.
struct L1Bench {
  Mmu::Ptr mmu = Mmu::Create("mmu", 1, VX_CFG_DTLB_SIZE, 0, false);
  Stub<MemReq, MemRsp>::Ptr core = Stub<MemReq, MemRsp>::Create("core");
  Sink<MemReq>::Ptr cache = Sink<MemReq>::Create("cache");
  Sink<MemRsp>::Ptr rsp = Sink<MemRsp>::Create("rsp");
  Stub<TlbReq, TlbRsp>::Ptr l2 = Stub<TlbReq, TlbRsp>::Create("l2tlb");

  L1Bench() {
    core->req_out.bind(&mmu->ReqIn.at(0));
    core->rsp_out.bind(&mmu->RspIn.at(0));
    mmu->ReqOut.at(0).bind(&cache->in);
    mmu->RspOut.at(0).bind(&rsp->in);
    mmu->TlbMissOut.bind(&l2->held);
    l2->rsp_out.bind(&mmu->TlbFillIn);
  }
};

// One L1 TLB lane in front of the next stage's two-entry input.
struct L1RateBench {
  Mmu::Ptr mmu = Mmu::Create("mmu", 1, VX_CFG_DTLB_SIZE, 0, false);
  Source::Ptr core = Source::Create("core");
  Drain::Ptr cache = Drain::Create("cache");
  Sink<MemRsp>::Ptr rsp = Sink<MemRsp>::Create("rsp");
  Stub<TlbReq, TlbRsp>::Ptr l2 = Stub<TlbReq, TlbRsp>::Create("l2tlb");

  L1RateBench() {
    core->req_out.bind(&mmu->ReqIn.at(0));
    core->rsp_out.bind(&mmu->RspIn.at(0));
    mmu->ReqOut.at(0).bind(&cache->in);
    mmu->RspOut.at(0).bind(&rsp->in);
    mmu->TlbMissOut.bind(&l2->held);
    l2->rsp_out.bind(&mmu->TlbFillIn);
  }
};

// Records the tag and the cycle of each request the unit sends it.
class Recorder : public SimObject<Recorder> {
public:
  SimPortIn<MemReq> in{this, 4, &Recorder::take};
  using SimObject<Recorder>::SimObject;
  bool take(MemReq &req) {
    tags.push_back(req.tag);
    cycles.push_back(SimPlatform::instance().cycles());
    return true;
  }
  std::vector<uint32_t> tags;
  std::vector<uint64_t> cycles;
};

// The L1 TLB's miss station with the order of its replays recorded.
struct L1DrainBench {
  Mmu::Ptr mmu = Mmu::Create("mmu", 1, VX_CFG_DTLB_SIZE, 0, false);
  Stub<MemReq, MemRsp>::Ptr core = Stub<MemReq, MemRsp>::Create("core");
  Recorder::Ptr cache = Recorder::Create("cache");
  Sink<MemRsp>::Ptr rsp = Sink<MemRsp>::Create("rsp");
  Stub<TlbReq, TlbRsp>::Ptr l2 = Stub<TlbReq, TlbRsp>::Create("l2tlb");

  L1DrainBench() {
    core->req_out.bind(&mmu->ReqIn.at(0));
    core->rsp_out.bind(&mmu->RspIn.at(0));
    mmu->ReqOut.at(0).bind(&cache->in);
    mmu->RspOut.at(0).bind(&rsp->in);
    mmu->TlbMissOut.bind(&l2->held);
    l2->rsp_out.bind(&mmu->TlbFillIn);
  }
};

// The shared TLB's walk station, its link to the walker held by the test.
struct L2Bench {
  // One client, on lookup port 0.
  L2Tlb::Ptr l2 = L2Tlb::Create("l2tlb", std::vector<uint32_t>{0});
  Stub<TlbReq, TlbRsp>::Ptr l1 = Stub<TlbReq, TlbRsp>::Create("l1tlb");
  Sink<TlbRsp>::Ptr fills = Sink<TlbRsp>::Create("fills");
  Stub<TlbReq, TlbRsp>::Ptr ptw = Stub<TlbReq, TlbRsp>::Create("ptw");

  L2Bench() {
    l1->req_out.bind(&l2->ReqIn.at(0));
    l2->RspOut.at(0).bind(&fills->in);
    l2->PtwReqOut.bind(&ptw->held);
    ptw->rsp_out.bind(&l2->PtwRspIn);
  }
};

void test_l1_miss_issue(L1Bench &b) {
  constexpr uint32_t size = VX_CFG_L1_TLB_MSHR_SIZE;
  b.mmu->set_satp(SATP_t(uint64_t(1) << VX_VM_PAGE_LOG2_SIZE, 0).get_satp());

  uint64_t next_vpn = FIRST_VPN;
  auto miss = [&]() {
    uint64_t vpn = next_vpn++;
    b.core->req_out.send(MemReq(MemOp::LD, vpn << VX_VM_PAGE_LOG2_SIZE, nullptr, 0xf, vpn));
  };

  // Every entry takes a miss on its own page; the first fills the link.
  for (uint32_t i = 0; i < size; ++i) {
    miss();
    tick();
  }
  tick(4);

  // Each round answers the miss on the link and sends a fresh page, which
  // takes the entry just freed: every entry stays pending.
  std::vector<uint32_t> order;
  for (uint32_t round = 0; round < ROUNDS_PER_ENTRY * size; ++round) {
    TlbReq req = wait_issue(b.l2->held, "L1 TLB");
    order.push_back(req.slot);
    b.l2->rsp_out.send(fill_for(req.slot, req.vpn));
    miss();
    tick(4);
  }
  check_rotation(order, size, "L1 TLB miss issue");
}

void test_l1_hit_rate(L1RateBench &b) {
  constexpr uint32_t hits = 64;
  b.mmu->set_satp(SATP_t(uint64_t(1) << VX_VM_PAGE_LOG2_SIZE, 0).get_satp());

  // The page's translation fills the TLB; its first access replays.
  b.core->pending = 1;
  TlbReq req = wait_issue(b.l2->held, "L1 TLB hit rate");
  b.l2->rsp_out.send(fill_for(req.slot, req.vpn));
  tick(16);
  if (b.cache->count != 1) {
    fail("L1 TLB hit rate: the missed access was not replayed");
  }

  b.cache->count = 0;
  b.core->pending = hits;
  for (uint32_t i = 0; i < 8 * hits && b.cache->count < hits; ++i) {
    tick();
  }
  if (b.cache->count < hits) {
    fail("L1 TLB hit rate: " + std::to_string(b.cache->count) + " of " +
         std::to_string(hits) + " hits forwarded");
  }
  uint64_t span = b.cache->last_cycle - b.cache->first_cycle + 1;
  if (span != hits) {
    fail("L1 TLB hit rate: " + std::to_string(hits) + " hits took " +
         std::to_string(span) + " cycles, not one a cycle");
  }
  std::cout << "L1 TLB hit rate: " << hits << " hits in " << span << " cycles" << std::endl;
}

void test_l1_drain_order(L1DrainBench &b) {
  constexpr uint64_t vpn_a = FIRST_VPN;
  constexpr uint64_t vpn_b = FIRST_VPN + 1;
  b.mmu->set_satp(SATP_t(uint64_t(1) << VX_VM_PAGE_LOG2_SIZE, 0).get_satp());

  // Two misses on each of two pages, interleaved: entry 0 parks tags 1 and 3
  // (page A), entry 1 tags 2 and 4 (page B).
  const uint64_t vpns[] = {vpn_a, vpn_b, vpn_a, vpn_b};
  for (uint32_t i = 0; i < 4; ++i) {
    b.core->req_out.send(MemReq(MemOp::LD, vpns[i] << VX_VM_PAGE_LOG2_SIZE, nullptr, 0xf, i + 1));
    tick();
  }
  TlbReq walk_a = wait_issue(b.l2->held, "L1 TLB drain");
  TlbReq walk_b = wait_issue(b.l2->held, "L1 TLB drain");
  tick(4);
  if (!b.cache->tags.empty()) {
    fail("L1 TLB drain: an access was forwarded before its fill");
  }

  // Page A fills a cycle ahead of page B. A is selected for the first drain;
  // the pointer has not moved past it when the second drain is selected, so
  // A drains both its requests before B, in four consecutive cycles.
  b.l2->rsp_out.send(fill_for(walk_a.slot, walk_a.vpn));
  tick();
  b.l2->rsp_out.send(fill_for(walk_b.slot, walk_b.vpn));
  for (uint32_t i = 0; i < 64 && b.cache->tags.size() < 4; ++i) {
    tick();
  }
  const std::vector<uint32_t> expected = {1, 3, 2, 4};
  if (b.cache->tags != expected) {
    std::string seq;
    for (auto tag : b.cache->tags) {
      seq += std::to_string(tag) + " ";
    }
    fail("L1 TLB drain: replay order " + seq + "(expected 1 3 2 4)");
  }
  if (b.cache->cycles.back() - b.cache->cycles.front() != 3) {
    fail("L1 TLB drain: four replays took " +
         std::to_string(b.cache->cycles.back() - b.cache->cycles.front() + 1) + " cycles, not four");
  }
  std::cout << "L1 TLB drain: an entry selected before the pointer moves drains twice in a row" << std::endl;
}

void test_l2_walk_issue(L2Bench &b) {
  constexpr uint32_t size = VX_CFG_L2_TLB_MSHR_SIZE;

  uint64_t next_vpn = FIRST_VPN;
  auto lookup = [&]() {
    TlbReq req;
    req.vpn = next_vpn++;
    req.client_id = 0;
    req.slot = 0;
    b.l1->req_out.send(req);
  };

  // Every entry takes a walk, the first fills the walker's input, and two
  // more misses wait at the lookup head for an entry to free.
  for (uint32_t i = 0; i < size + 2; ++i) {
    lookup();
    tick();
  }
  tick(VX_CFG_L2_TLB_LATENCY + 4);

  // Each round answers the walk on the link and sends one more miss, so a
  // waiting miss takes the entry just freed: every entry stays pending.
  std::vector<uint32_t> order;
  for (uint32_t round = 0; round < ROUNDS_PER_ENTRY * size; ++round) {
    TlbReq walk = wait_issue(b.ptw->held, "L2 TLB");
    order.push_back(walk.slot);
    b.ptw->rsp_out.send(fill_for(walk.slot, walk.vpn));
    lookup();
    tick(4);
  }
  check_rotation(order, size, "L2 TLB walk issue");
}

void test_l2_mega_fill(L2Bench &b) {
  constexpr uint64_t mega_pages = uint64_t(1) << TLB_VPN_LEVEL_BITS;
  constexpr uint64_t base_vpn = 0x40 * mega_pages;
  auto lookup = [&](uint64_t vpn) {
    TlbReq req;
    req.vpn = vpn;
    req.client_id = 0;
    req.slot = 0;
    b.l1->req_out.send(req);
  };

  lookup(base_vpn);
  tick();
  TlbReq walk = wait_issue(b.ptw->held, "L2 TLB megapage");
  TlbRsp rsp = fill_for(walk.slot, base_vpn);
  rsp.level = 1;
  b.ptw->rsp_out.send(rsp);
  uint64_t answered = b.fills->count;
  for (uint32_t i = 0; i < 64 && b.fills->count == answered; ++i) {
    tick();
  }
  if (b.fills->count == answered) {
    fail("L2 TLB megapage: the walk was not answered");
  }

  // Another page of the same megapage, a cycle after the fill's answer.
  lookup(base_vpn + mega_pages - 1);
  answered = b.fills->count;
  for (uint32_t i = 0; i < 64 && b.fills->count == answered; ++i) {
    tick();
    if (!b.ptw->held.empty()) {
      fail("L2 TLB megapage: a page inside the installed megapage walked again");
    }
  }
  if (b.fills->count == answered) {
    fail("L2 TLB megapage: the lookup was not answered");
  }
  std::cout << "L2 TLB megapage: a later page of the superpage hits" << std::endl;
}

// One access to FIRST_VPN through the L1 TLB, its miss filled at once; true
// when it missed.
bool l1_access(L1Bench &b, const char *what) {
  uint64_t forwarded = b.cache->count;
  b.core->req_out.send(MemReq(MemOp::LD, FIRST_VPN << VX_VM_PAGE_LOG2_SIZE, nullptr, 0xf, 0));
  for (uint32_t i = 0; i < 64; ++i) {
    tick();
    if (!b.l2->held.empty()) {
      TlbReq req = b.l2->held.pop();
      b.l2->rsp_out.send(fill_for(req.slot, req.vpn));
      for (uint32_t j = 0; j < 64 && b.cache->count == forwarded; ++j) {
        tick();
      }
      if (b.cache->count == forwarded) {
        fail(std::string(what) + ": the missed access was not replayed");
      }
      return true;
    }
    if (b.cache->count != forwarded) {
      return false;
    }
  }
  fail(std::string(what) + ": the access was neither forwarded nor missed");
}

void test_l1_launch_keep(L1Bench &b) {
  const uint64_t satp = SATP_t(uint64_t(1) << VX_VM_PAGE_LOG2_SIZE, 0).get_satp();
  b.mmu->set_satp(satp);
  if (!l1_access(b, "L1 TLB launch")) {
    fail("L1 TLB launch: a cold page hit");
  }
  SimPlatform::instance().reset_launch();
  if (l1_access(b, "L1 TLB launch")) {
    fail("L1 TLB launch: a launch dropped a translation");
  }
  b.mmu->set_satp(satp);
  if (!l1_access(b, "L1 TLB launch")) {
    fail("L1 TLB launch: a satp commit of the same root kept a translation");
  }
  std::cout << "L1 TLB launch: a launch keeps the translations, a satp commit drops them" << std::endl;
}

// One lookup of FIRST_VPN in the shared TLB, its walk answered at once; true
// when it walked.
bool l2_lookup(L2Bench &b, const char *what) {
  TlbReq req;
  req.vpn = FIRST_VPN;
  req.client_id = 0;
  req.slot = 0;
  b.l1->req_out.send(req);
  uint64_t answered = b.fills->count;
  bool walked = false;
  for (uint32_t i = 0; i < 64 && b.fills->count == answered; ++i) {
    tick();
    if (!b.ptw->held.empty()) {
      TlbReq walk = b.ptw->held.pop();
      b.ptw->rsp_out.send(fill_for(walk.slot, walk.vpn));
      walked = true;
    }
  }
  if (b.fills->count == answered) {
    fail(std::string(what) + ": the lookup was not answered");
  }
  return walked;
}

void test_l2_launch_keep(L2Bench &b) {
  if (!l2_lookup(b, "L2 TLB launch")) {
    fail("L2 TLB launch: a cold page hit");
  }
  SimPlatform::instance().reset_launch();
  if (l2_lookup(b, "L2 TLB launch")) {
    fail("L2 TLB launch: a launch dropped a translation");
  }
  b.l2->flush();
  if (!l2_lookup(b, "L2 TLB launch")) {
    fail("L2 TLB launch: a satp commit kept a translation");
  }
  std::cout << "L2 TLB launch: a launch keeps the translations, a satp commit drops them" << std::endl;
}

} // namespace

int main() {
  L1Bench l1;
  L1RateBench l1_rate;
  L1DrainBench l1_drain;
  L2Bench l2;
  L2Bench l2_mega;
  L1Bench l1_launch;
  L2Bench l2_launch;
  SimPlatform::instance().reset();
  test_l1_miss_issue(l1);
  test_l1_hit_rate(l1_rate);
  test_l1_drain_order(l1_drain);
  test_l2_walk_issue(l2);
  test_l2_mega_fill(l2_mega);
  // A launch resets every unit, so these run last.
  test_l1_launch_keep(l1_launch);
  test_l2_launch_keep(l2_launch);
  std::cout << "PASSED" << std::endl;
  return 0;
}
