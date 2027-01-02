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
// the pointer moves drains twice in a row. The drain waits until the
// request's lane takes it, its output stage for a replay or its two-entry
// kill-response buffer for a kill, and holds the pointer meanwhile: another
// lane's entry filled behind it does not drain past it.
//
// A shared-TLB superpage fill lands in the megapage array: a later lookup of
// another page inside it hits without a walk.
//
// A shared-TLB fill answers its waiting requesters one a cycle, through the
// response buffer of each requester's port, as the RTL's miss station drains
// them; the entry stays live until the last has drained, so a miss on its page
// meanwhile, a faulted one included, joins it rather than walking again.
//
// The walker complex times a walk as the RTL's does (VX_ptw, VX_ptw_walker).
// With several walkers, a PTE response reaches its walker through the PTE port
// arbiter's response register; the walker's next state is registered; its
// result leaves through the result arbiter's output register, and the walker
// takes a new walk the cycle after the arbiter takes its result. So a fill
// reaches the TLB three cycles after its PTE response reaches the walker
// complex, and the PTE fetch of a walk queued behind two busy walkers reaches
// the memory port five cycles after it. With one walker both registers are
// wires: one cycle and four.
//
// Both TLBs keep their translations across a kernel launch, as the RTL's do,
// and a satp commit flushes them, the same root included: the runtime commits
// satp again after every page-table change, and that commit is what drops the
// stale translations.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "mem/mmu.h"
#include "mem/ptw.h"
#include "mem/tlb_l2.h"
#include "simobject.h"
#include <VX_types.h>
#include <vm_types.h>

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

// Two L1 TLB lanes: lane 0's request output and response output end in
// one-entry ports the test drains when it chooses, lane 1's replays are
// recorded.
struct L1HoldBench {
  Mmu::Ptr mmu = Mmu::Create("mmu", 2, VX_CFG_DTLB_SIZE, 0, false);
  Stub<MemReq, MemRsp>::Ptr core0 = Stub<MemReq, MemRsp>::Create("core0");
  Stub<MemReq, MemRsp>::Ptr core1 = Stub<MemReq, MemRsp>::Create("core1");
  Stub<MemReq, MemRsp>::Ptr cache0 = Stub<MemReq, MemRsp>::Create("cache0");
  Stub<MemRsp, MemRsp>::Ptr rsp0 = Stub<MemRsp, MemRsp>::Create("rsp0");
  Recorder::Ptr cache1 = Recorder::Create("cache1");
  Sink<MemRsp>::Ptr rsp1 = Sink<MemRsp>::Create("rsp1");
  Stub<TlbReq, TlbRsp>::Ptr l2 = Stub<TlbReq, TlbRsp>::Create("l2tlb");

  L1HoldBench() {
    core0->req_out.bind(&mmu->ReqIn.at(0));
    core0->rsp_out.bind(&mmu->RspIn.at(0));
    core1->req_out.bind(&mmu->ReqIn.at(1));
    core1->rsp_out.bind(&mmu->RspIn.at(1));
    mmu->ReqOut.at(0).bind(&cache0->held);
    mmu->RspOut.at(0).bind(&rsp0->held);
    mmu->ReqOut.at(1).bind(&cache1->in);
    mmu->RspOut.at(1).bind(&rsp1->in);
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

// Lane 1's replay waits while the drain is held on lane 0's entry; true when
// it does, and when it follows once lane 0's output takes a request.
void check_hold(L1HoldBench &b, SimPortIn<MemReq> *req0, SimPortIn<MemRsp> *rsp0,
                const char *what) {
  tick(32);
  if (!b.cache1->tags.empty()) {
    fail(std::string(what) + ": lane 1's replay drained past lane 0's held drain");
  }
  if (b.mmu->empty()) {
    fail(std::string(what) + ": the held request left the miss station");
  }
  if (req0 != nullptr) {
    req0->pop();
  }
  if (rsp0 != nullptr) {
    rsp0->pop();
  }
  for (uint32_t i = 0; i < 64 && b.cache1->tags.empty(); ++i) {
    tick();
  }
  if (b.cache1->tags.empty()) {
    fail(std::string(what) + ": lane 1's replay did not follow once lane 0 took its request");
  }
}

void test_l1_drain_hold_replay(L1HoldBench &b) {
  constexpr uint64_t vpn_a = FIRST_VPN;
  constexpr uint64_t vpn_b = FIRST_VPN + 1;

  // Before translation is on, a bypass fills lane 0's output, which the test
  // does not drain.
  b.core0->req_out.send(MemReq(MemOp::LD, 0x1000, nullptr, 0xf, 9));
  tick(8);
  if (b.cache0->held.empty()) {
    fail("L1 TLB drain hold: the bypass did not reach lane 0's output");
  }
  b.mmu->set_satp(SATP_t(uint64_t(1) << VX_VM_PAGE_LOG2_SIZE, 0).get_satp());

  // Lane 0 parks a miss on page A (entry 0), lane 1 one on page B (entry 1).
  b.core0->req_out.send(MemReq(MemOp::LD, vpn_a << VX_VM_PAGE_LOG2_SIZE, nullptr, 0xf, 1));
  tick(4);
  b.core1->req_out.send(MemReq(MemOp::LD, vpn_b << VX_VM_PAGE_LOG2_SIZE, nullptr, 0xf, 2));
  TlbReq walk_a = wait_issue(b.l2->held, "L1 TLB drain hold");
  TlbReq walk_b = wait_issue(b.l2->held, "L1 TLB drain hold");
  if (walk_a.vpn != vpn_a) {
    std::swap(walk_a, walk_b);
  }

  // A fills first and is selected; its replay cannot enter lane 0's output.
  b.l2->rsp_out.send(fill_for(walk_a.slot, walk_a.vpn));
  tick();
  b.l2->rsp_out.send(fill_for(walk_b.slot, walk_b.vpn));
  check_hold(b, &b.cache0->held, nullptr, "L1 TLB drain hold (replay)");
  for (uint32_t i = 0; i < 64 && b.cache0->held.empty(); ++i) {
    tick();
  }
  if (b.cache0->held.empty() || b.cache0->held.pop().tag != 1) {
    fail("L1 TLB drain hold (replay): lane 0's replay did not follow");
  }
  std::cout << "L1 TLB drain hold: a replay waits for its lane's output stage, holding the drain" << std::endl;
}

void test_l1_drain_hold_kill(L1HoldBench &b) {
  b.mmu->set_satp(SATP_t(uint64_t(1) << VX_VM_PAGE_LOG2_SIZE, 0).get_satp());
  auto park = [&](Stub<MemReq, MemRsp> &core, uint64_t vpn, uint32_t tag) {
    core.req_out.send(MemReq(MemOp::LD, vpn << VX_VM_PAGE_LOG2_SIZE, nullptr, 0xf, tag));
    tick(4);
  };
  auto fault_fill = [&](const TlbReq &walk) {
    TlbRsp rsp = fill_for(walk.slot, walk.vpn);
    rsp.fault = true;
    b.l2->rsp_out.send(rsp);
  };

  // Three loads of lane 0 fault: the first takes lane 0's response output,
  // which the test does not drain, the other two fill its kill buffer.
  park(*b.core0, FIRST_VPN + 0x10, 1);
  park(*b.core0, FIRST_VPN + 0x10, 2);
  park(*b.core0, FIRST_VPN + 0x11, 3);
  fault_fill(wait_issue(b.l2->held, "L1 TLB kill hold"));
  fault_fill(wait_issue(b.l2->held, "L1 TLB kill hold"));
  tick(32);
  if (b.rsp0->held.empty()) {
    fail("L1 TLB drain hold (kill): no kill response reached lane 0");
  }

  // A fourth faulting load of lane 0 and a load of lane 1: the kill is
  // selected first and cannot enter lane 0's full kill buffer.
  park(*b.core0, FIRST_VPN + 0x12, 4);
  park(*b.core1, FIRST_VPN + 0x13, 5);
  TlbReq walk_c = wait_issue(b.l2->held, "L1 TLB kill hold");
  TlbReq walk_d = wait_issue(b.l2->held, "L1 TLB kill hold");
  if (walk_c.vpn != FIRST_VPN + 0x12) {
    std::swap(walk_c, walk_d);
  }
  fault_fill(walk_c);
  tick();
  b.l2->rsp_out.send(fill_for(walk_d.slot, walk_d.vpn));
  check_hold(b, nullptr, &b.rsp0->held, "L1 TLB drain hold (kill)");
  std::cout << "L1 TLB drain hold: a kill waits for its lane's kill buffer, holding the drain" << std::endl;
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

  // A new entry is pending from the cycle after its allocation (VX_tlb_mshr's
  // valid_r), so the first walk is sent in the cycle after its miss allocates,
  // and its one-cycle link is the issue register: the walker sees it two
  // cycles after the allocation.
  const uint64_t misses0 = b.l2->perf_stats().misses;
  uint64_t alloc_at = 0, issue_at = 0;
  auto watch = [&]() {
    tick();
    uint64_t now = SimPlatform::instance().cycles();
    if (alloc_at == 0 && b.l2->perf_stats().misses != misses0) {
      alloc_at = now;
    }
    if (issue_at == 0 && !b.ptw->held.empty()) {
      issue_at = now;
    }
  };

  // Every entry takes a walk, the first fills the walker's input, and two
  // more misses wait at the lookup head for an entry to free.
  for (uint32_t i = 0; i < size + 2; ++i) {
    lookup();
    watch();
  }
  for (uint32_t i = 0; i < VX_CFG_L2_TLB_LATENCY + 4; ++i) {
    watch();
  }
  if (alloc_at == 0 || issue_at == 0 || issue_at - alloc_at != 1) {
    fail("L2 TLB walk issue: the first walk was sent " + std::to_string(issue_at - alloc_at) +
         " cycles after its miss allocated (want 1)");
  }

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

// The shared TLB with its response output held by the test.
struct L2HoldBench {
  L2Tlb::Ptr l2 = L2Tlb::Create("l2tlb", std::vector<uint32_t>{0});
  Stub<TlbReq, TlbRsp>::Ptr l1 = Stub<TlbReq, TlbRsp>::Create("l1tlb");
  Stub<TlbRsp, TlbRsp>::Ptr fills = Stub<TlbRsp, TlbRsp>::Create("fills");
  Stub<TlbReq, TlbRsp>::Ptr ptw = Stub<TlbReq, TlbRsp>::Create("ptw");

  L2HoldBench() {
    l1->req_out.bind(&l2->ReqIn.at(0));
    l2->RspOut.at(0).bind(&fills->held);
    l2->PtwReqOut.bind(&ptw->held);
    ptw->rsp_out.bind(&l2->PtwRspIn);
  }
};

void test_l2_drain_join(L2HoldBench &b) {
  constexpr uint32_t waiting = L2Tlb::MAX_REQUESTERS_PER_ENTRY;
  auto lookup = [&](uint32_t slot) {
    TlbReq req;
    req.vpn = FIRST_VPN;
    req.client_id = 0;
    req.slot = slot;
    b.l1->req_out.send(req);
    tick();
  };

  // Every requester the entry holds waits on one walk, which faults.
  for (uint32_t slot = 0; slot < waiting; ++slot) {
    lookup(slot);
  }
  TlbReq walk = wait_issue(b.ptw->held, "L2 TLB drain");
  TlbRsp rsp = fill_for(walk.slot, walk.vpn);
  rsp.fault = true;
  b.ptw->rsp_out.send(rsp);
  tick(16);

  // The held output backs the drain up: a requester is still queued, so the
  // entry is live and a new miss on the page joins it.
  lookup(waiting);
  for (uint32_t i = 0; i < 32; ++i) {
    tick();
    if (!b.ptw->held.empty()) {
      fail("L2 TLB drain: a miss on a page whose fill was still draining walked again");
    }
  }

  // Every requester, the joined one included, takes the fault.
  uint32_t answered = 0;
  for (uint32_t i = 0; i < 64 && answered < waiting + 1; ++i) {
    if (!b.fills->held.empty()) {
      if (!b.fills->held.pop().fault) {
        fail("L2 TLB drain: a requester of the faulted walk took a translation");
      }
      ++answered;
    }
    tick();
  }
  if (answered != waiting + 1 || !b.ptw->held.empty()) {
    fail("L2 TLB drain: " + std::to_string(answered) + " of " + std::to_string(waiting + 1) +
         " requesters answered by the one walk");
  }
  std::cout << "L2 TLB drain: a miss joins a filled entry until its last requester drains" << std::endl;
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

// Records the cycle each fill reaches the TLB side of the walker complex.
class FillRecorder : public SimObject<FillRecorder> {
public:
  SimPortIn<TlbRsp> in{this, 4, &FillRecorder::take};
  using SimObject<FillRecorder>::SimObject;
  bool take(TlbRsp &rsp) {
    slots.push_back(rsp.slot);
    cycles.push_back(SimPlatform::instance().cycles());
    return true;
  }
  std::vector<uint32_t> slots;
  std::vector<uint64_t> cycles;
};

// The walker complex, its TLB link and its PTE port held by the test.
struct PtwBench {
  Ptw::Ptr ptw = Ptw::Create("ptw");
  Stub<TlbReq, TlbRsp>::Ptr l2 = Stub<TlbReq, TlbRsp>::Create("l2tlb");
  FillRecorder::Ptr fills = FillRecorder::Create("fills");
  Stub<MemReq, MemRsp>::Ptr mem = Stub<MemReq, MemRsp>::Create("mem");

  PtwBench() {
    l2->req_out.bind(&ptw->ReqIn);
    ptw->RspOut.bind(&fills->in);
    ptw->MemReqOut.bind(&mem->held);
    mem->rsp_out.bind(&ptw->MemRspIn);
  }
};

// A leaf PTE for physical page 0, at the fetched address: page 0 is aligned
// at every level, so each walk is one fetch.
MemRsp leaf_pte_for(const MemReq &req) {
  auto data = std::make_shared<mem_block_t>();
  data->fill(0);
  uint64_t pte = PTE_FLAGS;
  uint32_t off = (uint32_t)(req.addr & (VX_CFG_MEM_BLOCK_SIZE - 1));
  std::memcpy(data->data() + off, &pte, VX_VM_PTE_SIZE);
  return MemRsp(req.tag, 0, 0, data);
}

void test_ptw_walk_timing(PtwBench &b) {
  constexpr uint64_t RSP_BUF = (VX_CFG_PTW_NUM_WALKERS > 1) ? 1 : 0;
  b.ptw->set_satp(SATP_t(uint64_t(1) << VX_VM_PAGE_LOG2_SIZE, 0).get_satp());
  const uint32_t walks = VX_CFG_PTW_NUM_WALKERS + 1;
  for (uint32_t i = 0; i < walks; ++i) {
    while (b.l2->req_out.full()) {
      tick();
    }
    TlbReq walk;
    walk.vpn = FIRST_VPN + i;
    walk.slot = i;
    b.l2->req_out.send(walk);
    tick();
  }
  // Every walker fetches; the last walk waits for one of them.
  std::vector<MemReq> fetches;
  for (uint32_t i = 0; i < VX_CFG_PTW_NUM_WALKERS; ++i) {
    fetches.push_back(wait_issue(b.mem->held, "walker"));
  }
  tick(8);
  if (!b.mem->held.empty() || !b.fills->cycles.empty()) {
    fail("walker: a walk fetched or filled with every walker busy");
  }
  // The first walker's PTE response reaches the walker complex next cycle.
  const uint64_t arrive = SimPlatform::instance().cycles() + 1;
  b.mem->rsp_out.send(leaf_pte_for(fetches.front()));
  uint64_t fetch_at = 0;
  for (uint32_t i = 0; i < 16 && (fetch_at == 0 || b.fills->cycles.empty()); ++i) {
    tick();
    if (fetch_at == 0 && !b.mem->held.empty()) {
      b.mem->held.pop();
      fetch_at = SimPlatform::instance().cycles();
    }
  }
  if (b.fills->cycles.empty() || fetch_at == 0) {
    fail("walker: no fill, or the waiting walk never fetched");
  }
  const uint64_t fill_delay = b.fills->cycles.front() - arrive;
  const uint64_t fetch_delay = fetch_at - arrive;
  // The fill crosses the response register, the walker's result state and
  // the result arbiter's register; the freed walker takes the waiting walk
  // the cycle after the arbiter takes its result, and its fetch is seen by
  // the port a cycle after it leaves.
  const uint64_t want_fill = 1 + 2 * RSP_BUF;
  const uint64_t want_fetch = 4 + RSP_BUF;
  if (fill_delay != want_fill || fetch_delay != want_fetch) {
    fail("walker: fill " + std::to_string(fill_delay) + " cycles after its PTE response (want " +
         std::to_string(want_fill) + "), waiting walk fetched after " + std::to_string(fetch_delay) +
         " (want " + std::to_string(want_fetch) + ")");
  }
  std::cout << "Walker: fill " << fill_delay << " cycles after its PTE response, the waiting walk fetches "
            << fetch_delay << " cycles after it" << std::endl;
}

int main() {
  L1Bench l1;
  L1RateBench l1_rate;
  L1DrainBench l1_drain;
  L1HoldBench l1_hold_replay;
  L1HoldBench l1_hold_kill;
  L2Bench l2;
  L2Bench l2_mega;
  L2HoldBench l2_drain;
  L1Bench l1_launch;
  L2Bench l2_launch;
  PtwBench ptw;
  SimPlatform::instance().reset();
  test_l1_miss_issue(l1);
  test_l1_hit_rate(l1_rate);
  test_l1_drain_order(l1_drain);
  test_l1_drain_hold_replay(l1_hold_replay);
  test_l1_drain_hold_kill(l1_hold_kill);
  test_l2_walk_issue(l2);
  test_l2_mega_fill(l2_mega);
  test_l2_drain_join(l2_drain);
  test_ptw_walk_timing(ptw);
  // A launch resets every unit, so these run last.
  test_l1_launch_keep(l1_launch);
  test_l2_launch_keep(l2_launch);
  std::cout << "PASSED" << std::endl;
  return 0;
}
