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

#include "barrier_unit.h"
#include <cassert>
#include <algorithm>
#include "core.h"
#include "scheduler.h"
#include "socket.h"
#include "debug.h"

using namespace vortex;

// Cycles from a barrier op's arrival on req_in to its effect in the barrier
// store. None: req_in registers the op a cycle after it read the store, and
// with several SFU blocks the register out of the op's block is the SFU's
// warp-control queue, whose grant already comes a cycle after the op enters
// it. A transaction-barrier completion arrives on release_in from the head of
// its completion queue, which addresses the store's registered read, and
// applies the cycle after; a global-barrier release applies as it arrives. A
// release then reaches the warp scheduler registered.
static constexpr uint32_t kOpApplyLag = 0;
static constexpr uint32_t kEventApplyLag = 1;

// With UMMA, a completion also crosses the output register of the arbiter
// that merges it with the tensor core's posted arrivals.
static constexpr bool kTxbarReg = (VX_CFG_TCU_UMMA_ENABLED != 0);

// With one core no other core takes part in a global barrier: the core
// completes it itself, as it does a local barrier, and the device unit is unused.
static constexpr bool kSingleCore = (VX_CFG_NUM_CORES * VX_CFG_NUM_CLUSTERS) == 1;

// A warp may exit once it has arrived at a global barrier, so the arrivals
// must cover the active warps, not equal them.
static bool all_arrived(const WarpMask &arrivals, const WarpMask &active_warps) {
  return (active_warps & ~arrivals).none();
}

BarrierUnit::BarrierUnit(const SimContext &ctx, const char *name, Core *core, Scheduler *scheduler)
    : SimObject<BarrierUnit>(ctx, name)
    , req_in(this, 2)
    , arrive_in(this, 4 * VX_CFG_ISSUE_WIDTH)
    , unlock_out(this)
    , active_out(this)
    , gbar_arrive_out(this)
    , gbar_resume_in(this)
    , release_in(this)
    , gbar_send_next_(0)
    , release_reg_(this)
    , core_(core)
    , scheduler_(scheduler)
    , barriers_(VX_CFG_NUM_WARPS * VX_CFG_NUM_BARRIERS) {
  gbar_resume_in.bind(this, &BarrierUnit::on_gbar_resume);
  release_in.bind(this, &BarrierUnit::on_release);
  release_reg_.bind(this, &BarrierUnit::on_release_reg);
}

BarrierUnit::~BarrierUnit() {}

// One request leaves the queue per cycle, so a completion that lands while the
// queue is still draining is delivered on the next free cycle rather than
// immediately. Mirrors the RTL request FIFO's drain rate.
void BarrierUnit::gbar_send(uint32_t bar_id, uint32_t count, uint32_t lag) {
  uint64_t now = SimPlatform::instance().cycles();
  uint64_t due = std::max(now + lag + 1, gbar_send_next_);
  gbar_send_next_ = due + 1;
  gbar_arrive_out.send({bar_id, count, core_->id()}, due - now);
}

void BarrierUnit::release(uint32_t wid, uint32_t lag) {
  unlock_out.send(wid, lag + 1);
}

// This core's warps and events are done with a global barrier.
void BarrierUnit::gbar_complete(uint32_t bar_id, uint32_t count, uint32_t lag) {
  if (!kSingleCore) {
    this->gbar_send(bar_id, count, lag);
    return;
  }
  auto& barrier = barriers_.at(bar_id & 0x7fffffff);
  for (uint32_t i = 0; i < VX_CFG_NUM_WARPS; ++i) {
    if (barrier.wait_mask.test(i)) {
      DP(3, "*** Resume core #" << core_->id() << ", warp #" << i << " at barrier #" << bar_id);
      this->release(i, lag);
    }
  }
  barrier.wait_mask.reset();
  barrier.phase ^= 1u;
}

// When specified, the kernel names the phase it arrives in, so a barrier reused before its
// previous generation completed, or with a lost or extra arrival, is caught here.
void BarrierUnit::posted_arrive(const BarArrive &req) {
  if (barriers_.at(req.bar_id).arrived) {
    std::cerr << "*** posted arrival on a barrier whose last generation still waits for transactions: core="
              << core_->id() << ", wid=" << req.wid << ", bar_id=" << req.bar_id << std::endl;
    std::abort();
  }
  if (req.check_phase && this->get_phase(req.bar_id) != req.phase) {
    std::cerr << "*** posted arrival phase mismatch: core=" << core_->id() << ", wid=" << req.wid
              << ", bar_id=" << req.bar_id << ", expected=" << req.phase << std::endl;
    std::abort();
  }
  this->arrive(req.bar_id, req.count, req.wid, false);
}

void BarrierUnit::on_tick() {
  // The completion handlers run before this unit in the cycle.
  if (released_ || !req_in.empty() || !arrive_in.empty()) {
    active_out.send(true);
  }
  released_ = false;
  if (req_in.empty() && !arrive_in.empty()) {
    this->posted_arrive(arrive_in.peek());
    arrive_in.pop();
  }
  while (!req_in.empty()) {
    auto& req = req_in.peek();
    switch (req.op) {
    case BarReq::ARRIVE:
      // arrive.expect_tx: its transactions are pending when the arrival
      // applies, so the arrival never completes the phase
      if (req.tx != 0) {
        this->event_attach(req.bar_id, req.tx);
      }
      this->arrive(req.bar_id, req.arg, req.wid, req.is_sync);
      break;
    case BarReq::WAIT:   this->wait(req.bar_id, req.arg, req.wid); break;
    case BarReq::ATTACH: this->event_attach(req.bar_id, req.arg); break;
    }
    req_in.pop();
  }
}

void BarrierUnit::on_reset() {
  gbar_send_next_ = 0;
  released_ = false;
  for (auto& barrier : barriers_) {
    barrier.reset();
  }
}

uint32_t BarrierUnit::get_phase(uint32_t bar_id) const {
  auto bar_index = bar_id & 0x7fffffff;
  return barriers_.at(bar_index).phase;
}

void BarrierUnit::arrive(uint32_t bar_id, uint32_t count, uint32_t wid, bool is_sync_bar) {
  bool is_global = (bar_id >> 31);
  auto bar_index = bar_id & 0x7fffffff;

  auto& barrier = barriers_.at(bar_index);
  const auto& active_warps = scheduler_->active_warps();

  DP(4, "*** Barrier arrive: core #" << core_->id() << ", warp #" << wid << " at barrier #" << bar_id << ", phase=" << barrier.phase << ", wait_mask=" << barrier.wait_mask << ", count=" << barrier.count << ", events=" << barrier.events);

  if (is_global) {
    barrier.count = count;
    // Track arrivals separately from waiters. Async arrive does NOT suspend
    // the warp, so it must not appear in wait_mask — otherwise global_resume
    // would wake it spuriously while it's mid-stalling-instruction.
    barrier.arrival_mask.set(wid);
    if (is_sync_bar) {
      barrier.wait_mask.set(wid);
    }
    if (all_arrived(barrier.arrival_mask, active_warps) && barrier.events == 0) {
      // On several cores wait_mask is preserved across the async hop (holds
      // warps resumed by global_resume) and cleared there; on one core
      // gbar_complete releases and clears it. arrival_mask is local-only and
      // reset here.
      this->gbar_complete(bar_id, count, kOpApplyLag);
      barrier.arrival_mask.reset();
      barrier.count  = 0;
      barrier.events = 0;
    }
  } else {
    if (is_sync_bar) {
      barrier.wait_mask.set(wid);
    }
    // local barrier handling
    auto barrier_count_p1 = barrier.count + 1;
    if (barrier_count_p1 == count) {
      if (barrier.events == 0) {
        // resume waiting warps
        for (uint32_t i = 0; i < VX_CFG_NUM_WARPS; ++i) {
          if (barrier.wait_mask.test(i)) {
            DP(3, "*** Resume core #" << core_->id() << ", warp #" << i << " at barrier #" << bar_id);
            this->release(i, kOpApplyLag);
          }
        }
        // reset barrier and advance phase
        barrier.wait_mask.reset();
        barrier.phase ^= 1u;
        barrier.arrived = false;
      } else {
        barrier.arrived = true;
      }
    }
    // update count and wrap around
    if (count == 0) {
      std::cout << "Error: barrier_arrive count=0: core=" << core_->id() << " wid=" << wid << " bar_id=0x" << std::hex << bar_id << std::dec << " bar_index=" << bar_index << " is_sync=" << is_sync_bar << std::endl;
      std::abort();
    }
    barrier.count = barrier_count_p1 % count;
  }
}

void BarrierUnit::wait(uint32_t bar_id, uint32_t phase, uint32_t wid) {
  auto bar_index = bar_id & 0x7fffffff;

  auto& barrier = barriers_.at(bar_index);
  bool wait = (barrier.phase == phase);

  DP(4, "*** Barrier wait: core #" << core_->id() << ", warp #" << wid << " at barrier #" << bar_id << ", wait=" << wait);

  if (wait) {
    // add warp to wait list
    barrier.wait_mask.set(wid);
    DP(3, "*** Suspend core #" << core_->id() << ", warp #" << wid << " at barrier #" << bar_id);
  } else {
    this->release(wid, kOpApplyLag);
  }
}

void BarrierUnit::on_gbar_resume(const GbarResume& msg) {
  auto bar_id = msg.bar_id;
  auto bar_index = bar_id & 0x7fffffff;
  auto& barrier = barriers_.at(bar_index);
  // Only resume warps that actually suspended on this barrier (sync_bar or
  // bar_wait). Async bar_arrive leaves wait_mask empty so this is a no-op,
  // which is the correct semantics for fire-and-forget global barriers.
  for (uint32_t i = 0; i < VX_CFG_NUM_WARPS; ++i) {
    if (barrier.wait_mask.test(i)) {
      DP(3, "*** Resume core #" << core_->id() << ", warp #" << i << " at barrier #" << bar_id);
      this->release(i, 0);
    }
  }
  barrier.wait_mask.reset();
  barrier.phase ^= 1u;
}

void BarrierUnit::event_attach(uint32_t bar_id, uint32_t count) {
  auto bar_index = bar_id & 0x7fffffff;
  auto& barrier = barriers_.at(bar_index);
  barrier.events += count;
}

// The raw id carries the CTA in its low byte and the barrier above it.
void BarrierUnit::on_release(const uint32_t &raw_bar_id) {
  if (kTxbarReg) {
    release_reg_.send(raw_bar_id, 1);
    return;
  }
  released_ = true;
  this->event_release(bar_decode_id(raw_bar_id, VX_CFG_NUM_BARRIERS));
}

void BarrierUnit::on_release_reg(const uint32_t &raw_bar_id) {
  released_ = true;
  this->event_release(bar_decode_id(raw_bar_id, VX_CFG_NUM_BARRIERS));
}

void BarrierUnit::event_release(uint32_t bar_id) {
  bool is_global = (bar_id >> 31);
  auto bar_index = bar_id & 0x7fffffff;
  auto& barrier = barriers_.at(bar_index);
  const auto& active_warps = scheduler_->active_warps();
  assert(barrier.events > 0);
  --barrier.events;
  if (barrier.events == 0) {
    if (is_global) {
      if (all_arrived(barrier.arrival_mask, active_warps)) {
        uint32_t num_cores = barrier.count;
        this->gbar_complete(bar_id, num_cores, kEventApplyLag);
        barrier.arrival_mask.reset();
        barrier.count  = 0;
        barrier.events = 0;
      }
    } else {
      if (barrier.arrived) {
        // resume waiting warps
        for (uint32_t i = 0; i < VX_CFG_NUM_WARPS; ++i) {
          if (barrier.wait_mask.test(i)) {
            DP(3, "*** Resume core #" << core_->id() << ", warp #" << i << " at barrier #" << bar_id);
            this->release(i, kEventApplyLag);
          }
        }
        // reset barrier and advance phase
        barrier.wait_mask.reset();
        barrier.phase ^= 1u;
        barrier.arrived = false;
      }
    }
  }
}
