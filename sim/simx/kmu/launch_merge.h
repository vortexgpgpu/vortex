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

#include "kmu.h"
#include <queue>

namespace vortex {

// One core's launch merge: the KMU's credit-paced lane and a second,
// ready-paced launch master share the core's dispatcher lane, round-robin, one
// beat per cycle through a registered output. A launch with lane words is a
// header and a payload beat; after the header the merge takes only that
// master's payload beat, however long it takes to arrive. The
// dispatcher reports each admitted launch, in admission order, and its idle
// ready; the merge passes the ready on, and an admission only for the KMU's
// launches.
class LaunchMerge : public SimObject<LaunchMerge> {
public:
  SimPortIn<kmu_req_t> kmu_in;
  SimPortIn<kmu_req_t> master_in;
  SimPortOut<kmu_req_t> launch_out;
  SimPortIn<kmu_credit_t> credit_in;
  SimPortOut<kmu_credit_t> credit_out;
  // A launch with lane words, to the core's SFU as its payload beat goes out,
  // for the primitive-order merge.
  SimEventLink<FragLaunch> frag_launch_out;

  LaunchMerge(const SimContext &ctx, const char *name)
      : SimObject<LaunchMerge>(ctx, name)
      , kmu_in(this, 1)
      , master_in(this, 1)
      , launch_out(this)
      , credit_in(this, 2)
      , credit_out(this)
      , frag_launch_out(this)
      , arb_(ArbiterType::RoundRobin, 2) {}

protected:
  void on_reset() {
    std::queue<bool> empty;
    std::swap(from_kmu_, empty);
    arb_.reset();
    locked_ = false;
  }

  void on_tick() {
    while (!credit_in.empty()) {
      auto credit = credit_in.pop();
      bool kmu_admitted = false;
      if (credit.admitted) {
        assert(!from_kmu_.empty());
        kmu_admitted = from_kmu_.front();
        from_kmu_.pop();
      }
      credit_out.send(kmu_credit_t{kmu_admitted, credit.idle_ready}, 0);
    }
    if (launch_out.full()) {
      return;
    }
    if (locked_) {
      // a payload beat follows its header from the same master
      if (master_in.empty()) {
        return;
      }
      auto req = master_in.pop();
      assert(req.payload_beat);
      launch_out.send(req, 1);
      frag_launch_out.send(FragLaunch{lanes_, req.lane_payload}, 1);
      locked_ = false;
      return;
    }
    uint64_t requests = (kmu_in.empty() ? 0 : 1) | (master_in.empty() ? 0 : 2);
    if (requests != 0) {
      uint32_t g = arb_.select(requests);
      auto req = (g == 0) ? kmu_in.pop() : master_in.pop();
      locked_ = req.has_lane_payload;
      lanes_ = req.block_dim[0];
      launch_out.send(req, 1);
      arb_.commit(g);
      from_kmu_.push(g == 0);
    }
  }

  // every step waits on an input: a launch, a payload beat or a credit
  bool busy() const { return false; }

private:
  // The source of each launch sent and not yet admitted, oldest first.
  std::queue<bool> from_kmu_;
  Arbiter arb_;
  // a header with lane words went out; its payload beat is next
  bool locked_ = false;
  // that header's active-lane count
  uint32_t lanes_ = 0;

  friend class SimObject<LaunchMerge>;
};

} // namespace vortex
