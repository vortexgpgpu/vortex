// Copyright © 2019-2026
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

#include <cstdint>
#include <functional>
#include <utility>

#include "debug.h"
#include "simobject.h"
#include "types.h"

namespace vortex {

// Mirrors: VX_dcr_flush
//
// The cache-flush injector on a core's dcache port. A DCR cache flush arms it;
// once the core's gate opens it sends one flush token carrying the flush
// operation. The core's requests have priority at the port's arbiter, so the
// token goes when the port is idle, and both pass the arbiter's registered
// output buffer. The cache answers the token once its
// flush round is done, which waits for the rounds the token forwards to the
// levels below. The answer is taken off the port's response path, a wire:
// while the token is out the core is quiescent, so the port's next response
// is the answer.
class DcrFlush : public SimObject<DcrFlush> {
public:
  using Gate = std::function<bool()>;

  SimPortIn<MemReq> ReqIn;   // the core's requests
  SimPortOut<MemReq> ReqOut; // to the dcache
  SimPortIn<MemRsp> RspIn;   // from the dcache
  SimPortOut<MemRsp> RspOut; // to the core

  DcrFlush(const SimContext &ctx, const char *name, Gate gate)
      : SimObject<DcrFlush>(ctx, name)
      , ReqIn(this, 2)
      , ReqOut(this)
      , RspIn(this, 2)
      , RspOut(this)
      , gate_(std::move(gate)) {
    RspIn.bypass_to_if(RspOut, [this](const MemRsp &, uint64_t latency) {
      if (!armed_ || !sent_ || answered_) {
        return true;
      }
      answered_ = true;
      answer_cycle_ = SimPlatform::instance().cycles() + latency;
      return false;
    });
  }

  // A DCR cache flush starts; one arriving while a flush runs is dropped.
  void arm(uint32_t fence_op) {
    if (armed_ && !answered_) {
      return;
    }
    fence_op_ = fence_op;
    armed_ = true;
    go_ = false;
    sent_ = false;
    answered_ = false;
    this->tick_wake();
  }

  // The token's answer has arrived (host context: after the cycle it is
  // visible in), or no flush is armed.
  bool done() const {
    return !armed_ || (answered_ && SimPlatform::instance().cycles() > answer_cycle_);
  }

protected:
  void on_reset() {
    armed_ = false;
    go_ = false;
    sent_ = false;
    answered_ = false;
  }

  bool busy() const { return armed_ && !sent_; }

  void on_tick() {
    if (!ReqIn.empty()) {
      if (!ReqOut.full()) {
        ReqOut.send(ReqIn.peek(), 1);
        ReqIn.pop();
      }
      return;
    }
    // a request still on its way in sits in the core's output register, which
    // the core's drain covers in the RTL
    if (!armed_ || sent_ || ReqIn.size() != 0) {
      return;
    }
    // the start holds once the gate has opened: the token's own trip can
    // close it again
    go_ = go_ || gate_();
    if (!go_ || ReqOut.full()) {
      return;
    }
    MemReq token;
    token.flags.flush = 1;
    token.flags.fence_op = fence_op_;
    ReqOut.send(token, 1);
    DT(3, this->name() << " flush-token: " << token);
    sent_ = true;
  }

private:
  Gate gate_;
  uint32_t fence_op_ = 0;
  bool armed_ = false;
  bool go_ = false;
  bool sent_ = false;
  bool answered_ = false;
  uint64_t answer_cycle_ = 0;

  friend class SimObject<DcrFlush>;
};

} // namespace vortex
