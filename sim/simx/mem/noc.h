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

#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>
#include "types.h"
#include "stream_xbar.h"

namespace vortex {

// The switch of an SM group (VX_noc_switch): the group's socket memory ports
// on one side, its uplink lanes to the L2 on the other.
//
// A request takes the lane its line address selects, so one address always
// keeps one path, and carries its port in the low bits of its tag; a response
// returns to the port its tag names. Each direction is a crossbar with one
// round-robin arbiter per output and a registered two-entry output buffer
// (VX_stream_xbar): an output with more than 1.5 x 8 inputs arbitrates them in
// registered slices of 8, and each join may be sliced again.
//
// The L2 serves a flush token when it heads the input it arrived on and holds
// every input's cacheable requests meanwhile. With one private link per port
// that orders a token behind the port's earlier requests and ahead of its
// later ones; across address-hashed lanes it does not. So each port counts
// its requests between here and the L2: a token waits until the port has none
// left in flight, and the port's later requests wait until the token has
// reached the L2.
class NocSwitch : public SimObject<NocSwitch> {
public:
  using Ptr = std::shared_ptr<NocSwitch>;

  SimPortInArray<MemReq> ReqIn;   // per port
  SimPortOutArray<MemRsp> RspOut;
  struct Lane {
    SimPortOut<MemReq> out;
    NocSwitch* owner;
    uint32_t index;
    Lane(NocSwitch* sw, uint32_t i) : out(sw), owner(sw), index(i) {}
    bool try_send(const MemReq& req, uint32_t latency) {
      if (!out.try_send(req, latency))
        return false;
      owner->at_l2_.at(index).push_back({uint32_t(req.tag) & ((1u << owner->port_bits_) - 1), req.flags.flush != 0});
      return true;
    }
  };
  std::deque<Lane> ReqOut;  // per lane
  SimPortInArray<MemRsp> RspIn;
  NocSwitch(const SimContext& ctx, const char* name, uint32_t ports, uint32_t lanes, uint32_t line_bits)
    : SimObject<NocSwitch>(ctx, name)
    , ReqIn(this, ports)
    , RspOut(this, ports)
    , RspIn(this, lanes)
    , port_bits_(log2ceil(ports))
    , lane_bits_(log2ceil(lanes))
    , line_bits_(line_bits)
    , req_xbar_(this, ports, lanes)
    , rsp_xbar_(this, lanes, ports)
    , in_flight_(ports, 0)
    , token_out_(ports, false)
    , at_l2_(lanes) {
    VX_ASSERT(ispow2(lanes), "the lanes of an SM group are a power of two");
    // each input is its producer's registered buffer
    for (auto& in : ReqIn) {
      in.set_registered_ready(true);
    }
    for (auto& in : RspIn) {
      in.set_registered_ready(true);
    }
    for (uint32_t l = 0; l < lanes; ++l) {
      ReqOut.emplace_back(this, l);
    }
  }

  // Cycles a request, and a response, take through a switch of this size.
  static uint32_t req_latency(uint32_t ports) { return 1 + StreamXbar<MemReq>::tree_levels(ports); }
  static uint32_t rsp_latency(uint32_t lanes) { return 1 + StreamXbar<MemRsp>::tree_levels(lanes); }

  bool busy() const { return active_ || !delivered_.empty(); }

  void on_reset() {
    if (SimPlatform::instance().launch_resetting()) {
      return;
    }
    active_ = false;
    req_xbar_.reset();
    rsp_xbar_.reset();
    std::fill(in_flight_.begin(), in_flight_.end(), 0);
    std::fill(token_out_.begin(), token_out_.end(), false);
    delivered_.clear();
    // The L2 takes a request when it pops it from its input, which may hold
    // it first (a flush in progress): that pop is the delivery. Reset runs
    // after bind(), so the lane's endpoint exists by now.
    for (uint32_t l = 0; l < at_l2_.size(); ++l) {
      at_l2_[l].clear();
      auto* endpoint = ReqOut.at(l).out.endpoint();
      endpoint->pop_callback([this, l]() {
        auto& q = at_l2_.at(l);
        VX_ASSERT(!q.empty(), "the L2 took a request the lane did not carry");
        delivered_.push_back({q.front().port, SimPlatform::instance().cycles(), q.front().token});
        q.pop_front();
        this->tick_wake();
      });
    }
  }

  void on_tick() {
    uint64_t now = SimPlatform::instance().cycles();

    // A delivery counts from the cycle after the L2 took the request.
    while (!delivered_.empty() && delivered_.front().cycle < now) {
      uint32_t p = delivered_.front().port;
      bool token = delivered_.front().token;
      delivered_.pop_front();
      VX_ASSERT(in_flight_.at(p) != 0, "a delivery the port did not send");
      VX_ASSERT(!token || in_flight_.at(p) == 1, "a token entered the L2 with other requests of its port in flight");
      if (--in_flight_.at(p) == 0) {
        token_out_.at(p) = false;
      }
    }

    bool req_busy = req_xbar_.tick(ReqIn, ReqOut,
      [&](uint32_t p, const MemReq& req) {
        return !token_out_.at(p) && !(req.flags.flush && in_flight_.at(p) != 0);
      },
      [&](const MemReq& req) {
        return this->lane_of(req.addr);
      },
      [&](uint32_t p, const MemReq& req) {
        ++in_flight_.at(p);
        token_out_.at(p) = req.flags.flush;
      },
      [&](uint32_t p, const MemReq& req) {
        MemReq out(req);
        if (port_bits_ != 0) {
          VX_ASSERT((uint64_t(req.tag) >> (32 - port_bits_)) == 0, "the port bits overflow the tag");
          out.tag = (req.tag << port_bits_) | p;
        }
        return out;
      });

    bool rsp_busy = rsp_xbar_.tick(RspIn, RspOut,
      [](uint32_t, const MemRsp&) {
        return true;
      },
      [&](const MemRsp& rsp) {
        return uint32_t(rsp.tag) & ((1u << port_bits_) - 1);
      },
      [](uint32_t, const MemRsp&) {},
      [&](uint32_t, const MemRsp& rsp) {
        MemRsp out(rsp);
        out.tag = rsp.tag >> port_bits_;
        return out;
      });

    active_ = req_busy || rsp_busy;
  }

private:
  // XOR fold of the line address onto the lanes.
  uint32_t lane_of(uint64_t addr) const {
    uint64_t line = addr >> line_bits_;
    uint64_t h = line;
    if (lane_bits_ != 0) {
      for (uint64_t x = line >> lane_bits_; x != 0; x >>= lane_bits_) {
        h ^= x;
      }
    }
    return uint32_t(h & ((1u << lane_bits_) - 1));
  }

  struct Delivery {
    uint32_t port;
    uint64_t cycle;
    bool     token;
  };

  bool active_ = false;
  uint32_t port_bits_;
  uint32_t lane_bits_;
  uint32_t line_bits_;
  StreamXbar<MemReq> req_xbar_;
  StreamXbar<MemRsp> rsp_xbar_;
  std::vector<uint32_t> in_flight_;
  std::vector<bool>     token_out_;
  std::deque<Delivery>  delivered_;
  // per lane: the port and kind of each request waiting at the L2's input
  struct Arrival {
    uint32_t port;
    bool     token;
  };
  std::vector<std::deque<Arrival>> at_l2_;

  friend class SimObject<NocSwitch>;
};

} // namespace vortex
