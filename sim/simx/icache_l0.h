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

#include "types.h"

namespace vortex {

// A fetch slice's L0 instruction cache, between the slice's icache port and the
// core's icache: lines in two-way sets, each filled in beats of one L1 read, the
// fetch's beat first. It takes the fetch from fetch's request register and
// answers a hit the next cycle.
// Mirrors: hw/rtl/cache/VX_icache_l0.sv
class IcacheL0 : public SimObject<IcacheL0> {
public:
  using Ptr = std::shared_ptr<IcacheL0>;

  // the fetch side
  SimPortIn<MemReq> CoreReqIn;
  SimPortOut<MemRsp> CoreRspOut;

  // the L1 side
  SimPortOut<MemReq> MemReqOut;
  SimPortIn<MemRsp> MemRspIn;

  IcacheL0(const SimContext &ctx, const char *name, uint32_t lines, uint32_t beats);

  // the L1 is being invalidated
  void flush();

protected:
  void on_reset();
  void on_tick();
  // A miss can still owe reads after its input has been consumed.
  bool busy() const { return held_ || fill_valid_ || seq_left_ != 0; }

private:
  struct Line {
    bool valid = false;
    // the beats that are in; one that is not is in flight
    uint32_t bvalid = ~0u;
    uint64_t tag = 0;
    // the line's bytes, which may span several memory blocks
    std::array<uint8_t, VX_CFG_L1_LINE_SIZE> data{};
  };

  bool pend(const Line &l) const { return l.bvalid != beat_mask_; }
  void latch_fill();
  void send_beat(const MemReq &req, uint64_t line, uint32_t beat, uint32_t idx, bool fwd);

  uint32_t idx_bits_;
  uint32_t beat_bits_;
  uint32_t beat_mask_;
  // the lines, indexed {set, way}, and each set's way to replace next
  std::vector<Line> lines_;
  std::vector<uint32_t> lru_;

  // A blocked lookup holds its request independently of the fetch register.
  bool held_ = false;
  MemReq held_req_;

  // the fill the L0 handles
  bool fill_valid_ = false;
  MemRsp fill_;

  // a miss's beats after the fetch's: left to send, the next, its line and way
  uint32_t seq_left_ = 0;
  uint32_t seq_beat_ = 0;
  uint64_t seq_line_ = 0;
  uint32_t seq_idx_ = 0;
  MemReq seq_req_;

  friend class SimObject<IcacheL0>;
};

} // namespace vortex
