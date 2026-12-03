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

#include "types.h"

namespace vortex {

class MemCoalescer : public SimObject<MemCoalescer> {
public:
  SimPortIn<LsuReq> ReqIn;
  SimPortOut<LsuRsp> RspOut;

  // Per-channel memory-side ports: the coalescer drives the cache ports
  // directly (the lane fan-out/fan-in boundary is combinational).
  SimPortOutArray<MemReq> ReqOut;
  SimPortInArray<MemRsp> RspIn;

  // Past the bank, the cache holds up to three responses per port in its two
  // output stages (one, then two entries), and each channel stands for both
  // stages: with fewer slots the responses in flight fill it and the cache
  // stalls a port that delivers a response every cycle.
  static constexpr uint32_t kRspInSize = 3;

  struct PerfStats {
    uint64_t misses = 0;

    PerfStats& operator+=(const PerfStats& rhs) {
      this->misses += rhs.misses;
      return *this;
    }
  };

  MemCoalescer(
    const SimContext& ctx,
    const char* name,
    uint32_t input_size,
    uint32_t output_size,
    uint32_t line_size,
    uint32_t queue_size,
    uint32_t delay
  );

  const PerfStats& perf_stats() const;

  // No request waits to be coalesced or sent on.
  bool drained() const { return ReqIn.empty() && !out_round_.valid; }

protected:
  void on_reset();
  void on_tick();
  // a built round still to drain
  bool busy() const { return out_round_.valid; }

private:
  void flush_out_round();

  struct pending_req_t {
    uint32_t tag;
    BitVector<> mask;
  #ifdef LSU_WIDE_ENABLE
    // a wide load's pass: its mask is over the pass's lanes
    bool     wide = false;
    uint32_t pass = 0;
  #endif
  };

  // One coalesced round awaiting per-channel issue (handles per-lane
  // backpressure without re-coalescing).
  struct out_round_t {
    bool valid = false;
    BitVector<> lanes;        // output lanes still to send
    std::vector<MemReq> reqs; // per output lane
  };

  uint32_t input_size_;
  uint32_t output_size_;
  uint32_t output_ratio_;

  HashTable<pending_req_t> pending_rd_reqs_;
  BitVector<> sent_mask_;
  out_round_t out_round_;
#ifdef LSU_WIDE_ENABLE
  // A wide load at the input head goes out in two passes of half its lanes,
  // lane j of the pass on lanes 2j and 2j+1, one word each, as the RTL's
  // D-cache narrowing sends it; wide_view_ is the current pass.
  bool     wide_active_ = false;
  uint32_t wide_pass_ = 0;
  LsuReq   wide_view_{0};
  bool is_wide(const LsuReq& req) const;
  void build_wide_view(const LsuReq& req, uint32_t pass);
#endif
  uint32_t line_size_;
  uint32_t delay_;
  PerfStats perf_stats_;

  friend class SimObject<MemCoalescer>;
};

}