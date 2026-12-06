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

#include "VX_config.h"
#include "instr_trace.h"
#include "types.h"
#include <array>
#include <deque>
#include <string>
#include <vector>

namespace vortex {

// The copy engine of one LSU block: the copies its block admitted, the global
// reads they issue, their shared-memory fills and each warp's copy groups.
// Mirrors: hw/rtl/core/VX_cpa_engine.sv.
//
// A copy packet of S bytes per lane is a list of words, thread-major: thread t
// of the packet copies words w = 0 .. ceil(S / W) - 1, W = XLEN / 8, each word
// min(S, W) bytes at offset w * W. Beat j takes words [jL, (j+1)L) of the list,
// L = NUM_LSU_LANES: it reads them from global memory as one L-lane request,
// waits for its last response fragment, then writes them to shared memory as
// one L-lane fill. A beat whose lanes are all inactive is done at issue.
//
// A warp's copies count, in beats, against the warp's open group; a commit
// opens the next group; a wait's last packet is admitted once at most N
// committed groups still have beats in flight. A beat is done when its fill is
// accepted by its block's local-memory port: a later read of the warp reaches
// that port after it.
class CpaEngine {
public:
  static constexpr uint32_t kLanes = VX_CFG_NUM_LSU_LANES;
  static constexpr uint32_t kWordSize = VX_CFG_XLEN / 8;
  // Copy packets accepted and waiting to issue, beats in flight, and copy
  // groups each warp tracks. Constants, as CPA_* in VX_gpu_pkg.sv, so a build
  // with the extension off generates master's VX_config headers.
  static constexpr uint32_t kQueueSize = 4;
  static constexpr uint32_t kPendingSize = 32;
  static constexpr uint32_t kGroups = 8;

  // A wait's result bits: the warp's copies since its last wait had a lane
  // whose source was misaligned or not global, or whose destination was
  // misaligned or not shared. Such a lane copies nothing.
  static constexpr uint32_t kFaultSrc = 0x1;
  static constexpr uint32_t kFaultDst = 0x2;

  CpaEngine(const std::string &name, uint32_t tag_base);

  void reset();

  // Whether the instruction can be admitted this cycle.
  bool can_admit(const instr_trace_t *trace) const;

  // Admits a copy (its lanes enter the copy queue), a commit or a wait, which
  // then retires. A wait's packets write the warp's fault bits to rd; its last
  // packet clears them.
  void admit(instr_trace_t *trace);

  // Whether the head copy has a beat to send and the pending table room.
  bool beat_ready();

  // Sends the head copy's next beat: req is its read, tagged with its pending
  // entry. Requires beat_ready().
  void issue_beat(LsuReq &req);

  // A response fragment of a beat (its tag has the engine's tag base).
  void response(const LsuRsp &rsp);

  // The next fill, if a beat has landed; fill_sent() commits it.
  bool next_fill(LsuReq &req) const;
  void fill_sent();

  bool owns_tag(uint64_t tag) const { return (tag & tag_base_) != 0; }

  // Copies admitted and not yet filled.
  bool busy() const;

private:
  struct lane_t {
    uint64_t src = 0;
    uint64_t dst = 0;
    uint32_t tid = 0;
    uint32_t size = 0; // 0: inactive
  };

  struct copy_t {
    uint32_t wid;
    uint32_t cid;
    uint64_t uuid;
    uint32_t gid;
    uint32_t beats;
    uint32_t next; // next beat to issue
    std::vector<lane_t> words;
  };

  struct beat_t {
    uint32_t wid;
    uint32_t cid;
    uint64_t uuid;
    uint32_t gid;
    uint32_t remain; // lanes still to answer
    std::vector<lane_t> lanes;
    std::vector<std::shared_ptr<mem_block_t>> data;
  };

  struct warp_t {
    uint32_t open = 0;
    uint32_t oldest = 0;
    std::array<uint32_t, kGroups> beats{};
    uint32_t faults = 0;
  };

  void beat_done(uint32_t wid, uint32_t gid);
  void advance_oldest(warp_t &w);
  uint32_t in_flight(const warp_t &w) const;

  std::string name_;
  uint64_t tag_base_;
  std::deque<copy_t> queue_;
  HashTable<beat_t> pending_;
  std::deque<uint32_t> landed_;
  std::vector<warp_t> warps_;
};

} // namespace vortex
