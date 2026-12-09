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
#include <array>
#include <vector>

namespace vortex {

// Primitive-order merge, behind dispatch in the SFU. Every
// fragment warp takes a ticket at launch, recording which older warps (still
// holding theirs) its footprint overlaps; FRAG_WAIT is granted once all of
// those have released, FRAG_RELEASE (or exit) clears the warp from every
// younger warp's conflicts. Two fragments of one pixel are always on one core
// and launch in primitive order, so overlapping merges stay in order and
// disjoint ones skip the wait (VX_DBG_FRAG_ORDER_MODE: the known-bad controls).
//
// A grant is registered at the unit's output and then releases its warps the
// way a barrier release does (the barrier-unlock mask).
class FragOrder {
public:
  FragOrder() = default;

  void reset();

  // FRAG_WAIT reached the unit; the warp stays parked until a grant resumes it.
  void wait(uint32_t wid);

  // FRAG_RELEASE as the SFU retires it. A sole SFU block's release reaches the
  // unit through a register, so it takes effect, and grants its waiter, the
  // next cycle.
  void post_release(uint32_t wid);

  // The warp exits: a ticket it still holds is released.
  void exit(uint32_t wid);

  // Once per cycle, ahead of the SFU's ops: takes the fragment launches since
  // the last cycle (`frag_starts`, in launch order, each with its launch words
  // and active-lane count), lands the registered release and returns the warps
  // resumed this cycle.
  std::vector<uint32_t> tick(const std::vector<FragStart> &frag_starts);

  // MPM counters (VX_CSR_MPM_FRAG_*): they survive reset, as the device's do.
  uint64_t perf_waits() const { return perf_waits_; } // FRAG_WAITs
  uint64_t perf_skips() const { return perf_skips_; } // granted while an older ticket was held

private:
  struct Footprint {
    uint64_t sig = 0;
    uint32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0; // quad bounding box, inclusive
  };
  static Footprint footprint(const FragLaunch &launch);
  static bool overlap(const Footprint &a, const Footprint &b);
  void launch(uint32_t wid, const Footprint &fp);
  void release(uint32_t wid);

  WarpMask held_;    // holds an unreleased ticket
  WarpMask waiting_; // parked in FRAG_WAIT
  WarpMask granted_; // admitted, resume not yet sent
  std::array<Footprint, VX_CFG_NUM_WARPS> fp_{};
  std::array<WarpMask, VX_CFG_NUM_WARPS> conflict_; // older held tickets it overlaps
  std::array<WarpMask, VX_CFG_NUM_WARPS> older_;    // older held tickets (FRAG_SKIPS)
  struct {
    bool valid = false;
    uint32_t wid = 0;
  } release_reg_;
  uint64_t perf_waits_ = 0;
  uint64_t perf_skips_ = 0;
};

} // namespace vortex
