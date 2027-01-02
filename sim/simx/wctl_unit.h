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

#include "instr_trace.h"

namespace vortex {

class Scheduler;
#ifdef VX_CFG_EXT_RASTER_ENABLE
class FragOrder;
#endif

// A warp-control op's effect on the core-wide warp-control resources: the
// barrier unit and the primitive-order merge. The SFU applies it as the shared
// unit grants the op's request.
struct WctlShared {
  enum Frag : uint8_t { FRAG_NONE,
                        FRAG_WAIT,
                        FRAG_RELEASE };
  uint32_t wid = 0;
  bool bar_valid = false;
  BarReq bar_req;
  Frag frag = FRAG_NONE;

  void set_bar(const BarReq &req) {
    bar_valid = true;
    bar_req = req;
  }
};

// Warp-control sub-unit of the SFU. Handles WctlType ops (TMC, WSPAWN,
// SPLIT, JOIN, BAR, PRED, WSYNC). Plain (non-SimObject) class owned by
// SfuUnit; its tick is driven through SfuUnit's per-block input/output
// channels.
class WctlUnit {
public:
  WctlUnit(const Scheduler &sched, SimPortOut<BarReq> &bar_req_out)
      : sched_(sched)
      , bar_req_out_(bar_req_out) {}

  // Execute `trace` and fill `ctl` with the warp-state update the scheduler
  // applies and `shared` with its effect on the shared resources. Returns
  // whether a plain release (RELEASE) is due after the eop fires. Caller is
  // responsible for the input/output channel push, sending `ctl` and the
  // latency, and applying `shared`.
  bool process(instr_trace_t *trace, WarpCtl *ctl, WctlShared *shared);

  // Apply a granted request's effect on the barrier unit and the
  // primitive-order merge.
  void apply(const WctlShared &shared);

  // Whether `trace` needs a core-wide warp-control resource (the barrier unit,
  // wspawn, or warp retirement), which takes one request per cycle across all
  // SFU blocks. No side effects.
  bool is_shared(const instr_trace_t* trace) const;

  // Divergent splits, for the core's perf counters; kept across resets.
  uint64_t divergence() const { return divergence_; }

#ifdef VX_CFG_EXT_RASTER_ENABLE
  // The SFU's primitive-order merge, which FRAG_WAIT and FRAG_RELEASE enter.
  void set_frag_order(FragOrder *frag_order) { frag_order_ = frag_order; }
#endif

private:
  // Thread mask a TMC or PRED installs.
  ThreadMask next_tmask(const instr_trace_t* trace) const;

  const Scheduler &sched_;
  // The SFU's port to the barrier unit.
  SimPortOut<BarReq> &bar_req_out_;
#ifdef VX_CFG_EXT_RASTER_ENABLE
  FragOrder *frag_order_ = nullptr;
#endif
  uint64_t divergence_ = 0;
};

} // namespace vortex
