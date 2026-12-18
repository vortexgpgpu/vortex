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

#include <vector>
#include "types.h"

namespace vortex {

class Core;
class Scheduler;

// Owns per-warp barrier state; resumes waiting warps via the parent Scheduler;
// participates in cross-core global barriers via Socket.
class BarrierUnit : public SimObject<BarrierUnit> {
public:
  BarrierUnit(const SimContext& ctx, const char* name, Core* core, Scheduler* scheduler);
  ~BarrierUnit();

  uint32_t get_phase(uint32_t bar_id) const;

  // barrier ops of the SFU's warp-control unit
  SimPortIn<BarReq> req_in;
  // posted arrivals from units outside the warp-control path (WG_COMMIT),
  // taken one per cycle when no warp-control op comes
  SimPortIn<BarArrive> arrive_in;
  // The watchdog observes activity when the barrier store applies the request.
  // Multiple SFU blocks add an output register. A DXA completion crosses the
  // completion queue and a register. Each path can advance once per cycle.
  static constexpr uint32_t kOpApplyLag = VX_CFG_NUM_SFU_BLOCKS > 1 ? 1 : 0;
  static constexpr uint32_t kEventApplyLag = 2;
  static constexpr uint32_t kActivitySlots = (kOpApplyLag + 1) + (kEventApplyLag + 1);
  SimPortOut<bool> active_out;
  // warps a local barrier releases, to the core's warp scheduler
  SimPortOut<uint32_t> unlock_out;
  // Global barriers, through the core's links to the cluster: this core's
  // completed arrivals out, the cluster's releases in.
  SimEventLink<GbarArrive> gbar_arrive_out;
  SimEventLink<GbarResume> gbar_resume_in;
  // transaction completions (DXA), through the core: the raw id of the barrier
  SimEventLink<uint32_t> release_in;

protected:
  void on_tick();
  bool busy() const { return false; }
  void on_reset();

private:
  // RTL holds completed global arrivals in a depth-VX_CFG_NUM_BARRIERS queue
  // that drains at most one entry per cycle onto the gbar bus. Schedule each
  // send on its own cycle so back-to-back completions serialize here too.
  uint64_t gbar_send_next_;

  // lag: cycles until the triggering request applies in the barrier store
  void gbar_send(uint32_t bar_id, uint32_t count, uint32_t lag);
  // sends the barrier to the device unit, or completes it on a single core
  void gbar_complete(uint32_t bar_id, uint32_t count, uint32_t lag);
  void release(uint32_t wid, uint32_t lag);
  void on_gbar_resume(const GbarResume& msg);
  void event_release(uint32_t bar_id);
  void on_release(const uint32_t &raw_bar_id);
  void posted_arrive(const BarArrive &req);
  void arrive(uint32_t bar_id, uint32_t count, uint32_t wid, bool is_sync_bar);
  void wait(uint32_t bar_id, uint32_t phase, uint32_t wid);
  void event_attach(uint32_t bar_id, uint32_t count);

  Core*       core_;
  Scheduler*  scheduler_;
  std::vector<warp_barrier_t> barriers_;

  friend class SimObject<BarrierUnit>;
};

}
