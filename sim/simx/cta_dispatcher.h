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
#include "types.h"
#include <array>
#include <cstdint>
#include <vector>

namespace vortex {

class Core; // forward declaration

struct cta_warp_record_t {
  bool       do_init;
  Word       PC;
  Word       entry;
  ThreadMask tmask;
  Word       mscratch;
  uint32_t   cta_id;
  uint32_t   cta_rank;
  uint32_t   cta_size;
  uint32_t   thread_idx[3];
  uint32_t   block_idx[3];
  uint32_t   block_dim[3];
  uint32_t   grid_dim[3];
  uint64_t   param;
  uint64_t   lmem_addr;
  uint32_t   cluster_size;
  // The launch supplied its lanes' launch words instead of thread indices.
  bool has_lane_payload;
  std::array<uint32_t, VX_CFG_NUM_THREADS> lane_launch;
};

// CTA dispatcher: consumes CTAs pushed by the KMU and, per step(), launches up
// to one warp of the CTA on each launch lane, into a free warp slot of that
// lane's frontend slice.
class CtaDispatcher : public SimObject<CtaDispatcher> {
public:
  // Launch-lane endpoint (capacity 1): the launch committed to this core. An
  // unadmitted launch stays here, holding the lane; the core reads it, and
  // admits it from within its own tick.
  SimPortIn<kmu_req_t> bus_in;

  // Return to the launch source, sent when either field changes: an admitted
  // launch, so the KMU's pacing rests on explicit slot accounting rather than
  // transport back-pressure, and the idle ready the KMU binds CTAs by.
  SimPortOut<kmu_credit_t> credit_out;

  CtaDispatcher(const SimContext& ctx, const char* name, Core* core);
  ~CtaDispatcher();

  // Dispatch warps into free warp slots, at most one per launch lane: lane l
  // owns the slots with wid % VX_CFG_FETCH_WIDTH == l. Fills wids[] / recs[] in
  // launch order and returns how many warps were dispatched.
  uint32_t step(const WarpMask& active_warps, uint32_t* wids, cta_warp_record_t* recs);

  // Notify that a warp has exited; frees its lmem slot when all warps of the CTA are done.
  void warp_done(uint32_t wid);

  // True while a CTA is being dispatched or waits in the launch lane.
  bool running() const {
    return has_cta_ || (bus_in.size() != 0);
  }

  // Not running, no warp retirement or CTA completion left to register, and
  // the idle ready last sent to the KMU is the one it reads now: step() would
  // leave every piece of state as it is and send nothing.
  bool settled() const;

  // Warp slots whose register sets fit: num_regs is VX_DCR_KMU_NUM_REGS
  // (the x registers a warp uses, 0 for every register); warps interleave
  // across the operand collectors, so each collector holds GPR_ROWS / R of them.
  uint32_t fitting_warps(uint32_t num_regs) const;

  // A warp's register set for VX_DCR_KMU_NUM_REGS: 0, or a count above every
  // register, is every register (the KMU saturates it); a set takes whole
  // units of GPR_ALIGN registers.
  static uint32_t set_regs(uint32_t num_regs);

  // The running kernel's set: with fewer rows than a full set per warp, the
  // registers a warp may name.
  uint32_t cur_set_regs() const { return set_regs(cur_num_regs_); }

  // Warp slots whose register sets fit the running kernel: the first this many.
  // wspawn activates none past them, and VX_CSR_RESIDENT_WARPS reads it.
  uint32_t resident_warps() const { return usable_warps_; }

protected:
  void on_reset();

private:
  // step()'s launch side: lands retirements, admits a launch, fires warps.
  uint32_t launch(const WarpMask &active_warps, uint32_t *wids, cta_warp_record_t *recs);

  // A free slot among the last admitted launch's usable ones.
  bool idle_slot_free() const;

  // The fitting warp slots that hold no warp.
  uint32_t free_warps(const WarpMask& active_warps) const;

  bool next_warp(bool is_init, cta_warp_record_t* out);

  // A launch of context `ctx_id` is accepted: a context other than the last
  // one's clears every slot's startup record.
  void enter_ctx(uint8_t ctx_id);

  // Usable slot count for a given per-CTA stride: floor(capacity/stride) capped
  // at NUM_WARPS (all slots when stride is 0). This is the occupancy bound that
  // replaces the byte ring's free_size — slots at index >= this never fit.
  uint32_t usable_slots(uint32_t stride) const;

  uint32_t  num_threads_;
  uint32_t  num_warps_;
  uint64_t  lmem_base_;
  uint32_t  lmem_capacity_;
  // One-shot latch so an over-capacity kernel reports once instead of per CTA.
  mutable bool lmem_overrun_reported_;
  uint32_t usable_warps_;
  // VX_DCR_KMU_NUM_REGS of the running kernel (0 = every register)
  uint32_t cur_num_regs_;

  // Fixed-stride slot allocation. Every resident CTA gets LMEM base
  // slot × stride, where stride = lmem_slot_pitch(lmem_size) is uniform
  // within a kernel. The occupancy bound floor(capacity/stride) (capped at
  // NUM_WARPS) replaces the byte ring's free_size accounting, so no wrap or
  // padding arithmetic is needed. A CTA alone in its cluster takes the lowest
  // free slot, a cluster a window from a round-robin tail pointer; a slot frees
  // when the retirement of its CTA's last warp lands.
  std::vector<uint32_t> slot_rem_warps_;  // remaining active warps; slot free when 0
  // Warp retirements on their way to the slot table: {slot, cycle it lands}.
  std::vector<std::pair<uint32_t, uint64_t>> retiring_;
  // Reverse lookup: wid → slot index
  std::vector<uint32_t> wid_to_slot_;
  uint32_t  tail_slot_;   // next cluster slot (round-robin over usable slots)
  uint32_t  win_k_;       // size of the last cluster window, 0 if it was clamped
  // The last admitted launch's usable slot count, which the idle ready tests.
  uint32_t idle_usable_;

  // This cycle's return message, and the idle ready last sent.
  bool admitted_;
  bool idle_ready_;
  bool idle_ready_sent_;
  // The last cycle's free fitting warps cover a CTA of the last admitted size.
  bool idle_warps_r_;

  // Currently-in-flight CTA (being dispatched warp-rank by warp-rank)
  bool      has_cta_;
  // the last warp has launched; the dispatcher returns to accepting next cycle
  bool      cta_done_;
  uint32_t  cur_slot_;    // slot index assigned to the current in-flight CTA
  kmu_req_t cta_;
  uint32_t  cta_size_;
  uint32_t  rank_;
  uint32_t  block_size_rem_;
  uint32_t  thread_idx_[3];
  uint64_t  lmem_addr_;

  // A CTA's rank 0 takes the first issue slice with a free warp from
  // slice_rr_ (a later cluster member, slice_rr_ itself), and its rank r
  // slice cta_slice_ + r. Several lanes need the
  // per-lane thread-index window rebuilt when the block shape changes, which
  // holds the launch for one cycle per lane.
  uint32_t  slice_rr_;
  uint32_t  cta_slice_;
  uint32_t  init_wait_;
  uint32_t  shape_step_[3];
  uint32_t  shape_dim_[3];

  // A launch's lane words follow its header in a payload beat and are held in
  // one register until the warp's record is written, the thread-index
  // pipeline's depth after the warp fires, so no header is accepted before
  // payload_free_at_; the payload beat behind a header is taken at once.
  bool payload_wait_;
  uint64_t payload_free_at_;
  uint8_t   cur_ctx_id_;
  // Which lanes of each warp slot have run the startup stub. Per LANE, not per
  // warp: the stub derives a lane's stack from its hart id, so a slot relaunched
  // with lanes it has not run before must run it again.
  std::vector<ThreadMask> warp_init_lanes_;

  // Cluster co-residency: the first CTA of a cluster reserves K consecutive
  // usable slots (pre-wrapping the tail to 0 if the window would overrun the
  // usable range), so members occupy consecutive slots — member r at LMEM base
  // issuer_base + r × stride, exactly what multicast resolves. The following
  // K-1 members (KMU clears is_first_of_cluster) take tail slots in order.

  friend class SimObject<CtaDispatcher>;
};

} // namespace vortex
