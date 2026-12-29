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

#include "cta_dispatcher.h"
#include "core.h"
#include <VX_config.h>
#include <VX_types.h>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <lmem_slot.h>

using namespace vortex;

// The thread-index pipeline's depth: a warp's lane record is written this many
// cycles after the warp fires.
static constexpr uint32_t kTidStep = (VX_CFG_NUM_THREADS > 8) ? 1 : 2;
static constexpr uint32_t kTidStages = (VX_CFG_NUM_THREADS - 1 + kTidStep - 1) / kTidStep;

CtaDispatcher::CtaDispatcher(const SimContext &ctx, const char *name, Core *core)
    : SimObject<CtaDispatcher>(ctx, name)
    , bus_in(core, 1)
    , credit_out(core)
    , num_threads_(VX_CFG_NUM_THREADS)
    , num_warps_(VX_CFG_NUM_WARPS)
    , lmem_base_(VX_MEM_LMEM_BASE_ADDR)
    , lmem_capacity_(VX_CFG_LMEM_SIZE)
    , lmem_overrun_reported_(false)
    , usable_warps_(num_warps_)
    , cur_num_regs_(0)
    , slot_rem_warps_(num_warps_, 0)
    , wid_to_slot_(num_warps_, num_warps_) // num_warps_ = invalid/unassigned
    , tail_slot_(0)
    , win_k_(0)
    , idle_usable_(VX_CFG_NUM_WARPS)
    , admitted_(false)
    , idle_ready_(true)
    , idle_ready_sent_(true)
    , idle_warps_r_(true)
    , has_cta_(false)
    , cta_done_(false)
    , cur_slot_(0)
    , cta_size_(0)
    , rank_(0)
    , block_size_rem_(0)
    , lmem_addr_(0)
    , slice_rr_(0)
    , cta_slice_(0)
    , init_wait_(0)
    , payload_wait_(false)
    , payload_free_at_(0)
    , cur_ctx_id_(0)
    , warp_init_lanes_(num_warps_) {
  thread_idx_[0] = thread_idx_[1] = thread_idx_[2] = 0;
  for (uint32_t i = 0; i < 3; ++i) {
    shape_step_[i] = 0;
    shape_dim_[i]  = 0;
  }
  for (auto& lanes : warp_init_lanes_) {
    lanes.resize(num_threads_);
  }
}

CtaDispatcher::~CtaDispatcher() {}

void CtaDispatcher::on_reset() {
  has_cta_    = false;
  cta_done_   = false;
  init_wait_  = 0;
  retiring_.clear();
  for (uint32_t i = 0; i < num_warps_; ++i) {
    slot_rem_warps_[i] = 0;
    wid_to_slot_[i]    = num_warps_;  // invalid
  }
  payload_wait_ = false;
  payload_free_at_ = 0;
  // every slot fits until a launch names its register count
  usable_warps_ = num_warps_;
  cur_num_regs_ = 0;
  // Idle with every slot free, as the KMU assumes after its own reset.
  admitted_ = false;
  idle_ready_ = true;
  idle_ready_sent_ = true;
  idle_warps_r_ = true;
  // slice_rr_ and the cluster window pointer are device state: a device reset
  // clears them, as the RTL reset clears its tail and window registers, and a
  // launch keeps them.
  if (!SimPlatform::instance().launch_resetting()) {
    tail_slot_ = 0;
    win_k_ = 0;
    slice_rr_ = 0;
    idle_usable_ = num_warps_;
  }
  // The cached block shape is device state, like warp_init_lanes_.
  // warp_init_lanes_ and cur_ctx_id_ are excluded:
  // which lanes of a slot have already run the startup is keyed on the context,
  // and a launch is not a device reset. Clearing them here would make the
  // context check dead and re-run the startup on every launch, including one
  // that dispatches no CTAs of its own. A context change in step() remains the
  // only invalidator, and all are initialized at construction.
}

uint32_t CtaDispatcher::usable_slots(uint32_t stride) const {
  if (stride == 0) {
    return num_warps_;
  }
  uint32_t fit = uint32_t(lmem_capacity_ / stride);
  if (fit > num_warps_) {
    fit = num_warps_;
  }
  if (fit == 0) {
    // The CTA does not fit. One slot is still granted so the launch makes
    // forward progress, but it will write past that slot, and a silent
    // overrun surfaces later as unattributable data corruption.
    if (!lmem_overrun_reported_) {
      lmem_overrun_reported_ = true;
      std::cerr << "Warning: CTA shared-memory footprint " << stride
                << " bytes exceeds the " << lmem_capacity_
                << "-byte capacity; the CTA is admitted anyway and will "
                   "overrun its slot." << std::endl;
    }
    fit = 1;
  }
  return fit;
}

// rows of a warp that runs with every register
static constexpr uint32_t GPR_SET_REGS = MAX_NUM_REGS;

// A warp's set is allocated in units of GPR_ALIGN registers: a whole row of
// every register bank, and at least a register group of 4 (VX_gpu_pkg).
static constexpr uint32_t GPR_ALIGN = (VX_CFG_NUM_GPR_BANKS > 4) ? VX_CFG_NUM_GPR_BANKS : 4;

static_assert(VX_CFG_GPR_ROWS >= GPR_SET_REGS && VX_CFG_GPR_ROWS % GPR_ALIGN == 0 && GPR_SET_REGS % GPR_ALIGN == 0, "invalid VX_CFG_GPR_ROWS");

uint32_t CtaDispatcher::set_regs(uint32_t num_regs) {
  if (num_regs == 0 || num_regs > GPR_SET_REGS) {
    return GPR_SET_REGS;
  }
  return (num_regs + GPR_ALIGN - 1) / GPR_ALIGN * GPR_ALIGN;
}

uint32_t CtaDispatcher::fitting_warps(uint32_t num_regs) const {
  uint32_t fit = (VX_CFG_GPR_ROWS / set_regs(num_regs)) * (VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS);
  if (fit > num_warps_) {
    fit = num_warps_;
  }
  return fit;
}

uint32_t CtaDispatcher::step(const WarpMask& active_warps, uint32_t* wids, cta_warp_record_t* recs) {
  admitted_ = false;
  uint32_t count = this->launch(active_warps, wids, recs);
  if (admitted_ || idle_ready_ != idle_ready_sent_) {
    credit_out.send(kmu_credit_t{admitted_, idle_ready_}, 0);
    idle_ready_sent_ = idle_ready_;
  }
  return count;
}

bool CtaDispatcher::settled() const {
  if (this->running() || !retiring_.empty() || cta_done_ || payload_wait_
   || SimPlatform::instance().cycles() < payload_free_at_) {
    return false;
  }
  // The KMU binds a tail CTA by the idle ready, which the RTL derives from
  // registers every cycle: a core that stopped stepping while a retirement
  // write or the TID pipe drain held its last report low would leave the KMU
  // waiting on that stale low, and the tail CTA would never launch.
  // The registered warp count settles a cycle after the last warp exits.
  return idle_warps_r_ && (this->idle_slot_free() == idle_ready_sent_);
}

uint32_t CtaDispatcher::free_warps(const WarpMask& active_warps) const {
  uint32_t count = 0;
  for (uint32_t wid = 0; wid < usable_warps_; ++wid) {
    count += active_warps.test(wid) ? 0 : 1;
  }
  return count;
}

bool CtaDispatcher::idle_slot_free() const {
  for (uint32_t i = 0; i < idle_usable_; ++i) {
    if (slot_rem_warps_[i] == 0) {
      return true;
    }
  }
  return false;
}

uint32_t CtaDispatcher::launch(const WarpMask &active_warps, uint32_t *wids, cta_warp_record_t *recs) {
  // A retirement is registered, reads its slot's count from the table and
  // writes it back: it updates the slot in its fourth cycle, and the write
  // holds admission off for that cycle.
  uint64_t now = SimPlatform::instance().cycles();
  bool retire_write = false;
  for (size_t i = 0; i < retiring_.size();) {
    if (retiring_[i].second > now) {
      ++i;
      continue;
    }
    assert(slot_rem_warps_[retiring_[i].first] > 0);
    --slot_rem_warps_[retiring_[i].first];
    retire_write |= (retiring_[i].second == now);
    retiring_.erase(retiring_.begin() + i);
  }

  // The ready the launch routers sample while no launch is presented: a CTA
  // alone in its cluster would be admitted now, and started: a free slot and a
  // free fitting warp for each warp of a CTA sized as the last admitted one.
  // The RTL registers the warp count, so it reads last cycle's active set
  // (which holds the warps picked the cycle before) against last cycle's size.
  idle_ready_ = !cta_done_ && !has_cta_ && !retire_write && now >= payload_free_at_ && bus_in.empty() && this->idle_slot_free()
             && idle_warps_r_;
  idle_warps_r_ = this->free_warps(active_warps) >= cta_size_;

  if (cta_done_) {
    cta_done_ = false;
    has_cta_  = false;
    return 0;
  }
  if (!has_cta_) {
    // The KMU pushes CTAs down a registered, credit-gated launch lane; the
    // endpoint holds the one CTA committed to this core. It is popped only on
    // admission — an unadmitted CTA keeps the lane's credit, so the KMU
    // cannot over-commit work to a busy core.
    // No header is taken while a payload warp's words are still on their way
    // to its record (every header: the RTL does not decode its kind for this).
    if (bus_in.empty() || retire_write || now < payload_free_at_)
      return 0;
    const kmu_req_t& next = bus_in.peek();
    assert(!next.payload_beat);

    // Fixed-stride admission. Round the per-CTA LMEM size up to the slot
    // alignment — this uniform stride is the slot pitch. Multicast resolves
    // receiver destinations as `issuer_base + r * stride` and the LMEM model
    // is block-addressed (byteen-masked), so a non-aligned stride would
    // truncate the destination; the descriptor handler rounds its stride the
    // same way to stay consistent.
    uint32_t stride = lmem_slot_pitch(next.lmem_size);
    uint32_t max_slots = usable_slots(stride);
    if (next.slot_limit != 0) {
      max_slots = std::min(max_slots, next.slot_limit);
    }
    uint32_t k = next.cluster_dim[0]
               * next.cluster_dim[1]
               * next.cluster_dim[2];

    // A CTA's warps, and its cluster's CTAs' together, are resident at once, so
    // they must fit the register file: the runtime refuses a larger launch, and
    // the dispatcher never places a warp past the fit, where its registers
    // would overlap another warp's (the RTL asserts the same).
    // A new register layout (the set, and with it the fit) takes effect only
    // on a drained core (the command processor drains the GPU between
    // launches): a warp of the previous kernel still running would keep
    // registers the new layout gives away. The core checks that no
    // instruction is in flight when the set changes.
    VX_ASSERT(set_regs(next.num_regs) == set_regs(cur_num_regs_) || active_warps.none(),
              "the register set changed from " << set_regs(cur_num_regs_) << " to " << set_regs(next.num_regs)
                                               << " registers with a warp active");
    cur_num_regs_ = next.num_regs;
    usable_warps_ = fitting_warps(next.num_regs);
    {
      uint32_t cta_warps = (next.block_size + num_threads_ - 1) / num_threads_;
      uint64_t launch_warps = uint64_t(cta_warps) * std::max<uint32_t>(k, 1);
      if (launch_warps > usable_warps_) {
        std::cerr << "Error: a launch of " << launch_warps << " warps (CTA of "
                  << cta_warps << ", cluster of " << k << ") at "
                  << set_regs(next.num_regs)
                  << " registers exceeds the " << usable_warps_
                  << " warps the register file holds" << std::endl;
        std::abort();
      }
    }
    uint32_t k_full = k;
    bool is_single = (k <= 1);
    uint32_t base = 0;
    if (is_single) {
      // A CTA alone in its cluster takes the lowest free usable slot.
      while (base < max_slots && slot_rem_warps_[base] != 0) {
        ++base;
      }
      if (base == max_slots) {
        return 0;
      }
    } else {
      // Round-robin cluster windows over the usable range. Normalize the tail
      // in case a kernel transition shrank the usable count.
      if (tail_slot_ >= max_slots) {
        tail_slot_ = 0;
      }
      base = tail_slot_;
      if (next.is_first_of_cluster) {
        // Cluster start: reserve K consecutive usable slots. Pre-wrap to 0 if
        // the window would overrun the usable range so the cluster stays
        // contiguous (members must occupy consecutive slots for multicast). All
        // K must be free up front so the following members never stall
        // mid-cluster. The pointer is a multiple of the last window's size;
        // a window of another size, or after a clamped one, restarts at 0.
        if (base + k > max_slots || k != win_k_) {
          base = 0;
        }
        if (k > max_slots) {
          k = max_slots;  // cluster larger than co-residency: clamp (degenerate)
        }
        for (uint32_t i = 0; i < k; ++i) {
          if (slot_rem_warps_[base + i] != 0) {
            return 0;  // window not free yet — wait
          }
        }
      } else if (slot_rem_warps_[base] != 0) {
        // A following member's slot was reserved by the first-of-cluster window
        // above and is guaranteed free.
        return 0;
      }
    }
    // A member's cluster rank is its slot modulo the cluster size, and slot 0
    // is the only one granted beyond the kernel's capacity.
    VX_ASSERT(is_single || !next.is_first_of_cluster || (base % k) == 0,
             "cluster window at slot " << base << " is not aligned to its size " << k);
    VX_ASSERT(base == 0 || stride == 0 || (uint64_t(base) + 1) * stride <= lmem_capacity_,
             "slot " << base << " is outside the capacity for a " << stride << "-byte CTA");

    // A new launch is a new context: every slot owes the startup again. Keyed on
    // the launch id, not the PC, so relaunching the same kernel still re-inits.
    enter_ctx(next.ctx_id);

    // Accept the CTA into its slot; the pop frees the lane and the admission
    // is reported back to the launch source's accounting.
    cta_ = next;
    bus_in.pop();
    // the lane's buffer offers the freed entry to the KMU next cycle
    admitted_ = true;
    idle_usable_ = max_slots;

    cta_size_       = (cta_.block_size + num_threads_ - 1) / num_threads_;
    rank_           = 0;
    block_size_rem_ = cta_.block_size;
    thread_idx_[0] = thread_idx_[1] = thread_idx_[2] = 0;

    cur_slot_  = base;
    lmem_addr_ = lmem_base_ + uint64_t(base) * stride;
    slot_rem_warps_[base] = cta_size_;
    if (!is_single) {
      tail_slot_ = (base + 1) % max_slots;
      if (cta_.is_first_of_cluster) {
        win_k_ = (k_full > max_slots) ? 0 : k_full;
      }
    }

    has_cta_ = true;

    // The accept moves the dispatcher to its launch state; a launch with lane
    // words first waits for its payload beat.
    init_wait_ = 1;
    payload_wait_ = cta_.has_lane_payload;

    // A launch that supplies its lane words needs no thread-index window.
    if (VX_CFG_FETCH_WIDTH > 1 && !cta_.has_lane_payload) {
      bool same_shape = true;
      for (uint32_t d = 0; d < 3; ++d) {
        same_shape = same_shape && (shape_step_[d] == cta_.warp_step[d])
                                && (shape_dim_[d] == cta_.block_dim[d]);
      }
      if (!same_shape) {
        for (uint32_t d = 0; d < 3; ++d) {
          shape_step_[d] = cta_.warp_step[d];
          shape_dim_[d]  = cta_.block_dim[d];
        }
        init_wait_ += VX_CFG_FETCH_WIDTH;
      }
    }
  }

  // The payload beat, the next message on the lane, is taken as it arrives,
  // and the warp is selected in the same cycle: it launches in the next, as a
  // launch without lane words launches the cycle after its header.
  if (payload_wait_) {
    if (bus_in.empty()) {
      if (init_wait_ != 0) {
        --init_wait_;
      }
      return 0;
    }
    const kmu_req_t &beat = bus_in.peek();
    assert(beat.payload_beat);
    cta_.lane_payload = beat.lane_payload;
    bus_in.pop();
    payload_wait_ = false;
  }

  if (init_wait_ != 0) {
    --init_wait_;
    return 0;
  }

  // Warp rank r of a CTA runs on issue slice (s0 + r) % ISSUE_WIDTH, s0 the
  // slice of its rank 0, so a WGMMA warpgroup's warps sit on distinct slices.
  // Rank 0 takes the first slice with a free warp, round-robin from
  // slice_rr_, or waits for slice_rr_ itself in a cluster's later member, so
  // a cluster's warps take consecutive slices; each later rank waits for its
  // own slice. Ranks launch in order, at most one per lane per cycle, each on
  // its slice's lowest free warp. active_warps also holds the warps picked
  // last cycle, so none is offered twice, and a slot freed by an earlier warp
  // of this CTA is free for its later ranks.
  auto slice_free_wid = [&](uint32_t slice) -> int {
    for (uint32_t wid = slice; wid < usable_warps_; wid += VX_CFG_ISSUE_WIDTH) {
      if (!active_warps.test(wid)) {
        return int(wid);
      }
    }
    return -1;
  };
  bool first_launch = (rank_ == 0);
  bool cluster_follower = !cta_.is_first_of_cluster
                       && (cta_.cluster_dim[0] * cta_.cluster_dim[1] * cta_.cluster_dim[2]) > 1;
  uint32_t run_slice = (cta_slice_ + rank_) % VX_CFG_ISSUE_WIDTH;
  if (first_launch && cluster_follower) {
    run_slice = slice_rr_;
  } else if (first_launch) {
    for (uint32_t o = 0; o < VX_CFG_ISSUE_WIDTH; ++o) {
      uint32_t slice = (slice_rr_ + o) % VX_CFG_ISSUE_WIDTH;
      if (slice_free_wid(slice) >= 0) {
        run_slice = slice;
        break;
      }
    }
  }
  uint32_t count = 0;
  for (uint32_t o = 0; o < VX_CFG_FETCH_WIDTH && !cta_done_; ++o) {
    int free_wid = slice_free_wid((run_slice + o) % VX_CFG_ISSUE_WIDTH);
    if (free_wid < 0) {
      break;
    }
    // Skip the startup only if every lane this launch activates has already run it.
    uint32_t active = (block_size_rem_ >= num_threads_) ? num_threads_ : block_size_rem_;
    auto& inited = warp_init_lanes_[free_wid];
    bool needs_init = false;
    for (uint32_t t = 0; t < active; ++t) {
      if (!inited.test(t)) {
        needs_init = true;
        break;
      }
    }
    if (!next_warp(needs_init, &recs[count])) {
      break;
    }
    for (uint32_t t = 0; t < active; ++t) {
      inited.set(t);
    }
    wid_to_slot_[free_wid] = cur_slot_;
    wids[count] = uint32_t(free_wid);
    ++count;
  }
  // The next CTA's rank 0 looks first past this CTA's last rank.
  if (first_launch && count != 0) {
    cta_slice_ = run_slice;
    slice_rr_  = (run_slice + cta_size_) % VX_CFG_ISSUE_WIDTH;
  }
  if (count != 0 && cta_.has_lane_payload) {
    payload_free_at_ = now + kTidStages + 1;
  }
  return count;
}

void CtaDispatcher::warp_done(uint32_t wid) {
  uint32_t slot = wid_to_slot_[wid];
  if (slot >= num_warps_) return;  // not a CTA-dispatcher warp
  wid_to_slot_[wid] = num_warps_;  // clear assignment
  // When the last warp of a CTA exits, its slot (and the LMEM region at
  // slot × stride) frees for reuse as the retirement lands — no in-order reclaim.
  retiring_.emplace_back(slot, SimPlatform::instance().cycles() + 3);
}

void CtaDispatcher::enter_ctx(uint8_t ctx_id) {
  // Each accepted launch's context is compared with the last one; a change
  // clears every slot's startup record.
  if (ctx_id != cur_ctx_id_) {
    cur_ctx_id_ = ctx_id;
    for (uint32_t i = 0; i < num_warps_; ++i) {
      warp_init_lanes_[i].reset();
    }
  }
}

bool CtaDispatcher::next_warp(bool do_init, cta_warp_record_t* out) {
  if (!has_cta_ || cta_done_) return false;

  out->do_init  = do_init;
  out->PC       = Word(cta_.PC);
  out->entry    = Word(cta_.entry);
  out->mscratch = Word(cta_.param);
  out->param    = cta_.param;
  out->cta_id   = cur_slot_;
  out->cta_rank = rank_;
  out->cta_size = cta_size_;

  out->thread_idx[0] = thread_idx_[0];
  out->thread_idx[1] = thread_idx_[1];
  out->thread_idx[2] = thread_idx_[2];

  out->block_idx[0] = cta_.block_idx[0];
  out->block_idx[1] = cta_.block_idx[1];
  out->block_idx[2] = cta_.block_idx[2];

  out->block_dim[0] = cta_.block_dim[0];
  out->block_dim[1] = cta_.block_dim[1];
  out->block_dim[2] = cta_.block_dim[2];

  out->grid_dim[0] = cta_.grid_dim[0];
  out->grid_dim[1] = cta_.grid_dim[1];
  out->grid_dim[2] = cta_.grid_dim[2];

  out->lmem_addr = lmem_addr_;
  out->cluster_size = cta_.cluster_dim[0] * cta_.cluster_dim[1] * cta_.cluster_dim[2];

  out->has_lane_payload = cta_.has_lane_payload;
  if (cta_.has_lane_payload) {
    out->lane_launch = cta_.lane_payload;
  }

  // Thread mask: full warp or partial last warp.
  // The record is reused across launches, so clear the lanes of the last one.
  out->tmask.resize(num_threads_);
  out->tmask.reset();
  uint32_t active = (block_size_rem_ >= num_threads_) ? num_threads_ : block_size_rem_;
  for (uint32_t t = 0; t < active; ++t) {
    out->tmask.set(t);
  }

  // advance thread_idx with 3-D carry propagation (additive delta + carry)
  uint32_t next_x = thread_idx_[0] + cta_.warp_step[0];
  bool wrap_x = (next_x >= cta_.block_dim[0]);
  thread_idx_[0] = wrap_x ? (next_x - cta_.block_dim[0]) : next_x;

  uint32_t next_y = thread_idx_[1] + cta_.warp_step[1] + (wrap_x ? 1 : 0);
  bool wrap_y = (next_y >= cta_.block_dim[1]);
  thread_idx_[1] = wrap_y ? (next_y - cta_.block_dim[1]) : next_y;

  thread_idx_[2] = thread_idx_[2] + cta_.warp_step[2] + (wrap_y ? 1 : 0);

  block_size_rem_ -= (block_size_rem_ >= num_threads_) ? num_threads_ : block_size_rem_;

  ++rank_;
  if (rank_ >= cta_size_) {
    cta_done_ = true;
  }

  return true;
}
