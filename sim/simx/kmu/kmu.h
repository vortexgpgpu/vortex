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

#include "VX_types.h"
#include "types.h"
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace vortex {

struct kmu_req_t {
  uint64_t PC;
  uint64_t entry;
  uint64_t param;
  uint32_t cta_id;
  uint32_t block_idx[3];
  uint32_t block_dim[3];
  uint32_t grid_dim[3];
  uint32_t lmem_size;
  uint32_t slot_limit; // Additional occupancy bound, zero for unrestricted launches.
  bool align_slice_zero;
  uint32_t block_size;
  uint32_t warp_step[3];
  uint32_t cluster_dim[3];
  bool     is_first_of_cluster;
  // Launch identity: bumped on every start(), so consecutive launches of the
  // same kernel are still distinct contexts.
  uint8_t  ctx_id;
  // A launch that supplies its lanes' launch words: each lane of its one warp
  // starts with its word in place of a computed thread index. The header sets
  // has_lane_payload and is followed by a payload beat, a message of its own
  // with payload_beat set, which carries the words.
  bool has_lane_payload;
  bool payload_beat;
  std::array<uint32_t, VX_CFG_NUM_THREADS> lane_payload;
};

// A launch lane's return message from the core's dispatcher, sent when either
// field changes: `admitted` marks the admission of a launch the lane carried,
// and `idle_ready` is the dispatcher's ready while no launch is presented to
// it, whether it would admit a CTA alone in its cluster now.
struct kmu_credit_t {
  bool admitted;
  bool idle_ready;
};

// Kernel Management Unit. Holds the in-flight kernel descriptor, walks the
// grid, and pushes one CTA per cycle onto a ready core's launch lane.
class Kmu : public SimObject<Kmu> {
public:
  // Per-core launch lanes. Each lane is bound to a registered boundary stage
  // feeding the core dispatcher's endpoint; readiness is the lane's local
  // full() view — the KMU never reads a consumer's state.
  SimPortOutArray<kmu_req_t> bus_out;

  // Per-core returns from the dispatchers: admissions and idle readiness.
  // Dispatch is gated on the in-flight count so pacing rests on explicit slot
  // accounting, not on transport back-pressure.
  SimPortInArray<kmu_credit_t> credit_in;

  // Each core's launch buffer holds two launches it has not yet admitted: the
  // CTAs outside a grid's tail, the members of a cluster after its first, and
  // the only core's CTAs.
  static constexpr uint32_t LAUNCH_CREDITS = 2;

#ifdef VX_CFG_EXT_RASTER_ENABLE
  // Per-cluster draw kicks: a grid-less start sends its context to every
  // raster engine.
  std::vector<SimEventLink<FrameKick>> kick_out;
#endif

  Kmu(const SimContext& ctx, const char* name, uint32_t num_cores, uint32_t num_clusters);

  void dcr_write(uint32_t addr, uint32_t value);

  // Called by ProcessorImpl::run() to arm a kernel launch (host context,
  // between cycles).
  void start();

  // True while CTAs remain to be issued.
  bool running() const { return running_ || pending_links_ != 0; }

  // A grid-less launch is a delegated draw launch: the KMU walks no CTAs and
  // kicks the raster engines instead.
  bool launch_delegated() const {
    return !(grid_dim_[0] && grid_dim_[1] && grid_dim_[2]);
  }

  // The armed launch's kernel entry and grid/block, for the per-launch log.
  uint64_t entry() const { return entry_; }
  uint32_t grid_dim(uint32_t i) const { return grid_dim_[i]; }
  uint32_t block_dim(uint32_t i) const { return block_dim_[i]; }

protected:
  void on_reset();
  void on_tick();
  // CTAs remain and a lane can take one now or once a slot frees next cycle;
  // a credit or a lane pop wakes it otherwise.
  bool busy() const { return running() && !blocked_; }

private:
  // Fill *req with the next CTA for `core_id`; false when the grid is
  // exhausted. The caller steers: a locked cluster's members all target the
  // owning core.
  bool next_cta(kmu_req_t* req, uint32_t core_id);

  // A CTA on its way down the fan-out tree; `eop` marks a cluster's last
  // member, which ends the message every router holds its choice for.
  struct beat_t {
    kmu_req_t req;
    bool eop;
    bool tail;
  };

  // One router of the fan-out tree: its round-robin pointer, the output it
  // holds while a message (a cluster of CTAs) passes, and each output's
  // credits for the weighted round-robin.
  struct router_t {
    uint32_t rr;
    bool locked;
    uint32_t lock_sel;
    std::vector<uint32_t> credit;
    std::vector<bool> idle_ready;
    bool ready = false;
    bool tail = true;
  };

  void update_weights();
  void route(uint32_t lvl, uint32_t node, const std::vector<std::vector<uint32_t>> &occupancy);
  void route_masked();
  uint32_t pending_links_ = 0;
  uint32_t core_disable_[VX_DCR_KMU_CORE_DISABLE_WORDS] = {};
  bool masked_ = false;
  // The masked launch fan-out tree (device -> clusters -> sockets -> cores), with
  // the levels that have a single output left out: they pass a CTA straight
  // through. fanout_[l] is the outputs of a level-l router, span_[l] the cores
  // below each output. Every output holds LINK_DEPTH CTAs; at the last level
  // that buffer is the lane's credits, above it a link_ queue.
  static constexpr uint32_t LINK_DEPTH = 2;
  std::vector<uint32_t> fanout_;
  std::vector<uint32_t> span_;
  std::vector<std::vector<router_t>> routers_;         // [level][node]
  std::vector<std::vector<std::deque<beat_t>>> links_; // [level][node] input, level >= 1
  // Enabled cores below each output ([level][node * fanout + output]), and
  // whether a router's enabled outputs hold different numbers of them, which
  // weights its round-robin ([level][node]).
  std::vector<std::vector<uint32_t>> out_cores_;
  std::vector<std::vector<bool>> weighted_;
  uint64_t PC_;
  uint64_t entry_;
  uint64_t param_;
  uint32_t block_dim_[3];
  uint32_t grid_dim_[3];
  uint32_t lmem_size_;
  uint32_t tmem_cols_;
  uint32_t block_size_;
  uint32_t warp_step_[3];
  uint32_t cluster_dim_[3];
  bool     running_;
  bool     blocked_ = false;
  uint32_t cta_id_;
  // Round-robin pointer over launch lanes; advances past the granted core
  // when a message (cluster or standalone CTA) completes.
  uint32_t rr_ptr_;
  uint8_t  ctx_id_;
  // Nested counter: group_origin advances by cluster_dim per axis;
  // intra_offset walks within the cluster.
  uint32_t group_origin_[3];
  uint32_t intra_offset_[3];
  // Cluster ownership: a cluster's members are reserved for whichever core took
  // its first CTA, so they cannot be distributed apart.
  bool     cluster_locked_;
  uint32_t cluster_core_;
  // CTAs sent but not yet admitted by each core's dispatcher.
  std::vector<uint32_t> inflight_;
  // Each dispatcher's last reported idle ready. A message of the grid's tail
  // binds only to a core that reported it can start a CTA now (late binding).
  std::vector<bool> idle_ready_;
  // The tail: the last CTAs of a grid, as many as the device has warp slots.
  // Earlier ones fill the lanes by room: while CTAs remain for any core that
  // frees a slot, binding early costs nothing.
  uint32_t tail_ctas_;
  // Whether the CTA presented in the last cycle was in the tail: steering
  // decides late binding one cycle behind the CTA it sends.
  bool tail_seen_;

  friend class SimObject<Kmu>;
};

} // namespace vortex
