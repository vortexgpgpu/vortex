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

#include "kmu.h"
#include <cassert>
#include <cstdlib>
#include <iostream>

using namespace vortex;

Kmu::Kmu(const SimContext &ctx, const char *name, uint32_t num_cores, uint32_t num_clusters)
    : SimObject<Kmu>(ctx, name)
    , bus_out(this, num_cores)
    , credit_in(this, num_cores, 2)
#ifdef VX_CFG_EXT_RASTER_ENABLE
    , kick_out(num_clusters, SimEventLink<FrameKick>(this))
#endif
    , PC_(0)
    , entry_(0)
    , param_(0)
    , lmem_size_(0)
    , tmem_cols_(0)
    , block_size_(0)
    , running_(false)
    , cta_id_(0)
    , rr_ptr_(0)
    , ctx_id_(0)
    , cluster_locked_(false)
    , cluster_core_(0)
    , inflight_(num_cores, 0)
    , idle_ready_(num_cores, true)
    , tail_ctas_(num_cores * VX_CFG_NUM_WARPS)
    , tail_seen_(true) {
#ifdef VX_CFG_KMU_CORE_MASK_ENABLE
  for (uint32_t n : {num_clusters, uint32_t(NUM_SOCKETS), uint32_t(VX_CFG_SOCKET_SIZE)}) {
    if (n > 1) {
      fanout_.push_back(n);
    }
  }
  if (fanout_.empty()) {
    fanout_.push_back(1);
  }
  uint32_t nodes = 1;
  span_.resize(fanout_.size());
  routers_.resize(fanout_.size());
  links_.resize(fanout_.size());
  for (uint32_t l = 0; l < fanout_.size(); ++l) {
    routers_[l].assign(nodes, router_t{0, false, 0, std::vector<uint32_t>(fanout_[l], 0), std::vector<bool>(fanout_[l], false)});
    if (l != 0) {
      links_[l].resize(nodes);
    }
    nodes *= fanout_[l];
  }
  for (uint32_t l = 0, below = nodes; l < fanout_.size(); ++l) {
    below /= fanout_[l];
    span_[l] = below;
  }
  this->update_weights();
#endif
  block_dim_[0]    = block_dim_[1]    = block_dim_[2]    = 1;
  grid_dim_[0]     = grid_dim_[1]     = grid_dim_[2]     = 1;
  cluster_dim_[0]  = cluster_dim_[1]  = cluster_dim_[2]  = 1;
  warp_step_[0]    = warp_step_[1]    = warp_step_[2]    = 1;
  group_origin_[0] = group_origin_[1] = group_origin_[2] = 0;
  intra_offset_[0] = intra_offset_[1] = intra_offset_[2] = 0;
#ifndef VX_CFG_EXT_RASTER_ENABLE
  __unused(num_clusters);
#endif
}

void Kmu::on_reset() {
  // Reset only the per-run progression state. The kernel descriptor (PC,
  // param, dims, block_size, lmem_size, warp_step, cluster_dim) is set
  // by dcr_write() before run() and must persist across
  // SimPlatform::on_reset().
  // ctx_id_ is excluded: it is what distinguishes one launch from the next, so
  // re-zeroing it here would pin it to the same value on every launch and
  // destroy the distinction. It is free-running from device reset, and
  // zero-initialized at construction.
  running_         = false;
  blocked_         = false;
  cta_id_          = 0;
  rr_ptr_          = 0;
  pending_links_ = 0;
  // Consecutive masked launches retain the tree's arbitration state.
  const bool device_reset = !SimPlatform::instance().launch_resetting();
  for (auto &level : routers_) {
    for (auto &router : level) {
      router.locked = false;
      router.tail = true;
      router.ready = false;
      std::fill(router.idle_ready.begin(), router.idle_ready.end(), false);
      if (device_reset) {
        router.rr = 0;
        std::fill(router.credit.begin(), router.credit.end(), 0);
      }
    }
  }
  for (auto &level : links_) {
    for (auto &link : level) {
      link.clear();
    }
  }

  cluster_locked_  = false;
  cluster_core_    = 0;
  group_origin_[0] = group_origin_[1] = group_origin_[2] = 0;
  intra_offset_[0] = intra_offset_[1] = intra_offset_[2] = 0;
  inflight_.assign(inflight_.size(), 0);
  idle_ready_.assign(idle_ready_.size(), true);
  tail_seen_ = true;
}

void Kmu::dcr_write(uint32_t addr, uint32_t value) {
  switch (addr) {
  case VX_DCR_KMU_STARTUP_ADDR0: PC_    = (PC_    & ~uint64_t(0xFFFFFFFF)) | value; break;
  case VX_DCR_KMU_STARTUP_ADDR1: PC_    = (PC_    &  uint64_t(0xFFFFFFFF)) | (uint64_t(value) << 32); break;
  case VX_DCR_KMU_KERNEL_ENTRY0: entry_ = (entry_ & ~uint64_t(0xFFFFFFFF)) | value; break;
  case VX_DCR_KMU_KERNEL_ENTRY1: entry_ = (entry_ &  uint64_t(0xFFFFFFFF)) | (uint64_t(value) << 32); break;
  case VX_DCR_KMU_STARTUP_ARG0:  param_ = (param_ & ~uint64_t(0xFFFFFFFF)) | value; break;
  case VX_DCR_KMU_STARTUP_ARG1:  param_ = (param_ &  uint64_t(0xFFFFFFFF)) | (uint64_t(value) << 32); break;
  case VX_DCR_KMU_BLOCK_DIM_X:   block_dim_[0] = value; break;
  case VX_DCR_KMU_BLOCK_DIM_Y:   block_dim_[1] = value; break;
  case VX_DCR_KMU_BLOCK_DIM_Z:   block_dim_[2] = value; break;
  case VX_DCR_KMU_GRID_DIM_X:    grid_dim_[0]  = value; break;
  case VX_DCR_KMU_GRID_DIM_Y:    grid_dim_[1]  = value; break;
  case VX_DCR_KMU_GRID_DIM_Z:    grid_dim_[2]  = value; break;
  case VX_DCR_KMU_LMEM_SIZE:     lmem_size_    = value; break;
  case VX_DCR_KMU_TMEM_COLS:
    tmem_cols_ = value;
    break;
  case VX_DCR_KMU_BLOCK_SIZE:    block_size_   = value; break;
  case VX_DCR_KMU_WARP_STEP_X:   warp_step_[0] = value; break;
  case VX_DCR_KMU_WARP_STEP_Y:   warp_step_[1] = value; break;
  case VX_DCR_KMU_WARP_STEP_Z:   warp_step_[2] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_X: cluster_dim_[0] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_Y: cluster_dim_[1] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_Z: cluster_dim_[2] = value; break;
  default:
#ifdef VX_CFG_KMU_CORE_MASK_ENABLE
    if (addr >= VX_DCR_KMU_CORE_DISABLE0 && addr < VX_DCR_KMU_CORE_DISABLE0 + VX_DCR_KMU_CORE_DISABLE_WORDS) {
      const uint32_t word = addr - VX_DCR_KMU_CORE_DISABLE0;
      const uint32_t first_core = 32 * word;
      if (first_core < inflight_.size()) {
        const uint32_t bits = std::min<uint32_t>(32, inflight_.size() - first_core);
        const uint32_t mask = ~uint32_t(0) >> (32 - bits);
        core_disable_[word] = value & mask;
        this->update_weights();
      }
    }
#endif
    break;
  }
}

void Kmu::start() {
  running_ = (block_size_ > 0)
           && (grid_dim_[0] > 0)
           && (grid_dim_[1] > 0)
           && (grid_dim_[2] > 0)
           && (cluster_dim_[0] > 0)
           && (cluster_dim_[1] > 0)
           && (cluster_dim_[2] > 0);
  ctx_id_ += 1;
  cluster_locked_ = false;
#ifdef VX_CFG_EXT_RASTER_ENABLE
  if (this->launch_delegated()) {
    for (auto& kick : kick_out) {
      kick.send({ctx_id_, PC_});
    }
  }
#endif
  if (running_) {
    cta_id_          = 0;
    group_origin_[0] = group_origin_[1] = group_origin_[2] = 0;
    intra_offset_[0] = intra_offset_[1] = intra_offset_[2] = 0;
    blocked_ = false;
    this->tick_wake();
  }
}

// The RTL registers the counts at each router, a cycle or more after the DCR
// write; a mask write precedes the launch it applies to by far more, so taking
// them at the write is not observable.
void Kmu::update_weights() {
  bool masked = false;
  for (uint32_t word : core_disable_) {
    masked |= (word != 0);
  }
  // The flat scheduler has no corresponding tree state to carry into the
  // first masked launch. The RTL starts a new arbitration window there too.
  const bool activating = masked && !masked_;
  masked_ = masked;

  out_cores_.resize(fanout_.size());
  weighted_.resize(fanout_.size());
  for (uint32_t l = 0; l < fanout_.size(); ++l) {
    const uint32_t n = fanout_[l];
    std::vector<uint32_t> prev = out_cores_[l];
    prev.resize(routers_[l].size() * n, 0);
    out_cores_[l].assign(routers_[l].size() * n, 0);
    weighted_[l].assign(routers_[l].size(), false);
    for (uint32_t child = 0; child < out_cores_[l].size(); ++child) {
      for (uint32_t c = child * span_[l]; c < (child + 1) * span_[l]; ++c) {
        const bool disabled = (c / 32 < VX_DCR_KMU_CORE_DISABLE_WORDS) && ((core_disable_[c / 32] >> (c % 32)) & 1);
        out_cores_[l][child] += !disabled;
      }
    }
    for (uint32_t node = 0; node < routers_[l].size(); ++node) {
      const uint32_t *cores = &out_cores_[l][node * n];
      // Credits loaded for other counts would start the next launch part-way
      // into a window of the old mask.
      auto &router = routers_[l][node];
      if (activating) {
        router.rr = 0;
      }
      if (activating || !std::equal(cores, cores + n, prev.begin() + node * n)) {
        std::fill(router.credit.begin(), router.credit.end(), 0);
      }
      for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
          if (cores[i] != 0 && cores[j] != 0 && cores[i] != cores[j]) {
            weighted_[l][node] = true;
          }
        }
      }
    }
  }
}

void Kmu::route_masked() {
  // Each router moves at most one CTA a cycle. The links are registered: a
  // router sees the room a link had at the start of the cycle, and a CTA
  // pushed into a link this cycle leaves it next cycle, so the levels step
  // from the cores up.
  std::vector<std::vector<uint32_t>> occupancy(links_.size());
  for (uint32_t l = 1; l < links_.size(); ++l) {
    for (auto &link : links_[l]) {
      occupancy[l].push_back(link.size());
    }
  }
  for (uint32_t l = fanout_.size(); l-- > 0;) {
    for (uint32_t node = 0; node < routers_[l].size(); ++node) {
      this->route(l, node, occupancy);
    }
  }
}

void Kmu::route(uint32_t lvl, uint32_t node, const std::vector<std::vector<uint32_t>> &occupancy) {
  const bool last = (lvl + 1 == fanout_.size());
  const bool valid = lvl == 0 ? running_ : !links_[lvl][node].empty();
  // An output takes a new message while some core below it is unmasked; a
  // last-level output (a lane) is ready when its transport has room and its
  // core holds fewer than LAUNCH_CREDITS CTAs it has not yet admitted, a link
  // when it had room at the start of the cycle.
  const uint32_t n = fanout_[lvl];
  const uint32_t *cores = &out_cores_[lvl][node * n];
  const bool weighted = weighted_[lvl][node];
  auto &r = routers_[lvl][node];
  bool late_bind = r.tail && !r.locked;
  r.tail = !valid || (lvl == 0 ? (grid_dim_[0] * grid_dim_[1] * grid_dim_[2] - cta_id_) <= tail_ctas_
                               : links_[lvl][node].front().tail);
  auto ready = [&](uint32_t child) {
    if (last) {
      return !bus_out.at(child).full() && inflight_[child] < LAUNCH_CREDITS && (!late_bind || (inflight_[child] == 0 && idle_ready_[child]));
    }
    const auto count = occupancy[lvl + 1][child];
    return count < LINK_DEPTH && (!late_bind || (count == 0 && r.idle_ready[child % n]));
  };
  // A message's later members follow its first; a new message goes to the
  // nearest ready, enabled output from the round-robin pointer, so a core that
  // drains its work sooner takes the next cluster instead of the launch
  // waiting on a busy neighbour. Weighted, it goes to the nearest such output
  // with credit, and when none has credit left every output reloads its
  // enabled cores' worth (VX_kmu_bus_arb).
  auto scan = [&](bool need_credit) {
    for (uint32_t k = 0; k < n; ++k) {
      uint32_t o = (r.rr + k) % n;
      if (cores[o] != 0 && ready(node * n + o) && (!need_credit || r.credit[o] != 0)) {
        return o;
      }
    }
    return n;
  };
  uint32_t sel = n;
  bool reload = false;
  if (r.locked) {
    if (ready(node * n + r.lock_sel)) {
      sel = r.lock_sel;
    }
  } else {
    if (weighted) {
      sel = scan(true);
    }
    if (sel == n) {
      sel = scan(false);
      reload = true;
    }
  }
  // The parent samples ready even with an idle input. A tail may bind
  // only if the link was idle and ready on the preceding cycle.
  r.ready = sel != n;
  if (!last) {
    for (uint32_t o = 0; o < n; ++o) {
      uint32_t child = node * n + o;
      r.idle_ready[o] = occupancy[lvl + 1][child] == 0 && routers_[lvl + 1][child].ready;
    }
  }
  if (!valid || !r.ready) {
    return;
  }
  beat_t beat{};
  if (lvl == 0) {
    if (!this->next_cta(&beat.req, 0)) {
      return;
    }
    beat.eop = !cluster_locked_;
    beat.tail = r.tail;
  } else {
    --pending_links_;
    beat = links_[lvl][node].front();
    links_[lvl][node].pop_front();
  }
  uint32_t child = node * n + sel;
  if (last) {
    // the lane slice ticks after the KMU and registers the CTA into the core
    bus_out.at(child).send(beat.req, 0);
    ++inflight_[child];
  } else {
    links_[lvl + 1][child].push_back(beat);
    ++pending_links_;
  }
  if (weighted && !r.locked) {
    // A message takes one credit at its first member.
    if (reload) {
      r.credit.assign(cores, cores + n);
    }
    --r.credit[sel];
  }
  r.locked = !beat.eop;
  r.lock_sel = sel;
  if (beat.eop) {
    r.rr = (sel + 1) % n;
  }
}

void Kmu::on_tick() {
  // Collect the dispatchers' admissions and idle readiness.
  uint32_t num_cores = bus_out.size();
  for (uint32_t c = 0; c < num_cores; ++c) {
    auto& credits = credit_in.at(c);
    while (!credits.empty()) {
      auto credit = credits.pop();
      if (credit.admitted) {
        assert(inflight_[c] != 0);
        --inflight_[c];
      }
      idle_ready_[c] = credit.idle_ready;
    }
  }
  blocked_ = false;
  if (masked_) {
    route_masked();
    return;
  }
  if (!running_) {
    tail_seen_ = true;
    return;
  }
  // Steering: a locked cluster's remaining members stay with the owning core;
  // otherwise the next cluster goes to the nearest lane from the round-robin
  // pointer that can take it. One CTA per cycle: the launch bus carries a
  // single beat. A lane has room when its transport has room and the core holds
  // fewer than LAUNCH_CREDITS launches it has not yet admitted. With several
  // cores the grid's last tail_ctas_ CTAs bind late: only to a core with
  // nothing in flight that reported it can start one now, so none of them
  // waits on a busy core while another has a free slot.
  // The routers act on the bus's `tail` as registered a cycle earlier: that of
  // the CTA presented in the previous cycle.
  bool tail = (grid_dim_[0] * grid_dim_[1] * grid_dim_[2] - cta_id_) <= tail_ctas_;
  bool late_bind = (num_cores > 1) && tail_seen_;
  tail_seen_ = tail;
  auto lane_room = [&](uint32_t c) {
    return !bus_out.at(c).full() && inflight_[c] < LAUNCH_CREDITS;
  };
  auto lane_bind = [&](uint32_t c) {
    return late_bind ? (inflight_[c] == 0 && idle_ready_[c]) : lane_room(c);
  };
  uint32_t target = num_cores;
  if (cluster_locked_) {
    if (lane_room(cluster_core_)) {
      target = cluster_core_;
    }
  } else {
    for (uint32_t k = 0; k < num_cores; ++k) {
      uint32_t c = (rr_ptr_ + k) % num_cores;
      if (lane_bind(c)) {
        target = c;
        break;
      }
    }
  }
  if (target == num_cores) {
    // No lane can take it: nothing changes until a dispatcher reports or a
    // lane slice takes a CTA, and both wake the KMU. A lane full only through
    // a slot freed this cycle under a registered ready reopens next cycle with
    // no event, so the KMU idles only on lanes out of credits or truly full.
    auto room_blocked = [&](uint32_t c) {
      return inflight_[c] >= LAUNCH_CREDITS || bus_out.at(c).size() == bus_out.at(c).capacity();
    };
    auto bind_blocked = [&](uint32_t c) {
      return late_bind ? (inflight_[c] != 0 || !idle_ready_[c]) : room_blocked(c);
    };
    blocked_ = cluster_locked_ ? room_blocked(cluster_core_) : true;
    for (uint32_t c = 0; c < num_cores && blocked_ && !cluster_locked_; ++c) {
      blocked_ = bind_blocked(c);
    }
    return;
  }
  kmu_req_t req{};
  if (!this->next_cta(&req, target))
    return;
  // the lane slice ticks after the KMU and registers the CTA into the core
  bus_out.at(target).send(req, 0);
  ++inflight_[target];
  if (!cluster_locked_) {
    // Message complete: advance past the granted core.
    rr_ptr_ = (target + 1) % num_cores;
  }
}

bool Kmu::next_cta(kmu_req_t* req, uint32_t core_id) {
  if (!running_) return false;

  // A cluster's CTAs must all land on one core: they address each other's local
  // memory by rank and rendezvous on a per-core barrier slot. So once a core
  // takes the first member, the rest of the cluster belongs to it.
  assert(!cluster_locked_ || (cluster_core_ == core_id));

  // Is the CTA being handed out now the last of its cluster?
  bool last_of_cluster = ((intra_offset_[0] + 1) == cluster_dim_[0])
                      && ((intra_offset_[1] + 1) == cluster_dim_[1])
                      && ((intra_offset_[2] + 1) == cluster_dim_[2]);
  cluster_locked_ = !last_of_cluster;
  cluster_core_   = core_id;

  // Effective block_idx = group_origin + intra_offset.
  uint32_t block_idx[3] = {
    group_origin_[0] + intra_offset_[0],
    group_origin_[1] + intra_offset_[1],
    group_origin_[2] + intra_offset_[2],
  };

  req->PC           = PC_;
  req->entry        = entry_;
  req->param        = param_;
  req->cta_id       = cta_id_;
  req->ctx_id       = ctx_id_;
  req->block_idx[0] = block_idx[0];
  req->block_idx[1] = block_idx[1];
  req->block_idx[2] = block_idx[2];
  req->block_dim[0] = block_dim_[0];
  req->block_dim[1] = block_dim_[1];
  req->block_dim[2] = block_dim_[2];
  req->grid_dim[0]  = grid_dim_[0];
  req->grid_dim[1]  = grid_dim_[1];
  req->grid_dim[2]  = grid_dim_[2];
  req->lmem_size    = lmem_size_;
#ifdef VX_CFG_TCU_TMEM_ENABLE
  // A CTA's TMEM budget, a power-of-two run of 32-column chunks, counts
  // toward occupancy like its LMEM: the resident CTAs' allocations fit.
  if (tmem_cols_ != 0) {
    uint32_t budget = 32;
    while (budget < tmem_cols_) {
      budget <<= 1;
    }
    if (budget > VX_CFG_TCU_TMEM_COLS) {
      std::cout << "Error: a CTA TMEM budget of " << tmem_cols_ << " columns exceeds the "
                << VX_CFG_TCU_TMEM_COLS << " of a core" << std::endl;
      std::abort();
    }
    req->slot_limit = VX_CFG_TCU_TMEM_COLS / budget;
    // TMEM lane ownership maps warp rank r to TCU block r % ISSUE_WIDTH.
    req->align_slice_zero = true;
  }
#endif
  req->block_size   = block_size_;
  req->warp_step[0] = warp_step_[0];
  req->warp_step[1] = warp_step_[1];
  req->warp_step[2] = warp_step_[2];
  req->cluster_dim[0] = cluster_dim_[0];
  req->cluster_dim[1] = cluster_dim_[1];
  req->cluster_dim[2] = cluster_dim_[2];
  req->is_first_of_cluster = (intra_offset_[0] == 0)
                          && (intra_offset_[1] == 0)
                          && (intra_offset_[2] == 0);

  // Advance the intra-cluster offset first (fills the cluster), then the
  // group_origin in (X, Y, Z) order when the inner loop wraps.
  ++cta_id_;
  bool intra_x_wrap = (intra_offset_[0] + 1 == cluster_dim_[0]);
  if (!intra_x_wrap) {
    intra_offset_[0]++;
  } else {
    intra_offset_[0] = 0;
    bool intra_y_wrap = (intra_offset_[1] + 1 == cluster_dim_[1]);
    if (!intra_y_wrap) {
      intra_offset_[1]++;
    } else {
      intra_offset_[1] = 0;
      bool intra_z_wrap = (intra_offset_[2] + 1 == cluster_dim_[2]);
      if (!intra_z_wrap) {
        intra_offset_[2]++;
      } else {
        intra_offset_[2] = 0;
        // Cluster complete — advance group_origin in (X, Y, Z) order.
        uint32_t ox = group_origin_[0] + cluster_dim_[0];
        if (ox == grid_dim_[0]) {
          group_origin_[0] = 0;
          uint32_t oy = group_origin_[1] + cluster_dim_[1];
          if (oy == grid_dim_[1]) {
            group_origin_[1] = 0;
            uint32_t oz = group_origin_[2] + cluster_dim_[2];
            if (oz == grid_dim_[2]) {
              group_origin_[2] = 0;
              running_ = false;
            } else {
              group_origin_[2] = oz;
            }
          } else {
            group_origin_[1] = oy;
          }
        } else {
          group_origin_[0] = ox;
        }
      }
    }
  }

  return true;
}
