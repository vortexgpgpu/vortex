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
#include "cta_dispatcher.h"
#include <lmem_slot.h>
#include <algorithm>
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
#ifdef VX_CFG_EXT_GEOM_ENABLE
    , geom_kick_out(num_clusters, SimEventLink<FrameKick>(this))
#endif
#endif
    , PC_(0)
    , entry_(0)
    , param_(0)
    , lmem_size_(0)
    , tmem_cols_(0)
    , num_regs_(MAX_NUM_REGS)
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
  cluster_locked_  = false;
  cluster_core_    = 0;
  group_origin_[0] = group_origin_[1] = group_origin_[2] = 0;
  intra_offset_[0] = intra_offset_[1] = intra_offset_[2] = 0;
  inflight_.assign(inflight_.size(), 0);
  idle_ready_.assign(idle_ready_.size(), true);
  tail_seen_ = true;
  // The round-robin pointer is device state: the RTL launch routers clear it
  // only on device reset, so a launch starts where the last one stopped.
  // A device reset also returns the descriptor fields VX_kmu resets to their
  // defaults: a launch that never programs them takes a full register set,
  // no TMEM and a one-CTA cluster.
  if (!SimPlatform::instance().launch_resetting()) {
    rr_ptr_ = 0;
    num_regs_ = MAX_NUM_REGS;
    tmem_cols_ = 0;
    cluster_dim_[0] = cluster_dim_[1] = cluster_dim_[2] = 1;
  }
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
  case VX_DCR_KMU_NUM_REGS:
    // The x registers per thread of the launch's kernel, 0 for every register.
    // A count above the device's saturates to every register, never fewer
    // rows than the kernel names (VX_gpu_pkg's kmu_num_regs); the runtime
    // refuses such a kernel before it is launched.
    num_regs_ = (value == 0 || value > MAX_NUM_REGS) ? MAX_NUM_REGS : value;
    break;
  case VX_DCR_KMU_BLOCK_SIZE:    block_size_   = value; break;
  case VX_DCR_KMU_WARP_STEP_X:   warp_step_[0] = value; break;
  case VX_DCR_KMU_WARP_STEP_Y:   warp_step_[1] = value; break;
  case VX_DCR_KMU_WARP_STEP_Z:   warp_step_[2] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_X: cluster_dim_[0] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_Y: cluster_dim_[1] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_Z: cluster_dim_[2] = value; break;
  default: break;
  }
}

uint32_t Kmu::wave_ctas() const {
  uint32_t num_cores = bus_out.size();
  uint32_t stride = lmem_slot_pitch(lmem_size_);
  uint32_t slots = (stride == 0) ? VX_CFG_NUM_WARPS : std::min<uint32_t>(VX_CFG_NUM_WARPS, VX_CFG_LMEM_SIZE / stride);
  slots = std::max<uint32_t>(slots, 1);
#ifdef VX_CFG_TCU_UMMA_ENABLE
  if (tmem_cols_ != 0) {
    uint64_t budget = 32;
    while (budget < tmem_cols_) {
      budget <<= 1;
    }
    slots = std::min<uint32_t>(slots, std::max<uint64_t>(VX_CFG_TCU_TMEM_COLS / budget, 1));
  }
#endif
  uint32_t fit = std::min<uint32_t>(VX_CFG_NUM_WARPS, (VX_CFG_GPR_ROWS / CtaDispatcher::set_regs(num_regs_))
                                                    * (VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS));
  uint32_t cta_warps = (block_size_ + VX_CFG_NUM_THREADS - 1) / VX_CFG_NUM_THREADS;
  uint32_t ctas = (cta_warps == 0) ? 0 : std::min(slots, fit / cta_warps);
  return num_cores * ((ctas == 0) ? VX_CFG_NUM_WARPS : ctas);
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
  tail_ctas_ = this->wave_ctas();
#ifdef VX_CFG_EXT_RASTER_ENABLE
  if (this->launch_delegated()) {
    for (auto& kick : kick_out) {
      kick.send({ctx_id_, PC_, num_regs_});
    }
#ifdef VX_CFG_EXT_GEOM_ENABLE
    for (auto &kick : geom_kick_out) {
      kick.send({ctx_id_, PC_, num_regs_});
    }
#endif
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
#ifdef VX_CFG_TCU_UMMA_ENABLE
  // A CTA's TMEM budget, a power-of-two run of 32-column chunks, counts
  // toward occupancy like its LMEM: the resident CTAs' allocations fit.
  if (tmem_cols_ != 0) {
    uint64_t budget = 32;
    while (budget < tmem_cols_) {
      budget <<= 1;
    }
    if (budget > VX_CFG_TCU_TMEM_COLS) {
      std::cout << "Error: a CTA TMEM budget of " << tmem_cols_ << " columns exceeds the "
                << VX_CFG_TCU_TMEM_COLS << " of a core" << std::endl;
      std::abort();
    }
    req->slot_limit = VX_CFG_TCU_TMEM_COLS / budget;
  }
#endif
  req->num_regs = num_regs_;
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
