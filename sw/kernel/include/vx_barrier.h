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

#include <vx_intrinsics.h>
#include <stdint.h>

namespace vortex {

class barrier {
public:
  barrier(uint32_t id, uint32_t num_warps = get_num_sub_groups()) {
    bar_id_ = (id << 8) + get_local_group_id();
    num_warps_ = num_warps;
  }

  // Notify arrival at barrier (non-blocking)
  // Returns: the barrier's phase bit, sampled before this arrival is applied
  uint32_t arrive() {
    return vx_barrier_arrive(bar_id_, num_warps_);
  }

  // Wait for the generation observed by arrive() to complete.
  // The phase is a single bit that toggles per generation, so this blocks
  // while the barrier's phase still equals `phase`, not until it exceeds it.
  void wait(uint32_t phase) {
    vx_barrier_wait(bar_id_, phase);
  }

  // Convenience: arrive and wait in one call
  void arrive_and_wait() {
    vx_barrier(bar_id_, num_warps_);
  }

  // Pre-register `count` pending transaction events on this barrier.
  // Used by async data-movement (e.g. DXA multicast) to declare expected
  // completions BEFORE issuing the operation, so non-issuing CTAs/warps
  // know to wait. Count is cumulative across multiple calls.
  void expect_tx(uint32_t count = 1) {
    vx_barrier_expect_tx(bar_id_, count);
  }

  // expect_tx(count) then arrive(): one instruction with
  // VX_CFG_BAR_ARRIVE_TX_ENABLE (arrive.expect_tx).
  // Returns: the barrier's phase bit, sampled before this arrival is applied
  uint32_t arrive_expect_tx(uint32_t count = 1) {
    return vx_barrier_arrive_expect_tx(bar_id_, num_warps_, count);
  }

  // Packed barrier id (for passing to DXA issue instructions)
  uint32_t id() const { return bar_id_; }

private:
  uint32_t bar_id_;
  uint32_t num_warps_;
};

// A global barrier keeps its per-core state in the entry of the local barrier
// with the same id in CTA slot 0, so a kernel must not use one id for both.
// __syncthreads() takes local id 0: a kernel that calls it starts its global
// barrier ids at 1.
class gbarrier {
public:
  gbarrier(uint32_t id, uint32_t num_cores = vx_num_cores()) {
    bar_id_ = (id << 8) | 0x80000000;
    num_cores_ = num_cores;
  }

  // Notify arrival at barrier (non-blocking). A core arrives with the
  // last of its active warps; a warp may exit once it has arrived.
  // Returns: the barrier's phase bit, sampled before this arrival is applied
  uint32_t arrive() {
    return vx_barrier_arrive(bar_id_, num_cores_);
  }

  // Wait for the generation observed by arrive() to complete.
  // The phase is a single bit that toggles per generation, so this blocks
  // while the barrier's phase still equals `phase`, not until it exceeds it.
  void wait(uint32_t phase) {
    vx_barrier_wait(bar_id_, phase);
  }

  // Convenience: arrive and wait in one call
  void arrive_and_wait() {
    vx_barrier(bar_id_, num_cores_);
  }

  // Pre-register `count` pending transaction events on this gbar (per-core).
  void expect_tx(uint32_t count = 1) {
    vx_barrier_expect_tx(bar_id_, count);
  }

  // Barrier identifier
  uint32_t id() const { return bar_id_; }

private:
  uint32_t bar_id_;
  uint32_t num_cores_;
};

// Cross-CTA barrier for all CTAs in a local group (same core/cluster).
// Unlike `barrier`, the bar slot does NOT embed the caller's CTA id: it lives
// in the barrier namespace of CTA slot `cta_slot`, the same from every caller,
// so all CTAs passing the same id and slot use one hardware bar_unit slot.
// Used as a rendezvous before DXA multicast: all receiver CTAs must call
// expect_tx before the issuer fires, and this barrier enforces that ordering.
// The default slot 0 gives one barrier per core. A launch cluster that can
// share its core with other clusters passes its rank-0 CTA's slot,
// get_local_group_id() - get_cluster_rank(), so each cluster rendezvouses on
// its own barrier; `id` must then be one that CTA does not use for a `barrier`.
class group_barrier {
public:
  group_barrier(uint32_t id, uint32_t num_peers, uint32_t cta_slot = 0) {
    bar_id_ = (id << 8) + cta_slot;
    num_peers_ = num_peers;
  }

  // Returns: the barrier's phase bit, sampled before this arrival is applied
  uint32_t arrive() {
    return vx_barrier_arrive(bar_id_, num_peers_);
  }

  // Blocks while the barrier's phase still equals `phase` (see barrier::wait).
  void wait(uint32_t phase) {
    vx_barrier_wait(bar_id_, phase);
  }

  void arrive_and_wait() {
    vx_barrier(bar_id_, num_peers_);
  }

  uint32_t id() const { return bar_id_; }

private:
  uint32_t bar_id_;
  uint32_t num_peers_;
};

}