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
//
// PRISM RtuCore implementation.

#include "rtu_core.h"
#include "constants.h"
#include "debug.h"
#include "rtu_isect.h"  // BoxPe / TriPe pipeline depths
#include "rtu_memory.h" // MemoryEngine
#include "rtu_raylog.h"
#include "rtu_types.h"
#include "rtu_walker.h" // FlatWalker / Bvh4Walker
#include "socket.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>

using namespace vortex;
using namespace vortex::rtu;

namespace {

// ────────────────────────────────────────────────────────────────────
// SlotPool — the traversals in flight, shared by every core this RTU serves.
// The fill engine claims the lowest free slot for a staged trace; the slot
// frees when its terminal record is written.
// ────────────────────────────────────────────────────────────────────
class SlotPool {
public:
  explicit SlotPool(uint32_t size) : slots_(size) {}

  void reset() {
    for (auto &s : slots_) {
      s = Slot{};
    }
    next_age_ = 0;
  }

  // The lowest free slot, or -1.
  int32_t lowest_free() const {
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (!slots_[i].in_use) {
        return int32_t(i);
      }
    }
    return -1;
  }

  Slot &claim(uint32_t idx) {
    Slot &s = slots_.at(idx);
    s = Slot{};
    s.in_use = true;
    s.age = next_age_++;
    return s;
  }

  void free(uint32_t idx) { slots_.at(idx) = Slot{}; }

  Slot &at(uint32_t idx) { return slots_.at(idx); }
  size_t size() const { return slots_.size(); }

private:
  std::vector<Slot> slots_;
  uint64_t next_age_ = 0;
};

// ────────────────────────────────────────────────────────────────────
// ReformationEngine — callback reformation. The walk pushes per-lane yield
// candidates into the queue; take() returns a slot's queued candidates as one
// CB_YIELD, respecting the per-slot "callback in flight" gate so two CB_YIELDs
// for the same trace never overlap.
// ────────────────────────────────────────────────────────────────────
class ReformationEngine {
public:
  explicit ReformationEngine(PerfStats &perf)
      : perf_(perf) {}

  void reset() {
    queue_.clear();
    cb_inflight_.fill(false);
  }

  std::deque<QueueEntry>& queue() { return queue_; }

  // SfuUnit signals callback completion via CB_ACTION on the request port;
  // drain_requests forwards that here to clear the slot's gate so its next
  // CB_YIELD can fire.
  void cb_clear(uint32_t slot) {
    cb_inflight_.at(slot) = false;
  }

  // Per-trace serialization gate: a candidate is returned to the issuing warp,
  // which reads its payload before issuing CONTINUE. Firing a second candidate
  // of the same trace before its CONTINUE drains would overwrite that payload
  // underneath the warp.
  bool ready(uint32_t slot) const {
    if (cb_inflight_.at(slot)) {
      return false;
    }
    for (const auto &e : queue_) {
      if (e.slot_idx == slot) {
        return true;
      }
    }
    return false;
  }

  // The slot's candidate record: every lane it yielded, each with its own
  // sbt_idx, as the RTL writes them in one record.
  RtuRsp take(uint32_t slot) {
    assert(ready(slot));
    auto anchor_it = queue_.begin();
    while (anchor_it->slot_idx != slot) {
      ++anchor_it;
    }
    RtuRsp rsp;
    rsp.kind = RtuRspKind::CB_YIELD;
    rsp.tag = anchor_it->tag; // routes the candidate to its core
    rsp.warp_id = anchor_it->warp_id;
    rsp.block_id = 0;
    rsp.trace = nullptr;
    uint64_t cb_mask = 0;
    auto it = queue_.begin();
    while (it != queue_.end()) {
      if (it->slot_idx != slot) {
        ++it;
        continue;
      }
      uint8_t t = it->lane;
      assert(!(cb_mask & (uint64_t(1) << t)) && "RTU: two candidates queued for one lane");
      cb_mask |= (uint64_t(1) << t);
      rsp.cb_type[t] = it->cb_type;
      // Per-lane yield status returned to the warp's WAIT: ANYHIT candidate
      // -> YIELD_ANYHIT, procedural -> YIELD_PROC.
      rsp.status[t] = (it->cb_type == VX_RT_CB_TYPE_PROC)
                          ? VX_RT_STS_YIELD_PROC
                          : VX_RT_STS_YIELD_ANYHIT;
      rsp.cb_sbt_idx[t] = it->sbt_idx;
      rsp.hit_t[t] = it->cand_t;
      rsp.hit_attr[t] = it->hit_attr;
      rsp.hit_bary_u[t] = it->cand_u;
      rsp.hit_bary_v[t] = it->cand_v;
      rsp.hit_primitive_id[t] = it->cand_prim;
      rsp.hit_geometry_index[t] = it->cand_geometry;
      rsp.hit_instance_id[t] = it->cand_instance;
      rsp.hit_instance_custom[t] = it->cand_custom;
      // Object-space ray of the candidate, staged so the AHS/IS dispatcher
      // can read gl_ObjectRay{Origin,Direction}EXT.
      rsp.obj_o_x[t] = it->cand_obj_o[0];
      rsp.obj_o_y[t] = it->cand_obj_o[1];
      rsp.obj_o_z[t] = it->cand_obj_o[2];
      rsp.obj_d_x[t] = it->cand_obj_d[0];
      rsp.obj_d_y[t] = it->cand_obj_d[1];
      rsp.obj_d_z[t] = it->cand_obj_d[2];
      it = queue_.erase(it);
    }
    rsp.cb_active_mask = cb_mask;
    cb_inflight_.at(slot) = true;
    ++perf_.reformation_yields;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!(cb_mask & (uint64_t(1) << t)))
        continue;
      switch (rsp.cb_type[t]) {
      case VX_RT_CB_TYPE_ANYHIT:
        ++perf_.ahs_callbacks;
        break;
      case VX_RT_CB_TYPE_PROC:
        ++perf_.is_callbacks;
        break;
      case VX_RT_CB_TYPE_CHS:
        ++perf_.chs_callbacks;
        break;
      case VX_RT_CB_TYPE_MISS:
        ++perf_.miss_callbacks;
        break;
      default:
        break;
      }
    }
    DT(3, "rtu-core reform cb_yield: warp=" << rsp.warp_id
                                            << ", slot=" << slot
                                            << ", cb_mask=0x" << std::hex << cb_mask << std::dec);
    return rsp;
  }

private:
  PerfStats&                        perf_;
  std::deque<QueueEntry>            queue_;
  std::array<bool, VX_CFG_RTU_NUM_SLOTS> cb_inflight_{};
};

}  // namespace

// ════════════════════════════════════════════════════════════════════
// RtuCore::Impl
// ════════════════════════════════════════════════════════════════════
//
// Three arrays, three jobs.
//
// STAGING holds one trace per {src, wid}: a warp holds one trace at a time, so
// its entry is free by construction and an arriving trace is never refused.
//
// The SLOT POOL holds the traversals in flight. The fill engine claims the
// lowest free slot for the lowest staged entry and launches its lanes one by
// one; the slot frees when its terminal record is emitted.
//
// The CONTEXT ARRAY holds live ray walks, NUM_THREADS per slot: lane l of slot
// s walks in context s * NUM_THREADS + l, bound when the fill launches the lane
// or when a callback verdict sends the lane back to walking.
//
// A context walks by demand fetch: the walker replays the ray, stalls on the
// first node line it does not hold, and the context requests exactly that line.
// The memory front end merges the requests (rtu_memory), the box and tri PEs
// are shared and issue one test per cycle, and the whole thing runs as a barrel
// scheduler over the context array.

class RtuCore::Impl {
public:
  explicit Impl(RtuCore *simobject)
      : simobject_(simobject)
      , staging_(kRtuNumStg)
      , pool_(VX_CFG_RTU_NUM_SLOTS)
      , contexts_(VX_CFG_RTU_NUM_CTX)
      , perf_stats_()
      , reform_(perf_stats_)
      , mem_engine_(contexts_,
                    simobject->dcache_req_out,
                    simobject->dcache_rsp_in,
                    perf_stats_) {}

  // Stats dump. Opt-in via VX_RTU_STATS (any non-empty value). This is the
  // instrumentation the slot/context/merge sweep reads.
  ~Impl() {
    const char* env = std::getenv("VX_RTU_STATS");
    if (env == nullptr || env[0] == '\0') return;
    const auto& p = perf_stats_;
    std::fprintf(stderr,
        "[rtu-stats] slots=%u ctx=%u merge=%u\n"
        "[rtu-stats] traces=%llu rays=%llu rays_hit=%llu rays_miss=%llu\n"
        "[rtu-stats] mem_reads=%llu fetches_merged=%llu mshr_full=%llu\n"
        "[rtu-stats] bvh_nodes=%llu bvh_leaves=%llu box_tests=%llu tri_tests=%llu\n"
        "[rtu-stats] busy_ticks=%llu front_end_ticks=%llu mem_issue_ticks=%llu\n"
        "[rtu-stats] slot_busy_ticks=%llu ctx_bound_ticks=%llu ctx_active_ticks=%llu\n"
        "[rtu-stats] cb_ahs=%llu cb_chs=%llu cb_miss=%llu cb_is=%llu reform=%llu\n",
        uint32_t(VX_CFG_RTU_NUM_SLOTS), uint32_t(VX_CFG_RTU_NUM_CTX),
        uint32_t(VX_CFG_RTU_MERGE_DEPTH),
        (unsigned long long)p.traces,
        (unsigned long long)p.rays,
        (unsigned long long)p.rays_hit,
        (unsigned long long)p.rays_miss,
        (unsigned long long)p.mem_reads,
        (unsigned long long)p.fetches_merged,
        (unsigned long long)p.mshr_full_stalls,
        (unsigned long long)p.bvh_nodes_fetched,
        (unsigned long long)p.bvh_leaves_fetched,
        (unsigned long long)p.bvh_box_tests,
        (unsigned long long)p.bvh_tri_tests,
        (unsigned long long)p.rtu_busy_ticks,
        (unsigned long long)p.front_end_busy_ticks,
        (unsigned long long)p.mem_issue_ticks,
        (unsigned long long)p.slot_busy_ticks,
        (unsigned long long)p.ctx_bound_ticks,
        (unsigned long long)p.ctx_active_ticks,
        (unsigned long long)p.ahs_callbacks,
        (unsigned long long)p.chs_callbacks,
        (unsigned long long)p.miss_callbacks,
        (unsigned long long)p.is_callbacks,
        (unsigned long long)p.reformation_yields);
  }

  void reset() {
    for (auto &e : staging_) {
      e = Staged{};
    }
    fill_ = Fill{};
    wb_ = WriteBack{};
    pool_.reset();
    for (auto& cx : contexts_) cx = Context{};
    mem_engine_.reset();
    reform_.reset();
    // perf_stats_ survives: the MPM counters run from device reset, and every
    // kernel launch re-enters reset().
    last_signature_ = 0;
    rr_exec_ = 0;
    step_cycles_left_   = 0;
  }

  void tick() {
    mem_engine_.drain_mem_rsp();
    // The fill reads staging before this tick's request lands in it: a trace
    // launches no earlier than the cycle after it was staged.
    run_fill();
    drain_requests();
    promote_slots();
    run_contexts();
    mem_engine_.issue_memory();
    complete_slots();
    run_write_back();
    sample_occupancy();
  }

  // Accept stage: drain at most one RtuReq per tick, round-robin across the
  // rtu_req_in[] channels (mirrors the OM / DXA accept stages).
  void drain_requests() {
    auto& chs = simobject_->rtu_req_in;
    for (uint32_t i = 0; i < chs.size(); ++i) {
      uint32_t cid = (rr_req_ + i) % chs.size();
      auto& ch = chs.at(cid);
      if (ch.empty()) continue;

      const RtuReq& req = ch.peek();
      if (req.kind == RtuReqKind::CB_ACTION) {
        apply_cb_action(req);
        ch.pop();
        rr_req_ = (cid + 1) % chs.size();
        return;
      }

      // A TRACE_NEW lands in its warp's staging entry unconditionally: the
      // warp's previous trace ended before it could issue this one.
      uint32_t stg = rtu_stg_index(req.tag, req.warp_id);
      Staged &e = staging_.at(stg);
      if (e.armed) {
        std::cerr << "*** RTU: core " << (stg / VX_CFG_NUM_WARPS) << " warp " << req.warp_id
                  << " armed a second trace without waiting for the first" << std::endl;
        std::abort();
      }
      e.armed = true;
      e.full = true;
      e.req = req;
      ch.pop();
      DT(3, "rtu-core stage: tag=" << req.tag << ", stg=" << stg);
      rr_req_ = (cid + 1) % chs.size();
      return;
    }
  }

  // A CONTINUE resolves the candidates its warp's slot yielded: the slot its
  // staging entry launched.
  void apply_cb_action(const RtuReq& req) {
    const uint32_t stg = rtu_stg_index(req.tag, req.warp_id);
    const int32_t slot = staging_.at(stg).slot;
    if (slot < 0 || pool_.at(slot).state != SlotState::IN_QUEUE) {
      std::cerr << "*** RTU: CONTINUE from core " << (stg / VX_CFG_NUM_WARPS) << " warp "
                << req.warp_id << " with no parked candidate" << std::endl;
      std::abort();
    }
    Slot &s = pool_.at(slot);
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (((req.tmask_bits >> t) & 1u) == 0)
        continue;
      LaneState& l = s.lanes[t];
      if (!l.cb_pending) continue;
      uint32_t action = req.cb_action[t];
      const bool decides = (l.cb_type == VX_RT_CB_TYPE_ANYHIT
                         || l.cb_type == VX_RT_CB_TYPE_PROC);
      const bool accept  = (action == VX_RT_CB_ACCEPT || action == VX_RT_CB_TERMINATE);
      // An intersection shader reports its own t, which need not be nearer than
      // what the walk already committed: only a nearer hit inside the ray's
      // interval replaces it.
      const float new_t  = (l.cb_type == VX_RT_CB_TYPE_PROC) ? req.cb_hit_t[t] : l.cand_t;
      const bool commits = accept && (!decides
          || (new_t >= s.req.tmin[t] && new_t < (l.hit ? l.hit_t : s.req.tmax[t])));
      if (commits) {
        l.hit = true;
        // A procedural (IS) accept commits the shader's own hit_t; a triangle
        // AHS keeps the geometric candidate t. Either way the hitAttribute the
        // shader returned belongs to the hit it just accepted — bind it here,
        // or a later verdict (which carries no attribute) would overwrite it.
        l.hit_t    = (l.cb_type == VX_RT_CB_TYPE_PROC)
                       ? req.cb_hit_t[t] : l.cand_t;
        l.hit_attr = req.cb_attr[t];
        l.hit_u    = l.cand_u;
        l.hit_v    = l.cand_v;
        l.hit_prim = l.cand_prim;
        l.hit_geometry = l.cand_geometry;
        l.hit_instance_id     = l.cand_instance;
        l.hit_instance_custom = l.cand_custom;
        // The accepted candidate becomes the committed hit, so its object-space
        // ray is the committed one.
        for (int k = 0; k < 3; ++k) {
          l.hit_obj_o[k] = l.cand_obj_o[k];
          l.hit_obj_d[k] = l.cand_obj_d[k];
        }
      }
      // IGNORE leaves the committed hit alone; DONE means the CHS dispatcher has
      // finished shading an already-committed hit. An any-hit / intersection
      // verdict that does not end the ray resumes its walk above the decided
      // candidate, so every candidate along the ray is offered in (t, key)
      // order; TERMINATE, or an accept under TERMINATE_ON_FIRST_HIT, ends it.
      l.cb_pending = false;
      const bool ends = action == VX_RT_CB_TERMINATE
          || (commits && (s.req.flags[t] & VX_RT_FLAG_TERMINATE_ON_FIRST_HIT));
      if (decides && !ends) {
        l.has_floor   = true;
        l.floor_t     = l.cand_t;
        l.floor_key   = l.cand_key;
        l.walk_needed = true;
      }
      bool any_pending = false, any_walk = false;
      for (auto const& ll : s.lanes) {
        any_pending |= ll.cb_pending;
        any_walk    |= ll.walk_needed;
      }
      if (!any_pending) s.state = any_walk ? SlotState::READY : SlotState::RESP;
    }
    // The verdict is in: the slot may write its next candidate record.
    reform_.cb_clear(uint32_t(slot));
    DT(3, "rtu-core cb_action applied: tmask=0x"
          << std::hex << req.tmask_bits << std::dec);
  }

  // The fill engine streams one staged trace at a time into a slot: it claims
  // the lowest free slot for the lowest staged {src, wid}, then walks the lanes
  // in order, an active lane launching its ray once its words are read and a
  // masked lane skipped. The next trace may launch the cycle after the last lane.
  void run_fill() {
    if (!fill_.busy) {
      launch_fill();
      return;
    }
    if (--fill_.left != 0) {
      return;
    }
    Slot &s = pool_.at(fill_.slot);
    if (s.lanes[fill_.lane].active) {
      launch_lane(fill_.slot, fill_.lane);
    }
    if (++fill_.lane == VX_CFG_NUM_THREADS) {
      s.state = SlotState::WALKING;
      fill_.busy = false;
      return;
    }
    fill_.left = fill_lane_cost(s, fill_.lane);
  }

  static uint32_t fill_lane_cost(const Slot &s, uint32_t lane) {
    return s.lanes[lane].active ? kRtuFillActiveLane : kRtuFillMaskedLane;
  }

  void launch_fill() {
    uint32_t stg = 0;
    while (stg < staging_.size() && !staging_[stg].full) {
      ++stg;
    }
    if (stg == staging_.size()) {
      return;
    }
    int32_t slot = pool_.lowest_free();
    if (slot < 0) {
      return;
    }

    Staged &e = staging_[stg];
    e.full = false;
    e.slot = slot;
    Slot &s = pool_.claim(uint32_t(slot));
    s.state = SlotState::FILL;
    s.req = e.req;
    s.stg = stg;
    uint32_t first_active = uint32_t(-1);
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (s.req.tmask_bits & (uint64_t(1) << t)) {
        s.lanes[t].active = true;
        if (first_active == uint32_t(-1))
          first_active = t;
      }
    }
    // Octant signature from the first active lane's ray direction.
    if (first_active != uint32_t(-1)) {
      uint8_t sig = 0;
      if (s.req.dir_x[first_active] < 0.f)
        sig |= 0x1;
      if (s.req.dir_y[first_active] < 0.f)
        sig |= 0x2;
      if (s.req.dir_z[first_active] < 0.f)
        sig |= 0x4;
      s.coh_signature = sig;
    }
    count_coherency(s);
    ++perf_stats_.traces;
    perf_stats_.rays += __builtin_popcount(s.req.tmask_bits);
    if (raylog::enabled()) {
      raylog::on_accept(this, uint32_t(slot), s.req);
    }
    fill_.busy = true;
    fill_.slot = uint32_t(slot);
    fill_.lane = 0;
    fill_.left = fill_lane_cost(s, 0);
    DT(3, "rtu-core fill: tag=" << s.req.tag << ", stg=" << stg << ", slot=" << slot);
  }

  void launch_lane(uint32_t slot, uint32_t lane) {
    Slot &s = pool_.at(slot);
    bind_context(slot, lane, s.req.scene_root[lane]);
    ++s.ctx_pending;
  }

  void count_coherency(const Slot &s) {
    if (s.coh_signature == last_signature_) {
      ++perf_stats_.coherency_hits;
    } else {
      ++perf_stats_.coherency_misses;
    }
    last_signature_ = s.coh_signature;
  }

  // The re-walk: the lanes a callback verdict sends back to walking, one slot
  // per cycle, the oldest READY slot first. Each lane walks in its own context.
  void promote_slots() {
    uint32_t best = uint32_t(-1);
    uint64_t best_age = 0;
    for (uint32_t i = 0; i < pool_.size(); ++i) {
      const Slot& s = pool_.at(i);
      if (!s.in_use || s.state != SlotState::READY) continue;
      if (best == uint32_t(-1) || s.age < best_age) {
        best = i;
        best_age = s.age;
      }
    }
    if (best == uint32_t(-1)) return;

    Slot& s = pool_.at(best);
    count_coherency(s);
    uint32_t need = 0;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!s.lanes[t].active || !s.lanes[t].walk_needed) {
        continue;
      }
      s.lanes[t].walk_needed = false;
      bind_context(best, t, s.req.scene_root[t]);
      ++need;
    }
    s.ctx_pending = need;
    s.state = SlotState::WALKING;
    DT(3, "rtu-core promote: slot=" << best << ", contexts=" << need);
  }

  void bind_context(uint32_t slot, uint32_t lane, uint64_t scene_root) {
    Context &cx = contexts_.at(slot * VX_CFG_NUM_THREADS + lane);
    assert(!cx.valid && "RTU: a lane's context is still walking");
    cx = Context{};
    cx.valid = true;
    cx.slot  = slot;
    cx.lane  = lane;
    cx.base_line = scene_root & kRtuLineMask;
    cx.byte_off  = uint32_t(scene_root - cx.base_line);
    // The ray opens on the reciprocal (1/dir) setup and the scene-header fetch,
    // which cost front-end states like any other step, then drain the reciprocal
    // pipeline before the first node can be tested.
    cx.state      = CtxState::PE;
    cx.next_state = CtxState::PROBE;
    cx.fsm_states = kRtuStatesPerRay;
    cx.img_states = kRtuImageStatesPerRay;
    cx.pe_lat     = kRtuSetupLatency;
  }

  // One tick of the traversal engine: step every context whose line has landed,
  // then run the shared front end for one cycle.
  void run_contexts() {
    for (uint32_t i = 0; i < contexts_.size(); ++i) {
      Context& cx = contexts_[i];
      if (!cx.valid || cx.state != CtxState::PROBE) continue;
      probe_context(cx);
    }
    run_front_end();
  }

  // Replay this ray's walk against the lines the context holds. The walk is
  // deterministic, so the counters it reports are cumulative over the prefix it
  // could execute; the difference against what has already been charged is the
  // work the last-arrived node unlocked. Where it stops is the next fetch.
  void probe_context(Context& cx) {
    Slot& s = pool_.at(cx.slot);
    SceneView sv;
    sv.lines     = &cx.lines;
    sv.base_line = cx.base_line;
    sv.byte_off  = cx.byte_off;

    PerfStats walk;   // cumulative over the replayed prefix
    LaneState result = s.lanes[cx.lane];
#if VX_CFG_RTU_BVH_WIDTH == 0
    WalkResult r = flat_walker_.walk_lane(s.req, cx.lane, sv, result, walk);
#else
    WalkResult r = bvh4_walker_.walk_lane(s.req, cx.lane, sv, result, walk);
#endif

    uint32_t box     = uint32_t(walk.bvh_box_tests         - cx.chg_box);
    uint32_t tri     = uint32_t(walk.bvh_tri_tests         - cx.chg_tri);
    uint32_t inst    = uint32_t(walk.bvh_instance_descents - cx.chg_inst);
    uint32_t restart = uint32_t(walk.bvh_stack_restarts    - cx.chg_restart);
    uint32_t nodes   = uint32_t(walk.bvh_nodes_fetched     - cx.chg_nodes);
    uint32_t leaves  = uint32_t(walk.bvh_leaves_fetched    - cx.chg_leaves);
    perf_stats_.bvh_box_tests         += box;
    perf_stats_.bvh_tri_tests         += tri;
    perf_stats_.bvh_instance_descents += inst;
    perf_stats_.bvh_stack_restarts    += restart;
    perf_stats_.bvh_nodes_fetched     += nodes;
    perf_stats_.bvh_leaves_fetched    += leaves;
    cx.chg_box     = walk.bvh_box_tests;
    cx.chg_tri     = walk.bvh_tri_tests;
    cx.chg_inst    = walk.bvh_instance_descents;
    cx.chg_restart = walk.bvh_stack_restarts;
    cx.chg_nodes   = walk.bvh_nodes_fetched;
    cx.chg_leaves  = walk.bvh_leaves_fetched;

    // What this step costs the shared front end: one FSM state per node, leaf,
    // triangle, child box and instance descent that the newly-arrived line
    // unlocked — and the front end retires those one at a time, for the whole RTU.
    cx.fsm_states = nodes  * kRtuStatesPerNode
                  + box    * kRtuStatesPerBox
                  + leaves * kRtuStatesPerLeaf
                  + tri    * kRtuStatesPerTri
                  + inst   * kRtuStatesPerInst;
    cx.img_states = nodes  * kRtuImageStatesPerNode
                  + box    * kRtuImageStatesPerBox
                  + leaves * kRtuImageStatesPerLeaf
                  + tri    * kRtuImageStatesPerTri
                  + inst   * kRtuImageStatesPerInst;
    // Behind the last test fed, the PE pipeline drains while the context is
    // PARKED — box and tri results both carry their context id, so waiting for
    // one costs the shared front end nothing. A trail restart's re-descent is
    // already in the node and box counts above.
    uint32_t lat = 0;
    if (box) lat = std::max(lat, BoxPe::pipe_depth());
    if (tri) lat = std::max(lat, TriPe::pipe_depth());
    lat += kRtuXformLatency * inst;
    cx.pe_lat = lat;
    perf_stats_.walker_cycles_total += cx.fsm_states * kRtuPhasesPerStep
                                     + cx.img_states * kRtuPhasesImageAdd + lat;

    if (r.stalled) {
      cx.req_addr   = sv.miss_line;
      cx.next_state = CtxState::REQ;
    } else {
      s.lanes[cx.lane] = result;   // carries cb_pending if the ray yielded
      if (raylog::enabled()) raylog::on_walk_done(cx.lines);
      cx.next_state = CtxState::DONE;
    }
    cx.state = (cx.fsm_states || lat) ? CtxState::PE : cx.next_state;
    if (cx.state == CtxState::DONE) retire_context(cx);
  }

  // The traversal front end. One select-execute machine serves the whole context
  // array, so exactly one context advances one FSM state at a time — however many
  // contexts are resident. A state costs two cycles, or three when it has to stage
  // the fetched image before decoding it. A context that has run out of states
  // drains its PE pipeline, which is not front-end work and does overlap.
  void run_front_end() {
    const uint32_t n = uint32_t(contexts_.size());
    bool busy = false;

    if (step_cycles_left_ > 0) {
      --step_cycles_left_;   // the selected context is still executing its state
    } else {
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t idx = (rr_exec_ + i) % n;
        Context& cx = contexts_[idx];
        if (!cx.valid || cx.state != CtxState::PE || cx.fsm_states == 0) continue;
        uint32_t cost = kRtuPhasesPerStep;
        if (cx.img_states != 0) {
          --cx.img_states;
          cost += kRtuPhasesImageAdd;
        }
        --cx.fsm_states;
        step_cycles_left_ = cost - 1;   // this cycle is the first of the state's cost
        rr_exec_ = (idx + 1) % n;
        ++perf_stats_.front_end_busy_ticks;
        break;
      }
    }

    for (uint32_t i = 0; i < n; ++i) {
      Context& cx = contexts_[i];
      if (!cx.valid || cx.state != CtxState::PE) continue;
      busy = true;
      if (cx.fsm_states != 0) continue;   // still owes the front end
      if (cx.pe_lat > 0) --cx.pe_lat;
      if (cx.pe_lat == 0) {
        cx.state = cx.next_state;
        if (cx.state == CtxState::DONE) retire_context(cx);
      }
    }
    if (busy) ++perf_stats_.walker_busy_ticks;
  }

  // A ray that has finished releases its context.
  void retire_context(Context& cx) {
    Slot& s = pool_.at(cx.slot);
    assert(s.ctx_pending > 0 && "RTU: context retiring against an idle slot");
    --s.ctx_pending;
    cx = Context{};
  }

  // A slot whose every ray has retired writes its record — or queues the
  // callbacks its rays raised.
  void complete_slots() {
    for (uint32_t i = 0; i < pool_.size(); ++i) {
      Slot& s = pool_.at(i);
      if (!s.in_use || s.state != SlotState::WALKING) continue;
      if (s.ctx_pending != 0) continue;

      bool any_cb = false;
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        const LaneState& l = s.lanes[t];
        if (!l.active || !l.cb_pending) continue;
        any_cb = true;
        if (raylog::enabled()) raylog::on_callback(this, i, t, l.cb_type);
        QueueEntry e{i, s.req.warp_id, s.req.tag, uint8_t(t), l.sbt_idx, l.cb_type, l.cand_t, l.cand_u, l.cand_v, l.cand_prim, l.cand_geometry, l.cand_instance, l.cand_custom, l.hit_attr, {l.cand_obj_o[0], l.cand_obj_o[1], l.cand_obj_o[2]}, {l.cand_obj_d[0], l.cand_obj_d[1], l.cand_obj_d[2]}};
        reform_.queue().push_back(e);
      }
      s.state = any_cb ? SlotState::IN_QUEUE : SlotState::RESP;
    }
  }

  // The record write-back: one window channel, held for a whole record. The
  // lowest slot with a record to write (its terminal record, or its next
  // candidate batch) takes it and writes one word per step, STATUS last; the
  // warp sees the record when STATUS lands. A terminal record ends the trace:
  // the slot and the warp's staging entry free with its STATUS word.
  void run_write_back() {
    if (simobject_->rtu_rsp_out.empty()) return;
    if (!wb_.busy) {
      for (uint32_t i = 0; i < pool_.size(); ++i) {
        Slot &s = pool_.at(i);
        if (!s.in_use)
          continue;
        if (s.state == SlotState::RESP) {
          wb_.rsp = terminal_record(i);
          wb_.left = kRtuWbTerminalCycles;
        } else if (reform_.ready(i)) {
          wb_.rsp = reform_.take(i);
          wb_.left = kRtuWbCandidateCycles;
        } else {
          continue;
        }
        wb_.busy = true;
        wb_.slot = i;
        break;
      }
      return;
    }
    if (wb_.left > 1) {
      --wb_.left;
      return;
    }
    auto &port = simobject_->rtu_rsp_out.at(0);
    if (port.full())
      return;
    port.send(wb_.rsp);
    wb_.busy = false;
    if (wb_.rsp.kind == RtuRspKind::TERMINAL) {
      Slot &s = pool_.at(wb_.slot);
      DT(3, "rtu-core complete: tag=" << s.req.tag << ", slot=" << wb_.slot);
      staging_.at(s.stg) = Staged{};
      pool_.free(wb_.slot);
    }
  }

  RtuRsp terminal_record(uint32_t i) {
    Slot &s = pool_.at(i);
    RtuRsp rsp(s.req);
    rsp.kind = RtuRspKind::TERMINAL;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      const LaneState &l = s.lanes[t];
      if (!l.active) {
        rsp.status[t] = VX_RT_STS_DONE_MISS;
        continue;
      }
      if (l.hit) {
        rsp.status[t] = VX_RT_STS_DONE_HIT;
        rsp.hit_t[t] = l.hit_t;
        rsp.hit_attr[t] = l.hit_attr;
        rsp.hit_bary_u[t] = l.hit_u;
        rsp.hit_bary_v[t] = l.hit_v;
        rsp.hit_primitive_id[t] = l.hit_prim;
        rsp.hit_instance_id[t] = l.hit_instance_id;
        rsp.hit_instance_custom[t] = l.hit_instance_custom;
        rsp.hit_geometry_index[t] = l.hit_geometry;
        rsp.obj_o_x[t] = l.hit_obj_o[0];
        rsp.obj_o_y[t] = l.hit_obj_o[1];
        rsp.obj_o_z[t] = l.hit_obj_o[2];
        rsp.obj_d_x[t] = l.hit_obj_d[0];
        rsp.obj_d_y[t] = l.hit_obj_d[1];
        rsp.obj_d_z[t] = l.hit_obj_d[2];
        ++perf_stats_.rays_hit;
      } else {
        rsp.status[t] = VX_RT_STS_DONE_MISS;
        ++perf_stats_.rays_miss;
      }
    }
    if (raylog::enabled()) {
      raylog::on_terminal(this, i, s.req, s.lanes);
    }
    return rsp;
  }

  void sample_occupancy() {
    uint32_t slots_used = 0;
    bool busy = false;
    for (uint32_t i = 0; i < pool_.size(); ++i) {
      const Slot& s = pool_.at(i);
      if (s.in_use) {
        ++slots_used;
        busy = true;
      }
    }
    if (busy) {
      ++perf_stats_.rtu_busy_ticks;
    }
    uint32_t bound = 0, active = 0;
    for (const auto& cx : contexts_) {
      if (!cx.valid) continue;
      ++bound;
      // A context in WAIT is bound but idle — it is holding 1.9 kb of state to
      // wait for a cache line. bound minus active is what an MSHR-side fix buys
      // and a wider context array does not.
      if (cx.state != CtxState::WAIT) ++active;
    }
    perf_stats_.slot_busy_ticks  += slots_used;
    perf_stats_.ctx_bound_ticks  += bound;
    perf_stats_.ctx_active_ticks += active;
  }

  const RtuCore::PerfStats& perf_stats() const { return perf_stats_; }

private:
  // A warp's staging entry, from its arm to its terminal record.
  struct Staged {
    bool armed = false; // holds a trace
    bool full = false;  // the trace waits for the fill engine
    int32_t slot = -1;  // the slot the fill engine launched it into
    RtuReq req;
  };
  struct Fill {
    bool busy = false;
    uint32_t slot = 0;
    uint32_t lane = 0;
    uint32_t left = 0; // cycles until the current lane is done
  };
  struct WriteBack {
    bool busy = false;
    uint32_t slot = 0;
    uint32_t left = 0; // cycles until the STATUS word lands
    RtuRsp rsp;
  };

  RtuCore*             simobject_;
  std::vector<Staged> staging_;
  Fill fill_;
  WriteBack wb_;
  SlotPool             pool_;
  std::vector<Context> contexts_;
  RtuCore::PerfStats   perf_stats_;
  ReformationEngine    reform_;
#if VX_CFG_RTU_BVH_WIDTH == 0
  FlatWalker           flat_walker_;
#else
  Bvh4Walker           bvh4_walker_;
#endif
  MemoryEngine         mem_engine_;
  // Coherency gather: octant signature of the most recently promoted slot.
  uint8_t              last_signature_ = 0;
  uint32_t             rr_req_ = 0;   // request-channel rotation
  uint32_t             rr_exec_ = 0;  // front-end select rotation
  uint32_t             step_cycles_left_   = 0;  // cycles owed by the state in flight
};

// ════════════════════════════════════════════════════════════════════

RtuCore::RtuCore(const SimContext& ctx, const char* name, Socket* /*socket*/)
  : SimObject<RtuCore>(ctx, name)
  , rtu_req_in(this, VX_CFG_NUM_RTU_CORES, 2)
  , rtu_rsp_out(this, VX_CFG_NUM_RTU_CORES)
  , dcache_req_out(this, 1)
  , dcache_rsp_in(this, 1, 2)
  , impl_(new Impl(this))
{}

RtuCore::~RtuCore() {
  delete impl_;
}

void RtuCore::on_reset() { impl_->reset(); }
void RtuCore::on_tick()  { impl_->tick();  }

const RtuCore::PerfStats& RtuCore::perf_stats() const {
  return impl_->perf_stats();
}
