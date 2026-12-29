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
#include <util.h>

using namespace vortex;
using namespace vortex::rtu;

namespace {

// The hit-window write port: records leave the RTU one at a time, each taking
// as many cycles as its write-back walk. Returns the delivery delay of a record
// that starts walking at tick `now`.
class RecordPort {
public:
  void reset() { busy_until_ = 0; }
  uint64_t delay(uint64_t now, uint32_t cycles) {
    uint64_t start = std::max(now, busy_until_);
    busy_until_ = start + cycles;
    return busy_until_ - now;
  }
  // a reservation running late holds the port until `until`
  void hold(uint64_t until) { busy_until_ = std::max(busy_until_, until); }

private:
  uint64_t busy_until_ = 0;
};

constexpr uint32_t kRtuSrcBits = log2ceil(kRtuCoresPerRtu);

}  // namespace

// ════════════════════════════════════════════════════════════════════
// RtuCore::Impl
// ════════════════════════════════════════════════════════════════════
//
// Three arrays, the same three the hardware has.
//
// STAGING holds traces: one entry per trace handle of every core this RTU
// serves ({src, handle}). An entry fills at the arm and is released when its
// terminal record has been consumed.
//
// SLOTS walk traces. A slot owns NUM_THREADS contexts and is bound to one
// staged trace from launch to release. A trace holding no slot launches only
// when the free slots cover its warp's remaining claim (free >= min(D, P) - k
// for a warp already holding k of its core's P slots), so with P > 1 traces
// without nesting keep one traversal per core; with VX_CFG_RTU_CTX_POOL_ENABLE the
// rule is shared: a warp holding none needs more than R = min(1, P - 1) free
// and a warp holding one any free slot. A nested trace that finds no slot free
// has a parked one evicted (lazy eviction).
//
// CONTEXTS are live ray walks: context slot * NUM_THREADS + lane walks that
// lane of the slot's trace, or, with the context pool, the context the lane
// took from it (TraceEntry::lane_ctx). A context walks by demand fetch: the walker replays
// the ray, stalls on the first node line it does not hold, and the context
// requests exactly that line. The box and tri PEs are shared and issue one test
// per cycle, and the whole thing runs as a barrel scheduler over the contexts.
//
// A record leaves for the warp's hit window, which holds one record per warp:
// at once when the warp holds a single open trace, otherwise when a WAIT names
// it.

class RtuCore::Impl {
public:
  Impl(RtuCore *simobject, uint32_t socket_id)
      : simobject_(simobject)
      , socket_id_(socket_id)
      , traces_(kRtuCoresPerRtu * kRtuHandles)
      , win_last_(kRtuCoresPerRtu * VX_CFG_NUM_WARPS)
      , tslots_(VX_CFG_RTU_NUM_SLOTS, -1)
      , slot_free_at_(VX_CFG_RTU_NUM_SLOTS, 0)
      , contexts_(kRtuCtxPool)
      , ctx_held_(kRtuCtxPool, false)
      , perf_stats_()
      , mem_engine_(contexts_,
                    simobject->dcache_req_out,
                    simobject->dcache_rsp_in,
                    perf_stats_) {
    this->reset();
  }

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
                 "[rtu-stats] cb_ahs=%llu cb_chs=%llu cb_miss=%llu cb_is=%llu reform=%llu\n"
                 "[rtu-stats] evictions=%llu restores=%llu refetches=%llu leaks=%llu\n",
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
                 (unsigned long long)p.reformation_yields,
                 (unsigned long long)p.evictions,
                 (unsigned long long)p.restores,
                 (unsigned long long)p.refetches,
                 (unsigned long long)p.leaks);
  }

  void reset() {
    for (auto &te : traces_) {
      te = TraceEntry{};
    }
    // a warp's first trace takes its first entry
    for (uint32_t i = 0; i < win_last_.size(); ++i) {
      win_last_.at(i) = i % VX_CFG_NUM_WARPS;
    }
    std::fill(tslots_.begin(), tslots_.end(), -1);
    std::fill(slot_free_at_.begin(), slot_free_at_.end(), 0);
    evicting_ = -1;
    ev_acked_ = false;
    ev_rwant_ = false;
    ev_rows_done_at_ = 0;
    ev_part_ = 0;
    ev_part_at_ = 0;
    ev_part_out_ = false;
    notices_.clear();
    notice_at_.clear();
    for (auto& cx : contexts_) cx = Context{};
    live_traces_ = 0;
    bound_contexts_ = 0;
    ctx_held_.assign(contexts_.size(), false);
    held_contexts_ = 0;
    mem_engine_.reset();
    record_port_.reset();
    now_ = 0;
    // perf_stats_ survives: the MPM counters run from device reset, and every
    // kernel launch re-enters reset().
    last_signature_ = 0;
    fe_rr_ = 0;
    fe_rr_g_ = fe_rr_init();
    fe_slot_ = 0;
    box_free_at_.fill(0);
    for (auto &q : feed_take_)
      q.fill(0);
    feed_head_.fill(0);
    commit_last_ = 0;
    for (auto &q : commit_done_)
      q.fill(0);
    commit_head_.fill(0);
    coll_used_.fill(0);
    fill_busy_until_ = 0;
    fill_pick_ = -1;
    rst_pend_ = 0;
    flush_seen_ = false;
  }

  void tick() {
    ++now_;
    flush_seen_ = false;
    if (this->idle()) {
      // Host-speed shortcut, no timing effect: with no trace staged, no
      // context bound, nothing queued and nothing arriving, every stage below
      // is a no-op. The front end holds no state in flight then either: what
      // it has in its pipeline is a bound context's (Context::fe_ready_at).
      // With nothing staged no trace is asked back, so the hold drops.
      rst_pend_ = 0;
      return;
    }
    mem_engine_.drain_mem_rsp();
    drain_requests();
    finish_writes();
    progress_spills();
    sweep_orphans();
    promote_traces();
#ifdef VX_DBG_RTU_EAGER_EVICT
    evict_eager();
#endif
    run_contexts();
    mem_engine_.issue_memory();
    complete_traces();
    emit_records();
    sample_occupancy();
  }

  // The whole RTU is quiet: the staging array, the slots and the contexts are
  // empty (a slot or a context is only ever held by a staged trace), no notice
  // or spill row waits to leave, and no request or memory response is waiting.
  // The staging array is several MB at 32x32, so this is checked from counts.
  bool idle() const {
    if (live_traces_ != 0 || bound_contexts_ != 0 || evicting_ >= 0) {
      return false;
    }
    if (!notices_.empty() || !mem_engine_.spill_queue_empty()) {
      return false;
    }
    for (const auto &ch : simobject_->rtu_req_in) {
      if (!ch.empty()) {
        return false;
      }
    }
    for (const auto &ch : simobject_->dcache_rsp_in) {
      if (!ch.empty()) {
        return false;
      }
    }
    return true;
  }

  // Accept stage: drain at most one RtuReq per tick, round-robin across the
  // rtu_req_in[] channels (mirrors the OM / DXA accept stages).
  void drain_requests() {
    auto& chs = simobject_->rtu_req_in;
    for (uint32_t i = 0; i < chs.size(); ++i) {
      uint32_t cid = (rr_req_ + i) % chs.size();
      auto& ch = chs.at(cid);
      if (ch.empty()) {
        continue;
      }
      const RtuReq &req = ch.peek();
      // The bus arbiter folds the requesting core into the tag's low bits.
      uint32_t src = kRtuSrcBits ? (req.tag & ((1u << kRtuSrcBits) - 1)) : 0;
      uint32_t idx = src * kRtuHandles + req.slot_idx;
      RTU_CHECK(req.slot_idx < kRtuHandles);
      switch (req.kind) {
      case RtuReqKind::TRACE_NEW:
        accept_trace(idx, src, req);
        break;
      case RtuReqKind::CB_ACTION:
        apply_cb_action(idx, req);
        break;
      case RtuReqKind::WAIT:
        apply_wait(idx, req);
        break;
      case RtuReqKind::RESTORE:
        apply_restore(idx, req);
        break;
      }
      ch.pop();
      rr_req_ = (cid + 1) % chs.size();
      return;
    }
  }

  void accept_trace(uint32_t idx, uint32_t src, const RtuReq &req) {
    TraceEntry &te = traces_.at(idx);
    // The unit reuses a handle once the WAIT consuming its terminal has run,
    // and the arm can overtake the request that says so: an arm onto a
    // delivered trace is that consumption.
    if (te.in_use && te.state == TraceState::DELIVERED) {
      release(idx);
    }
    RTU_CHECK(!te.in_use && "RTU: arm onto a live trace entry");
    te = TraceEntry{};
    te.in_use = true;
    ++live_traces_;
    te.state = TraceState::READY;
    te.req = req;
    te.src = src;
    te.gen = req.gen;
    uint32_t first_active = uint32_t(-1);
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (te.req.tmask_bits & (uint64_t(1) << t)) {
        te.lanes[t].active = true;
        te.lanes[t].walk_needed = true;
        if (first_active == uint32_t(-1)) {
          first_active = t;
        }
      }
    }
    // Octant signature from the first active lane's ray direction.
    if (first_active != uint32_t(-1)) {
      uint8_t sig = 0;
      if (te.req.dir_x[first_active] < 0.f) {
        sig |= 0x1;
      }
      if (te.req.dir_y[first_active] < 0.f) {
        sig |= 0x2;
      }
      if (te.req.dir_z[first_active] < 0.f) {
        sig |= 0x4;
      }
      te.coh_signature = sig;
    }
    if (raylog::enabled()) {
      raylog::on_accept(this, idx, te.req);
    }
    ++perf_stats_.traces;
    perf_stats_.rays += __builtin_popcountll(te.req.tmask_bits);
    DT(3, "rtu-core accept: tag=" << te.req.tag << ", trace=" << idx);
  }

  // A WAIT names the record it wants (see RtuWaitKind). One arriving before
  // the record is ready marks it to be written when it is; one for a record
  // already in the window either consumes it or, when a later record has
  // overwritten it there, asks for it again. Lanes of one trace may read its
  // terminal in different WAITs: the trace is let go only by the WAIT whose
  // lanes were the last to read it.
  void apply_wait(uint32_t idx, const RtuReq &req) {
    TraceEntry &te = traces_.at(idx);
    if (req.wait_kind == RtuWaitKind::FLUSH) {
      apply_flush(idx);
      return;
    }
    if (!te.in_use || te.gen != req.gen) {
      return; // crossed the entry's reuse
    }
    const bool asks = (req.wait_kind != RtuWaitKind::CONSUME);
    // a record written again, from its slot or after its spill
    if (req.wait_kind == RtuWaitKind::REFETCH && (te.state == TraceState::CBWAIT || te.state == TraceState::DELIVERED)) {
      ++perf_stats_.refetches;
    }
    if (te.spilled) {
      // A spilled terminal its last readers consume needs nothing back; any
      // record a WAIT asks for has to be written from a slot again.
      if (te.state == TraceState::DELIVERED && !asks) {
        if (req.last) {
          release(idx);
        }
        return;
      }
      if (asks || te.state == TraceState::HELD) {
        request_restore(idx, &req);
      }
      return;
    }
    switch (te.state) {
    case TraceState::READY:
    case TraceState::WALKING:
      if (asks) {
        te.waited = true;
        te.wait_last = req.last;
      }
      break;
    case TraceState::HELD:
      if (asks) {
        request_write(idx, true, true, req.last);
      }
      break;
    case TraceState::WRITING:
      if (asks) {
        te.wb_waited = true;
        te.wb_last = req.last;
      }
      break;
    case TraceState::CBWAIT:
      if (req.wait_kind == RtuWaitKind::REFETCH) {
        request_write(idx, false, true, req.last);
      }
      break;
    case TraceState::DELIVERED:
      if (req.wait_kind == RtuWaitKind::REFETCH) {
        request_write(idx, false, true, req.last);
      } else if (req.last) {
        release(idx);
      }
      break;
    }
  }

  // A CONTINUE resolves the candidates of the lanes that execute it. Lanes of
  // one trace may answer in different CONTINUEs -- a ray query is per
  // invocation, and the compiler may run a warp's lanes through different
  // copies of the loop -- so a lane's verdict never waits for another's: an
  // answered lane re-walks at once, and an unanswered candidate is returned
  // again with the trace's next record.
  void apply_cb_action(uint32_t idx, const RtuReq &req) {
    TraceEntry &s = traces_.at(idx);
    if (!s.in_use || s.gen != req.gen || s.state != TraceState::CBWAIT) {
      return;
    }
    // the unit holds a spilled trace's CONTINUE until it is back
    RTU_CHECK(!s.spilled && "RTU: a CONTINUE for a spilled trace");
    // A trace brought back for this CONTINUE is served by it (the RTL unpins
    // at its first beat), even if it ends every lane and its record is held.
    s.pinned = false;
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
      // what the walk already committed: only a hit no farther than it replaces
      // it. The shader has already held its t to the ray interval it knows of
      // (closed, as reportIntersectionEXT's is), which cannot include the opaque
      // hits the walk committed on its own.
      const float new_t  = (l.cb_type == VX_RT_CB_TYPE_PROC) ? req.cb_hit_t[t] : l.cand_t;
      const bool commits = accept && (!decides || !l.hit || new_t <= l.hit_t);
      if (commits) {
        s.batch_accepted = true;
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
        // The terminal record says the hit came from a shader verdict, and a
        // procedural one at the distance its shader reported.
        l.hit_geometry = (l.cand_geometry & ~VX_RT_HIT_OPAQUE) | (decides ? VX_RT_HIT_COMMITTED_CB : 0u) | (l.cb_type == VX_RT_CB_TYPE_PROC ? VX_RT_HIT_COMMITTED_PROC : 0u);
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
      // order; TERMINATE, or an accept under TERMINATE_ON_FIRST_HIT, ends it,
      // and ABORT ends it with the candidate dropped.
      l.cb_pending = false;
      // An accepted any-hit candidate also ends the lane when its re-walk is
      // known to be empty: the walk that offered it saw every candidate up to
      // its t, and with best_t = floor_t no triangle passes cand_takes(); only
      // a procedural box entered exactly at that t could, so the trace must not
      // have reached one. A lane that owes a closest-hit callback keeps its
      // re-walk, which yields it.
      const bool chs_owed = (s.req.flags[t] & VX_RT_FLAG_ENABLE_CHS)
                         && !(s.req.flags[t] & VX_RT_FLAG_SKIP_CLOSEST_HIT);
      const bool acc_done = commits && l.cb_type == VX_RT_CB_TYPE_ANYHIT && !l.proc_seen && !chs_owed;
      const bool ends = action == VX_RT_CB_TERMINATE || (decides && action == VX_RT_CB_ABORT) || (commits && (s.req.flags[t] & VX_RT_FLAG_TERMINATE_ON_FIRST_HIT)) || acc_done;
      if (decides && !ends) {
        l.has_floor   = true;
        l.floor_t     = l.cand_t;
        l.floor_key   = l.cand_key;
        l.walk_needed = true;
      }
    }
    s.state = TraceState::READY;
    s.ready_at = now_ + (s.batch_accepted ? kRtuResumeAcceptCycles
                                          : kRtuResumeIgnoreCycles);
    s.batch_accepted = false;
    DT(3, "rtu-core cb_action applied: trace=" << idx << ", tmask=0x"
                                               << std::hex << req.tmask_bits << std::dec);
  }

  // A warp started over with this trace still open (a lane left without
  // reading its terminal): a trace with nothing in flight is let go now, any
  // other once it parks; the unit hands the handle out again on FLUSHED.
  void apply_flush(uint32_t idx) {
    TraceEntry &te = traces_.at(idx);
    flush_seen_ = true;
    if (!te.in_use) {
      notify_flushed(idx);
      return;
    }
    ++perf_stats_.leaks;
    if (te.tslot < 0) {
      release(idx);
      notify_flushed(idx);
    } else {
      te.orphan = true;
    }
  }

  void notify_flushed(uint32_t idx) {
    RtuRsp rsp;
    rsp.kind = RtuRspKind::FLUSHED;
    rsp.slot_idx = idx % kRtuHandles;
    rsp.warp_id = rsp.slot_idx % VX_CFG_NUM_WARPS;
    rsp.tag = idx / kRtuHandles; // the arbiter routes a notice by its core
    notices_.push_back(rsp);
    notice_at_.push_back(0);
  }

  void sweep_orphans() {
    for (uint32_t i = 0; i < traces_.size(); ++i) {
      TraceEntry &te = traces_.at(i);
      if (!te.in_use || !te.orphan || te.restoring || !is_parked(te)) {
        continue;
      }
      release(i);
      notify_flushed(i);
    }
  }

  void release(uint32_t idx) {
    TraceEntry &te = traces_.at(idx);
    if (te.tslot >= 0) {
      tslots_.at(te.tslot) = -1;
      // the launch rule reads the slots through a register: a freed slot is
      // seen the cycle after, and the launch is taken the cycle after that
      slot_free_at_.at(te.tslot) = now_ + kRtuSlotReuseCycles;
    }
    if (te.in_use) {
      --live_traces_;
    }
    drop_holds(te);
    te = TraceEntry{};
  }

  // The warp that owns trace `idx` holds no other open trace on this RTU.
  bool single_trace(uint32_t idx) const {
    const TraceEntry &te = traces_.at(idx);
    for (uint32_t i = 0; i < traces_.size(); ++i) {
      const TraceEntry &o = traces_.at(i);
      if (i != idx && o.in_use && o.src == te.src && o.req.warp_id == te.req.warp_id) {
        return false;
      }
    }
    return true;
  }

  // A record is ready: write it now if its warp holds no other trace or a WAIT
  // already asked for it, else hold it until one does.
  void decide_record(uint32_t idx) {
    TraceEntry &te = traces_.at(idx);
    // Unasked, a record goes only over one of its own trace's: the warp may
    // still be reading another trace's record after the WAIT that took it.
    const bool own = win_last_.at(te.src * VX_CFG_NUM_WARPS + te.req.warp_id) == (idx % kRtuHandles);
    if (!te.orphan && (te.waited || (single_trace(idx) && own))) {
      bool asked = te.waited;
      te.waited = false;
      request_write(idx, true, asked, te.wait_last);
    } else {
      te.state = TraceState::HELD;
      te.parked_at = now_;
    }
  }

  void request_write(uint32_t idx, bool fresh, bool asked, bool last) {
    TraceEntry &te = traces_.at(idx);
    if (fresh) {
      build_record(idx);
    }
    te.state = TraceState::WRITING;
    te.wb_waited = asked;
    te.wb_last = last;
    te.write_done_at = 0; // not started; emit_records starts it
  }

  // The record of the trace's current step: the next candidate batch if any
  // lane holds a candidate, else the terminal.
  void build_record(uint32_t idx) {
    TraceEntry &s = traces_.at(idx);
    RtuRsp rsp(s.req);
    int32_t anchor = -1;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (s.lanes[t].active && s.lanes[t].cb_pending) {
        anchor = int32_t(t);
        break;
      }
    }
    if (anchor >= 0) {
      // Every lane holding a candidate is returned at once, with its own SBT
      // index; the others have finished and report their terminal.
      rsp.kind = RtuRspKind::CB_YIELD;
      uint64_t cb_mask = 0;
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        const LaneState &l = s.lanes[t];
        if (!l.active || !l.cb_pending) {
          continue;
        }
        cb_mask |= (uint64_t(1) << t);
        rsp.cb_type[t] = l.cb_type;
        rsp.status[t] = (l.cb_type == VX_RT_CB_TYPE_PROC)
                            ? VX_RT_STS_YIELD_PROC
                            : VX_RT_STS_YIELD_ANYHIT;
        rsp.cb_sbt_idx[t] = l.sbt_idx;
        rsp.hit_t[t] = l.cand_t;
        rsp.hit_attr[t] = l.hit_attr;
        rsp.hit_bary_u[t] = l.cand_u;
        rsp.hit_bary_v[t] = l.cand_v;
        rsp.hit_primitive_id[t] = l.cand_prim;
        rsp.hit_geometry_index[t] = l.cand_geometry;
        rsp.hit_instance_id[t] = l.cand_instance;
        rsp.hit_instance_custom[t] = l.cand_custom;
        rsp.obj_o_x[t] = l.cand_obj_o[0];
        rsp.obj_o_y[t] = l.cand_obj_o[1];
        rsp.obj_o_z[t] = l.cand_obj_o[2];
        rsp.obj_d_x[t] = l.cand_obj_d[0];
        rsp.obj_d_y[t] = l.cand_obj_d[1];
        rsp.obj_d_z[t] = l.cand_obj_d[2];
        if (raylog::enabled()) {
          raylog::on_callback(this, idx, t, l.cb_type);
        }
      }
      rsp.cb_active_mask = cb_mask;
      report_done_lanes(s, cb_mask, rsp);
      ++perf_stats_.reformation_yields;
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        if (!(cb_mask & (uint64_t(1) << t))) {
          continue;
        }
        switch (s.lanes[t].cb_type) {
        case VX_RT_CB_TYPE_ANYHIT:
          ++perf_stats_.ahs_callbacks;
          break;
        case VX_RT_CB_TYPE_PROC:
          ++perf_stats_.is_callbacks;
          break;
        case VX_RT_CB_TYPE_CHS:
          ++perf_stats_.chs_callbacks;
          break;
        case VX_RT_CB_TYPE_MISS:
          ++perf_stats_.miss_callbacks;
          break;
        default:
          break;
        }
      }
    } else {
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
        raylog::on_terminal(this, idx, s.req, s.lanes);
      }
    }
    s.record = rsp;
  }

  // The trace's lanes without a candidate have finished: they read their
  // terminal with the candidate record.
  static void report_done_lanes(const TraceEntry &s, uint64_t cb_mask, RtuRsp &rsp) {
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      const LaneState &l = s.lanes[t];
      if ((cb_mask >> t) & 1u) {
        continue;
      }
      if (!l.active || l.cb_pending || l.walk_needed) {
        continue;
      }
      rsp.done_mask |= (uint64_t(1) << t);
      rsp.status[t] = l.hit ? VX_RT_STS_DONE_HIT : VX_RT_STS_DONE_MISS;
      rsp.hit_t[t] = l.hit ? l.hit_t : s.req.tmax[t];
      if (!l.hit) {
        continue;
      }
      rsp.hit_attr[t] = l.hit_attr;
      rsp.hit_bary_u[t] = l.hit_u;
      rsp.hit_bary_v[t] = l.hit_v;
      rsp.hit_primitive_id[t] = l.hit_prim;
      rsp.hit_instance_id[t] = l.hit_instance_id;
      rsp.hit_instance_custom[t] = l.hit_instance_custom;
      rsp.hit_geometry_index[t] = l.hit_geometry;
    }
  }

  // Start the record writes asked for, one port at a time.
  void emit_records() {
    if (simobject_->rtu_rsp_out.empty()) {
      return;
    }
    auto &port = simobject_->rtu_rsp_out.at(0);
    while (!notices_.empty() && !port.full()) {
      // A SPILLED notice is the first cycle of its eviction's walk, which
      // booked the port already (evict()); any other notice books a cycle.
      const uint64_t at = notice_at_.front();
      if (at == 0 && spill_walking()) {
        break;
      }
      port.send(notices_.front(), at ? std::max<uint64_t>(at, now_ + 1) - now_
                                     : record_port_.delay(now_, 1));
      notices_.erase(notices_.begin());
      notice_at_.erase(notice_at_.begin());
    }
    for (uint32_t i = 0; i < traces_.size(); ++i) {
      TraceEntry &te = traces_.at(i);
      if (!te.in_use || te.state != TraceState::WRITING || te.write_done_at != 0) {
        continue;
      }
      if (port.full() || spill_walking()) {
        break;
      }
      uint32_t cycles = (te.record.kind == RtuRspKind::CB_YIELD)
                            ? kRtuWbCandidateCycles
                            : kRtuWbTerminalCycles;
      uint64_t delay = record_port_.delay(now_, cycles);
      port.send(te.record, delay);
      te.write_done_at = now_ + delay;
      // The record walk reads t_max (and a candidate's object ray) back from
      // the staging RAM, ahead of a fill reading its next ray word.
      const uint32_t stg_reads = (te.record.kind == RtuRspKind::CB_YIELD)
                                     ? kRtuWbCandidateStgReads
                                     : kRtuWbTerminalStgReads;
      if (fill_busy_until_ > now_) {
        fill_busy_until_ += stg_reads;
        for (auto &cx : contexts_) {
          if (cx.valid && cx.start_at > now_) {
            cx.start_at += stg_reads;
          }
        }
      }
      win_last_.at(te.src * VX_CFG_NUM_WARPS + te.req.warp_id) = i % kRtuHandles;
      DT(3, "rtu-core record: trace=" << i << ", cand="
                                      << (te.record.kind == RtuRspKind::CB_YIELD));
    }
  }

  // A record has landed in the window. A candidate awaits its CONTINUE; a
  // terminal awaits the WAIT that consumes it, unless one already did.
  void finish_writes() {
    for (uint32_t i = 0; i < traces_.size(); ++i) {
      TraceEntry &te = traces_.at(i);
      if (!te.in_use || te.state != TraceState::WRITING) {
        continue;
      }
      if (te.write_done_at == 0 || te.write_done_at > now_) {
        continue;
      }
      // the request a restore brought the trace back for is served
      te.pinned = false;
      if (te.record.kind == RtuRspKind::CB_YIELD) {
        te.state = TraceState::CBWAIT;
        te.parked_at = now_;
      } else if (te.wb_waited && te.wb_last) {
        release(i);
      } else {
        te.state = TraceState::DELIVERED;
        te.parked_at = now_;
      }
    }
  }

  // The launch stage. A trace resuming after a CONTINUE re-walks inside the
  // slot it already holds. A fresh trace takes the lowest free slot of its
  // core's once the reservation rule admits it: the core's free slots must
  // cover the min(D, P) - k its warp could still claim, k being the slots that
  // warp already holds (shared reserve: more than kRtuSlotReserve free for a
  // warp holding none, one for a warp holding one). Fresh traces launch lowest
  // staging entry first, one at a time. A spilled trace asked back goes ahead
  // of every fresh trace of its core: while one is (until it is in again), the
  // pick grants that core no fresh trace; the hold is registered, a cycle
  // behind the restore requests. The eviction still sees the reservation rule
  // alone.
  void promote_traces() {
    for (uint32_t i = 0; i < traces_.size(); ++i) {
      TraceEntry &te = traces_.at(i);
      if (!te.in_use || te.state != TraceState::READY || te.tslot < 0) {
        continue;
      }
      if (te.ready_at > now_) {
        continue;
      }
      if (kRtuPooled && walk_lanes(te) > free_contexts()) {
        continue; // waits for the pool to take its lanes
      }
      if (!bind_lanes(i, true)) {
        decide_record(i);
      }
    }

    // One restore at a time: a spilled trace asked back
    // takes a slot only once the last restore has its rows and walk state in.
    bool rst_busy = false;
    for (const TraceEntry &te : traces_) {
      rst_busy |= te.in_use && te.restoring && te.tslot >= 0;
    }
    // The entry pick is registered: a launch takes the entry
    // its encoder chose the cycle before, the lowest ready one then, if that
    // entry is still ready now. The pick is made whether or not the fill
    // engine is free.
    const int32_t pick = fill_pick_;
    bool pick_ready = false, pick_back = false;
    fill_pick_ = -1;
    int32_t blocked = -1;
    uint32_t slot_short = 0; // the cores with an entry short of a slot, not only of contexts
    for (uint32_t i = 0; i < traces_.size(); ++i) {
      TraceEntry &te = traces_.at(i);
      if (!te.in_use || te.tslot >= 0) {
        continue;
      }
      const bool fresh = (te.state == TraceState::READY) && !te.spilled;
      const bool back = te.restoring && (evicting_ != int32_t(i)) && !rst_busy;
      if (!fresh && !back) {
        continue;
      }
      uint32_t first = te.src * kRtuSlotsPerCore;
      uint32_t free_slots = 0, held = 0;
      for (uint32_t k = first; k < first + kRtuSlotsPerCore; ++k) {
        int32_t o = tslots_.at(k);
        if (o < 0) {
          if (slot_free_at_.at(k) > now_) {
            continue;
          }
          ++free_slots;
        } else {
          held += (traces_.at(o).req.warp_id == te.req.warp_id);
        }
      }
      // the context pool: warp-atomic admission, all of a trace's lanes at
      // once (a spilled one's every active lane)
      const bool pool_short = kRtuPooled && ((fresh ? walk_lanes(te) : active_lanes(te)) > free_contexts());
      const bool slot_ok = kRtuSharedReserve ? (held != 0 || free_slots > kRtuSlotReserve)
                                             : (free_slots + held >= kRtuSlotKeep);
      if (free_slots == 0 || !slot_ok || pool_short) {
        if (blocked < 0) {
          blocked = int32_t(i);
        }
        if (free_slots == 0 || !slot_ok) {
          slot_short |= 1u << te.src;
        }
        continue;
      }
      if (fresh && ((rst_pend_ >> te.src) & 1u)) {
        continue;
      }
      if (fill_pick_ < 0) {
        fill_pick_ = int32_t(i);
      }
      if (int32_t(i) == pick) {
        pick_ready = true;
        pick_back = back;
      }
    }
    rst_pend_ = 0;
    for (const TraceEntry &te : traces_) {
      if (te.in_use && te.restoring) {
        rst_pend_ |= 1u << te.src;
      }
    }
    // no launch in the cycle a FLUSH is seen
    if (fill_busy_until_ > now_ || flush_seen_) {
      return;
    }
    if (pick_ready) {
      TraceEntry &te = traces_.at(uint32_t(pick));
      uint32_t slot = te.src * kRtuSlotsPerCore;
      while (tslots_.at(slot) >= 0 || slot_free_at_.at(slot) > now_) {
        ++slot;
      }
      tslots_.at(slot) = pick;
      te.tslot = int32_t(slot);
      if (pick_back) {
        start_restore(uint32_t(pick));
        return;
      }
      if (te.coh_signature == last_signature_) {
        ++perf_stats_.coherency_hits;
      } else {
        ++perf_stats_.coherency_misses;
      }
      last_signature_ = te.coh_signature;
      bind_lanes(uint32_t(pick), false);
      // the fill streams the lanes in one at a time
      uint64_t at = now_;
      uint32_t lane_cycles = te.req.per_lane ? kRtuFillPlLaneCycles : kRtuFillLaneCycles;
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        if (!te.lanes[t].active) {
          at += kRtuFillSkipCycles;
          continue;
        }
        at += lane_cycles;
        contexts_.at(ctx_of(te, uint32_t(slot), t)).start_at = at;
      }
      // the engine returns to idle the cycle after its last lane
      fill_busy_until_ = at + 1;
      DT(3, "rtu-core launch: trace=" << pick << ", slot=" << slot);
      return;
    }
    // a blocked entry evicts only while no entry is ready to launch
    if (fill_pick_ >= 0) {
      return;
    }
#ifndef VX_DBG_RTU_EAGER_EVICT
    if (blocked >= 0) {
      evict_for(uint32_t(blocked), (slot_short >> traces_.at(uint32_t(blocked)).src) & 1u);
    }
#else
    (void)blocked;
    (void)slot_short;
#endif
  }

  // ── Lazy eviction ───────────────────────────────────────────────────────
  // A parked trace keeps its slot. Only when a trace of a core cannot be
  // admitted while every slot of that core's partition holds a parked trace is
  // the lowest such slot's trace (one not just brought back) spilled to device
  // memory. Its slot frees once the rows are out and the unit has
  // acknowledged the SPILLED notice: a CONTINUE the unit sent before seeing it
  // reaches the trace in its slot, which calls the eviction off.

  uint64_t spill_addr(uint32_t idx, uint32_t row) const {
    const TraceEntry &te = traces_.at(idx);
    const uint64_t core = uint64_t(socket_id_) * VX_CFG_SOCKET_SIZE + te.src;
    const uint64_t rec = core * kRtuHandles + (idx % kRtuHandles);
    return spill_base_ + (rec * VX_RT_SPILL_ROWS + row) * kRtuSpillRowBytes;
  }

  // Notices share the window port with the records; they go out in order.
  // `at` (SPILLED only): the tick the notice lands, on a port cycle its
  // eviction already booked; 0 books one when it goes out.
  void notify_unit(uint32_t idx, RtuRspKind kind, uint64_t at = 0) {
    const TraceEntry &te = traces_.at(idx);
    RtuRsp rsp;
    if (te.in_use) {
      rsp = RtuRsp(te.req);
    } else {
      // Released while its eviction was under way (a WAIT consumed the
      // delivered terminal): the called-off eviction's RESTORED still names
      // its handle, as the RTL keeps the owed notice by staging index
      // (stg_ntc[ev_stg]). Built from the reset entry it named handle 0 and
      // cleared that handle's spill mark in the unit instead.
      rsp.slot_idx = idx % kRtuHandles;
      rsp.warp_id = rsp.slot_idx % VX_CFG_NUM_WARPS;
      rsp.tag = idx / kRtuHandles; // the arbiter routes a notice by its core
    }
    rsp.kind = kind;
    notices_.push_back(rsp);
    notice_at_.push_back(at);
  }

  static bool is_parked(const TraceEntry &te) {
    return te.state == TraceState::HELD || te.state == TraceState::CBWAIT || te.state == TraceState::DELIVERED;
  }

  // Short only of contexts (slot_short false), it spills only a trace that
  // holds some: one that holds none frees nothing the waiting entry needs.
  void evict_for(uint32_t waiting, bool slot_short) {
    if (evicting_ >= 0) {
      return; // one spill at a time
    }
    // Nor while a notice is owed: a called-off eviction's
    // RESTORED then always leaves before a later SPILLED of the same trace.
    if (!notices_.empty()) {
      return;
    }
    // Only a partition that has gone quiet evicts: every trace in its slots
    // parked, so none of them frees one by itself.
    const uint32_t first = traces_.at(waiting).src * kRtuSlotsPerCore;
    int32_t victim = -1;
    for (uint32_t k = first; k < first + kRtuSlotsPerCore; ++k) {
      int32_t o = tslots_.at(k);
      if (o < 0) {
        continue;
      }
      const TraceEntry &v = traces_.at(o);
      if (!is_parked(v) || v.restoring) {
        return;
      }
      if (victim < 0 && !v.pinned && (slot_short || v.held_lanes != 0)) {
        victim = o;
      }
    }
    if (victim < 0) {
      return;
    }
    evict(uint32_t(victim), waiting);
  }

#ifdef VX_DBG_RTU_EAGER_EVICT
  // A debug control, shared with the hardware: any parked trace not just brought back is
  // evicted a pseudo-random 0 to 2^VX_DBG_RTU_EAGER_EVICT_BITS - 1 cycles into
  // its parking, so evictions start across every op that can meet one.
#ifndef VX_DBG_RTU_EAGER_EVICT_BITS
#define VX_DBG_RTU_EAGER_EVICT_BITS 8
#endif
  void evict_eager() {
    if (evicting_ >= 0 || !notices_.empty()) {
      return;
    }
    for (uint32_t k = 0; k < tslots_.size(); ++k) {
      int32_t o = tslots_.at(k);
      if (o < 0) {
        continue;
      }
      const TraceEntry &v = traces_.at(o);
      if (!is_parked(v) || v.restoring || v.pinned) {
        continue;
      }
      uint64_t h = (v.parked_at + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t(o) * 0xC2B2AE3D27D4EB4Full);
      uint64_t wait = (h >> 32) & ((1ull << VX_DBG_RTU_EAGER_EVICT_BITS) - 1);
      if (now_ < v.parked_at + wait) {
        continue;
      }
      evict(uint32_t(o), uint32_t(o));
      return;
    }
  }
#endif

  void evict(uint32_t victim, uint32_t waiting) {
    (void)waiting;
    TraceEntry &v = traces_.at(victim);
    evicting_ = victim;
    ev_acked_ = false;
    ev_rwant_ = false;
    ev_state_ = v.state;
    ev_parked_ = v.parked_at;
    ev_gen_ = v.gen;
    // The walk (as the RTL's write-back walk): the SPILLED notice in its first
    // cycle, so the unit's acknowledgement is on its way while the rows go
    // out, then the rows. kRtuSpillWalkCycles counts the notice's cycle.
    const uint64_t walk = record_port_.delay(now_, kRtuSpillWalkCycles);
    const uint64_t start = now_ + walk - kRtuSpillWalkCycles;
    notify_unit(uint32_t(victim), RtuRspKind::SPILLED, start + 1);
    ev_part_ = 0;
    ev_part_at_ = start + 1 + kRtuSpillRowReadCycles;
    ev_part_out_ = false;
    ev_rows_done_at_ = UINT64_MAX;
    DT(3, "rtu-core evict: trace=" << victim << ", for=" << waiting);
  }

  // A RESTORE either acknowledges the SPILLED notice of the trace being
  // evicted, or asks for a spilled trace back for the CONTINUE the unit holds.
  // One for a trace that is not spilled (its eviction was called off) is
  // answered at once.
  void apply_restore(uint32_t idx, const RtuReq &req) {
    if (req.ack) {
      RTU_CHECK(evicting_ == int32_t(idx) && "RTU: a spill acknowledgement with no eviction");
      ev_acked_ = true;
      return;
    }
    if (evicting_ == int32_t(idx)) {
      // the unit holds a CONTINUE for the trace being evicted: it comes back
      // once the eviction commits; a call-off answers with its RESTORED
      RTU_CHECK(ev_acked_ && "RTU: a RESTORE ahead of its spill acknowledgement");
      ev_rwant_ = true;
      return;
    }
    if (traces_.at(idx).spilled) {
      request_restore(idx, nullptr);
    } else {
      notify_unit(idx, RtuRspKind::RESTORED);
    }
  }

  // A WAIT (kept in `wait`) or a RESTORE asks for a spilled trace back.
  void request_restore(uint32_t idx, const RtuReq *wait) {
    TraceEntry &te = traces_.at(idx);
    if (!te.spilled) {
      return;
    }
    if (wait) {
      te.restore_has_wait = true;
      te.restore_wait = *wait;
    }
    te.restoring = true;
  }

  void start_restore(uint32_t idx) {
    TraceEntry &te = traces_.at(idx);
    for (uint32_t r = 0; r < VX_RT_SPILL_ROWS; ++r) {
      for (uint32_t p = 0; p < kRtuSpillParts; ++p) {
        mem_engine_.queue_spill(spill_addr(idx, r) + p * kRtuSpillPartBytes,
                                kRtuSpillPartBytes, false, idx);
      }
    }
    if (kRtuPooled) {
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        if (te.lanes[t].active) {
          hold_ctx(te, t, alloc_context());
        }
      }
    }
    // the fill engine reloads the lanes' rays from staging without starting them
    uint64_t at = now_;
    uint32_t lane_cycles = te.req.per_lane ? kRtuFillPlLaneCycles : kRtuFillLaneCycles;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      at += te.lanes[t].active ? lane_cycles : kRtuFillSkipCycles;
    }
    fill_busy_until_ = at + 1;
    te.restore_fill_done = at + 1;
    DT(3, "rtu-core restore: trace=" << idx << ", slot=" << te.tslot);
  }

  // An eviction's walk still has rows to send: the record port is its until it
  // ends, however late the memory port makes it.
  bool spill_walking() const { return evicting_ >= 0 && ev_part_ < kRtuSpillWalkParts; }

  // The eviction walk writes the rows out one part per cycle, each row read out
  // of the window store first; a part the memory port does not take holds the
  // walk until it does.
  void walk_spill_rows() {
    if (!spill_walking()) {
      return;
    }
    if (ev_part_out_) {
      if (mem_engine_.spill_pending(uint32_t(evicting_)) != 0) {
        return;
      }
      // the port took it last cycle
      ev_part_out_ = false;
      ++ev_part_;
      if (ev_part_ == kRtuSpillWalkParts) {
        ev_rows_done_at_ = now_;
        record_port_.hold(now_);
        return;
      }
      ev_part_at_ = now_ + ((ev_part_ % kRtuSpillParts) == 0 ? kRtuSpillRowReadCycles : 0);
    }
    if (now_ < ev_part_at_) {
      return;
    }
    const uint32_t row = ev_part_ / kRtuSpillParts;
    const uint32_t part = ev_part_ % kRtuSpillParts;
    mem_engine_.queue_spill(spill_addr(uint32_t(evicting_), row) + part * kRtuSpillPartBytes, kRtuSpillPartBytes,
                            true, uint32_t(evicting_));
    ev_part_out_ = true;
  }

  void progress_spills() {
    walk_spill_rows();
    if (evicting_ >= 0 && ev_acked_ && now_ >= ev_rows_done_at_ && mem_engine_.spill_pending(uint32_t(evicting_)) == 0) {
      TraceEntry &v = traces_.at(evicting_);
      const bool same = v.in_use && v.gen == ev_gen_ && v.state == ev_state_ && v.parked_at == ev_parked_ && v.tslot >= 0;
      if (same) {
        drop_holds(v); // the spill record keeps the walk state
        v.spilled = true;
        slot_free_at_.at(v.tslot) = now_ + kRtuSlotReuseCycles;
        tslots_.at(v.tslot) = -1;
        v.tslot = -1;
        ++perf_stats_.evictions;
        if (ev_rwant_) {
          request_restore(uint32_t(evicting_), nullptr);
        }
      } else {
        // it moved on while its rows went out: the unit's mark is stale
        notify_unit(uint32_t(evicting_), RtuRspKind::RESTORED);
      }
      evicting_ = -1;
    }
    for (uint32_t i = 0; i < traces_.size(); ++i) {
      TraceEntry &te = traces_.at(i);
      if (!te.in_use || !te.restoring || te.tslot < 0 || te.restore_fill_done == 0) {
        continue;
      }
      if (te.restore_fill_done > now_ || mem_engine_.spill_pending(i) != 0) {
        continue;
      }
      if (te.restore_cx_done == 0) {
        bool cand = false;
        for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
          const LaneState &l = te.lanes[t];
          cand |= l.active && l.cb_pending && (l.cb_type == VX_RT_CB_TYPE_ANYHIT || l.cb_type == VX_RT_CB_TYPE_PROC);
        }
        te.restore_cx_done = cand ? now_ + kRtuRestoreCxCycles : now_;
      }
      if (te.restore_cx_done > now_) {
        continue;
      }
      if (kRtuPooled) {
        // back in: only its candidate lanes keep a context
        for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
          const LaneState &l = te.lanes[t];
          const bool cand = l.active && l.cb_pending && (l.cb_type == VX_RT_CB_TYPE_ANYHIT || l.cb_type == VX_RT_CB_TYPE_PROC);
          if (((te.held_lanes >> t) & 1) && !cand) {
            drop_hold(te, t);
          }
        }
      }
      te.restoring = false;
      te.spilled = false;
      te.pinned = true;
      te.reloaded = true;
      te.parked_at = now_; // it parks again from here
      te.restore_fill_done = 0;
      te.restore_cx_done = 0;
      ++perf_stats_.restores;
      notify_unit(i, RtuRspKind::RESTORED);
      if (te.restore_has_wait) {
        te.restore_has_wait = false;
        apply_wait(i, te.restore_wait);
      }
    }
  }

  // Bind a context to every lane of the trace that has a walk to do; false if
  // none has.
  bool bind_lanes(uint32_t idx, bool rewalk) {
    TraceEntry &te = traces_.at(idx);
    // Only a CW-BVH ray sets reciprocals up: when fresh, or reloaded from its spill
    // record. The flat RTL has no reciprocal PE; its rays open on the header fetch.
    const bool setup = (VX_CFG_RTU_BVH_WIDTH != 0) && (!rewalk || te.reloaded);
    te.reloaded = false;
    uint32_t need = 0;
    te.round_lanes = 0;
    if (kRtuPooled) {
      // a held context goes back once its CONTINUE answered without a re-walk
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        const LaneState &l = te.lanes[t];
        if (((te.held_lanes >> t) & 1) && !(l.active && l.walk_needed) && !l.cb_pending) {
          drop_hold(te, t);
        }
      }
    }
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      LaneState &l = te.lanes[t];
      if (!l.active || !l.walk_needed) {
        continue;
      }
      l.walk_needed = false;
      uint32_t ci = uint32_t(te.tslot) * VX_CFG_NUM_THREADS + t;
      if (kRtuPooled) {
        if ((te.held_lanes >> t) & 1) {
          ci = uint32_t(te.lane_ctx[t]); // the re-walk walks in its held context
          drop_hold(te, t);
        } else {
          ci = alloc_context();
          te.lane_ctx[t] = int32_t(ci);
        }
      }
      bind_context(ci, idx, t, te.req.scene_root[t], setup);
      te.round_lanes |= uint64_t(1) << t;
      ++need;
    }
    if (need == 0) {
      return false;
    }
    te.ctx_pending = need;
    te.state = TraceState::WALKING;
    te.pinned = false;
    return true;
  }

  // Context-pool helpers: the lanes a trace would take new contexts for now
  // (a held one is walked in again), its active lanes, the pool's free
  // contexts, the lowest free one, the context a lane walks in, and a lane's
  // hold across its CONTINUE.
  static uint32_t walk_lanes(const TraceEntry &te) {
    uint32_t n = 0;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      n += (te.lanes[t].active && te.lanes[t].walk_needed && !((te.held_lanes >> t) & 1));
    }
    return n;
  }
  static uint32_t active_lanes(const TraceEntry &te) {
    uint32_t n = 0;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      n += te.lanes[t].active;
    }
    return n;
  }
  uint32_t free_contexts() const { return uint32_t(contexts_.size()) - bound_contexts_ - held_contexts_; }
  uint32_t alloc_context() const {
    for (uint32_t i = 0; i < contexts_.size(); ++i) {
      if (!contexts_[i].valid && !ctx_held_[i]) {
        return i;
      }
    }
    RTU_CHECK(false && "RTU: no free context in the pool");
    return 0;
  }
  void hold_ctx(TraceEntry &te, uint32_t lane, uint32_t ci) {
    RTU_CHECK(!ctx_held_.at(ci) && "RTU: a context held twice");
    ctx_held_.at(ci) = true;
    ++held_contexts_;
    te.lane_ctx[lane] = int32_t(ci);
    te.held_lanes |= uint64_t(1) << lane;
  }
  void drop_hold(TraceEntry &te, uint32_t lane) {
    const uint32_t ci = uint32_t(te.lane_ctx[lane]);
    RTU_CHECK(ctx_held_.at(ci) && "RTU: dropping a context not held");
    ctx_held_.at(ci) = false;
    --held_contexts_;
    te.held_lanes &= ~(uint64_t(1) << lane);
  }
  void drop_holds(TraceEntry &te) {
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if ((te.held_lanes >> t) & 1) {
        drop_hold(te, t);
      }
    }
  }
  static uint32_t ctx_of(const TraceEntry &te, uint32_t slot, uint32_t lane) {
    return kRtuPooled ? uint32_t(te.lane_ctx[lane]) : slot * VX_CFG_NUM_THREADS + lane;
  }

  void bind_context(uint32_t ci, uint32_t trace, uint32_t lane,
                    uint64_t scene_root, bool setup) {
    Context &cx = contexts_.at(ci);
    RTU_CHECK(!cx.valid && "RTU: a slot's context is still walking");
    clear_context(cx);
    cx.valid = true;
    ++bound_contexts_;
    cx.trace = trace;
    cx.lane  = lane;
    cx.base_line = scene_root & kRtuLineMask;
    cx.byte_off  = uint32_t(scene_root - cx.base_line);
    // The ray opens on the reciprocal (1/dir) setup, then requests the scene
    // header. A re-walk that kept its reciprocals, and every flat ray, opens on
    // the header request.
    cx.state = CtxState::PROBE;
    cx.launch = true;
    cx.hdr = false;
    cx.setup = setup;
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
    TraceEntry &s = traces_.at(cx.trace);
    SceneView sv;
    sv.lines     = &cx.lines;
    sv.records = &cx.records;
    sv.base_line = cx.base_line;
    sv.byte_off  = cx.byte_off;
    walk_events_.clear();
    sv.events = &walk_events_;

    PerfStats walk;   // cumulative over the replayed prefix
    LaneState result = s.lanes[cx.lane];
#if VX_CFG_RTU_BVH_WIDTH == 0
    WalkResult r = flat_walker_.walk_lane(s.req, cx.lane, sv, result, walk);
#else
    WalkResult r = bvh4_walker_.walk_lane(s.req, cx.lane, sv, result, walk);
#endif

    const uint64_t pass0 = cx.chg_passes; // the walk's passes before this step
    uint32_t passes = uint32_t(walk.walk_passes - pass0);
    uint32_t parks = uint32_t(walk.walk_box_parks - cx.chg_box_parks);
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
    perf_stats_.walk_passes += passes;
    perf_stats_.walk_box_parks += parks;
    cx.chg_passes = walk.walk_passes;
    cx.chg_box_parks = walk.walk_box_parks;
    cx.chg_box     = walk.bvh_box_tests;
    cx.chg_tri     = walk.bvh_tri_tests;
    cx.chg_inst    = walk.bvh_instance_descents;
    cx.chg_restart = walk.bvh_stack_restarts;
    cx.chg_nodes   = walk.bvh_nodes_fetched;
    cx.chg_leaves  = walk.bvh_leaves_fetched;

    // What this step costs the shared front end: the pass that takes the line,
    // the walk's own passes, and the pass that requests the next line. A ray's
    // first step takes no line: it is the reciprocal setup, if any, and the
    // header request. While it waits on a PE the context is parked: its result
    // carries the context id, so the wait costs the shared front end nothing,
    // and the passes behind the park run once the result wakes it. A park
    // stretches the turn from the pass that feeds the PE to the pass its result
    // wakes by the PE's depth less one cycle; a box collection wakes its
    // context a cycle later, off a register. The rows a pass decides go to the
    // commit engine when that pass runs.
    cx.runs.clear();
    cx.run = 0;
    uint32_t placed = 0; // the step's passes the runs so far cover
    uint32_t lat = 0;
    // the run that ends at the step's pass `pos` (counted from one)
    auto run_to = [&](uint32_t pos) -> Context::StepRun & {
      RTU_CHECK(pos >= placed && "RTU: a walk event placed behind a later one");
      if (cx.runs.empty() || pos > placed) {
        RTU_CHECK(pos > placed && "RTU: a walk step parks or commits before its first pass");
        cx.runs.push_back({pos - placed});
        placed = pos;
      }
      return cx.runs.back();
    };
    auto add_park = [&](uint32_t pos, uint32_t cycles) {
      run_to(pos).lat += cycles;
      lat += cycles;
    };
    uint32_t steps = passes;
    // Fused steps (kRtuFuse): the step's last pass also requests the next
    // line, except the scene header's, which leaves the root's fetch to a pass
    // of its own (the root offset is in the line it takes).
    const bool hdr_step = cx.hdr;
    cx.hdr = false;
    bool req_fused = false;
    if (cx.launch) {
      cx.launch = false;
      cx.hdr = kRtuFuse;
      steps = 0;
      // one reciprocal issue per axis, parked on the last, then the pass that
      // takes its result
      if (cx.setup) {
        add_park(kRtuSetupPasses - 1, kRtuRecipParkLatency);
        steps = kRtuSetupPasses;
      }
      req_fused = kRtuFuse && steps != 0;
    } else {
      // Fused, the take goes into the pass that uses the line; a step that
      // only takes a line and stalls again, or whose first event falls on the
      // take, keeps its pass.
      const bool take = !kRtuFuse || passes == 0 ||
                        (cx.chg_events < walk_events_.size() && walk_events_[cx.chg_events].pass == pass0);
      if (take) {
        ++steps;
      }
      req_fused = kRtuFuse && !hdr_step;
      uint32_t fed = 0;
      for (size_t e = cx.chg_events; e < walk_events_.size(); ++e) {
        const WalkEvent &ev = walk_events_[e];
        RTU_CHECK(ev.pass >= pass0 && "RTU: a walk event replayed out of order");
        const uint32_t pos = (take ? 1 : 0) + uint32_t(ev.pass - pass0);
        switch (ev.kind) {
        case WalkEventKind::COMMIT: {
          Context::StepRun &rn = run_to(pos);
          RTU_CHECK(rn.lat == 0 && "RTU: a parked pass commits");
          rn.rows += ev.rows;
          break;
        }
        case WalkEventKind::COLL_TAKE: {
          Context::StepRun &rn = run_to(pos);
          RTU_CHECK(rn.lat == 0 && !rn.coll_take && "RTU: a parked pass takes a box collector entry");
          rn.coll_take = true;
          break;
        }
        case WalkEventKind::COLL_FREE: {
          Context::StepRun &rn = run_to(pos);
          RTU_CHECK(rn.lat == 0 && !rn.coll_take && "RTU: a box collector entry given back out of order");
          rn.coll_free = true;
          break;
        }
        case WalkEventKind::BOX_PARK:
          add_park(pos, BoxPe::pipe_depth() + ev.feed);
          if (kRtuFuse) {
            // the node's children (or a procedural leaf's one box), handed to
            // the feed lane by the pass that parks on them
            const uint32_t n = ev.feed + 1 - kRtuFeedLatency;
            run_to(pos).feed_boxes += n;
            fed += n;
          }
          break;
        case WalkEventKind::TRI_PARK:
          add_park(pos, TriPe::pipe_depth() - 1);
          break;
        case WalkEventKind::XFORM_PARK:
          add_park(pos, kRtuXformLatency - 1);
          break;
        case WalkEventKind::RECIP_PARK:
          add_park(pos, kRtuRecipParkLatency);
          break;
        }
      }
      // the lane takes a node's every child slot, an empty one included
      RTU_CHECK((!kRtuFuse || fed >= box) && "RTU: a fused step's box parks do not cover its box tests");
    }
    cx.chg_events = walk_events_.size();
    if (r.stalled && !req_fused) {
      ++steps;
    }
    if (steps > placed) {
      cx.runs.push_back({steps - placed});
    }
    DT(3, "rtu-probe: trace=" << cx.trace << ", lane=" << cx.lane << ", nodes=" << nodes
                              << ", box=" << box << ", leaves=" << leaves << ", tri=" << tri << ", inst=" << inst
                              << ", states=" << steps << ", lat=" << lat
                              << ", stalled=" << r.stalled);
    perf_stats_.walker_cycles_total += steps * kRtuStateTurnCycles + (lat ? lat + 1 : 0);

    if (r.stalled) {
      cx.req_addr   = sv.miss_line;
      cx.req_record = sv.miss_record;
      cx.req_key = sv.miss_key;
      cx.next_state = CtxState::REQ;
    } else {
      s.lanes[cx.lane] = result;   // carries cb_pending if the ray yielded
      if (raylog::enabled()) raylog::on_walk_done(cx.lines);
      cx.next_state = CtxState::DONE;
    }
    cx.state = cx.runs.empty() ? cx.next_state : CtxState::PE;
    if (cx.state == CtxState::DONE) {
      retire_context(cx);
    }
  }

  // The commit engine's queue has room for a result.
  // Each front-end lane b has a queue of its own into the one engine.
  bool commit_room(uint32_t b) const { return commit_done_[b][commit_head_[b]] < now_; }

  void queue_commit(uint32_t b, uint32_t rows) {
    commit_last_ = std::max(commit_last_, now_) + rows;
    commit_done_[b][commit_head_[b]] = commit_last_;
    commit_head_[b] = (commit_head_[b] + 1) % kRtuCommitQueueDepth;
  }

  // A feed lane's queue has room unless its last kRtuFeedQueueDepth jobs are all
  // still in it: the lane takes a job the cycle before it feeds the job's first
  // box, and the queue counts it until that cycle ends.
  bool feed_room(uint32_t b) const { return feed_take_[b][feed_head_[b]] <= now_; }

  // The last state of a run does what it does beside advancing, or, with the
  // commit queue or its feed lane's queue full, or no box collector entry free,
  // runs again; false then.
  // Front-end lane b's queue and collector bank (kRtuBoxCollectors /
  // kRtuFeWidth entries).
  bool finish_run(const Context::StepRun &rn, uint32_t b) {
    const bool coll_full = rn.coll_take && !rn.coll_free && coll_used_[b] == kRtuBoxCollectors / kRtuFeWidth;
    if (coll_full || (rn.feed_boxes != 0 && !feed_room(b)) || (rn.rows != 0 && !commit_room(b))) {
      return false;
    }
    if (rn.rows != 0) {
      queue_commit(b, rn.rows);
    }
    if (rn.coll_free) {
      RTU_CHECK(coll_used_[b] != 0 && "RTU: a box collector entry given back twice");
      --coll_used_[b];
    }
    if (rn.coll_take) {
      ++coll_used_[b];
    }
    return true;
  }

  // The traversal front end: SELECT / ALIGN / EXEC pipelined across contexts,
  // one context selected per cycle. A selected context comes
  // back to the select kRtuStateTurnCycles later, so one context alone advances a
  // state every kRtuStateTurnCycles cycles while several interleave. A context
  // parked on a PE behind a state comes back once the result wakes it; the park
  // is not front-end work and does overlap. A state that hands the commit engine
  // a result while its queue is full, or takes a box collector entry while none
  // is free, runs again a turn later.
  //
  // Selection is group-major: it picks among one group's NUM_THREADS
  // contexts, round-robin by lane, and the group it picks from was chosen the
  // cycle before among the groups that would still have a ready context once
  // that cycle's pick is taken. A group that runs dry costs one idle selection
  // before another group is picked; with a single busy group it never
  // switches. Without the context pool a group is a slot's contexts.
  void run_front_end() {
    constexpr uint32_t NT = VX_CFG_NUM_THREADS;
    const uint32_t ns = uint32_t(contexts_.size()) / NT;
    bool busy = false;

    auto ready_at = [&](const Context &cx, uint64_t t) {
      return cx.valid && cx.state == CtxState::PE && cx.run < cx.runs.size() && cx.start_at <= t &&
             cx.fe_ready_at <= t;
    };

    uint32_t base = fe_slot_ * NT;
    std::array<int32_t, kRtuFeWidth> picks;
    picks.fill(-1);
    // kRtuFeWidth front-end lanes: lane b takes the group's lanes
    // lane % kRtuFeWidth == b, each with its own round-robin
    for (uint32_t b = 0; b < kRtuFeWidth; ++b) {
      // with the pool, or more than one front-end lane, each group keeps its
      // own rotation per lane (as the RTL's per-group arbiters), so no
      // group's rotation falls into step with the group rotation
      uint32_t &rr = (kRtuPooled || kRtuFeWidth > 1) ? fe_rr_g_[fe_slot_ * kRtuFeWidth + b] : fe_rr_;
      for (uint32_t i = 0; i < NT; i += kRtuFeWidth) {
        uint32_t lane = (rr + i) % NT;
        Context &cx = contexts_[base + lane];
        if (!ready_at(cx, now_)) {
          continue;
        }
        cx.fe_ready_at = now_ + kRtuStateTurnCycles;
        Context::StepRun &rn = cx.runs[cx.run];
        const bool held = (rn.passes == 1) && !finish_run(rn, b);
        if (!held && rn.passes == 1 && rn.feed_boxes != 0) {
          feed_boxes(rn, b);
        }
        if (!held && --rn.passes == 0) {
          cx.fe_ready_at += rn.lat;
          ++cx.run;
        }
        rr = (lane + kRtuFeWidth) % NT;
        picks[b] = int32_t(base + lane);
        ++perf_stats_.front_end_busy_ticks;
        break;
      }
    }
    // the next selection's group, from the work ready then other than the
    // contexts just selected
    for (uint32_t k = 1; k <= ns; ++k) {
      uint32_t s = (fe_slot_ + k) % ns;
      bool pending = false;
      for (uint32_t lane = 0; lane < NT && !pending; ++lane) {
        if (std::find(picks.begin(), picks.end(), int32_t(s * NT + lane)) != picks.end()) {
          continue;
        }
        pending = ready_at(contexts_[s * NT + lane], now_ + 1);
      }
      if (pending) {
        fe_slot_ = s;
        break;
      }
    }

    for (uint32_t i = 0; i < contexts_.size(); ++i) {
      Context& cx = contexts_[i];
      if (!cx.valid || cx.state != CtxState::PE) continue;
      busy = true;
      if (cx.start_at > now_) {
        continue;
      }
      if (cx.run < cx.runs.size()) {
        continue; // still owes the front end
      }
      if (cx.fe_ready_at > now_) {
        continue; // its last state is still in the pipeline, or it is parked
      }
      cx.state = cx.next_state;
      if (cx.state == CtxState::DONE) {
        retire_context(cx);
      }
    }
    if (busy) ++perf_stats_.walker_busy_ticks;
  }

  // Fused steps: each pass that dispatches a node (or a procedural leaf's box)
  // hands its boxes to a feed lane, which feeds one a cycle into its box PE
  // once the boxes queued ahead of them are fed. Front-end lane b feeds PE b.
  // The wait stretches that pass's box park.
  void feed_boxes(Context::StepRun &rn, uint32_t fe_lane) {
    const uint32_t p = fe_lane;
    const uint64_t at = now_ + kRtuFeedLatency;
    const uint64_t start = std::max(at, box_free_at_[p]);
    box_free_at_[p] = start + rn.feed_boxes;
    feed_take_[p][feed_head_[p]] = start;
    feed_head_[p] = (feed_head_[p] + 1) % kRtuFeedQueueDepth;
    rn.feed_boxes = 0;
    rn.lat += uint32_t(start - at);
  }

  // A context starts over empty, keeping its step-run buffer.
  static void clear_context(Context &cx) {
    std::vector<Context::StepRun> runs = std::move(cx.runs);
    runs.clear();
    cx = Context{};
    cx.runs = std::move(runs);
  }

  // A ray that has finished releases its context immediately.
  void retire_context(Context& cx) {
    TraceEntry &s = traces_.at(cx.trace);
    RTU_CHECK(s.ctx_pending > 0 && "RTU: context retiring against an idle trace");
    --s.ctx_pending;
    const uint32_t ci = uint32_t(&cx - contexts_.data());
    const uint32_t lane = cx.lane;
    clear_context(cx);
    --bound_contexts_;
    if (kRtuPooled) {
      // a lane left with a candidate to answer for keeps its context
      const LaneState &l = s.lanes[lane];
      if (l.active && l.cb_pending && (l.cb_type == VX_RT_CB_TYPE_ANYHIT || l.cb_type == VX_RT_CB_TYPE_PROC)) {
        hold_ctx(s, lane, ci);
      }
    }
  }

  // The finalise walk of a round: the lanes that walked it to a closest-hit or
  // miss shader stage its rows.
  static uint32_t finalise_cycles(const TraceEntry &s) {
    bool chs = false, miss = false;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      const LaneState &l = s.lanes[t];
      if (((s.round_lanes >> t) & 1) == 0 || !l.active || !l.cb_pending) {
        continue;
      }
      chs |= (l.cb_type == VX_RT_CB_TYPE_CHS);
      miss |= (l.cb_type == VX_RT_CB_TYPE_MISS);
    }
    if (!chs && !miss) {
      return 0;
    }
    return kRtuFinRuns * ((chs ? kRtuFinChsCycles : 0) + (miss ? kRtuFinMissCycles : 0) + 1);
  }

  // A trace whose every ray has retired has its next record ready once the
  // commit engine has staged every row and the round is finalised.
  void complete_traces() {
    for (uint32_t i = 0; i < traces_.size(); ++i) {
      TraceEntry &s = traces_.at(i);
      if (!s.in_use || s.state != TraceState::WALKING) {
        continue;
      }
      if (s.ctx_pending != 0) {
        continue;
      }
      if (commit_last_ > now_) {
        continue; // the commit engine still stages its rows
      }
      if (!s.fin_started) {
        s.fin_started = true;
        s.fin_done_at = now_ + finalise_cycles(s);
      }
      if (s.fin_done_at > now_) {
        continue;
      }
      s.fin_started = false;
      decide_record(i);
    }
  }

  void sample_occupancy() {
    uint32_t slots_used = 0;
    for (auto o : tslots_) {
      slots_used += (o >= 0);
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
    if (slots_used != 0) {
      ++perf_stats_.rtu_busy_ticks;
    }
  }

  const RtuCore::PerfStats& perf_stats() const { return perf_stats_; }

  int dcr_write(uint32_t addr, uint32_t value) {
    switch (addr) {
    case VX_DCR_RTU_SPILL_BASE_LO:
      spill_base_ = (spill_base_ & ~0xffffffffull) | value;
      return 0;
    case VX_DCR_RTU_SPILL_BASE_HI:
      spill_base_ = (spill_base_ & 0xffffffffull) | (uint64_t(value) << 32);
      return 0;
    default:
      return 0;
    }
  }

private:
  RtuCore *simobject_;
  uint32_t socket_id_;
  uint64_t spill_base_ = 0;                 // device address of the spill region
  int32_t evicting_ = -1;                   // trace whose rows are being spilled
  bool ev_acked_ = false;                   // ... and the unit has seen its notice
  bool ev_rwant_ = false;                   // ... and holds a CONTINUE for it
  uint64_t ev_rows_done_at_ = 0;            // ... and its rows are out
  uint32_t ev_part_ = 0;                    // the row part the walk is on
  uint64_t ev_part_at_ = 0;                 // ... the cycle it reaches it
  bool ev_part_out_ = false;                // ... and it waits on the memory port
  TraceState ev_state_ = TraceState::READY; // what it was parked as
  uint64_t ev_parked_ = 0;
  uint32_t ev_gen_ = 0;
  std::vector<RtuRsp> notices_;     // spill / restore notices to send
  std::vector<uint64_t> notice_at_; // ... and each one's landing tick (0: book a cycle)
  std::vector<TraceEntry> traces_;  // staging, {src, handle}
  // The handle of the last record each {src, warp} window received.
  std::vector<uint32_t> win_last_;
  std::vector<int32_t> tslots_;        // slot -> trace entry, -1 free
  std::vector<uint64_t> slot_free_at_; // a freed slot is admissible from then
  std::vector<Context> contexts_;
  uint32_t live_traces_ = 0;    // staging entries in use
  uint32_t bound_contexts_ = 0; // contexts walking a ray
  // the context pool: contexts a lane holds across its CONTINUE
  std::vector<bool> ctx_held_;
  uint32_t held_contexts_ = 0;
  RtuCore::PerfStats perf_stats_;
  RecordPort record_port_;
  uint64_t now_ = 0; // RTU ticks since reset
#if VX_CFG_RTU_BVH_WIDTH == 0
  FlatWalker flat_walker_;
#else
  Bvh4Walker bvh4_walker_;
#endif
  MemoryEngine mem_engine_;
  // Coherency gather: octant signature of the most recently launched trace.
  uint8_t last_signature_ = 0;
  uint32_t rr_req_ = 0;          // request-channel rotation
  uint32_t fe_slot_ = 0;         // slot the front end selects from
  uint32_t fe_rr_ = 0;           // front-end lane rotation
  // per group and front-end lane, with the pool or more than one lane: lane b
  // starts at b
  static std::vector<uint32_t> fe_rr_init() {
    std::vector<uint32_t> v(kRtuCtxPool / VX_CFG_NUM_THREADS * kRtuFeWidth);
    for (size_t i = 0; i < v.size(); ++i) {
      v[i] = uint32_t(i % kRtuFeWidth);
    }
    return v;
  }
  std::vector<uint32_t> fe_rr_g_ = fe_rr_init();
  // the tick each box PE's feed is free
  std::array<uint64_t, kRtuBoxPes> box_free_at_{};
  // the first-box tick of each of the last kRtuFeedQueueDepth jobs queued on
  // each feed lane, oldest at feed_head_
  std::array<std::array<uint64_t, kRtuFeedQueueDepth>, kRtuBoxPes> feed_take_{};
  std::array<uint32_t, kRtuBoxPes> feed_head_{};
  uint64_t commit_last_ = 0;     // the commit engine's last queued row
  // The tick each of the last kRtuCommitQueueDepth results queued for the commit
  // engine leaves its lane's queue (its last row), oldest at commit_head_.
  std::array<std::array<uint64_t, kRtuCommitQueueDepth>, kRtuFeWidth> commit_done_{};
  std::array<uint32_t, kRtuFeWidth> commit_head_{};
  std::array<uint32_t, kRtuFeWidth> coll_used_{}; // box collector entries taken, per bank
  std::vector<WalkEvent> walk_events_; // a probe's replayed walk
  uint64_t fill_busy_until_ = 0; // the fill engine streams one trace at a time
  int32_t fill_pick_ = -1;       // the registered entry pick
  uint32_t rst_pend_ = 0;        // per core: a trace asked back holds fresh ones off
  bool flush_seen_ = false;
};

// ════════════════════════════════════════════════════════════════════

RtuCore::RtuCore(const SimContext &ctx, const char *name, Socket *socket)
    : SimObject<RtuCore>(ctx, name)
    , rtu_req_in(this, VX_CFG_NUM_RTU_CORES, 2)
    , rtu_rsp_out(this, VX_CFG_NUM_RTU_CORES)
    , dcache_req_out(this, 1)
    , dcache_rsp_in(this, 1, 2)
    , impl_(new Impl(this, socket->id())) {}

int RtuCore::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

RtuCore::~RtuCore() {
  delete impl_;
}

void RtuCore::on_reset() { impl_->reset(); }
void RtuCore::on_tick()  { impl_->tick();  }

const RtuCore::PerfStats& RtuCore::perf_stats() const {
  return impl_->perf_stats();
}
