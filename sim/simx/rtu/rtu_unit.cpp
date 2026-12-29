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

#include "rtu_unit.h"
#include "constants.h"
#include "core.h"
#include "debug.h"
#include "scheduler.h"
#include <cassert>
#include <cstring>
#include <util.h> // log2ceil (uop uuid derivation)

using namespace vortex;
using namespace vortex::rtu;

namespace {
inline float bits_to_float(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}
inline uint32_t float_to_bits(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(float));
  return bits;
}
// Low 32 bits of an FP source operand = the raw f32 bits (Zfinx).
inline uint32_t fp_src_bits(const instr_trace_t *trace, uint32_t src, uint32_t t) {
  return static_cast<uint32_t>(trace->src_data[src].at(t).u64 & 0xffffffffu);
}
constexpr uint32_t kHandleMask = (1u << VX_RT_CB_HANDLE_BITS) - 1;
constexpr uint32_t kActionMask = (1u << VX_RT_CB_HANDLE_SHIFT) - 1;

// The scene base rides the arm doorbell as a device address, MEM_ADDR_WIDTH wide.
constexpr uint64_t kSceneAddrMask = (VX_CFG_MEM_ADDR_WIDTH >= 64)
                                        ? ~uint64_t(0)
                                        : ((uint64_t(1) << VX_CFG_MEM_ADDR_WIDTH) - 1);
} // namespace

void RtuUnit::stage_payload_ptr(RtuWindow::LaneRegs &lregs, uint64_t payload) {
  lregs[VX_RT_PAYLOAD_PTR_LO] = uint32_t(payload);
#ifdef VX_CFG_XLEN_64
  lregs[VX_RT_PAYLOAD_PTR_LO + 1] = uint32_t(payload >> 32);
#endif
}

RtuUnit::RtuUnit(Core *core, SimPortOut<RtuReq> &req_out, RtuWindow &window, uint32_t bus_delay)
    : window_(window)
    , core_(core)
    , req_out_(req_out)
    , bus_delay_(bus_delay) {}

// A handle is warp-uniform, so it is read from the first active lane.
uint32_t RtuUnit::first_lane_src(const instr_trace_t *trace, uint32_t src) {
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (trace->tmask.test(t)) {
      return static_cast<uint32_t>(trace->src_data[src].at(t).u);
    }
  }
  return 0;
}

// The warp takes its first free staging entry. Entries are the warp's alone,
// so its traces never wait on another warp's.
int32_t RtuUnit::free_handle(uint32_t wid) const {
  for (uint32_t j = 0; j < kRtuTraceDepth; ++j) {
    if (handles_.at(j * VX_CFG_NUM_WARPS + wid).flushing) {
      return -1;
    }
  }
  for (uint32_t j = 0; j < kRtuTraceDepth; ++j) {
    uint32_t hnd = j * VX_CFG_NUM_WARPS + wid;
    if (!handles_.at(hnd).open && !handles_.at(hnd).freeing) {
      return int32_t(hnd);
    }
  }
  return -1;
}

bool RtuUnit::reserve_trace(uint32_t wid) {
  auto &ws = warps_.at(wid);
  if (ws.resv < 0) {
    ws.resv = free_handle(wid);
  }
  return ws.resv >= 0;
}

bool RtuUnit::op_ready(const instr_trace_t *trace, uint32_t block_id) const {
  const auto &bs = blocks_.at(block_id);
  switch (std::get<GfxwType>(trace->op_type)) {
  case GfxwType::TRACE: {
    auto args = std::get<IntrGfxwArgs>(trace->instr_ptr->get_args());
    return args.uop != 0 || warps_.at(trace->wid).resv >= 0 || free_handle(trace->wid) >= 0;
  }
  case GfxwType::WAIT: {
    uint32_t hnd = first_lane_src(trace, 0) & kHandleMask;
    return !(bs.cont_held && bs.cont_buf.slot_idx == hnd);
  }
  case GfxwType::CB_RET: {
    uint32_t hnd = (first_lane_src(trace, 0) >> VX_RT_CB_HANDLE_SHIFT) & kHandleMask;
    return hnd >= kRtuHandles || !handles_.at(hnd).cand_open || !handles_.at(hnd).spilled || !bs.cont_held;
  }
  default:
    return true;
  }
}

void RtuUnit::release(uint32_t handle) {
  auto &h = handles_.at(handle);
  h.open = false;
  h.freeing = true;
  any_freeing_ = true;
  h.cand_open = false;
  h.rec_seen = false;
}

// One request beat a cycle, as the unit's req port: requests sent in one
// cycle would otherwise reach the RTU in no particular order.
bool RtuUnit::req_busy() const {
  return req_sent_ || req_out_.full();
}

void RtuUnit::req_send(const RtuReq &req) {
  req_out_.send(req, 1 + bus_delay_);
  req_sent_ = true;
}

void RtuUnit::tick(const WarpMask &starts) {
  req_sent_ = false;
  if (any_freeing_) {
    for (auto &h : handles_) {
      h.freeing = false;
    }
    any_freeing_ = false;
  }
  // A warp that starts over finds no trace of its own still open: a lane
  // that left without reading its terminal leaked it, so it is flushed, and
  // the warp traces again once the RTU has let it go.
  for (uint32_t w = 0; starts.any() && w < VX_CFG_NUM_WARPS; ++w) {
    if (!starts.test(w)) {
      continue;
    }
    for (uint32_t j = 0; j < kRtuTraceDepth; ++j) {
      uint32_t hnd = j * VX_CFG_NUM_WARPS + w;
      auto &h = handles_.at(hnd);
      if (!h.open || h.flushing) {
        continue;
      }
      h.flushing = true;
      auto &bs = block_of(w);
      bs.flush_q.push_back(hnd);
      if (bs.cont_held && bs.cont_buf.slot_idx == hnd) {
        bs.cont_held = false;
        bs.rst_pend = false;
      }
    }
  }
}

bool RtuUnit::replay_ready(const BlockState &bs) const {
  return bs.cont_held && !bs.rst_pend && !handles_.at(bs.cont_buf.slot_idx).spilled;
}

bool RtuUnit::side_pending(uint32_t block_id) const {
  const auto &bs = blocks_.at(block_id);
  return bs.ack_pend || bs.rst_pend || !bs.flush_q.empty() || replay_ready(bs);
}

bool RtuUnit::send_side(uint32_t block_id) {
  if (req_busy()) {
    return false;
  }
  auto &bs = blocks_.at(block_id);
  // the acknowledgement of a SPILLED notice goes behind every CONTINUE its
  // block sent before it
  if (bs.ack_pend) {
    req_send(bs.ack_req);
    bs.ack_pend = false;
    return true;
  }
  if (bs.rst_pend) {
    req_send(bs.rst_req);
    bs.rst_pend = false;
    return true;
  }
  if (!bs.flush_q.empty()) {
    uint32_t hnd = bs.flush_q.front();
    bs.flush_q.erase(bs.flush_q.begin());
    RtuReq req;
    req.kind = RtuReqKind::WAIT;
    req.wait_kind = RtuWaitKind::FLUSH;
    req.warp_id = hnd % VX_CFG_NUM_WARPS;
    req.slot_idx = hnd;
    req.gen = handles_.at(hnd).gen;
    req_send(req);
    return true;
  }
  // a held CONTINUE replays once its trace is back
  if (replay_ready(bs)) {
    req_send(bs.cont_buf);
    bs.cont_held = false;
    return true;
  }
  return false;
}

bool RtuUnit::wait_would_complete(const instr_trace_t *trace) const {
  const auto &ws = warps_.at(trace->wid);
  return ws.resp_ready && ws.resp_hnd == first_lane_src(trace, 0);
}

// The WAIT returns the per-lane status the record wrote into the window. Its
// lanes whose status is terminal have read it; once every lane of the trace
// has, a terminal record releases the handle.
void RtuUnit::complete_wait(instr_trace_t *trace) {
  const auto &wregs = window_.warp(trace->wid);
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    trace->dst_data[t].u = trace->tmask.test(t) ? wregs.at(t)[VX_RT_STATUS] : 0;
  }
  auto &ws = warps_.at(trace->wid);
  ws.resp_ready = false;
  auto &h = handles_.at(ws.resp_hnd);
  h.unread &= ~(uint64_t(trace->tmask.to_ullong()) & ws.resp_term);
  if (!ws.resp_cand && h.unread == 0) {
    release(ws.resp_hnd);
  }
}

bool RtuUnit::process_wait(instr_trace_t *trace, uint32_t block_id, instr_trace_t **done) {
  *done = nullptr;
  uint32_t wid = trace->wid;
  auto &ws = warps_.at(wid);
  RTU_CHECK(!ws.wait_pend && "a warp parks one WAIT at a time");
  if (req_busy()) {
    return false;
  }
  uint32_t hnd = first_lane_src(trace, 0) & kHandleMask;
  RTU_CHECK(hnd < kRtuHandles);
  const auto &h = handles_.at(hnd);
  const auto &bs = block_at(block_id, wid);
  if (bs.cont_held && bs.cont_buf.slot_idx == hnd) {
    return false; // its CONTINUE has to reach the RTU first
  }
  bool present = ws.resp_ready && ws.resp_hnd == hnd;
  RtuReq req;
  req.kind = RtuReqKind::WAIT;
  req.uuid = trace->uuid;
  req.tag = uint32_t(trace->uuid);
  req.warp_id = wid;
  req.slot_idx = hnd;
  req.gen = h.gen;
  req.wait_kind = present      ? RtuWaitKind::CONSUME
                  : h.rec_seen ? RtuWaitKind::REFETCH
                               : RtuWaitKind::FETCH;
  req.last = (h.unread & ~uint64_t(trace->tmask.to_ullong())) == 0;
  req_send(req);
  if (present) {
    complete_wait(trace);
    *done = trace;
  } else {
    ws.wait_pend = true;
    ws.wait_hnd = hnd;
    ws.wait_trace = trace;
    ws.wait_block = block_id;
  }
  DT(3, "rtu-wait: core=" << core_->id() << ", wid=" << wid << ", handle=" << hnd
                          << ", kind=" << int(req.wait_kind));
  return true;
}

bool RtuUnit::record_would_writeback(const RtuRsp &rsp, uint32_t *out_block_id) const {
  if (rsp.kind != RtuRspKind::TERMINAL && rsp.kind != RtuRspKind::CB_YIELD) {
    return false;
  }
  const auto &ws = warps_.at(rsp.warp_id);
  if (!ws.wait_pend || ws.wait_hnd != rsp.slot_idx) {
    return false;
  }
  if (out_block_id) {
    *out_block_id = ws.wait_block;
  }
  return true;
}

RtuUnit::PendingWriteback RtuUnit::on_record(const RtuRsp &rsp) {
  uint32_t wid = rsp.warp_id;
  uint32_t hnd = rsp.slot_idx;
  // A notice, not a record: the trace left its slot, or came back to one.
  if (rsp.kind == RtuRspKind::FLUSHED) {
    auto &h = handles_.at(hnd);
    release(hnd);
    h.unread = 0;
    h.spilled = false;
    h.flushing = false;
    auto &ws = warps_.at(wid);
    if (ws.resp_ready && ws.resp_hnd == hnd) {
      ws.resp_ready = false;
    }
    return {nullptr, 0};
  }
  if (rsp.kind == RtuRspKind::SPILLED || rsp.kind == RtuRspKind::RESTORED) {
    handles_.at(hnd).spilled = (rsp.kind == RtuRspKind::SPILLED);
    if (rsp.kind == RtuRspKind::SPILLED) {
      auto &bs = block_of(wid);
      RTU_CHECK(!bs.ack_pend && "the RTU evicts one trace at a time");
      bs.ack_pend = true;
      bs.ack_req = RtuReq();
      bs.ack_req.kind = RtuReqKind::RESTORE;
      bs.ack_req.ack = true;
      bs.ack_req.uuid = rsp.uuid;
      bs.ack_req.tag = uint32_t(rsp.uuid);
      bs.ack_req.warp_id = wid;
      bs.ack_req.slot_idx = hnd;
      bs.ack_req.gen = handles_.at(hnd).gen;
    }
    return {nullptr, 0};
  }
  const bool is_candidate = (rsp.kind == RtuRspKind::CB_YIELD);
  if (is_candidate) {
    apply_callback_payload(rsp);
  } else {
    apply_response(rsp);
  }
  write_window_status(rsp);
  auto &ws = warps_.at(wid);
  ws.resp_ready = true;
  ws.resp_hnd = hnd;
  ws.resp_cand = is_candidate;
  ws.resp_term = 0;
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (rsp.status[t] == VX_RT_STS_DONE_HIT || rsp.status[t] == VX_RT_STS_DONE_MISS) {
      ws.resp_term |= uint64_t(1) << t;
    }
  }
  auto &h = handles_.at(hnd);
  h.rec_seen = true;
  h.cand_open = is_candidate;
  if (is_candidate) {
    h.cand_mask = rsp.cb_active_mask;
  }
  DT(3, "rtu-record: core=" << core_->id() << ", wid=" << wid << ", handle=" << hnd
                            << ", cand=" << is_candidate);
  if (!ws.wait_pend || ws.wait_hnd != hnd) {
    return {nullptr, 0};
  }
  ws.wait_pend = false;
  complete_wait(ws.wait_trace);
  return {ws.wait_trace, ws.wait_block};
}

// Per-lane status of a record, for the lanes of its trace: a terminal reports
// each lane's own DONE_* code; a candidate reports YIELD_* for the lanes holding
// a candidate and DONE_* for the lanes that have finished, which leave the
// warp's loop now.
void RtuUnit::write_window_status(const RtuRsp &rsp) {
  auto &wregs = window_.warp(rsp.warp_id);
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if ((rsp.lane_mask >> t) & 1u) {
      wregs.at(t)[VX_RT_STATUS] = rsp.status[t];
    }
  }
}

instr_trace_t* RtuUnit::process_cb_ret(instr_trace_t* trace, uint32_t block_id) {
  // vx_rt_continue answers the candidates of the trace its rs1 names, for the
  // lanes that execute it: a candidate lane not executing it is answered by a
  // later CONTINUE. A CONTINUE with no open candidate retires as a no-op.
  uint32_t wid = trace->wid;
  uint32_t hnd = (first_lane_src(trace, 0) >> VX_RT_CB_HANDLE_SHIFT) & kHandleMask;
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    trace->dst_data[t].u = 0; // no writeback
  }
  if (hnd >= kRtuHandles || !handles_.at(hnd).cand_open) {
    return trace;
  }
  if (req_busy()) {
    return nullptr;
  }
  auto &h = handles_.at(hnd);
  auto &bs = block_at(block_id, wid);
  // A CONTINUE to a spilled trace waits in its block's one CONTINUE buffer
  // while a RESTORE brings the trace back; a second one of that block waits
  // here. Its RESTORE goes out behind the acknowledgement of the SPILLED
  // notice (send_side sends the acknowledgement first), or the RTU would take it
  // for a trace whose eviction was called off.
  if (h.spilled && bs.cont_held) {
    return nullptr;
  }
  RtuReq req;
  req.kind     = RtuReqKind::CB_ACTION;
  req.uuid     = trace->uuid;
  req.tag      = uint32_t(trace->uuid);
  req.trace    = trace;
  req.block_id = block_id;
  req.warp_id = wid;
  req.slot_idx = hnd;
  req.gen = h.gen;
  uint64_t bits = 0;
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (!trace->tmask.test(t) || ((h.cand_mask >> t) & 1u) == 0) {
      continue;
    }
    bits |= (uint64_t(1) << t);
    req.cb_action[t] = static_cast<uint32_t>(trace->src_data[0].at(t).u) & kActionMask;
    // The shader's verdict carries its OWN hit distance (rs2, FP) and
    // hitAttribute (rs3) — that is why the RTU never has to read the window back.
    req.cb_hit_t[t] = bits_to_float(fp_src_bits(trace, 1, t));
    req.cb_attr[t] = static_cast<uint32_t>(trace->src_data[2].at(t).u);
  }
  req.tmask_bits = bits;
  if (h.spilled) {
    RtuReq restore;
    restore.kind = RtuReqKind::RESTORE;
    restore.uuid = trace->uuid;
    restore.tag = uint32_t(trace->uuid);
    restore.warp_id = wid;
    restore.slot_idx = hnd;
    restore.gen = h.gen;
    bs.rst_req = restore;
    bs.rst_pend = true;
    bs.cont_held = true;
    bs.cont_buf = req;
  } else {
    req_send(req);
  }
  h.cand_open = false;
  h.rec_seen = false;
  DT(3, "rtu-cb_ret submit: core=" << core_->id() << ", wid=" << wid
                                   << ", handle=" << hnd << ", tmask=0x" << std::hex << bits << std::dec);
  return trace;
}

void RtuUnit::apply_response(const RtuRsp& rsp) {
  // A terminal record covers the lanes of its trace.
  auto& wregs = window_.warp(rsp.warp_id);
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (((rsp.lane_mask >> t) & 1u) == 0) {
      continue;
    }
    auto& lregs = wregs.at(t);
    // Written by the RTU, not by any instruction: the payload pointer rode the
    // arm and the hitAttribute rode the CONTINUE that accepted this hit.
    stage_payload_ptr(lregs, rsp.payload);
    lregs[VX_RT_HIT_ATTR_0]         = rsp.hit_attr[t];
    lregs[VX_RT_HIT_T]              = float_to_bits(rsp.hit_t[t]);
    lregs[VX_RT_HIT_BARY_U]         = float_to_bits(rsp.hit_bary_u[t]);
    lregs[VX_RT_HIT_BARY_V]         = float_to_bits(rsp.hit_bary_v[t]);
    lregs[VX_RT_HIT_PRIMITIVE_ID]   = rsp.hit_primitive_id[t];
    lregs[VX_RT_HIT_INSTANCE_ID]    = rsp.hit_instance_id[t];
    lregs[VX_RT_HIT_INSTANCE_CUSTOM] = rsp.hit_instance_custom[t];
    lregs[VX_RT_HIT_GEOMETRY_INDEX] = rsp.hit_geometry_index[t];
    // Committed hit's object-space ray, for a CHS / post-wait read of
    // gl_ObjectRay{Origin,Direction}EXT.
    lregs[VX_RT_OBJECT_RAY_ORIGIN + 0]    = float_to_bits(rsp.obj_o_x[t]);
    lregs[VX_RT_OBJECT_RAY_ORIGIN + 1]    = float_to_bits(rsp.obj_o_y[t]);
    lregs[VX_RT_OBJECT_RAY_ORIGIN + 2]    = float_to_bits(rsp.obj_o_z[t]);
    lregs[VX_RT_OBJECT_RAY_DIRECTION + 0] = float_to_bits(rsp.obj_d_x[t]);
    lregs[VX_RT_OBJECT_RAY_DIRECTION + 1] = float_to_bits(rsp.obj_d_y[t]);
    lregs[VX_RT_OBJECT_RAY_DIRECTION + 2] = float_to_bits(rsp.obj_d_z[t]);
  }
}

void RtuUnit::apply_callback_payload(const RtuRsp& rsp) {
  // Stage candidate-hit attrs + cb_type + handle into the window for the lanes
  // whose rays yielded; a lane whose walk has ended reads its terminal hit.
  auto& wregs = window_.warp(rsp.warp_id);
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if ((rsp.done_mask >> t) & 1u) {
      // A lane that has finished reads its terminal hit now, with the words a
      // record writes for every lane of its trace.
      auto &lregs = wregs.at(t);
      stage_payload_ptr(lregs, rsp.payload);
      lregs[VX_RT_HIT_ATTR_0] = rsp.hit_attr[t];
      lregs[VX_RT_HIT_T] = float_to_bits(rsp.hit_t[t]);
      lregs[VX_RT_HIT_BARY_U] = float_to_bits(rsp.hit_bary_u[t]);
      lregs[VX_RT_HIT_BARY_V] = float_to_bits(rsp.hit_bary_v[t]);
      lregs[VX_RT_HIT_PRIMITIVE_ID] = rsp.hit_primitive_id[t];
      lregs[VX_RT_HIT_INSTANCE_ID] = rsp.hit_instance_id[t];
      lregs[VX_RT_HIT_INSTANCE_CUSTOM] = rsp.hit_instance_custom[t];
      lregs[VX_RT_HIT_GEOMETRY_INDEX] = rsp.hit_geometry_index[t];
      continue;
    }
    if (((rsp.cb_active_mask >> t) & 1u) == 0) continue;
    auto& lregs = wregs.at(t);
    // The callback shaders read the tracing shader's payload pointer, and they
    // are a different shader — it cannot reach them any other way. A closest-hit
    // shader likewise reads the accepted hit's attribute.
    stage_payload_ptr(lregs, rsp.payload);
    lregs[VX_RT_HIT_ATTR_0]         = rsp.hit_attr[t];
    lregs[VX_RT_HIT_T]              = float_to_bits(rsp.hit_t[t]);
    lregs[VX_RT_HIT_BARY_U]         = float_to_bits(rsp.hit_bary_u[t]);
    lregs[VX_RT_HIT_BARY_V]         = float_to_bits(rsp.hit_bary_v[t]);
    lregs[VX_RT_HIT_PRIMITIVE_ID]   = rsp.hit_primitive_id[t];
    lregs[VX_RT_HIT_INSTANCE_ID]    = rsp.hit_instance_id[t];
    lregs[VX_RT_HIT_INSTANCE_CUSTOM] = rsp.hit_instance_custom[t];
    lregs[VX_RT_HIT_GEOMETRY_INDEX] = rsp.hit_geometry_index[t];
    lregs[VX_RT_CB_TYPE]            = rsp.cb_type[t];
    lregs[VX_RT_CB_HANDLE] = rsp.slot_idx;
    lregs[VX_RT_HIT_SBT_IDX]        = rsp.cb_sbt_idx[t];
    // Candidate's object-space ray, so the AHS/IS dispatcher can read
    // gl_ObjectRay{Origin,Direction}EXT before computing the
    // procedural intersection.
    lregs[VX_RT_OBJECT_RAY_ORIGIN + 0]    = float_to_bits(rsp.obj_o_x[t]);
    lregs[VX_RT_OBJECT_RAY_ORIGIN + 1]    = float_to_bits(rsp.obj_o_y[t]);
    lregs[VX_RT_OBJECT_RAY_ORIGIN + 2]    = float_to_bits(rsp.obj_o_z[t]);
    lregs[VX_RT_OBJECT_RAY_DIRECTION + 0] = float_to_bits(rsp.obj_d_x[t]);
    lregs[VX_RT_OBJECT_RAY_DIRECTION + 1] = float_to_bits(rsp.obj_d_y[t]);
    lregs[VX_RT_OBJECT_RAY_DIRECTION + 2] = float_to_bits(rsp.obj_d_z[t]);
  }
}

///////////////////////////////////////////////////////////////////////////////
// Macro-op micro-op generator + the per-uop TRACE / WAIT handlers.
///////////////////////////////////////////////////////////////////////////////


uint32_t RtuUopGen::uop_count(const Instr& instr) {
  if (instr.get_fu_type() != FUType::SFU)
    return 1;
  auto op = instr.get_op_type();
  if (auto rtu_p = std::get_if<GfxwType>(&op)) {
    if (*rtu_p == GfxwType::TRACE)  return 4;  // 1 GP config + 3 FP ray
    if (*rtu_p == GfxwType::GETWF || *rtu_p == GfxwType::GETW) {
      auto args = std::get<IntrGfxwArgs>(instr.get_args());  // one uop per slot
      return args.count ? args.count : 1;
    }
  }
  return 1;
}

Instr::Ptr RtuUopGen::get(const Instr& macro_instr, uint32_t uop_index) {
  auto rtu_type = std::get<GfxwType>(macro_instr.get_op_type());
  uint64_t parent_uuid = macro_instr.get_uuid();
  uint32_t total = uop_count(macro_instr);

  uint32_t uuid_hi = (parent_uuid >> 32) & 0xffffffff;
  uint32_t uuid_lo = parent_uuid & 0xffffffff;
  uint32_t steps_shift = (total > 1) ? (32 - log2ceil(total)) : 0;
  uint64_t uop_uuid = (uint64_t(uuid_hi) << 32) | ((uop_index << steps_shift) | uuid_lo);

  auto uop = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::SFU);
  uop->set_parent_uuid(parent_uuid);
  uop->set_op_type(rtu_type);

  auto macro_args = std::get<IntrGfxwArgs>(macro_instr.get_args());
  IntrGfxwArgs args{};
  args.uop = uop_index;
  args.slot = macro_args.slot;
  args.count = macro_args.count;
  args.pl = macro_args.pl;
  uop->set_args(args);

  uint32_t rd_idx  = macro_instr.get_dest_reg().idx;   // handle / status / window base
  uint32_t rs1_idx = macro_instr.get_src_reg(0).idx;   // config / handle

  if (rtu_type == GfxwType::GETWF || rtu_type == GfxwType::GETW) {
    // Windowed read: uop i writes window slot (start+i) into reg (rd_base + i),
    // the register number wrapping as the hardware's does; the uop that lands
    // on x0 writes nothing. No source operands — the data comes from the RTU
    // regfile. GETWF -> a single (sign-extended), GETW -> raw.
    uop->set_dest_reg((rd_idx + uop_index) % MAX_NUM_REGS,
                      rtu_type == GfxwType::GETWF ? FpRegType : RegType::Integer);
  } else if (rtu_type == GfxwType::TRACE) {
    // the a0..a7 ray window (RTU_RAY_REG up) streamed three regs per uop.
    switch (uop_index) {
    case 0: // GP config: read rs1 lanes (and the per-lane config), write handle.
      uop->set_dest_reg(rd_idx, RegType::Integer);
      uop->set_src_reg(0, rs1_idx, RegType::Integer);
      if (macro_args.pl) {
        uop->set_src_reg(1, macro_instr.get_src_reg(1).idx, RegType::Integer);
        uop->set_src_reg(2, macro_instr.get_src_reg(2).idx, RegType::Integer);
      }
      break;
    case 1: // origin.xyz <- a0,a1,a2
      uop->set_src_reg(0, RTU_RAY_REG + 0, FpRegType);
      uop->set_src_reg(1, RTU_RAY_REG + 1, FpRegType);
      uop->set_src_reg(2, RTU_RAY_REG + 2, FpRegType);
      break;
    case 2: // dir.xyz <- a3,a4,a5
      uop->set_src_reg(0, RTU_RAY_REG + 3, FpRegType);
      uop->set_src_reg(1, RTU_RAY_REG + 4, FpRegType);
      uop->set_src_reg(2, RTU_RAY_REG + 5, FpRegType);
      break;
    case 3: // tmin,tmax <- a6,a7 (then arm)
      uop->set_src_reg(0, RTU_RAY_REG + 6, FpRegType);
      uop->set_src_reg(1, RTU_RAY_REG + 7, FpRegType);
      break;
    default:
      std::abort();
    }
    // The RTU takes one ray at a time: no other warp of the issue slot issues
    // between its beats.
    uop->set_fu_lock(uop_index == 0);
    uop->set_fu_unlock(uop_index == total - 1);
  } else {
    std::abort();  // only TRACE / GETWF / GETW are SFU macro-ops
  }
  // Windowed reads carry an optional scoreboard-chain source on rs1 (x0 = none):
  // vx_rt_wait sets it to the WAIT status so the window issues only after the
  // block retired and apply_response staged the hit. In-trap callback reads
  // (vx_rt_get_objray) leave it x0 — the dispatcher already runs post-yield.
  if (rtu_type == GfxwType::GETWF || rtu_type == GfxwType::GETW) {
    uop->set_src_reg(0, rs1_idx, RegType::Integer);
  }
  return uop;
}

// The first lane of the first ALU packet with an active lane. WGATHER writes
// every lane of each packet the ALU executes, and the ALU does not execute an
// all-masked packet, so that packet holds the gathered arguments.
static uint32_t wgather_arg_base(const ThreadMask &tmask) {
  if (VX_CFG_NUM_ALU_LANES >= VX_CFG_NUM_THREADS) {
    return 0;
  }
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (tmask.test(t)) {
      return (t / VX_CFG_NUM_ALU_LANES) * VX_CFG_NUM_ALU_LANES;
    }
  }
  return 0;
}

instr_trace_t* RtuUnit::process_trace_uop(instr_trace_t* trace, uint32_t block_id, uint32_t uop) {
  uint32_t wid = trace->wid;
  auto &ws = warps_.at(wid);
  // No window access anywhere in here: a TRACE writes no slot.
  switch (uop) {
  case 0: {
    // The uop holds the SFU until its warp has a free staging entry. Only the
    // warp's own WAITs (already parked) or a flush the RTU completes on its
    // own free one, so nothing behind it in the SFU is needed for that.
    // The config rides the gathered wgather lanes (1..3 of the first ALU
    // packet with an active lane), never the write-suppressed self slot
    // (lane 0): lane1 = scene, lane2 = payload, lane3 = flags|cull. TRACE.PL
    // reads each lane's own flags|cull (rs2) and scene (rs3) instead.
    if (!this->reserve_trace(wid)) {
      return nullptr;
    }
    // A TRACE.PL's config uop streams each lane's flags|cull and scene as
    // kRtuPlCfgBeats request beats, one a cycle (the scene is XLEN/32 words).
    auto args0 = std::get<IntrGfxwArgs>(trace->instr_ptr->get_args());
    if (args0.pl && ws.pl_beat + 1 < kRtuPlCfgBeats) {
      ++ws.pl_beat;
      return nullptr;
    }
    ws.pl_beat = 0;
    uint32_t hnd = uint32_t(ws.resv);
    ws.resv = -1;
    auto &h = handles_.at(hnd);
    h.open = true;
    h.spilled = false; // a new trace: none of the last one's eviction
    h.gen ^= 1u;
    h.unread = uint64_t(trace->tmask.to_ullong());
    h.rec_seen = false;
    h.cand_open = false;
    ws.burst_hnd = hnd;
    auto args = std::get<IntrGfxwArgs>(trace->instr_ptr->get_args());
    auto &cfg = trace->src_data[0];
    const uint32_t b = wgather_arg_base(trace->tmask);
    trace_payload_.at(wid) = cfg.at(b + 2).u;
    trace_pl_.at(wid) = args.pl;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!trace->tmask.test(t)) continue;
      auto &ray = trace_ray_.at(wid)[t];
      uint32_t flagscull = args.pl ? static_cast<uint32_t>(trace->src_data[1].at(t).u)
                                   : static_cast<uint32_t>(cfg.at(b + 3).u);
      ray.flags = flagscull & 0xffffu;
      ray.cull = flagscull >> 16;
      // A TRACE.PL's scene is each lane's whole rs3 (XLEN wide), as the RTL's.
      ray.scene = (args.pl ? uint64_t(trace->src_data[2].at(t).u)
                           : uint64_t(cfg.at(b + 1).u)) &
                  kSceneAddrMask;
      trace->dst_data[t].u = hnd;
    }
    return trace;
  }
  case 1: // origin.xyz <- a0,a1,a2
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!trace->tmask.test(t)) continue;
      auto& ray = trace_ray_.at(wid)[t];
      ray.origin[0] = fp_src_bits(trace, 0, t);
      ray.origin[1] = fp_src_bits(trace, 1, t);
      ray.origin[2] = fp_src_bits(trace, 2, t);
    }
    return trace;
  case 2: // dir.xyz <- a3,a4,a5
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!trace->tmask.test(t)) continue;
      auto& ray = trace_ray_.at(wid)[t];
      ray.dir[0] = fp_src_bits(trace, 0, t);
      ray.dir[1] = fp_src_bits(trace, 1, t);
      ray.dir[2] = fp_src_bits(trace, 2, t);
    }
    return trace;
  case 3: { // tmin,tmax <- f6,f7, then ARM the trace.
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!trace->tmask.test(t)) continue;
      auto& ray = trace_ray_.at(wid)[t];
      ray.t_min = fp_src_bits(trace, 0, t);
      ray.t_max = fp_src_bits(trace, 1, t);
    }
    // ARM: hand the staged ray to RtuCore (bus full => retry uop 3 idempotently).
    // This IS the ray's only destination — it was never written to the window
    // and is never read back from it.
    if (req_busy()) {
      return nullptr;
    }
    uint32_t hnd = ws.burst_hnd;
    RtuReq req;
    req.kind     = RtuReqKind::TRACE_NEW;
    req.uuid     = trace->uuid;
    req.tag = uint32_t(trace->uuid);
    req.slot_idx = hnd;
    req.gen = handles_.at(hnd).gen;
    req.payload = trace_payload_.at(wid);
    req.per_lane = trace_pl_.at(wid);
    req.trace    = trace;
    req.block_id = block_id;
    req.warp_id  = wid;
    uint64_t bits = 0;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!trace->tmask.test(t)) continue;
      bits |= (uint64_t(1) << t);
      const auto& ray = trace_ray_.at(wid)[t];
      req.scene_root[t] = ray.scene;
      req.origin_x[t]   = bits_to_float(ray.origin[0]);
      req.origin_y[t]   = bits_to_float(ray.origin[1]);
      req.origin_z[t]   = bits_to_float(ray.origin[2]);
      req.dir_x[t]      = bits_to_float(ray.dir[0]);
      req.dir_y[t]      = bits_to_float(ray.dir[1]);
      req.dir_z[t]      = bits_to_float(ray.dir[2]);
      req.tmin[t]       = bits_to_float(ray.t_min);
      req.tmax[t]       = bits_to_float(ray.t_max);
      req.flags[t] = ray.flags;
      req.cull_mask[t] = ray.cull;
    }
    req.tmask_bits = bits;
    req_send(req);
    DT(3, "rtu-trace arm: core=" << core_->id() << ", wid=" << wid
                                 << ", handle=" << hnd << ", tmask=0x" << std::hex << bits << std::dec);
    return trace;
  }
  default:
    std::abort();
  }
}
