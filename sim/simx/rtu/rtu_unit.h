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
// PRISM RTU (Ray-Tracing Unit).
//
// Architecture (mirrors TEX shape):
//   - RtuUnit is a per-core SFU PE driving the shared per-(warp,lane)
//     hit window (RtuWindow, owned by SfuUnit).
//   - The window ISA: vx_rt_wtrace stages the f0..f7 ray window and sends the
//     warp-packed RtuReq to RtuCore; vx_rt_wait is the sync point that observes
//     the matching record. The windowed reads (GETWF/GETW) complete locally in
//     1 SFU cycle.

#pragma once

#include "constants.h"
#include "instr.h"
#include "instr_trace.h"
#include "rtu_types.h"  // RtuReq, RtuRsp, RtuReqKind, RtuRspKind,
#include "rtu_window.h" // RtuWindow (the RTU hit-window slot file)
#include "types.h"
#include <array>
#include <mempool.h>
#include <vector>
// RtuBusArbiter (namespace vortex::rtu, with
// vortex:: aliases).

namespace vortex {

class Core;

///////////////////////////////////////////////////////////////////////////////

// Trace micro-op generator. Owned by each
// per-warp Sequencer; expands the TRACE / WAIT macro-ops into the uops that
// stream the f0..f7 ray window into the pool slot and retire the hit window.
// Mirrors TcuUopGen — the architectural encoding names only rd/rs1; the
// register windows ride HW convention materialized here.
class RtuUopGen {
public:
  RtuUopGen(PoolAllocator<Instr, 64>& pool) : pool_(pool) {}

  // Total micro-op count for a macro instruction (>1 means macro-op).
  //   TRACE -> 4  (1 GP config + 3 FP ray)
  //   WAIT  -> 7  (1 GP status + 3 FP hit + 3 GP id)
  static uint32_t uop_count(const Instr& instr);

  // The TRACE uop that streams tmin/tmax and arms the ray: the last one.
  static constexpr uint32_t kArmUop = 3;

  // Bus beats a TRACE uop streams to the RTU: CFG rings the arm; ORIGIN and
  // DIR send three registers, ARM two.
  static constexpr uint32_t beats(uint32_t uop) {
    return (uop == 0) ? 1 : ((uop == kArmUop) ? 2 : 3);
  }

  // Generate micro-op Instr at uop_index for the given macro instruction.
  Instr::Ptr get(const Instr& macro_instr, uint32_t uop_index);

private:
  PoolAllocator<Instr, 64>& pool_;
};

// Per-core SFU PE for the window ISA (vx_rt_wtrace / vx_rt_wait /
// vx_rt_get[w]f / vx_rt_continue). Plain (non-SimObject) helper owned by
// SfuUnit; it drives the RtuCore only through its request channel.
//
// It owns the core's trace handles: each warp has D staging entries of its own,
// and a TRACE claims a free one at issue. The hit
// window holds one record per warp: a record lands there when the RtuCore
// writes it, and a WAIT completes once the window holds the record it names.
//
// The hardware has one front end per SFU block, serving the warps with
// wid mod NUM_SFU_BLOCKS == block; their requests merge onto the core's one
// request channel. Each front end holds its own CONTINUE to a spilled trace
// and owes its own acknowledgements, so a CONTINUE held in one block never
// stalls another block's.
class RtuUnit {
public:
  // bus_delay: extra cycles a request spends merging with other SFU blocks'
  // requests onto the core's RTU bus.
  RtuUnit(Core* core, SimPortOut<RtuReq>& req_out, RtuWindow& window, uint32_t bus_delay = 0);

  // Once per cycle, before any op: handles released last cycle become free
  // (the CFG uop sees them through a register). `starts` are the warps that
  // started a program since the last cycle.
  void tick(const WarpMask &starts);

  // A block's side beats, in the order its front end sends them: the spill
  // acknowledgement, the held CONTINUE's RESTORE, a flush, then the CONTINUE's
  // replay. They go out ahead of the block's own op when the block holds the
  // request channel.
  bool side_pending(uint32_t block_id) const;
  // Whether an op at the head of its block would send a beat this cycle: an op
  // waiting on a staging entry or on its block's held CONTINUE asks for no
  // request channel.
  bool op_ready(const instr_trace_t *trace, uint32_t block_id) const;
  // Sends the block's first side beat; false when it has none or the channel is busy.
  bool send_side(uint32_t block_id);

  // One micro-op of a TRACE macro:
  //   uop 0 — take a free staging entry of the warp (returns nullptr while it
  //           has none: the uop holds the SFU until one frees), write its
  //           handle to rd, stage the config
  //           (rs1 lanes; with TRACE.PL, each lane's rs2/rs3).
  //   uop 1..2 — stage origin / direction from the f0..f5 window.
  //   uop 3 — stage tmin/tmax (f6/f7), then ARM the trace. Returns nullptr
  //           on bus backpressure; else the trace.
  instr_trace_t* process_trace_uop(instr_trace_t* trace, uint32_t block_id, uint32_t uop);

  // WAIT: names its handle to the RtuCore and parks, or completes at once when
  // the window already holds the record. Returns false on bus backpressure
  // (nothing was sent); otherwise *done is the completed trace or nullptr.
  bool process_wait(instr_trace_t *trace, uint32_t block_id, instr_trace_t **done);

  // Would process_wait complete the WAIT now (so the caller must reserve an
  // output slot first)?
  bool wait_would_complete(const instr_trace_t *trace) const;

  // CONTINUE: answer the candidate of the trace rs1 names. Returns nullptr on
  // bus backpressure; else the trace.
  instr_trace_t *process_cb_ret(instr_trace_t *trace, uint32_t block_id);

  // A record landed in the window. If the warp's parked WAIT names it, that
  // WAIT completes and is returned with its output block.
  struct PendingWriteback {
    instr_trace_t *trace;
    uint32_t block_id;
  };
  PendingWriteback on_record(const RtuRsp &rsp);

  // Peek whether on_record(rsp) completes a parked WAIT, and on which output.
  bool record_would_writeback(const RtuRsp &rsp, uint32_t *out_block_id) const;

private:
  // The warp's first free staging entry, claimed into its WarpState.resv.
  bool reserve_trace(uint32_t wid);
  // The warp's first free handle, -1 while none is free or one is flushing.
  int32_t free_handle(uint32_t wid) const;
  static uint32_t first_lane_src(const instr_trace_t *trace, uint32_t src);
  void apply_response(const RtuRsp &rsp);
  void apply_callback_payload(const RtuRsp &rsp);
  // The payload pointer is XLEN wide; the window holds it as 32-bit words.
  static void stage_payload_ptr(RtuWindow::LaneRegs &lregs, uint64_t payload);
  void write_window_status(const RtuRsp &rsp);
  void complete_wait(instr_trace_t *trace);
  void release(uint32_t handle);
  bool req_busy() const;
  void req_send(const RtuReq &req);

  // The hit window (see rtu/rtu_window.h): traversal RESULTS only. The RTU is its
  // only writer, the shader its only reader, and the RTU never reads it back.
  RtuWindow &window_;
  Core*               core_;
  SimPortOut<RtuReq>& req_out_;
  uint32_t            bus_delay_;

  struct Handle {
    bool open = false;      // a trace holds it, from its TRACE to its consumption
    uint32_t gen = 0;       // toggles with each trace that takes it
    bool rec_seen = false;  // a record of the current trace step reached the window
    bool cand_open = false; // its last record was a candidate awaiting a CONTINUE
    uint64_t cand_mask = 0; // lanes that candidate returned
    uint64_t unread = 0;    // lanes yet to read their terminal status
    bool freeing = false;   // released this cycle; free from the next
    bool spilled = false;   // its trace was evicted from its slot
    bool flushing = false;  // its warp started over with it open
  };
  std::array<Handle, rtu::kRtuHandles> handles_{};
  // A front end's side state.
  struct BlockState {
    // The one CONTINUE to a spilled trace held while the trace comes back.
    bool cont_held = false;
    RtuReq cont_buf;
    // its RESTORE, a side beat that goes out after the op that held it
    bool rst_pend = false;
    RtuReq rst_req;
    // The acknowledgement of a SPILLED notice, until the request channel takes it.
    bool ack_pend = false;
    RtuReq ack_req;
    // Handles its warps left open when they started over, to flush.
    std::vector<uint32_t> flush_q;
  };
  std::array<BlockState, VX_CFG_NUM_SFU_BLOCKS> blocks_{};
  BlockState &block_of(uint32_t wid) {
    return blocks_.at(wid % VX_CFG_NUM_SFU_BLOCKS);
  }
  // the front end of the SFU block an op issued on, which serves its warp
  BlockState &block_at(uint32_t block_id, uint32_t wid) {
    RTU_CHECK(block_id == wid % VX_CFG_NUM_SFU_BLOCKS && "RTU: an op issued on a block that does not serve its warp");
    return blocks_.at(block_id);
  }
  bool req_sent_ = false; // a request went out this cycle
  bool replay_ready(const BlockState &bs) const;
  bool any_freeing_ = false; // some handle has `freeing` set

  struct WarpState {
    int32_t resv = -1;       // handle its CFG uop claimed
    uint32_t burst_hnd = 0;  // handle of the TRACE burst in flight
    bool resp_ready = false; // the window holds an unconsumed record
    uint32_t resp_hnd = 0;   // ... of this handle
    bool resp_cand = false;  // ... and it is a candidate
    uint64_t resp_term = 0;  // ... lanes whose status in it is terminal
    uint32_t pl_beat = 0;    // TRACE.PL config: beats already away
    bool wait_pend = false;  // a WAIT is parked
    uint32_t wait_hnd = 0;
    instr_trace_t *wait_trace = nullptr;
    uint32_t wait_block = 0;
  };
  std::array<WarpState, VX_CFG_NUM_WARPS> warps_{};

  // Per-warp TRACE burst staging. The ray NEVER enters the window: the burst
  // stages it here and hands it to RtuCore at the arm.
  struct TraceRay {
    std::array<uint32_t, 3> origin{};
    std::array<uint32_t, 3> dir{};
    uint32_t t_min = 0;
    uint32_t t_max = 0;
    uint64_t scene = 0;
    uint32_t flags = 0;
    uint32_t cull = 0;
  };
  std::array<std::array<TraceRay, VX_CFG_NUM_THREADS>,
             VX_CFG_NUM_WARPS>
      trace_ray_;
  std::array<uint64_t, VX_CFG_NUM_WARPS> trace_payload_{};
  std::array<bool, VX_CFG_NUM_WARPS> trace_pl_{};
};

} // namespace vortex
