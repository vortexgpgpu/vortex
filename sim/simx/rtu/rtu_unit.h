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
//   - The window ISA: vx_rt_wtrace streams the f0..f7 ray window into the
//     warp's staging entry as a warp-packed RtuReq to RtuCore; vx_rt_wait is
//     the sync point that observes the matching RtuRsp. The callback-side
//     windowed reads/writes (GETWF/GETW/SETW) complete locally in 1 SFU cycle.

#pragma once

#include "constants.h"
#include "instr.h"
#include "instr_trace.h"
#include "rtu_types.h"  // RtuReq, RtuRsp, RtuReqKind, RtuRspKind,
#include "rtu_window.h" // RtuWindow (the RTU hit-window slot file)
#include "types.h"
#include <array>
#include <mempool.h>
#include <optional>
#include <vector>
// RtuBusArbiter (namespace vortex::rtu, with
// vortex:: aliases).

namespace vortex {

class Core;

///////////////////////////////////////////////////////////////////////////////

// Trace micro-op generator. Owned by each
// per-warp Sequencer; expands the TRACE / WAIT macro-ops into the uops that
// stream the f0..f7 ray window to the RTU and retire the hit window.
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
// vx_rt_get[w]f / vx_rt_set1 / vx_rt_cb_ret). Owns the per-(warp,lane) RTU
// register file. Plain (non-SimObject) helper owned by SfuUnit.
class RtuUnit {
public:
  // bus_delay: extra cycles a request spends merging with other SFU blocks'
  // requests onto the core's RTU bus.
  RtuUnit(Core* core, SimPortOut<RtuReq>& req_out, RtuWindow& window, uint32_t bus_delay = 0);

  // A warp holds one trace, so its WAIT is matched by the warp. process_wait
  // either:
  //   - returns the trace with the per-lane status word written into dst_data
  //     — the fast path, when the warp's response already landed
  //     (pending_rsp_) before the WAIT issued. Caller does output.send().
  //   - returns nullptr — no response yet. The trace is parked in
  //     wait_parked_, and the response drain in SfuUnit completes it.
  // Caller MUST pre-check wait_would_short_circuit() and reserve an output slot
  // before calling; otherwise the synchronous path has no place to deliver.
  instr_trace_t* process_wait(instr_trace_t* trace, uint32_t block_id);

  // Would process_wait take the fast (short-circuit) path?
  bool wait_would_short_circuit(uint32_t wid) const;

  // Called by SfuUnit when an RtuRsp lands. If the warp's WAIT is parked,
  // returns it and its block_id; the caller then output.sends the trace.
  // Otherwise latches the rsp into pending_rsp_ and returns nullptr.
  struct PendingWriteback {
    instr_trace_t* trace;
    uint32_t       block_id;
  };
  PendingWriteback on_terminal_rsp(const RtuRsp& rsp);

  // Candidate-return counterpart of on_terminal_rsp. A non-opaque candidate
  // (AHS / procedural) completes the parked WAIT with a YIELD status; the
  // traversal resumes on CONTINUE.
  PendingWriteback on_candidate_rsp(const RtuRsp& rsp);

  // Would on_*_rsp(rsp) complete a parked WAIT? If so, also fills *block_id
  // with its output block, so SfuUnit can pre-check output.full() before the
  // destructive call.
  bool rsp_would_writeback(const RtuRsp &rsp, uint32_t *block_id) const;

  // vx_rt_continue emits the per-lane action for the returned candidate. Reads
  // the action code from rs1 and emits a CB_ACTION packet through the bus to
  // RtuCore. Returns nullptr on backpressure (caller retries next cycle); else
  // the trace, which the SFU forwards to writeback.
  instr_trace_t* process_cb_ret(instr_trace_t* trace, uint32_t block_id);

  // One micro-op of a TRACE macro:
  //   uop 0 — read lane-packed config (rs1), write handle 0 to dst, stage
  //           flags/cull/payload/scene.
  //   uop 1..2 — stream origin / direction from f0..f5 into the staged ray.
  //   uop 3 — stream tmin/tmax (f6/f7), then ARM (build + send the RtuReq).
  //           Returns nullptr when the bus is full; else the trace.
  instr_trace_t* process_trace_uop(instr_trace_t* trace, uint32_t block_id, uint32_t uop);

  // One micro-op of a WAIT macro:
  //   uop 0 — identical to WAIT (park until terminal / short-circuit); the
  //           terminal rsp stages the hit attrs into regfile_ via
  //           apply_response. Returns nullptr when parked (same contract as
  //           process_wait).
  //   uop 1..6 — issue only after uop 0 retires (scoreboard-chained on the
  //           status reg); copy one staged hit attr from regfile_ into the
  //           uop's dst register (t/u/v -> FP, IDs -> GP). Always return the
  //           trace.

  // Apply a TERMINAL RtuRsp into the RTU register file (hit_t, hit
  // attrs, IDs). Called by SfuUnit at rsp drain.
  void apply_response(const RtuRsp& rsp);

  // Apply a candidate (CB_YIELD) RtuRsp's candidate-hit attrs into the RTU
  // register file for the yielded lanes, so the warp's any-hit / intersection
  // code reads the right payload before issuing CONTINUE.
  void apply_callback_payload(const RtuRsp& rsp);

  // The payload pointer is XLEN wide; the window holds it as 32-bit words.
  void stage_payload_ptr(RtuWindow::LaneRegs& lregs, uint32_t wid) const;

  // Per-lane status writeback for a completing WAIT/CONTINUE (see .cpp): a
  // candidate leaves its non-yielding lanes PENDING (still traversing).
  static void write_status(instr_trace_t* trace, const RtuRsp& rsp, bool is_candidate);

private:
  // The hit window (see rtu/rtu_window.h): traversal RESULTS only. The RTU is its
  // only writer, the shader its only reader, and the RTU never reads it back. The
  // response paths address it as window_.warp(wid)[lane][slot].
  RtuWindow&          window_;

  Core*               core_;
  SimPortOut<RtuReq>& req_out_;
  uint32_t            bus_delay_;

  // WAIT-park bookkeeping, per warp. wait_parked_ holds a WAIT whose response
  // has not landed yet; pending_rsp_ holds a response that landed before its
  // WAIT issued. At most one of the two is set for a warp at any time.
  struct ParkedWait { instr_trace_t* trace; uint32_t block_id; };
  std::array<std::optional<ParkedWait>, VX_CFG_NUM_WARPS> wait_parked_;
  std::array<std::optional<RtuRsp>, VX_CFG_NUM_WARPS> pending_rsp_;

  // Lane mask of the candidate most recently returned to each warp. The warp's
  // CONTINUE applies its actions to exactly these lanes: the SIMT mask at the
  // CONTINUE also carries lanes that are merely PENDING (still traversing), and
  // those may have a candidate queued for a later batch, so their garbage action
  // must not be allowed to resolve it.
  std::array<uint64_t, VX_CFG_NUM_WARPS>  last_cand_mask_{};

  // Per-warp cross-uop TRACE state. The ray NEVER enters the window: the burst
  // stages it here and hands it to RtuCore at the arm. The window is result
  // storage — the RTU writes it, the shader reads it, nothing else touches it.
  struct TraceRay {
    std::array<uint32_t, 3> origin{};
    std::array<uint32_t, 3> dir{};
    uint32_t t_min = 0;
    uint32_t t_max = 0;
  };
  std::array<std::array<TraceRay, VX_CFG_NUM_THREADS>,
             VX_CFG_NUM_WARPS>           trace_ray_;
  // Warp-uniform half of the ray, staged by the config uop: it rides the arm
  // doorbell in HW, so it is not a window write either.
  std::array<std::array<uint64_t, VX_CFG_NUM_THREADS>,
             VX_CFG_NUM_WARPS>           trace_scene_;
  std::array<uint64_t, VX_CFG_NUM_WARPS> trace_payload_{};
  std::array<uint32_t, VX_CFG_NUM_WARPS> trace_flags_{};
  std::array<uint32_t, VX_CFG_NUM_WARPS> trace_cull_{};
};

} // namespace vortex
