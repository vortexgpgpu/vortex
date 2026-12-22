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
#include "barrier_unit.h"
#include "cta_dispatcher.h"
#include "instr.h"
#include "types.h"
#include <array>
#include <queue>
#include <stack>
#include <vector>

namespace vortex {

class Core;
class CsrUnit;
class Instr;
class instr_trace_t;

// Legal values of the trap CSRs. M is the only privilege mode, so
// mstatus keeps MIE/MPIE/FS and MPP reads as M; mtvec supports direct mode
// only; mepc is aligned to the instruction alignment.
constexpr Word MSTATUS_MIE   = Word(1) << VX_CSR_MSTATUS_MIE;
constexpr Word MSTATUS_MPIE  = Word(1) << VX_CSR_MSTATUS_MPIE;
constexpr Word MSTATUS_MPP_M = Word(3) << VX_CSR_MSTATUS_MPP;
constexpr Word MSTATUS_FS    = Word(3) << VX_CSR_MSTATUS_FS;
constexpr Word MSTATUS_SD    = Word(1) << (VX_CFG_XLEN - 1);
// FS resets to Initial so that FP code runs without first writing mstatus.
// Without F, FS is read-only zero.
#ifdef VX_CFG_EXT_F_ENABLE
constexpr Word MSTATUS_FS_RESET = Word(1) << VX_CSR_MSTATUS_FS;
constexpr Word MSTATUS_WMASK = MSTATUS_MIE | MSTATUS_MPIE | MSTATUS_FS;
#else
constexpr Word MSTATUS_FS_RESET = 0;
constexpr Word MSTATUS_WMASK = MSTATUS_MIE | MSTATUS_MPIE;
#endif
constexpr Word MTVEC_WMASK   = ~Word(3);
#ifdef VX_CFG_EXT_C_ENABLE
constexpr Word MEPC_WMASK    = ~Word(1);
#else
constexpr Word MEPC_WMASK    = ~Word(3);
#endif

// IPDOM stack entry — one per nested SPLIT/JOIN.
struct ipdom_entry_t {
  ThreadMask  orig_tmask;
  Word        else_PC;
  bool        fallthrough;

  ipdom_entry_t(const ThreadMask &tmask, Word PC)
    : orig_tmask (tmask)
    , else_PC    (PC)
    , fallthrough(false)
  {}
};

// Per-CTA CSR snapshot (block/grid/thread indices, lmem base) populated at
// CTA dispatch and read by CSR reads in the warp.
struct cta_csrs_t {
  uint32_t cta_id;
  uint32_t cta_rank;
  uint32_t cta_size;
  uint32_t thread_idx[3];
  uint32_t block_idx[3];
  uint32_t block_dim[3];
  uint32_t grid_dim[3];
  uint64_t entry;
  uint64_t lmem_addr;
  uint32_t cluster_size;

  cta_csrs_t()
    : cta_id(0)
    , cta_rank(0)
    , cta_size(0)
    , entry(0)
    , lmem_addr(0)
    , cluster_size(1)
  {
    thread_idx[0] = thread_idx[1] = thread_idx[2] = 0;
    block_idx[0]  = block_idx[1]  = block_idx[2]  = 0;
    block_dim[0]  = block_dim[1]  = block_dim[2]  = 1;
    grid_dim[0]   = grid_dim[1]   = grid_dim[2]   = 1;
  }
};

struct warp_t {
  // Register files (ireg_file/freg_file) live in OpcUnit —
  // see operands.h / opc_unit.h for routing.
  std::stack<ipdom_entry_t>         ipdom_stack;
  ThreadMask                        tmask;
  Word PC;
  uint32_t                          uuid;

  // Per-warp MSCRATCH (holds kernel arg pointer, set at CTA dispatch)
  Word                              mscratch;

  // Sequential fetch ahead (FETCH_INFLIGHT > 1), the scheduler's per-warp
  // state: the next fetch address, the fetches between pick and decode,
  // the position of the next fetch in its run, the run, the stream, which a
  // squash changes, and
  // whether fetches of an older stream may still be in flight. PC stays the
  // architectural next PC, advanced at decode. Decode's events reach the
  // scheduler registered: they apply at the end of the cycle they arrive in.
  Word fetch_PC;
  uint32_t fetch_inflight;
  uint32_t fetch_seq;
  uint32_t fetch_run;
  uint32_t fetch_strm;
  bool fetch_drain;
  bool fetch_leave_pending;
  bool fetch_squash_pending;

  // Per-warp machine-mode trap CSRs, held masked to their writable bits.
  // Synchronous traps stack mstatus.MIE and snapshot the trapping PC and
  // cause here; MRET restores the PC from mepc. mtvec is core-wide
  // (CsrUnit); see Scheduler::raise_trap.
  Word                              mstatus = 0;
  Word                              mepc    = 0;
  Word                              mcause  = 0;

  // CTA CSR values set at dispatch time
  cta_csrs_t                        cta_csrs;

  // Per-lane launch words of a launch that supplied them (in place of thread
  // indices); a unit's CSRs read them back.
  std::array<uint32_t, VX_CFG_NUM_THREADS> lane_launch;

  warp_t(uint32_t num_threads);

  void reset(bool launch);
};

// Per-core warp lifecycle owner: holds warp register state, barrier state,
// and the CTA dispatcher. All methods that read or mutate warp/barrier state
// live here.
class Scheduler : public SimObject<Scheduler> {
public:
  Scheduler(const SimContext& ctx, const char* name, Core* core);
  ~Scheduler();

  // ----- Warp lifecycle -----
  // Once per cycle, before the frontend slices pick: activate the warps the CTA
  // dispatcher launched last cycle, launch the next ones, and apply a wspawn.
  void schedule_begin();

  // One frontend slice's pick: its lowest ready warp in warp_mask.
  // warp_mask: the warps the slice may pick; room_mask: those with a free
  // instruction-buffer slot, which a fetch ahead needs.
  instr_trace_t *schedule(const WarpMask &warp_mask, const WarpMask &room_mask);

  // The trace id of the warp's next instruction; 0 in a release build.
  uint64_t take_uuid(uint32_t wid);

  // Whether warp_mask holds a ready warp, without picking it.
  bool has_ready(const WarpMask &warp_mask, const WarpMask &room_mask) const;

  // Once per cycle, after the picks: clock the registered warp state.
  void schedule_end();
  void suspend(uint32_t wid);
  void resume(uint32_t wid);
  // Advance the warp's PC by `inc` bytes (called at decode with 2 or 4
  // depending on is_rvc; mirrors the hardware warp-PC update at decode).
  void advance_pc(const instr_trace_t* trace, uint32_t inc);
  bool running() const;

  // Fetch ahead (FETCH_INFLIGHT > 1). A fetch leaves the front end once
  // decoded or dropped; a squash makes the warp's fetches in flight stale and
  // restarts its stream at its PC.
  void fetch_leave(uint32_t wid, bool squash);
  // a PC written from outside the pipeline (debugger)
  void fetch_redirect(uint32_t wid);
  // whether fetches canceled by a redirect are still in flight
  bool fetch_draining(uint32_t wid) const;
  bool pickable(uint32_t wid, const WarpMask &warp_mask, const WarpMask &room_mask) const;
  // whether any warp has a fetch between pick and decode
  bool fetch_pending() const;

  // Apply a resolved branch to its warp and release it (see BranchCtl).
  void branch_ctl(const BranchCtl &ctl);
  // Apply a resolved warp-control op to its warp (see WarpCtl).
  void warp_ctl(const WarpCtl &ctl);
  // Apply a CSR unit's write of a scheduler-held CSR (see SchedCsrWrite).
  void csr_write(const SchedCsrWrite &wr);

  CtaDispatcher* cta_dispatcher() const { return cta_dispatcher_.get(); }

  // ----- Barriers -----
  // Barrier handling lives on BarrierUnit (a child SimObject of Scheduler).
  BarrierUnit& barrier_unit() { return *barrier_unit_; }
  const BarrierUnit &barrier_unit() const { return *barrier_unit_; }

  // The CSR unit, which holds mtvec, read at trap entry. Set at elaboration.
  void set_csr_unit(const CsrUnit *csr_unit) { csr_unit_ = csr_unit; }

  // ----- Trap helpers -----
  // mcause holds only the exception codes the core raises (TRAP_CAUSE_BITS in RTL).
  static constexpr Word TRAP_CAUSE_MASK = 0xF;
  // Synchronous trap entry: stack mstatus.MIE, snapshot the faulting PC into
  // mepc, set mcause, and redirect the warp PC to mtvec. trap_pc is the PC
  // of the faulting instruction (trace->PC), not the decode-advanced warp.PC.
  void raise_trap(uint32_t wid, Word cause, Word trap_pc);
  // Trap return: restore the warp PC from mepc (MRET/SRET/URET).
  void mret(uint32_t wid);
  void trigger_ecall(uint32_t wid, Word trap_pc);
  void trigger_ebreak(uint32_t wid, Word trap_pc);
  // A fault taken while the warp has no handler (mtvec=0) aborts the
  // simulation and reports the instruction (`code`).
  void trigger_illegal(uint32_t wid, Word trap_pc, uint32_t code);
  void trigger_amo_check(uint32_t wid, Word trap_pc, Word cause);
  // A taken jump or branch to `target`, which is not instruction-aligned.
  void trigger_misaligned_fetch(uint32_t wid, Word trap_pc, uint32_t code, Word target);

  // ----- Accessors -----
  warp_t& warp(uint32_t wid) { return warps_.at(wid); }
  const warp_t &warp(uint32_t wid) const { return warps_.at(wid); }
  uint32_t ipdom_size() const { return ipdom_size_; }
  const auto& active_warps() const { return active_warps_; }
  const auto& stalled_warps() const { return stalled_warps_; }

  // No warp, CTA, fragment wave or spawn to start and no stall change left to
  // clock in: schedule_begin()/schedule_end() would leave the state as it is
  // (see Core's idle tick).
  bool settled() const {
    return active_warps_.none() && cta_fire_cnt_ == 0 && !wspawn_.valid
        && !wspawn_next_.valid && !single_warp_r_
        && stalled_warps_ == stalled_warps_next_ && cta_active_view_ == active_warps_
        && cta_dispatcher_->settled();
  }

protected:
  void on_reset();

private:
  const CsrUnit *csr_unit_ = nullptr;

  struct wspawn_t {
    bool      valid;
    uint32_t  num_warps;
    Word      nextPC;
    uint32_t wid;
  };

  void set_tmask(uint32_t wid, const ThreadMask &tmask);

  void activate_warp(uint32_t wid, const cta_warp_record_t& rec);
  void check_stall_timeout();

  Core* core_;

  CtaDispatcher::Ptr cta_dispatcher_;
  BarrierUnit::Ptr   barrier_unit_;

  std::vector<warp_t> warps_;
  WarpMask active_warps_;
  WarpMask stalled_warps_;       // registered (current) state read by schedule()
  WarpMask stalled_warps_next_;  // next-state written by suspend()/resume()
  // the active set the CTA dispatcher sees
  WarpMask cta_active_view_;
  // Warps the CTA dispatcher launched this cycle, one per launch lane at most.
  uint32_t cta_fire_cnt_ = 0;
  std::array<uint32_t, VX_CFG_FETCH_WIDTH> cta_fire_wids_;
  std::array<cta_warp_record_t, VX_CFG_FETCH_WIDTH> cta_fire_recs_;
  // Stall watchdog: consecutive cycles with every active warp stalled, armed
  // by the first CTA launch.
  uint64_t timeout_ctr_ = 0;
  bool     timeout_enable_ = false;
  uint32_t ipdom_size_;
  // The pending wspawn, and the request applied this cycle, which joins it
  // next cycle.
  wspawn_t wspawn_;
  wspawn_t wspawn_next_;
  // Whether a single warp was active, as of the previous cycle.
  bool single_warp_r_ = false;

  friend class SimObject<Scheduler>;
};

}
