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

#include <vector>
#include <stack>
#include <queue>
#include <array>
#include "types.h"
#include "instr.h"
#include "cta_dispatcher.h"
#include "barrier_unit.h"
#include "VX_types.h"
#ifdef VX_CFG_EXT_RASTER_ENABLE
#include <vx_gfx_abi.h>
#endif

namespace vortex {

class Core;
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
  Word                              PC;
  Byte                              fcsr;
  uint32_t                          uuid;

  // Per-warp MSCRATCH (holds kernel arg pointer, set at CTA dispatch)
  Word                              mscratch;

  // Per-warp machine-mode trap CSRs, held masked to their writable bits.
  // Synchronous traps stack mstatus.MIE and snapshot the trapping PC and
  // cause here; MRET restores the PC from mepc. mtvec is core-wide
  // (Scheduler); see Scheduler::raise_trap.
  Word                              mstatus = 0;
  Word                              mepc    = 0;
  Word                              mcause  = 0;

  // CTA CSR values set at dispatch time
  cta_csrs_t                        cta_csrs;

#ifdef VX_CFG_EXT_RASTER_ENABLE
  // Per-lane fragment stamp, delivered WITH the launch (the raster engine packs
  // it into the launch message) and read back as the FRAG_* CSRs. The shader no
  // longer fetches its own stamp out of a window.
  std::array<graphics::frag_payload_t, VX_CFG_NUM_THREADS> frag;
#endif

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
  instr_trace_t* schedule(const WarpMask& warp_mask);

  // Whether warp_mask holds a ready warp, without picking it.
  bool has_ready(const WarpMask& warp_mask) const;

  // Once per cycle, after the picks: clock the registered warp state.
  void schedule_end();
  void suspend(uint32_t wid);
  void resume(uint32_t wid);
  // Advance the warp's PC by `inc` bytes (called at decode with 2 or 4
  // depending on is_rvc; mirrors the hardware warp-PC update at decode).
  void advance_pc(const instr_trace_t* trace, uint32_t inc);
  bool running() const;
  bool wspawn(uint32_t num_warps, Word nextPC);
  bool setTmask(uint32_t wid, const ThreadMask& tmask);

  CtaDispatcher* cta_dispatcher() const { return cta_dispatcher_.get(); }

#ifdef VX_CFG_EXT_RASTER_ENABLE
  // ----- Fragment Work Distributor (FWD) -----
  // The per-core FWD turns rasterized quad-waves into launched fragment warps.
  // SfuUnit owns the raster-bus I/O and feeds ready waves here; injection
  // (activate_warp + LMEM payload seed) and epoch accounting live in the
  // scheduler because they touch warp lifecycle.
  struct FwdWave {
    ThreadMask tmask;
    std::array<graphics::frag_payload_t, VX_CFG_NUM_THREADS> payload;
    FwdWave() : tmask(VX_CFG_NUM_THREADS) {}
  };
  // Arm from the RASTER fragment-dispatch descriptor (RASTER_FRAG_* DCRs):
  // remember the FS entry PC and arg pointer the distributor launches each
  // fragment warp with, and the draw's launch context. There is no driver warp
  // in the push model — the raster engine launches fragment warps directly.
  void fwd_arm(Word frag_entry, Word frag_param, uint8_t ctx_id);
  bool fwd_armed() const { return fwd_armed_; }
  // Ready-wave queue admission (bounded so SfuUnit paces RasterReqs).
  bool fwd_wave_queue_full() const;
  void fwd_push_wave(const FwdWave& wave);
  void fwd_mark_drained() { fwd_drained_ = true; }
  // Outstanding-RasterReq budget so SfuUnit doesn't over-request.
  bool fwd_can_request() const;
  void fwd_on_request()  { ++fwd_reqs_outstanding_; }
  void fwd_on_response() { if (fwd_reqs_outstanding_) --fwd_reqs_outstanding_; }
  // Epoch complete: producer drained AND every launched wave retired.
  bool fwd_done() const;
  void fwd_disarm();
#endif

  // ----- Barriers -----
  // Barrier handling lives on BarrierUnit (a child SimObject of Scheduler).
  // Callers should reach it via `core_->scheduler().barrier_unit().X()`.
  BarrierUnit& barrier_unit() { return *barrier_unit_; }

  // CSR access lives on CsrUnit. FpuUnit reaches its fcsr helpers via
  // core_->csr_unit().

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
  // A taken jump or branch to `target`, which is not instruction-aligned.
  void trigger_misaligned_fetch(uint32_t wid, Word trap_pc, uint32_t code, Word target);

  // ----- Core-wide trap CSRs -----
  // Every warp runs the same trap handler, so mtvec is one per core: a write
  // by any warp updates it for all.
  Word mtvec() const { return mtvec_; }
  void set_mtvec(Word value) { mtvec_ = value & MTVEC_WMASK; }

  // ----- Accessors -----
  warp_t& warp(uint32_t wid) { return warps_.at(wid); }
  uint32_t ipdom_size() const { return ipdom_size_; }
  const auto& active_warps() const { return active_warps_; }
  const auto& stalled_warps() const { return stalled_warps_; }

protected:
  void on_reset();

private:
  Word mtvec_ = 0;

  struct wspawn_t {
    bool      valid;
    uint32_t  num_warps;
    Word      nextPC;
  };

  void activate_warp(uint32_t wid, const cta_warp_record_t& rec);
  void check_stall_timeout();

#ifdef VX_CFG_EXT_RASTER_ENABLE
  // Inject as many ready fragment waves as there are free warp slots (called
  // each cycle from schedule()).
  void fwd_try_inject();
#endif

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
  wspawn_t wspawn_;
  uint32_t mpm_class_;

#ifdef VX_CFG_EXT_RASTER_ENABLE
  // Fragment Work Distributor state (per core).
  bool                fwd_armed_            = false;
  bool                fwd_drained_          = false;
  Word                fwd_frag_entry_       = 0;
  Word                fwd_frag_param_       = 0;
  uint8_t             fwd_ctx_id_           = 0;
  uint64_t            fwd_launched_         = 0;
  uint64_t            fwd_retired_          = 0;
  uint32_t            fwd_reqs_outstanding_ = 0;
  std::queue<FwdWave> fwd_waves_;
  std::vector<bool>   fwd_is_fragment_;     // per-wid: this warp is an injected fragment wave
#endif

  friend class SimObject<Scheduler>;
};

}
