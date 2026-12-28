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

#include <iostream>
#include <stdlib.h>
#include <unistd.h>
#include <math.h>
#include <assert.h>
#include <util.h>

#include "cluster.h"
#include "core.h"
#include "csr_unit.h"
#include "instr.h"
#include "instr_trace.h"
#include "kmu/kmu.h"
#include "local_mem.h"
#include "processor_impl.h"
#include "scheduler.h"
#include "scoreboard.h"
#include "sfu_unit.h"
#include "socket.h"

using namespace vortex;

warp_t::warp_t(uint32_t num_threads)
    : tmask(num_threads)
    , PC(0)
    , uuid(0)
    , mscratch(0)
    , cta_csrs()
    , lane_launch{} {
}

void warp_t::reset(bool launch) {
  this->tmask.reset();
  // PC is excluded: a slot that has already run the startup resumes at its
  // dispatch window, which is derived from where the previous CTA left this
  // register, and a launch is not a device reset. It is zero-initialized at
  // construction, and every activation path assigns the PC before it is read.
  this->uuid = 0;
  // The trap CSRs are device state, as in the RTL: a device reset clears
  // them and a launch keeps them.
  if (!launch) {
    this->mstatus = 0;
    this->mepc    = 0;
    this->mcause  = 0;
  }
  this->rwin = 0;
  this->rpfx = -1;
  this->rwin_save = 0;
  // Register files live in OpcUnit and are reset there.
}

///////////////////////////////////////////////////////////////////////////////

Scheduler::Scheduler(const SimContext& ctx, const char* name, Core* core)
    : SimObject<Scheduler>(ctx, name)
    , core_(core)
    , warps_(VX_CFG_NUM_WARPS, VX_CFG_NUM_THREADS)
    , ipdom_size_(VX_CFG_NUM_THREADS - 1)
{
  // create child SimObjects (CTA dispatcher + barrier unit). Both are
  // registered with SimPlatform and get their own do_reset() calls.
  char sname[128];
  snprintf(sname, sizeof(sname), "%s-cta", name);
  cta_dispatcher_ = SimPlatform::instance().create_object<CtaDispatcher>(sname, core);
  snprintf(sname, sizeof(sname), "%s-barrier", name);
  barrier_unit_ = SimPlatform::instance().create_object<BarrierUnit>(sname, core, this);
}

Scheduler::~Scheduler() {}

void Scheduler::on_reset() {
  bool launch = SimPlatform::instance().launch_resetting();
  for (auto& warp : warps_) {
    warp.reset(launch);
  }

  stalled_warps_.reset();
  stalled_warps_next_.reset();
  active_warps_.reset();
  cta_active_view_.reset();
  cta_fire_cnt_ = 0;
  timeout_ctr_ = 0;
  timeout_enable_ = false;
  // Sequencers live on Core now; Core::on_reset() resets them.
  wspawn_.valid = false;
  wspawn_next_.valid = false;
  single_warp_r_ = false;

  // cta_dispatcher_ and barrier_unit_ are SimObjects — SimPlatform calls
  // their do_reset() directly.
}

void Scheduler::activate_warp(uint32_t wid, const cta_warp_record_t& rec) {
  auto& warp = warps_[wid];

  // Reusing a warp for the next CTA skips the one-time prologue and rewinds to
  // the kernel's per-CTA dispatch window — a fixed 20-byte (5-instruction)
  // sequence that reloads the entry pointer and kargs before re-calling.
  warp.PC       = rec.do_init ? rec.PC : (warp.PC - 20);
  warp.tmask    = rec.tmask;
  warp.mscratch = rec.mscratch;
  // each warp life starts in window 0 (the RTL's decode_sched_if.rwin_clr)
  warp.rwin = 0;
  warp.rpfx = -1;
  warp.rwin_save = 0;

  warp.cta_csrs.cta_id        = rec.cta_id;
  warp.cta_csrs.cta_rank      = rec.cta_rank;
  warp.cta_csrs.cta_size      = rec.cta_size;
  warp.cta_csrs.thread_idx[0] = rec.thread_idx[0];
  warp.cta_csrs.thread_idx[1] = rec.thread_idx[1];
  warp.cta_csrs.thread_idx[2] = rec.thread_idx[2];
  warp.cta_csrs.block_idx[0]  = rec.block_idx[0];
  warp.cta_csrs.block_idx[1]  = rec.block_idx[1];
  warp.cta_csrs.block_idx[2]  = rec.block_idx[2];
  warp.cta_csrs.block_dim[0]  = rec.block_dim[0];
  warp.cta_csrs.block_dim[1]  = rec.block_dim[1];
  warp.cta_csrs.block_dim[2]  = rec.block_dim[2];
  warp.cta_csrs.grid_dim[0]   = rec.grid_dim[0];
  warp.cta_csrs.grid_dim[1]   = rec.grid_dim[1];
  warp.cta_csrs.grid_dim[2]   = rec.grid_dim[2];
  warp.cta_csrs.entry         = rec.entry;
  warp.cta_csrs.lmem_addr     = rec.lmem_addr;
  warp.cta_csrs.cluster_size  = rec.cluster_size;
  if (rec.has_lane_payload) {
    warp.lane_launch = rec.lane_launch;
  }

  while (!warp.ipdom_stack.empty()) warp.ipdom_stack.pop();

  active_warps_.set(wid);
  // CTA activation is not the registered suspend/resume path; clear both the
  // current and next stall state so the freshly-dispatched warp is immediately
  // schedulable (no spurious one-cycle stall from the registered state).
  stalled_warps_.reset(wid);
  stalled_warps_next_.reset(wid);

  DP(3, "*** dispatch CTA warp: cid=" << core_->id()
     << ", wid=" << wid << ", cta_id=" << warp.cta_csrs.cta_id
     << ", rank=" << warp.cta_csrs.cta_rank << "/" << warp.cta_csrs.cta_size
     << ", tmask=" << warp.tmask
     << ", PC=0x" << std::hex << warp.PC << std::dec
     << ", blockIdx=(" << warp.cta_csrs.block_idx[0] << "," << warp.cta_csrs.block_idx[1] << ")"
     << ", mscratch=0x" << std::hex << warp.mscratch << std::dec);
}

void Scheduler::schedule_begin() {
  // Dispatch CTA warps, one per launch lane. The dispatcher picks from the
  // registered active set and its picks land the next cycle; a warp it
  // activates becomes schedulable the cycle after that.
  for (uint32_t i = 0; i < cta_fire_cnt_; ++i) {
    activate_warp(cta_fire_wids_[i], cta_fire_recs_[i]);
    stalled_warps_.set(cta_fire_wids_[i]);
  }
  cta_fire_cnt_ = cta_dispatcher_->step(cta_active_view_, cta_fire_wids_.data(), cta_fire_recs_.data());

  // A wspawn request launches its warps once the spawning warp is the only
  // active one, as of the cycle before. The spawned warps are schedulable the
  // cycle after they launch, when the spawning warp is released.
  if (wspawn_.valid && single_warp_r_) {
    // A spawn activates only warps whose register sets fit the running
    // kernel: one past the fit would share another warp's registers.
    uint32_t spawn_warps = std::min(wspawn_.num_warps, cta_dispatcher_->resident_warps());
    DP(3, "*** Activate " << (spawn_warps - 1) << " warps at PC: " << std::hex << wspawn_.nextPC << std::dec);
    auto spawning_mscratch = warps_.at(wspawn_.wid).mscratch;
    for (uint32_t i = 0; i < spawn_warps; ++i) {
      if (i == wspawn_.wid) {
        continue;
      }
      auto& warp = warps_.at(i);
      warp.PC = wspawn_.nextPC;
      warp.tmask.set(0);
      warp.mscratch = spawning_mscratch;
      warp.rwin = 0;
      warp.rpfx = -1;
      warp.rwin_save = 0;
      active_warps_.set(i);
      stalled_warps_.set(i);
      stalled_warps_next_.reset(i);
      DT(3, core_->name() << " warp-state: wid=" << i << ", active=true, stalled=false, tmask=" << warp.tmask);
    }
    wspawn_.valid = false;
    this->resume(wspawn_.wid);
  }
}

bool Scheduler::has_ready(const WarpMask& warp_mask) const {
  return (active_warps_ & ~stalled_warps_ & warp_mask).any();
}

instr_trace_t* Scheduler::schedule(const WarpMask& warp_mask) {
  int scheduled_warp = -1;

  // pick next ready warp
  for (size_t wid = 0, nw = VX_CFG_NUM_WARPS; wid < nw; ++wid) {
    if (active_warps_.test(wid) && !stalled_warps_.test(wid) && warp_mask.test(wid)) {
      scheduled_warp = wid;
      break;
    }
  }

  instr_trace_t* trace = nullptr;
  if (scheduled_warp != -1) {
    // get scheduled warp
    auto& warp = warps_.at(scheduled_warp);
    assert(warp.tmask.any());

    // Generate UUID
    uint64_t uuid = this->take_uuid(scheduled_warp);

    // Allocate trace with header (fetch reads instruction word into trace->code,
    // decode fills in the rest of the metadata).
    trace = core_->trace_pool().allocate(1);
    new (trace) instr_trace_t(uuid);
    trace->cid    = core_->id();
    trace->wid    = scheduled_warp;
    trace->cta_id = warp.cta_csrs.cta_id;
    trace->PC     = warp.PC;
    trace->tmask  = warp.tmask;

    // PC is advanced at decode (+2 for RVC, +4 otherwise) — matches
    // the hardware warp-PC update at decode.
    // Branch/JAL/JALR commit later overrides warp.PC with the
    // resolved target.

    // Suspend warp until decode resumes it (non-stalling) or commit (stalling).
    this->suspend(scheduled_warp);
  }

  return trace;
}

uint64_t Scheduler::take_uuid(uint32_t wid) {
#ifndef NDEBUG
  uint32_t g_wid = core_->id() * VX_CFG_NUM_WARPS + wid;
  return (uint64_t(g_wid) << 32) | warps_.at(wid).uuid++;
#else
  __unused(wid);
  return 0;
#endif
}

void Scheduler::schedule_end() {
  // Clock the registered warp-stall state. The suspend above, or a resume from
  // decode/commit/FU earlier this cycle, drives stalled_warps_next_ and only
  // becomes visible to the pick loop next cycle — so a warp released as its
  // instruction resolves is never re-scheduled the same cycle.
  stalled_warps_ = stalled_warps_next_;
  if (wspawn_next_.valid) {
    wspawn_ = wspawn_next_;
    wspawn_next_.valid = false;
  }
  single_warp_r_ = (active_warps_.count() == 1);
  cta_active_view_ = active_warps_;
  for (uint32_t i = 0; i < cta_fire_cnt_; ++i) {
    cta_active_view_.set(cta_fire_wids_[i]);
  }
  this->check_stall_timeout();
}

void Scheduler::check_stall_timeout() {
#ifdef EXT_SCHED_STALL_TIMEOUT
  constexpr uint64_t kTimeout = EXT_SCHED_STALL_TIMEOUT;
#else
  constexpr uint64_t kTimeout = VX_DBG_STALL_TIMEOUT;
#endif
  if (cta_fire_cnt_ != 0) {
    timeout_enable_ = true;
  }
  // Barrier traffic from asynchronous units (DXA, tc.commit) is progress
  // while every warp waits; the barrier unit may tick after this unit, so
  // its activity of the last cycle counts too.
  bool bar_active = SimPlatform::instance().cycles() <= barrier_unit_->last_active() + 1;
  bool all_stalled = active_warps_.any() && (active_warps_ == stalled_warps_) && !bar_active;
  if (!timeout_enable_ || !all_stalled) {
    timeout_ctr_ = 0;
    return;
  }
  if (++timeout_ctr_ < kTimeout) {
    return;
  }
  std::cerr << "*** " << this->name() << " timeout: cycles=" << timeout_ctr_
            << ", every active warp stalled:" << std::endl;
  for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
    if (!active_warps_.test(w)) {
      continue;
    }
    auto& warp = warps_.at(w);
    std::cerr << "    wid=" << w << ", PC=0x" << std::hex << warp.PC << std::dec
              << ", tmask=" << warp.tmask << " (lane 0 first)" << std::endl;
  }
  std::abort();
}

bool Scheduler::running() const {
  return active_warps_.any() || (cta_fire_cnt_ != 0) || cta_dispatcher_->running();
}

// suspend()/resume() drive the next-state; schedule() clocks it into the
// registered stalled_warps_ at the end of the cycle, so the change is observed
// only next cycle. Asserts check the next-state being mutated, not the
// registered value.
void Scheduler::suspend(uint32_t wid) {
  assert(active_warps_.test(wid));
  assert(!stalled_warps_next_.test(wid));
  stalled_warps_next_.set(wid);
  DT(3, core_->name() << " warp-state: wid=" << wid << ", stalled=true");
}

void Scheduler::resume(uint32_t wid) {
  assert(active_warps_.test(wid));
  assert(stalled_warps_next_.test(wid));
  stalled_warps_next_.reset(wid);
  DT(3, core_->name() << " warp-state: wid=" << wid << ", stalled=false");
}

void Scheduler::advance_pc(const instr_trace_t* trace, uint32_t inc) {
  warps_.at(trace->wid).PC += inc;
}

uint32_t Scheduler::reg_window(uint32_t wid) const {
  return warps_.at(wid).rwin;
}

void Scheduler::set_reg_window(uint32_t wid, uint32_t win) {
  warps_.at(wid).rwin = win;
  DT(3, core_->name() << " warp-state: wid=" << wid << ", rwin=0x" << std::hex << win << std::dec);
}

int32_t &Scheduler::reg_prefix(uint32_t wid) {
  return warps_.at(wid).rpfx;
}

void Scheduler::set_dec_prefix(uint32_t wid, bool pfx) {
  warps_.at(wid).dec_pfx = pfx;
}

void Scheduler::set_tmask(uint32_t wid, const ThreadMask &tmask) {
  auto& warp = warps_.at(wid);
  if (warp.tmask != tmask) {
    DT(3, core_->name() << " warp-state: wid=" << wid << ", tmask=" << tmask);
  }
  warp.tmask = tmask;
}

// RISC-V machine-mode synchronous exception cause codes (mcause).
// Standard 0..15; 24..31 reserved for custom by the privileged spec.
namespace {
  constexpr Word TRAP_CAUSE_MISALIGNED_FETCH = 0;
  constexpr Word TRAP_CAUSE_ILLEGAL_INSTR    = 2;
  constexpr Word TRAP_CAUSE_BREAKPOINT       = 3;
  constexpr Word TRAP_CAUSE_LOAD_MISALIGNED  = 4;
  constexpr Word TRAP_CAUSE_AMO_MISALIGNED   = 6;
  constexpr Word TRAP_CAUSE_AMO_ACCESS = 7;
  constexpr Word TRAP_CAUSE_ECALL_MMODE      = 11;
}

void Scheduler::branch_ctl(const BranchCtl &ctl) {
  switch (ctl.op) {
  case BranchCtl::RELEASE:
    break;
  case BranchCtl::JUMP:
    warps_.at(ctl.wid).PC = ctl.target;
    break;
  case BranchCtl::MISALIGNED:
    this->trigger_misaligned_fetch(ctl.wid, ctl.trap_pc, ctl.code, ctl.target);
    break;
  case BranchCtl::ECALL:
    this->trigger_ecall(ctl.wid, ctl.trap_pc);
    break;
  case BranchCtl::EBREAK:
    this->trigger_ebreak(ctl.wid, ctl.trap_pc);
    break;
  case BranchCtl::MRET:
    this->mret(ctl.wid);
    break;
  case BranchCtl::ILLEGAL:
    this->trigger_illegal(ctl.wid, ctl.trap_pc, ctl.code);
    break;
  case BranchCtl::LOAD_MISALIGNED:
    this->trigger_amo_check(ctl.wid, ctl.trap_pc, TRAP_CAUSE_LOAD_MISALIGNED);
    break;
  case BranchCtl::AMO_MISALIGNED:
    this->trigger_amo_check(ctl.wid, ctl.trap_pc, TRAP_CAUSE_AMO_MISALIGNED);
    break;
  case BranchCtl::AMO_ACCESS_FAULT:
    this->trigger_amo_check(ctl.wid, ctl.trap_pc, TRAP_CAUSE_AMO_ACCESS);
    break;
  }
  this->resume(ctl.wid);
}

void Scheduler::csr_write(const SchedCsrWrite &wr) {
  auto &warp = warps_.at(wr.wid);
  switch (wr.addr) {
  case VX_CSR_MSCRATCH: warp.mscratch = wr.value; break;
  case VX_CSR_MSTATUS:  warp.mstatus  = wr.value & MSTATUS_WMASK; break;
  case VX_CSR_MEPC:     warp.mepc     = wr.value & MEPC_WMASK; break;
  case VX_CSR_MCAUSE:   warp.mcause   = wr.value & TRAP_CAUSE_MASK; break;
  default: std::abort();
  }
}

void Scheduler::warp_ctl(const WarpCtl &ctl) {
  auto &warp = warps_.at(ctl.wid);
  switch (ctl.op) {
  case WarpCtl::RELEASE:
    break;
  case WarpCtl::EXIT:
    this->set_tmask(ctl.wid, ThreadMask(VX_CFG_NUM_THREADS));
    active_warps_.reset(ctl.wid);
    cta_dispatcher_->warp_done(ctl.wid);
    return;
  case WarpCtl::TMC:
    this->set_tmask(ctl.wid, ctl.tmask);
    break;
  case WarpCtl::SPLIT:
    if (ctl.divergent) {
      if (warp.ipdom_stack.size() == ipdom_size_) {
        std::cout << "IPDOM stack is full! size=" << warp.ipdom_stack.size() << ", PC=0x" << std::hex << warp.PC << std::dec << std::endl;
        std::abort();
      }
      warp.ipdom_stack.emplace(warp.tmask, ctl.pc);
    }
    this->set_tmask(ctl.wid, ctl.tmask);
    break;
  case WarpCtl::JOIN: {
    ThreadMask next_tmask = warp.tmask;
    if (ctl.stack_ptr != warp.ipdom_stack.size()) {
      if (warp.ipdom_stack.empty()) {
        std::cout << "IPDOM stack is empty!" << std::endl;
        std::abort();
      }
      auto &top = warp.ipdom_stack.top();
      if (top.fallthrough) {
        next_tmask = top.orig_tmask;
        warp.ipdom_stack.pop();
      } else {
        next_tmask = ~warp.tmask & top.orig_tmask;
        warp.PC = top.else_PC;
        top.fallthrough = true;
      }
    }
    this->set_tmask(ctl.wid, next_tmask);
  } break;
  case WarpCtl::WSPAWN:
    // registered: the request takes part in the launch check from next cycle
    wspawn_next_ = {true, ctl.num_warps, ctl.pc, ctl.wid};
    return;
  }
  this->resume(ctl.wid);
}

// Barrier handling lives in BarrierUnit. See barrier_unit.{h,cpp}.

void Scheduler::raise_trap(uint32_t wid, Word cause, Word trap_pc) {
  auto& warp = warps_.at(wid);
  warp.mstatus = (warp.mstatus & ~(MSTATUS_MIE | MSTATUS_MPIE))
               | ((warp.mstatus & MSTATUS_MIE) ? MSTATUS_MPIE : 0);
  // an instruction under a vx_rpfx restarts at the prefix, so that mret
  // re-executes it in the prefix's windows
  if (warp.dec_pfx) {
    trap_pc -= 4;
  }
  warp.mepc   = trap_pc & MEPC_WMASK;
  warp.mcause = cause & TRAP_CAUSE_MASK;
  warp.PC = csr_unit_->mtvec();
  // The handler runs in window 0; mret restores the windows. A pending
  // vx_rpfx is dropped: the trapping instruction consumed it, and mepc
  // restarts at that prefix.
  warp.rwin_save = warp.rwin;
  warp.rwin = 0;
  warp.rpfx = -1;
  DT(3, core_->name() << " trap: wid=" << wid << ", cause=" << cause
                      << ", mepc=0x" << std::hex << trap_pc << ", mtvec=0x" << csr_unit_->mtvec() << std::dec);
}

void Scheduler::mret(uint32_t wid) {
  auto& warp = warps_.at(wid);
  warp.mstatus = (warp.mstatus & ~MSTATUS_MIE) | MSTATUS_MPIE
               | ((warp.mstatus & MSTATUS_MPIE) ? MSTATUS_MIE : 0);
  warp.PC    = warp.mepc;
  warp.rwin = warp.rwin_save;
  DT(3, core_->name() << " mret: wid=" << wid
     << ", mepc=0x" << std::hex << warp.mepc << std::dec);
}

void Scheduler::trigger_ecall(uint32_t wid, Word trap_pc) {
  this->raise_trap(wid, TRAP_CAUSE_ECALL_MMODE, trap_pc);
}

void Scheduler::trigger_ebreak(uint32_t wid, Word trap_pc) {
  this->raise_trap(wid, TRAP_CAUSE_BREAKPOINT, trap_pc);
}

void Scheduler::trigger_illegal(uint32_t wid, Word trap_pc, uint32_t code) {
  if (csr_unit_->mtvec() == 0) {
    std::cerr << "Error: illegal instruction (mcause=" << TRAP_CAUSE_ILLEGAL_INSTR
              << ") with no trap handler (mtvec=0): " << core_->name() << ", wid=" << wid
              << ", PC=0x" << std::hex << trap_pc << ", instr=0x" << code << std::dec << std::endl;
    std::abort();
  }
  this->raise_trap(wid, TRAP_CAUSE_ILLEGAL_INSTR, trap_pc);
}

void Scheduler::trigger_amo_check(uint32_t wid, Word trap_pc, Word cause) {
  if (csr_unit_->mtvec() == 0) {
    std::cerr << "Error: atomic check trap (mcause=" << cause
              << ") with no trap handler (mtvec=0): " << core_->name() << ", wid=" << wid
              << ", PC=0x" << std::hex << trap_pc << std::dec << std::endl;
    std::abort();
  }
  this->raise_trap(wid, cause, trap_pc);
}

void Scheduler::trigger_misaligned_fetch(uint32_t wid, Word trap_pc, uint32_t code, Word target) {
  if (csr_unit_->mtvec() == 0) {
    std::cerr << "Error: instruction address misaligned (mcause=" << TRAP_CAUSE_MISALIGNED_FETCH
              << ") with no trap handler (mtvec=0): " << core_->name() << ", wid=" << wid
              << ", PC=0x" << std::hex << trap_pc << ", instr=0x" << code
              << ", target=0x" << target << std::dec << std::endl;
    std::abort();
  }
  this->raise_trap(wid, TRAP_CAUSE_MISALIGNED_FETCH, trap_pc);
}
