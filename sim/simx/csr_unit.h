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

#include "constants.h"
#include "core.h"
#include "instr_trace.h"
#include <array>

namespace vortex {

class Core;
class Scheduler;

// CSR sub-unit of the SFU. Owns CSR semantics (get/set CSR, FPU rounding
// mode lookup, fflags update). Plain (non-SimObject) class owned by
// SfuUnit. It holds the per-warp fcsr and the core's mtvec; the CTA CSRs,
// mscratch and the per-warp trap CSRs live on the Scheduler.
class CsrUnit {
public:
  CsrUnit(Core *core, const Scheduler &sched, const Core::PerfStats &core_perf,
          SimPortOut<SchedCsrWrite> &sched_csr_wr_out)
      : core_(core)
      , sched_(sched)
      , core_perf_(core_perf)
      , sched_csr_wr_out_(sched_csr_wr_out) {}

  // Execute the CsrType side effects for `trace` (CSRRW / CSRRS / CSRRC).
  // Caller (SfuUnit) is responsible for the input/output channel push and
  // the latency.
  void process(instr_trace_t* trace);

  Word get_csr(uint32_t addr, uint32_t wid, uint32_t tid);
  void set_csr(uint32_t addr, Word value, uint32_t wid, uint32_t tid);

  // The rounding mode an FP op of warp `wid` uses: its own, or frm for the
  // dynamic mode (funct3 7).
  uint32_t fpu_rm(uint32_t funct3, uint32_t wid) const {
    return (funct3 == 0x7) ? (fcsr_.at(wid) >> 5) : funct3;
  }
  // OR an FP result's exception flags into the warp's fflags.
  void write_fflags(uint32_t wid, uint32_t fflags) { fcsr_.at(wid) |= (fflags & 0x1F); }

  // The trap vector, one per core: a write by any warp updates it for all.
  Word mtvec() const { return mtvec_; }

  // A device reset clears the trap vector; any reset clears the FP CSRs.
  void reset(bool launch);

  // The value of MPM counter CSR `addr` in class `perf_class`, for the host's
  // DCR read. Called between cycles only, so it may read units of other
  // execution domains; a kernel read of these CSRs returns zero.
  Word mpm_read(uint32_t addr, uint32_t perf_class) const;

private:
  // The core's id and the host's MPM reads; reads of the warp state go
  // through sched_, a kernel's mcycle/minstret reads through core_perf_, and
  // writes of the scheduler-held CSRs leave on sched_csr_wr_out_.
  Core* core_;
  const Scheduler &sched_;
  const Core::PerfStats &core_perf_;
  SimPortOut<SchedCsrWrite> &sched_csr_wr_out_;
  std::array<Byte, VX_CFG_NUM_WARPS> fcsr_{};
  std::array<uint32_t, VX_CFG_NUM_WARPS> sop_first_{};
  std::array<Word, VX_CFG_NUM_WARPS> sop_src_{};
  std::array<Word, VX_CFG_NUM_WARPS> sop_rdata_{};
  Word mtvec_ = 0;
#ifdef VX_CFG_VM_ENABLE
  // Readback mirror of the kernel-visible SATP CSR. Not a translation source:
  // the MMUs take their root from the device DCR (see Cluster::set_mmu_satp).
  uint64_t satp_ = 0;
#endif
};

} // namespace vortex
