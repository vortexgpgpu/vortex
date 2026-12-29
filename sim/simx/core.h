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

#include <memory>
#include "types.h"
#include <mempool.h>
#include "instr_trace.h"
#include "VX_config.h"

namespace vortex {

class Socket;
class Scheduler;
class TcuUnit;
class SfuUnit;
class LocalMem;
class MemCoalescer;
struct PcProfTable;

class Core : public SimObject<Core> {
public:
  struct PerfStats {
    uint64_t cycles = 0;
    uint64_t instrs = 0;
    uint64_t sched_idle = 0;
    uint64_t active_warps = 0;
    uint64_t stalled_warps = 0;
    uint64_t issued_warps = 0;
    uint64_t issued_threads = 0;
    uint64_t fetch_stalls = 0;
    uint64_t ibuf_stalls = 0;
    uint64_t scrb_stalls = 0;
    uint64_t opds_stalls = 0;
    uint64_t alu_stalls = 0;
    uint64_t fpu_stalls = 0;
    uint64_t lsu_stalls = 0;
    uint64_t sfu_stalls = 0;
  #ifdef VX_CFG_EXT_TCU_ENABLE
    uint64_t tcu_stalls = 0;
  #endif
    uint64_t branches   = 0;
    uint64_t divergence = 0;
    uint64_t alu_instrs = 0;
    uint64_t fpu_instrs = 0;
    uint64_t lsu_instrs = 0;
    uint64_t sfu_instrs = 0;
  #ifdef VX_CFG_EXT_TCU_ENABLE
    uint64_t tcu_instrs = 0;
  #endif
    uint64_t ifetches = 0;
    uint64_t loads = 0;
    uint64_t stores = 0;
    uint64_t ifetch_latency = 0;
    uint64_t load_latency = 0;
  };

  // The ports of the units inside that face the icache and the dcache.
  std::vector<SimPortOut<MemReq>*> icache_req_out;
  std::vector<SimPortIn<MemRsp>*>  icache_rsp_in;

  std::vector<SimPortOut<MemReq>*> dcache_req_out;
  std::vector<SimPortIn<MemRsp>*>  dcache_rsp_in;

  // Warp releases from resolved branches (ALU) and warp-control ops (SFU).
  // A warp has at most one release in flight, so NUM_WARPS bounds each.
  SimPortIn<BranchCtl> branch_ctl_in;
  SimPortIn<WarpCtl>  warp_ctl_in;
  SimPortIn<uint32_t> bar_unlock_in;
  // The barrier unit's activity this cycle, for the stall watchdog.
  SimPortIn<bool> bar_active_in;
  // Warps an SFU unit releases from a decode stall when the stalling op retires.
  SimPortIn<uint32_t> sched_unlock_in;
  // Writes of the scheduler-held CSRs, from the CSR unit.
  SimPortIn<SchedCsrWrite> sched_csr_wr_in;
  // Per warp, whether at most one instruction is in flight (the asking WSYNC
  // itself).
  SimPortOut<WarpLevel> pending_alm_empty_out;

  // Global-barrier event links, wired core <-> cluster at elaboration; the
  // core passes them through to its barrier unit.
  SimEventLink<GbarArrive> gbar_arrive_out;
  SimEventLink<GbarResume> gbar_resume_in;

#ifdef VX_CFG_EXT_DXA_ENABLE
  // DXA barrier release: the raw id of the barrier a transfer completes,
  // passed through to the barrier unit.
  SimEventLink<uint32_t> dxa_bar_release_in;
#endif

  Core(const SimContext& ctx,
       const char* name,
       uint32_t core_id,
       Socket* socket
  );

  ~Core();

  bool running() const;

  void resume(uint32_t wid);

#ifdef VX_CFG_ICACHE_L0_ENABLE
  // The icache is being invalidated: so are the fetch slices' L0s.
  void icache_l0_flush();
#endif

  // Creates the fetch slices' L0s, if any; the socket calls it right after
  // creating the core, so that they tick after it.
  void create_fetch_l0s();

  // Every request has left the paths of the given LSU blocks (bit b for
  // block b) to the data cache and the local memory's inputs of those blocks
  // (a barrier's memory drain).
  bool mem_req_drained(uint32_t blocks) const;

  // A DCR cache flush: each dcache flush injector sends its token once the
  // core's stores have drained; done once every token is answered.
  void dcache_flush_begin(uint32_t fence_op);
  bool dcache_flush_done() const;

  uint32_t id() const {
    return core_id_;
  }

  Socket* socket() const {
    return socket_;
  }

  const std::shared_ptr<LocalMem>& local_mem() const;

  const std::shared_ptr<MemCoalescer>& mem_coalescer(uint32_t idx) const;

  Scheduler&  scheduler();

  // DTM debug-only accessors (sim/simx/dtm/debug_module.cpp). The debug
  // module calls them from the host loop between cycles, while the hart is
  // halted, apart from a periodic log of the running PC.
  Word dtm_get_pc(uint32_t wid) const;
  void dtm_set_pc(uint32_t wid, Word pc);
  Word dtm_get_ireg(uint32_t wid, uint32_t reg);
  void dtm_set_ireg(uint32_t wid, uint32_t reg, Word val);

  int dcr_write(uint32_t addr, uint32_t value);

#ifdef VX_CFG_VM_ENABLE
  // the device satp, which the satp CSR reads back
  void set_satp(uint64_t satp);
#endif

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value);

#ifdef VX_CFG_EXT_TCU_ENABLE
  std::shared_ptr<TcuUnit>& tcu_unit();
#endif

  std::shared_ptr<SfuUnit> sfu_unit();

  PoolAllocator<instr_trace_t, 64>& trace_pool();

  const PerfStats& perf_stats() const;
  PerfStats& perf_stats();

  // SIMX_PCPROF: this core's PC profile (nullptr when profiling is off)
  PcProfTable* pc_prof() const;

  int get_exitcode() const;

protected:
  void on_reset();
  void on_tick();
  // The pipeline stages poll the units around them: the core runs every cycle.

private:

  uint32_t core_id_;
  Socket*  socket_;

  class Impl;
  Impl* impl_;

  friend class SimObject<Core>;
};

} // namespace vortex
