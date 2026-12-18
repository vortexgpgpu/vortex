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

#include "processor.h"
#include "processor_impl.h"
#include "pc_prof.h"
#include "core.h"
#include "scheduler.h"
#ifdef VX_CFG_EXT_RASTER_ENABLE
#include "launch_merge.h"
#include "raster_core.h"
#include "sfu_unit.h"
#endif
#include <VX_types.h>
#ifdef VX_CFG_EXT_RTU_ENABLE
#include "rtu_raylog.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <execinfo.h>

using namespace vortex;

// Tick until done() holds, testing it first: `while (!done()) tick();`.
template <typename Done>
static void tick_until(Done&& done) {
  if (!done()) {
    SimPlatform::instance().run_until(done);
  }
}

static void simx_print_backtrace() {
  void* addrs[64];
  int count = ::backtrace(addrs, int(std::size(addrs)));
  char** symbols = ::backtrace_symbols(addrs, count);
  if (symbols == nullptr)
    return;
  std::cerr << "Backtrace (" << count << " frames):" << std::endl;
  for (int i = 0; i < count; ++i) {
    std::cerr << "  " << symbols[i] << std::endl;
  }
  std::free(symbols);
}

ProcessorImpl::ProcessorImpl()
  : clusters_(VX_CFG_NUM_CLUSTERS)
{
  SimPlatform::instance().initialize();
  static_assert(!VX_CFG_L2_SLICE_BIND || (VX_CFG_NUM_CLUSTERS == 1 && VX_CFG_L2_ENABLED && !VX_CFG_L3_ENABLED),
                "slice binding requires a single cluster with L2 as the LLC");
  static_assert(!VX_CFG_L2_SLICE_BIND || (ispow2(VX_CFG_PLATFORM_MEMORY_NUM_BANKS) && VX_CFG_PLATFORM_MEMORY_NUM_BANKS <= 64 && VX_CFG_L2_NUM_BANKS == VX_CFG_PLATFORM_MEMORY_NUM_BANKS && VX_CFG_L2_MEM_PORTS == VX_CFG_PLATFORM_MEMORY_NUM_BANKS && VX_CFG_L3_MEM_PORTS == VX_CFG_PLATFORM_MEMORY_NUM_BANKS),
                "slice binding requires equal power-of-two counts of L2 banks, memory ports, and DRAM channels");
  static_assert(!VX_CFG_L2_SLICE_BIND || (ispow2(VX_CFG_L2_SLICE_GRANULE) && VX_CFG_L2_SLICE_GRANULE >= VX_CFG_L2_LINE_SIZE && VX_CFG_L2_SLICE_GRANULE >= VX_CFG_PLATFORM_MEMORY_DATA_SIZE && ispow2(VX_CFG_PLATFORM_MEMORY_DATA_SIZE) && VX_CFG_PLATFORM_MEMORY_DATA_SIZE == VX_CFG_MEM_BLOCK_SIZE && VX_CFG_L2_SECTOR_SIZE == VX_CFG_MEM_BLOCK_SIZE && VX_CFG_L3_SECTOR_SIZE == VX_CFG_L2_SECTOR_SIZE),
                "slice binding requires a granule of at least one line and matching memory transfer sizes");
  static_assert(!VX_CFG_L2_SLICE_BIND || (log2ceil(VX_CFG_L2_SLICE_GRANULE) + log2ceil(VX_CFG_PLATFORM_MEMORY_NUM_BANKS) + (VX_CFG_PLATFORM_MEMORY_NUM_BANKS > 1) <= VX_CFG_MEM_ADDR_WIDTH),
                "slice binding granule and channel bits must fit the physical address");

  SimPlatform::instance().set_num_workers(SIMX_NUM_WORKERS);
  SimPlatform::instance().set_quantum(SIMX_QUANTUM_CYCLES);

  static_assert(VX_CFG_PLATFORM_MEMORY_DATA_SIZE >= VX_CFG_MEM_BLOCK_SIZE,
                "SimX needs a platform beat wide enough for one memory block");

  // create kernel management unit (SimObject)
  constexpr uint32_t total_cores = VX_CFG_NUM_CLUSTERS * NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  kmu_ = Kmu::Create("kmu", total_cores, VX_CFG_NUM_CLUSTERS);

  // create memory simulator; with the CP writing into the last-level cache,
  // the memory side carries a transfer's fills across the launch reset
  auto dram_config = DramSim::platform_config();

  {
    SimPlatform::LaunchKeepScope keep(CP_ON_L2 != 0 || CP_ON_L3 != 0);
    memsim_ = Memory::Create("dram", Memory::Config{VX_CFG_L3_MEM_PORTS, dram_config});
  }

  char sname[100];

  // create clusters
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    snprintf(sname, 100, "cluster%d", i);
    clusters_.at(i) = Cluster::Create(sname, i, this);
  }

#ifdef VX_CFG_EXT_RASTER_ENABLE
  // Draw kicks: a grid-less start reaches every cluster's raster engine.
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    kmu_->kick_out.at(i).bind(&clusters_.at(i)->raster_core()->kick_in);
  }
#endif

  if constexpr (VX_CFG_NUM_CLUSTERS > 1) {
    gbar_unit_ = GbarUnit::Create("gbar", VX_CFG_NUM_CLUSTERS);
    for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
      clusters_.at(i)->gbar_fwd_out.bind(&gbar_unit_->arrive_in);
      gbar_unit_->resume_out.at(i).bind(&clusters_.at(i)->gbar_fwd_resume_in);
    }
  }

  // Launch bus: a registered, credit-gated lane from the KMU to each core's
  // dispatcher; CTAs cross into the core's domain through the slice, and
  // admission credits return to the KMU through a slice of their own. With a
  // rasterizer, the cluster's raster engine is a second launch master: its
  // fragment launches merge with the KMU's ahead of the dispatcher.
  constexpr uint32_t cores_per_cluster = NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  for (uint32_t i = 0; i < total_cores; ++i) {
    snprintf(sname, 100, "kmu-lane%d", i);
    auto slice = RegSlice<kmu_req_t>::Create(sname, 1);
    auto* core = clusters_.at(i / cores_per_cluster)->get_core(i % cores_per_cluster);
    auto *dispatcher = core->scheduler().cta_dispatcher();
    kmu_->bus_out.at(i).bind(&slice->In);
#ifdef VX_CFG_EXT_RASTER_ENABLE
    auto *raster = clusters_.at(i / cores_per_cluster)->raster_core().get();
    snprintf(sname, 100, "raster-lane%d", i);
    RegSlice<kmu_req_t>::Ptr rslice;
    {
      SimPlatform::DomainScope raster_scope(raster);
      rslice = RegSlice<kmu_req_t>::Create(sname, 1);
    }
    raster->launch_out.at(i % cores_per_cluster).bind(&rslice->In);
    snprintf(sname, 100, "launch-merge%d", i);
    LaunchMerge::Ptr merge;
    {
      SimPlatform::DomainScope core_scope(core);
      merge = LaunchMerge::Create(sname);
    }
    slice->Out.bind(&merge->kmu_in);
    rslice->Out.bind(&merge->master_in);
    merge->launch_out.bind(&dispatcher->bus_in);
    merge->frag_launch_out.bind(&core->sfu_unit()->frag_launch_in);
    // latency 0: the merge is created after the core that sends the credit
    dispatcher->credit_out.bind(&merge->credit_in);
#endif
    snprintf(sname, 100, "kmu-credit%d", i);
    RegSlice<kmu_credit_t>::Ptr cslice;
    {
      // The return slice is owned by the sending core's partition so its
      // output is the registered crossing back into the uncore domain.
      SimPlatform::DomainScope core_scope(core);
      cslice = RegSlice<kmu_credit_t>::Create(sname, 1);
    }
    cslice->Out.bind(&kmu_->credit_in.at(i));
    // latency 0: the credit slice is created after its sender
#ifdef VX_CFG_EXT_RASTER_ENABLE
    merge->credit_out.bind(&cslice->In);
#else
    slice->Out.bind(&dispatcher->bus_in);
    dispatcher->credit_out.bind(&cslice->In);
#endif
  }

  // create L3 cache; when L3 is enabled it is the LLC, otherwise it is a
  // transparent bypass arbiter and the L2 (or L1) is the LLC.
  {
    SimPlatform::LaunchKeepScope keep(CP_ON_L2 != 0 || CP_ON_L3 != 0);
    l3cache_ = Cache::Create("l3cache", Cache::Config{
                                            !VX_CFG_L3_ENABLED,
                                            VX_CFG_L3_SIZE,                  // size
                                            log2ceil(VX_CFG_L3_LINE_SIZE),   // L
                                            log2ceil(VX_CFG_L3_SECTOR_SIZE), // S
                                            log2ceil(VX_CFG_L2_SECTOR_SIZE), // W
                                            VX_CFG_L3_NUM_WAYS,              // ways
                                            log2ceil(VX_CFG_L3_NUM_BANKS),   // B
                                            VX_CFG_XLEN,                     // address bits
                                            L3_CACHE_REQS,                   // request size
                                            VX_CFG_L3_MEM_PORTS,             // memory ports
                                            VX_CFG_L3_WRITEBACK,             // write-back
                                            false,                           // write response
                                            VX_CFG_L3_MSHR_SIZE,             // mshr size
                                            VX_CFG_L3_LATENCY,               // pipeline latency
                                            VX_CFG_L3_REPL_POLICY,           // replacement policy
                                            VX_CFG_L3_ENABLED != 0,          // is_llc when L3 is the LLC
                                            true,                            // non-cacheable bypass
                                            false,                           // bank_hash
                                            L3_SHARED_LLC,                   // shared_llc
                                            VX_CFG_L3_LAZY_FETCH != 0,       // lazy_fetch
                                            true,                            // core-response register (behind the bypass layer)
                                            0,                               // read_merge
                                            CP_ON_L3 != 0,                   // write_around
                                            VX_CFG_L3_MRSQ_SIZE,             // memory-response queue
                                            false,
                                            true,
                                            false,
                                            false,
                                            false,
                                            true,
                                            VX_CFG_L3_CRSQ_SIZE,
                                            VX_CFG_L3_MREQ_SIZE,
                                        });
  }

#if VX_CFG_EXT_A_ENABLED
  // Build-time invariant: every cache above the LLC must be write-through.
  // A write-back intermediate could absorb a store without the LLC seeing it;
  // a later SC on the same line would spuriously succeed (RVA permits
  // spurious failure, not spurious success).
#if VX_CFG_L3_ENABLED
  static_assert(!VX_CFG_DCACHE_WRITEBACK, "AMO requires write-through L1 (VX_CFG_DCACHE_WRITEBACK=0) when L3 is the LLC");
  static_assert(!VX_CFG_L2_WRITEBACK,     "AMO requires write-through L2 (VX_CFG_L2_WRITEBACK=0) when L3 is the LLC");
#elif VX_CFG_L2_ENABLED
  static_assert(!VX_CFG_DCACHE_WRITEBACK, "AMO requires write-through L1 (VX_CFG_DCACHE_WRITEBACK=0) when L2 is the LLC");
  // L1 is unconstrained when L1 itself is the LLC.
#endif

  // Non-LLC AMO passthrough: AmoProbe entries probe-and-invalidate the local
  // line then forward via mem_req_out tagged with AMO_PASSTHRU_TAG_FLAG so
  // the response routes back to core_rsp_out without installing a fill.
  // L1-only builds keep the dcache as the LLC and never enter this path.
#endif

  // connect L3 core interfaces
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    for (uint32_t j = 0; j < VX_CFG_L2_MEM_PORTS; ++j) {
      clusters_.at(i)->mem_req_out.at(j)->bind(l3cache_->core_req_in.at(i * VX_CFG_L2_MEM_PORTS + j));
      l3cache_->core_rsp_out.at(i * VX_CFG_L2_MEM_PORTS + j)->bind(clusters_.at(i)->mem_rsp_in.at(j));
    }
  }

#ifdef VX_CFG_VM_ENABLE
  // Device-level walker: every cluster's L2-TLB miss link folds through the
  // mux into one shared Ptw whose PTE fetches ride the LLC.
  dev_ptw_ = Ptw::Create("dev-ptw");
  dev_ptw_mux_ = PtwMux::Create("dev-ptwmux", VX_CFG_NUM_CLUSTERS);
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    clusters_.at(i)->ptw_req_out().bind(&dev_ptw_mux_->ReqIn.at(i));
    dev_ptw_mux_->RspOut.at(i).bind(&clusters_.at(i)->ptw_rsp_in());
  }
  dev_ptw_mux_->ReqOut.bind(&dev_ptw_->ReqIn);
  dev_ptw_->RspOut.bind(&dev_ptw_mux_->RspIn);
  // PTE fetches ride the LLC: the single cluster's L2 when that L2 is the
  // LLC (PTW_ON_L2), the L3's dedicated client slot otherwise.
  if constexpr (PTW_ON_L2 != 0) {
    dev_ptw_->MemReqOut.bind(&clusters_.at(0)->ptw_mem_req_in());
    clusters_.at(0)->ptw_mem_rsp_out().bind(&dev_ptw_->MemRspIn);
  } else {
    dev_ptw_->MemReqOut.bind(l3cache_->core_req_in.at(VX_CFG_L3_PTW_IDX));
    l3cache_->core_rsp_out.at(VX_CFG_L3_PTW_IDX)->bind(&dev_ptw_->MemRspIn);
  }
#endif

  // The CP DMA's client slot on the shared last-level cache.
  if constexpr (CP_ON_L2 != 0 || CP_ON_L3 != 0) {
    SimPlatform::LaunchKeepScope keep(true);
    cp_llc_port_ = CpLlcPort::Create("cp-llc-port");
    if constexpr (CP_ON_L2 != 0) {
      cp_llc_port_->MemReqOut.bind(&clusters_.at(0)->cp_mem_req_in());
      clusters_.at(0)->cp_mem_rsp_out().bind(&cp_llc_port_->MemRspIn);
    } else {
      cp_llc_port_->MemReqOut.bind(l3cache_->core_req_in.at(L3_CP_IDX));
      l3cache_->core_rsp_out.at(L3_CP_IDX)->bind(&cp_llc_port_->MemRspIn);
    }
  }

  // connect L3 memory interfaces
  for (uint32_t i = 0; i < VX_CFG_L3_MEM_PORTS; ++i) {
    l3cache_->mem_req_out.at(i)->bind(memsim_->mem_req_in.at(i));
    memsim_->mem_rsp_out.at(i)->bind(l3cache_->mem_rsp_in.at(i));
  }

#ifndef NDEBUG
  // dump device configuration
  std::cout << "CONFIGS:"
            << " num_threads=" << VX_CFG_NUM_THREADS
            << ", num_warps=" << VX_CFG_NUM_WARPS
            << ", num_cores=" << VX_CFG_NUM_CORES
            << ", num_clusters=" << VX_CFG_NUM_CLUSTERS
            << ", socket_size=" << VX_CFG_SOCKET_SIZE
            << ", local_mem_base=0x" << std::hex << VX_MEM_LMEM_BASE_ADDR << std::dec
            << ", num_barriers=" << VX_CFG_NUM_BARRIERS
            << std::endl;
#endif
  // reset the device
  this->reset();
}

ProcessorImpl::~ProcessorImpl() {
  this->pc_prof_end();
  SimPlatform::instance().finalize();
}

void ProcessorImpl::attach_ram(RAM* ram) {
  ram_ = ram;
  memsim_->attach_ram(ram);
#ifdef VX_CFG_EXT_RTU_ENABLE
  rtu::raylog::attach_ram(ram);
#endif
}

void ProcessorImpl::flush_caches(uint32_t fence_op) {
  // Cache hierarchy is drained inside-out: issue all L1 flush_begin() calls
  // up-front so icache, dcache, and graphics caches flush in parallel, then
  // tick until all surfaces report flush_done().

  // L1 surfaces: dcache + icache + graphics caches.
  // Each walks, writing back and dropping its lines, under the fence rule.
  for (auto& cluster : clusters_) {
    cluster->dcache_flush_begin(fence_op);
    cluster->icache_flush_begin();
#ifdef VX_CFG_EXT_TEX_ENABLE
    cluster->tcache_flush_begin();
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    cluster->rcache_flush_begin();
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
    cluster->ocache_flush_begin();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    cluster->rtcache_flush_begin();
#endif
  }
  tick_until([&]() {
    bool all_done = true;
    for (auto& cluster : clusters_) {
      if (!cluster->dcache_flush_done()) { all_done = false; break; }
      if (!cluster->icache_flush_done()) { all_done = false; break; }
#ifdef VX_CFG_EXT_TEX_ENABLE
      if (!cluster->tcache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
      if (!cluster->rcache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
      if (!cluster->ocache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
      if (!cluster->rtcache_flush_done()) { all_done = false; break; }
#endif
    }
    return all_done && SimPlatform::instance().idle();
  });

  // L2 caches.
  for (auto& cluster : clusters_) {
    cluster->l2_flush_begin(fence_op);
  }
  tick_until([&]() {
    for (auto& cluster : clusters_) {
      if (!cluster->l2_flush_done()) {
        return false;
      }
    }
    return SimPlatform::instance().idle();
  });

  // L3 cache (single instance at processor level).
  l3cache_->flush_begin(fence_op);
  tick_until([&]() { return l3cache_->flush_done() && SimPlatform::instance().idle(); });
}

// VX_SIMX_LAUNCH_LOG=1 prints one line per launch to stderr: the kernel entry,
// the grid, whether it is a delegated (raster) launch, the device cycles it
// took from its start pulse to its drain, the instructions it retired and the
// raster engines' busy cycles. Instrumentation only; it changes no behaviour.
static bool simx_launch_log() {
  static const bool on = [] {
    const char *v = std::getenv("VX_SIMX_LAUNCH_LOG");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return on;
}

uint64_t ProcessorImpl::retired_instrs() const {
  uint64_t n = 0;
  for (auto &cluster : clusters_) {
    for (uint32_t c = 0; c < NUM_SOCKETS * VX_CFG_SOCKET_SIZE; ++c) {
      n += cluster->get_core(c)->perf_stats().instrs;
    }
  }
  return n;
}

int ProcessorImpl::run() {
  this->launch_reset();
  kmu_->start();
  this->pc_prof_begin();

  const bool log = simx_launch_log();
  const uint64_t cycles0 = SimPlatform::instance().cycles();
  uint64_t instrs0 = 0, raster0 = 0;
#ifdef VX_CFG_EXT_GEOM_ENABLE
  uint64_t geom_busy0 = 0, geom_recs0 = 0, geom_culled0 = 0, geom_prims0 = 0, geom_jobs0 = 0;
#endif
  if (log) {
    instrs0 = this->retired_instrs();
#ifdef VX_CFG_EXT_RASTER_ENABLE
    for (auto &cluster : clusters_) {
      raster0 += cluster->raster_core()->perf_stats().raster_cycles;
#ifdef VX_CFG_EXT_GEOM_ENABLE
      const auto &g = cluster->raster_core()->geom_perf_stats();
      geom_busy0 += g.busy_cycles;
      geom_recs0 += g.records;
      geom_culled0 += g.small_culled;
      geom_prims0 += g.prims;
      geom_jobs0 += g.jobs;
#endif
    }
#endif
  }
  int exitcode = 0;
  // Evaluated after every cycle (see SimPlatform::run_until). busy: a core
  // still runs, so the launch cannot end.
  auto stop = [&](bool busy) {
    if (busy) {
      return false;
    }
    bool any_running = false;
    for (auto cluster : clusters_) {
      if (cluster->running()) {
        any_running = true;
      } else {
        exitcode |= cluster->get_exitcode();
      }
    }
    // CTAs the KMU has not handed out keep the launch open, even when every
    // core is idle.
    if (kmu_->running()) {
      any_running = true;
    }
#ifdef VX_CFG_VM_ENABLE
    // A walk in flight holds no channel packet while it waits on memory,
    // so quiescence must ask the device walker directly.
    if (dev_ptw_->busy()) {
      any_running = true;
    }
#endif
    // A page fault kills its accesses. Most warps drain on the kill
    // responses, but one on a path that owes no response (an instruction
    // fetch) would stall forever: end the launch as soon as a fault is
    // latched and the fabric is quiet, and let the host read the report.
    bool faulted = this->mmu_fault_pending();
    // Stop only when cores are idle AND the platform holds no undelivered
    // work: a cache bank's pipeline is one of its own ports, so cache-pipe
    // state (and any in-flight cache→memory writethrough) shows up in
    // idle(), as do launch-lane CTAs and barrier hops between domains.
    return (!any_running || faulted) && SimPlatform::instance().idle();
  };

  // With one cluster, a running core leaves no idle cluster whose exit code
  // the check would collect, so the launch can let its cores vote. With
  // several clusters, or with VM (a latched fault ends the launch while cores
  // run), every cycle takes the full check.
#ifdef VX_CFG_VM_ENABLE
  constexpr bool voted = false;
#else
  constexpr bool voted = (VX_CFG_NUM_CLUSTERS == 1);
#endif
  if constexpr (voted) {
    std::vector<Core*> cores;
    for (uint32_t c = 0; c < NUM_SOCKETS * VX_CFG_SOCKET_SIZE; ++c) {
      cores.push_back(clusters_.at(0)->get_core(c));
    }
    SimPlatform::instance().run_until(stop, cores, [](Core* core) { return core->running(); });
  } else {
    SimPlatform::instance().run_until([&]() { return stop(false); });
  }

  this->pc_prof_end();

  if (log) {
    uint64_t raster1 = 0;
#ifdef VX_CFG_EXT_RASTER_ENABLE
    for (auto &cluster : clusters_) {
      raster1 += cluster->raster_core()->perf_stats().raster_cycles;
    }
#endif
    std::fprintf(stderr, "[VXLAUNCH] entry=0x%llx grid=%u,%u,%u block=%u delegated=%d ticks=%llu instrs=%llu raster_busy=%llu",
                 (unsigned long long)kmu_->entry(), kmu_->grid_dim(0), kmu_->grid_dim(1),
                 kmu_->grid_dim(2), kmu_->block_dim(0), kmu_->launch_delegated() ? 1 : 0,
                 (unsigned long long)(SimPlatform::instance().cycles() - cycles0), (unsigned long long)(this->retired_instrs() - instrs0),
                 (unsigned long long)(raster1 - raster0));
#ifdef VX_CFG_EXT_GEOM_ENABLE
    uint64_t geom_busy1 = 0, geom_recs1 = 0, geom_culled1 = 0, geom_prims1 = 0, geom_jobs1 = 0;
    for (auto &cluster : clusters_) {
      const auto &g = cluster->raster_core()->geom_perf_stats();
      geom_busy1 += g.busy_cycles;
      geom_recs1 += g.records;
      geom_culled1 += g.small_culled;
      geom_prims1 += g.prims;
      geom_jobs1 += g.jobs;
    }
    std::fprintf(stderr, " geom_busy=%llu geom_records=%llu geom_small_culled=%llu",
                 (unsigned long long)(geom_busy1 - geom_busy0),
                 (unsigned long long)(geom_recs1 - geom_recs0),
                 (unsigned long long)(geom_culled1 - geom_culled0));
    std::fprintf(stderr, " geom_prims=%llu geom_jobs=%llu",
                 (unsigned long long)(geom_prims1 - geom_prims0),
                 (unsigned long long)(geom_jobs1 - geom_jobs0));
#endif
    std::fprintf(stderr, "\n");
  }

  return exitcode;
}

void ProcessorImpl::pc_prof_begin() {
  pc_prof_c0_ = SimPlatform::instance().cycles();
  pc_prof_open_ = PcProf::enabled();
}

void ProcessorImpl::pc_prof_end() {
  if (!pc_prof_open_) {
    return;
  }
  pc_prof_open_ = false;
  std::vector<PcProfTable *> prof_tables;
  for (auto &cluster : clusters_) {
    for (uint32_t c = 0; c < NUM_SOCKETS * VX_CFG_SOCKET_SIZE; ++c) {
      prof_tables.push_back(cluster->get_core(c)->pc_prof());
    }
  }
  PcProf::dump(prof_tables, SimPlatform::instance().cycles() - pc_prof_c0_);
}

void ProcessorImpl::cp_mem_write(uint64_t addr, const void* src, uint64_t size, bool noalloc) {
  this->cp_mem_transfer(addr, static_cast<const uint8_t*>(src), nullptr, size, noalloc);
}

void ProcessorImpl::cp_mem_read(uint64_t addr, void* dst, uint64_t size) {
  this->cp_mem_transfer(addr, nullptr, static_cast<uint8_t*>(dst), size, false);
}

void ProcessorImpl::cp_mem_transfer(uint64_t addr, const uint8_t* src, uint8_t* dst, uint64_t size, bool noalloc) {
  VX_ASSERT(cp_llc_port_, "no CP port on the last-level cache");
  if (!platform_reset_) {
    this->reset();
  }
  while (size != 0) {
    uint32_t offset = uint32_t(addr % CP_MEM_DATA_SIZE);
    uint32_t n = uint32_t(std::min<uint64_t>(size, CP_MEM_DATA_SIZE - offset));
    cp_llc_port_->push(addr - offset, src, dst, offset, n, noalloc);
    addr += n;
    size -= n;
    if (src) {
      src += n;
    }
    if (dst) {
      dst += n;
    }
  }
  tick_until([&]() { return cp_llc_port_->idle(); });
}

void ProcessorImpl::launch_reset() {
  // The device resets once; a launch is not a device reset, so the caches keep
  // their lines and only the command processor's flushes drop them.
  if (!platform_reset_) {
    this->reset();
  }
  if (cp_llc_port_) {
    // The launch fence follows the CP's DMA writes, and the kernel starts once
    // the last-level cache has taken them. A write that missed still has its
    // line fill in flight, as on the hardware, so the memory side keeps its
    // state across the reset and the kernel meets those fills.
    if (cp_llc_port_->writes_pending()) {
      cp_llc_port_->fence();
    }
    tick_until([&]() { return cp_llc_port_->idle(); });
  }
  SimPlatform::instance().reset_launch();
  is_cycle_initialized_ = false;
}

bool ProcessorImpl::mmu_fault_pending() const {
#ifdef VX_CFG_VM_ENABLE
  return dev_ptw_->fault_info().valid;
#else
  return false;
#endif
}

void ProcessorImpl::reset() {
  SimPlatform::instance().reset();
  platform_reset_ = true;
  is_cycle_initialized_ = false;
}

bool ProcessorImpl::cycle() {
  // Lazy first-call init mirrors run()'s top-of-loop sequence so the
  // external driver doesn't need to choreograph reset + kmu start
  // separately. A reset clears is_cycle_initialized_ so a back-to-back
  // kernel launch re-dispatches.
  if (!is_cycle_initialized_) {
    this->start_launch();
  }
  SimPlatform::instance().tick();
  if (!this->any_running()) {
    this->pc_prof_end();
    return false;
  }
  return true;
}

void ProcessorImpl::start_launch() {
  this->launch_reset();
  kmu_->start();
  is_cycle_initialized_ = true;
  this->pc_prof_begin();
}

int ProcessorImpl::dcr_write(uint32_t addr, uint32_t value) {
  // KMU DCRs route to the KMU and are not broadcast to cores.
  bool is_kmu_dcr = (addr >= VX_DCR_KMU_STATE_BEGIN && addr < VX_DCR_KMU_STATE_END);
  if (is_kmu_dcr) {
    kmu_->dcr_write(addr, value);
    return 0;
  }
  if (addr == VX_DCR_BASE_CACHE_FLUSH) {
    // The flush itself runs on the per-core reads.
    flush_op_ = value & ((1u << VX_FENCE_OP_BITS) - 1);
    // a cache flush is ACQ|REL at device or system scope
    assert((flush_op_ | VX_FENCE_SYS) == (VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS));
    return 0;
  }
#ifdef VX_CFG_VM_ENABLE
  // Device SATP for the shared walker complex, assembled from two
  // 32-bit halves and fanned out to every cluster on the high write.
  if (addr == VX_DCR_MMU_SATP_LO) {
    mmu_satp_ = (mmu_satp_ & ~uint64_t(0xFFFFFFFF)) | value;
    return 0;
  }
  if (addr == VX_DCR_MMU_FAULT_INFO) {
    // Write-to-clear: the host drops the report once it has read it, so a
    // fault raised by one launch stays readable across the next one's reset.
    dev_ptw_->clear_fault();
    return 0;
  }
  if (addr == VX_DCR_MMU_SATP_HI) {
    mmu_satp_ = (mmu_satp_ & 0xFFFFFFFF) | ((uint64_t)value << 32);
    dev_ptw_->set_satp(mmu_satp_);
    for (auto& cluster : clusters_) {
      cluster->set_mmu_satp(mmu_satp_);
    }
    return 0;
  }
#endif
  for (auto& cluster : clusters_) {
    int ret = cluster->dcr_write(addr, value);
    if (ret != 0)
      return ret;
  }
  return 0;
}

int ProcessorImpl::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  if (addr == VX_DCR_BASE_CACHE_FLUSH) {
    // After flush_caches() returns every dirty line of the flushed levels has
    // reached memsim_'s backing RAM; a device-scope flush leaves the shared
    // last-level cache in place.
    this->flush_caches(flush_op_);
    *value = 0;
    return 0;
  }
#ifdef VX_CFG_VM_ENABLE
  if (addr == VX_DCR_MMU_FAULT_VA
   || addr == VX_DCR_MMU_FAULT_VA_HI
   || addr == VX_DCR_MMU_FAULT_INFO) {
    // The device walker owns the (single) fault latch; it clears on
    // reset, so each launch starts with a clean report.
    *value = 0;
    const auto& f = dev_ptw_->fault_info();
    if (f.valid) {
      if (addr == VX_DCR_MMU_FAULT_INFO) {
        *value = VX_MMU_FAULT_VALID
               | (((uint32_t)f.access << VX_MMU_FAULT_ACCESS_SH) & VX_MMU_FAULT_ACCESS)
               | (f.amo ? VX_MMU_FAULT_AMO : 0u);
      } else if (addr == VX_DCR_MMU_FAULT_VA) {
        *value = (uint32_t)f.va;
      } else {
        *value = (uint32_t)(f.va >> 32);
      }
    }
    return 0;
  }
#endif
  for (auto& cluster : clusters_) {
    int ret = cluster->dcr_read(addr, tag, value);
    if (ret != 0)
      return ret;
  }
  return 0;
}

Core* ProcessorImpl::get_first_core() const {
  if (clusters_.empty()) return nullptr;
  return clusters_.at(0)->get_core(0);
}

bool ProcessorImpl::any_running() const {
  for (auto& cluster : clusters_) {
    if (cluster->running()) return true;
  }
  return !SimPlatform::instance().idle();
}

ProcessorImpl::PerfStats ProcessorImpl::perf_stats() const {
  ProcessorImpl::PerfStats perf;
  perf.mem_reads   = memsim_->perf_stats().reads;
  perf.mem_writes  = memsim_->perf_stats().writes;
  perf.mem_latency = memsim_->perf_stats().latency;
  perf.l3cache     = l3cache_->perf_stats();
  perf.memsim      = memsim_->perf_stats();
#ifdef VX_CFG_VM_ENABLE
  perf.ptw         = dev_ptw_->perf_stats();
#endif
  return perf;
}

///////////////////////////////////////////////////////////////////////////////

Processor::Processor()
  : impl_(new ProcessorImpl())
{}

Processor::~Processor() {
  delete impl_;
}

void Processor::attach_ram(RAM* mem) {
  impl_->attach_ram(mem);
}

void Processor::reset() {
  impl_->reset();
}

void Processor::cp_mem_write(uint64_t addr, const void* src, uint64_t size, bool noalloc) {
  impl_->cp_mem_write(addr, src, size, noalloc);
}

void Processor::cp_mem_read(uint64_t addr, void* dst, uint64_t size) {
  impl_->cp_mem_read(addr, dst, size);
}

bool Processor::cp_llc_client() const {
  return (CP_ON_L2 != 0) || (CP_ON_L3 != 0);
}

uint64_t Processor::cp_llc_size() const {
  return (CP_ON_L3 != 0) ? VX_CFG_L3_SIZE : VX_CFG_L2_SIZE;
}

void Processor::start_launch() {
  impl_->start_launch();
}

void Processor::start_kmu() {
  impl_->kmu().start();
}

bool Processor::any_running() const {
  return impl_->any_running();
}

Core* Processor::get_first_core() const {
  return impl_->get_first_core();
}

int Processor::run() {
  try {
    return impl_->run();
  } catch (const std::exception& e) {
    std::cerr << "Error: exception: " << e.what() << std::endl;
    if (std::getenv("SIMX_BACKTRACE") != nullptr) {
      simx_print_backtrace();
    }
  } catch (...) {
    std::cerr << "Error: unknown exception." << std::endl;
    if (std::getenv("SIMX_BACKTRACE") != nullptr) {
      simx_print_backtrace();
    }
  }
  return -1;
}

bool Processor::cycle() {
  return impl_->cycle();
}

void Processor::set_mem_telemetry_hook(std::function<void(const MemReq&)> hook) {
  impl_->set_mem_telemetry_hook(std::move(hook));
}

int Processor::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Processor::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}
