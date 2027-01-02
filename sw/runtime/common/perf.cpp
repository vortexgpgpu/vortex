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

// ============================================================================
// perf.cpp — vortex2.h MPM performance-counter report.
//
// vx_device_dump_perf walks the per-core / cluster / cache MPM counters via
// the public vx_device_query + vx_device_mpm_query primitives and prints a
// formatted report. Profiling class is selected by VORTEX_PROFILING: a class
// number (VX_DCR_MPM_CLASS_*), or `all` for every class the device has.
// ============================================================================

#include <common.h>
#include <vortex2.h>
#include "vortex2_internal.h"  // Device / to_device — vx_device_mpm_query CP access

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

// VORTEX_PROFILING=all: every MPM class the device has, from one run. A class
// only selects which counters an MPM read returns (VX_csr_mpm.sv, SimX's
// csr_unit); every class counts during the run, so one run reports them all.
static constexpr int kProfilingClassAll = -1;

class ProfilingMode {
public:
  ProfilingMode() : mpm_class_(0) {
    auto profiling_s = getenv("VORTEX_PROFILING");
    if (profiling_s) {
      if (0 == std::strcmp(profiling_s, "all")) {
        mpm_class_ = kProfilingClassAll;
      } else {
        mpm_class_ = std::atoi(profiling_s);
      }
    }
  }

  ~ProfilingMode() {}

  int mpm_class() const {
    return mpm_class_;
  }

private:
  int mpm_class_;
};

static int get_profiling_mode() {
  static ProfilingMode gProfilingMode;
  return gProfilingMode.mpm_class();
}

static inline double safe_div(double num, double den) {
  return (den == 0.0) ? 0.0 : (num / den);
}

static inline int calc_percent(uint64_t part, uint64_t total) {
  return (total == 0) ? 0 : (int)std::lround(safe_div((double)part, (double)total) * 100.0);
}

static inline int calc_ratio(uint64_t misses, uint64_t accesses) {
  if (accesses == 0)
    return 0;
  double miss_rate = safe_div((double)misses, (double)accesses);
  return (int)std::lround((1.0 - miss_rate) * 100.0);
}

static inline int calc_utility(uint64_t useful, uint64_t stalls) {
  return calc_percent(useful, useful + stalls);
}

static inline double bytes_to_GB(uint64_t bytes) {
  return (double)bytes / 1e9;
}

static inline void perf_print_core(FILE *stream, int core_id, const char *fmt, ...) {
  std::va_list args;
  va_start(args, fmt);
  std::fprintf(stream, "PERF: core%d: ", core_id);
  std::vfprintf(stream, fmt, args);
  std::fprintf(stream, "\n");
  va_end(args);
}

static inline void perf_print(FILE *stream, const char *fmt, ...) {
  std::va_list args;
  va_start(args, fmt);
  std::fprintf(stream, "PERF: ");
  std::vfprintf(stream, fmt, args);
  std::fprintf(stream, "\n");
  va_end(args);
}

// -----------------------------------------------------------------------------
// Data structs
// -----------------------------------------------------------------------------

struct CoreCounters {
  uint64_t cycles = 0;
  uint64_t instrs = 0;

  // scheduler
  uint64_t sched_idle = 0;
  uint64_t active_warps = 0;
  uint64_t stalled_warps = 0;
  uint64_t issued_warps = 0;
  uint64_t issued_threads = 0;

  // pipeline stalls
  uint64_t stall_fetch = 0;
  uint64_t stall_ibuf = 0;
  uint64_t stall_scrb = 0;
  uint64_t stall_opds = 0;
  uint64_t stall_alu = 0;
  uint64_t stall_fpu = 0;
  uint64_t stall_lsu = 0;
  uint64_t stall_sfu = 0;
  uint64_t stall_tcu = 0;

  // workload mix
  uint64_t instr_alu = 0;
  uint64_t instr_fpu = 0;
  uint64_t instr_lsu = 0;
  uint64_t instr_sfu = 0;
  uint64_t instr_tcu = 0;

  // branches
  uint64_t branches = 0;
  uint64_t divergence = 0;

  // memory (front-end + LSU)
  uint64_t ifetches = 0;
  uint64_t ifetch_lt = 0;
  uint64_t loads = 0;
  uint64_t load_lt = 0;
  uint64_t stores = 0;

  // primitive-order merge
  uint64_t frag_waits = 0;
  uint64_t frag_skips = 0;

  // memory
  uint64_t mem_reads = 0;
  uint64_t mem_writes = 0;
};

struct CacheCounters {
  uint64_t reads = 0;
  uint64_t writes = 0;
  uint64_t miss_r = 0;
  uint64_t miss_w = 0;
  uint64_t bank_st = 0;
  uint64_t mshr_st = 0;
};

struct RtuCounters {
  uint64_t rays = 0;
  uint64_t hits = 0;
  uint64_t box_tests = 0;
  uint64_t tri_tests = 0;
  uint64_t callbacks = 0;
  uint64_t busy = 0;
  uint64_t evictions = 0;
  uint64_t restores = 0;
  uint64_t refetches = 0;
  uint64_t leaks = 0;
  CacheCounters rtcache;

  RtuCounters& operator+=(const RtuCounters& rhs) {
    rays           += rhs.rays;
    hits           += rhs.hits;
    box_tests      += rhs.box_tests;
    tri_tests      += rhs.tri_tests;
    callbacks      += rhs.callbacks;
    busy           += rhs.busy;
    evictions += rhs.evictions;
    restores += rhs.restores;
    refetches += rhs.refetches;
    leaks += rhs.leaks;
    rtcache.reads  += rhs.rtcache.reads;
    rtcache.miss_r += rhs.rtcache.miss_r;
    return *this;
  }
};

static vx_result_t query_rtu_counters(vx_device_h hdevice, uint32_t mpm_class,
                                      uint32_t core_id, RtuCounters* c) {
  const struct {
    uint32_t addr;
    uint64_t* value;
  } fields[] = {
    {VX_CSR_MPM_RTU_RAYS,       &c->rays},
    {VX_CSR_MPM_RTU_HITS,       &c->hits},
    {VX_CSR_MPM_RTU_BOX_TESTS,  &c->box_tests},
    {VX_CSR_MPM_RTU_TRI_TESTS,  &c->tri_tests},
    {VX_CSR_MPM_RTU_CALLBACKS,  &c->callbacks},
    {VX_CSR_MPM_RTU_BUSY,       &c->busy},
      {VX_CSR_MPM_RTU_EVICTS, &c->evictions},
      {VX_CSR_MPM_RTU_RESTORES, &c->restores},
      {VX_CSR_MPM_RTU_REFETCHES, &c->refetches},
      {VX_CSR_MPM_RTU_LEAKS, &c->leaks},
    {VX_CSR_MPM_RTCACHE_READS,  &c->rtcache.reads},
    {VX_CSR_MPM_RTCACHE_MISS_R, &c->rtcache.miss_r},
  };
  for (const auto& f : fields) {
    CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, f.addr, core_id, f.value), { return err; });
  }
  return VX_SUCCESS;
}

// Raw counters first (name=value), derived metrics in parentheses. `units` is
// the number of RTU sockets the counters were summed over, so the utilization
// stays a per-RTU average.
static void print_rtu_counters(FILE* stream, int core_id, const RtuCounters& c,
                               uint64_t cycles, uint64_t units) {
  const double rays = (double)c.rays;
  const double unit_cycles = (double)cycles * (double)units;
  char buf[768];
  std::snprintf(buf, sizeof(buf),
    "rtu: rays=%" PRIu64 ", hits=%" PRIu64 " (rate=%d%%), box_tests=%" PRIu64 " (%.1f/ray)"
    ", tri_tests=%" PRIu64 " (%.1f/ray), callbacks=%" PRIu64 ", busy=%" PRIu64 " (util=%d%%)"
                ", evictions=%" PRIu64 ", restores=%" PRIu64 ", refetches=%" PRIu64 ", leaks=%" PRIu64
    "; rtcache: reqs=%" PRIu64 " (%.1f/ray), miss=%" PRIu64 " (hit=%d%%)",
    c.rays, c.hits, calc_percent(c.hits, c.rays),
    c.box_tests, safe_div((double)c.box_tests, rays),
    c.tri_tests, safe_div((double)c.tri_tests, rays),
    c.callbacks,
    c.busy, (int)std::lround(safe_div((double)c.busy, unit_cycles) * 100.0),
                c.evictions, c.restores, c.refetches, c.leaks,
    c.rtcache.reads, safe_div((double)c.rtcache.reads, rays),
    c.rtcache.miss_r, calc_ratio(c.rtcache.miss_r, c.rtcache.reads));
  if (core_id >= 0) {
    perf_print_core(stream, core_id, "%s", buf);
  } else {
    perf_print(stream, "%s", buf);
  }
}

struct Metric {
  const char *label;
  int value;
  bool enabled;
};

static void print_metric_list(FILE *stream, const char *category, int core_id, const std::vector<Metric> &metrics) {
  std::stringstream ss;
  ss << category << ": ";
  bool first = true;
  for (const auto &m : metrics) {
    if (m.enabled) {
      if (!first)
        ss << ", ";
      ss << m.label << "=" << m.value << "%";
      first = false;
    }
  }

  if (core_id >= 0) {
    perf_print_core(stream, core_id, "%s", ss.str().c_str());
  } else {
    perf_print(stream, "%s", ss.str().c_str());
  }
}

// Read a single 64-bit MPM performance counter. `addr` is an MPM CSR in
// [VX_CSR_MPM_BASE, VX_CSR_MPM_BASE+32); `core_id == 0xffffffff` sums the
// counter across all cores. The 64-bit value is assembled from two 32-bit
// DCR half-reads (lo at csr_id, hi at csr_id+32), each packed with
// mpm_class|csr_id|core onto the DCR bus. Submits straight to the CP — the
// public vx_enqueue_dcr_read cannot carry the MPM tag.
extern "C" vx_result_t vx_device_mpm_query(vx_device_h dev, uint32_t mpm_class,
                                           uint32_t addr, uint32_t core_id,
                                           uint64_t* out_value) {
  if (!dev) return VX_ERR_INVALID_HANDLE;
  if (!out_value) return VX_ERR_INVALID_VALUE;
  if (!(addr >= VX_CSR_MPM_BASE && addr < (VX_CSR_MPM_BASE + 32)))
    return VX_ERR_INVALID_VALUE;

  vx::Device* device = vx::to_device(dev);
  const uint32_t csr_id  = addr - VX_CSR_MPM_BASE;
  const uint32_t clss_sh = mpm_class << (16 + 6);

  auto read_one = [&](uint32_t cid, uint64_t* out) -> vx_result_t {
    uint32_t lo = 0, hi = 0;
    uint32_t tag_lo = clss_sh | ((csr_id << 16) | cid);
    uint32_t tag_hi = clss_sh | (((csr_id + 32) << 16) | cid);
    auto r = device->cp_submit_dcr_read(VX_DCR_BASE_MPM_VALUE, tag_lo, &lo);
    if (r != VX_SUCCESS) return r;
    r = device->cp_submit_dcr_read(VX_DCR_BASE_MPM_VALUE, tag_hi, &hi);
    if (r != VX_SUCCESS) return r;
    *out = ((uint64_t)hi << 32) | lo;
    return VX_SUCCESS;
  };

  if (core_id == 0xffffffff) {
    uint64_t num_cores = 0;
    auto r = device->query_caps(VX_CAPS_NUM_CORES, &num_cores);
    if (r != VX_SUCCESS) return r;
    uint64_t sum = 0;
    for (uint32_t i = 0; i < (uint32_t)num_cores; ++i) {
      uint64_t cur = 0;
      r = read_one(i, &cur);
      if (r != VX_SUCCESS) return r;
      sum += cur;
    }
    *out_value = sum;
    return VX_SUCCESS;
  }
  return read_one(core_id, out_value);
}

// One class's report; `summary` adds the classless instrs/cycles/IPC line.
static vx_result_t dump_perf_class(vx_device_h hdevice, FILE *stream, int mpm_class, bool summary) {
  uint64_t num_cores = 0;
  uint64_t num_clusters = 0;
  uint64_t socket_size = 0;
  uint64_t num_warps = 0;
  uint64_t num_threads = 0;
  uint64_t issue_width = 0;
  uint64_t isa_flags = 0;
  uint64_t clock_mhz = 0;
  uint64_t peak_mem_bw_MBps = 0;
  uint64_t vm_support = 0;

  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_NUM_CORES, &num_cores), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_NUM_CLUSTERS, &num_clusters), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_SOCKET_SIZE, &socket_size), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_NUM_WARPS, &num_warps), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_NUM_THREADS, &num_threads), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_ISSUE_WIDTH, &issue_width), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_ISA_FLAGS, &isa_flags), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_CLOCK_RATE, &clock_mhz), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_PEAK_MEM_BW, &peak_mem_bw_MBps), { return err; });
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_VM_SUPPORT, &vm_support), { return err; });

  // VM is a runtime device property — gate the MMU/TLB perf counters on it.
  const bool vm_enabled = (vm_support != 0);

  const bool icache_en = (isa_flags & VX_ISA_EXT_ICACHE) != 0;
  const bool dcache_en = (isa_flags & VX_ISA_EXT_DCACHE) != 0;
  const bool l2_en = (isa_flags & VX_ISA_EXT_L2CACHE) != 0;
  const bool l3_en = (isa_flags & VX_ISA_EXT_L3CACHE) != 0;
  const bool lmem_en = (isa_flags & VX_ISA_EXT_LMEM) != 0;

  const bool fpu_en = (isa_flags & VX_ISA_EXT_ZFINX) != 0;
  const bool tcu_en = (isa_flags & VX_ISA_EXT_TCU) != 0;
  const bool tex_en = (isa_flags & VX_ISA_EXT_TEX) != 0;
  const bool raster_en = (isa_flags & VX_ISA_EXT_RASTER) != 0;
  const bool om_en = (isa_flags & VX_ISA_EXT_OM) != 0;
  const bool rtu_en = (isa_flags & VX_ISA_EXT_RTU) != 0;

  std::vector<CoreCounters> cores(num_cores);
  uint64_t total_instrs = 0;
  uint64_t max_cycles = 0;

  for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
    auto &c = cores[core_id];

    CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MCYCLE, core_id, &c.cycles), { return err; });
    CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MINSTRET, core_id, &c.instrs), { return err; });

    total_instrs += c.instrs;
    max_cycles = std::max<uint64_t>(max_cycles, c.cycles);
  }

  switch (mpm_class) {
  case VX_DCR_MPM_CLASS_BASE:
    break;

  case VX_DCR_MPM_CLASS_CORE: {
    CoreCounters tot;

    for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
      auto &c = cores[core_id];

      // Query Core Specifics
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_SCHED_IDLE, core_id, &c.sched_idle), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_ACTIVE_WARPS, core_id, &c.active_warps), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALLED_WARPS, core_id, &c.stalled_warps), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_ISSUED_WARPS, core_id, &c.issued_warps), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_ISSUED_THREADS, core_id, &c.issued_threads), { return err; });

      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_FETCH, core_id, &c.stall_fetch), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_IBUF, core_id, &c.stall_ibuf), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_SCRB, core_id, &c.stall_scrb), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_OPDS, core_id, &c.stall_opds), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_ALU, core_id, &c.stall_alu), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_FPU, core_id, &c.stall_fpu), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_LSU, core_id, &c.stall_lsu), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_SFU, core_id, &c.stall_sfu), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STALL_TCU, core_id, &c.stall_tcu), { return err; });

      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_INSTR_ALU, core_id, &c.instr_alu), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_INSTR_FPU, core_id, &c.instr_fpu), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_INSTR_LSU, core_id, &c.instr_lsu), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_INSTR_SFU, core_id, &c.instr_sfu), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_INSTR_TCU, core_id, &c.instr_tcu), { return err; });

      // Branches
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_BRANCHES, core_id, &c.branches), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_DIVERGENCE, core_id, &c.divergence), { return err; });

      // Memory (front-end + LSU)
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_IFETCHES, core_id, &c.ifetches), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_IFETCH_LT, core_id, &c.ifetch_lt), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_LOADS, core_id, &c.loads), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_LOAD_LT, core_id, &c.load_lt), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_STORES, core_id, &c.stores), { return err; });
      if (raster_en) {
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_FRAG_WAITS, core_id, &c.frag_waits), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_FRAG_SKIPS, core_id, &c.frag_skips), { return err; });
      }

      if (num_cores > 1) {
        // Per-Core report
        const uint64_t cycles = c.cycles;
        const uint64_t cycles_wide = cycles * issue_width;
        const double ipc = safe_div((double)c.instrs, (double)cycles);

        // Scheduler report
        const int idle_pct = calc_percent(c.sched_idle, cycles);
        const double avg_occ = safe_div((double)c.active_warps, (double)cycles);
        const int occ_pct = (int)std::lround(safe_div(avg_occ, (double)num_warps) * 100.0);
        const double warp_eff = safe_div((double)c.issued_threads, (double)c.issued_warps);
        const int warp_eff_pct = (int)std::lround(safe_div(warp_eff, (double)num_threads) * 100.0);
        perf_print_core(stream, core_id, "scheduler: idle=%d%%, occupancy=%.1f (%d%%), simt_util=%.1f (%d%%)",
                        idle_pct, avg_occ, occ_pct, warp_eff, warp_eff_pct);

        // Pipeline stalls report
        std::vector<Metric> stall_metrics = {
          {"fetch", calc_percent(c.stall_fetch, cycles), true},
          {"ibuf", calc_percent(c.stall_ibuf, cycles), true},
          {"scrb", calc_percent(c.stall_scrb, cycles_wide), true},
          {"opds", calc_percent(c.stall_opds, cycles_wide), true},
          {"alu", calc_percent(c.stall_alu, cycles_wide), true},
          {"lsu", calc_percent(c.stall_lsu, cycles_wide), true},
          {"sfu", calc_percent(c.stall_sfu, cycles_wide), true},
          {"fpu", calc_percent(c.stall_fpu, cycles_wide), fpu_en},
          {"tcu", calc_percent(c.stall_tcu, cycles_wide), tcu_en}
        };
        print_metric_list(stream, "stalls", core_id, stall_metrics);

        // Instruction mix report
        std::vector<Metric> mix_metrics = {
          {"alu", calc_percent(c.instr_alu, c.instrs), true},
          {"lsu", calc_percent(c.instr_lsu, c.instrs), true},
          {"sfu", calc_percent(c.instr_sfu, c.instrs), true},
          {"fpu", calc_percent(c.instr_fpu, c.instrs), fpu_en},
          {"tcu", calc_percent(c.instr_tcu, c.instrs), tcu_en}
        };
        print_metric_list(stream, "inst_mix", core_id, mix_metrics);

        // Branch report
        int div_pct = calc_percent(c.divergence, c.branches);
        perf_print_core(stream, core_id, "branches: total=%" PRIu64 ", divergent=%" PRIu64 " (rate=%d%%)",
                        c.branches, c.divergence, div_pct);

        // Memory report
        const double ifetch_avg_lt = safe_div((double)c.ifetch_lt, (double)c.ifetches);
        const double load_avg_lt = safe_div((double)c.load_lt, (double)c.loads);
        perf_print_core(stream, core_id, "memory: ifetches=%" PRIu64 ", ifetch_lat=%.2f, load_lat=%.2f, loads=%" PRIu64 ", stores=%" PRIu64,
                        c.ifetches, ifetch_avg_lt, load_avg_lt, c.loads, c.stores);

        perf_print_core(stream, core_id, "instrs=%" PRIu64 ", cycles=%" PRIu64 ", IPC=%.3f", c.instrs, c.cycles, ipc);
      }

      // Accumulate
      tot.cycles += c.cycles;
      tot.instrs += c.instrs;
      tot.sched_idle += c.sched_idle;
      tot.active_warps += c.active_warps;
      tot.stalled_warps += c.stalled_warps;
      tot.issued_warps += c.issued_warps;
      tot.issued_threads += c.issued_threads;

      tot.stall_fetch += c.stall_fetch;
      tot.stall_ibuf += c.stall_ibuf;
      tot.stall_scrb += c.stall_scrb;
      tot.stall_opds += c.stall_opds;
      tot.stall_alu += c.stall_alu;
      tot.stall_fpu += c.stall_fpu;
      tot.stall_lsu += c.stall_lsu;
      tot.stall_sfu += c.stall_sfu;
      tot.stall_tcu += c.stall_tcu;

      tot.instr_alu += c.instr_alu;
      tot.instr_fpu += c.instr_fpu;
      tot.instr_lsu += c.instr_lsu;
      tot.instr_sfu += c.instr_sfu;
      tot.instr_tcu += c.instr_tcu;

      tot.branches += c.branches;
      tot.divergence += c.divergence;

      tot.ifetches += c.ifetches;
      tot.ifetch_lt += c.ifetch_lt;
      tot.loads += c.loads;
      tot.load_lt += c.load_lt;
      tot.stores += c.stores;
      tot.frag_waits += c.frag_waits;
      tot.frag_skips += c.frag_skips;
    }

    // Core Summary
    uint64_t tot_cycles_wide = tot.cycles * issue_width;

    // Scheduler report
    const int tot_idle_pct = calc_percent(tot.sched_idle, tot.cycles);
    const double tot_avg_occ = safe_div((double)tot.active_warps, (double)tot.cycles);
    const int tot_occ_pct = (int)std::lround(safe_div(tot_avg_occ, (double)num_warps) * 100.0);
    const double tot_warp_eff = safe_div((double)tot.issued_threads, (double)tot.issued_warps);
    const int tot_warp_eff_pct = (int)std::lround(safe_div(tot_warp_eff, (double)num_threads) * 100.0);
    perf_print(stream, "scheduler: idle=%d%%, occupancy=%.1f (%d%%), simt_util=%.1f (%d%%)",
               tot_idle_pct, tot_avg_occ, tot_occ_pct, tot_warp_eff, tot_warp_eff_pct);

    // Pipeline stalls report
    std::vector<Metric> global_stalls = {
      {"fetch", calc_percent(tot.stall_fetch, tot.cycles), true},
      {"ibuf", calc_percent(tot.stall_ibuf, tot.cycles), true},
      {"scrb", calc_percent(tot.stall_scrb, tot_cycles_wide), true},
      {"opds", calc_percent(tot.stall_opds, tot_cycles_wide), true},
      {"alu", calc_percent(tot.stall_alu, tot_cycles_wide), true},
      {"lsu", calc_percent(tot.stall_lsu, tot_cycles_wide), true},
      {"sfu", calc_percent(tot.stall_sfu, tot_cycles_wide), true},
      {"fpu", calc_percent(tot.stall_fpu, tot_cycles_wide), fpu_en},
      {"tcu", calc_percent(tot.stall_tcu, tot_cycles_wide), tcu_en}
    };
    print_metric_list(stream, "stalls", -1, global_stalls);

    // Instruction mix report
    std::vector<Metric> global_mix = {
      {"alu", calc_percent(tot.instr_alu, tot.instrs), true},
      {"lsu", calc_percent(tot.instr_lsu, tot.instrs), true},
      {"sfu", calc_percent(tot.instr_sfu, tot.instrs), true},
      {"fpu", calc_percent(tot.instr_fpu, tot.instrs), fpu_en},
      {"tcu", calc_percent(tot.instr_tcu, tot.instrs), tcu_en}
    };
    print_metric_list(stream, "inst_mix", -1, global_mix);

    // Branch report
    int tot_div_pct = calc_percent(tot.divergence, tot.branches);
    perf_print(stream, "branches: total=%" PRIu64 ", divergent=%" PRIu64 " (rate=%d%%)",
               tot.branches, tot.divergence, tot_div_pct);

    // Memory report
    const double tot_ifetch_avg_lt = safe_div((double)tot.ifetch_lt, (double)tot.ifetches);
    const double tot_load_avg_lt = safe_div((double)tot.load_lt, (double)tot.loads);
    perf_print(stream, "memory: ifetches=%" PRIu64 ", ifetch_lat=%.2f, load_lat=%.2f, loads=%" PRIu64 ", stores=%" PRIu64,
               tot.ifetches, tot_ifetch_avg_lt, tot_load_avg_lt, tot.loads, tot.stores);

    // Primitive-order merge: fragment warps' waits, and those granted while an
    // older warp still held its ticket (its footprint did not overlap).
    if (raster_en) {
      perf_print(stream, "frag_order: waits=%" PRIu64 ", skips=%" PRIu64 " (skip_rate=%d%%)",
                 tot.frag_waits, tot.frag_skips, calc_percent(tot.frag_skips, tot.frag_waits));
    }
  } break;

  // Each cache level is now its own MPM class; --perf selects which to dump.
  case VX_DCR_MPM_CLASS_ICACHE: {
    if (icache_en) {
      const uint64_t num_sockets = (num_cores + socket_size - 1) / socket_size;
      for (uint32_t s = 0; s < num_sockets; ++s) {
        uint32_t rep_core = s * (uint32_t)socket_size;
        if (rep_core >= num_cores)
          continue;
        uint64_t r = 0, m = 0, st = 0;
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_ICACHE_READS, rep_core, &r), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_ICACHE_MISS_R, rep_core, &m), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_ICACHE_MSHR_ST, rep_core, &st), { return err; });
        perf_print_core(stream, rep_core, "icache: reads=%" PRIu64 ", miss=%" PRIu64 " (hit=%d%%), mshr_st=%" PRIu64 " (utility=%d%%)",
                        r, m, calc_ratio(m, r), st, calc_utility(m, st));
      }
    } else {
      perf_print(stream, "icache: disabled");
    }
  } break;

  case VX_DCR_MPM_CLASS_DCACHE: {
    if (dcache_en) {
      const uint64_t num_sockets = (num_cores + socket_size - 1) / socket_size;
      for (uint32_t s = 0; s < num_sockets; ++s) {
        uint32_t rep_core = s * (uint32_t)socket_size;
        if (rep_core >= num_cores)
          continue;
        uint64_t r = 0, w = 0, mr = 0, mw = 0, ev = 0, bst = 0, mst = 0;
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_DCACHE_READS, rep_core, &r), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_DCACHE_WRITES, rep_core, &w), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_DCACHE_MISS_R, rep_core, &mr), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_DCACHE_MISS_W, rep_core, &mw), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_DCACHE_EVICTS, rep_core, &ev), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_DCACHE_BANK_ST, rep_core, &bst), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_DCACHE_MSHR_ST, rep_core, &mst), { return err; });
        perf_print_core(stream, rep_core, "dcache: reqs=%" PRIu64 ", miss_r=%" PRIu64 " (hit=%d%%), miss_w=%" PRIu64 " (hit=%d%%), evicts=%" PRIu64 ", bank_st=%" PRIu64 " (utility=%d%%)",
                        r + w, mr, calc_ratio(mr, r), mw, calc_ratio(mw, w), ev, bst, calc_utility(r + w, bst));
      }
    } else {
      perf_print(stream, "dcache: disabled");
    }
  } break;

  case VX_DCR_MPM_CLASS_L2CACHE: {
    if (l2_en) {
      const uint64_t cores_per_cluster = (num_cores + num_clusters - 1) / num_clusters;
      for (uint32_t c = 0; c < num_clusters; ++c) {
        uint32_t rep_core = c * (uint32_t)cores_per_cluster;
        if (rep_core >= num_cores)
          continue;
        uint64_t r = 0, w = 0, mr = 0, mw = 0, ev = 0, bst = 0, mst = 0;
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L2CACHE_READS, rep_core, &r), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L2CACHE_WRITES, rep_core, &w), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L2CACHE_MISS_R, rep_core, &mr), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L2CACHE_MISS_W, rep_core, &mw), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L2CACHE_EVICTS, rep_core, &ev), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L2CACHE_BANK_ST, rep_core, &bst), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L2CACHE_MSHR_ST, rep_core, &mst), { return err; });
        perf_print_core(stream, rep_core, "l2cache: reqs=%" PRIu64 ", miss_r=%" PRIu64 " (hit=%d%%), miss_w=%" PRIu64 " (hit=%d%%), evicts=%" PRIu64,
                        r + w, mr, calc_ratio(mr, r), mw, calc_ratio(mw, w), ev);
      }
    } else {
      perf_print(stream, "l2cache: disabled");
    }
  } break;

  case VX_DCR_MPM_CLASS_L3CACHE: {
    if (l3_en) {
      uint64_t r = 0, w = 0, mr = 0, mw = 0, ev = 0, bst = 0, mst = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L3CACHE_READS, 0, &r), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L3CACHE_WRITES, 0, &w), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L3CACHE_MISS_R, 0, &mr), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L3CACHE_MISS_W, 0, &mw), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L3CACHE_EVICTS, 0, &ev), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L3CACHE_BANK_ST, 0, &bst), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_L3CACHE_MSHR_ST, 0, &mst), { return err; });
      perf_print(stream, "l3cache: reqs=%" PRIu64 ", miss_r=%" PRIu64 " (hit=%d%%), miss_w=%" PRIu64 " (hit=%d%%), evicts=%" PRIu64,
                 r + w, mr, calc_ratio(mr, r), mw, calc_ratio(mw, w), ev);
    } else {
      perf_print(stream, "l3cache: disabled");
    }
  } break;

  case VX_DCR_MPM_CLASS_MEM: {
    // Per-core local memory + coalescer + VM/MMU.
    for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
      if (lmem_en) {
        uint64_t r = 0, w = 0, bst = 0;
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_LMEM_READS, core_id, &r), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_LMEM_WRITES, core_id, &w), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_LMEM_BANK_ST, core_id, &bst), { return err; });
        perf_print_core(stream, core_id, "lmem: reqs=%" PRIu64 ", bank_stalls=%" PRIu64 " (utility=%d%%)",
                        r + w, bst, calc_utility(r + w, bst));
      }
      // The coalescer lives on the LSU->memory path; it exists when
      // NUM_LSU_LANES > 1 && LSU_LINE_SIZE > XLENB, independent of the dcache.
      // The counter is hard-zeroed in hardware when no coalescer is present.
      {
        uint64_t cm = 0;
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_COALESCER_MISS, core_id, &cm), { return err; });
        perf_print_core(stream, core_id, "coalescer: misses=%" PRIu64, cm);
      }
    }
    // VM/MMU: the TLB counters are the socket MMU's (icache + dcache side),
    // read at the socket's first core; the walk counters are the device
    // walker's, the same in every socket.
    if (vm_enabled) {
      const uint64_t num_sockets = (num_cores + socket_size - 1) / socket_size;
      for (uint32_t s = 0; s < num_sockets; ++s) {
        uint32_t rep_core = s * (uint32_t)socket_size;
        if (rep_core >= num_cores) {
          continue;
        }
        uint64_t reads = 0, hits = 0, evicts = 0, walks = 0, lat = 0;
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TLB_READS, rep_core, &reads), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TLB_HITS, rep_core, &hits), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TLB_EVICTS, rep_core, &evicts), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_PTW_WALKS, rep_core, &walks), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_PTW_LATENCY, rep_core, &lat), { return err; });
        perf_print_core(stream, rep_core, "vm: tlb_reads=%" PRIu64 ", hit=%d%%, evicts=%" PRIu64 ", ptw_walks=%" PRIu64 ", ptw_avg_lat=%.2f",
                        reads, calc_percent(hits, reads), evicts, walks, safe_div((double)lat, (double)walks));
      }
    }
    // Global off-chip memory.
    {
      uint64_t r = 0, w = 0, lat = 0, bst = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_MEM_READS, 0, &r), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_MEM_WRITES, 0, &w), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_MEM_LT, 0, &lat), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_MEM_BANK_ST, 0, &bst), { return err; });
      double avg_lat = safe_div((double)lat, (double)r);
      perf_print(stream, "memory: reqs=%" PRIu64 " (r=%" PRIu64 ", w=%" PRIu64 "), lat=%.1f cyc, bank_st=%" PRIu64 " (utility=%d%%)",
                 r + w, r, w, avg_lat, bst, calc_utility(r + w, bst));
    }
  } break;

  case VX_DCR_MPM_CLASS_DXA: {
    // All cores in a socket expose the same DXA worker counters.
    static const uint32_t kDxaCsrs[] = {
      VX_CSR_MPM_DXA_TRANSFERS, VX_CSR_MPM_DXA_GMEM_READS, VX_CSR_MPM_DXA_GMEM_DEDUP,
      VX_CSR_MPM_DXA_LMEM_WRITES, VX_CSR_MPM_DXA_GMEM_LT, VX_CSR_MPM_DXA_NOSLOT_STALLS,
      VX_CSR_MPM_DXA_ACTIVE, VX_CSR_MPM_DXA_PORT_STALLS, VX_CSR_MPM_DXA_DRAIN_STALLS,
      VX_CSR_MPM_DXA_OUTSTANDING};
    constexpr size_t kNumDxaCsrs = sizeof(kDxaCsrs) / sizeof(kDxaCsrs[0]);
    auto print_dxa = [&](int core, const uint64_t* v) {
      // transfers, gmem_reads, gmem_dedup, lmem_writes, gmem_lt, noslot,
      // active, port_stalls, drain_stalls, outstanding
      double avg_lat = safe_div((double)v[4], (double)v[0]);
      int dedup_pct  = calc_percent(v[2], v[1] + v[2]);
      double avg_out = safe_div((double)v[9], (double)v[6]);
      char line[384];
      snprintf(line, sizeof(line),
               "dxa: transfers=%" PRIu64 ", gmem_reads=%" PRIu64 ", gmem_dedup=%" PRIu64
               " (rate=%d%%), lmem_writes=%" PRIu64 ", avg_gmem_lat=%.1f, noslot_stalls=%" PRIu64
               ", active=%" PRIu64 ", port_stalls=%" PRIu64 ", drain_stalls=%" PRIu64
               ", outstanding=%" PRIu64 " (avg=%.1f)",
               v[0], v[1], v[2], dedup_pct, v[3], avg_lat, v[5], v[6], v[7], v[8], v[9], avg_out);
      if (core >= 0) {
        perf_print_core(stream, core, "%s", line);
      } else {
        perf_print(stream, "%s", line);
      }
    };
    const uint64_t num_sockets = (num_cores + socket_size - 1) / socket_size;
    uint64_t tot[kNumDxaCsrs] = {};
    for (uint32_t s = 0; s < num_sockets; ++s) {
      uint32_t rep_core = s * (uint32_t)socket_size;
      if (rep_core >= num_cores) {
        break;
      }
      uint64_t v[kNumDxaCsrs] = {};
      for (size_t i = 0; i < kNumDxaCsrs; ++i) {
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, kDxaCsrs[i], rep_core, &v[i]), { return err; });
        tot[i] += v[i];
      }
      print_dxa((int)rep_core, v);
    }
    print_dxa(-1, tot);

    // LMEM bank-row sharing counters are per core: sum every core.
    static const uint32_t kLmemCsrs[] = {
      VX_CSR_MPM_DXA_LMEM_PASS_ROWS, VX_CSR_MPM_DXA_LMEM_PASS_STALLS,
      VX_CSR_MPM_DXA_LMEM_WR_ROWS, VX_CSR_MPM_DXA_LMEM_WR_STALLS,
      VX_CSR_MPM_DXA_LMEM_RD_ROWS, VX_CSR_MPM_DXA_LMEM_RD_STALLS};
    constexpr size_t kNumLmemCsrs = sizeof(kLmemCsrs) / sizeof(kLmemCsrs[0]);
    uint64_t lmem[kNumLmemCsrs] = {};
    for (uint32_t core = 0; core < num_cores; ++core) {
      for (size_t i = 0; i < kNumLmemCsrs; ++i) {
        uint64_t v = 0;
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, kLmemCsrs[i], core, &v), { return err; });
        lmem[i] += v;
      }
    }
    perf_print(stream, "dxa-lmem: pass_rows=%" PRIu64 ", pass_dma_stalls=%" PRIu64
               ", wr_rows=%" PRIu64 ", wr_lost_to_rd=%" PRIu64
               ", rd_rows=%" PRIu64 ", rd_lost_to_wr=%" PRIu64,
               lmem[0], lmem[1], lmem[2], lmem[3], lmem[4], lmem[5]);
  } break;

  case VX_DCR_MPM_CLASS_TCU: {
    if (!tcu_en) {
      perf_print(stream, "TCU not supported");
      break;
    }
    uint64_t tmem_cols = 0, blocks = 0;
    CHECK_ERR(vx_device_query(hdevice, VX_CAPS_TMEM_COLS, &tmem_cols), { return err; });
    CHECK_ERR(vx_device_query(hdevice, VX_CAPS_TCU_BLOCKS, &blocks), { return err; });
    uint64_t tot_tbuf_stalls = 0, tot_tbuf_cache_hits = 0, tot_lmem_reads = 0;
    for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
      uint64_t tbuf_stalls = 0, tbuf_cache_hits = 0, lmem_reads = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCU_TBUF_STALLS, core_id, &tbuf_stalls),  { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCU_TBUF_CACHE_HITS,  core_id, &tbuf_cache_hits), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCU_LMEM_READS,    core_id, &lmem_reads),   { return err; });
      perf_print_core(stream, core_id,
        "tcu: tbuf_stalls=%" PRIu64 ", tbuf_cache_hits=%" PRIu64 ", lmem_reads=%" PRIu64,
        tbuf_stalls, tbuf_cache_hits, lmem_reads);
      if (tmem_cols) {
        uint64_t cycles = 0, busy = 0, opnd = 0, other = 0, idle = 0, xfers = 0;
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MCYCLE, core_id, &cycles), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCU_MMA_BUSY, core_id, &busy), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCU_OPND_WAITS, core_id, &opnd), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCU_JOB_OTHER, core_id, &other), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCU_IDLE, core_id, &idle), { return err; });
        CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCU_TMEM_XFERS, core_id, &xfers), { return err; });
        perf_print_core(stream, core_id,
                        "umma: mma_util=%d%%, busy_block_cycles=%" PRIu64 ", opnd_waits=%" PRIu64
                        ", job_other=%" PRIu64 ", idle=%" PRIu64 ", tmem_xfers=%" PRIu64,
                        calc_percent(busy, cycles * blocks), busy, opnd, other, idle, xfers);
      }
      tot_tbuf_stalls  += tbuf_stalls;
      tot_tbuf_cache_hits += tbuf_cache_hits;
      tot_lmem_reads   += lmem_reads;
    }
    perf_print(stream,
      "tcu: total_tbuf_stalls=%" PRIu64 ", total_tbuf_cache_hits=%" PRIu64 ", total_lmem_reads=%" PRIu64,
      tot_tbuf_stalls, tot_tbuf_cache_hits, tot_lmem_reads);
  } break;

  case VX_DCR_MPM_CLASS_TEX: {
    if (!tex_en) {
      perf_print(stream, "TEX not supported");
      break;
    }
    // Socket-scoped counters: every core of a socket reads the same values.
    const uint64_t num_sockets = (num_cores + socket_size - 1) / socket_size;
    uint64_t tot_reads = 0, tot_lat = 0, tot_st = 0;
    CacheCounters tcache_tot;
    for (uint32_t s = 0; s < num_sockets; ++s) {
      uint32_t core_id = s * (uint32_t)socket_size;
      if (core_id >= num_cores)
        break;
      uint64_t reads = 0, lat = 0, st = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TEX_READS, core_id, &reads), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TEX_LAT,   core_id, &lat),   { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TEX_ST,    core_id, &st),    { return err; });
      uint64_t r = 0, mr = 0, bst = 0, mst = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCACHE_READS,   core_id, &r),   { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCACHE_MISS_R,  core_id, &mr),  { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCACHE_BANK_ST, core_id, &bst), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_TCACHE_MSHR_ST, core_id, &mst), { return err; });

      double avg_lat = safe_div((double)lat, (double)reads);
      perf_print_core(stream, core_id,
        "tex: reads=%" PRIu64 ", avg_lat=%.1f cyc, stalls=%" PRIu64 "; tcache: reqs=%" PRIu64 ", miss=%" PRIu64 " (hit=%d%%), bank_st=%" PRIu64 " (utility=%d%%)",
        reads, avg_lat, st, r, mr, calc_ratio(mr, r), bst, calc_utility(r, bst));
      tot_reads += reads; tot_lat += lat; tot_st += st;
      tcache_tot.reads += r; tcache_tot.miss_r += mr; tcache_tot.bank_st += bst; tcache_tot.mshr_st += mst;
    }
    double tot_avg_lat = safe_div((double)tot_lat, (double)tot_reads);
    perf_print(stream,
      "tex: total_reads=%" PRIu64 ", avg_lat=%.1f cyc, total_stalls=%" PRIu64
      "; tcache: total_reqs=%" PRIu64 ", miss=%" PRIu64 " (hit=%d%%), bank_st=%" PRIu64 " (utility=%d%%), mshr_st=%" PRIu64 " (utility=%d%%)",
      tot_reads, tot_avg_lat, tot_st,
      tcache_tot.reads, tcache_tot.miss_r, calc_ratio(tcache_tot.miss_r, tcache_tot.reads),
      tcache_tot.bank_st, calc_utility(tcache_tot.reads, tcache_tot.bank_st),
      tcache_tot.mshr_st, calc_utility(tcache_tot.miss_r, tcache_tot.mshr_st));
  } break;

  case VX_DCR_MPM_CLASS_RASTER: {
    if (!raster_en) {
      perf_print(stream, "RASTER not supported");
      break;
    }
    // Cluster-scoped counters: every core of a cluster reads the same values.
    const uint64_t cores_per_cluster = (num_cores + num_clusters - 1) / num_clusters;
    uint64_t tot_reads = 0, tot_lat = 0, tot_st = 0, tot_ez = 0;
    CacheCounters rcache_tot;
    for (uint32_t c = 0; c < num_clusters; ++c) {
      uint32_t core_id = c * (uint32_t)cores_per_cluster;
      if (core_id >= num_cores)
        break;
      uint64_t reads = 0, lat = 0, st = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_RASTER_READS, core_id, &reads), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_RASTER_LAT,   core_id, &lat),   { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_RASTER_ST,    core_id, &st),    { return err; });
      uint64_t ez = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_RASTER_EZ_CULLED, core_id, &ez), { return err; });
      uint64_t r = 0, mr = 0, bst = 0, mst = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_RCACHE_READS,   core_id, &r),   { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_RCACHE_MISS_R,  core_id, &mr),  { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_RCACHE_BANK_ST, core_id, &bst), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_RCACHE_MSHR_ST, core_id, &mst), { return err; });

      double avg_lat = safe_div((double)lat, (double)reads);
      perf_print_core(stream, core_id,
        "raster: reads=%" PRIu64 ", avg_lat=%.1f cyc, stalls=%" PRIu64 ", earlyz_culled=%" PRIu64 "; rcache: reqs=%" PRIu64 ", miss=%" PRIu64 " (hit=%d%%), bank_st=%" PRIu64 " (utility=%d%%)",
        reads, avg_lat, st, ez, r, mr, calc_ratio(mr, r), bst, calc_utility(r, bst));
      tot_reads += reads; tot_lat += lat; tot_st += st; tot_ez += ez;
      rcache_tot.reads += r; rcache_tot.miss_r += mr; rcache_tot.bank_st += bst; rcache_tot.mshr_st += mst;
    }
    double tot_avg_lat = safe_div((double)tot_lat, (double)tot_reads);
    perf_print(stream,
      "raster: total_reads=%" PRIu64 ", avg_lat=%.1f cyc, total_stalls=%" PRIu64 ", earlyz_culled=%" PRIu64
      "; rcache: total_reqs=%" PRIu64 ", miss=%" PRIu64 " (hit=%d%%), bank_st=%" PRIu64 " (utility=%d%%), mshr_st=%" PRIu64 " (utility=%d%%)",
      tot_reads, tot_avg_lat, tot_st, tot_ez,
      rcache_tot.reads, rcache_tot.miss_r, calc_ratio(rcache_tot.miss_r, rcache_tot.reads),
      rcache_tot.bank_st, calc_utility(rcache_tot.reads, rcache_tot.bank_st),
      rcache_tot.mshr_st, calc_utility(rcache_tot.miss_r, rcache_tot.mshr_st));
  } break;

  case VX_DCR_MPM_CLASS_OM: {
    if (!om_en) {
      perf_print(stream, "OM not supported");
      break;
    }
    // Cluster-scoped counters: every core of a cluster reads the same values.
    const uint64_t cores_per_cluster = (num_cores + num_clusters - 1) / num_clusters;
    uint64_t tot_reads = 0, tot_writes = 0, tot_lat = 0, tot_st = 0;
    CacheCounters ocache_tot;
    for (uint32_t c = 0; c < num_clusters; ++c) {
      uint32_t core_id = c * (uint32_t)cores_per_cluster;
      if (core_id >= num_cores)
        break;
      uint64_t reads = 0, writes = 0, lat = 0, st = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OM_READS,  core_id, &reads),  { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OM_WRITES, core_id, &writes), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OM_LAT,    core_id, &lat),    { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OM_ST,     core_id, &st),     { return err; });
      uint64_t r = 0, w = 0, mr = 0, mw = 0, bst = 0, mst = 0;
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OCACHE_READS,   core_id, &r),   { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OCACHE_WRITES,  core_id, &w),   { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OCACHE_MISS_R,  core_id, &mr),  { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OCACHE_MISS_W,  core_id, &mw),  { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OCACHE_BANK_ST, core_id, &bst), { return err; });
      CHECK_ERR(vx_device_mpm_query(hdevice, mpm_class, VX_CSR_MPM_OCACHE_MSHR_ST, core_id, &mst), { return err; });

      double avg_lat = safe_div((double)lat, (double)reads);
      perf_print_core(stream, core_id,
        "om: reads=%" PRIu64 ", writes=%" PRIu64 ", avg_lat=%.1f cyc, stalls=%" PRIu64
        "; ocache: reqs=%" PRIu64 ", miss_r=%" PRIu64 " (hit=%d%%), miss_w=%" PRIu64 " (hit=%d%%), bank_st=%" PRIu64 " (utility=%d%%)",
        reads, writes, avg_lat, st,
        r + w, mr, calc_ratio(mr, r), mw, calc_ratio(mw, w), bst, calc_utility(r + w, bst));
      tot_reads += reads; tot_writes += writes; tot_lat += lat; tot_st += st;
      ocache_tot.reads += r; ocache_tot.writes += w;
      ocache_tot.miss_r += mr; ocache_tot.miss_w += mw;
      ocache_tot.bank_st += bst; ocache_tot.mshr_st += mst;
    }
    double tot_avg_lat = safe_div((double)tot_lat, (double)tot_reads);
    perf_print(stream,
      "om: total_reads=%" PRIu64 ", total_writes=%" PRIu64 ", avg_lat=%.1f cyc, total_stalls=%" PRIu64
      "; ocache: total_reqs=%" PRIu64 ", miss_r=%" PRIu64 " (hit=%d%%), miss_w=%" PRIu64 " (hit=%d%%), bank_st=%" PRIu64 " (utility=%d%%), mshr_st=%" PRIu64 " (utility=%d%%)",
      tot_reads, tot_writes, tot_avg_lat, tot_st,
      ocache_tot.reads + ocache_tot.writes,
      ocache_tot.miss_r, calc_ratio(ocache_tot.miss_r, ocache_tot.reads),
      ocache_tot.miss_w, calc_ratio(ocache_tot.miss_w, ocache_tot.writes),
      ocache_tot.bank_st, calc_utility(ocache_tot.reads + ocache_tot.writes, ocache_tot.bank_st),
      ocache_tot.mshr_st, calc_utility(ocache_tot.miss_r + ocache_tot.miss_w, ocache_tot.mshr_st));
  } break;

  case VX_DCR_MPM_CLASS_RTU: {
    if (!rtu_en) {
      perf_print(stream, "RTU not supported");
      break;
    }
    // Socket-scoped counters: every core of a socket reads the same values.
    const uint64_t num_sockets = (num_cores + socket_size - 1) / socket_size;
    RtuCounters tot;
    for (uint32_t s = 0; s < num_sockets; ++s) {
      uint32_t rep_core = s * (uint32_t)socket_size;
      if (rep_core >= num_cores)
        break;
      RtuCounters c;
      CHECK_ERR(query_rtu_counters(hdevice, mpm_class, rep_core, &c), { return err; });
      if (num_sockets > 1) {
        print_rtu_counters(stream, rep_core, c, cores[rep_core].cycles, 1);
      }
      tot += c;
    }
    print_rtu_counters(stream, -1, tot, max_cycles, num_sockets);
  } break;

  default:
    fprintf(stream, "Error: invalid profiling class: %d)", mpm_class);
    return VX_ERR_INVALID_VALUE;
  }

  if (summary) {
    double global_ipc = safe_div((double)total_instrs, (double)max_cycles);
    perf_print(stream, "instrs=%" PRIu64 ", cycles=%" PRIu64 ", IPC=%.3f", total_instrs, max_cycles, global_ipc);
  }

  std::fflush(stream);
  return VX_SUCCESS;
}

extern "C" vx_result_t vx_device_dump_perf(vx_device_h hdevice, FILE *stream) {
  if (nullptr == stream)
    stream = stdout;

  const int mode = get_profiling_mode();
  if (mode != kProfilingClassAll) {
    return dump_perf_class(hdevice, stream, mode, true);
  }

  // Every class this device builds, from its caps; CORE and MEM always.
  uint64_t isa_flags = 0;
  CHECK_ERR(vx_device_query(hdevice, VX_CAPS_ISA_FLAGS, &isa_flags), { return err; });
  const struct {
    int mpm_class;
    uint64_t isa_flag; // 0: always present
  } classes[] = {
      {VX_DCR_MPM_CLASS_CORE, 0},
      {VX_DCR_MPM_CLASS_ICACHE, VX_ISA_EXT_ICACHE},
      {VX_DCR_MPM_CLASS_DCACHE, VX_ISA_EXT_DCACHE},
      {VX_DCR_MPM_CLASS_L2CACHE, VX_ISA_EXT_L2CACHE},
      {VX_DCR_MPM_CLASS_L3CACHE, VX_ISA_EXT_L3CACHE},
      {VX_DCR_MPM_CLASS_MEM, 0},
      {VX_DCR_MPM_CLASS_TCU, VX_ISA_EXT_TCU},
      {VX_DCR_MPM_CLASS_RASTER, VX_ISA_EXT_RASTER},
      {VX_DCR_MPM_CLASS_TEX, VX_ISA_EXT_TEX},
      {VX_DCR_MPM_CLASS_OM, VX_ISA_EXT_OM},
      {VX_DCR_MPM_CLASS_RTU, VX_ISA_EXT_RTU},
      {VX_DCR_MPM_CLASS_DXA, VX_ISA_EXT_DXA},
  };
  for (const auto &c : classes) {
    if (c.isa_flag != 0 && (isa_flags & c.isa_flag) == 0) {
      continue;
    }
    CHECK_ERR(dump_perf_class(hdevice, stream, c.mpm_class, false), { return err; });
  }
  // The instrs/cycles/IPC line reads only the classless MCYCLE/MINSTRET.
  return dump_perf_class(hdevice, stream, VX_DCR_MPM_CLASS_BASE, true);
}
