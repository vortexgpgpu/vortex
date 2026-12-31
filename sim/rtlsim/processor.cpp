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

#include <VX_types.h>
#include "processor.h"

// The model of the top, by the build's engine (SIM_TOOL): Verilator's
// (VERILATED_MODEL) or fsim's (SIM_TOOL_FSIM), the same ports as members of
// its model class.
#if defined(SIM_TOOL_FSIM) && defined(AXI_BUS)
#include "rtlsim_axi_shim_model.h"
typedef rtlsim_axi_shimModel Device;
#elif defined(SIM_TOOL_FSIM)
#include "rtlsim_shim_model.h"
typedef rtlsim_shimModel Device;
#elif defined(AXI_BUS)
#define VERILATED_MODEL
#include "Vrtlsim_axi_shim.h"
typedef Vrtlsim_axi_shim Device;
#else
#define VERILATED_MODEL
#include "Vrtlsim_shim.h"
typedef Vrtlsim_shim Device;
#endif

#ifdef AXI_BUS
#include <axi_latency_pipe.h>
#include <dram_bank_model.h>
#else
#include <dram_memory_adapter.h>
#endif

#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

#ifdef SAIF_OUTPUT
#include <verilated_saif_c.h>
#endif

#if defined(VCD_OUTPUT) && defined(SAIF_OUTPUT)
#error "VCD_OUTPUT and SAIF_OUTPUT cannot both be defined"
#endif

#if !defined(VERILATED_MODEL) && (defined(VCD_OUTPUT) || defined(SAIF_OUTPUT))
#error "only SIM_TOOL=verilator writes a waveform: VCD and SAIF need it"
#endif

#include <algorithm>
#include <atomic>
#include <cout_drainer.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <host_monitor.h>
#include <iomanip>
#include <iostream>
#include <mem.h>

#include <VX_config.h>
#include <ostream>
#include <deque>
#include <list>
#include <queue>
#include <memory>
#include <cassert>
#include <vector>
#include <sstream>
#include <unordered_map>

#include <dram_sim.h>
#include <util.h>


// AXI_BUS memory timing: a latency-bandwidth pipe, by default with FASED's
// settings, or (AXI_MEM_BANK) a DRAM channel per port as the bank model
// times it, from the platform memory's configuration.
#ifndef AXI_MEM_READ_LATENCY
#define AXI_MEM_READ_LATENCY 30
#endif

#ifndef AXI_MEM_WRITE_LATENCY
#define AXI_MEM_WRITE_LATENCY 30
#endif

#ifndef AXI_MEM_MAX_READS
#define AXI_MEM_MAX_READS 16
#endif

#ifndef AXI_MEM_MAX_WRITES
#define AXI_MEM_MAX_WRITES 16
#endif

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif

#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

#ifndef VERILATOR_RESET_VALUE
#define VERILATOR_RESET_VALUE 2
#endif

#if (VX_CFG_XLEN == 32)
typedef uint32_t Word;
#elif (VX_CFG_XLEN == 64)
typedef uint64_t Word;
#else
#error unsupported VX_CFG_XLEN
#endif

#define VL_WDATA_GETW(lwp, i, n, w) \
  VL_SEL_IWII(0, n * w, 0, 0, lwp, i * w, w)

// Command-processor DMA port: one word of the cache it enters per request
// (the L2 word on a single cluster's last-level L2, else the L2 sector), and
// as many reads in flight as one 4 KB DMA burst holds.
#if (VX_CFG_CP_ON_LLC != 0) && (VX_CFG_NUM_CLUSTERS == 1) && (VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0)
#define CP_MEM_DATA_SIZE VX_CFG_L2_WORD_SIZE
#else
#define CP_MEM_DATA_SIZE VX_CFG_L2_SECTOR_SIZE
#endif
#define CP_MEM_RD_SLOTS (4096 / CP_MEM_DATA_SIZE)

using namespace vortex;

// Every cache initializes its tags after reset, one set of each bank per cycle
// (VX_cache_flush's init state), and takes no request until it is done. The
// cycles that takes, for the largest cache the configuration builds. The L2
// and L3 bank counts derive from request counts that only the RTL and SimX
// compute, so their sweep is bounded with one bank: a longer settle moves no
// cycle count, which starts at the launch.
static constexpr uint32_t cache_init_sets(uint32_t size, uint32_t line_size, uint32_t ways, uint32_t banks) {
  return size / (line_size * ways * banks);
}
static constexpr uint32_t cache_init_cycles() {
  uint32_t n = 0;
#ifdef VX_CFG_ICACHE_ENABLE
  n = std::max(n, cache_init_sets(VX_CFG_ICACHE_SIZE, VX_CFG_L1_LINE_SIZE, VX_CFG_ICACHE_NUM_WAYS, VX_CFG_ICACHE_NUM_BANKS));
#endif
#ifdef VX_CFG_DCACHE_ENABLE
  n = std::max(n, cache_init_sets(VX_CFG_DCACHE_SIZE, VX_CFG_DCACHE_LINE_SIZE, VX_CFG_DCACHE_NUM_WAYS, VX_CFG_DCACHE_NUM_BANKS));
#endif
#ifdef VX_CFG_L2_ENABLE
  n = std::max(n, cache_init_sets(VX_CFG_L2_SIZE, VX_CFG_L2_LINE_SIZE, VX_CFG_L2_NUM_WAYS, 1));
#endif
#ifdef VX_CFG_L3_ENABLE
  n = std::max(n, cache_init_sets(VX_CFG_L3_SIZE, VX_CFG_L3_LINE_SIZE, VX_CFG_L3_NUM_WAYS, 1));
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
  n = std::max(n, cache_init_sets(VX_CFG_TCACHE_SIZE, VX_CFG_L2_WORD_SIZE, VX_CFG_TCACHE_NUM_WAYS, VX_CFG_TCACHE_NUM_BANKS));
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
  n = std::max(n, cache_init_sets(VX_CFG_RCACHE_SIZE, VX_CFG_L2_WORD_SIZE, VX_CFG_RCACHE_NUM_WAYS, VX_CFG_RCACHE_NUM_BANKS));
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
  n = std::max(n, cache_init_sets(VX_CFG_OCACHE_SIZE, VX_CFG_L2_WORD_SIZE, VX_CFG_OCACHE_NUM_WAYS, VX_CFG_OCACHE_NUM_BANKS));
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  n = std::max(n, cache_init_sets(VX_CFG_RTCACHE_SIZE, VX_CFG_L2_WORD_SIZE, VX_CFG_RTCACHE_NUM_WAYS, VX_CFG_RTCACHE_NUM_BANKS));
#endif
  return n;
}

#ifndef AXI_BUS
#if VX_USE_DRAM_ADAPTER
#if !VX_CFG_L2_SLICE_BIND && !VX_CFG_PLATFORM_MEMORY_INTERLEAVE
static const uint32_t g_mem_bank_addr_width = (VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH - log2ceil(VX_CFG_PLATFORM_MEMORY_NUM_BANKS));
#endif
#else
static uint64_t g_mem_done_seq = 0;
static uint32_t g_mem_bank_addr_width = (VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH - log2ceil(VX_CFG_PLATFORM_MEMORY_NUM_BANKS));
#endif
#endif

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

///////////////////////////////////////////////////////////////////////////////

static uint64_t trace_start_time = TRACE_START_TIME;
static uint64_t trace_stop_time  = TRACE_STOP_TIME;

bool sim_trace_enabled() {
  if (timestamp >= trace_start_time
   && timestamp < trace_stop_time)
    return true;
  return false;
}

///////////////////////////////////////////////////////////////////////////////

class Processor::Impl {
public:
#ifdef AXI_BUS
  Impl() {
#else
#if VX_USE_DRAM_ADAPTER
  Impl()
      : dram_config_(DramSim::platform_config())
      , memory_(dram_config_) {
#else
  Impl() : dram_sim_(DramSim::platform_config()) {
#endif
#endif
    // restart sim time so a re-created model registers at time zero
    timestamp = 0;

#ifndef VERILATED_MODEL
    // fsim: no context; 2-state, a register without a reset starts at 0.
    device_ = new Device();
#else

    // A context of our own rather than the process-wide default. A model
    // registers a trace callback on its context at construction, and
    // VerilatedContext::addModel has no counterpart -- the registration lives as
    // long as the context does. On the shared default context those entries
    // accumulate across device opens and keep naming models that have since been
    // deleted, so tracing a second open walks the list and dereferences freed
    // memory. Per-context, the list dies with the models it names. Reset values,
    // the seed and the assertion window are per-context settings and move with it.
    context_ = new VerilatedContext();

    // force random values for uninitialized signals
    context_->randReset(VERILATOR_RESET_VALUE);
#ifdef VX_DBG_RTLSIM_SEED
    // another random-init draw (CI: random power-up values of every register)
    context_->randSeed(VX_DBG_RTLSIM_SEED);
#else
    context_->randSeed(50);
#endif

  #ifdef SAIF_OUTPUT
    // The port recorders (hw/scripts/saif_ports.py) write <SAIF file without
    // .saif>.<instance>.ports next to the SAIF.
    {
      const char* saif_file = std::getenv("SAIF_FILE");
      std::string prefix(saif_file ? saif_file : "trace.saif");
      if (prefix.size() > 5 && prefix.compare(prefix.size() - 5, 5, ".saif") == 0) {
        prefix.resize(prefix.size() - 5);
      }
      std::string arg = "+SAIF_PORTS=" + prefix;
      const char* argv[] = {arg.c_str()};
      context_->commandArgsAdd(1, argv);
    }
  #endif

    // turn off assertion before reset
    context_->assertOn(false);

    // create device instance
    device_ = new Device(context_);
#endif

#ifdef VCD_OUTPUT
    context_->traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    device_->trace(tfp_, 99);
    const char* vcd_file = std::getenv("VCD_FILE");
    tfp_->open(vcd_file ? vcd_file : "trace.vcd");
#endif

#ifdef SAIF_OUTPUT
    context_->traceEverOn(true);
    sfp_ = new VerilatedSaifC();
    device_->trace(sfp_, 99);
    const char* saif_file = std::getenv("SAIF_FILE");
    sfp_->open(saif_file ? saif_file : "trace.saif");
#endif

    ram_ = nullptr;

    // reset the device
    this->reset();

#ifdef VERILATED_MODEL
    // Turn on assertion after reset
    context_->assertOn(true);
#endif
  }

  ~Impl() {
    this->cout_flush();

#ifdef VCD_OUTPUT
    tfp_->close();
    delete tfp_;
#endif
#ifdef SAIF_OUTPUT
    sfp_->close();
    delete sfp_;
    // Runs the port recorders' final blocks, which close their files.
    device_->final();
#endif

    // Model before context: the model holds a reference to the context it was
    // built with, so releasing the context first would leave that reference
    // dangling through the model's own destruction.
    delete device_;
#ifdef VERILATED_MODEL
    delete context_;
#endif
  }

  void shutdown() {
    shutdown_.store(true, std::memory_order_release);
  }

  bool is_shutdown() const {
    return shutdown_.load(std::memory_order_acquire);
  }

  void cout_flush() {
    for (auto& buf : print_bufs_) {
      auto str = buf.second.str();
      if (!str.empty()) {
        std::cout << "#" << buf.first << ": " << str << std::endl;
      }
    }
  }

  void attach_ram(RAM* ram) {
    ram_ = ram;
  }

  void run(HostMonitor* monitor, CoutDrainer* cout_drainer) {
  #ifndef NDEBUG
    std::cout << std::dec << timestamp << ": [sim] run()" << std::endl;
  #endif
    // pulse start for one cycle
    device_->start = 1;
    this->tick();
    device_->start = 0;

    // Upper bound on the post-start wait for busy (see below); a no-work frame
    // never asserts busy, so the wait must not be unbounded.
    constexpr uint32_t NO_WORK_TIMEOUT = 100000;

    // wait for device to go busy. A frame may legitimately have no work — e.g. a
    // fully-culled graphics draw whose rasterizer emits zero fragment waves — and
    // then busy never re-asserts after the start pulse. Bound the wait so such a
    // frame drains immediately instead of spinning forever. Real work asserts
    // busy within a few cycles of start, far below this window.
    for (uint32_t i = 0; !device_->busy && i < NO_WORK_TIMEOUT && !this->is_shutdown(); ++i) {
      this->tick();
    }

    // wait for device to go idle, or for the HTIF tohost write.
    //
    // Standalone rtlsim has no host runtime, so a kernel that uses
    // vx_printf would back-pressure on a full COUT ring forever unless
    // it's drained here (cf. Device::drain_cout). Drainer is only wired
    // by sim/rtlsim/main.cpp — the runtime path leaves it null so the
    // runtime's own drainer is the sole COUT consumer.
    while (device_->busy && !this->is_shutdown()) {
      this->tick();
      if (cout_drainer) cout_drainer->tick();
      if (monitor && monitor->enabled() && monitor->tick(*ram_))
        break;
    }
    if (cout_drainer) cout_drainer->tick(); // final flush

    this->cout_flush();
  }

  int dcr_write(uint32_t addr, uint32_t value) {
    device_->dcr_req_valid = 1;
    device_->dcr_req_rw    = 1;
    device_->dcr_req_addr  = addr;
    device_->dcr_req_data  = value;
    this->tick();
    device_->dcr_req_valid = 0;
    this->tick();
    return 0;
  }

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
    device_->dcr_req_valid = 1;
    device_->dcr_req_rw    = 0;
    device_->dcr_req_addr  = addr;
    device_->dcr_req_data  = tag;
    this->tick();
    device_->dcr_req_valid = 0;
    // A core whose flush already finished answers on the next cycle, and the
    // response is a one-cycle pulse, so start polling right away.
    while (!device_->dcr_rsp_valid) {
      this->tick();
    }
    *value = device_->dcr_rsp_data;
    return 0;
  }

  void idle(uint64_t cycles) {
    for (uint64_t i = 0; i < cycles; ++i) {
      this->tick();
    }
  }

  void drain() {
    while (device_->busy) {
      this->tick();
    }
  }

#ifndef AXI_BUS
  void cp_mem_write(uint64_t addr, const uint8_t* src, uint64_t size, bool noalloc) {
    while (size != 0) {
      uint64_t offset = addr % CP_MEM_DATA_SIZE;
      uint64_t n = std::min<uint64_t>(size, CP_MEM_DATA_SIZE - offset);
      cp_req_t req;
      req.rw      = true;
      req.noalloc = noalloc;
      req.addr    = addr / CP_MEM_DATA_SIZE;
      req.byteen  = 0;
      req.data.fill(0);
      for (uint64_t i = 0; i < n; ++i) {
        req.data[offset + i] = src[i];
        req.byteen |= uint64_t(1) << (offset + i);
      }
      req.tag = 0;
      cp_reqs_.push_back(req);
      addr += n;
      src  += n;
      size -= n;
    }
    while (!cp_reqs_.empty()) {
      this->tick();
    }
  }

  void cp_mem_read(uint64_t addr, uint8_t* dst, uint64_t size) {
    uint32_t inflight = 0;
    while (size != 0 || inflight != 0) {
      // two queued requests keep one read entering the port every cycle
      while (size != 0 && cp_reqs_.size() < 2 && !cp_free_slots_.empty()) {
        uint64_t offset = addr % CP_MEM_DATA_SIZE;
        uint64_t n = std::min<uint64_t>(size, CP_MEM_DATA_SIZE - offset);
        uint32_t slot = cp_free_slots_.back();
        cp_free_slots_.pop_back();
        cp_rd_slots_[slot] = {dst, uint32_t(offset), uint32_t(n)};
        cp_req_t req;
        req.rw      = false;
        req.noalloc = false;
        req.addr    = addr / CP_MEM_DATA_SIZE;
        req.byteen  = ~uint64_t(0);
        req.data.fill(0);
        req.tag     = slot;
        cp_reqs_.push_back(req);
        ++inflight;
        addr += n;
        dst  += n;
        size -= n;
      }
      this->tick();
      inflight -= cp_rd_completed_;
      cp_rd_completed_ = 0;
    }
  }
#endif

private:

  void reset() {
    this->mem_bus_reset();
    this->dcr_bus_reset();
#ifndef AXI_BUS
    this->cp_mem_reset();
#endif

    print_bufs_.clear();

#ifndef AXI_BUS
#if VX_USE_DRAM_ADAPTER
    memory_.reset();
#else
    for (auto& reqs : pending_mem_reqs_) {
      reqs.clear();
    }

    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      std::queue<mem_req_t*> empty;
      std::swap(dram_queue_[b], empty);
    }
#endif
#endif

    device_->start = 0;
    device_->reset = 1;

    // Hold reset high until all internal pipeline state are initialized.
    for (int i = 0; i < VX_CFG_RESET_DELAY; ++i) {
      device_->clk = 0;
      this->eval();
      device_->clk = 1;
      this->eval();
    }

    device_->reset = 0;

    // Pump clocks after reset drops to allow internal pipeline states to settle,
    // and until the caches have initialized: a host opens the device long before
    // its first launch, so a launch never waits on the caches' reset sweep.
    for (uint32_t i = 0; i < VX_CFG_RESET_DELAY + cache_init_cycles(); ++i) {
      device_->clk = 0;
      this->eval();
      device_->clk = 1;
      this->eval();
    }

#ifdef AXI_BUS
    this->axi_drive();
#else
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      device_->mem_req_ready[b] = 1;
    }
#endif
  }

#ifdef AXI_BUS
  void tick() {
    device_->clk = 0;
    this->eval();

    this->axi_sample();

    device_->clk = 1;
    this->eval();

    this->axi_step();

  #ifndef NDEBUG
    fflush(stdout);
  #endif
  }
#else
  void tick() {
    device_->clk = 0;
    this->eval();

    this->mem_bus_eval(0);
    this->cp_mem_eval(0);

    device_->clk = 1;
    this->eval();

    this->mem_bus_eval(1);
    this->cp_mem_eval(1);

#if VX_USE_DRAM_ADAPTER
    memory_.tick();
    this->drive_mem_responses();
#else
    dram_sim_.tick();

    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      if (!dram_queue_[b].empty() && dram_sim_.can_accept(b)) {
        auto mem_req = dram_queue_[b].front();
        dram_sim_.send_request(b, mem_req->bank_addr, mem_req->write, [](void* arg)->bool {
          // mark completed request as ready
          auto orig_req = reinterpret_cast<mem_req_t*>(arg);
          orig_req->ready = true;
          orig_req->done_seq = g_mem_done_seq++;
          return true;
        }, mem_req);
        dram_queue_[b].pop();
      }
    }
#endif
#ifndef NDEBUG
    fflush(stdout);
#endif
  }
#endif

  void eval() {
    device_->eval();
  #ifdef VCD_OUTPUT
    if (sim_trace_enabled()) {
      tfp_->dump(timestamp);
    }
  #endif
  #ifdef SAIF_OUTPUT
    if (sim_trace_enabled()) {
      sfp_->dump(timestamp);
    }
  #endif
    ++timestamp;
  }

#if defined(AXI_BUS) && defined(AXI_MEM_BANK)
  static constexpr uint32_t AXI_BEAT_SIZE = VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
  // One bank endpoint per port: a mixed interleave, which hashes addresses
  // across channels, is modeled only without AXI_BUS.
  static_assert(VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE <= VX_CFG_PLATFORM_MEMORY_DATA_SIZE,
                "the AXI bank model does not model a mixed interleave: use rtlsim or simx, or set VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE = VX_CFG_PLATFORM_MEMORY_DATA_SIZE");

  // The read and write slots of foldsim's memory endpoint, whose timing this
  // is cycle for cycle.
  static DramBankAxi::Config axi_bank_config() {
    auto dram = DramSim::platform_config();
    DramBankAxi::Config c;
    // VORTEX_DRAM_REFRESH=off|bank|all, as the bank model's DramSim backend.
    const char* refresh = getenv("VORTEX_DRAM_REFRESH");
    c.model       = DramBankModel::Config::make(dram.type, dram.data_rate, dram.block_size,
                                                DramBankModel::Config::parse_refresh(refresh ? refresh : ""));
    c.core_clock  = dram.core_clock;
    c.data_rate   = dram.data_rate;
    c.latency     = dram.latency;
    c.queue       = dram.queue_size;
    c.read_slots  = 32;
    c.write_slots = 16;
    return c;
  }

  // The address within the port's channel, as dram_sim's banks see it.
  static uint64_t axi_channel_addr(uint64_t addr) {
  #if VX_CFG_PLATFORM_MEMORY_INTERLEAVE == 1
    return (addr / AXI_BEAT_SIZE / VX_CFG_PLATFORM_MEMORY_NUM_BANKS) * AXI_BEAT_SIZE;
  #else
    constexpr uint32_t bank_addr_bits = VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH - log2ceil(VX_CFG_PLATFORM_MEMORY_NUM_BANKS);
    return addr & ((uint64_t(1) << (bank_addr_bits + log2ceil(AXI_BEAT_SIZE))) - 1);
  #endif
  }

  void mem_bus_reset() {
    if (axi_trace_ == nullptr) {
      if (const char* path = getenv("VORTEX_AXI_TRACE"))
        axi_trace_ = fopen(path, "w");
      axi_trace_stalls_ = getenv("VORTEX_AXI_TRACE_STALLS") != nullptr;
    }
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      axi_mem_[b] = std::make_unique<DramBankAxi>(axi_bank_config());
      axi_wr_addr_[b].clear();
      axi_rd_data_[b].assign(32, std::vector<uint8_t>(AXI_BEAT_SIZE));
      axi_in_[b] = DramBankAxi::Inputs();
    }
    this->axi_drive();
  }

  // Samples each port's request side before the clock edge and performs the
  // accepted transactions on memory: writes first, then reads, each read's
  // data kept in its slot.
  void axi_sample() {
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      auto& mem = *axi_mem_[b];
      auto& in = axi_in_[b];
      in.ar_valid = device_->m_axi_arvalid[b];
      in.ar_id    = device_->m_axi_arid[b];
      in.ar_addr  = axi_channel_addr(device_->m_axi_araddr[b]);
      in.ar_len   = device_->m_axi_arlen[b];
      in.aw_valid = device_->m_axi_awvalid[b];
      in.aw_id    = device_->m_axi_awid[b];
      in.aw_addr  = axi_channel_addr(device_->m_axi_awaddr[b]);
      in.aw_len   = device_->m_axi_awlen[b];
      in.w_valid  = device_->m_axi_wvalid[b];
      in.w_last   = device_->m_axi_wlast[b];
      in.r_ready  = device_->m_axi_rready[b];
      in.b_ready  = device_->m_axi_bready[b];
      assert(!(in.ar_valid && in.ar_len != 0) && !(in.aw_valid && in.aw_len != 0));
      if (axi_trace_ != nullptr) {
        // VORTEX_AXI_TRACE: the port's handshakes, a line each, by clock cycle.
        uint64_t c = timestamp / 2;
        if (in.ar_valid && mem.ar_ready())
          fprintf(axi_trace_, "%lu %dAR %x %lx\n", (unsigned long)c, b, in.ar_id, (unsigned long)uint64_t(device_->m_axi_araddr[b]));
        if (in.aw_valid && mem.aw_ready())
          fprintf(axi_trace_, "%lu %dAW %x %lx\n", (unsigned long)c, b, in.aw_id, (unsigned long)uint64_t(device_->m_axi_awaddr[b]));
        if (in.w_valid && mem.w_ready())
          fprintf(axi_trace_, "%lu %dW\n", (unsigned long)c, b);
        if (mem.r_valid() && in.r_ready)
          fprintf(axi_trace_, "%lu %dR %x\n", (unsigned long)c, b, mem.r_id());
        if (mem.b_valid() && in.b_ready)
          fprintf(axi_trace_, "%lu %dB %x\n", (unsigned long)c, b, mem.b_id());
        if (axi_trace_stalls_) {
          // A request the memory is not ready for, a response the device does not take.
          if (in.ar_valid && !mem.ar_ready()) fprintf(axi_trace_, "%lu %dAR-wait\n", (unsigned long)c, b);
          if (in.aw_valid && !mem.aw_ready()) fprintf(axi_trace_, "%lu %dAW-wait\n", (unsigned long)c, b);
          if (in.w_valid && !mem.w_ready())   fprintf(axi_trace_, "%lu %dW-wait\n", (unsigned long)c, b);
          if (mem.r_valid() && !in.r_ready)   fprintf(axi_trace_, "%lu %dR-wait\n", (unsigned long)c, b);
          if (mem.b_valid() && !in.b_ready)   fprintf(axi_trace_, "%lu %dB-wait\n", (unsigned long)c, b);
        }
      }

      if (in.aw_valid && mem.aw_ready()) {
        axi_wr_addr_[b].push_back(uint64_t(device_->m_axi_awaddr[b]));
      }
      if (in.w_valid && mem.w_ready()) {
        assert(!axi_wr_addr_[b].empty());
        uint64_t addr = axi_wr_addr_[b].front();
        auto data = VDataCast<uint8_t*, AXI_BEAT_SIZE>::get(device_->m_axi_wdata[b]);
        uint64_t strb = device_->m_axi_wstrb[b];
        for (uint32_t i = 0; i < AXI_BEAT_SIZE; ++i) {
          if ((strb >> i) & 0x1) {
            (*ram_)[addr + i] = data[i];
          }
        }
        axi_wr_addr_[b].pop_front();
      }
      if (in.ar_valid && mem.ar_ready()) {
        ram_->read(axi_rd_data_[b].at(mem.ar_slot(in.r_ready)).data(),
                   uint64_t(device_->m_axi_araddr[b]), AXI_BEAT_SIZE);
      }
    }
  }

  void axi_step() {
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      axi_mem_[b]->step(axi_in_[b]);
    }
    this->axi_drive();
  }

  void axi_drive() {
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      auto& mem = *axi_mem_[b];
      device_->m_axi_arready[b] = mem.ar_ready();
      device_->m_axi_awready[b] = mem.aw_ready();
      device_->m_axi_wready[b]  = mem.w_ready();
      device_->m_axi_rvalid[b]  = mem.r_valid();
      device_->m_axi_rresp[b]   = 0;
      if (mem.r_valid()) {
        device_->m_axi_rid[b]   = mem.r_id();
        device_->m_axi_rlast[b] = 1;
        memcpy(VDataCast<void*, AXI_BEAT_SIZE>::get(device_->m_axi_rdata[b]),
               axi_rd_data_[b].at(mem.r_slot()).data(), AXI_BEAT_SIZE);
      }
      device_->m_axi_bvalid[b] = mem.b_valid();
      device_->m_axi_bresp[b]  = 0;
      if (mem.b_valid()) {
        device_->m_axi_bid[b] = mem.b_id();
      }
    }
  }
#elif defined(AXI_BUS)
  static constexpr uint32_t AXI_BEAT_SIZE = VX_CFG_PLATFORM_MEMORY_DATA_SIZE;

  void mem_bus_reset() {
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      AxiLatencyPipe::Config cfg;
      cfg.read_latency  = AXI_MEM_READ_LATENCY;
      cfg.write_latency = AXI_MEM_WRITE_LATENCY;
      cfg.max_reads     = AXI_MEM_MAX_READS;
      cfg.max_writes    = AXI_MEM_MAX_WRITES;
      axi_mem_[b] = AxiLatencyPipe(cfg);
      axi_rd_data_[b].clear();
      axi_wr_addr_[b].clear();
      axi_in_[b] = AxiLatencyPipe::Inputs();
    }
    this->axi_drive();
  }

  // Samples each port's request side before the clock edge and performs the
  // accepted transactions on memory: writes first, then reads.
  void axi_sample() {
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      auto& mem = axi_mem_[b];
      auto& in = axi_in_[b];
      in.ar_valid = device_->m_axi_arvalid[b];
      in.ar_id    = device_->m_axi_arid[b];
      in.ar_len   = device_->m_axi_arlen[b];
      in.aw_valid = device_->m_axi_awvalid[b];
      in.aw_id    = device_->m_axi_awid[b];
      in.w_valid  = device_->m_axi_wvalid[b];
      in.w_last   = device_->m_axi_wlast[b];
      in.r_ready  = device_->m_axi_rready[b];
      in.b_ready  = device_->m_axi_bready[b];

      if (in.aw_valid && mem.aw_ready()) {
        axi_wr_addr_[b].push_back(uint64_t(device_->m_axi_awaddr[b]));
      }
      if (in.w_valid && mem.w_ready()) {
        // a write beat never runs ahead of its address on this port
        assert(!axi_wr_addr_[b].empty());
        uint64_t addr = axi_wr_addr_[b].front();
        auto data = VDataCast<uint8_t*, AXI_BEAT_SIZE>::get(device_->m_axi_wdata[b]);
        uint64_t strb = device_->m_axi_wstrb[b];
        for (uint32_t i = 0; i < AXI_BEAT_SIZE; ++i) {
          if ((strb >> i) & 0x1) {
            (*ram_)[addr + i] = data[i];
          }
        }
        if (in.w_last) {
          axi_wr_addr_[b].pop_front();
        } else {
          axi_wr_addr_[b].front() += AXI_BEAT_SIZE;
        }
      }
      if (in.ar_valid && mem.ar_ready()) {
        uint64_t addr = uint64_t(device_->m_axi_araddr[b]);
        std::vector<uint8_t> data((in.ar_len + 1) * AXI_BEAT_SIZE);
        ram_->read(data.data(), addr, data.size());
        axi_rd_data_[b].push_back(std::move(data));
      }
      axi_rlast_fire_[b] = mem.r_valid() && in.r_ready && mem.r_last();
    }
  }

  void axi_step() {
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      if (axi_rlast_fire_[b]) {
        axi_rd_data_[b].pop_front();
      }
      axi_mem_[b].step(axi_in_[b]);
    }
    this->axi_drive();
  }

  void axi_drive() {
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      auto& mem = axi_mem_[b];
      device_->m_axi_arready[b] = mem.ar_ready();
      device_->m_axi_awready[b] = mem.aw_ready();
      device_->m_axi_wready[b]  = mem.w_ready();
      device_->m_axi_rvalid[b]  = mem.r_valid();
      device_->m_axi_rresp[b]   = 0;
      if (mem.r_valid()) {
        device_->m_axi_rid[b]   = mem.r_id();
        device_->m_axi_rlast[b] = mem.r_last();
        memcpy(VDataCast<void*, AXI_BEAT_SIZE>::get(device_->m_axi_rdata[b]),
               axi_rd_data_[b].front().data() + mem.r_beat() * AXI_BEAT_SIZE, AXI_BEAT_SIZE);
      }
      device_->m_axi_bvalid[b] = mem.b_valid();
      device_->m_axi_bresp[b]  = 0;
      if (mem.b_valid()) {
        device_->m_axi_bid[b] = mem.b_id();
      }
    }
  }
#else
  void mem_bus_reset() {
    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      device_->mem_req_ready[b] = 0;
      device_->mem_rsp_valid[b] = 0;
    }
  }

#if VX_USE_DRAM_ADAPTER
  uint64_t physical_address(uint32_t port) const {
    uint64_t beat = device_->mem_req_addr[port];
#if VX_CFG_L2_SLICE_BIND
    return dram_config_.bound_physical(port, beat * VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
#elif VX_CFG_PLATFORM_MEMORY_INTERLEAVE
    return (beat * VX_CFG_PLATFORM_MEMORY_NUM_BANKS + port) * VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
#else
    return (beat | (uint64_t(port) << g_mem_bank_addr_width)) * VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
#endif
  }

  void mem_bus_eval(bool clk) {
    if (!clk) {
      for (uint32_t p = 0; p < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++p) {
        device_->mem_req_ready[p] = !device_->mem_req_valid[p];
      }
      memory_.accept_requests([&](uint32_t p, uint64_t &addr) {
        if (!device_->mem_req_valid[p]) {
          return false;
        }
        addr = physical_address(p);
        return true; }, [&](uint32_t p, uint64_t addr) {
        device_->mem_req_ready[p] = 1;
        this->take_mem_request(p, addr); });
      // Settle the combinational ready path before sampling the rising edge.
      device_->eval();
      for (uint32_t p = 0; p < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++p) {
        mem_rd_rsp_ready_[p] = device_->mem_rsp_valid[p] && device_->mem_rsp_ready[p];
      }
      return;
    }
    for (uint32_t p = 0; p < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++p) {
      if (mem_rd_rsp_ready_[p]) {
        memory_.pop_response(p);
      }
    }
  }

  void drive_mem_responses() {
    for (uint32_t p = 0; p < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++p) {
      const auto *rsp = memory_.response(p);
      device_->mem_rsp_valid[p] = (rsp != nullptr);
      if (rsp) {
        device_->mem_rsp_tag[p] = rsp->tag;
        memcpy(VDataCast<void *, VX_CFG_PLATFORM_MEMORY_DATA_SIZE>::get(device_->mem_rsp_data[p]),
               rsp->data.data(), VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
      }
    }
  }

  void take_mem_request(uint32_t port, uint64_t byte_addr) {
    if (device_->mem_req_rw[port]) {
      // Console writes also reach backing memory so the host can drain them.
      auto byteen = device_->mem_req_byteen[port];
      auto data = VDataCast<uint8_t *, VX_CFG_PLATFORM_MEMORY_DATA_SIZE>::get(device_->mem_req_data[port]);
      for (int i = 0; i < VX_CFG_PLATFORM_MEMORY_DATA_SIZE; ++i) {
        if ((byteen >> i) & 1) {
          (*ram_)[byte_addr + i] = data[i];
        }
      }
      memory_.write(byte_addr);
    } else {
      MemoryResponse rsp;
      rsp.tag = device_->mem_req_tag[port];
      ram_->read(rsp.data.data(), byte_addr, VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
      memory_.read(port, byte_addr, std::move(rsp));
    }
  }
#else
  void mem_bus_eval(bool clk) {
    if (!clk) {
      for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
        mem_rd_rsp_ready_[b] = device_->mem_rsp_ready[b];
      }
      return;
    }

    for (int b = 0; b < VX_CFG_PLATFORM_MEMORY_NUM_BANKS; ++b) {
      // process memory responses
      if (device_->mem_rsp_valid[b] && mem_rd_rsp_ready_[b]) {
        device_->mem_rsp_valid[b] = 0;
      }
      // Reads carry distinct AXI IDs, so the memory returns them in the order
      // they complete; writes are posted and never hold back a read.
      auto& pending = pending_mem_reqs_[b];
      auto next_rd = pending.end();
      for (auto it = pending.begin(); it != pending.end();) {
        auto mem_req = *it;
        if (mem_req->ready && mem_req->write) {
          it = pending.erase(it);
          delete mem_req;
          continue;
        }
        if (mem_req->ready && (next_rd == pending.end() || mem_req->done_seq < (*next_rd)->done_seq)) {
          next_rd = it;
        }
        ++it;
      }
      if (next_rd != pending.end() && !device_->mem_rsp_valid[b]) {
        auto mem_rsp = *next_rd;
        device_->mem_rsp_valid[b] = 1;
        memcpy(VDataCast<void*, VX_CFG_PLATFORM_MEMORY_DATA_SIZE>::get(device_->mem_rsp_data[b]), mem_rsp->data.data(), VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
        device_->mem_rsp_tag[b] = mem_rsp->tag;
        pending.erase(next_rd);
        delete mem_rsp;
      }

      // process memory requests
      if (device_->mem_req_valid[b] && device_->mem_req_ready[b]) {
#if VX_CFG_PLATFORM_MEMORY_INTERLEAVE == 1
        uint64_t byte_addr = (uint64_t(device_->mem_req_addr[b]) * VX_CFG_PLATFORM_MEMORY_NUM_BANKS + b) * VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
#else
        uint64_t byte_addr = (uint64_t(device_->mem_req_addr[b]) + (b << g_mem_bank_addr_width)) * VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
#endif
        // check read/write
        if (device_->mem_req_rw[b]) {
          auto byteen = device_->mem_req_byteen[b];
          auto data = VDataCast<uint8_t*, VX_CFG_PLATFORM_MEMORY_DATA_SIZE>::get(device_->mem_req_data[b]);
          // Console output (VX_MEM_IO_COUT range) is now ordinary device
          // memory — Option C: the host runtime drains it. No tap here.
          {
            // process memory writes
            for (int i = 0; i < VX_CFG_PLATFORM_MEMORY_DATA_SIZE; i++) {
              if ((byteen >> i) & 0x1) {
                (*ram_)[byte_addr + i] = data[i];
              }
            }

            auto mem_req = new mem_req_t();
            mem_req->tag   = device_->mem_req_tag[b];
            mem_req->addr  = byte_addr;
            mem_req->bank_addr = uint64_t(device_->mem_req_addr[b]) * VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
            mem_req->write = true;
            mem_req->ready = false;

            // enqueue dram request
            dram_queue_[b].push(mem_req);

            // add to pending list
            pending_mem_reqs_[b].emplace_back(mem_req);
          }
        } else {
          // process memory reads
          auto mem_req = new mem_req_t();
          mem_req->tag   = device_->mem_req_tag[b];
          mem_req->addr  = byte_addr;
          mem_req->bank_addr = uint64_t(device_->mem_req_addr[b]) * VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
          mem_req->write = false;
          mem_req->ready = false;
          ram_->read(mem_req->data.data(), byte_addr, VX_CFG_PLATFORM_MEMORY_DATA_SIZE);

          // enqueue dram request
          dram_queue_[b].push(mem_req);

          // add to pending list
          pending_mem_reqs_[b].emplace_back(mem_req);
        }
      }
    }
  }
#endif
#endif

  void dcr_bus_reset() {
    device_->dcr_req_valid = 0;
    device_->dcr_req_rw    = 0;
  }

#ifndef AXI_BUS
  void cp_mem_reset() {
    cp_reqs_.clear();
    cp_free_slots_.clear();
    for (uint32_t i = 0; i < CP_MEM_RD_SLOTS; ++i) {
      cp_free_slots_.push_back(CP_MEM_RD_SLOTS - 1 - i);
    }
    cp_req_fire_ = false;
    cp_rd_completed_ = 0;
    device_->cp_mem_req_valid = 0;
    device_->cp_mem_rsp_ready = 1;
  }

  // Inputs change after the rising edge; the handshakes they take part in
  // are sampled after the falling-edge evaluation, ahead of the next edge.
  void cp_mem_eval(bool clk) {
    if (!clk) {
      cp_req_fire_ = device_->cp_mem_req_valid && device_->cp_mem_req_ready;
      if (device_->cp_mem_rsp_valid) {
        uint32_t slot = device_->cp_mem_rsp_tag;
        auto& rd = cp_rd_slots_.at(slot);
        auto data = VDataCast<const uint8_t*, CP_MEM_DATA_SIZE>::get(device_->cp_mem_rsp_data);
        std::memcpy(rd.dst, data + rd.offset, rd.size);
        cp_free_slots_.push_back(slot);
        ++cp_rd_completed_;
      }
      return;
    }
    if (cp_req_fire_) {
      cp_reqs_.pop_front();
      cp_req_fire_ = false;
    }
    if (cp_reqs_.empty()) {
      device_->cp_mem_req_valid = 0;
      return;
    }
    auto& req = cp_reqs_.front();
    device_->cp_mem_req_valid   = 1;
    device_->cp_mem_req_rw      = req.rw;
    device_->cp_mem_req_noalloc = req.noalloc;
    device_->cp_mem_req_addr    = req.addr;
    device_->cp_mem_req_byteen  = req.byteen;
    device_->cp_mem_req_tag     = req.tag;
    memcpy(VDataCast<void*, CP_MEM_DATA_SIZE>::get(device_->cp_mem_req_data), req.data.data(), CP_MEM_DATA_SIZE);
  }
#endif

  void wait(uint32_t cycles) {
    for (int i = 0; i < cycles; ++i) {
      this->tick();
    }
  }

private:

  std::unordered_map<int, std::stringstream> print_bufs_;

#ifndef AXI_BUS
  typedef struct {
    std::array<uint8_t, CP_MEM_DATA_SIZE> data;
    uint64_t addr;
    uint64_t byteen;
    uint32_t tag;
    bool rw;
    bool noalloc;
  } cp_req_t;

  typedef struct {
    uint8_t *dst;
    uint32_t offset;
    uint32_t size;
  } cp_rd_t;

  std::deque<cp_req_t> cp_reqs_;
  std::array<cp_rd_t, CP_MEM_RD_SLOTS> cp_rd_slots_;
  std::vector<uint32_t> cp_free_slots_;
  uint32_t cp_rd_completed_;
  bool cp_req_fire_;

#endif

#if defined(AXI_BUS) && defined(AXI_MEM_BANK)
  FILE* axi_trace_ = nullptr;
  bool axi_trace_stalls_ = false;
  std::array<std::unique_ptr<DramBankAxi>, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_mem_;
  std::array<DramBankAxi::Inputs, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_in_;
  std::array<std::deque<uint64_t>, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_wr_addr_;
  // Read data by slot.
  std::array<std::vector<std::vector<uint8_t>>, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_rd_data_;
#elif defined(AXI_BUS)
  std::array<AxiLatencyPipe, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_mem_;
  std::array<AxiLatencyPipe::Inputs, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_in_;
  std::array<bool, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_rlast_fire_;
  std::array<std::deque<std::vector<uint8_t>>, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_rd_data_;
  std::array<std::deque<uint64_t>, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> axi_wr_addr_;
#else
#if VX_USE_DRAM_ADAPTER
  struct MemoryResponse {
    std::array<uint8_t, VX_CFG_PLATFORM_MEMORY_DATA_SIZE> data;
    uint64_t tag;
  };

  std::array<bool, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> mem_rd_rsp_ready_;

  DramSim::Config dram_config_;
  DramMemoryAdapter<MemoryResponse> memory_;
#else
  typedef struct {
    std::array<uint8_t, VX_CFG_PLATFORM_MEMORY_DATA_SIZE> data;
    uint64_t addr;
    uint64_t bank_addr;
    uint64_t tag;
    bool write;
    bool ready;
    uint64_t done_seq;
  } mem_req_t;

  std::list<mem_req_t*> pending_mem_reqs_[VX_CFG_PLATFORM_MEMORY_NUM_BANKS];

  std::queue<mem_req_t*> dram_queue_[VX_CFG_PLATFORM_MEMORY_NUM_BANKS];

  std::array<bool, VX_CFG_PLATFORM_MEMORY_NUM_BANKS> mem_rd_rsp_ready_;

  DramSim dram_sim_;
#endif
#endif

#ifdef VERILATED_MODEL
  VerilatedContext* context_;
#endif
  Device* device_;

  // Set from another thread (close or exit) to end a run in progress.
  std::atomic<bool> shutdown_{false};

  RAM* ram_;

#ifdef VCD_OUTPUT
  VerilatedVcdC *tfp_;
#endif
#ifdef SAIF_OUTPUT
  VerilatedSaifC *sfp_;
#endif
};

///////////////////////////////////////////////////////////////////////////////

Processor::Processor()
  : impl_(new Impl())
{}

Processor::~Processor() {
  delete impl_;
}

void Processor::attach_ram(RAM* mem) {
  impl_->attach_ram(mem);
}

void Processor::run(HostMonitor* monitor, CoutDrainer* cout_drainer) {
  impl_->run(monitor, cout_drainer);
}

void Processor::shutdown() {
  impl_->shutdown();
}

int Processor::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Processor::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}

void Processor::cp_mem_write(uint64_t addr, const void* src, uint64_t size, bool noalloc) {
#ifdef AXI_BUS
  // Vortex_axi ties the CP DMA port off, so cp_llc_client() is false
  __unused(addr, src, size, noalloc);
  std::abort();
#else
  impl_->cp_mem_write(addr, static_cast<const uint8_t*>(src), size, noalloc);
#endif
}

void Processor::cp_mem_read(uint64_t addr, void* dst, uint64_t size) {
#ifdef AXI_BUS
  __unused(addr, dst, size);
  std::abort();
#else
  impl_->cp_mem_read(addr, static_cast<uint8_t*>(dst), size);
#endif
}

bool Processor::cp_llc_client() const {
#ifdef AXI_BUS
  return false;
#else
  return VX_CFG_CP_ON_LLC != 0;
#endif
}

uint64_t Processor::cp_llc_size() const {
  return VX_CFG_L3_ENABLED ? VX_CFG_L3_SIZE : VX_CFG_L2_SIZE;
}

uint64_t Processor::cycles() const {
  return timestamp / 2;
}

void Processor::idle(uint64_t cycles) {
  impl_->idle(cycles);
}

void Processor::drain() {
  impl_->drain();
}