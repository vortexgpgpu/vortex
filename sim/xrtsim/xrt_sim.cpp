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

#include "xrt_sim.h"

// The model of the top, by the build's engine (SIM_TOOL): Verilator's
// (VERILATED_MODEL) or fsim's (SIM_TOOL_FSIM), the same ports as members of
// its model class, of the same C++ types up to 64 bits.
#ifdef SIM_TOOL_FSIM
#include "vortex_afu_shim_model.h"
typedef vortex_afu_shimModel Device;
typedef uint8_t CData;
typedef uint16_t SData;
typedef uint32_t IData;
typedef uint64_t QData;
#else
#define VERILATED_MODEL
#include "Vvortex_afu_shim.h"
typedef Vvortex_afu_shim Device;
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
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <mem.h>

#include <dram_sim.h>

#include <VX_config.h>
#include <future>
#include <thread>
#include <type_traits>
#ifdef XRTSIM_MEM_BANK
#include <dram_bank_model.h>
#include <map>
#include <memory>
#endif
#include <atomic>
#include <list>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <util.h>
#include <mem_alloc.h>
#include <mp_macros.h>

#ifdef AFU_DISPLAY
#include <video_sink.h>
#endif


#define CACHE_BLOCK_SIZE  64

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif

#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

#ifndef VERILATOR_RESET_VALUE
#define VERILATOR_RESET_VALUE 2
#endif

#define RAM_PAGE_SIZE 4096

#define CPU_GPU_LATENCY 200

// Host-memory aperture — XRT host-only BOs live here; the kernel's
// m_axi_host master (the Command Processor's host-memory port) addresses
// into it. RAM is sparsely paged, so a large aperture costs nothing.
#define HOST_RAM_BASE  (1ull << 44)
#define HOST_RAM_SIZE  (1ull << 30)   // 1 GiB

// Platform shape switches, set by the build of each platform model:
//   AFU_UNIFIED_MEMORY: every AXI master (device ports, display, host port)
//     reaches one memory, as on an SoC whose masters all share the system
//     DRAM. Device addresses then live in that memory; the host port still
//     reaches process memory above the device address space.
//   AFU_DISPLAY: the AFU has a display engine: a read/write master
//     m_axi_disp_* and a video output clocked by vid_clk.
//   AFU_CP_INTERRUPT: the top brings the CP's interrupt out as cp_interrupt,
//     interrupt line 0 (the display's is line 1).
#if defined(AFU_DISPLAY) && !defined(AFU_UNIFIED_MEMORY)
#error "AFU_DISPLAY needs AFU_UNIFIED_MEMORY: the display scans out the memory the device ports write"
#endif

// AXI slaves the model serves on the device side: one per memory port, then
// the display master.
#ifdef AFU_DISPLAY
#define AXI_SLAVE_PORTS (AFU_MEM_PORTS + 1)
#define DISP_PORT       AFU_MEM_PORTS
#else
#define AXI_SLAVE_PORTS AFU_MEM_PORTS
#endif

#define DEVICE_SPACE_SIZE (1ull << VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH)
// The display scans out 48-bit bus addresses: device memory, and buffers
// the platform maps above it (kernel framebuffers), all in the shared memory.
#define DISP_SPACE_SIZE   (1ull << 48)

// Address of beat `beat` of an INCR burst starting at `addr`. AXI keeps the
// data of a narrow or unaligned transfer on its address's byte lanes: every
// beat carries the whole bus word that holds its address, and the master
// picks its bytes by lane (writes by strobe).
static inline uint64_t axi_beat_addr(uint64_t addr, uint32_t beat) {
  return (addr & ~uint64_t(VX_CFG_PLATFORM_MEMORY_DATA_SIZE - 1))
       + uint64_t(beat) * VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
}

#ifndef VERILATED_MODEL
typedef fsim::Bits<(VX_CFG_PLATFORM_MEMORY_DATA_SIZE * 8)> Vl_m_data_t;
#elif VX_CFG_PLATFORM_MEMORY_DATA_SIZE > 8
typedef VlWide<(VX_CFG_PLATFORM_MEMORY_DATA_SIZE / 4)> Vl_m_data_t;
#else
#if VX_CFG_PLATFORM_MEMORY_DATA_SIZE > 4
  typedef QData Vl_m_data_t;
#else
  typedef IData Vl_m_data_t;
#endif
#endif

// Each AXI port drives its own DRAM channel here. A mixed interleave hashes
// addresses across channels (DramSim::Config::locate), which only SimX and
// rtlsim model, so this build would time another memory.
static_assert(VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE <= VX_CFG_PLATFORM_MEMORY_DATA_SIZE,
              "xrt_sim does not model a mixed interleave: use rtlsim or simx, or set VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE = VX_CFG_PLATFORM_MEMORY_DATA_SIZE");

using namespace vortex;

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

static uint64_t trace_start_time = TRACE_START_TIME;
static uint64_t trace_stop_time = TRACE_STOP_TIME;

bool sim_trace_enabled() {
  if (timestamp >= trace_start_time
   && timestamp < trace_stop_time)
    return true;
  return false;
}

///////////////////////////////////////////////////////////////////////////////

#define M_AXI_BIND(port, name) \
  port.awvalid = &device_->name##_awvalid; \
  port.awready = &device_->name##_awready; \
  port.awaddr  = &device_->name##_awaddr; \
  port.awid    = &device_->name##_awid; \
  port.awlen   = &device_->name##_awlen; \
  port.wvalid  = &device_->name##_wvalid; \
  port.wready  = &device_->name##_wready; \
  port.wdata   = &device_->name##_wdata; \
  port.wstrb   = &device_->name##_wstrb; \
  port.wlast   = &device_->name##_wlast; \
  port.arvalid = &device_->name##_arvalid; \
  port.arready = &device_->name##_arready; \
  port.araddr  = &device_->name##_araddr; \
  port.arid    = &device_->name##_arid; \
  port.arlen   = &device_->name##_arlen; \
  port.rvalid  = &device_->name##_rvalid; \
  port.rready  = &device_->name##_rready; \
  port.rdata   = &device_->name##_rdata; \
  port.rlast   = &device_->name##_rlast; \
  port.rid     = &device_->name##_rid; \
  port.rresp   = &device_->name##_rresp; \
  port.bvalid  = &device_->name##_bvalid; \
  port.bready  = &device_->name##_bready; \
  port.bresp   = &device_->name##_bresp; \
  port.bid     = &device_->name##_bid;

#define MP_M_AXI_MEM_EACH(i) M_AXI_BIND(m_axi_mem_[i], m_axi_mem_##i)

#define MP_M_AXI_MEM(n) MP_REPEAT(n, MP_M_AXI_MEM_EACH, ;)

class xrt_sim::Impl {
public:
  Impl()
  : device_(nullptr)
  , ram_{}
  , host_ram_(nullptr)
  , host_alloc_(nullptr)
  , dram_sim_(DramSim::platform_config())
  , stop_(false)
#ifdef VCD_OUTPUT
  , tfp_(nullptr)
#endif
#ifdef SAIF_OUTPUT
  , sfp_(nullptr)
#endif
  {}

  ~Impl() {
    stop_ = true;
    if (future_.valid()) {
      future_.wait();
    }
    if (rsp_reorder_seed() != 0) {
      fprintf(stderr, "[xrtsim] response reordering: seed=%u, %lu responses "
                      "returned ahead of an older ready one\n",
              rsp_reorder_seed(), (unsigned long)rsp_reordered_);
    }
    for (int b = 0; b < AFU_MEM_PORTS; ++b) {
      delete mem_alloc_[b];
    }
  #ifdef AFU_UNIFIED_MEMORY
    delete ram_[0];
  #else
    for (auto ram : ram_) {
      delete ram;
    }
  #endif
    if (host_alloc_) {
      delete host_alloc_;
    }
    if (host_ram_) {
      delete host_ram_;
    }
  #ifdef VCD_OUTPUT
    if (tfp_) {
      tfp_->close();
      delete tfp_;
    }
  #endif
  #ifdef SAIF_OUTPUT
    if (sfp_) {
      sfp_->close();
      delete sfp_;
    }
  #endif
    if (device_) {
      delete device_;
    }
  }

  int init() {
    // restart sim time so a re-created model registers at time zero
    timestamp = 0;

#ifdef VERILATED_MODEL
    // force random values for uninitialized signals
    Verilated::randReset(VERILATOR_RESET_VALUE);
    Verilated::randSeed(50);

    Verilated::assertOn(false);
#endif
    // (fsim: 2-state, a register without a reset starts at 0)

    device_ = new Device();

#ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    device_->trace(tfp_, 99);
    const char* vcd_file = std::getenv("VCD_FILE");
    tfp_->open(vcd_file ? vcd_file : "trace.vcd");
#endif
#ifdef SAIF_OUTPUT
    Verilated::traceEverOn(true);
    sfp_ = new VerilatedSaifC();
    device_->trace(sfp_, 99);
    const char* saif_file = std::getenv("SAIF_FILE");
    sfp_->open(saif_file ? saif_file : "trace.saif");
#endif

    // Each AXI port owns an equal, contiguous share of device memory.
    mem_bank_size_ = (1ull << VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH) / AFU_MEM_PORTS;

  #ifdef AFU_UNIFIED_MEMORY
    ram_[0] = new RAM(0, RAM_PAGE_SIZE);
    for (int b = 1; b < AXI_SLAVE_PORTS; ++b) {
      ram_[b] = ram_[0];
    }
  #else
    // One memory per AXI port, as on the platform, where each kernel master
    // is wired to its own memory resource. A request issued on the wrong port
    // then misses its data instead of finding it in a shared image.
    for (int b = 0; b < AFU_MEM_PORTS; ++b) {
      ram_[b] = new RAM(0, RAM_PAGE_SIZE);
    }
  #endif

    // initialize AXI memory interfaces
    MP_M_AXI_MEM(AFU_MEM_PORTS);
  #ifdef AFU_DISPLAY
    M_AXI_BIND(m_axi_mem_[DISP_PORT], m_axi_disp);
    const char* div_s = std::getenv("KRIASIM_PIXEL_DIV");
    pixel_div_ = (div_s != nullptr) ? std::max(1, atoi(div_s)) : 2;
  #endif

    // initialize memory allocator
    for (int b = 0; b < AFU_MEM_PORTS; ++b) {
      mem_alloc_[b] = new MemoryAllocator(0, mem_bank_size_, 4096, 64);
    }

    // allocate host RAM + allocator (backs XRT host-only BOs; reached by
    // the kernel's m_axi_host master)
    host_ram_   = new RAM(0, RAM_PAGE_SIZE);
    host_alloc_ = new MemoryAllocator(HOST_RAM_BASE, HOST_RAM_SIZE, 4096, 64);

    // bind the m_axi_host AXI slave port
    M_AXI_BIND(m_axi_host_, m_axi_host);

    // reset the device
    this->reset();

#ifdef VERILATED_MODEL
    // Turn on assertion after reset
    Verilated::assertOn(true);
#endif

    // launch execution thread
    future_ = std::async(std::launch::async, [&]{
      while (!stop_) {
        // Give host-side MMIO/mem calls priority: while any host op is pending,
        // back off without contending for mutex_. Otherwise this free-running
        // ticker monopolises the lock in a tight loop and starves the host.
        if (host_waiters_.load(std::memory_order_acquire) != 0) {
          std::this_thread::yield();
          continue;
        }
        {
          std::lock_guard<std::mutex> guard(mutex_);
          this->tick();
        }
        std::this_thread::yield();
      }
    });

    return 0;
  }

  int mem_alloc(uint64_t size, uint32_t bank_id, uint64_t* addr) {
    if (bank_id >= AFU_MEM_PORTS)
      return -1;
    return mem_alloc_[bank_id]->allocate(size, addr);
  }

  int mem_free(uint32_t bank_id, uint64_t addr) {
    if (bank_id >= AFU_MEM_PORTS)
      return -1;
    return mem_alloc_[bank_id]->release(addr);
  }

  int mem_write(uint32_t bank_id, uint64_t addr, uint64_t size, const void* data) {
    HostLock guard(*this);

    if (bank_id >= AFU_MEM_PORTS)
      return -1;
    uint64_t base_addr = bank_id * mem_bank_size_ + addr;
    ram_[bank_id]->write(data, base_addr, size);
    return 0;
  }

  int mem_read(uint32_t bank_id, uint64_t addr, uint64_t size, void* data) {
    HostLock guard(*this);

    if (bank_id >= AFU_MEM_PORTS)
      return -1;
    uint64_t base_addr = bank_id * mem_bank_size_ + addr;
    ram_[bank_id]->read(data, base_addr, size);
    return 0;
  }

  int mem_copy(uint32_t bank_id_dest , uint32_t bank_id_src, uint64_t dest_addr, uint64_t src_addr, uint64_t size) {
    HostLock guard(*this);
    if( bank_id_dest >= AFU_MEM_PORTS || bank_id_src >= AFU_MEM_PORTS)
      return -1;
    uint64_t dest_base_addr = bank_id_dest * mem_bank_size_ + dest_addr;
    uint64_t src_base_addr = bank_id_src * mem_bank_size_ + src_addr;
    std::vector<uint8_t> data(size);
    ram_[bank_id_src]->read(data.data(), src_base_addr, size);
    ram_[bank_id_dest]->write(data.data(), dest_base_addr, size);
    return 0;
  }

  // ----- Host memory (XRT host-only BOs; reached by m_axi_host) -----

  int host_mem_alloc(uint64_t size, uint64_t* addr) {
    HostLock guard(*this);
    return host_alloc_->allocate(size, addr);
  }

  int host_mem_free(uint64_t addr) {
    HostLock guard(*this);
    return host_alloc_->release(addr);
  }

  int host_mem_write(uint64_t addr, uint64_t size, const void* data) {
    HostLock guard(*this);
    host_ram_->write(data, addr, size);
    return 0;
  }

  int host_mem_read(uint64_t addr, uint64_t size, void* data) {
    HostLock guard(*this);
    host_ram_->read(data, addr, size);
    return 0;
  }

  // Cycles to wait for one AXI-Lite handshake phase before declaring the
  // slave unresponsive. Orders of magnitude above what the control path
  // needs, so it fires only for a handshake that is never coming.
  static constexpr uint64_t CTRL_HANDSHAKE_TIMEOUT = 100000;

  // Cycles to run after releasing ap_rst_n, before any transaction is allowed.
  // Wide margin over the AFU's reset shift register and the relay stages
  // below it, since the whole cost is paid once at device open.
  static constexpr int RESET_SETTLE_CYCLES = 16 * VX_CFG_RESET_DELAY + 256;

  // Bounded waits for the two AXI-Lite handshake shapes. Both must be
  // bounded: an address the AFU does not decode -- or a control path wedged
  // behind a stalled master -- never raises its handshake, and an unbounded
  // spin turns that into a silent 100%-CPU hang with no diagnostic anywhere.
  // Returning an error surfaces it through the driver's ordinary failure path.
  bool handshake_timeout(const char* phase, uint32_t offset) {
    fprintf(stderr,
            "[XRTSIM] Error: AXI-Lite %s never completed for offset 0x%x "
            "after %lu cycles; the AFU is not answering that address.\n",
            phase, offset, (unsigned long)CTRL_HANDSHAKE_TIMEOUT);
    return false;
  }

  // Sample first, then advance: the signal may already be high, in which case
  // the phase costs no cycles at all.
  template <typename T>
  bool tick_while_low(const T& ready, const char* phase, uint32_t offset) {
    for (uint64_t i = 0; i < CTRL_HANDSHAKE_TIMEOUT; ++i) {
      if (ready) {
        return true;
      }
      this->tick();
    }
    return handshake_timeout(phase, offset);
  }

  // Advance first, then sample: a response cannot be valid in the same cycle
  // its request was accepted.
  template <typename T>
  bool tick_until_high(const T& valid, const char* phase, uint32_t offset) {
    for (uint64_t i = 0; i < CTRL_HANDSHAKE_TIMEOUT; ++i) {
      this->tick();
      if (valid) {
        return true;
      }
    }
    return handshake_timeout(phase, offset);
  }

  int register_write(uint32_t offset, uint32_t value) {
    HostLock guard(*this);

    // write address
    device_->s_axi_ctrl_awvalid = 1;
    device_->s_axi_ctrl_awaddr = offset;
    if (!tick_while_low(device_->s_axi_ctrl_awready, "awready", offset)) {
      device_->s_axi_ctrl_awvalid = 0;
      return -1;
    }
    this->tick();
    device_->s_axi_ctrl_awvalid = 0;

    // write data
    device_->s_axi_ctrl_wvalid = 1;
    device_->s_axi_ctrl_wdata = value;
    device_->s_axi_ctrl_wstrb = 0xf;
    if (!tick_while_low(device_->s_axi_ctrl_wready, "wready", offset)) {
      device_->s_axi_ctrl_wvalid = 0;
      return -1;
    }
    this->tick();
    device_->s_axi_ctrl_wvalid = 0;

    // write response
    if (!tick_until_high(device_->s_axi_ctrl_bvalid, "bvalid", offset)) {
      return -1;
    }
    device_->s_axi_ctrl_bready = 1;
    this->tick();
    device_->s_axi_ctrl_bready = 0;
    return 0;
  }

  int register_read(uint32_t offset, uint32_t* value) {
    HostLock guard(*this);
    // read address
    device_->s_axi_ctrl_arvalid = 1;
    device_->s_axi_ctrl_araddr = offset;
    if (!tick_while_low(device_->s_axi_ctrl_arready, "arready", offset)) {
      device_->s_axi_ctrl_arvalid = 0;
      return -1;
    }
    this->tick();
    device_->s_axi_ctrl_arvalid = 0;

    // read response
    if (!tick_until_high(device_->s_axi_ctrl_rvalid, "rvalid", offset)) {
      return -1;
    }
    *value = device_->s_axi_ctrl_rdata;
    device_->s_axi_ctrl_rready = 1;
    this->tick();
    device_->s_axi_ctrl_rready = 0;
    return 0;
  }

  int interrupt_level(uint32_t line, uint32_t* level) {
    HostLock guard(*this);
  #ifdef AFU_CP_INTERRUPT
    if (line == 0) {
      *level = device_->cp_interrupt;
      return 0;
    }
  #endif
  #ifdef AFU_DISPLAY
    if (line == 1) {
      *level = device_->disp_interrupt;
      return 0;
    }
  #endif
    (void)line;
    (void)level;
    return -1;
  }

private:

  void reset() {
    this->axi_ctrl_bus_reset();
    this->axi_mem_bus_reset();
    this->axi_host_bus_reset();

    for (auto& reqs : pending_mem_reqs_) {
      reqs.clear();
    }

    for (auto& st : m_axi_states_) {
      st.aw_pending = {};
      st.w_staged.clear();
      st.w_bursts = {};
    }

    for (int b = 0; b < AXI_SLAVE_PORTS; ++b) {
      std::queue<mem_req_t*> empty;
      std::swap(dram_queues_[b], empty);
    }

    device_->ap_rst_n = 0;
  #ifdef AFU_DISPLAY
    device_->vid_rst_n = 0;
  #endif

    for (int i = 0; i < VX_CFG_RESET_DELAY * pixel_div_; ++i) {
      this->clock(0);
      this->clock(1);
    }

    device_->ap_rst_n = 1;
  #ifdef AFU_DISPLAY
    device_->vid_rst_n = 1;
  #endif

#ifdef XRTSIM_MEM_BANK
    this->bank_reset();
#else
    // this AXI device is always ready to accept new requests
    for (int b = 0; b < AXI_SLAVE_PORTS; ++b) {
      *m_axi_mem_[b].arready = 1;
      *m_axi_mem_[b].awready = 1;
      *m_axi_mem_[b].wready  = 1;
    }
#endif

    // Deasserting ap_rst_n does not release the design: the AFU stretches it
    // through a reset shift register, and the relays beneath that add further
    // stages. During that window the AXI-Lite slave already asserts arready,
    // so a request issued too early is accepted and then swallowed -- no
    // response ever comes and the model presents as a device that has stopped
    // answering. Clock it out here, where the cost is a few microseconds once.
    for (int i = 0; i < RESET_SETTLE_CYCLES; ++i) {
      this->tick();
    }
  }

  // One half period of ap_clk. vid_clk runs pixel_div_ times slower, with
  // its edges on ap_clk's.
  void clock(bool level) {
    device_->ap_clk = level;
  #ifdef AFU_DISPLAY
    bool vid = ((vid_half_++ / pixel_div_) & 1) != 0;
    device_->vid_clk = vid;
    this->eval();
    if (vid && !vid_level_) {
      uint64_t px = device_->vid_pixel;
      uint32_t rgb = uint32_t(((px >> 28) & 0xff) << 16)
                   | uint32_t(((px >> 16) & 0xff) << 8)
                   | uint32_t((px >> 4) & 0xff);
      video_sink_.sample(device_->vid_de, device_->vid_hsync, device_->vid_vsync, rgb);
    }
    vid_level_ = vid;
  #else
    this->eval();
  #endif
  }

  void tick() {
    this->clock(0);

#ifdef XRTSIM_MEM_BANK
    this->bank_sample();
#else
    this->axi_mem_bus_eval(0);
#endif
    this->axi_host_bus_eval(0);

    this->clock(1);

#ifdef XRTSIM_MEM_BANK
    this->bank_step();
#else
    this->axi_mem_bus_eval(1);
#endif
    this->axi_host_bus_eval(1);

#ifndef XRTSIM_MEM_BANK
    // DramSim behind the AXI glue; the bank endpoint keeps its own timing.
    dram_sim_.tick();

    for (int b = 0; b < AXI_SLAVE_PORTS; ++b) {
      if (!dram_queues_[b].empty()
       && dram_sim_.can_accept(dram_channel(dram_queues_[b].front()->addr))) {
        auto mem_req = dram_queues_[b].front();
        dram_sim_.send_request(dram_channel(mem_req->addr), dram_channel_addr(mem_req->addr), mem_req->write, [](void* arg)->bool {
          auto orig_req = reinterpret_cast<mem_req_t*>(arg);
          if (orig_req->ready) {
            delete orig_req;
          } else {
            orig_req->ready = true;
          }
          return true;
        }, mem_req);
        dram_queues_[b].pop();
      }
    }
#endif

#ifndef NDEBUG
    fflush(stdout);
#endif
  }

  // Port addresses are physical: the AFU gives each port its own contiguous
  // share of device memory, and the platform lays its memory channels out
  // linearly across that space, so a port's traffic stays on its own group of
  // channels.
  static constexpr uint64_t DRAM_CHANNEL_SIZE =
    (1ull << VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH) / VX_CFG_PLATFORM_MEMORY_NUM_BANKS;

  static uint32_t dram_channel(uint64_t axi_addr) {
    return uint32_t((axi_addr / DRAM_CHANNEL_SIZE) % VX_CFG_PLATFORM_MEMORY_NUM_BANKS);
  }

  static uint64_t dram_channel_addr(uint64_t axi_addr) {
    return axi_addr % DRAM_CHANNEL_SIZE;
  }

  // A port bound to its own channel group cannot reach outside it on the
  // platform; a request that would is a routing bug, not a slow access.
  // The display master scans out any device address.
  void check_port_range(int port, const char* what, uint64_t addr, uint32_t len) {
    uint64_t last = addr + uint64_t(len) * VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
    uint64_t lo = uint64_t(port) * mem_bank_size_;
    uint64_t hi = lo + mem_bank_size_;
    const char* name = "m_axi_mem";
  #ifdef AFU_DISPLAY
    if (port == DISP_PORT) {
      lo = 0;
      hi = DISP_SPACE_SIZE;
      name = "m_axi_disp";
    }
  #endif
    if (addr < lo || last >= hi) {
      fprintf(stderr, "[XRTSIM] Error: %s at 0x%lx on %s_%d, outside its range "
                      "[0x%lx, 0x%lx)\n", what, (unsigned long)addr, name, port,
              (unsigned long)lo, (unsigned long)hi);
      std::abort();
    }
  }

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

  void axi_ctrl_bus_reset() {
    // read request address
    device_->s_axi_ctrl_arvalid = 0;
    device_->s_axi_ctrl_araddr = 0;

    // read response
    device_->s_axi_ctrl_rready = 0;

    // write request address
    device_->s_axi_ctrl_awvalid = 0;
    device_->s_axi_ctrl_awaddr = 0;

    // write request data
    device_->s_axi_ctrl_wvalid = 0;
    device_->s_axi_ctrl_wdata = 0;
    device_->s_axi_ctrl_wstrb = 0;

    // write response
    device_->s_axi_ctrl_bready = 0;
  }

  void axi_mem_bus_reset() {
    for (int b = 0; b < AXI_SLAVE_PORTS; ++b) {
      // read request address
      *m_axi_mem_[b].arready = 0;

      // write request address
      *m_axi_mem_[b].awready = 0;

      // write request data
      *m_axi_mem_[b].wready = 0;

      // read response
      *m_axi_mem_[b].rvalid = 0;

      // write response
      *m_axi_mem_[b].bvalid = 0;

    }
  }

  void axi_host_bus_reset() {
    // Ready signals stay constant-high (like the m_axi_mem model): a slave
    // that toggles *ready races the master, which only samples it the cycle
    // after it enters its issue state. Reads and both write channels queue
    // what they accept, so always-ready is correct.
    *m_axi_host_.arready = 1;
    *m_axi_host_.awready = 1;
    *m_axi_host_.wready  = 1;
    *m_axi_host_.rvalid  = 0;
    *m_axi_host_.bvalid  = 0;
    host_rd_active_    = false;
    host_aw_pending_   = {};
    host_w_staged_.clear();
    host_w_bursts_     = {};
    host_b_pending_    = {};
    host_rd_rsp_ready_ = false;
    host_wr_rsp_ready_ = false;
    std::queue<HostRd>().swap(host_rd_pending_);
  }

  // Host memory is plain process memory: the runtime's host_mem_alloc hands
  // the CP a raw pointer as the cp_addr, dereferenced directly. On a
  // unified-memory platform the port also reaches device addresses, which
  // live in the shared memory below the host pointers.
  void host_port_read(uint64_t addr, uint8_t* dst) {
  #ifdef AFU_UNIFIED_MEMORY
    if (addr < DEVICE_SPACE_SIZE) {
      ram_[0]->read(dst, addr, VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
      return;
    }
  #endif
    std::memcpy(dst, reinterpret_cast<const void*>(addr), VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
  }

  template <typename Beat>
  void host_port_write(uint64_t addr, const Beat& beat) {
  #ifdef AFU_UNIFIED_MEMORY
    if (addr < DEVICE_SPACE_SIZE) {
      for (int i = 0; i < VX_CFG_PLATFORM_MEMORY_DATA_SIZE; ++i) {
        if ((beat.byteen >> i) & 0x1) {
          (*ram_[0])[addr + i] = beat.data[i];
        }
      }
      return;
    }
  #endif
    auto dst = reinterpret_cast<uint8_t*>(addr);
    for (int i = 0; i < VX_CFG_PLATFORM_MEMORY_DATA_SIZE; ++i) {
      if ((beat.byteen >> i) & 0x1) {
        dst[i] = beat.data[i];
      }
    }
  }

  // Burst-capable AXI slave model for the m_axi_host port — the kernel's
  // host-memory master (the Command Processor's host-AXI port). Host memory
  // is reached over the platform slave-bridge, not device DRAM, so this is
  // modeled with minimal latency (no dram_sim timing).
  void axi_host_bus_eval(bool clk) {
    if (!clk) {
      host_rd_rsp_ready_ = *m_axi_host_.rready;
      host_wr_rsp_ready_ = *m_axi_host_.bready;
      return;
    }

    // R channel — retire a presented beat.
    if (*m_axi_host_.rvalid && host_rd_rsp_ready_) {
      *m_axi_host_.rvalid = 0;
      if (host_rd_beat_ >= host_rd_len_) {
        // Burst done; start the next queued read, if any.
        if (!host_rd_pending_.empty()) {
          auto n = host_rd_pending_.front();
          host_rd_pending_.pop();
          host_rd_addr_ = n.addr;
          host_rd_len_  = n.len;
          host_rd_id_   = n.id;
          host_rd_beat_ = 0;
        } else {
          host_rd_active_ = false;
        }
      } else {
        ++host_rd_beat_;
      }
    }
    // B channel — retire the write response.
    if (*m_axi_host_.bvalid && host_wr_rsp_ready_) {
      *m_axi_host_.bvalid = 0;
      host_b_pending_.pop();
    }
    // Accept a read burst. arready stays high (so the master's handshake
    // always completes the cycle it issues — no ready-toggle race); a request
    // arriving while one is in flight is queued, never dropped.
    if (*m_axi_host_.arvalid && *m_axi_host_.arready) {
      if (!host_rd_active_) {
        host_rd_active_ = true;
        host_rd_addr_   = uint64_t(*m_axi_host_.araddr);
        host_rd_len_    = *m_axi_host_.arlen;
        host_rd_id_     = *m_axi_host_.arid;
        host_rd_beat_   = 0;
      } else {
        host_rd_pending_.push({uint64_t(*m_axi_host_.araddr),
                               uint32_t(*m_axi_host_.arlen),
                               uint32_t(*m_axi_host_.arid)});
      }
    }
    // Present the next read beat.
    if (host_rd_active_ && !*m_axi_host_.rvalid) {
      uint64_t a = axi_beat_addr(host_rd_addr_, host_rd_beat_);
      this->host_port_read(a, reinterpret_cast<uint8_t*>(m_axi_host_.rdata->data()));
      *m_axi_host_.rvalid = 1;
      *m_axi_host_.rid    = host_rd_id_;
      *m_axi_host_.rresp  = 0;
      *m_axi_host_.rlast  = (host_rd_beat_ >= host_rd_len_);
    }
    // Write channels: the k-th AW pairs with the k-th W burst, and either may
    // arrive first (awready/wready stay high), so both sides queue. A write
    // lands in host memory once its pair is complete, in AW order.
    if (*m_axi_host_.awvalid && *m_axi_host_.awready) {
      host_aw_pending_.push({uint64_t(*m_axi_host_.awaddr), uint32_t(*m_axi_host_.awid)});
    }
    if (*m_axi_host_.wvalid && *m_axi_host_.wready) {
      w_beat_t beat;
      beat.addr   = 0;
      beat.byteen = uint64_t(*m_axi_host_.wstrb);
      std::memcpy(beat.data.data(), m_axi_host_.wdata->data(),
                  VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
      host_w_staged_.emplace_back(beat);
      if (*m_axi_host_.wlast) {
        host_w_bursts_.push(std::move(host_w_staged_));
        host_w_staged_.clear();
      }
    }
    while (!host_aw_pending_.empty() && !host_w_bursts_.empty()) {
      auto aw = host_aw_pending_.front();
      auto& beats = host_w_bursts_.front();
      for (size_t k = 0; k < beats.size(); ++k) {
        this->host_port_write(axi_beat_addr(aw.addr, uint32_t(k)), beats[k]);
      }
      host_b_pending_.push(aw.tag);
      host_aw_pending_.pop();
      host_w_bursts_.pop();
    }
    // Present the write response.
    if (!host_b_pending_.empty() && !*m_axi_host_.bvalid) {
      *m_axi_host_.bvalid = 1;
      *m_axi_host_.bid    = host_b_pending_.front();
      *m_axi_host_.bresp  = 0;
    }
  }

  void axi_mem_bus_eval(bool clk) {
    if (!clk) {
      for (int b = 0; b < AXI_SLAVE_PORTS; ++b) {
        m_axi_states_[b].read_rsp_ready = *m_axi_mem_[b].rready;
        m_axi_states_[b].write_rsp_ready = *m_axi_mem_[b].bready;
      }
      return;
    }

    for (int b = 0; b < AXI_SLAVE_PORTS; ++b) {
      // handle read responses
      if (*m_axi_mem_[b].rvalid && m_axi_states_[b].read_rsp_ready) {
        *m_axi_mem_[b].rvalid = 0;
      }
      if (!*m_axi_mem_[b].rvalid && !rsp_stall()) {
        auto mem_rsp_it = pending_mem_reqs_[b].end();
        if (rsp_reorder_seed() != 0) {
          mem_rsp_it = pick_response(pending_mem_reqs_[b], false);
        } else if (!pending_mem_reqs_[b].empty()
                && (*pending_mem_reqs_[b].begin())->ready
                && !(*pending_mem_reqs_[b].begin())->write) {
          mem_rsp_it = pending_mem_reqs_[b].begin();
        }
        if (mem_rsp_it != pending_mem_reqs_[b].end()) {
          auto mem_rsp = *mem_rsp_it;
          *m_axi_mem_[b].rvalid = 1;
          *m_axi_mem_[b].rid    = mem_rsp->tag;
          *m_axi_mem_[b].rresp  = 0;
          *m_axi_mem_[b].rlast  = mem_rsp->last;
          memcpy(m_axi_mem_[b].rdata->data(), mem_rsp->data.data(), VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
          pending_mem_reqs_[b].erase(mem_rsp_it);
          delete mem_rsp;
        }
      }

      // handle write responses
      if (*m_axi_mem_[b].bvalid && m_axi_states_[b].write_rsp_ready) {
        *m_axi_mem_[b].bvalid = 0;
      }
      if (!*m_axi_mem_[b].bvalid) {
        auto mem_rsp_it = pending_mem_reqs_[b].end();
        if (rsp_reorder_seed() != 0) {
          mem_rsp_it = pick_response(pending_mem_reqs_[b], true);
        } else if (!pending_mem_reqs_[b].empty()
                && (*pending_mem_reqs_[b].begin())->ready
                && (*pending_mem_reqs_[b].begin())->write) {
          mem_rsp_it = pending_mem_reqs_[b].begin();
        }
        if (mem_rsp_it != pending_mem_reqs_[b].end()) {
          auto mem_rsp = *mem_rsp_it;
          // Commit point: the write becomes visible exactly as its B is returned.
          for (auto& beat : mem_rsp->w_beats) {
            for (int i = 0; i < VX_CFG_PLATFORM_MEMORY_DATA_SIZE; ++i) {
              if ((beat.byteen >> i) & 0x1) {
                (*ram_[b])[beat.addr + i] = beat.data[i];
              }
            }
          }
          *m_axi_mem_[b].bvalid = 1;
          *m_axi_mem_[b].bid    = mem_rsp->tag;
          *m_axi_mem_[b].bresp  = 0;
          pending_mem_reqs_[b].erase(mem_rsp_it);
          delete mem_rsp;
        }
      }

      // handle read requests — an AXI burst expands into arlen+1 per-beat
      // responses (one cache line each, INCR addressing).
      if (*m_axi_mem_[b].arvalid && *m_axi_mem_[b].arready) {
        uint32_t len  = *m_axi_mem_[b].arlen;     // beats - 1
        uint64_t base = uint64_t(*m_axi_mem_[b].araddr);
        check_port_range(b, "read", base, len);
        for (uint32_t beat = 0; beat <= len; ++beat) {
          auto mem_req = new mem_req_t();
          mem_req->tag   = *m_axi_mem_[b].arid;
          mem_req->addr  = axi_beat_addr(base, beat);
          ram_[b]->read(mem_req->data.data(), mem_req->addr, VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
          mem_req->write = false;
          mem_req->ready = false;
          mem_req->last  = (beat == len);
          pending_mem_reqs_[b].emplace_back(mem_req);
          dram_queues_[b].push(mem_req);
        }
      }

      // Write channels. AXI4 lets AW run ahead of its data and data run ahead
      // of its address; the k-th AW pairs with the k-th W burst, so both sides
      // queue and a write issues once its pair is complete.
      auto& st = m_axi_states_[b];
      if (*m_axi_mem_[b].awvalid && *m_axi_mem_[b].awready) {
        check_port_range(b, "write", uint64_t(*m_axi_mem_[b].awaddr), *m_axi_mem_[b].awlen);
        st.aw_pending.push({uint64_t(*m_axi_mem_[b].awaddr), uint32_t(*m_axi_mem_[b].awid)});
      }

      // The beat is accepted but NOT yet visible in memory: AXI makes a write
      // observable only once its B response is returned, and a read to the
      // same address issued before that may legally return either value.
      // Holding the payload here is what lets a master's own store->fill
      // ordering bug appear in simulation instead of only on hardware.
      if (*m_axi_mem_[b].wvalid && *m_axi_mem_[b].wready) {
        w_beat_t beat;
        beat.addr   = 0;
        beat.byteen = uint64_t(*m_axi_mem_[b].wstrb);
        std::memcpy(beat.data.data(), m_axi_mem_[b].wdata->data(),
                    VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
        st.w_staged.emplace_back(beat);
        if (*m_axi_mem_[b].wlast) {
          st.w_bursts.push(std::move(st.w_staged));
          st.w_staged.clear();
        }
      }

      // One cache line per W beat (INCR addressing); the burst queues a single
      // B response.
      while (!st.aw_pending.empty() && !st.w_bursts.empty()) {
        auto aw = st.aw_pending.front();
        auto mem_req = new mem_req_t();
        mem_req->tag   = aw.tag;
        mem_req->addr  = aw.addr;
        mem_req->write = true;
        mem_req->ready = false;
        mem_req->last  = true;
        mem_req->w_beats = std::move(st.w_bursts.front());
        for (size_t i = 0; i < mem_req->w_beats.size(); ++i) {
          mem_req->w_beats[i].addr = axi_beat_addr(aw.addr, uint32_t(i));
        }
        st.aw_pending.pop();
        st.w_bursts.pop();
        pending_mem_reqs_[b].emplace_back(mem_req);
        dram_queues_[b].push(mem_req);
      }
    }
  }

#ifdef XRTSIM_MEM_BANK
  // XRTSIM_MEM_BANK: each device port is Foldsim's memory endpoint, cycle for
  // cycle: the shell's DRAM bank model behind an AXI4 port with INCR bursts
  // (DramBankAxi with `bursts`, foldsim_mem SPEC 0), configured as the Foldsim
  // runtime writes the endpoint's registers. Timing is the model's; data is
  // kept here: a W beat lands at its handshake, a read's beats are read as R
  // carries them, in each id's order (foldsim_mem hands an answered read the
  // id's oldest read's data).
  static DramBankAxi::Config bank_config() {
    auto dram = DramSim::platform_config();
    DramBankAxi::Config c;
    const char *refresh = getenv("VORTEX_DRAM_REFRESH");
    c.model = DramBankModel::Config::make(dram.type, dram.data_rate, dram.block_size,
                                          DramBankModel::Config::parse_refresh(refresh ? refresh : ""));
    c.core_clock = dram.core_clock;
    c.data_rate = dram.data_rate;
    c.latency = dram.latency;
    c.queue = dram.queue_size;
    c.read_slots = 32;
    c.write_slots = 16;
    c.bursts = true;
    c.beat = VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
#if VX_CFG_PLATFORM_MEMORY_INTERLEAVE == 1
    c.ch_shift = log2ceil(AFU_MEM_PORTS);
#else
    c.ch_shift = 0;
#endif
    return c;
  }

  struct bank_port_t {
    std::unique_ptr<DramBankAxi> mem;
    DramBankAxi::Inputs in;
    std::deque<std::pair<uint64_t, uint32_t>> aw;                 // AW bursts: address, beats left
    std::map<uint32_t, std::deque<std::pair<uint64_t, bool>>> rd; // per id: beat address, last
  };
  bank_port_t bank_[AFU_MEM_PORTS];

  void bank_reset() {
    for (int b = 0; b < AFU_MEM_PORTS; ++b) {
      bank_[b].mem = std::make_unique<DramBankAxi>(bank_config());
      bank_[b].in = DramBankAxi::Inputs();
      bank_[b].aw.clear();
      bank_[b].rd.clear();
    }
    this->bank_drive();
  }

  void bank_sample() {
    for (int b = 0; b < AFU_MEM_PORTS; ++b) {
      auto &p = bank_[b];
      auto &mem = *p.mem;
      auto &in = p.in;
      auto &m = m_axi_mem_[b];
      in.ar_valid = *m.arvalid;
      in.ar_id = *m.arid;
      in.ar_addr = uint64_t(*m.araddr);
      in.ar_len = *m.arlen;
      in.aw_valid = *m.awvalid;
      in.aw_id = *m.awid;
      in.aw_addr = uint64_t(*m.awaddr);
      in.aw_len = *m.awlen;
      in.w_valid = *m.wvalid;
      in.w_last = *m.wlast;
      in.r_ready = *m.rready;
      in.b_ready = *m.bready;
      if (in.aw_valid && mem.aw_ready()) {
        check_port_range(b, "write", in.aw_addr, in.aw_len);
        p.aw.push_back({in.aw_addr, in.aw_len + 1});
      }
      if (in.w_valid && mem.w_ready()) {
        assert(!p.aw.empty());
        auto &aw = p.aw.front();
        uint64_t addr = aw.first;
        auto data = reinterpret_cast<const uint8_t *>(m.wdata->data());
        uint64_t strb = uint64_t(*m.wstrb);
        for (int i = 0; i < VX_CFG_PLATFORM_MEMORY_DATA_SIZE; ++i) {
          if ((strb >> i) & 0x1) {
            (*ram_[b])[addr + i] = data[i];
          }
        }
        aw.first += VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
        if (--aw.second == 0) {
          p.aw.pop_front();
        }
      }
      if (in.ar_valid && mem.ar_ready()) {
        check_port_range(b, "read", in.ar_addr, in.ar_len);
        auto &q = p.rd[in.ar_id];
        for (uint32_t k = 0; k <= in.ar_len; ++k) {
          q.push_back({axi_beat_addr(in.ar_addr, k), k == in.ar_len});
        }
      }
      if (mem.r_valid() && in.r_ready) {
        auto &q = p.rd[mem.r_id()];
        assert(!q.empty());
        q.pop_front();
      }
    }
  }

  void bank_step() {
    for (int b = 0; b < AFU_MEM_PORTS; ++b) {
      bank_[b].mem->step(bank_[b].in);
      if (bank_[b].mem->error()) {
        fprintf(stderr, "[xrtsim] memory port %d: transaction the bank model does not take\n", b);
        std::abort();
      }
    }
    this->bank_drive();
  }

  void bank_drive() {
    for (int b = 0; b < AFU_MEM_PORTS; ++b) {
      auto &p = bank_[b];
      auto &mem = *p.mem;
      auto &m = m_axi_mem_[b];
      *m.arready = mem.ar_ready();
      *m.awready = mem.aw_ready();
      *m.wready = mem.w_ready();
      *m.rvalid = mem.r_valid();
      *m.rresp = 0;
      if (mem.r_valid()) {
        auto &q = p.rd[mem.r_id()];
        assert(!q.empty());
        *m.rid = mem.r_id();
        *m.rlast = q.front().second;
        ram_[b]->read(m.rdata->data(), q.front().first, VX_CFG_PLATFORM_MEMORY_DATA_SIZE);
      }
      *m.bvalid = mem.b_valid();
      *m.bresp = 0;
      if (mem.b_valid()) {
        *m.bid = mem.b_id();
      }
    }
  }
#endif

  // One accepted write beat, held until the burst's B response retires it.
  typedef struct {
    std::array<uint8_t, VX_CFG_PLATFORM_MEMORY_DATA_SIZE> data;
    uint64_t addr;
    uint64_t byteen;
  } w_beat_t;

  typedef struct {
    uint64_t addr;
    uint32_t tag;
  } aw_req_t;

  typedef struct {
    bool     read_rsp_ready;
    bool     write_rsp_ready;
    std::queue<aw_req_t> aw_pending;            // accepted AWs awaiting their data
    std::vector<w_beat_t> w_staged;             // beats of the burst in progress
    std::queue<std::vector<w_beat_t>> w_bursts; // whole bursts awaiting their AW
  } m_axi_state_t;

  typedef struct {
    std::array<uint8_t, VX_CFG_PLATFORM_MEMORY_DATA_SIZE> data;
    uint32_t tag;
    uint64_t addr;
    bool write;
    bool ready;
    bool last;     // last beat of its burst — drives rlast
    std::vector<w_beat_t> w_beats;  // writes: payload, applied when B retires
  } mem_req_t;

  // Whether read/write responses may complete out of request order, and the
  // seed that makes a reordering run reproducible.
  //
  // AXI4 orders responses only within an ID; across IDs a slave may return them
  // in any order, and real memory systems do. This model returned them strictly
  // in request order, so no simulation here has ever exercised out-of-order
  // completion -- a device-side path that assumes it passes every test and
  // fails only on hardware. Off by default so existing runs are unchanged.
  static uint32_t rsp_reorder_seed() {
    static const uint32_t value = [] {
      const char *env = getenv("VX_MEM_RSP_REORDER");
      return env != nullptr ? uint32_t(strtoul(env, nullptr, 0)) : 0u;
    }();
    return value;
  }

  uint32_t next_rand() {
    rsp_rng_ = rsp_rng_ * 1103515245u + 12345u;
    return rsp_rng_ >> 16;
  }

  // Reordering needs responses to accumulate before there is anything to
  // reorder. Draining one the cycle it becomes ready leaves a choice of one,
  // which is how the first version of this knob reordered exactly nothing.
  // Randomly withholding the response channel builds up a pool and jitters
  // latency the way a real controller does.
  // Fraction of cycles the response channel is withheld, in eighths. Deeper
  // pools mean more candidates to choose between and so more reordering;
  // VX_MEM_RSP_STALL tunes it because how much depth is needed to expose a
  // given race is not knowable in advance.
  static uint32_t rsp_stall_eighths() {
    static const uint32_t value = [] {
      const char *env = getenv("VX_MEM_RSP_STALL");
      return env != nullptr ? uint32_t(strtoul(env, nullptr, 0)) : 4u;
    }();
    return value > 7 ? 7u : value;
  }

  bool rsp_stall() {
    return (rsp_reorder_seed() != 0) && ((next_rand() & 7) < rsp_stall_eighths());
  }

  // The oldest still-pending response of each ID, in the requested direction.
  // Only these may complete: anything behind an entry of the same ID would
  // violate the per-ID ordering AXI does require, and returning it would make
  // the model illegal rather than merely adversarial.
  std::list<mem_req_t*>::iterator pick_response(std::list<mem_req_t*>& reqs, bool write) {
    std::unordered_set<uint32_t> seen;
    std::vector<std::list<mem_req_t*>::iterator> eligible;
    for (auto it = reqs.begin(); it != reqs.end(); ++it) {
      if ((*it)->write != write) {
        continue;
      }
      if (!seen.insert((*it)->tag).second) {
        continue; // an older response with this ID has not gone out yet
      }
      if ((*it)->ready) {
        eligible.push_back(it);
      }
    }
    if (eligible.empty()) {
      return reqs.end();
    }
    const size_t pick = next_rand() % eligible.size();
    // A run that passes proves nothing unless the model actually reordered
    // anything. Count the responses returned ahead of an older ready one so a
    // green result can be told apart from a knob that silently did nothing.
    if (pick != 0) {
      ++rsp_reordered_;
    }
    return eligible[pick];
  }

  // AXI id ports: Verilator sizes them by width (CData to 8 bits, SData to 16,
  // IData to 32), so a matched-topology run at the Foldsim flow's id width (7
  // at one port) needs the narrower pointer type.
#ifndef PLATFORM_MEMORY_ID_WIDTH
#define PLATFORM_MEMORY_ID_WIDTH 32
#endif
  typedef std::conditional_t<(PLATFORM_MEMORY_ID_WIDTH <= 8), CData,
                             std::conditional_t<(PLATFORM_MEMORY_ID_WIDTH <= 16), SData, IData>>
      Vl_m_id_t;

  typedef struct {
    CData* awvalid;
    CData* awready;
    QData* awaddr;
    Vl_m_id_t *awid;
    CData* awlen;
    CData* wvalid;
    CData* wready;
    Vl_m_data_t* wdata;
    QData* wstrb;
    CData* wlast;
    CData* arvalid;
    CData* arready;
    QData* araddr;
    Vl_m_id_t *arid;
    CData* arlen;
    CData* rvalid;
    CData* rready;
    Vl_m_data_t* rdata;
    CData* rlast;
    Vl_m_id_t *rid;
    CData* rresp;
    CData* bvalid;
    CData* bready;
    CData* bresp;
    Vl_m_id_t *bid;
  } m_axi_mem_t;

  Device *device_;
  RAM* ram_[AXI_SLAVE_PORTS];
  RAM* host_ram_;
  MemoryAllocator* host_alloc_;
  DramSim dram_sim_;
  uint64_t mem_bank_size_;

  std::future<void> future_;
  bool stop_;

  std::mutex mutex_;
  // Count of host threads waiting on / holding mutex_. The free-running sim
  // ticker backs off whenever this is non-zero so host MMIO/mem ops are never
  // starved by the background ticker.
  std::atomic<int> host_waiters_{0};

  // RAII guard for every host-side entry point: registers intent (so the
  // ticker yields) before acquiring mutex_, and clears it after releasing.
  struct HostLock {
    Impl& impl_;
    explicit HostLock(Impl& impl) : impl_(impl) {
      impl_.host_waiters_.fetch_add(1, std::memory_order_acquire);
      impl_.mutex_.lock();
    }
    ~HostLock() {
      impl_.mutex_.unlock();
      impl_.host_waiters_.fetch_sub(1, std::memory_order_release);
    }
  };

  std::list<mem_req_t*> pending_mem_reqs_[AXI_SLAVE_PORTS];
  uint32_t rsp_rng_ = rsp_reorder_seed();
  uint64_t rsp_reordered_ = 0;

  m_axi_mem_t m_axi_mem_[AXI_SLAVE_PORTS];

  MemoryAllocator* mem_alloc_[AFU_MEM_PORTS];

  m_axi_state_t m_axi_states_[AXI_SLAVE_PORTS];

  std::queue<mem_req_t*> dram_queues_[AXI_SLAVE_PORTS];

  // m_axi_host AXI slave port + burst state.
  m_axi_mem_t m_axi_host_;
  bool     host_rd_active_;
  uint64_t host_rd_addr_;
  uint32_t host_rd_len_;
  uint32_t host_rd_beat_;
  uint32_t host_rd_id_;
  bool     host_rd_rsp_ready_;
  std::queue<aw_req_t> host_aw_pending_;
  std::vector<w_beat_t> host_w_staged_;
  std::queue<std::vector<w_beat_t>> host_w_bursts_;
  std::queue<uint32_t> host_b_pending_;
  bool     host_wr_rsp_ready_;

  // Reads accepted while one is already in flight. Several CP masters
  // (fetch / completion / DMA) share m_axi_host through VX_cp_axi_xbar and can
  // issue back-to-back AR bursts; this one-at-a-time slave model must queue the
  // extra requests rather than drop them (dropping one left that master
  // waiting on a response that never arrived — a permanent hang).
  struct HostRd { uint64_t addr; uint32_t len; uint32_t id; };
  std::queue<HostRd> host_rd_pending_;

#ifdef AFU_DISPLAY
  int       pixel_div_ = 2;
  uint64_t  vid_half_  = 0;
  bool      vid_level_ = false;
  VideoSink video_sink_;
#else
  static constexpr int pixel_div_ = 1;
#endif

#ifdef VCD_OUTPUT
  VerilatedVcdC* tfp_;
#endif
#ifdef SAIF_OUTPUT
  VerilatedSaifC* sfp_;
#endif
};

///////////////////////////////////////////////////////////////////////////////

xrt_sim::xrt_sim()
  : impl_(new Impl())
{}

xrt_sim::~xrt_sim() {
  delete impl_;
}

int xrt_sim::init() {
  return impl_->init();
}

int xrt_sim::mem_alloc(uint64_t size, uint32_t bank_id, uint64_t* addr) {
  return impl_->mem_alloc(size, bank_id, addr);
}

int xrt_sim::mem_free(uint32_t bank_id, uint64_t addr) {
  return impl_->mem_free(bank_id, addr);
}

int xrt_sim::mem_write(uint32_t bank_id, uint64_t addr, uint64_t size, const void* data) {
  return impl_->mem_write(bank_id, addr, size, data);
}

int xrt_sim::mem_read(uint32_t bank_id, uint64_t addr, uint64_t size, void* data) {
  return impl_->mem_read(bank_id, addr, size, data);
}

int xrt_sim::mem_copy(uint32_t bank_id_dest , uint32_t bank_id_src, uint64_t dest_addr, uint64_t src_addr, uint64_t size) {
  return impl_->mem_copy(bank_id_dest, bank_id_src, dest_addr, src_addr, size);
}

int xrt_sim::host_mem_alloc(uint64_t size, uint64_t* addr) {
  return impl_->host_mem_alloc(size, addr);
}

int xrt_sim::host_mem_free(uint64_t addr) {
  return impl_->host_mem_free(addr);
}

int xrt_sim::host_mem_write(uint64_t addr, uint64_t size, const void* value) {
  return impl_->host_mem_write(addr, size, value);
}

int xrt_sim::host_mem_read(uint64_t addr, uint64_t size, void* value) {
  return impl_->host_mem_read(addr, size, value);
}

int xrt_sim::register_write(uint32_t offset, uint32_t value) {
  return impl_->register_write(offset, value);
}

int xrt_sim::register_read(uint32_t offset, uint32_t* value) {
  return impl_->register_read(offset, value);
}

int xrt_sim::interrupt_level(uint32_t line, uint32_t* level) {
  return impl_->interrupt_level(line, level);
}