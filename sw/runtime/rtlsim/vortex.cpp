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
// rtlsim backend — a pure transport HAL (see callbacks.h). It exposes only:
//   * device lifecycle      — init() / ~vx_device()
//   * CP register channel   — cp_reg_read / cp_reg_write
//   * CP-visible host memory — host_mem_alloc / host_mem_free
//
// Device-memory allocation and caps decoding live in the common core; the
// Command Processor is the sole memory engine. rtlsim runs in-process, so
// CP-visible host memory is a plain process allocation, which the software
// CommandProcessor's host hooks dereference directly.
// ============================================================================

#include <VX_types.h>
#include <common.h>

#include <mem.h>
#include <util.h>
#include <processor.h>
#include <cmd_processor.h>
#include <display_engine.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <chrono>

using namespace vortex;

class vx_device {
public:
  vx_device()
    : ram_(0, RAM_PAGE_SIZE)
    , display_(make_display())
    , cp_(make_cp_hooks())
  {
    ram_.enable_acl(false);   // the common-core allocator owns the address map
    processor_.attach_ram(&ram_);
  }

  ~vx_device() {
    if (future_.valid()) {
      future_.wait();
    }
    for (auto& kv : host_regions_)
      free(reinterpret_cast<void*>(kv.first));
    host_regions_.clear();
  }

  int init() {
    // Virtual memory lives wholly in the common core (vx::Device owns the
    // VMManager; the CP model translates) — nothing backend-side here.
    return 0;
  }

  // ----- CP register channel -----
  // rtlsim has no hardware CP; the regfile surface is provided by a
  // functional CommandProcessor C++ model. A bounded tick burst around
  // each MMIO transaction keeps the CP responsive without a dedicated
  // simulation thread.
  int cp_reg_write(uint32_t off, uint32_t value) {
    cp_.mmio_write(off, value);
    this->tick_burst();
    return 0;
  }
  int cp_reg_read(uint32_t off, uint32_t* value) {
    this->tick_burst();
    *value = cp_.mmio_read(off);
    return 0;
  }

  // ----- CP-visible host memory (command ring + DMA staging) -----
  // A plain process allocation: cp_addr is the pointer value itself, which
  // the CP model's host hooks dereference.
  int host_mem_alloc(uint64_t size, void** host_ptr, uint64_t* cp_addr) {
    uint64_t asize = aligned_size(size, CACHE_BLOCK_SIZE);
    void* ptr = aligned_alloc(CACHE_BLOCK_SIZE, asize);
    if (ptr == nullptr)
      return -1;
    std::lock_guard<std::mutex> g(host_mu_);
    host_regions_[reinterpret_cast<uint64_t>(ptr)] = asize;
    *host_ptr = ptr;
    *cp_addr  = reinterpret_cast<uint64_t>(ptr);
    return 0;
  }

  int host_mem_free(uint64_t cp_addr) {
    {
      std::lock_guard<std::mutex> g(host_mu_);
      auto it = host_regions_.find(cp_addr);
      if (it == host_regions_.end())
        return -1;
      host_regions_.erase(it);
    }
    free(reinterpret_cast<void*>(cp_addr));
    return 0;
  }

  // Host memory is the process's own memory: always coherent.
  int host_mem_pull(uint64_t /*cp_addr*/) {
    return 0;
  }

  int host_mem_push(uint64_t /*cp_addr*/) {
    return 0;
  }

  // ----- Imported host memory -----
  // Unified memory: the device pages of the range become the host's own. A
  // kernel still running reads the page directory, so the remap waits for it;
  // the caller holds the CP still, so no other one starts meanwhile.
  int mem_import(uint64_t dev_addr, void *host_ptr, uint64_t size) {
    if (future_.valid()) {
      future_.wait();
    }
    // RAM aliases whole pages of its own size; a range the core placed on
    // another granularity cannot be imported, and the caller mirrors it.
    const uint64_t mask = ram_.page_size() - 1;
    if ((dev_addr | size | reinterpret_cast<uintptr_t>(host_ptr)) & mask) {
      return VX_ERR_NOT_SUPPORTED;
    }
    try {
      ram_.alias(dev_addr, size, static_cast<uint8_t *>(host_ptr));
    } catch (const std::exception &) {
      return -1;
    }
    return 0;
  }

  int mem_unimport(uint64_t dev_addr, uint64_t size) {
    if (future_.valid()) {
      future_.wait();
    }
    ram_.unalias(dev_addr, size);
    return 0;
  }

private:
  // The host pointer behind a cp_addr this backend handed out (cp_addr is the
  // pointer). The CP reaches only those regions as host memory, so an access
  // outside them is a runtime bug.
  void* host_ptr(uint64_t addr, std::size_t bytes) {
    std::lock_guard<std::mutex> g(host_mu_);
    auto it = host_regions_.upper_bound(addr);
    if (it != host_regions_.begin()) {
      --it;
      if (addr >= it->first && addr + bytes <= it->first + it->second)
        return reinterpret_cast<void*>(addr);
    }
    std::fprintf(stderr, "error: CP host access [0x%llx, +%zu) outside every CP-visible host region\n",
                 (unsigned long long)addr, bytes);
    std::abort();
  }

  // The CP's memory path: host regions directly, device memory through the
  // last-level cache when the CP is its client.
  void dram_read(uint64_t addr, void* dst, std::size_t bytes) {
    if (void* hp = host_region_ptr(addr)) {
      std::memcpy(dst, hp, bytes);
      return;
    }
    if (processor_.cp_llc_client()) {
      if (future_.valid()) {
        future_.wait();
      }
      processor_.cp_mem_read(addr, dst, bytes);
      return;
    }
    ram_.read(static_cast<uint8_t*>(dst), addr, bytes);
  }

  void dram_write(uint64_t addr, const void* src, std::size_t bytes) {
    if (void* hp = host_region_ptr(addr)) {
      std::memcpy(hp, src, bytes);
      return;
    }
    if (processor_.cp_llc_client()) {
      if (future_.valid()) {
        future_.wait();
      }
      processor_.cp_mem_write(addr, src, bytes, false);
      return;
    }
    ram_.write(static_cast<const uint8_t*>(src), addr, bytes);
  }

  // One pixel clock per CP cycle: the scanout advances only in the tick
  // bursts run around each MMIO access.
  void tick_burst() {
    for (int i = 0; i < 256 && cp_.busy(); ++i) {
      cp_.tick();
      if (display_) {
        display_->tick();
      }
    }
  }

  // Device memory is not safe to touch while a kernel runs on the sim
  // thread. The CP never does; the scanout can, so it waits for the kernel.
  std::unique_ptr<DisplayEngine> make_display() {
  #if VX_CFG_DISPLAY_ENABLED
    DisplayEngine::Hooks h;
    h.dram_read = [this](uint64_t addr, void* dst, std::size_t bytes) {
      if (future_.valid()) {
        future_.wait();
      }
      this->dram_read(addr, dst, bytes);
    };
    h.dram_write = [this](uint64_t addr, const void* src, std::size_t bytes) {
      if (future_.valid()) {
        future_.wait();
      }
      this->dram_write(addr, src, bytes);
    };
    h.cp_cycle = [this]() { return cp_.cycle(); };
    return std::make_unique<DisplayEngine>(h);
  #else
    return nullptr;
  #endif
  }

  vortex::CommandProcessor::Hooks make_cp_hooks() {
    vortex::CommandProcessor::Hooks h;
    h.host_read = [this](uint64_t addr, void* dst, std::size_t bytes) {
      std::memcpy(dst, this->host_ptr(addr, bytes), bytes);
    };
    h.host_write = [this](uint64_t addr, const void* src, std::size_t bytes) {
      std::memcpy(this->host_ptr(addr, bytes), src, bytes);
    };
    h.dram_read = [this](uint64_t addr, void* dst, std::size_t bytes) {
      this->dram_read(addr, dst, bytes);
    };
    h.dram_write = [this](uint64_t addr, const void* src, std::size_t bytes) {
      this->dram_write(addr, src, bytes);
    };
    if (processor_.cp_llc_client()) {
      // The CP DMA is a client of the last-level cache: transfers stay
      // coherent with it, and those of at least half its size write around it.
      h.dma_write = [this](uint64_t addr, const void* src, std::size_t bytes, bool no_alloc) {
        if (future_.valid()) {
          future_.wait();
        }
        processor_.cp_mem_write(addr, src, bytes, no_alloc);
      };
      h.dma_llc_client = true;
      h.dma_no_alloc_min = processor_.cp_llc_size() / 2;
      if (const char* v = std::getenv("VORTEX_CP_NO_ALLOC_MIN")) {
        h.dma_no_alloc_min = std::strtoull(v, nullptr, 0);
      }
    }
    h.vortex_dcr_write = [this](uint32_t addr, uint32_t value) {
      if (display_ && DisplayEngine::owns(addr)) {
        display_->dcr_write(addr, value);
        return;
      }
      // Wait for any background processor_.run() to finish so dcr_write
      // does not race the Verilator state.
      if (future_.valid()) {
        future_.wait();
      }
      processor_.dcr_write(addr, value);
    };
    h.vortex_dcr_read = [this](uint32_t addr, uint32_t tag) -> uint32_t {
      if (display_ && DisplayEngine::owns(addr)) {
        return display_->dcr_read(addr);
      }
      // Wait for any background processor_.run() to finish so dcr_read
      // does not race the Verilator state.
      if (future_.valid()) future_.wait();
      uint32_t v = 0;
      processor_.dcr_read(addr, tag, &v);
      return v;
    };
    h.vortex_start = [this]() {
      future_ = std::async(std::launch::async, [&] { processor_.run(); });
    };
    h.vortex_busy = [this]() -> bool {
      if (!future_.valid()) {
        return false;
      }
      return future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    };
    // The future is pending from vortex_start until processor_.run()
    // returns, which can be before the CP's next tick.
    h.busy_from_start = true;
    h.display = (display_ != nullptr);
    h.vortex_drain = [this]() {
      if (future_.valid()) future_.wait();
      processor_.drain();
    };
#ifdef VX_CFG_VM_ENABLE
    // The device MMU control surface answers the fault-report DCRs.
    h.mmu_fault_report = true;
#endif
    return h;
  }

  RAM                 ram_;
  Processor           processor_;
  std::future<void>   future_;
  std::unique_ptr<DisplayEngine> display_;
  vortex::CommandProcessor cp_;
  std::mutex          host_mu_;
  std::map<uint64_t, uint64_t> host_regions_;   // base -> size
};

#include <callbacks.inc>
