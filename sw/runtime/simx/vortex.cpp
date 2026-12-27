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
// simx backend — a pure transport HAL (see callbacks.h). It exposes only:
//   * device lifecycle      — init() / ~vx_device()
//   * CP register channel   — cp_reg_read / cp_reg_write
//   * CP-visible host memory — host_mem_alloc / host_mem_free
//
// Device-memory allocation and caps decoding live in the common core; the
// Command Processor is the sole memory engine. simx runs in-process, so
// CP-visible host memory is a plain process allocation, which the software
// CommandProcessor's host hooks dereference directly.
// ============================================================================

#include <VX_types.h>
#include <common.h>

#include <constants.h>
#include <mem.h>
#include <processor.h>
#include <util.h>
#include <cmd_processor.h>
#include <display_engine.h>
#include <launch_ckpt.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <stdint.h>
#include <stdlib.h>
#include <utility>
#include <vector>

using namespace vortex;

class vx_device;

namespace {
// The open devices, for the exit hook: a process can exit with a launch still
// running on the simulation thread (a host that stopped waiting on a hung or
// slow kernel, then exited), its device still held by the unretired command.
// Exit then destroys the simulator's static state under that thread. The hook
// runs before that destruction and ends each running launch, as a driver tears
// down a dying process's context.
std::mutex g_open_mu;
std::vector<vx_device *> g_open;
void end_running_launches();
} // namespace

class vx_device {
public:
  vx_device()
      : ram_(0, VX_VM_PAGE_SIZE),
        processor_(),
        display_(make_display()),
        cp_(make_cp_hooks()) {
    ram_.enable_acl(false);   // the common-core allocator owns the address map
    processor_.attach_ram(&ram_);
    // Registered after the processor built the simulator's static state, so
    // the hook runs before that state is destroyed at exit.
    static std::once_flag s_hook;
    std::call_once(s_hook, []() { std::atexit(end_running_launches); });
    std::lock_guard<std::mutex> g(g_open_mu);
    g_open.push_back(this);
  }

  ~vx_device() {
    {
      std::lock_guard<std::mutex> g(g_open_mu);
      g_open.erase(std::remove(g_open.begin(), g_open.end(), this), g_open.end());
    }
    // A host can release a device with its launch still running: one that
    // stopped waiting on a hung kernel (the CP poll timeout) and carries on.
    // Nothing can read that launch's results any more, so closing the device
    // ends it, as a driver tears down a context it destroys, instead of
    // waiting for a kernel that may never finish.
    this->end_running_launch("close");
    for (auto& kv : host_regions_)
      free(reinterpret_cast<void*>(kv.first));
    host_regions_.clear();
  }

  // At close or exit: end a launch still running on the simulation thread
  // and join it. A launch that already ended is only joined.
  void end_running_launch(const char *when) {
    if (!future_.valid()) {
      return;
    }
    if (future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      std::fprintf(stderr, "[VXDRV] %s: ending a launch still running\n", when);
      processor_.shutdown();
    }
    future_.wait();
  }

  int init() {
    // Virtual memory lives wholly in the common core (vx::Device owns the
    // VMManager; the CP model translates) — nothing backend-side here.
    return 0;
  }

  // ----- CP register channel -----
  // The regfile surface is provided by a functional CommandProcessor model.
  // A bounded tick burst around each MMIO transaction keeps the CP responsive
  // without a dedicated simulation thread.
  int cp_reg_write(uint32_t off, uint32_t value) {
    cp_.mmio_write(off, value);
    this->tick_burst();
    return 0;
  }
  int cp_reg_read(uint32_t off, uint32_t* value) {
    this->tick_burst();
    // Still busy after a full burst only when the CP is blocked on a kernel
    // running on the async sim thread; park the host's MMIO poll on the
    // future (bounded) instead of spinning a full core. Completion unblocks
    // immediately, and a ready future returns without waiting, so DMA-only
    // polling is never throttled. The bound only sets how often the host
    // wakes while the kernel runs, and each wake takes a CPU from the SimX
    // workers (SIMX_MT): with a worker on every CPU it preempts one, and the
    // others wait for it at the next cycle barrier.
    if (cp_.busy() && future_.valid()) {
      (void)future_.wait_for(std::chrono::milliseconds(1));
    }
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

  // Device memory, through the last-level cache when the CP is its client.
  // Host memory has its own path (host_read/host_write).
  void dram_read(uint64_t addr, void* dst, std::size_t bytes) {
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
      // Wait for any background processor_.run() to finish before writing DCR.
      if (future_.valid()) {
        future_.wait();
      }
      if (auto* ck = LaunchCkpt::saver()) ck->on_dcr_write(addr, value);   // SIMX_CKPT
      processor_.dcr_write(addr, value);
    };
    h.vortex_dcr_read = [this](uint32_t addr, uint32_t tag) -> uint32_t {
      if (display_ && DisplayEngine::owns(addr)) {
        return display_->dcr_read(addr);
      }
      // Wait for any background processor_.run() to finish before reading DCR.
      if (future_.valid()) future_.wait();
      uint32_t v = 0;
      processor_.dcr_read(addr, tag, &v);
      return v;
    };
    h.vortex_start = [this]() {
      if (auto* ck = LaunchCkpt::saver()) {   // SIMX_CKPT
        if (ck->next_saved()) {
          // write every cache level back to RAM (a system-scope flush), so the
          // saved pages hold what the launch will read
          if (future_.valid()) future_.wait();
          uint32_t v = 0;
          processor_.dcr_write(VX_DCR_BASE_CACHE_FLUSH, VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
          processor_.dcr_read(VX_DCR_BASE_CACHE_FLUSH, 0, &v);
        }
        ck->on_launch(ram_);
      }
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
    // ProcessorImpl decodes the MMU fault-report DCRs.
    h.mmu_fault_report = true;
    return h;
  }

  RAM ram_;
  Processor processor_;
  std::future<void> future_;
  std::unique_ptr<DisplayEngine> display_;
  vortex::CommandProcessor cp_;
  std::mutex host_mu_;
  std::map<uint64_t, uint64_t> host_regions_;   // base -> size
};

namespace {
void end_running_launches() {
  std::lock_guard<std::mutex> g(g_open_mu);
  for (auto *dev : g_open) {
    dev->end_running_launch("exit");
  }
}
} // namespace

#include <callbacks.inc>
