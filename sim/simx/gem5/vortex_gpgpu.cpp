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

#include "vortex_gpgpu.h"

#include "constants.h"
#include "dev_mem.h"
#include "processor.h"
#include <cmd_processor.h>
#include <display_engine.h>
#include <mem.h>
#include <util.h>
#include <VX_config.h>
#include <VX_types.h>

#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>

using namespace vortex;

// Matches GLOBAL_MEM_SIZE from the host runtime for vram_{read,write} bounds checks.
// Inlined to avoid pulling in the full runtime ABI.
#if (VX_CFG_XLEN == 64)
static constexpr uint64_t GEM5_GLOBAL_MEM_SIZE = 0x200000000ull;  // 8 GB
#else
static constexpr uint64_t GEM5_GLOBAL_MEM_SIZE = 0x100000000ull;  // 4 GB
#endif

namespace {

// Gem5Device — owns the Vortex Processor + RAM + CommandProcessor, and the
// display engine beside the CP when the device has one. The CP's hooks call
// back into proc_/dev_mem_, and the SimObject drives cp_tick / vortex_tick on
// independent gem5 events.
class Gem5Device {
public:
    Gem5Device()
        : ram_(0, VX_VM_PAGE_SIZE),
          proc_(std::make_unique<Processor>()),
          dev_mem_(std::make_unique<vortex_gem5::InProcessDevMem>(ram_)),
          display_(make_display()),
          cp_(make_cp_hooks()) {
        proc_->attach_ram(&ram_);
    }

    ~Gem5Device() = default;

    // ---------------- Standalone kernel preload -------------------------
    // Primes the KMU DCRs for a 1×1×1 CTA and loads the ELF/bin/hex into VRAM.
    // vortex_tick then drives execution to completion (ProcessorImpl::cycle
    // does lazy init and calls kmu_->start() on first tick).
    // The CP-driven path never calls this — kernels land via mem_upload
    // and KMU programming goes through CMD_DCR_*.
    bool load_kernel(const std::string& path) {
        const uint64_t startup_addr = 0x80000000;  // flat-image (vxbin/bin/hex) load address; the ELF path uses img.entry
        proc_->dcr_write(VX_DCR_KMU_STARTUP_ADDR0, startup_addr & 0xffffffff);
    #if (VX_CFG_XLEN == 64)
        proc_->dcr_write(VX_DCR_KMU_STARTUP_ADDR1, startup_addr >> 32);
    #endif
        proc_->dcr_write(VX_DCR_KMU_STARTUP_ARG0, 0);
        proc_->dcr_write(VX_DCR_KMU_STARTUP_ARG1, 0);
        proc_->dcr_write(VX_DCR_KMU_GRID_DIM_X,   1);
        proc_->dcr_write(VX_DCR_KMU_GRID_DIM_Y,   1);
        proc_->dcr_write(VX_DCR_KMU_GRID_DIM_Z,   1);
        proc_->dcr_write(VX_DCR_KMU_BLOCK_DIM_X,  1);
        proc_->dcr_write(VX_DCR_KMU_BLOCK_DIM_Y,  1);
        proc_->dcr_write(VX_DCR_KMU_BLOCK_DIM_Z,  1);
        proc_->dcr_write(VX_DCR_KMU_LMEM_SIZE,    0);
        proc_->dcr_write(VX_DCR_KMU_BLOCK_SIZE,   1);
        proc_->dcr_write(VX_DCR_KMU_WARP_STEP_X,  VX_CFG_NUM_THREADS);
        proc_->dcr_write(VX_DCR_KMU_WARP_STEP_Y,  0);
        proc_->dcr_write(VX_DCR_KMU_WARP_STEP_Z,  0);

        std::string ext(fileExtension(path.c_str()));
        if (ext == "vxbin") {
          const uint64_t tls = ram_.loadVxImage(path.c_str(), uint64_t(VX_CFG_NUM_CLUSTERS) * VX_CFG_NUM_CORES * VX_CFG_NUM_WARPS * VX_CFG_NUM_THREADS, VX_CFG_NUM_THREADS);
          proc_->dcr_write(VX_DCR_BASE_TLS_LO, uint32_t(tls));
          proc_->dcr_write(VX_DCR_BASE_TLS_HI, uint32_t(tls >> 32));
        } else if (ext == "bin") {
            ram_.loadBinImage(path.c_str(), startup_addr);
        } else if (ext == "hex") {
            ram_.loadHexImage(path.c_str());
        } else {
            std::cerr << "vortex_gem5: unsupported kernel extension '" << ext
                      << "' (need .vxbin, .bin, or .hex)" << std::endl;
            return false;
        }
        // Mark device running; the SimObject advances vortexTickEvent_
        // until cycle() reports done (hosted launches use vortex_start instead).
        vortex_running_ = true;
        return true;
    }

    // ---------------- VRAM direct access --------------------------------
    void vram_write(uint64_t addr, const uint8_t* src, uint32_t size) {
        if (addr + size > GEM5_GLOBAL_MEM_SIZE) {
        #ifndef NDEBUG
            std::cerr << "vortex_gem5: vram_write overflow addr=0x"
                      << std::hex << addr << " size=" << std::dec << size
                      << std::endl;
        #endif
            return;
        }
        dev_mem_->write(addr, src, size);
    }
    void vram_read(uint64_t addr, uint8_t* dst, uint32_t size) {
        if (addr + size > GEM5_GLOBAL_MEM_SIZE) {
        #ifndef NDEBUG
            std::cerr << "vortex_gem5: vram_read overflow addr=0x"
                      << std::hex << addr << " size=" << std::dec << size
                      << std::endl;
        #endif
            return;
        }
        dev_mem_->read(addr, dst, size);
    }

    // ---------------- CP regfile MMIO -----------------------------------
    // The SimObject's PIO handlers route MMIO reads/writes here.
    // CP regfile is 32-bit; address map is in sim/common/cmd_processor.h.
    void cp_mmio_write(uint32_t off, uint32_t value) { cp_.mmio_write(off, value); }
    uint32_t cp_mmio_read (uint32_t off) const       { return cp_.mmio_read(off); }

    // ---------------- CP tick / introspection ---------------------------
    // Advances the CP one functional cycle; returns true while the CP has work.
    // The SimObject reschedules cpTickEvent_ while true, sleeps otherwise.
    // The display engine takes one pixel clock per CP cycle, so it advances
    // only while the CP has work.
    bool cp_tick() {
        cp_.tick();
        if (display_) {
            display_->tick();
        }
        return cp_.busy();
    }
    bool cp_has_work() const { return cp_.enabled() && cp_.busy(); }

    // ---------------- Vortex tick / introspection -----------------------
    // Advances ProcessorImpl::cycle() one step. cycle() starts a launch
    // lazily on its first call (the hostless preload); for CP launches the
    // vortex_start hook starts each one with start_launch().
    bool vortex_tick() {
        bool still_running = proc_->cycle();
        if (!still_running) {
            vortex_running_ = false;
        }
        return vortex_running_;
    }
    bool vortex_busy() const { return vortex_running_; }

    // ---------------- vortex_start handler registration -----------------
    // The CP fires this callback on CMD_LAUNCH retirement. The SimObject
    // uses it to schedule vortexTickEvent_, decoupling CP and Vortex tick chains.
    void set_start_handler(vortex_gem5_start_handler_t fn, void* ctx) {
        start_fn_  = fn;
        start_ctx_ = ctx;
    }

private:
    // Scanout reads and the vblank record reach device memory the way the CP
    // does.
    std::unique_ptr<DisplayEngine> make_display() {
    #if VX_CFG_DISPLAY_ENABLED
        DisplayEngine::Hooks h;
        h.dram_read = [this](uint64_t addr, void* dst, std::size_t bytes) {
            dev_mem_->read(addr, dst, bytes);
        };
        h.dram_write = [this](uint64_t addr, const void* src, std::size_t bytes) {
            dev_mem_->write(addr, src, bytes);
        };
        h.cp_cycle = [this]() { return cp_.cycle(); };
        return std::make_unique<DisplayEngine>(h);
    #else
        return nullptr;
    #endif
    }

    vortex::CommandProcessor::Hooks make_cp_hooks() {
        vortex::CommandProcessor::Hooks h;
        h.dram_read = [this](uint64_t addr, void* dst, std::size_t bytes) {
            dev_mem_->read(addr, dst, bytes);
        };
        h.dram_write = [this](uint64_t addr, const void* src, std::size_t bytes) {
            dev_mem_->write(addr, src, bytes);
        };
        h.vortex_dcr_write = [this](uint32_t addr, uint32_t value) {
            if (display_ && DisplayEngine::owns(addr)) {
                display_->dcr_write(addr, value);
                return;
            }
            proc_->dcr_write(addr, value);
        };
        h.vortex_dcr_read = [this](uint32_t addr, uint32_t tag) -> uint32_t {
            if (display_ && DisplayEngine::owns(addr)) {
                return display_->dcr_read(addr);
            }
            uint32_t v = 0;
            proc_->dcr_read(addr, tag, &v);
            return v;
        };
        h.vortex_start = [this]() {
            // Mark Vortex as in-flight, start the launch, and notify the SimObject.
            vortex_running_ = true;
            proc_->start_launch();
            if (start_fn_) start_fn_(start_ctx_);
        };
        h.vortex_busy = [this]() -> bool { return vortex_running_; };
        // vortex_running_ is set in vortex_start and cleared by the Vortex tick
        // event, which can run before the CP's next tick at the same edge: a
        // kernel over in its first cycle (an empty grid) is never seen busy.
        h.busy_from_start = true;
        h.display = (display_ != nullptr);
        return h;
    }

    RAM ram_;
    std::unique_ptr<Processor> proc_;
    std::unique_ptr<vortex_gem5::DevMemAccessor> dev_mem_;
    std::unique_ptr<DisplayEngine> display_;
    vortex::CommandProcessor cp_;
    bool vortex_running_ = false;
    vortex_gem5_start_handler_t start_fn_  = nullptr;
    void* start_ctx_ = nullptr;
};

} // namespace

// ----- C ABI -----------------------------------------------------------------

extern "C" {

const char* vortex_gem5_build_info(void) {
    static char info[256];
    std::snprintf(info, sizeof(info),
                  "vortex-gem5 (XLEN=%d, threads=%d, warps=%d, cores=%d, clusters=%d)",
                  VX_CFG_XLEN, VX_CFG_NUM_THREADS, VX_CFG_NUM_WARPS, VX_CFG_NUM_CORES, VX_CFG_NUM_CLUSTERS);
    return info;
}

vortex_gem5_handle_t vortex_gem5_create(void) {
    try {
        return reinterpret_cast<vortex_gem5_handle_t>(new Gem5Device());
    } catch (const std::exception& e) {
        std::cerr << "vortex_gem5_create: " << e.what() << std::endl;
        return nullptr;
    } catch (...) {
        std::cerr << "vortex_gem5_create: unknown exception" << std::endl;
        return nullptr;
    }
}

void vortex_gem5_destroy(vortex_gem5_handle_t h) {
    if (h == nullptr) return;
    delete reinterpret_cast<Gem5Device*>(h);
}

void vortex_gem5_set_start_handler(vortex_gem5_handle_t h,
                                   vortex_gem5_start_handler_t fn,
                                   void* ctx) {
    if (h == nullptr) return;
    reinterpret_cast<Gem5Device*>(h)->set_start_handler(fn, ctx);
}

int vortex_gem5_load_kernel(vortex_gem5_handle_t h, const char* path) {
    if (h == nullptr || path == nullptr) return -1;
    return reinterpret_cast<Gem5Device*>(h)->load_kernel(path) ? 0 : -1;
}

void vortex_gem5_cp_mmio_write(vortex_gem5_handle_t h,
                               uint32_t off, uint32_t value) {
    if (h == nullptr) return;
    reinterpret_cast<Gem5Device*>(h)->cp_mmio_write(off, value);
}

uint32_t vortex_gem5_cp_mmio_read(vortex_gem5_handle_t h, uint32_t off) {
    if (h == nullptr) return 0;
    return reinterpret_cast<Gem5Device*>(h)->cp_mmio_read(off);
}

bool vortex_gem5_cp_tick(vortex_gem5_handle_t h) {
    if (h == nullptr) return false;
    return reinterpret_cast<Gem5Device*>(h)->cp_tick();
}

bool vortex_gem5_cp_has_work(vortex_gem5_handle_t h) {
    if (h == nullptr) return false;
    return reinterpret_cast<Gem5Device*>(h)->cp_has_work();
}

bool vortex_gem5_vortex_tick(vortex_gem5_handle_t h) {
    if (h == nullptr) return false;
    return reinterpret_cast<Gem5Device*>(h)->vortex_tick();
}

bool vortex_gem5_vortex_busy(vortex_gem5_handle_t h) {
    if (h == nullptr) return false;
    return reinterpret_cast<Gem5Device*>(h)->vortex_busy();
}

void vortex_gem5_vram_write(vortex_gem5_handle_t h,
                            uint64_t dev_addr, const uint8_t* src,
                            uint32_t size) {
    if (h == nullptr || src == nullptr) return;
    reinterpret_cast<Gem5Device*>(h)->vram_write(dev_addr, src, size);
}

void vortex_gem5_vram_read(vortex_gem5_handle_t h,
                           uint64_t dev_addr, uint8_t* dst,
                           uint32_t size) {
    if (h == nullptr || dst == nullptr) return;
    reinterpret_cast<Gem5Device*>(h)->vram_read(dev_addr, dst, size);
}

} // extern "C"
