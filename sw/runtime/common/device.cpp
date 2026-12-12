// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#include "vortex2_internal.h"
#include "dispatcher.h"  // dispatcher_get_callbacks — load the backend selected by $VORTEX_DRIVER
#include <VX_types.h>  // VX_MEM_IO_COUT_* (console buffer layout)
#include "common.h"    // ALLOC_BASE_ADDR / GLOBAL_MEM_SIZE / *_SIZE constants
#include "caps.h"      // vortex::load_caps / decode_caps
#ifdef SCOPE
#include "scope.h"   // vx_scope_drain — lossless SCOPE tap-ring drainer
#endif

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace vx {

// Upper bound on one CP-visible host staging buffer for a device transfer.
static constexpr uint64_t CP_STAGING_CHUNK = uint64_t(64) << 20;

// Resolve the pinned-region size: compile-time default
// VX_CFG_VM_PINNED_REGION_SIZE, optionally overridden by the
// VORTEX_VM_PINNED_SIZE env var (decimal bytes). Returns 0 when VM is
// disabled at build time (the pinned-region carve-out is a no-op then —
// VX_MEM_PHYS has no effect without VM).
static uint64_t resolve_pinned_size() {
#if VX_CFG_VM_ENABLED
    uint64_t size = (uint64_t)VX_CFG_VM_PINNED_REGION_SIZE;
    if (const char* s = std::getenv("VORTEX_VM_PINNED_SIZE")) {
        char* end = nullptr;
        unsigned long long v = std::strtoull(s, &end, 0);
        if (end != s) size = (uint64_t)v;
    }
    // Bound at GLOBAL_MEM_SIZE/2 so the paged pool always has room.
    const uint64_t user_size = GLOBAL_MEM_SIZE - ALLOC_BASE_ADDR;
    if (size > user_size / 2) size = user_size / 2;
    // Round down to a page so the slab boundary is page-aligned (the
    // VM page-table walker installs leaf PTEs at page granularity).
    size &= ~uint64_t(RAM_PAGE_SIZE - 1);
    return size;
#else
    return 0;
#endif
}

namespace {
// CP regfile offsets (CP-internal; backends translate to physical addrs).
// Matches VX_cp_axil_regfile.
constexpr uint32_t CP_REG_CTRL          = 0x000;
constexpr uint32_t CP_REG_STATUS        = 0x004;  // bit0=busy, bit1=error
constexpr uint32_t CP_DEV_CAPS          = 0x008;  // {VM_ENABLED@24|TID|RING|NQ}
constexpr uint32_t CP_Q_RING_BASE_LO    = 0x100;
constexpr uint32_t CP_Q_RING_BASE_HI    = 0x104;
constexpr uint32_t CP_Q_HEAD_ADDR_LO    = 0x108;
constexpr uint32_t CP_Q_HEAD_ADDR_HI    = 0x10C;
constexpr uint32_t CP_Q_CMPL_ADDR_LO    = 0x110;
constexpr uint32_t CP_Q_CMPL_ADDR_HI    = 0x114;
constexpr uint32_t CP_Q_RING_SIZE_LOG2  = 0x118;
constexpr uint32_t CP_Q_CONTROL         = 0x11C;
constexpr uint32_t CP_Q_TAIL_LO         = 0x120;
constexpr uint32_t CP_Q_TAIL_HI         = 0x124;
constexpr uint32_t CP_Q_SEQNUM          = 0x128;
constexpr uint32_t CP_Q_ERROR           = 0x12C;  // RO per-queue error word
constexpr uint32_t CP_Q_LAST_DCR_RSP    = 0x130;
constexpr uint32_t CP_SATP_LO           = 0x028;  // CP DMA MMU page-table root
constexpr uint32_t CP_SATP_HI           = 0x02C;

// CP_REG_STATUS bit0: any queue has a command in flight, or a shared engine
// (KMU / DMA / DCR / event) holds a grant.
constexpr uint32_t CP_STATUS_BUSY       = 0x1;

// CMD_MEM_* header flag (cmd_t.flags bit2 = F_MEM_PHYSICAL): device operand
// is physical — the MMU-aware CP DMA skips translation.
constexpr uint8_t  CP_MEM_FLAG_PHYSICAL = 0x04;

constexpr uint32_t CP_RING_SIZE_LOG2 = 16;       // 64 KiB
constexpr uint32_t CP_RING_SIZE      = 1u << CP_RING_SIZE_LOG2;
constexpr uint8_t  CP_OPCODE_MEM_WRITE  = 0x01;
constexpr uint8_t  CP_OPCODE_MEM_READ   = 0x02;
constexpr uint8_t  CP_OPCODE_MEM_COPY   = 0x03;
constexpr uint8_t  CP_OPCODE_DCR_WR     = 0x04;
constexpr uint8_t  CP_OPCODE_DCR_RD     = 0x05;
constexpr uint8_t  CP_OPCODE_LAUNCH     = 0x06;
constexpr uint8_t  CP_OPCODE_EVT_SIG    = 0x08;
constexpr uint8_t  CP_OPCODE_EVT_WAIT   = 0x09;
constexpr uint8_t  CP_OPCODE_CACHE_FLUSH= 0x0A;
constexpr uint8_t  CP_OPCODE_LAUNCH_QMD = 0x0B;
constexpr uint8_t  CP_OPCODE_DRAW       = 0x0C;
constexpr uint8_t  CP_OPCODE_LAUNCH_IND = 0x0D;
constexpr std::size_t CP_CL_BYTES    = 64;

// The Device on which this thread has an open CP batch, if any.
//
// cp_batch_begin holds cp_mu_ for the batch's whole duration, so a submitter
// on another thread must take the ordinary locked path and block. A shared
// cp_in_batch_ flag cannot express that: the second thread would read it as
// true and then append to the ring and bump cp_tail_ with no lock held, while
// the batch owner does the same. Per-thread state makes the append-only mode
// visible only to the thread that actually owns the lock.
thread_local const Device* tls_batch_owner = nullptr;

} // namespace

Device::Device(std::unique_ptr<Platform> plat)
    : platform_(std::move(plat)), cycle_freq_hz_(0),
      global_mem_(ALLOC_BASE_ADDR, GLOBAL_MEM_SIZE - ALLOC_BASE_ADDR,
                  RAM_PAGE_SIZE, CACHE_BLOCK_SIZE) {
    // cycle_freq_hz_=0 tells the ns conversion path to use the wall clock.
    // global_mem_ is the device-memory allocator — pure host-side address
    // bookkeeping; the CP DMAs to whatever addresses it hands out.

    // Pinned slab: under VM, carve a fixed low-address region for
    // VX_MEM_PHYS allocations. Reserved out of global_mem_ so the
    // paged-pool side never hands out an address that collides with
    // an identity-mapped pinned buffer.
    pinned_size_ = resolve_pinned_size();
    if (pinned_size_ > 0) {
        pinned_base_ = ALLOC_BASE_ADDR;
        // Reserve the slab from global_mem_; the slab is owned by pinned_mem_.
        if (global_mem_.reserve(pinned_base_, pinned_size_) != 0) {
            // Should not fail at ctor time — global_mem_ was just constructed
            // and nothing else has touched it.
            pinned_size_ = 0;
            pinned_base_ = 0;
        } else {
            pinned_mem_.reset(new vortex::MemoryAllocator(
                pinned_base_, pinned_size_,
                RAM_PAGE_SIZE, CACHE_BLOCK_SIZE));
        }
    }
}

Device::~Device() {
  if (rtu_spill_addr_) {
    this->mem_free(rtu_spill_addr_);
    rtu_spill_addr_ = 0;
  }
    // Release whatever default-queue / last-event the legacy wrapper holds.
    if (legacy_last_)   { legacy_last_->release();   legacy_last_   = nullptr; }
    if (legacy_q_)      { legacy_q_->release();      legacy_q_      = nullptr; }
    // Drain the kernel-args scratch pool.
    {
        std::lock_guard<std::mutex> g(args_pool_mu_);
        for (const auto& slot : args_pool_free_)
            this->mem_free(slot.addr);
        args_pool_free_.clear();
    }
    // Park the CP before releasing the buffers it masters into. Ordering is
    // load-bearing: the fetch is still enabled and still pointed at the ring,
    // and on a backend that stages CP memory in device memory the free below
    // hands those bytes straight back to the allocator.
    cp_quiesce_();
    // Release the CP ring / head / completion host buffers.
    if (cp_ring_.cp_addr) host_free(cp_ring_.cp_addr);
    if (cp_head_.cp_addr) host_free(cp_head_.cp_addr);
    if (cp_cmpl_.cp_addr) host_free(cp_cmpl_.cp_addr);
    // Queues / buffers are torn down by their own refcount path; this
    // just detaches the device backlinks.
    std::lock_guard<std::mutex> g(mu_);
    queues_.clear();
    buffers_.clear();
    if (stack_resv_ != 0) {
      global_mem_.release(stack_resv_);
      stack_resv_ = 0;
    }
    if (om_resv_) {
      global_mem_.release(VX_MEM_OM_BASE_ADDR);
      om_resv_ = false;
    }
}

// ============================================================================
// Kernel-args scratch pool
// ============================================================================

vx_result_t Device::args_slot_acquire(uint64_t size, uint64_t* out_addr,
                                      bool* out_pooled, bool* out_llc_clean) {
    if (!out_addr || !out_pooled) return VX_ERR_INVALID_VALUE;
    bool llc_clean = false;
    if (out_llc_clean) *out_llc_clean = false;
    if (size > ARGS_SLOT_SIZE) {
        // Oversized args block — one-off allocation, not pooled. The range may
        // have been another buffer the cache still holds.
        *out_pooled = false;
        return this->mem_alloc(size, /*VX_MEM_READ*/ 0x1, out_addr);
    }
    *out_pooled = true;
    {
        std::lock_guard<std::mutex> g(args_pool_mu_);
        if (!args_pool_free_.empty()) {
            const uint64_t epoch = llc_epoch_.load();
            size_t pick = args_pool_free_.size() - 1;
            for (size_t i = 0; i < args_pool_free_.size(); ++i) {
                if (args_pool_free_[i].clean_epoch <= epoch) {
                    pick = i;
                    break;
                }
            }
            *out_addr = args_pool_free_[pick].addr;
            llc_clean = (args_pool_free_[pick].clean_epoch <= epoch);
            args_pool_free_.erase(args_pool_free_.begin() + pick);
            if (out_llc_clean) *out_llc_clean = llc_clean;
            return VX_SUCCESS;
        }
    }
    // Pool empty — allocate a fresh pooled slot (recycled on release).
    return this->mem_alloc(ARGS_SLOT_SIZE, /*VX_MEM_READ*/ 0x1, out_addr);
}

void Device::args_slot_release(uint64_t addr, bool pooled) {
    if (!pooled) {
        this->mem_free(addr);
        return;
    }
    std::lock_guard<std::mutex> g(args_pool_mu_);
    args_pool_free_.push_back({addr, llc_epoch_.load() + 1});
}

vx_result_t Device::open(uint32_t index, Device** out) {
    if (!out) return VX_ERR_INVALID_VALUE;
    if (index != 0) return VX_ERR_INVALID_VALUE;   // one device per backend

    const callbacks_t* cb = nullptr;
    auto r = dispatcher_get_callbacks(&cb);
    if (r != VX_SUCCESS) return r;

    void* dev_ctx = nullptr;
    if (cb->dev_open(&dev_ctx) != 0)
        return VX_ERR_DEVICE_LOST;

    std::unique_ptr<Platform> plat(new CallbacksAdapter(*cb, dev_ctx));
    Device* d = new Device(std::move(plat));
    auto cr = d->cp_init();
    if (cr == VX_SUCCESS) {
      cr = d->rtu_spill_init();
    }
    if (cr != VX_SUCCESS) {
        d->release();
        return cr;
    }
    *out = d;
    return VX_SUCCESS;
}

// ============================================================================
// Command Processor submission path. One source of truth for the CP wire
// protocol — every backend goes through this code via platform()->cp_reg_*
// (the register channel) and host_alloc/host_free (CP-visible host memory).
// The runtime writes commands straight through the ring's host pointer; the
// CP fetches and executes them.
// ============================================================================

// VMManager's device-memory port: PA-direct page-table I/O through the CP
// DMA. The `physical` flag bypasses the CP DMA's VA translation, so the
// page-table region itself is written/read at its true physical address.
class Device::CpMemIO : public vortex::DeviceMemIO {
public:
    explicit CpMemIO(Device* dev) : dev_(dev) {}
    void read(void* dst, uint64_t addr, size_t size) override {
        dev_->cp_submit_mem_read(dst, addr, size, /*physical=*/true);
    }
    void write(const void* src, uint64_t addr, size_t size) override {
        dev_->cp_submit_mem_write(addr, src, size, /*physical=*/true);
    }
private:
    Device* dev_;
};

// A ray-tracing unit evicts a trace parked on its warp to device memory when
// another trace needs its slot: one record of VX_RT_SPILL_ROWS rows of
// a word per lane for every {core, warp, handle}.
vx_result_t Device::rtu_spill_init() {
  uint64_t isa = 0, depth = 0, cores = 0, warps = 0, threads = 0;
  auto r = this->query_caps(VX_CAPS_ISA_FLAGS, &isa);
  if (r != VX_SUCCESS) {
    return r;
  }
  if (!(isa & VX_ISA_EXT_RTU)) {
    return VX_SUCCESS;
  }
  r = this->query_caps(VX_CAPS_RTU_TRACE_DEPTH, &depth);
  if (r == VX_SUCCESS) {
    r = this->query_caps(VX_CAPS_NUM_CORES, &cores);
  }
  if (r == VX_SUCCESS) {
    r = this->query_caps(VX_CAPS_NUM_WARPS, &warps);
  }
  if (r == VX_SUCCESS) {
    r = this->query_caps(VX_CAPS_NUM_THREADS, &threads);
  }
  if (r != VX_SUCCESS) {
    return r;
  }
  const uint64_t bytes = cores * warps * depth * VX_RT_SPILL_ROWS * threads * 4;
  if (bytes == 0) {
    return VX_SUCCESS;
  }
  r = this->mem_alloc(bytes, VX_MEM_READ_WRITE, &rtu_spill_addr_);
  if (r != VX_SUCCESS) {
    return r;
  }
  r = cp_submit_dcr_write(VX_DCR_RTU_SPILL_BASE_LO, uint32_t(rtu_spill_addr_ & 0xffffffffu));
  if (r == VX_SUCCESS) {
    r = cp_submit_dcr_write(VX_DCR_RTU_SPILL_BASE_HI, uint32_t(rtu_spill_addr_ >> 32));
  }
  return r;
}

vx_result_t Device::cp_init() {
    // Ring + head + completion live in CP-visible host memory: the runtime
    // appends commands straight through the ring's host pointer and the CP
    // fetches them over its m_axi_host master — no per-command DMA.
    auto* p = platform();
    // Adopt the CP's current position instead of assuming it starts at zero.
    //
    // The CP's head and retire counters survive a process exit: nothing clears
    // them. VX_cp_core discards the regfile's q_reset_pulse (UNUSED_VAR), so
    // Q_CONTROL.reset and CP_CTRL.reset_all do nothing, and the only thing that
    // ever cleared them was the AFU-level device reset -- which cannot be used
    // here because writing it takes the card off the PCIe bus.
    //
    // The fetch gate is head < tail, both absolute byte counts. A second
    // process that restarts its tail at 0 therefore never advances past the
    // first one's head, and its queue silently never runs: no error, no
    // timeout from the CP's side, just commands that are never fetched. On an
    // idle device head == tail == retired * CP_CL_BYTES, so the retire counter
    // is enough to resume exactly where the previous process stopped.
    {
        uint32_t seq0 = 0;
        auto rs = p->cp_reg_read(CP_Q_SEQNUM, &seq0);
        if (rs != VX_SUCCESS) return rs;
        if (seq0 == 0xFFFFFFFFu) return VX_ERR_DEVICE_LOST;
        cp_expected_seqnum_ = seq0;
        cp_tail_            = uint64_t(seq0) * CP_CL_BYTES;
        const char* v = getenv("VORTEX_CP_TRACE");
        if (v != nullptr && v[0] != '\0' && v[0] != '0') {
            printf("[VXCP] resuming at Q_SEQNUM=%u (tail=0x%llx)\n", seq0,
                   (unsigned long long)cp_tail_);
            fflush(stdout);
        }
    }
    auto r = host_alloc(CP_RING_SIZE, &cp_ring_);
    if (r != VX_SUCCESS) return r;
    r = host_alloc(CP_CL_BYTES, &cp_head_);
    if (r != VX_SUCCESS) return r;
    // Two cachelines, not one: VX_cp_completion writes the retired seqnum to
    // cmpl_addr and then a SHOVE copy to cmpl_addr + 64, whose only job is to
    // push the first write through write-buffering interconnects (the V80's
    // HBM host path holds the newest write until later write traffic arrives;
    // see VX_cp_completion). The second line must be owned memory on every
    // backend, staged or not.
    r = host_alloc(2 * CP_CL_BYTES, &cp_cmpl_);
    if (r != VX_SUCCESS) return r;

    // Zero them so the CP doesn't read stale data on first fetch.
    std::memset(cp_ring_.host_ptr, 0, CP_RING_SIZE);
    std::memset(cp_head_.host_ptr, 0, CP_CL_BYTES);
    std::memset(cp_cmpl_.host_ptr, 0, 2 * CP_CL_BYTES);

    // Program CP queue 0. Any failure here is fatal — the CP regfile is
    // the sole control path, so a botched setup means cp_enabled_=true
    // would lie about a working device. Macro keeps the call list legible.
    #define CP_WR(_off, _val) do {                                          \
        auto _r = p->cp_reg_write((_off), (_val));                          \
        if (_r != VX_SUCCESS) return _r;                                    \
    } while (0)
    CP_WR(CP_Q_RING_BASE_LO,   uint32_t(cp_ring_.cp_addr & 0xFFFFFFFFu));
    CP_WR(CP_Q_RING_BASE_HI,   uint32_t(cp_ring_.cp_addr >> 32));
    CP_WR(CP_Q_HEAD_ADDR_LO,   uint32_t(cp_head_.cp_addr & 0xFFFFFFFFu));
    CP_WR(CP_Q_HEAD_ADDR_HI,   uint32_t(cp_head_.cp_addr >> 32));
    CP_WR(CP_Q_CMPL_ADDR_LO,   uint32_t(cp_cmpl_.cp_addr & 0xFFFFFFFFu));
    CP_WR(CP_Q_CMPL_ADDR_HI,   uint32_t(cp_cmpl_.cp_addr >> 32));
    CP_WR(CP_Q_RING_SIZE_LOG2, CP_RING_SIZE_LOG2);
    CP_WR(CP_Q_CONTROL,        0x1);
    CP_WR(CP_REG_CTRL,         0x1);

    cp_enabled_ = true;

    // Discover VM support at runtime: the CP publishes VM_ENABLED in DEV_CAPS
    // (bit 24); read once here rather than relying on compile-time #ifdefs.
    {
        uint32_t dev_caps = 0;
        if (p->cp_reg_read(CP_DEV_CAPS, &dev_caps) != VX_SUCCESS)
            return VX_ERR_DEVICE_LOST;
        // An all-ones read is never a valid capability word: bit 31 is
        // reserved zero, so 0xFFFFFFFF means the read
        // did not reach the register (AXI DECERR / no response substitutes
        // all-ones on the way back). Decoding it would set every capability
        // bit -- and a spurious VM_ENABLED sends VMManager off to identity-map
        // 65,536 PTEs one CP round-trip at a time, which presents as a hang at
        // 100% CPU rather than as the bus error it actually is.
        // Treat it as "no optional capabilities".
        if (dev_caps == 0xFFFFFFFFu) {
            printf("[VXDRV] Warning: CP_DEV_CAPS read returned all-ones; the "
                   "AXI-Lite read did not reach the register. Assuming no "
                   "optional capabilities (no VM, no DRAW, no QMD).\n");
            dev_caps = 0;
        }
        vm_enabled_ = (dev_caps & (1u << 24)) != 0;
        // SUPPORTS_DRAW (bit 25): the CP decodes CMD_DRAW (OP_DRAW). When clear
        // (e.g. an RTL CP without the OP_DRAW mirror yet), vx_enqueue_draw falls
        // back to streaming the draw as a ring batch (functionally identical).
        cp_supports_draw_ = (dev_caps & (1u << 25)) != 0;
        // SUPPORTS_QMD (bit 26): the CP decodes CMD_LAUNCH_QMD. When clear,
        // launches replay the staged descriptor as plain CMD_DCR_WRITEs
        // followed by CMD_LAUNCH (functionally identical, more ring commands).
        cp_supports_qmd_ = (dev_caps & (1u << 26)) != 0;
        // MMU_FAULT_REPORT (bit 27): the device answers the MMU fault DCRs.
        // Reading them on a target that does not decode them stalls the DCR
        // bus waiting for a response that never arrives.
        mmu_fault_report_ = (dev_caps & (1u << 27)) != 0;
        // SUPPORTS_INDIRECT (bit 28): the CP decodes CMD_LAUNCH_INDIRECT. There
        // is no fallback: reading the record or predicate on the host would
        // stall it on device progress, so launches that chain
        // vx_launch_indirect_t are refused without it.
        cp_supports_indirect_ = (dev_caps & (1u << 28)) != 0;
        // DMA_LLC_CLIENT (bit 29): the CP DMA is a client of the last-level
        // cache, which is then the point of coherence for host transfers.
        cp_dma_llc_client_ = (dev_caps & (1u << 29)) != 0;
        // DISPLAY (bit 30): a display engine answers the display DCRs.
        cp_display_ = (dev_caps & (1u << 30)) != 0;
    }

    // Resolve the core count now, while nothing holds cp_mu_. Deferring it to
    // the first cache flush would reach query_caps from inside an
    // open batch, which already owns cp_mu_ -- and it is not recursive.
    {
        auto rc = this->query_caps(VX_CAPS_NUM_CORES, &cp_num_cores_);
        if (rc != VX_SUCCESS) return rc;
    }

    // The stack and local-memory windows, sized from the configuration the
    // device reports (vortex::plan_sys_layout). A configuration whose stacks
    // reach a fixed aperture is refused here with the limit it hit, instead
    // of faulting or corrupting the aperture at run time.
    vortex::SysLayout sys;
    {
      uint64_t nw = 0, nt = 0, lmem = 0;
      auto rc = this->query_caps(VX_CAPS_NUM_WARPS, &nw);
      if (rc == VX_SUCCESS) {
        rc = this->query_caps(VX_CAPS_NUM_THREADS, &nt);
      }
      if (rc == VX_SUCCESS) {
        rc = this->query_caps(VX_CAPS_LOCAL_MEM_SIZE, &lmem);
      }
      if (rc != VX_SUCCESS) {
        return rc;
      }
      std::string why;
      if (vortex::plan_sys_layout(cp_num_cores_ * nw * nt, lmem, vm_enabled_, &sys, &why) != 0) {
        fprintf(stderr, "[VXDRV] Error: %llu cores x %llu warps x %llu threads: %s\n",
                (unsigned long long)cp_num_cores_, (unsigned long long)nw,
                (unsigned long long)nt, why.c_str());
        return VX_ERR_OUT_OF_DEVICE_MEMORY;
      }
    }

    // On a platform that backs device addresses on demand, back the two
    // windows the device uses without allocating them: the IO window (console
    // rings, exit code) and the stacks with the local-memory window above them.
    if (p->has_dev_mem_map()) {
      if (p->dev_mem_map(0, VX_MEM_IO_END_ADDR) != VX_SUCCESS
       || p->dev_mem_map(sys.stack_lo, sys.lmem_hi - sys.stack_lo) != VX_SUCCESS) {
        return VX_ERR_OUT_OF_DEVICE_MEMORY;
      }
    }

    if (vm_enabled_) {
        // Virtual memory: build the page tables and program the CP DMA's MMU
        // with the page-table root. After this, mem_alloc mints VAs and the
        // CP DMA translates VA->PA per CMD_MEM_*.
        //
        // Carve the page-table region out of the device-memory allocator so
        // a later mem_alloc cannot hand back a PA that overlaps the page
        // tables. Done before any mem_alloc is reachable (still in open()).
        {
            std::lock_guard<std::mutex> g(mu_);
            if (global_mem_.reserve(VX_MEM_PAGE_TABLE_BASE_ADDR,
                                    VX_VM_PT_SIZE_LIMIT) != 0)
                return VX_ERR_DEVICE_LOST;
        }
        vm_io_  = std::unique_ptr<CpMemIO>(new CpMemIO(this));
        vm_mgr_ = std::unique_ptr<vortex::VMManager>(
                      new vortex::VMManager(vm_io_.get()));
        if (vm_mgr_->init() != 0)
            return VX_ERR_DEVICE_LOST;
        if (vm_mgr_->install_identity_map(sys.stack_lo, sys.lmem_hi - sys.stack_lo) != 0) {
          return VX_ERR_DEVICE_LOST;
        }
        // The pinned slab's PAs are VX_MEM_PHYS buffers' VAs too (identity
        // mapped), so no minted VA may fall in it.
        if (pinned_size_ > 0 && vm_mgr_->reserve_identity_window(pinned_base_, pinned_size_) != 0) {
          return VX_ERR_DEVICE_LOST;
        }
        // A kernel reaches the aperture by virtual address, so it may not be
        // minted as a buffer VA either. The stacks need nothing more: VMManager
        // keeps the high region it identity-maps out of the VA space.
        if (vm_mgr_->virtual_mem_reserve(VX_MEM_OM_BASE_ADDR,
                                         VX_MEM_OM_END_ADDR - VX_MEM_OM_BASE_ADDR, 0) != 0) {
          return VX_ERR_DEVICE_LOST;
        }
        const uint64_t satp = vm_mgr_->satp();
        CP_WR(CP_SATP_LO, uint32_t(satp & 0xFFFFFFFFu));
        CP_WR(CP_SATP_HI, uint32_t(satp >> 32));
    }
    #undef CP_WR

    // The stacks and the local-memory window are device memory too: keep
    // every buffer out of them.
    {
      std::lock_guard<std::mutex> g(mu_);
      if (global_mem_.reserve(sys.stack_lo, sys.lmem_hi - sys.stack_lo) != 0) {
        return VX_ERR_DEVICE_LOST;
      }
      stack_resv_ = sys.stack_lo;
    }

    // The fragment-export aperture is not memory a buffer may occupy: with an
    // OM unit its stores are taken as fragments, and the address map is the
    // same in every configuration.
    {
      std::lock_guard<std::mutex> g(mu_);
      if (global_mem_.reserve(VX_MEM_OM_BASE_ADDR, VX_MEM_OM_END_ADDR - VX_MEM_OM_BASE_ADDR) != 0) {
        return VX_ERR_DEVICE_LOST;
      }
      om_resv_ = true;
    }

    // Zero the COUT stream-ring metadata (wr[]/rd[]/lost[]) so the first
    // drain sees empty rings and a zero overflow baseline. data[] is
    // overwritten by vx_putchar before being read by drain_cout, so we
    // skip it: zero only wr[] (offset 0), rd[] (offset SLOTS*4), and
    // lost[] (offset SLOTS*8 + SLOTS*RING). Routed via dev_write — on a
    // CP-only-DMA backend this is a CP transfer, so it must follow CP enable.
    {
        constexpr uint32_t SLOTS = VX_MEM_IO_COUT_SLOTS;
        constexpr uint32_t RING  = VX_MEM_IO_COUT_RING;
        std::vector<uint8_t> zeros_meta(SLOTS * 4, 0);
        // wr[] + rd[] are contiguous at the start of the region.
        r = dev_write(VX_MEM_IO_COUT_ADDR,
                      std::vector<uint8_t>(SLOTS * 8, 0).data(),
                      SLOTS * 8);
        if (r != VX_SUCCESS) return r;
        // lost[] sits past data[].
        const uint64_t LOST_BASE = VX_MEM_IO_COUT_ADDR
                                 + uint64_t(SLOTS) * 8
                                 + uint64_t(SLOTS) * RING;
        r = dev_write(LOST_BASE, zeros_meta.data(), zeros_meta.size());
        if (r != VX_SUCCESS) return r;
    }

    // VORTEX_MEM_SELFTEST=1 round-trips a pattern through one address per
    // memory bank before anything depends on device memory. A platform that
    // only backs part of its advertised address space still accepts the CP's
    // writes and still retires them, so the first symptom is otherwise a
    // kernel that never starts -- the image lands somewhere the core cannot
    // fetch from and nothing reports an error anywhere.
    if (const char* v = getenv("VORTEX_MEM_SELFTEST")) {
        if (v[0] != '\0' && v[0] != '0') {
            uint64_t banks = 0, bank_size = 0;
            (void)this->query_caps(VX_CAPS_NUM_MEM_BANKS, &banks);
            (void)this->query_caps(VX_CAPS_MEM_BANK_SIZE, &bank_size);
            printf("[VXDRV] memory self-test\n"
                   "[VXDRV]   device reports : %llu bank(s) x %llu bytes"
                   " = %llu total\n"
                   "[VXDRV]   host built for : %llu bytes (GLOBAL_MEM_SIZE),"
                   " user base 0x%llx\n",
                   (unsigned long long)banks, (unsigned long long)bank_size,
                   (unsigned long long)(banks * bank_size),
                   (unsigned long long)GLOBAL_MEM_SIZE,
                   (unsigned long long)ALLOC_BASE_ADDR);
            // Sweep the advertised space by octave rather than by bank. The
            // question this answers is which addresses are actually backed:
            // an aperture narrower than the address map still accepts and
            // retires every CP write, so an unbacked region is silent until a
            // kernel linked into it fails to start.
            static const uint64_t probes[] = {
                0x10000ull, 0x11000ull, 0x12000ull, 0x13000ull, 0x14000ull,
                0x1000000ull, 0x10000000ull, 0x80000000ull,
            };
            for (uint64_t addr : probes) {
                if (addr >= GLOBAL_MEM_SIZE) {
                    continue;
                }
                uint32_t out[16], back[16];
                for (int i = 0; i < 16; ++i) {
                    out[i] = uint32_t(addr) ^ uint32_t(0xA5A50000u + i);
                }
                std::memset(back, 0, sizeof(back));
                auto rw = dev_write(addr, out, sizeof(out));
                auto rr = (rw == VX_SUCCESS)
                        ? dev_read(back, addr, sizeof(back)) : rw;
                const bool ok = (rw == VX_SUCCESS) && (rr == VX_SUCCESS)
                             && (std::memcmp(out, back, sizeof(out)) == 0);
                printf("[VXDRV]   0x%08llx : %-8s wrote 0x%08x read 0x%08x\n",
                       (unsigned long long)addr, ok ? "OK" : "MISMATCH",
                       out[0], back[0]);
            }
            fflush(stdout);
        }
    }

    // No kernel has run yet, so the last-level cache holds none of these.
    {
        std::lock_guard<std::mutex> g(args_pool_mu_);
        for (uint32_t i = 0; i < ARGS_POOL_CLEAN; ++i) {
            uint64_t addr = 0;
            auto r = this->mem_alloc(ARGS_SLOT_SIZE, /*VX_MEM_READ*/ 0x1, &addr);
            if (r != VX_SUCCESS) return r;
            args_pool_free_.push_back({addr, 0});
        }
    }

    return VX_SUCCESS;
}

void Device::cp_quiesce_() {
    if (!cp_enabled_) return;
    cp_enabled_ = false;
    auto* p = platform();
    std::lock_guard<std::mutex> g(cp_mu_);
    // Clearing Q_CONTROL.enable parks the fetch at the next descriptor
    // boundary; commands already issued drain on their own. There is no abort,
    // and there must not be one -- tearing down a master with transactions in
    // flight hangs the interconnect.
    if (p->cp_reg_write(CP_Q_CONTROL, 0) != VX_SUCCESS) return;
    if (p->cp_reg_write(CP_REG_CTRL, 0)  != VX_SUCCESS) return;
    // Wait out the drain. Bounded because this runs on the teardown path,
    // where a device that has stopped answering must not turn into a hang; a
    // read that returns all-ones is the no-completion signature, not a status.
    for (int i = 0; i < CP_QUIESCE_POLLS; ++i) {
        uint32_t status = 0;
        if (p->cp_reg_read(CP_REG_STATUS, &status) != VX_SUCCESS) return;
        if (status == 0xFFFFFFFFu) return;
        if ((status & CP_STATUS_BUSY) == 0) return;
    }
}

namespace {
const char* cp_opcode_name(uint8_t op) {
    switch (op) {
    case CP_OPCODE_MEM_WRITE:   return "MEM_WRITE";
    case CP_OPCODE_MEM_READ:    return "MEM_READ";
    case CP_OPCODE_MEM_COPY:    return "MEM_COPY";
    case CP_OPCODE_DCR_WR:      return "DCR_WRITE";
    case CP_OPCODE_DCR_RD:      return "DCR_READ";
    case CP_OPCODE_LAUNCH:      return "LAUNCH";
    case CP_OPCODE_EVT_SIG:     return "EVENT_SIGNAL";
    case CP_OPCODE_EVT_WAIT:    return "EVENT_WAIT";
    case CP_OPCODE_CACHE_FLUSH: return "CACHE_FLUSH";
    case CP_OPCODE_LAUNCH_QMD:  return "LAUNCH_QMD";
    case CP_OPCODE_DRAW:        return "DRAW";
    case CP_OPCODE_LAUNCH_IND:  return "LAUNCH_IND";
    default:                    return "?";
    }
}
} // namespace

namespace {
// CMD_CACHE_FLUSH on-wire layout (cmd_size=12):
//   bytes 0..3   header  { opcode=0x0A, flags=fence_op << VX_CP_FLUSH_OP_SHIFT, reserved=0 }
//   bytes 4..11  arg0    number of cores to flush
// The CP sweeps a per-core flush DCR-read across [0, num_cores) and
// retires the command only when the last core's flush completes.
// keep_icache leaves the instruction caches valid (VX_CFG_ICACHE_LAUNCH_KEEP).
void build_cache_flush(uint8_t cl[CP_CL_BYTES], uint64_t num_cores, uint8_t fence_op,
                       bool keep_icache = false) {
    std::memset(cl, 0, CP_CL_BYTES);
    cl[0] = CP_OPCODE_CACHE_FLUSH;
    cl[1] = (fence_op << VX_CP_FLUSH_OP_SHIFT) | (keep_icache ? (1u << VX_CP_FLUSH_KEEP_ICACHE_BIT) : 0);
    std::memcpy(cl + 4, &num_cores, sizeof(num_cores));
}

// True when a CMD_MEM_* transfer reaches device memory outside the IO
// aperture, or the CP reads an indirect launch's descriptor, predicate and
// grid record. IO accesses bypass the caches, so they need no flush.
bool cp_dma_touches_device_mem(const uint8_t* cl) {
    uint64_t dst = 0, src = 0, size = 0;
    std::memcpy(&dst,  cl + 4,  sizeof(dst));
    std::memcpy(&src,  cl + 12, sizeof(src));
    std::memcpy(&size, cl + 20, sizeof(size));
    auto outside_io = [size](uint64_t addr) {
        return addr < VX_MEM_IO_BASE_ADDR || addr + size > VX_MEM_IO_END_ADDR;
    };
    switch (cl[0]) {
    case CP_OPCODE_MEM_WRITE: return outside_io(dst);
    case CP_OPCODE_MEM_READ:  return outside_io(src);
    case CP_OPCODE_MEM_COPY:  return outside_io(dst) || outside_io(src);
    case CP_OPCODE_LAUNCH_IND: return true;
    default:                  return false;
    }
}

// True when a CMD_MEM_* transfer writes device memory outside the IO aperture.
bool cp_dma_writes_device_mem(const uint8_t *cl) {
  uint64_t dst = 0, size = 0;
  std::memcpy(&dst, cl + 4, sizeof(dst));
  std::memcpy(&size, cl + 20, sizeof(size));
  if (cl[0] != CP_OPCODE_MEM_WRITE && cl[0] != CP_OPCODE_MEM_COPY) {
    return false;
  }
  return dst < VX_MEM_IO_BASE_ADDR || dst + size > VX_MEM_IO_END_ADDR;
}
} // namespace

// Whether a CMD_MEM_WRITE/COPY may land in imported host memory: only there
// does the host read the destination in place, without a transfer that would
// itself bring it through the last-level cache. A physical-address write (the
// page tables) is taken to be one, as imports are recorded by device address.
void Device::note_code_range(uint64_t addr, uint64_t size) {
  std::lock_guard<std::mutex> g(cp_mu_);
  // the upload into it follows, and marks the instruction caches stale; an
  // image reloaded at its address adds no range
  const std::pair<uint64_t, uint64_t> range(addr, addr + size);
  if (std::find(code_ranges_.begin(), code_ranges_.end(), range) == code_ranges_.end()) {
    code_ranges_.push_back(range);
  }
}

bool Device::dma_writes_code_(const uint8_t *cl) {
  // A physical-address write (the page tables) remaps nothing the cores
  // already translate until the SATP write that commits it.
  if (!cp_dma_writes_device_mem(cl) || (cl[1] & CP_MEM_FLAG_PHYSICAL)) {
    return false;
  }
  uint64_t dst = 0, size = 0;
  std::memcpy(&dst, cl + 4, sizeof(dst));
  std::memcpy(&size, cl + 20, sizeof(size));
  for (auto &range : code_ranges_) {
    if (dst < range.second && dst + size > range.first) {
      return true;
    }
  }
  return false;
}

bool Device::dma_writes_import_(const uint8_t *cl) {
  if (cl[1] & CP_MEM_FLAG_PHYSICAL) {
    return true;
  }
  uint64_t dst = 0, size = 0;
  std::memcpy(&dst, cl + 4, sizeof(dst));
  std::memcpy(&size, cl + 20, sizeof(size));
  std::lock_guard<std::mutex> g(mu_);
  auto it = imports_.lower_bound(dst + size);
  if (it == imports_.begin()) {
    return false;
  }
  --it;
  return it->first + it->second.second > dst;
}

vx_result_t Device::cp_ring_append_(const void* cl, bool llc_clean) {
    // Caller holds cp_mu_. A kernel's results are flushed lazily, by the
    // next command that needs them: the next launch gets a device-scope
    // flush (the last-level cache is the point of coherence between kernels),
    // and the next transfer to or from device memory a system-scope one when
    // the CP DMA reaches device memory beneath the last-level cache, a
    // device-scope one when it is a client of that cache. Appending the flush
    // under the same lock keeps any other command from slipping between.
    const uint8_t* b = static_cast<const uint8_t*>(cl);
    // A write into memory the last-level cache holds no line of has nothing
    // to wait for: the cache cannot serve stale data from it or write a
    // dirty line back over it.
    const bool dma = cp_dma_touches_device_mem(b) && !(llc_clean && b[0] == CP_OPCODE_MEM_WRITE);
    // An indirect launch counts as a launch whether or not its predicate
    // lets it run: the commands it may skip are counted at staging from that
    // fixed state (see cmd_ring_count).
    const bool launch = (b[0] == CP_OPCODE_LAUNCH)
                     || (b[0] == CP_OPCODE_LAUNCH_QMD)
                     || (b[0] == CP_OPCODE_LAUNCH_IND)
                     || (b[0] == CP_OPCODE_DRAW);
    // Every full flush writes back and invalidates each line of every level.
    auto full_flushed = [this]() {
      l1_dirty_ = false;
      llc_dirty_ = false;
      llc_lines_ = false;
      icache_live_ = false;
      icache_stale_ = false;
      ++llc_epoch_;
    };
    // ICACHE_LAUNCH_KEEP: a flush leaves the instruction caches valid unless
    // code changed since they were last invalidated, as a launch without
    // INVALIDATE_INSTRUCTION_CACHE; a launch after such a change flushes them
    // even when the L1s hold nothing else.
    const bool icache_keep_enabled = (VX_CFG_ICACHE_LAUNCH_KEEP != 0) && num_imports_ == 0;
    if ((dma && (l1_dirty_ || llc_dirty_)) || (launch && l1_dirty_)
     || (launch && icache_keep_enabled && icache_stale_)) {
        uint8_t flush[CP_CL_BYTES];
        const bool full = dma && llc_dirty_;
        const bool keep_icache = icache_keep_enabled && !icache_stale_;
        build_cache_flush(flush, cp_num_cores_, VX_FENCE_ACQ | VX_FENCE_REL | (full ? VX_FENCE_SYS : 0),
                          keep_icache);
        auto r = cp_ring_write_(flush);
        if (r != VX_SUCCESS) {
          return r;
        }
        const bool live = icache_live_;
        if (full) {
          full_flushed();
        } else {
        l1_dirty_ = false;
          icache_live_ = false;
          icache_stale_ = false;
        }
        if (keep_icache) {
          icache_live_ = live;
        }
    }
    assert(!(dma && (l1_dirty_ || llc_dirty_)));
    // Descriptor-mode TEX (VX_CSR_TEX_DESC) depends on this flush. The TEX
    // unit's descriptor cache is emptied only by the tcache flush (and a
    // device reset), not at a launch, so between any two launches, and
    // between a launch and a DMA that may rewrite a texstate, there must be an
    // L1 flush, tcache included. Skipping it (e.g. for read-only launches)
    // would let a launch sample a descriptor that has since been rewritten.
    assert(!(launch && l1_dirty_));
    auto r = cp_ring_write_(cl);
    if (r != VX_SUCCESS) return r;
    // Code may change under lines the instruction caches hold: a transfer
    // writes a kernel image, or a new address space maps other code at a
    // cached virtual address.
    uint32_t dcr_addr = 0;
    std::memcpy(&dcr_addr, b + 4, sizeof(dcr_addr));
    if (icache_live_ && (dma_writes_code_(b) || (b[0] == CP_OPCODE_DCR_WR && dcr_addr == VX_DCR_MMU_SATP_HI))) {
      icache_stale_ = true;
    }
    if (launch) {
      icache_live_ = true;
    }
    // A kernel leaves lines in the last-level cache, and so does a transfer
    // through it, a read included: the line it fetches stays valid.
    if (launch || (cp_dma_llc_client_ && cp_dma_touches_device_mem(b))) {
      llc_lines_ = true;
    }
    if (launch) {
        // a draw descriptor ends on its own device-scope flush step
        l1_dirty_ = (b[0] != CP_OPCODE_DRAW);
        llc_dirty_ = !cp_dma_llc_client_;
        // The host reads imported pages in place, with no transfer to flush
        // ahead of: while any exist, a launch releases its writes to memory
        // before the completion the host waits on.
        if (num_imports_ != 0) {
          uint8_t flush[CP_CL_BYTES];
          build_cache_flush(flush, cp_num_cores_, VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
          r = cp_ring_write_(flush);
          if (r != VX_SUCCESS) {
            return r;
          }
          full_flushed();
        }
    } else if (cp_dma_llc_client_ && num_imports_ != 0 && cp_dma_writes_device_mem(b) && dma_writes_import_(b) && cp_defer_release_) {
      // dev_*_rows releases its whole batch once, after the last row.
      cp_release_pending_ = true;
    } else if (cp_dma_llc_client_ && num_imports_ != 0 && cp_dma_writes_device_mem(b) && dma_writes_import_(b)) {
      // A transfer from a last-level-cache client lands in that cache, and
      // the host reads an imported destination in place: release the
      // transfer to memory before the completion the host waits on, as a
      // launch does.
      uint8_t flush[CP_CL_BYTES];
      build_cache_flush(flush, cp_num_cores_, VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
      r = cp_ring_write_(flush);
      if (r != VX_SUCCESS) {
        return r;
      }
      full_flushed();
    } else if (b[0] == CP_OPCODE_CACHE_FLUSH) {
        const bool sys = ((b[1] >> VX_CP_FLUSH_OP_SHIFT) & VX_FENCE_SYS) != 0;
      if (sys) {
        full_flushed();
      } else {
        l1_dirty_ = false;
        icache_live_ = false;
        icache_stale_ = false;
        }
    }
    return VX_SUCCESS;
}

vx_result_t Device::cp_llc_drop_() {
  uint64_t target = 0;
  bool lines = false;
  {
    std::lock_guard<std::mutex> g(cp_mu_);
    target = cp_expected_seqnum_;
    lines = llc_lines_;
  }
  if (!lines) {
    // The last full flush may still be in the ring behind another
    // queue's commands: wait for it, so its write-backs are done before
    // the caller remaps the pages. Returns at once on an idle ring.
    return cp_poll_seqnum_(target);
  }
  // cp_ring_append_ records the full flush; cp_submit_cl_ waits for it and
  // for everything ahead of it.
  uint8_t flush[CP_CL_BYTES];
  build_cache_flush(flush, cp_num_cores_, VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
  return cp_submit_cl_(flush);
}

vx_result_t Device::cp_ring_write_(const void* cl) {
    // Caller holds cp_mu_. Write one CL into the ring at the current tail —
    // a plain memcpy through the ring's CP-visible host pointer — then bump
    // tail + reserve the seqnum slot. No doorbell, no poll.
    const uint64_t ring_off = cp_tail_ & (CP_RING_SIZE - 1);
    if (ring_off + CP_CL_BYTES > CP_RING_SIZE)
        return VX_ERR_INVALID_VALUE;  // mid-CL ring wrap not yet supported
    std::memcpy(static_cast<uint8_t*>(cp_ring_.host_ptr) + ring_off,
                cl, CP_CL_BYTES);
    cp_tail_           += CP_CL_BYTES;
    cp_expected_seqnum_ += 1;
    // VORTEX_CP_TRACE=1 names every command as it is appended. Without it a
    // stall is only ever reported as a seqnum, and mapping that back to an
    // opcode means counting submissions by hand across three call sites.
    static const bool trace = []{
        const char* v = getenv("VORTEX_CP_TRACE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (trace) {
        const uint8_t* b = static_cast<const uint8_t*>(cl);
        uint64_t a0 = 0, a1 = 0;
        std::memcpy(&a0, b + 4,  sizeof(a0));
        std::memcpy(&a1, b + 12, sizeof(a1));
        printf("[VXCP] seq=%llu %-12s flags=0x%02x arg0=0x%llx arg1=0x%llx\n",
               (unsigned long long)cp_expected_seqnum_, cp_opcode_name(b[0]),
               b[1], (unsigned long long)a0, (unsigned long long)a1);
        fflush(stdout);
    }
    return VX_SUCCESS;
}

void Device::cp_batch_begin() {
    cp_mu_.lock();                       // held until cp_batch_end
    tls_batch_owner  = this;
    // Baseline target: an empty batch polls for an already-retired seqnum
    // and returns immediately.
    cp_batch_target_ = cp_expected_seqnum_;
}

vx_result_t Device::cp_batch_end() {
    auto* p = platform();
    const uint64_t target = cp_batch_target_;
    tls_batch_owner = nullptr;

    // Commit the staged tail once (the single doorbell for the whole batch),
    // while still holding cp_mu_ from cp_batch_begin. Release fence first so
    // the CP cannot read a stale ring entry (see cp_submit_cl_).
    std::atomic_thread_fence(std::memory_order_release);
    auto r = p->cp_reg_write(CP_Q_TAIL_LO, uint32_t(cp_tail_ & 0xFFFFFFFFu));
    if (r == VX_SUCCESS)
        r = p->cp_reg_write(CP_Q_TAIL_HI, uint32_t(cp_tail_ >> 32));
    cp_mu_.unlock();                     // release the batch lock before polling
    if (r != VX_SUCCESS) return r;

    // Poll Q_SEQNUM once for the last command in the batch.
    r = cp_poll_seqnum_(target);
    if (r != VX_SUCCESS) return r;
    // A descriptor the CP refused (it sets Q_ERROR and retires it unexecuted)
    // means the batch did not run as submitted.
    uint32_t qerr = 0;
    {
        std::lock_guard<std::mutex> g(cp_mu_);
        r = p->cp_reg_read(CP_Q_ERROR, &qerr);
    }
    if (r != VX_SUCCESS) {
        return r;
    }
    if (qerr != 0) {
        fprintf(stderr, "vortex: command processor refused a command (Q_ERROR=0x%x)\n", qerr);
        return VX_ERR_DEVICE_LOST;
    }
    // Report a page fault raised by any launch in the batch before treating
    // its results as valid (deferred from each in-batch cp_submit_launch).
    r = check_mmu_fault();
    if (r != VX_SUCCESS) {
        return r;
    }
    // Drain the console rings once for the whole batch (deferred from each
    // in-batch cp_submit_launch).
    return drain_cout();
}

vx_result_t Device::cp_submit_cl_(const void* cl, bool llc_clean) {
    auto* p = platform();

    // Batch mode: append only — cp_mu_ is already held for the batch, and
    // the single doorbell + poll happen in cp_batch_end. Only the thread that
    // owns the batch may take this path; anyone else must block on cp_mu_.
    if (tls_batch_owner == this) {
        auto r = cp_ring_append_(cl, llc_clean);
        if (r == VX_SUCCESS) cp_batch_target_ = cp_expected_seqnum_;
        return r;
    }

    uint64_t target;
    {
        // Hold cp_mu_ only through ring write + TAIL doorbell; release before
        // polling so concurrent CMD_EVENT_WAIT submitters can post SIGNALs that
        // unblock a stalled WAIT at the ring head.
        std::lock_guard<std::mutex> g(cp_mu_);

        // 1) Write the CL into the ring and reserve its seqnum.
        auto r = cp_ring_append_(cl, llc_clean);
        if (r != VX_SUCCESS) return r;
        target = cp_expected_seqnum_;

        // Release fence between the ring memcpy and the doorbell MMIO so
        // the CP cannot read a stale ring entry. The MMIO write is a
        // serializing UC store on x86 (sfence-equivalent), but on ARM /
        // RISC-V and on shells that map host_only BOs WB this fence is
        // required for correctness. Cheap on x86; matters everywhere else.
        std::atomic_thread_fence(std::memory_order_release);

        // 2) Commit the new tail. Atomic-pair: LO stages, HI commits both.
        r = p->cp_reg_write(CP_Q_TAIL_LO, uint32_t(cp_tail_ & 0xFFFFFFFFu));
        if (r != VX_SUCCESS) return r;
        r = p->cp_reg_write(CP_Q_TAIL_HI, uint32_t(cp_tail_ >> 32));
        if (r != VX_SUCCESS) return r;
    }   // release cp_mu_ — another submitter can now post its own command

    // 3) Poll Q_SEQNUM.
    //
    // COUT is drained post-launch only (see cp_submit_launch). The CP ring is
    // serial — a COUT CMD_MEM_READ posted here would queue behind the very
    // command being waited on; mid-launch draining is not possible on a
    // single-queue CP. A kernel that overruns its COUT ring within one launch
    // back-pressures until the launch ends.
    return cp_poll_seqnum_(target);
}

// Shared by both submit paths. See the declaration in vortex2_internal.h for
// why this is one function rather than two copies of the loop.
vx_result_t Device::cp_poll_seqnum_(uint64_t target) {
    auto* p = platform();
    const auto   t_start   = std::chrono::steady_clock::now();
    const char*  to_env    = getenv("VORTEX_CP_POLL_TIMEOUT_S");
    const double timeout_s = to_env ? atof(to_env) : 0.0;   // 0 = warn only
    bool warned = false;

    for (;;) {
        uint32_t seqnum32 = 0;
        vx_result_t r;
        {
            // Reacquire cp_mu_ around each individual MMIO read so simx's
            // tick() (which mutates simulator state) and concurrent posts from
            // other queues don't race; this still leaves a window between
            // iterations for other submitters to come in.
            std::lock_guard<std::mutex> g(cp_mu_);
            r = p->cp_reg_read(CP_Q_SEQNUM, &seqnum32);
        }
        if (r != VX_SUCCESS) return r;
        // Q_SEQNUM is a 32-bit window on the CP's 64-bit retire counter (the
        // regfile publishes no high half), so the comparison has to be modulo
        // 2^32. Widening the register instead makes every target past 4 G
        // commands permanently unreachable, which presents as a hang.
        if (int32_t(seqnum32 - uint32_t(target)) >= 0) return VX_SUCCESS;

        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();

        if (!warned && elapsed > 10.0) {
            warned = true;
            uint32_t status = 0, qerr = 0, ctrl = 0;
            // Whole per-queue block as well. The interesting stall reports
            // CP_CTRL=1, CP_STATUS=0, Q_ERROR=0, Q_SEQNUM=0 with a non-zero
            // target -- the CP is enabled, reports no error, and is IDLE while
            // a command sits unretired. It is not failing a descriptor, it
            // never fetches one. That splits into exactly two causes, and only
            // the queue block can tell them apart:
            //   RING_BASE/HEAD/CMPL all zero -> the setup writes never landed.
            //   RING_BASE plausible, TAIL==0 -> the doorbell never landed.
            //   both plausible               -> the CP cannot master to that
            //                                   address (bus-address problem,
            //                                   not a register problem).
            uint32_t rb_lo = 0, rb_hi = 0, hd_lo = 0, hd_hi = 0;
            uint32_t cm_lo = 0, cm_hi = 0, rsz = 0, qctl = 0;
            uint32_t tl_lo = 0, tl_hi = 0;
            {
                std::lock_guard<std::mutex> g(cp_mu_);
                (void)p->cp_reg_read(CP_REG_STATUS,       &status);
                (void)p->cp_reg_read(CP_Q_ERROR,          &qerr);
                (void)p->cp_reg_read(CP_REG_CTRL,         &ctrl);
                (void)p->cp_reg_read(CP_Q_RING_BASE_LO,   &rb_lo);
                (void)p->cp_reg_read(CP_Q_RING_BASE_HI,   &rb_hi);
                (void)p->cp_reg_read(CP_Q_HEAD_ADDR_LO,   &hd_lo);
                (void)p->cp_reg_read(CP_Q_HEAD_ADDR_HI,   &hd_hi);
                (void)p->cp_reg_read(CP_Q_CMPL_ADDR_LO,   &cm_lo);
                (void)p->cp_reg_read(CP_Q_CMPL_ADDR_HI,   &cm_hi);
                (void)p->cp_reg_read(CP_Q_RING_SIZE_LOG2, &rsz);
                (void)p->cp_reg_read(CP_Q_CONTROL,        &qctl);
                (void)p->cp_reg_read(CP_Q_TAIL_LO,        &tl_lo);
                (void)p->cp_reg_read(CP_Q_TAIL_HI,        &tl_hi);
            }
            printf("[VXDRV] Warning: CP has not retired a command in %.0fs.\n"
                   "[VXDRV]   Q_SEQNUM=%u target=%llu CP_CTRL=0x%08x "
                   "CP_STATUS=0x%08x Q_ERROR=0x%08x\n"
                   "[VXDRV]   RING_BASE=0x%08x%08x HEAD_ADDR=0x%08x%08x "
                   "CMPL_ADDR=0x%08x%08x\n"
                   "[VXDRV]   RING_SIZE_LOG2=%u Q_CONTROL=0x%08x "
                   "Q_TAIL=0x%08x%08x\n"
                   "[VXDRV]   The ring was accepted but nothing is executing. "
                   "Set VORTEX_CP_POLL_TIMEOUT_S=<sec> to abort instead of "
                   "spinning.\n",
                   elapsed, seqnum32, (unsigned long long)target,
                   ctrl, status, qerr,
                   rb_hi, rb_lo, hd_hi, hd_lo, cm_hi, cm_lo,
                   rsz, qctl, tl_hi, tl_lo);
            fflush(stdout);
        }
        if (timeout_s > 0.0 && elapsed > timeout_s) {
            printf("[VXDRV] Error: CP poll timed out after %.0fs "
                   "(Q_SEQNUM=%u target=%llu)\n",
                   elapsed, seqnum32, (unsigned long long)target);
            fflush(stdout);
            return VX_ERR_DEVICE_LOST;
        }
    #ifdef SCOPE
        // Drain the SCOPE tap rings continuously so the on-chip ring pauses
        // capture only briefly. Best-effort.
        (void)vx_scope_drain();
    #endif
        // No host sleep: each MMIO read already ticks sim cycles.
    }
}

vx_result_t Device::cp_submit_dcr_write(uint32_t addr, uint32_t value) {
    // CMD_DCR_WRITE on-wire layout (cmd_size=20):
    //   bytes 0..3   header  { opcode=0x04, flags=0, reserved=0 }
    //   bytes 4..11  arg0    DCR addr
    //   bytes 12..19 arg1    DCR value
    // Rest of CL is padded with zeros (NOP sentinel for the unpacker).
    uint8_t cl[CP_CL_BYTES] = {0};
    uint32_t* p32 = reinterpret_cast<uint32_t*>(cl);
    p32[0] = CP_OPCODE_DCR_WR;
    p32[1] = addr;
    p32[3] = value;
    return cp_submit_cl_(cl);
}

vx_result_t Device::cp_submit_event_wait(const CpWait& wait) {
    // CMD_EVENT_WAIT on-wire layout (cmd_size=28): header { opcode, flags,
    // reserved }, arg0 the word's address, arg1 the value, arg2[1:0] the op.
    uint8_t cl[CP_CL_BYTES] = {0};
    const uint64_t op = uint64_t(wait.op);
    cl[0] = CP_OPCODE_EVT_WAIT;
    std::memcpy(cl + 4,  &wait.addr, sizeof(wait.addr));
    std::memcpy(cl + 12, &wait.value, sizeof(wait.value));
    std::memcpy(cl + 20, &op, sizeof(op));
    return cp_submit_cl_(cl);
}

vx_result_t Device::cp_submit_present(uint64_t addr, uint32_t pitch, uint32_t flags,
                                      const CpWait* wait) {
    // The display engine reads device memory beneath every cache, like a
    // device-memory transfer, so the frame's writes are flushed to memory
    // first. A CP DMA that is a client of the last-level cache leaves that
    // cache untracked, so then every present flushes it.
    if (!cp_display_) {
        return VX_ERR_NOT_SUPPORTED;
    }
    cp_batch_begin();
    vx_result_t r = VX_SUCCESS;
    if (wait != nullptr) {
        r = cp_submit_event_wait(*wait);
    }
    if (r == VX_SUCCESS && (l1_dirty_ || llc_dirty_ || cp_dma_llc_client_)) {
        uint8_t flush[CP_CL_BYTES];
        build_cache_flush(flush, cp_num_cores_, VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
        r = cp_submit_cl_(flush);
    }
    // FLIP_CTRL is written on every present: the engine samples it when
    // FB_ADDR0 arms the flip, so each present states its own kind.
    if (r == VX_SUCCESS) {
        r = cp_submit_dcr_write(VX_DCR_DISP_FLIP_CTRL,
                                (flags & VX_PRESENT_FLAG_IMMEDIATE) ? 1u : 0u);
    }
    if (r == VX_SUCCESS) {
        r = cp_submit_dcr_write(VX_DCR_DISP_FB_PITCH, pitch);
    }
    if (r == VX_SUCCESS) {
        r = cp_submit_dcr_write(VX_DCR_DISP_FB_ADDR1, uint32_t(addr >> 32));
    }
    if (r == VX_SUCCESS) {
        r = cp_submit_dcr_write(VX_DCR_DISP_FB_ADDR0, uint32_t(addr & 0xFFFFFFFFu));
    }
    auto r2 = cp_batch_end();
    return (r != VX_SUCCESS) ? r : r2;
}

vx_result_t Device::ensure_mmu_satp() {
    // Device MMU SATP (shared walker complex) — same value the kernel's
    // own csrw satp derives at CTA entry. It cannot be written at open
    // (the ring is not live yet), so it is queue-ordered ahead of the
    // first launch that could translate, on every launch path.
    if (!vm_enabled_ || mmu_satp_programmed_.load(std::memory_order_acquire)) {
        return VX_SUCCESS;
    }
    return commit_mmu_satp();
}

vx_result_t Device::commit_mmu_satp() {
    // The SATP_HI write commits the address space and flushes every TLB
    // level. The command processor executes it in ring order, so it lands
    // after the page-table writes queued before it and ahead of every launch
    // queued after it.
    const uint64_t satp = vm_mgr_->satp();
    auto r = cp_submit_dcr_write(VX_DCR_MMU_SATP_LO, uint32_t(satp & 0xFFFFFFFFu));
    if (r != VX_SUCCESS) {
        return r;
    }
    r = cp_submit_dcr_write(VX_DCR_MMU_SATP_HI, uint32_t(satp >> 32));
    if (r != VX_SUCCESS) {
        return r;
    }
    mmu_satp_programmed_.store(true, std::memory_order_release);
    return VX_SUCCESS;
}

vx_result_t Device::cp_submit_launch() {
    {
        auto r = ensure_mmu_satp();
        if (r != VX_SUCCESS) {
            return r;
        }
    }
    // CMD_LAUNCH on-wire layout (cmd_size=12):
    //   bytes 0..3   header  { opcode=0x06, flags=0, reserved=0 }
    //   bytes 4..11  arg0    unused
    uint8_t cl[CP_CL_BYTES] = {0};
    cl[0] = CP_OPCODE_LAUNCH;
    auto r = cp_submit_cl_(cl);
    if (r != VX_SUCCESS) return r;
    // A page fault tears the launch down mid-flight: its results are
    // meaningless, so report the fault instead of flushing them out.
    r = check_mmu_fault();
    if (r != VX_SUCCESS) {
        return r;
    }
    // The kernel-boundary cache flush (ACQUIRE_MEM model) is posted by the
    // next command that needs it (see cp_ring_append_). In a batch the
    // launch has only been appended, not retired — defer the COUT drain to
    // cp_batch_end (one drain for the whole sequence).
    if (tls_batch_owner == this) return VX_SUCCESS;
    // Final COUT drain: the console rings live in the uncached IO aperture,
    // and a launch completes only once its stores have left the device.
    return drain_cout();
}

vx_result_t Device::check_mmu_fault() {
    // In a batch nothing has retired yet — the check runs once at
    // cp_batch_end, where the DCR read observes the whole batch. Only the
    // batch-owning thread defers (the flag this test replaced could not
    // distinguish owner from bystander).
    if (!vm_enabled_ || !mmu_fault_report_ || tls_batch_owner == this) {
        return VX_SUCCESS;
    }
    uint32_t info = 0;
    auto r = cp_submit_dcr_read(VX_DCR_MMU_FAULT_INFO, 0, &info);
    if (r != VX_SUCCESS) {
        return r;
    }
    if (0 == (info & VX_MMU_FAULT_VALID)) {
        return VX_SUCCESS;
    }
    // The VA is diagnostic only: a failed read still leaves a reported fault.
    uint32_t va_lo = 0, va_hi = 0;
    (void)cp_submit_dcr_read(VX_DCR_MMU_FAULT_VA, 0, &va_lo);
    (void)cp_submit_dcr_read(VX_DCR_MMU_FAULT_VA_HI, 0, &va_hi);
    // Drop the report now it has been read, so the next launch starts clean.
    (void)cp_submit_dcr_write(VX_DCR_MMU_FAULT_INFO, 0);
    static const char* const kAccess[] = {"read", "write", "fetch", "reserved"};
    uint32_t access = (info & VX_MMU_FAULT_ACCESS) >> VX_MMU_FAULT_ACCESS_SH;
    fprintf(stderr, "vortex: device page fault on %s%s in page 0x%lx\n",
            kAccess[access], (info & VX_MMU_FAULT_AMO) ? " (atomic)" : "",
            (unsigned long)(((uint64_t)va_hi << 32) | va_lo));
    return VX_ERR_DEVICE_LOST;
}

vx_result_t Device::cp_submit_launch_qmd(uint64_t qmd_addr) {
    // CMD_LAUNCH_QMD on-wire layout (cmd_size=12):
    //   bytes 0..3   header  { opcode=0x0B, flags=0, reserved=0 }
    //   bytes 4..11  arg0    QMD descriptor device address
    // The CP reads the in-memory KMU descriptor (a {count,(addr,value)...}
    // list the caller staged) and replays it before pulsing start — one ring
    // command in place of the ~18 CMD_DCR_WRITEs a plain launch costs. Same
    // COUT-drain discipline as cp_submit_launch.
    uint8_t cl[CP_CL_BYTES] = {0};
    auto r = ensure_mmu_satp();
    if (r != VX_SUCCESS) {
        return r;
    }
    cl[0] = CP_OPCODE_LAUNCH_QMD;
    std::memcpy(cl + 4, &qmd_addr, sizeof(qmd_addr));
    r = cp_submit_cl_(cl);
    if (r != VX_SUCCESS) return r;
    r = check_mmu_fault();
    if (r != VX_SUCCESS) {
        return r;
    }
    if (tls_batch_owner == this) return VX_SUCCESS;
    return drain_cout();
}

vx_result_t Device::cp_submit_draw(uint64_t desc_addr) {
    // CMD_DRAW on-wire layout (cmd_size=12):
    //   bytes 0..3   header  { opcode=0x0C, flags=0, reserved=0 }
    //   bytes 4..11  arg0    draw descriptor device address
    // The CP reads the resident descriptor ({num_steps, 28-byte cmd steps...})
    // and executes the embedded bundle in order — draining each launch (the
    // inter-stage barrier) on-device. The descriptor's per-stage CACHE_FLUSH
    // steps make results coherent; a final COUT drain mirrors cp_submit_launch_qmd.
    auto r = ensure_mmu_satp();
    if (r != VX_SUCCESS) {
        return r;
    }
    uint8_t cl[CP_CL_BYTES] = {0};
    cl[0] = CP_OPCODE_DRAW;
    std::memcpy(cl + 4, &desc_addr, sizeof(desc_addr));
    r = cp_submit_cl_(cl);
    if (r != VX_SUCCESS) return r;
    r = check_mmu_fault();
    if (r != VX_SUCCESS) {
        return r;
    }
    if (tls_batch_owner == this) return VX_SUCCESS;
    return drain_cout();
}

vx_result_t Device::cp_submit_launch_indirect(uint64_t ild_addr, bool launches) {
    // CMD_LAUNCH_INDIRECT on-wire layout (cmd_size=12):
    //   bytes 0..3   header  { opcode=0x0D, flags=0, reserved=0 }
    //   bytes 4..11  arg0    indirect launch descriptor device address
    // The kernel-boundary flush ahead of it, and after it, is posted by
    // cp_ring_append_ as for any launch.
    auto r = ensure_mmu_satp();
    if (r != VX_SUCCESS) {
        return r;
    }
    uint8_t cl[CP_CL_BYTES] = {0};
    cl[0] = CP_OPCODE_LAUNCH_IND;
    std::memcpy(cl + 4, &ild_addr, sizeof(ild_addr));
    r = cp_submit_cl_(cl);
    if (r != VX_SUCCESS || !launches) {
        return r;
    }
    r = check_mmu_fault();
    if (r != VX_SUCCESS) {
        return r;
    }
    if (tls_batch_owner == this) {
        return VX_SUCCESS;
    }
    return drain_cout();
}

vx_result_t Device::cp_submit_dcr_read(uint32_t addr, uint32_t tag,
                                       uint32_t* out_value) {
    if (!out_value) return VX_ERR_INVALID_VALUE;
    // CMD_DCR_READ on-wire layout (cmd_size=20):
    //   bytes 0..3   header  { opcode=0x05, flags=0, reserved=0 }
    //   bytes 4..11  arg0    DCR addr (low 12 bits used)
    //   bytes 12..19 arg1    tag (data on the DCR bus; e.g. core index
    //                        for VX_DCR_BASE_CACHE_FLUSH)
    uint8_t cl[CP_CL_BYTES] = {0};
    uint32_t* p32 = reinterpret_cast<uint32_t*>(cl);
    p32[0] = CP_OPCODE_DCR_RD;
    p32[1] = addr;
    p32[3] = tag;
    auto r = cp_submit_cl_(cl);
    if (r != VX_SUCCESS) return r;
    // Pick up the response from the CP regfile: VX_cp_dcr_proxy latches
    // it on Q_LAST_DCR_RSP at the same offset as the engine's retire.
    return platform()->cp_reg_read(CP_Q_LAST_DCR_RSP, out_value);
}

// CMD_EVENT_SIGNAL / CMD_EVENT_WAIT (opcodes 0x08 / 0x09) are not used for
// timeline events: on a single in-order CP ring shared by every queue, a
// blocking device-side wait at the ring head stalls all commands behind it —
// including a producer's signal posted from another queue — so cross-queue
// wait-before-signal deadlocks. Timeline events are resolved host-side instead
// (see Event / Queue::enqueue_wait_value). Device-side semaphores can return
// once the CP exposes independent rings per queue. The one device-side wait is
// on the display engine's vblank record (cp_submit_event_wait), which the
// engine advances on its own.

// ============================================================================
// CP-driven host<->device DMA (CMD_MEM_*)
// ============================================================================

vx_result_t Device::cp_submit_mem_(uint8_t opcode, uint64_t arg0,
                                   uint64_t arg1, uint64_t arg2,
                                   bool physical, bool llc_clean) {
    // CMD_MEM_* on-wire layout (cmd_size=28):
    //   bytes 0..3   header  { opcode, flags, reserved=0 }
    //   bytes 4..11  arg0    dst address
    //   bytes 12..19 arg1    src address
    //   bytes 20..27 arg2    size in bytes
    uint8_t cl[CP_CL_BYTES] = {0};
    cl[0] = opcode;
    cl[1] = physical ? CP_MEM_FLAG_PHYSICAL : 0;   // skip CP-DMA VM translation
    std::memcpy(cl + 4,  &arg0, sizeof(arg0));
    std::memcpy(cl + 12, &arg1, sizeof(arg1));
    std::memcpy(cl + 20, &arg2, sizeof(arg2));
    return cp_submit_cl_(cl, llc_clean);
}

vx_result_t Device::cp_submit_mem_copy(uint64_t dst, uint64_t src,
                                       uint64_t size) {
    if (size == 0 || dst == src) return VX_SUCCESS;
    return cp_submit_mem_(CP_OPCODE_MEM_COPY, dst, src, size);
}

vx_result_t Device::cp_submit_mem_write(uint64_t dev_dst, const void* host_src,
                                        uint64_t size, bool physical, bool llc_clean) {
    if (size == 0)  return VX_SUCCESS;
    if (!host_src)  return VX_ERR_INVALID_VALUE;
    // Stage through a bounded CP-visible host buffer, one chunk at a time:
    // a backend can cap a single host allocation well below a large upload
    // (an acceleration structure runs to GBs). Each chunk is a plain memcpy
    // through the host pointer, then a CP DMA to device memory. `physical`
    // (set for page-table writes) tells the CP DMA to skip VM translation.
    HostMem staging;
    auto r = host_alloc(std::min(size, CP_STAGING_CHUNK), &staging);
    if (r != VX_SUCCESS) return r;
    auto src = static_cast<const uint8_t*>(host_src);
    for (uint64_t off = 0; off < size && r == VX_SUCCESS; off += CP_STAGING_CHUNK) {
        const uint64_t n = std::min(size - off, CP_STAGING_CHUNK);
        std::memcpy(staging.host_ptr, src + off, n);
        // Make the fill visible to the CP before the command that reads it can
        // be fetched. On shadowing backends this is the ONLY push of this
        // region: the backend's doorbell publish deliberately does not touch
        // generic regions (a blanket publish can push a half-filled or stale
        // shadow over device bytes another agent owns).
        r = platform()->host_mem_push(staging.cp_addr);
        if (r == VX_SUCCESS)
            r = cp_submit_mem_(CP_OPCODE_MEM_WRITE, dev_dst + off,
                               staging.cp_addr, n, physical, llc_clean);
    }
    host_free(staging.cp_addr);
    return r;
}

vx_result_t Device::cp_submit_mem_read(void* host_dst, uint64_t dev_src,
                                       uint64_t size, bool physical) {
    if (size == 0)  return VX_SUCCESS;
    if (!host_dst)  return VX_ERR_INVALID_VALUE;
    // Have the CP DMA device->host into a bounded CP-visible host staging
    // buffer chunk by chunk (see cp_submit_mem_write), copying each back.
    HostMem staging;
    auto r = host_alloc(std::min(size, CP_STAGING_CHUNK), &staging);
    if (r != VX_SUCCESS) return r;
    auto dst = static_cast<uint8_t*>(host_dst);
    for (uint64_t off = 0; off < size && r == VX_SUCCESS; off += CP_STAGING_CHUNK) {
        const uint64_t n = std::min(size - off, CP_STAGING_CHUNK);
        r = cp_submit_mem_(CP_OPCODE_MEM_READ, staging.cp_addr, dev_src + off,
                           n, physical);
        // The CP wrote the staging region; on a backend that shadows CP
        // memory the host copy is stale until pulled. The submit's Q_SEQNUM
        // poll has already fenced on the completion line, so the pull reads
        // settled bytes.
        if (r == VX_SUCCESS)
            r = platform()->host_mem_pull(staging.cp_addr);
        if (r == VX_SUCCESS)
            std::memcpy(dst + off, staging.host_ptr, n);
    }
    host_free(staging.cp_addr);
    return r;
}

// ============================================================================
// CP-visible host memory + device-memory allocation + caps (common core).
// ============================================================================

vx_result_t Device::host_alloc(uint64_t size, HostMem* out) {
    void* hp = nullptr;
    uint64_t ca = 0;
    auto r = platform_->host_mem_alloc(size, &hp, &ca);
    if (r != VX_SUCCESS) return r;
    *out = HostMem{hp, ca, size};
    return VX_SUCCESS;
}

void Device::host_free(uint64_t cp_addr) {
    platform_->host_mem_free(cp_addr);
}

vx_result_t Device::mem_alloc(uint64_t size, uint32_t flags,
                              uint64_t* out_addr) {
    if (!out_addr || size == 0) return VX_ERR_INVALID_VALUE;
    // Neither the cores nor the CP's device-side DMA reach host memory, so a
    // host-memory buffer could serve no kernel or copy.
    if (flags & VX_MEM_HOST) return VX_ERR_INVALID_VALUE;
    if (flags & VX_MEM_SPARSE) {
        if (!vm_mgr_) {
            return VX_ERR_NOT_SUPPORTED;
        }
        // A sparse buffer's pages are minted VAs, bound read-write: a fixed
        // physical address is a contradiction, other access is not supported.
        if (flags & VX_MEM_PHYS) {
          return VX_ERR_INVALID_VALUE;
        }
        if ((flags & VX_MEM_READ_WRITE) != VX_MEM_READ_WRITE) {
          return VX_ERR_NOT_SUPPORTED;
        }
        const uint64_t asize = (size + VX_VM_PAGE_SIZE - 1) & ~uint64_t(VX_VM_PAGE_SIZE - 1);
        {
            std::lock_guard<std::mutex> g(vm_mu_);
            if (vm_mgr_->reserve_sparse(asize, out_addr) != 0) {
                return VX_ERR_OUT_OF_DEVICE_MEMORY;
            }
        }
        std::lock_guard<std::mutex> g(mu_);
        sparse_[*out_addr] = asize;
        return VX_SUCCESS;
    }
    // Under VM the page table is the protection structure, so a page must
    // belong to one buffer: two sub-page allocations sharing a page can
    // only carry one set of PTE permissions, and the second buffer would
    // silently inherit the first's. ALLOC_BASE_ADDR is page-aligned, so
    // rounding the size keeps every base page-aligned too.
    const uint64_t gran = vm_mgr_ ? uint64_t(VX_VM_PAGE_SIZE)
                                  : uint64_t(CACHE_BLOCK_SIZE);
    const uint64_t asize = (size + gran - 1) & ~(gran - 1);
    // Route PHYS allocations to the pinned slab when configured; everything
    // else comes from global_mem_. PHYS exhaustion is a hard fail
    // (VX_ERR_OUT_OF_DEVICE_MEMORY) — silent fallback to the paged pool
    // would cause PA fragmentation in the identity-mapped region.
    const bool from_pinned = (flags & VX_MEM_PHYS) && pinned_mem_;
    {
        std::lock_guard<std::mutex> g(mu_);
        auto& alloc = from_pinned ? *pinned_mem_ : global_mem_;
        if (alloc.allocate(asize, out_addr) != 0)
            return VX_ERR_OUT_OF_DEVICE_MEMORY;
    }
    // Without the slab (size 0, or a runtime built without VM), a PHYS
    // buffer's PA comes from global_mem_, whose addresses minted VAs take too:
    // a PA whose identity VAs a minted buffer holds is kept aside and the next
    // one tried; the ones kept aside go back once one fits.
    if ((flags & VX_MEM_PHYS) && !from_pinned && vm_mgr_) {
      std::vector<uint64_t> taken;
      vx_result_t rc = VX_SUCCESS;
      for (;;) {
        {
          std::lock_guard<std::mutex> g(vm_mu_);
          if (vm_mgr_->identity_map_available(*out_addr, asize)) {
            break;
          }
        }
        taken.push_back(*out_addr);
        std::lock_guard<std::mutex> g(mu_);
        if (global_mem_.allocate(asize, out_addr) != 0) {
          rc = VX_ERR_OUT_OF_DEVICE_MEMORY;
          break;
        }
      }
      std::lock_guard<std::mutex> g(mu_);
      for (auto pa : taken) {
        global_mem_.release(pa);
      }
      if (rc != VX_SUCCESS) {
        return rc;
      }
    }
    if (platform_->dev_mem_map(*out_addr, asize) != VX_SUCCESS) {
        std::lock_guard<std::mutex> g(mu_);
        (from_pinned ? *pinned_mem_ : global_mem_).release(*out_addr);
        return VX_ERR_OUT_OF_DEVICE_MEMORY;
    }
    // VM: *out_addr is a PA. VX_MEM_PHYS keeps it (identity-mapped so the
    // kernel reaches it at VA==PA); otherwise mint a fresh VA + install
    // PTEs so the kernel's MMU and the CP DMA both translate it. vm_mgr_ is
    // non-null iff the device reported an MMU at vx_device_open.
    if (vm_mgr_) {
        const uint64_t pa = *out_addr;
        int rc;
        {
            std::lock_guard<std::mutex> g(vm_mu_);
            bool mapped = false;
            rc = (flags & VX_MEM_PHYS)
                   ? vm_mgr_->install_identity_map(*out_addr, asize)
                   : vm_mgr_->phy_to_virt_map(asize, out_addr, flags, &mapped);
            if (rc == 0 && mapped) {
                vm_maps_[*out_addr] = asize;
            }
        }
        if (rc != 0) {
            std::lock_guard<std::mutex> g(mu_);
            (from_pinned ? *pinned_mem_ : global_mem_).release(pa);
            return VX_ERR_INVALID_VALUE;
        }
    }
    return VX_SUCCESS;
}

vx_result_t Device::mem_import(void *host_ptr, uint64_t size, uint32_t flags,
                               uint64_t *out_addr) {
  if (!host_ptr || !out_addr || size == 0) {
    return VX_ERR_INVALID_VALUE;
  }
  const uint64_t page = RAM_PAGE_SIZE;
  if (reinterpret_cast<uintptr_t>(host_ptr) & (page - 1)) {
    return VX_ERR_INVALID_VALUE;
  }
  // The device reaches an imported page through the host page itself, so
  // the range gets pages of its own: no other buffer may share one.
  const uint64_t asize = (size + page - 1) & ~(page - 1);
  const bool from_pinned = (flags & VX_MEM_PHYS) && pinned_mem_;
  uint64_t pa = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    auto &alloc = from_pinned ? *pinned_mem_ : global_mem_;
    if (alloc.allocate_pages(asize, &pa) != 0) {
      return VX_ERR_OUT_OF_DEVICE_MEMORY;
    }
  }
  auto release = [&]() {
    std::lock_guard<std::mutex> g(mu_);
    auto &alloc = from_pinned ? *pinned_mem_ : global_mem_;
    alloc.release(pa);
  };
  // The pages may have backed an earlier buffer, and the last-level cache
  // may still hold its lines: a clean one would serve the device that
  // buffer's bytes in place of the host's, and a dirty one would later be
  // written back over them. Drop them while the pages are still the
  // device's own, so a write-back lands there and not in the host's memory.
  vx_result_t r = cp_llc_drop_();
  if (r != VX_SUCCESS) {
    release();
    return r;
  }
  {
    // The backend remaps device memory, which the CP's DMA and the running
    // device read; cp_mu_ keeps the CP from ticking meanwhile.
    std::lock_guard<std::mutex> g(cp_mu_);
    r = platform_->mem_import(pa, host_ptr, asize);
  }
  if (r != VX_SUCCESS) {
    release();
    return r;
  }
  uint64_t addr = pa;
  if (vm_mgr_) {
    std::lock_guard<std::mutex> g(vm_mu_);
    bool mapped = false;
    int rc = (flags & VX_MEM_PHYS)
                 ? vm_mgr_->install_identity_map(pa, asize)
                 : vm_mgr_->phy_to_virt_map(asize, &addr, flags, &mapped);
    if (rc != 0) {
      std::lock_guard<std::mutex> gc(cp_mu_);
      platform_->mem_unimport(pa, asize);
      release();
      return VX_ERR_INVALID_VALUE;
    }
    if (mapped) {
      vm_maps_[addr] = asize;
    }
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    imports_[addr] = {pa, asize};
    ++num_imports_;
  }
  *out_addr = addr;
  return VX_SUCCESS;
}

vx_result_t Device::mem_reserve(uint64_t addr, uint64_t size, uint32_t flags) {
    (void)flags;
    if (size == 0) {
        return VX_ERR_INVALID_VALUE;
    }
    // A sparse buffer has no memory at a caller-chosen address: only mem_alloc
    // makes one.
    if (flags & VX_MEM_SPARSE) {
      return VX_ERR_INVALID_VALUE;
    }
    // Page-granular under VM for the same reason as mem_alloc: a reservation
    // that ends mid-page would put a later allocation in the same page and
    // hand it the reservation's permissions. The base is rounded down so the
    // requested range stays covered.
    const uint64_t gran = vm_mgr_ ? uint64_t(VX_VM_PAGE_SIZE)
                                  : uint64_t(CACHE_BLOCK_SIZE);
    const uint64_t abase = addr & ~(gran - 1);
    const uint64_t asize = ((addr - abase) + size + gran - 1) & ~(gran - 1);
    addr = abase;
    // Caller-chosen PA: dispatch by address to whichever allocator owns
    // the range. The pinned slab sits at [pinned_base_, pinned_base_ +
    // pinned_size_); everything else is in global_mem_. reserve() on the
    // wrong pool would unconditionally fail, so picking the right one
    // here lets reservations into the pinned slab succeed.
    const bool in_pinned = pinned_mem_
        && addr >= pinned_base_
        && addr + asize <= pinned_base_ + pinned_size_;
    {
        std::lock_guard<std::mutex> g(mu_);
        auto& alloc = in_pinned ? *pinned_mem_ : global_mem_;
        if (alloc.reserve(addr, asize) != 0)
            return VX_ERR_INVALID_VALUE;
    }
    if (platform_->dev_mem_map(addr, asize) != VX_SUCCESS) {
        std::lock_guard<std::mutex> g(mu_);
        (in_pinned ? *pinned_mem_ : global_mem_).release(addr);
        return VX_ERR_OUT_OF_DEVICE_MEMORY;
    }
    // VM: a reserved region sits at a caller-chosen PA — identity-map it
    // (VA == PA) so the kernel reaches it at the same address.
    if (vm_mgr_) {
        int rc;
        {
            std::lock_guard<std::mutex> g(vm_mu_);
            rc = vm_mgr_->install_identity_map(addr, asize);
        }
        if (rc != 0) {
            std::lock_guard<std::mutex> g(mu_);
            (in_pinned ? *pinned_mem_ : global_mem_).release(addr);
            return VX_ERR_INVALID_VALUE;
        }
    }
    return VX_SUCCESS;
}

vx_result_t Device::mem_bind(uint64_t addr, bool bound, uint64_t mem_addr,
                             uint64_t size) {
    const uint64_t page = VX_VM_PAGE_SIZE;
    if (!vm_mgr_) {
        return VX_ERR_NOT_SUPPORTED;
    }
    if ((addr | mem_addr | size) & (page - 1)) {
        return VX_ERR_INVALID_VALUE;
    }
    // Only a sparse reservation's pages are rebound: any other mapped page
    // belongs to memory of its own (a buffer the flag alone made sparse,
    // vx_buffer_reserve's identity pages).
    {
      std::lock_guard<std::mutex> g(mu_);
      auto it = sparse_.upper_bound(addr);
      if (it == sparse_.begin()) {
        return VX_ERR_INVALID_VALUE;
      }
      --it;
      if (addr + size < addr || addr + size > it->first + it->second) {
        return VX_ERR_INVALID_VALUE;
      }
    }
    std::lock_guard<std::mutex> g(vm_mu_);
    // Every page is checked before any is rewritten, so a bind either applies
    // whole or leaves the page table as it was.
    std::vector<uint64_t> pas(size / page, 0);
    for (uint64_t i = 0; i < pas.size(); ++i) {
        if (!vm_mgr_->bindable(addr + i * page)) {
            return VX_ERR_INVALID_VALUE;
        }
        if (bound) {
            try {
                pas[i] = vm_mgr_->page_table_walk(mem_addr + i * page);
            } catch (...) {
                return VX_ERR_INVALID_VALUE;
            }
        }
    }
    for (uint64_t i = 0; i < pas.size(); ++i) {
        vm_mgr_->bind_page(addr + i * page, bound, pas[i]);
    }
    if (vm_mgr_->flush() != 0) {
        return VX_ERR_INVALID_VALUE;
    }
    // The TLBs may hold the old translations: commit satp behind the PTE
    // writes, which flushes every level before any later launch.
    return vm_enabled_ ? commit_mmu_satp() : VX_SUCCESS;
}

vx_result_t Device::mem_place(uint64_t hint, uint64_t size, uint32_t flags,
                              uint64_t* out_addr) {
    if (!out_addr || size == 0) {
        return VX_ERR_INVALID_VALUE;
    }
    const uint64_t gran = vm_mgr_ ? uint64_t(VX_VM_PAGE_SIZE)
                                  : uint64_t(CACHE_BLOCK_SIZE);
    bool hint_free = (hint & (gran - 1)) == 0;
    if (hint_free) {
        const uint64_t asize = (size + gran - 1) & ~(gran - 1);
        {
            std::lock_guard<std::mutex> g(mu_);
            hint_free = global_mem_.available(hint, asize);
        }
        if (hint_free && vm_mgr_) {
            std::lock_guard<std::mutex> g(vm_mu_);
            hint_free = vm_mgr_->identity_map_available(hint, asize);
        }
    }
    // A concurrent allocation can still take the hint after the check; the
    // reservation then fails and the range comes from the heap like a miss.
    if (hint_free && this->mem_reserve(hint, size, flags) == VX_SUCCESS) {
        *out_addr = hint;
        return VX_SUCCESS;
    }
    return this->mem_alloc(size, flags, out_addr);
}

vx_result_t Device::mem_free(uint64_t addr) {
  bool is_import = false;
  std::pair<uint64_t, uint64_t> import;
    uint64_t sparse_size = 0;
    {
        std::lock_guard<std::mutex> g(mu_);
        auto it = sparse_.find(addr);
        if (it != sparse_.end()) {
            sparse_size = it->second;
            sparse_.erase(it);
        }
    }
    if (sparse_size != 0) {
        std::lock_guard<std::mutex> g(vm_mu_);
        if (vm_mgr_->release_sparse(addr, sparse_size) != 0) {
            return VX_ERR_INVALID_VALUE;
        }
        return vm_enabled_ ? commit_mmu_satp() : VX_SUCCESS;
    }
    {
      std::lock_guard<std::mutex> g(mu_);
      auto it = imports_.find(addr);
      if (it != imports_.end()) {
        is_import = true;
        import = it->second;
        imports_.erase(it);
        --num_imports_;
      }
    }
    if (is_import) {
      std::lock_guard<std::mutex> g(cp_mu_);
      platform_->mem_unimport(import.first, import.second);
    }
    // VM: `addr` is a VA — resolve to the PA the allocator handed out.
    vx_result_t committed = VX_SUCCESS;
    if (vm_mgr_) {
        std::lock_guard<std::mutex> g(vm_mu_);
        const uint64_t va = addr;
        try { addr = vm_mgr_->page_table_walk(addr); }
        catch (...) { /* already unmapped — fall through to release */ }
        // The pages go back to the pool: their translations go too, or a
        // later buffer on the same pages would inherit this one's VAs, and a
        // later VA reservation could land on them. The TLBs may still hold
        // them until satp is committed again.
        auto it = vm_maps_.find(va);
        if (it != vm_maps_.end()) {
            vm_mgr_->unmap(va, it->second);
            vm_maps_.erase(it);
            if (vm_enabled_) {
                committed = commit_mmu_satp();
            }
        }
    }
    platform_->dev_mem_unmap(addr);
    // Dispatch by resolved PA to whichever pool owns the range. PHYS
    // buffers are identity-mapped so their PA falls inside the slab;
    // non-PHYS buffers live in global_mem_.
    std::lock_guard<std::mutex> g(mu_);
    const bool in_pinned = pinned_mem_
        && addr >= pinned_base_
        && addr < pinned_base_ + pinned_size_;
    auto& alloc = in_pinned ? *pinned_mem_ : global_mem_;
    if (alloc.release(addr) != 0) {
        return VX_ERR_INVALID_VALUE;
    }
    return committed;
}

vx_result_t Device::memory_info(uint64_t* out_free, uint64_t* out_used) {
    std::lock_guard<std::mutex> g(mu_);
    // Report combined paged + pinned counters — callers (mesa, hipcc)
    // typically want the device-wide total. Per-pool inspection is
    // available via VX_CAPS_VM_PINNED_SIZE / _FREE.
    const uint64_t pinned_free = pinned_mem_ ? pinned_mem_->free()      : 0;
    const uint64_t pinned_used = pinned_mem_ ? pinned_mem_->allocated() : 0;
    if (out_free) *out_free = global_mem_.free() + pinned_free;
    if (out_used) *out_used = global_mem_.allocated() + pinned_used;
    return VX_SUCCESS;
}

vx_result_t Device::query_caps(uint32_t caps_id, uint64_t* out_value) {
    if (!out_value) return VX_ERR_INVALID_VALUE;
    // The static caps words are read once from the CP regfile caps
    // window; serialize the load against concurrent cp_reg_* traffic.
    if (!caps_loaded_) {
        std::lock_guard<std::mutex> g(cp_mu_);
        if (!caps_loaded_) {
            auto rd = [this](uint32_t off, uint32_t* v) -> int {
                return platform_->cp_reg_read(off, v) == VX_SUCCESS ? 0 : -1;
            };
            if (vortex::load_caps(rd, &dev_caps_, &dev_caps_ext_, &isa_caps_) != 0)
                return VX_ERR_DEVICE_LOST;
            caps_loaded_ = true;
        }
    }
    if (vortex::decode_caps(dev_caps_, dev_caps_ext_, isa_caps_, caps_id, out_value))
        return VX_SUCCESS;
    // Caps not encoded in the CP words — platform/runtime constants.
    switch (caps_id) {
    case VX_CAPS_CACHE_LINE_SIZE: *out_value = CACHE_BLOCK_SIZE;             break;
    case VX_CAPS_GLOBAL_MEM_SIZE: *out_value = GLOBAL_MEM_SIZE;              break;
    case VX_CAPS_CLOCK_RATE: {
        // The device's own clock when it reports one (an FPGA image), else
        // the configured platform clock (the simulators' model).
        uint32_t mhz = 0;
        *out_value = (platform_->clock_rate(&mhz) == VX_SUCCESS && mhz != 0)
                   ? mhz : VX_CFG_PLATFORM_CLOCK_RATE;
        break;
    }
    case VX_CAPS_PEAK_MEM_BW:     *out_value = VX_CFG_PLATFORM_MEMORY_PEAK_BW; break;
    case VX_CAPS_VM_SUPPORT:      *out_value = vm_enabled_ ? 1 : 0;          break;
    case VX_CAPS_CP_INDIRECT:
        *out_value = (cp_supports_indirect_ && cp_supports_qmd_) ? 1 : 0;
        break;
    case VX_CAPS_DISPLAY:         *out_value = cp_display_ ? 1 : 0;          break;
    case VX_CAPS_VM_PINNED_SIZE:  *out_value = pinned_size_;                 break;
    case VX_CAPS_VM_PINNED_FREE: {
        std::lock_guard<std::mutex> g(mu_);
        *out_value = pinned_mem_ ? pinned_mem_->free() : 0;
        break;
    }
    default:                      return VX_ERR_INVALID_VALUE;
    }
    return VX_SUCCESS;
}

// ============================================================================
// Device-memory transfer router — see vortex2_internal.h.
// ============================================================================

vx_result_t Device::dev_write(uint64_t dev_addr, const void* src,
                              uint64_t size, bool llc_clean) {
    return cp_submit_mem_write(dev_addr, src, size, /*physical=*/false, llc_clean);
}

vx_result_t Device::dev_rows_(uint8_t opcode, const DevRow *rows, size_t n,
                              uint64_t src_base) {
  // The ring has no back-pressure for a batch (it is written ahead of the
  // doorbell), so a long rect goes as several batches of a bounded size.
  constexpr size_t MAX_ROWS = 256;
  if (n > MAX_ROWS) {
    for (size_t i = 0; i < n; i += MAX_ROWS) {
      auto r = dev_rows_(opcode, rows + i, std::min(MAX_ROWS, n - i), src_base);
      if (r != VX_SUCCESS) {
        return r;
      }
    }
    return VX_SUCCESS;
  }
  uint64_t target;
  vx_result_t r = VX_SUCCESS;
  {
    std::lock_guard<std::mutex> g(cp_mu_);
    // Append-only, as in a cp_batch_begin batch, with the release of a
    // transfer into imported memory held back to the end.
    tls_batch_owner = this;
    cp_batch_target_ = cp_expected_seqnum_;
    cp_defer_release_ = true;
    cp_release_pending_ = false;
    for (size_t i = 0; i < n && r == VX_SUCCESS; ++i) {
      if (rows[i].size == 0 ||
          (opcode == CP_OPCODE_MEM_COPY && rows[i].dst == rows[i].src)) {
        continue;
      }
      r = cp_submit_mem_(opcode, rows[i].dst, src_base + rows[i].src, rows[i].size);
    }
    cp_defer_release_ = false;
    tls_batch_owner = nullptr;
    // The rows that did reach the ring are released even after an error,
    // so the host never reads an imported destination a row left behind.
    if (cp_release_pending_) {
      cp_release_pending_ = false;
      uint8_t flush[CP_CL_BYTES];
      build_cache_flush(flush, cp_num_cores_, VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
      auto rf = cp_ring_write_(flush);
      if (rf == VX_SUCCESS) {
        l1_dirty_ = false;
        llc_dirty_ = false;
        llc_lines_ = false;
        ++llc_epoch_;
        cp_batch_target_ = cp_expected_seqnum_;
      } else if (r == VX_SUCCESS) {
        r = rf;
      }
    }
    target = cp_batch_target_;
    // One doorbell for the batch (see cp_submit_cl_ for the fence).
    std::atomic_thread_fence(std::memory_order_release);
    auto rt = platform()->cp_reg_write(CP_Q_TAIL_LO, uint32_t(cp_tail_ & 0xFFFFFFFFu));
    if (rt == VX_SUCCESS) {
      rt = platform()->cp_reg_write(CP_Q_TAIL_HI, uint32_t(cp_tail_ >> 32));
    }
    if (r == VX_SUCCESS) {
      r = rt;
    }
  }
  // Poll once for the last command appended, the rows that did reach the
  // ring included.
  auto rp = cp_poll_seqnum_(target);
  return r != VX_SUCCESS ? r : rp;
}

vx_result_t Device::dev_copy_rows(const DevRow *rows, size_t n) {
  return dev_rows_(CP_OPCODE_MEM_COPY, rows, n, 0);
}

vx_result_t Device::dev_write_rows(const DevRow *rows, size_t n, const void *host_src) {
  if (!host_src) {
    return VX_ERR_INVALID_VALUE;
  }
  // The rows are staged packed in one CP-visible host buffer that outlives
  // the batch; a rect too large for one staging chunk goes row by row.
  uint64_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    total += rows[i].size;
  }
  if (total == 0) {
    return VX_SUCCESS;
  }
  auto src = static_cast<const uint8_t *>(host_src);
  if (total > CP_STAGING_CHUNK) {
    for (size_t i = 0; i < n; ++i) {
      auto r = dev_write(rows[i].dst, src + rows[i].src, rows[i].size);
      if (r != VX_SUCCESS) {
        return r;
      }
    }
    return VX_SUCCESS;
  }
  HostMem staging;
  auto r = host_alloc(total, &staging);
  if (r != VX_SUCCESS) {
    return r;
  }
  std::vector<DevRow> packed(rows, rows + n);
  uint64_t off = 0;
  for (auto &row : packed) {
    std::memcpy(static_cast<uint8_t *>(staging.host_ptr) + off, src + row.src, row.size);
    row.src = off;
    off += row.size;
  }
  // Make the fill visible to the CP before its commands can be fetched
  // (see cp_submit_mem_write).
  r = platform()->host_mem_push(staging.cp_addr);
  if (r == VX_SUCCESS) {
    r = dev_rows_(CP_OPCODE_MEM_WRITE, packed.data(), packed.size(), staging.cp_addr);
  }
  host_free(staging.cp_addr);
  return r;
}

vx_result_t Device::dev_read(void* dst, uint64_t dev_addr, uint64_t size) {
    return cp_submit_mem_read(dst, dev_addr, size);
}

vx_result_t Device::dev_copy(uint64_t dst, uint64_t src, uint64_t size) {
    return cp_submit_mem_copy(dst, src, size);
}

vx_result_t Device::drain_cout() {
    // Drain each hart's COUT ring: read wr[] and lost[], copy out [rd,wr) bytes,
    // emit "#slot: <line>", surface new lost-byte deltas, and publish the
    // advanced rd[]. vx_putchar is non-blocking (drops + bumps lost[slot] on
    // full ring), so this drain has no host/kernel deadlock concern.
    constexpr uint32_t SLOTS = VX_MEM_IO_COUT_SLOTS;
    constexpr uint32_t RING  = VX_MEM_IO_COUT_RING;
    const uint64_t WR_BASE   = VX_MEM_IO_COUT_ADDR;
    const uint64_t RD_BASE   = VX_MEM_IO_COUT_ADDR + uint64_t(SLOTS) * 4;
    const uint64_t DATA_BASE = VX_MEM_IO_COUT_ADDR + uint64_t(SLOTS) * 8;
    const uint64_t LOST_BASE = DATA_BASE + uint64_t(SLOTS) * RING;

    // dev_read/dev_write route through cp_submit_* (which take cp_mu_
    // themselves), so this must not hold cp_mu_ — and need not: drain_cout
    // is only ever called post-launch, when the CP ring is otherwise idle.
    uint32_t wr  [SLOTS] = {};
    uint32_t lost[SLOTS] = {};
    auto r = dev_read(wr,   WR_BASE,   sizeof(wr));
    if (r != VX_SUCCESS) return r;
    r = dev_read(lost, LOST_BASE, sizeof(lost));
    if (r != VX_SUCCESS) return r;

    bool advanced = false;
    for (uint32_t s = 0; s < SLOTS; ++s) {
        const uint32_t rd = cout_rd_[s];
        // Surface a per-slot overflow delta: kernel atomically bumps
        // lost[slot] on a full-ring drop, host reports the delta and
        // remembers the latest value so each byte is counted exactly once.
        if (lost[s] != cout_lost_seen_[s]) {
            uint32_t delta = lost[s] - cout_lost_seen_[s];   // wrap-safe (32-bit)
            std::cout << "[#" << s << ": lost " << delta << " bytes]"
                      << std::endl;
            cout_lost_seen_[s] = lost[s];
        }
        if (wr[s] == rd) continue;
        uint32_t n = wr[s] - rd;
        // Defensive cap: the ring is lossy, so wr-rd should never exceed
        // RING. If it ever does (corrupt slot, host missed many polls),
        // drain only the most recent RING bytes and let the producer keep
        // bumping `lost`.
        if (n > RING) n = RING;
        char data[RING];
        r = dev_read(data, DATA_BASE + uint64_t(s) * RING, RING);
        if (r != VX_SUCCESS) return r;
        for (uint32_t i = 0; i < n; ++i) {
            const char c = data[(rd + i) & (RING - 1)];
            cout_line_[s].push_back(c);
            if (c == '\n') {
                std::cout << "#" << s << ": " << cout_line_[s] << std::flush;
                cout_line_[s].clear();
            }
        }
        cout_rd_[s] = wr[s];
        advanced = true;
    }
    if (advanced) {
        r = dev_write(RD_BASE, cout_rd_, sizeof(cout_rd_));
        if (r != VX_SUCCESS) return r;
    }
    return VX_SUCCESS;
}

void Device::register_queue(Queue* q) {
    std::lock_guard<std::mutex> g(mu_);
    queues_.insert(q);
}

void Device::unregister_queue(Queue* q) {
    std::lock_guard<std::mutex> g(mu_);
    queues_.erase(q);
}

void Device::register_buffer(Buffer* b) {
    std::lock_guard<std::mutex> g(mu_);
    buffers_.insert(b);
}

void Device::unregister_buffer(Buffer* b) {
    std::lock_guard<std::mutex> g(mu_);
    buffers_.erase(b);
}

Queue* Device::legacy_default_queue() {
    // Fast path: already created.
    {
        std::lock_guard<std::mutex> g(mu_);
        if (legacy_q_) return legacy_q_;
    }
    // Slow path: create OUTSIDE the lock. Queue::create takes this same
    // mutex via register_queue, so holding it here would block.
    vx_queue_info_t info = {};
    info.struct_size = sizeof(info);
    info.priority    = VX_QUEUE_PRIORITY_NORMAL;
    info.flags       = 0;
    Queue* q = nullptr;
    if (Queue::create(this, &info, &q) != VX_SUCCESS) return nullptr;
    // Publish (and handle race where two threads created queues
    // concurrently — keep one, release the other).
    {
        std::lock_guard<std::mutex> g(mu_);
        if (legacy_q_) {
            q->release();
            return legacy_q_;
        }
        legacy_q_ = q;
    }
    return q;
}

Event* Device::legacy_take_last_event() {
    std::lock_guard<std::mutex> g(mu_);
    Event* ev = legacy_last_;
    legacy_last_ = nullptr;
    return ev;
}

void Device::legacy_remember_last_event(Event* ev) {
    std::lock_guard<std::mutex> g(mu_);
    if (legacy_last_) legacy_last_->release();
    legacy_last_ = ev;   // takes ownership
}

} // namespace vx

// ============================================================================
// C entry points
// ============================================================================

using namespace vx;

extern "C" vx_result_t vx_device_count(uint32_t* out_count) {
    if (!out_count) return VX_ERR_INVALID_VALUE;
    *out_count = 1;   // each backend exposes a single device
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_device_open(uint32_t index, vx_device_h* out) {
    VX_C_ENTRY_TRY
    if (!out) return VX_ERR_INVALID_VALUE;
    Device* d = nullptr;
    auto r = Device::open(index, &d);
    if (r != VX_SUCCESS) return r;
    *out = to_handle(d);
    return VX_SUCCESS;
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_device_retain(vx_device_h dev) {
    if (!dev) return VX_ERR_INVALID_HANDLE;
    to_device(dev)->retain();
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_device_release(vx_device_h dev) {
    VX_C_ENTRY_TRY
    if (!dev) return VX_ERR_INVALID_HANDLE;
    // ~Device tears down queues/buffers/modules; any of their dtors going
    // off-rails (e.g. an XRT bo cleanup throwing on a dead device) must not
    // propagate across the C boundary.
    to_device(dev)->release();
    return VX_SUCCESS;
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_device_query(vx_device_h dev, uint32_t caps_id,
                                       uint64_t* out_value) {
    if (!dev)       return VX_ERR_INVALID_HANDLE;
    if (!out_value) return VX_ERR_INVALID_VALUE;
    return to_device(dev)->query_caps(caps_id, out_value);
}

extern "C" vx_result_t vx_device_memory_info(vx_device_h dev,
                                             uint64_t* free,
                                             uint64_t* used) {
    if (!dev) return VX_ERR_INVALID_HANDLE;
    return to_device(dev)->memory_info(free, used);
}
