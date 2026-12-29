// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// ============================================================================
// vortex2_internal.h — internal C++ class declarations for vortex2.h.
//
// Not a public header. Backends include this to subclass vx::Platform.
// The C wrappers in device.cpp / queue.cpp / etc. translate the
// public vx_*_h handles into pointers to these classes.
// ============================================================================

#ifndef __VX_VORTEX2_INTERNAL_H__
#define __VX_VORTEX2_INTERNAL_H__

#include <vortex2.h>
#include <callbacks.h>
#include <VX_types.h>   // VX_MEM_IO_COUT_* (console stream-ring layout)
#include <mem_alloc.h>  // MemoryAllocator — device-memory allocator (common core)
#include <vm.h>         // VMManager — virtual memory (empty when VM disabled)
#include <vxbin.h>      // VxImage — parsed .vxbin device image

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>            // std::bad_alloc
#include <string>
#include <system_error>   // std::system_error (std::thread ctor)
#include <thread>
#include <unordered_set>
#include <vector>

// ============================================================================
// VX_C_ENTRY_{TRY,CATCH} — wrap every extern "C" entry point that may
// construct C++ objects so an exception cannot propagate across the C ABI
// boundary (UB). `new` can throw std::bad_alloc; std::thread's ctor (used
// by Queue) can throw std::system_error on resource exhaustion. Backends
// that throw their own exceptions (e.g. XRT) are handled by their own
// wrapper at the callbacks_t boundary, so we only need to catch what the
// common-core code can raise.
//
// Pattern:
//   extern "C" vx_result_t vx_foo(...) {
//       VX_C_ENTRY_TRY
//       ...body...
//       VX_C_ENTRY_CATCH
//   }
// ============================================================================

#define VX_C_ENTRY_TRY try {
#define VX_C_ENTRY_CATCH                                                    \
    } catch (const std::bad_alloc&) {                                       \
        return VX_ERR_OUT_OF_HOST_MEMORY;                                   \
    } catch (const std::system_error&) {                                    \
        return VX_ERR_INTERNAL;                                             \
    } catch (...) {                                                         \
        return VX_ERR_INTERNAL;                                             \
    }

namespace vx {

class Device;
class Buffer;
class Queue;
class Event;

// ============================================================================
// Refcount base.
// ============================================================================

template <class T>
class RefCounted {
public:
    void retain() { refs_.fetch_add(1, std::memory_order_relaxed); }

    bool release() {
        if (refs_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete static_cast<T*>(this);
            return true;
        }
        return false;
    }

    uint32_t refs() const { return refs_.load(std::memory_order_relaxed); }

protected:
    ~RefCounted() = default;

private:
    std::atomic<uint32_t> refs_{1};   // created with one reference
};

// ============================================================================
// Platform — backend abstraction.
//
// Each backend (simx, rtlsim, xrt) provides a concrete subclass and a
// single C-linkage factory function:
//
//   extern "C" vx::Platform* vx_create_platform();
//
// vx::Device::open() calls vx_create_platform() and owns the returned
// pointer.
//
// The Platform interface exposes the small set of synchronous primitives
// the dispatcher needs from each backend: capability queries, device
// memory management, raw DMA, and the CP MMIO surface. Higher-level
// async machinery (Queue/Event) lives in the dispatcher on top of it.
// ============================================================================

class Platform {
public:
    virtual ~Platform() = default;

    // ----- CP register channel (sole control path) -----
    // `off` is the CP-internal regfile offset (matching VX_cp_axil_regfile).
    // Backends translate to their own physical MMIO space. cp_reg_write to
    // Q_TAIL is the doorbell; cp_reg_read of Q_SEQNUM is the completion poll.
    virtual vx_result_t cp_reg_write(uint32_t off, uint32_t value) = 0;
    virtual vx_result_t cp_reg_read (uint32_t off, uint32_t* out)  = 0;

    // ----- CP-visible host memory -----
    // Allocates host-resident memory the CP's m_axi_host master can DMA.
    // Returns a CPU pointer (the runtime memcpy's through it) and the
    // device-side address the CP uses for the same bytes. host_mem_free
    // is keyed by that cp_addr.
    virtual vx_result_t host_mem_alloc(uint64_t size, void** out_host_ptr,
                                       uint64_t* out_cp_addr) = 0;
    virtual vx_result_t host_mem_free (uint64_t cp_addr) = 0;
    // Refresh the host view of one region after the CP wrote it (see
    // callbacks.h). Called before reading a MEM_READ staging buffer.
    virtual vx_result_t host_mem_pull (uint64_t cp_addr) = 0;
    // Make one region's host writes visible to the CP (see callbacks.h).
    // Called after filling a staging buffer, before submitting its command.
    virtual vx_result_t host_mem_push (uint64_t cp_addr) = 0;

    // Back a device-address range with memory / release it (see callbacks.h).
    // has_dev_mem_map() is false on platforms whose device memory is always
    // backed, where both calls do nothing.
    virtual bool        has_dev_mem_map() const { return false; }
    virtual vx_result_t dev_mem_map  (uint64_t /*addr*/, uint64_t /*size*/) { return VX_SUCCESS; }
    virtual vx_result_t dev_mem_unmap(uint64_t /*addr*/) { return VX_SUCCESS; }

    // ----- Imported host memory (see callbacks.h) -----
    virtual vx_result_t mem_import(uint64_t dev_addr, void *host_ptr,
                                   uint64_t size) = 0;
    virtual vx_result_t mem_unimport(uint64_t dev_addr, uint64_t size) = 0;

    // The device's clock in MHz, when it can tell (see callbacks.h).
    virtual vx_result_t clock_rate(uint32_t* /*out_mhz*/) { return VX_ERR_NOT_SUPPORTED; }
};

// ============================================================================
// CallbacksAdapter — vx::Platform subclass that bridges the C ABI
// callbacks_t (filled by each backend's vx_dev_init) to the C++ Platform
// virtual interface used by vx::Device/Queue/Buffer/Event.
//
// Each Device owns one CallbacksAdapter holding the loaded backend's
// callbacks_t table and the backend's opaque device context pointer.
// All Platform virtual calls forward through the table; cb_.dev_close
// fires automatically when the adapter is destroyed.
// ============================================================================

class CallbacksAdapter final : public Platform {
public:
    CallbacksAdapter(const callbacks_t& cb, void* dev_ctx)
        : cb_(cb), dev_ctx_(dev_ctx) {}

    ~CallbacksAdapter() override {
        if (cb_.dev_close && dev_ctx_) cb_.dev_close(dev_ctx_);
    }

    static vx_result_t r(int rc) {
        return (rc == 0) ? VX_SUCCESS : VX_ERR_INVALID_VALUE;
    }

    vx_result_t cp_reg_write(uint32_t off, uint32_t value) override {
        return r(cb_.cp_reg_write(dev_ctx_, off, value));
    }
    vx_result_t cp_reg_read(uint32_t off, uint32_t* out) override {
        return r(cb_.cp_reg_read(dev_ctx_, off, out));
    }

    vx_result_t host_mem_alloc(uint64_t size, void** out_host_ptr,
                               uint64_t* out_cp_addr) override {
        return r(cb_.host_mem_alloc(dev_ctx_, size, out_host_ptr,
                                    out_cp_addr));
    }
    vx_result_t host_mem_free(uint64_t cp_addr) override {
        return r(cb_.host_mem_free(dev_ctx_, cp_addr));
    }
    vx_result_t host_mem_pull(uint64_t cp_addr) override {
        if (!cb_.host_mem_pull) return VX_SUCCESS;  // older backend: coherent
        return r(cb_.host_mem_pull(dev_ctx_, cp_addr));
    }
    vx_result_t host_mem_push(uint64_t cp_addr) override {
        if (!cb_.host_mem_push) return VX_SUCCESS;  // older backend: coherent
        return r(cb_.host_mem_push(dev_ctx_, cp_addr));
    }
    bool has_dev_mem_map() const override {
        return cb_.dev_mem_map != nullptr;
    }
    vx_result_t dev_mem_map(uint64_t addr, uint64_t size) override {
        if (!cb_.dev_mem_map) return VX_SUCCESS;
        return r(cb_.dev_mem_map(dev_ctx_, addr, size));
    }
    vx_result_t dev_mem_unmap(uint64_t addr) override {
        if (!cb_.dev_mem_unmap) return VX_SUCCESS;
        return r(cb_.dev_mem_unmap(dev_ctx_, addr));
    }
    vx_result_t mem_import(uint64_t dev_addr, void *host_ptr,
                           uint64_t size) override {
      if (!cb_.mem_import) {
        return VX_ERR_NOT_SUPPORTED;
      }
      const int rc = cb_.mem_import(dev_ctx_, dev_addr, host_ptr, size);
      return (rc == VX_ERR_NOT_SUPPORTED) ? VX_ERR_NOT_SUPPORTED : r(rc);
    }
    vx_result_t mem_unimport(uint64_t dev_addr, uint64_t size) override {
      if (!cb_.mem_unimport) {
        return VX_ERR_NOT_SUPPORTED;
      }
      return r(cb_.mem_unimport(dev_ctx_, dev_addr, size));
    }
    vx_result_t clock_rate(uint32_t* out_mhz) override {
      if (!cb_.clock_rate) {
        return VX_ERR_NOT_SUPPORTED;
      }
      return r(cb_.clock_rate(dev_ctx_, out_mhz));
    }

private:
    callbacks_t cb_;
    void*       dev_ctx_;
};

// ============================================================================
// Device.
// ============================================================================

class Device : public RefCounted<Device> {
public:
    static vx_result_t open(uint32_t index, Device** out);

    Platform* platform()                     { return platform_.get(); }
    uint64_t  cycle_freq_hz()           const{ return cycle_freq_hz_; }

    // Legacy-wrapper helpers. The default queue is created lazily on the
    // first legacy call that needs one and destroyed at Device destruction.
    Queue*    legacy_default_queue();
    Event*    legacy_take_last_event();
    void      legacy_remember_last_event(Event* ev);
    // Whether the host printed the performance report (vx_dump_perf) after
    // its last legacy launch completed; vx_dev_close does not print it again.
    // A launch clears it, and a report printed while one is pending is not
    // the final one.
    void legacy_note_perf_dumped();
    bool legacy_perf_dumped();

    // Tracks live queues / buffers so destruction at device close can
    // be ordered.
    void register_queue   (Queue*  q);
    void unregister_queue (Queue*  q);
    void register_buffer  (Buffer* b);
    void unregister_buffer(Buffer* b);

    // ----- Command Processor submission path -----
    // The CP is the sole control path: the device owns a CP ring +
    // completion slot in device memory, and the Queue layer calls
    // cp_submit_* for every launch and DCR op. cp_enabled() is always
    // true post-init and is exposed as a method only for readability
    // at the call sites.
    bool cp_enabled() const { return cp_enabled_; }

    // Post one CMD_DCR_WRITE to the ring, commit Q_TAIL, and wait for
    // Q_SEQNUM to reach the post's sequence number. Synchronous semantics.
    vx_result_t cp_submit_dcr_write(uint32_t addr, uint32_t value);

    // Post one CMD_LAUNCH to the ring, commit Q_TAIL, and wait for
    // Q_SEQNUM. Synchronous. The kernel's results are flushed by the next
    // command that needs them (see cp_ring_append_).
    vx_result_t cp_submit_launch();

    // Post one CMD_LAUNCH_QMD: the CP reads the KMU descriptor (a
    // {count,reserved,(dcr_addr,value)...} list the caller staged to device memory at
    // `qmd_addr`) and replays it, then pulses start — one ring command in
    // place of a launch's ~18 CMD_DCR_WRITEs (NVIDIA QMD model). Flushed like
    // cp_submit_launch. Batch-aware.
    vx_result_t cp_submit_launch_qmd(uint64_t qmd_addr);

    // Post one CMD_DRAW (OP_DRAW): arg0 = device address of a resident draw
    // descriptor ({uint32 num_steps, 28-byte cmd-record steps...}). The CP walks
    // the embedded bundle on-device — one ring command for a whole draw. Same
    // trailing COUT-drain discipline as cp_submit_launch_qmd.
    vx_result_t cp_submit_draw(uint64_t desc_addr);

    // Post one CMD_LAUNCH_INDIRECT: arg0 = device address of a staged indirect
    // launch descriptor (header + QMD body). cp_ring_append_ flushes ahead of
    // it as for a transfer that reads device memory, and treats it as a
    // launch whether or not it runs. Batch-aware.
    vx_result_t cp_submit_launch_indirect(uint64_t ild_addr, bool launches);

    // True iff the CP decodes CMD_DRAW (OP_DRAW). When false, vx_enqueue_draw
    // streams the draw as a ring batch instead (functionally identical).
    bool cp_supports_draw() const { return cp_supports_draw_; }
    bool cp_supports_qmd()  const { return cp_supports_qmd_; }
    bool cp_supports_indirect() const { return cp_supports_indirect_; }
    bool cp_dma_llc_client() const { return cp_dma_llc_client_; }

    // Program the device MMU's SATP once, ahead of the first launch that
    // could translate. Called from every launch path.
    vx_result_t ensure_mmu_satp();
    // Write satp now (SATP_LO, then the committing SATP_HI), flushing every
    // TLB level once the command processor reaches it.
    vx_result_t commit_mmu_satp();

    // Read the device's page-fault report after a launch retires. Returns
    // VX_ERR_DEVICE_LOST (after printing the faulting access) when the MMU
    // latched a fault, meaning the launch was torn down mid-flight.
    vx_result_t check_mmu_fault();

    // ----- Batched CP submission (one draw = one ring batch) -----
    // cp_batch_begin holds the ring lock and switches cp_submit_* into
    // append-only mode: each subsequent cp_submit_dcr_write / cp_submit_launch
    // writes its CL into the ring and reserves a
    // seqnum but does NOT ring the doorbell or poll. cp_batch_end commits
    // Q_TAIL once, polls Q_SEQNUM once for the last appended command, drains
    // COUT once, and releases the lock. The CP then retires the whole
    // sequence autonomously — and because each CMD_LAUNCH holds the grant
    // until the kernel drains, launch-drain serialization is the device-wide
    // inter-stage barrier the graphics front end needs, with the host idle
    // between submit and the final poll (NVIDIA pushbuffer model).
    //
    // The lock is held for the batch's whole duration, so a batch must not
    // contain a CMD_EVENT_WAIT that depends on another queue posting a
    // CMD_EVENT_SIGNAL (that submitter would deadlock on cp_mu_). Graphics
    // draw batches contain only DCR writes + launches, so this never arises.
    // cp_batch_end is always paired with cp_batch_begin (call it even on a
    // mid-batch error) to release the lock and drain the partial sequence.
    void        cp_batch_begin();
    vx_result_t cp_batch_end();

    // Post one CMD_DCR_READ to the ring, wait for retire, and read the
    // response from the CP regfile's Q_LAST_DCR_RSP slot. `tag` is
    // forwarded as the DCR read's data bus payload (e.g. per-core
    // CACHE_FLUSH addressing).
    vx_result_t cp_submit_dcr_read(uint32_t addr, uint32_t tag,
                                   uint32_t* out_value);

    // A CMD_EVENT_WAIT: the ring holds until the 64-bit word at `addr`
    // compares `op` against `value`. Used only on words the device advances
    // by itself (the display engine's vblank record), so a wait never needs
    // a later command of the ring to be satisfied.
    enum class WaitOp : uint8_t { EQ = 0, GE = 1, GT = 2, NE = 3 };
    struct CpWait {
        uint64_t addr;
        uint64_t value;
        WaitOp   op;
    };
    vx_result_t cp_submit_event_wait(const CpWait& wait);

    // Flip the display to the frame at `addr` (see vx_enqueue_present):
    // after `wait` when given, flushes the device caches, then writes the
    // scanout DCRs (FLIP_CTRL from `flags`, then the pitch and base), as one
    // batch.
    vx_result_t cp_submit_present(uint64_t addr, uint32_t pitch, uint32_t flags,
                                  const CpWait* wait);
    bool        display_supported() const { return cp_display_; }

    // ----- CP-driven host<->device DMA (CMD_MEM_*) -----
    // The CP's VX_cp_dma engine performs the transfer; the host only
    // appends the descriptor to the ring. cp_submit_mem_copy moves
    // device->device directly. cp_submit_mem_write stages `host_src`
    // into CP-visible host memory and posts CMD_MEM_WRITE (host->device);
    // cp_submit_mem_read posts CMD_MEM_READ (device->host) into CP-visible
    // host memory and copies it back to `host_dst`. Synchronous.
    vx_result_t cp_submit_mem_copy (uint64_t dst, uint64_t src, uint64_t size);
    // `llc_clean`: the last-level cache holds no line of the destination, so
    // the write needs no cache flush ahead of it.
    vx_result_t cp_submit_mem_write(uint64_t dev_dst, const void* host_src,
                                    uint64_t size, bool physical = false,
                                    bool llc_clean = false);
    vx_result_t cp_submit_mem_read (void* host_dst, uint64_t dev_src,
                                    uint64_t size, bool physical = false);

    // ----- Device-memory transfer router -----
    // Every dispatcher path that moves data to/from device memory (module
    // image, kernel args, COUT rings, rect/fill/map, buffer copies) goes
    // through these. They always route through the Command Processor's DMA
    // engine (CMD_MEM_*) — identically on every backend. The runtime never
    // touches device memory directly: it only appends commands to the host
    // ring and the CP executes them.
    vx_result_t dev_write(uint64_t dev_addr, const void* src, uint64_t size,
                          bool llc_clean = false);
    vx_result_t dev_read (void* dst, uint64_t dev_addr, uint64_t size);
    vx_result_t dev_copy (uint64_t dst, uint64_t src, uint64_t size);

    // The rows of a rect transfer as one ring batch: one doorbell, one
    // completion poll, and -- where the transfers land in imported memory the
    // host reads in place -- one release flush after the last row instead of
    // one after each. A row of dev_write_rows takes `size` bytes at `src`
    // (an offset into `host_src`) to device address `dst`; one of
    // dev_copy_rows copies device address `src` to `dst`.
    struct DevRow {
      uint64_t dst;
      uint64_t src;
      uint64_t size;
    };
    vx_result_t dev_write_rows(const DevRow *rows, size_t n, const void *host_src);
    vx_result_t dev_copy_rows(const DevRow *rows, size_t n);

    // Drain COUT stream rings: copy out each hart's [rd,wr) bytes, print
    // "#slot: <line>", advance rd[]. Called every CP launch-wait poll
    // iteration — concurrent with the producing kernel, so back-pressure
    // never deadlocks.
    vx_result_t drain_cout();

    // Acquire a device-memory slot to stage a kernel-args blob of `size`
    // bytes. Slots <= ARGS_SLOT_SIZE come from a recycled free-list (the
    // common case — kernel arg blocks are small); oversized requests get
    // a one-off allocation. `*out_pooled` reports which, so the matching
    // args_slot_release frees correctly. Because vx_enqueue_launch holds
    // a slot only for the duration of one synchronous CP launch, the
    // free-list naturally settles at the count of concurrent launches.
    // `*out_llc_clean` reports a slot no kernel has read since the last full
    // cache flush: the last-level cache holds none of its lines, so staging
    // into it needs no flush (see args_pool_free_).
    vx_result_t args_slot_acquire(uint64_t size, uint64_t* out_addr,
                                  bool* out_pooled, bool* out_llc_clean = nullptr);
    void        args_slot_release(uint64_t addr, bool pooled);

    // ----- Device-memory allocation (common-core allocator) -----
    // The CP is the sole DMA engine, so a device buffer is pure host-side
    // address bookkeeping in a MemoryAllocator the Device owns.
    vx_result_t mem_alloc  (uint64_t size, uint32_t flags, uint64_t* out_addr);
    // Map the host pages at host_ptr into the device address space in place
    // (VX_MEM_IMPORT_HOST). mem_free undoes it.
    vx_result_t mem_import(void *host_ptr, uint64_t size, uint32_t flags,
                           uint64_t *out_addr);
    vx_result_t mem_reserve(uint64_t addr, uint64_t size, uint32_t flags);
    // Allocates at `hint` when that range is free (reserved as mem_reserve
    // does), else anywhere mem_alloc would.
    vx_result_t mem_place  (uint64_t hint, uint64_t size, uint32_t flags,
                            uint64_t* out_addr);
    vx_result_t mem_free   (uint64_t addr);
    // Point the pages of a VX_MEM_SPARSE range at the pages behind mem_addr,
    // or back to unbound.
    vx_result_t mem_bind   (uint64_t addr, bool bound, uint64_t mem_addr,
                            uint64_t size);
    vx_result_t memory_info(uint64_t* out_free, uint64_t* out_used);

    // Decode a VX_CAPS_* id: the CP caps window (read via cp_reg_read +
    // vortex::load_caps/decode_caps) plus VX_CFG_* platform constants.
    vx_result_t query_caps (uint32_t caps_id, uint64_t* out_value);

private:
    friend class RefCounted<Device>;
    explicit Device(std::unique_ptr<Platform> plat);
    ~Device();

    // Allocate ring/head/cmpl buffers and program the CP regfile.
    // Called from Device::open() after the platform is ready.
    vx_result_t cp_init();
    vx_result_t rtu_spill_init();

    // Clear Q_CONTROL.enable + CP_CTRL.enable and wait out the drain, so no
    // master is left running against memory the caller is about to release.
    // Idempotent, best-effort, and safe on a device that has stopped
    // answering. Must run before the ring / head / completion buffers are
    // freed.
    void cp_quiesce_();

    // Push one pre-built CL into the ring + commit Q_TAIL + wait. Used by
    // cp_submit_dcr_write / cp_submit_launch — they just build the CL.
    // While this thread has a batch open it appends only; the single
    // doorbell + poll are deferred to cp_batch_end.
    vx_result_t cp_submit_cl_(const void* cl, bool llc_clean = false);

    // Block until the CP has retired seqnum >= target.
    //
    // Both submit paths (cp_submit_cl_ non-batch, and cp_batch_end) poll the
    // same register for the same reason, so they share this one implementation
    // -- previously each had its own copy of the loop, and instrumenting only
    // one of them hid the stall that was actually happening in the other.
    //
    // A CP that never retires would otherwise spin here forever at 100% CPU
    // with no output at all, which says nothing about the cause. This reports
    // the stall (Q_SEQNUM / target / CP_STATUS / Q_ERROR) after ~10s. Warn-only
    // by default so slow backends (rtlsim) are never failed spuriously; set
    // VORTEX_CP_POLL_TIMEOUT_S=<seconds> to abort instead.
    vx_result_t cp_poll_seqnum_(uint64_t target);

    // Append one CL at the current tail and reserve its seqnum (bump
    // cp_tail_ + cp_expected_seqnum_). Caller must hold cp_mu_ (directly in
    // the non-batch path, or via cp_batch_begin). No doorbell, no poll.
    // Inserts the lazy kernel-boundary CMD_CACHE_FLUSH (AMD ACQUIRE_MEM
    // model) under the same lock: device-scope ahead of a launch while
    // l1_dirty_, and ahead of a CMD_MEM_* touching device memory while
    // either flag is set -- system-scope while llc_dirty_.
    vx_result_t cp_ring_append_(const void* cl, bool llc_clean = false);
    vx_result_t cp_ring_write_(const void* cl);
    // Write back and drop every last-level cache line, and wait for it, unless
    // no command since the last full flush can have left one (llc_lines_).
    // Run before device pages change backing (mem_import).
    vx_result_t cp_llc_drop_();

    // Build + submit a CMD_MEM_* descriptor (opcode, dst, src, size).
    // `physical` sets the CMD_MEM header flag so the CP DMA skips VM
    // translation — used for page-table writes / the PT region.
    vx_result_t cp_submit_mem_(uint8_t opcode, uint64_t arg0, uint64_t arg1,
                               uint64_t arg2, bool physical = false,
                               bool llc_clean = false);

    // ----- CP-visible host memory (command ring + DMA staging) -----
    // host_alloc wraps platform()->host_mem_alloc.
    struct HostMem {
        void*    host_ptr = nullptr;   // CPU pointer (runtime memcpy's here)
        uint64_t cp_addr  = 0;         // address the CP's host port reaches
        uint64_t size     = 0;
    };
    vx_result_t host_alloc(uint64_t size, HostMem* out);
    void        host_free (uint64_t cp_addr);

    std::unique_ptr<Platform>      platform_;
    uint64_t                       cycle_freq_hz_;

    // Device-memory allocator (the CP DMAs to these addresses). Pure
    // host-side bookkeeping — constructed in the Device ctor.
    //
    // Layout under VM with a non-zero VX_CFG_VM_PINNED_REGION_SIZE:
    //
    //   [USER_BASE, USER_BASE + pinned_size_)        → pinned_mem_
    //                                                   (VX_MEM_PHYS buffers,
    //                                                    identity-mapped)
    //   [USER_BASE + pinned_size_, GLOBAL_MEM_SIZE)  → global_mem_
    //                                                   (kernel-only buffers,
    //                                                    minted VA != PA)
    //
    // When VM is off or pinned_size_ == 0, pinned_mem_ is null and
    // global_mem_ covers the full user region. mem_alloc dispatches on
    // the VX_MEM_PHYS flag.
    vortex::MemoryAllocator        global_mem_;
    std::unique_ptr<vortex::MemoryAllocator> pinned_mem_;
    uint64_t                       pinned_size_ = 0;
    uint64_t                       pinned_base_ = 0;
    // Imported host ranges, keyed by device address: their physical base and
    // page-rounded size.
    std::map<uint64_t, std::pair<uint64_t, uint64_t>> imports_;
    // Size of imports_, read under cp_mu_ without taking mu_.
    std::atomic<uint32_t> num_imports_{0};
    // The per-thread stacks' reservation in global_mem_ (0: none), released
    // at teardown like any allocation.
    uint64_t stack_resv_ = 0;
    // Whether the OM aperture is reserved in global_mem_.
    bool om_resv_ = false;
    // Sparse reservations (VX_MEM_SPARSE), keyed by device address: their
    // page-rounded size.
    std::map<uint64_t, uint64_t> sparse_;

    // Lazily-loaded device/ISA caps words (read once from the CP regfile).
    uint64_t                       dev_caps_     = 0;
    uint32_t                       dev_caps_ext_ = 0;
    uint32_t rf_caps_ = 0;
    uint64_t                       isa_caps_     = 0;
    bool                           caps_loaded_ = false;

    std::mutex                     mu_;
    std::unordered_set<Queue*>     queues_;
    std::unordered_set<Buffer*>    buffers_;

    Queue*                         legacy_q_     = nullptr;
    Event*                         legacy_last_  = nullptr;
    bool legacy_perf_dumped_ = false;

    // CP state — populated only when cp_enabled_ == true. The ring / head /
    // completion buffers are CP-visible host memory (HostMem): the runtime
    // writes commands straight through their host_ptr.
    bool                           cp_enabled_         = false;
    HostMem                        cp_ring_;
    HostMem                        cp_head_;
    HostMem                        cp_cmpl_;
    uint64_t                       cp_tail_            = 0;
    uint64_t                       cp_expected_seqnum_ = 0;
    uint64_t                       cp_num_cores_       = 0; // cached VX_CAPS_NUM_CORES, used for CMD_CACHE_FLUSH
    // A kernel ran since the last flush, so the L1s may hold its writes or
    // stale lines.
    bool                           l1_dirty_           = false;
    // A kernel ran since the last full cache flush, so the last-level cache
    // may hold lines the CP DMA (when it reaches device memory beneath it)
    // would miss or later overwrite. Both flags are guarded by cp_mu_.
    bool                           llc_dirty_          = false;
    // The last-level cache may hold a line, clean or dirty: a launch ran, or a
    // CP transfer went through that cache, since the last full flush (which
    // writes back and invalidates every line). Set at open, for whatever an
    // earlier user of the device left there. Guarded by cp_mu_.
    bool llc_lines_ = true;
    // Full cache flushes appended to the ring so far.
    std::atomic<uint64_t>          llc_epoch_{0};
    std::mutex                     cp_mu_;             // serialize ring writes
    // Seqnum the last command appended to the open batch will reach;
    // cp_batch_end polls for it once. Touched only by the batch owner, which
    // holds cp_mu_ from cp_batch_begin to cp_batch_end. Whether a batch is
    // open is per-thread state in device.cpp, not a member: a shared flag
    // would tell a non-owning submitter to append with no lock held.
    uint64_t                       cp_batch_target_    = 0;
    // Inside dev_*_rows' batch: a transfer into imported memory leaves its
    // release flush pending (cp_release_pending_) for the batch to append once
    // after its last row. Touched only under cp_mu_.
    bool cp_defer_release_ = false;
    bool cp_release_pending_ = false;
    vx_result_t dev_rows_(uint8_t opcode, const DevRow *rows, size_t n, uint64_t src_base);
    // Whether a CMD_MEM_WRITE/COPY destination overlaps imported host memory.
    // Takes mu_, which is never held while cp_mu_ is taken.
    bool dma_writes_import_(const uint8_t *cl);

    // Bound on the teardown drain poll (cp_quiesce_). Generous, because the
    // in-flight command it waits out may be a whole kernel launch, and cheap,
    // because it only spins when the device is genuinely still working.
    static constexpr int           CP_QUIESCE_POLLS    = 100000;

    // Virtual memory — the Device owns the VMManager (the page-table
    // builder) iff the device reports an MMU (vm_enabled_, discovered from
    // CP DEV_CAPS at open). mem_alloc mints VAs; the CP DMA does the VA->PA
    // walk. CpMemIO is the VMManager's device-memory port — PA-direct CP
    // DMA. Always compiled; vm_mgr_/vm_io_ stay null on an MMU-less device.
    bool                                vm_enabled_ = false;
    // Device MMU SATP is programmed on the command queue before the first
    // launch (the ring is not live during device init).
    std::atomic<bool>                   mmu_satp_programmed_{false};
    // Device decodes the MMU fault-report DCRs (CP DEV_CAPS bit 27).
    bool                                mmu_fault_report_ = false;
    // CP advertises CMD_DRAW (OP_DRAW) decode (CP DEV_CAPS bit 25). When false,
    // vx_enqueue_draw streams the draw as a ring batch instead (RTL CP without
    // the OP_DRAW mirror). Discovered at open.
    bool                                cp_supports_draw_ = false;
    bool                                cp_supports_qmd_ = false;
    // CP decodes CMD_LAUNCH_INDIRECT (CP DEV_CAPS bit 28).
    bool                                cp_supports_indirect_ = false;
    // The CP DMA reaches device memory through the last-level cache (CP
    // DEV_CAPS bit 29), so transfers never need that cache flushed.
    bool                                cp_dma_llc_client_ = false;
    // A display engine answers the display DCRs (CP DEV_CAPS bit 29).
    bool                                cp_display_        = false;
    class CpMemIO;
    std::unique_ptr<CpMemIO>            vm_io_;
    std::unique_ptr<vortex::VMManager>  vm_mgr_;
    std::mutex                          vm_mu_;   // serialize VMManager ops
    // Buffers mapped at a minted VA (not VX_MEM_PHYS), keyed by VA: their
    // page-rounded size, so mem_free can unmap them. Under vm_mu_.
    std::map<uint64_t, uint64_t>        vm_maps_;

    // COUT stream-ring consumer state. cout_rd_[h] is the host read pointer
    // for hart h's ring; cout_line_[h] holds a partial (not-yet-newline-
    // terminated) line; cout_lost_seen_[h] is the last-observed value of the
    // device-side `lost[h]` counter, used to emit `[#h: lost N bytes]` deltas
    // only when new overruns appear.
    uint32_t                       cout_rd_       [VX_MEM_IO_COUT_SLOTS] = {};
    uint32_t                       cout_lost_seen_[VX_MEM_IO_COUT_SLOTS] = {};
    std::string                    cout_line_     [VX_MEM_IO_COUT_SLOTS];

    // Kernel-args scratch pool. Free-list of recycled fixed-size device slots;
    // ARGS_SLOT_SIZE covers typical kernel arg blocks. Drained in ~Device.
    // Each free slot records the flush epoch from which the last-level cache
    // holds none of its lines: a kernel that read the slot may have left them
    // there until the next full flush. The pool starts with ARGS_POOL_CLEAN
    // slots allocated at open, when no kernel has run, so a run of launches
    // stages its arguments without flushing until it has used them all; the
    // next transfer that needs a full flush makes them clean again.
    static constexpr uint64_t      ARGS_SLOT_SIZE = 4096;
    static constexpr uint32_t      ARGS_POOL_CLEAN = 32;
    struct ArgsSlot {
        uint64_t addr;
        uint64_t clean_epoch;
    };
    std::mutex                     args_pool_mu_;
    std::vector<ArgsSlot>          args_pool_free_;

    // Device memory a ray-tracing unit spills a trace it evicts to (0 without
    // an RTU). Freed in ~Device.
    uint64_t rtu_spill_addr_ = 0;
};

// ============================================================================
// Buffer.
// ============================================================================

class Buffer : public RefCounted<Buffer> {
public:
    static vx_result_t create (Device* dev, uint64_t size, uint32_t flags,
                               Buffer** out);
    // VX_MEM_IMPORT_HOST: the buffer is the host range at host_ptr.
    static vx_result_t create(Device *dev, uint64_t size, uint32_t flags,
                              void *host_ptr, Buffer **out);
    static vx_result_t reserve(Device* dev, uint64_t address, uint64_t size,
                               uint32_t flags, Buffer** out);
    vx_result_t bind(uint64_t off, Buffer* mem, uint64_t mem_off, uint64_t size);
    // At `hint` when that range is free, else anywhere (Device::mem_place).
    static vx_result_t place  (Device* dev, uint64_t hint, uint64_t size,
                               uint32_t flags, Buffer** out);

    Device*  device()      { return device_; }
    uint64_t dev_address() const { return dev_addr_; }
    uint64_t size()        const { return size_; }
    uint32_t flags()       const { return flags_; }

    vx_result_t access(uint64_t off, uint64_t size, uint32_t flags);
    vx_result_t map   (uint64_t off, uint64_t size, uint32_t flags, void** out);
    vx_result_t unmap (void* host_ptr);

    // Async-map support: map_reserve allocates the host mirror and records
    // the mapping (no data transfer), so vx_enqueue_map can hand the caller
    // a pointer synchronously. map_commit performs the device->host READ
    // population on the queue worker. map_cancel tears down a reservation
    // whose enqueue failed (frees the mirror without flushing).
    vx_result_t map_reserve(uint64_t off, uint64_t size, uint32_t flags,
                            void** out);
    vx_result_t map_commit();
    void        map_cancel();

private:
    friend class RefCounted<Buffer>;
    Buffer(Device* dev, uint64_t dev_addr, uint64_t size, uint32_t flags);
    ~Buffer();

    Device*       device_;
    uint64_t      dev_addr_;
    uint64_t      size_;
    uint32_t      flags_;

    // Mapping state. map() stages through a heap-allocated host mirror when
    // the backend does not expose a true host-visible buffer.
    std::mutex    map_mu_;
    void*         host_mirror_  = nullptr;   // heap mirror, freed at unmap
    uint64_t      mapped_off_   = 0;
    uint64_t      mapped_size_  = 0;
    uint32_t      mapped_flags_ = 0;
    bool          mapped_       = false;
};

// ============================================================================
// Module + Kernel.
//
// A Module is a loaded .vxbin: device-side image buffer + parsed symbol
// table. A Kernel is a named entry point within a module (with its PC and
// a refcount on the owning module). Kernel objects are cached on the
// module the first time they're requested by name and reused thereafter.
// ============================================================================

class Module;
class Kernel;

class Module : public RefCounted<Module> {
public:
    // Load a .vxbin file from disk: parse header, reserve+upload the image,
    // parse symbol-table footer if present (single-`main` fallback otherwise).
    static vx_result_t load_file (Device* dev, const char* path, Module** out);
    static vx_result_t load_bytes(Device* dev, const void* bytes, size_t size,
                                  Module** out);

    // Allocate, rebase and upload a parsed image into a new buffer, with each
    // hart's TLS block filled from the image's template; *out_base is the
    // address the image runs at and *out_tls, when given, where the blocks are.
    // VX_ERR_KERNEL_REGS, before anything is allocated, for an image that
    // names more x registers per thread than the device has.
    static vx_result_t place_image(Device *dev, const vortex::VxImage &img,
                                   Buffer **out_image, uint64_t *out_base,
                                   vortex::VxTlsLayout *out_tls = nullptr);

    // The DCR writes a launch of this module needs ahead of it:
    // VX_DCR_BASE_TLS_LO/HI when it has thread-locals.
    bool has_tls() const { return tls_.log2 != 0; }
    uint64_t tls_dcr() const { return tls_.dcr_value(); }

    Device*  device()      { return device_; }
    Buffer*  image()       { return image_; }
    uint64_t base_address() const { return base_addr_; }

    // Look up a named kernel entry point. Returns a new ref (caller releases).
    // Subsequent lookups of the same name return the same cached Kernel.
    vx_result_t get_kernel(const char* name, Kernel** out);

private:
    friend class RefCounted<Module>;
    friend class Kernel;        // accesses kcache_mu_ + kernel_cache_ on destruct
    Module(Device* dev, Buffer* image, uint64_t base_addr);
    ~Module();

    // Run the module's constructors (__vx_module_init at init_pc) to
    // completion, as one thread.
    vx_result_t run_init(uint64_t init_pc, uint32_t num_regs);

    // Parse `bytes` (the full .vxbin content). Fills the symbol table.
    // If the footer magic is absent, populates a single "main" entry at
    // base_addr_.
    vx_result_t parse_symbols(const void* bytes, size_t size);

    struct Symbol {
        std::string name;
        uint64_t    pc;
        uint32_t num_regs;
    };

    Device*                              device_;
    Buffer*                              image_;       // refcounted
    uint64_t                             base_addr_;
    vortex::VxTlsLayout tls_;
    std::vector<Symbol>                  symbols_;
    std::mutex                           kcache_mu_;
    std::map<std::string, Kernel*>       kernel_cache_;   // weak refs (no retain)
};

class Kernel : public RefCounted<Kernel> {
public:
  static vx_result_t create(Module *mod, uint64_t pc, uint32_t num_regs, Kernel **out);

  Module *module() { return module_; }
  uint64_t pc() const { return pc_; }
  // Rx (VX_DCR_KMU_NUM_REGS); 0 = every register.
  uint32_t num_regs() const { return num_regs_; }

  // Warps of this kernel that fit in a core's register file at once.
  vx_result_t max_resident_warps(uint32_t *out);
  vx_result_t max_active_ctas(uint32_t block_size, uint32_t lmem_size, uint32_t *out);
  vx_result_t max_occupancy_grid(uint32_t ndim, const uint32_t *global_dim,
                                 uint32_t lmem_size, uint32_t *grid_out,
                                 uint32_t *block_out);
  vx_result_t get_max_block_size(uint32_t *x, uint32_t *y, uint32_t *z);

private:
    friend class RefCounted<Kernel>;
    Kernel(Module *mod, uint64_t pc, uint32_t num_regs);
    ~Kernel();

    Module*  module_;
    uint64_t pc_;
    uint32_t num_regs_;
};

// ============================================================================
// Queue.
// ============================================================================

class Queue : public RefCounted<Queue> {
public:
    static vx_result_t create(Device* dev, const vx_queue_info_t* info,
                              Queue** out);
    // A queue the device itself owns and releases in its destructor (the
    // legacy default queue). It holds no reference on the device: one would
    // keep the device alive forever, since only the device releases it.
    static vx_result_t create_device_owned(Device* dev, Queue** out);

    Device*  device()                  { return device_; }
    uint32_t flags()              const{ return flags_; }
    bool     profiling_enabled()  const{ return (flags_ & VX_QUEUE_PROFILING_ENABLE) != 0; }

    vx_result_t flush();
    vx_result_t finish(uint64_t timeout_ns);

    // ----- Enqueue primitives -----
    vx_result_t enqueue_launch (const vx_launch_info_t* info,
                                uint32_t nw, const vx_event_h* w,
                                vx_event_h* out);
    vx_result_t enqueue_copy   (Buffer* dst, uint64_t do_, Buffer* src,
                                uint64_t so, uint64_t sz,
                                uint32_t nw, const vx_event_h* w,
                                vx_event_h* out);
    vx_result_t enqueue_read   (void* host, Buffer* src, uint64_t so,
                                uint64_t sz, uint32_t nw, const vx_event_h* w,
                                vx_event_h* out);
    vx_result_t enqueue_write  (Buffer* dst, uint64_t off, const void* host,
                                uint64_t sz, uint32_t nw, const vx_event_h* w,
                                vx_event_h* out);
    vx_result_t enqueue_barrier(uint32_t nw, const vx_event_h* w,
                                vx_event_h* out);
    // Submit an ordered command list (DCR writes + launches) as one CP ring
    // batch via Device::cp_batch_begin/end — one doorbell, one completion
    // event for the whole sequence (see vx_enqueue_commands).
    vx_result_t enqueue_commands(const vx_command_t* commands, uint32_t count,
                                 uint32_t nw, const vx_event_h* w,
                                 vx_event_h* out);
    // Submit an ordered command list as ONE device-orchestrated draw: stages the
    // launches' QMDs, packs the whole sequence into a resident draw descriptor,
    // and submits a single CMD_DRAW (OP_DRAW) the CP expands on-device — one
    // ring command per draw, no host round-trip between stages (see vx_enqueue_draw).
    vx_result_t enqueue_draw(const vx_command_t* commands, uint32_t count,
                             uint32_t nw, const vx_event_h* w,
                             vx_event_h* out);
    vx_result_t enqueue_read_rect  (void* host_dst, Buffer* src,
                                    const vx_rect_info_t* info,
                                    uint32_t nw, const vx_event_h* w,
                                    vx_event_h* out);
    vx_result_t enqueue_write_rect (Buffer* dst, const void* host_src,
                                    const vx_rect_info_t* info,
                                    uint32_t nw, const vx_event_h* w,
                                    vx_event_h* out);
    vx_result_t enqueue_copy_rect  (Buffer* dst, Buffer* src,
                                    const vx_rect_info_t* info,
                                    uint32_t nw, const vx_event_h* w,
                                    vx_event_h* out);
    vx_result_t enqueue_fill_buffer(Buffer* dst, uint64_t offset, uint64_t size,
                                    const void* pattern, size_t pattern_size,
                                    uint32_t nw, const vx_event_h* w,
                                    vx_event_h* out);
    vx_result_t enqueue_map        (Buffer* buf, uint64_t offset, uint64_t size,
                                    uint32_t flags, uint32_t nw,
                                    const vx_event_h* w, vx_event_h* out,
                                    void** out_host_ptr);
    vx_result_t enqueue_unmap      (Buffer* buf, void* host_ptr,
                                    uint32_t nw, const vx_event_h* w,
                                    vx_event_h* out);
    vx_result_t enqueue_dcr_write(uint32_t addr, uint32_t value,
                                  uint32_t nw, const vx_event_h* w,
                                  vx_event_h* out);
    vx_result_t enqueue_dcr_read (uint32_t addr, uint32_t* host_dst,
                                  uint32_t nw, const vx_event_h* w,
                                  vx_event_h* out);
    vx_result_t enqueue_display_mode(const vx_display_mode_t* mode,
                                     vx_display_format_e format,
                                     uint32_t nw, const vx_event_h* w,
                                     vx_event_h* out);
    // One pass over the display status registers, read in order by a single
    // command into `values` (see vx_display_get_status).
    vx_result_t enqueue_display_status(uint32_t *values,
                                       uint32_t nw, const vx_event_h *w,
                                       vx_event_h *out);
    vx_result_t enqueue_present  (Buffer* buf, uint64_t offset, uint32_t pitch,
                                  uint32_t flags, const Device::CpWait* wait,
                                  uint32_t nw, const vx_event_h* w,
                                  vx_event_h* out);
    vx_result_t enqueue_event_wait(const Device::CpWait& wait,
                                   uint32_t nw, const vx_event_h* w,
                                   vx_event_h* out);

    // Queue-ordered timeline ops. enqueue_signal advances `ev` to `value`
    // when the queue's prior work completes. enqueue_wait_value blocks the
    // queue worker until `ev` reaches `value` before proceeding to later
    // enqueued commands.
    vx_result_t enqueue_signal     (Event* ev, uint64_t value,
                                    uint32_t nw, const vx_event_h* w,
                                    vx_event_h* out);
    vx_result_t enqueue_wait_value (Event* ev, uint64_t value,
                                    uint32_t nw, const vx_event_h* w,
                                    vx_event_h* out);

private:
    friend class RefCounted<Queue>;
    Queue(Device* dev, const vx_queue_info_t& info, bool holds_device_ref);
    ~Queue();

    // ------------------------------------------------------------------
    // Per-queue worker thread. Each enqueue builds a Command and pushes
    // it to commands_; the worker pops them one at a time, waits on the
    // command's dep events, then runs the work lambda. This decouples
    // enqueue latency from execution latency so an enqueue gated on an
    // unsignaled user event does not block the caller — the wait runs on
    // the worker thread instead.
    //
    // In-queue ordering is preserved (FIFO, single worker), matching the
    // OpenCL in-order queue semantics POCL relies on.
    // ------------------------------------------------------------------
    struct Command {
        std::vector<Event*>                                       waits;
        Event*                                                    completion = nullptr;
        uint64_t                                                  queued_ns  = 0;
        // work returns the platform result and fills start/end timestamps
        // when profiling is requested (caller writes 0s when it doesn't
        // know — barrier, dcr_read with sync read, etc.).
        std::function<vx_result_t(uint64_t* start_ns, uint64_t* end_ns)> work;
    };

    void worker_loop();

    // ------------------------------------------------------------------
    // Helper: capture a wait-list into a Command, retaining each event.
    // Builds + atomically pushes the command, notifies the worker. Always
    // produces a completion event (retained for the caller; an extra ref
    // for the worker is held internally).
    // ------------------------------------------------------------------
    vx_result_t enqueue(Command&& cmd, uint32_t nw, const vx_event_h* w,
                        vx_event_h* out);

    Device*                  device_;
    uint32_t                 priority_;
    uint32_t                 flags_;
    bool                     holds_device_ref_;   // false for a device-owned queue

    // Serializes per-command platform calls when multiple queues share
    // one backend (one Platform per device today).
    std::mutex               enqueue_mu_;

    // Command FIFO + worker thread state.
    std::mutex               cmd_mu_;
    std::condition_variable  cmd_cv_;
    std::deque<Command>      commands_;
    bool                     shutdown_ = false;
    // First failure of an in-order command; later commands fail with it
    // instead of running on incomplete state, until finish() reports it.
    vx_result_t              async_error_ = VX_SUCCESS;
    std::thread              worker_;
};

// ============================================================================
// Event — counter-based timeline primitive.
//
// Each event carries a monotonic uint64_t counter that starts at 0. signal()
// advances it; waiters block until counter >= target. The legacy binary
// semantics (QUEUED -> COMPLETE/ERROR) map onto:
//   counter == 0 && error == SUCCESS  -> QUEUED
//   counter >= 1 && error == SUCCESS  -> COMPLETE
//   error  != SUCCESS                 -> ERROR
// Runtime-managed completion events from vx_enqueue_* are signaled to value
// 1 by the queue worker via complete(), which also records error status.
// Pure timeline waiters use signal()/wait_value() and never touch error_.
// ============================================================================

class Event : public RefCounted<Event> {
public:
    // Factory.
    static vx_result_t create(Device* dev, Event** out);

    // Timeline API: advance the counter and unblock waiters whose target
    // value is now satisfied. value < current is a no-op (counter is
    // monotonic). No error semantics — pure counter advance.
    void signal(uint64_t value);

    // Internal completion path for runtime-managed events: equivalent to
    // signal(1) but also records the work's result status. If status !=
    // VX_SUCCESS, subsequent wait_value() returns that status instead of
    // VX_SUCCESS. Idempotent.
    void complete(vx_result_t status);

    // Timeline wait — block until counter >= value or timeout.
    // Returns VX_ERR_TIMEOUT on timeout, recorded error_ if set, else SUCCESS.
    vx_result_t wait_value(uint64_t value, uint64_t timeout_ns);

    // Snapshot the current counter value.
    uint64_t get_value() const;

    // Internal convenience: wait for the binary-completion case (a
    // runtime-managed event the worker complete()s to value 1).
    vx_result_t wait(uint64_t timeout_ns) {
        return wait_value(1, timeout_ns);
    }

    void set_profile(uint64_t queued_ns, uint64_t submit_ns,
                     uint64_t start_ns, uint64_t end_ns);
    vx_result_t get_profile(vx_profile_info_t* out);

    Device*  device() { return device_; }

private:
    friend class RefCounted<Event>;
    explicit Event(Device* dev);
    ~Event();

    Device*                       device_;
    mutable std::mutex            mu_;
    std::condition_variable       cv_;
    // Counter is mutated under mu_; reads under mu_ for memory ordering with
    // waiters. Plain uint64_t rather than atomic because every read/write
    // path already takes mu_ for the condvar interaction.
    uint64_t                      counter_ = 0;
    vx_result_t                   error_   = VX_SUCCESS;
    bool                          has_profile_ = false;
    vx_profile_info_t             profile_ {};
};

// ============================================================================
// Handle conversion helpers.
// ============================================================================

inline Device* to_device(vx_device_h h) { return static_cast<Device*>(h); }
inline Buffer* to_buffer(vx_buffer_h h) { return static_cast<Buffer*>(h); }
inline Queue*  to_queue (vx_queue_h  h) { return reinterpret_cast<Queue*>(h);  }
inline Event*  to_event (vx_event_h  h) { return reinterpret_cast<Event*>(h);  }
inline Module* to_module(vx_module_h h) { return reinterpret_cast<Module*>(h); }
inline Kernel* to_kernel(vx_kernel_h h) { return reinterpret_cast<Kernel*>(h); }

inline vx_device_h to_handle(Device* d) { return static_cast<vx_device_h>(d); }
inline vx_buffer_h to_handle(Buffer* b) { return static_cast<vx_buffer_h>(b); }
inline vx_queue_h  to_handle(Queue*  q) { return reinterpret_cast<vx_queue_h>(q);  }
inline vx_event_h  to_handle(Event*  e) { return reinterpret_cast<vx_event_h>(e);  }
inline vx_module_h to_handle(Module* m) { return reinterpret_cast<vx_module_h>(m); }
inline vx_kernel_h to_handle(Kernel* k) { return reinterpret_cast<vx_kernel_h>(k); }

// ============================================================================
// Wall clock helper for runtime-synthesized profile timestamps.
// ============================================================================

inline uint64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

} // namespace vx

#endif // __VX_VORTEX2_INTERNAL_H__
