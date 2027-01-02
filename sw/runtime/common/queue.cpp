// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#include "vortex2_internal.h"

#include "common.h" // CACHE_BLOCK_SIZE
#include "occupancy.h"
#include <VX_types.h>
#include <cp_launch_abi.h>

#include <algorithm>
#include <array>
#include <cstring>

namespace vx {

// The admission contract of a launch, checked by vx_enqueue_launch and by a
// command batch (vx_enqueue_commands) alike. A CTA runs on one core, so its
// block fits the core's threads (NUM_WARPS x NUM_THREADS) and its shared
// memory the core's local memory. Every warp of a CTA, and of all the CTAs of
// its cluster, is resident at once, so together they must fit the kernel's
// register fit (the warps whose registers the register file holds at its
// register count; a launch without a kernel runs with every register): the
// CTA dispatcher never places a warp past it, so a larger CTA or cluster
// could never be admitted and the launch would never finish. A grid-less
// launch (a draw's fragment kick) admits no CTA, so only the block and shared
// memory bounds apply; an indirect launch (`device_grid`) takes its grid from
// device memory, so its CTAs are always checked. ndim 0 is the legacy hatch:
// the caller programmed the launch DCRs itself.
static vx_result_t check_launch_admission(Device *device, Kernel *kernel, uint32_t ndim,
                                          const uint32_t *grid, const uint32_t *block,
                                          const uint32_t *cluster, uint32_t lmem_size,
                                          bool device_grid) {
  if (ndim == 0) {
    return VX_SUCCESS;
  }
  uint64_t nt = 0, nw = 0, lmem_cap = 0, rows = 0, parts = 0, align = 0, set_regs = 0;
  vx_result_t r;
  if ((r = device->query_caps(VX_CAPS_NUM_THREADS, &nt)) != VX_SUCCESS)
    return r;
  if ((r = device->query_caps(VX_CAPS_NUM_WARPS, &nw)) != VX_SUCCESS)
    return r;
  if ((r = device->query_caps(VX_CAPS_LOCAL_MEM_SIZE, &lmem_cap)) != VX_SUCCESS)
    return r;
  if ((r = device->query_caps(VX_CAPS_REG_FILE_ROWS, &rows)) != VX_SUCCESS)
    return r;
  if ((r = device->query_caps(VX_CAPS_REG_FILE_PARTS, &parts)) != VX_SUCCESS)
    return r;
  if ((r = device->query_caps(VX_CAPS_REG_FILE_ALIGN, &align)) != VX_SUCCESS)
    return r;
  if ((r = device->query_caps(VX_CAPS_NUM_RV_REGS, &set_regs)) != VX_SUCCESS)
    return r;
  uint64_t block_size = 1, ctas = 1, cluster_ctas = 1;
  for (uint32_t i = 0; i < ndim; ++i) {
    block_size *= block[i];
    ctas *= grid[i];
    cluster_ctas *= cluster[i];
  }
  if (block_size > nt * nw || lmem_size > lmem_cap) {
    return VX_ERR_INVALID_VALUE;
  }
  if (ctas == 0 && !device_grid) {
    return VX_SUCCESS;
  }
  const uint64_t regs = kernel ? kernel->num_regs() : 0;
  const uint64_t fit = gpr_fit_warps(nw, rows, parts, set_regs, align, regs);
  const uint64_t cta_warps = (block_size + nt - 1) / nt;
  if (cta_warps * cluster_ctas > fit) {
    return VX_ERR_OUT_OF_RESOURCES;
  }
  return VX_SUCCESS;
}

// ============================================================================
// Construction / destruction
// ============================================================================

Queue::Queue(Device* dev, const vx_queue_info_t& info, bool holds_device_ref)
    : device_(dev),
      priority_(static_cast<uint32_t>(info.priority)),
      flags_(info.flags),
      holds_device_ref_(holds_device_ref) {
    if (holds_device_ref_) {
        device_->retain();
    }
    device_->register_queue(this);
    worker_ = std::thread([this]{ this->worker_loop(); });
}

Queue::~Queue() {
    // Drain + stop the worker. Push a shutdown flag and wake the worker;
    // it will finish any commands already in the FIFO and then return.
    {
        std::lock_guard<std::mutex> g(cmd_mu_);
        shutdown_ = true;
    }
    cmd_cv_.notify_all();
    if (worker_.joinable()) worker_.join();

    if (device_) {
        device_->unregister_queue(this);
        if (holds_device_ref_) {
            device_->release();
        }
    }
}

vx_result_t Queue::create(Device* dev, const vx_queue_info_t* info,
                          Queue** out) {
    if (!dev || !out) return VX_ERR_INVALID_VALUE;
    vx_queue_info_t default_info = {};
    default_info.struct_size = sizeof(default_info);
    default_info.priority    = VX_QUEUE_PRIORITY_NORMAL;
    default_info.flags       = 0;
    if (!info) info = &default_info;
    if (info->struct_size < sizeof(vx_queue_info_t)) return VX_ERR_INVALID_INFO;
    *out = new Queue(dev, *info, /*holds_device_ref=*/true);
    return VX_SUCCESS;
}

vx_result_t Queue::create_device_owned(Device* dev, Queue** out) {
    if (!dev || !out) {
        return VX_ERR_INVALID_VALUE;
    }
    vx_queue_info_t info = {};
    info.struct_size = sizeof(info);
    info.priority    = VX_QUEUE_PRIORITY_NORMAL;
    info.flags       = 0;
    *out = new Queue(dev, info, /*holds_device_ref=*/false);
    return VX_SUCCESS;
}

// ============================================================================
// Worker loop — processes commands strictly in FIFO order.
//
// Each command may have a wait-list of events that must complete before its
// work runs. The waits happen on the worker thread, so an enqueue gated on
// an unsignaled user event does not block the caller. In-order queue
// semantics are preserved because there is exactly one worker per Queue.
// ============================================================================

void Queue::worker_loop() {
    while (true) {
        Command cmd;
        {
            std::unique_lock<std::mutex> lk(cmd_mu_);
            cmd_cv_.wait(lk, [&]{ return shutdown_ || !commands_.empty(); });
            if (commands_.empty()) return;   // shutdown with empty queue
            cmd = std::move(commands_.front());
            commands_.pop_front();
        }

        // Wait for each external dependency. wait() blocks the worker but
        // not the caller; if a wait fails (event errored), short-circuit
        // the command's work and propagate the failure into completion.
        vx_result_t r = VX_SUCCESS;
        for (Event* dep : cmd.waits) {
            if (r == VX_SUCCESS) r = dep->wait(VX_TIMEOUT_INFINITE);
            dep->release();
        }

        uint64_t submit_ns = now_ns();
        uint64_t start_ns  = submit_ns;
        uint64_t end_ns    = submit_ns;

        {
            std::lock_guard<std::mutex> g(cmd_mu_);
            if (r == VX_SUCCESS && async_error_ != VX_SUCCESS) r = async_error_;
        }
        if (r == VX_SUCCESS && cmd.work) {
            r = cmd.work(&start_ns, &end_ns);
        }
        if (r != VX_SUCCESS) {
            std::lock_guard<std::mutex> g(cmd_mu_);
            if (async_error_ == VX_SUCCESS) async_error_ = r;
        }

        if (cmd.completion) {
            if (profiling_enabled()) {
                cmd.completion->set_profile(cmd.queued_ns, submit_ns,
                                            start_ns, end_ns);
            }
            cmd.completion->complete(r);
            cmd.completion->release();
        }
    }
}

// ============================================================================
// enqueue() — common builder: capture waits, allocate completion event,
// stuff the command into the FIFO, notify the worker.
// ============================================================================

vx_result_t Queue::enqueue(Command&& cmd, uint32_t nw, const vx_event_h* w,
                           vx_event_h* out) {
    if (nw != 0 && !w) return VX_ERR_INVALID_VALUE;

    // Retain each wait event so the caller can release them immediately
    // after enqueue returns. The worker releases them in turn after each
    // wait completes.
    cmd.waits.reserve(nw);
    for (uint32_t i = 0; i < nw; ++i) {
        if (!w[i]) return VX_ERR_INVALID_HANDLE;
        Event* e = to_event(w[i]);
        e->retain();
        cmd.waits.push_back(e);
    }

    // Completion event — created in QUEUED state. The worker will mark it
    // COMPLETE (or set ERROR status) once cmd.work runs. We hand the
    // caller one ref and the worker holds one ref.
    Event* completion = nullptr;
    auto r = Event::create(device_, &completion);
    if (r != VX_SUCCESS) {
        for (Event* e : cmd.waits) e->release();
        return r;
    }
    completion->retain();           // for the worker
    cmd.completion = completion;

    if (out) *out = to_handle(completion);
    else     completion->release(); // caller doesn't want it — drop caller's ref

    {
        std::lock_guard<std::mutex> g(cmd_mu_);
        commands_.push_back(std::move(cmd));
    }
    cmd_cv_.notify_one();
    return VX_SUCCESS;
}

// ============================================================================
// flush / finish
// ============================================================================

vx_result_t Queue::flush() {
    // The worker is already woken on each enqueue, so this is effectively
    // a no-op sync point for higher layers.
    cmd_cv_.notify_one();
    return VX_SUCCESS;
}

vx_result_t Queue::finish(uint64_t timeout_ns) {
    // Enqueue a sentinel barrier and wait for its completion event. This
    // is the in-order-queue contract: after finish returns, every
    // previously enqueued command has completed (the barrier sits behind
    // them in FIFO order).
    vx_event_h ev = nullptr;
    auto r = this->enqueue_barrier(0, nullptr, &ev);
    if (r != VX_SUCCESS) return r;
    r = to_event(ev)->wait(timeout_ns);
    to_event(ev)->release();
    if (r == VX_ERR_TIMEOUT) return r;
    // Report the first failure since the last finish, then let the queue run
    // again (the commands behind it completed with that error, unexecuted).
    std::lock_guard<std::mutex> g(cmd_mu_);
    if (async_error_ != VX_SUCCESS) {
        r = async_error_;
        async_error_ = VX_SUCCESS;
    }
    return r;
}

// ============================================================================
// Enqueue primitives — each wraps a Platform call into a Command lambda.
// ============================================================================

vx_result_t Queue::enqueue_write(Buffer* dst, uint64_t off, const void* host,
                                 uint64_t sz, uint32_t nw,
                                 const vx_event_h* w, vx_event_h* out) {
    if (!dst || (!host && sz != 0)) return VX_ERR_INVALID_VALUE;
    if (off + sz > dst->size())     return VX_ERR_INVALID_VALUE;

    // Retain dst for the worker's lifetime — caller may release the buffer
    // immediately after enqueue returns (matches OpenCL retain semantics).
    dst->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, dst, off, host, sz](uint64_t* s, uint64_t* e) {
        vx_result_t r;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            // Host->device through the CP's DMA engine (CMD_MEM_WRITE).
            r = device_->cp_submit_mem_write(dst->dev_address() + off,
                                             host, sz);
            *e = now_ns();
        }
        dst->release();
        return r;
    };
    auto r = this->enqueue(std::move(cmd), nw, w, out);
    if (r != VX_SUCCESS) dst->release();
    return r;
}

vx_result_t Queue::enqueue_read(void* host, Buffer* src, uint64_t so,
                                uint64_t sz, uint32_t nw,
                                const vx_event_h* w, vx_event_h* out) {
    if (!src || (!host && sz != 0)) return VX_ERR_INVALID_VALUE;
    if (so + sz > src->size())      return VX_ERR_INVALID_VALUE;

    src->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, host, src, so, sz](uint64_t* s, uint64_t* e) {
        vx_result_t r;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            // Device->host through the CP's DMA engine (CMD_MEM_READ).
            r = device_->cp_submit_mem_read(host,
                                            src->dev_address() + so, sz);
            *e = now_ns();
        }
        src->release();
        return r;
    };
    auto r = this->enqueue(std::move(cmd), nw, w, out);
    if (r != VX_SUCCESS) src->release();
    return r;
}

vx_result_t Queue::enqueue_copy(Buffer* dst, uint64_t do_, Buffer* src,
                                uint64_t so, uint64_t sz, uint32_t nw,
                                const vx_event_h* w, vx_event_h* out) {
    if (!dst || !src)               return VX_ERR_INVALID_VALUE;
    if (do_ + sz > dst->size())     return VX_ERR_INVALID_VALUE;
    if (so + sz > src->size())      return VX_ERR_INVALID_VALUE;

    dst->retain();
    src->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, dst, do_, src, so, sz](uint64_t* s, uint64_t* e) {
        vx_result_t r;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            // Device->device through the CP's DMA engine (CMD_MEM_COPY).
            r = device_->cp_submit_mem_copy(dst->dev_address() + do_,
                                            src->dev_address() + so, sz);
            *e = now_ns();
        }
        src->release();
        dst->release();
        return r;
    };
    auto r = this->enqueue(std::move(cmd), nw, w, out);
    if (r != VX_SUCCESS) { src->release(); dst->release(); }
    return r;
}

vx_result_t Queue::enqueue_launch(const vx_launch_info_t* info,
                                  uint32_t nw, const vx_event_h* w,
                                  vx_event_h* out) {
    if (!info) return VX_ERR_INVALID_VALUE;
    if (info->struct_size < sizeof(vx_launch_info_t))
        return VX_ERR_INVALID_INFO;
    if (info->ndim > 3) return VX_ERR_INVALID_VALUE;
    if (info->args_size != 0 && !info->args_host) return VX_ERR_INVALID_VALUE;

    // An extended launch is a one-command batch, which validates and stages
    // the chained structs.
    if (info->next != nullptr) {
        vx_command_t c = {};
        c.type = VX_COMMAND_LAUNCH;
        c.data.launch = info;
        return this->enqueue_commands(&c, 1, nw, w, out);
    }

    uint64_t tmem_cap = 0;
    auto caps_result = device_->query_caps(VX_CAPS_TMEM_COLS, &tmem_cap);
    if (caps_result != VX_SUCCESS) {
        return caps_result;
    }

    // info->kernel is a vx_kernel_h (vx_module_get_kernel). NULL is the legacy
    // escape hatch — the caller pre-programmed the PC DCRs itself. Retain the
    // kernel for the worker's lifetime so the underlying module image
    // (Kernel → Module → image Buffer) stays alive until the launch retires,
    // even if the caller releases the kernel immediately. The launch PCs are
    // derived from this handle inside the work lambda, so it is the only
    // kernel-state we capture.
    Kernel* kernel = (info->kernel != nullptr) ? to_kernel(info->kernel) : nullptr;
    if (kernel) kernel->retain();

    // Copy the args block now so the caller can free/reuse `info` (and the
    // memory it points at) the instant enqueue returns. An empty blob is the
    // legacy escape hatch — the caller pre-programmed the ARG DCRs itself.
    std::vector<uint8_t> args_blob;
    if (info->args_host && info->args_size > 0) {
        const uint8_t* p = static_cast<const uint8_t*>(info->args_host);
        args_blob.assign(p, p + info->args_size);
    }

    // Capture the launch descriptor by value into the work lambda so the
    // caller can free/reuse `info` immediately after enqueue returns.
    // ndim==0 is the legacy escape hatch — grid/block DCRs are left to the
    // host's prior vx_dcr_write calls (matches legacy vx_start semantics);
    // kernel==NULL and args_host==NULL are the analogous PC / ARG hatches.
    const uint32_t ndim      = info->ndim;
    const uint32_t lmem_size = info->lmem_size;
    std::array<uint32_t, 3> grid_in  = {1, 1, 1};
    std::array<uint32_t, 3> block_in = {1, 1, 1};
    for (uint32_t i = 0; i < ndim; ++i) {
        grid_in [i] = info->grid_dim [i];
        block_in[i] = info->block_dim[i];
    }
    // Cluster shape (CTAs guaranteed co-resident on a core). Normalise
    // zero entries to 1 (no grouping). Validate that grid_dim is a whole
    // multiple of cluster_dim along each in-use axis.
    std::array<uint32_t, 3> lg_in = {1, 1, 1};
    for (uint32_t i = 0; i < ndim; ++i) {
        uint32_t lg = info->cluster_dim[i];
        if (lg == 0) lg = 1;
        if (grid_in[i] % lg != 0) {
            if (kernel) kernel->release();
            return VX_ERR_INVALID_VALUE;
        }
        lg_in[i] = lg;
    }

    // A block larger than the core's threads would wrap the KMU block-size
    // descriptor, a shared-memory request larger than the core's local memory
    // would overrun its slot, and a CTA or cluster past the register fit would
    // never be admitted: refuse them here (the maxThreadsPerBlock contract).
    {
      auto r = check_launch_admission(device_, kernel, ndim, grid_in.data(),
                                      block_in.data(), lg_in.data(), lmem_size,
                                      false);
      if (r != VX_SUCCESS) {
        if (kernel)
          kernel->release();
        return r;
      }
    }

    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, kernel, ndim, lmem_size, tmem_cap, grid_in, block_in, lg_in,
                args_blob = std::move(args_blob)](uint64_t* s, uint64_t* e) {
        // Launch PCs, derived from the retained kernel handle. has_kernel is
        // false on the legacy escape hatch (caller pre-programmed the DCRs).
        // kernel_pc  → KERNEL_ENTRY: the selected kernel's function entry,
        //              read back per-CTA via VX_CSR_CTA_ENTRY.
        // program_pc → STARTUP_ADDR: the program image base where every warp
        //              begins executing (__vx_cta_entry is linked there).
        // Both are XLEN-wide (64-bit on build64) and split across the
        // paired *_ADDR0/1 / *_ENTRY0/1 DCRs below.
        const bool     has_kernel = (kernel != nullptr);
        const uint64_t kernel_pc  = has_kernel ? kernel->pc() : 0;
        const uint32_t kernel_regs = has_kernel ? kernel->num_regs() : 0;
        const uint64_t program_pc = has_kernel ? kernel->module()->base_address() : 0;
        // ---- Compute the full KMU descriptor (block_size, warp_step).
        uint64_t num_threads = 0, num_warps = 0;
        if (ndim > 0) {
            auto r = device_->query_caps(VX_CAPS_NUM_THREADS, &num_threads);
            if (r != VX_SUCCESS) {
                if (kernel) kernel->release();
                *s = *e = now_ns(); return r;
            }
            r = device_->query_caps(VX_CAPS_NUM_WARPS, &num_warps);
            if (r != VX_SUCCESS) {
                if (kernel) kernel->release();
                *s = *e = now_ns(); return r;
            }
        }
        uint32_t eff_block[3] = {1, 1, 1};
        for (uint32_t i = 0; i < ndim; ++i) eff_block[i] = block_in[i];
        uint32_t block_size = 1;
        for (uint32_t i = 0; i < ndim; ++i) block_size *= eff_block[i];
        const uint32_t tpw = (uint32_t)num_threads;
        const uint32_t ws_x = (ndim >= 1 && eff_block[0]) ?
                                tpw % eff_block[0] : 0;
        const uint32_t ws_y = (ndim >= 2 && eff_block[1]) ?
                                (tpw / eff_block[0]) % eff_block[1] : 0;
        const uint32_t ws_z = (ndim >= 3 && eff_block[2]) ?
                                (tpw / (eff_block[0] * eff_block[1]))
                                  % eff_block[2] : 0;

        // ---- Stage the kernel-args blob into a device scratch slot.
        // Empty blob → caller pre-programmed the ARG DCRs (legacy path).
        uint64_t args_addr   = 0;
        bool     args_pooled = false;
        bool     args_clean  = false;
        bool     args_staged = !args_blob.empty();
        if (args_staged) {
            auto r = device_->args_slot_acquire(args_blob.size(),
                                                &args_addr, &args_pooled, &args_clean);
            if (r != VX_SUCCESS) {
                if (kernel) kernel->release();
                *s = *e = now_ns(); return r;
            }
            r = device_->dev_write(args_addr, args_blob.data(),
                                   args_blob.size(), args_clean);
            if (r != VX_SUCCESS) {
                device_->args_slot_release(args_addr, args_pooled);
                if (kernel) kernel->release();
                *s = *e = now_ns();
                return r;
            }
        }

        vx_result_t r;
        {
            std::lock_guard<std::mutex> g(enqueue_mu_);

            // Program the KMU DCRs via CMD_DCR_WRITE descriptors through
            // the CP ring. has_kernel / args_staged false → caller
            // pre-programmed those DCRs (legacy escape hatch).
            #define WR(addr, val) do {                                        \
                auto _r = device_->cp_submit_dcr_write((addr), (uint32_t)(val)); \
                if (_r != VX_SUCCESS) {                                       \
                    if (args_staged)                                          \
                        device_->args_slot_release(args_addr, args_pooled);   \
                    if (kernel) kernel->release();                            \
                    *s = *e = now_ns();                                       \
                    return _r;                                                \
                }                                                             \
            } while (0)
            if (has_kernel && kernel->module()->has_tls()) {
              const uint64_t tls = kernel->module()->tls_dcr();
              WR(VX_DCR_BASE_TLS_LO, tls & 0xffffffffu);
              WR(VX_DCR_BASE_TLS_HI, tls >> 32);
            }
            if (has_kernel) {
                WR(VX_DCR_KMU_STARTUP_ADDR0, program_pc & 0xffffffffu);
                WR(VX_DCR_KMU_STARTUP_ADDR1, program_pc >> 32);
                WR(VX_DCR_KMU_KERNEL_ENTRY0, kernel_pc & 0xffffffffu);
                WR(VX_DCR_KMU_KERNEL_ENTRY1, kernel_pc >> 32);
            }
            // The register count is the kernel's, or every register (0) for
            // a caller-programmed PC: never the previous launch's.
            if (has_kernel || ndim > 0) {
              WR(VX_DCR_KMU_NUM_REGS, kernel_regs);
            }
            if (args_staged) {
                WR(VX_DCR_KMU_STARTUP_ARG0, args_addr & 0xffffffffu);
                WR(VX_DCR_KMU_STARTUP_ARG1, args_addr >> 32);
            }

            if (ndim > 0) {
                WR(VX_DCR_KMU_BLOCK_DIM_X, eff_block[0]);
                WR(VX_DCR_KMU_BLOCK_DIM_Y, eff_block[1]);
                WR(VX_DCR_KMU_BLOCK_DIM_Z, eff_block[2]);
                WR(VX_DCR_KMU_GRID_DIM_X,  grid_in[0]);
                WR(VX_DCR_KMU_GRID_DIM_Y,  ndim >= 2 ? grid_in[1] : 1);
                WR(VX_DCR_KMU_GRID_DIM_Z,  ndim >= 3 ? grid_in[2] : 1);
                WR(VX_DCR_KMU_LMEM_SIZE,   lmem_size);
                WR(VX_DCR_KMU_BLOCK_SIZE,  block_size);
                WR(VX_DCR_KMU_WARP_STEP_X, ws_x);
                WR(VX_DCR_KMU_WARP_STEP_Y, ws_y);
                WR(VX_DCR_KMU_WARP_STEP_Z, ws_z);
                WR(VX_DCR_KMU_CLUSTER_DIM_X, lg_in[0]);
                WR(VX_DCR_KMU_CLUSTER_DIM_Y, lg_in[1]);
                WR(VX_DCR_KMU_CLUSTER_DIM_Z, lg_in[2]);
            }
            // Extended launches run through enqueue_commands. Clear their
            // reservation even if an earlier batch only partially executed.
            if (tmem_cap) {
                WR(VX_DCR_KMU_TMEM_COLS, 0);
            }
            #undef WR

            *s = now_ns();
            // cp_submit_launch posts CMD_LAUNCH and polls Q_SEQNUM until
            // the engine retires (the engine retires only after Vortex
            // signals done, so Q_SEQNUM advance means the kernel
            // finished).
            r = device_->cp_submit_launch();
            *e = now_ns();
        }

        // Launch retired — the kernel has consumed its args. Return the
        // scratch slot to the pool for the next launch.
        if (args_staged)
            device_->args_slot_release(args_addr, args_pooled);
        if (kernel) kernel->release();
        return r;
    };
    auto r = this->enqueue(std::move(cmd), nw, w, out);
    if (r != VX_SUCCESS && kernel) kernel->release();
    return r;
}

namespace {

// CP wire opcodes for draw-descriptor steps — mirror the CommandProcessor
// opcode enum (sim/common/cmd_processor.h) and device.cpp.
constexpr uint8_t CP_OP_DCR_WRITE    = 0x04;
constexpr uint8_t CP_OP_CACHE_FLUSH  = 0x0A;
constexpr uint8_t CP_OP_LAUNCH_QMD   = 0x0B;
constexpr uint8_t CP_OP_LAUNCH_IND   = 0x0D;
// Fixed per-step stride in a draw descriptor (28-byte cmd-record prefix).
// Must equal CommandProcessor::DRAW_STEP_BYTES.
constexpr int     CP_DRAW_STEP_BYTES = 28;

// One captured command in an ordered batch / draw bundle. DCR writes carry
// (addr,value); launches carry the same state vx_enqueue_launch captures
// (retained kernel + copied args + grid/block), resolved to KMU DCRs on the
// worker thread.
struct CmdRec {
    bool                   is_launch = false;
    uint32_t               dcr_addr  = 0;
    uint32_t               dcr_value = 0;
    Kernel*                kernel    = nullptr;   // retained when is_launch
    std::vector<uint8_t>   args;
    uint32_t               ndim      = 0;
    uint32_t               lmem_size = 0;
    uint32_t               tmem_cols = 0;
    bool                   has_tmem  = false;
    std::array<uint32_t,3> grid      = {1, 1, 1};
    std::array<uint32_t,3> block     = {1, 1, 1};
    std::array<uint32_t,3> cluster   = {1, 1, 1};
    // Indirect launch: the descriptor header (skip_n and qmd_count are filled
    // at staging) and the number of following API commands it guards.
    bool                   indirect  = false;
    vortex::cp_ild_header_t ild{};
    uint32_t               skip_cmds = 0;
};

// Launch descriptors live in scratch slots, which the device allocator aligns to
// its block size; the command processor reads them as whole lines.
static_assert(CACHE_BLOCK_SIZE % vortex::CP_LAUNCH_DESC_ALIGN == 0,
              "launch descriptors must be line aligned");

// Commands a record expands to after an indirect launch, as its skip counts
// them. On the ring an indirect launch leaves L1 dirty whether or not it runs,
// as does every launch, so each launch after it is preceded by the flush
// cp_ring_append_ inserts. In a draw descriptor a launch is followed by its own
// flush step, which a predicate-only descriptor does not have, and an indirect
// launch is preceded by a full flush when the CP reads beneath the last-level
// cache (`ild_full_flush`).
uint32_t cmd_ring_count(const CmdRec& rec, bool in_draw, bool ild_full_flush) {
    if (!rec.is_launch) {
        return 1;
    }
    if (!in_draw || !rec.indirect) {
        return 2;
    }
    return (ild_full_flush ? 1 : 0) + 1 + ((rec.ild.ctl & vortex::CP_ILD_NO_LAUNCH) ? 0 : 1);
}

// Parse the extension chain of a launch into `r`. Validates every field the
// command processor would otherwise interpret as garbage.
vx_result_t cmd_parse_launch_ext(Device* device, const vx_launch_info_t* info,
                                 CmdRec& r) {
    // Every extension struct starts with {struct_size, next, type}.
    struct ext_header_t {
        size_t           struct_size;
        const void*      next;
        vx_struct_type_e type;
    };
    bool seen_tmem = false;
    for (const void* p = info->next; p != nullptr; ) {
        const auto* hdr = static_cast<const ext_header_t*>(p);
        if (hdr->struct_size < sizeof(ext_header_t)) {
            return VX_ERR_INVALID_INFO;
        }
        switch (hdr->type) {
        case VX_STRUCT_TYPE_LAUNCH_TMEM:
            if (hdr->struct_size < sizeof(vx_launch_tmem_t) || seen_tmem) {
                return VX_ERR_INVALID_INFO;
            }
            seen_tmem = true;
            r.tmem_cols = static_cast<const vx_launch_tmem_t*>(p)->tmem_cols;
            p = hdr->next;
            continue;
        case VX_STRUCT_TYPE_LAUNCH_INDIRECT:
            break;
        default:
            return VX_ERR_INVALID_INFO;
        }
        if (hdr->struct_size < sizeof(vx_launch_indirect_t) || r.indirect) {
            return VX_ERR_INVALID_INFO;
        }
        const vx_launch_indirect_t& x = *static_cast<const vx_launch_indirect_t*>(p);
        if (!device->cp_supports_indirect() || !device->cp_supports_qmd()) {
            return VX_ERR_NOT_SUPPORTED;
        }
        const bool no_launch = (x.flags & VX_INDIRECT_NO_LAUNCH) != 0;
        if ((x.flags & ~(VX_INDIRECT_PRED_INVERT | VX_INDIRECT_NO_LAUNCH)) != 0 ||
            (x.record_addr & 3) != 0 || (x.pred_addr & 3) != 0) {
            return VX_ERR_INVALID_VALUE;
        }
        if (no_launch && (info->kernel != nullptr || info->ndim != 0 ||
                          info->args_size != 0)) {
            return VX_ERR_INVALID_VALUE;
        }
        uint32_t ctl = 0;
        if (x.record_addr != 0) {
            if (!no_launch && info->ndim == 0) {
                return VX_ERR_INVALID_VALUE;
            }
            for (uint32_t d = 0; d < 3; ++d) {
                // The KMU cannot check a device-sourced grid against a cluster
                // shape, so clustered launches keep a host-known grid.
                if (!no_launch && d < info->ndim && info->cluster_dim[d] > 1) {
                    return VX_ERR_INVALID_VALUE;
                }
                if (x.grid_word[d] > VX_INDIRECT_ONE || x.grid_shift[d] > 15) {
                    return VX_ERR_INVALID_VALUE;
                }
                const bool used = no_launch || d < info->ndim;
                const uint32_t sel = used ? x.grid_word[d] : vortex::CP_ILD_SEL_ONE;
                const uint32_t sh  = used ? x.grid_shift[d] : 0;
                ctl |= sel << (vortex::CP_ILD_SEL_X_SH + 4 * d);
                ctl |= sh  << (vortex::CP_ILD_SHIFT_X_SH + 4 * d);
            }
            ctl |= vortex::CP_ILD_HAS_RECORD;
            r.ild.record_addr = x.record_addr;
            r.ild.x_bias      = x.x_bias;
            r.ild.x_div       = x.x_div;
        }
        if (x.pred_addr != 0) {
            ctl |= vortex::CP_ILD_HAS_PRED;
            if (x.flags & VX_INDIRECT_PRED_INVERT) {
                ctl |= vortex::CP_ILD_PRED_INV;
            }
            r.ild.pred_addr = x.pred_addr;
            r.ild.pred_ref  = x.pred_ref;
        }
        if (no_launch) {
            ctl |= vortex::CP_ILD_NO_LAUNCH;
        }
        r.ild.ctl   = ctl;
        r.indirect  = true;
        r.skip_cmds = x.skip_count;
        p = x.next;
    }
    return VX_SUCCESS;
}

// Per-launch device-scratch staging: args blob + QMD launch descriptor.
struct CmdStaged {
    uint64_t args_addr = 0; bool args_pooled = false; bool args_active = false;
    uint64_t qmd_addr  = 0; bool qmd_pooled  = false; bool qmd_active  = false;
    // qmd_addr holds an indirect launch descriptor rather than a plain QMD.
    bool     indirect  = false;
    bool     launches  = true;
    // Host copy of the packed QMD ([count, reserved, count x (dcr_addr, value)]) for
    // CPs without the CMD_LAUNCH_QMD decoder (see cmd_submit_launch).
    std::vector<uint32_t> qmd_words;
};

// Validate `commands`, copy into `recs`, retaining launched kernels (recorded
// in `retained`). On any validation error the retained kernels are released and
// the error is returned; on success the caller owns `retained`.
vx_result_t cmd_build_recs(Device* device, const vx_command_t* commands,
                           uint32_t count, std::vector<CmdRec>& recs,
                           std::vector<Kernel*>& retained) {
    recs.reserve(count);
    auto fail = [&](vx_result_t e) -> vx_result_t {
      for (Kernel *k : retained)
        k->release();
      retained.clear();
      return e;
    };
    uint64_t tmem_cap = 0;
    auto rq = device->query_caps(VX_CAPS_TMEM_COLS, &tmem_cap);
    if (rq != VX_SUCCESS) {
        return rq;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const vx_command_t& c = commands[i];
        CmdRec r;
        if (c.type == VX_COMMAND_DCR_WRITE) {
            r.dcr_addr  = c.data.dcr.addr;
            r.dcr_value = c.data.dcr.value;
        } else if (c.type == VX_COMMAND_LAUNCH) {
            const vx_launch_info_t* info = c.data.launch;
            if (!info) return fail(VX_ERR_INVALID_VALUE);
            if (info->struct_size < sizeof(vx_launch_info_t))
                return fail(VX_ERR_INVALID_INFO);
            if (info->ndim > 3) return fail(VX_ERR_INVALID_VALUE);
            if (info->args_size != 0 && !info->args_host)
                return fail(VX_ERR_INVALID_VALUE);
            r.is_launch = true;
            r.kernel = (info->kernel != nullptr) ? to_kernel(info->kernel) : nullptr;
            if (r.kernel) { r.kernel->retain(); retained.push_back(r.kernel); }
            if (info->args_host && info->args_size > 0) {
                const uint8_t* p = static_cast<const uint8_t*>(info->args_host);
                r.args.assign(p, p + info->args_size);
            }
            r.ndim      = info->ndim;
            r.lmem_size = info->lmem_size;
            for (uint32_t d = 0; d < info->ndim; ++d) {
                r.grid [d] = info->grid_dim [d];
                r.block[d] = info->block_dim[d];
            }
            for (uint32_t d = 0; d < info->ndim; ++d) {
                uint32_t lg = info->cluster_dim[d];
                if (lg == 0) lg = 1;
                if (r.grid[d] % lg != 0) return fail(VX_ERR_INVALID_VALUE);
                r.cluster[d] = lg;
            }
            if (info->next != nullptr) {
                auto re = cmd_parse_launch_ext(device, info, r);
                if (re != VX_SUCCESS) {
                    return fail(re);
                }
                if (r.skip_cmds > count - 1 - i) {
                    return fail(VX_ERR_INVALID_VALUE);
                }
            }
            // the vx_enqueue_launch contract
            auto ra = check_launch_admission(device, r.kernel, r.ndim, r.grid.data(),
                                             r.block.data(), r.cluster.data(), r.lmem_size,
                                             r.indirect);
            if (ra != VX_SUCCESS) {
              return fail(ra);
            }
            r.has_tmem = tmem_cap != 0;
            if (r.tmem_cols) {
                // All cluster members must fit concurrently. Divide the
                // capacity to avoid overflowing a product of dimensions.
                uint64_t available = tmem_cap;
                for (auto dim : r.cluster) {
                    available /= dim;
                }
                uint64_t budget = 32;
                while (budget < r.tmem_cols) {
                    budget <<= 1;
                }
                if (!r.ndim || budget > available) {
                    return fail(VX_ERR_INVALID_VALUE);
                }
            }
        } else {
            return fail(VX_ERR_INVALID_VALUE);
        }
        recs.push_back(std::move(r));
    }
    return VX_SUCCESS;
}

// Stage each launch's args AND its QMD launch descriptor into device scratch.
// Both are CP DMAs that must complete BEFORE the ring batch / OP_DRAW is
// submitted (the launch's CMD_LAUNCH_QMD reads the QMD from memory at drain
// time). The QMD is the KMU descriptor as a {count,reserved,(dcr_addr,value)...} list
// the CP replays — one launch command in place of ~18 CMD_DCR_WRITEs. Returns
// the first error; the caller releases any active slots in `staged`. `tpw` is
// threads-per-warp (NUM_THREADS) for the warp_step derivation. `in_draw`: the
// launches run as the steps of a draw descriptor rather than on the ring.
vx_result_t cmd_stage_qmds(Device* device_, const std::vector<CmdRec>& recs,
                           std::vector<CmdStaged>& staged, uint32_t tpw,
                           bool in_draw) {
    vx_result_t r = VX_SUCCESS;
    for (size_t i = 0; i < recs.size() && r == VX_SUCCESS; ++i) {
        const CmdRec& rec = recs[i];
        if (!rec.is_launch) continue;
        CmdStaged& st = staged[i];

        // 1) Args blob.
        if (!rec.args.empty()) {
            bool clean = false;
            r = device_->args_slot_acquire(rec.args.size(),
                                           &st.args_addr, &st.args_pooled, &clean);
            if (r != VX_SUCCESS) break;
            st.args_active = true;
            r = device_->dev_write(st.args_addr, rec.args.data(), rec.args.size(), clean);
            if (r != VX_SUCCESS) break;
        }

        // 2) KMU descriptor values (same derivation as vx_enqueue_launch).
        const bool     has_kernel = (rec.kernel != nullptr);
        const uint64_t kernel_pc  = has_kernel ? rec.kernel->pc() : 0;
        const uint32_t kernel_regs = has_kernel ? rec.kernel->num_regs() : 0;
        const uint64_t program_pc = has_kernel
                                  ? rec.kernel->module()->base_address() : 0;
        uint32_t eff_block[3] = {1, 1, 1};
        for (uint32_t d = 0; d < rec.ndim; ++d) eff_block[d] = rec.block[d];
        uint32_t block_size = 1;
        for (uint32_t d = 0; d < rec.ndim; ++d) block_size *= eff_block[d];
        const uint32_t ws_x = (rec.ndim >= 1 && eff_block[0]) ?
                                tpw % eff_block[0] : 0;
        const uint32_t ws_y = (rec.ndim >= 2 && eff_block[1]) ?
                                (tpw / eff_block[0]) % eff_block[1] : 0;
        const uint32_t ws_z = (rec.ndim >= 3 && eff_block[2]) ?
                                (tpw / (eff_block[0] * eff_block[1]))
                                  % eff_block[2] : 0;

        // 3) Pack the QMD: [count, reserved, then count × (dcr_addr, value)].
        std::vector<uint32_t> qmd;
        qmd.push_back(0);   // count placeholder
        qmd.push_back(0);
        auto put = [&](uint32_t addr, uint32_t val) {
            qmd.push_back(addr); qmd.push_back(val);
        };
        if (has_kernel && rec.kernel->module()->has_tls()) {
          const uint64_t tls = rec.kernel->module()->tls_dcr();
          put(VX_DCR_BASE_TLS_LO, uint32_t(tls & 0xffffffffu));
          put(VX_DCR_BASE_TLS_HI, uint32_t(tls >> 32));
        }
        if (has_kernel) {
            put(VX_DCR_KMU_STARTUP_ADDR0, uint32_t(program_pc & 0xffffffffu));
            put(VX_DCR_KMU_STARTUP_ADDR1, uint32_t(program_pc >> 32));
            put(VX_DCR_KMU_KERNEL_ENTRY0, uint32_t(kernel_pc & 0xffffffffu));
            put(VX_DCR_KMU_KERNEL_ENTRY1, uint32_t(kernel_pc >> 32));
        }
        // The register count is the kernel's, or every register (0) for a
        // caller-programmed PC: never the previous launch's.
        if (has_kernel || rec.ndim > 0) {
          put(VX_DCR_KMU_NUM_REGS, kernel_regs);
        }
        if (st.args_active) {
            put(VX_DCR_KMU_STARTUP_ARG0, uint32_t(st.args_addr & 0xffffffffu));
            put(VX_DCR_KMU_STARTUP_ARG1, uint32_t(st.args_addr >> 32));
        }
        if (rec.ndim > 0) {
            put(VX_DCR_KMU_BLOCK_DIM_X, eff_block[0]);
            put(VX_DCR_KMU_BLOCK_DIM_Y, eff_block[1]);
            put(VX_DCR_KMU_BLOCK_DIM_Z, eff_block[2]);
            put(VX_DCR_KMU_GRID_DIM_X,  rec.grid[0]);
            put(VX_DCR_KMU_GRID_DIM_Y,  rec.ndim >= 2 ? rec.grid[1] : 1);
            put(VX_DCR_KMU_GRID_DIM_Z,  rec.ndim >= 3 ? rec.grid[2] : 1);
            put(VX_DCR_KMU_LMEM_SIZE,   rec.lmem_size);
            put(VX_DCR_KMU_BLOCK_SIZE,  block_size);
            put(VX_DCR_KMU_WARP_STEP_X, ws_x);
            put(VX_DCR_KMU_WARP_STEP_Y, ws_y);
            put(VX_DCR_KMU_WARP_STEP_Z, ws_z);
            put(VX_DCR_KMU_CLUSTER_DIM_X, rec.cluster[0]);
            put(VX_DCR_KMU_CLUSTER_DIM_Y, rec.cluster[1]);
            put(VX_DCR_KMU_CLUSTER_DIM_Z, rec.cluster[2]);
        }
        if (rec.has_tmem) {
            put(VX_DCR_KMU_TMEM_COLS, rec.tmem_cols);
        }
        qmd[0] = uint32_t((qmd.size() - 2) / 2);   // pair count

        // 4) Stage the QMD into device memory when the CP decodes
        // CMD_LAUNCH_QMD; otherwise keep only the host copy that
        // cmd_submit_launch replays as plain ring commands. An indirect launch
        // stages its descriptor: the header line, then the same QMD body.
        st.qmd_words = std::move(qmd);
        if (rec.indirect) {
            // The CP starts skipping at the command after this one, which in
            // a draw descriptor is its own flush step when it launches.
            const bool ild_full_flush = in_draw && !device_->cp_dma_llc_client();
            uint32_t ring_skip = (in_draw && !(rec.ild.ctl & vortex::CP_ILD_NO_LAUNCH)) ? 1 : 0;
            for (uint32_t k = 1; k <= rec.skip_cmds; ++k) {
                ring_skip += cmd_ring_count(recs[i + k], in_draw, ild_full_flush);
            }
            if (ring_skip > 0xFFFF) {
                r = VX_ERR_INVALID_VALUE;
                break;
            }
            vortex::cp_ild_header_t hdr = rec.ild;
            hdr.skip_n    = uint16_t(ring_skip);
            hdr.qmd_count = st.qmd_words[0];
            const size_t pair_bytes = (st.qmd_words.size() - 2) * sizeof(uint32_t);
            std::vector<uint8_t> ild(vortex::CP_ILD_HEADER_BYTES + pair_bytes);
            std::memcpy(ild.data(), &hdr, sizeof(hdr));
            std::memcpy(ild.data() + vortex::CP_ILD_HEADER_BYTES,
                        st.qmd_words.data() + 2, pair_bytes);
            r = device_->args_slot_acquire(ild.size(), &st.qmd_addr, &st.qmd_pooled);
            if (r != VX_SUCCESS) {
                break;
            }
            st.qmd_active = true;
            st.indirect   = true;
            st.launches   = (rec.ild.ctl & vortex::CP_ILD_NO_LAUNCH) == 0;
            r = device_->dev_write(st.qmd_addr, ild.data(), ild.size());
            if (r != VX_SUCCESS) {
                break;
            }
        } else if (device_->cp_supports_qmd()) {
            const uint64_t qmd_bytes = st.qmd_words.size() * sizeof(uint32_t);
            bool clean = false;
            r = device_->args_slot_acquire(qmd_bytes, &st.qmd_addr, &st.qmd_pooled, &clean);
            if (r != VX_SUCCESS) break;
            st.qmd_active = true;
            r = device_->dev_write(st.qmd_addr, st.qmd_words.data(), qmd_bytes, clean);
            if (r != VX_SUCCESS) break;
        }
    }
    return r;
}

// Submit one staged launch: CMD_LAUNCH_QMD when the CP decodes it, else
// replay the descriptor pairs as CMD_DCR_WRITEs followed by a plain
// CMD_LAUNCH.
vx_result_t cmd_submit_launch(Device* device_, const CmdStaged& st) {
    if (st.qmd_active && st.qmd_addr % vortex::CP_LAUNCH_DESC_ALIGN != 0) {
        return VX_ERR_INTERNAL;
    }
    if (st.indirect) {
        return device_->cp_submit_launch_indirect(st.qmd_addr, st.launches);
    }
    if (device_->cp_supports_qmd()) {
        return device_->cp_submit_launch_qmd(st.qmd_addr);
    }
    const auto& qmd = st.qmd_words;
    const uint32_t count = qmd.empty() ? 0 : qmd[0];
    for (uint32_t k = 0; k < count; ++k) {
        auto r = device_->cp_submit_dcr_write(qmd[2 + 2 * k], qmd[3 + 2 * k]);
        if (r != VX_SUCCESS) return r;
    }
    return device_->cp_submit_launch();
}

} // namespace

vx_result_t Queue::enqueue_commands(const vx_command_t* commands,
                                    uint32_t count, uint32_t nw,
                                    const vx_event_h* w, vx_event_h* out) {
    if (!commands || count == 0) return VX_ERR_INVALID_VALUE;

    std::vector<CmdRec>  recs;
    std::vector<Kernel*> retained;   // released if enqueue() fails (work won't run)
    auto rb = cmd_build_recs(device_, commands, count, recs, retained);
    if (rb != VX_SUCCESS) return rb;

    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, recs = std::move(recs)](uint64_t* s, uint64_t* e)
                   -> vx_result_t {
        // Device occupancy for the KMU warp_step computation (same as
        // enqueue_launch); resolved once for the whole batch.
        uint64_t num_threads = 0, num_warps = 0;
        auto rq = device_->query_caps(VX_CAPS_NUM_THREADS, &num_threads);
        if (rq == VX_SUCCESS)
            rq = device_->query_caps(VX_CAPS_NUM_WARPS, &num_warps);
        if (rq != VX_SUCCESS) {
            for (const CmdRec& rec : recs) if (rec.kernel) rec.kernel->release();
            *s = *e = now_ns();
            return rq;
        }

        // Step 1 — stage each launch's args + QMD into device scratch.
        std::vector<CmdStaged> staged(recs.size());
        const uint32_t tpw = (uint32_t)num_threads; (void)num_warps;
        vx_result_t r = cmd_stage_qmds(device_, recs, staged, tpw, false);

        // Step 2 — emit the whole sequence as one ring batch: each launch is a
        // single CMD_LAUNCH_QMD (the CP replays the staged descriptor); FF/state
        // DCR writes pass through directly. One doorbell, one poll.
        if (r == VX_SUCCESS) {
            std::lock_guard<std::mutex> g(enqueue_mu_);
            *s = now_ns();
            // Programmed ahead of the batch so it cannot land inside a range an
            // indirect launch skips.
            r = device_->ensure_mmu_satp();
            device_->cp_batch_begin();
            for (size_t i = 0; i < recs.size() && r == VX_SUCCESS; ++i) {
                const CmdRec& rec = recs[i];
                r = rec.is_launch
                  ? cmd_submit_launch(device_, staged[i])
                  : device_->cp_submit_dcr_write(rec.dcr_addr, rec.dcr_value);
            }
            // Always close the batch (commit + poll + drain) even on a mid-batch
            // error so the partial sequence retires and the lock releases.
            auto re = device_->cp_batch_end();
            if (r == VX_SUCCESS) r = re;
            *e = now_ns();
        } else {
            *s = *e = now_ns();
        }

        // Batch drained → release the args + QMD scratch slots and the kernels.
        for (auto& st : staged) {
            if (st.args_active) device_->args_slot_release(st.args_addr, st.args_pooled);
            if (st.qmd_active)  device_->args_slot_release(st.qmd_addr,  st.qmd_pooled);
        }
        for (const CmdRec& rec : recs) if (rec.kernel) rec.kernel->release();
        return r;
    };

    auto r = this->enqueue(std::move(cmd), nw, w, out);
    if (r != VX_SUCCESS) {                 // work lambda won't run → release kernels
        for (Kernel* k : retained) k->release();
        return r;
    }
    return r;
}

vx_result_t Queue::enqueue_draw(const vx_command_t* commands,
                                uint32_t count, uint32_t nw,
                                const vx_event_h* w, vx_event_h* out) {
    if (!commands || count == 0) return VX_ERR_INVALID_VALUE;

    std::vector<CmdRec>  recs;
    std::vector<Kernel*> retained;
    auto rb = cmd_build_recs(device_, commands, count, recs, retained);
    if (rb != VX_SUCCESS) return rb;

    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, recs = std::move(recs)](uint64_t* s, uint64_t* e)
                   -> vx_result_t {
        // Resolve occupancy (warp_step) + core count (per-stage cache flush).
        uint64_t num_threads = 0, num_warps = 0, num_cores = 0;
        auto rq = device_->query_caps(VX_CAPS_NUM_THREADS, &num_threads);
        if (rq == VX_SUCCESS)
            rq = device_->query_caps(VX_CAPS_NUM_WARPS, &num_warps);
        if (rq == VX_SUCCESS)
            rq = device_->query_caps(VX_CAPS_NUM_CORES, &num_cores);
        if (rq != VX_SUCCESS) {
            for (const CmdRec& rec : recs) if (rec.kernel) rec.kernel->release();
            *s = *e = now_ns();
            return rq;
        }

        // Only when the CP advertises OP_DRAW decode (CP DEV_CAPS bit 25). On a
        // CP without it (e.g. an RTL CP whose OP_DRAW mirror is not yet
        // synth-validated), fall back to streaming the same launches + DCRs as a
        // ring batch — functionally identical, just N ring commands instead of 1.
        // Draw bundles embed CP_OP_LAUNCH_QMD steps, so OP_DRAW also requires
        // the QMD decoder (and its staged descriptors).
        const bool use_op_draw = device_->cp_supports_draw()
                              && device_->cp_supports_qmd();

        // Step 1 — stage each launch's args + QMD into device scratch.
        std::vector<CmdStaged> staged(recs.size());
        const uint32_t tpw = (uint32_t)num_threads; (void)num_warps;
        vx_result_t r = cmd_stage_qmds(device_, recs, staged, tpw, use_op_draw);

        // Step 2 — build the resident draw descriptor: [u32 num_steps] then
        // 28-byte cmd-record steps. A launch becomes a CMD_LAUNCH_QMD step
        // followed by an L1-only CMD_CACHE_FLUSH step, so each stage's results
        // reach the last-level cache before the next stage launches. The whole
        // draw is then a single OP_DRAW ring command the CP expands on-device.
        uint64_t desc_addr = 0; bool desc_pooled = false; bool desc_active = false;
        if (r == VX_SUCCESS && use_op_draw) {
            std::vector<uint8_t> desc(4, 0);   // header placeholder
            uint32_t num_steps = 0;
            auto put_step = [&](uint8_t opcode, uint8_t flags, uint64_t a0, uint64_t a1) {
                uint8_t step[CP_DRAW_STEP_BYTES] = {0};
                step[0] = opcode;
                step[1] = flags;
                std::memcpy(step + 4,  &a0, sizeof(a0));
                std::memcpy(step + 12, &a1, sizeof(a1));
                desc.insert(desc.end(), step, step + CP_DRAW_STEP_BYTES);
                ++num_steps;
            };
            for (size_t i = 0; i < recs.size(); ++i) {
                const CmdRec& rec = recs[i];
                if (rec.is_launch && staged[i].indirect) {
                    // the CP reads the predicate and grid an earlier kernel wrote
                    if (!device_->cp_dma_llc_client()) {
                        put_step(CP_OP_CACHE_FLUSH, (VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS) << VX_CP_FLUSH_OP_SHIFT, num_cores, 0);
                    }
                    put_step(CP_OP_LAUNCH_IND, 0, staged[i].qmd_addr, 0);
                    if (staged[i].launches) {
                        put_step(CP_OP_CACHE_FLUSH, (VX_FENCE_ACQ | VX_FENCE_REL) << VX_CP_FLUSH_OP_SHIFT, num_cores, 0);
                    }
                } else if (rec.is_launch) {
                    put_step(CP_OP_LAUNCH_QMD, 0, staged[i].qmd_addr, 0);
                    put_step(CP_OP_CACHE_FLUSH, (VX_FENCE_ACQ | VX_FENCE_REL) << VX_CP_FLUSH_OP_SHIFT, num_cores, 0);
                } else {
                    put_step(CP_OP_DCR_WRITE, 0, rec.dcr_addr, rec.dcr_value);
                }
            }
            std::memcpy(desc.data(), &num_steps, sizeof(num_steps));
            bool desc_clean = false;
            r = device_->args_slot_acquire(desc.size(), &desc_addr, &desc_pooled, &desc_clean);
            if (r == VX_SUCCESS) {
                desc_active = true;
                r = device_->dev_write(desc_addr, desc.data(), desc.size(), desc_clean);
            }
        }

        // Step 3 — submit. OP_DRAW: one ring command the CP expands on-device,
        // draining each launch (the inter-stage barrier) with no host between.
        // Fallback: the same sequence as a single ring batch (one doorbell).
        if (r == VX_SUCCESS) {
            std::lock_guard<std::mutex> g(enqueue_mu_);
            *s = now_ns();
            if (use_op_draw) {
                r = device_->cp_submit_draw(desc_addr);
            } else {
                r = device_->ensure_mmu_satp();
                device_->cp_batch_begin();
                for (size_t i = 0; i < recs.size() && r == VX_SUCCESS; ++i) {
                    const CmdRec& rec = recs[i];
                    r = rec.is_launch
                      ? cmd_submit_launch(device_, staged[i])
                      : device_->cp_submit_dcr_write(rec.dcr_addr, rec.dcr_value);
                }
                auto re = device_->cp_batch_end();
                if (r == VX_SUCCESS) r = re;
            }
            *e = now_ns();
        } else {
            *s = *e = now_ns();
        }

        if (desc_active) device_->args_slot_release(desc_addr, desc_pooled);
        for (auto& st : staged) {
            if (st.args_active) device_->args_slot_release(st.args_addr, st.args_pooled);
            if (st.qmd_active)  device_->args_slot_release(st.qmd_addr,  st.qmd_pooled);
        }
        for (const CmdRec& rec : recs) if (rec.kernel) rec.kernel->release();
        return r;
    };

    auto r = this->enqueue(std::move(cmd), nw, w, out);
    if (r != VX_SUCCESS) {
        for (Kernel* k : retained) k->release();
        return r;
    }
    return r;
}

vx_result_t Queue::enqueue_barrier(uint32_t nw, const vx_event_h* w,
                                   vx_event_h* out) {
    // A barrier is a no-op work item; its purpose is to introduce a
    // synchronization point that completes only after all waits resolve.
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [](uint64_t* s, uint64_t* e) {
        uint64_t t = now_ns();
        *s = t; *e = t;
        return VX_SUCCESS;
    };
    return this->enqueue(std::move(cmd), nw, w, out);
}

// ============================================================================
// Rect-DMA helpers — software fallback for the *_rect enqueues. Each rect is
// decomposed into linear transfers; a future CP DMA descriptor with native
// 3D stride can replace the per-row loop without an API change.
// ============================================================================

namespace {

struct ResolvedRect {
    size_t region[3];
    size_t buffer_origin[3];
    size_t host_origin[3];
    size_t buffer_row, buffer_slice;
    size_t host_row, host_slice;
};

// Apply OpenCL pitch defaults (0 row pitch -> region[0]; 0 slice pitch ->
// region[1] * row_pitch) and reject a degenerate region or a pitch too
// small to hold its row / slice.
vx_result_t resolve_rect(const vx_rect_info_t& in, ResolvedRect* out) {
    for (int i = 0; i < 3; ++i) {
        out->region[i]        = in.region[i];
        out->buffer_origin[i] = in.buffer_origin[i];
        out->host_origin[i]   = in.host_origin[i];
    }
    if (in.region[0] == 0 || in.region[1] == 0 || in.region[2] == 0)
        return VX_ERR_INVALID_VALUE;
    out->buffer_row   = in.buffer_row_pitch   ? in.buffer_row_pitch
                                              : in.region[0];
    out->buffer_slice = in.buffer_slice_pitch ? in.buffer_slice_pitch
                                              : out->buffer_row * in.region[1];
    out->host_row     = in.host_row_pitch     ? in.host_row_pitch
                                              : in.region[0];
    out->host_slice   = in.host_slice_pitch   ? in.host_slice_pitch
                                              : out->host_row * in.region[1];
    if (out->buffer_row < in.region[0] || out->host_row < in.region[0])
        return VX_ERR_INVALID_VALUE;
    // The slice pitch only strides between slices, so it is used solely when
    // region[2] > 1. A single-slice rect (region[2] == 1) never dereferences it
    // -- e.g. a 1D image array is presented as {width, layers, 1} with a slice
    // pitch of image_row_pitch, legitimately smaller than row * layers. Only
    // enforce the lower bound where the slice pitch is actually addressed.
    if (in.region[2] > 1 &&
        (out->buffer_slice < out->buffer_row * in.region[1] ||
         out->host_slice   < out->host_row   * in.region[1]))
        return VX_ERR_INVALID_VALUE;
    return VX_SUCCESS;
}

// Byte offset of row `row` of slice `sl` within one side of the rect.
uint64_t rect_off(const size_t origin[3], size_t row_pitch, size_t slice_pitch,
                  size_t sl, size_t row) {
    return (uint64_t)(origin[2] + sl)  * slice_pitch
         + (uint64_t)(origin[1] + row) * row_pitch
         + origin[0];
}

// Highest byte (exclusive) one side of the rect touches — for bounds checks.
uint64_t rect_span(const size_t region[3], const size_t origin[3],
                   size_t row_pitch, size_t slice_pitch) {
    return rect_off(origin, row_pitch, slice_pitch,
                    region[2] - 1, region[1] - 1) + region[0];
}

// Walk the rect, invoking row_fn(buffer_off, host_off, len) for each
// contiguous run — once for the whole rect when it is fully contiguous,
// otherwise once per row. Stops at the first failing transfer.
template <class Fn>
vx_result_t rect_for_each(const ResolvedRect& r, Fn&& row_fn) {
    const bool contig =
        r.buffer_row   == r.region[0] &&
        r.host_row     == r.region[0] &&
        r.buffer_slice == r.region[1] * r.region[0] &&
        r.host_slice   == r.region[1] * r.region[0];
    if (contig) {
        return row_fn(
            rect_off(r.buffer_origin, r.buffer_row, r.buffer_slice, 0, 0),
            rect_off(r.host_origin,   r.host_row,   r.host_slice,   0, 0),
            (uint64_t)r.region[0] * r.region[1] * r.region[2]);
    }
    for (size_t sl = 0; sl < r.region[2]; ++sl) {
        for (size_t row = 0; row < r.region[1]; ++row) {
            auto rc = row_fn(
                rect_off(r.buffer_origin, r.buffer_row, r.buffer_slice, sl, row),
                rect_off(r.host_origin,   r.host_row,   r.host_slice,   sl, row),
                (uint64_t)r.region[0]);
            if (rc != VX_SUCCESS) return rc;
        }
    }
    return VX_SUCCESS;
}

} // namespace

vx_result_t Queue::enqueue_read_rect(void* host_dst, Buffer* src,
                                     const vx_rect_info_t* info,
                                     uint32_t nw, const vx_event_h* w,
                                     vx_event_h* out) {
    if (!src || !host_dst || !info)                  return VX_ERR_INVALID_VALUE;
    if (info->struct_size < sizeof(vx_rect_info_t))  return VX_ERR_INVALID_INFO;
    ResolvedRect rr;
    auto r = resolve_rect(*info, &rr);
    if (r != VX_SUCCESS) return r;
    if (rect_span(rr.region, rr.buffer_origin, rr.buffer_row, rr.buffer_slice)
        > src->size())
        return VX_ERR_INVALID_VALUE;

    src->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, host_dst, src, rr](uint64_t* s, uint64_t* e) {
        vx_result_t rc;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            rc = rect_for_each(rr, [&](uint64_t bo, uint64_t ho, uint64_t len) {
                return device_->dev_read((uint8_t*)host_dst + ho,
                                         src->dev_address() + bo, len);
            });
            *e = now_ns();
        }
        src->release();
        return rc;
    };
    auto rr_enq = this->enqueue(std::move(cmd), nw, w, out);
    if (rr_enq != VX_SUCCESS) src->release();
    return rr_enq;
}

vx_result_t Queue::enqueue_write_rect(Buffer* dst, const void* host_src,
                                      const vx_rect_info_t* info,
                                      uint32_t nw, const vx_event_h* w,
                                      vx_event_h* out) {
    if (!dst || !host_src || !info)                  return VX_ERR_INVALID_VALUE;
    if (info->struct_size < sizeof(vx_rect_info_t))  return VX_ERR_INVALID_INFO;
    ResolvedRect rr;
    auto r = resolve_rect(*info, &rr);
    if (r != VX_SUCCESS) return r;
    if (rect_span(rr.region, rr.buffer_origin, rr.buffer_row, rr.buffer_slice)
        > dst->size())
        return VX_ERR_INVALID_VALUE;

    dst->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, dst, host_src, rr](uint64_t* s, uint64_t* e) {
        vx_result_t rc;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            std::vector<Device::DevRow> rows;
            rc = rect_for_each(rr, [&](uint64_t bo, uint64_t ho, uint64_t len) {
              rows.push_back({dst->dev_address() + bo, ho, len});
              return VX_SUCCESS;
            });
            if (rc == VX_SUCCESS) {
              rc = device_->dev_write_rows(rows.data(), rows.size(), host_src);
            }
            *e = now_ns();
        }
        dst->release();
        return rc;
    };
    auto rr_enq = this->enqueue(std::move(cmd), nw, w, out);
    if (rr_enq != VX_SUCCESS) dst->release();
    return rr_enq;
}

vx_result_t Queue::enqueue_copy_rect(Buffer* dst, Buffer* src,
                                     const vx_rect_info_t* info,
                                     uint32_t nw, const vx_event_h* w,
                                     vx_event_h* out) {
    if (!dst || !src || !info)                       return VX_ERR_INVALID_VALUE;
    if (info->struct_size < sizeof(vx_rect_info_t))  return VX_ERR_INVALID_INFO;
    ResolvedRect rr;
    auto r = resolve_rect(*info, &rr);
    if (r != VX_SUCCESS) return r;
    // buffer_* describes the destination, host_* the source.
    if (rect_span(rr.region, rr.buffer_origin, rr.buffer_row, rr.buffer_slice)
        > dst->size())
        return VX_ERR_INVALID_VALUE;
    if (rect_span(rr.region, rr.host_origin, rr.host_row, rr.host_slice)
        > src->size())
        return VX_ERR_INVALID_VALUE;

    dst->retain();
    src->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, dst, src, rr](uint64_t* s, uint64_t* e) {
        vx_result_t rc;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            std::vector<Device::DevRow> rows;
            rc = rect_for_each(rr, [&](uint64_t do_, uint64_t so, uint64_t len) {
              rows.push_back({dst->dev_address() + do_, src->dev_address() + so, len});
              return VX_SUCCESS;
            });
            if (rc == VX_SUCCESS) {
              rc = device_->dev_copy_rows(rows.data(), rows.size());
            }
            *e = now_ns();
        }
        src->release();
        dst->release();
        return rc;
    };
    auto rr_enq = this->enqueue(std::move(cmd), nw, w, out);
    if (rr_enq != VX_SUCCESS) { src->release(); dst->release(); }
    return rr_enq;
}

vx_result_t Queue::enqueue_fill_buffer(Buffer* dst, uint64_t offset,
                                       uint64_t size, const void* pattern,
                                       size_t pattern_size, uint32_t nw,
                                       const vx_event_h* w, vx_event_h* out) {
    if (!dst || !pattern)             return VX_ERR_INVALID_VALUE;
    if (pattern_size == 0)            return VX_ERR_INVALID_VALUE;
    if (size % pattern_size != 0)     return VX_ERR_INVALID_VALUE;
    if (offset + size > dst->size())  return VX_ERR_INVALID_VALUE;

    std::vector<uint8_t> pat(static_cast<const uint8_t*>(pattern),
                             static_cast<const uint8_t*>(pattern) + pattern_size);
    dst->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, dst, offset, size, pat = std::move(pat)]
               (uint64_t* s, uint64_t* e) {
        vx_result_t r = VX_SUCCESS;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            // Stage one bounded chunk of the repeated pattern and upload it
            // in a loop — avoids a host allocation the full size of a large
            // fill.
            const uint64_t kChunkCap = 64 * 1024;
            uint64_t chunk = kChunkCap - (kChunkCap % pat.size());  // whole patterns
            if (chunk > size) chunk = size;
            std::vector<uint8_t> staging(chunk);
            for (uint64_t i = 0; i < chunk; i += pat.size())
                std::memcpy(staging.data() + i, pat.data(), pat.size());
            for (uint64_t done = 0; done < size && r == VX_SUCCESS; done += chunk) {
                uint64_t n = std::min<uint64_t>(chunk, size - done);
                r = device_->dev_write(dst->dev_address() + offset + done,
                                       staging.data(), n);
            }
            *e = now_ns();
        }
        dst->release();
        return r;
    };
    auto rc = this->enqueue(std::move(cmd), nw, w, out);
    if (rc != VX_SUCCESS) dst->release();
    return rc;
}

vx_result_t Queue::enqueue_map(Buffer* buf, uint64_t offset, uint64_t size,
                               uint32_t flags, uint32_t nw,
                               const vx_event_h* w, vx_event_h* out,
                               void** out_host_ptr) {
    if (!buf || !out_host_ptr) return VX_ERR_INVALID_VALUE;
    // Reserve the host mirror now so the caller gets a valid pointer
    // synchronously; the READ population runs on the worker in queue order.
    auto r = buf->map_reserve(offset, size, flags, out_host_ptr);
    if (r != VX_SUCCESS) return r;

    buf->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, buf](uint64_t* s, uint64_t* e) {
        vx_result_t rc;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            rc = buf->map_commit();
            *e = now_ns();
        }
        buf->release();
        return rc;
    };
    r = this->enqueue(std::move(cmd), nw, w, out);
    if (r != VX_SUCCESS) {
        buf->release();
        buf->map_cancel();
        *out_host_ptr = nullptr;
    }
    return r;
}

vx_result_t Queue::enqueue_unmap(Buffer* buf, void* host_ptr, uint32_t nw,
                                 const vx_event_h* w, vx_event_h* out) {
    if (!buf) return VX_ERR_INVALID_HANDLE;
    buf->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, buf, host_ptr](uint64_t* s, uint64_t* e) {
        vx_result_t r;
        {
            *s = now_ns();
            std::lock_guard<std::mutex> g(enqueue_mu_);
            r = buf->unmap(host_ptr);
            *e = now_ns();
        }
        buf->release();
        return r;
    };
    auto rc = this->enqueue(std::move(cmd), nw, w, out);
    if (rc != VX_SUCCESS) buf->release();
    return rc;
}

vx_result_t Queue::enqueue_dcr_write(uint32_t addr, uint32_t value,
                                     uint32_t nw, const vx_event_h* w,
                                     vx_event_h* out) {
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, addr, value](uint64_t* s, uint64_t* e) {
        *s = now_ns();
        std::lock_guard<std::mutex> g(enqueue_mu_);
        auto r = device_->cp_submit_dcr_write(addr, value);
        *e = now_ns();
        return r;
    };
    return this->enqueue(std::move(cmd), nw, w, out);
}

vx_result_t Queue::enqueue_dcr_read(uint32_t addr, uint32_t* host_dst,
                                    uint32_t nw, const vx_event_h* w,
                                    vx_event_h* out) {
    if (!host_dst) return VX_ERR_INVALID_VALUE;

    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, addr, host_dst](uint64_t* s, uint64_t* e) {
        *s = now_ns();
        std::lock_guard<std::mutex> g(enqueue_mu_);
        auto r = device_->cp_submit_dcr_read(addr, /*tag=*/0, host_dst);
        *e = now_ns();
        return r;
    };
    return this->enqueue(std::move(cmd), nw, w, out);
}

vx_result_t Queue::enqueue_signal(Event* ev, uint64_t value,
                                  uint32_t nw, const vx_event_h* w,
                                  vx_event_h* out) {
    if (!ev) return VX_ERR_INVALID_HANDLE;
    // Retain the target event for the duration the work item lives in the
    // queue; release in the work lambda after signaling.
    ev->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [ev, value](uint64_t* s, uint64_t* e) {
        *s = now_ns();
        // Host-side timeline signal. The event counter is the authoritative
        // cross-queue rendezvous point (see enqueue_wait_value): advancing it
        // here, in this queue's FIFO order, wakes any worker blocked on the
        // event. No CP ring op — a device-side signal would only matter to a
        // device-side wait, which the single in-order ring cannot support.
        ev->signal(value);
        ev->release();
        *e = now_ns();
        return VX_SUCCESS;
    };
    return this->enqueue(std::move(cmd), nw, w, out);
}

vx_result_t Queue::enqueue_wait_value(Event* ev, uint64_t value,
                                      uint32_t nw, const vx_event_h* w,
                                      vx_event_h* out) {
    if (!ev) return VX_ERR_INVALID_HANDLE;
    ev->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [ev, value](uint64_t* s, uint64_t* e) {
        *s = now_ns();
        // Host-side timeline wait on the event counter. We deliberately do
        // NOT post a device-side CMD_EVENT_WAIT: the CP ring is a single
        // in-order ring shared by every queue, so a blocking wait at its head
        // stalls all commands behind it — including the producer's SIGNAL when
        // that SIGNAL is enqueued on another queue (cross-queue
        // wait-before-signal), which deadlocks. The host counter is
        // authoritative and is advanced by every signal path (Event::signal /
        // Event::complete), so blocking the worker here preserves this queue's
        // in-order semantics without touching the CP ring.
        vx_result_t r = ev->wait_value(value, VX_TIMEOUT_INFINITE);
        ev->release();
        *e = now_ns();
        return r;
    };
    return this->enqueue(std::move(cmd), nw, w, out);
}

} // namespace vx

// ============================================================================
// C entry points
// ============================================================================

using namespace vx;

extern "C" vx_result_t vx_queue_create(vx_device_h dev,
                                       const vx_queue_info_t* info,
                                       vx_queue_h* out) {
    VX_C_ENTRY_TRY
    if (!dev || !out) return VX_ERR_INVALID_VALUE;
    Queue* q = nullptr;
    auto r = Queue::create(to_device(dev), info, &q);
    if (r != VX_SUCCESS) return r;
    *out = to_handle(q);
    return VX_SUCCESS;
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_queue_retain(vx_queue_h q) {
    if (!q) return VX_ERR_INVALID_HANDLE;
    to_queue(q)->retain();
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_queue_release(vx_queue_h q) {
    if (!q) return VX_ERR_INVALID_HANDLE;
    to_queue(q)->release();
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_queue_flush(vx_queue_h q) {
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->flush();
}

extern "C" vx_result_t vx_queue_finish(vx_queue_h q, uint64_t timeout_ns) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->finish(timeout_ns);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_launch(vx_queue_h q,
                                         const vx_launch_info_t* info,
                                         uint32_t nw, const vx_event_h* w,
                                         vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_launch(info, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_commands(vx_queue_h q,
                                           const vx_command_t* commands,
                                           uint32_t count, uint32_t nw,
                                           const vx_event_h* w,
                                           vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_commands(commands, count, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_draw(vx_queue_h q,
                                       const vx_command_t* commands,
                                       uint32_t count, uint32_t nw,
                                       const vx_event_h* w,
                                       vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_draw(commands, count, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_copy(vx_queue_h q,
                                       vx_buffer_h dst, uint64_t do_,
                                       vx_buffer_h src, uint64_t so,
                                       uint64_t sz, uint32_t nw,
                                       const vx_event_h* w, vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_copy(to_buffer(dst), do_, to_buffer(src), so,
                                     sz, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_read(vx_queue_h q, void* host_dst,
                                       vx_buffer_h src, uint64_t so,
                                       uint64_t sz, uint32_t nw,
                                       const vx_event_h* w, vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_read(host_dst, to_buffer(src), so, sz, nw,
                                     w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_write(vx_queue_h q,
                                        vx_buffer_h dst, uint64_t off,
                                        const void* host_src, uint64_t sz,
                                        uint32_t nw, const vx_event_h* w,
                                        vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_write(to_buffer(dst), off, host_src, sz, nw,
                                      w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_barrier(vx_queue_h q, uint32_t nw,
                                          const vx_event_h* w,
                                          vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_barrier(nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_read_rect(vx_queue_h q, void* host_dst,
                                            vx_buffer_h src,
                                            const vx_rect_info_t* info,
                                            uint32_t nw, const vx_event_h* w,
                                            vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q || !src) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_read_rect(host_dst, to_buffer(src), info,
                                          nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_write_rect(vx_queue_h q, vx_buffer_h dst,
                                             const void* host_src,
                                             const vx_rect_info_t* info,
                                             uint32_t nw, const vx_event_h* w,
                                             vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q || !dst) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_write_rect(to_buffer(dst), host_src, info,
                                           nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_copy_rect(vx_queue_h q, vx_buffer_h dst,
                                            vx_buffer_h src,
                                            const vx_rect_info_t* info,
                                            uint32_t nw, const vx_event_h* w,
                                            vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q || !dst || !src) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_copy_rect(to_buffer(dst), to_buffer(src), info,
                                          nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_fill_buffer(vx_queue_h q, vx_buffer_h dst,
                                              uint64_t offset, uint64_t size,
                                              const void* pattern,
                                              size_t pattern_size,
                                              uint32_t nw, const vx_event_h* w,
                                              vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q || !dst) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_fill_buffer(to_buffer(dst), offset, size,
                                            pattern, pattern_size, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_map(vx_queue_h q, vx_buffer_h buf,
                                      uint64_t offset, uint64_t size,
                                      uint32_t flags, uint32_t nw,
                                      const vx_event_h* w, vx_event_h* out,
                                      void** out_host_ptr) {
    VX_C_ENTRY_TRY
    if (!q || !buf) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_map(to_buffer(buf), offset, size, flags,
                                    nw, w, out, out_host_ptr);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_unmap(vx_queue_h q, vx_buffer_h buf,
                                        void* host_ptr, uint32_t nw,
                                        const vx_event_h* w, vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q || !buf) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_unmap(to_buffer(buf), host_ptr, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_dcr_write(vx_queue_h q,
                                            uint32_t addr, uint32_t value,
                                            uint32_t nw, const vx_event_h* w,
                                            vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_dcr_write(addr, value, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_dcr_read(vx_queue_h q,
                                           uint32_t addr, uint32_t* host_dst,
                                           uint32_t nw, const vx_event_h* w,
                                           vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_dcr_read(addr, host_dst, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_signal(vx_queue_h q, vx_event_h ev,
                                         uint64_t value,
                                         uint32_t nw, const vx_event_h* w,
                                         vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q || !ev) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_signal(to_event(ev), value, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_wait_value(vx_queue_h q, vx_event_h ev,
                                             uint64_t value,
                                             uint32_t nw, const vx_event_h* w,
                                             vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q || !ev) return VX_ERR_INVALID_HANDLE;
    return to_queue(q)->enqueue_wait_value(to_event(ev), value, nw, w, out);
    VX_C_ENTRY_CATCH
}
