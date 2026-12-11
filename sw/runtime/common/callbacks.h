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
// callbacks.h — runtime dispatcher contract between libvortex.so and each
// backend's libvortex-<NAME>.so.
//
// At vx_device_open time, the dispatcher (sw/runtime/stub/vortex.cpp) dlopens
// the backend library named by $VORTEX_DRIVER, resolves vx_dev_init, and
// calls it to populate a callbacks_t with the backend's implementations.
//
// The backend is a pure transport HAL providing exactly three things:
//   * device lifecycle           — dev_open / dev_close
//   * a register channel to CP   — cp_reg_read / cp_reg_write
//   * CP-visible host memory     — host_mem_alloc / host_mem_free
//
// All return values are 0 on success, non-zero on failure.
// ============================================================================

#ifndef CALLBACKS_H
#define CALLBACKS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {

  // ----- Device lifecycle -----
  // dev_open creates a backend-private device context (returned as void*).
  // The dispatcher wraps it in a vx::Device. All one-time platform setup
  // (device handle, CP-reachable device-memory aperture) happens here.
  int (*dev_open)  (void** out_dev_ctx);
  int (*dev_close) (void*  dev_ctx);

  // ----- CP register channel -----
  // A 32-bit read/write window into the Command Processor regfile — the
  // entire control plane (doorbell via Q_TAIL, status via Q_SEQNUM, and
  // the device/ISA caps window). `off` is the CP-internal regfile offset
  // (matches hw/rtl/cp/VX_cp_axil_regfile.sv); the backend forwards it to
  // its physical MMIO mechanism, applying any platform base itself.
  int (*cp_reg_write)(void* dev_ctx, uint32_t off, uint32_t value);
  int (*cp_reg_read) (void* dev_ctx, uint32_t off, uint32_t* out_value);

  // ----- CP-visible host memory -----
  // Allocates host-resident memory the CP's m_axi_host master can DMA.
  // Returns BOTH a CPU-addressable pointer (out_host_ptr — the runtime
  // memcpy's the command ring / DMA staging through it) and the device-
  // side address the CP uses to reach the same bytes (out_cp_addr).
  // host_mem_free is keyed by that cp_addr. The region must be coherent
  // with the CP's m_axi_host view (no explicit sync callback).
  int (*host_mem_alloc)(void* dev_ctx, uint64_t size,
                        void** out_host_ptr, uint64_t* out_cp_addr);
  int (*host_mem_free) (void* dev_ctx, uint64_t cp_addr);

  // Refresh the host (CPU) view of ONE region after the CP has written it —
  // called by the core before it reads a MEM_READ staging buffer through
  // out_host_ptr. Backends whose host memory is genuinely coherent with the
  // CP's view implement this as a no-op returning 0. Backends that shadow
  // CP memory (device-resident staging) sync exactly this region, and ONLY
  // on this call: a blanket refresh of every region from a polling thread
  // overwrites staging another thread is concurrently filling for an upload
  // (measured on V80 silicon: src buffers uploaded as zeros).
  int (*host_mem_pull) (void* dev_ctx, uint64_t cp_addr);

  // Mirror of host_mem_pull for the other direction: make ONE region's host
  // writes visible to the CP — called by the core after it has finished
  // filling a staging buffer, before submitting the command that names it.
  // Coherent backends: no-op. Shadowing backends sync exactly this region,
  // on the calling (owning) thread. The push/pull pair is the ONLY sync of
  // generic regions; the backend itself syncs only what it owns (the ring
  // at each doorbell, the head/completion lines it manages).
  int (*host_mem_push) (void* dev_ctx, uint64_t cp_addr);

  // ----- Device-address backing (optional) -----
  // On a platform whose device addresses are translated by an IOMMU (an SoC
  // sharing system memory with the host), back [addr, addr+size) with memory
  // before the device touches it, and release it again; unmap is keyed by
  // addr. NULL on platforms with dedicated, always-backed device memory.
  int (*dev_mem_map)   (void* dev_ctx, uint64_t addr, uint64_t size);
  int (*dev_mem_unmap) (void* dev_ctx, uint64_t addr);

  // ----- Imported host memory -----
  // Back the device physical range [dev_addr, dev_addr + size) with the
  // caller's page-aligned host memory, so kernels and CP DMA reach those bytes
  // in place; mem_unimport detaches it. Left NULL by a backend whose device
  // cannot address host memory directly. mem_import returns 0, or
  // VX_ERR_NOT_SUPPORTED when the range does not fit the granularity its
  // memory aliases at, or -1 on another failure.
  int (*mem_import)(void *dev_ctx, uint64_t dev_addr, void *host_ptr,
                    uint64_t size);
  int (*mem_unimport)(void *dev_ctx, uint64_t dev_addr, uint64_t size);

  // ----- Device clock (optional) -----
  // The clock the device runs at, in MHz, when the device can tell (an FPGA
  // image built for its own kernel clock). NULL, or a nonzero return, leaves
  // VX_CAPS_CLOCK_RATE at the configured VX_CFG_PLATFORM_CLOCK_RATE.
  int (*clock_rate)(void* dev_ctx, uint32_t* out_mhz);

} callbacks_t;

// Each backend's vortex.cpp implements this function (typically via the
// shared template in <callbacks.inc>) to populate the table.
int vx_dev_init(callbacks_t* callbacks);

#ifdef __cplusplus
}
#endif

#endif // CALLBACKS_H
