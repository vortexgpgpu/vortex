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
// vortex2.h — minimal async runtime for the Vortex Command Processor.
//
// Canonical Vortex runtime API. Provides device/queue/buffer/event handles
// with refcounted lifecycle, asynchronous command submission, OpenCL-shaped
// events with wait lists, and per-command profiling timestamps.
//
// All upper-layer translators (POCL, chipStar, future Vulkan/CUDA/HIP/
// Metal/OpenGL) should target this API directly. The legacy synchronous
// API is a thin wrapper layered on top of these entry points.
// ============================================================================

#ifndef __VX_VORTEX2_H__
#define __VX_VORTEX2_H__

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

// This public header is deliberately self-contained: it includes
// standard C headers ONLY — never VX_config.h or any other Vortex
// build-time header. Hardware configuration is discovered at runtime
// via vx_device_query(); nothing here depends on the build config.

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Opaque handles
// ============================================================================

// Device + buffer handles are void* for ABI stability across runtime builds.
typedef void* vx_device_h;
typedef void* vx_buffer_h;

typedef struct vx_queue*  vx_queue_h;
typedef struct vx_event*  vx_event_h;
typedef struct vx_module* vx_module_h;
typedef struct vx_kernel* vx_kernel_h;

// ============================================================================
// Device capability IDs  (vx_device_query)
// ============================================================================

#define VX_CAPS_VERSION             0x0   // implementation version
#define VX_CAPS_NUM_THREADS         0x1   // number of threads per warp
#define VX_CAPS_NUM_WARPS           0x2   // number of warps per core
#define VX_CAPS_NUM_CORES           0x3   // number of total cores
#define VX_CAPS_CACHE_LINE_SIZE     0x4   // cache line size in bytes
#define VX_CAPS_GLOBAL_MEM_SIZE     0x5   // global memory size in bytes
#define VX_CAPS_LOCAL_MEM_SIZE      0x6   // local memory size per core in bytes
#define VX_CAPS_ISA_FLAGS           0x7   // device ISA flags
#define VX_CAPS_NUM_MEM_BANKS       0x8   // number of memory banks
#define VX_CAPS_MEM_BANK_SIZE       0x9   // memory bank size in bytes
#define VX_CAPS_NUM_CLUSTERS        0xA   // number of clusters
#define VX_CAPS_SOCKET_SIZE         0xB   // number of cores per socket
#define VX_CAPS_ISSUE_WIDTH         0xC   // issue width per core
#define VX_CAPS_CLOCK_RATE          0xD   // pipeline clock rate in MHz
#define VX_CAPS_PEAK_MEM_BW         0xE   // peak memory bandwidth (MB/s)
#define VX_CAPS_VM_SUPPORT          0xF   // 1 if the device has an MMU (VM), else 0
#define VX_CAPS_VM_PINNED_SIZE      0x10  // pinned-region total size (bytes); 0 if disabled
#define VX_CAPS_VM_PINNED_FREE      0x11  // pinned-region free  size (bytes); 0 if disabled
#define VX_CAPS_CP_INDIRECT         0x12  // 1 if launches accept vx_launch_indirect_t, else 0
#define VX_CAPS_RTU_TRACE_DEPTH 0x13      // ray traces a warp may hold open at once; 0 without an RTU
#define VX_CAPS_DISPLAY             0x14  // 1 if the device has a display engine, else 0
#define VX_CAPS_TMEM_COLS           0x15  // tensor memory columns per core, or 0
#define VX_CAPS_TCU_BLOCKS          0x16  // tensor blocks per core, or 0
#define VX_CAPS_NUM_RV_REGS 0x17          // x registers per thread: 32, or 64-256 with register windows
#define VX_CAPS_REG_FILE_ROWS 0x18        // registers per register-file partition (one per warp-register); 0 if unknown
#define VX_CAPS_REG_FILE_PARTS 0x19       // register-file partitions per core; warps are spread round-robin; 0 if unknown
#define VX_CAPS_REG_FILE_ALIGN 0x1A       // a warp's register count is rounded up to a multiple of this (4 or the bank count)
#define VX_CAPS_TEX_FEATURES 0x1B         // the TEX unit's optional decoder features (VX_TEX_FEATURE_*); 0 without TEX

// ============================================================================
// Device ISA flags  (decode a VX_CAPS_ISA_FLAGS query result)
// ============================================================================

// Standard-extension flags — bit positions are the RISC-V `misa`
// register layout, fixed by the ISA spec. Inlined as literals so this
// public header stays self-contained (must match VX_CFG_MISA_STD in
// VX_config.toml).
#define VX_ISA_STD_A                (1ull << 0)
#define VX_ISA_STD_C                (1ull << 2)
#define VX_ISA_STD_D                (1ull << 3)
#define VX_ISA_STD_E                (1ull << 4)
#define VX_ISA_STD_F                (1ull << 5)
#define VX_ISA_STD_H                (1ull << 7)
#define VX_ISA_STD_I                (1ull << 8)
#define VX_ISA_STD_N                (1ull << 13)
#define VX_ISA_STD_Q                (1ull << 16)
#define VX_ISA_STD_S                (1ull << 18)
#define VX_ISA_STD_V                (1ull << 21)
#define VX_ISA_ARCH(flags)          (1ull << (((flags >> 30) & 0x3) + 4))
// Custom-extension flags — Vortex `misa` custom field, bits 32+ (must
// match VX_CFG_MISA_EXT in VX_config.toml).
#define VX_ISA_EXT_ICACHE           (1ull << (32 + 0))
#define VX_ISA_EXT_DCACHE           (1ull << (32 + 1))
#define VX_ISA_EXT_L2CACHE          (1ull << (32 + 2))
#define VX_ISA_EXT_L3CACHE          (1ull << (32 + 3))
#define VX_ISA_EXT_LMEM             (1ull << (32 + 4))
#define VX_ISA_EXT_ZICOND           (1ull << (32 + 5))
#define VX_ISA_EXT_TEX              (1ull << (32 + 6))
#define VX_ISA_EXT_RASTER           (1ull << (32 + 7))
#define VX_ISA_EXT_OM               (1ull << (32 + 8))
#define VX_ISA_EXT_TCU              (1ull << (32 + 9))
#define VX_ISA_EXT_DXA              (1ull << (32 + 10))
#define VX_ISA_EXT_RTU              (1ull << (32 + 11))
#define VX_ISA_EXT_TFU              (1ull << (32 + 12))
#define VX_ISA_EXT_ZFHMIN           (1ull << (32 + 13))
#define VX_ISA_EXT_LDST_WIDE        (1ull << (32 + 14))
#define VX_ISA_EXT_LDST_MATRIX      (1ull << (32 + 15))
#define VX_ISA_EXT_ZACAS (1ull << (32 + 16))
// 64-bit atomics on a 32-bit hart (register pairs, VX_CFG_EXT_AMO64_ENABLE).
#define VX_ISA_EXT_AMO64            (1ull << (32 + 17))
// The OM blends an SRGB8A8 attachment in linear space (decode, blend, encode),
// at 8 bits of linear: below the blend precision Vulkan requires of an sRGB8
// destination, so vortexpipe merges blended sRGB attachments in software.
#define VX_ISA_EXT_OM_SRGB (1ull << (32 + 18))
// The TEX unit decodes the extended formats (block-compressed, half and packed
// float, sRGB, snorm, packed 16-bit) and addresses the canonical texture layout
// (VX_DCR_TEX_LAYOUT); a half-float result returns as two channels per vx_tex.
#define VX_ISA_EXT_TEX_FMT (1ull << (32 + 19))
// With VX_ISA_EXT_TEX_FMT: the unit decodes BC6H and BC7 too
// (VX_CFG_TEX_FMT_BPTC_ENABLE); without it those formats sample in software.
#define VX_ISA_EXT_TEX_BPTC (1ull << (32 + 20))
// Fixed-function geometry front end in RASTER (VX_DCR_GEOM_ARG; 32+19/20 are
// reserved for the TEX formats, 32+22 for the descriptor unit): primitive
// assembly, clip, cull and setup in hardware, primitives walked in API order.
#define VX_ISA_EXT_GEOM (1ull << (32 + 21))
// Descriptor-mode TEX (every device with VX_ISA_EXT_TEX): a
// vx_tex with funct2 bit VX_TEX_FUNCT2_DESC samples the texture whose resident
// descriptor -- the software sampler's gfx_sw_texstate_t, read as
// sw/common/gfx_tex_desc.h says -- sits at the warp's VX_CSR_TEX_DESC address,
// instead of a DCR stage, from any shader stage.
#define VX_ISA_EXT_TEX_DESC (1ull << (32 + 22))
// Where the FPU departs from IEEE 754, which F and D require. Each bit reads 0
// on an IEEE FPU, and on devices built before the bits existed.
// FMA, divide and square root flush subnormal operands and results to zero.
#define VX_ISA_FPU_FTZ (1ull << (32 + 23))
// FMA, divide and square root ignore the rounding mode and round to nearest
// even, in F32 at least.
#define VX_ISA_FPU_RNE_ONLY (1ull << (32 + 24))
// Where the TFU (VX_ISA_EXT_TFU) runs at least at the FPU's own rate, so a
// fast-math lowering onto it costs no throughput. Each bit reads 0 without a
// TFU, and on devices built before the bits existed.
// TFU rcp keeps pace with the FP divider: lower fast-math divides to rcp.
#define VX_ISA_TFU_RCP_FAST (1ull << (32 + 25))
// TFU rsqrt keeps pace with the FP square root: lower fast-math inverse sqrt to
// rsqrt. sqrt itself stays on the FPU.
#define VX_ISA_TFU_RSQRT_FAST (1ull << (32 + 26))
// The FPU computes on the x registers (Zfinx; Zdinx on RV64): there are no f
// registers, FP loads/stores or FP<->integer moves, and misa.F/D stay clear.
#define VX_ISA_EXT_ZFINX (1ull << (32 + 27))
// With VX_ISA_EXT_ZFINX on RV64: D computes on the x registers too (Zdinx).
#define VX_ISA_EXT_ZDINX (1ull << (32 + 28))
// Descriptor-mode depth compare (VX_CFG_TEX_DESC_CMP_ENABLE, with TEX): a
// vx_tex_cmp may name the warp's VX_CSR_TEX_DESC descriptor.
#define VX_ISA_EXT_TEX_DESC_CMP (1ull << (32 + 29))
// Bits 32+30..31: log2 of the x registers per thread over 32 (0 = 32 on a
// device without register windows, and on devices built before the field
// existed); VX_CAPS_NUM_RV_REGS decodes it.
#define VX_ISA_RV_REGS(flags) (32ull << (((flags) >> (32 + 30)) & 0x3))

// ============================================================================
// TEX unit features  (decode a VX_CAPS_TEX_FEATURES query result)
// ============================================================================

// The TEX unit's optional features, beyond VX_ISA_EXT_TEX_FMT: bit i is
// feature i. The query reads 0 without TEX and on devices built before it
// existed, so a driver takes the software path there.
// With VX_ISA_EXT_TEX_FMT: the unit decodes RGB10A2 and RGBA16 unorm too
// (VX_CFG_TEX_FMT_UNORM_ENABLE), as wide four-channel formats.
#define VX_TEX_FEATURE_FMT_UNORM (1ull << 0)
// Reserved: the exact F32 filter. No device reports it yet.
#define VX_TEX_FEATURE_FMT_F32 (1ull << 1)
// Reserved: four-result (f4) sampling. No device reports it yet.
#define VX_TEX_FEATURE_F4 (1ull << 2)

// ============================================================================
// Device memory access flags  (vx_buffer_create / vx_buffer_access)
// ============================================================================

#define VX_MEM_READ                 0x1
#define VX_MEM_WRITE                0x2
#define VX_MEM_READ_WRITE           0x3
#define VX_MEM_PIN_MEMORY           0x4
// Allocation returns a PHYSICAL device address (no VA translation).
#define VX_MEM_PHYS                 0x8
// Reserved: host memory reachable only by the Command Processor's host port,
// which the runtime allocates itself for the command ring and DMA staging.
// Neither kernels nor device copies reach it, so buffer creation rejects it.
#define VX_MEM_HOST                 0x10
// Use caller-owned host memory as the buffer's storage instead of allocating
// device memory, so the device reads and writes those bytes in place. On entry
// *out holds the host address, aligned to a 4 KiB page; size is rounded up to
// whole pages, which must stay mapped until the buffer is released. Backends
// whose device cannot reach host memory return VX_ERR_NOT_SUPPORTED.
// Deprecated as a vx_buffer_create flag, use vx_buffer_import(), which takes
// the host address as an input parameter. The flag path keeps working.
#define VX_MEM_IMPORT_HOST 0x20
// A sparse reservation: device virtual addresses with no memory behind them.
// Every page reads 0 and discards writes until vx_buffer_bind maps memory
// there. Needs a device with virtual memory; others return
// VX_ERR_NOT_SUPPORTED. With VX_MEM_PHYS, or at a fixed address
// (vx_buffer_reserve), it returns VX_ERR_INVALID_VALUE; without both
// VX_MEM_READ and VX_MEM_WRITE, VX_ERR_NOT_SUPPORTED.
#define VX_MEM_SPARSE               0x40

// ============================================================================
// Result type
// ============================================================================

typedef enum {
  VX_SUCCESS = 0,
  VX_ERR_INVALID_HANDLE = 1,
  VX_ERR_INVALID_INFO = 2,
  VX_ERR_INVALID_VALUE = 3,
  VX_ERR_OUT_OF_HOST_MEMORY = 4,
  VX_ERR_OUT_OF_DEVICE_MEMORY = 5,
  VX_ERR_DEVICE_LOST = 6,
  VX_ERR_TIMEOUT = 7,
  VX_ERR_EVENT_FAILED = 8,
  VX_ERR_NOT_SUPPORTED = 9,
  VX_ERR_INTERNAL = 10,
  // The kernel names more x registers per thread than the device has
  // (VX_CAPS_NUM_RV_REGS): it was built for a larger register file.
  VX_ERR_KERNEL_REGS = 11,
  // A launch whose CTA, or whose cluster's CTAs together, need more warps than
  // the register file holds at the kernel's register count: they can never be
  // resident at once (like CUDA's cudaErrorLaunchOutOfResources).
  VX_ERR_OUT_OF_RESOURCES = 12,
  // The kernel's FP code computes on other registers than the device's FPU:
  // a Zfinx image on an F/D device or the reverse (VX_ISA_EXT_ZFINX). The two
  // share encodings, so it would compute wrong results instead of trapping.
  VX_ERR_KERNEL_ISA = 13
} vx_result_t;

const char* vx_result_string(vx_result_t r);

// ============================================================================
// Enums
// ============================================================================

typedef enum {
    VX_QUEUE_PRIORITY_LOW    = 0,
    VX_QUEUE_PRIORITY_NORMAL = 1,
    VX_QUEUE_PRIORITY_HIGH   = 2
} vx_queue_priority_e;

// ============================================================================
// Macros
// ============================================================================

#define VX_QUEUE_PROFILING_ENABLE  (1u << 0)

// Timeout sentinel — wait forever.
#define VX_TIMEOUT_INFINITE        ((uint64_t)-1)

// ============================================================================
// Versioned create-info structs
// ============================================================================

typedef struct {
    size_t              struct_size;
    const void*         next;
    vx_queue_priority_e priority;
    uint32_t            flags;
} vx_queue_info_t;

typedef struct {
    size_t       struct_size;
    const void*  next;
    // Kernel entry point (vx_module_get_kernel). NULL is the legacy escape
    // hatch — the caller is expected to have programmed the KMU PC DCRs
    // itself via prior vx_dcr_write calls.
    vx_kernel_h  kernel;
    // Kernel argument block as a host-side blob. The runtime stages it into
    // a device-side scratch slot at launch time and programs the KMU ARG
    // pointer — callers pass a host pointer and the runtime owns the device
    // staging. Buffers passed as kernel args appear as their uint64_t
    // device addresses inline in the blob (see vx_buffer_address).
    //
    // args_host may be NULL (args_size 0) — the legacy escape hatch: the
    // caller is expected to have programmed the ARG DCRs itself via prior
    // vx_dcr_write calls (matches the ndim==0 convention).
    const void*  args_host;
    size_t       args_size;
    uint32_t     ndim;            // 1, 2, or 3 (0 = legacy escape hatch)
    uint32_t     grid_dim [3];
    uint32_t     block_dim[3];
    uint32_t     lmem_size;
    uint32_t     cluster_dim[3];
} vx_launch_info_t;

// ----- Extension structs chained on an info struct's `next` -----
//
// Each starts with {struct_size, next, type}; `type` names the struct.
typedef enum {
    VX_STRUCT_TYPE_LAUNCH_INDIRECT = 1,
    VX_STRUCT_TYPE_LAUNCH_TMEM = 2
} vx_struct_type_e;

// Chain once on vx_launch_info_t.next to reserve tensor memory per CTA.
// Reservations round up to a power of two, at least 32 columns. Zero
// reserves nothing. All members of a cluster must fit on the same core.
// The launch returns VX_ERR_INVALID_VALUE when the rounded reservation
// exceeds VX_CAPS_TMEM_COLS divided by the CTAs of a cluster (so any
// nonzero reservation on a device without tensor memory), and for a
// nonzero reservation with ndim 0.
typedef struct {
    size_t           struct_size;
    const void*      next;
    vx_struct_type_e type;          // VX_STRUCT_TYPE_LAUNCH_TMEM
    uint32_t         tmem_cols;
} vx_launch_tmem_t;

// Indirect launch (chained on vx_launch_info_t.next; requires
// VX_CAPS_CP_INDIRECT). The command processor evaluates it on the device when
// the launch reaches the head of the queue, with no host read-back:
//
//   1. pred_addr != 0: execute iff (*(uint32_t*)pred_addr > pred_ref), unsigned,
//      inverted by VX_INDIRECT_PRED_INVERT.
//   2. record_addr != 0: grid_dim[d] = ceil(w / 2^grid_shift[d]), with w the
//      32-bit record word grid_word[d] (VX_INDIRECT_ONE: w = 1). For x, w is
//      first replaced by max(w - x_bias, 0) / x_div (x_div 0 or 1: no divide).
//      For a launch, dimensions at or above info->ndim are 1; the
//      predicate-only form applies grid_word to all three. Any zero dimension
//      skips the launch; a device-computed zero grid never starts a kernel.
//   3. Not executed: the launch and the next `skip_count` commands of the same
//      vx_enqueue_commands / vx_enqueue_draw call are skipped (0 for
//      vx_enqueue_launch).
//   4. VX_INDIRECT_NO_LAUNCH: steps 1-3 only (kernel NULL, ndim 0); a predicate
//      that guards the commands after it, e.g. conditional rendering.
//
// The record and predicate are read from device memory below the caches.
// Device-produced indirect data must be written by a launch that precedes this
// one in queue order (each launch's results are flushed before the next
// command), or by a host/DMA write.
#define VX_INDIRECT_ONE             0xFu
#define VX_INDIRECT_PRED_INVERT     (1u << 0)
#define VX_INDIRECT_NO_LAUNCH       (1u << 1)

typedef struct {
    size_t           struct_size;
    const void*      next;
    vx_struct_type_e type;          // VX_STRUCT_TYPE_LAUNCH_INDIRECT
    uint64_t         record_addr;   // device address of the grid record, 4-byte aligned; 0 = grid from info
    uint8_t          grid_word [3]; // record word index 0..14, or VX_INDIRECT_ONE
    uint8_t          grid_shift[3]; // 0..15
    uint32_t         x_bias;
    uint32_t         x_div;
    uint64_t         pred_addr;     // device address, 4-byte aligned; 0 = unconditional
    uint32_t         pred_ref;
    uint32_t         flags;         // VX_INDIRECT_*
    uint32_t         skip_count;
} vx_launch_indirect_t;

// 3D-strided DMA descriptor for the rect enqueue ops. Mirrors OpenCL 1.2's
// clEnqueue{Read,Write,Copy}BufferRect parameter block.
//
//   region[0]       bytes per row (the contiguous run)
//   region[1]       rows per slice
//   region[2]       slices
//   *_origin        start position: [0] in bytes, [1] in rows, [2] in slices
//   *_row_pitch     byte stride between rows   (0 -> region[0])
//   *_slice_pitch   byte stride between slices (0 -> region[1] * row_pitch)
//
// For read_rect / write_rect the `buffer_*` fields describe the device
// buffer and the `host_*` fields the host memory. For copy_rect the
// `buffer_*` fields describe the destination buffer and the `host_*`
// fields the source buffer.
typedef struct {
    size_t       struct_size;
    const void*  next;
    size_t       buffer_origin[3];
    size_t       host_origin  [3];
    size_t       region       [3];
    size_t       buffer_row_pitch;
    size_t       buffer_slice_pitch;
    size_t       host_row_pitch;
    size_t       host_slice_pitch;
} vx_rect_info_t;

typedef struct {
    uint64_t queued_ns;
    uint64_t submit_ns;
    uint64_t start_ns;
    uint64_t end_ns;
} vx_profile_info_t;

// ============================================================================
// Device
// ============================================================================

vx_result_t vx_device_count       (uint32_t* out_count);
vx_result_t vx_device_open        (uint32_t index, vx_device_h* out);
vx_result_t vx_device_retain      (vx_device_h dev);
vx_result_t vx_device_release     (vx_device_h dev);
vx_result_t vx_device_query       (vx_device_h dev, uint32_t caps_id,
                                   uint64_t* out_value);
vx_result_t vx_device_memory_info (vx_device_h dev,
                                   uint64_t* free, uint64_t* used);

// Read a single 64-bit MPM performance counter. `addr` is an MPM CSR in
// [VX_CSR_MPM_BASE, VX_CSR_MPM_BASE+32); `core_id == 0xffffffff` sums the
// counter across all cores.
vx_result_t vx_device_mpm_query   (vx_device_h dev, uint32_t mpm_class,
                                   uint32_t addr, uint32_t core_id,
                                   uint64_t* value);

// Dump the formatted MPM performance-counter report (per core / cluster /
// cache) to `stream` (NULL -> stdout). The VORTEX_PROFILING environment
// variable selects the MPM class: a VX_DCR_MPM_CLASS_* number, or `all`; the
// instrs/cycles/IPC summary is printed for every class. With VORTEX_PROFILING
// set, the legacy vx_dev_close prints it too, unless the host already printed
// the final report with vx_dump_perf (vortex.h).
vx_result_t vx_device_dump_perf   (vx_device_h dev, FILE* stream);

// Compute the maximum-occupancy block / grid for `global_dim` work
// items on this device, for any kernel: block[i] = (num_threads, W, 1), where
// W is the warps a core's register file holds for a kernel that uses every
// register (num_warps with the default register file); a 1D block folds W
// onto axis 0. grid[i] = ceil(global / block). A kernel that uses fewer
// registers fits more warps: vx_kernel_max_occupancy_grid sizes for it.
// `block_out` and `grid_out` must both be at least `ndim` elements.
vx_result_t vx_device_max_occupancy_grid (vx_device_h dev, uint32_t ndim,
                                          const uint32_t* global_dim,
                                          uint32_t* grid_out,
                                          uint32_t* block_out);

// ============================================================================
// Buffer
// ============================================================================

vx_result_t vx_buffer_create  (vx_device_h dev, uint64_t size, uint32_t flags,
                               vx_buffer_h* out);
vx_result_t vx_buffer_reserve (vx_device_h dev, uint64_t address,
                               uint64_t size, uint32_t flags,
                               vx_buffer_h* out);

// Create a buffer whose storage is the caller's host memory at host_ptr, so
// the device reads and writes those bytes in place (VX_MEM_IMPORT_HOST is
// implied). host_ptr is aligned to a 4 KiB page; size is rounded up to whole
// pages, which must stay mapped until the buffer is released. flags are the
// vx_buffer_create access flags. Returns VX_ERR_INVALID_VALUE for a null or
// unaligned host_ptr or a zero size, and VX_ERR_NOT_SUPPORTED on backends whose
// device cannot reach host memory.
vx_result_t vx_buffer_import(vx_device_h dev, void *host_ptr, uint64_t size,
                             uint32_t flags, vx_buffer_h *out);

// Map the pages [offset, offset + size) of a VX_MEM_SPARSE buffer onto the
// pages of `mem` from mem_offset, or back to unbound when mem is NULL. Offsets
// and size are 4 KiB-aligned; several reservations may map the same memory,
// which must be a buffer mapped at a device-chosen address (not VX_MEM_PHYS or
// VX_MEM_HOST). Releasing `mem` unbinds every page bound to it. A bind applies
// whole or not at all. A range outside a sparse reservation returns
// VX_ERR_INVALID_VALUE.
//
// A bind is not a queue command: it rewrites the page table through the
// command processor before it returns. Commands the command processor has
// already executed used the old mapping; every command it executes afterwards
// uses the new one -- including copies and launches enqueued earlier that a
// queue has not handed to it yet, since copies are translated when they
// execute and the bind flushes the TLBs ahead of any later launch. To order a bind
// after work already enqueued, finish those queues (vx_queue_finish) first.
vx_result_t vx_buffer_bind    (vx_buffer_h sparse, uint64_t offset,
                               vx_buffer_h mem, uint64_t mem_offset,
                               uint64_t size);

vx_result_t vx_buffer_retain  (vx_buffer_h buf);
vx_result_t vx_buffer_release (vx_buffer_h buf);
vx_result_t vx_buffer_address (vx_buffer_h buf, uint64_t* out_addr);
vx_result_t vx_buffer_access  (vx_buffer_h buf, uint64_t offset,
                               uint64_t size, uint32_t flags);
vx_result_t vx_buffer_map     (vx_buffer_h buf, uint64_t offset, uint64_t size,
                               uint32_t flags, void** out_host_ptr);
vx_result_t vx_buffer_unmap   (vx_buffer_h buf, void* host_ptr);

// ============================================================================
// Module + kernel
//
// Load a .vxbin as a module, then resolve named entry points to vx_kernel_h
// handles. Matches CUDA cuModule/cuFunction, HIP hipModule/hipFunction,
// Metal MTLLibrary/MTLFunction, Vulkan VkShaderModule + entry name.
//
// A vx_kernel_h is the only handle accepted by vx_launch_info_t.kernel.
// ============================================================================

// Loading checks the image against the device before it allocates anything:
// VX_ERR_KERNEL_REGS when it names more x registers per thread than the device
// has (VX_CAPS_NUM_RV_REGS; one built for more but naming no more loads, with
// a warning), VX_ERR_KERNEL_ISA when its FP register model is not the
// device's, VX_ERR_INVALID_VALUE for a malformed image.
vx_result_t vx_module_load_file  (vx_device_h dev, const char* path,
                                  vx_module_h* out);
vx_result_t vx_module_load_bytes (vx_device_h dev, const void* bytes,
                                  size_t size, vx_module_h* out);
vx_result_t vx_module_retain     (vx_module_h mod);
vx_result_t vx_module_release    (vx_module_h mod);

vx_result_t vx_module_get_kernel (vx_module_h mod, const char* name,
                                  vx_kernel_h* out);
vx_result_t vx_kernel_retain     (vx_kernel_h k);
vx_result_t vx_kernel_release    (vx_kernel_h k);

// Device function-entry PC of a kernel (== VX_CSR_CTA_ENTRY at launch). Used by
// the graphics RASTER fragment-shader dispatch descriptor (frag_entry), where
// the raster engine launches the FS on-device rather than the host launching a
// fragment grid.
vx_result_t vx_kernel_address    (vx_kernel_h k, uint64_t* out_addr);

// Largest block for this kernel: the warp width by the warps whose registers
// fit in a core at once.
vx_result_t vx_kernel_get_max_block_size (vx_kernel_h k,
                                          uint32_t* x, uint32_t* y,
                                          uint32_t* z);

// CTAs of `block_size` threads using `lmem_size` bytes of local memory that can
// be resident on one core at once (cudaOccupancyMaxActiveBlocksPerMultiprocessor).
vx_result_t vx_kernel_max_active_ctas(vx_kernel_h k, uint32_t block_size,
                                      uint32_t lmem_size, uint32_t *out);

// The largest block, and its grid for `global_dim` work items, that keeps the most of this
// kernel's warps resident, given its register count and `lmem_size` bytes of
// local memory per CTA. Same shape as vx_device_max_occupancy_grid.
vx_result_t vx_kernel_max_occupancy_grid(vx_kernel_h k, uint32_t ndim,
                                         const uint32_t *global_dim,
                                         uint32_t lmem_size,
                                         uint32_t *grid_out,
                                         uint32_t *block_out);

// ============================================================================
// Queue
// ============================================================================

vx_result_t vx_queue_create   (vx_device_h dev, const vx_queue_info_t* info,
                               vx_queue_h* out);
vx_result_t vx_queue_retain   (vx_queue_h q);
vx_result_t vx_queue_release  (vx_queue_h q);
vx_result_t vx_queue_flush    (vx_queue_h q);
vx_result_t vx_queue_finish   (vx_queue_h q, uint64_t timeout_ns);

// ============================================================================
// Async enqueue
//
// Every enqueue takes a wait-list and returns an event for the work just
// submitted. out_event may be NULL if the caller does not need to observe
// completion of this particular command.
// ============================================================================

// Returns VX_ERR_OUT_OF_RESOURCES, before anything is enqueued, when a CTA,
// or a cluster's CTAs together, need more warps than the register file holds
// at the kernel's register count (vx_kernel_get_max_block_size).
vx_result_t vx_enqueue_launch    (vx_queue_h q,
                                  const vx_launch_info_t* info,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

// ----- Batched command submission (one pass = one CP ring batch) -----
//
// A whole draw / compute pass is built once as an ordered list of CP commands
// (DCR-register programming + kernel launches) and submitted as a single ring
// batch: the runtime writes every command into the CP ring, rings the doorbell
// once, and polls completion once at the end. The Command Processor retires
// the commands in order — each launch fully drains before the next begins,
// which is the device-wide inter-stage barrier a sort-middle graphics front
// end needs (setup → binning → raster). Between submit and out_event
// signaling the host CPU is idle (NVIDIA pushbuffer model). This is the
// host-untouched orchestration path; issuing the same commands one at a time
// via vx_enqueue_dcr_write / vx_enqueue_launch is equivalent in effect but
// round-trips the host per command.
typedef enum {
    VX_COMMAND_LAUNCH    = 0,   // dispatch a kernel        (data: .launch)
    VX_COMMAND_DCR_WRITE = 1,   // program a device-config register (data: .dcr)
} vx_command_type_e;

typedef struct {
    vx_command_type_e type;
    union {
        // VX_COMMAND_LAUNCH — same descriptor as vx_enqueue_launch. The
        // pointed-to vx_launch_info_t (and the kernel / args it references)
        // need only live until vx_enqueue_commands returns; the runtime
        // copies the args blob and retains the kernel internally.
        const vx_launch_info_t* launch;
        // VX_COMMAND_DCR_WRITE — one device-config-register write.
        struct { uint32_t addr; uint32_t value; } dcr;
    } data;
} vx_command_t;

// Submit `count` commands as one CP ring batch (single doorbell, single
// completion poll). Returns a single completion event for the whole batch.
// A launch the register file cannot hold makes the whole batch return
// VX_ERR_OUT_OF_RESOURCES, as vx_enqueue_launch does, with nothing submitted.
vx_result_t vx_enqueue_commands  (vx_queue_h q,
                                  const vx_command_t* commands,
                                  uint32_t          count,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

// Submit the same ordered command list as ONE device-orchestrated draw. Unlike
// vx_enqueue_commands (which streams each command through the ring), the runtime
// packs the whole sequence into a resident draw descriptor and submits a single
// CMD_DRAW; the Command Processor expands it on-device, draining each launch
// (the inter-stage barrier) with no host involvement between stages — the
// "true GPU" draw invocation. Effect is identical to vx_enqueue_commands; the
// difference is one ring command per draw and a reusable resident descriptor;
// VX_ERR_OUT_OF_RESOURCES as vx_enqueue_commands.
vx_result_t vx_enqueue_draw      (vx_queue_h q,
                                  const vx_command_t* commands,
                                  uint32_t          count,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

vx_result_t vx_enqueue_copy      (vx_queue_h q,
                                  vx_buffer_h dst, uint64_t dst_off,
                                  vx_buffer_h src, uint64_t src_off,
                                  uint64_t    size,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

vx_result_t vx_enqueue_read      (vx_queue_h q,
                                  void* host_dst,
                                  vx_buffer_h src, uint64_t src_off,
                                  uint64_t    size,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

vx_result_t vx_enqueue_write     (vx_queue_h q,
                                  vx_buffer_h dst, uint64_t dst_off,
                                  const void* host_src,
                                  uint64_t    size,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

// Strided 3D DMA. Decomposes the rect into per-row linear transfers
// (a single transfer when the rect is fully contiguous).
vx_result_t vx_enqueue_read_rect (vx_queue_h q,
                                  void* host_dst,
                                  vx_buffer_h src,
                                  const vx_rect_info_t* info,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

vx_result_t vx_enqueue_write_rect(vx_queue_h q,
                                  vx_buffer_h dst,
                                  const void* host_src,
                                  const vx_rect_info_t* info,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

vx_result_t vx_enqueue_copy_rect (vx_queue_h q,
                                  vx_buffer_h dst,
                                  vx_buffer_h src,
                                  const vx_rect_info_t* info,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

// Fill `size` bytes of `dst` at `offset` with `pattern` (pattern_size
// bytes) repeated. `size` must be a whole multiple of `pattern_size`.
vx_result_t vx_enqueue_fill_buffer(vx_queue_h q,
                                   vx_buffer_h dst,
                                   uint64_t offset, uint64_t size,
                                   const void* pattern, size_t pattern_size,
                                   uint32_t          n_wait_events,
                                   const vx_event_h* wait_events,
                                   vx_event_h*       out_event);

// Async buffer map / unmap. vx_enqueue_map allocates a host-accessible
// staging region and returns its pointer synchronously in *out_host_ptr;
// once the wait list resolves the worker populates it from the device
// (for VX_MEM_READ maps). The pointer is valid for access only after
// out_event signals. vx_enqueue_unmap flushes a VX_MEM_WRITE mapping back
// to the device and frees the staging region.
vx_result_t vx_enqueue_map       (vx_queue_h q, vx_buffer_h buf,
                                  uint64_t offset, uint64_t size,
                                  uint32_t flags,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event,
                                  void**            out_host_ptr);

vx_result_t vx_enqueue_unmap     (vx_queue_h q, vx_buffer_h buf,
                                  void* host_ptr,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

vx_result_t vx_enqueue_barrier   (vx_queue_h q,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

vx_result_t vx_enqueue_dcr_write (vx_queue_h q,
                                  uint32_t addr, uint32_t value,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

vx_result_t vx_enqueue_dcr_read  (vx_queue_h q,
                                  uint32_t addr, uint32_t* host_dst,
                                  uint32_t          n_wait_events,
                                  const vx_event_h* wait_events,
                                  vx_event_h*       out_event);

// ============================================================================
// Events
//
// Counter-based timeline events (Vulkan VkTimelineSemaphore / Metal
// MTLSharedEvent.value / CUDA cuStreamWaitValue64 shape). Each event carries
// a monotonically-increasing uint64_t value; signal advances it, wait blocks
// until value >= target. The binary case (signal once, wait once) is just
// "signal value=1, wait value=1" — which is what every vx_enqueue_* op
// returns: a fresh event the worker advances to 1 on completion.
// ============================================================================

// Create a timeline event. The counter starts at 0.
vx_result_t vx_event_create        (vx_device_h dev, vx_event_h* out);

// Host-side signal — advance the event's counter to max(current, value).
// Idempotent; never decrements.
vx_result_t vx_event_signal        (vx_event_h ev, uint64_t value);

// Host-side queries.
vx_result_t vx_event_get_value     (vx_event_h ev, uint64_t* out_value);
vx_result_t vx_event_wait_value    (vx_event_h ev, uint64_t value,
                                    uint64_t timeout_ns);
vx_result_t vx_event_wait_values   (uint32_t n,
                                    const vx_event_h* evs,
                                    const uint64_t*   values,
                                    uint64_t timeout_ns);

vx_result_t vx_event_retain        (vx_event_h ev);
vx_result_t vx_event_release       (vx_event_h ev);

vx_result_t vx_event_get_profiling (vx_event_h ev, vx_profile_info_t* out);

// ============================================================================
// Queue-ordered timeline signal / wait
//
// vx_enqueue_signal:    after the queue's prior work completes (including
//                       wait_events), advance `ev`'s counter to `value`.
// vx_enqueue_wait_value: subsequent queue ops block until `ev`'s counter
//                       reaches `value`.
//
// Both return their own completion event (out_event), which signals when
// the signal/wait op itself retires.
// ============================================================================

vx_result_t vx_enqueue_signal      (vx_queue_h q, vx_event_h ev,
                                    uint64_t value,
                                    uint32_t n_wait_events,
                                    const vx_event_h* wait_events,
                                    vx_event_h* out_event);

vx_result_t vx_enqueue_wait_value  (vx_queue_h q, vx_event_h ev,
                                    uint64_t value,
                                    uint32_t n_wait_events,
                                    const vx_event_h* wait_events,
                                    vx_event_h* out_event);

// ============================================================================
// Display (VX_CAPS_DISPLAY)
//
// The display engine scans a framebuffer in device memory out to the video
// output (a KMS CRTC + primary plane). A mode follows DRM's drm_display_mode;
// a present is queue-ordered: it takes effect at the first vblank after the
// queue's prior work (or, flagged immediate, at the next line the engine
// fetches), so a frame is never shown before it is rendered.
// ============================================================================

typedef enum {
    VX_DISPLAY_FORMAT_XRGB8888 = 0,  // 32 bpp, B in the low byte
    VX_DISPLAY_FORMAT_RGB565   = 1,  // 16 bpp, B in the low bits
} vx_display_format_e;

#define VX_DISPLAY_FLAG_HSYNC_HIGH  0x1  // hsync is active high
#define VX_DISPLAY_FLAG_VSYNC_HIGH  0x2  // vsync is active high

typedef struct {
    uint32_t hdisplay, hsync_start, hsync_end, htotal;
    uint32_t vdisplay, vsync_start, vsync_end, vtotal;
    uint32_t flags;   // VX_DISPLAY_FLAG_*
} vx_display_mode_t;

typedef struct {
    uint32_t frame_count;   // vblanks since the mode was set
    uint64_t active_addr;   // device address of the frame being scanned out
    uint32_t crc;           // CRC-32 of the last complete frame (see vx_display_crc)
    uint32_t underflow;     // pixels shown as border for lack of data
    // Timestamps in device cycles (the command processor's cycle counter,
    // VX_CAPS_CLOCK_RATE MHz), taken when the engine sees the event.
    uint64_t vblank_cycle;  // the last vblank
    uint64_t flip_cycle;    // when the frame at active_addr took effect: its
                            // vblank, or the tear line of an immediate flip;
                            // 0 before the first flip since the mode was set
} vx_display_status_t;

// Set the mode and pixel format (mode == NULL turns the output off). The
// output starts in vblank showing the border colour until the first present.
vx_result_t vx_display_set_mode   (vx_queue_h q,
                                   const vx_display_mode_t* mode,
                                   vx_display_format_e format,
                                   uint32_t          n_wait_events,
                                   const vx_event_h* wait_events,
                                   vx_event_h*       out_event);

// Flip at once, at the next line the engine fetches: the frame on screen
// tears at a line boundary. The pitch does not change (it changes only with a
// vblank flip). With no frame being fetched (none shown yet, or the frame's
// last line already fetched), the flip waits for the next vblank.
#define VX_PRESENT_FLAG_IMMEDIATE   0x1

// Flip to the framebuffer at `buf` + `offset` (64-byte aligned) with `pitch`
// bytes per line (a multiple of 64), at the next vblank (see the flags
// VX_PRESENT_FLAG_*). Device caches are flushed first, so the engine reads what
// the queue's prior work wrote. A later present replaces one not yet taken.
vx_result_t vx_enqueue_present    (vx_queue_h q,
                                   vx_buffer_h buf, uint64_t offset,
                                   uint32_t    pitch,
                                   uint32_t    flags,
                                   uint32_t          n_wait_events,
                                   const vx_event_h* wait_events,
                                   vx_event_h*       out_event);

// Read the engine's status, after the queue's prior work.
vx_result_t vx_display_get_status (vx_queue_h q, vx_display_status_t* out);

// The CRC the engine reports for a frame of `width` x `height` pixels of
// `format` at `pixels` with `pitch` bytes per line: CRC-32 (polynomial
// 0x04C11DB7, MSB first, initial value 0xFFFFFFFF, no final XOR) over the R, G
// and B bytes of each pixel in scan order, RGB565 widened by bit replication.
uint32_t    vx_display_crc        (const void* pixels, uint32_t width,
                                   uint32_t height, uint32_t pitch,
                                   vx_display_format_e format);

// The CEA/VESA 60 Hz timing of a monitor resolution: 640x480, 1280x720 or
// 1920x1080. VX_ERR_NOT_SUPPORTED for any other size.
vx_result_t vx_display_standard_mode(uint32_t width, uint32_t height,
                                     vx_display_mode_t* out);

// ============================================================================
// Swap chain (VX_CAPS_DISPLAY)
//
// A ring of framebuffers the display engine shows in turn, as in a Vulkan
// swapchain. acquire hands out the next image once it is off screen and
// present queues it for display; both are queue-ordered and wait on the device
// (the display engine reports each vblank to memory), never on the host.
// ============================================================================

typedef struct vx_swapchain* vx_swapchain_h;

typedef enum {
    // Every presented image is shown for at least one frame, in order.
    VX_PRESENT_MODE_FIFO    = 0,
    // A present replaces one not yet shown; the newest image is shown next.
    VX_PRESENT_MODE_MAILBOX = 1,
    // A present flips at once (VX_PRESENT_FLAG_IMMEDIATE), possibly tearing:
    // the frame on screen shows the previous image above the tear line and
    // the new one below. An image stays held, off limits to acquire, until a
    // vblank shows another one in full.
    VX_PRESENT_MODE_IMMEDIATE = 2,
} vx_present_mode_e;

typedef struct {
    uint32_t                 image_count;    // 2 or more
    vx_display_format_e      format;
    vx_present_mode_e        present_mode;
    const vx_display_mode_t* mode;           // images are hdisplay x vdisplay
} vx_swapchain_info_t;

// Allocate the images, set the mode and show the border until the first
// present. The swap chain owns the display engine until it is released.
vx_result_t vx_swapchain_create    (vx_queue_h q, const vx_swapchain_info_t* info,
                                    vx_swapchain_h* out);

// Wait for the swap chain's presents, turn the output off, free the images.
vx_result_t vx_swapchain_release   (vx_swapchain_h sc);

// The images, owned by the swap chain, and their pitch in bytes. With
// `images` NULL, *count receives the image count; otherwise up to *count
// images are written and *count receives the number written.
vx_result_t vx_swapchain_get_images(vx_swapchain_h sc, uint32_t* count,
                                    vx_buffer_h* images, uint32_t* pitch);

// Take the next image (round robin) into *index. Work enqueued on the queue
// after this call runs once the image is no longer on screen; out_event
// signals then. VX_ERR_TIMEOUT if that image is still held by the caller or
// was the last one presented, since it could then never leave the screen.
vx_result_t vx_swapchain_acquire   (vx_swapchain_h sc, uint32_t* index,
                                    uint32_t          n_wait_events,
                                    const vx_event_h* wait_events,
                                    vx_event_h*       out_event);

// Queue an acquired image for display after the queue's prior work (see
// vx_present_mode_e).
vx_result_t vx_swapchain_present   (vx_swapchain_h sc, uint32_t index,
                                    uint32_t          n_wait_events,
                                    const vx_event_h* wait_events,
                                    vx_event_h*       out_event);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // __VX_VORTEX2_H__
