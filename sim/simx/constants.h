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

#pragma once

#include <VX_config.h>
#include <bitmanip.h>

#ifndef RAM_PAGE_SIZE
#define RAM_PAGE_SIZE     4096
#endif

#ifndef __MAX
#define __MAX(a,b) (((a) > (b)) ? (a) : (b))
#endif

#ifndef __UP
#define __UP(x) (((x) != 0) ? (x) : 1)
#endif

#define VX_DCR_BASE_STATE(addr)   ((addr) - VX_DCR_BASE_STATE_BEGIN)
#define VX_DCR_BASE_STATE_COUNT   (VX_DCR_BASE_STATE_END-VX_DCR_BASE_STATE_BEGIN)

#define VX_DCR_DXA_DESC_SLOT(addr) (((addr) - VX_DCR_DXA_DESC_BASE) / VX_DCR_DXA_DESC_STRIDE)
#define VX_DCR_DXA_DESC_WORD(addr) (((addr) - VX_DCR_DXA_DESC_BASE) % VX_DCR_DXA_DESC_STRIDE)
#define VX_DCR_DXA_STATE_COUNT     (VX_DCR_DXA_STATE_END - VX_DCR_DXA_STATE_BEGIN)

namespace vortex {

inline constexpr uint32_t XLENB           = (VX_CFG_XLEN / 8);

// A last-level cache that alone serves every memory client is the point of
// coherence between kernels. A dcache is one when it is the only dcache,
// shared by every core of the one socket. The texture, ray-tracing and DXA
// ports join below the dcache and the raster and OM caches beside it, so a
// dcache with any of them is not one.
inline constexpr bool DCACHE_SHARED_LLC = (VX_CFG_DCACHE_ENABLED != 0) && (VX_CFG_L2_ENABLED == 0) && (VX_CFG_L3_ENABLED == 0)
                                       && (VX_CFG_NUM_CLUSTERS == 1) && (VX_CFG_NUM_CORES == VX_CFG_SOCKET_SIZE)
                                       && (VX_CFG_NUM_DCACHES == 1)
                                       && !VX_CFG_EXT_TEX_ENABLED && !VX_CFG_EXT_RTU_ENABLED
                                       && !VX_CFG_EXT_RASTER_ENABLED && !VX_CFG_EXT_OM_ENABLED
                                       && !VX_CFG_EXT_DXA_ENABLED;
inline constexpr bool L2_SHARED_LLC     = (VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0) && (VX_CFG_NUM_CLUSTERS == 1);
inline constexpr bool L3_SHARED_LLC     = (VX_CFG_L3_ENABLED != 0);
// An acquire must also invalidate the cache below the dcache unless that one
// is the point of coherence (an L3 always is; memory always is).
inline constexpr bool DCACHE_ACQ_FORWARD = (VX_CFG_L2_ENABLED != 0) && !L2_SHARED_LLC;

// A write-back LLC must be the only instance: replicated ones never make their
// dirty lines visible to each other.
static_assert(!((VX_CFG_L2_ENABLED == 0) && (VX_CFG_L3_ENABLED == 0) && VX_CFG_DCACHE_WRITEBACK)
              || ((VX_CFG_NUM_CORES == 1) && (VX_CFG_NUM_CLUSTERS == 1)),
              "a write-back dcache that is the last-level cache must be the only dcache");
static_assert(!((VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0) && VX_CFG_L2_WRITEBACK)
              || (VX_CFG_NUM_CLUSTERS == 1),
              "a write-back L2 that is the last-level cache must be the only L2");

inline constexpr uint32_t MAX_NUM_CORES   = 1024;
inline constexpr uint32_t MAX_NUM_WARPS   = 64;
inline constexpr uint32_t MAX_NUM_REGS    = VX_CFG_NUM_RV_REGS;
inline constexpr uint32_t LOG_NUM_REGS    = log2ceil(MAX_NUM_REGS);
static_assert(MAX_NUM_REGS >= 32 && MAX_NUM_REGS <= 256 && (MAX_NUM_REGS & (MAX_NUM_REGS - 1)) == 0,
              "VX_CFG_NUM_RV_REGS must be 32, 64, 128 or 256");
static_assert(MAX_NUM_REGS == 32 || VX_CFG_EXT_RWIN_ENABLED,
              "registers above x31/f31 are reachable only through register windows");
inline constexpr uint32_t NUM_SRC_REGS    = 3;
// u registers are never windowed: 32 whatever the per-thread count
inline constexpr uint32_t UREG_REGS       = 32;

// Register windows: high register bits per encoding field (rd, rs1, rs2, rs3).
static_assert(!VX_CFG_EXT_ZFINX_ENABLED || VX_CFG_EXT_F_ENABLED, "Zfinx needs the FPU (VX_CFG_EXT_F_ENABLE)");
static_assert(!VX_CFG_EXT_ZFINX_ENABLED || !(VX_CFG_EXT_TCU_ENABLED || VX_CFG_EXT_RTU_ENABLED) || MAX_NUM_REGS >= 64,
              "Zfinx with the TCU or RTU needs register windows: their implicit FP operands live at x32 up");
inline constexpr uint32_t RWIN_BITS       = LOG_NUM_REGS - 5;
static_assert(!VX_CFG_EXT_RWIN_ENABLED || MAX_NUM_REGS >= 64, "register windows need 64, 128 or 256 registers");
inline constexpr uint32_t RWIN_MASK       = (1u << RWIN_BITS) - 1;
inline constexpr uint32_t RWIN_FIELDS     = 4;

inline constexpr uint32_t LSU_WORD_SIZE   = (VX_CFG_XLEN / 8);
inline constexpr uint32_t LSU_CHANNELS    = VX_CFG_NUM_LSU_LANES;
inline constexpr uint32_t LSU_NUM_REQS	  = (VX_CFG_NUM_LSU_BLOCKS * LSU_CHANNELS);
// Mem-side queue depth: derived, not a config knob — must cover the
// outstanding pool and one LSU line's worth of words.
inline constexpr uint32_t LSU_QUEUE_OUT_SIZE = (VX_CFG_LSU_PENDING_SIZE > (VX_CFG_LSU_LINE_SIZE / LSU_WORD_SIZE)) ? VX_CFG_LSU_PENDING_SIZE : (VX_CFG_LSU_LINE_SIZE / LSU_WORD_SIZE);

// The dcache uses coalesced memory blocks. WORD_SIZE (coalescer output granule)
// is decoupled from LSU_LINE_SIZE via VX_CFG_DCACHE_WORD_SIZE so channels/banks
// scale independently of the LSU pipe count (Feature A). Default = LSU_LINE_SIZE.
inline constexpr uint32_t DCACHE_WORD_SIZE= VX_CFG_DCACHE_WORD_SIZE;
inline constexpr uint32_t DCACHE_CHANNELS = __UP((VX_CFG_NUM_LSU_LANES * XLENB) / DCACHE_WORD_SIZE);
inline constexpr uint32_t VX_CFG_DCACHE_NUM_REQS	= (VX_CFG_NUM_LSU_BLOCKS * DCACHE_CHANNELS);

inline constexpr uint32_t NUM_SOCKETS     = __UP(VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE);
static_assert((VX_CFG_NUM_CORES % VX_CFG_SOCKET_SIZE) == 0,
              "NUM_CORES must be a multiple of SOCKET_SIZE");

// Under VM, a socket's unit MMU translates the memory ports of its
// socket-resident units (tcache and rtcache misses, DXA gmem reads), in socket
// arb order.
#if defined(VX_CFG_VM_ENABLE) && (defined(VX_CFG_EXT_TEX_ENABLE) || defined(VX_CFG_EXT_RTU_ENABLE) || defined(VX_CFG_EXT_DXA_ENABLE))
#define SIMX_SOCKET_UNIT_MMU
#endif
inline constexpr uint32_t UMMU_TCACHE_IDX  = 0;
inline constexpr uint32_t UMMU_RTCACHE_IDX = UMMU_TCACHE_IDX + VX_CFG_EXT_TEX_ENABLED;
inline constexpr uint32_t UMMU_DXA_IDX     = UMMU_RTCACHE_IDX + VX_CFG_EXT_RTU_ENABLED;
inline constexpr uint32_t UMMU_NUM_REQS    = VX_CFG_EXT_TEX_ENABLED + VX_CFG_EXT_RTU_ENABLED + VX_CFG_EXT_DXA_ENABLED;

// Under VM, the cluster unit MMU translates the rcache and ocache memory ports.
#if defined(VX_CFG_VM_ENABLE) && (defined(VX_CFG_EXT_RASTER_ENABLE) || defined(VX_CFG_EXT_OM_ENABLE))
#define SIMX_CLUSTER_UNIT_MMU
#endif
inline constexpr uint32_t CMMU_RCACHE_IDX  = 0;
inline constexpr uint32_t CMMU_OCACHE_IDX  = CMMU_RCACHE_IDX + VX_CFG_EXT_RASTER_ENABLED;
inline constexpr uint32_t CMMU_NUM_REQS    = VX_CFG_EXT_RASTER_ENABLED + VX_CFG_EXT_OM_ENABLED;

// Demand clients of the cluster L2 (sockets and gfx caches), excluding the
// walker's PTE-fetch slot.
inline constexpr uint32_t VX_CFG_L2_DEMAND_REQS  = NUM_SOCKETS * VX_CFG_L1_MEM_PORTS;
#ifdef VX_CFG_VM_ENABLE
// With one cluster, an L2 and no L3, the cluster L2 is the LLC and carries
// the device walker's PTE fetches on one extra client slot; in every other
// topology the walker is one more LLC client on the last requestor slot.
inline constexpr uint32_t PTW_ON_L2              = ((VX_CFG_NUM_CLUSTERS == 1)
                                                 && (VX_CFG_L2_ENABLED != 0)
                                                 && (VX_CFG_L3_ENABLED == 0)) ? 1 : 0;
inline constexpr uint32_t VX_CFG_L2_NUM_REQS     = VX_CFG_L2_DEMAND_REQS + PTW_ON_L2;
inline constexpr uint32_t VX_CFG_L2_PTW_IDX      = VX_CFG_L2_DEMAND_REQS;
inline constexpr uint32_t VX_CFG_L3_NUM_REQS     = VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS
                                                 + ((PTW_ON_L2 == 0) ? 1u : 0u);
inline constexpr uint32_t VX_CFG_L3_PTW_IDX      = VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS;
#else
inline constexpr uint32_t VX_CFG_L2_NUM_REQS     = VX_CFG_L2_DEMAND_REQS;
inline constexpr uint32_t VX_CFG_L3_NUM_REQS     = VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS;
#endif

// With VX_CFG_CP_ON_LLC the command processor's DMA is one more client of the
// shared last-level cache: the cluster L2 when it is the LLC of one cluster,
// the L3 otherwise. The slot does not size the banks.
inline constexpr uint32_t CP_ON_L2         = ((VX_CFG_CP_ON_LLC != 0)
                                           && (VX_CFG_NUM_CLUSTERS == 1)
                                           && (VX_CFG_L2_ENABLED != 0)
                                           && (VX_CFG_L3_ENABLED == 0)) ? 1 : 0;
inline constexpr uint32_t CP_ON_L3         = ((VX_CFG_CP_ON_LLC != 0) && (VX_CFG_L3_ENABLED != 0)) ? 1 : 0;
inline constexpr uint32_t L2_CP_IDX        = VX_CFG_L2_NUM_REQS;
inline constexpr uint32_t L3_CP_IDX        = VX_CFG_L3_NUM_REQS;
inline constexpr uint32_t L2_CACHE_REQS    = VX_CFG_L2_NUM_REQS + CP_ON_L2;
inline constexpr uint32_t L3_CACHE_REQS    = VX_CFG_L3_NUM_REQS + CP_ON_L3;
// one last-level cache word per DMA request
inline constexpr uint32_t CP_MEM_DATA_SIZE = (CP_ON_L2 != 0) ? VX_CFG_L1_LINE_SIZE : VX_CFG_L2_SECTOR_SIZE;

inline constexpr uint32_t PER_ISSUE_WARPS = VX_CFG_NUM_WARPS / VX_CFG_ISSUE_WIDTH;
// As the RTL's ISSUE_LOOKAHEAD: past 32 warps per slice a warp issues at most
// every other cycle.
inline constexpr bool ISSUE_LOOKAHEAD = (PER_ISSUE_WARPS < 32);
inline constexpr uint32_t ISSUE_WIS_BITS  = log2ceil(PER_ISSUE_WARPS);

// Frontend slice f owns the warps with wid % VX_CFG_FETCH_WIDTH == f; each has its
// own warp scheduler, fetch unit, decoder and icache request port.
inline constexpr uint32_t PER_FETCH_WARPS = VX_CFG_NUM_WARPS / VX_CFG_FETCH_WIDTH;
// icache ports per core: one per frontend slice, or one shared by the slices'
// L0 fills
#if VX_CFG_ICACHE_L0_LINES != 0
inline constexpr uint32_t ICACHE_NUM_REQS = 1;
#else
inline constexpr uint32_t ICACHE_NUM_REQS = VX_CFG_FETCH_WIDTH;
#endif
static_assert(VX_CFG_ISSUE_WIDTH != 0 && (VX_CFG_ISSUE_WIDTH & (VX_CFG_ISSUE_WIDTH - 1)) == 0,
              "ISSUE_WIDTH must be a power of two: the RTL takes a warp's issue slice from the low bits of its id");
static_assert(VX_CFG_FETCH_WIDTH != 0 && (VX_CFG_FETCH_WIDTH & (VX_CFG_FETCH_WIDTH - 1)) == 0
              && VX_CFG_FETCH_WIDTH <= VX_CFG_NUM_WARPS
              && (VX_CFG_ISSUE_WIDTH % VX_CFG_FETCH_WIDTH) == 0,
              "FETCH_WIDTH must be a power of two that divides ISSUE_WIDTH and is at most NUM_WARPS");

} // namespace vortex
