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
// The level below the dcache is the point of coherence unless it is an L2
// that is not the shared LLC: replicated, or above an L3 (an L3 always is;
// memory always is).
inline constexpr bool DCACHE_NEXT_IS_POC = (VX_CFG_L2_ENABLED == 0) || L2_SHARED_LLC;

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
inline constexpr uint32_t MAX_NUM_REGS = VX_CFG_NUM_RV_REGS;
inline constexpr uint32_t LOG_NUM_REGS = log2ceil(MAX_NUM_REGS);
static_assert(MAX_NUM_REGS >= 32 && MAX_NUM_REGS <= 256 && (MAX_NUM_REGS & (MAX_NUM_REGS - 1)) == 0,
              "VX_CFG_NUM_RV_REGS must be 32, 64, 128 or 256");
// The scoreboard's in-flight table, as the RTL sizes it (SB_TABLE_SIZE and
// SB_TABLE_SECTOR in VX_gpu_pkg.sv): entries per warp and registers per entry.
// Up to 128 registers the entries cover every register (direct-mapped).
inline constexpr uint32_t SB_TABLE_SIZE = (MAX_NUM_REGS <= 128) ? (MAX_NUM_REGS / 8) : 12;
inline constexpr uint32_t SB_TABLE_SECTOR = 8;
// Entries are sectored, as VX_scoreboard_table asserts: a pending bit per
// register of the sector, held in a 64-bit word.
static_assert(SB_TABLE_SIZE != 0 && SB_TABLE_SECTOR >= 4 && SB_TABLE_SECTOR <= 64 && (SB_TABLE_SECTOR & (SB_TABLE_SECTOR - 1)) == 0,
              "the scoreboard table has entries of 4 to 64 registers, a power of two");
inline constexpr uint32_t NUM_SRC_REGS    = 3;

// Register windows: high register bits per encoding field (rd, rs1, rs2, rs3).
// At 32 registers there are none (RWIN_EN in VX_gpu_pkg.sv): the fetch word is
// 4 bytes, and vx_rwin and vx_rpfx are illegal instructions.
inline constexpr uint32_t RWIN_BITS = LOG_NUM_REGS - 5;
inline constexpr uint32_t RWIN_MASK = (1u << RWIN_BITS) - 1;
inline constexpr uint32_t RWIN_FIELDS = 4;
inline constexpr bool RWIN_EN = (RWIN_BITS != 0);
// The tensor core's and the wide and matrix load/store register groups sit
// above x31, in register windows.
static_assert(RWIN_EN || !(VX_CFG_EXT_TCU_ENABLED || VX_CFG_EXT_LDST_WIDE_ENABLED || VX_CFG_EXT_LDST_MATRIX_ENABLED),
              "the TCU and the wide and matrix loads and stores need register windows (VX_CFG_NUM_RV_REGS of 64 or more)");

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
inline constexpr uint32_t DCACHE_CHANNELS = VX_CFG_DCACHE_CHANNELS;
static_assert(DCACHE_CHANNELS != 0 && (VX_CFG_NUM_LSU_LANES % DCACHE_CHANNELS) == 0,
              "DCACHE_CHANNELS must divide NUM_LSU_LANES");
static_assert((VX_CFG_NUM_LSU_LANES > 1 && DCACHE_WORD_SIZE > LSU_WORD_SIZE)
           || DCACHE_CHANNELS == VX_CFG_NUM_LSU_LANES,
              "without a coalescer, DCACHE_CHANNELS must equal NUM_LSU_LANES");
// A private, directly linked cache holds a merged read in its own register.
inline constexpr uint32_t DCACHE_CLIENT_RSP_SLOTS =
    (VX_CFG_DCACHE_ENABLED && VX_CFG_NUM_DCACHES == VX_CFG_SOCKET_SIZE
     && VX_CFG_L1_LINK_LATENCY == 0 && VX_CFG_DCACHE_READ_MERGE && DCACHE_CHANNELS > 1) ? 2 : 3;

inline constexpr uint32_t NUM_SOCKETS     = __UP(VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE);
static_assert((VX_CFG_NUM_CORES % VX_CFG_SOCKET_SIZE) == 0,
              "NUM_CORES must be a multiple of SOCKET_SIZE");

// Under VM, a socket's MMUs, in its TLB arbiter's order: one per L1 cache,
// shared by the socket's cores, then the unit MMU. The L1 cache MMUs are
// cluster TLB clients s * SOCKET_NUM_L1_MMUS + idx, for local socket s.
inline constexpr uint32_t SOCKET_DMMU_IDX = 0;
inline constexpr uint32_t SOCKET_IMMU_IDX = 1;
inline constexpr uint32_t SOCKET_NUM_L1_MMUS = 2;
inline constexpr uint32_t SOCKET_UMMU_IDX = SOCKET_NUM_L1_MMUS;

// A barrier counts the core's stores until the dcache's input arbiters pass
// them on (cores share the arbiters) or until they leave a port's request
// stage (more than four ports). The port count is known only to the
// compiler, so the fence's ports exist in every build with a dcache and the
// constants below say what acts.
inline constexpr bool DCACHE_STAGED = (VX_CFG_NUM_DCACHES > 0) && (VX_CFG_DCACHE_NUM_REQS > 4);
#if VX_CFG_SOCKET_SIZE > ((VX_CFG_NUM_DCACHES > 0) ? VX_CFG_NUM_DCACHES : 1)
inline constexpr bool DCACHE_SHARED = true;
#else
inline constexpr bool DCACHE_SHARED = false;
#endif
inline constexpr bool DCACHE_STORE_TRACKING = DCACHE_SHARED || DCACHE_STAGED;
// With VM a barrier waits for the whole core's requests at its ports and on
// the path past them. Otherwise, with a link, a shared dcache or more than
// four ports, it waits for its warp's LSU blocks only: for their stores at the
// ports, in the arbiters and in the port stages, and for all their requests
// and responses on a link.
#ifdef VX_CFG_VM_ENABLE
inline constexpr bool DCACHE_PATH_CORE = true;
#else
inline constexpr bool DCACHE_PATH_CORE = false;
#endif
inline constexpr bool DCACHE_PATH_FENCED = DCACHE_PATH_CORE || DCACHE_SHARED || DCACHE_STAGED || (VX_CFG_L1_LINK_LATENCY != 0);
#if defined(VX_CFG_VM_ENABLE) || (VX_CFG_L1_LINK_LATENCY != 0) || (VX_CFG_SOCKET_SIZE > 1) || (VX_CFG_NUM_DCACHES > 0)
#define FENCE_DCACHE_PATH
#endif

// Level 0 stays idle without a dMMU. Each link reports its request and
// response buffers (lane j's at DCACHE_PATH_LINK_BASE + 2j and + 2j + 1), and
// each lane its stores in the dcache (at DCACHE_PATH_ARB_BASE + j).
inline constexpr uint32_t DCACHE_PATH_DMMU_LEVEL = 0;
inline constexpr uint32_t DCACHE_PATH_LINK_BASE = 1;
inline constexpr uint32_t DCACHE_PATH_ARB_BASE =
    DCACHE_PATH_LINK_BASE + ((VX_CFG_L1_LINK_LATENCY != 0) ? 2 * VX_CFG_DCACHE_NUM_REQS : 0);
inline constexpr uint32_t DCACHE_PATH_NUM_LEVELS =
    DCACHE_PATH_ARB_BASE + (DCACHE_STORE_TRACKING ? VX_CFG_DCACHE_NUM_REQS : 0);
inline constexpr uint32_t DCACHE_BLOCK_PORTS = VX_CFG_DCACHE_NUM_REQS / VX_CFG_NUM_LSU_BLOCKS;
static_assert(DCACHE_BLOCK_PORTS * VX_CFG_NUM_LSU_BLOCKS == VX_CFG_DCACHE_NUM_REQS,
              "the dcache ports must split evenly among the LSU blocks");
// The LSU block a dcache path level belongs to, or DCACHE_PATH_CORE_LEVEL for
// the core-wide ones: the dMMU's, and with VM the links' and, on a shared
// dcache without port stages, the stores', which count from the arbiters on.
// A barrier waits on the core-wide levels and on its warp's blocks.
inline constexpr uint32_t DCACHE_PATH_CORE_LEVEL = VX_CFG_NUM_LSU_BLOCKS;
inline constexpr uint32_t dcache_path_level_block(uint32_t level) {
  return (level < DCACHE_PATH_LINK_BASE)                         ? DCACHE_PATH_CORE_LEVEL
         : DCACHE_PATH_CORE && (level < DCACHE_PATH_ARB_BASE)    ? DCACHE_PATH_CORE_LEVEL
         : (level < DCACHE_PATH_ARB_BASE)                        ? ((level - DCACHE_PATH_LINK_BASE) / 2) / DCACHE_BLOCK_PORTS
         : (DCACHE_PATH_CORE && DCACHE_SHARED && !DCACHE_STAGED) ? DCACHE_PATH_CORE_LEVEL
                                                                 : (level - DCACHE_PATH_ARB_BASE) / DCACHE_BLOCK_PORTS;
}
// A cluster's row arbiter over two or more caches serves first, every this
// many cycles, the cores that waited through all of them: a progress bound,
// not a performance option. VX_cache_cluster's CORE_ARB_EPOCH.
inline constexpr uint32_t CLUSTER_ARB_EPOCH = 1024;

// Under VM, a socket's unit MMU translates the memory ports of its
// socket-resident units (tcache and rtcache misses, DXA gmem reads), in socket
// arb order.
#if defined(VX_CFG_VM_ENABLE) && (defined(VX_CFG_EXT_TEX_ENABLE) || defined(VX_CFG_EXT_RTU_ENABLE) || defined(VX_CFG_EXT_DXA_ENABLE))
#define SIMX_SOCKET_UNIT_MMU
#endif
inline constexpr uint32_t UMMU_TCACHE_IDX  = 0;
inline constexpr uint32_t UMMU_RTCACHE_IDX = UMMU_TCACHE_IDX + VX_CFG_EXT_TEX_ENABLED;
inline constexpr uint32_t UMMU_DXA_IDX     = UMMU_RTCACHE_IDX + VX_CFG_EXT_RTU_ENABLED;
inline constexpr uint32_t UMMU_NUM_REQS = VX_CFG_EXT_TEX_ENABLED + VX_CFG_EXT_RTU_ENABLED + VX_CFG_EXT_DXA_ENABLED * VX_CFG_DXA_MEM_PORTS;

// Under VM, the cluster unit MMU translates the rcache and ocache memory ports.
#if defined(VX_CFG_VM_ENABLE) && (defined(VX_CFG_EXT_RASTER_ENABLE) || defined(VX_CFG_EXT_OM_ENABLE))
#define SIMX_CLUSTER_UNIT_MMU
#endif
// The geometry front end's own L2 port (VX_CFG_EXT_GEOM_ENABLE): one line-wide
// port.
inline constexpr uint32_t GEOM_MEM_PORTS = 1;
inline constexpr uint32_t CMMU_RCACHE_IDX  = 0;
inline constexpr uint32_t CMMU_OCACHE_IDX  = CMMU_RCACHE_IDX + VX_CFG_EXT_RASTER_ENABLED;
inline constexpr uint32_t CMMU_GEOM_IDX = CMMU_OCACHE_IDX + VX_CFG_EXT_OM_ENABLED;
inline constexpr uint32_t CMMU_NUM_REQS = VX_CFG_EXT_RASTER_ENABLED + VX_CFG_EXT_OM_ENABLED + VX_CFG_EXT_GEOM_ENABLED * GEOM_MEM_PORTS;

// The cluster L2's inputs: the socket ports (with SM groups, each group's
// uplink lanes), then the rcache, the ocache and the geometry port, then the
// walker's PTE-fetch slot.
inline constexpr uint32_t NOC_GROUP_PORTS = VX_CFG_NOC_GROUP_SIZE * VX_CFG_L1_MEM_PORTS;
inline constexpr uint32_t NOC_NUM_GROUPS  = (VX_CFG_NOC_GROUP_SIZE != 0) ? (NUM_SOCKETS / VX_CFG_NOC_GROUP_SIZE) : 0;
inline constexpr uint32_t L2_SOCKET_REQS = (VX_CFG_NOC_GROUP_SIZE != 0)
                                               ? NOC_NUM_GROUPS * VX_CFG_NOC_UPLINK_PORTS
                                               : NUM_SOCKETS * VX_CFG_L1_MEM_PORTS;
static_assert((VX_CFG_NOC_GROUP_SIZE == 0) || (NUM_SOCKETS % VX_CFG_NOC_GROUP_SIZE) == 0,
              "NOC_GROUP_SIZE must divide the socket count");
#if (VX_CFG_NOC_GROUP_SIZE != 0) && (defined(VX_CFG_EXT_OM_ENABLE) || defined(VX_CFG_EXT_RASTER_ENABLE))
#error "SM groups do not carry the cluster-resident graphics caches"
#endif
inline constexpr uint32_t L2_GFX_REQS = CMMU_NUM_REQS;
inline constexpr uint32_t L2_GFX_RASTER_IDX = L2_SOCKET_REQS + CMMU_RCACHE_IDX;
inline constexpr uint32_t L2_GFX_OM_IDX = L2_SOCKET_REQS + CMMU_OCACHE_IDX;
inline constexpr uint32_t L2_GFX_GEOM_IDX = L2_SOCKET_REQS + CMMU_GEOM_IDX;
// With one cluster, an L2 and no L3, the cluster L2 is the LLC and carries
// the device walker's PTE fetches on one extra client slot; in every other
// topology the walker is one more LLC client on the last requestor slot.
inline constexpr uint32_t PTW_ON_L2 = ((VX_CFG_VM_ENABLED != 0) && (VX_CFG_NUM_CLUSTERS == 1) && (VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0)) ? 1 : 0;
inline constexpr uint32_t PTW_ON_L3 = ((VX_CFG_VM_ENABLED != 0) && (PTW_ON_L2 == 0)) ? 1 : 0;
inline constexpr uint32_t L2_PTW_IDX = L2_SOCKET_REQS + L2_GFX_REQS;
// The request counts the configuration leaves to the model: the L2's inputs,
// its bank requesters (every socket port, before SM groups merge them), and
// the L3's inputs.
inline constexpr uint32_t VX_CFG_L2_NUM_REQS = L2_PTW_IDX + PTW_ON_L2;
inline constexpr uint32_t VX_CFG_L2_BANK_REQS = NUM_SOCKETS * VX_CFG_L1_MEM_PORTS + L2_GFX_REQS + PTW_ON_L2;
inline constexpr uint32_t L3_PTW_IDX = VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS;
inline constexpr uint32_t VX_CFG_L3_NUM_REQS = L3_PTW_IDX + PTW_ON_L3;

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
inline constexpr uint32_t CP_MEM_DATA_SIZE = (CP_ON_L2 != 0) ? VX_CFG_L2_WORD_SIZE : VX_CFG_L2_SECTOR_SIZE;
// A bank serves one word per clock, a word never spans two sectors, and every
// transfer fits the memory block that carries its data.
static_assert(VX_CFG_L1_SECTOR_SIZE <= VX_CFG_L2_WORD_SIZE && VX_CFG_L2_WORD_SIZE <= VX_CFG_L2_SECTOR_SIZE && VX_CFG_L2_SECTOR_SIZE <= VX_CFG_MEM_BLOCK_SIZE && VX_CFG_L3_SECTOR_SIZE <= VX_CFG_MEM_BLOCK_SIZE,
              "cache geometry: need L1_SECTOR <= L2_WORD <= L2_SECTOR <= MEM_BLOCK and L3_SECTOR <= MEM_BLOCK");

inline constexpr uint32_t PER_ISSUE_WARPS = VX_CFG_NUM_WARPS / VX_CFG_ISSUE_WIDTH;
inline constexpr uint32_t ISSUE_WIS_BITS  = log2ceil(PER_ISSUE_WARPS);

// Frontend slice f owns the warps with wid % VX_CFG_FETCH_WIDTH == f; each has its
// own warp scheduler, fetch unit, decoder and icache request port.
inline constexpr uint32_t PER_FETCH_WARPS = VX_CFG_NUM_WARPS / VX_CFG_FETCH_WIDTH;
// With the fetch L0, the slices share one icache port for their line fills.
#ifdef VX_CFG_ICACHE_L0_ENABLE
inline constexpr uint32_t ICACHE_L0_LINES = VX_CFG_ICACHE_L0_LINES;
#else
inline constexpr uint32_t ICACHE_L0_LINES = 0;
#endif
inline constexpr uint32_t ICACHE_NUM_REQS = (ICACHE_L0_LINES != 0) ? 1 : VX_CFG_FETCH_WIDTH;
// An L0 line is filled in beats of one L1 word each, 8 bytes.
inline constexpr uint32_t ICACHE_L0_BEATS = (VX_CFG_L1_LINE_SIZE >= 16) ? VX_CFG_L1_LINE_SIZE / 8 : 1;
static_assert(ICACHE_L0_LINES == 0 || VX_CFG_L1_LINE_SIZE >= 16, "the fetch L0 needs an L1 line of two or more 8-byte beats: build lines under 16 bytes with VX_CFG_ICACHE_L0_DISABLE");
// The icache's word: the fetch's, or with the L0 a fill beat.
#ifdef VX_CFG_ICACHE_L0_ENABLE
inline constexpr uint32_t ICACHE_L1_WORD_SIZE = VX_CFG_L1_LINE_SIZE / ICACHE_L0_BEATS;
#else
inline constexpr uint32_t ICACHE_L1_WORD_SIZE = sizeof(uint32_t);
#endif
static_assert(VX_CFG_ISSUE_WIDTH != 0 && (VX_CFG_ISSUE_WIDTH & (VX_CFG_ISSUE_WIDTH - 1)) == 0,
              "ISSUE_WIDTH must be a power of two: the RTL takes a warp's issue slice from the low bits of its id");
static_assert(VX_CFG_FETCH_WIDTH != 0 && (VX_CFG_FETCH_WIDTH & (VX_CFG_FETCH_WIDTH - 1)) == 0
              && VX_CFG_FETCH_WIDTH <= VX_CFG_NUM_WARPS
              && (VX_CFG_ISSUE_WIDTH % VX_CFG_FETCH_WIDTH) == 0,
              "FETCH_WIDTH must be a power of two that divides ISSUE_WIDTH and is at most NUM_WARPS");

} // namespace vortex
