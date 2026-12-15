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

#ifndef __VX_DXA_H__
#define __VX_DXA_H__

#include <vx_intrinsics.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VX_DXA_EXT_OPCODE RISCV_CUSTOM0
#define VX_DXA_FUNCT7     0x3

// Packed launch metadata:
// meta[3:0]   = descriptor slot (up to 16 descriptors)
// meta[26:4]  = raw barrier id payload
// meta[31:27] = multicast issuer's cluster rank (see vx_dxa_mc_bar)

// R type: .insn r opcode7, funct3, funct7, rd, rs1, rs2
// +--------+-----+-----+--------+----+---------+
// | funct7 | rs2 | rs1 | funct3 | rd | opcode7 |
// +--------+-----+-----+--------+----+---------+
// 31       25    20    15       12   7         0

// Wgather-based DXA issue.  The gathers distribute args into per-lane register
// slots before the DXA instruction reads them across all 4 lanes:
//   Lane 0: rs1 = smem_addr,  rs2 = coord2
//   Lane 1: rs1 = meta,       rs2 = coord3
//   Lane 2: rs1 = coord0,     rs2 = coord4
//   Lane 3: rs1 = coord1,     rs2 = 0
//
// 1D and 2D: all rs2 lanes are zero, so rs2 = x0 (no x30 gather).
// 3D–5D: rs2 carries coord2..coord4, gathered into x30.

// Lane 0 is the gather's source lane, which keeps its own register value,
// so a warp issuing with lane 0 masked would hand the DXA a stale lane 0. A
// first gather sourced from lane 1 writes lane 0 (and every lane 4k) with
// self_val from an active lane; the second keeps it and fills lanes 1..3.
#define __VX_DXA_GATHER(reg, self_val, v1, v2, v3) ({                     \
    register size_t __g __asm__(reg);                                     \
    __asm__ volatile (".insn r4 %1, 0, 1, %0, %2, %2, %2"                 \
        : "=r"(__g)                                                       \
        : "i"(RISCV_CUSTOM1), "r"(self_val));                             \
    __asm__ volatile (".insn r4 %1, 0, 0, %0, %2, %3, %4"                 \
        : "+r"(__g)                                                       \
        : "i"(RISCV_CUSTOM1), "r"(v1), "r"(v2), "r"(v3));                 \
    __g;                                                                  \
  })

// The DXA reads its packed operands across the warp regardless of the thread
// mask, so it reads them from the warp-gather registers the gathers wrote
// (x31, and x30 for rs2; see __VX_DXA_GATHER).
#define __VX_DXA_ISSUE1(a0v) do {                                         \
    register size_t __rs1 __asm__("x31") = (a0v);                         \
    __asm__ volatile (".insn r %0, 0, %1, x0, %2, x0\n\t"                \
        : : "i"(VX_DXA_EXT_OPCODE), "i"(VX_DXA_FUNCT7), "r"(__rs1)        \
        : "memory");                                                      \
  } while (0)

#define __VX_DXA_ISSUE2(a0v, a1v) do {                                    \
    register size_t __rs1 __asm__("x31") = (a0v);                         \
    register size_t __rs2 __asm__("x30") = (a1v);                         \
    __asm__ volatile (".insn r %0, 0, %1, x0, %2, %3\n\t"                \
        : : "i"(VX_DXA_EXT_OPCODE), "i"(VX_DXA_FUNCT7), "r"(__rs1),       \
            "r"(__rs2)                                                    \
        : "memory");                                                      \
  } while (0)

inline uint32_t vx_dxa_pack_meta(uint32_t desc_slot, uint32_t barrier_id) {
  return (barrier_id << 4) | desc_slot;
}

// 1D: rs1 = wgather(smem_addr, meta, coord0, 0), rs2 = x0
inline void vx_dxa_issue_1d_wg(uint32_t desc_slot,
                                uint32_t barrier_id,
                                const void* smem_addr,
                                uint32_t coord0) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)0u);
  __VX_DXA_ISSUE1(a0);
}

// 2D: rs1 = wgather(smem_addr, meta, coord0, coord1), rs2 = x0
inline void vx_dxa_issue_2d_wg(uint32_t desc_slot,
                                uint32_t barrier_id,
                                const void* smem_addr,
                                uint32_t coord0,
                                uint32_t coord1) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)coord1);
  __VX_DXA_ISSUE1(a0);
}

// VX_CFG_DXA_COMPACT (XLEN 64): one instruction per 2D unicast copy, from the
// lowest active lane's registers: rs1 = {meta, LMEM address},
// rs2 = {coord1, coord0}. FORM 2: the copy only; 3: it also pre-registers its
// transaction on the barrier (expect_tx 1); 4: it also arrives (count 1).
#define VX_DXA_ISSUE_2D_C(FORM, desc_slot, barrier_id, smem_addr, coord0, coord1)                                      \
  do {                                                                                                                 \
    const size_t __a = ((size_t)vx_dxa_pack_meta((desc_slot), (barrier_id)) << 32) | (uint32_t)(uintptr_t)(smem_addr); \
    const size_t __c = ((size_t)(coord1) << 32) | (uint32_t)(coord0);                                                  \
    __asm__ volatile(".insn r %0, %1, %2, x0, %3, %4" ::"i"(VX_DXA_EXT_OPCODE), "i"(FORM), "i"(VX_DXA_FUNCT7),         \
                     "r"(__a), "r"(__c)                                                                                \
                     : "memory");                                                                                      \
  } while (0)

// 3D–5D: rs2 = wgather(coord2, coord3, coord4, 0)
inline void vx_dxa_issue_3d_wg(uint32_t desc_slot,
                                uint32_t barrier_id,
                                const void* smem_addr,
                                uint32_t coord0,
                                uint32_t coord1,
                                uint32_t coord2) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)0u,
                                    (size_t)0u,
                                    (size_t)0u);
  __VX_DXA_ISSUE2(a0, a1);
}

inline void vx_dxa_issue_4d_wg(uint32_t desc_slot,
                                uint32_t barrier_id,
                                const void* smem_addr,
                                uint32_t coord0,
                                uint32_t coord1,
                                uint32_t coord2,
                                uint32_t coord3) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)coord3,
                                    (size_t)0u,
                                    (size_t)0u);
  __VX_DXA_ISSUE2(a0, a1);
}

inline void vx_dxa_issue_5d_wg(uint32_t desc_slot,
                                uint32_t barrier_id,
                                const void* smem_addr,
                                uint32_t coord0,
                                uint32_t coord1,
                                uint32_t coord2,
                                uint32_t coord3,
                                uint32_t coord4) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)coord3,
                                    (size_t)coord4,
                                    (size_t)0u);
  __VX_DXA_ISSUE2(a0, a1);
}

// Multicast DXA issues read GMEM once and replay SMEM writes to multiple
// CTAs within the same SM core.
//
// cta_mask (NVIDIA ctaMask semantics): bit r names ABSOLUTE cluster rank r.
// The issuer's own rank q rides in meta[31:27]: pass the barrier id through
// vx_dxa_mc_bar(). smem_addr and barrier_id are the issuer's own; receiver r
// gets the data at the same CTA-relative offset of its shared memory and the
// release on its own copy of the barrier. Any rank may issue to any subset,
// the issuer included or not. A plain barrier id is rank 0 issuing, so
// `(1 << n) - 1` sends to ranks 0..n-1.
inline uint32_t vx_dxa_mc_bar(uint32_t barrier_id, uint32_t issuer_rank) {
  return (barrier_id & 0x007fffffu) | ((issuer_rank & 0x1fu) << 23);
}

// 1D multicast: rs2 = wgather(0, 0, 0, cta_mask)
inline void vx_dxa_issue_1d_multicast_wg(uint32_t desc_slot,
                                          uint32_t barrier_id,
                                          const void* smem_addr,
                                          uint32_t coord0,
                                          uint32_t cta_mask) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)0u);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)0,
                                    (size_t)0,
                                    (size_t)0,
                                    (size_t)cta_mask);
  __VX_DXA_ISSUE2(a0, a1);
}

// 2D multicast: rs2 = wgather(0, 0, 0, cta_mask)
inline void vx_dxa_issue_2d_multicast_wg(uint32_t desc_slot,
                                          uint32_t barrier_id,
                                          const void* smem_addr,
                                          uint32_t coord0,
                                          uint32_t coord1,
                                          uint32_t cta_mask) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)0,
                                    (size_t)0,
                                    (size_t)0,
                                    (size_t)cta_mask);
  __VX_DXA_ISSUE2(a0, a1);
}

// 3D multicast: rs2 = wgather(coord2, 0, 0, cta_mask)
inline void vx_dxa_issue_3d_multicast_wg(uint32_t desc_slot,
                                          uint32_t barrier_id,
                                          const void* smem_addr,
                                          uint32_t coord0,
                                          uint32_t coord1,
                                          uint32_t coord2,
                                          uint32_t cta_mask) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)0,
                                    (size_t)0,
                                    (size_t)cta_mask);
  __VX_DXA_ISSUE2(a0, a1);
}

// 4D multicast: rs2 = wgather(coord2, coord3, 0, cta_mask)
inline void vx_dxa_issue_4d_multicast_wg(uint32_t desc_slot,
                                          uint32_t barrier_id,
                                          const void* smem_addr,
                                          uint32_t coord0,
                                          uint32_t coord1,
                                          uint32_t coord2,
                                          uint32_t coord3,
                                          uint32_t cta_mask) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)coord3,
                                    (size_t)0,
                                    (size_t)cta_mask);
  __VX_DXA_ISSUE2(a0, a1);
}

// 5D multicast: rs2 = wgather(coord2, coord3, coord4, cta_mask)
inline void vx_dxa_issue_5d_multicast_wg(uint32_t desc_slot,
                                          uint32_t barrier_id,
                                          const void* smem_addr,
                                          uint32_t coord0,
                                          uint32_t coord1,
                                          uint32_t coord2,
                                          uint32_t coord3,
                                          uint32_t coord4,
                                          uint32_t cta_mask) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                (size_t)meta,
                                (size_t)coord0,
                                (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)coord3,
                                    (size_t)coord4,
                                    (size_t)cta_mask);
  __VX_DXA_ISSUE2(a0, a1);
}

// ════════════════════════════════════════════════════════════════════════
//  Tensor store (VX_CFG_EXT_DXA_S2G_ENABLE): a tile of LMEM written to a
//  global tensor, as cp.async.bulk.tensor.Nd.global.shared::cta.
//
//  Same descriptor and operands as a load (funct3 1): smem_addr is the tile
//  source, laid out row-major (dim 0 fastest), in the descriptor's swizzle.
//  Elements outside the tensor are not written. Each tile row's source and
//  global addresses agree modulo the cache line (VX_CFG_L1_LINE_SIZE).
//
//  Completion: one transaction event on barrier_id once the source tile has
//  been read (cp.async.bulk.wait_group.read): expect_tx(1) on it before the
//  store, then wait its phase before writing the source again. The global
//  writes are posted: they are visible to the host at kernel end, not to
//  later reads of the same kernel.
//
//  Ordering (fence.proxy.async.shared::cta): the CTA's stores to the source
//  reach local memory before the tile is read when every writer passed a
//  barrier and the issuing thread then fences with vx_dxa_fence_smem().
// ════════════════════════════════════════════════════════════════════════

#define __VX_DXA_STORE1(a0v)                                                    \
  do {                                                                          \
    register size_t __rs1 __asm__("x31") = (a0v);                               \
    __asm__ volatile(".insn r %0, 1, %1, x0, %2, x0\n\t"                        \
                     : : "i"(VX_DXA_EXT_OPCODE), "i"(VX_DXA_FUNCT7), "r"(__rs1) \
                     : "memory");                                               \
  } while (0)

#define __VX_DXA_STORE2(a0v, a1v)                                                \
  do {                                                                           \
    register size_t __rs1 __asm__("x31") = (a0v);                                \
    register size_t __rs2 __asm__("x30") = (a1v);                                \
    __asm__ volatile(".insn r %0, 1, %1, x0, %2, %3\n\t"                         \
                     : : "i"(VX_DXA_EXT_OPCODE), "i"(VX_DXA_FUNCT7), "r"(__rs1), \
                         "r"(__rs2)                                              \
                     : "memory");                                                \
  } while (0)

// Local memory retires requests in order: once a load issued after the
// barrier returns, every store the barrier drained is in the banks. The
// returned pointer (smem_addr itself) carries the load as a dependence, so a
// tensor store issued with it waits for the load.
inline void *vx_dxa_fence_smem(const void *smem_addr) {
  size_t p;
  __asm__ volatile("lw %0, 0(%1)\n\t"
                   "and %0, %0, x0\n\t"
                   "add %0, %0, %1"
                   : "=&r"(p) : "r"(smem_addr) : "memory");
  return (void *)p;
}

inline void vx_dxa_store_1d_wg(uint32_t desc_slot, uint32_t barrier_id,
                               const void *smem_addr, uint32_t coord0) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                    (size_t)meta, (size_t)coord0, (size_t)0u);
  __VX_DXA_STORE1(a0);
}

inline void vx_dxa_store_2d_wg(uint32_t desc_slot, uint32_t barrier_id,
                               const void *smem_addr,
                               uint32_t coord0, uint32_t coord1) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                    (size_t)meta, (size_t)coord0, (size_t)coord1);
  __VX_DXA_STORE1(a0);
}

inline void vx_dxa_store_3d_wg(uint32_t desc_slot, uint32_t barrier_id,
                               const void *smem_addr,
                               uint32_t coord0, uint32_t coord1, uint32_t coord2) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                    (size_t)meta, (size_t)coord0, (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)0u, (size_t)0u, (size_t)0u);
  __VX_DXA_STORE2(a0, a1);
}

inline void vx_dxa_store_4d_wg(uint32_t desc_slot, uint32_t barrier_id,
                               const void *smem_addr,
                               uint32_t coord0, uint32_t coord1,
                               uint32_t coord2, uint32_t coord3) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                    (size_t)meta, (size_t)coord0, (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)coord3, (size_t)0u, (size_t)0u);
  __VX_DXA_STORE2(a0, a1);
}

inline void vx_dxa_store_5d_wg(uint32_t desc_slot, uint32_t barrier_id,
                               const void *smem_addr,
                               uint32_t coord0, uint32_t coord1,
                               uint32_t coord2, uint32_t coord3, uint32_t coord4) {
  const uint32_t meta = vx_dxa_pack_meta(desc_slot, barrier_id);
  const size_t a0 = __VX_DXA_GATHER("x31", (size_t)(uintptr_t)smem_addr,
                                    (size_t)meta, (size_t)coord0, (size_t)coord1);
  const size_t a1 = __VX_DXA_GATHER("x30", (size_t)coord2,
                                    (size_t)coord3, (size_t)coord4, (size_t)0u);
  __VX_DXA_STORE2(a0, a1);
}

#ifdef __cplusplus
}
#endif

// ════════════════════════════════════════════════════════════════════════
//  C++ helper API — vortex::dxa_multicast_Nd
//
//  Wraps the two-barrier idiom so the kernel author cannot violate the
//  mask <-> expect_tx invariant by hand. The helper:
//    * registers exactly one tx event on the per-CTA local_bar
//      (in the constructor — call from the loader warp only)
//    * rendezvouses K cluster members on the group_bar in sync_and_issue()
//      and (for rank 0) fires the multicast.
//
//  The helper deliberately has NO wait() method. The kernel must call
//  local_bar.arrive_and_wait() from ALL warps of the CTA at top scope
//  (not just the loader warp) because arrive_and_wait waits for both
//  arrivals == warps_per_CTA AND events_r == 0.
//
//  Requires the dispatcher to guarantee that the K cluster members are
//  co-resident on one core in contiguous cta_local_id slots starting at
//  the issuer's id. Without this contract the helper is correctness-fragile
//  on grids larger than one cluster.
// ════════════════════════════════════════════════════════════════════════
#ifdef __cplusplus

#include <vx_barrier.h>
#include <vx_spawn2.h>   // get_local_group_id

namespace vortex {

// num_members (= K, the cluster size / multicast group size) must be
// supplied explicitly by the caller, 1..VX_DXA_MCAST_MAX_CTAS.

// A multicast names its receivers in the low 32 bits of rs2 lane 3 at every
// XLEN (bit r = the issuer's CTA + r), so a group spans at most 32 CTAs.
#define VX_DXA_MCAST_MAX_CTAS 32

// The receiver mask of a K-member group, 1 <= K <= 32. Shifting all-ones right
// by 32 - K keeps every shift below the type's width, where (1u << K) - 1u
// shifts by 32 at K = 32 (undefined in C++), and costs no compare.
inline uint32_t vx_dxa_group_mask(uint32_t num_members) {
  return ~0u >> (32 - num_members);
}

class dxa_multicast_1d {
public:
  dxa_multicast_1d(uint32_t desc_slot, uint32_t num_members,
                   vortex::barrier&       local_bar,
                   vortex::group_barrier& group_bar)
    : desc_slot_(desc_slot), mask_(vx_dxa_group_mask(num_members)),
      local_bar_(local_bar), group_bar_(group_bar) {
    local_bar_.expect_tx(1);
  }
  void sync_and_issue(const void* my_smem_offset, uint32_t coord0) {
    group_bar_.arrive_and_wait();
    // Only cluster rank-0 issues. get_cluster_rank() (CTA_ID % cluster_size)
    // is 0 for every cluster's issuer; get_local_group_id() is 0 only for the
    // very first CTA globally, causing later clusters to deadlock on local_bar.
    if (::get_cluster_rank() == 0) {
      vx_dxa_issue_1d_multicast_wg(desc_slot_, local_bar_.id(),
                                    my_smem_offset, coord0, mask_);
    }
  }
private:
  uint32_t                desc_slot_;
  uint32_t                mask_;
  vortex::barrier&        local_bar_;
  vortex::group_barrier&  group_bar_;
};

class dxa_multicast_2d {
public:
  dxa_multicast_2d(uint32_t desc_slot, uint32_t num_members,
                   vortex::barrier&       local_bar,
                   vortex::group_barrier& group_bar)
    : desc_slot_(desc_slot), mask_(vx_dxa_group_mask(num_members)),
      local_bar_(local_bar), group_bar_(group_bar) {
    local_bar_.expect_tx(1);
  }
  void sync_and_issue(const void* my_smem_offset,
                      uint32_t coord0, uint32_t coord1) {
    group_bar_.arrive_and_wait();
    // Only cluster rank-0 issues. get_cluster_rank() (CTA_ID % cluster_size)
    // is 0 for every cluster's issuer; get_local_group_id() is 0 only for the
    // very first CTA globally, causing later clusters to deadlock on local_bar.
    if (::get_cluster_rank() == 0) {
      vx_dxa_issue_2d_multicast_wg(desc_slot_, local_bar_.id(),
                                    my_smem_offset, coord0, coord1, mask_);
    }
  }
private:
  uint32_t                desc_slot_;
  uint32_t                mask_;
  vortex::barrier&        local_bar_;
  vortex::group_barrier&  group_bar_;
};

class dxa_multicast_3d {
public:
  dxa_multicast_3d(uint32_t desc_slot, uint32_t num_members,
                   vortex::barrier&       local_bar,
                   vortex::group_barrier& group_bar)
    : desc_slot_(desc_slot), mask_(vx_dxa_group_mask(num_members)),
      local_bar_(local_bar), group_bar_(group_bar) {
    local_bar_.expect_tx(1);
  }
  void sync_and_issue(const void* my_smem_offset,
                      uint32_t coord0, uint32_t coord1, uint32_t coord2) {
    group_bar_.arrive_and_wait();
    // Only cluster rank-0 issues. get_cluster_rank() (CTA_ID % cluster_size)
    // is 0 for every cluster's issuer; get_local_group_id() is 0 only for the
    // very first CTA globally, causing later clusters to deadlock on local_bar.
    if (::get_cluster_rank() == 0) {
      vx_dxa_issue_3d_multicast_wg(desc_slot_, local_bar_.id(),
                                    my_smem_offset, coord0, coord1, coord2,
                                    mask_);
    }
  }
private:
  uint32_t                desc_slot_;
  uint32_t                mask_;
  vortex::barrier&        local_bar_;
  vortex::group_barrier&  group_bar_;
};

class dxa_multicast_4d {
public:
  dxa_multicast_4d(uint32_t desc_slot, uint32_t num_members,
                   vortex::barrier&       local_bar,
                   vortex::group_barrier& group_bar)
    : desc_slot_(desc_slot), mask_(vx_dxa_group_mask(num_members)),
      local_bar_(local_bar), group_bar_(group_bar) {
    local_bar_.expect_tx(1);
  }
  void sync_and_issue(const void* my_smem_offset,
                      uint32_t coord0, uint32_t coord1,
                      uint32_t coord2, uint32_t coord3) {
    group_bar_.arrive_and_wait();
    // Only cluster rank-0 issues. get_cluster_rank() (CTA_ID % cluster_size)
    // is 0 for every cluster's issuer; get_local_group_id() is 0 only for the
    // very first CTA globally, causing later clusters to deadlock on local_bar.
    if (::get_cluster_rank() == 0) {
      vx_dxa_issue_4d_multicast_wg(desc_slot_, local_bar_.id(),
                                    my_smem_offset,
                                    coord0, coord1, coord2, coord3, mask_);
    }
  }
private:
  uint32_t                desc_slot_;
  uint32_t                mask_;
  vortex::barrier&        local_bar_;
  vortex::group_barrier&  group_bar_;
};

class dxa_multicast_5d {
public:
  dxa_multicast_5d(uint32_t desc_slot, uint32_t num_members,
                   vortex::barrier&       local_bar,
                   vortex::group_barrier& group_bar)
    : desc_slot_(desc_slot), mask_(vx_dxa_group_mask(num_members)),
      local_bar_(local_bar), group_bar_(group_bar) {
    local_bar_.expect_tx(1);
  }
  void sync_and_issue(const void* my_smem_offset,
                      uint32_t coord0, uint32_t coord1,
                      uint32_t coord2, uint32_t coord3, uint32_t coord4) {
    group_bar_.arrive_and_wait();
    // Only cluster rank-0 issues. get_cluster_rank() (CTA_ID % cluster_size)
    // is 0 for every cluster's issuer; get_local_group_id() is 0 only for the
    // very first CTA globally, causing later clusters to deadlock on local_bar.
    if (::get_cluster_rank() == 0) {
      vx_dxa_issue_5d_multicast_wg(desc_slot_, local_bar_.id(),
                                    my_smem_offset, coord0, coord1, coord2,
                                    coord3, coord4, mask_);
    }
  }
private:
  uint32_t                desc_slot_;
  uint32_t                mask_;
  vortex::barrier&        local_bar_;
  vortex::group_barrier&  group_bar_;
};

// Bulk groups of tensor stores, for the issuing warp alone
// (cp.async.bulk.commit_group / cp.async.bulk.wait_group.read<N>). Group g
// completes on barrier first_bar + g % G of the CTA: store() adds one
// transaction to the open group, commit() closes it, wait_read<N>() returns
// once at most N committed groups have not finished reading their source.
template <uint32_t G>
class dxa_store_groups {
public:
  explicit dxa_store_groups(uint32_t first_bar)
      : first_bar_(first_bar)
      , open_(0)
      , oldest_(0)
      , pending_(0)
      , stores_(0) {}

  void store_2d(uint32_t desc_slot, const void *smem_addr,
                uint32_t coord0, uint32_t coord1) {
    if (stores_ == 0) {
      this->wait_read(G - 1); // the group's barrier is free again
    }
    vortex::barrier bar(first_bar_ + open_, 1);
    bar.expect_tx(1);
    vx_dxa_store_2d_wg(desc_slot, bar.id(), smem_addr, coord0, coord1);
    ++stores_;
  }

  void commit() {
    if (stores_ == 0) {
      return; // an empty group completes at once
    }
    vortex::barrier bar(first_bar_ + open_, 1);
    phase_[open_] = bar.arrive();
    open_ = (open_ + 1) % G;
    ++pending_;
    stores_ = 0;
  }

  void wait_read(uint32_t n) {
    while (pending_ > n) {
      vortex::barrier bar(first_bar_ + oldest_, 1);
      bar.wait(phase_[oldest_]);
      oldest_ = (oldest_ + 1) % G;
      --pending_;
    }
  }

private:
  uint32_t first_bar_;
  uint32_t open_;
  uint32_t oldest_;
  uint32_t pending_;
  uint32_t stores_;
  uint32_t phase_[G];
};

} // namespace vortex

#endif // __cplusplus

#endif // __VX_DXA_H__
