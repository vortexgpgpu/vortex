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

#include "types.h"
#include "constants.h"
#include "cache.h"
#include "mem/tlb_types.h"
#ifdef VX_CFG_EXT_DXA_ENABLE
#include "dxa_core.h"
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
#include "tex_core.h"
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
#include "rtu_core.h"
#endif

namespace vortex {

class Cluster;
class Core;

class Socket : public SimObject<Socket> {
public:
  struct PerfStats {
    Cache::PerfStats icache;
    Cache::PerfStats dcache;
#ifdef VX_CFG_EXT_DXA_ENABLE
    DxaCore::PerfStats dxa;
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
    TexCore::PerfStats tex;
    Cache::PerfStats   tcache;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    RtuCore::PerfStats rtu;
    Cache::PerfStats   rtcache;
#endif
#ifdef VX_CFG_VM_ENABLE
    // TLB counters of the socket: the sum of its dMMU and iMMU.
    struct {
      uint64_t tlb_reads = 0;
      uint64_t tlb_hits = 0;
      uint64_t tlb_misses = 0;
      uint64_t tlb_evictions = 0;
    } mmu;
#endif
  };

#ifdef VX_CFG_EXT_DXA_ENABLE
  static MemReqMerge::Ptr dxa_req_port(const char* name, bool noc);
#endif

  // Each memory port feeds an OM steer that sits in the socket's domain and
  // crosses into the uncore on its own registered outputs: the ports need no
  // boundary slice, and each binds straight to its last stage.
#if defined(VX_CFG_EXT_TEX_ENABLE) || defined(VX_CFG_EXT_RTU_ENABLE) || defined(VX_CFG_EXT_DXA_ENABLE)
  static constexpr bool kMemPortsSteered = (VX_CFG_NOC_GROUP_SIZE == 0) && (VX_CFG_EXT_OM_ENABLED != 0);
#else
  static constexpr bool kMemPortsSteered = false;
#endif

  // Port zero leaves on the socket memory arbiter's own registers, with no
  // boundary slice: into its steer, or behind an SM-group switch, whose
  // return register covers the crossing back. The switch binding marks both
  // crossings.
#if defined(VX_CFG_EXT_TEX_ENABLE) || defined(VX_CFG_EXT_RTU_ENABLE) || defined(VX_CFG_EXT_DXA_ENABLE)
  static constexpr bool kMemPort0Direct = kMemPortsSteered || ((VX_CFG_NOC_GROUP_SIZE != 0) && (VX_CFG_EXT_DXA_ENABLED != 0));
#else
  static constexpr bool kMemPort0Direct = false;
#endif

  // The registered stages of the socket's memory ports.
  std::vector<SimPortOut<MemReq>*> mem_req_out;
  std::vector<SimPortIn<MemRsp>*>  mem_rsp_in;

  Socket(const SimContext& ctx,
         const char* name,
         uint32_t socket_id,
         Cluster* cluster,
         uint32_t l1_tlb_client = 0,
         uint32_t unit_tlb_client = 0);

  ~Socket();

  uint32_t id() const { return socket_id_; }

  // The socket's execution domain.
  uint32_t domain_id() const;

  // The cluster-TLB client index of the dMMU; the iMMU's is the next one.
  uint32_t l1_tlb_client() const { return l1_tlb_client_; }

  // The unit MMU's client index at the cluster TLB.
  uint32_t unit_tlb_client() const { return unit_tlb_client_; }

  Cluster* cluster() const { return cluster_; }

  bool running() const;

  int get_exitcode() const;

  PerfStats perf_stats() const;

  int dcr_write(uint32_t addr, uint32_t value);

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value);

  std::shared_ptr<Core>& core(uint32_t idx);

  // Forwarded cache flush (write-back eviction walk). The walk is a no-op
  // on write-through caches (`Cache::flush_begin` early-exits); forwarding
  // ensures a future write-back config exercises the same code path.
  void dcache_flush_begin(uint32_t fence_op);
  bool dcache_flush_done() const;
  void icache_flush_begin();
  bool icache_flush_done() const;
#ifdef VX_CFG_EXT_TEX_ENABLE
  void tcache_flush_begin();
  bool tcache_flush_done() const;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  void rtcache_flush_begin();
  bool rtcache_flush_done() const;
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
  DxaCore::Ptr& dxa_core();
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
  RtuCore::Ptr& rtu_core();
#endif

#ifdef VX_CFG_VM_ENABLE
  // A socket MMU's miss/fill link to the cluster TLB; `mmu` is one of
  // SOCKET_DMMU_IDX, SOCKET_IMMU_IDX and, with the unit MMU, SOCKET_UMMU_IDX.
  SimPortOut<TlbReq> &tlb_miss_out(uint32_t mmu);
  SimPortIn<TlbRsp> &tlb_fill_in(uint32_t mmu);

  // The device satp (Cluster::set_mmu_satp): each socket MMU flushes its TLB
  // on an actual change.
  void set_satp(uint64_t satp);
#endif

protected:
  void on_reset();

private:
  uint32_t socket_id_;
  Cluster* cluster_;
  uint32_t l1_tlb_client_;
  uint32_t unit_tlb_client_;

  class Impl;
  Impl* impl_;

  friend class SimObject<Socket>;
};

} // namespace vortex
