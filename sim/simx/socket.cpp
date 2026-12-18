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

#include "socket.h"
#include "cache_cluster.h"
#include "core.h"
#include "cluster.h"
#include "constants.h"
#include "types.h"
#ifdef VX_CFG_VM_ENABLE
#include "mem/mmu.h"
#endif
#ifdef FENCE_DCACHE_PATH
#include "sfu_unit.h"
#endif
#ifdef VX_CFG_EXT_DXA_ENABLE
#include "dxa_core.h"
#include "local_mem.h"
#include "sfu_unit.h"
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
#include "tex_core.h"
#include "tex_unit.h"
#include "sfu_unit.h"
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
#include "rtu_core.h"
#include "rtu_unit.h"
#include "sfu_unit.h"
#endif

using namespace vortex;

#ifdef VX_CFG_EXT_DXA_ENABLE
DxaReqPort::DxaReqPort(const std::string &name, bool noc)
    : merge(MemReqMerge::Create(name.c_str(), 2, 1, !noc))
    , out(&merge->Out) {
  // The NoC arbiter has its own two-entry output buffer ahead of
  // the socket boundary. The direct path holds its grant on stall.
  if (noc) {
    auto slice = MemReqSlice::Create((name + "-noc").c_str(), 1);
    merge->Out.bind(&slice->In);
    out = &slice->Out;
  }
}
#endif

class Socket::Impl {
public:
  Impl(Socket* simobject)
    : simobject_(simobject)
    , cores_(VX_CFG_SOCKET_SIZE)
    , domain_id_(SimPlatform::instance().alloc_domain())
  {
    // The socket is one execution domain: its cores, L1 cache clusters, and
    // socket-resident engines interact with same-cycle visibility; everything
    // below the socket's memory interface slices is uncore (domain 0).
    SimPlatform::DomainScope domain_scope(domain_id_);

    auto cores_per_socket = cores_.size();

    const std::string& name = simobject->name();
    char sname[100];

    snprintf(sname, 100, "%s-icache", name.c_str());
    icaches_ = CacheCluster::Create(sname, cores_per_socket, VX_CFG_NUM_ICACHES, Cache::Config{
                                                                                     !VX_CFG_ICACHE_ENABLED,
                                                                                     VX_CFG_ICACHE_SIZE,                                    // size
                                                                                     log2ceil(VX_CFG_L1_LINE_SIZE),                         // L
                                                                                     log2ceil(VX_CFG_L1_SECTOR_SIZE),                       // S
                                                                                     log2ceil(ICACHE_L1_WORD_SIZE),                         // W
                                                                                     VX_CFG_ICACHE_NUM_WAYS,                                // ways
                                                                                     log2ceil(VX_CFG_ICACHE_NUM_BANKS),                     // B
                                                                                     VX_CFG_XLEN,                                           // address bits
                                                                                     ICACHE_NUM_REQS,                                       // number of inputs (one per frontend slice)
                                                                                     VX_CFG_ICACHE_MEM_PORTS,                               // memory ports
                                                                                     false,                                                 // write-back
                                                                                     false,                                                 // write response
                                                                                     VX_CFG_ICACHE_MSHR_SIZE,                               // mshr size
                                                                                     VX_CFG_ICACHE_LATENCY,                                 // pipeline latency (capacity-scaled, matches hardware)
                                                                                     VX_CFG_ICACHE_REPL_POLICY,                             // replacement policy
                                                                                     false,                                                 // is_llc (icache never carries AMO state)
                                                                                     false,                                                 // non-cacheable bypass
                                                                                     false,                                                 // bank_hash
                                                                                     false,                                                 // shared_llc
                                                                                     false,                                                 // lazy_fetch
                                                                                     true,                                                  // core-response register
                                                                                     (VX_CFG_ICACHE_READ_MERGE != 0) ? ICACHE_NUM_REQS : 0, // read_merge: the core's fetch slices
                                                                                     false,                                                 // write_around
                                                                                     VX_CFG_ICACHE_MRSQ_SIZE,                               // memory-response queue
                                                                                     true,                                                  // the socket's registered memory port
                                                                                     true,                                                  // next_is_poc
                                                                                     true,                                                  // merge_line: slices fetch different words of a line
                                                                                     false,                                                 // core_req_skid
                                                                                     false,                                                 // set_hash
                                                                                     false,                                                 // port_stages: the I-cache's port loop is short without them
                                                                                     VX_CFG_ICACHE_CRSQ_SIZE,
                                                                                     VX_CFG_ICACHE_MREQ_SIZE,
                                                                                 });

    snprintf(sname, 100, "%s-dcache", name.c_str());
    // L1 dcache is the LLC iff neither L2 nor L3 is enabled.
    dcaches_ = CacheCluster::Create(sname, cores_per_socket, VX_CFG_NUM_DCACHES, Cache::Config{
                                                                                     !VX_CFG_DCACHE_ENABLED,
                                                                                     VX_CFG_DCACHE_SIZE,                                                                   // size
                                                                                     log2ceil(VX_CFG_DCACHE_LINE_SIZE),                                                    // L
                                                                                     log2ceil(VX_CFG_DCACHE_SECTOR_SIZE),                                                  // S
                                                                                     log2ceil(DCACHE_WORD_SIZE),                                                           // W
                                                                                     VX_CFG_DCACHE_NUM_WAYS,                                                               // ways
                                                                                     log2ceil(VX_CFG_DCACHE_NUM_BANKS),                                                    // B
                                                                                     VX_CFG_XLEN,                                                                          // address bits
                                                                                     VX_CFG_DCACHE_NUM_REQS,                                                               // number of inputs
                                                                                     VX_CFG_L1_MEM_PORTS,                                                                  // memory ports
                                                                                     VX_CFG_DCACHE_WRITEBACK,                                                              // write-back
                                                                                     false,                                                                                // write response
                                                                                     VX_CFG_DCACHE_MSHR_SIZE,                                                              // mshr size
                                                                                     VX_CFG_DCACHE_LATENCY,                                                                // pipeline latency (capacity-scaled, matches hardware)
                                                                                     VX_CFG_DCACHE_REPL_POLICY,                                                            // replacement policy
                                                                                     (VX_CFG_DCACHE_ENABLED != 0) && (VX_CFG_L2_ENABLED == 0) && (VX_CFG_L3_ENABLED == 0), // is_llc
                                                                                     true,                                                                                 // non-cacheable bypass
                                                                                     (VX_CFG_DCACHE_BANK_HASH != 0) && (VX_CFG_DCACHE_NUM_BANKS > 1),                      // bank_hash
                                                                                     DCACHE_SHARED_LLC,                                                                    // shared_llc
                                                                                     VX_CFG_DCACHE_LAZY_FETCH != 0,                                                        // lazy_fetch
                                                                                     true,                                                                                 // core-response register
                                                                                     (VX_CFG_DCACHE_READ_MERGE != 0) ? DCACHE_CHANNELS : 0,                                // read_merge
                                                                                     false,                                                                                // write_around
                                                                                     VX_CFG_DCACHE_MRSQ_SIZE,                                                              // memory-response queue
                                                                                     true,                                                                                 // the socket's registered memory port
                                                                                     DCACHE_NEXT_IS_POC,                                                                   // next_is_poc
                                                                                     false,                                                                                // line merging
                                                                                     false,                                                                                // core-request skid
                                                                                     VX_CFG_DCACHE_SET_HASH != 0,                                                          // set_hash
                                                                                     true,
                                                                                     VX_CFG_DCACHE_CRSQ_SIZE,
                                                                                     VX_CFG_DCACHE_MREQ_SIZE,
                                                                                 });

#ifdef VX_CFG_EXT_TEX_ENABLE
    // ── Socket-resident TEX engine + tcache ─────────────────────────────
    snprintf(sname, 100, "%s-tex-core", name.c_str());
    tex_core_ = TexCore::Create(sname, simobject_);

    snprintf(sname, 100, "%s-tcache", name.c_str());
    constexpr uint32_t kTcacheLineSize = VX_CFG_L2_WORD_SIZE;
    constexpr uint32_t kTcacheWordSize = 4;              // = TCACHE_WORD_SIZE
    constexpr uint32_t kTcacheNumReqs  = VX_CFG_TCACHE_NUM_BANKS;
    constexpr uint32_t kTcacheMemPorts = 1;              // = TCACHE_MEM_PORTS
    Cache::Config tcache_config{
      false,                       // bypass
      VX_CFG_TCACHE_SIZE,                 // size
      log2ceil(kTcacheLineSize),   // L
      log2ceil(kTcacheLineSize),   // S (no sectoring)
      log2ceil(kTcacheWordSize),   // W
      VX_CFG_TCACHE_NUM_WAYS,             // ways
      log2ceil(VX_CFG_TCACHE_NUM_BANKS),  // B
      VX_CFG_XLEN,                        // address bits
      kTcacheNumReqs,              // request size
      kTcacheMemPorts,             // memory ports
      false,                       // write-back (read-only cache)
      false,                       // write response
      VX_CFG_TCACHE_MSHR_SIZE,            // mshr size
      2,                           // pipeline latency
      uint8_t(VX_CFG_L2_REPL_POLICY),     // replacement policy (use L2 policy as default)
      false,                       // is_llc (TCACHE is auxiliary, not LLC)
    };
    tcache_config.mrsq_size = VX_CFG_TCACHE_MRSQ_SIZE;
    tcache_config.crsq_size = VX_CFG_TCACHE_CRSQ_SIZE;
    tcache_config.mreq_size = VX_CFG_TCACHE_MREQ_SIZE;
    tcache_config.mem_rsp_slice = true;
    auto tcache = Cache::Create(sname, tcache_config);
    tcache_ = tcache;

    // tex_core ↔ tcache (per-port).
    for (uint32_t i = 0; i < kTcacheNumReqs; ++i) {
      tex_core_->tcache_req_out.at(i).bind(tcache->core_req_in.at(i));
      tcache->core_rsp_out.at(i)->bind(&tex_core_->tcache_rsp_in.at(i));
    }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
    // ── Socket-resident RTU engine + rtcache ────────────────────────────
    snprintf(sname, 100, "%s-rtu-core", name.c_str());
    rtu_core_ = RtuCore::Create(sname, simobject_);

    snprintf(sname, 100, "%s-rtcache", name.c_str());
    // The RTU fetches a whole memory block per request, so its cache word is
    // its line, and both are the L2 word.
    static_assert(VX_CFG_L2_WORD_SIZE == VX_CFG_MEM_BLOCK_SIZE, "the RTU needs an L2 word of one memory block");
    constexpr uint32_t kRtcacheLineSize = VX_CFG_L2_WORD_SIZE;
    constexpr uint32_t kRtcacheWordSize = 4;
    // num_inputs = NUM_RTU_BLOCKS so each RtuCore memory port gets its own
    // cache input lane; the cache's internal crossbar funnels them onto
    // VX_CFG_RTCACHE_NUM_BANKS banks.
    constexpr uint32_t kRtcacheNumInputs = VX_CFG_NUM_RTU_BLOCKS;
    constexpr uint32_t kRtcacheMemPorts  = 1;
    Cache::Config rtcache_config{
      false,                              // bypass
      VX_CFG_RTCACHE_SIZE,                // size
      log2ceil(kRtcacheLineSize),         // L
      log2ceil(kRtcacheLineSize),         // S (no sectoring)
      log2ceil(kRtcacheWordSize),         // W
      VX_CFG_RTCACHE_NUM_WAYS,            // ways
      log2ceil(VX_CFG_RTCACHE_NUM_BANKS), // B
      VX_CFG_XLEN,                        // address bits
      kRtcacheNumInputs,                  // num_inputs (1 per RTU port)
      kRtcacheMemPorts,                   // memory ports
      false,                              // write-back (read-only)
      false,                              // write response
      VX_CFG_RTCACHE_MSHR_SIZE,           // mshr size
      2,                                  // pipeline latency
      uint8_t(VX_CFG_L2_REPL_POLICY),     // replacement policy
      false,                              // is_llc
    };
    rtcache_config.mrsq_size = VX_CFG_RTCACHE_MRSQ_SIZE;
    rtcache_config.crsq_size = VX_CFG_RTCACHE_CRSQ_SIZE;
    rtcache_config.mreq_size = VX_CFG_RTCACHE_MREQ_SIZE;
    rtcache_config.mem_rsp_slice = true;
    auto rtcache = Cache::Create(sname, rtcache_config);
    rtcache_ = rtcache;

    // RtuCore ↔ rtcache (per memory port).
    uint32_t kRtuMemPorts = rtu_core_->dcache_req_out.size();
    for (uint32_t i = 0; i < kRtuMemPorts; ++i) {
      rtu_core_->dcache_req_out.at(i).bind(rtcache->core_req_in.at(i));
      rtcache->core_rsp_out.at(i)->bind(&rtu_core_->dcache_rsp_in.at(i));
    }
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
    // ── Socket-resident DXA engine ──────────────────────────────────────
    snprintf(sname, 100, "%s-dxa-core", name.c_str());
    dxa_core_ = DxaCore::Create(sname, simobject_);
#endif

#ifdef SIMX_SOCKET_UNIT_MMU
    // ── Socket unit MMU ─────────────────────────────────────────────────
    // Translates the unit caches' and DXA's memory ports between them and the
    // socket memory arbiter, so those caches are virtually tagged. Each
    // response leaves through a registered stage, and a new miss is held a
    // cycle in a park stage before it allocates. The rtcache writes a trace's
    // spill record, so with the RTU a parked request keeps its data; no
    // client forwards a flush token, so none is ordered behind the parks.
    snprintf(sname, 100, "%s-unit_mmu", name.c_str());
    unit_mmu_ = Mmu::Create(sname, UMMU_NUM_REQS, VX_CFG_UTLB_SIZE,
                            simobject_->unit_tlb_client(), false, true,
                            VX_CFG_EXT_RTU_ENABLED != 0, true, false);
#endif

    // find overlap
    uint32_t overlap = __MIN(VX_CFG_ICACHE_MEM_PORTS, VX_CFG_L1_MEM_PORTS);

    // Registered socket memory interface: each direction of every socket mem
    // port crosses the execution-domain boundary through a RegSlice owned by
    // its producing domain (requests socket-side, responses uncore-side), so
    // the crossing is never combinational regardless of the arbiter chain
    // behind it.
    auto bind_mem_port = [&](uint32_t port,
                             SimPortOut<MemReq>& req_src,
                             SimPortIn<MemRsp>& rsp_dst) {
      char bname[100];
      snprintf(bname, 100, "%s-breq%d", name.c_str(), port);
      auto breq = MemReqSlice::Create(bname, 1);
      snprintf(bname, 100, "%s-brsp%d", name.c_str(), port);
      MemRspSlice::Ptr brsp;
      {
        SimPlatform::DomainScope uncore_scope(0u);
        brsp = MemRspSlice::Create(bname, 1);
      }
      req_src.bind(&breq->In);
      simobject_->mem_req_out.at(port) = &breq->Out;
      simobject_->mem_rsp_in.at(port) = &brsp->In;
      brsp->Out.bind(&rsp_dst);
    };

#if defined(VX_CFG_EXT_TEX_ENABLE) || defined(VX_CFG_EXT_RTU_ENABLE) || defined(VX_CFG_EXT_DXA_ENABLE)
    // Port 0: icache and dcache arbitrate with the socket-resident units'
    // memory ports as peers. Priority order — icache, dcache, tcache,
    // rtcache, DXA gmem — keeps icache first and DXA bulk traffic last so
    // it cannot starve core fetch/load traffic (matches the hardware socket arb).
    __unused(overlap);
    constexpr uint32_t kSocketArbIns = 2
        + VX_CFG_EXT_TEX_ENABLED + VX_CFG_EXT_RTU_ENABLED + VX_CFG_EXT_DXA_ENABLED;
    snprintf(sname, 100, "%s-mem_arb0", name.c_str());
    auto sock_arb = MemArbiter::Create(sname, ArbiterType::Priority, kSocketArbIns, 1);
    icaches_->mem_req_out.at(0)->bind(&sock_arb->ReqIn.at(0));
    sock_arb->RspOut.at(0).bind(icaches_->mem_rsp_in.at(0));
    dcaches_->mem_req_out.at(0)->bind(&sock_arb->ReqIn.at(1));
    sock_arb->RspOut.at(1).bind(dcaches_->mem_rsp_in.at(0));
    // A unit port reaches the arbiter through the unit MMU under VM.
    auto bind_unit_port = [&](uint32_t arb_idx, uint32_t ummu_idx,
                              SimPortOut<MemReq>& req_src,
                              SimPortIn<MemRsp>& rsp_dst) {
    #ifdef SIMX_SOCKET_UNIT_MMU
      req_src.bind(&unit_mmu_->ReqIn.at(ummu_idx));
      unit_mmu_->RspOut.at(ummu_idx).bind(&rsp_dst);
      unit_mmu_->ReqOut.at(ummu_idx).bind(&sock_arb->ReqIn.at(arb_idx));
      sock_arb->RspOut.at(arb_idx).bind(&unit_mmu_->RspIn.at(ummu_idx));
    #else
      __unused(ummu_idx);
      req_src.bind(&sock_arb->ReqIn.at(arb_idx));
      sock_arb->RspOut.at(arb_idx).bind(&rsp_dst);
    #endif
    };
  #ifdef VX_CFG_EXT_TEX_ENABLE
    constexpr uint32_t kTexArbIdx = 2;
    bind_unit_port(kTexArbIdx, UMMU_TCACHE_IDX, *tcache_->mem_req_out.at(0), *tcache_->mem_rsp_in.at(0));
  #endif
  #ifdef VX_CFG_EXT_RTU_ENABLE
    constexpr uint32_t kRtuArbIdx = 2 + VX_CFG_EXT_TEX_ENABLED;
    bind_unit_port(kRtuArbIdx, UMMU_RTCACHE_IDX, *rtcache_->mem_req_out.at(0), *rtcache_->mem_rsp_in.at(0));
  #endif
  #ifdef VX_CFG_EXT_DXA_ENABLE
    constexpr uint32_t kDxaArbIdx = 2 + VX_CFG_EXT_TEX_ENABLED + VX_CFG_EXT_RTU_ENABLED;
    bind_unit_port(kDxaArbIdx, UMMU_DXA_IDX, *dxa_core_->gmem_req_out.at(0), *dxa_core_->gmem_rsp_in.at(0));
  #endif
    bind_mem_port(0, sock_arb->ReqOut.at(0), sock_arb->RspIn.at(0));

    // Remaining ports: extra dcache banks, straight through or, on a port the
    // DXA also uses, ahead of it.
    for (uint32_t i = 1; i < VX_CFG_L1_MEM_PORTS; ++i) {
#ifdef VX_CFG_EXT_DXA_ENABLE
      if (i < VX_CFG_DXA_GMEM_PORTS) {
        snprintf(sname, 100, "%s-breq%d", name.c_str(), i);
        DxaReqPort port(sname, VX_CFG_NOC_GROUP_SIZE != 0);
        simobject_->mem_req_out.at(i) = port.out;
        snprintf(sname, 100, "%s-brsp%d", name.c_str(), i);
        dcaches_->mem_req_out.at(i)->bind(&port.merge->In.at(0));
#ifdef SIMX_SOCKET_UNIT_MMU
        dxa_core_->gmem_req_out.at(i)->bind(&unit_mmu_->ReqIn.at(UMMU_DXA_IDX + i));
        unit_mmu_->RspOut.at(UMMU_DXA_IDX + i).bind(dxa_core_->gmem_rsp_in.at(i));
        unit_mmu_->ReqOut.at(UMMU_DXA_IDX + i).bind(&port.merge->In.at(1));
        auto &dxa_rsp = unit_mmu_->RspIn.at(UMMU_DXA_IDX + i);
#else
        dxa_core_->gmem_req_out.at(i)->bind(&port.merge->In.at(1));
        auto &dxa_rsp = *dxa_core_->gmem_rsp_in.at(i);
#endif
        SimPlatform::DomainScope uncore_scope(0u);
#if VX_CFG_CACHE_QUEUE_MODEL
        if (dcaches_->bind_response_peer(i, dxa_rsp)) {
          auto brsp = MemRspSlice::Create(sname, 1);
          simobject_->mem_rsp_in.at(i) = &brsp->In;
          brsp->Out.bind(dcaches_->mem_rsp_in.at(i));
        } else
#endif
        {
          auto brsp = MemRspSplit::Create(sname, 2, 1);
          simobject_->mem_rsp_in.at(i) = &brsp->In;
          brsp->Out.at(0).bind(dcaches_->mem_rsp_in.at(i));
          brsp->Out.at(1).bind(&dxa_rsp);
        }
        continue;
      }
#endif
      bind_mem_port(i, *dcaches_->mem_req_out.at(i), *dcaches_->mem_rsp_in.at(i));
    }
#else
    // connect l1 caches to outgoing memory interfaces
    for (uint32_t i = 0; i < VX_CFG_L1_MEM_PORTS; ++i) {
      snprintf(sname, 100, "%s-l1_arb%d", name.c_str(), i);
      // icache first; the arbiter registers both directions
      auto l1_arb = MemArbiter::Create(sname, ArbiterType::Priority, 2 * overlap, overlap, 1, 1);

      if (i < overlap) {
        icaches_->mem_req_out.at(i)->bind(&l1_arb->ReqIn.at(i));
        l1_arb->RspOut.at(i).bind(icaches_->mem_rsp_in.at(i));

        dcaches_->mem_req_out.at(i)->bind(&l1_arb->ReqIn.at(overlap + i));
        l1_arb->RspOut.at(overlap + i).bind(dcaches_->mem_rsp_in.at(i));

        bind_mem_port(i, l1_arb->ReqOut.at(i), l1_arb->RspIn.at(i));
      } else {
        if (VX_CFG_L1_MEM_PORTS > VX_CFG_ICACHE_MEM_PORTS) {
          // if more dcache ports
          bind_mem_port(i, *dcaches_->mem_req_out.at(i), *dcaches_->mem_rsp_in.at(i));
        } else {
          // if more icache ports
          bind_mem_port(i, *icaches_->mem_req_out.at(i), *icaches_->mem_rsp_in.at(i));
        }
      }
    }
#endif

#ifdef VX_CFG_VM_ENABLE
    // ── Socket MMUs ─────────────────────────────────────────────────────
    // One per L1 cache, shared by the socket's cores: core c owns ports
    // c * N to c * N + N - 1 of each. Created after the L1 caches and ahead of
    // the cores, they tick after the caches and before every unit of a core:
    // a response passes through an MMU in the cycle it arrives, and the fetch
    // L0 or its arbiter, the coalescer or a lane adapter takes it that cycle,
    // as through the RTL MMUs' combinational response path.
    uint32_t mmu_tlb_client = simobject_->l1_tlb_client();
    snprintf(sname, 100, "%s-dcache_mmu", name.c_str());
    dcache_mmu_ = Mmu::Create(sname, uint32_t(cores_per_socket) * VX_CFG_DCACHE_NUM_REQS, VX_CFG_DTLB_SIZE,
                              mmu_tlb_client + SOCKET_DMMU_IDX, false, false, true, false, true,
                              uint32_t(cores_per_socket));
    snprintf(sname, 100, "%s-icache_mmu", name.c_str());
    icache_mmu_ = Mmu::Create(sname, uint32_t(cores_per_socket) * ICACHE_NUM_REQS, VX_CFG_ITLB_SIZE,
                              mmu_tlb_client + SOCKET_IMMU_IDX, true, false, true, false);
#endif

    // create cores
    for (uint32_t i = 0; i < cores_per_socket; ++i) {
      uint32_t core_id = simobject_->id() * cores_per_socket + i;
      snprintf(sname, 100, "%s-core%d", name.c_str(), i);
      cores_.at(i) = Core::Create(sname, core_id, simobject_);
    }

    // A core's dcache port reaches the dcache across the link to it,
    // VX_CFG_L1_LINK_LATENCY cycles each way. With path_idle, each direction
    // reports its empty level there, registered, for the core's barrier.
    auto bind_l1_link = [&](uint32_t core, uint32_t port,
                            SimPortOut<MemReq> &req_src, SimPortIn<MemReq> &req_dst,
                            SimPortOut<MemRsp> &rsp_src, SimPortIn<MemRsp> &rsp_dst,
                            SimPortInArray<bool> *path_idle) {
      if constexpr (VX_CFG_L1_LINK_LATENCY != 0) {
        snprintf(sname, 100, "%s-l1link%d-req%d", name.c_str(), core, port);
        auto req_link = DelayBuffer<MemReq>::Create(sname, VX_CFG_L1_LINK_LATENCY);
        snprintf(sname, 100, "%s-l1link%d-rsp%d", name.c_str(), core, port);
        auto rsp_link = DelayBuffer<MemRsp>::Create(sname, VX_CFG_L1_LINK_LATENCY);
        req_src.bind(&req_link->In);
        req_link->Out.bind(&req_dst);
        rsp_src.bind(&rsp_link->In);
        rsp_link->Out.bind(&rsp_dst);
        if (path_idle != nullptr) {
          req_link->EmptyOut.bind(&path_idle->at(1 + 2 * port), 1);
          rsp_link->EmptyOut.bind(&path_idle->at(2 + 2 * port), 1);
        }
      } else {
        __unused(core, port, path_idle);
        req_src.bind(&req_dst);
        rsp_src.bind(&rsp_dst);
      }
    };

    // connect cores to caches, under VM through the socket MMUs
    for (uint32_t i = 0; i < cores_per_socket; ++i) {
      for (uint32_t j = 0; j < ICACHE_NUM_REQS; ++j) {
        SimPortOut<MemReq> *req_out = cores_.at(i)->icache_req_out.at(j);
        SimPortIn<MemRsp> *rsp_in = cores_.at(i)->icache_rsp_in.at(j);
#ifdef VX_CFG_VM_ENABLE
        uint32_t p = i * ICACHE_NUM_REQS + j;
        req_out->bind(&icache_mmu_->ReqIn.at(p));
        icache_mmu_->RspOut.at(p).bind(rsp_in);
        req_out = &icache_mmu_->ReqOut.at(p);
        rsp_in = &icache_mmu_->RspIn.at(p);
#endif
        req_out->bind(icaches_->core_req_in.at(i).at(j));
        icaches_->core_rsp_out.at(i).at(j)->bind(rsp_in);
      }

      SimPortInArray<bool> *path_idle = nullptr;
#ifdef FENCE_DCACHE_PATH
      path_idle = &cores_.at(i)->sfu_unit()->dcache_path_idle_in;
#endif
      for (uint32_t j = 0; j < VX_CFG_DCACHE_NUM_REQS; ++j) {
        SimPortOut<MemReq> *req_out = cores_.at(i)->dcache_req_out.at(j);
        SimPortIn<MemRsp> *rsp_in = cores_.at(i)->dcache_rsp_in.at(j);
#ifdef VX_CFG_VM_ENABLE
        uint32_t p = i * VX_CFG_DCACHE_NUM_REQS + j;
        req_out->bind(&dcache_mmu_->ReqIn.at(p));
        dcache_mmu_->RspOut.at(p).bind(rsp_in);
        req_out = &dcache_mmu_->ReqOut.at(p);
        rsp_in = &dcache_mmu_->RspIn.at(p);
#endif
        bind_l1_link(i, j, *req_out, *dcaches_->core_req_in.at(i).at(j),
                     *dcaches_->core_rsp_out.at(i).at(j), *rsp_in, path_idle);
      }

#ifdef VX_CFG_VM_ENABLE
      // A core's barrier waits for its own dMMU lanes and links only, on
      // registered levels: idle only after a cycle in which the path held none
      // of the core's requests and took none, so a drain shows a cycle late.
      dcache_mmu_->ClientIdleOut.at(i).bind(&path_idle->at(DCACHE_PATH_DMMU_LEVEL), 1);
#endif
    }

#ifdef VX_CFG_EXT_TEX_ENABLE
    // Socket-level TexBus arbiter: one input per core's SfuUnit → 1 TEX core.
    snprintf(sname, 100, "%s-tex-bus", name.c_str());
    auto tex_bus = TexBusArbiter::Create(sname, ArbiterType::RoundRobin,
                                         cores_per_socket, 1);
    tex_bus_arb_ = tex_bus;
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      auto sfu = cores_.at(c)->sfu_unit();
      sfu->tex_req_out.bind(&tex_bus->ReqIn.at(c));
      tex_bus->RspOut.at(c).bind(&sfu->tex_rsp_in);
    }
    tex_bus->ReqOut.at(0).bind(&tex_core_->tex_req_in.at(0));
    tex_core_->tex_rsp_out.at(0).bind(&tex_bus->RspIn.at(0));
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
    // Socket-level RtuBus arbiter: one input per core's SfuUnit → 1 RTU core.
    snprintf(sname, 100, "%s-rtu-bus", name.c_str());
    auto rtu_bus = RtuBusArbiter::Create(sname, ArbiterType::RoundRobin,
                                         cores_per_socket, 1);
    rtu_bus_arb_ = rtu_bus;
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      auto sfu = cores_.at(c)->sfu_unit();
      sfu->rtu_req_out.bind(&rtu_bus->ReqIn.at(c));
      rtu_bus->RspOut.at(c).bind(&sfu->rtu_rsp_in);
    }
    rtu_bus->ReqOut.at(0).bind(&rtu_core_->rtu_req_in.at(0));
    rtu_core_->rtu_rsp_out.at(0).bind(&rtu_bus->RspIn.at(0));
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
    // Per-core SFU.dxa_req_out (DxaUnit decodes onto it) → DxaCore::dxa_req_in[c].
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      auto sfu = cores_.at(c)->sfu_unit();
      sfu->dxa_req_out.bind(&dxa_core_->dxa_req_in.at(c));
    }

    // DxaCore::lmem_req_out[c] → core's LocalMem DMA port (first client).
    // DxaCore::bar_release_out[c] releases a transaction event of the core's barrier unit for each
    // DXA-write packet carrying notify_done at the cycle LMEM receives it.
    static_assert(DxaCore::LMEM_PORTS_PER_CORE == LocalMem::DMA_PORTS,
                  "a DXA row write spans the LMEM DMA ports");
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      Core* core = cores_.at(c).get();
      for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
        auto& ch = dxa_core_->lmem_req_out.at(c * DxaCore::LMEM_PORTS_PER_CORE + p);
        ch.bind(&core->local_mem()->DmaInputs.at(p), DxaCore::LMEM_WRITE_DELAY);
      }
      dxa_core_->bar_release_out.at(c).bind(&core->dxa_bar_release_in);
    }
#endif
  }

  bool running() const {
    for (auto& core : cores_) {
      if (core->running())
        return true;
    }
#ifdef VX_CFG_VM_ENABLE
    // Parked translations hold no channel packet.
    if (!dcache_mmu_->empty() || !icache_mmu_->empty()) {
      return true;
    }
#endif
  #ifdef SIMX_SOCKET_UNIT_MMU
    // Parked translations hold no channel packet.
    if (!unit_mmu_->empty()) {
      return true;
    }
  #endif
    return false;
  }

  int get_exitcode() const {
    int exitcode = 0;
    for (auto& core : cores_) {
      exitcode |= core->get_exitcode();
    }
    return exitcode;
  }

  Socket::PerfStats perf_stats() const {
    Socket::PerfStats perf_stats;
    perf_stats.icache = icaches_->perf_stats();
    perf_stats.dcache = dcaches_->perf_stats();
#ifdef VX_CFG_EXT_DXA_ENABLE
    perf_stats.dxa = dxa_core_->perf_stats();
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
    perf_stats.tex    = tex_core_->perf_stats();
    perf_stats.tcache = tcache_->perf_stats();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    perf_stats.rtu     = rtu_core_->perf_stats();
    perf_stats.rtcache = rtcache_->perf_stats();
#endif
#ifdef VX_CFG_VM_ENABLE
    perf_stats.mmu.tlb_reads = dcache_mmu_->tlb_reads() + icache_mmu_->tlb_reads();
    perf_stats.mmu.tlb_hits = dcache_mmu_->tlb_hits() + icache_mmu_->tlb_hits();
    perf_stats.mmu.tlb_misses = dcache_mmu_->tlb_misses() + icache_mmu_->tlb_misses();
    perf_stats.mmu.tlb_evictions = dcache_mmu_->tlb_evictions() + icache_mmu_->tlb_evictions();
#endif
    return perf_stats;
  }

  int dcr_write(uint32_t addr, uint32_t value) {
#ifdef VX_CFG_EXT_DXA_ENABLE
    if (addr >= VX_DCR_DXA_STATE_BEGIN && addr < VX_DCR_DXA_STATE_END) {
      return dxa_core_->dcr_write(addr, value);
    }
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
    if (addr >= VX_DCR_TEX_STATE_BEGIN && addr < VX_DCR_TEX_STATE_END) {
      return tex_core_->dcr_write(addr, value);
    }
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    if (addr >= VX_DCR_RTU_STATE_BEGIN && addr < VX_DCR_RTU_STATE_END) {
      return rtu_core_->dcr_write(addr, value);
    }
#endif
    for (auto& core : cores_) {
      int ret = core->dcr_write(addr, value);
      if (ret != 0)
        return ret;
    }
    return 0;
  }

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
    for (auto& core : cores_) {
      uint16_t core_id = tag & 0xfffff;
      if (core_id != core->id())
        continue; // skip cores that don't match the tag
      uint32_t tag_value = tag >> 16;
      int ret = core->dcr_read(addr, tag_value, value);
      if (ret != 0)
        return ret;
    }
    return 0;
  }

  Core::Ptr& core(uint32_t idx) {
    return cores_.at(idx);
  }

  void dcache_flush_begin(uint32_t fence_op) { dcaches_->flush_begin(fence_op); }
  bool dcache_flush_done() const { return dcaches_->flush_done(); }
  void icache_flush_begin() {
    icaches_->flush_begin();
#ifdef VX_CFG_ICACHE_L0_ENABLE
    for (auto &core : cores_) {
      core->icache_l0_flush();
    }
#endif
  }
  bool icache_flush_done() const { return icaches_->flush_done(); }
#ifdef VX_CFG_EXT_TEX_ENABLE
  void tcache_flush_begin() {
    tcache_->flush_begin();
    // the descriptor cache holds tcache-read state too
    tex_core_->desc_flush();
  }
  bool tcache_flush_done() const { return tcache_->flush_done(); }
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  void rtcache_flush_begin() { rtcache_->flush_begin(); }
  bool rtcache_flush_done() const { return rtcache_->flush_done(); }
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
  DxaCore::Ptr& dxa_core() { return dxa_core_; }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
  RtuCore::Ptr& rtu_core() { return rtu_core_; }
#endif

#ifdef VX_CFG_VM_ENABLE
  Mmu &mmu(uint32_t idx) {
#ifdef SIMX_SOCKET_UNIT_MMU
    if (idx == SOCKET_UMMU_IDX) {
      return *unit_mmu_;
    }
#endif
    VX_ASSERT(idx == SOCKET_DMMU_IDX || idx == SOCKET_IMMU_IDX, "no socket MMU " << idx);
    return (idx == SOCKET_DMMU_IDX) ? *dcache_mmu_ : *icache_mmu_;
  }

  void set_satp(uint64_t satp) {
    dcache_mmu_->set_satp(satp);
    icache_mmu_->set_satp(satp);
#ifdef SIMX_SOCKET_UNIT_MMU
    // The unit caches are virtually tagged: a satp commit flushes the unit
    // TLB and invalidates them.
    unit_mmu_->set_satp(satp);
#ifdef VX_CFG_EXT_TEX_ENABLE
    tcache_->invalidate();
    // a satp commit flushes the tcache, which empties the descriptor slots too
    tex_core_->desc_flush();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    rtcache_->invalidate();
#endif
#endif
  }
#endif

private:
  Socket*                 simobject_;
  std::vector<Core::Ptr>  cores_;
  uint32_t                domain_id_;
  CacheCluster::Ptr       icaches_;
  CacheCluster::Ptr       dcaches_;
#ifdef VX_CFG_EXT_DXA_ENABLE
  DxaCore::Ptr            dxa_core_;
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
  TexCore::Ptr            tex_core_;
  Cache::Ptr              tcache_;
  TexBusArbiter::Ptr      tex_bus_arb_;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  RtuCore::Ptr            rtu_core_;
  Cache::Ptr              rtcache_;
  RtuBusArbiter::Ptr      rtu_bus_arb_;
#endif
#ifdef VX_CFG_VM_ENABLE
  Mmu::Ptr dcache_mmu_;
  Mmu::Ptr icache_mmu_;
#endif
#ifdef SIMX_SOCKET_UNIT_MMU
  Mmu::Ptr                unit_mmu_;
#endif
};

///////////////////////////////////////////////////////////////////////////////

Socket::Socket(const SimContext& ctx,
                const char* name,
                uint32_t socket_id,
                Cluster* cluster,
                uint32_t l1_tlb_client,
                uint32_t unit_tlb_client)
  : SimObject(ctx, name)
  , mem_req_out(VX_CFG_L1_MEM_PORTS)
  , mem_rsp_in(VX_CFG_L1_MEM_PORTS)
  , socket_id_(socket_id)
  , cluster_(cluster)
  , l1_tlb_client_(l1_tlb_client)
  , unit_tlb_client_(unit_tlb_client)
  , impl_(new Impl(this))
{}

Socket::~Socket() {
  delete impl_;
}

void Socket::on_reset() {
  // Cores are SimObjects; reset by SimPlatform.
}

bool Socket::running() const {
  return impl_->running();
}

int Socket::get_exitcode() const {
  return impl_->get_exitcode();
}

Socket::PerfStats Socket::perf_stats() const {
  return impl_->perf_stats();
}

int Socket::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Socket::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}

Core::Ptr& Socket::core(uint32_t idx) {
  return impl_->core(idx);
}

void Socket::dcache_flush_begin(uint32_t fence_op) {
  impl_->dcache_flush_begin(fence_op);
}

bool Socket::dcache_flush_done() const {
  return impl_->dcache_flush_done();
}

void Socket::icache_flush_begin() {
  impl_->icache_flush_begin();
}

bool Socket::icache_flush_done() const {
  return impl_->icache_flush_done();
}

#ifdef VX_CFG_EXT_TEX_ENABLE
void Socket::tcache_flush_begin() { impl_->tcache_flush_begin(); }
bool Socket::tcache_flush_done() const { return impl_->tcache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
void Socket::rtcache_flush_begin() { impl_->rtcache_flush_begin(); }
bool Socket::rtcache_flush_done() const { return impl_->rtcache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
DxaCore::Ptr& Socket::dxa_core() {
  return impl_->dxa_core();
}
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
RtuCore::Ptr& Socket::rtu_core() {
  return impl_->rtu_core();
}
#endif

#ifdef VX_CFG_VM_ENABLE
SimPortOut<TlbReq> &Socket::tlb_miss_out(uint32_t mmu) {
  return impl_->mmu(mmu).TlbMissOut;
}

SimPortIn<TlbRsp> &Socket::tlb_fill_in(uint32_t mmu) {
  return impl_->mmu(mmu).TlbFillIn;
}

void Socket::set_satp(uint64_t satp) {
  impl_->set_satp(satp);
}
#endif
