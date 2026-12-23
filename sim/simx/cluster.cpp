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

#include "cluster.h"
#if VX_CFG_NOC_GROUP_SIZE != 0
#include "mem/noc.h"
#endif
#include <algorithm>
#include "socket.h"
#include "core.h"
#include "local_mem.h"
#include "constants.h"
#include "types.h"
#include "debug.h"
#ifdef SIMX_CLUSTER_UNIT_MMU
#include "mem/mmu.h"
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
#include "om_core.h"
#include "om_steer.h"
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
#include "raster_core.h"
#include "raster_unit.h"
#include "sfu_unit.h"
#endif

using namespace vortex;

// Output-buffer stages of the socket and cluster gbar arbiters (OUT_BUF 3, one
// cycle each), present when the arbiter has more than one input.
static constexpr uint32_t kSocketArbLag  = (VX_CFG_SOCKET_SIZE > 1) ? 1 : 0;
static constexpr uint32_t kClusterArbLag = (NUM_SOCKETS > 1) ? 1 : 0;

class Cluster::Impl {
public:
  Impl(Cluster* simobject)
    : simobject_(simobject)
    , sockets_(NUM_SOCKETS)
    , gbarriers_(VX_CFG_NUM_BARRIERS)
    , cores_per_socket_(VX_CFG_SOCKET_SIZE)
  {
    const std::string& name = simobject_->name();
    char sname[100];

    uint32_t sockets_per_cluster = sockets_.size();
    uint32_t cluster_id = simobject_->id();

    // create sockets

    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      uint32_t socket_id = cluster_id * sockets_per_cluster + i;
      snprintf(sname, 100, "%s-socket%d", name.c_str(), i);
      // A socket's unit MMU is a cluster-TLB client after every socket's L1
      // cache MMUs.
      uint32_t l1_tlb_client = i * SOCKET_NUM_L1_MMUS;
      uint32_t unit_tlb_client = sockets_per_cluster * SOCKET_NUM_L1_MMUS + i;
      sockets_.at(i) = Socket::Create(sname, socket_id, simobject_, l1_tlb_client, unit_tlb_client);
    }

    // Global-barrier event links: each core's arrive end fans into the
    // cluster's handler; one resume link fans back out per core.
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      for (uint32_t c = 0; c < cores_per_socket_; ++c) {
        auto* core = sockets_.at(i)->core(c).get();
        core->gbar_arrive_out.bind(&simobject_->gbar_arrive_in);
        simobject_->gbar_resume_out.at(i * cores_per_socket_ + c).bind(&core->gbar_resume_in);
      }
    }

    // Create l2cache

    snprintf(sname, 100, "%s-l2cache", name.c_str());
    // L2 is the LLC iff L2 is enabled and L3 is not.
    {
      // the CP writes into this cache when it is the last level: its state
      // and a transfer's fills carry across the launch reset
      SimPlatform::LaunchKeepScope keep(CP_ON_L2 != 0);
      l2cache_ = Cache::Create(sname, Cache::Config{
                                          !VX_CFG_L2_ENABLED,
                                          VX_CFG_L2_SIZE,                                          // size
                                          log2ceil(VX_CFG_L2_LINE_SIZE),                           // L
                                          log2ceil(VX_CFG_L2_SECTOR_SIZE),                         // S
                                          log2ceil(VX_CFG_L2_WORD_SIZE),                           // W
                                          VX_CFG_L2_NUM_WAYS,                                      // ways
                                          log2ceil(VX_CFG_L2_NUM_BANKS),                           // B
                                          VX_CFG_XLEN,                                             // address bits
                                          L2_CACHE_REQS,                                           // request size
                                          VX_CFG_L2_MEM_PORTS,                                     // memory ports
                                          VX_CFG_L2_WRITEBACK,                                     // write-back
                                          false,                                                   // write response
                                          VX_CFG_L2_MSHR_SIZE,                                     // mshr size
                                          VX_CFG_L2_LATENCY,                                       // pipeline latency
                                          VX_CFG_L2_REPL_POLICY,                                   // replacement policy
                                          (VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0),    // is_llc
                                          true,                                                    // non-cacheable bypass
                                          (VX_CFG_L2_BANK_HASH != 0) && (VX_CFG_L2_NUM_BANKS > 1), // bank_hash
                                          L2_SHARED_LLC,                                           // shared_llc
                                          VX_CFG_L2_LAZY_FETCH != 0,                               // lazy_fetch
                                          true,                                                    // core-response register (behind the bypass layer)
                                          0,                                                       // read_merge
                                          CP_ON_L2 != 0,                                           // write_around
                                          VX_CFG_L2_MRSQ_SIZE,                                     // memory-response queue
                                          false,                                                   // memory-response slice
                                          true,                                                    // next_is_poc
                                          false,                                                   // line merging
                                          true,                                                    // core-request skid
                                          false,
                                          true,
                                          VX_CFG_L2_CRSQ_SIZE,
                                          VX_CFG_L2_MREQ_SIZE,
                                          VX_CFG_L2_SLICE_BIND ? VX_CFG_L2_SLICE_GRANULE : 0,
                                          VX_CFG_EXT_DXA_ENABLED && VX_CFG_DXA_MEM_PORTS > 1,     // shared DXA return paths
                                      });
    }


    // connect l2cache memory interface
    for (uint32_t i = 0; i < VX_CFG_L2_MEM_PORTS; ++i) {
      simobject_->mem_req_out.at(i) = l2cache_->mem_req_out.at(i);
      simobject_->mem_rsp_in.at(i) = l2cache_->mem_rsp_in.at(i);
    }

    // A socket memory port reaches its L2 port across the link to the L2,
    // VX_CFG_L2_LINK_LATENCY cycles each way. With `boundary`, the request
    // source and the response sink sit in a socket's domain: the source's
    // registered request and the registered response returned to it cross
    // it.
    auto bind_l2_link = [&](uint32_t port,
                            SimPortOut<MemReq> &req_src, SimPortIn<MemReq> &req_dst,
                            SimPortOut<MemRsp> &rsp_src, SimPortIn<MemRsp> &rsp_dst,
                            bool boundary = false) {
      if constexpr (VX_CFG_L2_LINK_LATENCY != 0) {
        snprintf(sname, 100, "%s-l2link-req%d", name.c_str(), port);
        auto req_link = DelayBuffer<MemReq>::Create(sname, VX_CFG_L2_LINK_LATENCY);
        snprintf(sname, 100, "%s-l2link-rsp%d", name.c_str(), port);
        auto rsp_link = DelayBuffer<MemRsp>::Create(sname, VX_CFG_L2_LINK_LATENCY);
        req_src.bind(&req_link->In);
        req_link->Out.bind(&req_dst);
        rsp_src.bind(&rsp_link->In);
        rsp_link->Out.bind(&rsp_dst);
        if (boundary) {
          req_src.set_boundary();
          rsp_link->Out.set_boundary();
        }
      } else {
        __unused(port);
        req_src.bind(&req_dst);
        rsp_src.bind(&rsp_dst);
        if (boundary) {
          req_src.set_boundary();
          rsp_src.set_boundary();
        }
      }
    };

    // ── L2 fan-in: sockets + cluster-resident gfx caches ────────────────
    // The L2 inputs are the socket ports, then the rcache, ocache and
    // geometry ports. Without an L2, its bypass
    // sends input k to memory port k % ports, round-robin among the inputs
    // of a port, so the ocache does not
    // share a port with the rcache and the geometry front end.
    // With an L2, the gfx caches join socket port 0 (ocache, rcache, then
    // the geometry port(s)), and the priority arbiter lets sockets win.
    // The arbiter serves output o from inputs o * kL2RowsP2 + row.
#if defined(VX_CFG_EXT_OM_ENABLE) || defined(VX_CFG_EXT_RASTER_ENABLE)
    constexpr uint32_t kL2Socks = VX_CFG_L2_DEMAND_REQS;
    constexpr uint32_t kL2Gfx = VX_CFG_EXT_OM_ENABLED + VX_CFG_EXT_RASTER_ENABLED + VX_CFG_EXT_GEOM_ENABLED * GEOM_MEM_PORTS;
    constexpr bool kL2Bypass = (VX_CFG_L2_ENABLED == 0);
    constexpr uint32_t kL2Rows = kL2Bypass ? (kL2Socks + kL2Gfx + kL2Socks - 1) / kL2Socks
                                           : 1 + kL2Gfx;
    constexpr uint32_t kL2RowsP2 = 1u << log2ceil(kL2Rows);
    // the arbiter input of L2 input k (a gfx port), or of L2-mode row
    auto l2arb_gfx = [&](uint32_t k, uint32_t row) -> uint32_t {
      return kL2Bypass ? (k % kL2Socks) * kL2RowsP2 + k / kL2Socks : row;
    };
    snprintf(sname, 100, "%s-l2arb", name.c_str());
    auto l2arb = MemArbiter::Create(sname, kL2Bypass ? ArbiterType::RoundRobin : ArbiterType::Priority,
                                    kL2RowsP2 * kL2Socks, kL2Socks);
    // sockets → row 0, each through its OM steer when the OM is built
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      for (uint32_t j = 0; j < VX_CFG_L1_MEM_PORTS; ++j) {
        uint32_t port = i * VX_CFG_L1_MEM_PORTS + j;
#ifdef VX_CFG_EXT_OM_ENABLE
        snprintf(sname, 100, "%s-om-steer%d", name.c_str(), port);
        OmSteer::Ptr steer;
        if constexpr (Socket::kMemPortsSteered) {
          // The steer sits at the socket's port, in the socket's domain,
          // ahead of the link to the L2. Created after the socket, it sees a
          // port's request in the cycle it leaves. It crosses into the uncore
          // on its registered outputs, and the registered L2 response crosses
          // back.
          {
            SimPlatform::DomainScope socket_scope(sockets_.at(i)->domain_id());
            steer = OmSteer::Create(sname);
          }
          sockets_.at(i)->mem_req_out.at(j)->bind(&steer->ReqIn);
          steer->RspOut.bind(sockets_.at(i)->mem_rsp_in.at(j));
          bind_l2_link(port, steer->ReqOut, l2arb->ReqIn.at(kL2RowsP2 * port + 0),
                       l2arb->RspOut.at(kL2RowsP2 * port + 0), steer->RspIn, true);
        } else {
          steer = OmSteer::Create(sname);
          bind_l2_link(port, *sockets_.at(i)->mem_req_out.at(j), steer->ReqIn,
                       steer->RspOut, *sockets_.at(i)->mem_rsp_in.at(j));
          steer->ReqOut.bind(&l2arb->ReqIn.at(kL2RowsP2 * port + 0));
          l2arb->RspOut.at(kL2RowsP2 * port + 0).bind(&steer->RspIn);
        }
        om_steers_.push_back(steer);
#else
        bind_l2_link(port, *sockets_.at(i)->mem_req_out.at(j), l2arb->ReqIn.at(kL2RowsP2 * port + 0),
                     l2arb->RspOut.at(kL2RowsP2 * port + 0), *sockets_.at(i)->mem_rsp_in.at(j));
#endif
      }
    }
    // A gfx cache's memory port reaches the L2 arbiter through the cluster
    // unit MMU under VM.
    auto bind_gfx_port = [&](uint32_t arb_idx, uint32_t cmmu_idx,
                             SimPortOut<MemReq>& req_src,
                             SimPortIn<MemRsp>& rsp_dst) {
    #ifdef SIMX_CLUSTER_UNIT_MMU
      req_src.bind(&gfx_mmu_->ReqIn.at(cmmu_idx));
      gfx_mmu_->RspOut.at(cmmu_idx).bind(&rsp_dst);
      gfx_mmu_->ReqOut.at(cmmu_idx).bind(&l2arb->ReqIn.at(arb_idx));
      l2arb->RspOut.at(arb_idx).bind(&gfx_mmu_->RspIn.at(cmmu_idx));
    #else
      __unused(cmmu_idx);
      req_src.bind(&l2arb->ReqIn.at(arb_idx));
      l2arb->RspOut.at(arb_idx).bind(&rsp_dst);
    #endif
    };
    // L2 arb outputs → l2cache (after all rows are bound).
    for (uint32_t i = 0; i < VX_CFG_L2_DEMAND_REQS; ++i) {
      l2arb->ReqOut.at(i).bind(l2cache_->core_req_in.at(i));
      l2cache_->core_rsp_out.at(i)->bind(&l2arb->RspIn.at(i));
    }
#elif VX_CFG_NOC_GROUP_SIZE != 0
    // SM groups: a group's socket ports reach its switch, and the switch
    // reaches the L2 over the group's uplink lanes.
    static_assert(ispow2(VX_CFG_NOC_UPLINK_PORTS), "NOC_UPLINK_PORTS must be a power of two");
    constexpr uint32_t kLanes = VX_CFG_NOC_UPLINK_PORTS;
    for (uint32_t g = 0; g < NOC_NUM_GROUPS; ++g) {
      snprintf(sname, 100, "%s-noc-switch%d", name.c_str(), g);
      auto sw = NocSwitch::Create(sname, NOC_GROUP_PORTS, kLanes, log2ceil(VX_CFG_L2_WORD_SIZE));
      for (uint32_t i = 0; i < VX_CFG_NOC_GROUP_SIZE; ++i) {
        auto &socket = sockets_.at(g * VX_CFG_NOC_GROUP_SIZE + i);
        for (uint32_t j = 0; j < VX_CFG_L1_MEM_PORTS; ++j) {
          uint32_t in = i * VX_CFG_L1_MEM_PORTS + j;
          socket->mem_req_out.at(j)->bind(&sw->ReqIn.at(in));
          socket->mem_rsp_in.at(j)->set_registered_ready(true);
          sw->RspOut.at(in).bind(socket->mem_rsp_in.at(j));
#ifdef VX_CFG_EXT_DXA_ENABLE
          if (j < VX_CFG_DXA_MEM_PORTS) {
            // The extra ports' RegMerge owns its own credits. Port zero
            // crosses on the socket arbiter's registered request instead.
            if (j == 0) {
              socket->mem_req_out.at(j)->set_boundary();
            }
            sw->RspOut.at(in).set_boundary();
          }
#endif
        }
      }
      for (uint32_t u = 0; u < kLanes; ++u) {
        uint32_t lane = g * kLanes + u;
        auto &input = *l2cache_->core_req_in.at(lane);
        input.set_registered_ready(true);
        bind_l2_link(lane, sw->ReqOut.at(u).out, input, *l2cache_->core_rsp_out.at(lane), sw->RspIn.at(u));
        sw->observe_delivery(u, input);
      }
    }
#else
    // No cluster-resident gfx caches: direct sockets → L2.
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      for (uint32_t j = 0; j < VX_CFG_L1_MEM_PORTS; ++j) {
        uint32_t port = i * VX_CFG_L1_MEM_PORTS + j;
        bind_l2_link(port, *sockets_.at(i)->mem_req_out.at(j), *l2cache_->core_req_in.at(port),
                     *l2cache_->core_rsp_out.at(port), *sockets_.at(i)->mem_rsp_in.at(j));
      }
    }
#endif // cluster-resident gfx caches

#ifdef VX_CFG_VM_ENABLE
    // Shared cluster L2 TLB. Every socket's L1 cache MMUs are clients, then
    // each socket's unit MMU; its misses export on the walker link the
    // processor binds at the device.
    uint32_t num_l1_tlb_clients = sockets_per_cluster * SOCKET_NUM_L1_MMUS;
  #ifdef SIMX_SOCKET_UNIT_MMU
    uint32_t num_unit_tlb_clients = sockets_per_cluster;
  #else
    uint32_t num_unit_tlb_clients = 0;
  #endif
  #ifdef SIMX_CLUSTER_UNIT_MMU
    uint32_t gfx_tlb_client = num_l1_tlb_clients + num_unit_tlb_clients;
    uint32_t num_tlb_clients = gfx_tlb_client + 1;
    const uint32_t num_cluster_mmus = 1;
  #else
    uint32_t num_tlb_clients = num_l1_tlb_clients + num_unit_tlb_clients;
    const uint32_t num_cluster_mmus = 0;
  #endif
    snprintf(sname, 100, "%s-l2tlb", name.c_str());
    l2tlb_ = L2Tlb::Create(sname, num_tlb_clients);

    // A socket's MMUs share a TLB bus arbiter, and the sockets (and the
    // cluster unit MMU) share the cluster's; each registers the request and
    // the response, and the cluster's is a wire with one port. A miss leaves
    // after its miss station's issue register and these stages, a fill after
    // the L2 TLB's response register (its rsp_q_ hop) and these stages.
    const uint32_t cluster_arb_stages = (sockets_per_cluster + num_cluster_mmus > 1) ? 1 : 0;
    const uint32_t socket_link_stages = 1 + cluster_arb_stages;

    // A socket MMU's miss/fill link crosses from the socket's execution
    // domain to the uncore. Both directions leave through a registered stage,
    // so each output is itself the boundary: credit-gated, adding no cycle.
    auto bind_tlb_link = [&](Socket::Ptr &socket, uint32_t mmu, uint32_t client) {
      socket->tlb_miss_out(mmu).bind(&l2tlb_->ReqIn.at(client), 1 + socket_link_stages);
      socket->tlb_miss_out(mmu).set_boundary();
      l2tlb_->RspOut.at(client).bind(&socket->tlb_fill_in(mmu), socket_link_stages);
      l2tlb_->RspOut.at(client).set_boundary();
    };
    for (uint32_t s = 0; s < sockets_per_cluster; ++s) {
      auto &socket = sockets_.at(s);
      for (uint32_t k = 0; k < SOCKET_NUM_L1_MMUS; ++k) {
        bind_tlb_link(socket, k, socket->l1_tlb_client() + k);
      }
    }
  #ifdef SIMX_SOCKET_UNIT_MMU
    for (uint32_t s = 0; s < sockets_per_cluster; ++s) {
      auto& socket = sockets_.at(s);
      bind_tlb_link(socket, SOCKET_UMMU_IDX, socket->unit_tlb_client());
    }
  #endif
  #ifdef SIMX_CLUSTER_UNIT_MMU
    // Cluster unit MMU: between the rcache / ocache memory ports and the L2,
    // so those caches are virtually tagged. Its TLB is the cluster TLB's last
    // client. Like the socket unit MMU, each response leaves through a
    // registered stage and a new miss is held a cycle before it allocates;
    // the ocache and the geometry front end write, so a flush token is
    // ordered behind their parks.
    snprintf(sname, 100, "%s-gfx_mmu", name.c_str());
    gfx_mmu_ = Mmu::Create(sname, CMMU_NUM_REQS, VX_CFG_CTLB_SIZE, gfx_tlb_client,
                           false, true,
                           (VX_CFG_EXT_OM_ENABLED || VX_CFG_EXT_GEOM_ENABLED) != 0, true);
    // Its tlb_bus joins at the cluster arbiter, past the socket's.
    gfx_mmu_->TlbMissOut.bind(&l2tlb_->ReqIn.at(gfx_tlb_client), 1 + cluster_arb_stages);
    l2tlb_->RspOut.at(gfx_tlb_client).bind(&gfx_mmu_->TlbFillIn, cluster_arb_stages);
  #endif

#endif

#ifdef VX_CFG_EXT_OM_ENABLE
    // ── Cluster-shared OM engine + ocache ───────────────────────────────
    snprintf(sname, 100, "%s-om-core", name.c_str());
    om_core_ = OmCore::Create(sname, simobject_);

    // ocache: write-through TLM Cache, config from VX_config.toml [ocache] section.
    snprintf(sname, 100, "%s-ocache", name.c_str());
    constexpr uint32_t kOcacheLineSize = VX_CFG_L2_WORD_SIZE;
    constexpr uint32_t kOcacheWordSize = 4;
    constexpr uint32_t kOcacheNumReqs  = VX_CFG_OCACHE_NUM_BANKS;
    constexpr uint32_t kOcacheMemPorts = 1;
    auto ocache = Cache::Create(sname, Cache::Config{
      false,                        // bypass
      VX_CFG_OCACHE_SIZE,                  // size
      log2ceil(kOcacheLineSize),    // L
      log2ceil(kOcacheLineSize),    // S (no sectoring)
      log2ceil(kOcacheWordSize),    // W
      VX_CFG_OCACHE_NUM_WAYS,              // ways
      log2ceil(VX_CFG_OCACHE_NUM_BANKS),   // B
      VX_CFG_XLEN,                         // address bits
      kOcacheNumReqs,               // request size
      kOcacheMemPorts,              // memory ports
      false,                        // write-back (write-through)
      false,                        // write response
      VX_CFG_OCACHE_MSHR_SIZE,             // mshr size
      2,                            // pipeline latency
      uint8_t(VX_CFG_L2_REPL_POLICY),      // replacement policy
      false,                        // is_llc (OCACHE is auxiliary, not LLC)
    });
    ocache_ = ocache;

#if VX_CFG_RASTER_EARLYZ_ENABLED
    // The raster engine's early-Z depth reads share the ocache's ports with the
    // OM: per port a round-robin arbiter, OM first, registered each way.
    snprintf(sname, 100, "%s-ocache-arb", name.c_str());
    ocache_arb_ = MemArbiter::Create(sname, ArbiterType::RoundRobin, 2 * kOcacheNumReqs, kOcacheNumReqs, 1, 1);
    for (uint32_t i = 0; i < kOcacheNumReqs; ++i) {
      om_core_->ocache_req_out.at(i).bind(&ocache_arb_->ReqIn.at(2 * i));
      ocache_arb_->RspOut.at(2 * i).bind(&om_core_->ocache_rsp_in.at(i));
      ocache_arb_->ReqOut.at(i).bind(ocache->core_req_in.at(i));
      ocache->core_rsp_out.at(i)->bind(&ocache_arb_->RspIn.at(i));
    }
#else
    // om_core ↔ ocache (per-port).
    for (uint32_t i = 0; i < kOcacheNumReqs; ++i) {
      om_core_->ocache_req_out.at(i).bind(ocache->core_req_in.at(i));
      ocache->core_rsp_out.at(i)->bind(&om_core_->ocache_rsp_in.at(i));
    }
#endif

    // ocache memory side → l2arb.
    constexpr uint32_t kOmRow = 1;
    static_assert(kOcacheMemPorts == 1, "one ocache L2 input");
    bind_gfx_port(l2arb_gfx(kL2Socks + VX_CFG_EXT_RASTER_ENABLED, kOmRow), CMMU_OCACHE_IDX,
                  *ocache->mem_req_out.at(0), *ocache->mem_rsp_in.at(0));

    // each trunk's steer → its OM ingress, and the steer's flush handshake
    for (uint32_t port = 0; port < om_steers_.size(); ++port) {
      auto &steer = om_steers_.at(port);
      steer->OmOut.bind(&om_core_->aperture_in.at(port));
      steer->FlushReqOut.bind(&om_core_->flush_req_in.at(port));
      om_core_->flush_ack_out.at(port).bind(&steer->FlushAckIn);
      if constexpr (Socket::kMemPortsSteered) {
        steer->OmOut.set_boundary();
        steer->FlushReqOut.set_boundary();
        om_core_->flush_ack_out.at(port).set_boundary();
      }
    }
#endif

#ifdef VX_CFG_EXT_RASTER_ENABLE
#ifdef VX_CFG_EXT_GEOM_ENABLE
    // ── Cluster's geometry front end, created before the raster engine. Its
    // record port is the engine's two-entry output buffer (VX_stream_fork
    // OUT_BUF=3): latency 1, a freed slot reusable the next cycle. Its busy
    // port reaches the engine with latency 0.
    snprintf(sname, 100, "%s-geom-core", name.c_str());
    geom_core_ = GeomCore::Create(sname, simobject_->id());
#endif
    // ── Cluster-shared RASTER engine + rcache ───────────────────────────
    snprintf(sname, 100, "%s-raster-core", name.c_str());
    raster_core_ = RasterCore::Create(sname, simobject_);
#ifdef VX_CFG_EXT_GEOM_ENABLE
    raster_core_->geom_rec_in.set_registered_ready(true);
    geom_core_->rec_out.bind(&raster_core_->geom_rec_in, 1);
    geom_core_->busy_out.bind(&raster_core_->geom_busy_in, 0);
#endif

    // rcache: read-only TLM Cache, config from VX_config.toml [rcache] section.
    snprintf(sname, 100, "%s-rcache", name.c_str());
    constexpr uint32_t kRcacheLineSize = VX_CFG_L2_WORD_SIZE;
    constexpr uint32_t kRcacheWordSize = 4;
    constexpr uint32_t kRcacheNumReqs  = VX_CFG_RCACHE_NUM_BANKS;
    constexpr uint32_t kRcacheMemPorts = 1;
    auto rcache = Cache::Create(sname, Cache::Config{
      false,                        // bypass
      VX_CFG_RCACHE_SIZE,                  // size
      log2ceil(kRcacheLineSize),    // L
      log2ceil(kRcacheLineSize),    // S (no sectoring)
      log2ceil(kRcacheWordSize),    // W
      VX_CFG_RCACHE_NUM_WAYS,              // ways
      log2ceil(VX_CFG_RCACHE_NUM_BANKS),   // B
      VX_CFG_XLEN,                         // address bits
      kRcacheNumReqs,               // request size
      kRcacheMemPorts,              // memory ports
      false,                        // write-back (read-only)
      false,                        // write response
      VX_CFG_RCACHE_MSHR_SIZE,             // mshr size
      2,                            // pipeline latency
      uint8_t(VX_CFG_L2_REPL_POLICY),      // replacement policy
      false,                        // is_llc (RCACHE is auxiliary, not LLC)
    });
    rcache_ = rcache;

    // raster_core ↔ rcache (per-port).
    for (uint32_t i = 0; i < kRcacheNumReqs; ++i) {
      raster_core_->rcache_req_out.at(i).bind(rcache->core_req_in.at(i));
      rcache->core_rsp_out.at(i)->bind(&raster_core_->rcache_rsp_in.at(i));
    }

#if VX_CFG_RASTER_EARLYZ_ENABLED
    // early-Z depth reads → the ocache arbiter's second input on each port,
    // through the read scheduler's output buffer and the engine's early-Z merge
    for (uint32_t i = 0; i < VX_CFG_OCACHE_NUM_BANKS; ++i) {
      raster_core_->earlyz_req_out.at(i).bind(&ocache_arb_->ReqIn.at(2 * i + 1), 2);
      ocache_arb_->RspOut.at(2 * i + 1).bind(&raster_core_->earlyz_rsp_in.at(i));
    }
    raster_core_->earlyz_wr_busy_out.bind(&om_core_->earlyz_wr_busy_in, 0);
#endif

    // rcache memory side → l2arb.
    constexpr uint32_t kRasterRow = 1 + VX_CFG_EXT_OM_ENABLED;
    static_assert(kRcacheMemPorts == 1, "one rcache L2 input");
    bind_gfx_port(l2arb_gfx(kL2Socks, kRasterRow), CMMU_RCACHE_IDX,
                  *rcache->mem_req_out.at(0), *rcache->mem_rsp_in.at(0));

#ifdef VX_CFG_EXT_GEOM_ENABLE
    // The geometry front end's line-wide port(s) → the L2 inputs after the
    // ocache's. Its record writes ask for a store response, which the L2
    // sends once the write is performed there (or, without an L2, the memory
    // once it has taken the write).
    for (uint32_t i = 0; i < GEOM_MEM_PORTS; ++i) {
      const uint32_t kGeomIn = l2arb_gfx(kL2Socks + VX_CFG_EXT_RASTER_ENABLED + VX_CFG_EXT_OM_ENABLED + i,
                                         kRasterRow + 1 + i);
#ifdef VX_DBG_GEOM_RCACHE_ACK
      // Known-bad control: the port goes through a write-through cache that
      // acknowledges a write when it sends it on (as the rcache would), not
      // when the L2 has it.
      if (i == 0) {
        snprintf(sname, 100, "%s-geom-wcache", name.c_str());
        geom_wcache_ = Cache::Create(sname, Cache::Config{
                                                false,
                                                VX_CFG_RCACHE_SIZE,
                                                log2ceil(kRcacheLineSize),
                                                log2ceil(kRcacheLineSize),
                                                log2ceil(kRcacheLineSize),
                                                VX_CFG_RCACHE_NUM_WAYS,
                                                0,
                                                VX_CFG_XLEN,
                                                1,
                                                1,
                                                false, // write-through
                                                true,  // write response: acknowledged at this cache
                                                VX_CFG_RCACHE_MSHR_SIZE,
                                                2,
                                                uint8_t(VX_CFG_L2_REPL_POLICY),
                                                false,
                                            });
        geom_core_->mem_req_out.at(0).bind(geom_wcache_->core_req_in.at(0));
        geom_wcache_->core_rsp_out.at(0)->bind(&geom_core_->mem_rsp_in.at(0));
        bind_gfx_port(kGeomIn, CMMU_GEOM_IDX, *geom_wcache_->mem_req_out.at(0), *geom_wcache_->mem_rsp_in.at(0));
        continue;
    }
#endif
    bind_gfx_port(kGeomIn, CMMU_GEOM_IDX + i, geom_core_->mem_req_out.at(i), geom_core_->mem_rsp_in.at(i));
    }
#endif

#endif

  }

  void reset() {
    for (auto& gbar : gbarriers_) {
      gbar.reset();
    }
    gbar_fwd_next_ = 0;
    // Sockets are SimObjects; reset by SimPlatform.
  }

  bool running() const {
    for (auto& socket : sockets_) {
      if (socket->running())
        return true;
    }
  #ifdef VX_CFG_EXT_OM_ENABLE
    // Fragments the merger holds between memory accesses are no channel packet.
    if (om_core_->holds_work()) {
      return true;
    }
  #endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    // A draw's fragment warps not yet launched are no channel packet either.
    if (raster_core_->running()) {
      return true;
    }
#endif
#ifdef VX_CFG_VM_ENABLE
    // A parked fill holds no channel packet while it waits, so completion
    // must ask the TLB directly. (The device walker is the processor's.)
    if (l2tlb_->busy()) {
      return true;
    }
#endif
#ifdef SIMX_CLUSTER_UNIT_MMU
    if (!gfx_mmu_->empty()) {
      return true;
    }
#endif
    return false;
  }

  int get_exitcode() const {
    int exitcode = 0;
    for (auto& socket : sockets_) {
      exitcode |= socket->get_exitcode();
    }
    return exitcode;
  }

  void global_barrier_arrive(uint32_t bar_id, uint32_t count, uint32_t core_id) {
    auto bar_index = bar_id % gbarriers_.size();
    auto& gbar = gbarriers_.at(bar_index);

    uint32_t cores_per_cluster = sockets_.size() * cores_per_socket_;
    uint32_t local_core_id = core_id % cores_per_cluster;

    // set core arrival bit
    gbar.mask.set(local_core_id);

    DT(4, "*** Global barrier arrive: cluster #" << simobject_->id() << ", core #" << core_id << " at barrier #" << bar_id << ", arrived=" << gbar.mask.count());

    // Up to the device unit: the socket arbiter's output buffer, then the
    // cluster arbiter (one arrival per cycle) and its output buffer. A
    // single-core device has no global-barrier path.
    uint32_t lag = 0;
    if constexpr (VX_CFG_NUM_CLUSTERS * VX_CFG_NUM_CORES > 1) {
      uint64_t now = SimPlatform::instance().cycles();
      uint64_t out = std::max(now + kSocketArbLag, gbar_fwd_next_);
      gbar_fwd_next_ = out + 1;
      lag = out + kClusterArbLag - now;
    }
    if constexpr (VX_CFG_NUM_CLUSTERS > 1) {
      // the device arbiter's output buffer
      simobject_->gbar_fwd_out.send({bar_id, count, core_id}, lag + 1);
    } else if (gbar.mask.count() == (size_t)count) {
      // With one cluster the device arbiter is a wire. The unit registers its
      // release, which then crosses the cluster's and the socket's response
      // forks.
      this->global_barrier_resume(bar_id, lag + 1 + kClusterArbLag + kSocketArbLag);
    }
  }

  // The device unit's release crosses the cluster's and the socket's response
  // forks on its way down.
  void global_barrier_fwd_resume(uint32_t bar_id) {
    this->global_barrier_resume(bar_id, 1 + kClusterArbLag + kSocketArbLag);
  }

  // Resume the cores of this cluster that arrived, then clear the barrier.
  void global_barrier_resume(uint32_t bar_id, uint32_t delay) {
    auto& gbar = gbarriers_.at(bar_id % gbarriers_.size());
    for (uint32_t s = 0; s < sockets_.size(); ++s) {
      for (uint32_t c = 0; c < cores_per_socket_; ++c) {
        uint32_t i = s * cores_per_socket_ + c;
        if (gbar.mask.test(i)) {
          simobject_->gbar_resume_out.at(i).send({bar_id}, delay);
        }
      }
    }
    gbar.mask.reset();
  }

  Cluster::PerfStats perf_stats() const {
    Cluster::PerfStats perf_stats;
    perf_stats.l2cache = l2cache_->perf_stats();
#ifdef VX_CFG_EXT_RASTER_ENABLE
    perf_stats.raster = raster_core_->perf_stats();
    perf_stats.rcache = rcache_->perf_stats();
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
    perf_stats.om     = om_core_->perf_stats();
    perf_stats.ocache = ocache_->perf_stats();
#endif
#if defined(VX_CFG_EXT_TEX_ENABLE) || defined(VX_CFG_EXT_RTU_ENABLE)
    // Socket-resident units (TEX/RTU) aggregate across sockets.
    for (auto& socket : sockets_) {
      auto socket_perf = socket->perf_stats();
#ifdef VX_CFG_EXT_TEX_ENABLE
      perf_stats.tex    += socket_perf.tex;
      perf_stats.tcache += socket_perf.tcache;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
      perf_stats.rtu     += socket_perf.rtu;
      perf_stats.rtcache += socket_perf.rtcache;
#endif
    }
#endif
#ifdef VX_CFG_VM_ENABLE
    perf_stats.l2tlb = l2tlb_->perf_stats();
#endif
    return perf_stats;
  }

#ifdef VX_CFG_VM_ENABLE
  void set_mmu_satp(uint64_t value) {
    // Single DCR source of truth: fan the device-programmed satp to every
    // socket's MMUs. Mirrors the RTL, where the L1 TLBs source satp from
    // the DCR broadcast (not the per-core CSR); the device walker receives
    // its copy from the processor directly.
    for (auto &socket : sockets_) {
      socket->set_satp(value);
    }
  #ifdef SIMX_CLUSTER_UNIT_MMU
    // The rcache and ocache are virtually tagged: a satp commit flushes the
    // cluster unit TLB and invalidates them. The ocache writes through, and a
    // commit falls between launches, so it holds no write to drain first.
    gfx_mmu_->set_satp(value);
  #ifdef VX_CFG_EXT_RASTER_ENABLE
    rcache_->invalidate();
  #endif
  #ifdef VX_CFG_EXT_OM_ENABLE
    ocache_->invalidate();
  #endif
  #endif
  }

  SimPortOut<TlbReq>& ptw_req_out() {
    return l2tlb_->PtwReqOut;
  }

  SimPortIn<TlbRsp>& ptw_rsp_in() {
    return l2tlb_->PtwRspIn;
  }

  SimPortIn<MemReq>& ptw_mem_req_in() {
    return *l2cache_->core_req_in.at(VX_CFG_L2_PTW_IDX);
  }

  SimPortOut<MemRsp>& ptw_mem_rsp_out() {
    return *l2cache_->core_rsp_out.at(VX_CFG_L2_PTW_IDX);
  }
#endif

  int dcr_write(uint32_t addr, uint32_t value) {
#ifdef VX_CFG_EXT_OM_ENABLE
    if (addr >= VX_DCR_OM_STATE_BEGIN && addr < VX_DCR_OM_STATE_END) {
#ifdef VX_CFG_EXT_RASTER_ENABLE
      // The depth buffer is shared with the raster early-Z stage; let it snoop
      // the depth config (zbuf addr/pitch, func, early-Z gate).
      raster_core_->om_dcr_snoop(addr, value);
#endif
      return om_core_->dcr_write(addr, value);
    }
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    // RASTER_FRAG_* (fragment-shader dispatch descriptor): capture the
    // entry/param halves and latch the assembled 64-bit values into RasterCore
    // (descriptor only — the frame is armed by the delegated launch's
    // frame_kick, not by these writes). Do NOT forward these to dcr_write —
    // that path calls reset_load_state(), which is undesirable for a
    // descriptor that only names the FS to launch.
    if (addr == VX_DCR_RASTER_FRAG_ENTRY_LO) {
      frag_entry_ = (frag_entry_ & ~uint64_t(0xffffffff)) | value;
      return 0;
    }
    if (addr == VX_DCR_RASTER_FRAG_ENTRY_HI) {
      frag_entry_ = (frag_entry_ & uint64_t(0xffffffff)) | (uint64_t(value) << 32);
      return 0;
    }
    if (addr == VX_DCR_RASTER_FRAG_PARAM_LO) {
      frag_param_ = (frag_param_ & ~uint64_t(0xffffffff)) | value;
      return 0;
    }
    if (addr == VX_DCR_RASTER_FRAG_PARAM_HI) {
      frag_param_ = (frag_param_ & uint64_t(0xffffffff)) | (uint64_t(value) << 32);
      raster_core_->set_frag_descriptor(frag_entry_, frag_param_);
      return 0;
    }
    if (addr >= VX_DCR_RASTER_STATE_BEGIN && addr < VX_DCR_RASTER_STATE_END) {
#ifdef VX_CFG_EXT_GEOM_ENABLE
      // The geometry front end mirrors the draw's samples and scissor.
      geom_core_->dcr_write(addr, value);
#endif
      return raster_core_->dcr_write(addr, value);
    }
#ifdef VX_CFG_EXT_GEOM_ENABLE
    if (addr >= VX_DCR_GEOM_STATE_BEGIN && addr < VX_DCR_GEOM_STATE_END) {
      geom_core_->dcr_write(addr, value);
      raster_core_->geom_dcr_write(addr, value);
      return 0;
    }
#endif
#endif
    for (auto& socket : sockets_) {
      int ret = socket->dcr_write(addr, value);
      if (ret != 0)
        return ret;
    }
    return 0;
  }

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
#ifdef VX_CFG_EXT_OM_ENABLE
    if (addr == VX_DCR_OM_OCC_COUNT) {
      if (tag == simobject_->id()) {
        *value = om_core_->occ_count();
      }
      return 0;
    }
#endif
    for (auto& socket : sockets_) {
      int ret = socket->dcr_read(addr, tag, value);
      if (ret != 0)
        return ret;
    }
    return 0;
  }

  void dcache_flush_begin(uint32_t fence_op) {
    for (auto& socket : sockets_) {
      socket->dcache_flush_begin(fence_op);
    }
  }

  bool dcache_flush_done() const {
    for (auto& socket : sockets_) {
      if (!socket->dcache_flush_done()) return false;
    }
    return true;
  }

  void icache_flush_begin() {
    for (auto& socket : sockets_) {
      socket->icache_flush_begin();
    }
  }

  bool icache_flush_done() const {
    for (auto& socket : sockets_) {
      if (!socket->icache_flush_done()) return false;
    }
    return true;
  }

#ifdef VX_CFG_EXT_TEX_ENABLE
  void tcache_flush_begin() {
    for (auto& socket : sockets_) {
      socket->tcache_flush_begin();
    }
  }
  bool tcache_flush_done() const {
    for (auto& socket : sockets_) {
      if (!socket->tcache_flush_done()) return false;
    }
    return true;
  }
#endif

#ifdef VX_CFG_EXT_RASTER_ENABLE
  void rcache_flush_begin() { rcache_->flush_begin(); }
  bool rcache_flush_done() const { return rcache_->flush_done(); }
#endif

#ifdef VX_CFG_EXT_OM_ENABLE
  void ocache_flush_begin() { ocache_->flush_begin(); }
  bool ocache_flush_done() const { return ocache_->flush_done(); }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
  void rtcache_flush_begin() {
    for (auto& socket : sockets_) {
      socket->rtcache_flush_begin();
    }
  }
  bool rtcache_flush_done() const {
    for (auto& socket : sockets_) {
      if (!socket->rtcache_flush_done()) return false;
    }
    return true;
  }
#endif

  void l2_flush_begin(uint32_t fence_op) {
    l2cache_->flush_begin(fence_op);
  }

  SimPortIn<MemReq>& cp_mem_req_in() {
    return *l2cache_->core_req_in.at(L2_CP_IDX);
  }

  SimPortOut<MemRsp>& cp_mem_rsp_out() {
    return *l2cache_->core_rsp_out.at(L2_CP_IDX);
  }

  bool l2_flush_done() const {
    return l2cache_->flush_done();
  }

  Core* get_core(uint32_t idx) const {
    uint32_t sockets_per_cluster = sockets_.size();
    if (idx >= sockets_per_cluster * cores_per_socket_) return nullptr;
    uint32_t s = idx / cores_per_socket_;
    uint32_t c = idx % cores_per_socket_;
    return sockets_.at(s)->core(c).get();
  }

#ifdef VX_CFG_EXT_RASTER_ENABLE
  RasterCore::Ptr& raster_core() { return raster_core_; }
#endif
#ifdef VX_CFG_EXT_GEOM_ENABLE
  GeomCore::Ptr &geom_core() { return geom_core_; }
#endif

private:
  Cluster*                    simobject_;
  std::vector<Socket::Ptr>    sockets_;
  std::vector<core_barrier_t> gbarriers_;
  uint64_t gbar_fwd_next_ = 0;  // next free cycle at the cluster's gbar arbiter
  Cache::Ptr                  l2cache_;
  uint32_t                    cores_per_socket_;
#ifdef VX_CFG_VM_ENABLE
  L2Tlb::Ptr                  l2tlb_;
#ifdef SIMX_CLUSTER_UNIT_MMU
  Mmu::Ptr                    gfx_mmu_;
#endif
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
  OmCore::Ptr                 om_core_;
  std::vector<OmSteer::Ptr> om_steers_;
  Cache::Ptr                  ocache_;
#if VX_CFG_RASTER_EARLYZ_ENABLED
  MemArbiter::Ptr ocache_arb_;
#endif
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
  RasterCore::Ptr             raster_core_;
  Cache::Ptr rcache_;
#ifdef VX_CFG_EXT_GEOM_ENABLE
  GeomCore::Ptr geom_core_;
#endif
#ifdef VX_DBG_GEOM_RCACHE_ACK
  Cache::Ptr geom_wcache_;
#endif
  // RASTER_FRAG_* descriptor halves, assembled across the 4 DCR writes.
  uint64_t                    frag_entry_ = 0;
  uint64_t                    frag_param_ = 0;
#endif
};

///////////////////////////////////////////////////////////////////////////////

Cluster::Cluster(const SimContext& ctx,
                 const char* name,
                 uint32_t cluster_id,
                 ProcessorImpl* processor)
  : SimObject(ctx, name)
  , mem_req_out(VX_CFG_L2_MEM_PORTS)
  , mem_rsp_in(VX_CFG_L2_MEM_PORTS)
  , gbar_arrive_in(this)
  , gbar_resume_out(NUM_SOCKETS * VX_CFG_SOCKET_SIZE, this)
  , gbar_fwd_out(this)
  , gbar_fwd_resume_in(this)
  , cluster_id_(cluster_id)
  , processor_(processor)
  , impl_(new Impl(this))
{
  gbar_arrive_in.bind(this, &Cluster::on_gbar_arrive);
  gbar_fwd_resume_in.bind(this, &Cluster::on_gbar_fwd_resume);
}

Cluster::~Cluster() {
  delete impl_;
}

void Cluster::on_reset() {
  impl_->reset();
}

bool Cluster::running() const {
  return impl_->running();
}

int Cluster::get_exitcode() const {
  return impl_->get_exitcode();
}

void Cluster::on_gbar_arrive(const GbarArrive& msg) {
  impl_->global_barrier_arrive(msg.bar_id, msg.count, msg.core_id);
}

void Cluster::on_gbar_fwd_resume(const GbarResume& msg) {
  impl_->global_barrier_fwd_resume(msg.bar_id);
}

Cluster::PerfStats Cluster::perf_stats() const {
  return impl_->perf_stats();
}

#ifdef VX_CFG_VM_ENABLE
void Cluster::set_mmu_satp(uint64_t value) {
  impl_->set_mmu_satp(value);
}

SimPortOut<TlbReq>& Cluster::ptw_req_out() {
  return impl_->ptw_req_out();
}

SimPortIn<TlbRsp>& Cluster::ptw_rsp_in() {
  return impl_->ptw_rsp_in();
}

SimPortIn<MemReq>& Cluster::ptw_mem_req_in() {
  return impl_->ptw_mem_req_in();
}

SimPortOut<MemRsp>& Cluster::ptw_mem_rsp_out() {
  return impl_->ptw_mem_rsp_out();
}
#endif

int Cluster::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Cluster::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}

Core* Cluster::get_core(uint32_t idx) const {
  return impl_->get_core(idx);
}

void Cluster::dcache_flush_begin(uint32_t fence_op) {
  impl_->dcache_flush_begin(fence_op);
}

bool Cluster::dcache_flush_done() const {
  return impl_->dcache_flush_done();
}

void Cluster::icache_flush_begin() {
  impl_->icache_flush_begin();
}

bool Cluster::icache_flush_done() const {
  return impl_->icache_flush_done();
}

#ifdef VX_CFG_EXT_TEX_ENABLE
void Cluster::tcache_flush_begin() { impl_->tcache_flush_begin(); }
bool Cluster::tcache_flush_done() const { return impl_->tcache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_RASTER_ENABLE
void Cluster::rcache_flush_begin() { impl_->rcache_flush_begin(); }
bool Cluster::rcache_flush_done() const { return impl_->rcache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_OM_ENABLE
void Cluster::ocache_flush_begin() { impl_->ocache_flush_begin(); }
bool Cluster::ocache_flush_done() const { return impl_->ocache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
void Cluster::rtcache_flush_begin() { impl_->rtcache_flush_begin(); }
bool Cluster::rtcache_flush_done() const { return impl_->rtcache_flush_done(); }
#endif

void Cluster::l2_flush_begin(uint32_t fence_op) {
  impl_->l2_flush_begin(fence_op);
}

SimPortIn<MemReq>& Cluster::cp_mem_req_in() {
  return impl_->cp_mem_req_in();
}

SimPortOut<MemRsp>& Cluster::cp_mem_rsp_out() {
  return impl_->cp_mem_rsp_out();
}

bool Cluster::l2_flush_done() const {
  return impl_->l2_flush_done();
}

#ifdef VX_CFG_EXT_RASTER_ENABLE
RasterCore::Ptr& Cluster::raster_core() {
  return impl_->raster_core();
}
#endif

#ifdef VX_CFG_EXT_GEOM_ENABLE
GeomCore::Ptr &Cluster::geom_core() {
  return impl_->geom_core();
}
#endif
