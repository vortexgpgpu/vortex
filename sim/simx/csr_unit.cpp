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

#include "csr_unit.h"
#include <iostream>
#include <iomanip>
#include <assert.h>
#include <util.h>
#include "debug.h"
#include "core.h"
#include "scheduler.h"
#include "socket.h"
#include "cluster.h"
#include "processor_impl.h"
#include "processor_impl.h"
#include "local_mem.h"
#include "mem_coalescer.h"
#ifdef VX_CFG_EXT_TCU_ENABLE
#include "tcu_unit.h"
#endif
#include "constants.h"
#include "VX_types.h"
#ifdef VX_CFG_EXT_TCU_ENABLE
#include "tcu_unit.h"
#endif

using namespace vortex;

#ifdef VX_CFG_XLEN_64
  #define CSR_READ_64(addr, value) \
    case addr: return value
#else
  #define CSR_READ_64(addr, value) \
    case addr : return (uint32_t)value; \
    case (addr + (VX_CSR_MPM_BASE_H-VX_CSR_MPM_BASE)) : return ((value >> 32) & 0xFFFFFFFF)
#endif

Word CsrUnit::get_csr(uint32_t addr, uint32_t wid, uint32_t tid) {
  auto& sched     = core_->scheduler();
  auto& warp      = sched.warp(wid);
  auto core_perf  = core_->perf_stats();
  switch (addr) {
  case VX_CSR_PMPCFG0:
  case VX_CSR_PMPADDR0:
  case VX_CSR_MISA:
  case VX_CSR_MEDELEG:
  case VX_CSR_MIDELEG:
  case VX_CSR_MIE:
  case VX_CSR_MNSTATUS:
    return 0;

  // Per-warp machine-mode trap CSRs (see warp_t).
  case VX_CSR_MSTATUS: return warp.mstatus;
  case VX_CSR_MTVEC:   return warp.mtvec;
  case VX_CSR_MEPC:    return warp.mepc;
  case VX_CSR_MCAUSE:  return warp.mcause;
  case VX_CSR_MTVAL:   return warp.mtval;
  case VX_CSR_SATP:
#ifdef VX_CFG_VM_ENABLE
    return (Word)satp_;
#else
    return 0;
#endif

  case VX_CSR_FFLAGS: return warp.fcsr & 0x1F;
  case VX_CSR_FRM:    return (warp.fcsr >> 5);
  case VX_CSR_FCSR:   return warp.fcsr;

  case VX_CSR_MHARTID:    return (core_->id() * VX_CFG_NUM_WARPS + wid) * VX_CFG_NUM_THREADS + tid;
  case VX_CSR_THREAD_ID:  return tid;
  case VX_CSR_WARP_ID:    return wid;
  case VX_CSR_CORE_ID:    return core_->id();
  case VX_CSR_ACTIVE_THREADS:return warp.tmask.to_ulong();
  case VX_CSR_ACTIVE_WARPS:return sched.active_warps().to_ulong();
  case VX_CSR_NUM_THREADS:return VX_CFG_NUM_THREADS;
  case VX_CSR_NUM_WARPS:  return VX_CFG_NUM_WARPS;
  case VX_CSR_NUM_CORES:  return uint32_t(VX_CFG_NUM_CORES) * VX_CFG_NUM_CLUSTERS;
  case VX_CSR_LOCAL_MEM_BASE: return VX_MEM_LMEM_BASE_ADDR;
  case VX_CSR_NUM_BARRIERS: return VX_CFG_NUM_BARRIERS;
  case VX_CSR_MSCRATCH:   return warp.mscratch;

  case VX_CSR_CTA_ID:       return warp.cta_csrs.cta_id;
  case VX_CSR_CTA_RANK:     return warp.cta_csrs.cta_rank;
  case VX_CSR_CTA_SIZE:     return warp.cta_csrs.cta_size;
  case VX_CSR_CTA_THREAD_ID_X:
  case VX_CSR_CTA_THREAD_ID_Y:
  case VX_CSR_CTA_THREAD_ID_Z: {
    auto& cta = warp.cta_csrs;
    uint32_t x = cta.thread_idx[0] + tid;
    uint32_t y = cta.thread_idx[1] + x / cta.block_dim[0];
    uint32_t z = cta.thread_idx[2] + y / cta.block_dim[1];
    x %= cta.block_dim[0];
    y %= cta.block_dim[1];
    if (addr == VX_CSR_CTA_THREAD_ID_X) return x;
    if (addr == VX_CSR_CTA_THREAD_ID_Y) return y;
    return z;
  }
  case VX_CSR_CTA_BLOCK_ID_X:  return warp.cta_csrs.block_idx[0];
  case VX_CSR_CTA_BLOCK_ID_Y:  return warp.cta_csrs.block_idx[1];
  case VX_CSR_CTA_BLOCK_ID_Z:  return warp.cta_csrs.block_idx[2];
  case VX_CSR_CTA_BLOCK_DIM_X: return warp.cta_csrs.block_dim[0];
  case VX_CSR_CTA_BLOCK_DIM_Y: return warp.cta_csrs.block_dim[1];
  case VX_CSR_CTA_BLOCK_DIM_Z: return warp.cta_csrs.block_dim[2];
  case VX_CSR_CTA_GRID_DIM_X:  return warp.cta_csrs.grid_dim[0];
  case VX_CSR_CTA_GRID_DIM_Y:  return warp.cta_csrs.grid_dim[1];
  case VX_CSR_CTA_GRID_DIM_Z:  return warp.cta_csrs.grid_dim[2];
  case VX_CSR_CTA_ENTRY:       return warp.cta_csrs.entry;
  case VX_CSR_CTA_LMEM_ADDR:   return warp.cta_csrs.lmem_addr;
  case VX_CSR_CTA_CLUSTER_SIZE: return warp.cta_csrs.cluster_size;

  CSR_READ_64(VX_CSR_MCYCLE, core_perf.cycles);
  CSR_READ_64(VX_CSR_MINSTRET, core_perf.instrs);
  default:
    if ((addr >= VX_CSR_MPM_BASE && addr < (VX_CSR_MPM_BASE + 32))
     || (addr >= VX_CSR_MPM_BASE_H && addr < (VX_CSR_MPM_BASE_H + 32))) {
      // user-defined MPM CSRs
      auto proc_perf = core_->socket()->cluster()->processor()->perf_stats();
      auto perf_class = core_->mpm_class();
      switch (perf_class) {
      case VX_DCR_MPM_CLASS_BASE:
        break;
      case VX_DCR_MPM_CLASS_CORE: {
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_SCHED_IDLE, core_perf.sched_idle);
        CSR_READ_64(VX_CSR_MPM_ACTIVE_WARPS, core_perf.active_warps);
        CSR_READ_64(VX_CSR_MPM_STALLED_WARPS, core_perf.stalled_warps);
        CSR_READ_64(VX_CSR_MPM_ISSUED_WARPS, core_perf.issued_warps);
        CSR_READ_64(VX_CSR_MPM_ISSUED_THREADS, core_perf.issued_threads);
        CSR_READ_64(VX_CSR_MPM_STALL_FETCH, core_perf.fetch_stalls);
        CSR_READ_64(VX_CSR_MPM_STALL_IBUF, core_perf.ibuf_stalls);
        CSR_READ_64(VX_CSR_MPM_STALL_SCRB, core_perf.scrb_stalls);
        CSR_READ_64(VX_CSR_MPM_STALL_OPDS, core_perf.opds_stalls);
        CSR_READ_64(VX_CSR_MPM_STALL_ALU, core_perf.alu_stalls);
        CSR_READ_64(VX_CSR_MPM_STALL_FPU, core_perf.fpu_stalls);
        CSR_READ_64(VX_CSR_MPM_STALL_LSU, core_perf.lsu_stalls);
        CSR_READ_64(VX_CSR_MPM_STALL_SFU, core_perf.sfu_stalls);
      #ifdef VX_CFG_EXT_TCU_ENABLE
        CSR_READ_64(VX_CSR_MPM_STALL_TCU, core_perf.tcu_stalls);
      #endif
        CSR_READ_64(VX_CSR_MPM_BRANCHES, core_perf.branches);
        CSR_READ_64(VX_CSR_MPM_DIVERGENCE, core_perf.divergence);
        CSR_READ_64(VX_CSR_MPM_INSTR_ALU, core_perf.alu_instrs);
        CSR_READ_64(VX_CSR_MPM_INSTR_FPU, core_perf.fpu_instrs);
        CSR_READ_64(VX_CSR_MPM_INSTR_LSU, core_perf.lsu_instrs);
        CSR_READ_64(VX_CSR_MPM_INSTR_SFU, core_perf.sfu_instrs);
      #ifdef VX_CFG_EXT_TCU_ENABLE
        CSR_READ_64(VX_CSR_MPM_INSTR_TCU, core_perf.tcu_instrs);
      #endif
        CSR_READ_64(VX_CSR_MPM_IFETCHES, core_perf.ifetches);
        CSR_READ_64(VX_CSR_MPM_IFETCH_LT, core_perf.ifetch_latency);
        CSR_READ_64(VX_CSR_MPM_LOADS, core_perf.loads);
        CSR_READ_64(VX_CSR_MPM_STORES, core_perf.stores);
        CSR_READ_64(VX_CSR_MPM_STACK_STORES, core_perf.stack_stores);
        CSR_READ_64(VX_CSR_MPM_LOAD_LT, core_perf.load_latency);
        }
      } break;
      case VX_DCR_MPM_CLASS_ICACHE: {
        auto socket_perf = core_->socket()->perf_stats();
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_ICACHE_READS, socket_perf.icache.reads);
        CSR_READ_64(VX_CSR_MPM_ICACHE_MISS_R, socket_perf.icache.read_misses);
        CSR_READ_64(VX_CSR_MPM_ICACHE_MSHR_ST, socket_perf.icache.mshr_stalls);
        }
      } break;
      case VX_DCR_MPM_CLASS_DCACHE: {
        auto socket_perf = core_->socket()->perf_stats();
        const uint32_t local_socket = core_->socket()->id() % NUM_SOCKETS;
        // The DTCU's dcache slot follows the core slots; without a socket DTCU it reads 0.
#ifdef VX_CFG_EXT_DTCU_SOCKET_ENABLE
        const uint32_t dtcu_slot = VX_CFG_SOCKET_SIZE;
#else
        const uint32_t dtcu_slot = Cache::kMaxReqRows;
#endif
        const auto dtcu_rq = [&](const uint64_t (&v)[Cache::kMaxReqRows]) -> uint64_t {
          return (dtcu_slot < Cache::kMaxReqRows) ? v[dtcu_slot] : 0;
        };
        const auto l2xbar_lane = [&](uint32_t port) -> ArbPortStats {
          if (port >= VX_CFG_L1_MEM_PORTS)
            return ArbPortStats{};
          const auto cluster_perf = core_->socket()->cluster()->perf_stats();
          const uint32_t lane = local_socket * VX_CFG_L1_MEM_PORTS + port;
          return (lane < cluster_perf.l2xbar_lane.size()) ? cluster_perf.l2xbar_lane[lane] : ArbPortStats{};
        };
        const auto dtcu_sock_arb = [&]() -> ArbPortStats {
          const auto cluster_perf = core_->socket()->cluster()->perf_stats();
          return (local_socket < cluster_perf.dtcu_sock_arb.size()) ? cluster_perf.dtcu_sock_arb[local_socket] : ArbPortStats{};
        };
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_DCACHE_READS, socket_perf.dcache.reads);
        CSR_READ_64(VX_CSR_MPM_DCACHE_WRITES, socket_perf.dcache.writes);
        CSR_READ_64(VX_CSR_MPM_DCACHE_MISS_R, socket_perf.dcache.read_misses);
        CSR_READ_64(VX_CSR_MPM_DCACHE_MISS_W, socket_perf.dcache.write_misses);
        CSR_READ_64(VX_CSR_MPM_DCACHE_EVICTS, socket_perf.dcache.evictions);
        CSR_READ_64(VX_CSR_MPM_DCACHE_BANK_ST, socket_perf.dcache.bank_stalls);
        CSR_READ_64(VX_CSR_MPM_DCACHE_MSHR_ST, socket_perf.dcache.mshr_stalls);
        // Contention counters (RFC 261019c). The L2 crossbar lanes and the socket-engine
        // funnel are cluster objects, exported here per socket.
        CSR_READ_64(VX_CSR_MPM_DCACHE_ARB_GRANT_CORE, socket_perf.dcache_arb.core.grants);
        CSR_READ_64(VX_CSR_MPM_DCACHE_ARB_GRANT_DTCU, socket_perf.dcache_arb.dtcu.grants);
        CSR_READ_64(VX_CSR_MPM_DCACHE_ARB_LOST_CORE, socket_perf.dcache_arb.core.lost_sent);
        CSR_READ_64(VX_CSR_MPM_DCACHE_ARB_LOST_DTCU, socket_perf.dcache_arb.dtcu.lost_sent);
        CSR_READ_64(VX_CSR_MPM_DCACHE_ARB_BLOCK_CORE, socket_perf.dcache_arb.core.blocked());
        CSR_READ_64(VX_CSR_MPM_DCACHE_ARB_BLOCK_DTCU, socket_perf.dcache_arb.dtcu.blocked());
        CSR_READ_64(VX_CSR_MPM_DCACHE_L2XBAR_GRANT_P0, l2xbar_lane(0).grants);
        CSR_READ_64(VX_CSR_MPM_DCACHE_L2XBAR_GRANT_P1, l2xbar_lane(1).grants);
        CSR_READ_64(VX_CSR_MPM_DCACHE_L2XBAR_LOST_P0, l2xbar_lane(0).lost_sent);
        CSR_READ_64(VX_CSR_MPM_DCACHE_L2XBAR_LOST_P1, l2xbar_lane(1).lost_sent);
        CSR_READ_64(VX_CSR_MPM_DCACHE_L2XBAR_FULL_P0, l2xbar_lane(0).blocked());
        CSR_READ_64(VX_CSR_MPM_DCACHE_L2XBAR_FULL_P1, l2xbar_lane(1).blocked());
        CSR_READ_64(VX_CSR_MPM_DCACHE_DSARB_GRANT, dtcu_sock_arb().grants);
        CSR_READ_64(VX_CSR_MPM_DCACHE_DSARB_LOST, dtcu_sock_arb().lost_sent);
        CSR_READ_64(VX_CSR_MPM_DCACHE_DSARB_BLOCK, dtcu_sock_arb().blocked());
        CSR_READ_64(VX_CSR_MPM_DCACHE_DTCU_READS, dtcu_rq(socket_perf.dcache_rq.reads));
        CSR_READ_64(VX_CSR_MPM_DCACHE_DTCU_WRITES, dtcu_rq(socket_perf.dcache_rq.writes));
        CSR_READ_64(VX_CSR_MPM_DCACHE_DTCU_MISS_R, dtcu_rq(socket_perf.dcache_rq.miss_r));
        CSR_READ_64(VX_CSR_MPM_DCACHE_DTCU_MISS_W, dtcu_rq(socket_perf.dcache_rq.miss_w));
        }
      } break;
      case VX_DCR_MPM_CLASS_L2CACHE: {
        auto cluster_perf = core_->socket()->cluster()->perf_stats();
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_L2CACHE_READS, cluster_perf.l2cache.reads);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_WRITES, cluster_perf.l2cache.writes);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_MISS_R, cluster_perf.l2cache.read_misses);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_MISS_W, cluster_perf.l2cache.write_misses);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_EVICTS, cluster_perf.l2cache.evictions);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_BANK_ST, cluster_perf.l2cache.bank_stalls);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_MSHR_ST, cluster_perf.l2cache.mshr_stalls);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_WRITE_NOFETCH, cluster_perf.l2cache.write_nofetch);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_PIPE_CAP, cluster_perf.l2_pipe_cap);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_PIPE_HEAD, cluster_perf.l2_pipe_head);
        CSR_READ_64(VX_CSR_MPM_L2CACHE_PIPE_SLOT, cluster_perf.l2_pipe_slot);
        }
      } break;
      case VX_DCR_MPM_CLASS_L2RQ: {
        auto cluster_perf = core_->socket()->cluster()->perf_stats();
        const auto& c  = cluster_perf.l2rq[Cluster::L2RQ_CORE];
        const auto& x  = cluster_perf.l2rq[Cluster::L2RQ_DXA];
        const auto& dc = cluster_perf.l2rq[Cluster::L2RQ_DTCUC];
        const auto& ds = cluster_perf.l2rq[Cluster::L2RQ_DTCUS];
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_L2RQ_GRANT_CORE, c.arb.grants);
        CSR_READ_64(VX_CSR_MPM_L2RQ_GRANT_DXA, x.arb.grants);
        CSR_READ_64(VX_CSR_MPM_L2RQ_GRANT_DTCUC, dc.arb.grants);
        CSR_READ_64(VX_CSR_MPM_L2RQ_GRANT_DTCUS, ds.arb.grants);
        CSR_READ_64(VX_CSR_MPM_L2RQ_LOSTC_CORE, c.lost_to_core);
        CSR_READ_64(VX_CSR_MPM_L2RQ_LOSTC_DXA, x.lost_to_core);
        CSR_READ_64(VX_CSR_MPM_L2RQ_LOSTC_DTCUC, dc.lost_to_core);
        CSR_READ_64(VX_CSR_MPM_L2RQ_LOSTC_DTCUS, ds.lost_to_core);
        CSR_READ_64(VX_CSR_MPM_L2RQ_LOSTE_CORE, c.lost_to_engine);
        CSR_READ_64(VX_CSR_MPM_L2RQ_LOSTE_DXA, x.lost_to_engine);
        CSR_READ_64(VX_CSR_MPM_L2RQ_LOSTE_DTCUC, dc.lost_to_engine);
        CSR_READ_64(VX_CSR_MPM_L2RQ_LOSTE_DTCUS, ds.lost_to_engine);
        CSR_READ_64(VX_CSR_MPM_L2RQ_BLOCK_CORE, c.arb.blocked());
        CSR_READ_64(VX_CSR_MPM_L2RQ_BLOCK_DXA, x.arb.blocked());
        CSR_READ_64(VX_CSR_MPM_L2RQ_BLOCK_DTCUC, dc.arb.blocked());
        CSR_READ_64(VX_CSR_MPM_L2RQ_BLOCK_DTCUS, ds.arb.blocked());
        CSR_READ_64(VX_CSR_MPM_L2RQ_MISS_CORE, (c.miss_r + c.miss_w));
        CSR_READ_64(VX_CSR_MPM_L2RQ_MISS_DXA, (x.miss_r + x.miss_w));
        CSR_READ_64(VX_CSR_MPM_L2RQ_MISS_DTCUC, (dc.miss_r + dc.miss_w));
        CSR_READ_64(VX_CSR_MPM_L2RQ_MISS_DTCUS, (ds.miss_r + ds.miss_w));
        CSR_READ_64(VX_CSR_MPM_L2RQ_XEVICT_CORE, c.xevicts);
        CSR_READ_64(VX_CSR_MPM_L2RQ_XEVICT_DXA, x.xevicts);
        CSR_READ_64(VX_CSR_MPM_L2RQ_XEVICT_DTCUC, dc.xevicts);
        CSR_READ_64(VX_CSR_MPM_L2RQ_XEVICT_DTCUS, ds.xevicts);
        CSR_READ_64(VX_CSR_MPM_L2RQ_EVICTED_CORE, c.evicted);
        CSR_READ_64(VX_CSR_MPM_L2RQ_EVICTED_DXA, x.evicted);
        CSR_READ_64(VX_CSR_MPM_L2RQ_EVICTED_DTCUC, dc.evicted);
        CSR_READ_64(VX_CSR_MPM_L2RQ_EVICTED_DTCUS, ds.evicted);
        }
      } break;
      case VX_DCR_MPM_CLASS_L3CACHE: {
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_L3CACHE_READS, proc_perf.l3cache.reads);
        CSR_READ_64(VX_CSR_MPM_L3CACHE_WRITES, proc_perf.l3cache.writes);
        CSR_READ_64(VX_CSR_MPM_L3CACHE_MISS_R, proc_perf.l3cache.read_misses);
        CSR_READ_64(VX_CSR_MPM_L3CACHE_MISS_W, proc_perf.l3cache.write_misses);
        CSR_READ_64(VX_CSR_MPM_L3CACHE_EVICTS, proc_perf.l3cache.evictions);
        CSR_READ_64(VX_CSR_MPM_L3CACHE_BANK_ST, proc_perf.l3cache.bank_stalls);
        CSR_READ_64(VX_CSR_MPM_L3CACHE_MSHR_ST, proc_perf.l3cache.mshr_stalls);
        }
      } break;
      case VX_DCR_MPM_CLASS_MEM: {
        auto lmem_perf = core_->local_mem()->perf_stats();
        uint64_t coalescer_misses = 0;
        for (uint i = 0; i < VX_CFG_NUM_LSU_BLOCKS; ++i) {
          coalescer_misses += core_->mem_coalescer(i)->perf_stats().misses;
        }
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_MEM_READS, proc_perf.mem_reads);
        CSR_READ_64(VX_CSR_MPM_MEM_WRITES, proc_perf.mem_writes);
        CSR_READ_64(VX_CSR_MPM_MEM_LT, proc_perf.mem_latency);
        CSR_READ_64(VX_CSR_MPM_MEM_BANK_ST, proc_perf.memsim.bank_stalls);
        CSR_READ_64(VX_CSR_MPM_LMEM_READS, lmem_perf.reads);
        CSR_READ_64(VX_CSR_MPM_LMEM_WRITES, lmem_perf.writes);
        CSR_READ_64(VX_CSR_MPM_LMEM_BANK_ST, lmem_perf.bank_stalls);
        CSR_READ_64(VX_CSR_MPM_COALESCER_MISS, coalescer_misses);
        }
      } break;
    #ifdef VX_CFG_EXT_TCU_ENABLE
      case VX_DCR_MPM_CLASS_TCU: {
        auto tcu_perf = core_->tcu_unit()->perf_stats();
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_TCU_TBUF_STALLS,     tcu_perf.tbuf_stalls);
        CSR_READ_64(VX_CSR_MPM_TCU_TBUF_CACHE_HITS, tcu_perf.tbuf_cache_hits);
        CSR_READ_64(VX_CSR_MPM_TCU_LMEM_READS,    tcu_perf.lmem_reads);
        }
      } break;
    #endif
    #ifdef VX_CFG_EXT_DXA_ENABLE
      case VX_DCR_MPM_CLASS_DXA: {
        auto cluster_perf = core_->socket()->cluster()->perf_stats();
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_DXA_TRANSFERS,  cluster_perf.dxa.transfers);
        CSR_READ_64(VX_CSR_MPM_DXA_GMEM_READS, cluster_perf.dxa.gmem_reads);
        CSR_READ_64(VX_CSR_MPM_DXA_GMEM_DEDUP, cluster_perf.dxa.gmem_dedup);
        CSR_READ_64(VX_CSR_MPM_DXA_LMEM_WRITES,cluster_perf.dxa.lmem_writes);
        CSR_READ_64(VX_CSR_MPM_DXA_GMEM_LT,    cluster_perf.dxa.total_latency);
        CSR_READ_64(VX_CSR_MPM_DXA_GMEM_WRITES, cluster_perf.dxa.gmem_writes);
        CSR_READ_64(VX_CSR_MPM_DXA_LMEM_READS,  cluster_perf.dxa.lmem_reads);
        CSR_READ_64(VX_CSR_MPM_DXA_STORE_LT,    cluster_perf.dxa.store_latency);
        CSR_READ_64(VX_CSR_MPM_DXA_STORES,      cluster_perf.dxa.store_transfers);
        CSR_READ_64(VX_CSR_MPM_DXA_BUSY,        cluster_perf.dxa.busy_cycles);
        CSR_READ_64(VX_CSR_MPM_DXA_LOAD_QWAIT,  cluster_perf.dxa.load_qwait);
        CSR_READ_64(VX_CSR_MPM_DXA_STORE_QWAIT, cluster_perf.dxa.store_qwait);
        }
      } break;
    #endif
    #ifdef VX_CFG_EXT_DTCU_CLUSTER_ENABLE
      // One engine per cluster (D -> L2). Same value on every core in the cluster, so
      // the host reads one representative core per cluster.
      // NOTE: exactly one label may carry the value 17 -- VX_DCR_MPM_CLASS_DTCU is a
      // legacy alias of VX_DCR_MPM_CLASS_DTCU_CLUSTER, and using both here is a
      // duplicate-case error.
      case VX_DCR_MPM_CLASS_DTCU_CLUSTER: {
        auto cluster_perf = core_->socket()->cluster()->perf_stats();
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_DTCU_OP_REQS,     cluster_perf.dtcu.op_reqs);
        CSR_READ_64(VX_CSR_MPM_DTCU_OUT_REQS,    cluster_perf.dtcu.out_reqs);
        CSR_READ_64(VX_CSR_MPM_DTCU_COMPUTE,     cluster_perf.dtcu.compute);
        CSR_READ_64(VX_CSR_MPM_DTCU_NEXT_K_LOAD_STALL,    cluster_perf.dtcu.next_k_load_stall);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_MEM_WAIT,    cluster_perf.dtcu.tma_mem_wait);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_BUF_STARVE,    cluster_perf.dtcu.tma_buf_starve);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_OP_FILL,   cluster_perf.dtcu.tma_op_fill);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_ADDRGEN,     cluster_perf.dtcu.tma_addrgen);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_STORE_ISSUE_STALL,  cluster_perf.dtcu.tma_store_issue_stall);
        CSR_READ_64(VX_CSR_MPM_DTCU_STORE_DRAIN, cluster_perf.dtcu.store_drain);
        CSR_READ_64(VX_CSR_MPM_DTCU_SMEM_READ_MODEL,      cluster_perf.dtcu.smem_read_model);
        CSR_READ_64(VX_CSR_MPM_DTCU_NEXT_TILE_LOAD_STALL,  cluster_perf.dtcu.next_tile_load_stall);
        CSR_READ_64(VX_CSR_MPM_DTCU_PREV_TILE_STORE_STALL, cluster_perf.dtcu.prev_tile_store_stall);
        CSR_READ_64(VX_CSR_MPM_DTCU_DESC_WAIT,   cluster_perf.dtcu.desc_wait);
        CSR_READ_64(VX_CSR_MPM_DTCU_BUSY,        cluster_perf.dtcu.busy);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_ACC_INIT, cluster_perf.dtcu.tma_acc_init);
        CSR_READ_64(VX_CSR_MPM_DTCU_INSTR_TCU, cluster_perf.dtcu.instr_tcu);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_WIN_FULL,     cluster_perf.dtcu.tma_win_full);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_DONE_BLOCK,   cluster_perf.dtcu.tma_done_block);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_PORT_BLOCK,   cluster_perf.dtcu.tma_port_block);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_TAIL_WAIT,    cluster_perf.dtcu.tma_tail_wait);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_FILL_BACKLOG, cluster_perf.dtcu.tma_fill_backlog);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_LAT_SUM,      cluster_perf.dtcu.tma_lat_sum);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_K0_LAT_SUM,   cluster_perf.dtcu.tma_k0_lat_sum);
        CSR_READ_64(VX_CSR_MPM_DTCU_PF_REQS,          cluster_perf.dtcu.pf_reqs);
        CSR_READ_64(VX_CSR_MPM_DTCU_PF_DROPPED,       cluster_perf.dtcu.pf_dropped);
        CSR_READ_64(VX_CSR_MPM_DTCU_PF_LAT_SUM,       cluster_perf.dtcu.pf_lat_sum);
        CSR_READ_64(VX_CSR_MPM_DTCU_DONE_PEND,        cluster_perf.dtcu.done_pend);
        CSR_READ_64(VX_CSR_MPM_DTCU_ACC_OVERLAP,      cluster_perf.dtcu.acc_overlap);
        }
      } break;
    #endif
    #ifdef VX_CFG_EXT_DTCU_SOCKET_ENABLE
      // One engine per socket (D -> this socket's dcache). Same value on every core in
      // the socket, so the host reads rep_core = socket_index * SOCKET_SIZE and sums
      // across sockets. Same CSR numbers as the cluster class: the CLASS is the scope.
      // By value, not by reference -- Socket::perf_stats() returns a temporary.
      case VX_DCR_MPM_CLASS_DTCU_SOCKET: {
        auto socket_dtcu = core_->socket()->perf_stats().dtcu;
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_DTCU_OP_REQS,     socket_dtcu.op_reqs);
        CSR_READ_64(VX_CSR_MPM_DTCU_OUT_REQS,    socket_dtcu.out_reqs);
        CSR_READ_64(VX_CSR_MPM_DTCU_COMPUTE,     socket_dtcu.compute);
        CSR_READ_64(VX_CSR_MPM_DTCU_NEXT_K_LOAD_STALL,    socket_dtcu.next_k_load_stall);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_MEM_WAIT,    socket_dtcu.tma_mem_wait);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_BUF_STARVE,    socket_dtcu.tma_buf_starve);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_OP_FILL,   socket_dtcu.tma_op_fill);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_ADDRGEN,     socket_dtcu.tma_addrgen);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_STORE_ISSUE_STALL,  socket_dtcu.tma_store_issue_stall);
        CSR_READ_64(VX_CSR_MPM_DTCU_STORE_DRAIN, socket_dtcu.store_drain);
        CSR_READ_64(VX_CSR_MPM_DTCU_SMEM_READ_MODEL,      socket_dtcu.smem_read_model);
        CSR_READ_64(VX_CSR_MPM_DTCU_NEXT_TILE_LOAD_STALL,  socket_dtcu.next_tile_load_stall);
        CSR_READ_64(VX_CSR_MPM_DTCU_PREV_TILE_STORE_STALL, socket_dtcu.prev_tile_store_stall);
        CSR_READ_64(VX_CSR_MPM_DTCU_DESC_WAIT,   socket_dtcu.desc_wait);
        CSR_READ_64(VX_CSR_MPM_DTCU_BUSY,        socket_dtcu.busy);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_ACC_INIT, socket_dtcu.tma_acc_init);
        CSR_READ_64(VX_CSR_MPM_DTCU_INSTR_TCU, socket_dtcu.instr_tcu);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_WIN_FULL,     socket_dtcu.tma_win_full);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_DONE_BLOCK,   socket_dtcu.tma_done_block);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_PORT_BLOCK,   socket_dtcu.tma_port_block);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_TAIL_WAIT,    socket_dtcu.tma_tail_wait);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_FILL_BACKLOG, socket_dtcu.tma_fill_backlog);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_LAT_SUM,      socket_dtcu.tma_lat_sum);
        CSR_READ_64(VX_CSR_MPM_DTCU_TMA_K0_LAT_SUM,   socket_dtcu.tma_k0_lat_sum);
        CSR_READ_64(VX_CSR_MPM_DTCU_PF_REQS,          socket_dtcu.pf_reqs);
        CSR_READ_64(VX_CSR_MPM_DTCU_PF_DROPPED,       socket_dtcu.pf_dropped);
        CSR_READ_64(VX_CSR_MPM_DTCU_PF_LAT_SUM,       socket_dtcu.pf_lat_sum);
        CSR_READ_64(VX_CSR_MPM_DTCU_DONE_PEND,        socket_dtcu.done_pend);
        CSR_READ_64(VX_CSR_MPM_DTCU_ACC_OVERLAP,      socket_dtcu.acc_overlap);
        }
      } break;
    #endif
    #ifdef VX_CFG_EXT_TEX_ENABLE
      case VX_DCR_MPM_CLASS_TEX: {
        auto cluster_perf = core_->socket()->cluster()->perf_stats();
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_TEX_READS,     cluster_perf.tex.mem_reads);
        CSR_READ_64(VX_CSR_MPM_TEX_LAT,       cluster_perf.tex.mem_latency);
        CSR_READ_64(VX_CSR_MPM_TEX_ST,        cluster_perf.tex.stall_cycles);
        CSR_READ_64(VX_CSR_MPM_TCACHE_READS,  cluster_perf.tcache.reads);
        CSR_READ_64(VX_CSR_MPM_TCACHE_MISS_R, cluster_perf.tcache.read_misses);
        CSR_READ_64(VX_CSR_MPM_TCACHE_BANK_ST,cluster_perf.tcache.bank_stalls);
        CSR_READ_64(VX_CSR_MPM_TCACHE_MSHR_ST,cluster_perf.tcache.mshr_stalls);
        }
      } break;
    #endif
    #ifdef VX_CFG_EXT_RASTER_ENABLE
      case VX_DCR_MPM_CLASS_RASTER: {
        auto cluster_perf = core_->socket()->cluster()->perf_stats();
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_RASTER_READS,  cluster_perf.raster.mem_reads);
        CSR_READ_64(VX_CSR_MPM_RASTER_LAT,    cluster_perf.raster.mem_latency);
        CSR_READ_64(VX_CSR_MPM_RASTER_ST,     cluster_perf.raster.stall_cycles);
        CSR_READ_64(VX_CSR_MPM_RCACHE_READS,  cluster_perf.rcache.reads);
        CSR_READ_64(VX_CSR_MPM_RCACHE_MISS_R, cluster_perf.rcache.read_misses);
        CSR_READ_64(VX_CSR_MPM_RCACHE_BANK_ST,cluster_perf.rcache.bank_stalls);
        CSR_READ_64(VX_CSR_MPM_RCACHE_MSHR_ST,cluster_perf.rcache.mshr_stalls);
        }
      } break;
    #endif
    #ifdef VX_CFG_EXT_OM_ENABLE
      case VX_DCR_MPM_CLASS_OM: {
        auto cluster_perf = core_->socket()->cluster()->perf_stats();
        switch (addr) {
        CSR_READ_64(VX_CSR_MPM_OM_READS,      cluster_perf.om.mem_reads);
        CSR_READ_64(VX_CSR_MPM_OM_WRITES,     cluster_perf.om.mem_writes);
        CSR_READ_64(VX_CSR_MPM_OM_LAT,        cluster_perf.om.mem_latency);
        CSR_READ_64(VX_CSR_MPM_OM_ST,         cluster_perf.om.stall_cycles);
        CSR_READ_64(VX_CSR_MPM_OCACHE_READS,  cluster_perf.ocache.reads);
        CSR_READ_64(VX_CSR_MPM_OCACHE_WRITES, cluster_perf.ocache.writes);
        CSR_READ_64(VX_CSR_MPM_OCACHE_MISS_R, cluster_perf.ocache.read_misses);
        CSR_READ_64(VX_CSR_MPM_OCACHE_MISS_W, cluster_perf.ocache.write_misses);
        CSR_READ_64(VX_CSR_MPM_OCACHE_BANK_ST,cluster_perf.ocache.bank_stalls);
        CSR_READ_64(VX_CSR_MPM_OCACHE_MSHR_ST,cluster_perf.ocache.mshr_stalls);
        }
      } break;
    #endif
    // An MPM class whose engine was not built reads 0 rather than killing the run.
    // Generic profiling dumps (VX_PROFILING=<class>) have no ISA gate, so without
    // these the mere act of asking about an absent DTCU variant aborts the simulator.
    // Guards are the complement of the two cases above, so no label is duplicated.
    #ifndef VX_CFG_EXT_DTCU_CLUSTER_ENABLE
      case VX_DCR_MPM_CLASS_DTCU_CLUSTER: break;
    #endif
    #ifndef VX_CFG_EXT_DTCU_SOCKET_ENABLE
      case VX_DCR_MPM_CLASS_DTCU_SOCKET: break;
    #endif
      default:
        std::cerr << "Error: invalid MPM CLASS: value=" << perf_class << std::endl;
        std::abort();
        break;
      }
    } else {
      std::cerr << "Error: invalid CSR read addr=0x"<< std::hex << addr << std::dec << std::endl;
      std::abort();
    }
  }
  return 0;
}

void CsrUnit::set_csr(uint32_t addr, Word value, uint32_t wid, uint32_t tid) {
  __unused(tid);
  auto& warp = core_->scheduler().warp(wid);
  switch (addr) {
  case VX_CSR_FFLAGS:
    warp.fcsr = (warp.fcsr & ~0x1F) | (value & 0x1F);
    break;
  case VX_CSR_FRM:
    warp.fcsr = (warp.fcsr & ~0xE0) | (value << 5);
    break;
  case VX_CSR_FCSR:
    warp.fcsr = value & 0xff;
    break;
  case VX_CSR_MSCRATCH:
    warp.mscratch = value;
    break;
  case VX_CSR_SATP:
#ifdef VX_CFG_VM_ENABLE
    satp_ = value;
    core_->set_satp(value);
#endif
    break;
  // Per-warp machine-mode trap CSRs (see warp_t).
  case VX_CSR_MSTATUS:
    warp.mstatus = value;
    break;
  case VX_CSR_MTVEC:
    warp.mtvec = value;
    break;
  case VX_CSR_MEPC:
    warp.mepc = value;
    break;
  case VX_CSR_MCAUSE:
    warp.mcause = value;
    break;
  case VX_CSR_MTVAL:
    warp.mtval = value;
    break;
  case VX_CSR_MEDELEG:
  case VX_CSR_MIDELEG:
  case VX_CSR_MIE:
  case VX_CSR_PMPCFG0:
  case VX_CSR_PMPADDR0:
  case VX_CSR_MNSTATUS:
    break;
  default: {
      std::cerr << "Error: invalid CSR write addr=0x" << std::hex << addr << ", value=0x" << value << std::dec << std::endl;
      std::flush(std::cout);
      std::abort();
    }
  }
}

uint32_t CsrUnit::get_fpu_rm(uint32_t funct3, uint32_t wid, uint32_t tid) {
  return (funct3 == 0x7) ? this->get_csr(VX_CSR_FRM, wid, tid) : funct3;
}

void CsrUnit::update_fcrs(uint32_t fflags, uint32_t wid, uint32_t tid) {
  if (fflags) {
    this->set_csr(VX_CSR_FCSR, this->get_csr(VX_CSR_FCSR, wid, tid) | fflags, wid, tid);
    this->set_csr(VX_CSR_FFLAGS, this->get_csr(VX_CSR_FFLAGS, wid, tid) | fflags, wid, tid);
  }
}

void CsrUnit::process(instr_trace_t* trace) {
  // Use trace->tmask captured at issue (matches what commit/writeback uses).
  auto& tmask = trace->tmask;
  auto& instr = *trace->instr_ptr;
  auto instrArgs = instr.get_args();
  auto csrArgs   = std::get<IntrCsrArgs>(instrArgs);
  auto csr_type  = std::get<CsrType>(trace->op_type);
  uint32_t wid   = trace->wid;
  uint32_t csr_addr = csrArgs.csr;
  uint32_t num_threads = VX_CFG_NUM_THREADS;
  auto& rs1_data = trace->src_data[0];

  uint32_t thread_start = 0;
  for (; thread_start < num_threads; ++thread_start) {
    if (tmask.test(thread_start)) break;
  }

  trace->dst_data.assign(num_threads, reg_data_t{});
  auto& rd_data = trace->dst_data;

  switch (csr_type) {
  case CsrType::CSRRW:
    for (uint32_t t = thread_start; t < num_threads; ++t) {
      if (!tmask.test(t)) continue;
      Word csr_value = this->get_csr(csr_addr, wid, t);
      auto src_v = csrArgs.is_imm ? csrArgs.imm : rs1_data[t].i;
      this->set_csr(csr_addr, src_v, wid, t);
      rd_data[t].i = csr_value;
    }
    break;
  case CsrType::CSRRS:
    for (uint32_t t = thread_start; t < num_threads; ++t) {
      if (!tmask.test(t)) continue;
      Word csr_value = this->get_csr(csr_addr, wid, t);
      auto src_v = csrArgs.is_imm ? csrArgs.imm : rs1_data[t].i;
      if (src_v != 0) {
        this->set_csr(csr_addr, csr_value | src_v, wid, t);
      }
      rd_data[t].i = csr_value;
    }
    break;
  case CsrType::CSRRC:
    for (uint32_t t = thread_start; t < num_threads; ++t) {
      if (!tmask.test(t)) continue;
      Word csr_value = this->get_csr(csr_addr, wid, t);
      auto src_v = csrArgs.is_imm ? csrArgs.imm : rs1_data[t].i;
      if (src_v != 0) {
        this->set_csr(csr_addr, csr_value & ~src_v, wid, t);
      }
      rd_data[t].i = csr_value;
    }
    break;
  default:
    std::abort();
  }
  DT(3, "csr-unit process: op=" << csr_type << ", " << *trace);
}
