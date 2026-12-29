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
#include "cluster.h"
#include "core.h"
#include "debug.h"
#include "local_mem.h"
#include "mem_coalescer.h"
#include "processor_impl.h"
#include "scheduler.h"
#include "socket.h"
#include <assert.h>
#include <iomanip>
#include <iostream>
#include <util.h>
#ifdef VX_CFG_EXT_TCU_ENABLE
#include "tcu_unit.h"
#endif
#include "constants.h"
#include "VX_types.h"
#ifdef VX_CFG_EXT_RASTER_ENABLE
#include "raster/frag_order.h"
#include "raster/raster_unit.h"
#endif

using namespace vortex;

static bool is_mpm_csr(uint32_t addr) {
  return (addr >= VX_CSR_MPM_BASE && addr < (VX_CSR_MPM_BASE + 32)) || (addr >= VX_CSR_MPM_BASE_H && addr < (VX_CSR_MPM_BASE_H + 32));
}

#ifdef VX_CFG_XLEN_64
  #define CSR_READ_64(addr, value) \
    case addr: return value
#else
  #define CSR_READ_64(addr, value) \
    case addr : return (uint32_t)value; \
    case (addr + (VX_CSR_MPM_BASE_H-VX_CSR_MPM_BASE)) : return ((value >> 32) & 0xFFFFFFFF)
#endif

uint32_t CsrUnit::hart_id(uint32_t wid, uint32_t tid) const {
  return (core_->id() * VX_CFG_NUM_WARPS + wid) * VX_CFG_NUM_THREADS + tid;
}

Word CsrUnit::get_csr(uint32_t addr, uint32_t wid, uint32_t tid) {
  auto &warp = sched_.warp(wid);
  switch (addr) {
  case VX_CSR_MVENDORID: return VX_ISA_VENDOR_ID;
  case VX_CSR_MARCHID:   return VX_ISA_ARCH_ID;
  case VX_CSR_MIMPID:    return VX_ISA_IMPL_ID;
  case VX_CSR_MISA:
    return (Word(log2floor(VX_CFG_XLEN) - 4) << (VX_CFG_XLEN - 2)) | VX_CFG_MISA_STD;
  case VX_CSR_PMPCFG0:
  case VX_CSR_PMPADDR0:
  case VX_CSR_MEDELEG:
  case VX_CSR_MIDELEG:
  case VX_CSR_MIE:
  case VX_CSR_MNSTATUS:
    return 0;

  // Machine-mode trap CSRs: mtvec core-wide, mstatus/mepc/mcause per warp
  // (see warp_t). mtval is read-only zero: no exception the core raises
  // carries a trap value.
  case VX_CSR_MSTATUS:
    return warp.mstatus | MSTATUS_MPP_M;
  case VX_CSR_MTVEC:
    return mtvec_;
  case VX_CSR_MEPC:    return warp.mepc;
  case VX_CSR_MCAUSE:  return warp.mcause;
  case VX_CSR_MTVAL:   return 0;
  case VX_CSR_SATP:
#ifdef VX_CFG_VM_ENABLE
    return (Word)satp_;
#else
    return 0;
#endif

  case VX_CSR_FFLAGS:
    return fcsr_.at(wid) & 0x1F;
  case VX_CSR_FRM:
    return (fcsr_.at(wid) >> 5);
  case VX_CSR_FCSR:
    return fcsr_.at(wid);

  case VX_CSR_MHARTID:
    return hart_id(wid, tid);
  case VX_CSR_STACK_PTR:
    return Word(VX_MEM_STACK_BASE_ADDR) - (Word(hart_id(wid, tid)) << VX_MEM_STACK_LOG2_SIZE);
  case VX_CSR_TLS_PTR:
    return (tls_ & ~Word(kTlsLog2Mask)) + (Word(hart_id(wid, tid)) << (tls_ & kTlsLog2Mask));
  case VX_CSR_THREAD_ID:  return tid;
  case VX_CSR_WARP_ID:    return wid;
  case VX_CSR_CORE_ID:    return core_->id();
  case VX_CSR_ACTIVE_THREADS:return warp.tmask.to_ulong();
  case VX_CSR_ACTIVE_WARPS:
    return sched_.active_warps().to_ulong();
  case VX_CSR_NUM_THREADS:return VX_CFG_NUM_THREADS;
  case VX_CSR_NUM_WARPS:  return VX_CFG_NUM_WARPS;
  case VX_CSR_NUM_CORES:  return uint32_t(VX_CFG_NUM_CORES) * VX_CFG_NUM_CLUSTERS;
  case VX_CSR_LOCAL_MEM_BASE: return VX_MEM_LMEM_BASE_ADDR;
  case VX_CSR_NUM_BARRIERS: return VX_CFG_NUM_BARRIERS;
  case VX_CSR_RESIDENT_WARPS:
    return sched_.cta_dispatcher()->resident_warps();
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
#ifdef VX_CFG_EXT_RASTER_ENABLE
  case VX_CSR_FRAG_POS:
    return frag_stamp::frag_pos(frag_stamp::gather(warp.lane_launch, tid), tid);
  case VX_CSR_FRAG_PID:
    return frag_stamp::frag_pid(frag_stamp::gather(warp.lane_launch, tid));
  case VX_CSR_FRAG_MASK:
    return frag_stamp::frag_mask(frag_stamp::gather(warp.lane_launch, tid), tid);
  case VX_CSR_FRAG_ZMASK:
    return frag_stamp::frag_zmask(frag_stamp::gather(warp.lane_launch, tid), tid);
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
  case VX_CSR_TEX_DESC:
    return tex_desc_->at(wid);
#endif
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

    CSR_READ_64(VX_CSR_MCYCLE, core_perf_.cycles);
    CSR_READ_64(VX_CSR_MINSTRET, core_perf_.instrs);
  default:
    // The MPM counters are reachable only from the host (mpm_read); a
    // kernel read returns zero, as in the RTL.
    if (!is_mpm_csr(addr)) {
      std::cerr << "Error: invalid CSR read addr=0x"<< std::hex << addr << std::dec << std::endl;
      std::abort();
    }
  }
  return 0;
}

Word CsrUnit::mpm_read(uint32_t addr, uint32_t perf_class) const {
  auto core_perf = core_->perf_stats();
  auto proc_perf = core_->socket()->cluster()->processor()->perf_stats();
  // mcycle and minstret sit in the MPM range and are read in every class
  switch (addr) {
    CSR_READ_64(VX_CSR_MCYCLE, core_perf.cycles);
    CSR_READ_64(VX_CSR_MINSTRET, core_perf.instrs);
  default:
    break;
  }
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
      CSR_READ_64(VX_CSR_MPM_LOAD_LT, core_perf.load_latency);
#ifdef VX_CFG_EXT_RASTER_ENABLE
      CSR_READ_64(VX_CSR_MPM_FRAG_WAITS, frag_order_->perf_waits());
      CSR_READ_64(VX_CSR_MPM_FRAG_SKIPS, frag_order_->perf_skips());
#endif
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
    switch (addr) {
      CSR_READ_64(VX_CSR_MPM_DCACHE_READS, socket_perf.dcache.reads);
      CSR_READ_64(VX_CSR_MPM_DCACHE_WRITES, socket_perf.dcache.writes);
      CSR_READ_64(VX_CSR_MPM_DCACHE_MISS_R, socket_perf.dcache.read_misses);
      CSR_READ_64(VX_CSR_MPM_DCACHE_MISS_W, socket_perf.dcache.write_misses);
      CSR_READ_64(VX_CSR_MPM_DCACHE_EVICTS, socket_perf.dcache.evictions);
      CSR_READ_64(VX_CSR_MPM_DCACHE_BANK_ST, socket_perf.dcache.bank_stalls);
      CSR_READ_64(VX_CSR_MPM_DCACHE_MSHR_ST, socket_perf.dcache.mshr_stalls);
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
#ifdef VX_CFG_VM_ENABLE
    auto mmu_perf = core_->socket()->perf_stats().mmu;
#endif
    switch (addr) {
      CSR_READ_64(VX_CSR_MPM_MEM_READS, proc_perf.mem_reads);
      CSR_READ_64(VX_CSR_MPM_MEM_WRITES, proc_perf.mem_writes);
      CSR_READ_64(VX_CSR_MPM_MEM_LT, proc_perf.mem_latency);
      CSR_READ_64(VX_CSR_MPM_MEM_BANK_ST, proc_perf.memsim.bank_stalls);
      CSR_READ_64(VX_CSR_MPM_LMEM_READS, lmem_perf.reads);
      CSR_READ_64(VX_CSR_MPM_LMEM_WRITES, lmem_perf.writes);
      CSR_READ_64(VX_CSR_MPM_LMEM_BANK_ST, lmem_perf.bank_stalls);
      CSR_READ_64(VX_CSR_MPM_COALESCER_MISS, coalescer_misses);
#ifdef VX_CFG_VM_ENABLE
      CSR_READ_64(VX_CSR_MPM_TLB_READS, mmu_perf.tlb_reads);
      CSR_READ_64(VX_CSR_MPM_TLB_HITS, mmu_perf.tlb_hits);
      CSR_READ_64(VX_CSR_MPM_TLB_MISSES, mmu_perf.tlb_misses);
      CSR_READ_64(VX_CSR_MPM_TLB_EVICTS, mmu_perf.tlb_evictions);
      CSR_READ_64(VX_CSR_MPM_PTW_WALKS, proc_perf.ptw.walks);
      CSR_READ_64(VX_CSR_MPM_PTW_LATENCY, proc_perf.ptw.walk_latency);
#endif
    }
  } break;
#ifdef VX_CFG_EXT_TCU_ENABLE
  case VX_DCR_MPM_CLASS_TCU: {
    auto tcu_perf = core_->tcu_unit()->perf_stats();
    switch (addr) {
      CSR_READ_64(VX_CSR_MPM_TCU_TBUF_STALLS, tcu_perf.tbuf_stalls);
      CSR_READ_64(VX_CSR_MPM_TCU_TBUF_CACHE_HITS, tcu_perf.tbuf_cache_hits);
      CSR_READ_64(VX_CSR_MPM_TCU_LMEM_READS, tcu_perf.lmem_reads);
#ifdef VX_CFG_TCU_UMMA_ENABLE
      CSR_READ_64(VX_CSR_MPM_TCU_MMA_BUSY, tcu_perf.mma_busy);
      CSR_READ_64(VX_CSR_MPM_TCU_OPND_WAITS, tcu_perf.opnd_waits);
      CSR_READ_64(VX_CSR_MPM_TCU_JOB_OTHER, tcu_perf.job_other);
      CSR_READ_64(VX_CSR_MPM_TCU_IDLE, tcu_perf.idle);
      CSR_READ_64(VX_CSR_MPM_TCU_TMEM_XFERS, tcu_perf.tmem_xfers);
#endif
    }
  } break;
#endif
#ifdef VX_CFG_EXT_DXA_ENABLE
  case VX_DCR_MPM_CLASS_DXA: {
    auto socket_perf = core_->socket()->perf_stats();
    auto lmem_perf = core_->local_mem()->perf_stats();
    switch (addr) {
      CSR_READ_64(VX_CSR_MPM_DXA_TRANSFERS, socket_perf.dxa.transfers);
      CSR_READ_64(VX_CSR_MPM_DXA_GMEM_READS, socket_perf.dxa.gmem_reads);
      CSR_READ_64(VX_CSR_MPM_DXA_GMEM_DEDUP, socket_perf.dxa.gmem_dedup);
      CSR_READ_64(VX_CSR_MPM_DXA_LMEM_WRITES, socket_perf.dxa.lmem_writes);
      CSR_READ_64(VX_CSR_MPM_DXA_GMEM_LT, socket_perf.dxa.total_latency);
      CSR_READ_64(VX_CSR_MPM_DXA_NOSLOT_STALLS, socket_perf.dxa.noslot_stalls);
      CSR_READ_64(VX_CSR_MPM_DXA_ACTIVE, socket_perf.dxa.active);
      CSR_READ_64(VX_CSR_MPM_DXA_PORT_STALLS, socket_perf.dxa.port_stalls);
      CSR_READ_64(VX_CSR_MPM_DXA_DRAIN_STALLS, socket_perf.dxa.drain_stalls);
      CSR_READ_64(VX_CSR_MPM_DXA_OUTSTANDING, socket_perf.dxa.outstanding);
      CSR_READ_64(VX_CSR_MPM_DXA_LMEM_PASS_ROWS, lmem_perf.pass_rows);
      CSR_READ_64(VX_CSR_MPM_DXA_LMEM_PASS_STALLS, lmem_perf.pass_dma_stalls);
      CSR_READ_64(VX_CSR_MPM_DXA_LMEM_WR_ROWS, lmem_perf.dma_wr_rows);
      CSR_READ_64(VX_CSR_MPM_DXA_LMEM_WR_STALLS, lmem_perf.dma_wr_stalls);
      CSR_READ_64(VX_CSR_MPM_DXA_LMEM_RD_ROWS, lmem_perf.dma_rd_rows);
      CSR_READ_64(VX_CSR_MPM_DXA_LMEM_RD_STALLS, lmem_perf.dma_rd_stalls);
    }
  } break;
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
  case VX_DCR_MPM_CLASS_TEX: {
    auto socket_perf = core_->socket()->perf_stats();
    switch (addr) {
      CSR_READ_64(VX_CSR_MPM_TEX_READS, socket_perf.tex.mem_reads);
      CSR_READ_64(VX_CSR_MPM_TEX_LAT, socket_perf.tex.mem_latency);
      CSR_READ_64(VX_CSR_MPM_TEX_ST, socket_perf.tex.stall_cycles);
      CSR_READ_64(VX_CSR_MPM_TCACHE_READS, socket_perf.tcache.reads);
      CSR_READ_64(VX_CSR_MPM_TCACHE_MISS_R, socket_perf.tcache.read_misses);
      CSR_READ_64(VX_CSR_MPM_TCACHE_BANK_ST, socket_perf.tcache.bank_stalls);
      CSR_READ_64(VX_CSR_MPM_TCACHE_MSHR_ST, socket_perf.tcache.mshr_stalls);
    }
  } break;
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
  case VX_DCR_MPM_CLASS_RASTER: {
    auto cluster_perf = core_->socket()->cluster()->perf_stats();
    switch (addr) {
      CSR_READ_64(VX_CSR_MPM_RASTER_READS, cluster_perf.raster.mem_reads);
      CSR_READ_64(VX_CSR_MPM_RASTER_LAT, cluster_perf.raster.mem_latency);
      CSR_READ_64(VX_CSR_MPM_RASTER_ST, cluster_perf.raster.stall_cycles);
      CSR_READ_64(VX_CSR_MPM_RCACHE_READS, cluster_perf.rcache.reads);
      CSR_READ_64(VX_CSR_MPM_RCACHE_MISS_R, cluster_perf.rcache.read_misses);
      CSR_READ_64(VX_CSR_MPM_RCACHE_BANK_ST, cluster_perf.rcache.bank_stalls);
      CSR_READ_64(VX_CSR_MPM_RCACHE_MSHR_ST, cluster_perf.rcache.mshr_stalls);
      CSR_READ_64(VX_CSR_MPM_RASTER_EZ_CULLED, cluster_perf.raster.earlyz_culled);
    }
  } break;
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
  case VX_DCR_MPM_CLASS_OM: {
    auto cluster_perf = core_->socket()->cluster()->perf_stats();
    switch (addr) {
      CSR_READ_64(VX_CSR_MPM_OM_READS, cluster_perf.om.mem_reads);
      CSR_READ_64(VX_CSR_MPM_OM_WRITES, cluster_perf.om.mem_writes);
      CSR_READ_64(VX_CSR_MPM_OM_LAT, cluster_perf.om.mem_latency);
      CSR_READ_64(VX_CSR_MPM_OM_ST, cluster_perf.om.stall_cycles);
      CSR_READ_64(VX_CSR_MPM_OCACHE_READS, cluster_perf.ocache.reads);
      CSR_READ_64(VX_CSR_MPM_OCACHE_WRITES, cluster_perf.ocache.writes);
      CSR_READ_64(VX_CSR_MPM_OCACHE_MISS_R, cluster_perf.ocache.read_misses);
      CSR_READ_64(VX_CSR_MPM_OCACHE_MISS_W, cluster_perf.ocache.write_misses);
      CSR_READ_64(VX_CSR_MPM_OCACHE_BANK_ST, cluster_perf.ocache.bank_stalls);
      CSR_READ_64(VX_CSR_MPM_OCACHE_MSHR_ST, cluster_perf.ocache.mshr_stalls);
    }
  } break;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  case VX_DCR_MPM_CLASS_RTU: {
    auto socket_perf = core_->socket()->perf_stats();
    switch (addr) {
      CSR_READ_64(VX_CSR_MPM_RTU_RAYS, socket_perf.rtu.rays);
      CSR_READ_64(VX_CSR_MPM_RTU_HITS, socket_perf.rtu.rays_hit);
      CSR_READ_64(VX_CSR_MPM_RTU_BOX_TESTS, socket_perf.rtu.bvh_box_tests);
      CSR_READ_64(VX_CSR_MPM_RTU_TRI_TESTS, socket_perf.rtu.bvh_tri_tests);
      CSR_READ_64(VX_CSR_MPM_RTU_CALLBACKS, (socket_perf.rtu.ahs_callbacks + socket_perf.rtu.is_callbacks));
      CSR_READ_64(VX_CSR_MPM_RTU_BUSY, socket_perf.rtu.rtu_busy_ticks);
      CSR_READ_64(VX_CSR_MPM_RTCACHE_READS, socket_perf.rtcache.reads);
      CSR_READ_64(VX_CSR_MPM_RTCACHE_MISS_R, socket_perf.rtcache.read_misses);
      CSR_READ_64(VX_CSR_MPM_RTU_EVICTS, socket_perf.rtu.evictions);
      CSR_READ_64(VX_CSR_MPM_RTU_RESTORES, socket_perf.rtu.restores);
      CSR_READ_64(VX_CSR_MPM_RTU_REFETCHES, socket_perf.rtu.refetches);
      CSR_READ_64(VX_CSR_MPM_RTU_LEAKS, socket_perf.rtu.leaks);
    }
  } break;
#endif
  default:
    std::cerr << "Error: invalid MPM CLASS: value=" << perf_class << std::endl;
    std::abort();
    break;
  }
  return 0;
}

void CsrUnit::set_csr(uint32_t addr, Word value, uint32_t wid, uint32_t tid) {
  __unused(tid);
  switch (addr) {
  case VX_CSR_FFLAGS:
    fcsr_.at(wid) = (fcsr_.at(wid) & ~0x1F) | (value & 0x1F);
    break;
  case VX_CSR_FRM:
    fcsr_.at(wid) = (fcsr_.at(wid) & ~0xE0) | (value << 5);
    break;
  case VX_CSR_FCSR:
    fcsr_.at(wid) = value & 0xff;
    break;
  // The scheduler-held CSRs, written the cycle after the op fires.
  case VX_CSR_MSCRATCH:
  case VX_CSR_MSTATUS:
  case VX_CSR_MEPC:
  case VX_CSR_MCAUSE:
    sched_csr_wr_out_.send({wid, addr, value}, 1);
    break;
#ifdef VX_CFG_EXT_TEX_ENABLE
  case VX_CSR_TEX_DESC: {
    tex_desc_->at(wid) = value;
    static const bool trace_desc = std::getenv("SIMX_TEXDESC_TRACE") != nullptr;
    if (trace_desc) {
      std::fprintf(stderr, "texdesc: csrw wid=%u tid=%u value=0x%llx\n", wid, tid,
                   (unsigned long long)value);
    }
  } break;
#endif
  case VX_CSR_SATP:
    // the host programs satp through the MMU DCRs: a write is ignored
    break;
  case VX_CSR_MTVEC:
    mtvec_ = value & MTVEC_WMASK;
    break;
  case VX_CSR_MTVAL:
    break;
  case VX_CSR_MISA:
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

void CsrUnit::reset(bool launch) {
  fcsr_.fill(0);
  if (!launch) {
    mtvec_ = 0;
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

  trace->dst_data.assign(num_threads, reg_data_t{});
  auto& rd_data = trace->dst_data;

  // Multi-packet CSR instructions read the pre-write CSR across all packets
  // (using the first packet's first active lane as the write source) and commit
  // the write once at end-of-packet.
  uint32_t first = num_threads;
  for (uint32_t t = 0; t < num_threads; ++t) {
    if (tmask.test(t)) {
      if (first == num_threads) {
        first = t;
      }
      rd_data[t].i = this->get_csr(csr_addr, wid, t);
    }
  }
  if (first == num_threads) {
    return;
  }
  if (trace->sop) {
    sop_first_.at(wid) = first;
    sop_rdata_.at(wid) = rd_data[first].i;
    sop_src_.at(wid) = csrArgs.is_imm ? csrArgs.imm : rs1_data[first].i;
  }
  if (trace->eop) {
    uint32_t wr_tid = sop_first_.at(wid);
    Word csr_value = sop_rdata_.at(wid);
    Word src_v = sop_src_.at(wid);
    switch (csr_type) {
    case CsrType::CSRRW:
      this->set_csr(csr_addr, src_v, wid, wr_tid);
      break;
    case CsrType::CSRRS:
      if (src_v != 0) {
        this->set_csr(csr_addr, csr_value | src_v, wid, wr_tid);
      }
      break;
    case CsrType::CSRRC:
      if (src_v != 0) {
        this->set_csr(csr_addr, csr_value & ~src_v, wid, wr_tid);
      }
      break;
    default:
      std::abort();
    }
  }
  DT(3, "csr-unit process: op=" << csr_type << ", " << *trace);
}
