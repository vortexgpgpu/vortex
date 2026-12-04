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

#include "core.h"

#include <array>
#include <deque>
#include <vector>
#include <list>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <cstring>

#include "scheduler.h"
#include "decode.h"
#include "decompressor.h"
#include "sequencer.h"
#include "cache.h"
#include "local_mem.h"
#include "local_mem_switch.h"
#include "dxa_core.h"
#include "lsu_mem_adapter.h"
#include "scoreboard.h"
#include "operands.h"
#include "dispatcher.h"
#include "func_unit.h"
#include "alu_unit.h"
#include "fpu_unit.h"
#include "lsu_unit.h"
#include "sfu_unit.h"
#include "csr_unit.h"
#include "mem_coalescer.h"
#include "socket.h"
#include "cluster.h"
#include "processor_impl.h"
#include "kmu.h"
#include "debug.h"
#include "pc_prof.h"
#ifdef VX_CFG_EXT_TCU_ENABLE
#include "tcu_unit.h"
#endif
#ifdef VX_CFG_VM_ENABLE
#include "mem/mmu.h"
#include <mem.h>
#endif

using namespace vortex;

// Units whose output channel already holds every register ahead of the commit
// arbiter except the lane gather's.
static bool commit_single_hop(uint32_t fu) {
  switch ((FUType)fu) {
  case FUType::LSU:
  case FUType::SFU:
  case FUType::FPU:
#ifdef VX_CFG_EXT_TCU_ENABLE
  case FUType::TCU:
#endif
    return true;
  default:
    return false;
  }
}

// Stage `trace` into one of the core's own queues, if it has room.
static bool try_stage(SimPortIn<instr_trace_t*>& queue, instr_trace_t* trace, uint32_t delay) {
  if (queue.full()) {
    return false;
  }
  queue.push(trace, delay);
  return true;
}

// Lanes per pass of a unit whose lane gather merges the passes of one SIMD
// slice of an instruction into a single commit beat; 0 when the unit takes a
// whole SIMD slice per pass.
static uint32_t gather_merge_lanes(uint32_t fu) {
  uint32_t lanes = 0;
  switch ((FUType)fu) {
  case FUType::ALU: lanes = VX_CFG_NUM_ALU_LANES; break;
  case FUType::LSU: lanes = VX_CFG_NUM_LSU_LANES; break;
  case FUType::SFU: lanes = VX_CFG_NUM_SFU_LANES; break;
  case FUType::FPU: lanes = VX_CFG_NUM_FPU_LANES; break;
#ifdef VX_CFG_EXT_TCU_ENABLE
  case FUType::TCU: lanes = VX_CFG_NUM_TCU_LANES; break;
#endif
  default: break;
  }
  return (lanes < VX_CFG_SIMD_WIDTH) ? lanes : 0;
}

class Core::Impl {
public:
  explicit Impl(Core *simobject)
    : simobject_(simobject)
    , sequencers_(VX_CFG_ISSUE_WIDTH)
    , ibuffers_(VX_CFG_NUM_WARPS)
    , operands_(VX_CFG_ISSUE_WIDTH)
    , dispatchers_((uint32_t)FUType::Count)
    , func_units_((uint32_t)FUType::Count)
    , lmem_switch_(VX_CFG_NUM_LSU_BLOCKS)
    , mem_coalescers_(VX_CFG_NUM_LSU_BLOCKS)
    // As the scoreboard's out_arb: a matrix arbiter past 8 warps per slot.
    , ibuffer_arbs_(VX_CFG_ISSUE_WIDTH, {(PER_ISSUE_WARPS > 16) ? ArbiterType::GreedyMatrix2 : (PER_ISSUE_WARPS > 8) ? ArbiterType::GreedyMatrix : ArbiterType::GreedyRR, PER_ISSUE_WARPS})
    , issue_lock_owner_(VX_CFG_ISSUE_WIDTH, kLockOpen)
    , issue_yield_(VX_CFG_ISSUE_WIDTH, kNoYield)
    , fu_credits_(VX_CFG_ISSUE_WIDTH, std::vector<uint32_t>((uint32_t)FUType::Count, 0))
    , fu_full_(VX_CFG_ISSUE_WIDTH, BitVector<>((uint32_t)FUType::Count, 0))
    , fu_full_seen_(VX_CFG_ISSUE_WIDTH, BitVector<>((uint32_t)FUType::Count, 0))
    , ibuf_inflight_(VX_CFG_NUM_WARPS, 0)
    , ibuf_full_r_(VX_CFG_NUM_WARPS, false)
    , ibuf_count_(VX_CFG_NUM_WARPS, 0)
    , ibuf_count_r_(VX_CFG_NUM_WARPS, 0)
    , ibuf_pops_(VX_CFG_NUM_WARPS, 0)
    , ibuf_pops_r_(VX_CFG_NUM_WARPS, 0)
    , seq_macro_(VX_CFG_ISSUE_WIDTH, nullptr)
    , seq_busy_(VX_CFG_ISSUE_WIDTH, false)
    , last_issue_(VX_CFG_NUM_WARPS, 0)
  {
    const std::string& name = simobject_->name();
    char sname[100];

    // per frontend slice: scheduler-to-fetch and fetch-to-decode latches, and the
    // icache tags of the slice's in-flight fetches
    for (uint32_t f = 0; f < VX_CFG_FETCH_WIDTH; ++f) {
      fetch_latch_.emplace_back(std::make_unique<SimPortIn<instr_trace_t*>>(simobject_, 2));
      decode_latch_.emplace_back(std::make_unique<SimPortIn<instr_trace_t*>>(simobject_, 2));
      pending_icache_.emplace_back(PER_FETCH_WARPS);
    }

    // create scheduler (SimObject) — also creates the CTA dispatcher.
    snprintf(sname, 100, "%s-scheduler", name.c_str());
    scheduler_ = SimPlatform::instance().create_object<Scheduler>(sname, simobject_);

    // create decoder (SimObject)
    snprintf(sname, 100, "%s-decoder", name.c_str());
    decoder_ = SimPlatform::instance().create_object<Decoder>(sname, instr_pool_);

  #ifdef VX_CFG_EXT_C_ENABLE
    // create RVC fetch decompressor (SimObject) — owns per-warp half-word
    // buffer + refetch queue. Resets via SimObject::on_reset.
    for (uint32_t f = 0; f < VX_CFG_FETCH_WIDTH; ++f) {
      snprintf(sname, 100, "%s-decompressor%d", name.c_str(), f);
      decompressors_.push_back(SimPlatform::instance().create_object<Decompressor>(sname, VX_CFG_NUM_WARPS));
    }
  #endif

    // create scoreboard (SimObject)
    snprintf(sname, 100, "%s-scoreboard", name.c_str());
    scoreboard_ = SimPlatform::instance().create_object<Scoreboard>(sname);

    // one uop sequencer per issue slice, at its instruction buffers' input
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      snprintf(sname, 100, "%s-sequencer%d", name.c_str(), iw);
      sequencers_.at(iw) = SimPlatform::instance().create_object<Sequencer>(sname, simobject_, instr_pool_);
    }

    // create operands
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      snprintf(sname, 100, "%s-operand%d", name.c_str(), iw);
      operands_.at(iw) = Operands::Create(sname, *scheduler_);
      operand_ports_.emplace_back(std::make_unique<SimPortIn<instr_trace_t*>>(simobject_, 2));
      operands_.at(iw)->Output.bind(operand_ports_.back().get());
      operand_out_.emplace_back(std::make_unique<SimPortOut<instr_trace_t*>>(simobject_));
      operand_out_.back()->bind(&operands_.at(iw)->Input);
    }

    // create ibuffers
    for (uint32_t i = 0; i < ibuffers_.size(); ++i) {
      ibuffers_.at(i) = std::make_unique<SimPortIn<instr_trace_t*>>(simobject_, VX_CFG_IBUF_SIZE);
    }

    // The LSU ticks ahead of the coalescer, the lane adapters and the lmem
    // switch. The switch's one-entry response buffer is drained by the LSU
    // before the coalescer or an adapter refills it, its ready being
    // combinational in the RTL.
    snprintf(sname, 100, "%s-lsu", name.c_str());
    func_units_.at((int)FUType::LSU) = SimPlatform::instance().create_object<LsuUnit>(sname, simobject_);

    // create the memory coalescer, or the lane adapter that replaces it.
    const bool dcache_coalescing = (VX_CFG_NUM_LSU_LANES > 1) && (DCACHE_WORD_SIZE > LSU_WORD_SIZE);
  #ifdef LSU_WIDE_ENABLE
    static_assert((VX_CFG_NUM_LSU_LANES > 1) && (DCACHE_WORD_SIZE > LSU_WORD_SIZE) && ((VX_CFG_NUM_LSU_LANES % 2) == 0),
                  "wide loads need the D-cache coalescer and an even LSU lane count");
  #endif
    auto& lsu_dcache_adapter = dcache_adapters_;
    lsu_dcache_adapter.resize(VX_CFG_NUM_LSU_BLOCKS);
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      snprintf(sname, 100, "%s-coalescer%d", name.c_str(), b);
      // a batch crosses the coalescer's output register, then the lane
      // adapter's request buffer, on its way to the data cache
      mem_coalescers_.at(b) = MemCoalescer::Create(sname, LSU_CHANNELS, DCACHE_CHANNELS, DCACHE_WORD_SIZE, LSU_QUEUE_OUT_SIZE, 2);
      if (!dcache_coalescing) {
        snprintf(sname, 100, "%s-lsu_dcache_adapter%d", name.c_str(), b);
        lsu_dcache_adapter.at(b) = LsuMemAdapter::Create(sname, DCACHE_CHANNELS, 1, 1);
      }
    }

    // create local memory: it takes each LSU block's warp requests whole.
    // The DXA writes and the TCU tile-buffer reads share the row-wide DMA
    // port, round-robin.
    static_assert(uint64_t(VX_CFG_LMEM_SIZE) <= (uint64_t(1) << VX_CFG_LMEM_LOG_SIZE)
               && 2 * uint64_t(VX_CFG_LMEM_SIZE) > (uint64_t(1) << VX_CFG_LMEM_LOG_SIZE),
                  "LMEM_LOG_SIZE must be clog2(LMEM_SIZE)");
  #ifdef VX_CFG_LMEM_ENABLE
    static_assert(0 == (uint64_t(VX_CFG_LMEM_SIZE) % (VX_CFG_MEM_BLOCK_SIZE * VX_CFG_LMEM_NUM_BANKS)),
                  "LMEM_SIZE must be a whole number of block rows across the banks");
    // The window ends at the next alignment boundary above its base.
    static_assert(0 == (uint64_t(VX_MEM_LMEM_BASE_ADDR) % (uint64_t(1) << VX_CFG_LMEM_LOG_SIZE)),
                  "LMEM exceeds its address window");
  #endif
    snprintf(sname, 100, "%s-lmem", name.c_str());
    local_mem_ = LocalMem::Create(sname, LocalMem::Config{
      VX_CFG_LMEM_SIZE,
      LSU_WORD_SIZE,
      VX_CFG_NUM_LSU_BLOCKS,
      LSU_CHANNELS,
      log2ceil(VX_CFG_LMEM_NUM_BANKS),
      VX_CFG_EXT_DXA_ENABLED + VX_CFG_TCU_WGMMA_ENABLED
    });

    // create lmem switch
    auto lsu = std::static_pointer_cast<LsuUnit>(func_units_.at((int)FUType::LSU));
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      snprintf(sname, 100, "%s-lmem_switch%d", name.c_str(), b);
      lmem_switch_.at(b) = LocalMemSwitch::Create(sname);
      // The LSU splits a request by address, combinationally as in the RTL,
      // into the switch's output buffers, which a request enters in the cycle
      // the LSU sends it and leaves the next.
      lsu->dc_req_out.at(b).bind(&lmem_switch_.at(b)->ReqInDC, 1);
      lsu->lmem_req_out.at(b).bind(&lmem_switch_.at(b)->ReqInLmem, 1);
      lmem_switch_.at(b)->RspOut.bind(&lsu->mem_rsp_in.at(b));
    }

    // connect lmem switch to local memory
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      lmem_switch_.at(b)->ReqOutLmem.bind(&local_mem_->ReqIn.at(b));
      local_mem_->RspOut.at(b).bind(&lmem_switch_.at(b)->RspInLmem);
    }

    // Per-channel request/response endpoints facing the dcache ports.
    std::vector<SimPortOut<MemReq>*> dc_req_out(VX_CFG_NUM_LSU_BLOCKS * DCACHE_CHANNELS);
    std::vector<SimPortIn<MemRsp>*> dc_rsp_in(VX_CFG_NUM_LSU_BLOCKS * DCACHE_CHANNELS);

    if (dcache_coalescing) {
      // connect memory coalescer; its memory side drives the dcache
      // channels directly (combinational lane fan-out/fan-in).
      for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
        lmem_switch_.at(b)->ReqOutDC.bind(&mem_coalescers_.at(b)->ReqIn);
        // the coalescer's response reaches the switch's response buffer
        // combinationally, ahead of a local-memory response
        mem_coalescers_.at(b)->RspOut.bind(&lsu->mem_rsp_in.at(b));
        for (uint32_t c = 0; c < DCACHE_CHANNELS; ++c) {
          dc_req_out.at(b * DCACHE_CHANNELS + c) = &mem_coalescers_.at(b)->ReqOut.at(c);
          dc_rsp_in.at(b * DCACHE_CHANNELS + c) = &mem_coalescers_.at(b)->RspIn.at(c);
        }
      }
    } else {
      // bypass memory coalescer: per-block lane adapter (channel-fused
      // pass-through when DCACHE_CHANNELS == 1)
      for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
        lmem_switch_.at(b)->ReqOutDC.bind(&lsu_dcache_adapter.at(b)->ReqIn);
        // A multi-channel adapter packs its response combinationally into the
        // switch's response buffer; a single-channel one passes the cache's
        // own output buffer through, which the switch then drains.
        if (DCACHE_CHANNELS > 1) {
          lsu_dcache_adapter.at(b)->RspOut.bind(&lsu->mem_rsp_in.at(b));
        } else {
          lsu_dcache_adapter.at(b)->RspOut.bind(&lmem_switch_.at(b)->RspInDC);
        }
        for (uint32_t c = 0; c < DCACHE_CHANNELS; ++c) {
          dc_req_out.at(b * DCACHE_CHANNELS + c) = &lsu_dcache_adapter.at(b)->ReqOut.at(c);
          dc_rsp_in.at(b * DCACHE_CHANNELS + c) = &lsu_dcache_adapter.at(b)->RspIn.at(c);
        }
      }
    }

    // A data-cache port carrying the cache-flush injection goes through its
    // arbiter, which buffers and registers its requests once more. A private
    // dcache takes the injection on the first port only; a shared one on every
    // port, each carrying its own token behind its stores.
    constexpr bool dcache_private = (VX_CFG_SOCKET_SIZE == VX_CFG_NUM_DCACHES);
    dcache_flush_bufs_.resize(dcache_private ? 1 : dc_req_out.size());
    for (uint32_t p = 0; p < dcache_flush_bufs_.size(); ++p) {
      snprintf(sname, 100, "%s-dcache_flush_buf%d", name.c_str(), p);
      dcache_flush_bufs_.at(p) = TxBuffer<MemReq>::Create(sname, 2);
      dc_req_out.at(p)->bind(&dcache_flush_bufs_.at(p)->In);
      dc_req_out.at(p) = &dcache_flush_bufs_.at(p)->Out;
    }

    // The first icache port does the same for the icache.
    snprintf(sname, 100, "%s-icache_flush_buf", name.c_str());
    icache_flush_buf_ = TxBuffer<MemReq>::Create(sname, 2);
    fetch_req_out_.at(0).bind(&icache_flush_buf_->In);

  #ifdef VX_CFG_VM_ENABLE
    // Per-core L1 TLB stages: hits translate in place, misses park in
    // the miss station and resolve through the shared cluster TLB/PTW
    // over the TlbMissOut/TlbFillIn channels (bound at cluster level).
    uint32_t cores_per_cluster = NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
    uint32_t local_core = simobject_->id() % cores_per_cluster;
    snprintf(sname, 100, "%s-dcache_mmu", name.c_str());
    dcache_mmu_ = Mmu::Create(sname, VX_CFG_DCACHE_NUM_REQS,
                              VX_CFG_DTLB_SIZE, local_core * 2 + 0, false,
                              false, true, false, true);

    // Per-core icache MMU, one port per frontend slice. Fetch's ports are bound
    // to its upstream side; the downstream side is the Core's icache ports
    // below.
    snprintf(sname, 100, "%s-icache_mmu", name.c_str());
    icache_mmu_ = Mmu::Create(sname, ICACHE_NUM_REQS,
                              VX_CFG_ITLB_SIZE, local_core * 2 + 1, true,
                              false, true, false, true);

    // LSU memory side -> dcache MMU -> core's dcache port
    for (uint32_t p = 0; p < VX_CFG_NUM_LSU_BLOCKS * DCACHE_CHANNELS; ++p) {
      dc_req_out.at(p)->bind(&dcache_mmu_->ReqIn.at(p));
      dcache_mmu_->RspOut.at(p).bind(dc_rsp_in.at(p));
      simobject_->dcache_req_out.at(p) = &dcache_mmu_->ReqOut.at(p);
      simobject_->dcache_rsp_in.at(p) = &dcache_mmu_->RspIn.at(p);
    }

    // icache MMU downstream side -> core's icache ports. Upstream side is
    // bound to fetch's ports.
    for (uint32_t f = 0; f < ICACHE_NUM_REQS; ++f) {
      if (f != 0) {
        fetch_req_out_.at(f).bind(&icache_mmu_->ReqIn.at(f));
      }
      icache_mmu_->RspOut.at(f).bind(&fetch_rsp_in_.at(f));
      simobject_->icache_req_out.at(f) = &icache_mmu_->ReqOut.at(f);
      simobject_->icache_rsp_in.at(f) = &icache_mmu_->RspIn.at(f);
    }
    icache_flush_buf_->Out.bind(&icache_mmu_->ReqIn.at(0));
  #else
    // No-VM: direct passthrough.
    for (uint32_t p = 0; p < VX_CFG_NUM_LSU_BLOCKS * DCACHE_CHANNELS; ++p) {
      simobject_->dcache_req_out.at(p) = dc_req_out.at(p);
      simobject_->dcache_rsp_in.at(p) = dc_rsp_in.at(p);
    }
    for (uint32_t f = 0; f < ICACHE_NUM_REQS; ++f) {
      simobject_->icache_req_out.at(f) = (f == 0) ? &icache_flush_buf_->Out : &fetch_req_out_.at(f);
      simobject_->icache_rsp_in.at(f) = &fetch_rsp_in_.at(f);
    }
  #endif

    // initialize execute units. A full-bandwidth ALU or FPU takes its op
    // straight off the dispatch queue, in the cycle the queue releases it, so
    // it is created (and ticks) after its dispatcher; the others take their
    // input before the dispatcher fills it in the same cycle.
    auto create_alu = [&]() {
      snprintf(sname, 100, "%s-alu", name.c_str());
      func_units_.at((int)FUType::ALU) = SimPlatform::instance().create_object<AluUnit>(sname, simobject_);
    };
    auto create_fpu = [&]() {
      snprintf(sname, 100, "%s-fpu", name.c_str());
      func_units_.at((int)FUType::FPU) = SimPlatform::instance().create_object<FpuUnit>(sname, simobject_);
    };
    if (AluUnit::kGather) {
      create_alu();
    }
    if (FpuUnit::kGather) {
      create_fpu();
    }
    snprintf(sname, 100, "%s-sfu", name.c_str());
    func_units_.at((int)FUType::SFU) = SimPlatform::instance().create_object<SfuUnit>(sname, simobject_, *scheduler_, perf_stats_);
    std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU))->warp_ctl_out.bind(&simobject_->warp_ctl_in);
    std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU))->bar_req_out.bind(&scheduler_->barrier_unit().req_in);
    simobject_->pending_alm_empty_out.bind(&std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU))->pending_alm_empty_in);
    scheduler_->barrier_unit().unlock_out.bind(&simobject_->bar_unlock_in);
    std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU))->sched_unlock_out.bind(&simobject_->sched_unlock_in);
    std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU))->sched_csr_wr_out.bind(&simobject_->sched_csr_wr_in);
    // The drained level is combinational from the LSU's queue state; the SFU,
    // created after the LSU, sees it in the cycle the LSU drives it.
    lsu->drained_out.bind(&std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU))->lsu_drained_in, 0);
#ifdef VX_CFG_EXT_TCU_ENABLE
    snprintf(sname, 100, "%s-tcu", name.c_str());
    tcu_unit_ = SimPlatform::instance().create_object<TcuUnit>(sname, simobject_, *scheduler_);
    func_units_.at((int)FUType::TCU) = tcu_unit_;
#ifdef VX_CFG_TCU_TMEM_ENABLE
    tcu_unit_->bar_arrive_out.bind(&scheduler_->barrier_unit().tcu_arrive_in);
#endif
#ifdef VX_CFG_TCU_WGMMA_ENABLE
    // Created after the TCU so it ticks after it: a fill the TCU starts sends
    // its first read in the same cycle, seen by the LMEM the next.
    snprintf(sname, 100, "%s-tcu-tbuf", name.c_str());
    tcu_unit_->set_tbuf(TcuTbuf::Create(sname));
    // Bind the TCU tile-buffer subsystem (TcuTbuf) to the LMEM DMA port,
    // as the client after the DXA.
    {
      auto& tbuf = tcu_unit_->tbuf();
      uint32_t base = VX_CFG_EXT_DXA_ENABLED * LocalMem::DMA_PORTS;
      for (uint32_t p = 0; p < LocalMem::DMA_PORTS; ++p) {
        tbuf->lmem_req_out.at(p).bind(&local_mem_->DmaInputs.at(base + p));
        local_mem_->DmaOutputs.at(base + p).bind(&tbuf->lmem_rsp_in.at(p));
      }
    }
#endif
#ifdef TCU_META_ENABLE
    // Bind the TCU metadata AGU ports to the LSU client ports.
    {
      auto lsu = std::static_pointer_cast<LsuUnit>(func_units_.at((int)FUType::LSU));
      for (uint32_t p = 0; p < TCU_AGU_PORTS; ++p) {
        tcu_unit_->agu_req_out.at(p).bind(&lsu->TcuReqIn.at(p));
        lsu->TcuRspOut.at(p).bind(&tcu_unit_->agu_rsp_in.at(p));
      }
    }
#endif
#endif

    // initialize dispatchers after the buffered units they feed, so such a
    // unit takes its input before the dispatcher fills it in the same cycle.
    {
      // A reduced-width ALU or FPU takes the op through its lane-dispatch
      // buffer; a full-bandwidth one takes it as the queue releases it.
      uint32_t alu_dly = AluUnit::kGather ? 1 : 0;
      uint32_t fpu_dly = FpuUnit::kGather ? 1 : 0;
      dispatchers_.at((int)FUType::ALU) = SimPlatform::instance().create_object<Dispatcher>(name.c_str(), simobject_, VX_CFG_DISPATCH_QUEUE_SIZE, VX_CFG_NUM_ALU_BLOCKS, VX_CFG_NUM_ALU_LANES, alu_dly);
      dispatchers_.at((int)FUType::FPU) = SimPlatform::instance().create_object<Dispatcher>(name.c_str(), simobject_, VX_CFG_DISPATCH_QUEUE_SIZE, VX_CFG_NUM_FPU_BLOCKS, VX_CFG_NUM_FPU_LANES, fpu_dly);
      dispatchers_.at((int)FUType::LSU) = SimPlatform::instance().create_object<Dispatcher>(name.c_str(), simobject_, VX_CFG_DISPATCH_QUEUE_SIZE, VX_CFG_NUM_LSU_BLOCKS, VX_CFG_NUM_LSU_LANES, 1);
      dispatchers_.at((int)FUType::SFU) = SimPlatform::instance().create_object<Dispatcher>(name.c_str(), simobject_, VX_CFG_DISPATCH_QUEUE_SIZE, VX_CFG_NUM_SFU_BLOCKS, VX_CFG_NUM_SFU_LANES, 1);
    #ifdef VX_CFG_EXT_TCU_ENABLE
      dispatchers_.at((int)FUType::TCU) = SimPlatform::instance().create_object<Dispatcher>(name.c_str(), simobject_, VX_CFG_DISPATCH_QUEUE_SIZE, VX_CFG_NUM_TCU_BLOCKS, VX_CFG_NUM_TCU_LANES, 1);
    #endif
      for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
        release_ports_.emplace_back(std::make_unique<SimPortIn<instr_trace_t*>>(simobject_, VX_CFG_ISSUE_WIDTH));
        dispatchers_.at(fu)->ReleaseOut.bind(release_ports_.back().get());
        dispatch_out_.emplace_back(std::make_unique<SimPortOutArray<instr_trace_t*>>(simobject_, VX_CFG_ISSUE_WIDTH));
        for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
          dispatch_out_.back()->at(iw).bind(&dispatchers_.at(fu)->Inputs.at(iw));
        }
      }
      if (!AluUnit::kGather) {
        create_alu();
        auto& dispatch = dispatchers_.at((int)FUType::ALU);
        dispatch->set_release_on_accept();
        std::static_pointer_cast<AluUnit>(func_units_.at((int)FUType::ALU))->ReleaseOut.bind(release_ports_.at((int)FUType::ALU).get());
      }
      if (!FpuUnit::kGather) {
        create_fpu();
        auto& dispatch = dispatchers_.at((int)FUType::FPU);
        dispatch->set_release_on_accept();
        std::static_pointer_cast<FpuUnit>(func_units_.at((int)FUType::FPU))->ReleaseOut.bind(release_ports_.at((int)FUType::FPU).get());
      }
      std::static_pointer_cast<AluUnit>(func_units_.at((int)FUType::ALU))->branch_ctl_out.bind(&simobject_->branch_ctl_in);
      // The CSR unit holds the FP CSRs and mtvec: the FPU reads frm and sends
      // its results' exception flags, and the scheduler reads mtvec.
      auto sfu = std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU));
      auto fpu = std::static_pointer_cast<FpuUnit>(func_units_.at((int)FUType::FPU));
      fpu->set_csr_unit(&sfu->csr_unit());
      fpu->fflags_out.bind(&sfu->fflags_in);
      scheduler_->set_csr_unit(&sfu->csr_unit());
      for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
        auto& dispatch = dispatchers_.at(fu);
        auto& func_unit = func_units_.at(fu);
        for (uint32_t b = 0; b < func_unit->num_blocks(); ++b) {
          dispatch->Outputs.at(b).bind(&func_unit->input(b));
        }
      }
    }

    // commit queues — per-iw, per-FU staging fed at runtime in commit() by
    // routing per-block FU outputs on trace->wid (no static binding because
    // the iw is not knowable at setup time when NUM_*_BLOCKS <
    // VX_CFG_ISSUE_WIDTH). Selection happens inside commit() itself so a
    // granted beat retires one registered stage after the FU presents it.
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      auto& queues = commit_queues_.emplace_back();
      for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
        // A unit's lane gather holds two results. The LSU's, the SFU's, the
        // FPU's and the TCU's cross one register into it; the ALU's crosses
        // two and takes a third slot so that it still retires one result per
        // cycle.
        uint32_t capacity = commit_single_hop(fu) ? 2 : 3;
        queues.emplace_back(std::make_unique<SimPortIn<instr_trace_t*>>(simobject_, capacity));
        if (fu == (uint32_t)FUType::LSU) {
          // the LSU's gather buffer registers its ready, as its result path's
          // buffers do
          queues.back()->set_registered_ready(true);
        }
      }
    }
  #ifdef VX_CFG_EXT_TCU_ENABLE
    // one TCU block per issue slot, as VX_tcu_unit requires
    static_assert(VX_CFG_NUM_TCU_BLOCKS == VX_CFG_ISSUE_WIDTH, "one TCU block per issue slot");
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      tcu_stall_out_.emplace_back(std::make_unique<SimPortOut<uint64_t>>(simobject_));
      tcu_stall_out_.back()->bind(&tcu_unit_->result_stall_in.at(b));
    }
  #endif
    gather_holds_.resize(VX_CFG_ISSUE_WIDTH, std::vector<GatherHold>((uint32_t)FUType::Count));

    if (PcProf::enabled()) {
      pc_prof_ = std::make_unique<PcProfTable>(VX_CFG_NUM_WARPS);
    }

    this->reset();
  }

  PcProfTable* pc_prof() const { return pc_prof_.get(); }

  void reset() {
    for (auto& arb : ibuffer_arbs_) {
      arb.reset();
    }
    for (auto& fc : fu_credits_) {
      std::fill(fc.begin(), fc.end(), 0);
    }
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      fu_full_.at(iw).reset();
      fu_full_seen_.at(iw).reset();
    }
    std::fill(issue_lock_owner_.begin(), issue_lock_owner_.end(), kLockOpen);
    std::fill(issue_yield_.begin(), issue_yield_.end(), kNoYield);
    std::fill(last_issue_.begin(), last_issue_.end(), 0);

    std::fill(pending_instrs_.begin(), pending_instrs_.end(), 0);
    std::fill(pending_alm_empty_sent_.begin(), pending_alm_empty_sent_.end(), true);
    pending_total_ = 0;
    pending_ifetches_ = 0;

    for (auto& holds : gather_holds_) {
      std::fill(holds.begin(), holds.end(), GatherHold());
    }

    std::fill(ibuf_inflight_.begin(), ibuf_inflight_.end(), 0);
  #if VX_CFG_ICACHE_L0_LINES != 0
    for (auto& l0 : l0_) {
      assert(l0.out.empty());
      l0.pf_want = false;
      l0.pf_inflight = false;
      l0.ipf_want = false;
      l0.ipf_sent = {};
      l0.ipf_conf = 0;
      l0.hit_waited = false;
      assert(l0.reqq.empty());
    }
    std::fill(burst_kill_.begin(), burst_kill_.end(), false);
  #endif
    std::fill(ibuf_full_r_.begin(), ibuf_full_r_.end(), false);
    std::fill(ibuf_count_.begin(), ibuf_count_.end(), 0);
    std::fill(ibuf_count_r_.begin(), ibuf_count_r_.end(), 0);
    std::fill(ibuf_pops_.begin(), ibuf_pops_.end(), 0);
    std::fill(ibuf_pops_r_.begin(), ibuf_pops_r_.end(), 0);
    std::fill(seq_macro_.begin(), seq_macro_.end(), nullptr);
    std::fill(seq_busy_.begin(), seq_busy_.end(), false);
    ibuf_any_full_ = false;
    queue_flags_idle_ = false;

    // perf_stats_ deliberately survives: these are the MPM counters, which
    // accumulate from device reset. A kernel launch re-enters reset() here but
    // does not reset the hardware, so clearing them would make each dump report
    // only the last launch -- an app that dumps between launches would then see
    // per-launch counts where the device reports a running total.
  }

  void tick() {
  #if !defined(VX_CFG_EXT_C_ENABLE)
    if (this->quiescent()) {
      this->idle_tick();
      return;
    }
    queue_flags_idle_ = false;
  #endif
    this->commit();
    this->return_dispatch_credits();
    this->issue();
    this->update_queue_full();
    this->decode();
    this->fetch();
    this->schedule();

    // The cycle counter advances only while the core has work -- a CTA
    // launching, a warp active, or an instruction in flight -- so cycles it
    // spends idle before its first CTA, after its last warp, or while the host
    // moves data are not charged to it.
    if (scheduler_->running() || pending_total_ != 0) {
      ++perf_stats_.cycles;
    }

    // The SFU's WSYNC sees each warp's level from the cycle after it settles.
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
      bool alm_empty = (pending_instrs_[w] <= 1);
      if (alm_empty != pending_alm_empty_sent_[w]) {
        simobject_->pending_alm_empty_out.send(WarpLevel{w, alm_empty}, 1);
        pending_alm_empty_sent_[w] = alm_empty;
      }
    }
    DPN(2, std::flush);
  }

  // Nothing resident, in flight, arriving or left to clock in: no warp, CTA,
  // fragment wave or spawn to start, no instruction between schedule and
  // commit, no instruction fetch or LSU request outstanding, no warp-control,
  // branch or barrier message waiting, no dispatch credit to return and no
  // instruction-buffer full flag set. A tick then changes nothing but the
  // counters idle_tick() advances, as the full one would. (A core with the
  // compressed-instruction decompressor, which can hold a refetch of its own,
  // always takes the full tick.)
  bool quiescent() const {
    if (pending_total_ != 0 || pending_ifetches_ != 0 || ibuf_any_full_
     || !scheduler_->settled() || this->running()) {
      return false;
    }
    if (simobject_->branch_ctl_in.size() != 0 || simobject_->warp_ctl_in.size() != 0
     || simobject_->bar_unlock_in.size() != 0 || simobject_->sched_unlock_in.size() != 0
     || simobject_->sched_csr_wr_in.size() != 0) {
      return false;
    }
    for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
      if (dispatchers_.at(fu)->ReleaseOut.size() != 0) {
        return false;
      }
    }
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
      if (ibuf_inflight_[w] != 0) {
        return false;
      }
    }
    return true;
  }

  // The full tick of a quiescent core, as far as it shows: schedule() counts
  // the (inactive) warps and an idle cycle, and update_queue_full() re-derives
  // the dispatch-queue flags from the unchanged credits. Every other stage
  // finds its inputs empty, and busy() is false, so the cycle is not charged.
  void idle_tick() {
    perf_stats_.ifetch_latency += pending_ifetches_;
    perf_stats_.active_warps += scheduler_->active_warps().count();
    perf_stats_.stalled_warps += scheduler_->stalled_warps().count();
    ++perf_stats_.sched_idle;
    // The credits do not change while the core is quiescent, so after one
    // update the flags hold still.
    if (!queue_flags_idle_) {
      this->update_queue_full();
      queue_flags_idle_ = true;
    }
  }

  bool busy() const {
    return scheduler_->active_warps().any()
        || pending_total_ != 0
        || scheduler_->cta_dispatcher()->running();
  }

  // ----- Pipeline stages (private) -----

  // Abort when a warp's staged instruction has not issued for STALL_TIMEOUT
  // cycles, naming the registers it still waits on.
  void check_issue_timeout(uint32_t iw, uint32_t wid, instr_trace_t* trace) {
    uint64_t staged = std::max(last_issue_.at(wid), trace->ibuf_time);
    uint64_t stall_cycles = SimPlatform::instance().cycles() - staged;
    if (stall_cycles < VX_DBG_STALL_TIMEOUT) {
      return;
    }
    std::cerr << "*** " << simobject_->name() << " issue timeout: wid=" << wid
              << " (issue" << iw << "), PC=0x" << std::hex << trace->PC << std::dec
              << ", tmask=" << trace->tmask << " (lane 0 first), cycles=" << stall_cycles
              << ", inuse={";
    if (scoreboard_->in_use(trace)) {
      auto uses = scoreboard_->get_uses(trace);
      for (uint32_t j = 0; j < uses.size(); ++j) {
        auto& use = uses.at(j);
        std::cerr << (j ? ", " : "") << use.reg_type << use.reg_id << " (#" << use.uuid << ")";
      }
    }
    std::cerr << "}, " << *trace << std::endl;
    std::abort();
  }

  void schedule() {
    // profiling
    perf_stats_.active_warps += scheduler_->active_warps().count();
    perf_stats_.stalled_warps += scheduler_->stalled_warps().count();

    scheduler_->schedule_begin();

    // Each frontend slice picks among its own warps whose ibuffer is not full; a
    // buffer is full at exactly IBUF_SIZE entries, a flag registered at the end
    // of the previous cycle. With an L1, once every warp's buffer is full any
    // ready warp may fetch, its instruction waiting at decode; not with the L0,
    // whose output buffer it would hold, and with it every slice's icache
    // responses.
    bool all_full = (VX_CFG_ICACHE_ENABLED || VX_CFG_DCACHE_ENABLED) && (VX_CFG_ICACHE_L0_LINES == 0);
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS && all_full; ++w) {
      all_full = ibuf_full_r_.at(w);
    }
    // the cycle is idle when no slice has a warp to fetch, its latch free or not
    bool any_cand = false;
    for (uint32_t f = 0; f < VX_CFG_FETCH_WIDTH; ++f) {
      auto& fetch_latch = fetch_latch_.at(f);
      WarpMask warp_mask;
      for (uint32_t w = f; w < VX_CFG_NUM_WARPS; w += VX_CFG_FETCH_WIDTH) {
        if (all_full || !ibuf_full_r_.at(w)) {
          warp_mask.set(w);
        }
      }

      if (fetch_latch->full()) {
        any_cand |= scheduler_->has_ready(warp_mask);
        continue;
      }

      auto trace = scheduler_->schedule(warp_mask);
      if (trace == nullptr) {
        continue;
      }
      any_cand = true;

      fetch_latch->push(trace, 1);
      DT(3, simobject_->name() << "-pipeline schedule: " << *trace);
      this->pending_add(trace->wid);
      ++ibuf_inflight_.at(trace->wid);
      perf_stats_.issued_warps += 1;
      perf_stats_.issued_threads += trace->tmask.count();
    }
    if (!any_cand) {
      ++perf_stats_.sched_idle;
    }
    ibuf_any_full_ = false;
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
      ibuf_full_r_.at(w) = (ibuf_inflight_.at(w) >= VX_CFG_IBUF_SIZE);
      ibuf_count_r_.at(w) = ibuf_count_.at(w);
      ibuf_pops_r_.at(w) = ibuf_pops_.at(w);
      ibuf_pops_.at(w) = 0;
      ibuf_any_full_ |= ibuf_full_r_.at(w);
    }

    scheduler_->schedule_end();
  }

  void fetch() {
    perf_stats_.ifetch_latency += pending_ifetches_;
  #if VX_CFG_ICACHE_L0_LINES != 0
    this->fetch_l0();
  #else
    for (uint32_t f = 0; f < VX_CFG_FETCH_WIDTH; ++f) {
      this->fetch_slice(f);
    }
  #endif
  }

  // Frontend slice f: its icache response into its decode latch, then its next
  // fetch request out of its fetch latch, on icache port f.
  void fetch_slice(uint32_t f) {
    auto& fetch_latch    = *fetch_latch_.at(f);
    auto& decode_latch   = *decode_latch_.at(f);
    auto& pending_icache = pending_icache_.at(f);
  #ifdef VX_CFG_EXT_C_ENABLE
    auto& decompressor   = decompressors_.at(f);
  #endif

    auto& icache_rsp = fetch_rsp_in_.at(f);
    auto& icache_req = fetch_req_out_.at(f);

    // handle icache response — extract instruction word from the TLM line payload
    if (!icache_rsp.empty()){
      auto& mem_rsp = icache_rsp.peek();
      auto trace = pending_icache.at(mem_rsp.tag);
      assert(mem_rsp.data && "icache response must carry line payload");

      // The decode latch stands for the decoder's input: an instruction its
      // warp's buffer cannot take waits there, in front of the responses
      // behind it.
    #ifdef VX_CFG_EXT_C_ENABLE
      // Decompressor classifies the rsp: emit-ready (sets trace->code) or
      // queues a refetch internally for cross-word 32-bit completion.
      bool emit = decompressor->on_icache_rsp(trace, *mem_rsp.data);
      bool progressed = !emit || try_stage(decode_latch, trace, 1);
      if (emit && progressed) {
        decompressor->on_emit(trace);
      }
    #else
      bool emit = true;
      bool progressed = false;
      if (try_stage(decode_latch, trace, 1)) {
        this->fill_code(trace, mem_rsp.data->data());
        progressed = true;
      }
    #endif
      if (progressed) {
        if (emit) {
          DP(1, "Fetch: code=0x" << std::hex << trace->code << std::dec << ", cid=" << trace->cid
                 << ", wid=" << trace->wid << ", tmask=" << trace->tmask
                 << ", PC=0x" << std::hex << trace->PC << " (#" << std::dec << trace->uuid << ")");
        }
        DT(3, simobject_->name() << " icache-rsp: addr=0x" << std::hex << trace->PC << ", tag=0x" << mem_rsp.tag << std::dec << ", " << *trace);
        pending_icache.release(mem_rsp.tag);
        icache_rsp.pop();
        --pending_ifetches_;
      }
    }

    // send icache request — under EXT_C the FSM drains pending refetches
    // (cross-word completions) before fresh schedule traces.
    instr_trace_t* trace = nullptr;
    Word           req_addr = 0;
  #ifdef VX_CFG_EXT_C_ENABLE
    bool           from_refetch = false;
    {
      auto pick = decompressor->pick_request(fetch_latch.empty() ? nullptr
                                                              : fetch_latch.peek());
      trace        = pick.trace;
      req_addr     = pick.addr;
      from_refetch = pick.from_refetch;
    }
  #else
    if (!fetch_latch.empty()) {
      trace    = fetch_latch.peek();
      req_addr = trace->PC;
    }
  #endif
    if (trace == nullptr)
      return;


    // Avoid leaking icache tags when the request port back-pressures.
    if (pending_icache.full()) {
      ++perf_stats_.fetch_stalls;
      return;
    }

    MemReq mem_req;
    // Address goes downstream as VA. The icache MMU (under VX_CFG_VM_ENABLE)
    // substitutes PA before forwarding; with VM off, this is just the PA.
    mem_req.addr  = req_addr;
    // op defaults to MemOp::LD — icache request is a load.
    uint32_t tag = pending_icache.allocate(trace);
    mem_req.tag   = tag;
    mem_req.hart_id   = trace->cid;
    mem_req.uuid  = trace->uuid;
    if (icache_req.try_send(mem_req, 1)) {
      DT(3, simobject_->name() << " icache-req: addr=0x" << std::hex << mem_req.addr << ", tag=0x" << mem_req.tag << std::dec << ", " << *trace);
    #ifdef VX_CFG_EXT_C_ENABLE
      decompressor->commit_request(from_refetch);
      if (!from_refetch) { fetch_latch.pop(); }
    #else
      fetch_latch.pop();
    #endif
      ++perf_stats_.ifetches;
      ++pending_ifetches_;
    } else {
      pending_icache.release(tag);
      ++perf_stats_.fetch_stalls;
    }
  }

#ifndef VX_CFG_EXT_C_ENABLE
  // The instruction word at trace->PC in its fetched line, and the word fused
  // with it.
  void fill_code(instr_trace_t* trace, const uint8_t* line) {
    uint32_t offset = trace->PC & (VX_CFG_MEM_BLOCK_SIZE - 1);
    std::memcpy(&trace->code, line + offset, sizeof(uint32_t));
  #ifdef VX_CFG_EXT_RWIN_ENABLE
    // A vx_rwin or vx_rpfx fuses with the next word of its line when the L0
    // holds the line, else with the next word of its 8-byte fetch word, as in
    // the RTL (RWIN_NO_FUSE: never). RWIN_PREFIX64_STUDY fuses every vx_rpfx,
    // to model 64-bit instructions.
    trace->code2 = 0;
    [[maybe_unused]] auto rw = Decoder::decode_rwin(trace->code);
  #if defined(RWIN_PREFIX64_STUDY)
    bool fuse = rw.prefix;
  #else
    bool fuse = false;
  #endif
  #if !defined(RWIN_NO_FUSE)
  #if VX_CFG_ICACHE_L0_LINES != 0
    fuse |= rw.valid;
  #else
    fuse |= rw.valid && (offset & 4) == 0;
  #endif
  #endif
    if (fuse && offset + 2 * sizeof(uint32_t) <= VX_CFG_MEM_BLOCK_SIZE) {
      std::memcpy(&trace->code2, line + offset + 4, sizeof(uint32_t));
      if (Decoder::decode_rwin(trace->code2).valid) {
        trace->code2 = 0;
      }
    }
  #endif
  }
#endif

#if VX_CFG_ICACHE_L0_LINES != 0
  // ---------------------------------------------------------------------------
  // Fetch with an L0 per slice: whole icache lines, filled through one icache
  // port per core (or one per slice). Each slice's two-entry output buffer is
  // decode's only source, so every handshake into it is a registered one. The
  // front entry, once delivered, becomes the next instruction (a burst), into
  // the next line too when the L0 holds it; decode keeps the warp locked
  // until the last one, and drops the one behind a stalling instruction.
  // Besides the next line for the L0, a slice asks the icache for a line
  // further ahead while its prefetches keep missing there, so straight-line
  // code larger than the icache streams in.
  // ---------------------------------------------------------------------------

  // an output-buffer entry: its instruction, the L0 way holding its line, the
  // way holding the line after it as looked up when the entry was written (-1:
  // none), how far into a burst it is, the cycle it reaches decode, and whether
  // it continues a burst
  struct L0Entry {
    instr_trace_t* trace;
    uint32_t way;
    int nx;
    uint32_t burst;
    uint64_t ready;
    bool cont;
  };
  static constexpr uint32_t L0_PF_TAG     = 0x80000000u;
  static constexpr uint32_t L0_IPF_TAG    = 0x40000000u;
  static constexpr uint32_t L0_SLICE_SHIFT = 16;
  static constexpr uint32_t L0_STAMP_MASK  = 0xf;

  int l0_lookup(uint32_t f, Word pc) const {
    Word tag = pc / VX_CFG_MEM_BLOCK_SIZE;
    auto& lines = l0_.at(f).lines;
    for (uint32_t w = 0; w < lines.size(); ++w) {
      if (lines[w].valid && lines[w].tag == tag)
        return w;
    }
    return -1;
  }

  // the way holding the line an icache response brings
  uint32_t l0_install(uint32_t f, Word pc, const uint8_t* line) {
    int found = this->l0_lookup(f, pc);
    if (found >= 0)
      return found;
    auto& l0 = l0_.at(f);
    uint32_t w = l0.victim;
    // a line an entry continues into is gone once its way is replaced
    for (auto& e : l0.out) {
      if (e.nx == int(w))
        e.nx = -1;
    }
    auto& l = l0.lines.at(w);
    l.valid = true;
    l.tag = pc / VX_CFG_MEM_BLOCK_SIZE;
    std::memcpy(l.data.data(), line, VX_CFG_MEM_BLOCK_SIZE);
    l0.victim = (w + 1) % VX_CFG_ICACHE_L0_LINES;
    return w;
  }

  // the entry, once delivered, continues with the next instruction of its line
  bool l0_burstable(uint32_t f, const L0Entry& e) const {
    if (e.burst + 1 >= L0_BURST)
      return false;
    // the warp's ibuffer has a free slot (registered); the burst takes it as
    // it is made, so its instruction never waits at decode holding the output
    // buffer, and with it every slice's icache responses
    if (ibuf_full_r_.at(e.trace->wid))
      return false;
    auto& l = l0_.at(f).lines.at(e.way);
    Word line = e.trace->PC / VX_CFG_MEM_BLOCK_SIZE;
    Word next = e.trace->PC + (e.trace->code2 ? 8 : 4);
    if (!(l.valid && l.tag == line))
      return false;
    return next / VX_CFG_MEM_BLOCK_SIZE == line || e.nx >= 0;
  }

  // the icache prefetch: L0_IPF_DIST lines past a line a fetch or a burst
  // enters, unless it is one of the last two sent; only while recent L0
  // prefetches came back late, i.e. missed the icache
  template <typename L> void ipf_note(L& l0, Word line, bool& noted) {
    if (l0.ipf_conf == 0)
      return;
    Word t = line + L0_IPF_DIST;
    for (auto& e : l0.ipf_sent) {
      if (e.first && e.second == t)
        return;
    }
    l0.ipf_want = true;
    l0.ipf_line = t;
    noted = true;
  }

  void fetch_l0() {
    uint64_t now = SimPlatform::instance().cycles();
    constexpr uint32_t FW = VX_CFG_FETCH_WIDTH;
    static_assert(ICACHE_NUM_REQS == 1, "the slices share one icache port");

    auto& icache_rsp  = fetch_rsp_in_.at(0);
    auto& icache_req  = fetch_req_out_.at(0);

    // what the registered handshakes see this cycle: each slice's output
    // buffer, whether its front bursts, whether a fetch response for it waits,
    // and its prefetch state
    std::array<uint32_t, FW> occ;
    std::array<bool, FW> bursting, rsp_waiting, pf_want, pf_present, ipf_want;
    std::array<Word, FW> ipf_line;
    std::array<bool, FW> xwant{}, ipf_noted{}, ipf_fired{};
    std::array<Word, FW> pf_want_line;
    std::array<uint32_t, FW> reqq_size;
    for (uint32_t f = 0; f < FW; ++f) {
      auto& l0 = l0_.at(f);
      occ[f] = l0.out.size();
      reqq_size[f] = l0.reqq.size();
      bursting[f] = !l0.out.empty() && this->l0_burstable(f, l0.out.front());
      // a burst yields to a fetch that hit and waited last cycle
      bursting[f] = bursting[f] && !l0.hit_waited;
      rsp_waiting[f] = false;
      pf_want[f] = l0.pf_want;
      pf_want_line[f] = l0.pf_want_line;
      ipf_want[f] = l0.ipf_want;
      ipf_line[f] = l0.ipf_line;
      pf_present[f] = l0.pf_want && this->l0_lookup(f, l0.pf_want_line * VX_CFG_MEM_BLOCK_SIZE) >= 0;
    }
    if (!icache_rsp.empty() && !(icache_rsp.peek().tag & L0_PF_TAG)) {
      rsp_waiting[icache_rsp.peek().tag >> L0_SLICE_SHIFT] = true;
    }

    // 1. each slice delivers its front entry; once delivered it becomes the
    // next instruction of its line while it bursts
    for (uint32_t f = 0; f < FW; ++f) {
      auto& l0 = l0_.at(f);
      if (l0.out.empty() || l0.out.front().ready > now)
        continue;
      auto& e = l0.out.front();
      // a burst's next instruction waits for decode to take the one ahead of
      // it, which may stall its warp and kill the burst
      if (e.cont && !decode_latch_.at(f)->empty())
        continue;
      auto trace = e.trace;
      uint32_t wid = trace->wid;
      if (e.cont && burst_kill_.at(wid)) {
        // the instruction ahead of it holds the warp until it resolves
        burst_kill_.at(wid) = false;
        assert(ibuf_inflight_.at(wid) > 0);
        --ibuf_inflight_.at(wid);
        DT(3, simobject_->name() << " l0-burst-drop: addr=0x" << std::hex << trace->PC << std::dec << ", " << *trace);
        this->pending_remove(wid);
        trace->~instr_trace_t();
        trace_pool_.deallocate(trace, 1);
        l0.out.pop_front();
        continue;
      }
      if (!try_stage(*decode_latch_.at(f), trace, 1)) {
        ++perf_stats_.ibuf_stalls;
        continue;
      }
      DT(3, simobject_->name() << " l0-out: addr=0x" << std::hex << trace->PC << std::dec << ", " << *trace);
      if (bursting[f]) {
        auto nt = trace_pool_.allocate(1);
        new (nt) instr_trace_t(trace->uuid + 1);
        nt->cid        = trace->cid;
        nt->wid        = wid;
        nt->cta_id     = trace->cta_id;
        nt->tmask      = trace->tmask;
        nt->PC         = trace->PC + (trace->code2 ? 8 : 4);
        uint32_t nway = e.way;
        int nnx = e.nx;
        Word nline = nt->PC / VX_CFG_MEM_BLOCK_SIZE;
        if (nline != trace->PC / VX_CFG_MEM_BLOCK_SIZE) {
          // the burst enters the next line: it asks for the one after, as a fetch would
          nway = uint32_t(e.nx);
          nnx = this->l0_lookup(f, (nline + 1) * VX_CFG_MEM_BLOCK_SIZE);
          if (nnx < 0
           && !(l0.pf_inflight && l0.pf_line == nline + 1)) {
            xwant[f] = true;
            l0.pf_want_line = nline + 1;
          }
          this->ipf_note(l0, nline, ipf_noted[f]);
        }
        this->fill_code(nt, l0.lines.at(nway).data.data());
        trace->burst_more = true;
        this->pending_add(wid);
        ++ibuf_inflight_.at(wid);
        e = {nt, nway, nnx, e.burst + 1, now + 1, true};
      } else {
        l0.out.pop_front();
      }
    }

    // 2. each slice looks up its scheduled fetch: a hit enters the output
    // buffer when the registered state lets it; a miss asks for the icache.
    // The lookup also names the line to prefetch next.
    std::array<instr_trace_t*, FW> miss{};
    std::array<bool, FW> want_set{};
    std::array<bool, FW> hit_waits{};
    for (uint32_t f = 0; f < FW; ++f) {
      auto& fetch_latch = *fetch_latch_.at(f);
      if (fetch_latch.empty())
        continue;
      auto trace = fetch_latch.peek();
      auto& l0 = l0_.at(f);
      Word next_line = trace->PC / VX_CFG_MEM_BLOCK_SIZE + 1;
      this->ipf_note(l0, next_line - 1, ipf_noted[f]);
      int next_way = this->l0_lookup(f, next_line * VX_CFG_MEM_BLOCK_SIZE);
      if (next_way < 0
       && !(l0.pf_inflight && l0.pf_line == next_line)) {
        want_set[f] = true;
        l0.pf_want_line = next_line;
      }
      int way = this->l0_lookup(f, trace->PC);
      if (way < 0) {
        miss[f] = trace;
        continue;
      }
      if (occ[f] > 1 || rsp_waiting[f] || bursting[f]) {
        ++perf_stats_.fetch_stalls;
        hit_waits[f] = true;
        continue;
      }
      this->fill_code(trace, l0.lines.at(way).data.data());
      l0.out.push_back({trace, uint32_t(way), next_way, 0, now + 1, false});
      fetch_latch.pop();
    }

    // 3. the icache response: a prefetch installs its line; a fetch enters its
    // slice's output buffer while the buffer is not full
    if (!icache_rsp.empty()) {
      auto& mem_rsp = icache_rsp.peek();
      uint32_t f = (mem_rsp.tag & ~(L0_PF_TAG | L0_IPF_TAG)) >> L0_SLICE_SHIFT;
      auto& l0 = l0_.at(f);
      if (mem_rsp.tag & L0_PF_TAG) {
        // a prefetch back late (two or more 16-cycle ticks) missed the icache
        bool late = ((this->l0_tick(now) - mem_rsp.tag) & L0_STAMP_MASK) >= 2;
        l0.ipf_conf = late ? 3 : (l0.ipf_conf ? l0.ipf_conf - 1 : 0);
      }
      if (mem_rsp.tag & L0_IPF_TAG) {
        icache_rsp.pop();
      } else if (mem_rsp.tag & L0_PF_TAG) {
        assert(l0.pf_inflight);
        this->l0_install(f, l0.pf_line * VX_CFG_MEM_BLOCK_SIZE, mem_rsp.data->data());
        DT(3, simobject_->name() << " l0-prefetch-rsp: addr=0x" << std::hex << l0.pf_line * VX_CFG_MEM_BLOCK_SIZE << std::dec);
        l0.pf_inflight = false;
        icache_rsp.pop();
      } else if (occ[f] < 2) {
        uint32_t tag = mem_rsp.tag & ((1u << L0_SLICE_SHIFT) - 1);
        auto trace = pending_icache_.at(f).at(tag);
        this->fill_code(trace, mem_rsp.data->data());
        uint32_t way = this->l0_install(f, trace->PC, mem_rsp.data->data());
        // a returned line's run stops at its end, as in the RTL
        l0.out.push_back({trace, way, -1, 0, now + 1, false});
        DT(3, simobject_->name() << " icache-rsp: addr=0x" << std::hex << trace->PC << ", tag=0x" << mem_rsp.tag << std::dec << ", " << *trace);
        pending_icache_.at(f).release(tag);
        icache_rsp.pop();
        --pending_ifetches_;
      }
    }

    // 4. the shared port takes one request a cycle, round-robin over the
    // slices' request buffers (two entries each, registered output); each
    // slice then puts in one request, its fetch miss or else its prefetch
    for (uint32_t i = 0; i < FW; ++i) {
      uint32_t f = (l0_rr_ + i) % FW;
      auto& reqq = l0_.at(f).reqq;
      if (reqq.empty() || reqq.front().second > now)
        continue;
      if (icache_req.try_send(reqq.front().first, 0)) {
        DT(3, simobject_->name() << " icache-req: addr=0x" << std::hex << reqq.front().first.addr << ", tag=0x" << reqq.front().first.tag << std::dec);
        reqq.pop_front();
        l0_rr_ = (f + 1) % FW;
      } else {
        ++perf_stats_.fetch_stalls;
      }
      break;
    }
    for (uint32_t f = 0; f < FW; ++f) {
      auto& l0 = l0_.at(f);
      if (reqq_size[f] >= 2)
        continue;
      MemReq mem_req;
      if (miss[f] != nullptr) {
        auto& pending_icache = pending_icache_.at(f);
        if (pending_icache.full()) {
          ++perf_stats_.fetch_stalls;
          continue;
        }
        uint32_t tag    = pending_icache.allocate(miss[f]);
        mem_req.addr    = miss[f]->PC;
        mem_req.tag     = (f << L0_SLICE_SHIFT) | tag;
        mem_req.hart_id = miss[f]->cid;
        mem_req.uuid    = miss[f]->uuid;
        fetch_latch_.at(f)->pop();
        ++perf_stats_.ifetches;
        ++pending_ifetches_;
      } else if (pf_want[f] && !l0.pf_inflight && !pf_present[f]) {
        mem_req.addr    = pf_want_line[f] * VX_CFG_MEM_BLOCK_SIZE;
        mem_req.tag     = L0_PF_TAG | (f << L0_SLICE_SHIFT) | this->l0_tick(now);
        mem_req.hart_id = simobject_->id();
        DT(3, simobject_->name() << " l0-prefetch: addr=0x" << std::hex << mem_req.addr << std::dec);
        l0.pf_inflight = true;
        l0.pf_line = pf_want_line[f];
        pf_want[f] = false;
      } else if (ipf_want[f]) {
        mem_req.addr    = ipf_line[f] * VX_CFG_MEM_BLOCK_SIZE;
        mem_req.tag     = L0_PF_TAG | L0_IPF_TAG | (f << L0_SLICE_SHIFT) | this->l0_tick(now);
        mem_req.hart_id = simobject_->id();
        DT(3, simobject_->name() << " icache-prefetch: addr=0x" << std::hex << mem_req.addr << std::dec);
        l0.ipf_sent[1] = l0.ipf_sent[0];
        l0.ipf_sent[0] = {true, ipf_line[f]};
        ipf_fired[f] = true;
      } else {
        continue;
      }
      l0.reqq.push_back({mem_req, now + 1});
    }

    // the prefetch wanted next: a new lookup's, else the old one until it is sent or present
    for (uint32_t f = 0; f < FW; ++f) {
      auto& l0 = l0_.at(f);
      l0.hit_waited = hit_waits[f];
      if (ipf_fired[f] && !ipf_noted[f]) {
        l0.ipf_want = false;
      }
      if (want_set[f] || xwant[f]) {
        l0.pf_want = true;
      } else {
        l0.pf_want = pf_want[f] && !pf_present[f];
        l0.pf_want_line = pf_want_line[f];
      }
    }
  }
#endif

  void decode() {
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      this->sequence_slice(iw);
    }
    for (uint32_t f = 0; f < VX_CFG_FETCH_WIDTH; ++f) {
      this->decode_slice(*decode_latch_.at(f));
    }
  }

  // Issue slice iw's uop sequencer: it takes a macro-op from decode and, from
  // the next cycle, writes one micro-op a cycle into the warp's buffer while
  // the buffer has room. Decode feeds the slice nothing until the last one.
  void sequence_slice(uint32_t iw) {
    auto macro = seq_macro_.at(iw);
    seq_busy_.at(iw) = (macro != nullptr);
    if (macro == nullptr)
      return;
    uint32_t wid = macro->wid;
    if (!this->ibuf_room(wid))
      return;
    auto seq = sequencers_.at(iw);
    auto uop = seq->get(macro);
    uop->macro = macro;
    uop->ibuf_time = SimPlatform::instance().cycles();
    uop->ibuf_last = seq->advance();
    DT(3, simobject_->name() << "-pipeline uop: " << *uop);
    ibuffers_.at(wid)->push(uop, 1);
    ++ibuf_count_.at(wid);
    if (uop->ibuf_last) {
      seq_macro_.at(iw) = nullptr;
    }
  }

  // One frontend slice's decoder. It is combinational: an instruction leaves
  // the latch in the cycle its warp's buffer, or the issue slice's sequencer,
  // takes it, and only then does the scheduler hear of it.
  void decode_slice(SimPortIn<instr_trace_t*>& decode_latch) {
    if (decode_latch.empty()) {
      return;
    }

    auto trace = decode_latch.peek();
    uint32_t iw = trace->wid % VX_CFG_ISSUE_WIDTH;

    // Decode: fill trace metadata from instruction bits. The decoder
    // recognises RVC encoding (low 2 bits != 11), expands internally, and
    // stamps IntrBrArgs.is_rvc.
    if (!trace->instr_ptr) {
    #ifdef VX_CFG_EXT_RWIN_ENABLE
      // vx_rwin is consumed here: it takes a fetch slot but no ibuffer entry or issue slot
      auto rwin_op = Decoder::decode_rwin(trace->code);
      uint32_t win = scheduler_->reg_window(trace->wid);
      if (pending_pfx_.at(trace->wid) >= 0) {
        win = pending_pfx_.at(trace->wid);
        pending_pfx_.at(trace->wid) = -1;
      }
      if (rwin_op.valid && trace->code2 != 0) {
        // fused with the instruction after it: one fetch for both
        if (rwin_op.prefix) {
          ++rwin_stats_.prefixes;
        } else {
          scheduler_->set_reg_window(trace->wid, rwin_op.win);
          ++rwin_stats_.rwins;
        }
        win = rwin_op.win;
        ++rwin_stats_.fused;
        scheduler_->advance_pc(trace, 4);
        trace->PC  += 4;
        trace->code = trace->code2;
        rwin_op.valid = false;
      } else if (rwin_op.valid && rwin_op.prefix) {
        ++rwin_stats_.prefixes;
        pending_pfx_.at(trace->wid) = rwin_op.win;
      }
      if (rwin_op.valid) {
        if (!rwin_op.prefix) {
          scheduler_->set_reg_window(trace->wid, rwin_op.win);
        }
        scheduler_->advance_pc(trace, 4);
      #if VX_CFG_ICACHE_L0_LINES != 0
        if (!trace->burst_more)
      #endif
        scheduler_->resume(trace->wid);
        rwin_stats_.rwins += !rwin_op.prefix;
        DT(3, simobject_->name() << "-pipeline decode: rwin=0x" << std::hex << rwin_op.win << std::dec << ", " << *trace);
        decode_latch.pop();
        this->ibuf_release(trace->wid);
        this->pending_remove(trace->wid);
        trace->~instr_trace_t();
        trace_pool_.deallocate(trace, 1);
        return;
      }
      auto& warp = scheduler_->warp(trace->wid);
      auto instr = decoder_->decode(trace->code, trace->uuid, (warp.mstatus & MSTATUS_FS) == 0, win);
      if (instr->fs_dirty()) {
        warp.mstatus |= MSTATUS_FS;
      }
      ++rwin_stats_.decoded;
      {
        bool high = instr->get_dest_reg().idx >= 32;
        for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) {
          high |= instr->get_src_reg(i).idx >= 32;
        }
        rwin_stats_.high_instrs += high;
      }
    #else
      auto& warp = scheduler_->warp(trace->wid);
      auto instr = decoder_->decode(trace->code, trace->uuid, (warp.mstatus & MSTATUS_FS) == 0);
      if (instr->fs_dirty()) {
        warp.mstatus |= MSTATUS_FS;
      }
    #endif
      DP(1, "Instr: " << *instr << " (#" << trace->uuid << ")");
      trace->instr_ptr   = instr;
      trace->fu_type     = instr->get_fu_type();
      trace->op_type     = instr->get_op_type();
      trace->dst_reg     = instr->get_dest_reg();
      trace->dst_bytesel = instr->get_dst_bytesel();
    #ifdef LSU_WIDE_ENABLE
      if (auto la = std::get_if<IntrLsuArgs>(&instr->get_args()); la && la->wide) {
        trace->dst_cnt = la->wide;
      }
    #endif
      for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) {
        trace->src_regs[i] = instr->get_src_reg(i);
      }
      // Filter x0 for integer dest: writes to x0 are silent in RISC-V, so don't
      // reserve a scoreboard slot — the unit's writeback skips x0 too.
      auto dst = instr->get_dest_reg();
      trace->wb = (dst.type != RegType::None)
               && !((dst.type == RegType::Integer || dst.type == RegType::Uniform) && dst.idx == 0);
      // A uniform load or store is made once per warp, by its first active lane.
      if (instr->get_umode() == Instr::UMODE_UNIFORM && instr->get_fu_type() == FUType::LSU) {
        for (uint32_t t = 0; t < trace->tmask.size(); ++t) {
          if (trace->tmask.test(t)) {
            trace->tmask.reset();
            trace->tmask.set(t);
            break;
          }
        }
      }
      trace->fetch_stall = instr->is_wstall();
      // A warp blocked on a stalling instruction is released when that
      // instruction commits. Default to releasing every stalling instruction;
      // warp-control (SFU) refines this for ops whose warp is instead released by
      // the barrier/spawn machinery (see SfuUnit::on_tick).
      trace->resume_warp = trace->fetch_stall;
    }

    // A macro-op goes to the sequencer, which holds it; anything else needs a
    // free slot in its warp's buffer.
    bool is_macro = trace->instr_ptr->is_macro_op();
    if (seq_busy_.at(iw) || (!is_macro && !this->ibuf_room(trace->wid))) {
      if (!trace->log_once(true)) {
        DT(4, simobject_->name() << " ibuffer-stall: " << *trace);
      }
      ++perf_stats_.ibuf_stalls;
      return;
    }
    trace->log_once(false);

    // Advance the warp's PC by the instruction's true size (2 bytes for RVC,
    // 4 bytes otherwise). Branch/JAL/JALR commit later overrides warp.PC
    // with the resolved target.
    {
      // Without C, every instruction is 4 bytes, uniform ones included.
      bool is_rvc = VX_CFG_EXT_C_ENABLED && ((trace->code & 0x3u) != 0x3u);
      scheduler_->advance_pc(trace, is_rvc ? 2 : 4);
    }

    // Resume warp for non-stalling instructions (ALU, FPU);
    // stalling instructions (LSU, SFU, TCU, branches) stay suspended until commit
  #if VX_CFG_ICACHE_L0_LINES != 0
    if (trace->burst_more) {
      burst_kill_.at(trace->wid) = trace->fetch_stall;
    } else if (!trace->fetch_stall) {
      scheduler_->resume(trace->wid);
    }
  #else
    if (!trace->fetch_stall) {
      scheduler_->resume(trace->wid);
    }
  #endif

    DT(3, simobject_->name() << "-pipeline decode: " << *trace);

    if (is_macro) {
      seq_macro_.at(iw) = trace;
    } else {
      trace->ibuf_time = SimPlatform::instance().cycles();
      ibuffers_.at(trace->wid)->push(trace, 1);
      ++ibuf_count_.at(trace->wid);
    }

    decode_latch.pop();
  }

  void issue() {
    // dispatch operands
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      auto& operand = operand_ports_.at(iw);
      if (operand->empty())
        continue;
      auto trace = operand->peek();
      // The collector's output register adds a cycle before the slot queue.
      if (dispatch_out_.at((int)trace->fu_type)->at(iw).try_send(trace, 2)) {
        operand->pop();
      } else {
        switch (trace->fu_type) {
        case FUType::ALU: ++perf_stats_.alu_stalls; break;
        case FUType::FPU: ++perf_stats_.fpu_stalls; break;
        case FUType::LSU: ++perf_stats_.lsu_stalls; break;
        case FUType::SFU: ++perf_stats_.sfu_stalls; break;
      #ifdef VX_CFG_EXT_TCU_ENABLE
        case FUType::TCU: ++perf_stats_.tcu_stalls; break;
      #endif
        default: assert(false);
        }
      }
    }

    // issue ibuffer instructions
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      bool any_scrb_blocked = false;
      BitVector<> ready_set(PER_ISSUE_WARPS);
      BitVector<> yield_set(PER_ISSUE_WARPS);
      auto yielded = issue_yield_.at(iw);
      issue_yield_.at(iw) = kNoYield;
      for (uint32_t w = 0; w < PER_ISSUE_WARPS; ++w) {
        uint32_t wid = w * VX_CFG_ISSUE_WIDTH + iw;
        auto& ibuffer = ibuffers_.at(wid);
        if (ibuffer->empty())
          continue;

        // The decoder's latch puts decode a cycle after the RTL's, which
        // writes the buffer as it decodes and has a written entry ready to
        // issue two cycles later: here the buffer's one-cycle delay is that.
        auto trace = ibuffer->peek();
        if (!ISSUE_LOOKAHEAD && SimPlatform::instance().cycles() < last_issue_.at(wid) + 2)
          continue;

        this->check_issue_timeout(iw, wid, trace);

        if (scoreboard_->in_use(trace)) {
          auto uses = scoreboard_->get_uses(trace);
          if (!trace->log_once(true)) {
            DTH(4, "*** scoreboard-stall: dependents={");
            for (uint32_t j = 0, n = uses.size(); j < n; ++j) {
              auto& use = uses.at(j);
              __unused (use);
              if (j) DTN(4, ", ");
              DTN(4, use.reg_type << use.reg_id << " (#" << use.uuid << ")");
            }
            DTN(4, "}, " << *trace << std::endl);
          }
          // Count once per cycle per issue slice regardless of how many
          // warps are blocked.
          any_scrb_blocked = true;
        } else {
          trace->log_once(false);
          // While a warp holds the issue lock, no other warp of the slot issues,
          // whatever its unit.
          auto lock_owner = issue_lock_owner_.at(iw);
          if (lock_owner != kLockOpen && lock_owner != w) {
            continue;
          }
          if (yielded == w) {
            continue;
          }
          auto fu = (int)trace->fu_type;
          // FU dispatch queue near full: the warp does not request. Credits also
          // count ops still in operand collection. The flag reaches issue through
          // two registers, so a warp sees the count as of two cycles back.
          if (fu_full_seen_.at(iw).test(fu)) {
            continue;
          }
        #ifdef VX_CFG_EXT_RTU_ENABLE
          // A TRACE macro must hold a ray-pool slot before its head uop enters
          // the SFU, or it stalls at the head of that unit's queue and starves
          // the WAIT that would release one. Claiming it here, rather than
          // testing for a free one, also keeps another core from taking the
          // last slot between issue and execute.
          if (!this->rtu_trace_reserve(trace)) {
            continue; // ray pool full
          }
        #endif
          ready_set.set(w); // mark instruction as ready
          if (trace->instr_ptr->uop_hint_continue()) {
            yield_set.set(w);
          }
        }
      }

      // The arbiter advances only on an issue that fires.
      if (ready_set.any() && !operand_out_.at(iw)->full()) {
        // select one instruction from ready set
        auto w = ibuffer_arbs_.at(iw).select(ready_set);
        uint32_t wid = w * VX_CFG_ISSUE_WIDTH + iw;
        auto& ibuffer = ibuffers_.at(wid);
        auto trace = ibuffer->peek();

        // to operand stage
        if (operand_out_.at(iw)->try_send(trace)) {
          ibuffer_arbs_.at(iw).commit(w);
          // capture register operands at issue (Operands owns regfile)
          operands_.at(iw)->fetch_operands(trace);
          // A macro leaves the pending count once its last micro-op issues, so
          // its micro-ops are pending until they commit, as in RTL.
          auto macro = trace->macro;
          if (macro) {
            this->pending_add(trace->wid);
          }
          // spend a dispatch credit for the target FU
          ++fu_credits_.at(iw).at((int)trace->fu_type);
          last_issue_.at(wid) = SimPlatform::instance().cycles();
          DT(3, simobject_->name() << "-pipeline issue: " << *trace);
          if (trace->wb) {
            // update scoreboard
            scoreboard_->reserve(trace);
          }
          if (trace->instr_ptr->fcsr_writes()) {
            scoreboard_->reserve_fcsr(trace);
          }
          // Issue lock: a sequence's first uop (lock without unlock) takes it
          // for its warp, the last (unlock) reopens the slot from the next cycle.
          {
            bool fl = trace->instr_ptr->get_fu_lock();
            bool ful = trace->instr_ptr->get_fu_unlock();
            if (fl && !ful) {
              issue_lock_owner_.at(iw) = w;
            } else if (ful) {
              issue_lock_owner_.at(iw) = kLockOpen;
            }
          }
          // A yielding uop issued while another warp also requested with one
          // masks its own warp for the next cycle, so the greedy grant moves on.
          if (trace->instr_ptr->uop_hint_continue() && (ready_set & yield_set).count() >= 2) {
            issue_yield_.at(iw) = w;
          }
          ibuffer->pop();
          --ibuf_count_.at(wid);
          ++ibuf_pops_.at(wid);
          if (trace->ibuf_last) {
            this->ibuf_release(wid);
            if (macro) {
              // A macro that stalled fetch at decode releases its warp once
              // its last micro-op issues.
              if (macro->instr_ptr->is_wstall()) {
                scheduler_->resume(macro->wid);
              }
              // Macro trace never reaches commit (only micro-ops do),
              // so remove it from pending tracking and deallocate here.
              this->pending_remove(macro->wid);
              macro->~instr_trace_t();
              trace_pool_.deallocate(macro, 1);
            }
          }
        }
      }

      // track scoreboard stalls
      if (any_scrb_blocked) {
        ++perf_stats_.scrb_stalls;
      }
    }
  }

  // Room for a write at decode. Decode here runs a cycle behind the RTL's,
  // whose buffer count is a register, so a slot freed by an issue is free for
  // decode two cycles on.
  bool ibuf_room(uint32_t wid) const {
    return (ibuf_count_r_.at(wid) + ibuf_pops_r_.at(wid)) < VX_CFG_IBUF_SIZE;
  }

  // the icache is invalidated, and with it every slice's L0
  void icache_l0_flush() {
  #if VX_CFG_ICACHE_L0_LINES != 0
    for (auto& l0 : l0_) {
      for (auto& l : l0.lines) {
        l.valid = false;
      }
      l0.victim = 0;
      for (auto& e : l0.out) {
        e.nx = -1;
      }
      l0.pf_want = false;
      l0.ipf_want = false;
      l0.ipf_sent = {};
    }
  #endif
  }

  void ibuf_release(uint32_t wid) {
    assert(ibuf_inflight_.at(wid) > 0);
    --ibuf_inflight_.at(wid);
  }

  void update_queue_full() {
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      fu_full_seen_.at(iw) = fu_full_.at(iw);
      for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
        // more credits than queue entries cover the operand read, as in RTL;
        // the LSU and TCU keep one per entry
        uint32_t credits = VX_CFG_DISPATCH_CREDITS;
        if (fu == (uint32_t)FUType::LSU) {
          credits = VX_CFG_DISPATCH_QUEUE_SIZE;
        }
      #ifdef VX_CFG_EXT_TCU_ENABLE
        if (fu == (uint32_t)FUType::TCU) {
          credits = VX_CFG_DISPATCH_QUEUE_SIZE;
        }
      #endif
        bool full = (fu_credits_.at(iw).at(fu) >= credits - 1);
        if (full) {
          fu_full_.at(iw).set(fu);
        } else {
          fu_full_.at(iw).reset(fu);
        }
      }
    }
  }

  void return_dispatch_credits() {
    for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
      auto& release = *release_ports_.at(fu);
      while (!release.empty()) {
        uint32_t iw = release.peek()->wid % VX_CFG_ISSUE_WIDTH;
        assert(fu_credits_.at(iw).at(fu) > 0);
        --fu_credits_.at(iw).at(fu);
        release.pop();
      }
    }
  }

  void commit() {
    // A resolved branch or warp-control op releases its warp, or applies its
    // warp-state update, a cycle after it resolves; the scheduler observes
    // the change the cycle after that. A CSR write lands first: it fired no
    // later than the op that releases its warp.
    auto& csr_wr = simobject_->sched_csr_wr_in;
    while (!csr_wr.empty()) {
      scheduler_->csr_write(csr_wr.peek());
      csr_wr.pop();
    }
    auto& branch_ctl = simobject_->branch_ctl_in;
    while (!branch_ctl.empty()) {
      scheduler_->branch_ctl(branch_ctl.peek());
      branch_ctl.pop();
    }
    auto& warp_ctl = simobject_->warp_ctl_in;
    while (!warp_ctl.empty()) {
      scheduler_->warp_ctl(warp_ctl.peek());
      warp_ctl.pop();
    }
    auto& bar_unlock = simobject_->bar_unlock_in;
    while (!bar_unlock.empty()) {
      scheduler_->resume(bar_unlock.peek());
      bar_unlock.pop();
    }
    auto &sched_unlock = simobject_->sched_unlock_in;
    while (!sched_unlock.empty()) {
      scheduler_->resume(sched_unlock.peek());
      sched_unlock.pop();
    }

    // Fan-in: route per-block FU outputs to per-iw commit queues by trace->wid.
    // Each FU has NUM_*_BLOCKS outputs; the original iw was lost during
    // dispatcher aggregation, so we recover it from the warp id and try_send
    // into the matching commit queue.
    for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
      if (fu == (uint32_t)FUType::FPU && !FpuUnit::kGather)
        continue; // commit reads the FPU response ports directly
      auto& func_unit = func_units_.at(fu);
      uint32_t nb = func_unit->num_blocks();
      for (uint32_t b = 0; b < nb; ++b) {
        auto& fu_out = func_unit->output(b);
        if (fu_out.empty())
          continue;
        auto trace = fu_out.peek();
        uint32_t iw = trace->wid % VX_CFG_ISSUE_WIDTH;
        auto& arb_in = *commit_queues_.at(iw).at(fu);
        // The unit's output registers ahead of the commit arbiter that its
        // output channel does not already carry: the LSU's response buffer and
        // result arbiter, the SFU's result buffer and response switch, the
        // FPU's output register and the TCU's result landing queue are in
        // their channels, leaving each its lane gather.
        uint32_t commit_delay = commit_single_hop(fu) ? 1 : 2;
        if (try_stage(arb_in, trace, commit_delay)) {
          // Release the warp as soon as its stalling instruction's result leaves
          // the functional unit — the branch target / fence / warp-control is
          // resolved at that point. The release lands in stalled_warps so the
          // scheduler observes it next cycle.
          if (trace->eop && trace->resume_warp) {
            scheduler_->resume(trace->wid);
          }
          fu_out.pop();
        }
      }
    }

    // process completed instructions: one beat per issue slice per cycle,
    // granted fixed-priority: the FPU first, then ALU, LSU, SFU and TCU.
    // Without a lane gather an FPU result keeps its tag until granted, and the
    // FPU has few, so waiting behind ALU or LSU results would stall its issue.
    // The same tags bound the beats the FPU can take.
    //
    // A narrow unit's lane gather holds the passes of one SIMD slice of an
    // instruction and commits them in the beat of the pass that completes the
    // slice. Taking a pass into the hold costs no beat; a hold that the next
    // result does not continue leaves in a beat of its own, ahead of that
    // result.
    static constexpr FUType kCommitPrio[] = {
      FUType::FPU, FUType::ALU, FUType::LSU, FUType::SFU,
    #ifdef VX_CFG_EXT_TCU_ENABLE
      FUType::TCU,
    #endif
    };
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      auto& holds = gather_holds_.at(iw);
      SimPortIn<instr_trace_t*>* granted = nullptr;
      FUType granted_fu = FUType::ALU;
      for (auto fu : kCommitPrio) {
        // Without a lane-gather stage the FPU response port, one block per
        // issue slot, feeds the arbiter: a result holds its FPU tag until
        // granted.
        auto& queue = (fu == FUType::FPU && !FpuUnit::kGather)
                    ? func_units_.at((uint32_t)fu)->output(iw)
                    : *commit_queues_.at(iw).at((uint32_t)fu);
        if (queue.empty()) {
          continue;
        }
        uint32_t lanes = gather_merge_lanes((uint32_t)fu);
        if (lanes != 0) {
          auto trace = queue.peek();
          auto& hold = holds.at((uint32_t)fu);
          if (!this->gather_completes(trace, lanes)
           && (!hold.valid || hold.continues(trace, lanes))) {
            // the pass joins the hold this cycle, without a beat
            hold.take(trace, lanes);
            this->retire(trace, iw);
            queue.pop();
            continue;
          }
        }
        if (!granted) {
          granted = &queue;
          granted_fu = fu;
        }
      }
      if (!granted)
        continue;
      auto trace = granted->peek();
      if (granted_fu == FUType::FPU && !FpuUnit::kGather
       && trace->eop && trace->resume_warp) {
        scheduler_->resume(trace->wid);
      }

      uint32_t lanes = gather_merge_lanes((uint32_t)granted_fu);
      if (lanes != 0) {
        auto& hold = holds.at((uint32_t)granted_fu);
        if (hold.valid && !hold.continues(trace, lanes)) {
          // the beat drains the hold alone; a pass that does not complete its
          // instruction takes the hold's place in the same cycle, one that
          // does waits for the next beat
          hold.valid = false;
          if (!this->gather_completes(trace, lanes)) {
            hold.take(trace, lanes);
            this->retire(trace, iw);
            granted->pop();
          }
          continue;
        }
        hold.valid = false;
      }

      this->retire(trace, iw);
      granted->pop();
    }

  #ifdef VX_CFG_EXT_TCU_ENABLE
    // A TCU block's results enter its slot's lane-gather buffer, whose ready
    // is a register: a buffer that ends the cycle full refuses the next
    // cycle's result, and the block holds admission while one completes.
    uint64_t next = SimPlatform::instance().cycles() + 1;
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      if (commit_queues_.at(b).at((uint32_t)FUType::TCU)->full()) {
        tcu_stall_out_.at(b)->send(next, 1);
      }
    }
  #endif
  }

  // A pass completes its commit beat when it is the last pass of its SIMD
  // slice, or when nothing of the instruction can follow it.
  bool gather_completes(const instr_trace_t* trace, uint32_t lanes) const {
    uint32_t passes = VX_CFG_SIMD_WIDTH / lanes;
    if ((uint32_t)trace->pid % passes == passes - 1) {
      return true;
    }
    // responses complete out of order: the last one to arrive ends the
    // instruction
    if (trace->rsp_tracked) {
      return trace->rsp_last;
    }
    return trace->eop;
  }

  void retire(instr_trace_t* trace, uint32_t iw) {
    // advance to commit stage
    DT(3, simobject_->name() << "-pipeline commit: " << *trace);
    assert(trace->cid == simobject_->id());

    // Per-pid writeback: dispatcher splits multi-pid traces into copies
    // each carrying its own lane-subset tmask + dst_data; every pid pass
    // writes back independently. Scoreboard release counts COMMITS via
    // num_pkts (set by dispatcher at sop) rather than gating on eop —
    // cache responses can complete out of order, so a SIMD-split eop
    // packet may reach commit before its peers; releasing on eop would
    // expose stale lanes to the next dependent instruction's
    // fetch_operands. Perf accounting still gates on eop.
    if (trace->wb) {
      operands_.at(iw)->writeback(trace);
      if (scoreboard_->commit_packet(trace)) {
        scoreboard_->release(trace);
      }
    }
    if (trace->eop && trace->instr_ptr->fcsr_writes()) {
      scoreboard_->release_fcsr(trace);
    }
    if (pc_prof_) {
      PcProf::commit(pc_prof_.get(), trace->wid, trace->PC, trace->code, (uint32_t)trace->tmask.count(),
                     trace->eop, SimPlatform::instance().cycles());
    }

    if (trace->eop) {

      // instruction mix profiling
      switch (trace->fu_type) {
      case FUType::ALU: ++perf_stats_.alu_instrs; break;
      case FUType::FPU: ++perf_stats_.fpu_instrs; break;
      case FUType::LSU: ++perf_stats_.lsu_instrs; break;
      case FUType::SFU: ++perf_stats_.sfu_instrs; break;
    #ifdef VX_CFG_EXT_TCU_ENABLE
      case FUType::TCU: ++perf_stats_.tcu_instrs; break;
    #endif
      default: assert(false);
      }
      // track committed instructions
      perf_stats_.instrs += 1;

      // instruction completed
      this->pending_remove(trace->wid);
    }

    trace->~instr_trace_t();
    trace_pool_.deallocate(trace, 1);
  }

  // ----- Public-facing API (called from outer Core trampolines) -----

#ifdef VX_CFG_EXT_RWIN_ENABLE
  ~Impl() {
    if (rwin_stats_.decoded != 0) {
      std::cout << "rwin-stats: " << simobject_->name()
                << " decoded=" << rwin_stats_.decoded
                << " rwins=" << rwin_stats_.rwins
                << " high_instrs=" << rwin_stats_.high_instrs
                << " prefixes=" << rwin_stats_.prefixes
                << " fused=" << rwin_stats_.fused << std::endl;
    }
  }
#endif

  bool running() const {
    // committed stores wait in the LSU request queue until sent to memory
    if (scheduler_->running() || pending_total_ != 0 || !this->lsu_drained()) {
      return true;
    }
  #ifdef VX_CFG_VM_ENABLE
    // Parked translations hold no in-flight channel packet, so they are
    // invisible to SimPlatform::idle(); completion must wait for them.
    if (!dcache_mmu_->empty() || !icache_mmu_->empty()) {
      return true;
    }
  #endif
    return false;
  }


  void pending_add(uint32_t wid) {
    ++pending_instrs_.at(wid);
    ++pending_total_;
  }

  void pending_remove(uint32_t wid) {
    assert(pending_instrs_.at(wid) > 0 && pending_total_ > 0);
    --pending_instrs_.at(wid);
    --pending_total_;
  }

  bool lsu_drained() const {
    return std::static_pointer_cast<LsuUnit>(func_units_.at((int)FUType::LSU))->drained();
  }

  // No request is on its way from the LSU blocks to the local memory or the
  // data cache: the switch, the coalescer or lane adapter and the address
  // translation have handed every one over, and the local memory has taken
  // every one off its block inputs. What the data cache has accepted and what
  // the local memory's engines hold they keep in order per line; the requests
  // still waiting at the local memory's inputs are arbitrated across blocks,
  // where a later read of another block can be taken ahead of an earlier store.
  bool mem_req_drained() const {
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      // The switch's request inputs are wires: their size is that of the
      // port they end in, a request still on its way included.
      if (lmem_switch_.at(b)->ReqInDC.size() != 0 || !mem_coalescers_.at(b)->drained()) {
        return false;
      }
      // size(), not empty(): a request still in flight from the switch counts.
      if (local_mem_->ReqIn.at(b).size() != 0) {
        return false;
      }
      // A single-channel adapter is a pass-through: its input forwards to the
      // data cache and holds nothing of its own.
      if (dcache_adapters_.at(b) && (DCACHE_CHANNELS > 1)
       && !dcache_adapters_.at(b)->ReqIn.empty()) {
        return false;
      }
    }
  #ifdef VX_CFG_VM_ENABLE
    if (!dcache_mmu_->empty()) {
      return false;
    }
  #endif
    return true;
  }

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
    // tag arrives as (mpm_class << 6) | mpm_tag_idx after socket strips core_id
    switch (addr) {
    case VX_DCR_BASE_CACHE_FLUSH:
      *value = 0;
      break;
    case VX_DCR_BASE_MPM_VALUE: {
      uint32_t mpm_class   = tag >> 6;
      uint32_t mpm_tag_idx = tag & 0x3f;
      bool     is_hi       = (mpm_tag_idx >> 5) & 1;
      uint32_t idx         = mpm_tag_idx & 0x1f;
      uint32_t csr_addr    = is_hi ? (VX_CSR_MPM_BASE_H + idx) : (VX_CSR_MPM_BASE + idx);
      *value = static_cast<uint32_t>(this->csr_unit().mpm_read(csr_addr, mpm_class));
      break;
    }
    default:
      break;
    }
    return 0;
  }

  PerfStats& perf_stats() {
    perf_stats_.opds_stalls = 0;
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      perf_stats_.opds_stalls += operands_.at(iw)->total_stalls();
    }
    // the counters the units keep
    auto alu = std::static_pointer_cast<AluUnit>(func_units_.at((int)FUType::ALU));
    auto lsu = std::static_pointer_cast<LsuUnit>(func_units_.at((int)FUType::LSU));
    auto sfu = std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU));
    perf_stats_.branches = alu->branches();
    perf_stats_.loads = lsu->perf_stats().loads;
    perf_stats_.stores = lsu->perf_stats().stores;
    perf_stats_.load_latency = lsu->perf_stats().load_latency;
    perf_stats_.divergence = sfu->wctl_unit().divergence();
    return perf_stats_;
  }

  int get_exitcode() const {
    return operands_.at(0)->get_exit_code();
  }

  // DTM debug-only accessors. The simx debug stack reads and writes warp PC
  // and integer registers directly; these live in Scheduler and Operands
  // respectively. Single-hart debug uses lane=0.
  Word dtm_get_pc(uint32_t wid) const {
    return scheduler_->warp(wid).PC;
  }
  void dtm_set_pc(uint32_t wid, Word pc) {
    scheduler_->warp(wid).PC = pc;
  }
  Word dtm_get_ireg(uint32_t wid, uint32_t reg) {
    return operands_.at(wid % VX_CFG_ISSUE_WIDTH)->dtm_ireg(wid, reg);
  }
  void dtm_set_ireg(uint32_t wid, uint32_t reg, Word val) {
    operands_.at(wid % VX_CFG_ISSUE_WIDTH)->dtm_ireg(wid, reg) = val;
  }

  Scheduler*    scheduler() { return scheduler_.get(); }
  // CSR is a sub-unit of SFU; reach it through SfuUnit.
  CsrUnit &csr_unit() { return this->sfu_unit()->csr_unit(); }
#ifdef VX_CFG_EXT_TCU_ENABLE
  std::shared_ptr<TcuUnit>& tcu_unit() { return tcu_unit_; }
#endif
  std::shared_ptr<SfuUnit>  sfu_unit() {
    return std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU));
  }

  const std::shared_ptr<LocalMem>& local_mem() const { return local_mem_; }
  const std::shared_ptr<MemCoalescer> &mem_coalescer(uint32_t idx) const { return mem_coalescers_.at(idx); }

#ifdef VX_CFG_VM_ENABLE
  // Device satp (from the DCR, via Cluster::set_mmu_satp) fans out to both
  // per-core MMUs (dcache + icache). They each maintain an independent TLB
  // but share the same PT base.
  void set_satp(uint64_t satp) {
    dcache_mmu_->set_satp(satp);
    icache_mmu_->set_satp(satp);
  }

  // Combined icache + dcache MMU counters (one bank per core).
  Core::MmuPerfStats mmu_perf_stats() const {
    Core::MmuPerfStats stats;
    stats.tlb_reads     = dcache_mmu_->tlb_reads()     + icache_mmu_->tlb_reads();
    stats.tlb_hits      = dcache_mmu_->tlb_hits()      + icache_mmu_->tlb_hits();
    stats.tlb_misses    = dcache_mmu_->tlb_misses()    + icache_mmu_->tlb_misses();
    stats.tlb_evictions = dcache_mmu_->tlb_evictions() + icache_mmu_->tlb_evictions();
    return stats;
  }

  SimPortOut<TlbReq>& tlb_miss_out(uint32_t which) {
    return (which == 0) ? dcache_mmu_->TlbMissOut : icache_mmu_->TlbMissOut;
  }

  SimPortIn<TlbRsp>& tlb_fill_in(uint32_t which) {
    return (which == 0) ? dcache_mmu_->TlbFillIn : icache_mmu_->TlbFillIn;
  }

#endif

  PoolAllocator<instr_trace_t, 64>& trace_pool() { return trace_pool_; }

private:
  Core* simobject_;

#ifdef VX_CFG_EXT_TCU_ENABLE
  TcuUnit::Ptr tcu_unit_;
#endif

  PoolAllocator<Instr, 64> instr_pool_;
  Decoder::Ptr decoder_;
  std::vector<Sequencer::Ptr> sequencers_;
  Scheduler::Ptr scheduler_;

  std::vector<std::unique_ptr<SimPortIn<instr_trace_t*>>> ibuffers_;
  Scoreboard::Ptr scoreboard_;
  std::vector<Operands::Ptr> operands_;
  // Ops leaving the operand collectors.
  std::vector<std::unique_ptr<SimPortIn<instr_trace_t*>>> operand_ports_;
  std::vector<std::unique_ptr<SimPortOut<instr_trace_t*>>> operand_out_;
  std::vector<Dispatcher::Ptr> dispatchers_;
  // Ops leaving a dispatcher's slot queue, returning their issue credits.
  std::vector<std::unique_ptr<SimPortIn<instr_trace_t*>>> release_ports_;
  // Per FU: ops toward its dispatcher's slot queues.
  std::vector<std::unique_ptr<SimPortOutArray<instr_trace_t*>>> dispatch_out_;
  std::vector<std::shared_ptr<FuncUnitBase>> func_units_;
  LocalMem::Ptr local_mem_;
  std::vector<LocalMemSwitch::Ptr> lmem_switch_;
  std::vector<MemCoalescer::Ptr> mem_coalescers_;
  // Without a coalescer, the per-block lane adapters into the data cache.
  std::vector<LsuMemAdapter::Ptr> dcache_adapters_;
  std::vector<TxBuffer<MemReq>::Ptr> dcache_flush_bufs_;
  TxBuffer<MemReq>::Ptr icache_flush_buf_;
  // Fetch's icache requests and responses, one port per frontend slice.
  SimPortOutArray<MemReq> fetch_req_out_{simobject_, ICACHE_NUM_REQS};
  SimPortInArray<MemRsp> fetch_rsp_in_{simobject_, ICACHE_NUM_REQS, 2};

  std::vector<std::unique_ptr<SimPortIn<instr_trace_t*>>> fetch_latch_;
  std::vector<std::unique_ptr<SimPortIn<instr_trace_t*>>> decode_latch_;

  std::vector<HashTable<instr_trace_t*>> pending_icache_;
  // Scheduled, not yet committed: a macro until its last micro-op issues, then
  // each micro-op until it commits.
  std::vector<uint32_t> pending_instrs_ = std::vector<uint32_t>(VX_CFG_NUM_WARPS, 0);
  std::vector<bool> pending_alm_empty_sent_ = std::vector<bool>(VX_CFG_NUM_WARPS, true);
  uint32_t pending_total_ = 0;

  uint64_t pending_ifetches_;

  mutable PerfStats perf_stats_;
#ifdef VX_CFG_EXT_RWIN_ENABLE
  // decoded instructions (excluding vx_rwin), vx_rwin consumed, and instructions naming a register above x31
  struct {
    uint64_t decoded = 0;
    uint64_t rwins = 0;
    uint64_t high_instrs = 0;
    uint64_t prefixes = 0;
    uint64_t fused = 0;
  } rwin_stats_;
  // windows of an unfused vx_rpfx (it ended a line), per warp; -1 = none
  std::vector<int32_t> pending_pfx_ = std::vector<int32_t>(VX_CFG_NUM_WARPS, -1);
#endif
#if VX_CFG_ICACHE_L0_LINES != 0
  static_assert(!VX_CFG_EXT_C_ENABLED, "the L0 serves the fixed-length fetch path");
  // per fetch slice: whole icache lines, replaced round-robin, and the one hit
  // on its way to decode
  // instructions one burst can deliver before its slot serves another fetch
  static constexpr uint32_t L0_BURST = 16;
  // lines ahead of the fetch the icache prefetch asks for
  static constexpr uint32_t L0_IPF_DIST = 4;
  static uint32_t l0_tick(uint64_t now) { return (now >> 4) & L0_STAMP_MASK; }
  struct L0 {
    struct Line {
      bool valid = false;
      Word tag = 0;
      std::array<uint8_t, VX_CFG_MEM_BLOCK_SIZE> data;
    };
    std::array<Line, VX_CFG_ICACHE_L0_LINES> lines;
    uint32_t victim = 0;
    std::deque<L0Entry> out;
    // the next line to prefetch, and the one in flight
    bool pf_want = false;
    Word pf_want_line = 0;
    bool pf_inflight = false;
    Word pf_line = 0;
    // the icache prefetch wanted next, the last two sent, and how recently a
    // prefetch missed the icache
    bool ipf_want = false;
    Word ipf_line = 0;
    std::array<std::pair<bool, Word>, 2> ipf_sent{};
    uint32_t ipf_conf = 0;
    // a fetch hit but could not enter the output buffer last cycle
    bool hit_waited = false;
    // the requests on their way to the shared icache port, and the cycle each
    // can leave
    std::deque<std::pair<MemReq, uint64_t>> reqq;
  };
  std::vector<L0> l0_ = std::vector<L0>(VX_CFG_FETCH_WIDTH);
  uint32_t l0_rr_ = 0;
  // per warp: decode found a stalling instruction that a burst ran past
  std::vector<bool> burst_kill_ = std::vector<bool>(VX_CFG_NUM_WARPS, false);
#endif

  // [iw][fu] commit staging: FU outputs land here one registered stage
  // before retirement; commit() grants among them fixed-priority.
  std::vector<std::vector<std::unique_ptr<SimPortIn<instr_trace_t*>>>> commit_queues_;

#ifdef VX_CFG_EXT_TCU_ENABLE
  // [block] the TCU lane-gather buffer's ready, to the block's admission
  std::vector<std::unique_ptr<SimPortOut<uint64_t>>> tcu_stall_out_;
#endif

  // A lane gather's hold: the SIMD slice of an instruction whose passes wait
  // for the beat of the pass that completes it. Micro-ops of one instruction
  // share its PC and differ in destination.
  struct GatherHold {
    bool     valid   = false;
    uint32_t wid     = 0;
    uint32_t sid     = 0;
    uint64_t PC      = 0;
    uint32_t dst     = 0;
    uint32_t bytesel = 0;
    static uint32_t slice_of(const instr_trace_t* trace, uint32_t lanes) {
      return (uint32_t)trace->pid / (VX_CFG_SIMD_WIDTH / lanes);
    }
    bool continues(const instr_trace_t* trace, uint32_t lanes) const {
      return valid && trace->wid == wid && slice_of(trace, lanes) == sid
          && trace->PC == PC && trace->dst_reg.id() == dst
          && trace->dst_bytesel == bytesel;
    }
    void take(const instr_trace_t* trace, uint32_t lanes) {
      valid   = true;
      wid     = trace->wid;
      sid     = slice_of(trace, lanes);
      PC      = trace->PC;
      dst     = trace->dst_reg.id();
      bytesel = trace->dst_bytesel;
    }
  };
  std::vector<std::vector<GatherHold>> gather_holds_; // [iw][fu]

  std::vector<Arbiter> ibuffer_arbs_;

  static constexpr uint32_t kLockOpen = ~0u;
  static constexpr uint32_t kNoYield = ~0u;
  std::vector<uint32_t> issue_lock_owner_; // [iw] slot-local warp holding the issue lock
  std::vector<uint32_t> issue_yield_;      // [iw] slot-local warp that yields the next cycle's issue
  std::vector<std::vector<uint32_t>> fu_credits_; // [iw][fu] in-flight dispatch credits
  std::vector<BitVector<>> fu_full_;      // [iw] credits at or past the near-full mark
  std::vector<BitVector<>> fu_full_seen_; // [iw] that flag one cycle later, as issue sees it

  std::vector<uint32_t> ibuf_inflight_; // [wid] fetched instructions whose last buffer entry has not issued
  std::vector<bool> ibuf_full_r_;
  std::vector<uint32_t> ibuf_count_;    // [wid] buffer entries
  std::vector<uint32_t> ibuf_count_r_;  // [wid] ibuf_count_ as of the end of the last cycle
  std::vector<uint32_t> ibuf_pops_;     // [wid] entries issued this cycle
  std::vector<uint32_t> ibuf_pops_r_;   // [wid] entries issued the cycle before
  std::vector<instr_trace_t*> seq_macro_; // [iw] macro-op the slice's sequencer is expanding
  std::vector<bool> seq_busy_;          // [iw] the sequencer held a macro-op at the start of the cycle
  bool ibuf_any_full_ = false;     // any ibuf_full_r_ set (quiescent())
  bool queue_flags_idle_ = false;  // update_queue_full() since the last full tick
  std::vector<uint64_t> last_issue_;   // [wid] cycle of the warp's last issue

  std::unique_ptr<PcProfTable> pc_prof_;   // SIMX_PCPROF only

  PoolAllocator<instr_trace_t, 64> trace_pool_;

#ifdef VX_CFG_EXT_C_ENABLE
  // RVC fetch SimObject per frontend slice (per-warp halfword buffer + refetch
  // queue + pick/commit_request helpers). See decompressor.h.
  std::vector<Decompressor::Ptr> decompressors_;
#endif
#ifdef VX_CFG_VM_ENABLE
  Mmu::Ptr dcache_mmu_;
  Mmu::Ptr icache_mmu_;
#endif
};

///////////////////////////////////////////////////////////////////////////////

Core::Core(const SimContext &ctx,
           const char *name,
           uint32_t core_id,
           Socket *socket)
    : SimObject(ctx, name)
    , icache_req_out(ICACHE_NUM_REQS)
    , icache_rsp_in(ICACHE_NUM_REQS)
    , dcache_req_out(VX_CFG_DCACHE_NUM_REQS)
    , dcache_rsp_in(VX_CFG_DCACHE_NUM_REQS)
    , branch_ctl_in(this, VX_CFG_NUM_WARPS)
    , warp_ctl_in(this, VX_CFG_NUM_WARPS)
    , bar_unlock_in(this, VX_CFG_NUM_WARPS)
    , sched_unlock_in(this, VX_CFG_NUM_WARPS)
    , sched_csr_wr_in(this, 2 * VX_CFG_NUM_SFU_BLOCKS)
    , pending_alm_empty_out(this)
    , gbar_arrive_out(this)
    , gbar_resume_in(this)
#ifdef VX_CFG_EXT_DXA_ENABLE
    , dxa_bar_release_in(this)
#endif
    , core_id_(core_id)
    , socket_(socket)
    , impl_(new Impl(this)) {
  auto& barrier_unit = impl_->scheduler()->barrier_unit();
  barrier_unit.gbar_arrive_out.bind(&gbar_arrive_out);
  gbar_resume_in.bind(&barrier_unit.gbar_resume_in);
#ifdef VX_CFG_EXT_DXA_ENABLE
  dxa_bar_release_in.bind(&barrier_unit.dxa_release_in);
#endif
}

Core::~Core() {
  delete impl_;
}

void Core::on_reset() {
  impl_->reset();
}

void Core::on_tick() {
  impl_->tick();
}

bool Core::running() const {
  return impl_->running();
}

bool Core::mem_req_drained() const {
  return impl_->mem_req_drained();
}

void Core::icache_l0_flush() {
  impl_->icache_l0_flush();
}

void Core::resume(uint32_t wid) {
  impl_->scheduler()->resume(wid);
}

int Core::dcr_write(uint32_t addr, uint32_t value) {
  __unused(addr);
  __unused(value);
  // KMU DCRs are handled at ProcessorImpl level and never reach here.
  return 0;
}

int Core::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}

Core::PerfStats& Core::perf_stats() {
  return impl_->perf_stats();
}

const Core::PerfStats& Core::perf_stats() const {
  return impl_->perf_stats();
}

PcProfTable* Core::pc_prof() const {
  return impl_->pc_prof();
}

int Core::get_exitcode() const {
  return impl_->get_exitcode();
}

Scheduler& Core::scheduler() { return *impl_->scheduler(); }

Word Core::dtm_get_pc(uint32_t wid) const         { return impl_->dtm_get_pc(wid); }
void Core::dtm_set_pc(uint32_t wid, Word pc)      { impl_->dtm_set_pc(wid, pc); }
Word Core::dtm_get_ireg(uint32_t wid, uint32_t reg)            { return impl_->dtm_get_ireg(wid, reg); }
void Core::dtm_set_ireg(uint32_t wid, uint32_t reg, Word val)  { impl_->dtm_set_ireg(wid, reg, val); }

#ifdef VX_CFG_EXT_TCU_ENABLE
std::shared_ptr<TcuUnit>& Core::tcu_unit() {
  return impl_->tcu_unit();
}
#endif

std::shared_ptr<SfuUnit> Core::sfu_unit() {
  return impl_->sfu_unit();
}

const std::shared_ptr<LocalMem>& Core::local_mem() const {
  return impl_->local_mem();
}

const std::shared_ptr<MemCoalescer>& Core::mem_coalescer(uint32_t idx) const {
  return impl_->mem_coalescer(idx);
}

#ifdef VX_CFG_VM_ENABLE
Core::MmuPerfStats Core::mmu_perf_stats() const {
  return impl_->mmu_perf_stats();
}

SimPortOut<TlbReq>& Core::tlb_miss_out(uint32_t which) {
  return impl_->tlb_miss_out(which);
}

SimPortIn<TlbRsp>& Core::tlb_fill_in(uint32_t which) {
  return impl_->tlb_fill_in(which);
}

#endif

PoolAllocator<instr_trace_t, 64>& Core::trace_pool() {
  return impl_->trace_pool();
}

#ifdef VX_CFG_VM_ENABLE
void Core::set_satp(uint64_t satp) { impl_->set_satp(satp); }
#endif
