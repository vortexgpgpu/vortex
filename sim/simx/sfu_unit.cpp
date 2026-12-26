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

#include "sfu_unit.h"
#include "cluster.h"
#include "core.h"
#include "debug.h"
#include "lsu_unit.h"
#include "mem/local_mem.h"
#include "scheduler.h"
#include "socket.h"
#ifdef VX_CFG_EXT_RTU_ENABLE
#include <VX_types.h>
#endif

using namespace vortex;

// With several SFU blocks, their TEX/RTU/DXA requests merge onto the core's bus
// through one registered arbiter stage.
static constexpr uint32_t kBusMergeDelay = (VX_CFG_NUM_SFU_BLOCKS > 1) ? 1 : 0;
// With several SFU blocks, warp-control requests to the core-wide resources
// queue per block toward the shared unit's arbiter; a sole block reaches the
// unit directly, in the cycle its op fires.
static constexpr bool kWctlBuffered = (VX_CFG_NUM_SFU_BLOCKS > 1);
#ifdef VX_CFG_EXT_RTU_ENABLE
// A decode-stall release is registered at the unit's output, so the scheduler
// clears the warp's stall one cycle after the op that releases it fires.
static constexpr uint32_t kSchedUnlockDelay = 1;
#endif

SfuUnit::SfuUnit(const SimContext &ctx, const char *name, Core *core, const Scheduler &sched,
                 const Core::PerfStats &core_perf)
    : FuncUnit<SfuUnit, VX_CFG_NUM_SFU_BLOCKS>(ctx, name, core, core, 2, 6)
    , warp_ctl_out(this)
    , bar_req_out(this)
    , fflags_in(this, 2 * VX_CFG_NUM_FPU_BLOCKS)
    , pending_alm_empty_in(this, 2 * VX_CFG_NUM_WARPS)
    , sched_unlock_out(this)
    , sched_csr_wr_out(this)
    , lsu_drained_in(this, 2)
    , requests_sent_in(this, 2)
#ifdef FENCE_DCACHE_PATH
    // A shared port can retire one store and accept another in the same cycle.
    , dcache_path_idle_in(this, DCACHE_PATH_NUM_LEVELS, 4)
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    , frag_launch_in(this)
#endif
#ifdef VX_CFG_EXT_DXA_ENABLE
    , dxa_req_out(this)
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
    , tex_req_out(this)
    , tex_rsp_in(this)
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    , rtu_req_out(this)
    , rtu_rsp_in(this)
#endif
#ifdef WARP_START_ENABLE
    , sched_(sched)
#endif
    , wctl_unit_(new WctlUnit(sched, bar_req_out))
    , csr_unit_(new CsrUnit(core, sched, core_perf, sched_csr_wr_out))
#ifdef VX_CFG_EXT_RASTER_ENABLE
    , frag_order_(new FragOrder())
#endif
#ifdef VX_CFG_EXT_DXA_ENABLE
    , dxa_unit_(new DxaUnit(core, dxa_req_out, kBusMergeDelay))
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
    , tex_unit_(new TexUnit(core, tex_req_out, kBusMergeDelay))
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    , rtu_unit_(new RtuUnit(core, rtu_req_out, rtu_window_, kBusMergeDelay))
#endif
{
	// the dispatch skid buffer's ready is registered
	for (auto& input : Inputs) {
		input.set_registered_ready(true);
	}
#ifdef VX_CFG_EXT_RASTER_ENABLE
  frag_launch_in.bind(this, &SfuUnit::on_frag_launch);
  wctl_unit_->set_frag_order(frag_order_.get());
  csr_unit_->set_frag_order(frag_order_.get());
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
  csr_unit_->set_tex_desc(&tex_desc_);
  tex_unit_->set_tex_desc(&tex_desc_);
#endif
}

// Cycles from processing to the output: the result buffer and the PE
// switch's response stage.
uint32_t SfuUnit::latency_of(const instr_trace_t* /*trace*/) const {
	return 2;
}

#ifdef VX_CFG_EXT_RTU_ENABLE
void SfuUnit::release_wait(instr_trace_t *trace, uint32_t delay) {
  trace->resume_warp = false;
  sched_unlock_out.send(trace->wid, delay);
}

bool SfuUnit::rtu_beats_pending(uint32_t b, const instr_trace_t *trace, uint32_t beats) {
  auto &bh = rtu_beats_.at(b);
  if (bh.trace != trace) {
    bh.trace = trace;
    bh.left = beats;
  }
  if (bh.left > 1) {
    --bh.left;
    return true;
  }
  return false;
}
#endif

// Results sent toward commit with the unit that produced them, in the order
// they reach the output channel (arrival cycle, then send order), which is the
// order commit pops them in. The oldest PE_SWITCH_SIZE stand in the shared
// response switch; the rest still wait in their unit's own result buffer.
void SfuUnit::sync_out(uint32_t b) {
	auto& q = out_pe_.at(b);
	uint32_t n = Outputs.at(b).size();
	while (q.size() > n) {
		q.pop_front();
	}
}

bool SfuUnit::pe_buf_full(uint32_t b, PeClass pe) {
	this->sync_out(b);
	auto& q = out_pe_.at(b);
	uint32_t held = 0;
	for (size_t i = PE_SWITCH_SIZE; i < q.size(); ++i) {
		held += (q[i].pe == pe);
	}
	return held >= PE_BUF_SIZE;
}

void SfuUnit::send_out(uint32_t b, instr_trace_t* trace, uint32_t delay, PeClass pe) {
	this->sync_out(b);
	Outputs.at(b).send(trace, delay);
	auto& q = out_pe_.at(b);
	uint64_t arrive = SimPlatform::instance().cycles() + delay;
	auto it = q.end();
	while (it != q.begin() && std::prev(it)->arrive > arrive) {
		--it;
	}
	q.insert(it, OutPe{arrive, pe});
}

// The LSU blocks that can hold a warp's memory requests: the block of its
// issue slot, and block 0 when the TCU blocks share that block's port.
static uint32_t warp_lsu_blocks(uint32_t wid) {
  uint32_t blocks = 1u << (wid % VX_CFG_NUM_LSU_BLOCKS);
#ifdef TCU_META_ENABLE
  if (TCU_AGU_PORTS == 1) {
    blocks |= 1u;
  }
#endif
  return blocks;
}

// BAR (vx_barrier and vx_barrier_arrive) is also a workgroup-scope memory
// barrier (CUDA __syncthreads, OpenCL barrier(CLK_LOCAL_MEM_FENCE)): the
// warp's earlier instructions must have reached the LSU and every request of
// the LSU blocks that serve the warp must have left them for the data cache,
// or reached LMEM. TCU reads and DXA writes reach LMEM around the LSU, so
// with them (or row engines) LMEM must also finish the last pass of each
// write before arrival. Another block's requests
// are other warps' and order nothing of this warp's, so they do not hold it:
// a barrier that waited on them would hold its SFU block's queue, and the
// warps of its issue slot behind it, for as long as other slots keep their
// own blocks busy.
bool SfuUnit::mem_drained(const instr_trace_t *trace) const {
  uint32_t blocks = warp_lsu_blocks(trace->wid);
#ifdef FENCE_DCACHE_PATH
  if (dcache_path_busy_.at(DCACHE_PATH_CORE_LEVEL) != 0) {
    return false;
  }
  for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
    if ((blocks & (1u << b)) && dcache_path_busy_.at(b) != 0) {
      return false;
    }
  }
#endif
  return pending_alm_empty_.at(trace->wid) && lsu_ready(trace, blocks) && core_->mem_req_drained(blocks);
}

bool SfuUnit::lsu_ready(const instr_trace_t *trace, uint32_t blocks) const {
  // Only a blocking barrier can leave other warps' reads in flight.
  auto op = std::get_if<WctlType>(&trace->op_type);
  bool scoped = VX_CFG_BAR_DRAIN_SCOPE != 0 && op && *op == WctlType::BAR && !std::get<IntrWctlArgs>(trace->instr_ptr->get_args()).is_bar_arrive;
  uint32_t ready = scoped ? requests_sent_ : lsu_drained_;
  return (ready & blocks) == blocks;
}

void SfuUnit::on_tick() {
  while (!requests_sent_in.empty()) {
    requests_sent_ = requests_sent_in.peek();
    requests_sent_in.pop();
  }
  while (!lsu_drained_in.empty()) {
    lsu_drained_ = lsu_drained_in.peek();
    lsu_drained_in.pop();
  }
#ifdef FENCE_DCACHE_PATH
  for (uint32_t i = 0; i < DCACHE_PATH_NUM_LEVELS; ++i) {
    auto &in = dcache_path_idle_in.at(i);
    while (!in.empty()) {
      bool idle = in.pop();
      if (idle != dcache_path_idle_[i]) {
        dcache_path_idle_[i] = idle;
        auto &busy = dcache_path_busy_.at(dcache_path_level_block(i));
        if (idle) {
          --busy;
        } else {
          ++busy;
        }
      }
    }
  }
#endif
  while (!pending_alm_empty_in.empty()) {
    auto& level = pending_alm_empty_in.peek();
    pending_alm_empty_.at(level.wid) = level.value;
    pending_alm_empty_in.pop();
  }
  while (!fflags_in.empty()) {
    auto &wr = fflags_in.peek();
    csr_unit_->write_fflags(wr.wid, wr.fflags);
    fflags_in.pop();
  }
#ifdef VX_CFG_EXT_RASTER_ENABLE
  // A primitive-order grant resumes its warp through a register.
  for (uint32_t wid : frag_order_->tick(frag_starts_)) {
    warp_ctl_out.send(WarpCtl(wid, WarpCtl::RELEASE), 1);
  }
  frag_starts_.clear();
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
  rtu_unit_->tick(starts_);
  starts_.reset();
#endif
#ifdef WARP_START_ENABLE
  this->sample_starts();
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
  // Drain RTU records. Each lands in the hit window as it arrives: a TERMINAL
  // with the trace's final hits, a CB_YIELD with a candidate the warp decides
  // and answers with vx_rt_continue. A parked WAIT that names the record's
  // trace completes with its status word. Pre-check output.full() before the
  // destructive on_record().
  while (!rtu_rsp_in.empty()) {
    auto &rsp = rtu_rsp_in.peek();
    uint32_t bid = 0;
    if (rtu_unit_->record_would_writeback(rsp, &bid) && Outputs.at(bid).full()) {
      break; // backpressure: retry next tick
    }
    auto wb = rtu_unit_->on_record(rsp);
    if (wb.trace) {
      this->release_wait(wb.trace, kSchedUnlockDelay);
      this->send_out(wb.block_id, wb.trace, this->latency_of(wb.trace), PE_OTHER);
      DT(3, "rtu-record deliver: core=" << core_->id() << ", wid=" << wb.trace->wid);
    }
    rtu_rsp_in.pop();
  }
#endif

#ifdef VX_CFG_EXT_TEX_ENABLE
	// Drain TEX completions FIRST. TexCore returns each finished trace via
	// tex_rsp_in; copy filtered texels into dst_data and forward the trace
	// onto the originally-recorded writeback output lane.
	while (!tex_rsp_in.empty()) {
		auto& rsp = tex_rsp_in.peek();
		auto& output = Outputs.at(rsp.block_id);
		if (output.full())
			break;
		instr_trace_t* trace = rsp.trace;
		for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
			if (!trace->tmask.test(t)) continue;
			trace->dst_data[t].i = rsp.texels[t];   // rd = texel
		}
		{
			// Unit latency is already modeled by the TEX pipeline; charge only
			// the gather/writeback hop.
			this->send_out(rsp.block_id, trace, 2, PE_OTHER);
			DT(3, "tex-rsp deliver: core=" << core_->id() << ", wid=" << trace->wid);
		}
		tex_rsp_in.pop();
	}
#endif

  // A block may queue a warp-control request this cycle if its buffer had
  // room at the start of it, before this cycle's grant frees an entry.
  bool sh_room[VX_CFG_NUM_SFU_BLOCKS];
  for (uint32_t b = 0; b < VX_CFG_NUM_SFU_BLOCKS; ++b) {
    sh_room[b] = sh_req_buf_.at(b).size() < SH_REQ_BUF_SIZE;
  }
  if (kWctlBuffered) {
    this->grant_shared();
  }

  // Grant each other shared resource to one requesting block this cycle.
  SharedRes want[VX_CFG_NUM_SFU_BLOCKS];
  int winner[RES_COUNT];
  instr_trace_t* winner_head[RES_COUNT] = {};
	for (uint32_t r = 0; r < RES_COUNT; ++r) {
		winner[r] = -1;
	}
	for (uint32_t b = 0; b < VX_CFG_NUM_SFU_BLOCKS; ++b) {
		want[b] = this->shared_res(b);
	}
	for (uint32_t r = RES_WCTL; r < RES_COUNT; ++r) {
		for (uint32_t i = 0; i < VX_CFG_NUM_SFU_BLOCKS; ++i) {
			uint32_t b = (res_rr_[r] + i) % VX_CFG_NUM_SFU_BLOCKS;
      bool wants = (want[b] == r);
#ifdef VX_CFG_EXT_RTU_ENABLE
      // a block's side beats ask for the RTU request channel as its ops do
      wants = wants || (r == RES_RTU && rtu_unit_->side_pending(b));
#endif
      if (wants) {
        winner[r] = b;
        winner_head[r] = Inputs.at(b).empty() ? nullptr : Inputs.at(b).peek();
        break;
      }
    }
  }
#ifdef VX_CFG_EXT_RTU_ENABLE
  // The block holding the request channel sends its side beat ahead of its op.
  int rtu_side_block = -1;
  if (winner[RES_RTU] >= 0 && rtu_unit_->send_side(winner[RES_RTU])) {
    rtu_side_block = winner[RES_RTU];
  }
#endif

  // PE switch: peek input, route to the matching sub-unit (WCTL / CSR /
  // DXA / TEX / OM / RASTER) by op_type, gather to the single result port.
  for (uint32_t b = 0; b < VX_CFG_NUM_SFU_BLOCKS; ++b) {
    auto &input = Inputs.at(b);
    if (input.empty()) {
      continue;
    }
    if (want[b] != RES_NONE && winner[want[b]] != int(b)) {
      continue; // another block holds the shared resource this cycle
    }
#ifdef VX_CFG_EXT_RTU_ENABLE
    if (want[b] == RES_RTU && rtu_side_block == int(b)) {
      continue; // its side beat took the request channel
    }
#endif
    auto &output = Outputs.at(b);
    auto trace = input.peek();

#ifdef VX_CFG_EXT_TEX_ENABLE
		// TEX path is async: don't gate on output.full() yet — that check
		// happens on completion. Submit only.
		if (std::get_if<TexType>(&trace->op_type)) {
			// vx_tex: u/v/lod are already in src_data[0..2] (rs1/rs2/rs3). TEX does
			// not read or write the hit window, so there is nothing to
			// stage and nothing to sequence -- one request, one response.
			if (!tex_unit_->process(trace, b))
				continue; // backpressure — leave trace in input, retry next cycle
			input.pop();
			continue;
		}
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
    // Graphics-window / RTU dispatch. SETW (write) and GETW/GETWF (windowed
    // read) are pure register-window ops, available whenever any FF consumer
    // is built. The RTU-specific ops (CB_RET / TRACE / WAIT) are gated on
    // VX_CFG_EXT_RTU_ENABLE — they are only ever decoded with the RTU built,
    // and they touch rtu_unit_ which does not exist otherwise.
    //   SETW / GETW[F]      — synchronous graphics-window updates / reads.
    //   TRACE              — synchronous writeback of handle 0; the
    //                          ray walks async in RtuCore.
    //   WAIT               — fast path (short-circuit) when the TERMINAL
    //                          already landed; otherwise parked in RtuUnit.
    //   CB_RET              — async (TEX-shape): submit, drop input.
    if (auto rtu_p = std::get_if<GfxwType>(&trace->op_type)) {
#ifdef VX_CFG_EXT_RTU_ENABLE
			if (*rtu_p == GfxwType::CB_RET) {
				// Send the per-lane action to RtuCore via the bus and retire the
				// CB_RET op synchronously (no rd). The dispatcher follows up with
				// `mret` to resume the kernel at the post-WAIT PC.
				//
				// Both stall checks come BEFORE the send: process_cb_ret puts the
				// action packet on the bus, and a uop that cannot retire is re-run
				// from the head of the input queue next cycle — which would resolve
				// the same candidate twice.
				if (output.full()) continue;
        // The shader's t, then its hitAttribute.
        if (rtu_beats_pending(b, trace, 2))
          continue;
        if (!rtu_unit_->process_cb_ret(trace, b))
          continue; // bus backpressure — nothing was sent
        rtu_beats_.at(b).trace = nullptr;
        this->send_out(b, trace, this->latency_of(trace), PE_OTHER);
        input.pop();
        continue;
      }
			// Each TRACE/WAIT macro-op
			// arrives here already expanded by the per-warp sequencer into
			// micro-ops; args.uop is the micro-op index.
			if (*rtu_p == GfxwType::TRACE) {
        // All 4 uops complete synchronously (the async traversal kicks
        // off when uop 3 arms the trace). Backpressure: no free staging
        // entry of the warp at uop 0, bus full at uop 3 — retry the same
        // uop next cycle.
        auto args = std::get<IntrGfxwArgs>(trace->instr_ptr->get_args());
        if (output.full())
          continue;
        if (rtu_beats_pending(b, trace, RtuUopGen::beats(args.uop)))
          continue;
        if (!rtu_unit_->process_trace_uop(trace, b, args.uop))
          continue;
        rtu_beats_.at(b).trace = nullptr;
        // The ARM uop hands the RTU the ray: the burst is done, and the
        // warp runs on to its WAIT.
        if (args.uop == RtuUopGen::kArmUop) {
          sched_unlock_out.send(trace->wid, kSchedUnlockDelay);
        }
        this->send_out(b, trace, this->latency_of(trace), PE_OTHER);
        input.pop();
        continue;
      }
			if (*rtu_p == GfxwType::WAIT) {
        // Single-op block: it names its trace to the RTU and parks, or
        // completes now when the window already holds the record. A WAIT on
        // a record already in the window still wakes through the unit's
        // result stage, a cycle later.
        if (rtu_unit_->wait_would_complete(trace) && output.full()) {
          continue;
        }
        instr_trace_t *wb = nullptr;
        if (!rtu_unit_->process_wait(trace, b, &wb)) {
          continue; // bus backpressure — nothing was sent
        }
        if (wb) {
          this->release_wait(wb, kSchedUnlockDelay + 1);
          this->send_out(b, wb, this->latency_of(wb) + 1, PE_OTHER);
        }
        input.pop();
        continue;
			}
#endif // VX_CFG_EXT_RTU_ENABLE
			// GETWF / GETW: FP / GP windowed read, expanded by the
			// sequencer into one synchronous uop per window slot (args.uop = slot
			// offset). Reads are synchronous; any ordering vs terminal is enforced
			// by the optional rs1 scoreboard chain (vx_rt_wait sets it to status).
			if (*rtu_p == GfxwType::GETWF || *rtu_p == GfxwType::GETW) {
				auto args = std::get<IntrGfxwArgs>(trace->instr_ptr->get_args());
				if (output.full()) continue;
				rtu_window_.process_getw_uop(trace, args.uop, *rtu_p == GfxwType::GETWF);
				this->send_out(b, trace, this->latency_of(trace), PE_OTHER);
				input.pop();
				continue;
			}
    }
#endif // VX_CFG_EXT_RTU_ENABLE

    // A CSR op is held a cycle before it may fire: the CTA context RAMs are
    // read and the CSR decode registered in it. The wait restarts per op, so
    // the CSR path takes one op every two cycles.
    const bool is_csr = std::get_if<CsrType>(&trace->op_type) != nullptr;
    if (is_csr && csr_read_done_.at(b) != trace) {
      csr_read_done_.at(b) = trace;
			continue;
    }

    // With several SFU blocks, a warp-control op that ends a shared request
    // queues it in its block's buffer. A posted request completes as it is
    // queued; a barrier arrive, the one request with a response, is queued
    // once the LSU has drained and completes once the unit has answered it.
    // A thread-mask op may retire its warp, so it fires only while the buffer
    // has room. A sole block is answered in the cycle it asks, like any
    // other op.
    auto wctl_p = std::get_if<WctlType>(&trace->op_type);
    bool bar_arrive = false;
    bool sh_post = false;
    bool sh_room_only = false;
    if (kWctlBuffered && wctl_p && trace->eop) {
      bar_arrive = *wctl_p == WctlType::BAR && std::get<IntrWctlArgs>(trace->instr_ptr->get_args()).is_bar_arrive;
      sh_post = !bar_arrive && wctl_unit_->is_shared(trace);
      sh_room_only = *wctl_p == WctlType::TMC || *wctl_p == WctlType::PRED;
    }
    if (bar_arrive) {
      auto &ba = bar_arrive_.at(b);
      if (ba.trace != trace) {
        if (!sh_room[b] || !this->mem_drained(trace)) {
          continue;
        }
        ba = BarArrive();
        ba.trace = trace;
        ShReq req;
        req.queued = SimPlatform::instance().cycles();
        req.arrive = trace;
        sh_req_buf_.at(b).push_back(req);
        continue;
      }
      if (!ba.granted || SimPlatform::instance().cycles() <= ba.grant_cycle || output.full()) {
        continue;
      }
    }

#ifdef VX_CFG_EXT_TFU_ENABLE
    // Each SFU block has its own TFU serializer, as in the RTL.
    if (std::get_if<TfuType>(&trace->op_type)) {
      if (output.full()) {
        continue;
      }
      if (!tfu_units_.at(b).process(trace)) {
        continue;
      }
      trace->resume_warp = trace->fetch_stall;
      this->send_out(b, trace, this->latency_of(trace) + TfuUnit::kLatency, PE_OTHER);
      input.pop();
      continue;
    }
#endif

		if (output.full())
			continue; // stall — no side effects this tick

		// The warp-control and CSR units each answer through their own
		// two-entry result buffer ahead of the shared response switch.
		const bool is_wctl = std::get_if<WctlType>(&trace->op_type) != nullptr;
		const PeClass pe = is_csr ? PE_CSR : (is_wctl ? PE_WCTL : PE_OTHER);
		if (pe != PE_OTHER && this->pe_buf_full(b, pe))
			continue;

    // WSYNC has a structural gate: cannot complete until prior insts retire.
    if (wctl_p) {
      if (trace->eop) {
        if (*wctl_p == WctlType::WSYNC) {
          if (!pending_alm_empty_.at(trace->wid)) {
            continue; // wait for the warp's prior instrs to retire
          }
        } else if (*wctl_p == WctlType::FRAG_RELEASE || (*wctl_p == WctlType::BAR && !bar_arrive)) {
          // FRAG_RELEASE drains as a barrier does, local writes included (RTL wctl)
          if (!this->mem_drained(trace)) {
            continue;
          }
        }
      }
    }

    if ((sh_post || sh_room_only) && !sh_room[b]) {
      continue;
    }

    bool release_warp = trace->fetch_stall;
    WarpCtl ctl(trace->wid, WarpCtl::RELEASE);
    if (bar_arrive) {
      release_warp = bar_arrive_.at(b).release_warp;
      ctl = bar_arrive_.at(b).ctl;
      bar_arrive_.at(b).trace = nullptr;
    } else if (wctl_p) {
      WctlShared shared;
      release_warp = wctl_unit_->process(trace, &ctl, &shared);
      if (sh_post) {
        ShReq req;
        req.queued = SimPlatform::instance().cycles();
        req.shared = shared;
        req.send_ctl = ctl.op == WarpCtl::EXIT || ctl.op == WarpCtl::WSPAWN;
        req.ctl = ctl;
        sh_req_buf_.at(b).push_back(req);
        if (req.send_ctl) {
          ctl = WarpCtl(trace->wid, WarpCtl::RELEASE);
        }
      } else {
        wctl_unit_->apply(shared);
#ifdef VX_CFG_EXT_RASTER_ENABLE
        // an exiting warp releases the primitive-order ticket it still holds
        if (ctl.op == WarpCtl::EXIT) {
          frag_order_->exit(trace->wid);
        }
#endif
      }
    } else if (is_csr) {
      csr_unit_->process(trace);
      csr_read_done_.at(b) = nullptr;
      // An mstatus access holds its warp from decode; it is released as the
			// request fires, not when its result retires.
			if (trace->fetch_stall && trace->eop) {
        warp_ctl_out.send(WarpCtl(trace->wid, WarpCtl::RELEASE), 1);
        release_warp = false;
      }
#ifdef VX_CFG_EXT_DXA_ENABLE
		} else if (std::get_if<DxaType>(&trace->op_type)) {
			// process() returns nullptr on backpressure (idempotent retry next
			// cycle) or the trace on success → fall through to send/pop.
			if (!dxa_unit_->process(trace)) {
				continue;
			}
#endif
		}

		uint32_t delay = this->latency_of(trace);
		this->send_out(b, trace, delay, pe);
    // Warp-control refines the default (fetch_stall) release decision: a
    // sync-barrier or a not-yet-last barrier arrival keeps the warp parked
    // until the barrier unit releases it. Any other warp-control op sends its
    // warp-state update to the scheduler as it resolves, which releases the
    // warp, retires it, or, for a wspawn, releases it once the spawned warps
    // launch; a join first pops the divergence stack, which takes one more
    // cycle.
    if (wctl_p && trace->eop && (release_warp || ctl.op != WarpCtl::RELEASE)) {
      warp_ctl_out.send(ctl, (*wctl_p == WctlType::JOIN) ? 2 : 1);
      release_warp = false;
    }
    trace->resume_warp = release_warp;

    input.pop();
  }

  // A granted request that went through moves its resource's pointer past it.
  for (uint32_t r = RES_WCTL; r < RES_COUNT; ++r) {
    if (winner[r] < 0) {
      continue;
    }
    auto &input = Inputs.at(winner[r]);
    bool granted = winner_head[r] && (input.empty() || input.peek() != winner_head[r]);
#ifdef VX_CFG_EXT_RTU_ENABLE
    granted = granted || (r == RES_RTU && rtu_side_block == winner[r]);
#endif
    if (granted) {
      res_rr_[r] = (winner[r] + 1) % VX_CFG_NUM_SFU_BLOCKS;
    }
  }
}

// The primitive-order merge and the RTU's warp-start watch step every cycle.
// A queued warp-control request waits for its grant.
bool SfuUnit::busy() const {
  if (VX_CFG_EXT_RASTER_ENABLED != 0 || VX_CFG_EXT_RTU_ENABLED != 0) {
    return true;
  }
  for (auto &buf : sh_req_buf_) {
    if (!buf.empty()) {
      return true;
    }
  }
  return false;
}

// The shared unit grants one queued request per cycle, round-robin over the
// blocks whose oldest entry was queued in an earlier cycle.
void SfuUnit::grant_shared() {
  uint64_t now = SimPlatform::instance().cycles();
  for (uint32_t i = 0; i < VX_CFG_NUM_SFU_BLOCKS; ++i) {
    uint32_t b = (sh_rr_ + i) % VX_CFG_NUM_SFU_BLOCKS;
    auto &buf = sh_req_buf_.at(b);
    if (buf.empty() || buf.front().queued >= now) {
      continue;
    }
    ShReq req = buf.front();
    buf.pop_front();
    if (req.arrive) {
      // the arrive reads the barrier's phase as it takes effect
      auto &ba = bar_arrive_.at(b);
      WctlShared shared;
      ba.release_warp = wctl_unit_->process(req.arrive, &ba.ctl, &shared);
      wctl_unit_->apply(shared);
      ba.granted = true;
      ba.grant_cycle = now;
    } else {
      wctl_unit_->apply(req.shared);
      if (req.send_ctl) {
        warp_ctl_out.send(req.ctl, 1);
#ifdef VX_CFG_EXT_RASTER_ENABLE
        // an exiting warp releases the primitive-order ticket it still holds
        if (req.ctl.op == WarpCtl::EXIT) {
          frag_order_->exit(req.ctl.wid);
        }
#endif
      }
    }
    sh_rr_ = (b + 1) % VX_CFG_NUM_SFU_BLOCKS;
    break;
  }
}

void SfuUnit::on_reset() {
  csr_unit_->reset(SimPlatform::instance().launch_resetting());
  std::fill(std::begin(res_rr_), std::end(res_rr_), 0);
	csr_read_done_.fill(nullptr);
#ifdef VX_CFG_EXT_RTU_ENABLE
  rtu_beats_.fill(RtuBeats{});
#endif
  bar_arrive_.fill(BarArrive{});
  for (auto &buf : sh_req_buf_) {
    buf.clear();
  }
  sh_rr_ = 0;
  lsu_drained_ = ~0u;
  requests_sent_ = ~0u;
#ifdef FENCE_DCACHE_PATH
  dcache_path_idle_.fill(true);
  dcache_path_busy_.fill(0);
#endif
  pending_alm_empty_.fill(true);
#ifdef VX_CFG_EXT_RASTER_ENABLE
  frag_order_->reset();
  frag_starts_.clear();
  frag_launches_.clear();
#endif
#ifdef WARP_START_ENABLE
  active_r_.reset();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  starts_.reset();
#endif
  for (auto &q : out_pe_) {
    q.clear();
  }
}

#ifdef WARP_START_ENABLE
// A warp starts a program as its active bit rises: a CTA fire or a wspawn.
// The SFU ticks after the core, so it sees a bit the cycle the scheduler
// raises it, and the start takes effect the next cycle, through a register.
// Mirrors: VX_rtu_unit's w_start and VX_frag_order_unit's launch.
void SfuUnit::sample_starts() {
  const WarpMask &active = sched_.active_warps();
  WarpMask rising = active & ~active_r_;
  active_r_ = active;
#ifdef VX_CFG_EXT_RTU_ENABLE
  starts_ |= rising;
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
  // The dispatcher takes one launch at a time and fires a fragment launch's
  // single warp before it takes the next, so that warp is the next to start.
  if (rising.any() && !frag_launches_.empty()) {
    VX_ASSERT(rising.count() == 1, "several warps started with a fragment launch pending");
    uint32_t wid = 0;
    while (!rising.test(wid)) {
      ++wid;
    }
    frag_starts_.push_back(FragStart{wid, frag_launches_.front()});
    frag_launches_.pop_front();
  }
#endif
}
#endif

#ifdef VX_CFG_EXT_RASTER_ENABLE
void SfuUnit::on_frag_launch(const FragLaunch &launch) {
  frag_launches_.push_back(launch);
}
#endif

SfuUnit::SharedRes SfuUnit::shared_res(uint32_t block) {
	auto& input = Inputs.at(block);
	if (input.empty()) {
		return RES_NONE;
	}
	auto trace = input.peek();
#ifdef VX_CFG_EXT_TEX_ENABLE
	if (std::get_if<TexType>(&trace->op_type)) {
		return RES_TEX;
	}
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
	if (auto rtu_p = std::get_if<GfxwType>(&trace->op_type)) {
    // a block asks for the request channel only when its op can send a beat
    if ((*rtu_p == GfxwType::TRACE || *rtu_p == GfxwType::CB_RET || *rtu_p == GfxwType::WAIT) && rtu_unit_->op_ready(trace, block)) {
      return RES_RTU;
    }
  }
#endif
#ifdef VX_CFG_EXT_DXA_ENABLE
	if (std::get_if<DxaType>(&trace->op_type)) {
		return RES_DXA;
	}
#endif
  // With several blocks, warp-control requests queue toward the shared unit.
  if (auto wctl_p = std::get_if<WctlType>(&trace->op_type); wctl_p && !kWctlBuffered) {
    // A block requests only when its op could fire this cycle.
    if (Outputs.at(block).full()) {
      return RES_NONE;
    }
    if ((*wctl_p == WctlType::BAR || *wctl_p == WctlType::FRAG_RELEASE) && trace->eop
     && !this->mem_drained(trace)) {
      return RES_NONE;
    }
    if (wctl_unit_->is_shared(trace)) {
      return RES_WCTL;
    }
  }
  return RES_NONE;
}
