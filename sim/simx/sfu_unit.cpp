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
#include "core.h"
#include "socket.h"
#include "cluster.h"
#include "scheduler.h"
#include "mem/local_mem.h"
#include "debug.h"
#ifdef VX_CFG_EXT_RTU_ENABLE
#include <VX_types.h>
#endif

using namespace vortex;

// With several SFU blocks, their TEX/RTU/DXA requests merge onto the core's bus
// through one registered arbiter stage.
static constexpr uint32_t kBusMergeDelay = (VX_CFG_NUM_SFU_BLOCKS > 1) ? 1 : 0;
// With several SFU blocks, warp-control requests are registered toward the
// core-wide warp-control unit; a sole block reaches it directly.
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
#ifdef VX_CFG_VM_ENABLE
    , dcache_path_idle_in(this, DCACHE_PATH_NUM_LEVELS, 2)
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

// BAR (vx_barrier and vx_barrier_arrive) is also a workgroup-scope memory
// barrier (CUDA __syncthreads, OpenCL barrier(CLK_LOCAL_MEM_FENCE)): the
// warp's earlier instructions must have reached the LSU and every request must
// have left the LSU blocks for the data cache, or been taken in by the local
// memory's engines.
bool SfuUnit::mem_drained(uint32_t wid) const {
#ifdef VX_CFG_VM_ENABLE
  if (dcache_path_busy_ != 0) {
    return false;
  }
#endif
  return pending_alm_empty_.at(wid) && lsu_drained_ && core_->mem_req_drained();
}

void SfuUnit::on_tick() {
  while (!lsu_drained_in.empty()) {
    lsu_drained_ = lsu_drained_in.peek();
    lsu_drained_in.pop();
  }
#ifdef VX_CFG_VM_ENABLE
  for (uint32_t i = 0; i < DCACHE_PATH_NUM_LEVELS; ++i) {
    auto &in = dcache_path_idle_in.at(i);
    while (!in.empty()) {
      bool idle = in.pop();
      if (idle != dcache_path_idle_[i]) {
        dcache_path_idle_[i] = idle;
        if (idle) {
          --dcache_path_busy_;
        } else {
          ++dcache_path_busy_;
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

  // Grant each shared resource to one requesting block this cycle.
  SharedRes want[VX_CFG_NUM_SFU_BLOCKS];
  int winner[RES_COUNT];
  instr_trace_t* winner_head[RES_COUNT] = {};
	for (uint32_t r = 0; r < RES_COUNT; ++r) {
		winner[r] = -1;
	}
	for (uint32_t b = 0; b < VX_CFG_NUM_SFU_BLOCKS; ++b) {
		want[b] = this->shared_res(b);
	}
#if defined(VX_CFG_EXT_DXA_ENABLE) && VX_CFG_DXA_COMPACT
  // Each block's warp-shared port takes the warp-control unit's request or
  // the DXA's posted barrier request, round robin when both ask; the
  // winner then competes for the shared unit as the block's request.
  bool dxa_bar[VX_CFG_NUM_SFU_BLOCKS] = {};
  bool wctl_held[VX_CFG_NUM_SFU_BLOCKS] = {};
  for (uint32_t b = 0; b < VX_CFG_NUM_SFU_BLOCKS; ++b) {
    if (dxa_unit_->bar_ready(b)) {
      const bool wctl = (want[b] == RES_WCTL);
      dxa_bar[b] = !wctl || !dxa_unit_->bar_last(b);
      wctl_held[b] = wctl && dxa_bar[b];
    }
  }
  bool dxa_bar_won = false;
#endif // VX_CFG_DXA_COMPACT
  for (uint32_t r = RES_WCTL; r < RES_COUNT; ++r) {
    for (uint32_t i = 0; i < VX_CFG_NUM_SFU_BLOCKS; ++i) {
      uint32_t b = (res_rr_[r] + i) % VX_CFG_NUM_SFU_BLOCKS;
#if defined(VX_CFG_EXT_DXA_ENABLE) && VX_CFG_DXA_COMPACT
      if (r == RES_WCTL && dxa_bar[b]) {
        winner[r] = b;
        dxa_bar_won = true;
        dxa_unit_->bar_grant(b, bar_req_out);
        if (wctl_held[b]) {
          dxa_unit_->set_bar_last(b, true);
        }
        break;
      }
#endif // VX_CFG_DXA_COMPACT
      if (want[b] == r) {
        winner[r] = b;
        winner_head[r] = Inputs.at(b).peek();
        break;
      }
    }
  }

  // PE switch: peek input, route to the matching sub-unit (WCTL / CSR /
  // DXA / TEX / OM / RASTER) by op_type, gather to the single result port.
  for (uint32_t b = 0; b < VX_CFG_NUM_SFU_BLOCKS; ++b) {
    auto &input = Inputs.at(b);
    if (input.empty())
      continue;
    if (want[b] != RES_NONE && winner[want[b]] != int(b)) {
      continue; // another block holds the shared resource this cycle
    }
    auto &output = Outputs.at(b);
    auto trace = input.peek();
#if defined(VX_CFG_EXT_DXA_ENABLE) && VX_CFG_DXA_COMPACT
    if (wctl_held[b]) {
      continue; // the block's DXA barrier request took the port
    }
#endif // VX_CFG_DXA_COMPACT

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

    // A barrier arrive is the one shared request with a response. With
		// several SFU blocks its request is registered toward the shared unit,
		// which answers it two cycles after it is sent; it is sent once the LSU
		// has drained, and the arrival takes effect as it is sent, as the
		// unit's one grant per cycle orders it among the other arrivals. A sole
		// block is answered in the cycle it asks, like any other op.
		bool bar_arrive = false;
		if (auto wctl_p = std::get_if<WctlType>(&trace->op_type);
		    kWctlBuffered && wctl_p && *wctl_p == WctlType::BAR && trace->eop) {
			auto args = std::get<IntrWctlArgs>(trace->instr_ptr->get_args());
			bar_arrive = args.is_bar_arrive;
		}
		if (bar_arrive) {
			auto& ba = bar_arrive_.at(b);
			uint64_t now = SimPlatform::instance().cycles();
			if (ba.trace != trace) {
				if (!this->mem_drained(trace->wid)) {
					continue;
				}
				ba = BarArrive{trace, now, false, WarpCtl()};
				ba.release_warp = wctl_unit_->process(trace, &ba.ctl);
				continue;
			}
			if (now < ba.sent + 2 || output.full()) {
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
		if (auto wctl_p = std::get_if<WctlType>(&trace->op_type)) {
			if (trace->eop) {
				if (*wctl_p == WctlType::WSYNC) {
					if (!pending_alm_empty_.at(trace->wid))
						continue; // wait for the warp's prior instrs to retire
        } else if (*wctl_p == WctlType::FRAG_RELEASE || (*wctl_p == WctlType::BAR && !bar_arrive)) {
					if (!this->mem_drained(trace->wid))
						continue;
				}
			}
		}

		bool release_warp = trace->fetch_stall;
    WarpCtl ctl(trace->wid, WarpCtl::RELEASE);
    if (bar_arrive) {
      release_warp = bar_arrive_.at(b).release_warp;
      ctl = bar_arrive_.at(b).ctl;
      bar_arrive_.at(b).trace = nullptr;
    } else if (std::get_if<WctlType>(&trace->op_type)) {
      release_warp = wctl_unit_->process(trace, &ctl);
#ifdef VX_CFG_EXT_RASTER_ENABLE
      // an exiting warp releases the primitive-order ticket it still holds
      if (ctl.op == WarpCtl::EXIT) {
        frag_order_->exit(trace->wid);
      }
#endif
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
      // Compact forms 3 and 4 also post their barrier request (expect_tx,
      // and form 4's arrival); the unit holds the copy until it is granted.
      if (!dxa_unit_->process(trace, b)) {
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
    if (auto wctl_p = std::get_if<WctlType>(&trace->op_type); wctl_p && trace->eop && (release_warp || ctl.op != WarpCtl::RELEASE)) {
      warp_ctl_out.send(ctl, (*wctl_p == WctlType::JOIN) ? 2 : 1);
      release_warp = false;
    }
    trace->resume_warp = release_warp;

    input.pop();
  }

#if defined(VX_CFG_EXT_DXA_ENABLE) && VX_CFG_DXA_COMPACT
  if (dxa_bar_won) {
    // the DXA's barrier request went through: the shared unit's pointer moves past its block
    res_rr_[RES_WCTL] = (winner[RES_WCTL] + 1) % VX_CFG_NUM_SFU_BLOCKS;
    winner[RES_WCTL] = -1;
  } else if (winner[RES_WCTL] >= 0 && dxa_unit_->bar_ready(winner[RES_WCTL])) {
    // the warp-control unit won its block's port while the DXA also asked
    dxa_unit_->set_bar_last(winner[RES_WCTL], false);
  }
  for (uint32_t b = 0; b < VX_CFG_NUM_SFU_BLOCKS; ++b) {
    dxa_unit_->release(b);
  }
#endif // VX_CFG_DXA_COMPACT

  // A granted request that went through moves its resource's pointer past it.
	for (uint32_t r = RES_WCTL; r < RES_COUNT; ++r) {
		if (winner[r] < 0) {
			continue;
		}
		auto& input = Inputs.at(winner[r]);
		if (input.empty() || input.peek() != winner_head[r]
		 || bar_arrive_.at(winner[r]).trace == winner_head[r]) {
			res_rr_[r] = (winner[r] + 1) % VX_CFG_NUM_SFU_BLOCKS;
		}
	}
}

// The primitive-order merge and the RTU's warp-start watch step every cycle,
// and the DXA's posted barrier requests and held copies while it has any.
bool SfuUnit::busy() const {
#if defined(VX_CFG_EXT_DXA_ENABLE) && VX_CFG_DXA_COMPACT
  if (dxa_unit_->posted()) {
    return true;
  }
#endif // VX_CFG_DXA_COMPACT
  return VX_CFG_EXT_RASTER_ENABLED != 0 || VX_CFG_EXT_RTU_ENABLED != 0;
}

void SfuUnit::on_reset() {
  csr_unit_->reset(SimPlatform::instance().launch_resetting());
  std::fill(std::begin(res_rr_), std::end(res_rr_), 0);
	csr_read_done_.fill(nullptr);
#ifdef VX_CFG_EXT_RTU_ENABLE
  rtu_beats_.fill(RtuBeats{});
#endif
  bar_arrive_.fill(BarArrive{});
#if defined(VX_CFG_EXT_DXA_ENABLE) && VX_CFG_DXA_COMPACT
  dxa_unit_->reset();
#endif // VX_CFG_DXA_COMPACT
  lsu_drained_ = true;
#ifdef VX_CFG_VM_ENABLE
  dcache_path_idle_.fill(true);
  dcache_path_busy_ = 0;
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
		if (*rtu_p == GfxwType::TRACE || *rtu_p == GfxwType::CB_RET) {
			return RES_RTU;
		}
	}
#endif
#ifdef VX_CFG_EXT_DXA_ENABLE
	if (std::get_if<DxaType>(&trace->op_type)) {
		return RES_DXA;
	}
#endif
	if (auto wctl_p = std::get_if<WctlType>(&trace->op_type)) {
		// a barrier arrive whose request has left no longer needs the port
		if (bar_arrive_.at(block).trace == trace) {
			return RES_NONE;
		}
		// A block requests only when its op could fire this cycle. A barrier
		// arrive's request does not wait on the output: it completes later.
		bool bar_arrive = false;
		if (*wctl_p == WctlType::BAR && trace->eop) {
			bar_arrive = std::get<IntrWctlArgs>(trace->instr_ptr->get_args()).is_bar_arrive;
		}
		if (!bar_arrive && Outputs.at(block).full()) {
			return RES_NONE;
		}
    if ((*wctl_p == WctlType::BAR || *wctl_p == WctlType::FRAG_RELEASE) && trace->eop && !lsu_drained_) {
      return RES_NONE;
    }
    if (wctl_unit_->is_shared(trace)) {
			return RES_WCTL;
		}
	}
	return RES_NONE;
}
