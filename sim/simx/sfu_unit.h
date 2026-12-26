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

#include <deque>

#include <array>
#include <memory>
#include "func_unit.h"
#include "wctl_unit.h"
#include "csr_unit.h"
#include "rtu/rtu_window.h"   // RtuWindow — the RTU hit-window slot file
#ifdef VX_CFG_EXT_DXA_ENABLE
#include "dxa/dxa_unit.h"
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
#include "tex/tex_unit.h"
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
#include "raster/frag_order.h"
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
#include "rtu/rtu_unit.h"
#endif
#ifdef VX_CFG_EXT_TFU_ENABLE
#include "tfu_unit.h"
#endif

namespace vortex {

class TexCore;
class OmCore;
class RasterCore;

// SFU has a single dispatch port that fans out to per-op sub-units
// (WCTL / CSR / DXA / TEX / OM / RASTER) by op_type, then gathers their
// results back to a single result port. Sub-units are plain non-SimObject
// helpers owned here.
//
// TEX takes the DXA-style fire-and-wait path: TexUnit posts a TexReq onto
// `tex_req_out` and the SFU does NOT push the trace onto its writeback
// output — TexCore owns the trace until it returns it via `tex_rsp_in`,
// at which point on_tick() forwards it to the original writeback lane.
class SfuUnit : public FuncUnit<SfuUnit, VX_CFG_NUM_SFU_BLOCKS> {
public:
  SfuUnit(const SimContext &ctx, const char *name, Core *, const Scheduler &sched,
          const Core::PerfStats &core_perf);

  // Resolved warp-control op of a stalled warp, registered toward the
	// scheduler.
	SimPortOut<WarpCtl> warp_ctl_out;
  // Barrier ops, registered into the barrier unit.
  SimPortOut<BarReq> bar_req_out;
  // The exception flags of FP results, into the warps' fflags.
  SimPortIn<FpuCsrWrite> fflags_in;
  // Per warp, whether only the asking WSYNC is still in flight.
  SimPortIn<WarpLevel> pending_alm_empty_in;

  // A warp a unit stalled at decode, released as the op that stalled it
  // retires (the warp id), registered at the unit's output.
  SimPortOut<uint32_t> sched_unlock_out;
  // Writes of the scheduler-held CSRs, registered toward the scheduler.
  SimPortOut<SchedCsrWrite> sched_csr_wr_out;

  // The LSU blocks' drained levels, one bit per block, which a barrier
  // waits on.
  SimPortIn<uint32_t> lsu_drained_in;
  SimPortIn<uint32_t> requests_sent_in;
#ifdef FENCE_DCACHE_PATH
  // The idle levels of this core's dcache path past the core, which a
  // barrier also waits on, indexed as DCACHE_PATH_NUM_LEVELS describes.
  SimPortInArray<bool> dcache_path_idle_in;
#endif

  CsrUnit &csr_unit() { return *csr_unit_; }
  const WctlUnit &wctl_unit() const { return *wctl_unit_; }
#ifdef VX_CFG_EXT_RASTER_ENABLE
  // Fragment launches, from the core's launch path as it passes their payload
  // beat on to the CTA dispatcher; each belongs to the next warp that starts.
  SimEventLink<FragLaunch> frag_launch_in;
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
	// Outbound DXA request channel — bound by Cluster to
	// DxaCore::dxa_req_in[cid]. Owned here (SfuUnit is the SimObject;
	// DxaUnit is a plain helper sub-class).
	SimPortOut<DxaReq> dxa_req_out;
#endif

#ifdef VX_CFG_EXT_TEX_ENABLE
	// Outbound TEX request / inbound TEX response channels. Cluster binds
	// these to the cluster-level TexBus arbiter (which fans into TexCore).
	SimPortOut<TexReq> tex_req_out;
	SimPortIn<TexRsp> tex_rsp_in;
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
	// Outbound RTU request / inbound response channels.
	// Cluster binds these to the cluster-level RtuBus arbiter (which fans
	// into RtuCore). Trace ownership follows the TEX shape: from
	// vx_rt_trace acceptance until RtuRsp arrival, the trace is owned by
	// RtuCore. On rsp arrival, SfuUnit applies the response into
	// RtuUnit's register file and forwards the trace to writeback with
	// the terminal status word.
	SimPortOut<RtuReq> rtu_req_out;
  SimPortIn<RtuRsp> rtu_rsp_in;
#endif

	void on_reset();
	void on_tick();
	bool busy() const;

#ifdef FENCE_DCACHE_PATH
  // None of the core's requests is on the dcache path past its ports: in the
  // dMMU lanes, on the links, or in the dcache's input stages.
  // A level still on its way counts as busy, whichever ticks first.
  bool dcache_path_idle() const {
    for (uint32_t busy : dcache_path_busy_) {
      if (busy != 0) {
        return false;
      }
    }
    for (auto &in : dcache_path_idle_in) {
      if (in.size() != 0) {
        return false;
      }
    }
    return true;
  }
#endif

private:
	uint32_t latency_of(const instr_trace_t* trace) const;

	// Core-wide resources the SFU blocks share: the warp-control resources
	// (barrier unit, wspawn, warp retirement) and the TEX/RTU/DXA buses each
	// accept one request per cycle, granted round-robin per resource.
	enum SharedRes { RES_NONE = 0, RES_WCTL, RES_TEX, RES_RTU, RES_DXA, RES_COUNT };
	SharedRes shared_res(uint32_t block);
	uint32_t res_rr_[RES_COUNT] = {};

#ifdef WARP_START_ENABLE
  // Read for its active warps, whose rising bits are warp starts.
  const Scheduler &sched_;
#endif
	std::unique_ptr<WctlUnit> wctl_unit_;
	std::unique_ptr<CsrUnit>  csr_unit_;
	// The unit a result in the output channel came from: the warp-control and
	// CSR units each hold PE_BUF_SIZE results ahead of the shared response
	// switch, which holds PE_SWITCH_SIZE. Results reach the channel after
	// different delays, so each is kept at its arrival cycle, in the channel's
	// own order.
	enum PeClass : uint8_t { PE_OTHER = 0, PE_WCTL, PE_CSR };
	static constexpr uint32_t PE_BUF_SIZE    = 2;
	static constexpr uint32_t PE_SWITCH_SIZE = 2;
	struct OutPe {
		uint64_t arrive;
		PeClass  pe;
	};
	std::array<std::deque<OutPe>, VX_CFG_NUM_SFU_BLOCKS> out_pe_;
	void sync_out(uint32_t b);
	bool pe_buf_full(uint32_t b, PeClass pe);
	void send_out(uint32_t b, instr_trace_t* trace, uint32_t delay, PeClass pe);
	// A barrier's memory drain: see SfuUnit::mem_drained in sfu_unit.cpp.
  bool mem_drained(const instr_trace_t *trace) const;
  bool lsu_ready(const instr_trace_t *trace, uint32_t blocks) const;
#ifdef VX_CFG_EXT_RASTER_ENABLE
  std::unique_ptr<FragOrder> frag_order_;
  // The fragment warps started in the last cycle, in launch order.
  std::vector<FragStart> frag_starts_;
  // Fragment launches whose warp has not started yet, oldest first.
  std::deque<FragLaunch> frag_launches_;
  void on_frag_launch(const FragLaunch &launch);
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
  // VX_CSR_TEX_DESC, the warp's texture descriptor address, undefined until
  // written: no reset clears it.
  std::array<Word, VX_CFG_NUM_WARPS> tex_desc_{};
#endif
#ifdef WARP_START_ENABLE
  // A warp starts a program as its active bit rises (see
  // SfuUnit::sample_starts): the scheduler's active bits as of the last tick.
  WarpMask active_r_;
  void sample_starts();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  // The warps started in the last cycle.
  WarpMask starts_;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  // A WAIT that returns its status releases its warp through sched_unlock_out,
  // not at commit.
  void release_wait(instr_trace_t *trace, uint32_t delay);
  // An op that streams its registers to the RTU, one per beat, holds its block
  // until the last beat: true while it still has an earlier beat to send.
  bool rtu_beats_pending(uint32_t b, const instr_trace_t *trace, uint32_t beats);
#endif

  // Per block, the CSR op that has spent its one-cycle CTA-context read.
  std::array<const instr_trace_t *, VX_CFG_NUM_SFU_BLOCKS> csr_read_done_{};
#ifdef VX_CFG_EXT_RTU_ENABLE
  // Per block, the op streaming its beats to the RTU and the beats it has left.
  struct RtuBeats {
    const instr_trace_t *trace = nullptr;
    uint32_t left = 0;
  };
  std::array<RtuBeats, VX_CFG_NUM_SFU_BLOCKS> rtu_beats_{};
#endif
  // With several SFU blocks, each block queues its warp-control requests to
  // the core-wide resources in a buffer of SH_REQ_BUF_SIZE entries, which
  // takes a request while it held fewer than that at the start of the cycle.
  // An entry reaches the shared unit's one round-robin grant per cycle the
  // cycle after it is queued; its effects apply as it is granted.
  struct ShReq {
    uint64_t queued = 0;
    // A barrier arrive, which holds its block until the unit answers it;
    // null for a posted request, which completed as it was queued.
    instr_trace_t *arrive = nullptr;
    WctlShared shared;
    // A wspawn or warp retirement, sent to the scheduler at the grant.
    bool send_ctl = false;
    WarpCtl ctl;
  };
  static constexpr uint32_t SH_REQ_BUF_SIZE = 2;
  std::array<std::deque<ShReq>, VX_CFG_NUM_SFU_BLOCKS> sh_req_buf_;
  uint32_t sh_rr_ = 0;
  void grant_shared();
  // Per block, the barrier arrive whose request is queued or granted; the
  // unit answers it, with the phase it writes back, the cycle after the grant.
  struct BarArrive {
    const instr_trace_t *trace = nullptr;
    bool granted = false;
    uint64_t grant_cycle = 0;
    bool release_warp = false;
    WarpCtl ctl;
  };
  std::array<BarArrive, VX_CFG_NUM_SFU_BLOCKS> bar_arrive_{};
  // The newest levels received from the LSU.
  uint32_t lsu_drained_ = ~0u;
  uint32_t requests_sent_ = ~0u;
#ifdef FENCE_DCACHE_PATH
  // The newest level seen on each dcache_path_idle_in port, and how many
  // of each LSU block's, and of the core-wide ones, are busy.
  std::array<bool, DCACHE_PATH_NUM_LEVELS> dcache_path_idle_;
  std::array<uint32_t, VX_CFG_NUM_LSU_BLOCKS + 1> dcache_path_busy_{};
#endif
  // The newest level per warp seen on pending_alm_empty_in.
  std::array<bool, VX_CFG_NUM_WARPS> pending_alm_empty_;
#ifdef VX_CFG_EXT_RTU_ENABLE
	// Shared graphics register window (SETW/GETW/GETWF slot file) used by the RTU
	// ray/hit stream, TEX (vx_tex4) u,v payload + texel, and OM (vx_om4) payload.
	// Declared before rtu_unit_ so it outlives the RtuUnit that borrows it.
	RtuWindow rtu_window_;
#endif
#ifdef VX_CFG_EXT_DXA_ENABLE
	std::unique_ptr<DxaUnit>  dxa_unit_;
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
	std::unique_ptr<TexUnit>  tex_unit_;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
	std::unique_ptr<RtuUnit>    rtu_unit_;
#endif
#ifdef VX_CFG_EXT_TFU_ENABLE
  std::array<TfuUnit, VX_CFG_NUM_SFU_BLOCKS> tfu_units_;
#endif
};

}
