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

#include <array>
#include <deque>
#include <list>
#include <mempool.h>
#include <ringqueue.h>
#include "func_unit.h"
#include "instr.h"
#include "VX_config.h"
#ifdef VX_CFG_EXT_CPA_ENABLE
#include "cpa_engine.h"
#endif

#include <unordered_map>

// The TCU metadata SRAM is present when the tensor core is and any
// metadata-consuming mode (MX or sparse) is enabled. Internal derived macro —
// not a VX_CFG_* knob; same derivation as tcu_unit.h.
#if defined(VX_CFG_EXT_TCU_ENABLE) && (defined(VX_CFG_TCU_MX_ENABLE) || defined(VX_CFG_TCU_SPARSE_ENABLE))
#define TCU_META_ENABLE
#endif

// TCU_LD memory ports: one per TCU block, through the LSU block that serves
// the same warps, when the LSU has one block per TCU block; otherwise all
// TCU blocks share LSU block 0, as in the RTL (VX_tcu_unit).
#ifndef TCU_AGU_PORTS
#define TCU_AGU_PORTS (uint32_t((VX_CFG_NUM_LSU_BLOCKS == VX_CFG_NUM_TCU_BLOCKS) ? VX_CFG_NUM_TCU_BLOCKS : 1))
#endif

namespace vortex {

// Micro-op generator for packed-load macro instructions (PACKLB.F / PACKLH.F).
class LsuUopGen {
public:
  LsuUopGen(PoolAllocator<Instr, 64>& pool) : pool_(pool) {}

  static uint32_t uop_count(const Instr& instr);

  Instr::Ptr get(const Instr& macro_instr, uint32_t uop_index);

private:
  PoolAllocator<Instr, 64>& pool_;
};

// Fence controller
class FenceController {
public:
  bool locked() const { return locked_; }

  void engage(instr_trace_t* trace) {
    trace_ = trace;
    locked_ = true;
  }

  // Try to release the lock. Returns true on success (lock cleared,
  // trace forwarded). Conditions: pending-requests table empty AND
  // output channel can accept the trace.
  bool try_release(SimPortIn<instr_trace_t*>& out, bool pending_empty) {
    if (!locked_) return false;
    if (!pending_empty) return false;
    // the token's answer retires as a load's response does: the response
    // buffer, then the result arbiter's register
    if (out.full()) return false;
    out.push(trace_, 2);
    locked_ = false;
    trace_ = nullptr;
    return true;
  }

  instr_trace_t* trace() const { return trace_; }

  void reset() { trace_ = nullptr; locked_ = false; }

private:
  instr_trace_t* trace_ = nullptr;
  bool locked_ = false;
};

class LsuUnit : public FuncUnit<LsuUnit, VX_CFG_NUM_LSU_BLOCKS> {
public:
	LsuUnit(const SimContext& ctx, const char* name, Core*);
	~LsuUnit();

#ifdef TCU_META_ENABLE
	// TCU metadata client ports (TCU_AGU_PORTS, starting at block 0): TCU_LD
	// load requests arbitrate with the block's own traffic into its
	// lmem_switch; response fragments return here with the client's own tag
	// restored.
	SimPortInArray<LsuReq> TcuReqIn;
	SimPortOutArray<LsuRsp> TcuRspOut;
#endif

  // Per block: the lanes of a request toward the data cache and toward
  // local memory, each into its own lmem switch output buffer, and the
  // switch's one-entry response buffer.
  SimPortOutArray<LsuReq> dc_req_out;
  SimPortOutArray<LsuReq> lmem_req_out;
  SimPortInArray<LsuRsp> mem_rsp_in;

  // The drained level, sent whenever it changes.
  SimPortOut<bool> drained_out;

#ifdef VX_CFG_EXT_CPA_ENABLE
  // Per block: copy fills to the local memory, ahead of the block's own
  // requests there.
  SimPortOutArray<LsuReq> cpa_fill_out;
#endif

  // Returns true when all LSU blocks have no in-flight requests.
	bool drained() const;

	// A 64-bit atomic on a 32-bit hart: a register-pair atomic.
	static bool is_pair_amo(const instr_trace_t* trace);

	void on_reset();
	void on_tick();
	bool busy() const;

  // The core's load and store perf counters; kept across resets.
  struct PerfStats {
    uint64_t loads = 0;
    uint64_t stores = 0;
    uint64_t load_latency = 0;
  };
  const PerfStats &perf_stats() const { return perf_; }

private:
  PerfStats perf_;

  void compute_addrs(uint32_t b, instr_trace_t* trace);
  void check_amo(uint32_t b, instr_trace_t* trace);

	// Per-cycle handlers.
	void process_response_step(uint32_t b);
	void process_request_step(uint32_t b);
	void send_fence_token(uint32_t b);

  // Whether the switch output buffers the lanes of a request address can
  // take it this cycle, and the request's split into them.
  bool req_ready(uint32_t b, bool to_dc, bool to_lmem);
  void send_req(uint32_t b, const LsuReq &req);

  // Drain Inputs[b] into req_queue.
	void ingest_inputs(uint32_t b, bool queue_room, uint32_t reads_held);
  void ingest_staged(uint32_t b, bool queue_room, uint32_t reads_held);
#ifdef LSU_WIDE_ENABLE
  static bool wide_input_hold(const instr_trace_t *trace, uint32_t *passes, uint32_t *empty);
#endif

  struct mem_addr_size_t {
		uint64_t addr;
		uint32_t size;
		uint64_t data;
		uint64_t amo_cmp;
		uint32_t tid;
#ifdef LSU_WIDE_ENABLE
    // a wide load's slot within its thread's words
    uint32_t slot;
#endif
	};

	// A register-pair atomic in flight. A warp's pair uops reach its block in
	// program order, so each state is matched by (warp, packet) to the oldest
	// one still waiting for that uop: AMO_CMP opens it with the comparand, the
	// AMO claims it and fills `hi` from its responses, and AMO_HI retires the
	// high words once every beat of the AMO has returned.
	struct pair_state_t {
		uint32_t       wid;
		int            pid;
		std::vector<uint64_t> cmp;
		std::vector<uint32_t> hi;
		// the threads whose atomic went to memory (check_amo): AMO_HI retires
		// only these, and writes nothing for the faulted ones
		ThreadMask     hi_mask{VX_CFG_NUM_THREADS};
		bool           has_amo  = false;
		uint32_t       beats    = 0;
		bool           issued   = false;
		bool           has_hi   = false;
		instr_trace_t* hi_trace = nullptr;
	};

	// Register-pair atomic support (64-bit atomics on a 32-bit hart).
	pair_state_t* claim_pair(uint32_t b, const instr_trace_t* trace);
	bool process_pair_uop(uint32_t b, instr_trace_t* trace);
	bool process_pair_response(uint32_t b);

 	struct pending_req_t {
		instr_trace_t* trace;
		uint32_t count;
		bool eop;
		std::vector<mem_addr_size_t> lanes;
		IntrLsuArgs lsu_args;
		bool        is_load;
		// Lanes answered by the fragments returned so far: the request
		// leaves the outstanding-load count whole, with its last fragment.
		uint32_t    returned   = 0;
		// The instruction's response-tracking slot.
		uint32_t    track      = 0;
		// TCU metadata client entry: response fragments are forwarded to
		// TcuRspOut with client_tag restored instead of written to registers.
		bool        is_tcu     = false;
		uint32_t    client_tag = 0;
		// Register-pair atomic beat: one thread's 64-bit operation.
		pair_state_t* pair     = nullptr;
		// A fence's flush token: its response only releases the fence.
		bool        is_flush   = false;
#ifdef LSU_WIDE_ENABLE
    // A wide load's pass: the packet id and the phase its result carries
    // to the lane gather.
    bool is_wide = false;
    int beat_pid = -1;
    uint32_t beat_phase = 0;
#endif
	};

	static constexpr uint32_t kNoTrack = -1u;

	// Per-block LSU state. Each member is a named hardware sub-block.
  struct lsu_state_t {
    RingQueue<instr_trace_t *> req_queue{VX_CFG_LSU_QUEUE_IN_SIZE};
    // the cycle each req_queue entry entered it (where the load latency counts from)
    RingQueue<uint64_t> req_cycle{VX_CFG_LSU_QUEUE_IN_SIZE};
    // In-flight LSU requests, keyed by the tag the LSU allocates on
    // issue. Stores the originating trace + per-lane (tid, addr, size)
    // info needed to write the response back to the right registers.
    // (Not a miss-status table — the cache has its own MSHR for that.)
    // Sized by the outstanding pool (MLP depth), decoupled from the
    // input staging queue above.
    HashTable<pending_req_t> pending_reqs{VX_CFG_LSU_PENDING_SIZE};
    // Reads waiting in req_queue hold a pending_reqs slot from the moment
    // they enter it, so staged and outstanding reads share the pool.
    uint32_t staged_reads = 0;
    // TCU metadata requests granted a req_queue slot (a null entry there),
    // and whether the TCU client took the last queue entry.
    std::deque<LsuReq> meta_reqs;
    bool meta_last = false;
    bool head_staged = false;
    // The address stages between the issue port and req_queue: the AGU's
    // sum, and past 32 bits its stack interleave, are each registered with
    // the request in a two-entry skid buffer whose ready is a register.
    // [0] is the younger.
    static constexpr uint32_t kAguStages = (VX_CFG_XLEN > 32 && VX_CFG_LSU_STACK_INTERLEAVE_ENABLED) ? 2 : 1;
    RingQueue<instr_trace_t *> agu_stage[2]{RingQueue<instr_trace_t *>(2), RingQueue<instr_trace_t *>(2)};
    // the stage requests leave from: past 32 bits with the stack interleave
    // the interleave's, else the sum's
    RingQueue<instr_trace_t *> &agu_out() { return agu_stage[kAguStages - 1]; }
    // A load or AMO's requests still awaiting their last response, and
    // whether its final request has issued, in a slot the instruction
    // takes with its first request and keeps until its last.
    struct rsp_track_t {
      uint32_t outstanding = 0;
      bool last_issued = false;
    };
    HashTable<rsp_track_t> rsp_tracks{VX_CFG_LSU_PENDING_SIZE};
    uint32_t open_track = kNoTrack;
    FenceController fence;
    // the engaged fence's flush token is still to be sent
    bool fence_token = false;
    std::vector<mem_addr_size_t> addr_list;
    uint32_t remain_addrs = 0;
    // Misaligned atomics (check_amo): the atomic last checked, whether a
    // packet of the open instruction faulted (its later packets fault
    // too), and whether the checked one faulted from a later packet on or
    // in all of them.
    instr_trace_t *amo_checked = nullptr;
    bool amo_fault_open = false;
    bool amo_partial = false;
    bool amo_full = false;
    // A partially faulted atomic whose requests are all sent: nothing
    // passes it until they are answered, as its faulted end waits for them.
    instr_trace_t *fault_hold = nullptr;
    std::list<pair_state_t> pairs;
    // A pair response retires in two beats, low half then high half; the
    // response stays at the head of the stream between them.
    bool rsp_hi_phase = false;
    pair_state_t *rsp_pair = nullptr;
#ifdef LSU_WIDE_ENABLE
    // A wide load's packet in flight: its passes' requests not yet answered
    // in full, and whether its last pass has issued. It retires with the
    // last of them.
    struct wide_track_t {
      uint32_t outstanding = 0;
      bool last_issued = false;
    };
    std::unordered_map<instr_trace_t *, wide_track_t> wide_tracks;
    // A wide load's packet holds the block's input for its passes up to its
    // last active one, one pass a cycle, as the RTL forms them ahead of the
    // address sum: the passes still to take, and which of them are empty
    // (bit 0 the next; an empty pass takes its cycle without the stage).
    // The address stage's room is counted in packets, not passes: under
    // back-pressure a quad at XLEN 32 can free the input up to two cycles
    // before the RTL, whose stage holds two passes.
    uint32_t hold_passes = 0;
    uint32_t hold_empty = 0;
    // The scheduler's request queue takes one request a cycle: a wide load's
    // pass enters it on its own, a cycle after the request before it (an
    // empty pass takes that cycle too, a packet's first pass follows the
    // previous packet's last), once the request LSU_QUEUE_IN_SIZE ahead of
    // it has left the queue. VX_CSR_MPM_LOAD_LT counts its lanes from then.
    uint64_t pass_enter = 0;
    std::deque<uint64_t> issue_cycles;

    uint64_t next_pass_enter(uint64_t entered, bool empty) {
      uint64_t e = std::max<uint64_t>(entered, pass_enter + 1);
      if (!empty && issue_cycles.size() == VX_CFG_LSU_QUEUE_IN_SIZE) {
        e = std::max<uint64_t>(e, issue_cycles.front() + 1);
      }
      assert(e < SimPlatform::instance().cycles());
      pass_enter = e;
      return e;
    }

    void note_issue() {
      issue_cycles.push_back(SimPlatform::instance().cycles());
      if (issue_cycles.size() > VX_CFG_LSU_QUEUE_IN_SIZE) {
        issue_cycles.pop_front();
      }
    }
#endif
    // the pair state of the trace at the head of req_queue
    pair_state_t *head_pair = nullptr;
    instr_trace_t *rsp_hi_beat = nullptr;
#ifdef VX_CFG_EXT_CPA_ENABLE
    // copies, commits and waits in req_queue: they go to the copy engine,
    // never to memory, and hold no barrier
    uint32_t cpa_queued = 0;
#endif

    void push_req(instr_trace_t *trace) {
      this->req_queue.push(trace);
      this->req_cycle.push(SimPlatform::instance().cycles());
    }

    void pop_req() {
      this->req_queue.pop();
      this->req_cycle.pop();
    }

    void reset() {
      this->req_queue.clear();
      this->req_cycle.clear();
      this->pending_reqs.clear();
      this->staged_reads = 0;
      this->meta_reqs.clear();
      this->meta_last = false;
      this->head_staged = false;
      this->agu_stage[0].clear();
      this->agu_stage[1].clear();
      this->fence.reset();
      this->fence_token = false;
      this->addr_list.clear();
      this->remain_addrs = 0;
      this->amo_checked = nullptr;
      this->amo_fault_open = false;
      this->amo_partial = false;
      this->amo_full = false;
      this->fault_hold = nullptr;
      this->pairs.clear();
      this->rsp_hi_phase = false;
      this->rsp_hi_beat = nullptr;
      this->rsp_pair = nullptr;
      this->head_pair = nullptr;
      this->rsp_tracks.clear();
      this->open_track = kNoTrack;
#ifdef LSU_WIDE_ENABLE
      this->wide_tracks.clear();
      this->pass_enter = 0;
      this->issue_cycles.clear();
      this->hold_passes = 0;
      this->hold_empty = 0;
#endif
#ifdef VX_CFG_EXT_CPA_ENABLE
      this->cpa_queued = 0;
#endif
    }
  };

  std::array<lsu_state_t, VX_CFG_NUM_LSU_BLOCKS> states_;

  // The result path's two input buffers, two entries each, ahead of the
  // result arbiter, whose own two-entry buffer is Outputs: responses, and the
  // instructions that commit without one (stores, skipped requests, fences).
  // Each registers its ready.
  SimPortInArray<instr_trace_t *> rsp_bufs_;
  SimPortInArray<instr_trace_t *> no_rsp_bufs_;

  // Moves one result into the arbiter's buffer, a response first.
  void arbitrate_results(uint32_t b);

  uint64_t pending_loads_;

  // The level last sent on drained_out.
  bool drained_sent_;

#ifdef VX_CFG_EXT_CPA_ENABLE
  // A copy's read tag: above every pending-table index.
  static constexpr uint32_t kCpaTag = 1u << 16;
  static_assert(VX_CFG_LSU_PENDING_SIZE < kCpaTag, "LSU tags reach the copy tag bit");

  // Takes the copy, commit or wait at the head of the request queue.
  void process_cpa_head(uint32_t b, instr_trace_t *trace);
  // A copy beat to the data cache, a landed beat's fill.
  void process_cpa(uint32_t b);

  // Per block: the copy engine, and whether the block sent a request this
  // cycle (a copy beat takes the data-cache port only when it did not).
  std::vector<CpaEngine> cpa_engines_;
  std::array<bool, VX_CFG_NUM_LSU_BLOCKS> req_sent_;
#endif
};

}
