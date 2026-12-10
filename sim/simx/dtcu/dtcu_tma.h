// Copyright © 2019-2026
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

#include <simobject.h>
#include "types.h"
#include "mem_block_pool.h"
#include "dtcu.h"
#include <vector>
#include <deque>
#include <unordered_set>
#include <unordered_map>
#include <memory>

namespace vortex {

// DtcuTma: the DTCU's tensor-memory engine. It owns the single L2 memory port and
// performs ALL of the DTCU's memory movement -- descriptor fetch, operand (A/B/C)
// prefetch into the scratchpad, and output (D) store-back -- including per-tile
// address generation and cache-line coalescing.
//
// v3.0 TLM data path (NO ram_ backdoor): a load MemReq carries no payload; its
// MemRsp.data (a shared_ptr<mem_block_t> cache line) carries the fetched bytes,
// which we copy into the scratchpad. A store MemReq carries a filled mem_block_t +
// byte-enable mask, which the modeled memory hierarchy writes. Data and timing thus
// travel the same path (the postdoc's "no shortcut" goal).
//
// Plain helper class (not a SimObject): the owning Dtcu drives it from on_tick().
class DtcuTma {
public:
  // READ port (public so the owner can bind it). Carries the descriptor fetch, the
  // A/B operand reads, the completion-flag store, and -- on the cluster engine, which
  // has no separate D port -- all D traffic as well. The owner binds it toward L2.
  SimChannel<MemReq> mem_req_out;
  SimChannel<MemRsp> mem_rsp_in;

  // D port. Bound ONLY when the engine's output target differs from its read target,
  // i.e. the socket engine, whose D lands in its socket's dcache. Left unbound on the
  // cluster engine, where has_d_port() is false and nothing is ever sent here.
  // The guard is load-bearing rather than defensive: sending on an unbound channel
  // silently swallows packets and then wedges on full().
  SimChannel<MemReq> d_req_out;
  SimChannel<MemRsp> d_rsp_in;

  // True once the owner has bound d_req_out/d_rsp_in and called mark_d_port_bound().
  bool has_d_port() const { return has_d_port_; }
  void mark_d_port_bound() { has_d_port_ = true; }

  explicit DtcuTma(Dtcu& parent);
  ~DtcuTma();

  void reset();

  // Drain all memory responses that arrived this cycle (call once per tick).
  void drain_responses();

  // Descriptor fetch path is single-outstanding: true when its response is back.
  bool main_done() const { return pending_tag_ == 0; }

  // Descriptor fetch: issue the load request, then assemble the descriptor from the
  // returned cache line(s) once the response(s) are back. issue_desc_req returns false
  // when the read port is busy this cycle -- the caller must retry, since nothing is
  // mutated on a refusal.
  bool issue_desc_req(uint64_t desc_addr);
  void read_desc(uint64_t desc_addr);
  void read_desc_into(uint64_t desc_addr, Dtcu::Desc* dst); // lookahead: not into dtcu_.desc_

  // Operand prefetch (load channel): arm one K tile of output tile (m_idx, n_idx)
  // into buf_idx; the kick carries its coordinates (K0's C-preload -> accum_idx).
  // The fetch is armed with a SNAPSHOT of the descriptor it belongs to (and its tile_n /
  // tile_k): with the cross-descriptor lookahead the engine's current descriptor can
  // change while this fetch is still in flight, so nothing on the fetch path may read
  // dtcu_.desc_ after arming.
  void start_prefetch(const Dtcu::Desc& desc, uint32_t tile_n, uint32_t tile_k,
                      uint32_t buf_idx, uint32_t m_idx, uint32_t n_idx, uint32_t k_idx, uint32_t accum_idx);
  void tick();
  bool load_idle() const { return tma_state_ == TmaState::IDLE; }

  // Output store (store channel): hand off output tile (m_idx, n_idx)'s D store;
  // it then drains in the background inside tick() (lower priority than loads).
  // The kick carries its coordinates, symmetric with start_prefetch.
  void start_store(uint32_t accum_idx, uint32_t m_idx, uint32_t n_idx);
  bool store_active() const { return tma_store_active_; }

  // Announce completion in the descriptor. Issued only after store_active() has gone
  // false, i.e. after every D line has been ACKNOWLEDGED -- otherwise a consumer could
  // see the flag before the data it stands for. Returns false when the read port is
  // busy; the caller must retry rather than treat the GEMM as announced.
  bool issue_done_flag(uint64_t desc_addr);
  bool store_idle() const { return !tma_store_active_; }

  // L2 warm-up (DTCU_L2_WARMUP, RFC 261022 §2.2): arm data-less reads of output tile (m_idx, n_idx)'s K0
  // lines of `desc` (C first, then B, then A; skip_a / skip_b drop the classes the current tile shares).
  // A new arm replaces an unfinished one, and every demand K0 kick cancels it (start_prefetch, k = 0).
  void arm_warmup(const Dtcu::Desc& desc, uint32_t tile_n, uint32_t tile_k,
                  uint32_t m_idx, uint32_t n_idx, bool skip_a, bool skip_b);
  // Only at a platform reset: warm-up tags otherwise outlive every descriptor (their responses are
  // matched and dropped in drain_port_ whenever they arrive).
  void clear_warmup_tags() { pf_tags_.clear(); pf_issue_cyc_.clear(); }

private:
  // Destination class for one memory transaction. Read = the engine's read target
  // (L2 for both variants); Out = wherever D must be resident. The two collapse to
  // one physical channel on the cluster engine.
  enum class Dest { Read = 0, Out = 1 };

  // Per-line SRAM write cost and word kinds (RFC 261022 §2.1), filled only when requested.
  enum : uint8_t { LK_A = 1, LK_B = 2, LK_C = 4, LK_D = 8 };
  struct LineMeta {
    uint16_t op_cost = 0;  // cycles to write its A/B words: the most of them on one bank_of_ bank
    uint16_t acc_cost = 0; // cycles to write its C words at the accumulator bank width
    uint8_t  kinds = 0;    // LK_* of the words it carries
  };

  // TMA prefetch sub-engine state (loads one K tile's operands into a buffer).
  enum class TmaState {
    IDLE,
    ADDRGEN, // AGU computes per-tile addresses + cache-line list (per-tile setup)
    FETCH,   // issue operand cache-line requests (multiple-outstanding) + retire responses
    FILL     // writing fetched lines into the operand/accumulator buffer (SRAM)
  };

  Dtcu& dtcu_;   // back-reference to the owning compute core (scratchpad + geometry)

  bool has_d_port_ = false;

  // Physical channel for a destination. Collapsing Out onto the read port when there
  // is no D port is what keeps the cluster engine bit- and cycle-identical.
  SimChannel<MemReq>& req_ch_(Dest d) {
    return (d == Dest::Out && has_d_port_) ? d_req_out : mem_req_out;
  }
  // Physical port index, for the per-port issue arbitration in tick().
  uint32_t port_of_(Dest d) const {
    return (d == Dest::Out && has_d_port_) ? 1u : 0u;
  }

  // Request tags are masked into a bounded sequence space. Arbiters shift the tag LEFT
  // and OR their input index in at the LSB on the way down (types.h TxRxArbiter), then
  // shift right symmetrically on the way back -- so bits that overflow the uint32_t on
  // the way down are gone for good, and the engine would never match the response.
  // Adding the socket fan-in arbiter consumes log2(NUM_SOCKETS) more bits, so the free
  // -running counter is masked well below the width any plausible topology can eat.
  // Live tags number in the hundreds (DTCU_MAX_OUTSTANDING loads plus one D tile's
  // lines), so a 16-bit space cannot alias.
  static constexpr uint32_t kTagSeqMask = 0xFFFFu;
  uint32_t next_tag_();

  uint64_t tag_alloc_;
  uint64_t pending_tag_; // descriptor-fetch single-outstanding request tag

  // Descriptor fetch: the line(s) covering the 64-byte descriptor, captured from the
  // response payload, then assembled in read_desc().
  uint64_t desc_addr_snapshot_ = 0;
  std::vector<uint64_t> desc_lines_;                              // line addrs requested
  std::unordered_map<uint64_t, std::shared_ptr<mem_block_t>> desc_data_; // line -> bytes

  // Store channel (output D write-back): runs in the background, overlapped with
  // the next tile's prefetch/compute. Fire-and-forget (v3.0 TLM writes get no
  // response): bounded only by port priority (loads win) and the request queue.
  std::vector<uint64_t> out_req_lines_;
  std::vector<std::shared_ptr<mem_block_t>> out_req_data_;   // per-line ST payload
  std::vector<uint64_t> out_req_byteen_;                     // per-line byte-enable mask
  uint32_t out_req_idx_ = 0;
  // Store completion is tracked by ACKS, not by issue: a D line that has been pushed
  // into the channel may still be in flight in the L2 arbiter or a bank pipeline, and
  // different addresses land in different banks with independent pipelines. The
  // descriptor's completion flag must not become visible before the data it announces,
  // so the store is "done" only once every line has been acknowledged.
  std::unordered_set<uint64_t> tma_store_tags_; // outstanding D-store tags
  uint32_t out_rsp_count_ = 0;                  // D-store lines acknowledged
  bool     tma_store_active_ = false;
  uint32_t tma_store_accum_idx_ = 0;
  uint32_t tma_store_m_ = 0; // output-tile coordinate of the armed store
  uint32_t tma_store_n_ = 0;
  uint64_t tma_store_baseD_ = 0;
  uint32_t tma_store_accread_left_ = 0; // acc-SRAM read to feed the store, at DTCU_ACC_BANKS/cyc

  // Load channel (operand prefetch).
  TmaState tma_state_ = TmaState::IDLE;
  std::vector<uint64_t> tma_req_lines_;
  std::vector<Dest> tma_req_dests_; // per-line destination, parallel to tma_req_lines_
  uint32_t tma_req_idx_ = 0;
  std::unordered_set<uint64_t> tma_inflight_tags_;          // outstanding prefetch tags
  std::unordered_map<uint64_t, uint64_t> tma_tag_line_;     // prefetch tag -> line addr
  std::unordered_map<uint64_t, std::shared_ptr<mem_block_t>> tma_line_data_; // line -> bytes
  uint32_t tma_target_buf_ = 0;
  uint32_t tma_m_ = 0;     // output-tile coordinate of the armed fetch
  uint32_t tma_n_ = 0;
  uint32_t tma_k_ = 0;
  uint32_t tma_accum_ = 0; // accumulator buffer for the K0 C-preload
  Dtcu::Desc fetch_desc_{};        // descriptor snapshot of the armed fetch
  uint32_t   fetch_tile_n_ = 0;
  uint32_t   fetch_tile_k_ = 0;
  Dtcu::Desc store_desc_{};        // descriptor snapshot of the armed store
  uint32_t   store_tile_n_ = 0;
  uint32_t tma_fill_left_ = 0;
  uint32_t tma_fill_acc_left_ = 0; // leading portion of FILL attributed to acc init
  uint32_t tma_addrgen_left_ = 0;

  // ---- RFC 261022 (2026-10-22) ----
  uint32_t win_ = 0;                    // demand window of this engine (DTCU_{CLUSTER,SOCKET}_MAX_OUTSTANDING)
  uint32_t pf_budget_ = 0;              // L2 warm-up credits (DTCU_{CLUSTER,SOCKET}_L2_WARMUP_ENTRIES)
  std::unordered_map<uint64_t, uint64_t> tma_tag_cyc_; // demand tag -> issue cycle (round-trip counters)
  // (b) fill stream (DTCU_FILL_STREAM): per-line write state of the armed fetch.
  std::vector<LineMeta> tma_meta_;      // parallel to tma_req_lines_
  std::vector<uint8_t>  tma_writers_;   // writers still to finish per line (0, 1 or 2)
  std::vector<uint8_t>  tma_line_is_acc_; // line has C words (accumulator issue list)
  std::vector<uint32_t> tma_op_list_, tma_acc_list_; // issue order of the two classes
  uint32_t cur_op_ = 0, cur_acc_ = 0;  // next unissued position in each list
  uint32_t op_unw_ = 0;                 // operand-list lines issued and not yet written
  uint32_t unw_ = 0;                    // lines arrived and not yet written (hold window entries)
  std::unordered_map<uint64_t, uint32_t> tma_tag_idx_; // demand tag -> line index
  std::deque<uint32_t> wq_op_, wq_acc_; // arrived lines waiting for each writer
  uint32_t w_op_left_ = 0, w_acc_left_ = 0; // cycles left of the write in progress
  int32_t  w_op_line_ = -1, w_acc_line_ = -1; // its line (-1: a zero-fill job)
  uint32_t w_op_job_ = 0, w_acc_job_ = 0;  // zero-fill (padding, ZERO_ACC) cycles still to write
  // (c) L2 warm-up (DTCU_L2_WARMUP).
  std::vector<uint64_t> pf_lines_;
  std::vector<Dest>     pf_dests_;
  uint32_t pf_idx_ = 0;
  std::unordered_set<uint64_t> pf_tags_;            // in flight; never cleared by reset()/start_prefetch
  std::unordered_map<uint64_t, uint64_t> pf_issue_cyc_;

  uint32_t next_issue_index_() const;   // which line FETCH issues next
  void note_issued_(uint32_t li, uint64_t tag);
  void note_arrival_(uint64_t tag);      // round-trip counters; with (b) the line queues for its writers
  void stream_setup_(uint32_t op_pad, uint32_t acc_pad);
  void fill_stream_step_();              // one cycle of both writers
  bool fill_stream_idle_() const;
  void line_written_(uint32_t li);
  bool acc_conflict_(uint32_t half) const;    // the other accumulator half is in RMW or a store read
  bool store_reads_half_(uint32_t half) const; // a store still reads this half
  void cancel_warmup_();
  void fs_check_(bool ok, const char* what) const; // fill-stream invariant (on in release builds): print, abort

  // Issue helpers (TLM): loads carry no payload (data returns in the response);
  // stores carry the filled cache-line block + byteen. `dest` selects the port.
  uint32_t issue_load_(uint64_t addr, Dest dest, std::unordered_set<uint64_t>& tagset,
                       std::unordered_map<uint64_t, uint64_t>* tag_line); // returns the tag
  void issue_store_(uint64_t addr, Dest dest,
                    const std::shared_ptr<mem_block_t>& data, uint64_t byteen);

  // Retire every response sitting on one port. Tags come from a single namespace, so
  // which port a response arrives on carries no information and the dispatch is
  // identical for both.
  void drain_port_(SimChannel<MemRsp>& ch);

  // Read n bytes (n<=4) at a global byte address from a collected line map, spanning
  // a line boundary if necessary. Replaces the old ram_->read of operand words.
  void read_from_lines_(const std::unordered_map<uint64_t, std::shared_ptr<mem_block_t>>& lines,
                        uint64_t addr, void* dst, uint32_t n) const;

  uint64_t calculate_base_A_(uint32_t k_idx) const;
  uint64_t calculate_base_B_(uint32_t k_idx) const;
  uint64_t calculate_base_C_() const;
  uint64_t calculate_base_D_out_() const; // fetch coords (pre-write touch)
  uint64_t calculate_base_D_() const;

  // Ragged-edge bounds (M/N/K need not be tile multiples). Shared by the request
  // builders and the operand fill so they cannot disagree — see dtcu_tma.cpp.
  bool row_in_bounds_(const Dtcu::Desc& d, uint32_t m_idx, uint32_t m) const;
  bool col_in_bounds_(const Dtcu::Desc& d, uint32_t tile_n, uint32_t n_idx, uint32_t n) const;
  uint32_t k_word_valid_elems_(uint32_t k_idx, uint32_t kw) const;

  // Emits one entry per unique cache line, in first-touch order, plus a parallel
  // destination vector of the same length. A/B reads are Dest::Read; the C preload and
  // the D pre-write touch are Dest::Out, because their whole purpose is to allocate the
  // line in whichever cache D has to be resident in.
  void build_op_req_lines_(uint32_t k_idx, std::vector<uint64_t>& out_lines,
                           std::vector<Dest>& out_dests, std::vector<LineMeta>* meta = nullptr,
                           uint32_t* op_pad = nullptr, uint32_t* acc_pad = nullptr);
  void build_out_req_lines_(std::vector<uint64_t>& out_lines);
  void build_store_payload_(); // fill out_req_data_/out_req_byteen_ from the accumulator

  void load_operands_into(uint32_t buf_idx, uint32_t k_idx);
  void load_acc_into_(); // K0's accumulator init (C preload or zero-fill) from fetched lines
  uint32_t buffer_fill_cycles_(uint32_t k_idx) const;
  uint32_t fill_acc_cycles_(uint32_t k_idx) const; // acc-init share of the FILL countdown
};

} // namespace vortex
