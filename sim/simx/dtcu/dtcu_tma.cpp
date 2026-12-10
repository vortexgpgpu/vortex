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

#include "dtcu_tma.h"
#include "dtcu_params.h"
#include "types.h"
#include "tensor_cfg.h"
#include <iostream>
#include <cstring>
#include <cassert>
#include <cstdlib>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include <utility>

using namespace vortex;

namespace vt = vortex::tensor;

namespace {

// The engine talks to two levels with DIFFERENT line sizes, and it does not get to pick
// either: the core's cache geometry is what it is (L2 is sectored at 2x the memory block
// while L1 stays at one). Operands, the descriptor and the completion flag always go to
// L2; only the socket engine's D stores land in its socket's L1. So coalescing takes the
// line size of the destination it is addressing rather than assuming one number.
//
// Getting this wrong is not a crash: a D store masked with the L2 line size would be
// aligned to 128 B while the dcache expects 64 B, and the engine would write the wrong
// place quietly.
// A response carries ONE mem_block_t, which is VX_CFG_MEM_BLOCK_SIZE, and that is the
// unit the engine can actually address -- not the cache's line, which upstream now
// sectors L2 to twice the block. Coalescing to the 128 B line while every payload is
// 64 B put the second descriptor of an array past the end of the block that was
// fetched for it: `shape_policy` read as 1 where the kernel had written 0, because the
// bytes came from the wrong half. Mask by the transfer granule instead.
constexpr uint64_t kL2LineMask = uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
constexpr uint64_t kL1LineMask = uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
static_assert((VX_CFG_L2_LINE_SIZE & (VX_CFG_L2_LINE_SIZE - 1)) == 0
           && (VX_CFG_L1_LINE_SIZE & (VX_CFG_L1_LINE_SIZE - 1)) == 0,
              "DTCU line masking assumes power-of-two line sizes");

using vt::elem_size_bytes;

// Default is the L2 geometry: everything except a socket engine's D store goes there.
inline uint64_t line_base(uint64_t addr) {
  return addr & ~kL2LineMask;
}
// D-store geometry. The cluster engine writes D to L2, the socket engine to its socket's
// L1, so the mask follows the engine's output target.
inline uint64_t line_base_out(uint64_t addr, bool to_l1) {
  return addr & ~(to_l1 ? kL1LineMask : kL2LineMask);
}

// Similar to mem_coalescer: same line is combined, unaligned accesses split into
// two lines. Preserves first-touch order.
inline void coalesce_to_lines(const std::vector<uint64_t>& addrs, uint32_t bytes, std::vector<uint64_t>& out_lines) {
  std::unordered_set<uint64_t> seen_lines;
  seen_lines.reserve(addrs.size() * 2);

  for (auto addr : addrs) {
    uint64_t l0 = line_base(addr);
    uint64_t l1 = line_base(addr + bytes - 1);

    if (seen_lines.insert(l0).second) {
      out_lines.push_back(l0);
    }

    if (l1 != l0 && seen_lines.insert(l1).second) {
      out_lines.push_back(l1);
    }
  }
}

// Destination-aware coalescing. Same dedup, same first-touch order, and the same line
// COUNT as the single-destination version above -- the only addition is the parallel
// destination vector. That equality matters: two independent coalesce passes would
// each keep their own `seen` set and request a line touched by both A and C twice,
// changing total_op_reqs_ and the cluster engine's L2 traffic.
//
// Conflict rule: when one line is touched by both a Read- and an Out-destined address,
// Out wins regardless of touch order. A line that must be resident in the D cache has
// to be REQUESTED from that cache; routing it to L2 because A happened to touch it
// first would silently defeat the write-allocate touch. On the cluster engine every
// destination is identical, so the rule never fires.
//
// `out_to_l1` says whether Dest::Out addresses land in a socket's L1 rather than L2.
// They are masked with THAT level's line size: the two differ (L2 is sectored at twice
// the memory block), and a D store aligned to the wrong one writes the wrong place with
// no error. Read-destined addresses always use the L2 geometry.
template <typename DestT>
inline void coalesce_to_lines_d(const std::vector<std::pair<uint64_t, DestT>>& addrs,
                                uint32_t bytes,
                                std::vector<uint64_t>& out_lines,
                                std::vector<DestT>& out_dests,
                                bool out_to_l1) {
  std::unordered_map<uint64_t, uint32_t> slot; // line -> index in out_lines
  slot.reserve(addrs.size() * 2);

  auto touch = [&](uint64_t line, DestT d) {
    auto it = slot.find(line);
    if (it == slot.end()) {
      slot.emplace(line, uint32_t(out_lines.size()));
      out_lines.push_back(line);
      out_dests.push_back(d);
    } else if (d == DestT::Out) {
      out_dests[it->second] = DestT::Out;
    }
  };

  for (const auto& ad : addrs) {
    const bool to_l1 = out_to_l1 && (ad.second == DestT::Out);
    uint64_t l0 = line_base_out(ad.first, to_l1);
    uint64_t l1 = line_base_out(ad.first + bytes - 1, to_l1);
    touch(l0, ad.second);
    if (l1 != l0) touch(l1, ad.second);
  }
}

} // namespace

DtcuTma::DtcuTma(Dtcu& parent)
  : mem_req_out(&parent)
  , mem_rsp_in(&parent)
  , d_req_out(&parent)
  , d_rsp_in(&parent)
  , dtcu_(parent)
  , tag_alloc_(1)
  , pending_tag_(0)
{
  // RFC 261022 §2.2-2.3: per-engine demand window and warm-up budget (both default to today's values).
  const bool cluster = parent.engine() == DTCU_ENGINE_CLUSTER;
  win_ = cluster ? uint32_t(DTCU_CLUSTER_MAX_OUTSTANDING) : uint32_t(DTCU_SOCKET_MAX_OUTSTANDING);
  pf_budget_ = cluster ? uint32_t(DTCU_CLUSTER_L2_WARMUP_ENTRIES) : uint32_t(DTCU_SOCKET_L2_WARMUP_ENTRIES);
}

// Tag 0 is reserved: main_done() is `pending_tag_ == 0`, so handing 0 to the descriptor
// fetch would make the engine believe the descriptor had already arrived and parse a
// zeroed line. A raw uint64_t counter starting at 1 could never reach 0 within a run;
// a masked counter wraps, so the skip is load-bearing now.
uint32_t DtcuTma::next_tag_() {
  uint32_t seq = uint32_t(tag_alloc_++) & kTagSeqMask;
  if (seq == 0)
    seq = uint32_t(tag_alloc_++) & kTagSeqMask;
  return seq;
}

DtcuTma::~DtcuTma() {
  //--
}

void DtcuTma::reset() {
  pending_tag_ = 0;
  desc_addr_snapshot_ = 0;
  desc_lines_.clear();
  desc_data_.clear();
  out_req_lines_.clear();
  out_req_data_.clear();
  out_req_byteen_.clear();
  out_req_idx_ = 0;
  out_rsp_count_ = 0;
  tma_store_tags_.clear();
  tma_store_active_ = false;
  tma_store_accum_idx_ = 0;
  tma_store_m_ = 0;
  tma_store_n_ = 0;
  tma_store_baseD_ = 0;
  tma_store_accread_left_ = 0;
  tma_state_ = TmaState::IDLE;
  tma_req_lines_.clear();
  tma_req_dests_.clear();
  tma_req_idx_ = 0;
  tma_inflight_tags_.clear();
  tma_tag_line_.clear();
  tma_line_data_.clear();
  tma_target_buf_ = 0;
  tma_m_ = 0;
  tma_n_ = 0;
  tma_k_ = 0;
  tma_accum_ = 0;
  tma_fill_left_ = 0;
  tma_fill_acc_left_ = 0;
  tma_addrgen_left_ = 0;
  tma_tag_cyc_.clear();
  // (b) fill-stream state of the abandoned fetch, if any (nothing is in flight here).
  tma_meta_.clear();
  tma_writers_.clear();
  tma_line_is_acc_.clear();
  tma_op_list_.clear();
  tma_acc_list_.clear();
  cur_op_ = cur_acc_ = 0;
  op_unw_ = 0;
  unw_ = 0;
  tma_tag_idx_.clear();
  wq_op_.clear();
  wq_acc_.clear();
  w_op_left_ = w_acc_left_ = 0;
  w_op_line_ = w_acc_line_ = -1;
  w_op_job_ = w_acc_job_ = 0;
  // (c) an armed warm-up list ends with its descriptor; tags in flight stay (pf_tags_ is never cleared
  // here, or a late response would be an unknown tag).
  pf_lines_.clear();
  pf_dests_.clear();
  pf_idx_ = 0;
}

// Drain all responses that arrived this cycle (multiple may be outstanding). TLM:
// load responses carry the cache-line payload (MemRsp.data) which we stash by line
// address for later assembly into the scratchpad; store responses just retire.
void DtcuTma::drain_port_(SimChannel<MemRsp>& ch) {
  while (!ch.empty()) {
    auto rsp = ch.peek();
    if (pending_tag_ != 0 && rsp.tag == pending_tag_) {
      // Descriptor line response.
      desc_data_[line_base(desc_addr_snapshot_)] = rsp.data;
      pending_tag_ = 0;
      ch.pop();
    } else if (tma_tag_line_.count(rsp.tag)) {
      // Operand prefetch line response: keep the bytes for the FILL assembly.
      uint64_t line = tma_tag_line_[rsp.tag];
      tma_line_data_[line] = rsp.data;
      tma_inflight_tags_.erase(rsp.tag);
      tma_tag_line_.erase(rsp.tag);
      note_arrival_(rsp.tag); // RFC 261022: round-trip counters; with DTCU_FILL_STREAM it queues for a write
      ch.pop();
    } else if (tma_store_tags_.count(rsp.tag)) {
      // D-store acknowledgement: no payload, it only tells us the line has landed.
      tma_store_tags_.erase(rsp.tag);
      ++out_rsp_count_;
      ch.pop();
    } else if (pf_tags_.count(rsp.tag)) {
      // L2 warm-up read (DTCU_L2_WARMUP): it only had to bring the line into the cache.
      pf_tags_.erase(rsp.tag);
      auto it = pf_issue_cyc_.find(rsp.tag);
      if (it != pf_issue_cyc_.end()) {
        dtcu_.pf_lat_sum_ += SimPlatform::instance().cycles() - it->second;
        pf_issue_cyc_.erase(it);
      }
      ch.pop();
    } else {
      // Unknown tag: cannot happen while every engine owns its own responses (the socket fan-in is a
      // real MemArbiter, which routes each response back to the engine that issued it). A foreign or
      // orphaned packet cannot be skipped -- SimChannel has no way past a head-of-line entry -- and
      // leaving it would wedge the L2 response path of the whole cluster until the run times out. Stop
      // loudly instead (RFC 261022 §2.5, 2026-10-22); a run that completes never reaches this branch.
      std::cerr << "[DTCU] " << dtcu_.name() << ": response with unknown tag " << rsp.tag
                << " at cycle " << SimPlatform::instance().cycles() << std::endl;
      std::abort();
    }
  }
}

void DtcuTma::drain_responses() {
  drain_port_(mem_rsp_in);
  if (has_d_port_)
    drain_port_(d_rsp_in);
}

// Issue a TLM load for one cache line (no payload; data returns in the response).
uint32_t DtcuTma::issue_load_(uint64_t line_addr, Dest dest, std::unordered_set<uint64_t>& tagset,
                              std::unordered_map<uint64_t, uint64_t>* tag_line) {
  uint32_t tag = next_tag_();
  MemReq req(MemOp::LD, line_addr);
  req.tag = tag;
  req.byteen = ~uint64_t(0);
  tagset.insert(tag);
  if (tag_line) (*tag_line)[tag] = line_addr;
  req_ch_(dest).send(req);
  return tag;
}

// Issue a TLM store for one cache line carrying its filled block + byte-enable.
void DtcuTma::issue_store_(uint64_t line_addr, Dest dest,
                           const std::shared_ptr<mem_block_t>& data, uint64_t byteen) {
  uint32_t tag = next_tag_();
  // Opt this store into a response (MemFlags::strsp, honoured by the cache's
  // need_core_rsp). Writes are otherwise fire-and-forget, which would leave the engine
  // unable to tell when D actually landed -- and the descriptor's completion flag has
  // to be ordered after that. drain_responses() counts the acks.
  MemReq req(MemOp::ST, line_addr, data, byteen, tag);
  req.flags.strsp = 1;
  tma_store_tags_.insert(tag);
  req_ch_(dest).send(req);
}

// Write the descriptor's completion flag. A single 4-byte masked store into the
// descriptor line -- byte-enable keeps the rest of the descriptor untouched, which
// matters because the caller may reuse it. Fire-and-forget: nothing is ordered after
// this, and its own visibility is what the consumer polls for.
//
// Always on the READ port, for both engines. The consumer's dtensor_check() is an AMO,
// which a non-LLC cache turns into a probe-invalidate plus a forward to the LLC, so it
// resolves at L2. Putting the flag anywhere else would let a consumer see stale zero
// indefinitely. Returns false when the port is busy; nothing is mutated on refusal.
bool DtcuTma::issue_done_flag(uint64_t desc_addr) {
  if (mem_req_out.full())
    return false;

  const uint64_t addr = desc_addr + DTENSOR_DONE_OFFSET;
  // L2 geometry, not the D one: the flag always rides the READ port (see the comment
  // above) whichever engine this is, so it is masked like every other L2 access.
  const uint64_t line = line_base(addr);
  const uint32_t off  = uint32_t(addr - line);

  auto block = make_mem_block();
  std::memset(block->data(), 0, block->size());
  const uint32_t one = 1;
  std::memcpy(block->data() + off, &one, sizeof(one));

  uint64_t byteen = 0;
  for (uint32_t b = 0; b < sizeof(one); ++b)
    byteen |= (uint64_t(1) << (off + b));

  // No strsp: nothing is ordered after this store, so no ack is needed. The tag still
  // comes from the shared allocator so it can never collide with a live one.
  MemReq req(MemOp::ST, line, block, byteen, next_tag_());
  mem_req_out.send(req);
  return true;
}

// Read n bytes at a global address from a collected line map, spanning lines if needed.
void DtcuTma::read_from_lines_(const std::unordered_map<uint64_t, std::shared_ptr<mem_block_t>>& lines,
                               uint64_t addr, void* dst, uint32_t n) const {
  uint8_t* d = static_cast<uint8_t*>(dst);
  uint32_t done = 0;
  while (done < n) {
    uint64_t a = addr + done;
    uint64_t line = line_base(a);
    uint32_t off = uint32_t(a - line);
    uint32_t chunk = std::min(n - done, uint32_t(VX_CFG_MEM_BLOCK_SIZE) - off);
    auto it = lines.find(line);
    assert(it != lines.end() && it->second && "DTCU TLM: line not fetched");
    std::memcpy(d + done, it->second->data() + off, chunk);
    done += chunk;
  }
}

// Descriptor fetch (single-outstanding). v3.0 descriptors are 64-byte aligned, so the
// 64-byte Desc lands in one cache line; the response payload carries it.
// Refusal must be checked BEFORE anything is mutated: a retry that had already
// snapshotted the address, cleared desc_data_ and allocated a tag would leak the tag
// and clobber a descriptor line fetched a cycle earlier.
bool DtcuTma::issue_desc_req(uint64_t desc_addr) {
  if (mem_req_out.full())
    return false;

  desc_addr_snapshot_ = desc_addr;
  desc_data_.clear();
  uint32_t tag = next_tag_();
  pending_tag_ = tag;
  MemReq req(MemOp::LD, line_base(desc_addr));
  req.tag = tag;
  req.byteen = ~uint64_t(0);
  mem_req_out.send(req);
  return true;
}

void DtcuTma::read_desc_into(uint64_t desc_addr, Dtcu::Desc* dst) {
  // Assemble the descriptor from the fetched line payload (no ram_ backdoor).
  read_from_lines_(desc_data_, desc_addr, dst, sizeof(Dtcu::Desc));
  desc_data_.clear();
}

// Helper functions to calculate current tile's base addresses for A/B/C/D based on
// the current tile indices and descriptor (owned by the compute core).
void DtcuTma::read_desc(uint64_t desc_addr) {
  read_desc_into(desc_addr, &dtcu_.desc_);
}
uint64_t DtcuTma::calculate_base_A_(uint32_t k_idx) const {
  uint32_t in_sz = elem_size_bytes(fetch_desc_.fmt_s);
  uint64_t row = uint64_t(tma_m_) * dtcu_.tile_m_; // armed fetch's tile coordinate
  uint64_t col = uint64_t(k_idx) * fetch_tile_k_;
  return fetch_desc_.ptrA + (row * fetch_desc_.ldmA + col) * in_sz;
}

uint64_t DtcuTma::calculate_base_B_(uint32_t k_idx) const {
  uint32_t in_sz = elem_size_bytes(fetch_desc_.fmt_s);
  uint64_t row = uint64_t(k_idx) * fetch_tile_k_;
  uint64_t col = uint64_t(tma_n_) * fetch_tile_n_;
  return fetch_desc_.ptrB + (row + col * fetch_desc_.ldmB) * in_sz;
}

uint64_t DtcuTma::calculate_base_C_() const {
  uint32_t out_sz = elem_size_bytes(fetch_desc_.fmt_d);
  uint64_t row = uint64_t(tma_m_) * dtcu_.tile_m_;
  uint64_t col = uint64_t(tma_n_) * fetch_tile_n_;
  return fetch_desc_.ptrC + (row * fetch_desc_.ldmC + col) * out_sz;
}

// D base for the FETCH coordinates (tma_m_/tma_n_), used by the pre-write touch.
// calculate_base_D_() below is keyed to the STORE coordinates instead, which lag the
// fetch by up to one output tile.
uint64_t DtcuTma::calculate_base_D_out_() const {
  uint32_t out_sz = elem_size_bytes(fetch_desc_.fmt_d);
  uint64_t row = uint64_t(tma_m_) * dtcu_.tile_m_;
  uint64_t col = uint64_t(tma_n_) * fetch_tile_n_;
  return fetch_desc_.ptrD + (row * fetch_desc_.ldmD + col) * out_sz;
}

uint64_t DtcuTma::calculate_base_D_() const {
  uint32_t out_sz = elem_size_bytes(store_desc_.fmt_d);
  uint64_t row = uint64_t(tma_store_m_) * dtcu_.tile_m_; // armed store's tile coordinate
  uint64_t col = uint64_t(tma_store_n_) * store_tile_n_;
  return store_desc_.ptrD + (row * store_desc_.ldmD + col) * out_sz;
}

// ------------------------------- ragged edges -------------------------------
// M/N/K need not be multiples of the native tile. An edge tile covers coordinates
// past the matrix; the engine clamps them out of the operand fetch (zero-filling the
// scratchpad, exactly what the DXA copy engine does with cfill) and masks them out of
// the D store so it never writes a byte the caller does not own.
//
// These predicates are shared by build_op_req_lines_ (which lines get REQUESTED) and
// load_operands_into (which addresses get READ). read_from_lines_ asserts on a line
// that was never requested, so the two MUST agree element for element.

bool DtcuTma::row_in_bounds_(const Dtcu::Desc& d, uint32_t m_idx, uint32_t m) const {
  return uint64_t(m_idx) * dtcu_.tile_m_ + m < d.M;
}
bool DtcuTma::col_in_bounds_(const Dtcu::Desc& d, uint32_t tile_n, uint32_t n_idx, uint32_t n) const {
  return uint64_t(n_idx) * tile_n + n < d.N;
}
uint32_t DtcuTma::k_word_valid_elems_(uint32_t k_idx, uint32_t kw) const {
  const uint32_t epw = 4 / elem_size_bytes(fetch_desc_.fmt_s);
  const uint64_t k0  = uint64_t(k_idx) * fetch_tile_k_ + uint64_t(kw) * epw;
  if (k0 >= fetch_desc_.K)
    return 0;
  return uint32_t(std::min<uint64_t>(epw, fetch_desc_.K - k0));
}

// Zero the element lanes of *word* that lie past K. Every supported input format uses
// the all-zeros bit pattern for zero, so a masked lane contributes 0*0 = 0 to the dot
// product — which is why a K edge needs no store-side handling, unlike M/N.
static inline uint32_t mask_k_word(uint32_t word, uint32_t valid_elems, uint32_t in_sz) {
  const uint32_t bits = valid_elems * in_sz * 8;
  if (bits == 0)  return 0;
  if (bits >= 32) return word;
  return word & ((uint32_t(1) << bits) - 1);
}

// Assemble one K tile's operands (A/B and, on the first K tile, the C accumulator)
// from the fetched cache lines into the scratchpad. TLM: read words from the line
// payloads collected during FETCH, NOT from a ram_ backdoor.
void DtcuTma::load_acc_into_() {
  const Dtcu::Desc& desc = fetch_desc_;
  const uint32_t tile_m = dtcu_.tile_m_;
  const uint32_t tile_n = fetch_tile_n_;
  {
    auto& accum = dtcu_.accum_buf_[tma_accum_];
    if (desc.flags & 0x1) {
      std::fill(accum.begin(), accum.end(), 0.0f);
    } else {
      uint64_t baseC = calculate_base_C_();
      for (uint32_t m = 0; m < tile_m; ++m) {
        for (uint32_t n = 0; n < tile_n; ++n) {
          // Past the matrix: C was never fetched, so seed 0. The result is discarded
          // by the store mask anyway; zeroing keeps the accumulator deterministic.
          if (!row_in_bounds_(fetch_desc_, tma_m_, m) || !col_in_bounds_(fetch_desc_, fetch_tile_n_, tma_n_, n)) {
            accum[m * tile_n + n] = 0.0f;
            continue;
          }
          uint64_t addr = baseC + (uint64_t(m) * desc.ldmC + n) * 4;
          // Raw 4-byte copy into the accumulator slot: preserves the bit pattern for
          // both fp32 and int32 outputs.
          read_from_lines_(tma_line_data_, addr, &accum[m * tile_n + n], 4);
        }
      }
    }
  }
}

void DtcuTma::load_operands_into(uint32_t buf_idx, uint32_t k_idx) {
  const Dtcu::Desc& desc = fetch_desc_;
  const uint32_t tile_m = dtcu_.tile_m_;
  const uint32_t tile_n = fetch_tile_n_;
  uint32_t in_sz = elem_size_bytes(desc.fmt_s);
  uint32_t elems_per_word = 4 / in_sz;
  if (k_idx == 0) {
    load_acc_into_();
  }
  uint64_t baseA = calculate_base_A_(k_idx);
  auto& a_buf = dtcu_.shm_a_[buf_idx];
  for (uint32_t m = 0; m < tile_m; ++m) {
    const bool row_ok = row_in_bounds_(fetch_desc_, tma_m_, m);
    for (uint32_t kw = 0; kw < DTCU_TILE_K_WORDS; ++kw) {
      const uint32_t valid = k_word_valid_elems_(k_idx, kw);
      uint32_t word = 0;
      if (row_ok && valid != 0) {
        uint64_t addr = baseA + (uint64_t(m) * desc.ldmA + uint64_t(kw) * elems_per_word) * in_sz;
        read_from_lines_(tma_line_data_, addr, &word, 4);
        word = mask_k_word(word, valid, in_sz);
      }
      a_buf[m * DTCU_TILE_K_WORDS + kw] = word;
    }
  }

  // Load B buffer (col_major). Physical row stride is this engine's tile-N max
  // (dtcu_.smem_n_stride_), which is also what sized shm_b_ -- the two must agree or
  // the write runs past the buffer with no bounds check.
  uint64_t baseB = calculate_base_B_(k_idx);
  auto& b_buf = dtcu_.shm_b_[buf_idx];
  for (uint32_t kw = 0; kw < DTCU_TILE_K_WORDS; ++kw) {
    const uint32_t valid = k_word_valid_elems_(k_idx, kw);
    for (uint32_t n = 0; n < tile_n; ++n) {
      uint32_t word = 0;
      if (valid != 0 && col_in_bounds_(fetch_desc_, fetch_tile_n_, tma_n_, n)) {
        uint64_t addr = baseB + (uint64_t(kw) * elems_per_word + uint64_t(n) * desc.ldmB) * in_sz;
        read_from_lines_(tma_line_data_, addr, &word, 4);
        word = mask_k_word(word, valid, in_sz);
      }
      b_buf[kw * dtcu_.smem_n_stride_ + n] = word;
    }
  }

  // Done with this tile's fetched lines.
  tma_line_data_.clear();
}

// --------------------- L2 timing model for memory traffic -------------------
// Compute which cache lines are touched by A/B/C/D, then issue one MemReq per
// unique cache line.

void DtcuTma::build_op_req_lines_(uint32_t k_idx, std::vector<uint64_t>& out_lines,
                                  std::vector<Dest>& out_dests, std::vector<LineMeta>* meta,
                                  uint32_t* op_pad, uint32_t* acc_pad) {
  out_lines.clear();
  out_dests.clear();
  // Per address: (word kind << 28) | SRAM word index, only when the caller wants line metadata.
  std::vector<uint32_t> w_info;

  const Dtcu::Desc& desc = fetch_desc_;
  const uint32_t tile_m = dtcu_.tile_m_;
  const uint32_t tile_n = fetch_tile_n_;
  const uint32_t in_sz  = elem_size_bytes(desc.fmt_s);
  const uint32_t elems_per_word = 4 / in_sz;

  constexpr uint32_t WORD_BYTES = 4;

  std::vector<std::pair<uint64_t, Dest>> op_addrs;
  op_addrs.reserve(tile_m * DTCU_TILE_K_WORDS + DTCU_TILE_K_WORDS * tile_n + tile_m * tile_n);

  // A - row_major. Coordinates past the matrix are not fetched (see the ragged-edge
  // predicates above); load_operands_into zero-fills them instead.
  uint64_t baseA = calculate_base_A_(k_idx);
  for (uint32_t m = 0; m < tile_m; ++m) {
    if (!row_in_bounds_(fetch_desc_, tma_m_, m))
      continue;
    for (uint32_t kw = 0; kw < DTCU_TILE_K_WORDS; ++kw) {
      if (k_word_valid_elems_(k_idx, kw) == 0)
        continue;
      uint64_t addr = baseA + (uint64_t(m) * desc.ldmA + uint64_t(kw) * elems_per_word) * in_sz;
      op_addrs.emplace_back(addr, Dest::Read);
      if (meta) w_info.push_back((uint32_t(LK_A) << 28) | (m * DTCU_TILE_K_WORDS + kw));
    }
  }

  // B - col_major
  uint64_t baseB = calculate_base_B_(k_idx);
  for (uint32_t kw = 0; kw < DTCU_TILE_K_WORDS; ++kw) {
    if (k_word_valid_elems_(k_idx, kw) == 0)
      continue;
    for (uint32_t n = 0; n < tile_n; ++n) {
      if (!col_in_bounds_(fetch_desc_, fetch_tile_n_, tma_n_, n))
        continue;
      uint64_t addr = baseB + (uint64_t(kw) * elems_per_word + uint64_t(n) * desc.ldmB) * in_sz;
      op_addrs.emplace_back(addr, Dest::Read);
      if (meta) w_info.push_back((uint32_t(LK_B) << 28) | (dtcu_.smem_a_words_ + kw * dtcu_.smem_n_stride_ + n));
    }
  }

  // C - row_major (only on the first K tile when accumulator is pre-loaded).
  // Dest::Out, not Read: when the caller aliases C onto D the C read IS the D
  // allocation touch, so it has to be requested from wherever D must be resident.
  if (k_idx == 0 && (desc.flags & 0x1) == 0) {
    uint64_t baseC = calculate_base_C_();
    for (uint32_t m = 0; m < tile_m; ++m) {
      if (!row_in_bounds_(fetch_desc_, tma_m_, m))
        continue;
      for (uint32_t n = 0; n < tile_n; ++n) {
        if (!col_in_bounds_(fetch_desc_, fetch_tile_n_, tma_n_, n))
          continue;
        uint64_t addr = baseC + (uint64_t(m) * desc.ldmC + n) * 4;
        op_addrs.emplace_back(addr, Dest::Out);
        if (meta) w_info.push_back((uint32_t(LK_C) << 28) | (m * tile_n + n));
      }
    }
  }

  // D touch (first K tile only). Both caches are write-through with NO write-allocate,
  // so a store that misses is forwarded and the line is never installed -- D would end
  // up nowhere near the cores that consume it. A *read* miss does allocate, and a write
  // hit updates the cached line even under write-through, so reading D once before
  // writing it is what makes the output land where the engine's output target says.
  //
  // Free when the caller aliases C onto D (in-place accumulate): the C preload above
  // already touched exactly these lines. Only needed under ZERO_ACC, or when C and D
  // are distinct buffers.
  const bool c_preloaded_d = (desc.flags & DTENSOR_FLAG_ZERO_ACC) == 0
                          && desc.ptrC == desc.ptrD && desc.ldmC == desc.ldmD;
  if (VX_CFG_DTCU_D_PRETOUCH && k_idx == 0 && !c_preloaded_d) {
    uint64_t baseD = calculate_base_D_out_();
    for (uint32_t m = 0; m < tile_m; ++m) {
      if (!row_in_bounds_(fetch_desc_, tma_m_, m))
        continue;
      for (uint32_t n = 0; n < tile_n; ++n) {
        if (!col_in_bounds_(fetch_desc_, fetch_tile_n_, tma_n_, n))
          continue;
        op_addrs.emplace_back(baseD + (uint64_t(m) * desc.ldmD + n) * 4, Dest::Out);
        if (meta) w_info.push_back(uint32_t(LK_D) << 28);
      }
    }
  }

  coalesce_to_lines_d(op_addrs, WORD_BYTES, out_lines, out_dests, has_d_port_);
  if (meta == nullptr)
    return;

  // RFC 261022 §2.1: per line, the SRAM write cost of the words it carries, classified by word kind --
  // never by destination port, which D-touch lines share with C lines.
  std::unordered_map<uint64_t, uint32_t> line_idx;
  line_idx.reserve(out_lines.size() * 2);
  for (uint32_t i = 0; i < out_lines.size(); ++i)
    line_idx.emplace(out_lines[i], i);
  const uint32_t acc_banks = (dtcu_.engine() == DTCU_ENGINE_CLUSTER)
                           ? uint32_t(DTCU_CLUSTER_ACC_BANKS) : uint32_t(DTCU_SOCKET_ACC_BANKS);
  std::vector<uint16_t> bank_cnt(size_t(out_lines.size()) * DTCU_SMEM_BANKS, 0);
  std::vector<uint32_t> acc_cnt(out_lines.size(), 0);
  meta->assign(out_lines.size(), LineMeta{});
  uint32_t op_words = 0, acc_words = 0;
  for (size_t w = 0; w < op_addrs.size(); ++w) {
    const bool to_l1 = has_d_port_ && op_addrs[w].second == Dest::Out;
    const uint32_t i = line_idx.at(line_base_out(op_addrs[w].first, to_l1)); // a word never straddles a line
    const uint8_t kind = uint8_t(w_info[w] >> 28);
    (*meta)[i].kinds |= kind;
    if (kind == LK_A || kind == LK_B) {
      ++bank_cnt[size_t(i) * DTCU_SMEM_BANKS + dtcu_.bank_of_(w_info[w] & 0x0FFFFFFFu)];
      ++op_words;
    } else if (kind == LK_C) {
      ++acc_cnt[i];
      ++acc_words;
    } // LK_D: the pre-write touch writes nothing
  }
  for (uint32_t i = 0; i < out_lines.size(); ++i) {
    uint16_t mx = 0;
    for (uint32_t b = 0; b < DTCU_SMEM_BANKS; ++b)
      mx = std::max(mx, bank_cnt[size_t(i) * DTCU_SMEM_BANKS + b]);
    (*meta)[i].op_cost = mx;
    (*meta)[i].acc_cost = uint16_t((acc_cnt[i] + acc_banks - 1) / acc_banks);
  }
  // Tile words no line supplies (padding past M/N/K, the accumulator under ZERO_ACC) are zero-filled.
  if (op_pad)
    *op_pad = tile_m * DTCU_TILE_K_WORDS + DTCU_TILE_K_WORDS * tile_n - op_words;
  if (acc_pad)
    *acc_pad = (k_idx == 0) ? tile_m * tile_n - acc_words : 0;
}

void DtcuTma::build_out_req_lines_(std::vector<uint64_t>& out_lines) {
  out_lines.clear();

  const Dtcu::Desc& desc = store_desc_;
  const uint32_t tile_m = dtcu_.tile_m_;
  const uint32_t tile_n = store_tile_n_;

  constexpr uint32_t WORD_BYTES = 4;

  std::vector<uint64_t> out_addrs;
  out_addrs.reserve(tile_m * tile_n);

  // D output (row_major) — snapshot base taken in start_store(). An edge tile's
  // coordinates past the matrix are dropped here and left byte-disabled in
  // build_store_payload_, so the store never touches memory outside D.
  uint64_t baseD = tma_store_baseD_;
  for (uint32_t m = 0; m < tile_m; ++m) {
    if (!row_in_bounds_(store_desc_, tma_store_m_, m))
      continue;
    for (uint32_t n = 0; n < tile_n; ++n) {
      if (!col_in_bounds_(store_desc_, store_tile_n_, tma_store_n_, n))
        continue;
      uint64_t addr = baseD + (uint64_t(m) * desc.ldmD + n) * 4;
      out_addrs.push_back(addr);
    }
  }

  coalesce_to_lines(out_addrs, WORD_BYTES, out_lines);
}

// Build the per-line ST payloads (cache-line block + byte-enable) from the snapshot
// accumulator buffer. Each D word is scattered into the line(s) it falls in.
void DtcuTma::build_store_payload_() {
  const uint32_t ldmD   = store_desc_.ldmD;
  const uint32_t tile_m = dtcu_.tile_m_;
  const uint32_t tile_n = store_tile_n_;
  const auto& accum = dtcu_.accum_buf_[tma_store_accum_idx_];

  // Map each output line addr to its slot in out_req_lines_/_data_/_byteen_.
  std::unordered_map<uint64_t, uint32_t> line_idx;
  line_idx.reserve(out_req_lines_.size() * 2);
  out_req_data_.assign(out_req_lines_.size(), nullptr);
  out_req_byteen_.assign(out_req_lines_.size(), 0);
  for (uint32_t i = 0; i < out_req_lines_.size(); ++i) {
    line_idx[out_req_lines_[i]] = i;
    out_req_data_[i] = make_mem_block();
    std::memset(out_req_data_[i]->data(), 0, out_req_data_[i]->size());
  }

  for (uint32_t m = 0; m < tile_m; ++m) {
    if (!row_in_bounds_(store_desc_, tma_store_m_, m))
      continue; // edge tile: no address was emitted, leave those bytes disabled
    for (uint32_t n = 0; n < tile_n; ++n) {
      if (!col_in_bounds_(store_desc_, store_tile_n_, tma_store_n_, n))
        continue;
      uint64_t addr = tma_store_baseD_ + (uint64_t(m) * ldmD + n) * 4;
      uint32_t bits;
      std::memcpy(&bits, &accum[m * tile_n + n], 4); // raw fp32/int32 bit pattern
      // Scatter the 4 bytes into their line(s), setting byte-enable.
      for (uint32_t b = 0; b < 4; ++b) {
        uint64_t a = addr + b;
        // Same mask the coalescer used for this address, or the byte offset lands in
        // a different line than the request it belongs to.
        uint64_t line = line_base_out(a, has_d_port_);
        uint32_t off = uint32_t(a - line);
        uint32_t i = line_idx[line];
        (*out_req_data_[i])[off] = uint8_t((bits >> (8 * b)) & 0xff);
        out_req_byteen_[i] |= (uint64_t(1) << off);
      }
    }
  }
}

void DtcuTma::start_prefetch(const Dtcu::Desc& desc, uint32_t tile_n, uint32_t tile_k,
                             uint32_t buf_idx, uint32_t m_idx, uint32_t n_idx, uint32_t k_idx, uint32_t accum_idx) {
  assert(tma_state_ == TmaState::IDLE && "DTCU TMA: prefetch armed on a busy load channel");
  fetch_desc_   = desc;
  fetch_tile_n_ = tile_n;
  fetch_tile_k_ = tile_k;
  tma_target_buf_ = buf_idx;
  tma_m_ = m_idx;
  tma_n_ = n_idx;
  tma_k_ = k_idx;
  tma_accum_ = accum_idx;
  dtcu_.buf_ready_[buf_idx] = false;
#if DTCU_FILL_STREAM
  uint32_t op_pad = 0, acc_pad = 0;
  build_op_req_lines_(k_idx, tma_req_lines_, tma_req_dests_, &tma_meta_, &op_pad, &acc_pad);
#else
  build_op_req_lines_(k_idx, tma_req_lines_, tma_req_dests_);
#endif
  tma_req_idx_ = 0;
  tma_line_data_.clear();
  tma_tag_line_.clear();
#if DTCU_FILL_STREAM
  fs_check_(tma_inflight_tags_.empty(), "K tile kicked with lines in flight");
#endif
  tma_inflight_tags_.clear();
  tma_tag_cyc_.clear();
  dtcu_.total_op_reqs_ += tma_req_lines_.size();
#if DTCU_FILL_STREAM
  stream_setup_(op_pad, acc_pad);
#endif
#if DTCU_L2_WARMUP
  if (k_idx == 0)
    cancel_warmup_(); // RFC 261022 §2.2: a demand K0 kick ends the warm-up of that tile
#endif
  tma_addrgen_left_ = DTCU_ADDRGEN_CYCLES;
  tma_state_ = TmaState::ADDRGEN;
}

uint32_t DtcuTma::buffer_fill_cycles_(uint32_t k_idx) const {
  // Operand A+B fill into the operand scratchpad, at its bank count (fill and read hit
  // the same banked SRAM, 1 word/bank/cycle -- DTCU_SMEM_BANKS, one source of truth).
  const uint32_t op_words = dtcu_.tile_m_ * DTCU_TILE_K_WORDS + DTCU_TILE_K_WORDS * fetch_tile_n_;
  uint32_t cycles = (op_words + DTCU_SMEM_BANKS - 1) / DTCU_SMEM_BANKS;
  if (k_idx == 0) {
    cycles += fill_acc_cycles_(k_idx);
  }
  return cycles + DTCU_BUF_LATENCY;
}

// Accumulator-init share of the K0 fill: writes accum_buf_ -- a SEPARATE SRAM from
// the operand scratchpad, draining at DTCU_ACC_BANKS. Counted as tma_acc_init.
uint32_t DtcuTma::fill_acc_cycles_(uint32_t k_idx) const {
  if (k_idx != 0)
    return 0;
  // Same per-engine width the compute path uses -- the cluster engine's accumulator SRAM
  // is wider because its tile is four times the area. See dtcu_params.h.
  const uint32_t acc_banks = (dtcu_.engine() == DTCU_ENGINE_CLUSTER)
                           ? uint32_t(DTCU_CLUSTER_ACC_BANKS) : uint32_t(DTCU_SOCKET_ACC_BANKS);
  const uint32_t acc_words = dtcu_.tile_m_ * fetch_tile_n_;
  return (acc_words + acc_banks - 1) / acc_banks;
}

// Advance the engine by one cycle. Each PHYSICAL port issues at most one request per
// cycle: the load (operand-prefetch) channel has priority; the output-store channel
// uses a port only when the load channel did not take that same port. With no separate
// D port both indices resolve to port 0, which reproduces the single-port behaviour
// exactly. With one, the store channel no longer contends with operand loads -- that
// asymmetry is the modelled hardware difference, not an accident.
//
// The load channel still issues at most one line per cycle OVERALL even when two ports
// are free. That is deliberate: it keeps the cluster engine's cycle counts intact and
// keeps the socket/cluster comparison about placement rather than issue width.
void DtcuTma::tick() {
  bool port_used[2] = { false, false };

  // ---- Load channel (operand prefetch) ----
  switch (tma_state_) {
  case TmaState::IDLE:
    break;
  case TmaState::ADDRGEN:
#if DTCU_FILL_STREAM
    fill_stream_step_(); // zero-fill jobs may run while the addresses are generated
#endif
    if (tma_addrgen_left_ > 0) {
      --tma_addrgen_left_;
      ++dtcu_.tma_addrgen_cycles_;
    } else {
      tma_state_ = TmaState::FETCH;
    }
    break;
  case TmaState::FETCH: {
#if DTCU_FILL_STREAM
    fill_stream_step_(); // writers first: a line written this cycle frees its window entry
#endif
    // nar: demand lines outstanding in memory. occ adds the arrived lines still waiting for their write
    // (DTCU_FILL_STREAM only; 0 otherwise), which keep their window entry (RFC 261022 §2.1, §2.6).
    const uint32_t nar = tma_inflight_tags_.size();
    const uint32_t occ = nar + unw_;
    const bool lines_left = tma_req_idx_ < tma_req_lines_.size();
    const uint32_t li = lines_left ? next_issue_index_() : 0;
    const Dest d = lines_left ? tma_req_dests_[li] : Dest::Read;
    // A finished descriptor's done flag goes first (DTCU_DONE_LOAD_GATE=1, the rule until 2026-10-22).
    const bool gated = DTCU_DONE_LOAD_GATE && dtcu_.done_pending_addr_ != 0;
    if (lines_left && occ < win_ && !gated && !req_ch_(d).full()) {
      const uint32_t tag = issue_load_(tma_req_lines_[li], d, tma_inflight_tags_, &tma_tag_line_);
      tma_tag_cyc_[tag] = SimPlatform::instance().cycles();
#if DTCU_FILL_STREAM
      note_issued_(li, tag);
#endif
      ++tma_req_idx_;
      port_used[port_of_(d)] = true;
    } else {
      if (nar != 0)
        ++dtcu_.tma_mem_wait_cycles_;
      // RFC 261022 §2.6: a FETCH tick that issues nothing falls in exactly one of these classes.
      if (lines_left) {
        if (gated)
          ++dtcu_.tma_done_block_cycles_;
        else if (occ >= win_)
          ++(nar != 0 ? dtcu_.tma_win_full_cycles_ : dtcu_.tma_fill_backlog_cycles_);
        else
          ++dtcu_.tma_port_block_cycles_;
      } else if (nar != 0) {
        ++dtcu_.tma_tail_wait_cycles_;
      } else if (!fill_stream_idle_()) {
        ++dtcu_.tma_fill_backlog_cycles_;
      }
    }
    if (tma_req_idx_ >= tma_req_lines_.size() && tma_inflight_tags_.empty() && fill_stream_idle_()) {
#if DTCU_FILL_STREAM
      // Every line has been written as it arrived (RFC 261022 §2.1): one access latency, then ready.
      tma_fill_left_ = DTCU_BUF_LATENCY;
      tma_fill_acc_left_ = 0;
#else
      tma_fill_left_ = buffer_fill_cycles_(tma_k_);
      tma_fill_acc_left_ = fill_acc_cycles_(tma_k_);
#endif
      tma_state_ = TmaState::FILL;
    }
    break;
  }
  case TmaState::FILL:
    if (tma_fill_left_ > 0) {
      --tma_fill_left_;
      if (tma_fill_acc_left_ > 0) { // attribute the acc-init share first
        --tma_fill_acc_left_;
        ++dtcu_.tma_acc_init_cycles_;
        if (acc_conflict_(tma_accum_))
          ++dtcu_.acc_overlap_cycles_; // RFC 261022 §2.6: would contend if the halves shared banks
      } else {
        ++dtcu_.tma_op_fill_cycles_;
      }
    } else {
#if DTCU_FILL_STREAM
      fs_check_(fill_stream_idle_() && tma_inflight_tags_.empty(), "ready with writes pending");
#endif
      // Assemble the buffers from the fetched line payloads, then mark ready.
      load_operands_into(tma_target_buf_, tma_k_);
      dtcu_.buf_ready_[tma_target_buf_] = true;
      tma_state_ = TmaState::IDLE;
    }
    break;
  }

  // ---- Store channel (output D write-back, background, load-priority) ----
  if (tma_store_active_) {
    // acc-SRAM read streams in parallel with the memory writes (separate resource).
    if (tma_store_accread_left_ > 0)
      --tma_store_accread_left_;

    const uint32_t sp = port_of_(Dest::Out);
    if (!port_used[sp] && out_req_idx_ < out_req_lines_.size() && !req_ch_(Dest::Out).full()) {
      issue_store_(out_req_lines_[out_req_idx_], Dest::Out,
                   out_req_data_[out_req_idx_], out_req_byteen_[out_req_idx_]);
      ++out_req_idx_;
      port_used[sp] = true;
    } else if (out_req_idx_ < out_req_lines_.size()) {
      ++dtcu_.tma_store_issue_stall_cycles_;
    }
    // Done only when every D line has been ACKNOWLEDGED (not merely issued) and the acc
    // read has drained, so the store lasts max(acc read, mem write + ack) cycles. The
    // ack condition is what lets the caller order the completion flag after the data.
    if (out_rsp_count_ >= out_req_lines_.size() && tma_store_accread_left_ == 0) {
      out_req_data_.clear();
      out_req_byteen_.clear();
      tma_store_active_ = false;
    }
  }

#if DTCU_L2_WARMUP
  // ---- L2 warm-up (RFC 261022 §2.2): lowest priority -- a port neither channel used this cycle, an empty
  // request channel (it never sits ahead of a demand line), its own credit budget, and, under the done
  // gate, no issue while a finished descriptor's flag is pending (like the demand).
  if (pf_idx_ < pf_lines_.size() && pf_tags_.size() < pf_budget_
      && (!DTCU_DONE_LOAD_GATE || dtcu_.done_pending_addr_ == 0)) {
    const Dest d = pf_dests_[pf_idx_];
    if (!port_used[port_of_(d)] && req_ch_(d).size() == 0) {
      const uint32_t tag = issue_load_(pf_lines_[pf_idx_], d, pf_tags_, nullptr);
      pf_issue_cyc_[tag] = SimPlatform::instance().cycles();
      ++pf_idx_;
      ++dtcu_.pf_reqs_;
      port_used[port_of_(d)] = true;
    }
  }
#endif
}

// Hand off output tile (m_idx, n_idx)'s D store to the store channel. Snapshots the
// base address + accumulator payload NOW (build_store_payload_ copies the bytes), so
// the accumulator buffer is immediately reusable -- the cross-tile lookahead's
// C-preload relies on this. TODO: the acc-SRAM port conflict between this store's
// modeled acc read and a concurrent lookahead C-preload write is not modeled.
void DtcuTma::start_store(uint32_t accum_idx, uint32_t m_idx, uint32_t n_idx) {
  store_desc_   = dtcu_.desc_;   // snapshot: the engine may move on to the next descriptor
  store_tile_n_ = dtcu_.tile_n_;
  tma_store_accum_idx_ = accum_idx;
  tma_store_m_ = m_idx;
  tma_store_n_ = n_idx;
  tma_store_baseD_ = calculate_base_D_(); // snapshot (armed coordinates)
  build_out_req_lines_(out_req_lines_);
  dtcu_.total_out_reqs_ += out_req_lines_.size();
  build_store_payload_();
  out_req_idx_ = 0;
  out_rsp_count_ = 0;
  tma_store_tags_.clear();
  // Reading the tile out of the accumulator SRAM to feed the store: tile_m*tile_n fp32
  // words at DTCU_ACC_BANKS words/cycle. A separate resource from the L2 store port, so
  // it streams alongside the memory writes -- store completes at max(acc read, mem write).
  {
    const uint32_t acc_banks = (dtcu_.engine() == DTCU_ENGINE_CLUSTER)
                             ? uint32_t(DTCU_CLUSTER_ACC_BANKS) : uint32_t(DTCU_SOCKET_ACC_BANKS);
    tma_store_accread_left_ = (dtcu_.tile_m_ * store_tile_n_ + acc_banks - 1) / acc_banks;
  }
  tma_store_active_ = true;
}

// ===================== RFC 261022 (2026-10-22): fill stream (b) and L2 warm-up (c) =====================

// Which demand line FETCH issues next: the list order, as before -- except, with DTCU_FILL_STREAM on a K0,
// operand lines and C lines interleave: an operand line only while fewer than DTCU_FILL_STREAM_OP_CAP of
// them are unwritten, so the operand writer stays busy without its slow writes holding the window in
// front of the DRAM-bound C stream. K>0 tiles carry no C lines and keep the list order.
uint32_t DtcuTma::next_issue_index_() const {
#if DTCU_FILL_STREAM
  const bool op_left  = cur_op_ < tma_op_list_.size();
  const bool acc_left = cur_acc_ < tma_acc_list_.size();
  if (op_left && (!acc_left || op_unw_ < DTCU_FILL_STREAM_OP_CAP))
    return tma_op_list_[cur_op_];
  return acc_left ? tma_acc_list_[cur_acc_] : tma_op_list_[cur_op_];
#else
  return tma_req_idx_;
#endif
}

void DtcuTma::note_issued_(uint32_t li, uint64_t tag) {
  tma_tag_idx_[tag] = li;
  if (tma_line_is_acc_[li]) {
    ++cur_acc_;
  } else {
    ++cur_op_;
    ++op_unw_;
  }
}

// A demand line has arrived (its window entry was already released from tma_inflight_tags_).
void DtcuTma::note_arrival_(uint64_t tag) {
  auto it = tma_tag_cyc_.find(tag);
  if (it != tma_tag_cyc_.end()) {
    const uint64_t lat = SimPlatform::instance().cycles() - it->second;
    dtcu_.tma_lat_sum_ += lat;
    if (tma_k_ == 0)
      dtcu_.tma_k0_lat_sum_ += lat;
    tma_tag_cyc_.erase(it);
  }
#if DTCU_FILL_STREAM
  auto ix = tma_tag_idx_.find(tag);
  fs_check_(ix != tma_tag_idx_.end(), "arrival of a line that was not issued");
  const uint32_t li = ix->second;
  tma_tag_idx_.erase(ix);
  if (tma_writers_[li] == 0) {
    if (!tma_line_is_acc_[li])
      --op_unw_; // nothing to write (a D-touch line): it retires on arrival
  } else {
    ++unw_;      // holds its window entry until its writers are done
    if (tma_meta_[li].op_cost)
      wq_op_.push_back(li);
    if (tma_meta_[li].acc_cost)
      wq_acc_.push_back(li);
  }
#endif
}

// Per-kick setup of the fill stream: writer counts and issue lists from the line metadata, and the
// zero-fill jobs (padding past M/N/K; the whole accumulator under ZERO_ACC), charged as the countdown
// charged them. A writer spends its job one cycle at a time, only in cycles with no arrived line
// waiting for it: zero fill needs no data and no window entry, so it never holds a line back.
void DtcuTma::stream_setup_(uint32_t op_pad, uint32_t acc_pad) {
  fs_check_(fill_stream_idle_(), "K tile kicked with writes pending");
  const uint32_t n = tma_req_lines_.size();
  tma_writers_.assign(n, 0);
  tma_line_is_acc_.assign(n, 0);
  tma_op_list_.clear();
  tma_acc_list_.clear();
  for (uint32_t i = 0; i < n; ++i) {
    const LineMeta& m = tma_meta_[i];
    tma_writers_[i] = uint8_t((m.op_cost > 0) + (m.acc_cost > 0));
    tma_line_is_acc_[i] = (m.acc_cost > 0);
    (m.acc_cost > 0 ? tma_acc_list_ : tma_op_list_).push_back(i);
  }
  cur_op_ = cur_acc_ = 0;
  op_unw_ = 0;
  unw_ = 0;
  tma_tag_idx_.clear();
  const uint32_t acc_banks = (dtcu_.engine() == DTCU_ENGINE_CLUSTER)
                           ? uint32_t(DTCU_CLUSTER_ACC_BANKS) : uint32_t(DTCU_SOCKET_ACC_BANKS);
  w_op_job_  = (op_pad + DTCU_SMEM_BANKS - 1) / DTCU_SMEM_BANKS;
  w_acc_job_ = (acc_pad + acc_banks - 1) / acc_banks;
}

// One cycle of the two writers (DTCU_FILL_STREAM).
void DtcuTma::fill_stream_step_() {
  // Operand writer: the target buffer's SRAM (a separate instance from the buffer being computed),
  // DTCU_SMEM_BANKS words per cycle, one line at a time.
  if (w_op_left_ == 0) {
    if (!wq_op_.empty()) {
      w_op_line_ = int32_t(wq_op_.front());
      wq_op_.pop_front();
      w_op_left_ = tma_meta_[uint32_t(w_op_line_)].op_cost;
    } else if (w_op_job_ > 0) { // one zero-fill cycle: an arrived line always takes the writer first
      w_op_line_ = -1;
      w_op_left_ = 1;
      --w_op_job_;
    }
  }
  if (w_op_left_ > 0) {
    ++dtcu_.tma_op_fill_cycles_;
    if (--w_op_left_ == 0 && w_op_line_ >= 0) {
      line_written_(uint32_t(w_op_line_));
      w_op_line_ = -1;
    }
  }
  // Accumulator writer: C lines and the zero fill into half tma_accum_, at the accumulator width, in
  // parallel with the operand writer (a separate SRAM). It waits while a store still reads that half.
  if (w_acc_left_ == 0) {
    if (!wq_acc_.empty()) {
      w_acc_line_ = int32_t(wq_acc_.front());
      wq_acc_.pop_front();
      w_acc_left_ = tma_meta_[uint32_t(w_acc_line_)].acc_cost;
    } else if (w_acc_job_ > 0) { // likewise one cycle at a time
      w_acc_line_ = -1;
      w_acc_left_ = 1;
      --w_acc_job_;
    }
  }
  if (w_acc_left_ > 0) {
    if (store_reads_half_(tma_accum_)) {
      ++dtcu_.acc_overlap_cycles_; // write after read on the same half: wait for the store's read
    } else {
      if (acc_conflict_(tma_accum_))
        ++dtcu_.acc_overlap_cycles_;
      ++dtcu_.tma_acc_init_cycles_;
      if (--w_acc_left_ == 0 && w_acc_line_ >= 0) {
        line_written_(uint32_t(w_acc_line_));
        w_acc_line_ = -1;
      }
    }
  }
}

// Invariant check of the fill stream that stays on in release builds (the harness builds libsimx with
// -DNDEBUG, which removes assert()): a bookkeeping slip would otherwise only skew timing. It stops
// loudly instead, as an unknown response tag does (RFC 261022 §2.5); a run that completes never fails one.
void DtcuTma::fs_check_(bool ok, const char* what) const {
  if (ok)
    return;
  std::cerr << "[DTCU] " << dtcu_.name() << ": fill stream: " << what
            << " at cycle " << SimPlatform::instance().cycles() << " (k " << tma_k_
            << ", unwritten " << unw_ << ", operand unwritten " << op_unw_
            << ", queues " << wq_op_.size() << "/" << wq_acc_.size()
            << ", writes left " << w_op_left_ << "/" << w_acc_left_
            << ", zero fill left " << w_op_job_ << "/" << w_acc_job_
            << ", in flight " << tma_inflight_tags_.size() << ")" << std::endl;
  std::abort();
}

bool DtcuTma::fill_stream_idle_() const {
#if DTCU_FILL_STREAM
  return unw_ == 0 && w_op_left_ == 0 && w_acc_left_ == 0 && wq_op_.empty() && wq_acc_.empty()
      && w_op_job_ == 0 && w_acc_job_ == 0;
#else
  return true;
#endif
}

void DtcuTma::line_written_(uint32_t li) {
  fs_check_(tma_writers_[li] > 0, "line written more often than it has writers");
  if (--tma_writers_[li] == 0) {
    --unw_; // its window entry is free from the next cycle
    if (!tma_line_is_acc_[li])
      --op_unw_;
  }
}

// The other accumulator half is busy this cycle: the current tile's read-modify-write (COMPUTE countdown)
// or a store's accumulator read. A write now would contend if the two halves shared one bank set
// (RFC 261022 §2.1, D13); counted, never charged.
bool DtcuTma::acc_conflict_(uint32_t half) const {
  const bool rmw = dtcu_.state_ == Dtcu::State::COMPUTE && dtcu_.exec_cycles_left_ > 0
                && dtcu_.accum_compute_idx_ != half;
  const bool read = tma_store_active_ && tma_store_accread_left_ > 0 && tma_store_accum_idx_ != half;
  return rmw || read;
}

bool DtcuTma::store_reads_half_(uint32_t half) const {
  return tma_store_active_ && tma_store_accread_left_ > 0 && tma_store_accum_idx_ == half;
}

void DtcuTma::cancel_warmup_() {
  if (pf_idx_ < pf_lines_.size())
    dtcu_.pf_dropped_ += pf_lines_.size() - pf_idx_;
  pf_lines_.clear();
  pf_dests_.clear();
  pf_idx_ = 0;
}

void DtcuTma::arm_warmup(const Dtcu::Desc& desc, uint32_t tile_n, uint32_t tile_k,
                         uint32_t m_idx, uint32_t n_idx, bool skip_a, bool skip_b) {
  // The target's K0 line list comes from the demand builder, so both use one address map: swap the
  // target in for the armed fetch's state, build, and restore that state exactly before returning
  // (nothing else runs in between; the armed fetch's lists are not touched).
  const Dtcu::Desc save_desc = fetch_desc_;
  const uint32_t save_tn = fetch_tile_n_, save_tk = fetch_tile_k_, save_m = tma_m_, save_n = tma_n_;
  fetch_desc_ = desc;
  fetch_tile_n_ = tile_n;
  fetch_tile_k_ = tile_k;
  tma_m_ = m_idx;
  tma_n_ = n_idx;
  std::vector<uint64_t> lines;
  std::vector<Dest> dests;
  std::vector<LineMeta> meta;
  build_op_req_lines_(0, lines, dests, &meta, nullptr, nullptr);
  fetch_desc_ = save_desc;
  fetch_tile_n_ = save_tn;
  fetch_tile_k_ = save_tk;
  tma_m_ = save_m;
  tma_n_ = save_n;
  cancel_warmup_();
  // C (and D-touch) lines first: first touch, always DRAM. Then B, then A, minus the classes the
  // successor shares with the current tile. Each line keeps its demand port (socket C: the dcache).
  for (int pass = 0; pass < 3; ++pass) {
    for (uint32_t i = 0; i < lines.size(); ++i) {
      const uint8_t k = meta[i].kinds;
      const int cls = (k & (LK_C | LK_D)) ? 0 : ((k & LK_B) ? 1 : 2);
      if (cls != pass || (cls == 1 && skip_b) || (cls == 2 && skip_a))
        continue;
      pf_lines_.push_back(lines[i]);
      pf_dests_.push_back(dests[i]);
    }
  }
}
