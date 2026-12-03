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

#include "mem_coalescer.h"
#include "mem_block_pool.h"
#include <cstring>

using namespace vortex;

MemCoalescer::MemCoalescer(
  const SimContext& ctx,
  const char* name,
  uint32_t input_size,
  uint32_t output_size,
  uint32_t line_size,
  uint32_t queue_size,
  uint32_t delay
) : SimObject<MemCoalescer>(ctx, name)
  // Single-entry ingress: one request in build/drain flight at a time; a
  // second request waits upstream rather than in local queue slack.
  , ReqIn(this, 1)
  , RspOut(this)
  , ReqOut(this, output_size)
  , RspIn(this, output_size, kRspInSize)
  , input_size_(input_size)
  , output_size_(output_size)
  , output_ratio_(input_size / output_size)
  , pending_rd_reqs_(queue_size)
  , sent_mask_(input_size)
  , line_size_(line_size)
  , delay_(delay)
{
  // the cache's last output stage is a skid buffer, whose ready is a register
  for (auto& in : RspIn) {
    in.set_registered_ready(true);
  }
}

#ifdef LSU_WIDE_ENABLE
bool MemCoalescer::is_wide(const LsuReq& req) const {
  if (req.is_write() || req.is_amo()) {
    return false;
  }
  for (uint32_t i = 0; i < input_size_; ++i) {
    if (req.mask.test(i) && __builtin_popcountll(req.byteen.at(i)) > int(XLENB)) {
      return true;
    }
  }
  return false;
}

void MemCoalescer::build_wide_view(const LsuReq& req, uint32_t pass) {
  wide_view_ = LsuReq(input_size_);
  wide_view_.op    = req.op;
  wide_view_.flags = req.flags;
  wide_view_.tag   = req.tag;
  wide_view_.cid   = req.cid;
  wide_view_.wid   = req.wid;
  wide_view_.uuid  = req.uuid;
  for (uint32_t o = 0; o < input_size_; ++o) {
    uint32_t src = pass * (input_size_ / 2) + o / 2;
    if (!req.mask.test(src)) {
      continue;
    }
    wide_view_.mask.set(o);
    wide_view_.addrs.at(o) = req.addrs.at(src) + (o % 2) * XLENB;
    wide_view_.tids.at(o)  = req.tids.at(src);
  }
  wide_pass_ = pass;
}
#endif

void MemCoalescer::on_reset() {
  sent_mask_.reset();
#ifdef LSU_WIDE_ENABLE
  wide_active_ = false;
  wide_pass_ = 0;
#endif
  out_round_.valid = false;
  out_round_.lanes.reset();
  out_round_.reqs.clear();
}

void MemCoalescer::on_tick() {
  // The tag table's full flag is registered: a tag a response frees this
  // cycle takes a new request from the next one.
  const bool tags_full = pending_rd_reqs_.full();

  // process outgoing responses: merge same-tag fragments arriving across
  // channels this tick into one uncoalesced response.
  for (uint32_t o = 0; o < output_size_; ++o) {
    if (RspIn.at(o).empty()) {
      continue;
    }
    if (RspOut.full()) {
      break;
    }
    auto rsp0 = RspIn.at(o).peek();
    auto& entry = pending_rd_reqs_.at(rsp0.tag);

    BitVector<> lane_mask(output_size_);
    FixedVector<std::shared_ptr<mem_block_t>, LSU_MAX_LANES> lane_data(output_size_);
    for (uint32_t j = o; j < output_size_; ++j) {
      if (RspIn.at(j).empty()) {
        continue;
      }
      auto& r = RspIn.at(j).peek();
      if (r.tag != rsp0.tag) {
        continue;
      }
      lane_mask.set(j);
      lane_data.at(j) = r.data;
    }

    BitVector<> rsp_mask(input_size_);
    for (uint32_t j = 0; j < output_size_; ++j) {
      if (!lane_mask.test(j)) {
        continue;
      }
      for (uint32_t r = 0; r < output_ratio_; ++r) {
        uint32_t i = j * output_ratio_ + r;
        if (entry.mask.test(i)) {
          rsp_mask.set(i);
        }
      }
    }

    // build memory response — replicate each output-lane data block to all
    // coalesced input lanes (shared_ptr aliasing, no copy)
    LsuRsp out_rsp(input_size_);
    out_rsp.mask = rsp_mask;
  #ifdef LSU_WIDE_ENABLE
    // a wide pass's lanes 2j and 2j+1 answer its lane j, which the input
    // numbers pass * N / 2 + j; they share their D-cache word
    if (entry.wide) {
      out_rsp.mask.reset();
      for (uint32_t i = 0; i < input_size_; ++i) {
        if (rsp_mask.test(i)) {
          out_rsp.mask.set(entry.pass * (input_size_ / 2) + i / 2);
        }
      }
    }
  #endif
    out_rsp.tag = entry.tag;
    out_rsp.cid = rsp0.hart_id;
    out_rsp.uuid = rsp0.uuid;
    for (uint32_t j = 0; j < output_size_; ++j) {
      if (!lane_mask.test(j)) {
        continue;
      }
      for (uint32_t r = 0; r < output_ratio_; ++r) {
        uint32_t i = j * output_ratio_ + r;
        if (entry.mask.test(i)) {
        #ifdef LSU_WIDE_ENABLE
          if (entry.wide) {
            out_rsp.data.at(entry.pass * (input_size_ / 2) + i / 2) = lane_data.at(j);
            continue;
          }
        #endif
          out_rsp.data.at(i) = lane_data.at(j);
        }
      }
    }

    // packed combinationally into the lmem switch's response buffer
    RspOut.send(out_rsp, 1);
    DT(4, this->name() << " mem-rsp: " << out_rsp);

    // track remaining responses
    assert(!entry.mask.none());
    entry.mask &= ~rsp_mask;
    if (entry.mask.none()) {
      // whole response received, release tag
      pending_rd_reqs_.release(rsp0.tag);
    }
    for (uint32_t j = 0; j < output_size_; ++j) {
      if (lane_mask.test(j)) {
        RspIn.at(j).pop();
      }
    }
    break; // one merged response per tick
  }

  // drain a pending coalesced round before building a new one
  if (out_round_.valid) {
    this->flush_out_round();
    return;
  }

  // process incoming requests
  if (ReqIn.empty()) {
    return;
  }

#ifdef LSU_WIDE_ENABLE
  if (!wide_active_ && this->is_wide(ReqIn.peek())) {
    // the first pass is the lower half's, unless it has no active lane
    const auto& head = ReqIn.peek();
    bool lo_any = false;
    for (uint32_t i = 0; i < input_size_ / 2; ++i) {
      lo_any |= head.mask.test(i);
    }
    wide_active_ = true;
    this->build_wide_view(head, lo_any ? 0 : 1);
  }
  auto& in_req = wide_active_ ? wide_view_ : ReqIn.peek();
#else
  auto& in_req = ReqIn.peek();
#endif
  assert(in_req.mask.size() == input_size_);
  assert(!in_req.mask.none());

  // ensure we can allocate a response tag
  if (tags_full) {
    DT(4, this->name() << " queue-full: " << in_req);
    return;
  }

  uint64_t addr_mask = ~uint64_t(line_size_-1);

  const bool in_is_amo = in_req.is_amo();

  BitVector<> out_mask(output_size_);
  FixedVector<uint64_t, LSU_MAX_LANES> out_addrs(output_size_);
  FixedVector<std::shared_ptr<mem_block_t>, LSU_MAX_LANES> out_data(output_size_);
  FixedVector<uint64_t, LSU_MAX_LANES> out_byteen(output_size_, 0);
  // Comparand rides with the lane that owns the output. AMOs never coalesce
  // across lanes, so there is exactly one owner and no merge to do.
  FixedVector<uint64_t, LSU_MAX_LANES> out_amo_cmp(output_size_, 0);
  FixedVector<uint32_t, LSU_MAX_LANES> out_tids(output_size_, 0);

  BitVector<> cur_mask(input_size_);

  for (uint32_t o = 0; o < output_size_; ++o) {
    for (uint32_t r = 0; r < output_ratio_; ++r) {
      uint32_t i = o * output_ratio_ + r;
      if (sent_mask_.test(i) || !in_req.mask.test(i))
        continue;

      uint64_t seed_addr = in_req.addrs.at(i) & addr_mask;
      cur_mask.set(i);

      // RVA gives no commutativity guarantee across AMO operands —
      // do not coalesce AMO lanes that share a line; each AMO lane
      // emits its own request. For non-AMO, matching addresses coalesce.
      if (!in_is_amo) {
        for (uint32_t s = r + 1; s < output_ratio_; ++s) {
          uint32_t j = o * output_ratio_ + s;
          if (sent_mask_.test(j) || !in_req.mask.test(j))
            continue;
          uint64_t match_addr = in_req.addrs.at(j) & addr_mask;
          if (match_addr == seed_addr) {
            cur_mask.set(j);
          }
        }
      }

      if (in_is_amo) {
        // Carry this lane's original tid through the output slot so the
        // hart id at the memory boundary names the requesting lane.
        // No coalescing across lanes for AMO.
        if (i < in_req.tids.size()) {
          out_tids.at(o) = in_req.tids.at(i);
        }
      }

      // For writes and AMOs, merge per-lane data + byteen into the coalesced
      // block. AMOs never coalesce across lanes (cur_mask only covers lane i),
      // so the merge collapses to a single lane's payload.
      if (in_req.is_write() || in_is_amo) {
        std::shared_ptr<mem_block_t> merged;
        uint64_t merged_byteen = 0;
        for (uint32_t s = r; s < output_ratio_; ++s) {
          uint32_t j = o * output_ratio_ + s;
          if (!cur_mask.test(j) || !in_req.data.at(j))
            continue;
          if (!merged) {
            merged = make_mem_block();
            std::memset(merged->data(), 0, merged->size());
          }
          uint64_t lane_be = in_req.byteen.at(j);
          for (uint32_t b = 0; b < VX_CFG_MEM_BLOCK_SIZE; ++b) {
            if (lane_be & (1ull << b)) {
              (*merged)[b] = (*in_req.data.at(j))[b];
            }
          }
          merged_byteen |= lane_be;
        }
        out_data.at(o) = merged;
        out_byteen.at(o) = merged_byteen;
      }

      out_mask.set(o);
      // AMOs need the byte-level address downstream so the bank can
      // place the RMW result at the correct offset within the line.
      // Non-AMO requests stay line-aligned (no semantic change).
      out_addrs.at(o) = in_is_amo ? in_req.addrs.at(i) : seed_addr;
      out_amo_cmp.at(o) = in_req.amo_cmp.at(i);
      break;
    }
  }

  assert(!out_mask.none());

  uint32_t tag = 0;
  if (!in_req.is_write() || in_is_amo) {
    // Allocate a response tag for read requests and AMOs (which always
    // return rd). Without the AMO branch the response would route through
    // the write path and the LSU MSHR replay would never fire.
  #ifdef LSU_WIDE_ENABLE
    pending_req_t pr{in_req.tag, cur_mask};
    pr.wide = wide_active_;
    pr.pass = wide_pass_;
    tag = pending_rd_reqs_.allocate(std::move(pr));
  #else
    tag = pending_rd_reqs_.allocate(pending_req_t{in_req.tag, cur_mask});
  #endif
  }

  // build per-channel memory requests
  out_round_.valid = true;
  out_round_.lanes = out_mask;
  out_round_.reqs.assign(output_size_, MemReq{});
  for (uint32_t o = 0; o < output_size_; ++o) {
    if (!out_mask.test(o)) {
      continue;
    }
    auto& mr  = out_round_.reqs.at(o);
    mr.op     = in_req.op;
    mr.addr   = out_addrs.at(o);
    mr.data   = std::move(out_data.at(o));
    mr.byteen = out_byteen.at(o);
    mr.amo_cmp = out_amo_cmp.at(o);
    mr.tag    = tag;
    mr.hart_id = make_hart_id(in_req.cid, in_req.wid, out_tids.at(o));
    mr.uuid   = in_req.uuid;
    mr.flags  = in_req.flags;
    auto t = get_addr_type(mr.addr);
    mr.flags.io    = (t == AddrType::IO);
    mr.flags.local = (t == AddrType::Shared);
  }

  DT(4, this->name() << " mem-req: coalesced=" << cur_mask.count() << ", lanes=" << out_mask.count() << " (#" << in_req.uuid << ")");

  // A request split into N rounds counts N-1 misses: every round but its last.
  sent_mask_ |= cur_mask;
  perf_stats_.misses += (sent_mask_ != in_req.mask);

  // The built round is presented to the downstream on the next tick, not
  // this one: the coalescer alternates a build tick with a drain tick, so a
  // batch issues at most every other cycle. Draining is handled at the top
  // of on_tick when out_round_ is valid. The input is released as its last
  // batch is built, without waiting for that batch to be accepted.
  if (sent_mask_ == in_req.mask) {
    sent_mask_.reset();
  #ifdef LSU_WIDE_ENABLE
    if (wide_active_) {
      // the upper half's pass follows, unless it has no active lane
      const auto& head = ReqIn.peek();
      bool hi_any = false;
      for (uint32_t i = input_size_ / 2; i < input_size_; ++i) {
        hi_any |= head.mask.test(i);
      }
      if (wide_pass_ == 0 && hi_any) {
        this->build_wide_view(head, 1);
        return;
      }
      wide_active_ = false;
    }
  #endif
    ReqIn.pop();
  }
}

// Issue the pending round's per-channel requests; commit the round once
// every lane has been accepted.
void MemCoalescer::flush_out_round() {
  for (uint32_t o = 0; o < output_size_; ++o) {
    if (!out_round_.lanes.test(o)) {
      continue;
    }
    if (ReqOut.at(o).try_send(out_round_.reqs.at(o), delay_)) {
      out_round_.lanes.reset(o);
    }
  }
  if (!out_round_.lanes.none()) {
    return;
  }

  out_round_.valid = false;
}

const MemCoalescer::PerfStats& MemCoalescer::perf_stats() const {
  return perf_stats_;
}