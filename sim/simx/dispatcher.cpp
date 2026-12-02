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

#include "dispatcher.h"
#include "core.h"

using namespace vortex;

Dispatcher::Dispatcher(const SimContext& ctx, const char* name, Core* core, uint32_t queue_size, uint32_t block_size, uint32_t num_lanes, uint32_t out_delay)
  : SimObject<Dispatcher>(ctx, name)
  // One dispatch queue per issue slot. The extra entry holds the op still in
  // the collector's output register, which the channel counts as occupancy.
  , Inputs(this, VX_CFG_ISSUE_WIDTH, queue_size + 1)
  // Bound to the unit's per-block inputs.
  , Outputs(this, block_size)
  , ReleaseOut(this)
  , core_(core)
  , block_size_(block_size)
  , num_lanes_(num_lanes)
  , num_blocks_(VX_CFG_ISSUE_WIDTH / block_size)
  , num_packets_(VX_CFG_NUM_THREADS / num_lanes)
  , batch_idx_(num_blocks_ - 1)
  , out_delay_(out_delay)
  , block_pids_(block_size, 0)
  , block_free_(block_size, 0)
  , held_input_(block_size, -1)
  , iter_out_reg_((num_lanes != VX_CFG_SIMD_WIDTH) && (VX_CFG_SIMD_WIDTH > 12))
{}

Dispatcher::~Dispatcher() {}

void Dispatcher::on_reset() {
  batch_idx_ = num_blocks_ - 1;
  for (auto& bp : block_pids_) {
    bp = 0;
  }
  for (auto& bf : block_free_) {
    bf = 0;
  }
  for (auto& hi : held_input_) {
    hi = -1;
  }
}

void Dispatcher::on_tick() {
  uint64_t now = SimPlatform::instance().cycles();
  // Batches holding an instruction this cycle, sampled before any is popped.
  uint32_t valid_batches = 0;
  if (num_blocks_ != 1) {
    for (uint32_t i = 0; i < VX_CFG_ISSUE_WIDTH; ++i) {
      if (!Inputs.at(i).empty()) {
        valid_batches |= 1u << (i / block_size_);
      }
    }
  }

  // ops whose last packet left the iterator last cycle leave their queue now
  for (auto& held : held_input_) {
    if (held < 0)
      continue;
    auto& input = Inputs.at(held);
    if (!release_on_accept_) {
      // DISPATCH_NO_BUBBLE: the credit comes back registered
      ReleaseOut.send(input.peek(), VX_CFG_DISPATCH_NO_BUBBLE ? 1 : 0);
    }
    input.pop();
    held = -1;
  }

  // process inputs
  uint32_t block_sent = 0;
  for (uint32_t b = 0; b < block_size_; ++b) {
    uint32_t i = batch_idx_ * block_size_ + b;
    auto& input = Inputs.at(i);
    if (input.empty()) {
      ++block_sent;
      continue;
    }

    // input[batch_idx*block_size + b] aggregates onto output[b]; the op
    // leaves its slot queue only when the unit's input has room.
    auto& output = Outputs.at(b);
    if (output.full())
      continue;
    if (now < block_free_.at(b))
      continue;

    auto trace = input.peek();

    // check if trace should be split
    auto new_trace = trace;
    if (num_packets_ != 1) {
      auto block_pid = block_pids_.at(b);
      // check if current block has already been processed
      if (block_pid == -1) {
        ++block_sent;
        continue;
      }
      // A packet is sent when it has an active lane. A WGATHER writes masked
      // lanes too: every packet of a SIMD slice with an active lane is sent,
      // and an all-masked one carries the mask of the slice's last active
      // packet, which the ALU gathers from.
      const uint32_t L = num_lanes_;
      const uint32_t slice_pkts = std::max<uint32_t>(VX_CFG_SIMD_WIDTH / L, 1);
      const bool fill = wgather_fill_ && std::get_if<WgatherType>(&trace->op_type);
      auto has_lane = [&](uint32_t p) {
        for (uint32_t k = 0; k < L; ++k) {
          if (trace->tmask.test(p * L + k))
            return true;
        }
        return false;
      };
      auto last_live = [&](uint32_t p) { // last packet with an active lane in p's slice, or -1
        uint32_t base = (p / slice_pkts) * slice_pkts;
        for (int q = int(base + slice_pkts) - 1; q >= int(base); --q) {
          if (has_lane(q))
            return q;
        }
        return -1;
      };
      auto sent = [&](uint32_t p) { return has_lane(p) || (fill && last_live(p) >= 0); };
      // Compute the total number of packets we'll emit on the first call
      // for this trace (block_pid==0). Commit uses num_pkts to defer the
      // scoreboard release until every packet's writeback has applied --
      // without it, an eop packet that completes ahead of its peers (cache
      // responses arrive out of order) would release the destination while
      // some lanes are still stale.
      if (block_pid == 0) {
        uint32_t n_pkts = 0;
        for (uint32_t p = 0; p < num_packets_; ++p) {
          n_pkts += sent(p);
        }
        trace->num_pkts = n_pkts == 0 ? 1 : n_pkts;
      }
      // calculate current packet start and end
      int start(-1), end(-1);
      for (uint32_t p = block_pid; p < num_packets_; ++p) {
        if (!sent(p))
          continue;
        if (start == -1)
          start = p;
        end = p;
      }
      if (start == -1) { // no active lane: one empty packet
        start = end = 0;
      }

      // issue partial trace
      if (start != end) {
        auto trace_alloc = core_->trace_pool().allocate(1);
        new_trace = new (trace_alloc) instr_trace_t(*trace);
        block_pids_.at(b) = start + 1;
      } else {
        block_pids_.at(b) = -1; // mark block as processed
        // With DISPATCH_NO_BUBBLE the iterator's output register holds the
        // op's header too, and whether a take is the op's last is known from
        // the take before: an op of several packets leaves as its last packet
        // enters the register, its credit coming back registered. A
        // single-packet op, as every op without it, waits a cycle.
        bool single = (block_pid == 0);
        if (iter_out_reg_ && (!VX_CFG_DISPATCH_NO_BUBBLE || single)) {
          // The iterator's output register holds the last packet a cycle
          // more: the op leaves its slot queue then, and the register is
          // cleared as it does, so the next op's first packet comes a cycle
          // after that.
          block_free_.at(b) = now + 2;
          held_input_.at(b) = i;
        } else {
          input.pop();
          if (!release_on_accept_) {
            // the credit comes back registered as the last packet leaves the
            // iterator's output register
            ReleaseOut.send(trace, iter_out_reg_ ? 1 : 0);
          }
        }
        ++block_sent;
      }
      int src_pkt = start;
      if (fill && !has_lane(start)) {
        src_pkt = last_live(start);
      }
      ThreadMask tmask(VX_CFG_NUM_THREADS);
      for (int j = src_pkt * L, n = j + L; j < n; ++j) {
        tmask[j] = trace->tmask[j];
      }
      new_trace->tmask = tmask;
      new_trace->pid = start;
      new_trace->sop = trace->sop && (0 == block_pid);
      new_trace->eop = trace->eop && (start == end);
    } else {
      // issue the trace
      input.pop();
      if (!release_on_accept_) {
        ReleaseOut.send(trace, 0);
      }
      ++block_sent;
    }
    DT(3, this->name() << "-pipeline dispatch: " << *new_trace);
    // A registered iterator presents each packet a cycle after it takes it.
    output.send(new_trace, out_delay_ + (iter_out_reg_ ? 1 : 0));
  }

  // advance to next batch once all blocks in the current batch have been processed
  if (block_sent == block_size_) {
    // Round-robin grant from the last granted batch, so no issue slice is
    // favored. With none, the grant stays.
    if (valid_batches != 0) {
      uint32_t n = num_blocks_;
      uint32_t from = batch_idx_;
      uint32_t rot = ((valid_batches >> (from + 1)) | (valid_batches << (n - 1 - from))) & ((1u << n) - 1);
      batch_idx_ = (from + 1 + __builtin_ctz(rot)) % n;
    }
    for (auto& bp : block_pids_) {
      bp = 0;
    }
  }
};

// An op held in a block's iterator, or a block mid-split.
bool Dispatcher::busy() const {
  for (auto held : held_input_) {
    if (held >= 0) {
      return true;
    }
  }
  for (auto bp : block_pids_) {
    if (bp != 0) {
      return true;
    }
  }
  return false;
}
