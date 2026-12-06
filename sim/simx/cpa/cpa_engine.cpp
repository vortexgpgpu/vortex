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

#include "cpa_engine.h"
#include "debug.h"
#include "mem_block_pool.h"
#include "stack_interleave.h"
#include <assert.h>
#include <cstring>

using namespace vortex;

static_assert(VX_CFG_LMEM_ENABLED, "the copy engine writes shared memory: it requires LMEM");
static_assert((CpaEngine::kGroups & (CpaEngine::kGroups - 1)) == 0, "CPA_NUM_GROUPS must be a power of two");

CpaEngine::CpaEngine(const std::string &name, uint32_t tag_base)
    : name_(name)
    , tag_base_(tag_base)
    , pending_(VX_CFG_CPA_PENDING_SIZE)
    , warps_(VX_CFG_NUM_WARPS) {}

void CpaEngine::reset() {
  queue_.clear();
  pending_.clear();
  landed_.clear();
  for (auto &w : warps_) {
    w = warp_t{};
  }
}

bool CpaEngine::busy() const {
  return !queue_.empty() || !pending_.empty();
}

uint32_t CpaEngine::in_flight(const warp_t &w) const {
  return (w.open - w.oldest) & (kGroups - 1);
}

// The oldest committed group moves on past every committed group that has
// landed.
void CpaEngine::advance_oldest(warp_t &w) {
  while (w.oldest != w.open && w.beats.at(w.oldest) == 0) {
    w.oldest = (w.oldest + 1) & (kGroups - 1);
  }
}

bool CpaEngine::can_admit(const instr_trace_t *trace) const {
  auto type = std::get<CpaType>(trace->op_type);
  auto &w = warps_.at(trace->wid);
  switch (type) {
  case CpaType::COPY:
    return queue_.size() < VX_CFG_CPA_QUEUE_SIZE;
  case CpaType::COMMIT:
    // the next group's counter must be free: at most kGroups - 1 committed
    // groups in flight
    return !trace->eop || in_flight(w) < (kGroups - 1);
  case CpaType::WAIT: {
    // the last packet holds the block's input until its groups have landed
    auto args = std::get<IntrCpaArgs>(trace->instr_ptr->get_args());
    return !trace->eop || in_flight(w) <= args.groups;
  }
  default:
    std::abort();
  }
}

void CpaEngine::admit(instr_trace_t *trace) {
  auto type = std::get<CpaType>(trace->op_type);
  auto args = std::get<IntrCpaArgs>(trace->instr_ptr->get_args());
  auto &w = warps_.at(trace->wid);
  switch (type) {
  case CpaType::COPY: {
    uint32_t size = 1u << args.size_log2;
    uint32_t wpl = (size + kWordSize - 1) / kWordSize;
    uint32_t wsize = std::min(size, kWordSize);
    copy_t c;
    c.wid = trace->wid;
    c.cid = trace->cid;
    c.uuid = trace->uuid;
    c.gid = w.open;
    c.next = 0;
    c.beats = 0;
    // the packet's threads, in lane order
    uint32_t t0 = trace->pid * kLanes;
    if (t0 >= VX_CFG_NUM_THREADS) {
      t0 = 0;
    }
    c.words.resize(kLanes * wpl);
    for (uint32_t k = 0; k < kLanes; ++k) {
      uint32_t t = t0 + k;
      if (t >= VX_CFG_NUM_THREADS || !trace->tmask.test(t))
        continue;
      uint64_t src = Word(trace->src_data[0][t].u);
      uint64_t dst = Word(trace->src_data[1][t].u);
      bool src_ok = (src % size) == 0 && get_addr_type(src) == AddrType::Global && !StackInterleave::contains(src);
      bool dst_ok = (dst % size) == 0 && get_addr_type(dst) == AddrType::Shared && get_addr_type(dst + size - 1) == AddrType::Shared;
      if (!src_ok) {
        w.faults |= kFaultSrc;
      }
      if (!dst_ok) {
        w.faults |= kFaultDst;
      }
      if (!src_ok || !dst_ok)
        continue;
      for (uint32_t i = 0; i < wpl; ++i) {
        auto &e = c.words.at(k * wpl + i);
        e.src = src + i * kWordSize;
        e.dst = dst + i * kWordSize;
        e.tid = t;
        e.size = wsize;
      }
    }
    // the beats with an active lane count against the open group
    for (uint32_t j = 0; j < wpl; ++j) {
      for (uint32_t k = 0; k < kLanes; ++k) {
        if (c.words.at(j * kLanes + k).size != 0) {
          ++c.beats;
          break;
        }
      }
    }
    w.beats.at(c.gid) += c.beats;
    DT(3, name_ << " cpa-admit: wid=" << c.wid << ", gid=" << c.gid << ", beats=" << c.beats << " (#" << c.uuid << ")");
    queue_.push_back(std::move(c));
    return;
  }
  case CpaType::COMMIT:
    if (trace->eop) {
      w.open = (w.open + 1) & (kGroups - 1);
      assert(w.beats.at(w.open) == 0);
      this->advance_oldest(w);
      DT(3, name_ << " cpa-commit: wid=" << trace->wid << ", open=" << w.open << ", oldest=" << w.oldest);
    }
    return;
  case CpaType::WAIT:
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      trace->dst_data.at(t).u64 = w.faults;
    }
    if (trace->eop) {
      DT(3, name_ << " cpa-wait: wid=" << trace->wid << ", n=" << args.groups << ", faults=" << w.faults);
      w.faults = 0;
    }
    return;
  default:
    std::abort();
  }
}

void CpaEngine::beat_done(uint32_t wid, uint32_t gid) {
  auto &w = warps_.at(wid);
  assert(w.beats.at(gid) != 0);
  --w.beats.at(gid);
  this->advance_oldest(w);
}

bool CpaEngine::beat_ready() {
  // a beat with no active lane is done at once
  while (!queue_.empty()) {
    auto &c = queue_.front();
    uint32_t nbeats = c.words.size() / kLanes;
    while (c.next < nbeats) {
      bool any = false;
      for (uint32_t k = 0; k < kLanes; ++k) {
        any |= (c.words.at(c.next * kLanes + k).size != 0);
      }
      if (any)
        break;
      ++c.next;
    }
    if (c.next < nbeats)
      break;
    queue_.pop_front();
  }
  return !queue_.empty() && !pending_.full();
}

void CpaEngine::issue_beat(LsuReq &req) {
  auto &c = queue_.front();
  beat_t b;
  b.wid = c.wid;
  b.cid = c.cid;
  b.uuid = c.uuid;
  b.gid = c.gid;
  b.lanes.assign(c.words.begin() + c.next * kLanes, c.words.begin() + (c.next + 1) * kLanes);
  b.data.resize(kLanes);
  b.remain = 0;
  req = LsuReq(kLanes);
  req.op = MemOp::LD;
  req.wid = c.wid;
  req.cid = c.cid;
  req.uuid = c.uuid;
  for (uint32_t k = 0; k < kLanes; ++k) {
    auto &e = b.lanes.at(k);
    if (e.size == 0)
      continue;
    ++b.remain;
    req.mask.set(k);
    req.addrs.at(k) = e.src;
    req.tids.at(k) = e.tid;
  }
  uint32_t idx = pending_.allocate(std::move(b));
  req.tag = tag_base_ | idx;
  DT(3, name_ << " cpa-beat: wid=" << c.wid << ", beat=" << c.next << ", " << req);
  ++c.next;
  if (c.next == c.words.size() / kLanes) {
    queue_.pop_front();
  }
}

void CpaEngine::response(const LsuRsp &rsp) {
  uint32_t idx = uint32_t(rsp.tag & ~tag_base_);
  auto &b = pending_.at(idx);
  for (uint32_t k = 0; k < rsp.mask.size(); ++k) {
    if (!rsp.mask.test(k))
      continue;
    b.data.at(k) = rsp.data.at(k);
  }
  assert(b.remain >= rsp.mask.count());
  b.remain -= rsp.mask.count();
  if (b.remain == 0) {
    landed_.push_back(idx);
  }
}

bool CpaEngine::next_fill(LsuReq &req) const {
  if (landed_.empty())
    return false;
  auto &b = pending_.at(landed_.front());
  req = LsuReq(kLanes);
  req.op = MemOp::ST;
  req.wid = b.wid;
  req.cid = b.cid;
  req.uuid = b.uuid;
  for (uint32_t k = 0; k < kLanes; ++k) {
    auto &e = b.lanes.at(k);
    if (e.size == 0)
      continue;
    uint32_t src_off = e.src & (VX_CFG_MEM_BLOCK_SIZE - 1);
    uint32_t dst_off = e.dst & (VX_CFG_MEM_BLOCK_SIZE - 1);
    auto block = make_mem_block();
    std::memset(block->data(), 0, block->size());
    std::memcpy(block->data() + dst_off, b.data.at(k)->data() + src_off, e.size);
    req.mask.set(k);
    req.addrs.at(k) = e.dst;
    req.data.at(k) = block;
    req.byteen.at(k) = ((1ull << e.size) - 1) << dst_off;
    req.tids.at(k) = e.tid;
  }
  return true;
}

void CpaEngine::fill_sent() {
  uint32_t idx = landed_.front();
  landed_.pop_front();
  auto &b = pending_.at(idx);
  uint32_t wid = b.wid;
  uint32_t gid = b.gid;
  pending_.release(idx);
  this->beat_done(wid, gid);
}
