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

#include "icache_prefetch.h"
#include "debug.h"

using namespace vortex;

namespace {
constexpr uint32_t kPageSize = 4096;
}

IcachePrefetch::IcachePrefetch(const SimContext &ctx, const char *name, uint32_t degree, uint32_t line_size)
    : SimObject<IcachePrefetch>(ctx, name)
    , ReqIn(this, 1)
    , ReqOut(this)
    , RspOut(this)
    , PfRspIn(this, 2)
    , degree_(degree)
    , line_size_(line_size)
    , page_lines_(kPageSize / line_size) {
  VX_ASSERT(degree != 0 && degree < page_lines_, "invalid prefetch degree " << degree);
  cur_.entries.resize(2 * degree);
}

void IcachePrefetch::on_reset() {
  cur_ = state_t();
  cur_.entries.resize(2 * degree_);
  perf_stats_ = PerfStats();
}

bool IcachePrefetch::busy() const {
  if (cur_.rsp_valid || cur_.gen_valid) {
    return true;
  }
  for (auto &e : cur_.entries) {
    if (e.valid && e.ready && e.pend) {
      return true;
    }
  }
  return false;
}

void IcachePrefetch::invalidate() {
  for (auto &e : cur_.entries) {
    if (!e.valid || e.pend) {
      continue;
    }
    if (e.ready) {
      e = entry_t();
    } else {
      e.drop = true;
    }
  }
  cur_.gen_valid = false;
}

// The entry holding `line`; a claimable one has no miss waiting on it yet.
int32_t IcachePrefetch::find(uint64_t line, bool claimable) const {
  for (uint32_t i = 0; i < cur_.entries.size(); ++i) {
    auto &e = cur_.entries.at(i);
    if (e.valid && !e.drop && e.line == line && !(claimable && e.pend)) {
      return int32_t(i);
    }
  }
  return -1;
}

// The stream goes on with the `degree` lines after `line`, within its page.
void IcachePrefetch::restart(state_t &next, uint64_t line, uint32_t hart_id) const {
  uint64_t page_last = line | (page_lines_ - 1);
  next.gen_valid = (line != page_last);
  next.gen_next = line + 1;
  next.gen_last = std::min<uint64_t>(line + degree_, page_last);
  next.gen_hart_id = hart_id;
}

void IcachePrefetch::on_tick() {
  // Every decision reads the state registered at the start of the cycle and
  // writes the next one, as the registers do.
  state_t next = cur_;

  // The response register holds an entry for one cycle, the cycle the cache
  // takes it; the entry is free after it.
  if (cur_.rsp_valid) {
    next.entries.at(cur_.rsp_idx) = entry_t();
    next.rsp_valid = false;
  }

  // The next response: a ready line a miss waits for. The cache sits ahead
  // in the tick order, so the register's output reaches it a cycle on.
  for (uint32_t i = 0; i < cur_.entries.size(); ++i) {
    auto &e = cur_.entries.at(i);
    if (e.valid && e.ready && e.pend && !(cur_.rsp_valid && cur_.rsp_idx == i)) {
      if (!RspOut.full()) {
        MemRsp rsp(e.tag, e.hart_id, e.uuid, e.data);
        RspOut.send(rsp, 1);
        DT(3, this->name() << " hit-rsp: line=0x" << std::hex << e.line << std::dec << ", " << rsp);
        next.rsp_valid = true;
        next.rsp_idx = i;
      }
      break;
    }
  }

  // a prefetched line arrives
  if (!PfRspIn.empty()) {
    auto rsp = PfRspIn.pop();
    auto &e = next.entries.at(rsp.tag & (kTagBit - 1));
    VX_ASSERT(e.valid && !e.ready, "prefetch fill without its entry");
    if (e.drop) {
      e = entry_t();
    } else {
      e.ready = true;
      e.data = rsp.data;
    }
  }

  // a miss: answered by the buffer, or sent on; either restarts the stream
  bool restart = false;
  int32_t hit = -1;
  bool miss_sent = false;
  bool miss_read = false;
  uint64_t miss_line = 0;
  if (!ReqIn.empty()) {
    auto &req = ReqIn.peek();
    uint64_t line = req.addr / line_size_;
    miss_read = !req.is_write();
    miss_line = line;
    hit = req.is_write() ? -1 : this->find(line, true);
    if (hit >= 0) {
      auto &e = next.entries.at(hit);
      e.pend = true;
      e.tag = req.tag;
      e.hart_id = req.hart_id;
      e.uuid = req.uuid;
      ++perf_stats_.hits;
      DT(3, this->name() << " hit: " << req);
      this->restart(next, line, req.hart_id);
      restart = true;
      ReqIn.pop();
    } else if (!ReqOut.full()) {
      if (!req.is_write()) {
        this->restart(next, line, req.hart_id);
        restart = true;
      }
      VX_ASSERT(req.tag < kTagBit, "icache miss tag over the prefetch mark");
      ReqOut.send(ReqIn.pop(), 0);
      miss_sent = true;
    }
  }

  // the staged prefetch leaves in a cycle no miss takes the port
  bool pf_fire = false;
  if (cur_.pf_valid && !miss_sent && !ReqOut.full()) {
    MemReq pf;
    pf.op = MemOp::LD;
    pf.addr = cur_.pf_line * line_size_;
    pf.tag = kTagBit | cur_.pf_idx;
    pf.hart_id = cur_.pf_hart_id;
    ReqOut.send(pf, 0);
    DT(3, this->name() << " prefetch: " << pf);
    ++perf_stats_.prefetches;
    next.pf_valid = false;
    pf_fire = true;
  }

  // the next line of the stream, unless the buffer has it or a waiting miss
  // fetches it; it takes its entry as it is staged
  if (cur_.gen_valid) {
    uint64_t line = cur_.gen_next;
    bool dup = (this->find(line, false) >= 0) || (miss_read && miss_line == line);
    bool advance = dup;
    if (!dup && (!cur_.pf_valid || pf_fire)) {
      int32_t victim = -1;
      for (uint32_t i = 0; i < cur_.entries.size(); ++i) {
        if (!cur_.entries.at(i).valid) {
          victim = int32_t(i);
          break;
        }
      }
      if (victim < 0) {
        auto &e = cur_.entries.at(cur_.alloc_ptr);
        if (e.ready && !e.pend && hit != int32_t(cur_.alloc_ptr)) {
          victim = int32_t(cur_.alloc_ptr);
        }
      }
      if (victim >= 0) {
        auto &e = next.entries.at(victim);
        e = entry_t();
        e.valid = true;
        e.line = line;
        next.pf_valid = true;
        next.pf_line = line;
        next.pf_idx = uint32_t(victim);
        next.pf_hart_id = cur_.gen_hart_id;
        next.alloc_ptr = (cur_.alloc_ptr + 1) % cur_.entries.size();
        advance = true;
      }
    }
    // a restart this cycle wins over the advance
    if (advance && !restart) {
      next.gen_next = line + 1;
      next.gen_valid = (line + 1 <= cur_.gen_last);
    }
  }

  cur_ = std::move(next);
}

IcachePrefetchSplit::IcachePrefetchSplit(const SimContext &ctx, const char *name)
    : SimObject<IcachePrefetchSplit>(ctx, name)
    , RspIn(this)
    , RspOut(this)
    , PfRspOut(this) {}

void IcachePrefetchSplit::on_tick() {
  if (RspIn.empty()) {
    return;
  }
  auto &rsp = RspIn.peek();
  bool is_pf = (rsp.tag & IcachePrefetch::kTagBit) != 0;
  auto &out = is_pf ? PfRspOut : RspOut;
  if (out.full()) {
    return;
  }
  out.send(RspIn.pop(), 0);
}
