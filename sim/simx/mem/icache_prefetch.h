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

// Mirrors: VX_icache_prefetch

#pragma once

#include "types.h"

namespace vortex {

// Next-line prefetch for the instruction cache, on its memory side. A read
// miss prefetches the next `degree` lines of its 4 KB page into a buffer of
// 2 x degree lines; a later miss on a buffered line is answered from the
// buffer and moves the stream on to `degree` lines past it.
//
// The cache's misses pass through ReqIn/ReqOut, and the prefetches share
// ReqOut in the cycles no miss takes it, marked by kTagBit with their buffer
// entry below it. IcachePrefetchSplit hands the memory's responses back:
// the misses' to the cache, the prefetches' to PfRspIn. The buffer's own
// responses reach the cache on RspOut. Create it after the cache and before
// the arbiter its port feeds.
class IcachePrefetch : public SimObject<IcachePrefetch> {
public:
  // marks a prefetch's tag; the cache's miss tags stay below it
  static constexpr uint32_t kTagBit = 1u << 16;

  // the cache's misses in; the misses and the prefetches on to memory
  SimPortIn<MemReq> ReqIn;
  SimPortOut<MemReq> ReqOut;
  // the misses the buffer answers
  SimPortOut<MemRsp> RspOut;
  // the prefetched lines, from IcachePrefetchSplit
  SimPortIn<MemRsp> PfRspIn;

  struct PerfStats {
    uint64_t prefetches = 0; // lines requested
    uint64_t hits = 0;       // misses answered from the buffer
  };

  IcachePrefetch(const SimContext &ctx, const char *name, uint32_t degree, uint32_t line_size);

  // Drop the buffered lines: the cache they shadow was flushed.
  void invalidate();

  const PerfStats &perf_stats() const { return perf_stats_; }

protected:
  void on_reset();
  void on_tick();
  bool busy() const;

private:
  struct entry_t {
    bool valid = false;
    bool ready = false; // the line has arrived
    bool pend = false;  // a miss waits for it
    bool drop = false;  // flushed while in flight
    uint64_t line = 0;
    uint64_t tag = 0; // the waiting miss
    uint32_t hart_id = 0;
    uint64_t uuid = 0;
    std::shared_ptr<mem_block_t> data;
  };

  struct state_t {
    std::vector<entry_t> entries;
    bool gen_valid = false; // lines left to prefetch
    uint64_t gen_next = 0;
    uint64_t gen_last = 0;
    uint32_t gen_hart_id = 0;
    bool pf_valid = false; // the staged prefetch
    uint64_t pf_line = 0;
    uint32_t pf_idx = 0;
    uint32_t pf_hart_id = 0;
    bool rsp_valid = false; // the response register
    uint32_t rsp_idx = 0;
    uint32_t alloc_ptr = 0; // the replacement order
  };

  void restart(state_t &next, uint64_t line, uint32_t hart_id) const;
  int32_t find(uint64_t line, bool claimable) const;

  uint32_t degree_;
  uint32_t line_size_;
  uint32_t page_lines_;
  state_t cur_;
  PerfStats perf_stats_;

  friend class SimObject<IcachePrefetch>;
};

// Splits the memory's responses on the prefetcher's shared port: a
// prefetch's goes to the prefetcher, any other to the cache, in the cycle it
// arrives. Create it before the cache.
class IcachePrefetchSplit : public SimObject<IcachePrefetchSplit> {
public:
  SimPortIn<MemRsp> RspIn;
  SimPortOut<MemRsp> RspOut;
  SimPortOut<MemRsp> PfRspOut;

  IcachePrefetchSplit(const SimContext &ctx, const char *name);

protected:
  void on_reset() {}
  void on_tick();

  friend class SimObject<IcachePrefetchSplit>;
};

} // namespace vortex
