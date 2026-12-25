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

#include "types.h"
#include "memory.h"

namespace vortex {

class Cache : public SimObject<Cache> {
public:
	enum ReplPolicy : uint8_t {
		RANDOM = 0,
		FIFO   = 1,
		PLRU   = 2
	};

	struct Config {
		bool    bypass;         // cache bypass
		uint32_t size;          // cache size in bytes
		uint8_t L;              // log2 line size
		uint8_t S;              // log2 sector size (fill/eviction/mem granule); = L => 1 sector/line
		uint8_t W;              // log2 word size
		uint16_t num_ways;      // associativity, any count
		uint8_t B;              // log2 number of banks
		uint8_t addr_width;     // word address bits
		uint16_t num_inputs;    // number of inputs
		uint8_t mem_ports;      // memory ports
		bool    write_back;     // is write-back
		bool    write_reponse;  // enable write response
		uint16_t mshr_size;     // MSHR buffer size
		uint16_t latency;       // pipeline latency
		uint8_t repl_policy;    // replacement policy (ReplPolicy)
		bool    is_llc;					// is last-level cache
		bool    nc_enable = false;   // non-cacheable bypass layer in front of the cache
		bool    bank_hash = false;	// hashed bank select
		bool    shared_llc = false;	// the LLC serves every memory client alone
		bool    lazy_fetch = false;	// write miss allocates without a fill (write-back LLC only)
		bool    core_out_buf = false; // registered core-response port
		uint8_t read_merge = 0;	// merge same-word reads within groups of this many adjacent ports (0: off)
		bool    write_around = false; // a no-allocate write miss goes to memory (write-back only)
    uint32_t mrsq_size = 0;       // memory responses enter through a response queue
    bool mem_rsp_slice = false;   // a registered boundary ahead of the memory-response port stands for that queue's register
    bool next_is_poc = true;      // the next level is the point of coherence: an acquire alone stops here
    bool merge_line = false;      // read merging takes any read of the same line, each merged port keeping its own tag and word
    bool core_req_skid = false;   // banks behind a combinational request crossbar take requests through a skid register
    bool set_hash = false;        // hashed set index
    bool port_stages = true;       // a request stage at the ports over more than four, and with read merging a response stage over more than two
    uint32_t crsq_size = 0;
    uint32_t mreq_size = 0;
    uint32_t slice_granule = 0;
    bool model_rsp_omega = false; // model contention inside the bank response network
  };

  struct PerfStats {
    uint64_t reads = 0;
    uint64_t writes = 0;
    uint64_t read_misses = 0;
    uint64_t write_misses = 0;
    uint64_t evictions = 0;
    uint64_t bank_stalls = 0;
    uint64_t mshr_stalls = 0;
    uint64_t mem_latency = 0;

    PerfStats &operator+=(const PerfStats &rhs) {
      this->reads += rhs.reads;
      this->writes += rhs.writes;
      this->read_misses += rhs.read_misses;
      this->write_misses += rhs.write_misses;
      this->evictions += rhs.evictions;
      this->bank_stalls += rhs.bank_stalls;
      this->mshr_stalls += rhs.mshr_stalls;
      this->mem_latency += rhs.mem_latency;
      return *this;
    }
  };

  // The ports of the units inside that carry each interface.
  std::vector<SimPortIn<MemReq> *> core_req_in;
  std::vector<SimPortOut<MemRsp> *> core_rsp_out;
  std::vector<SimPortOut<MemReq> *> mem_req_out;
  std::vector<SimPortIn<MemRsp> *> mem_rsp_in;

  Cache(const SimContext &ctx, const char *name, const Config &config);
  ~Cache();

  PerfStats perf_stats() const;

  // Flush API: arm a walk that emits dirty lines via mem_req_out, then drops
  // every line. flush_done() returns true once the walk completes; the caller
  // is expected to tick the simulator until then. On a device-scope flush
  // (fence_op without VX_FENCE_SYS) the shared last-level cache, the point of
  // coherence, skips the walk and keeps its lines.
  void flush_begin(uint32_t fence_op = VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
  bool flush_done() const;

  // Drop every line (a read-only, virtually tagged cache on an
  // address-space change). Called between launches.
  void invalidate();

  // A port takes requests into a request stage, where a later request on
  // another port can reach the bank first.
  bool staged() const;
  // Called for each request that leaves a port for a bank (when the bank takes
  // it) or the uncached path: the port, the requester's tag and whether it is
  // a plain store.
  using LeaveHook = std::function<void(uint32_t port, uint32_t tag, bool store)>;
  void set_leave_hook(LeaveHook hook);

protected:
	void on_reset();
	void on_tick();
	bool busy() const;

private:
	class Impl;
	Impl* impl_;

	friend class SimObject<Cache>;
};

}