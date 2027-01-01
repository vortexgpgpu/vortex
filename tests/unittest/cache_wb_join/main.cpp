// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The write-back push bound in the functional kernel. A store that joins a
// pending fill's chain at bank admission counts in the bound from its pipe
// exit, and its replay releases it. The functional kernel makes the pipe one
// cycle deep whatever the cache's latency, so the count must fall due at that
// exit: a replay that follows a fast fill releases the store long before
// `latency` cycles have passed, and the bound asserts if the count comes later.
//
// A write-back last-level cache with a pipe latency of 10: a load misses and
// its fill goes out; a store to the same sector joins the load's chain while
// the fill is pending; memory answers the fill 0 to `LATENCY` cycles after the
// store enters. Loads that hit another line keep the bank busy every cycle
// meanwhile, as a running kernel does: the bound's history advances only on the
// bank's ticks, and an idle bank would fold the store's count and its release
// into one cycle. Both complete, with the store's word, and the bound holds.

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <string>

#include <VX_types.h>
#include "mem/cache.h"
#include "mem_block_pool.h"
#include "simobject.h"

using namespace vortex;

static_assert(kSimFunctional, "built with -DSIMX_FUNCTIONAL");

namespace {

constexpr uint32_t SECTOR_SIZE = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint32_t LINE_SIZE = SECTOR_SIZE;
constexpr uint32_t NUM_WAYS = 4;
constexpr uint32_t NUM_SETS = 64;
constexpr uint32_t WORD_SIZE = 4;
constexpr uint32_t LATENCY = 10;
constexpr uint64_t BASE = 0x20000000;
constexpr uint64_t HOT_LINE = 0x10000000; // resident: the busy traffic hits it
constexpr uint8_t MEM_BYTE = 0xaa;
constexpr uint8_t STORE_BYTE = 0x5c;

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAILED: " << message << std::endl;
  std::exit(1);
}

uint32_t log2_of(uint32_t x) {
  uint32_t n = 0;
  while ((1u << n) < x) {
    ++n;
  }
  return n;
}

uint64_t word_byteen(uint32_t word) {
  return ((uint64_t(1) << WORD_SIZE) - 1) << (word * WORD_SIZE);
}

class Core : public SimObject<Core> {
public:
  SimPortOut<MemReq> req_out{this};
  SimPortIn<MemRsp> rsp_in{this, 8};
  using SimObject<Core>::SimObject;
  void on_tick() {}
};

// Memory behind the cache: each read is answered when the test releases it.
class Memory : public SimObject<Memory> {
public:
  SimPortIn<MemReq> req_in{this, 8};
  SimPortOut<MemRsp> rsp_out{this};
  std::map<uint64_t, std::deque<MemRsp>> held;
  using SimObject<Memory>::SimObject;

  bool release(uint64_t addr) {
    auto it = held.find(addr);
    if (it == held.end() || it->second.empty()) {
      return false;
    }
    rsp_out.send(it->second.front());
    it->second.pop_front();
    return true;
  }

  void on_tick() {
    while (!req_in.empty()) {
      MemReq req = req_in.pop();
      if (req.is_write()) {
        continue;
      }
      auto data = make_mem_block();
      data->fill(MEM_BYTE);
      held[req.addr].push_back(MemRsp(req.tag, req.hart_id, req.uuid, data));
    }
  }
};

struct Bench {
  Cache::Ptr cache;
  Core::Ptr core = Core::Create("core");
  Memory::Ptr mem = Memory::Create("mem");
  std::map<uint32_t, MemRsp> rsps;

  static Cache::Config config() {
    Cache::Config c{};
    c.size          = LINE_SIZE * NUM_WAYS * NUM_SETS;
    c.L             = uint8_t(log2_of(LINE_SIZE));
    c.S             = uint8_t(log2_of(SECTOR_SIZE));
    c.W             = uint8_t(log2_of(WORD_SIZE));
    c.num_ways      = NUM_WAYS;
    c.B             = 0;
    c.addr_width    = 32;
    c.num_inputs    = 1;
    c.mem_ports     = 1;
    c.write_back    = true;
    c.write_reponse = true;
    c.mshr_size     = 8;
    c.latency       = LATENCY;
    c.repl_policy   = Cache::FIFO;
    c.is_llc        = true;
    return c;
  }

  Bench() : cache(Cache::Create("llc", config())) {
    core->req_out.bind(cache->core_req_in.at(0));
    cache->core_rsp_out.at(0)->bind(&core->rsp_in);
    cache->mem_req_out.at(0)->bind(&mem->req_in);
    mem->rsp_out.bind(cache->mem_rsp_in.at(0));
  }

  void tick(uint32_t cycles = 1) {
    for (uint32_t i = 0; i < cycles; ++i) {
      SimPlatform::instance().tick();
      while (!core->rsp_in.empty()) {
        auto rsp = core->rsp_in.pop();
        rsps.emplace(rsp.tag, rsp);
      }
    }
  }

  void read(uint64_t addr, uint32_t word, uint32_t tag) {
    core->req_out.send(MemReq(MemOp::LD, addr, nullptr, word_byteen(word), tag));
  }

  void write(uint64_t addr, uint32_t word, uint8_t value, uint32_t tag) {
    auto data = make_mem_block();
    data->fill(0);
    for (uint32_t b = 0; b < WORD_SIZE; ++b) {
      (*data)[word * WORD_SIZE + b] = value;
    }
    core->req_out.send(MemReq(MemOp::ST, addr, data, word_byteen(word), tag));
  }

  const MemRsp &wait_rsp(uint32_t tag, const std::string &what) {
    for (uint32_t i = 0; i < 400 && !rsps.count(tag); ++i) {
      tick();
    }
    if (!rsps.count(tag)) {
      fail(what + ": no response for tag " + std::to_string(tag));
    }
    return rsps.at(tag);
  }
};

uint32_t next_tag = 1;

void run_case(Bench &b, uint32_t line_index, uint32_t fill_delay) {
  const std::string what = "fill " + std::to_string(fill_delay) + " cycles after the store";
  const uint64_t line = BASE + uint64_t(line_index) * LINE_SIZE;

  const uint32_t load = next_tag++;
  const uint32_t store = next_tag++;
  b.read(line, 0, load);
  // the load has left the pipe and its fill is out
  for (uint32_t i = 0; i < 100 && b.mem->held[line].empty(); ++i) {
    b.tick();
  }
  if (b.mem->held[line].empty()) {
    fail(what + ": the load did not fetch its sector");
  }
  b.write(line, 1, STORE_BYTE, store);
  // one hit a cycle, past the store's count and the bound's history
  for (uint32_t i = 0; i <= 2 * LATENCY + 16; ++i) {
    b.tick();
    if (i == fill_delay && !b.mem->release(line)) {
      fail(what + ": no fill to answer");
    }
    b.read(HOT_LINE, 0, next_tag++);
  }
  const MemRsp &load_rsp = b.wait_rsp(load, what + ", load");
  if (!load_rsp.data || (*load_rsp.data)[0] != MEM_BYTE) {
    fail(what + ": the load did not read memory's word");
  }
  b.wait_rsp(store, what + ", store");
  if (!b.mem->held[line].empty()) {
    fail(what + ": the store fetched the sector again; it did not join the load's chain");
  }
  // past the bound's history, so every count and release folds into its base
  b.tick(LATENCY + 16);

  const uint32_t after = next_tag++;
  b.read(line, 1, after);
  const MemRsp &after_rsp = b.wait_rsp(after, what + ", later load");
  if (!after_rsp.data || (*after_rsp.data)[WORD_SIZE] != STORE_BYTE) {
    fail(what + ": a later load did not read the store's word");
  }
  b.tick(LATENCY + 16);
}

} // namespace

int main() {
  Bench b;
  SimPlatform::instance().reset();
  b.tick(8);
  const uint32_t warm = next_tag++;
  b.read(HOT_LINE, 0, warm);
  for (uint32_t i = 0; i < 100 && b.mem->held[HOT_LINE].empty(); ++i) {
    b.tick();
  }
  if (!b.mem->release(HOT_LINE)) {
    fail("the hot line did not fetch");
  }
  b.wait_rsp(warm, "the hot line's load");
  b.tick(LATENCY + 16);
  for (uint32_t delay = 0; delay <= LATENCY; ++delay) {
    run_case(b, delay, delay);
  }
  std::cout << "PASSED: a store that joins a pending fill's chain keeps the write-back bound at or above zero, "
               "for fills 0 to " << LATENCY << " cycles after it (functional kernel, latency " << LATENCY << ")"
            << std::endl;
  return 0;
}
