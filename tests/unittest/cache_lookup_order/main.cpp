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

// A request that will hit gives its MSHR slot back at its lookup, and SimX
// decides that at admission, from the bank state and the mirrors of the
// requests ahead of it in the pipe. A request ahead of it to the same sector
// can still take an MSHR entry at its exit, after that admission: the request
// behind must then not complete as a hit at its own exit, ahead of the chain.
//
// On a write-back cache with lazy fetch, a store that misses allocates its
// sector without a fill and leaves it partial. A load to another word of that
// sector misses and refetches the sector. A store to the load's word follows
// the load some cycles behind, at every gap across the pipe, and the sector is
// resident (partial) when that store enters. Memory returns the refetch only
// once both have left the pipe. The load is older: it must read memory's word,
// not the younger store's. A load issued after both reads the younger store's
// word, and the first store's word is kept.

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <string>

#include <VX_types.h>
#include "mem/cache.h"
#include "mem_block_pool.h"
#include "simobject.h"

using namespace vortex;

namespace {

constexpr uint32_t SECTOR_SIZE = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint32_t LINE_SIZE = SECTOR_SIZE;
constexpr uint32_t NUM_WAYS = 4;
constexpr uint32_t NUM_SETS = 64;
constexpr uint32_t CACHE_SIZE = LINE_SIZE * NUM_WAYS * NUM_SETS;
constexpr uint32_t WORD_SIZE = 4;
constexpr uint32_t MSHR_SIZE = 8;
constexpr uint32_t LATENCY = 8;
constexpr uint64_t BASE = 0x10000000;

constexpr uint8_t MEM_BYTE = 0xaa;     // memory's copy of every byte
constexpr uint8_t FIRST_BYTE = 0x11;   // the store that allocates the sector, word 0
constexpr uint8_t SECOND_BYTE = 0x22;  // the store behind the load, word 1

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
  std::deque<MemReq> to_send;
  std::map<uint32_t, MemRsp> rsps;

  static Cache::Config config() {
    Cache::Config c{};
    c.size         = CACHE_SIZE;
    c.L            = uint8_t(log2_of(LINE_SIZE));
    c.S            = uint8_t(log2_of(SECTOR_SIZE));
    c.W            = uint8_t(log2_of(WORD_SIZE));
    c.num_ways     = NUM_WAYS;
    c.B            = 0;
    c.addr_width   = 32;
    c.num_inputs   = 1;
    c.mem_ports    = 1;
    c.write_back   = true;
    c.write_reponse = true;
    c.mshr_size    = MSHR_SIZE;
    c.latency      = LATENCY;
    c.repl_policy  = Cache::FIFO;
    c.is_llc       = true;
    c.lazy_fetch   = true;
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
      // full() would register the caller as a waiter; the bench runs outside any unit
      if (!to_send.empty() && core->req_out.size() < core->req_out.capacity()) {
        core->req_out.send(to_send.front());
        to_send.pop_front();
      }
      SimPlatform::instance().tick();
      while (!core->rsp_in.empty()) {
        auto rsp = core->rsp_in.pop();
        rsps.emplace(rsp.tag, rsp);
      }
    }
  }

  void read(uint64_t addr, uint32_t word, uint32_t tag) {
    to_send.push_back(MemReq(MemOp::LD, addr, nullptr, word_byteen(word), tag));
  }

  void write(uint64_t addr, uint32_t word, uint8_t value, uint32_t tag) {
    auto data = make_mem_block();
    data->fill(0);
    for (uint32_t b = 0; b < WORD_SIZE; ++b) {
      (*data)[word * WORD_SIZE + b] = value;
    }
    to_send.push_back(MemReq(MemOp::ST, addr, data, word_byteen(word), tag));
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

uint8_t word_byte(const MemRsp &rsp, uint32_t word) {
  return rsp.data ? (*rsp.data)[word * WORD_SIZE] : 0;
}

uint32_t next_tag = 1;
uint32_t next_line = 0;

std::string hex(uint8_t v) {
  const char *digits = "0123456789abcdef";
  return std::string("0x") + digits[v >> 4] + digits[v & 15];
}

void run_case(Bench &b, uint32_t gap) {
  const std::string what = "store " + std::to_string(gap) + " cycles behind the load";
  const uint64_t line = BASE + uint64_t(next_line++) * LINE_SIZE;

  // allocate the sector partial: word 0 written, no fill
  const uint32_t first = next_tag++;
  b.write(line, 0, FIRST_BYTE, first);
  b.wait_rsp(first, what + ", allocating store");
  b.tick(LATENCY + 4);
  if (!b.mem->held[line].empty()) {
    fail(what + ": the allocating store fetched the sector; the case needs lazy fetch");
  }

  const uint32_t load = next_tag++;
  const uint32_t store = next_tag++;
  b.read(line, 1, load);
  b.tick(gap);
  b.write(line, 1, SECOND_BYTE, store);
  // both leave the pipe before memory answers the refetch
  for (uint32_t i = 0; i < 100 && b.mem->held[line].empty(); ++i) {
    b.tick();
  }
  b.tick(LATENCY + 4);
  if (!b.mem->release(line)) {
    fail(what + ": the load did not refetch the sector");
  }
  const MemRsp &load_rsp = b.wait_rsp(load, what + ", load");
  if (word_byte(load_rsp, 1) != MEM_BYTE) {
    fail(what + ": the load read " + hex(word_byte(load_rsp, 1)) + ", memory holds " + hex(MEM_BYTE) +
         "; the younger store completed ahead of it");
  }
  b.wait_rsp(store, what + ", store");

  const uint32_t after = next_tag++;
  b.read(line, 1, after);
  const MemRsp &after_rsp = b.wait_rsp(after, what + ", later load");
  if (word_byte(after_rsp, 1) != SECOND_BYTE || word_byte(after_rsp, 0) != FIRST_BYTE) {
    fail(what + ": a later load read words " + hex(word_byte(after_rsp, 0)) + " " + hex(word_byte(after_rsp, 1)) +
         ", expected " + hex(FIRST_BYTE) + " " + hex(SECOND_BYTE));
  }
  b.tick(16);
}

} // namespace

int main() {
  Bench b;
  SimPlatform::instance().reset();
  b.tick(8);
  for (uint32_t gap = 0; gap <= LATENCY + 2; ++gap) {
    run_case(b, gap);
  }
  std::cout << "PASSED: a load reads memory's word ahead of a younger store to its sector, at every gap" << std::endl;
  return 0;
}
