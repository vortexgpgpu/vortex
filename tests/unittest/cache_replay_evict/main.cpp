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

// A refetch of a partial sector in a lazy-fetch last-level cache can return
// while an older fill to the same set is still in the bank pipeline, and that
// fill evicts the refetched line. The refetch must then see the line evicted,
// as the hardware's tag lookup does, and retry it as a plain fill. Its chain
// must not replay into the absent sector, and no request may take an MSHR slot
// that an admitted request has reserved: with a small MSHR and a stream of
// misses waiting at the input, an over-subscribed MSHR aborts the cache.
//
// No system test reaches this on demand: it needs a refetch to land right
// behind a fill that picks its line as the victim.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>

#include <VX_config.h>
#include <VX_types.h>
#include "mem/cache.h"
#include "simobject.h"

using namespace vortex;

namespace {

constexpr uint32_t LINE_SIZE = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t NUM_WAYS = 2;
constexpr uint32_t MSHR_SIZE = 4;
constexpr uint32_t SET_STRIDE = CACHE_SIZE / NUM_WAYS; // same set, next tag
constexpr uint64_t BASE = 0x10000000;
constexpr uint8_t  OLD_BYTE = 0x5a;
constexpr uint8_t  NEW_BYTE = 0xa5;
constexpr uint64_t PARTIAL_BYTEEN = 0xf; // a partial store: the sector stays partial

// Set 0 holds the refetched line A, the line X that fills the other way, and
// the line Z whose fill evicts A. The misses that keep the MSHR full go to
// other sets.
constexpr uint64_t ADDR_A = BASE;
constexpr uint64_t ADDR_X = BASE + SET_STRIDE;
constexpr uint64_t ADDR_Z = BASE + 2 * SET_STRIDE;
uint64_t other_set(uint32_t i) {
  return BASE + (i + 1) * LINE_SIZE;
}

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAILED: " << message << std::endl;
  std::exit(1);
}

std::string to_hex(uint64_t v) {
  char buf[32];
  snprintf(buf, sizeof(buf), "%llx", (unsigned long long)v);
  return buf;
}

uint32_t log2_of(uint32_t x) {
  uint32_t n = 0;
  while ((1u << n) < x) {
    ++n;
  }
  return n;
}

class Core : public SimObject<Core> {
public:
  SimPortOut<MemReq> req_out{this};
  SimPortIn<MemRsp> rsp_in{this, 8};
  using SimObject<Core>::SimObject;
  void on_tick() {}
};

// Memory behind the cache: answers a line read with what was last written
// there (OLD_BYTE before any write). While holding, it keeps read responses
// back until released.
class Memory : public SimObject<Memory> {
public:
  SimPortIn<MemReq> req_in{this, 8};
  SimPortOut<MemRsp> rsp_out{this};
  std::map<uint64_t, mem_block_t> lines;
  std::map<uint64_t, uint32_t> reads;
  std::map<uint64_t, uint32_t> writes;
  bool holding = false;
  std::map<uint64_t, std::deque<MemRsp>> held;
  using SimObject<Memory>::SimObject;

  void release(uint64_t addr) {
    auto it = held.find(addr);
    if (it == held.end() || it->second.empty()) {
      fail("no held response for 0x" + to_hex(addr));
    }
    rsp_out.send(it->second.front());
    it->second.pop_front();
  }

  void on_tick() {
    while (!req_in.empty() && !rsp_out.full()) {
      MemReq req = req_in.pop();
      auto &line = this->line(req.addr);
      if (req.is_write()) {
        for (uint32_t i = 0; i < LINE_SIZE; ++i) {
          if ((req.byteen >> i) & 1) {
            line[i] = (*req.data)[i];
          }
        }
        ++writes[req.addr];
        continue;
      }
      ++reads[req.addr];
      MemRsp rsp(req.tag, req.hart_id, req.uuid, std::make_shared<mem_block_t>(line));
      if (holding) {
        held[req.addr].push_back(rsp);
      } else {
        rsp_out.send(rsp);
      }
    }
  }

private:
  mem_block_t &line(uint64_t addr) {
    auto it = lines.find(addr);
    if (it == lines.end()) {
      mem_block_t fill;
      fill.fill(OLD_BYTE);
      it = lines.emplace(addr, fill).first;
    }
    return it->second;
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
    c.S            = c.L;
    c.W            = c.L;
    c.num_ways     = NUM_WAYS;
    c.B            = 0;
    c.addr_width   = 32;
    c.num_inputs   = 1;
    c.mem_ports    = 1;
    c.write_back   = true;
    c.mshr_size    = MSHR_SIZE;
    c.latency      = 4;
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

  void read(uint64_t addr, uint32_t tag) {
    to_send.push_back(MemReq(MemOp::LD, addr, nullptr, ~uint64_t(0), tag));
  }

  void write(uint64_t addr, uint64_t byteen, uint32_t tag) {
    auto data = std::make_shared<mem_block_t>();
    data->fill(NEW_BYTE);
    to_send.push_back(MemReq(MemOp::ST, addr, data, byteen, tag));
  }

  void wait_rsp(uint32_t tag) {
    for (uint32_t i = 0; i < 200 && !rsps.count(tag); ++i) {
      tick();
    }
    if (!rsps.count(tag)) {
      fail("no response for tag " + std::to_string(tag));
    }
  }
};

} // namespace

int main() {
  Bench b;
  SimPlatform::instance().reset();

  // A partial store allocates A without a fill (way 0); a read of X fills
  // way 1. The FIFO pointer is back on A's way.
  b.write(ADDR_A, PARTIAL_BYTEEN, 1);
  b.tick(50);
  b.read(ADDR_X, 2);
  b.wait_rsp(2);

  // From here memory holds its read responses. A read of A refetches its
  // partial sector; Z misses in the same set; two more misses fill the MSHR.
  b.mem->holding = true;
  const uint32_t TAG_A = 10, TAG_Z = 11;
  b.read(ADDR_A, TAG_A);
  b.read(ADDR_Z, TAG_Z);
  std::set<uint32_t> tags = {TAG_A, TAG_Z};
  for (uint32_t i = 0; i < MSHR_SIZE - 2; ++i) {
    b.read(other_set(i), 20 + i);
    tags.insert(20 + i);
  }
  b.tick(50);
  if (b.mem->reads[ADDR_A] != 1 || b.mem->reads[ADDR_Z] != 1) {
    fail("the refetch of A and the fill of Z were not both issued");
  }

  // More misses wait at the input for a free MSHR slot.
  for (uint32_t i = MSHR_SIZE - 2; i < MSHR_SIZE + 2; ++i) {
    b.read(other_set(i), 20 + i);
    tags.insert(20 + i);
  }
  b.tick(20);

  // Z's fill enters the pipe and, behind it, A's refetch; Z's fill installs
  // into A's way and evicts it.
  b.mem->release(ADDR_Z);
  b.tick();
  b.mem->release(ADDR_A);
  b.tick(50);

  // Release everything still held until every read has its response.
  b.mem->holding = false;
  for (uint32_t i = 0; i < 1000 && b.rsps.size() < tags.size() + 1; ++i) {
    for (auto &h : b.mem->held) {
      if (!h.second.empty() && b.mem->rsp_out.size() < b.mem->rsp_out.capacity()) {
        b.mem->release(h.first);
      }
    }
    b.tick();
  }
  for (auto tag : tags) {
    if (!b.rsps.count(tag)) {
      fail("no response for tag " + std::to_string(tag));
    }
  }

  if (b.mem->writes[ADDR_A] != 1) {
    fail("A was written back " + std::to_string(b.mem->writes[ADDR_A]) + " times, expected once");
  }
  if (b.mem->reads[ADDR_A] != 2) {
    fail("A was read from memory " + std::to_string(b.mem->reads[ADDR_A])
         + " times, expected twice (the refetch and its retry)");
  }
  const auto &data = b.rsps.at(TAG_A).data;
  if (!data) {
    fail("the read of A returned no data");
  }
  for (uint32_t i = 0; i < LINE_SIZE; ++i) {
    uint8_t expected = ((PARTIAL_BYTEEN >> i) & 1) ? NEW_BYTE : OLD_BYTE;
    if ((*data)[i] != expected) {
      fail("the read of A returned byte " + std::to_string(i) + " = 0x" + to_hex((*data)[i])
           + ", expected 0x" + to_hex(expected));
    }
  }

  std::cout << "PASSED: a refetch whose line an older fill evicts retries as a plain fill"
            << std::endl;
  return 0;
}
