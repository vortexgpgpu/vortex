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

// A cache bank links a core request to its MSHR chain when it enters the
// pipe, and chains are per {line, sector}: a fill wakes only the chain of its
// own sector. SimX links at pipe exit instead, so a fill must wait while a
// request to its own sector is still in the pipe, or that request would miss
// the wake-up and fetch the sector again. A request to another sector of the
// line is on another chain: the fill must not wait for it.
//
// Each case sends a read that misses on sector 0 of a line and a second read
// some cycles behind it, at every gap across the pipe, and memory returns the
// sector as soon as it is asked for it. With the second read on another sector
// of the line, the first read is answered on the same cycle as with it on
// another line, whether or not it is still in the pipe when the fill arrives.
// With it on sector 0, the fill waits for it where it is still in the pipe;
// the sector is fetched once, and the second read is answered on the chain
// right behind the first.
//
// A system run cannot isolate this: the hold shifts each fill by a few cycles,
// and kernels whose warps meet at barriers turn that into a different warp
// grouping whose effect on total cycles exceeds the hold itself.

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <string>

#include <VX_types.h>
#include "mem/cache.h"
#include "simobject.h"

using namespace vortex;

namespace {

constexpr uint32_t SECTOR_SIZE = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint32_t SECTORS = 4;
constexpr uint32_t LINE_SIZE = SECTOR_SIZE * SECTORS;
constexpr uint32_t NUM_WAYS = 4;
constexpr uint32_t NUM_SETS = 64;
constexpr uint32_t CACHE_SIZE = LINE_SIZE * NUM_WAYS * NUM_SETS;
constexpr uint32_t WORD_SIZE = 4;
constexpr uint32_t MSHR_SIZE = 8;
constexpr uint32_t LATENCY = 8;
constexpr uint64_t BASE = 0x10000000;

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

uint64_t now() {
  return SimPlatform::instance().cycles();
}

class Core : public SimObject<Core> {
public:
  SimPortOut<MemReq> req_out{this};
  SimPortIn<MemRsp> rsp_in{this, 8};
  using SimObject<Core>::SimObject;
  void on_tick() {}
};

// Memory behind the cache: each sector read is answered when the test
// releases it.
class Memory : public SimObject<Memory> {
public:
  SimPortIn<MemReq> req_in{this, 8};
  SimPortOut<MemRsp> rsp_out{this};
  std::map<uint64_t, uint32_t> reads;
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
      ++reads[req.addr];
      auto data = std::make_shared<mem_block_t>();
      data->fill(0);
      held[req.addr].push_back(MemRsp(req.tag, req.hart_id, req.uuid, data));
    }
  }
};

struct Bench {
  Cache::Ptr cache;
  Core::Ptr core = Core::Create("core");
  Memory::Ptr mem = Memory::Create("mem");
  std::deque<MemReq> to_send;
  std::map<uint32_t, uint64_t> rsp_cycle;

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
    c.write_back   = false;
    c.mshr_size    = MSHR_SIZE;
    c.latency      = LATENCY;
    c.repl_policy  = Cache::FIFO;
    c.is_llc       = false;
    return c;
  }

  Bench() : cache(Cache::Create("dcache", config())) {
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
        rsp_cycle.emplace(rsp.tag, now());
      }
    }
  }

  void read(uint64_t addr, uint32_t tag) {
    to_send.push_back(MemReq(MemOp::LD, addr, nullptr, (uint64_t(1) << WORD_SIZE) - 1, tag));
  }

  void wait_rsp(uint32_t tag, const std::string &what) {
    for (uint32_t i = 0; i < 400 && !rsp_cycle.count(tag); ++i) {
      tick();
    }
    if (!rsp_cycle.count(tag)) {
      fail(what + ": no response for tag " + std::to_string(tag));
    }
  }

  void wait_read(uint64_t addr, const std::string &what) {
    for (uint32_t i = 0; i < 100 && mem->reads[addr] == 0; ++i) {
      tick();
    }
    if (mem->reads[addr] == 0) {
      fail(what + ": the miss was not sent to memory");
    }
  }
};

enum class Second { OtherLine, OtherSector, SameSector };

const char *name_of(Second s) {
  switch (s) {
  case Second::OtherLine:   return "another line";
  case Second::OtherSector: return "another sector of the line";
  default:                  return "the same sector";
  }
}

struct Outcome {
  uint64_t first_rsp;     // cycles from the fill's release to the first read's response
  uint64_t second_rsp;    // cycles from the fill's release to the second read's response
  uint32_t sector_reads;  // memory reads of the parked sector
};

uint32_t next_tag = 1;
uint32_t next_line = 0;

// A read misses on sector 0 of a fresh line; a second read follows it `gap`
// cycles later, and memory returns the sector as soon as it is asked for it,
// while the second read may still be in the pipe.
Outcome run_case(Bench &b, Second second, uint32_t gap) {
  const std::string what = std::string("second read to ") + name_of(second) + ", " +
                           std::to_string(gap) + " cycles behind the first";
  const uint64_t line = BASE + uint64_t(next_line) * LINE_SIZE;
  const uint64_t other = BASE + uint64_t(next_line + 1) * LINE_SIZE;
  next_line += 2;

  uint64_t addr2 = line;
  if (second == Second::OtherLine) {
    addr2 = other;
  } else if (second == Second::OtherSector) {
    addr2 = line + SECTOR_SIZE;
  }
  const uint32_t tag1 = next_tag++;
  const uint32_t tag2 = next_tag++;
  b.read(line, tag1);
  b.tick(gap);
  b.read(addr2, tag2);
  b.wait_read(line, what);
  if (!b.mem->release(line)) {
    fail(what + ": no fill to release");
  }
  const uint64_t released = now();
  b.wait_rsp(tag1, what);

  // Answer whatever else is outstanding.
  for (uint32_t i = 0; i < 400 && !b.rsp_cycle.count(tag2); ++i) {
    for (auto &h : b.mem->held) {
      if (!h.second.empty()) {
        b.mem->release(h.first);
      }
    }
    b.tick();
  }
  if (!b.rsp_cycle.count(tag2)) {
    fail(what + ": the second read was not answered");
  }
  b.tick(32);
  return {b.rsp_cycle.at(tag1) - released, b.rsp_cycle.at(tag2) - released, b.mem->reads[line]};
}

} // namespace

int main() {
  Bench b;
  SimPlatform::instance().reset();
  b.tick(8);

  uint32_t held = 0;
  for (uint32_t gap = 0; gap <= LATENCY + 2; ++gap) {
    Outcome other_line = run_case(b, Second::OtherLine, gap);
    Outcome other_sector = run_case(b, Second::OtherSector, gap);
    Outcome same_sector = run_case(b, Second::SameSector, gap);
    std::cout << "second read " << gap << " cycles behind the first: first read answered "
              << other_line.first_rsp << " / " << other_sector.first_rsp << " / "
              << same_sector.first_rsp
              << " cycles after the fill (second read to another line / another sector / the same sector)"
              << std::endl;
    if (other_sector.first_rsp != other_line.first_rsp) {
      fail("second read to another sector of the line, " + std::to_string(gap) + " cycles behind the first: "
           "the first read was answered " + std::to_string(other_sector.first_rsp) +
           " cycles after the fill, " + std::to_string(other_line.first_rsp) +
           " with the read on another line; a fill waits only for its own sector");
    }
    const std::string same = "second read to the same sector, " + std::to_string(gap) + " cycles behind the first: ";
    if (same_sector.sector_reads != 1) {
      fail(same + "the sector was read from memory " + std::to_string(same_sector.sector_reads) +
           " times, expected once");
    }
    if (same_sector.second_rsp != same_sector.first_rsp + 1) {
      fail(same + "answered " + std::to_string(same_sector.second_rsp) + " cycles after the fill, the first read " +
           std::to_string(same_sector.first_rsp) + "; the chain answers it right behind the first");
    }
    if (same_sector.first_rsp > other_line.first_rsp + LATENCY) {
      fail(same + "the fill waited longer than the pipe");
    }
    if (same_sector.first_rsp > other_line.first_rsp) {
      ++held;
    }
  }
  // Some gap must put the second read in the pipe as the fill arrives, or the
  // cases above never exercise the hold.
  if (held == 0) {
    fail("no gap kept a read to the fill's own sector in the pipe as the fill arrived");
  }

  std::cout << "PASSED: a fill waits only for requests to its own sector" << std::endl;
  return 0;
}
