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

// A full (system-scope) flush of a write-back last-level cache writes back
// every dirty line and leaves no line valid, as the RTL flush does: the
// runtime counts on it before the host changes memory behind the cache. A read
// after the flush must miss and fetch from memory, clean or dirty line alike,
// and a dirty line's data must reach memory once.
//
// No system test can see a line that outlives a flush: every host write after
// one goes through the cache it would hit.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <string>

#include <VX_config.h>
#include <VX_types.h>
#include "mem/cache.h"
#include "simobject.h"

using namespace vortex;

namespace {

constexpr uint32_t LINE_SIZE = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint64_t CLEAN_ADDR = 0x10000000;
constexpr uint64_t DIRTY_ADDR = 0x10001000;
constexpr uint8_t  OLD_BYTE = 0x5a;
constexpr uint8_t  NEW_BYTE = 0xa5;

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAILED: " << message << std::endl;
  std::exit(1);
}

void tick(uint32_t cycles = 1) {
  for (uint32_t i = 0; i < cycles; ++i) {
    SimPlatform::instance().tick();
  }
}

uint32_t log2_of(uint32_t x) {
  uint32_t n = 0;
  while ((1u << n) < x) {
    ++n;
  }
  return n;
}

// The cache's requester: the test sends from it and reads its responses
// between cycles.
class Core : public SimObject<Core> {
public:
  SimPortOut<MemReq> req_out{this};
  SimPortIn<MemRsp> rsp_in{this, 4};
  using SimObject<Core>::SimObject;
  void on_tick() {}
};

// Memory behind the cache: answers a line read with what was last written
// there (OLD_BYTE before any write) and records every write-back.
class Memory : public SimObject<Memory> {
public:
  SimPortIn<MemReq> req_in{this, 4};
  SimPortOut<MemRsp> rsp_out{this};
  std::map<uint64_t, mem_block_t> lines;
  std::map<uint64_t, uint32_t> writes;
  uint32_t reads = 0;
  using SimObject<Memory>::SimObject;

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
      ++reads;
      MemRsp rsp(req.tag, req.hart_id, req.uuid, std::make_shared<mem_block_t>(line));
      rsp_out.send(rsp);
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
  Cache::Ptr cache = Cache::Create("llc", Cache::Config{
    false,               // bypass
    4096,                // size
    uint8_t(log2_of(LINE_SIZE)), // L
    uint8_t(log2_of(LINE_SIZE)), // S
    uint8_t(log2_of(LINE_SIZE)), // W
    2,                   // ways
    0,                   // B
    32,                  // address bits
    1,                   // inputs
    1,                   // memory ports
    true,                // write-back
    false,               // write response
    4,                   // mshr size
    2,                   // pipeline latency
    Cache::FIFO,         // replacement policy
    true,                // is_llc
  });
  Core::Ptr core = Core::Create("core");
  Memory::Ptr mem = Memory::Create("mem");

  Bench() {
    core->req_out.bind(cache->core_req_in.at(0));
    cache->core_rsp_out.at(0)->bind(&core->rsp_in);
    cache->mem_req_out.at(0)->bind(&mem->req_in);
    mem->rsp_out.bind(cache->mem_rsp_in.at(0));
  }

  MemRsp read(uint64_t addr, uint32_t tag) {
    core->req_out.send(MemReq(MemOp::LD, addr, nullptr, ~uint64_t(0), tag));
    for (uint32_t i = 0; i < 200; ++i) {
      tick();
      if (!core->rsp_in.empty()) {
        return core->rsp_in.pop();
      }
    }
    fail("no response to the read of 0x" + to_hex(addr));
  }

  void write(uint64_t addr, uint8_t value, uint32_t tag) {
    auto data = std::make_shared<mem_block_t>();
    data->fill(value);
    core->req_out.send(MemReq(MemOp::ST, addr, data, ~uint64_t(0), tag));
    tick(50);
  }

  void flush() {
    cache->flush_begin(VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
    for (uint32_t i = 0; i < 1000 && !cache->flush_done(); ++i) {
      tick();
    }
    if (!cache->flush_done()) {
      fail("the flush did not complete");
    }
    tick(50);
  }

  static std::string to_hex(uint64_t v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%llx", (unsigned long long)v);
    return buf;
  }
};

void expect_misses(Bench &b, uint64_t expected, const char *when) {
  auto misses = b.cache->perf_stats().read_misses;
  if (misses != expected) {
    fail(std::string(when) + ": " + std::to_string(misses) + " read misses, expected "
         + std::to_string(expected));
  }
}

} // namespace

int main() {
  Bench b;
  SimPlatform::instance().reset();

  // A clean line: cached by its first read, a hit on the second.
  b.read(CLEAN_ADDR, 1);
  b.read(CLEAN_ADDR, 2);
  expect_misses(b, 1, "clean line before the flush");

  // A dirty line: written over a cached copy.
  b.read(DIRTY_ADDR, 3);
  b.write(DIRTY_ADDR, NEW_BYTE, 4);
  expect_misses(b, 2, "dirty line before the flush");

  b.flush();
  if (b.mem->writes[DIRTY_ADDR] != 1) {
    fail("the flush wrote the dirty line back " + std::to_string(b.mem->writes[DIRTY_ADDR])
         + " times, expected once");
  }
  if (b.mem->writes.size() != 1) {
    fail("the flush wrote back a clean line");
  }

  // Both lines are gone: each read misses and fetches memory's copy.
  uint32_t mem_reads = b.mem->reads;
  b.read(CLEAN_ADDR, 5);
  expect_misses(b, 3, "clean line after the flush");
  auto rsp = b.read(DIRTY_ADDR, 6);
  expect_misses(b, 4, "dirty line after the flush");
  if (b.mem->reads != mem_reads + 2) {
    fail("the reads after the flush fetched " + std::to_string(b.mem->reads - mem_reads)
         + " lines from memory, expected 2");
  }
  if (!rsp.data || (*rsp.data)[0] != NEW_BYTE) {
    fail("the dirty line read back from memory does not hold the written data");
  }

  std::cout << "PASSED: a full flush writes back the dirty line once and leaves no line valid"
            << std::endl;
  return 0;
}
