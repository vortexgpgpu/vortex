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

// A DCR cache flush runs as in the RTL: a core's flush injector
// sends a flush token into its dcache port once the core's gate opens, behind
// the core's own requests, and the token flushes every level it reaches. A
// level above the point of coherence writes back and drops its lines, then
// forwards the token down each memory port behind the write-backs, as a read
// of the port's first line; the token is answered once the levels below have
// answered. Only a cache that forwards no flush is walked by the host.
//
//   1. A dcache above memory (as with two sockets and no L2): the walk writes back the
//      dirty line, a store queued with the flush included, and memory reads
//      one token per port after that port's write-backs. The answer never
//      reaches the core.
//   2. The injector waits for the core's gate.
//   3. A write-through dcache above a shared L2: a system-scope flush walks
//      the L2 through the forwarded token and its dirty line reaches memory; a
//      device-scope flush stops at the L2, the point of coherence, which keeps
//      its lines and sends memory nothing.
//   4. A cache that forwards no flush is walked by the host: its lines are
//      dropped and nothing goes down.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <VX_types.h>
#include "mem/cache.h"
#include "mem/dcr_flush.h"
#include "simobject.h"

using namespace vortex;

namespace {

constexpr uint32_t LINE_SIZE = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint64_t CLEAN_ADDR = 0x10000000;
constexpr uint64_t DIRTY_ADDR = 0x10001000;
constexpr uint64_t STORE_ADDR = 0x10002040; // the other memory port's
constexpr uint8_t  OLD_BYTE = 0x5a;
constexpr uint8_t  NEW_BYTE = 0xa5;
constexpr uint32_t DEVICE_FLUSH = VX_FENCE_ACQ | VX_FENCE_REL;
constexpr uint32_t SYSTEM_FLUSH = VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS;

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

std::string to_hex(uint64_t v) {
  char buf[32];
  snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long)v);
  return buf;
}

// The core's requester: the test sends from it and reads its responses
// between cycles.
class Core : public SimObject<Core> {
public:
  SimPortOut<MemReq> req_out{this};
  SimPortIn<MemRsp> rsp_in{this, 4};
  using SimObject<Core>::SimObject;
  void on_tick() {}
};

// Memory behind the caches: answers a line read with what was last written
// there (OLD_BYTE before any write) and logs every request in arrival order.
class Memory : public SimObject<Memory> {
public:
  struct Access {
    uint32_t port;
    bool write;
    bool token;
    uint64_t addr;
  };

  SimPortInArray<MemReq> req_in;
  SimPortOutArray<MemRsp> rsp_out;
  std::map<uint64_t, mem_block_t> lines;
  std::vector<Access> log;

  Memory(const SimContext &ctx, const char *name, uint32_t ports)
    : SimObject<Memory>(ctx, name)
    , req_in(this, ports, 4)
    , rsp_out(this, ports) {}

  void on_tick() {
    for (uint32_t p = 0; p < req_in.size(); ++p) {
      auto &in = req_in.at(p);
      while (!in.empty() && !rsp_out.at(p).full()) {
        MemReq req = in.pop();
        auto &line = this->line(req.addr);
        log.push_back({p, req.is_write(), req.flags.flush != 0, req.addr});
        if (req.is_write()) {
          for (uint32_t i = 0; i < LINE_SIZE; ++i) {
            if ((req.byteen >> i) & 1) {
              line[i] = (*req.data)[i];
            }
          }
          continue;
        }
        rsp_out.at(p).send(MemRsp(req.tag, req.hart_id, req.uuid, std::make_shared<mem_block_t>(line)));
      }
    }
  }

  uint32_t writes(uint64_t addr) const {
    uint32_t n = 0;
    for (auto &a : log) {
      n += a.write && a.addr == addr;
    }
    return n;
  }

  std::vector<Access> tokens() const {
    std::vector<Access> t;
    for (auto &a : log) {
      if (a.token) {
        t.push_back(a);
      }
    }
    return t;
  }

  // A port's token follows every write-back on that port.
  void expect_tokens_last(const char *when) const {
    for (size_t i = 0; i < log.size(); ++i) {
      if (!log.at(i).token) {
        continue;
      }
      for (size_t j = i + 1; j < log.size(); ++j) {
        if (log.at(j).write && log.at(j).port == log.at(i).port) {
          fail(std::string(when) + ": a write-back on port " + std::to_string(log.at(i).port)
               + " followed its flush token");
        }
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

Cache::Config cache_config(uint8_t banks_log2, uint8_t mem_ports, bool write_back) {
  return Cache::Config{
    false,                       // bypass
    4096,                        // size
    uint8_t(log2_of(LINE_SIZE)), // L
    uint8_t(log2_of(LINE_SIZE)), // S
    uint8_t(log2_of(LINE_SIZE)), // W
    2,                           // ways
    banks_log2,                  // B
    32,                          // address bits
    1,                           // inputs
    mem_ports,                   // memory ports
    write_back,                  // write-back
    false,                       // write response
    4,                           // mshr size
    2,                           // pipeline latency
    Cache::FIFO,                 // replacement policy
    false,                       // is_llc
  };
}

// The core, its flush injector and its dcache, with the levels below.
struct Bench {
  bool gate = true;
  Core::Ptr core = Core::Create("core");
  DcrFlush::Ptr flusher = DcrFlush::Create("dcr_flush", [this]() { return gate; });
  Cache::Ptr dcache;
  Cache::Ptr l2;
  Memory::Ptr mem;

  // with_l2: a write-through dcache over a shared write-back L2 with one
  // memory port; otherwise a write-back dcache straight over memory, with two
  // banks on two memory ports.
  explicit Bench(bool with_l2) {
    if (with_l2) {
      auto l1_config = cache_config(0, 1, false);
      l1_config.next_is_poc = false;
      dcache = Cache::Create("dcache", l1_config);
      auto l2_config = cache_config(0, 1, true);
      l2_config.is_llc = true;
      l2_config.shared_llc = true;
      l2 = Cache::Create("l2", l2_config);
      mem = Memory::Create("mem", 1);
      dcache->mem_req_out.at(0)->bind(l2->core_req_in.at(0));
      l2->core_rsp_out.at(0)->bind(dcache->mem_rsp_in.at(0));
      l2->mem_req_out.at(0)->bind(&mem->req_in.at(0));
      mem->rsp_out.at(0).bind(l2->mem_rsp_in.at(0));
    } else {
      dcache = Cache::Create("dcache", cache_config(1, 2, true));
      mem = Memory::Create("mem", 2);
      for (uint32_t p = 0; p < 2; ++p) {
        dcache->mem_req_out.at(p)->bind(&mem->req_in.at(p));
        mem->rsp_out.at(p).bind(dcache->mem_rsp_in.at(p));
      }
    }
    core->req_out.bind(&flusher->ReqIn);
    flusher->ReqOut.bind(dcache->core_req_in.at(0));
    dcache->core_rsp_out.at(0)->bind(&flusher->RspIn);
    flusher->RspOut.bind(&core->rsp_in);
    SimPlatform::instance().reset();
  }

  // each scenario elaborates its own bench
  ~Bench() { SimPlatform::instance().finalize(); }

  MemRsp read(uint64_t addr, uint32_t tag) {
    core->req_out.send(MemReq(MemOp::LD, addr, nullptr, ~uint64_t(0), tag));
    for (uint32_t i = 0; i < 200; ++i) {
      tick();
      if (!core->rsp_in.empty()) {
        return core->rsp_in.pop();
      }
    }
    fail("no response to the read of " + to_hex(addr));
  }

  void store(uint64_t addr, uint8_t value, uint32_t tag) {
    auto data = std::make_shared<mem_block_t>();
    data->fill(value);
    core->req_out.send(MemReq(MemOp::ST, addr, data, ~uint64_t(0), tag));
  }

  void flush(uint32_t fence_op) {
    flusher->arm(fence_op);
    for (uint32_t i = 0; i < 2000 && !flusher->done(); ++i) {
      tick();
    }
    if (!flusher->done()) {
      fail("the flush did not complete");
    }
    tick(50);
    if (!core->rsp_in.empty()) {
      fail("the flush token's answer reached the core");
    }
  }

  void expect_misses(uint64_t expected, const char *when) {
    auto misses = dcache->perf_stats().read_misses;
    if (misses != expected) {
      fail(std::string(when) + ": " + std::to_string(misses) + " dcache read misses, expected "
           + std::to_string(expected));
    }
  }
};

void dcache_over_memory() {
  Bench b(false);
  b.read(CLEAN_ADDR, 1);
  b.read(CLEAN_ADDR, 2);
  b.expect_misses(1, "clean line before the flush");
  b.read(DIRTY_ADDR, 3);
  b.store(DIRTY_ADDR, NEW_BYTE, 4);
  tick(50);
  // a store still queued at the port when the flush starts goes first
  b.store(STORE_ADDR, NEW_BYTE, 5);

  b.flush(DEVICE_FLUSH);
  if (b.mem->writes(DIRTY_ADDR) != 1) {
    fail("the flush wrote the dirty line back " + std::to_string(b.mem->writes(DIRTY_ADDR))
         + " times, expected once");
  }
  if (b.mem->writes(STORE_ADDR) != 1) {
    fail("the store queued with the flush reached memory " + std::to_string(b.mem->writes(STORE_ADDR))
         + " times, expected once: the token overtook it");
  }
  if (b.mem->writes(CLEAN_ADDR) != 0) {
    fail("the flush wrote back a clean line");
  }
  auto tokens = b.mem->tokens();
  if (tokens.size() != 2) {
    fail("memory read " + std::to_string(tokens.size()) + " flush tokens, expected one per memory port (2)");
  }
  for (auto &t : tokens) {
    if (t.write || t.addr != (uint64_t(t.port) << log2_of(LINE_SIZE))) {
      fail("memory port " + std::to_string(t.port) + " took its flush token as " + (t.write ? "a write" : "a read")
           + " of " + to_hex(t.addr) + ", expected a read of the port's first line");
    }
  }
  if (tokens.at(0).port == tokens.at(1).port) {
    fail("both flush tokens went down one memory port");
  }
  b.mem->expect_tokens_last("dcache over memory");

  // every line is gone: a read misses and fetches memory's copy
  auto rsp = b.read(DIRTY_ADDR, 6);
  b.expect_misses(3, "dirty line after the flush");
  if (!rsp.data || (*rsp.data)[0] != NEW_BYTE) {
    fail("the dirty line read back from memory does not hold the written data");
  }
  b.read(CLEAN_ADDR, 7);
  b.expect_misses(4, "clean line after the flush");
}

void gate_holds_token() {
  Bench b(false);
  b.gate = false;
  b.flusher->arm(DEVICE_FLUSH);
  tick(100);
  if (b.flusher->done() || !b.mem->tokens().empty()) {
    fail("the flush token left before the core's gate opened");
  }
  b.gate = true;
  for (uint32_t i = 0; i < 2000 && !b.flusher->done(); ++i) {
    tick();
  }
  if (!b.flusher->done() || b.mem->tokens().size() != 2) {
    fail("the flush did not complete once the core's gate opened");
  }
}

void dcache_over_shared_l2() {
  {
    Bench b(true);
    b.store(DIRTY_ADDR, NEW_BYTE, 1);
    tick(50);
    b.flush(SYSTEM_FLUSH);
    if (b.mem->writes(DIRTY_ADDR) != 1) {
      fail("a system-scope flush wrote the L2's dirty line back " + std::to_string(b.mem->writes(DIRTY_ADDR))
           + " times, expected once");
    }
    if (b.mem->tokens().size() != 1) {
      fail("a system-scope flush sent memory " + std::to_string(b.mem->tokens().size())
           + " flush tokens, expected the L2's one");
    }
    b.mem->expect_tokens_last("system-scope flush over the L2");
    uint64_t l2_misses = b.l2->perf_stats().read_misses;
    auto rsp = b.read(DIRTY_ADDR, 2);
    if (b.l2->perf_stats().read_misses != l2_misses + 1) {
      fail("a system-scope flush left the L2's line valid");
    }
    if (!rsp.data || (*rsp.data)[0] != NEW_BYTE) {
      fail("the L2's dirty line read back from memory does not hold the written data");
    }
  }
  {
    Bench b(true);
    b.store(DIRTY_ADDR, NEW_BYTE, 1);
    tick(50);
    b.flush(DEVICE_FLUSH);
    if (!b.mem->tokens().empty() || b.mem->writes(DIRTY_ADDR) != 0) {
      fail("a device-scope flush reached memory below the L2, the point of coherence");
    }
  }
}

void host_walk() {
  Bench b(false);
  b.read(CLEAN_ADDR, 1);
  b.dcache->flush_begin(DEVICE_FLUSH);
  for (uint32_t i = 0; i < 2000 && !b.dcache->flush_done(); ++i) {
    tick();
  }
  if (!b.dcache->flush_done()) {
    fail("the host walk did not complete");
  }
  if (!b.mem->tokens().empty()) {
    fail("the host walk sent a flush token down");
  }
  b.read(CLEAN_ADDR, 2);
  b.expect_misses(2, "a line after the host walk");
}

} // namespace

int main() {
  dcache_over_memory();
  gate_holds_token();
  dcache_over_shared_l2();
  host_walk();
  std::cout << "PASSED: a DCR flush's tokens flush every level they reach, behind the core's requests"
            << std::endl;
  return 0;
}
