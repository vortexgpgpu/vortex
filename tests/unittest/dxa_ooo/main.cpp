// Copyright © 2019-2023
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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <vector>

#include "core.h"
#include "dxa_core.h"
#include "mem_block_pool.h"
#include "processor.h"
#include "simobject.h"
#include "socket.h"
#include <VX_types.h>

using namespace vortex;

namespace {

[[noreturn]] void fail(const char *message) {
  std::cerr << "FAILED: " << message << std::endl;
  std::exit(1);
}

void tick(uint32_t cycles = 1) {
  for (uint32_t i = 0; i < cycles; ++i)
    SimPlatform::instance().tick();
}

class PortProbe : public SimObject<PortProbe> {
public:
  SimPortIn<MemReq> result;
  SimPortOutArray<MemReq> sources{this, 2};
  PortProbe(const SimContext &ctx, const char *name, bool noc)
      : SimObject<PortProbe>(ctx, name)
      , result(this, noc ? 2 : 1) {
    auto merge = Socket::dxa_req_port(name, noc);
    for (unsigned i = 0; i < 2; ++i) {
      sources.at(i).bind(&merge->In.at(i));
    }
    merge->Out.bind(&result);
  }

  void on_tick() {}

  void offer(uint32_t index) {
    sources.at(index).send(MemReq{}, 0);
  }
};

// Stands in for the socket: feeds the DXA its request and GMEM responses.
class Driver : public SimObject<Driver> {
public:
  SimPortOut<DxaReq> req_out{this};
  SimPortOutArray<MemRsp> rsp_out{this, VX_CFG_DXA_MEM_PORTS};
  using SimObject::SimObject;
};

// Stands in for L2 and LMEM: records every DXA output for the test to inspect.
class Sink : public SimObject<Sink> {
public:
  std::vector<std::deque<MemReq>> gmem;
  std::vector<std::deque<MemReq>> lmem;
  SimPortInArray<MemReq> gmem_in;
  SimPortInArray<MemReq> lmem_in;

  Sink(const SimContext &ctx, const char *name, uint32_t gmem_ports,
       uint32_t lmem_ports)
      : SimObject<Sink>(ctx, name)
      , gmem(gmem_ports)
      , lmem(lmem_ports)
      , gmem_in(this, gmem_ports, 4, &Sink::take_gmem)
      , lmem_in(this, lmem_ports, 4, &Sink::take_lmem) {
  }

  bool take_gmem(uint32_t port, MemReq &req) {
    gmem.at(port).push_back(req);
    return true;
  }

  bool take_lmem(uint32_t port, MemReq &req) {
    lmem.at(port).push_back(req);
    return true;
  }
};

bool pop_front(std::deque<MemReq> &queue, MemReq *req) {
  if (queue.empty()) {
    return false;
  }
  *req = queue.front();
  queue.pop_front();
  return true;
}

MemReq wait_for_lmem_write(Sink *sink, uint32_t limit = 100) {
  for (uint32_t i = 0; i < limit; ++i) {
    tick();
    MemReq req;
    if (pop_front(sink->lmem.at(0), &req)) {
      return req;
    }
  }
  fail("timed out waiting for LMEM write");
}

std::shared_ptr<mem_block_t> make_response_data(uint8_t value) {
  auto data = make_mem_block();
  std::fill(data->begin(), data->end(), value);
  return data;
}

void send_response(Driver *driver, const MemReq &request, uint8_t value) {
  driver->rsp_out.at(0).send(MemRsp(request.tag, 0, 1, make_response_data(value)));
}

void check_line(Sink *sink, uint64_t addr, uint8_t value, bool completes) {
  // A line takes multiple writes when the LMEM bank row is narrower.
  constexpr uint32_t line_size = VX_CFG_L2_WORD_SIZE;
  constexpr uint32_t beat = std::min(line_size, DxaCore::LMEM_ROW_SIZE);
  for (uint32_t offset = 0; offset < line_size; offset += beat) {
    auto write = wait_for_lmem_write(sink);
    uint64_t mask = (~uint64_t(0) >> (64 - beat)) << offset;
    if (write.addr != addr || write.byteen != mask)
      fail("response wrote unexpected LMEM bytes");
    if (!write.data || !std::all_of(write.data->begin() + offset,
                                    write.data->begin() + offset + beat,
                                    [value](uint8_t byte) { return byte == value; }))
      fail("response wrote unexpected data");
    if (write.flags.dxa_notify_done != (completes && offset + beat == line_size))
      fail("response carried an unexpected completion flag");
  }
}

// Row assembly of one worker, with bank rows of two memory lines (as the
// RTL unit test hw/unittest/dxa_core):
// - tile rows narrower than a bank row share it, and the beats of one bank
//   row leave as one write;
// - a tile row as wide as a bank row fills it alone, so the beat of its first
//   line is written without waiting for the second line.
void set_desc(DxaCore *dxa, uint64_t base, uint32_t rank, uint32_t size0, uint32_t size1,
              uint32_t pitch, uint32_t tile0, uint32_t tile1) {
  constexpr uint32_t dcr = VX_DCR_DXA_DESC_BASE;
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_LO_OFF, uint32_t(base));
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_HI_OFF, uint32_t(base >> 32));
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_SIZE0_OFF, size0);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_SIZE1_OFF, size1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_STRIDE0_OFF, pitch);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_META_OFF, rank); // 1-byte elements, row-major
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_ESTRIDE0_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_ESTRIDE1_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_TILESIZE01_OFF, tile0 | (tile1 << 16));
}

std::vector<MemReq> collect_reads(Sink *sink, size_t n) {
  std::vector<MemReq> reads;
  for (uint32_t i = 0; i < 200 && reads.size() < n; ++i) {
    tick();
    MemReq read;
    while (pop_front(sink->gmem.at(0), &read)) {
      reads.push_back(read);
    }
  }
  if (reads.size() != n)
    fail("unexpected number of GMEM reads");
  return reads;
}

void test_row_wait(DxaCore *dxa, Driver *driver, Sink *sink, Core *core) {
  constexpr uint32_t line_size = VX_CFG_L2_WORD_SIZE;
  constexpr uint32_t row = DxaCore::LMEM_ROW_SIZE;
  constexpr uint32_t ports = DxaCore::LMEM_PORTS_PER_CORE;
  DxaReq req{};
  req.core = core;
  req.uuid = 1;
  req.desc_slot = 0;
  req.cta_mask = 1;

  // Four tile rows of a quarter bank row, one per line.
  constexpr uint64_t nbase = 0x10000;
  set_desc(dxa, nbase, 2, row / 4, 4, line_size, row / 4, 4);
  req.smem_addr = 8 * row;
  driver->req_out.send(req);
  auto reads = collect_reads(sink, 4);
  for (uint32_t r = 0; r < 4; ++r) {
    for (auto &read : reads) {
      if (read.addr == nbase + r * line_size) {
        send_response(driver, read, uint8_t(0x10 + r));
        tick(2);
      }
    }
  }
  tick(100);
  std::cout << "narrow rows: " << sink->lmem.at(0).size() << " write(s)" << std::endl;
  if (sink->lmem.at(0).size() != 1)
    fail("the beats of a bank row shared by narrow tile rows must leave as one write");
  for (uint32_t p = 0; p < ports; ++p) {
    auto &w = sink->lmem.at(p).front();
    if (w.byteen != ~uint64_t(0) || !w.flags.dxa_notify_done)
      fail("narrow rows: a part of the bank row is missing");
    for (uint32_t b = 0; b < 64; ++b) {
      if ((*w.data)[b] != uint8_t(0x10 + (p * 64 + b) / (row / 4)))
        fail("narrow rows: unexpected bytes");
    }
    sink->lmem.at(p).clear();
  }

  // One tile row as wide as a bank row.
  constexpr uint64_t wbase = 0x20000;
  set_desc(dxa, wbase, 1, row, 1, 0, row, 1);
  req.smem_addr = 16 * row;
  driver->req_out.send(req);
  reads = collect_reads(sink, 2);
  for (auto &read : reads) {
    if (read.addr == wbase)
      send_response(driver, read, 0x20);
  }
  tick(32); // half of the row buffer's hold
  std::cout << "wide row: " << sink->lmem.at(0).size() << " write(s) within 32 cycles" << std::endl;
  if (sink->lmem.at(0).size() != 1)
    fail("a beat of a tile row as wide as a bank row must not wait for the rest of the row");
  for (auto &read : reads) {
    if (read.addr == wbase + line_size)
      send_response(driver, read, 0x21);
  }
  tick(100);
  // the completion rides on the parts a write enables: the second half here
  if (sink->lmem.at(0).size() != 2 || !sink->lmem.at(ports - 1).back().flags.dxa_notify_done)
    fail("wide row: the second line must complete the transfer");
  for (uint32_t k = 0; k < 2; ++k) {
    for (uint32_t p = 0; p < ports; ++p) {
      if ((sink->lmem.at(p).at(k).byteen != 0) != (p == k))
        fail("wide row: each line writes its half of the bank row");
    }
  }
}

// The least-loaded dispatch (VX_CFG_DXA_PREFER_IDLE), one read port per
// worker, so the port a request first reads on names its worker (as the RTL
// unit test hw/unittest/dxa_dispatch). Two workers:
// - two requests arrive back to back while worker 0 runs a transfer and
//   worker 1 is idle: the first goes to worker 1 and reads at once, not
//   staged behind worker 0's transfer;
// - requests that each find both workers idle take turns from the last
//   worker picked, rather than all going to worker 0;
// - the idle preference is not the turn: with the turn at worker 1 and
//   worker 1 busy, the next request goes to the idle worker 0;
// - a slot freed by a staged transfer's start is offered a request one cycle
//   after it frees, as the registered pick sees it (the cycle is pinned).
// Four workers, worker 2 running a transfer: the turn after worker 1 goes to
// worker 3, the first idle worker above it, not back to worker 0.
void test_dispatch_balance(DxaCore *dxa, Driver *driver, Sink *sink, Core *core) {
  constexpr uint32_t workers = VX_CFG_NUM_DXA_CORES;
  constexpr uint32_t line_size = VX_CFG_L2_WORD_SIZE;
  constexpr uint32_t lines = 3;
  constexpr uint32_t dcr = VX_DCR_DXA_DESC_BASE;
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_LO_OFF, 16 * line_size);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_HI_OFF, 0);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_SIZE0_OFF, lines * line_size);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_META_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_ESTRIDE0_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_TILESIZE01_OFF, lines * line_size);

  uint64_t now = 0;
  auto issue = [&](uint64_t uuid) {
    DxaReq req{};
    req.core = core;
    req.uuid = uuid;
    req.desc_slot = 0;
    req.cta_mask = 1;
    req.smem_addr = uint32_t(uuid % 4) * 4 * line_size;
    driver->req_out.send(req);
  };
  // Reads left unanswered, and answers waiting for their port (one a cycle).
  std::vector<std::pair<uint32_t, MemReq>> held;
  std::deque<MemReq> answers[workers];
  auto answer_one = [&]() {
    for (uint32_t p = 0; p < workers; ++p) {
      if (!answers[p].empty() && !driver->rsp_out.at(p).full()) {
        auto &read = answers[p].front();
        driver->rsp_out.at(p).send(MemRsp(read.tag, 0, 1, make_response_data(uint8_t(read.uuid))));
        answers[p].pop_front();
      }
    }
  };
  // The port and cycle of each request's first read (a worker may start a
  // staged transfer while its running one still waits, in a second context).
  constexpr uint64_t kUuids = 32;
  std::vector<int> port_of(kUuids, -1);
  std::vector<uint64_t> read_at(kUuids, 0);
  // Ticks `cycles` cycles; returns the port of `uuid`'s first read so far,
  // or -1. Reads of `hold` stay unanswered, the rest are answered.
  auto first_read = [&](uint64_t uuid, uint32_t cycles, uint64_t hold) {
    for (uint32_t i = 0; i < cycles; ++i) {
      answer_one();
      tick();
      ++now;
      for (uint32_t p = 0; p < workers; ++p) {
        MemReq read;
        while (pop_front(sink->gmem.at(p), &read)) {
          if (read.uuid < kUuids && port_of[read.uuid] < 0) {
            port_of[read.uuid] = int(p);
            read_at[read.uuid] = now;
          }
          if (read.uuid == hold) {
            held.push_back({p, read});
          } else {
            answers[p].push_back(read);
          }
        }
      }
    }
    return port_of.at(uuid);
  };
  auto release = [&]() {
    for (auto &r : held) {
      answers[r.first].push_back(r.second);
    }
    held.clear();
  };
  constexpr uint64_t kDrain = kUuids - 1; // a uuid never issued

  if constexpr (workers == 4) {
    // The turn from worker 3 (reset) goes 0, 1, 2; worker 2's reads stay
    // unanswered, so it keeps running; then 3, 0, 1, and after worker 1 the
    // first idle worker above it is worker 3.
    int turns[7];
    for (uint32_t n = 0; n < 7; ++n) {
      issue(1 + n);
      turns[n] = first_read(1 + n, 60, 3);
      first_read(kDrain, 200, 3);
    }
    std::cout << "worker 2 running: requests read on ports";
    for (int t : turns) {
      std::cout << " " << t;
    }
    std::cout << std::endl;
    const int expect[7] = {0, 1, 2, 3, 0, 1, 3};
    for (uint32_t n = 0; n < 7; ++n) {
      if (turns[n] != expect[n]) {
        fail("the turn goes to the first idle worker above the last one picked");
      }
    }
    release();
    first_read(kDrain, 200, 0);
    return;
  }

  // Worker 0 takes the first request; its reads stay unanswered, so its
  // transfer runs on.
  issue(1);
  if (first_read(1, 60, 1) != 0) {
    fail("the first request must go to worker 0");
  }
  issue(2);
  tick();
  ++now;
  issue(3);
  const int second = first_read(2, 60, 1);
  std::cout << "busy worker 0: second request reads on port " << second << std::endl;
  if (second != 1) {
    fail("a request queued behind a running transfer while a worker was idle");
  }
  release();
  if (first_read(3, 200, 0) != 0) {
    fail("the third request must take worker 0's free slot");
  }
  first_read(kDrain, 200, 0);

  // Both idle each time: turns from the last worker picked (worker 0).
  int turns[3];
  for (uint32_t n = 0; n < 3; ++n) {
    issue(4 + n);
    turns[n] = first_read(4 + n, 60, 0);
    first_read(kDrain, 200, 0);
  }
  std::cout << "both idle: requests read on ports " << turns[0] << ", " << turns[1] << ", " << turns[2] << std::endl;
  if (turns[0] != 1 || turns[1] != 0 || turns[2] != 1) {
    fail("equally loaded workers must take turns");
  }

  // The turn is at worker 1. A goes to worker 0; B to worker 1, whose reads
  // stay unanswered; C to worker 0, so the turn is at worker 0 with worker 1
  // busy; D then goes to the idle worker 0, where the turn alone gives 1.
  int abcd[4];
  for (uint32_t n = 0; n < 4; ++n) {
    issue(8 + n);
    abcd[n] = first_read(8 + n, 60, 9);
    first_read(kDrain, 200, 9);
  }
  std::cout << "worker 1 busy: requests read on ports " << abcd[0] << ", " << abcd[1] << ", " << abcd[2] << ", "
            << abcd[3] << std::endl;
  if (abcd[0] != 0 || abcd[1] != 1 || abcd[2] != 0) {
    fail("A, B, C must go to workers 0, 1, 0");
  }
  if (abcd[3] != 0) {
    fail("an idle worker comes before the turn");
  }
  release();
  first_read(kDrain, 200, 0);

  // Three requests a cycle apart find both workers idle: the first two take
  // the two slots, and the third waits until the first slot frees, when its
  // transfer starts after set-up. The third then reads a fixed number of
  // cycles after the first, which counts the cycle a freed slot waits before
  // the registered pick offers it a request.
  issue(12);
  tick();
  ++now;
  issue(13);
  tick();
  ++now;
  issue(14);
  first_read(14, 200, kDrain);
  std::cout << "three back to back: ports " << port_of[12] << ", " << port_of[13] << ", " << port_of[14]
            << "; third reads " << (read_at[14] - read_at[12]) << " cycles after the first" << std::endl;
  if (port_of[12] != 1 || port_of[13] != 0 || port_of[14] != 1) {
    fail("three back to back must go to workers 1, 0, 1");
  }
  if (read_at[14] - read_at[12] != 9) {
    fail("a freed setup slot is offered a request the cycle after the pick sees it free");
  }
  release();
  first_read(kDrain, 200, 0);
}

} // namespace

int main() {
  Processor processor;
  auto *core = processor.get_first_core();
  auto dxa = DxaCore::Create("dxa_ooo_test", nullptr);
  auto driver = Driver::Create("driver");
  auto sink = Sink::Create("sink", uint32_t(dxa->gmem_req_out.size()),
                           uint32_t(dxa->lmem_req_out.size()));

  driver->req_out.bind(&dxa->dxa_req_in.at(0));
  for (uint32_t i = 0; i < dxa->gmem_rsp_in.size(); ++i) {
    driver->rsp_out.at(i).bind(dxa->gmem_rsp_in.at(i));
  }
  for (uint32_t i = 0; i < dxa->gmem_req_out.size(); ++i) {
    dxa->gmem_req_out.at(i)->bind(&sink->gmem_in.at(i));
  }
  for (uint32_t i = 0; i < dxa->lmem_req_out.size(); ++i) {
    dxa->lmem_req_out.at(i).bind(&sink->lmem_in.at(i));
  }

  auto direct = PortProbe::Create("direct", false);
  auto noc = PortProbe::Create("noc", true);
  SimPlatform::instance().reset();

  direct->offer(0);
  noc->offer(0);
  tick();
  if (direct->result.empty() || noc->result.empty()) {
    fail("socket merge must cross the boundary in one cycle");
  }
  direct->offer(1);
  noc->offer(1);
  tick();
  if (noc->result.size() != 2) {
    fail("NoC request buffer must accept two consecutive grants");
  }
  noc->offer(1);
  tick();
  noc->offer(0);
  tick();
  if (noc->result.pop().tag != 0 || noc->result.pop().tag != 1) {
    fail("stalled NoC requests were reordered");
  }
  tick(4);
  if (noc->result.size() != 2 || noc->result.pop().tag != 0 || noc->result.pop().tag != 1) {
    fail("NoC merge must arbitrate when a credit returns");
  }
  direct->offer(0);
  tick();
  direct->result.pop();
  tick(3);
  if (direct->result.empty() || direct->result.pop().tag != 1) {
    fail("stalled DXA grant was displaced by D-cache");
  }
  tick(3);
  if (direct->result.empty() || direct->result.pop().tag != 0) {
    fail("D-cache did not follow the held DXA request");
  }

  if constexpr ((VX_CFG_NUM_DXA_CORES == 2 || VX_CFG_NUM_DXA_CORES == 4) && VX_CFG_DXA_MEM_PORTS == VX_CFG_NUM_DXA_CORES && VX_CFG_DXA_PREFER_IDLE && !VX_CFG_DXA_LMEM_ROW) {
    test_dispatch_balance(dxa.get(), driver.get(), sink.get(), core);
    std::cout << "PASSED" << std::endl;
    return 0;
  }

  // The row cases take a bank row of two lines.
  if constexpr (VX_CFG_DXA_LMEM_ROW && !VX_CFG_DXA_PREFER_IDLE && VX_CFG_NUM_DXA_CORES == 1
                && DxaCore::LMEM_ROW_SIZE == 2 * VX_CFG_L2_WORD_SIZE) {
    test_row_wait(dxa.get(), driver.get(), sink.get(), core);
    std::cout << "PASSED" << std::endl;
    return 0;
  }

  constexpr uint32_t slot = 0;
  constexpr uint32_t line_size = VX_CFG_L2_WORD_SIZE;
  constexpr uint32_t transfer_size = 3 * line_size;
  constexpr uint32_t gmem_base = 16 * line_size;
  constexpr uint32_t smem_base = 8 * line_size;
  constexpr uint32_t dcr = VX_DCR_DXA_DESC_BASE + slot * VX_DCR_DXA_DESC_STRIDE;
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_LO_OFF, gmem_base);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_HI_OFF, 0);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_SIZE0_OFF, transfer_size);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_META_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_ESTRIDE0_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_TILESIZE01_OFF, transfer_size);

  DxaReq req{};
  req.core = core;
  req.uuid = 1;
  req.desc_slot = slot;
  req.cta_mask = 1;
  req.smem_addr = smem_base;
  driver->req_out.send(req);

  if constexpr (VX_CFG_DXA_MEM_PORTS == 2 && VX_CFG_DXA_PREFER_IDLE && VX_CFG_DXA_LMEM_ROW) {
    tick();
    req.uuid = 2;
    req.smem_addr += 5 * line_size;
    driver->req_out.send(req);
    uint32_t first[2] = {};
    // Cycle zero is the first request fire at the DXA input.
    for (uint32_t cycle = 0; cycle < 100; ++cycle) {
      tick();
      for (unsigned i = 0; i < 2; ++i) {
        if (!first[i] && !sink->gmem.at(i).empty()) {
          first[i] = cycle;
        }
      }
    }
    if (!first[0] || !first[1]) {
      fail("missing first read on a worker");
    }
    for (unsigned i = 0; i < 2; ++i) {
      auto &read = sink->gmem.at(i).front();
      driver->rsp_out.at(i).send(MemRsp(read.tag, 0, 1, make_response_data(0xaa)));
    }
    // Each worker's beat is a lone, non-final part of a row as wide as the
    // bank row; it waits for nothing and goes with the other worker's beat.
    tick(8 + 64);
    auto writes = dxa->perf_stats().lmem_writes;
    std::cout << "First read cycles " << first[0] << " " << first[1] << ", worker writes " << writes << std::endl;
    if (first[0] != 10 || first[1] != 12) {
      fail("unexpected descriptor fetch or setup latency");
    }
    if (sink->lmem.at(0).size() != 1 || sink->lmem.at(1).size() != 1 || writes != 2) {
      fail("two packed worker writes must both count");
    }
    std::cout << "PASSED" << std::endl;
    return 0;
  }

  std::vector<MemReq> reads;
  for (uint32_t i = 0; i < 100 && reads.size() < 3; ++i) {
    tick();
    MemReq read;
    if (pop_front(sink->gmem.at(0), &read)) {
      reads.push_back(read);
    }
  }

  if (reads.size() != 3)
    fail("expected exactly three GMEM reads");
  if (reads.at(0).addr != gmem_base ||
      reads.at(1).addr != gmem_base + line_size ||
      reads.at(2).addr != gmem_base + 2 * line_size)
    fail("unexpected GMEM request addresses");

  // A single context reserves completion for the last issued line.
  // Multiple contexts complete on the last outstanding line instead.
  constexpr bool deferred = VX_CFG_DXA_CONTEXTS == 1;
  send_response(driver.get(), reads.at(2), 0xcc);
  if constexpr (deferred) {
    tick(8);
    if (!sink->lmem.at(0).empty())
      fail("last response drained before older outstanding requests");
  } else {
    check_line(sink.get(), smem_base + 2 * line_size, 0xcc, false);
  }

  send_response(driver.get(), reads.at(1), 0xbb);
  check_line(sink.get(), smem_base + line_size, 0xbb, false);
  send_response(driver.get(), reads.at(0), 0xaa);
  check_line(sink.get(), smem_base, 0xaa, !deferred);
  if constexpr (deferred) {
    check_line(sink.get(), smem_base + 2 * line_size, 0xcc, true);
  }
  tick(8);
  if (!sink->lmem.at(0).empty() || !sink->gmem.at(0).empty())
    fail("unexpected extra DXA traffic");

  std::cout << "PASSED" << std::endl;
  return 0;
}
