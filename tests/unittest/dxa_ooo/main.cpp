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
    // Each worker's beat is a lone, non-final part of a row, so its row
    // buffer holds it up to DXA_ROW_HOLD (64) cycles for more of the row.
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
