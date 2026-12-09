// Copyright © 2019-2026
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

// VX_mem_wrsp under random traffic: reads, plain writes and writes that ask
// for an acknowledgement, a memory that answers reads after a random delay,
// and a response port whose ready drops at random. Every read gets its own
// data once, every acknowledged write one acknowledgement, a plain write
// nothing, and a response the port does not take holds its tag and data
// until it is taken (V-HS-2).

#include "VVX_mem_wrsp_top.h"
#include "vl_simulator.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  size_t cycles = 200000;
  if (argc > 1) {
    long v = std::strtol(argv[1], nullptr, 10);
    if (v > 0) {
      cycles = size_t(v);
    }
  }
  vl_simulator<VVX_mem_wrsp_top> sim;
  std::mt19937_64 rng(0x5eed);
  auto chance = [&](int pct) { return int(rng() % 100) < pct; };

  sim->in_req_valid = 0;
  sim->in_rsp_ready = 0;
  sim->out_req_ready = 0;
  sim->out_rsp_valid = 0;
  uint64_t ticks = sim.reset(0);

  // tag -> what the response must be: 1 read, 2 acknowledgement; 0 free
  int expect[256] = {};
  uint32_t data_of[256] = {};
  struct MemRsp {
    uint64_t ready;
    uint8_t tag;
    uint32_t data;
  };
  std::deque<MemRsp> mem; // read responses in order
  bool req_held = false;
  uint8_t req_tag = 0;
  bool req_rw = false, req_wrsp = false;
  bool stalled = false;
  uint8_t stall_tag = 0;
  uint32_t stall_data = 0;
  size_t errors = 0, stalls = 0, stalls_mixed = 0, reads = 0, acks = 0, plain = 0;
  auto fail = [&](size_t c, const char *what) {
    if (errors < 16) {
      std::printf("cycle %zu: %s\n", c, what);
    }
    ++errors;
  };

  for (size_t c = 0; c < cycles; ++c) {
    // the upstream holds a request until it is taken
    if (!req_held && c + 2000 < cycles && chance(60)) {
      uint8_t t = uint8_t(rng());
      if (expect[t] == 0) {
        req_held = true;
        req_tag = t;
        req_rw = chance(50);
        req_wrsp = req_rw && chance(70);
      }
    }
    sim->in_req_valid = req_held;
    sim->in_req_rw = req_rw;
    sim->in_req_wrsp = req_wrsp;
    sim->in_req_tag = req_tag;
    sim->out_req_ready = chance(80);
    sim->in_rsp_ready = chance(55);
    const bool mem_valid = !mem.empty() && mem.front().ready <= c;
    sim->out_rsp_valid = mem_valid;
    sim->out_rsp_tag = mem_valid ? mem.front().tag : 0;
    sim->out_rsp_data = mem_valid ? mem.front().data : 0;
    sim->eval();

    // a response the port did not take last cycle is presented again, unchanged
    if (stalled) {
      if (!sim->in_rsp_valid) {
        fail(c, "a stalled response was withdrawn");
      } else if (sim->in_rsp_tag != stall_tag || (expect[stall_tag] == 1 && sim->in_rsp_data != stall_data)) {
        fail(c, "a stalled response changed");
      }
    }
    if (sim->in_rsp_valid) {
      const uint8_t t = sim->in_rsp_tag;
      if (sim->in_rsp_ready) {
        if (expect[t] == 0) {
          fail(c, "a response nothing asked for");
        } else if (expect[t] == 1 && sim->in_rsp_data != data_of[t]) {
          fail(c, "a read response with the wrong data");
        }
        reads += (expect[t] == 1);
        acks += (expect[t] == 2);
        expect[t] = 0;
        stalled = false;
      } else {
        if (!stalled) {
          ++stalls;
        } else if (expect[t] == 2 && mem_valid) {
          ++stalls_mixed; // a held acknowledgement with a read response waiting behind it
        }
        stalled = true;
        stall_tag = t;
        stall_data = sim->in_rsp_data;
      }
    } else {
      stalled = false;
    }

    if (sim->in_req_valid && sim->in_req_ready) {
      req_held = false;
      expect[req_tag] = !req_rw ? 1 : (req_wrsp ? 2 : 0);
      plain += (req_rw && !req_wrsp);
    }
    if (sim->out_req_valid && sim->out_req_ready) {
      if (sim->out_req_wrsp) {
        fail(c, "the acknowledgement request reached memory");
      }
      if (!sim->out_req_rw) {
        const uint32_t d = uint32_t(rng());
        data_of[sim->out_req_tag] = d;
        mem.push_back({c + 1 + rng() % 6, uint8_t(sim->out_req_tag), d});
      }
    }
    if (mem_valid && sim->out_rsp_ready) {
      mem.pop_front();
    }
    ticks = sim.step(ticks, 2);
  }
  size_t left = 0;
  for (int t = 0; t < 256; ++t) {
    left += (expect[t] != 0);
  }
  if (left != 0) {
    fail(cycles, "responses never came");
  }
  std::printf("reads=%zu acks=%zu plain_writes=%zu stalls=%zu ack_stalls_with_a_read_waiting=%zu errors=%zu\n",
              reads, acks, plain, stalls, stalls_mixed, errors);
  if (stalls_mixed == 0) {
    std::printf("FAILED: no acknowledgement stalled with a read response waiting\n");
    return 1;
  }
  std::printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
