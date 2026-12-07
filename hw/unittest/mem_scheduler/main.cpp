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

// VX_mem_scheduler in whole-response mode (RSP_PARTIAL=0) under random read
// traffic: four lanes over two memory channels, so a request splits into two
// batches, a memory that answers fragments out of order after a random delay,
// and a response port whose ready drops at random. Every request gets one
// response, with its own mask and each lane's word, and a response the port
// does not take holds its tag, mask and data until it is taken (V-HS-2).

#include "VVX_mem_scheduler.h"
#include "vl_simulator.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int kLanes = 4;      // CORE_REQS
constexpr int kChannels = 2;   // MEM_CHANNELS
constexpr int kAddrBits = 30;  // ADDR_WIDTH
constexpr int kTags = 256;     // TAG_WIDTH = 8

uint32_t word_of(uint32_t addr) {
  uint32_t x = addr * 0x9e3779b1u;
  return x ^ (x >> 15);
}

template <typename W>
void set_field(W& w, int lsb, int width, uint32_t value) {
  for (int b = 0; b < width; ++b) {
    const int bit = lsb + b;
    const uint32_t m = 1u << (bit % 32);
    if ((value >> b) & 1) {
      w[bit / 32] |= m;
    } else {
      w[bit / 32] &= ~m;
    }
  }
}

template <typename W>
uint32_t get_field(const W& w, int lsb, int width) {
  uint32_t v = 0;
  for (int b = 0; b < width; ++b) {
    const int bit = lsb + b;
    v |= ((w[bit / 32] >> (bit % 32)) & 1u) << b;
  }
  return v;
}

struct Request {
  bool live = false;
  uint8_t mask = 0;
  uint32_t addr[kLanes] = {};
};

struct MemRsp {
  uint64_t ready;
  uint8_t tag;
  uint8_t mask;
  uint64_t data;
};

} // namespace

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  size_t cycles = 200000;
  if (argc > 1) {
    long v = std::strtol(argv[1], nullptr, 10);
    if (v > 0) {
      cycles = size_t(v);
    }
  }
  vl_simulator<VVX_mem_scheduler> sim;
  std::mt19937_64 rng(0x5eed);
  auto chance = [&](int pct) { return int(rng() % 100) < pct; };

  sim->core_req_valid = 0;
  sim->core_req_rw = 0;
  sim->core_req_byteen = 0xffff;
  sim->core_rsp_ready = 0;
  sim->mem_req_ready = 0;
  sim->mem_rsp_valid = 0;
  uint64_t ticks = sim.reset(0);

  Request reqs[kTags];
  std::vector<MemRsp> mem;
  int pick = -1;
  bool req_held = false;
  uint8_t req_tag = 0;
  Request req_next;
  bool stalled = false;
  uint8_t stall_tag = 0, stall_mask = 0;
  uint32_t stall_data[kLanes] = {};
  size_t errors = 0, rsps = 0, stalls = 0, split = 0;
  auto fail = [&](size_t c, const char *what) {
    if (errors < 16) {
      std::printf("cycle %zu: %s\n", c, what);
    }
    ++errors;
  };

  for (size_t c = 0; c < cycles; ++c) {
    // the core holds a request until it is taken
    if (!req_held && c + 2000 < cycles && chance(60)) {
      const uint8_t t = uint8_t(rng());
      if (!reqs[t].live) {
        req_held = true;
        req_tag = t;
        req_next.mask = uint8_t(1 + rng() % ((1 << kLanes) - 1));
        for (int l = 0; l < kLanes; ++l) {
          req_next.addr[l] = uint32_t(rng()) & ((1u << kAddrBits) - 1);
        }
      }
    }
    sim->core_req_valid = req_held;
    sim->core_req_mask = req_next.mask;
    sim->core_req_tag = req_tag;
    for (int l = 0; l < kLanes; ++l) {
      set_field(sim->core_req_addr, l * kAddrBits, kAddrBits, req_next.addr[l]);
      set_field(sim->core_req_data, l * 32, 32, 0);
    }
    sim->core_rsp_ready = chance(50);
    sim->mem_req_ready = chance(80);

    // memory answers any fragment whose delay has passed, in any order, and
    // holds the one it presents until it is taken
    if (pick < 0) {
      for (size_t i = 0; i < mem.size(); ++i) {
        if (mem[i].ready <= c && (pick < 0 || chance(50))) {
          pick = int(i);
        }
      }
    }
    sim->mem_rsp_valid = (pick >= 0);
    sim->mem_rsp_tag = pick >= 0 ? mem[pick].tag : 0;
    sim->mem_rsp_mask = pick >= 0 ? mem[pick].mask : 0;
    sim->mem_rsp_data = pick >= 0 ? mem[pick].data : 0;
    sim->eval();

    // a response the port did not take last cycle is presented again, unchanged
    if (stalled) {
      bool same = sim->core_rsp_valid && sim->core_rsp_tag == stall_tag
               && sim->core_rsp_mask == stall_mask;
      for (int l = 0; same && l < kLanes; ++l) {
        same = !((stall_mask >> l) & 1)
            || get_field(sim->core_rsp_data, l * 32, 32) == stall_data[l];
      }
      if (!same) {
        fail(c, "a stalled response changed");
      }
    }
    if (sim->core_rsp_valid) {
      // every cycle it is presented, a response carries its request's mask
      // and each lane's own word
      const uint8_t t = sim->core_rsp_tag;
      const Request& r = reqs[t];
      if (!r.live) {
        fail(c, "a response nothing asked for");
      } else if (sim->core_rsp_mask != r.mask || !sim->core_rsp_sop || !sim->core_rsp_eop) {
        fail(c, "a response that is not the whole request");
      } else {
        for (int l = 0; l < kLanes; ++l) {
          if (((r.mask >> l) & 1)
           && get_field(sim->core_rsp_data, l * 32, 32) != word_of(r.addr[l])) {
            fail(c, "a response lane with the wrong word");
            break;
          }
        }
      }
      if (sim->core_rsp_ready) {
        reqs[t].live = false;
        ++rsps;
        stalled = false;
      } else {
        stalls += !stalled;
        stalled = true;
        stall_tag = t;
        stall_mask = sim->core_rsp_mask;
        for (int l = 0; l < kLanes; ++l) {
          stall_data[l] = get_field(sim->core_rsp_data, l * 32, 32);
        }
      }
    } else {
      stalled = false;
    }

    if (sim->core_req_valid && sim->core_req_ready) {
      req_held = false;
      reqs[req_tag] = req_next;
      reqs[req_tag].live = true;
      split += ((req_next.mask & 0x3) != 0) && ((req_next.mask & 0xc) != 0);
    }
    if (sim->mem_req_valid && sim->mem_req_ready) {
      if (sim->mem_req_rw) {
        fail(c, "a write reached memory");
      }
      const uint64_t addrs = sim->mem_req_addr;
      uint64_t data = 0;
      for (int ch = 0; ch < kChannels; ++ch) {
        const uint32_t a = uint32_t(addrs >> (ch * kAddrBits)) & ((1u << kAddrBits) - 1);
        data |= uint64_t(word_of(a)) << (ch * 32);
      }
      mem.push_back({c + 1 + rng() % 8, uint8_t(sim->mem_req_tag),
                     uint8_t(sim->mem_req_mask), data});
    }
    if (pick >= 0 && sim->mem_rsp_ready) {
      mem.erase(mem.begin() + pick);
      pick = -1;
    }
    ticks = sim.step(ticks, 2);
  }
  size_t left = 0;
  for (int t = 0; t < kTags; ++t) {
    left += reqs[t].live;
  }
  if (left != 0) {
    fail(cycles, "responses never came");
  }
  std::printf("responses=%zu split_requests=%zu stalls=%zu errors=%zu\n",
              rsps, split, stalls, errors);
  if (split == 0 || stalls == 0) {
    std::printf("FAILED: no split request or no stalled response\n");
    return 1;
  }
  std::printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
