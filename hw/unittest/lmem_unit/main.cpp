// Copyright © 2019-2023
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

// The warp-wide local memory's pass timing, on LSU block 0 of the configured
// unit. Lanes on one bank and different words go in separate passes, one
// response each:
// - a two-pass read: the second pass follows the first at once, so its
//   response comes the cycle after the first's;
// - a three-pass read: the second pass at once, the third after a cycle that
//   finds its winners;
// - a read lane that shares its word with a first-pass winner goes with it;
// - back-to-back two-pass reads keep one pass a cycle.
// Every response's lanes and data are checked against the words stored first.

#include "VVX_lmem_unit_top.h"
#include "VX_config.h"
#include "vl_simulator.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <type_traits>
#include <vector>

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif
#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

static uint64_t timestamp = 0;
static bool trace_en = false;

double sc_time_stamp() { return timestamp; }
bool sim_trace_enabled() { return trace_en; }
void sim_trace_enable(bool e) { trace_en = e; }

static constexpr uint32_t clog2(uint64_t x) {
  uint32_t n = 0;
  while ((uint64_t(1) << n) < x) {
    ++n;
  }
  return n;
}

// VX_lmem_unit_top's shape, from the configuration it is built with.
static constexpr uint32_t kLanes = VX_CFG_NUM_LSU_LANES;
static constexpr uint32_t kBanks = VX_CFG_LMEM_NUM_BANKS;
static constexpr uint32_t kWord = VX_CFG_XLEN / 8;
static constexpr uint32_t kAddrW = clog2(uint64_t(VX_CFG_LMEM_SIZE) / kWord);
static constexpr uint32_t kDataW = kWord * 8;
static constexpr uint64_t kDataMask = (kDataW == 64) ? ~uint64_t(0) : ((uint64_t(1) << kDataW) - 1);

// Bit fields of a port, narrow (an integer) or wide (VlWide).
template <typename T>
static typename std::enable_if<std::is_integral<T>::value>::type
set_bits(T &sig, uint32_t lsb, uint32_t width, uint64_t value) {
  for (uint32_t b = 0; b < width; ++b) {
    T bit = T(1) << (lsb + b);
    sig = ((value >> b) & 1) ? T(sig | bit) : T(sig & ~bit);
  }
}

template <std::size_t N>
static void set_bits(VlWide<N> &sig, uint32_t lsb, uint32_t width, uint64_t value) {
  for (uint32_t b = 0; b < width; ++b) {
    uint32_t i = lsb + b;
    uint32_t bit = 1u << (i % 32);
    sig[i / 32] = ((value >> b) & 1) ? (sig[i / 32] | bit) : (sig[i / 32] & ~bit);
  }
}

template <typename T>
static typename std::enable_if<std::is_integral<T>::value, uint64_t>::type
get_bits(const T &sig, uint32_t lsb, uint32_t width) {
  return (uint64_t(sig) >> lsb) & ((width == 64) ? ~uint64_t(0) : ((uint64_t(1) << width) - 1));
}

template <std::size_t N>
static uint64_t get_bits(const VlWide<N> &sig, uint32_t lsb, uint32_t width) {
  uint64_t v = 0;
  for (uint32_t b = 0; b < width; ++b) {
    uint32_t i = lsb + b;
    v |= uint64_t((sig[i / 32] >> (i % 32)) & 1) << b;
  }
  return v;
}

struct Req {
  bool rw = false;
  uint32_t mask = 0;
  uint32_t tag = 0;
  std::vector<uint32_t> addr = std::vector<uint32_t>(kLanes, 0);
  std::vector<uint64_t> data = std::vector<uint64_t>(kLanes, 0);
};

struct Rsp {
  uint64_t cycle;
  uint32_t mask;
  uint32_t tag;
  std::vector<uint64_t> data;
};

static vl_simulator<VVX_lmem_unit_top> sim;
static uint64_t tick = 0;
static uint64_t cycle = 0;
static uint32_t errors = 0;
static std::deque<Req> todo;
static std::vector<uint64_t> fires;
static std::vector<Rsp> rsps;

static uint64_t pattern(uint32_t word) {
  return (0x5a5a000000000000ull ^ (uint64_t(word) * 0x0001000100010001ull) ^ 0x1234) & kDataMask;
}

static void step() {
  // block 0 presents the head request until the unit takes it
  sim->req_valid = 0;
  if (!todo.empty()) {
    const Req &r = todo.front();
    set_bits(sim->req_valid, 0, 1, 1);
    set_bits(sim->req_rw, 0, 1, r.rw);
    set_bits(sim->req_mask, 0, kLanes, r.mask);
    set_bits(sim->req_tag, 0, 2, r.tag);
    for (uint32_t i = 0; i < kLanes; ++i) {
      set_bits(sim->req_addr, i * kAddrW, kAddrW, r.addr[i]);
      set_bits(sim->req_data, i * kDataW, kDataW, r.data[i]);
      set_bits(sim->req_byteen, i * kWord, kWord, r.rw ? ((uint64_t(1) << kWord) - 1) : 0);
    }
  }
  set_bits(sim->rsp_ready, 0, 1, 1);
  sim->eval();
  if (!todo.empty() && (sim->req_ready & 1)) {
    if (!todo.front().rw) {
      fires.push_back(cycle);
    }
    todo.pop_front();
  }
  if (sim->rsp_valid & 1) {
    Rsp r;
    r.cycle = cycle;
    r.mask = uint32_t(get_bits(sim->rsp_mask, 0, kLanes));
    r.tag = uint32_t(get_bits(sim->rsp_tag, 0, 2));
    for (uint32_t i = 0; i < kLanes; ++i) {
      r.data.push_back(get_bits(sim->rsp_data, i * kDataW, kDataW));
    }
    rsps.push_back(r);
  }
  tick = sim.step(tick, 2);
  ++cycle;
}

// Run until the requests are taken and 64 cycles more; a unit that stops
// taking them for 10,000 cycles fails the test.
static void drain() {
  for (uint32_t n = 0; n < 64 || !todo.empty(); ++n) {
    if (n == 10000) {
      std::printf("FAILED: a request not taken in %u cycles\n", n);
      std::exit(1);
    }
    step();
  }
}

static void store(uint32_t word) {
  Req r;
  r.rw = true;
  r.mask = 1;
  r.addr[0] = word;
  r.data[0] = pattern(word);
  todo.push_back(r);
}

static Req read(const std::vector<uint32_t> &words, uint32_t tag) {
  Req r;
  r.tag = tag;
  for (uint32_t i = 0; i < words.size(); ++i) {
    r.mask |= 1u << i;
    r.addr[i] = words[i];
  }
  return r;
}

// Run reads and check: each response's lanes against `masks` in order, its
// data against the stored words, and the cycles between a read's responses
// against `gaps`.
static void check(const char *name, const std::vector<Req> &reads, const std::vector<uint32_t> &masks,
                  const std::vector<uint32_t> &gaps) {
  rsps.clear();
  fires.clear();
  for (auto &r : reads) {
    todo.push_back(r);
  }
  drain();
  const uint32_t per = masks.size();
  if (rsps.size() != per * reads.size()) {
    std::printf("%s: %zu responses, expected %zu\n", name, rsps.size(), per * reads.size());
    ++errors;
    return;
  }
  for (uint32_t q = 0; q < reads.size(); ++q) {
    for (uint32_t p = 0; p < per; ++p) {
      const Rsp &r = rsps[q * per + p];
      if (r.mask != masks[p] || r.tag != reads[q].tag) {
        std::printf("%s: read %u response %u lanes %x tag %u, expected %x tag %u\n", name, q, p, r.mask,
                    r.tag, masks[p], reads[q].tag);
        ++errors;
      }
      for (uint32_t i = 0; i < kLanes; ++i) {
        if (((r.mask >> i) & 1) && r.data[i] != pattern(reads[q].addr[i])) {
          std::printf("%s: read %u lane %u data %016lx, expected %016lx\n", name, q, i,
                      (unsigned long)r.data[i], (unsigned long)pattern(reads[q].addr[i]));
          ++errors;
        }
      }
      if (p > 0 && r.cycle - rsps[q * per + p - 1].cycle != gaps[p - 1]) {
        std::printf("%s: read %u response %u %lu cycles after the one before, expected %u\n", name, q, p,
                    (unsigned long)(r.cycle - rsps[q * per + p - 1].cycle), gaps[p - 1]);
        ++errors;
      }
    }
  }
  std::printf("%s: %zu reads, first taken at %lu, last response at %lu (%lu cycles)\n", name, reads.size(),
              (unsigned long)fires.front(), (unsigned long)rsps.back().cycle,
              (unsigned long)(rsps.back().cycle - fires.front()));
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  static_assert(kLanes >= 2, "the pass tests need two lanes");

  sim->req_valid = 0;
  sim->dma_wr_valid = 0;
  sim->dma_req_valid = 0;
  sim->dma_rsp_ready = 1;
  set_bits(sim->rsp_ready, 0, 1, 1);
  tick = sim.reset(tick);
  for (uint32_t n = 0; n < 4; ++n) {
    step();
  }

  // Words 0, B, 2B, 1, B + 1 (B banks): 0, B and 2B share bank 0.
  const uint32_t B = kBanks;
  for (uint32_t w : {0u, B, 2 * B, 1u, B + 1}) {
    store(w);
  }
  drain();
  rsps.clear();

  check("two-pass", {read({0, B}, 1)}, {0x1, 0x2}, {1});
  if (kLanes >= 3) {
    check("three-pass", {read({0, B, 2 * B}, 2)}, {0x1, 0x2, 0x4}, {1, 2});
    check("joined read", {read({0, B, 0}, 3)}, {0x5, 0x2}, {1});
  }
  std::vector<Req> burst;
  for (uint32_t q = 0; q < 8; ++q) {
    burst.push_back(read({1, B + 1}, q & 3));
  }
  check("back-to-back", burst, {0x1, 0x2}, {1});
  // one pass a cycle: the last read's second response two cycles after the
  // one before it
  if (rsps.size() == 16 && rsps[15].cycle - rsps[13].cycle != 2) {
    std::printf("back-to-back: the last two reads' second responses %lu cycles apart, expected 2\n",
                (unsigned long)(rsps[15].cycle - rsps[13].cycle));
    ++errors;
  }

  if (errors) {
    std::printf("FAILED: %u errors\n", errors);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
