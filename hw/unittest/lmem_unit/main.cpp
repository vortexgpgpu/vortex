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
// - a read lane that shares its word with a first-pass winner goes with it,
//   and the next read's first pass follows at once;
// - back-to-back two-pass reads keep one pass a cycle.
// Every response's lanes and data are checked against the words stored first.
//
// With multi-request, two blocks' requests go as a pair: a store of a word on
// one block and, on the other, a read of that word and of another word on its
// bank. A read lane joins only a read winner of its word, so with the store
// first the read of the word goes in the second pass, at once, and the other
// word's in the third. Each run checks the order the data shows, and one run
// must put the store first.
//
// Beside DMA row reads kept valid every cycle (a tensor unit refilling its
// operands), block 0 lane 0 loads: a pass ready to go takes the banks before
// a waiting DMA request, at most PASS_BOUND (4) times in a row, so the
// longest DMA wait is exactly PASS_BOUND cycles; with atomics, an atomic add
// among the loads returns the old value, leaves the sum, and its two
// write-back cycles take neither a pass nor a DMA access.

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
static constexpr uint32_t kBlocks = VX_CFG_NUM_LSU_BLOCKS;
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
static typename std::enable_if<std::is_integral<T>::value>::type clear_bits(T &sig) {
  sig = 0;
}

template <std::size_t N>
static void clear_bits(VlWide<N> &sig) {
  for (std::size_t i = 0; i < N; ++i) {
    sig[i] = 0;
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
  bool amo = false; // an atomic (block 0 only): amo_op on lane 0
  uint32_t amo_op = 0;
  uint32_t mask = 0;
  uint32_t tag = 0;
  std::vector<uint32_t> addr = std::vector<uint32_t>(kLanes, 0);
  std::vector<uint64_t> data = std::vector<uint64_t>(kLanes, 0);
};

struct Rsp {
  uint32_t block;
  uint64_t cycle;
  uint32_t mask;
  uint32_t tag;
  std::vector<uint64_t> data;
};

// Built on first use, after main reads the command line, so that
// +verilator+rand+reset+2 randomizes the registers before reset.
static vl_simulator<VVX_lmem_unit_top> &sim() {
  static vl_simulator<VVX_lmem_unit_top> s;
  return s;
}
static uint64_t tick = 0;
static uint64_t cycle = 0;
static uint32_t errors = 0;
static std::deque<Req> todo[kBlocks];
static std::vector<uint64_t> fires;
static std::vector<Rsp> rsps;
static bool dma_fired = false;
static std::vector<uint64_t> dma_fires;    // cycles a DMA row read was taken
static std::vector<uint64_t> dma_wr_fires; // cycles a DMA row write was taken
static bool rsp_hold = false;              // the blocks do not take responses

static uint64_t pattern(uint32_t word) {
  return (0x5a5a000000000000ull ^ (uint64_t(word) * 0x0001000100010001ull) ^ 0x1234) & kDataMask;
}

static bool idle() {
  for (uint32_t k = 0; k < kBlocks; ++k) {
    if (!todo[k].empty()) {
      return false;
    }
  }
  return true;
}

static void step() {
  // each block presents its head request until the unit takes it; tags are
  // driven on block 0 only (its low two bits), the others' stay 0
  clear_bits(sim()->req_valid);
  clear_bits(sim()->req_tag);
  clear_bits(sim()->req_attr);
  for (uint32_t k = 0; k < kBlocks; ++k) {
    if (todo[k].empty()) {
      continue;
    }
    const Req &r = todo[k].front();
    set_bits(sim()->req_valid, k, 1, 1);
    set_bits(sim()->req_rw, k, 1, r.rw);
    set_bits(sim()->req_mask, k * kLanes, kLanes, r.mask);
    if (k == 0) {
      set_bits(sim()->req_tag, 0, 2, r.tag);
      // lane 0's attribute is the low field: amo_valid at bit 4, amo_op above
      set_bits(sim()->req_attr, 4, 1, r.amo);
      set_bits(sim()->req_attr, 5, 4, r.amo_op);
    }
    for (uint32_t i = 0; i < kLanes; ++i) {
      const uint32_t l = k * kLanes + i;
      set_bits(sim()->req_addr, l * kAddrW, kAddrW, r.addr[i]);
      set_bits(sim()->req_data, l * kDataW, kDataW, r.data[i]);
      set_bits(sim()->req_byteen, l * kWord, kWord, (r.rw || r.amo) ? ((uint64_t(1) << kWord) - 1) : 0);
    }
  }
  for (uint32_t k = 0; k < kBlocks; ++k) {
    set_bits(sim()->rsp_ready, k, 1, !rsp_hold);
  }
  sim()->eval();
  dma_fired = sim()->dma_req_valid && sim()->dma_req_ready;
  if (dma_fired) {
    dma_fires.push_back(cycle);
  }
  if (sim()->dma_wr_valid && sim()->dma_wr_ready) {
    dma_wr_fires.push_back(cycle);
  }
  for (uint32_t k = 0; k < kBlocks; ++k) {
    if (!todo[k].empty() && get_bits(sim()->req_ready, k, 1)) {
      if (!todo[k].front().rw) {
        fires.push_back(cycle);
      }
      todo[k].pop_front();
    }
  }
  for (uint32_t k = 0; k < kBlocks; ++k) {
    if (!get_bits(sim()->rsp_valid, k, 1)) {
      continue;
    }
    Rsp r;
    r.block = k;
    r.cycle = cycle;
    r.mask = uint32_t(get_bits(sim()->rsp_mask, k * kLanes, kLanes));
    r.tag = (k == 0) ? uint32_t(get_bits(sim()->rsp_tag, 0, 2)) : 0;
    for (uint32_t i = 0; i < kLanes; ++i) {
      r.data.push_back(get_bits(sim()->rsp_data, (k * kLanes + i) * kDataW, kDataW));
    }
    rsps.push_back(r);
  }
  tick = sim().step(tick, 2);
  ++cycle;
}

// Run until the requests are taken and 64 cycles more; a unit that stops
// taking them for 10,000 cycles fails the test.
static void drain() {
  for (uint32_t n = 0; n < 64 || !idle(); ++n) {
    if (n == 10000) {
      std::printf("FAILED: a request not taken in %u cycles\n", n);
      std::exit(1);
    }
    step();
  }
}

static Req store_req(uint32_t word, uint64_t value) {
  Req r;
  r.rw = true;
  r.mask = 1;
  r.addr[0] = word;
  r.data[0] = value;
  return r;
}

static void store(uint32_t word) {
  todo[0].push_back(store_req(word, pattern(word)));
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
    todo[0].push_back(r);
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

// One block's store of word w (value v) and the other block's read of w and
// x, on w's bank, arriving together so that the unit pairs them. The read's
// data tells the order. Store first: the store's pass, the read of w at once
// (v), the read of x a cycle later. Read first: the read of w, the read of x
// at once, then the store. Afterwards w reads v. Returns whether the store
// went first.
static bool pair_case(const char *name, uint32_t store_blk, uint32_t read_blk, uint32_t w, uint32_t x,
                      uint64_t v) {
  todo[0].push_back(store_req(w, pattern(w)));
  drain();
  rsps.clear();
  fires.clear();
  todo[store_blk].push_back(store_req(w, v));
  todo[read_blk].push_back(read({w, x}, 0));
  drain();
  std::vector<Rsp> got;
  for (auto &r : rsps) {
    if (r.block == read_blk) {
      got.push_back(r);
    }
  }
  bool store_first = false;
  if (got.size() != 2 || got[0].mask != 0x1 || got[1].mask != 0x2) {
    std::printf("%s: %zu read responses (lanes", name, got.size());
    for (auto &r : got) {
      std::printf(" %x", r.mask);
    }
    std::printf("), expected lanes 1 then 2\n");
    ++errors;
  } else {
    store_first = (got[0].data[0] == v);
    const uint64_t w_data = store_first ? v : pattern(w);
    const uint64_t gap = store_first ? 2 : 1;
    if (got[0].data[0] != w_data) {
      std::printf("%s: read of word %u %016lx, expected %016lx\n", name, w, (unsigned long)got[0].data[0],
                  (unsigned long)w_data);
      ++errors;
    }
    if (got[1].data[1] != pattern(x)) {
      std::printf("%s: read of word %u %016lx, expected %016lx\n", name, x, (unsigned long)got[1].data[1],
                  (unsigned long)pattern(x));
      ++errors;
    }
    if (got[1].cycle - got[0].cycle != gap) {
      std::printf("%s: store %s, read responses %lu cycles apart, expected %lu\n", name,
                  store_first ? "first" : "last", (unsigned long)(got[1].cycle - got[0].cycle),
                  (unsigned long)gap);
      ++errors;
    }
    std::printf("%s: store %s, read responses at %lu and %lu\n", name, store_first ? "first" : "last",
                (unsigned long)got[0].cycle, (unsigned long)got[1].cycle);
  }
  // the store landed
  rsps.clear();
  todo[0].push_back(read({w}, 0));
  drain();
  if (rsps.size() != 1 || rsps[0].data[0] != v) {
    std::printf("%s: word %u after the pair: %zu responses, data %016lx, expected %016lx\n", name, w,
                rsps.size(), rsps.empty() ? 0ul : (unsigned long)rsps[0].data[0], (unsigned long)v);
    ++errors;
  }
  return store_first;
}

// VX_lmem_unit's PASS_BOUND: the turns a waiting DMA request gives to passes
// in a row.
static constexpr uint32_t kPassBound = 4;
// A pass issued in cycle t reaches the banks in t + 1 and responds in t + 3.
static constexpr uint32_t kPassToRsp = 3;

// The longest run of cycles without an event, between two events.
static uint32_t longest_gap(const std::vector<uint64_t> &at) {
  uint32_t longest = 0;
  for (size_t i = 1; i < at.size(); ++i) {
    const uint32_t gap = uint32_t(at[i] - at[i - 1] - 1);
    longest = (gap > longest) ? gap : longest;
  }
  return longest;
}

// The longest run of cycles without a DMA read, between two reads.
static uint32_t longest_dma_wait() {
  return longest_gap(dma_fires);
}

static bool check_dma_wait(const char *name, const std::vector<uint64_t> &at = dma_fires) {
  const uint32_t longest = longest_gap(at);
  if (longest != kPassBound) {
    std::printf("FAILED: %s: longest DMA wait %u cycles, expected PASS_BOUND (%u)\n", name, longest, kPassBound);
    ++errors;
    return false;
  }
  return true;
}

// Loads beside a DMA row read that never stops (a tensor unit refilling its
// operands), on block 0 lane 0:
// - a DMA request arriving beside a stream of loads books the banks at once
//   and then gives the loads at most PASS_BOUND turns in a row; it is the
//   first DMA request since reset, so the turn count starts from its reset;
// - one load beside the DMA stream returns within a few cycles: a pass ready
//   to go takes the banks before a waiting DMA request;
// - with loads back to back, the DMA gets the banks after at most PASS_BOUND
//   passes, and the loads keep flowing.
static void dma_cases() {
  sim()->dma_req_rw = 0;
  sim()->dma_req_addr = 1;

  const uint32_t kStream = 64;
  rsps.clear();
  for (uint32_t n = 0; n < kStream; ++n) {
    todo[0].push_back(read({0}, 2));
  }
  for (uint32_t n = 0; n < 8; ++n) {
    step();
  }
  dma_fires.clear();
  const uint64_t raised = cycle;
  sim()->dma_req_valid = 1;
  // run until the last load responds
  for (uint32_t n = 0; n < 2000 && rsps.size() < kStream; ++n) {
    step();
  }
  std::printf("DMA request arriving beside loads: %zu responses, %zu DMA reads, longest DMA wait %u\n",
              rsps.size(), dma_fires.size(), longest_dma_wait());
  // The first accesses, in cycles after the request rises: it books at once
  // (0); the turn count starts from its reset value, so the loads get their
  // first full run of PASS_BOUND turns before the access at 7.
  static const uint64_t kFirst[] = {0, 2, 7, 8, 9, 14};
  bool first_ok = dma_fires.size() >= 6;
  for (uint32_t i = 0; first_ok && i < 6; ++i) {
    first_ok = (dma_fires[i] - raised == kFirst[i]);
  }
  if (!first_ok) {
    std::printf("FAILED: DMA request arriving beside loads: first accesses at");
    for (uint32_t i = 0; i < 6 && i < dma_fires.size(); ++i) {
      std::printf(" %lu", (unsigned long)(dma_fires[i] - raised));
    }
    std::printf(", expected 0 2 7 8 9 14\n");
    ++errors;
  }
  if (rsps.size() != kStream) {
    std::printf("FAILED: DMA request arriving beside loads: %zu responses, expected %u\n", rsps.size(), kStream);
    ++errors;
  }
  check_dma_wait("DMA request arriving beside loads");

  for (uint32_t n = 0; n < 8; ++n) {
    step();
  }
  rsps.clear();
  const uint64_t start = cycle;
  todo[0].push_back(read({0}, 1));
  for (uint32_t n = 0; n < 300 && rsps.empty(); ++n) {
    step();
  }
  const long latency = rsps.empty() ? -1 : long(rsps[0].cycle - start);
  std::printf("load beside a DMA read stream: %ld cycles\n", latency);
  if (latency < 0 || latency > 16) {
    std::printf("FAILED: a ready pass must go before a waiting DMA request\n");
    ++errors;
  }

  const uint32_t kCycles = 400;
  for (uint32_t n = 0; n < kCycles; ++n) {
    todo[0].push_back(read({0}, 2));
  }
  rsps.clear();
  dma_fires.clear();
  for (uint32_t n = 0; n < kCycles; ++n) {
    step();
  }
  const size_t responses = rsps.size();
  const size_t dma_reads = dma_fires.size();
  todo[0].clear();
  sim()->dma_req_valid = 0;
  for (uint32_t n = 0; n < 16; ++n) {
    step();
  }
  std::printf("loads back to back: %zu DMA reads, %zu responses in %u cycles, longest DMA wait %u\n", dma_reads,
              responses, kCycles, longest_dma_wait());
  check_dma_wait("loads back to back");
  if (responses < kCycles / 4) {
    std::printf("FAILED: the loads must keep flowing beside the DMA reads\n");
    ++errors;
  }
}

// The DMA write port (the DXA's row writes), and the turn's conditions:
// - a DMA read or write request alone takes the banks every cycle after the
//   one that books them: with no pass waiting there is no turn;
// - loads back to back beside a DMA write stream: a write access restarts the
//   turn count as a read does, so the loads keep flowing and the writes wait
//   at most PASS_BOUND cycles;
// - loads whose responses are not taken stop when their response credits run
//   out; a pass that cannot issue takes no turn, so the DMA reads go every
//   cycle.
static void dma_port_cases() {
  const uint32_t kAlone = 100;
  const uint32_t rows = uint32_t(uint64_t(VX_CFG_LMEM_SIZE) / (kWord * kBanks));

  sim()->dma_req_rw = 0;
  sim()->dma_req_addr = 1;
  sim()->dma_req_valid = 1;
  dma_fires.clear();
  for (uint32_t n = 0; n < kAlone; ++n) {
    step();
  }
  sim()->dma_req_valid = 0;
  const size_t rd_alone = dma_fires.size();
  for (uint32_t n = 0; n < 16; ++n) {
    step();
  }

  // a row write to the last row, which no other case uses
  clear_bits(sim()->dma_wr_data);
  clear_bits(sim()->dma_wr_byteen);
  for (uint32_t i = 0; i < kBanks * kWord; ++i) {
    set_bits(sim()->dma_wr_byteen, i, 1, 1);
  }
  sim()->dma_wr_rw = 1;
  sim()->dma_wr_addr = rows - 1;
  sim()->dma_wr_valid = 1;
  dma_wr_fires.clear();
  for (uint32_t n = 0; n < kAlone; ++n) {
    step();
  }
  const size_t wr_alone = dma_wr_fires.size();
  std::printf("DMA alone: %zu reads, %zu writes in %u cycles\n", rd_alone, wr_alone, kAlone);
  if (rd_alone != kAlone - 1 || wr_alone != kAlone - 1) {
    std::printf("FAILED: a DMA request alone takes the banks every cycle after the first, expected %u\n", kAlone - 1);
    ++errors;
  }

  const uint32_t kCycles = 400;
  for (uint32_t n = 0; n < kCycles; ++n) {
    todo[0].push_back(read({0}, 2));
  }
  rsps.clear();
  dma_wr_fires.clear();
  for (uint32_t n = 0; n < kCycles; ++n) {
    step();
  }
  const size_t responses = rsps.size();
  const size_t writes = dma_wr_fires.size();
  std::vector<uint64_t> rsp_at;
  for (const auto &r : rsps) {
    rsp_at.push_back(r.cycle);
  }
  const uint32_t rsp_gap = longest_gap(rsp_at);
  todo[0].clear();
  sim()->dma_wr_valid = 0;
  for (uint32_t n = 0; n < 32; ++n) {
    step();
  }
  std::printf("loads beside a DMA write stream: %zu DMA writes, %zu responses in %u cycles, longest response gap %u, "
              "longest DMA write wait %u\n",
              writes, responses, kCycles, rsp_gap, longest_gap(dma_wr_fires));
  check_dma_wait("loads beside a DMA write stream", dma_wr_fires);
  if (responses < kCycles / 2 || rsp_gap > kPassBound) {
    std::printf("FAILED: the loads must keep flowing beside the DMA writes\n");
    ++errors;
  }

  // loads that fill their response credits, beside a DMA read stream
  rsp_hold = true;
  for (uint32_t n = 0; n < 64; ++n) {
    todo[0].push_back(read({0}, 2));
  }
  sim()->dma_req_valid = 1;
  for (uint32_t n = 0; n < 32; ++n) {
    step();
  }
  dma_fires.clear();
  for (uint32_t n = 0; n < kAlone; ++n) {
    step();
  }
  const size_t rd_held = dma_fires.size();
  sim()->dma_req_valid = 0;
  rsp_hold = false;
  rsps.clear();
  drain();
  std::printf("DMA reads beside loads without response credits: %zu in %u cycles\n", rd_held, kAlone);
  if (rd_held != kAlone) {
    std::printf("FAILED: a pass without response credits must not take a turn, expected %u DMA reads\n", kAlone);
    ++errors;
  }
  rsps.clear();
}

// An atomic add among loads beside the DMA read stream: it returns the old
// value and leaves the sum, and its two write-back cycles take neither a pass
// nor a DMA access.
static void amo_case() {
  const uint32_t A = 3;
  const uint64_t add = 5;
  store(A);
  drain();
  sim()->dma_req_valid = 1;
  for (uint32_t n = 0; n < 8; ++n) {
    step();
  }
  rsps.clear();
  dma_fires.clear();
  for (uint32_t q = 0; q < 6; ++q) {
    todo[0].push_back(read({0}, 2));
  }
  Req a;
  a.amo = true;
  a.amo_op = 2; // AMO_OP_ADD
  a.tag = 3;
  a.mask = 1;
  a.addr[0] = A;
  a.data[0] = add;
  todo[0].push_back(a);
  for (uint32_t q = 0; q < 6; ++q) {
    todo[0].push_back(read({0}, 2));
  }
  drain();
  sim()->dma_req_valid = 0;
  for (uint32_t n = 0; n < 8; ++n) {
    step();
  }
  size_t k = 0;
  while (k < rsps.size() && rsps[k].tag != 3) {
    ++k;
  }
  if (k + 1 >= rsps.size()) {
    std::printf("FAILED: atomic beside a DMA read stream: %zu responses, the atomic's at %zu\n", rsps.size(), k);
    ++errors;
    return;
  }
  const uint64_t at = rsps[k].cycle;
  const uint64_t next = rsps[k + 1].cycle;
  const uint64_t issued = at - kPassToRsp;
  bool dma_in_stall = false;
  for (auto f : dma_fires) {
    dma_in_stall |= (f > issued && f <= issued + 2);
  }
  std::printf("atomic beside a DMA read stream: response at %lu, next response at %lu, DMA in its stall: %s\n",
              (unsigned long)at, (unsigned long)next, dma_in_stall ? "yes" : "no");
  if (rsps[k].data[0] != pattern(A)) {
    std::printf("FAILED: the atomic returned %016lx, expected %016lx\n", (unsigned long)rsps[k].data[0],
                (unsigned long)pattern(A));
    ++errors;
  }
  // the next pass goes after the two write-back cycles, in the first cycle
  // they leave (a turn: the atomic's does not count)
  if (next != at + 3) {
    std::printf("FAILED: the load after the atomic responds %lu cycles after it, expected 3\n",
                (unsigned long)(next - at));
    ++errors;
  }
  if (dma_in_stall) {
    std::printf("FAILED: a DMA access in the atomic's write-back cycles\n");
    ++errors;
  }
  rsps.clear();
  todo[0].push_back(read({A}, 1));
  drain();
  const uint64_t sum = (pattern(A) + add) & kDataMask;
  if (rsps.size() != 1 || rsps[0].data[0] != sum) {
    std::printf("FAILED: the word after the atomic %016lx, expected %016lx\n",
                rsps.empty() ? 0ul : (unsigned long)rsps[0].data[0], (unsigned long)sum);
    ++errors;
  }
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  static_assert(kLanes >= 2, "the pass tests need two lanes");

  sim()->req_valid = 0;
  sim()->dma_wr_valid = 0;
  sim()->dma_req_valid = 0;
  sim()->dma_rsp_ready = 1;
  set_bits(sim()->rsp_ready, 0, 1, 1);
  tick = sim().reset(tick);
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
    check("joined read", {read({0, B, 0}, 3), read({0, B, 0}, 0)}, {0x5, 0x2}, {1});
    // one pass a cycle: the second read's first response the cycle after the
    // first read's last
    if (rsps.size() == 4 && rsps[2].cycle - rsps[1].cycle != 1) {
      std::printf("joined read: the second read's first response %lu cycles after the first's last, expected 1\n",
                  (unsigned long)(rsps[2].cycle - rsps[1].cycle));
      ++errors;
    }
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

  if (VX_CFG_LMEM_MULTI_REQ_ENABLED && kBlocks >= 2) {
    // the pair's first context is the arbiter's first choice: run both ways
    const uint64_t v = ~pattern(0) & kDataMask;
    bool store_first = pair_case("pair store-read", 0, 1, 0, B, v);
    store_first |= pair_case("pair read-store", 1, 0, 0, B, v);
    if (!store_first) {
      std::printf("pair: no run put the store first\n");
      ++errors;
    }
  }

  dma_cases();
  dma_port_cases();
  if (VX_CFG_EXT_A_ENABLED) {
    amo_case();
  }

  if (errors) {
    std::printf("FAILED: %u errors\n", errors);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
