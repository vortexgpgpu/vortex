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

// Unit test of the cache's write acknowledgement (VX_cache_wack_top is the
// top): the wack attribute of the memory bus.
//
// The testbench plays NUM_REQS requesters that read and write 64-byte words
// and the memory behind the cache. Every word has one owner, the only
// requester that writes it; any requester may read it.
//
// Checked:
//  - a write with the wack attribute gets exactly one response, with its tag,
//    on the port it was sent from; a write without it gets none;
//  - once that response has arrived, a read of the word from ANY port returns
//    the written bytes. This is what the DTCU relies on: it writes the done
//    flag only after its stores were acknowledged, and a core that then sees
//    the flag must read the new D. A read from another port is therefore
//    issued only when every write of the word has been acknowledged;
//  - a read on the owner's port after its own write (acknowledged or not)
//    returns the written bytes;
//  - bytes that a write does not enable keep their value;
//  - the wack attribute never appears on the cache's memory side: one
//    acknowledgement per write, given by this cache;
//  - atomic operations (an OR with zero, which leaves the value as it is) from
//    any port on any word get exactly one response each and disturb nothing:
//    in the last-level cache they are replayed after a miss and followed by a
//    write-back request of the cache's own, and neither of the two may pick
//    up the wack attribute of a write that waits at the input;
//  - on the last-level cache, atomic adds of 1 to counters of their own lines,
//    from all ports at once and mostly on lines that are not resident: the old
//    values that come back for a counter are 0, 1, 2, ... without a gap and
//    without a repetition, and the counter ends at the number of adds. Adds to
//    different lines are replayed close together when their fills arrive close
//    together; the cache must finish one before it starts the next. (The
//    unmodified cache loses results here: compute stage overwritten, or
//    write-back queue overflow. WACK_AMO_ONE=1 keeps one atomic operation in
//    flight at a time and leaves the counters out, to run on such a cache);
//  - nothing hangs under back-pressure on every port.

#include "VVX_cache_wack_top.h"
#include <verilated.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <set>
#include <vector>

#ifndef NUM_REQS
#define NUM_REQS 4
#endif
#ifndef MEM_PORTS
#define MEM_PORTS 1
#endif
#ifndef NUM_BANKS
#define NUM_BANKS 2
#endif
#ifndef KIND_WB
#define KIND_WB 0
#endif
#ifndef LATENCY
#define LATENCY 2
#endif

static const int NUM_WORDS = 96;          // words the test touches: far more than the cache holds
static const int NUM_CLINES = 160;        // words that hold counters, 16 each
static const uint64_t BASE_WORD = 0x200;  // first word address; the counters follow the words

static uint64_t timestamp = 0;
static int g_trace_word = -1; // WACK_TRACE_WORD: print every event of this word
static uint64_t g_cycle = 0;
static const char* g_phase = "reset";

double sc_time_stamp() {
  return timestamp;
}

#define CHECK(x, ...)                                                   \
  do {                                                                  \
    if (x)                                                              \
      break;                                                            \
    std::printf("FAILED: %s (line %d, cycle %llu, %s): ", #x, __LINE__, \
                (unsigned long long)g_cycle, g_phase);                  \
    std::printf(__VA_ARGS__);                                           \
    std::printf("\n");                                                  \
    std::exit(1);                                                       \
  } while (false)

typedef std::array<uint8_t, 64> Line;

static Line initial_line(uint64_t word) {
  Line l;
  uint64_t x = word * 0x9E3779B97F4A7C15ull + 0x1234567;
  for (int i = 0; i < 64; ++i) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    l[i] = uint8_t(x);
  }
  return l;
}

template <typename W>
static void to_wide(W& w, const Line& l) {
  for (int i = 0; i < 16; ++i) {
    w[i] = uint32_t(l[4 * i]) | (uint32_t(l[4 * i + 1]) << 8) | (uint32_t(l[4 * i + 2]) << 16) | (uint32_t(l[4 * i + 3]) << 24);
  }
}

template <typename W>
static Line from_wide(const W& w) {
  Line l;
  for (int i = 0; i < 16; ++i) {
    l[4 * i] = uint8_t(w[i]);
    l[4 * i + 1] = uint8_t(w[i] >> 8);
    l[4 * i + 2] = uint8_t(w[i] >> 16);
    l[4 * i + 3] = uint8_t(w[i] >> 24);
  }
  return l;
}

struct Word {
  int      owner = 0;
  Line     value;            // content after every write issued so far
  uint32_t issued = 0;       // writes issued
  uint32_t settled = 0;      // writes known to be in place: the last acknowledged one and all before it
  int      readers = 0;      // reads from other ports in flight: the owner must not write
};

struct Req {
  bool     rw = false, wack = false, amo = false;
  int      counter = -1;     // atomic add: the counter
  int      word = 0;
  uint64_t byteen = 0;
  Line     data;
  uint16_t tag = 0;
  bool     foreign = false;  // a read from a port that does not own the word
  uint32_t seq = 0;          // write: its number among the writes of the word
  Line     expect;           // read: the bytes it must return
};

struct MemReq {
  int      port;
  bool     rw;
  uint64_t addr;
  uint64_t byteen;
  Line     data;
  uint64_t tag;
  uint64_t due;
};

struct Phase {
  const char* name;
  int cycles;
  int p_req;      // % chance per idle cycle that a port issues a request
  int p_write;    // % of requests that are writes
  int p_wack;     // % of writes that ask for an acknowledgement
  int p_amo;      // % of requests that are atomic operations (any word, any port)
  int p_foreign;  // % of reads that go to a word of another port
  int p_rsp;      // % chance per cycle that a core response port is ready
  int p_mem;      // % chance per cycle that a memory request port is ready
  int mem_delay;  // largest memory latency in cycles
  int words;      // words in use (a small number concentrates the traffic)
  int p_count;    // % of requests that are atomic adds to a counter (last-level cache only)
  int clines;     // lines of counters in use
};

class Bench {
public:
  Bench() : rng_(2026) {
    top_ = new VVX_cache_wack_top();
    for (int w = 0; w < NUM_WORDS; ++w) {
      // the owner is taken from address bits above the bank select, so every
      // port reaches every bank
      words_[w].owner = (w / 4) % NUM_REQS;
      words_[w].value = initial_line(BASE_WORD + w);
    }
    for (int i = 0; i < NUM_REQS; ++i) {
      top_->core_req_valid[i] = 0;
      top_->core_rsp_ready[i] = 0;
      drv_valid_[i] = false;
      next_tag_[i] = uint16_t(i * 1000);
    }
    for (int p = 0; p < MEM_PORTS; ++p) {
      top_->mem_req_ready[p] = 0;
      top_->mem_rsp_valid[p] = 0;
    }
    for (int c = 0; c < NUM_CLINES * 16; ++c) {
      Line l = initial_line(BASE_WORD + NUM_WORDS + c / 16);
      counters_[c].start = word32(l, c % 16);
    }
    top_->reset = 1;
    for (int i = 0; i < 8; ++i) tick();
    top_->reset = 0;
    // the cache initializes its tag store after reset
    for (int i = 0; i < 300; ++i) tick();
  }

  ~Bench() {
    delete top_;
  }

  void run(const Phase& ph) {
    g_phase = ph.name;
    for (int i = 0; i < ph.cycles; ++i) step(ph, true);
    Phase drain = ph;
    drain.p_rsp = 100;
    drain.p_mem = 100;
    int guard = 0;
    while (busy()) {
      step(drain, false);
      CHECK(++guard < 20000, "requests did not drain");
    }
    for (int c = 0; c < NUM_CLINES * 16; ++c) {
      const Counter& k = counters_[c];
      CHECK(k.seen.size() == k.issued, "counter %d: %zu of %u adds came back", c, k.seen.size(), k.issued);
    }
  }

  // read every word back through the cache, from a port that does not own it
  void final_readback() {
    g_phase = "final read-back";
    Phase ph = {"final read-back", 0, 0, 0, 0, 0, 0, 100, 100, 2, NUM_WORDS, 0, 1};
    for (int w = 0; w < NUM_WORDS; ++w) {
      Req r;
      r.word = w;
      r.foreign = true;
      r.expect = words_[w].value;
      int port = (words_[w].owner + 1) % NUM_REQS;
      forced_[port].push_back(r);
    }
    for (int l = 0; l < NUM_CLINES; ++l) {
      Req r;
      r.word = NUM_WORDS + l;
      r.expect = initial_line(BASE_WORD + r.word);
      for (int j = 0; j < 16; ++j) {
        const uint32_t v = counters_[l * 16 + j].start + counters_[l * 16 + j].issued;
        for (int b = 0; b < 4; ++b) r.expect[4 * j + b] = uint8_t(v >> (8 * b));
      }
      forced_[l % NUM_REQS].push_back(r);
    }
    int guard = 0;
    while (busy() || !forced_empty()) {
      step(ph, false);
      CHECK(++guard < 200000, "read-back did not finish");
    }
  }

  uint64_t reads() const { return n_read_; }
  uint64_t amos() const { return n_amo_; }
  uint64_t adds() const { return n_add_; }
  uint64_t foreign_reads() const { return n_foreign_; }
  uint64_t writes() const { return n_write_; }
  uint64_t acks() const { return n_ack_; }
  uint64_t mem_reads() const { return n_mem_read_; }
  uint64_t mem_writes() const { return n_mem_write_; }
  uint64_t cycle() const { return g_cycle; }

private:
  int pct() { return int(rng_() % 100); }

  bool forced_empty() {
    for (int i = 0; i < NUM_REQS; ++i) if (!forced_[i].empty()) return false;
    return true;
  }

  bool busy() {
    for (int i = 0; i < NUM_REQS; ++i) {
      if (drv_valid_[i] || !pend_[i].empty()) return true;
    }
    for (int p = 0; p < MEM_PORTS; ++p) {
      if (rsp_held_[p]) return true;
    }
    return !mem_q_.empty();
  }

  bool make_req(int port, const Phase& ph, Req& r) {
    if (!forced_[port].empty()) {
      r = forced_[port].front();
      forced_[port].pop_front();
      if (r.word < NUM_WORDS) words_[r.word].readers += 1;
      r.tag = next_tag_[port]++;
      return true;
    }
    if (pct() < ph.p_count && amo_limit_ == 0 && KIND_WB) {
      // an atomic add of 1 to one 32-bit counter
      r = Req();
      r.amo = true;
      r.counter = int(rng_() % ph.clines) * 16 + int(rng_() % 16);
      r.word = NUM_WORDS + r.counter / 16;
      r.byteen = 0xfull << (4 * (r.counter % 16));
      for (int i = 0; i < 64; ++i) r.data[i] = uint8_t(rng_()); // only the enabled bytes count
      for (int b = 0; b < 4; ++b) r.data[4 * (r.counter % 16) + b] = (b == 0);
      ++counters_[r.counter].issued;
      ++amo_inflight_;
      r.tag = next_tag_[port]++;
      return true;
    }
    if (pct() < ph.p_amo && (amo_limit_ == 0 || amo_inflight_ < amo_limit_)) {
      // an atomic OR with zero on one 32-bit word of the line: the value stays
      ++amo_inflight_;
      r = Req();
      r.amo = true;
      r.word = int(rng_() % ph.words);
      r.byteen = 0xfull << (4 * (rng_() % 16));
      r.data.fill(0);
      r.tag = next_tag_[port]++;
      return true;
    }
    for (int attempt = 0; attempt < 8; ++attempt) {
      int w = int(rng_() % ph.words);
      Word& wd = words_[w];
      bool own = (wd.owner == port);
      bool write = pct() < ph.p_write;
      if (write) {
        if (!own || wd.readers != 0) continue; // only the owner writes, and not under a foreign read
        r = Req();
        r.rw = true;
        r.wack = pct() < ph.p_wack;
        r.word = w;
        switch (rng_() % 4) {
        case 0:  r.byteen = ~0ull; break;
        case 1:  r.byteen = 0xfull << (4 * (rng_() % 16)); break; // one 32-bit word, as the done flag
        case 2:  r.byteen = (~0ull) << (rng_() % 64); break;      // the tail of a row
        default: r.byteen = (uint64_t(rng_()) << 32) | rng_(); break;
        }
        if (r.byteen == 0) r.byteen = 1;
        for (int i = 0; i < 64; ++i) r.data[i] = uint8_t(rng_());
        for (int i = 0; i < 64; ++i) {
          if ((r.byteen >> i) & 1) wd.value[i] = r.data[i];
        }
        r.seq = ++wd.issued;
        r.tag = next_tag_[port]++;
        return true;
      }
      bool foreign = pct() < ph.p_foreign;
      if (foreign == own) continue;
      if (foreign && wd.settled != wd.issued) continue; // a write of the word is not acknowledged yet
      r = Req();
      r.word = w;
      r.byteen = (uint64_t(rng_()) << 32) | rng_(); // a read ignores it
      r.foreign = foreign;
      r.expect = wd.value;
      if (foreign) wd.readers += 1;
      r.tag = next_tag_[port]++;
      return true;
    }
    return false;
  }

  void step(const Phase& ph, bool generate) {
    // ---- drive the core side
    for (int i = 0; i < NUM_REQS; ++i) {
      if (!drv_valid_[i] && ((generate && pct() < ph.p_req) || !forced_[i].empty())) {
        drv_valid_[i] = make_req(i, ph, drv_[i]);
      }
      top_->core_req_valid[i] = drv_valid_[i];
      if (drv_valid_[i]) {
        const Req& r = drv_[i];
        top_->core_req_rw[i] = r.rw;
        top_->core_req_wack[i] = r.wack;
        top_->core_req_amo[i] = r.amo;
        top_->core_req_add[i] = r.counter >= 0;
        top_->core_req_byteen[i] = r.byteen;
        top_->core_req_addr[i] = BASE_WORD + r.word;
        to_wide(top_->core_req_data[i], r.data);
        top_->core_req_tag[i] = r.tag;
      } else {
        top_->core_req_rw[i] = rng_() & 1;
        top_->core_req_wack[i] = rng_() & 1;
        top_->core_req_amo[i] = 0;
        top_->core_req_add[i] = 0;
      }
      top_->core_rsp_ready[i] = pct() < ph.p_rsp;
    }

    // ---- drive the memory side
    for (int p = 0; p < MEM_PORTS; ++p) {
      top_->mem_req_ready[p] = pct() < ph.p_mem;
      top_->mem_rsp_valid[p] = 0;
    }
    // one response per port at a time, in any order among the due ones; an
    // offered response stays until it is taken
    for (int p = 0; p < MEM_PORTS; ++p) {
      if (!rsp_held_[p]) {
        for (size_t k = 0; k < mem_q_.size(); ++k) {
          MemReq& m = mem_q_[k];
          if (m.port != p || m.due > g_cycle) continue;
          if (pct() < 30) continue; // let a younger one overtake
          rsp_[p] = m;
          rsp_held_[p] = true;
          mem_q_.erase(mem_q_.begin() + k);
          break;
        }
      }
      if (rsp_held_[p]) {
        top_->mem_rsp_valid[p] = 1;
        to_wide(top_->mem_rsp_data[p], rsp_[p].data);
        top_->mem_rsp_tag[p] = rsp_[p].tag;
      }
    }

    top_->eval();

    // ---- observe
    for (int i = 0; i < NUM_REQS; ++i) {
      if (drv_valid_[i] && top_->core_req_ready[i]) {
        const Req& r = drv_[i];
        if (r.word == g_trace_word) {
          std::printf("[%llu] port %d %s%s word %d tag %u byteen %016llx data[3]=%02x expect[3]=%02x\n", (unsigned long long)g_cycle, i,
                      r.rw ? "WRITE" : "READ", r.wack ? "+wack" : (r.foreign ? " foreign" : ""), r.word, r.tag,
                      (unsigned long long)r.byteen, r.data[3], r.expect[3]);
        }
        if (!r.rw || r.wack) {
          CHECK(pend_[i].count(r.tag) == 0, "test error: tag reused");
          pend_[i][r.tag] = r;
        }
        if (r.counter >= 0) ++n_add_; else if (r.amo) ++n_amo_; else if (r.rw) ++n_write_; else ++n_read_;
        if (r.foreign) ++n_foreign_;
        drv_valid_[i] = false;
        progress_ = g_cycle;
      }
      if (top_->core_rsp_valid[i] && top_->core_rsp_ready[i]) {
        uint16_t tag = top_->core_rsp_tag[i];
        auto it = pend_[i].find(tag);
        CHECK(it != pend_[i].end(), "port %d: response with tag %u that no read or acknowledged write is waiting for (a second acknowledgement, or one for a write that did not ask)", i, tag);
        Req r = it->second;
        pend_[i].erase(it);
        Word& wd = words_[r.word < NUM_WORDS ? r.word : 0]; // not used for counters
        if (r.word == g_trace_word) {
          std::printf("[%llu] port %d RSP tag %u (%s) data[3]=%02x\n", (unsigned long long)g_cycle, i, tag, r.rw ? "ack" : "read",
                      uint8_t(top_->core_rsp_data[i][0] >> 24));
        }
        if (r.counter >= 0) {
          --amo_inflight_;
          Counter& k = counters_[r.counter];
          const uint32_t old = word32(from_wide(top_->core_rsp_data[i]), r.counter % 16) - k.start;
          CHECK(old < k.issued, "counter %d: an add returned %u after %u adds were sent", r.counter, old, k.issued);
          CHECK(k.seen.insert(old).second, "counter %d: two adds returned %u: the result of one of them was lost", r.counter, old);
        } else if (r.amo) {
          // one response per atomic operation; the value it returns is not
          // checked (a write of the owner may be on its way at the same time)
          --amo_inflight_;
        } else if (r.rw) {
          ++n_ack_;
          // writes of one word are applied in the order they were sent
          if (r.seq > wd.settled) wd.settled = r.seq;
        } else {
          Line got = from_wide(top_->core_rsp_data[i]);
          for (int b = 0; b < 64; ++b) {
            CHECK(got[b] == r.expect[b], "port %d: %s read of word %d returned 0x%02x in byte %d, expected 0x%02x",
                  i, r.foreign ? "foreign (after the acknowledgement)" : "own", r.word, got[b], b, r.expect[b]);
          }
          if (r.foreign) wd.readers -= 1;
        }
        progress_ = g_cycle;
      }
    }

    for (int p = 0; p < MEM_PORTS; ++p) {
      if (top_->mem_req_valid[p]) {
        CHECK(!top_->mem_req_wack[p], "memory port %d: a request leaves the cache with the wack attribute", p);
      }
      if (top_->mem_req_valid[p] && top_->mem_req_ready[p]) {
        MemReq m;
        m.port = p;
        m.rw = top_->mem_req_rw[p];
        m.addr = top_->mem_req_addr[p];
        m.byteen = top_->mem_req_byteen[p];
        m.data = from_wide(top_->mem_req_data[p]);
        m.tag = top_->mem_req_tag[p];
        m.due = g_cycle + 1 + rng_() % ph.mem_delay;
        if (g_trace_word >= 0 && m.addr == BASE_WORD + uint64_t(g_trace_word)) {
          std::printf("[%llu] MEM %s addr %llx tag %llu byteen %016llx data[3]=%02x (mem[3]=%02x)\n", (unsigned long long)g_cycle,
                      m.rw ? "WRITE" : "READ", (unsigned long long)m.addr, (unsigned long long)m.tag, (unsigned long long)m.byteen, m.data[3], mem_read(m.addr)[3]);
        }
        if (m.rw) {
          // a write takes effect when it is taken, before any later read
          Line cur = mem_read(m.addr);
          for (int b = 0; b < 64; ++b) {
            if ((m.byteen >> b) & 1) cur[b] = m.data[b];
          }
          mem_[m.addr] = cur;
          ++n_mem_write_;
        } else {
          // a read returns the content at the time it is taken: the memory
          // serves the requests of a port in order
          m.data = mem_read(m.addr);
          mem_q_.push_back(m);
          ++n_mem_read_;
        }
        progress_ = g_cycle;
      }
    }
    for (int p = 0; p < MEM_PORTS; ++p) {
      if (rsp_held_[p] && top_->mem_rsp_ready[p]) {
        if (g_trace_word >= 0 && rsp_[p].addr == BASE_WORD + uint64_t(g_trace_word)) {
          std::printf("[%llu] MEM RSP addr %llx tag %llu data[3]=%02x\n", (unsigned long long)g_cycle, (unsigned long long)rsp_[p].addr, (unsigned long long)rsp_[p].tag, rsp_[p].data[3]);
        }
        rsp_held_[p] = false;
        progress_ = g_cycle;
      }
    }

    CHECK(!busy() || g_cycle - progress_ < 5000, "nothing moved for 5000 cycles");

    tick();
  }

  Line mem_read(uint64_t addr) {
    auto it = mem_.find(addr);
    if (it != mem_.end()) return it->second;
    return initial_line(addr);
  }

  void tick() {
    top_->clk = 1;
    top_->eval();
    ++timestamp;
    top_->clk = 0;
    top_->eval();
    ++timestamp;
    ++g_cycle;
  }

  static uint32_t word32(const Line& l, int j) {
    return uint32_t(l[4 * j]) | (uint32_t(l[4 * j + 1]) << 8) | (uint32_t(l[4 * j + 2]) << 16) | (uint32_t(l[4 * j + 3]) << 24);
  }

  struct Counter {
    uint32_t start = 0;
    uint32_t issued = 0;
    std::set<uint32_t> seen;   // old values that came back, relative to start
  };

  VVX_cache_wack_top* top_;
  std::mt19937 rng_;
  Counter counters_[NUM_CLINES * 16];

  Word words_[NUM_WORDS];
  Req  drv_[NUM_REQS];
  bool drv_valid_[NUM_REQS];
  uint16_t next_tag_[NUM_REQS];
  std::map<uint16_t, Req> pend_[NUM_REQS];  // reads and acknowledged writes in flight
  std::deque<Req> forced_[NUM_REQS];

  std::map<uint64_t, Line> mem_;            // memory behind the cache (sector address)
  std::deque<MemReq> mem_q_;                // reads waiting for their response
  MemReq rsp_[MEM_PORTS];                   // response on offer
  bool   rsp_held_[MEM_PORTS] = {};

  uint64_t n_read_ = 0, n_foreign_ = 0, n_write_ = 0, n_ack_ = 0, n_amo_ = 0, n_mem_read_ = 0, n_mem_write_ = 0;
  uint64_t n_add_ = 0;
  // atomic operations in flight, and the most allowed at a time (0: no limit)
  int amo_inflight_ = 0;
  int amo_limit_ = (KIND_WB && std::getenv("WACK_AMO_ONE")) ? 1 : 0;
  uint64_t progress_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Verilated::randSeed(7);
  Verilated::randReset(2);
  // DTCU_RAND_RESET selects the initial values of registers without reset:
  // 0 = all zeros, 1 = all ones, 2 = random (seed DTCU_RAND_SEED)
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));
  if (const char* e = std::getenv("WACK_TRACE_WORD")) g_trace_word = std::atoi(e);

  std::printf("cache write acknowledgement test: %s cache, %d bank(s), %d request ports, %d memory port(s), pipeline depth %d\n",
              KIND_WB ? "writeback last-level (two sectors per line)" : "write-through", NUM_BANKS, NUM_REQS, MEM_PORTS, KIND_WB ? 4 : LATENCY);

  Bench bench;
  static const Phase phases[] = {
    // name                                       cycles  req wr  wack amo frgn rsp  mem  dly words   adds clines
    {"mixed traffic",                              60000,  60, 50,  50,  0,  40, 100, 100,  4, NUM_WORDS,  0, 1},
    {"mixed traffic, back-pressure",               80000,  60, 50,  50,  0,  40,  40,  40, 12, NUM_WORDS,  0, 1},
    {"every write acknowledged",                   60000,  80, 60, 100,  0,  60,  70,  70,  8, NUM_WORDS,  0, 1},
    {"no write acknowledged",                      30000,  80, 60,   0,  0,   0,  70,  70,  8, NUM_WORDS,  0, 1},
    {"few words: writes meet pending fills",       80000,  90, 60,  70,  0,  50,  60,  50, 16, 12,         0, 1},
    {"slow memory",                                60000,  70, 50,  60,  0,  40,  80,  20, 30, NUM_WORDS,  0, 1},
    {"acknowledgements held back",                 60000,  80, 70,  90,  0,  40,  10,  80,  6, 40,         0, 1},
    {"atomics among acknowledged writes",          80000,  80, 60, 100, 25,  40,  80,  70,  8, NUM_WORDS,  0, 1},
    {"atomics, few words, back-pressure",          80000,  90, 60,  80, 30,  40,  50,  50, 16, 12,         0, 1},
    {"counters on lines that miss",                40000, 100, 50,  50,  0,  40, 100, 100,  1, NUM_WORDS, 90, NUM_CLINES},
    {"counters, fills in bursts",                  40000, 100, 50,  50,  0,  40, 100, 100, 40, NUM_WORDS, 90, NUM_CLINES},
    {"counters among writes and reads",            60000,  90, 50,  80,  5,  40,  80,  70, 12, NUM_WORDS, 30, NUM_CLINES},
    {"counters on few lines, back-pressure",       60000,  90, 50,  80, 10,  40,  40,  50, 16, 40,        50, 5},
  };
  // WACK_NONE=1: no write asks for an acknowledgement (a cache without the
  // attribute can then be put under the same traffic)
  const bool no_wack = (std::getenv("WACK_NONE") != nullptr);
  // WACK_ONLY=<text>: run only the phases whose name contains the text
  const char* only = std::getenv("WACK_ONLY");
  for (Phase ph : phases) {
    if (only && !std::strstr(ph.name, only)) continue;
    if (no_wack) ph.p_wack = 0;
    if (ph.p_count != 0 && !KIND_WB) continue; // this cache hands atomic operations to the next level
    bench.run(ph);
  }
  bench.final_readback();

  std::printf("PASSED! (%llu reads, %llu of them from another port; %llu writes, %llu acknowledged; %llu atomics, %llu atomic adds; memory side: %llu reads, %llu writes; %llu cycles)\n",
              (unsigned long long)bench.reads(), (unsigned long long)bench.foreign_reads(), (unsigned long long)bench.writes(),
              (unsigned long long)bench.acks(), (unsigned long long)bench.amos(), (unsigned long long)bench.adds(), (unsigned long long)bench.mem_reads(), (unsigned long long)bench.mem_writes(),
              (unsigned long long)bench.cycle());
  return 0;
}
