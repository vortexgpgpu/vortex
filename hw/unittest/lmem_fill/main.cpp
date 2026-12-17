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

// The local memory's fill port (single-port sub-banks + fill buffers) against
// a byte-exact model. A DMA row write takes effect in the cycle it is taken: a
// DMA row read taken later returns it, whether the word is in its SRAM or
// still buffered (forwarding). Phases:
//   random  DMA row writes and reads over a few rows, random byte enables and
//           response backpressure; some runs keep every read on even rows
//           while writes also go to even rows, so the buffer fills and must
//           take the banks (forced drain); one run reads every cycle with no
//           response backpressure, where only the forced drain lets a write in
//   kill    an LSU load stream holds one bank's sub-bank while a DMA row
//           write of that sub-bank is taken, then an LSU store overwrites
//           part of the buffered word: the store's bytes must stay
//   lsu     LSU loads of rows no DMA write touches, checked
// A write left waiting 2,000 cycles fails (no forward progress).
// Negative controls (Makefile MUT=1..4: no forwarding, no store kill, no
// sub-bank check, no forced drain) must each fail.

#include "VVX_lmem_fill_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

double sc_time_stamp() { return 0; }

static constexpr uint32_t SIZE = 16384, NB = 16, WS = 8, ROW = NB * WS, NROWS = SIZE / ROW, LANES = 4;

struct Tb {
  VVX_lmem_fill_top *t = new VVX_lmem_fill_top;
  std::mt19937_64 rng{2026};
  std::vector<uint8_t> mem = std::vector<uint8_t>(SIZE, 0);
  uint64_t cyc = 0;
  bool failed = false;

  // DMA write held until taken
  bool wv = false;
  uint32_t wrow = 0;
  uint8_t wdata[ROW];
  bool wbe[ROW];
  uint64_t wwait = 0;
  // DMA read held until taken; expected responses in order
  bool rv = false;
  uint32_t rrow = 0;
  std::deque<std::vector<uint8_t>> rexp;
  // LSU requests held until taken; expected load responses in order
  struct Lreq {
    bool rw;
    uint32_t mask;
    uint32_t addr[LANES];
    uint64_t data[LANES];
    uint8_t be[LANES];
  };
  std::deque<Lreq> lq;
  std::deque<Lreq> lexp;
  double rsp_ready_p = 0.9;

  uint64_t n_wr = 0, n_rd = 0, n_raw = 0, n_kill = 0, n_ld = 0, n_force_runs = 0, n_lrsp = 0;
  std::vector<uint64_t> last_wr = std::vector<uint64_t>(NROWS, 0);

  void fail(const char *m) {
    if (!failed) {
      printf("FAILED: cycle %lu: %s\n", (unsigned long)cyc, m);
    }
    failed = true;
  }

  void drive() {
    // DMA write
    t->dma_wr_valid = wv;
    t->dma_wr_addr = wrow;
    for (uint32_t w = 0; w < ROW / 4; ++w) {
      uint32_t v = 0;
      for (uint32_t k = 0; k < 4; ++k) {
        v |= (uint32_t)wdata[w * 4 + k] << (8 * k);
      }
      t->dma_wr_data[w] = v;
    }
    for (uint32_t w = 0; w < ROW / 32; ++w) {
      uint32_t v = 0;
      for (uint32_t k = 0; k < 32; ++k) {
        v |= (uint32_t)wbe[w * 32 + k] << k;
      }
      t->dma_wr_byteen[w] = v;
    }
    // DMA read
    t->dma_rd_valid = rv;
    t->dma_rd_addr = rrow;
    t->dma_rd_tag = 0;
    t->dma_rsp_ready = (std::uniform_real_distribution<>(0, 1)(rng) < rsp_ready_p);
    // LSU
    if (!lq.empty()) {
      auto &q = lq.front();
      t->req_valid = 1;
      t->req_rw = q.rw;
      t->req_mask = q.mask;
      uint64_t a = 0;
      uint32_t be = 0;
      for (uint32_t i = 0; i < LANES; ++i) {
        a |= (uint64_t)q.addr[i] << (11 * i);
        be |= (uint32_t)q.be[i] << (8 * i);
        t->req_data[2 * i] = (uint32_t)q.data[i];
        t->req_data[2 * i + 1] = (uint32_t)(q.data[i] >> 32);
      }
      t->req_addr = a;
      t->req_byteen = be;
    } else {
      t->req_valid = 0;
    }
    t->req_tag = 0;
    t->rsp_ready = 1;
  }

  void sample() {
    // responses
    if (t->dma_rsp_valid && t->dma_rsp_ready) {
      if (rexp.empty()) {
        fail("a DMA read response with none expected");
      } else {
        auto &e = rexp.front();
        for (uint32_t b = 0; b < ROW; ++b) {
          uint8_t got = (t->dma_rsp_data[b / 4] >> (8 * (b % 4))) & 0xff;
          if (got != e[b]) {
            printf("  row read byte %u: got %02x expected %02x\n", b, got, e[b]);
            fail("DMA row read data");
            break;
          }
        }
        rexp.pop_front();
      }
    }
    if (t->rsp_valid && t->rsp_ready) {
      // a request answers in one response per pass, each with the lanes it served
      if (lexp.empty()) {
        fail("an LSU response with none expected");
      } else {
        auto &e = lexp.front();
        uint32_t m = t->rsp_mask;
        if ((m & ~e.mask) != 0 || m == 0) {
          fail("LSU response lanes");
        }
        for (uint32_t i = 0; i < LANES; ++i) {
          if (!((m >> i) & 1)) {
            continue;
          }
          uint64_t got = ((uint64_t)t->rsp_data[2 * i + 1] << 32) | t->rsp_data[2 * i];
          if (got != e.data[i]) {
            printf("  lane %u word %u: got %016lx expected %016lx\n", i, e.addr[i], (unsigned long)got,
                   (unsigned long)e.data[i]);
            fail("LSU load data");
          }
        }
        e.mask &= ~m;
        if (e.mask == 0) {
          lexp.pop_front();
          ++n_lrsp;
        }
      }
    }
    // requests taken this cycle: a read sees the writes taken before it
    if (rv && t->dma_rd_ready) {
      rexp.emplace_back(mem.begin() + rrow * ROW, mem.begin() + (rrow + 1) * ROW);
      n_raw += (cyc - last_wr[rrow] <= 4);
      ++n_rd;
      rv = false;
    }
    if (wv && t->dma_wr_ready) {
      for (uint32_t b = 0; b < ROW; ++b) {
        if (wbe[b]) {
          mem[wrow * ROW + b] = wdata[b];
        }
      }
      last_wr[wrow] = cyc;
      ++n_wr;
      wv = false;
      wwait = 0;
    } else if (wv && ++wwait > 2000) {
      fail("a DMA row write waits 2,000 cycles");
    }
    if (!lq.empty() && t->req_ready) {
      auto q = lq.front();
      lq.pop_front();
      if (q.rw) {
        for (uint32_t i = 0; i < LANES; ++i) {
          for (uint32_t k = 0; ((q.mask >> i) & 1) && k < WS; ++k) {
            if ((q.be[i] >> k) & 1) {
              mem[q.addr[i] * WS + k] = (q.data[i] >> (8 * k)) & 0xff;
            }
          }
        }
      } else {
        for (uint32_t i = 0; i < LANES; ++i) {
          q.data[i] = 0;
          for (uint32_t k = 0; ((q.mask >> i) & 1) && k < WS; ++k) {
            q.data[i] |= (uint64_t)mem[q.addr[i] * WS + k] << (8 * k);
          }
        }
        lexp.push_back(q);
        ++n_ld;
      }
    }
  }

  void step() {
    drive();
    t->clk = 0;
    t->eval();
    sample();
    t->clk = 1;
    t->eval();
    ++cyc;
    if (Verilated::gotFinish()) {
      fail("the design stopped (an assertion)");
    }
  }

  void new_write(uint32_t row, int be_mode) {
    wv = true;
    wrow = row;
    for (uint32_t b = 0; b < ROW; ++b) {
      wdata[b] = (uint8_t)rng();
    }
    // 0 full row, 1 one half, 2 random words, 3 random bytes
    uint32_t half = rng() % 2;
    for (uint32_t b = 0; b < ROW; ++b) {
      wbe[b] = be_mode == 0 ? true : be_mode == 1 ? (b / 64 == half)
                                                  : false;
    }
    if (be_mode == 2) {
      for (uint32_t w = 0; w < NB; ++w) {
        bool on = rng() % 2;
        for (uint32_t k = 0; k < WS; ++k) {
          wbe[w * WS + k] = on;
        }
      }
    } else if (be_mode == 3) {
      for (uint32_t b = 0; b < ROW; ++b) {
        wbe[b] = rng() % 2;
      }
    }
    bool any = false;
    for (uint32_t b = 0; b < ROW; ++b) {
      any = any || wbe[b];
    }
    if (!any) {
      wbe[0] = true;
    }
  }

  void drain(uint32_t n) {
    for (uint32_t i = 0; i < n && !failed; ++i) {
      step();
    }
  }

  void idle() {
    while (!failed && (wv || rv || !lq.empty() || !rexp.empty() || !lexp.empty())) {
      step();
    }
    drain(16);
  }

  // random DMA traffic; even: reads and writes on even rows only
  void phase_random(uint32_t cycles, uint32_t rows, bool even) {
    n_force_runs += even;
    for (uint32_t c = 0; c < cycles && !failed; ++c) {
      uint32_t pick = rng() % rows;
      uint32_t r = even ? (2 * pick) % NROWS : pick;
      if (!wv && (rng() % 100) < (even ? 70u : 40u)) {
        new_write(r, rng() % 4);
      }
      if (!rv && (even || (rng() % 100) < 60)) {
        rv = true;
        rrow = even ? (2 * (rng() % rows)) % NROWS : (rng() % rows);
      }
      step();
    }
    idle();
  }

  // an LSU store overwrites part of a buffered word
  void phase_kill(uint32_t x, uint32_t bank) {
    uint32_t y = (x + 2) % NROWS; // the same sub-bank
    for (int i = 0; i < 24; ++i) {
      Lreq q{};
      q.rw = false;
      q.mask = 1;
      q.addr[0] = y * NB + bank;
      lq.push_back(q);
    }
    // the write is taken while the loads hold the bank's sub-bank: once
    // their responses come back
    uint64_t r0 = n_lrsp;
    while (!failed && n_lrsp < r0 + 3) {
      step();
    }
    new_write(x, 0);
    while (!failed && wv) {
      step();
    }
    Lreq s{};
    s.rw = true;
    s.mask = 1;
    s.addr[0] = x * NB + bank;
    s.data[0] = rng();
    s.be[0] = (uint8_t)(rng() | 1);
    lq.push_back(s);
    ++n_kill;
    idle();
    rv = true;
    rrow = x;
    idle();
  }

  void phase_lsu(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
      Lreq q{};
      q.rw = false;
      q.mask = (uint32_t)(rng() % 15) + 1;
      for (uint32_t l = 0; l < LANES; ++l) {
        q.addr[l] = (uint32_t)(rng() % (SIZE / WS));
      }
      lq.push_back(q);
    }
    idle();
  }
};

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  uint32_t iters = (argc > 1) ? strtoul(argv[1], nullptr, 0) : 40;
  Tb tb;
  tb.t->reset = 1;
  for (int i = 0; i < 8; ++i) {
    tb.t->clk = 0;
    tb.t->eval();
    tb.t->clk = 1;
    tb.t->eval();
  }
  tb.t->reset = 0;
  // every row gets a known value first
  for (uint32_t r = 0; r < NROWS && !tb.failed; ++r) {
    tb.new_write(r, 0);
    while (!tb.failed && tb.wv) {
      tb.step();
    }
  }
  tb.idle();
  for (uint32_t it = 0; it < iters && !tb.failed; ++it) {
    tb.rsp_ready_p = (it % 3 == 0) ? 0.5 : 0.95;
    tb.phase_random(3000, 4 + it % 8, false);
    tb.phase_random(3000, 2 + it % 4, true);
    // a read every cycle on even rows, no response backpressure: buffered
    // even-row writes drain only when the buffer takes the banks
    double p = tb.rsp_ready_p;
    tb.rsp_ready_p = 1.0;
    tb.phase_random(4000, 2, true);
    tb.rsp_ready_p = p;
    tb.phase_kill((uint32_t)(tb.rng() % NROWS), (uint32_t)(tb.rng() % NB));
    tb.phase_lsu(32);
  }
  tb.idle();
  if (!tb.failed && (tb.n_raw == 0 || tb.n_kill == 0 || tb.n_ld == 0)) {
    tb.fail("a phase did not run");
  }
  printf("writes=%lu reads=%lu reads_within_4_cycles_of_a_write=%lu kill_runs=%lu even_runs=%lu loads=%lu cycles=%lu\n",
         (unsigned long)tb.n_wr, (unsigned long)tb.n_rd, (unsigned long)tb.n_raw, (unsigned long)tb.n_kill,
         (unsigned long)tb.n_force_runs, (unsigned long)tb.n_ld, (unsigned long)tb.cyc);
  if (tb.failed) {
    return 1;
  }
  printf("PASSED!\n");
  delete tb.t;
  return 0;
}
