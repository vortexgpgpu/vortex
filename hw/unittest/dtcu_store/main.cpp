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

// Unit test of the DTCU output store (VX_dtcu_store) with the accumulator.
//
// The bench is the rest of the engine. It writes accumulator halves through
// the line write port, kicks the store, and plays the port arbiter and the
// memory on the store channel: a port that is not always ready, a load channel
// that takes the port first, and writes that are applied and acknowledged
// after a random latency, in order or not. Through the array ports of the
// accumulator it queues writes ahead of a kick and reads other addresses of a
// half that was just stored.
//
// The expected lines come from a word-by-word walk of the tile in the order of
// SimX (rows, then columns; every line once, in first-touch order; a byte is
// enabled only if it belongs to a word inside the matrix), so they do not
// depend on how the store cuts rows into segments. The expected accumulator
// reads follow the read rule of the store: per row and line, the words that
// lie on different banks in one cycle.
//
// Checked in every cycle: the kick handshake, st_done, the half lock, each
// accumulator read (banks, addresses, never while array writes are queued),
// each store request (line, byte enables, data, held until it is taken), and
// that no output depends combinationally on an input. Checked per kick: the
// memory image after st_done.

#include "VVX_dtcu_store_top.h"
#include <verilated.h>
#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef ENGINE
#define ENGINE 0
#endif

#if ENGINE == 1
static const uint32_t TILE_M = 64; // cluster engine
static const uint32_t N_MAX  = 128;
static const uint32_t NB     = 16; // accumulator banks
static const uint32_t TILE_NS[] = {16, 48, 128};
#else
static const uint32_t TILE_M = 32; // socket engine
static const uint32_t N_MAX  = 16;
static const uint32_t NB     = 4;
static const uint32_t TILE_NS[] = {16};
#endif

static const uint32_t LINE_WORDS = 16;
static const uint32_t RD_PHASES  = LINE_WORDS / NB; // read cycles of a full segment
static const uint64_t NONE       = ~0ull;
static const uint64_t WATCHDOG   = 200000;

// accumulator map: VX_dtcu_pkg::dtcu_acc_bank / dtcu_acc_addr
static uint32_t acc_bank(uint32_t m, uint32_t n) {
#if ENGINE == 1
  return ((n & 15) + ((m >> 2) & 15)) & 15;
#else
  (void)m;
  return (n >> 2) & 3;
#endif
}

static uint32_t acc_addr(uint32_t m, uint32_t n) {
#if ENGINE == 1
  return ((m & 63) << 3) | ((n >> 4) & 7);
#else
  return ((m & 31) << 2) | (n & 3);
#endif
}

static uint64_t timestamp = 0;
static uint64_t g_cycle = 0;
static uint64_t g_addr_mask = 0;
static std::string g_where = "start";

double sc_time_stamp() {
  return timestamp;
}

bool sim_trace_enabled() {
  return true;
}

#define CHECK(x, ...)                                                    \
  do {                                                                   \
    if (x)                                                               \
      break;                                                             \
    std::printf("FAILED: %s (line %d), cycle %llu, %s: ", #x, __LINE__,  \
                (unsigned long long)g_cycle, g_where.c_str());           \
    std::printf(__VA_ARGS__);                                            \
    std::printf("\n");                                                   \
    std::exit(1);                                                        \
  } while (false)

///////////////////////////////////////////////////////////////////////////////

struct Kick {
  uint32_t half;
  uint64_t ptrD; // byte address
  uint32_t ldmD; // elements
  uint32_t m0, n0;
  uint32_t m_valid, n_valid;
};

// port and memory behavior during one store
struct MemCfg {
  uint32_t bp_pct;   // the port is not ready in a cycle with this probability
  uint32_t lat_max;  // a write is acknowledged 1..lat_max cycles after its transfer
  bool     reorder;  // acknowledgements in random order instead of oldest first
  uint32_t load_pct; // the load channel requests the port in a cycle with this probability
};

struct Job {
  std::string name;
  Kick   k{};
  MemCfg mc{0, 1, false, 0};
  bool   preload = true;     // write fresh values into the tile before the kick
  int    delay = 0;          // cycles from "tile written" to st_valid; -1: random
  uint32_t pend = 0;         // array writes queued up to and including the kick transfer
  bool   disturb = false;    // once the lock is down: poison the half and read other addresses of it
  bool   filler = false;     // write the other half in every free cycle of the store
  bool   rate = false;       // check the line rate (needs an always-ready memory)
  bool   want_merge = false; // the tile must have a line shared by two rows
  bool   quiet = false;      // no line in the log
};

struct ExpLine {
  uint64_t line;
  uint16_t wen;
  uint32_t w[LINE_WORDS];
  uint32_t rows;     // rows with words in this line
  uint32_t last_row;
};

struct ExpRead {
  uint16_t en;
  uint16_t addr[16];
};

struct Expect {
  std::vector<ExpLine> lines;
  std::vector<ExpRead> reads;
  uint32_t merged = 0; // lines shared by two or more rows
};

static uint64_t tile_base(const Kick& k) {
  return (k.ptrD + ((uint64_t(k.m0) * k.ldmD + k.n0) << 2)) & g_addr_mask;
}

// acc: the half as [m * N_MAX + n]
static Expect build_expect(const Kick& k, const std::vector<uint32_t>& acc) {
  Expect e;
  const uint64_t base = tile_base(k);
  std::unordered_map<uint64_t, size_t> seen;
  for (uint32_t m = 0; m < k.m_valid; ++m) {
    uint32_t seg_idx = 0;
    for (uint32_t n = 0; n < k.n_valid; ++n) {
      const uint64_t addr = (base + ((uint64_t(m) * k.ldmD + n) << 2)) & g_addr_mask;
      const uint64_t line = addr >> 6;
      const uint32_t pos  = (addr >> 2) & 15;
      if (e.lines.empty() || e.lines.back().line != line) {
        CHECK(!seen.count(line), "test error: the tile comes back to line 0x%llx", (unsigned long long)line);
        seen[line] = e.lines.size();
        ExpLine l{};
        l.line = line;
        l.last_row = ~0u;
        e.lines.push_back(l);
      }
      ExpLine& l = e.lines.back();
      CHECK(!((l.wen >> pos) & 1), "test error: two D words at one address");
      l.wen |= uint16_t(1u << pos);
      l.w[pos] = acc[m * N_MAX + n];
      if (l.last_row != m) {
        l.last_row = m;
        ++l.rows;
      }
      // a segment ends with the line or with the row
      if (pos == 15 || n + 1 == k.n_valid) {
        const uint32_t len = n + 1 - seg_idx;
        const uint32_t phases = std::min(len, RD_PHASES);
        for (uint32_t c = 0; c < phases; ++c) {
          ExpRead r{};
          for (uint32_t j = c; j < len; j += RD_PHASES) {
            const uint32_t b = acc_bank(m, seg_idx + j);
            CHECK(!((r.en >> b) & 1), "test error: two words of one read cycle on bank %u", b);
            r.en |= uint16_t(1u << b);
            r.addr[b] = uint16_t(acc_addr(m, seg_idx + j));
          }
          e.reads.push_back(r);
        }
        seg_idx = n + 1;
      }
    }
  }
  for (auto& l : e.lines) {
    if (l.rows > 1)
      ++e.merged;
  }
  return e;
}

// sparse memory: a byte that was never written reads as a pattern of its address
class Memory {
public:
  typedef std::array<uint8_t, 64> Line;

  static uint8_t pattern(uint64_t addr) {
    uint64_t x = (addr + 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
    x ^= x >> 31;
    return uint8_t(x) | 1;
  }

  Line& line(uint64_t l) {
    auto it = lines_.find(l);
    if (it == lines_.end()) {
      Line init;
      for (uint32_t b = 0; b < 64; ++b)
        init[b] = pattern((l << 6) | b);
      it = lines_.emplace(l, init).first;
    }
    return it->second;
  }

  void write(uint64_t l, uint64_t byteen, const uint32_t* w) {
    Line& d = this->line(l);
    for (uint32_t b = 0; b < 64; ++b) {
      if ((byteen >> b) & 1)
        d[b] = uint8_t(w[b / 4] >> (8 * (b % 4)));
    }
  }

  const std::unordered_map<uint64_t, Line>& lines() const { return lines_; }

private:
  std::unordered_map<uint64_t, Line> lines_;
};

static uint64_t wen_to_byteen(uint16_t wen) {
  uint64_t be = 0;
  for (uint32_t p = 0; p < LINE_WORDS; ++p) {
    if ((wen >> p) & 1)
      be |= 0xfull << (4 * p);
  }
  return be;
}

///////////////////////////////////////////////////////////////////////////////

struct Outs {
  uint32_t st_ready, st_done, lock;
  uint32_t sr_valid;
  uint64_t sr_line, sr_byteen;
  uint32_t sr_data[LINE_WORDS];
  uint32_t lrd_en, lrd_half;
  uint32_t lrd_addr[16];
  uint32_t pending;
};

struct Totals {
  uint64_t kicks = 0, lines = 0, merged = 0, reads = 0;
  uint64_t yields = 0;      // cycles a request waited because the load channel took the port
  uint64_t stalls = 0;      // cycles a request waited for the port
  uint64_t two_ports = 0;   // cycles with a store read and a line write on the other half
  uint64_t pend_waits = 0;  // cycles the store waited for queued array writes
  uint64_t disturbs = 0;    // cycles with foreign reads while lines of the tile were still inside the store
  uint64_t poison = 0;      // poison writes while lines of the tile were still inside the store
  uint64_t early = 0;       // kicks offered while the previous store was still running
  uint64_t back2back = 0;   // kicks taken in the cycle after st_done
};

class Bench {
public:
  explicit Bench(uint64_t seed) : rng_(seed) {
    dut_ = new VVX_dtcu_store_top();
  #ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    dut_->trace(tfp_, 99);
    tfp_->open("trace.vcd");
  #endif
    for (auto& s : shadow_)
      s.assign(TILE_M * N_MAX, 0);
    dut_->clk = 0;
    this->idle_inputs();
    dut_->reset = 1;
    for (int i = 0; i < 4; ++i)
      this->tick();
    dut_->reset = 0;
    dut_->eval();
    const uint32_t aw = dut_->cfg_addr_w;
    CHECK(aw >= 32 && aw <= 64, "address width %u", aw);
    g_addr_mask = (aw == 64) ? ~0ull : ((1ull << aw) - 1);
    last_event_ = cyc_;
  }

  ~Bench() {
  #ifdef VCD_OUTPUT
    tfp_->close();
    delete tfp_;
  #endif
    dut_->final();
    delete dut_;
  }

  uint64_t cycle() const { return cyc_; }
  const Totals& totals() const { return tot_; }
  uint64_t addr_bits() const { return dut_->cfg_addr_w; }

  uint32_t rnd(uint32_t n) { return uint32_t(rng_() % n); }
  uint32_t rnd32() { return uint32_t(rng_()); }
  uint64_t rnd64() { return rng_(); }

  // write every element of both halves once
  void init_accumulator() {
    g_where = "accumulator init";
    for (uint32_t h = 0; h < 2; ++h)
      for (uint32_t m = 0; m < TILE_M; ++m)
        for (uint32_t n = 0; n < N_MAX; ++n)
          wq_.push_back({h, m, n, this->rnd32(), false});
    while (!wq_.empty())
      this->step();
  }

  void add(const Job& job) { jobs_.push_back(job); }

  // run every queued job to its st_done
  void run() {
    while (!jobs_.empty() || nxt_.have || cur_.active)
      this->step();
    // let the remaining accumulator writes finish and look for late activity
    for (int i = 0; i < 8 || !wq_.empty(); ++i)
      this->step();
    g_where = "end of run";
    this->compare_memory();
  }

private:
  struct AccWrite {
    uint32_t half, m, n, data;
    bool     prep; // belongs to the tile of the next kick
  };

  struct PendingAck {
    uint64_t ready_at;
    uint64_t line, byteen;
    uint32_t w[LINE_WORDS];
  };

  struct Next {
    bool     have = false;
    Job      job;
    int      phase = 0;      // 0: tile being written, 1: delay, 2: st_valid, 3: queued-write sequence
    int      delay_left = 0;
    uint64_t prep_left = 0;
    uint32_t pend_step = 0;
    bool     offered_early = false;
    std::vector<std::pair<uint32_t, uint32_t>> pend_elems; // in push order
  };

  struct Cur {
    bool     active = false; // from the kick transfer through the cycle of st_done
    Job      job;
    Expect   exp;
    uint64_t T = 0;
    size_t   reads = 0, lines = 0, acks = 0;
    uint64_t first_read = NONE, last_read = NONE, last_xfer = NONE, last_ack = NONE;
    bool     poisoned = false;
    uint32_t pend_n = 0;     // array writes that were queued for this kick
    uint64_t yields = 0, stalls = 0, two_ports = 0, pend_waits = 0, disturbs = 0, poison = 0;
  };

  void idle_inputs() {
    dut_->st_valid = 0;
    dut_->st_half = 0;
    dut_->st_ptrD = 0;
    dut_->st_ldmD = 0;
    dut_->st_m0 = 0;
    dut_->st_n0 = 0;
    dut_->st_m_valid = 1;
    dut_->st_n_valid = 1;
    dut_->sr_ready = 0;
    dut_->sr_ack = 0;
    dut_->lw_en = 0;
    dut_->cw_en = 0;
    dut_->cr_en = 0;
  }

  void tick() {
    dut_->clk = 0;
    dut_->eval();
  #ifdef VCD_OUTPUT
    tfp_->dump(timestamp);
  #endif
    ++timestamp;
    dut_->clk = 1;
    dut_->eval();
  #ifdef VCD_OUTPUT
    tfp_->dump(timestamp);
  #endif
    ++timestamp;
    ++cyc_;
    g_cycle = cyc_;
  }

  Outs sample() {
    Outs o;
    std::memset(&o, 0, sizeof(o));
    o.st_ready  = dut_->st_ready;
    o.st_done   = dut_->st_done;
    o.lock      = dut_->st_rd_lock;
    o.sr_valid  = dut_->sr_valid;
    o.sr_line   = dut_->sr_line;
    o.sr_byteen = dut_->sr_byteen;
    for (uint32_t p = 0; p < LINE_WORDS; ++p)
      o.sr_data[p] = dut_->sr_data[p];
    o.lrd_en   = dut_->lrd_en;
    o.lrd_half = dut_->lrd_half;
    for (uint32_t b = 0; b < 16; ++b)
      o.lrd_addr[b] = (dut_->lrd_addr[b / 2] >> (16 * (b % 2))) & 0xffff;
    o.pending = dut_->acc_wr_pending;
    return o;
  }

  void event() { last_event_ = cyc_; }

  ///////////////////////////////////////////////////////////////////////////

  void step() {
    // outputs of this cycle, still with the inputs of the previous cycle
    const Outs o1 = this->sample();
    this->drive(o1);
    dut_->eval();
    const Outs o = this->sample();
    CHECK(std::memcmp(&o1, &o, sizeof(Outs)) == 0, "an output changed with the inputs of the same cycle");
    this->check(o);
    const bool st_fire = dut_->st_valid && o.st_ready;
    const bool sr_fire = o.sr_valid && dut_->sr_ready;
    this->tick();
    this->after_edge(o, st_fire, sr_fire);
    CHECK(cyc_ - last_event_ < WATCHDOG, "watchdog: no kick, read, request, acknowledgement or st_done for %llu cycles",
          (unsigned long long)WATCHDOG);
  }

  // elements of the tile that lie on one bank, in the order the store reads them
  std::vector<std::pair<uint32_t, uint32_t>> bank_elems(const Kick& k, uint32_t bank, uint32_t count) {
    std::vector<std::pair<uint32_t, uint32_t>> v;
    for (uint32_t m = 0; m < k.m_valid && v.size() < count; ++m)
      for (uint32_t n = 0; n < k.n_valid && v.size() < count; ++n)
        if (acc_bank(m, n) == bank)
          v.push_back({m, n});
    return v;
  }

  void load_next() {
    nxt_ = Next();
    nxt_.have = true;
    nxt_.job = jobs_.front();
    jobs_.pop_front();
    const Job& j = nxt_.job;
    if (j.preload) {
      for (uint32_t m = 0; m < j.k.m_valid; ++m)
        for (uint32_t n = 0; n < j.k.n_valid; ++n) {
          wq_.push_back({j.k.half, m, n, this->rnd32(), true});
          ++nxt_.prep_left;
        }
    }
    if (j.pend) {
      // push order: the element the store reads first goes last
      auto v = this->bank_elems(j.k, acc_bank(0, 0), j.pend);
      std::reverse(v.begin(), v.end());
      nxt_.pend_elems = v;
    }
    nxt_.delay_left = (j.delay < 0) ? int(this->rnd(24)) : j.delay;
  }

  void drive(const Outs& o) {
    Cur& c = cur_;
    this->idle_inputs();

    if (!nxt_.have && !jobs_.empty())
      this->load_next();

    // ---- store channel: port, load channel, acknowledgements
    const MemCfg mc = c.active ? c.job.mc : MemCfg{0, 1, false, 0};
    const bool port_ready = (this->rnd(100) >= mc.bp_pct);
    if (load_burst_ == 0 && mc.load_pct != 0 && this->rnd(100) < mc.load_pct)
      load_burst_ = 1 + ((this->rnd(4) == 0) ? this->rnd(12) : 0);
    const bool lr_valid = (load_burst_ != 0);
    if (lr_valid && port_ready)
      --load_burst_; // the load channel takes the port
    sr_ready_ = port_ready && !lr_valid;
    dut_->sr_ready = sr_ready_;
    if (o.sr_valid && !sr_ready_) {
      if (lr_valid && port_ready)
        ++c.yields;
      else
        ++c.stalls;
    }

    sr_ack_ = false;
    {
      std::vector<size_t> ready;
      for (size_t i = 0; i < acks_.size(); ++i) {
        if (acks_[i].ready_at <= cyc_)
          ready.push_back(i);
      }
      if (!ready.empty()) {
        const size_t i = mc.reorder ? ready[this->rnd(uint32_t(ready.size()))] : ready[0];
        mem_.write(acks_[i].line, acks_[i].byteen, acks_[i].w);
        acks_.erase(acks_.begin() + i);
        sr_ack_ = true;
        ++c.acks;
        c.last_ack = cyc_;
        this->event();
      }
    }
    dut_->sr_ack = sr_ack_;

    const bool reads_done = c.active && (c.last_read != NONE);

    // ---- once the lock of a disturbed store is down: poison the tile, last rows first
    if (reads_done && c.job.disturb && !c.poisoned) {
      c.poisoned = true;
      CHECK(((o.lock >> c.job.k.half) & 1) == 0, "lock still up after the last read");
      const uint32_t total = c.job.k.m_valid * c.job.k.n_valid;
      for (uint32_t i = (total > 512) ? (total - 512) : 0; i < total; ++i)
        wq_.push_front({c.job.k.half, i / c.job.k.n_valid, i % c.job.k.n_valid, 0xDEAD0000u | i, false});
    }

    // ---- line write port: the queue head, if its half is not locked
    bool lw = false;
    if (!wq_.empty() && !((o.lock >> wq_.front().half) & 1)) {
      const AccWrite w = wq_.front();
      wq_.pop_front();
      this->line_write(w.half, w.m, w.n, w.data);
      lw = true;
      if (w.prep) {
        CHECK(nxt_.have && nxt_.prep_left != 0, "test error: stray tile write");
        --nxt_.prep_left;
      }
      if (reads_done && w.half == c.job.k.half && !sr_idle(o))
        ++c.poison;
    }
    // ---- filler: any element of the other half
    if (!lw && c.active && c.job.filler) {
      this->line_write(c.job.k.half ^ 1, this->rnd(TILE_M), this->rnd(N_MAX), this->rnd32());
      lw = true;
    }
    if (lw && o.lrd_en != 0 && dut_->lw_half != o.lrd_half)
      ++c.two_ports;

    // ---- array read port: other addresses of the half that was just stored
    if (reads_done && c.job.disturb) {
      dut_->cr_en = 0xffff;
      dut_->cr_half = c.job.k.half;
      dut_->cr_addr = this->rnd(TILE_M * N_MAX / NB);
      if (!sr_idle(o))
        ++c.disturbs;
    }

    // ---- kick
    if (nxt_.have) {
      const Job& j = nxt_.job;
      if (nxt_.phase == 0 && nxt_.prep_left == 0)
        nxt_.phase = j.pend ? 3 : 1;
      if (nxt_.phase == 1) {
        if (nxt_.delay_left == 0)
          nxt_.phase = 2;
        else
          --nxt_.delay_left;
      }
      bool st_valid = (nxt_.phase == 2);
      if (nxt_.phase == 3 && !c.active && o.st_ready && wq_.empty()) {
        // queued array writes, the last one in the cycle of the kick transfer;
        // until then an array read keeps the bank busy so that they pile up
        const uint32_t n_el = uint32_t(nxt_.pend_elems.size());
        const uint32_t i = nxt_.pend_step++;
        const auto el = nxt_.pend_elems[i];
        const uint32_t data = this->rnd32();
        dut_->cw_en = 1;
        dut_->cw_half = j.k.half;
        dut_->cw_m = el.first;
        dut_->cw_n = el.second;
        dut_->cw_data = data;
        shadow_[j.k.half][el.first * N_MAX + el.second] = data;
        if (i + 1 < n_el) {
          dut_->cr_en = uint16_t(1u << acc_bank(el.first, el.second));
          dut_->cr_half = j.k.half;
          dut_->cr_addr = this->rnd(TILE_M * N_MAX / NB);
        } else {
          st_valid = true;
        }
      }
      if (st_valid) {
        dut_->st_valid   = 1;
        dut_->st_half    = j.k.half;
        dut_->st_ptrD    = j.k.ptrD;
        dut_->st_ldmD    = j.k.ldmD;
        dut_->st_m0      = j.k.m0;
        dut_->st_n0      = j.k.n0;
        dut_->st_m_valid = j.k.m_valid;
        dut_->st_n_valid = j.k.n_valid;
        if (!o.st_ready)
          nxt_.offered_early = true;
      }
    }
  }

  // no request of the running store is waiting or still to come
  bool sr_idle(const Outs& o) const {
    return !cur_.active || (!o.sr_valid && cur_.lines == cur_.exp.lines.size());
  }

  void line_write(uint32_t half, uint32_t m, uint32_t n, uint32_t data) {
    dut_->lw_en = 1;
    dut_->lw_half = half;
    dut_->lw_m = m;
    dut_->lw_n = n;
    dut_->lw_data = data;
    shadow_[half][m * N_MAX + n] = data;
  }

  ///////////////////////////////////////////////////////////////////////////

  void check(const Outs& o) {
    Cur& c = cur_;
    const uint32_t half = c.job.k.half;
    const bool running = c.active && (cyc_ > c.T);

    // kick handshake: not ready from the cycle after the transfer through the cycle of st_done
    CHECK(o.st_ready == (running ? 0u : 1u), "st_ready = %u", o.st_ready);

    // accumulator reads
    if (o.lrd_en != 0) {
      CHECK(running, "accumulator read outside a store");
      CHECK(cyc_ >= c.T + 2, "accumulator read %llu cycle(s) after the kick", (unsigned long long)(cyc_ - c.T));
      CHECK(o.lrd_half == half, "read of half %u, the store is on half %u", o.lrd_half, half);
      CHECK(((o.pending >> half) & 1) == 0, "accumulator read while array writes are queued for the half");
      CHECK(c.reads < c.exp.reads.size(), "more read cycles than the tile needs (%zu)", c.exp.reads.size());
      const ExpRead& r = c.exp.reads[c.reads];
      CHECK(o.lrd_en == r.en, "read cycle %zu: banks 0x%04x, expected 0x%04x", c.reads, o.lrd_en, r.en);
      for (uint32_t b = 0; b < 16; ++b) {
        if ((r.en >> b) & 1)
          CHECK(o.lrd_addr[b] == r.addr[b], "read cycle %zu, bank %u: address %u, expected %u", c.reads, b,
                o.lrd_addr[b], r.addr[b]);
      }
      if (c.reads == 0)
        c.first_read = cyc_;
      ++c.reads;
      if (c.reads == c.exp.reads.size())
        c.last_read = cyc_;
      this->event();
    } else if (running && c.last_read == NONE && cyc_ >= c.T + 2 && ((o.pending >> half) & 1)) {
      ++c.pend_waits;
    }
    if (running)
      CHECK(o.lrd_half == half, "lrd_half = %u during a store of half %u", o.lrd_half, half);

    // half lock: from the cycle after the transfer through the cycle of the last read
    const uint32_t exp_lock = (running && (c.last_read == NONE || cyc_ <= c.last_read)) ? (1u << half) : 0;
    CHECK(o.lock == exp_lock, "st_rd_lock = %u, expected %u", o.lock, exp_lock);

    // store requests
    if (o.sr_valid) {
      CHECK(running, "store request outside a kick");
      CHECK(c.lines < c.exp.lines.size(), "more D lines than the tile has (%zu)", c.exp.lines.size());
      const ExpLine& l = c.exp.lines[c.lines];
      CHECK(o.sr_line == l.line, "D line %zu: line 0x%llx, expected 0x%llx", c.lines,
            (unsigned long long)o.sr_line, (unsigned long long)l.line);
      CHECK(o.sr_byteen == wen_to_byteen(l.wen), "D line %zu (0x%llx): byte enables 0x%016llx, expected 0x%016llx",
            c.lines, (unsigned long long)l.line, (unsigned long long)o.sr_byteen,
            (unsigned long long)wen_to_byteen(l.wen));
      for (uint32_t p = 0; p < LINE_WORDS; ++p)
        CHECK(o.sr_data[p] == l.w[p], "D line %zu (0x%llx), word %u: 0x%08x, expected 0x%08x", c.lines,
              (unsigned long long)l.line, p, o.sr_data[p], l.w[p]);
    } else {
      CHECK(!sr_waiting_, "a store request was withdrawn before it was taken");
    }

    // end of the kick: one pulse, in the cycle after the last acknowledgement
    const bool all_acked = c.active && c.lines == c.exp.lines.size() && c.acks == c.exp.lines.size();
    if (o.st_done) {
      CHECK(running, "st_done outside a kick");
      CHECK(all_acked, "st_done with %zu of %zu lines transferred and %zu acknowledged", c.lines,
            c.exp.lines.size(), c.acks);
      CHECK(cyc_ >= c.last_ack + 1, "st_done in the cycle of the last acknowledgement");
      CHECK(!o.sr_valid, "st_done with a request pending");
    }
    if (all_acked && cyc_ == c.last_ack + 1)
      CHECK(o.st_done, "no st_done in the cycle after the last acknowledgement");
  }

  void after_edge(const Outs& o, bool st_fire, bool sr_fire) {
    Cur& c = cur_;
    sr_waiting_ = o.sr_valid && !sr_fire;

    if (sr_fire) {
      PendingAck a;
      a.ready_at = cyc_ + this->rnd(c.job.mc.lat_max); // this edge + 1 .. lat_max cycles
      a.line = o.sr_line;
      a.byteen = o.sr_byteen;
      std::memcpy(a.w, o.sr_data, sizeof(a.w));
      acks_.push_back(a);
      ++c.lines;
      c.last_xfer = cyc_ - 1;
      this->event();
    }

    if (o.st_done)
      this->finish_kick();

    if (st_fire) {
      CHECK(!c.active, "test error: kick taken during a store");
      const bool early = nxt_.offered_early;
      const bool b2b = (last_done_ != NONE) && (cyc_ - 1 == last_done_ + 1);
      c = Cur();
      c.active = true;
      c.job = nxt_.job;
      c.T = cyc_ - 1;
      c.pend_n = uint32_t(nxt_.pend_elems.size());
      nxt_.have = false;
      g_where = c.job.name;
      c.exp = build_expect(c.job.k, shadow_[c.job.k.half]);
      for (auto& l : c.exp.lines)
        exp_mem_.write(l.line, wen_to_byteen(l.wen), l.w);
      if (c.job.want_merge)
        CHECK(c.exp.merged != 0, "test error: no line of this tile is shared by two rows");
      ++tot_.kicks;
      tot_.early += early;
      tot_.back2back += b2b;
      this->event();
    }
  }

  void finish_kick() {
    Cur& c = cur_;
    const Job& j = c.job;
    const size_t nl = c.exp.lines.size();
    CHECK(c.reads == c.exp.reads.size(), "st_done after %zu of %zu read cycles", c.reads, c.exp.reads.size());
    CHECK(acks_.empty(), "test error: acknowledgements left");

    // memory image: the D words of the tile, nothing else
    for (auto& l : c.exp.lines)
      this->compare_line(l.line);

    const uint64_t rd_cycles = c.last_xfer - c.first_read;
    if (j.rate) {
      CHECK(rd_cycles <= c.exp.reads.size() + 16, "%zu lines took %llu cycles from the first read, limit %zu", nl,
            (unsigned long long)rd_cycles, c.exp.reads.size() + 16);
    }
    // n queued writes: n - 1 are left after the kick cycle and leave one per cycle
    if (c.pend_n >= 3) {
      CHECK(c.pend_waits != 0, "the store never waited for the queued array writes");
      CHECK(c.first_read >= c.T + c.pend_n + 1, "first read %llu cycles after the kick with %u array writes queued",
            (unsigned long long)(c.first_read - c.T), c.pend_n);
    }
    if (j.disturb)
      CHECK(c.disturbs != 0 && c.poison != 0, "no line was inside the store while its half was disturbed");
    if (j.filler)
      CHECK(c.two_ports != 0, "no cycle with a store read and a line write on the other half");
    if (j.mc.load_pct >= 50 && nl >= 32)
      CHECK(c.yields != 0, "the store never had to yield to the load channel");

    if (!j.quiet) {
      std::printf("%-56s half %u  %2ux%-3u  %3zu lines (%3u shared)  %3zu read cycles, first +%llu, last line +%llu, done +%llu\n",
                  j.name.c_str(), j.k.half, j.k.m_valid, j.k.n_valid, nl, c.exp.merged, c.exp.reads.size(),
                  (unsigned long long)(c.first_read - c.T), (unsigned long long)(c.last_xfer - c.first_read),
                  (unsigned long long)(cyc_ - 1 - c.T));
    }

    tot_.lines += nl;
    tot_.merged += c.exp.merged;
    tot_.reads += c.exp.reads.size();
    tot_.yields += c.yields;
    tot_.stalls += c.stalls;
    tot_.two_ports += c.two_ports;
    tot_.pend_waits += c.pend_waits;
    tot_.disturbs += c.disturbs;
    tot_.poison += c.poison;
    last_done_ = cyc_ - 1;
    c.active = false;
    this->event();
  }

  void compare_line(uint64_t l) {
    const Memory::Line& got = mem_.line(l);
    const Memory::Line& exp = exp_mem_.line(l);
    for (uint32_t b = 0; b < 64; ++b)
      CHECK(got[b] == exp[b], "memory line 0x%llx, byte %u: 0x%02x, expected 0x%02x", (unsigned long long)l, b,
            got[b], exp[b]);
  }

  void compare_memory() {
    CHECK(mem_.lines().size() == exp_mem_.lines().size(), "%zu memory lines written, expected %zu",
          mem_.lines().size(), exp_mem_.lines().size());
    for (auto& kv : exp_mem_.lines())
      this->compare_line(kv.first);
  }

  VVX_dtcu_store_top* dut_;
#ifdef VCD_OUTPUT
  VerilatedVcdC* tfp_;
#endif
  std::mt19937_64 rng_;
  uint64_t cyc_ = 0;
  uint64_t last_event_ = 0;
  uint64_t last_done_ = NONE;

  std::vector<uint32_t> shadow_[2]; // accumulator contents as written: [half][m * N_MAX + n]
  Memory mem_, exp_mem_;

  std::deque<Job> jobs_;
  Next nxt_;
  Cur  cur_;
  std::deque<AccWrite> wq_;
  std::vector<PendingAck> acks_;
  uint32_t load_burst_ = 0;
  bool sr_ready_ = false;
  bool sr_ack_ = false;
  bool sr_waiting_ = false;
  Totals tot_;
};

///////////////////////////////////////////////////////////////////////////////

static const MemCfg MEM_FAST   = {0, 1, false, 0};   // always ready, acknowledged in the next cycle
static const MemCfg MEM_MED    = {30, 8, false, 30};
static const MemCfg MEM_REORD  = {30, 8, true, 0};
static const MemCfg MEM_SLOW   = {0, 60, true, 0};   // slow acknowledgements
static const MemCfg MEM_BP90   = {90, 1, false, 0};  // port almost never ready
static const MemCfg MEM_LOAD   = {0, 1, false, 90};  // load channel almost always first
static const MemCfg MEM_WORST  = {90, 60, true, 50};
static const MemCfg MEM_ALL[]  = {MEM_FAST, MEM_MED, MEM_REORD, MEM_SLOW, MEM_BP90, MEM_LOAD, MEM_WORST};

static Kick kick(uint32_t half, uint64_t ptr, uint32_t ldm, uint32_t m0, uint32_t n0, uint32_t mv, uint32_t nv) {
  Kick k;
  k.half = half;
  k.ptrD = ptr & g_addr_mask & ~3ull;
  k.ldmD = ldm;
  k.m0 = m0;
  k.n0 = n0;
  k.m_valid = mv;
  k.n_valid = nv;
  return k;
}

static std::string fmt(const char* f, ...) {
  char buf[256];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof(buf), f, ap);
  va_end(ap);
  return buf;
}

static void directed(Bench& bench) {
  const uint32_t n_tn = sizeof(TILE_NS) / sizeof(TILE_NS[0]);
  const uint32_t TN = N_MAX; // widest tile
  uint32_t h = 0;
  auto job = [&](const std::string& name, Kick k, MemCfg mc) {
    Job j;
    j.name = name;
    j.k = k;
    j.mc = mc;
    return j;
  };

  // full aligned tile, always-ready memory: line rate
  for (int i = 0; i < 2; ++i) {
    Job j = job("full tile, aligned, always-ready memory (rate)", kick(h++ & 1, 0x10000000 + 0x100000 * i, TN, 0, 0, TILE_M, TN), MEM_FAST);
    j.rate = true;
    bench.add(j);
  }

  // every pointer alignment, rows back to back in memory (a line is shared by two rows unless aligned)
  for (uint32_t t = 0; t < n_tn; ++t) {
    const uint32_t tn = TILE_NS[t];
    for (uint32_t a = 0; a < 16; ++a) {
      Job j = job(fmt("full tile %ux%u, D at byte %u of a line", TILE_M, tn, 4 * a),
                  kick(h++ & 1, 0x20000000 + 0x1000000ull * t + 0x10000 * a + 4 * a, tn, 0, 0, TILE_M, tn), MEM_ALL[(a + t) % 4]);
      j.want_merge = (a != 0);
      j.rate = ((a + t) % 4 == 0);
      bench.add(j);
    }
  }

  // leading dimension larger than the row: gaps between the rows
  {
    const uint32_t extra[] = {1, 7, 16, 21, 1000, (1u << 20) + 4};
    uint32_t i = 0;
    for (uint32_t t = 0; t < n_tn; ++t) {
      const uint32_t tn = TILE_NS[t];
      for (uint32_t x : extra) {
        const uint32_t a = (5 * i + 3) % 16;
        Job j = job(fmt("tile %ux%u, ldmD = N + %u, D at byte %u", TILE_M, tn, x, 4 * a),
                    kick(h++ & 1, 0x30000000 + 0x1000000ull * i + 4 * a, tn + x, 0, 0, TILE_M, tn), MEM_ALL[i % 7]);
        ++i;
        bench.add(j);
      }
    }
  }

  // ragged tiles of a matrix with ldmD = N: the tile is the last one in its row of tiles
  {
    uint32_t i = 0;
    for (uint32_t t = 0; t < n_tn; ++t) {
      const uint32_t tn = TILE_NS[t];
      const uint32_t shapes[][2] = {{1, 1}, {1, tn}, {TILE_M, 1}, {TILE_M - 1, tn - 1}, {3, 5}, {TILE_M, 3},
                                    {2, tn - 1}, {TILE_M / 2 + 1, tn / 2 + 1}, {TILE_M, tn - 4}, {5, tn}};
      for (auto& s : shapes) {
        const uint32_t m0 = TILE_M * (i % 3), n0 = tn * (i % 4);
        const uint32_t a = (7 * i + 1) % 16;
        // m_valid = 1 here is the last row of a matrix with more rows: ldmD still counts
        Job j = job(fmt("ragged tile %ux%u of %u at (%u,%u), ldmD = N", s[0], s[1], tn, m0, n0),
                    kick(h++ & 1, 0x40000000 + 0x1000000ull * i + 4 * a, n0 + s[1], m0, n0, s[0], s[1]), MEM_ALL[(i + 2) % 7]);
        ++i;
        bench.add(j);
      }
    }
  }

  // narrow matrices: several rows in one line
  {
    const uint32_t widths[] = {1, 2, 3, 5, 7, 11};
    uint32_t i = 0;
    for (uint32_t n : widths) {
      const uint32_t a = (3 * i + 2) % 16;
      Job j = job(fmt("matrix %u columns wide, ldmD = %u, D at byte %u", n, n, 4 * a),
                  kick(h++ & 1, 0x50000000 + 0x1000000ull * i + 4 * a, n, TILE_M * (i % 2), 0, TILE_M, n), MEM_ALL[i % 7]);
      j.want_merge = true;
      ++i;
      bench.add(j);
      Job j2 = job(fmt("matrix %u columns wide, ldmD = %u, D at byte %u", n, n + 1, 4 * a),
                   kick(h++ & 1, 0x58000000 + 0x1000000ull * i + 4 * a, n + 1, 0, 0, TILE_M - 3, n), MEM_ALL[(i + 3) % 7]);
      j2.want_merge = true;
      bench.add(j2);
    }
  }

  // one-row matrices: the leading dimension is not used and may be anything
  {
    uint32_t i = 0;
    for (uint32_t t = 0; t < n_tn; ++t) {
      const uint32_t tn = TILE_NS[t];
      const uint32_t ldms[] = {0, 3, 0xffffffffu};
      for (uint32_t ldm : ldms) {
        const uint32_t n0 = tn * (i % 3) * 5, nv = (i % 2) ? tn : (tn - 3);
        bench.add(job(fmt("one row, ldmD = %u, columns %u..%u", ldm, n0, n0 + nv - 1),
                      kick(h++ & 1, 0x60000000 + 0x1000000ull * i + 4 * ((i * 5) % 16), ldm, 0, n0, 1, nv), MEM_ALL[i % 7]));
        ++i;
      }
    }
  }

  // large leading dimensions and origins: the address product uses its upper bits and wraps
  {
    const uint32_t m_top = (65535 / TILE_M) * TILE_M, n_top = (65535 / TN) * TN;
    bench.add(job("ldmD = 2^20 + 4, tile origin (5 tiles, 3 tiles)",
                  kick(h++ & 1, 0x70000000 + 12, (1u << 20) + 4, 5 * TILE_M, 3 * TN, 7, TN - 1), MEM_MED));
    bench.add(job("ldmD = 0x7ffffffc, last tile of a 65535-row matrix",
                  kick(h++ & 1, 0x71000000 + 40, 0x7ffffffcu, m_top, n_top, 65535 - m_top, 65535 - n_top), MEM_REORD));
    bench.add(job("ldmD = 0xffffffff, row origin at the top",
                  kick(h++ & 1, 0x123456789abcull, 0xffffffffu, m_top, 0, 9, 13), MEM_FAST));
    // the tile crosses the end of the address space
    bench.add(job("tile across the end of the address space",
                  kick(h++ & 1, g_addr_mask - 64 * 5 - 19, TN, 0, 0, TILE_M, TN), MEM_MED));
    bench.add(job("tile base wraps the address space",
                  kick(h++ & 1, g_addr_mask - 1023, TN + 5, 2 * TILE_M, TN, TILE_M, TN), MEM_FAST));
  }

  // port and memory behavior
  {
    uint32_t i = 0;
    for (const MemCfg& mc : MEM_ALL) {
      const uint32_t tn = TILE_NS[i % n_tn];
      bench.add(job(fmt("port not ready %u%%, load %u%%, ack latency <= %u, %s", mc.bp_pct, mc.load_pct, mc.lat_max,
                        mc.reorder ? "any order" : "in order"),
                    kick(h++ & 1, 0x80000000 + 0x1000000ull * i + 4 * (i % 16), tn + (i % 3), 0, 0, TILE_M, tn), mc));
      ++i;
    }
  }

  // array writes still queued when the kick arrives
  {
    const uint32_t counts[] = {1, 2, 4, 8, 8, 8};
    uint32_t i = 0;
    for (uint32_t p : counts) {
      Job j = job(fmt("%u array writes queued up to the kick", p),
                  kick(i & 1, 0x90000000 + 0x1000000ull * i + 4 * ((i * 3) % 16), TN, 0, 0, TILE_M - (i % 2), TN), (i < 5) ? MEM_FAST : MEM_MED);
      j.pend = p;
      ++i;
      bench.add(j);
    }
  }

  // read capture: the half is overwritten and read by others as soon as its lock is down,
  // while the last lines wait behind a port that is not ready 90% of the time
  {
    for (uint32_t i = 0; i < 6; ++i) {
      const uint32_t tn = TILE_NS[i % n_tn];
      Job j = job("half overwritten and read by others after its last read",
                  kick(i & 1, 0xa0000000 + 0x1000000ull * i + 4 * ((i * 7) % 16), tn + (i % 2), 0, 0,
                       (i % 3 == 2) ? 3 : TILE_M, (i % 3 == 1) ? tn - 1 : tn), (i % 2) ? MEM_WORST : MEM_BP90);
      j.disturb = true;
      bench.add(j);
      // the next kick uses the same half: its tile is written over the poison
      Job j2 = job("same half again", kick(i & 1, 0xa8000000 + 0x1000000ull * i, tn, 0, 0, TILE_M / 2, tn), MEM_FAST);
      bench.add(j2);
    }
  }

  // line writes into the other half in every cycle of a store, then that half is stored as it is
  {
    for (uint32_t i = 0; i < 4; ++i) {
      Job j = job("other half written during the whole store",
                  kick(i & 1, 0xb0000000 + 0x1000000ull * i + 4 * i, TN, 0, 0, TILE_M, TN), (i % 2) ? MEM_MED : MEM_FAST);
      j.filler = true;
      bench.add(j);
      Job j2 = job("the half that was written, stored as it is",
                   kick((i & 1) ^ 1, 0xb8000000 + 0x1000000ull * i + 4 * (15 - i), TN + 2, 0, 0, TILE_M, TN), MEM_FAST);
      j2.preload = false;
      bench.add(j2);
    }
  }

  // kicks offered while the previous store is still running, taken back to back
  {
    for (uint32_t i = 0; i < 8; ++i) {
      Job j = job("kick offered early, same accumulator contents",
                  kick((i >> 1) & 1, 0xc0000000 + 0x1000000ull * i + 4 * ((i * 11) % 16), TN + (i % 2), 0, 0,
                       (i % 2) ? TILE_M : 2, (i % 4 == 3) ? 1 : TN), MEM_ALL[i % 4]);
      j.preload = false;
      bench.add(j);
    }
  }
}

static void random_jobs(Bench& bench, uint32_t count) {
  const uint32_t n_tn = sizeof(TILE_NS) / sizeof(TILE_NS[0]);
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t tn = TILE_NS[bench.rnd(n_tn)];
    // matrix
    const uint32_t M = (bench.rnd(4) == 0) ? 1 : (1 + bench.rnd(3 * TILE_M));
    uint32_t N;
    switch (bench.rnd(4)) {
    case 0:  N = 1 + bench.rnd(8); break;
    case 1:  N = tn * (1 + bench.rnd(3)); break;
    default: N = 1 + bench.rnd(3 * tn); break;
    }
    // tile
    const uint32_t m0 = TILE_M * bench.rnd((M + TILE_M - 1) / TILE_M);
    const uint32_t n0 = tn * bench.rnd((N + tn - 1) / tn);
    const uint32_t mv = std::min(TILE_M, M - m0);
    const uint32_t nv = std::min(tn, N - n0);
    uint32_t ldm;
    switch (bench.rnd(6)) {
    case 0:  ldm = N; break;
    case 1:  ldm = N + bench.rnd(4); break;
    case 2:  ldm = N + bench.rnd(40); break;
    case 3:  ldm = N + 16 * bench.rnd(8); break;
    case 4:  ldm = (1u << 20) + bench.rnd(1u << 12); break;
    default: ldm = N + (bench.rnd32() >> bench.rnd(32)); if (ldm < N) ldm = N; break;
    }
    if (M == 1 && bench.rnd(2))
      ldm = bench.rnd(3) ? bench.rnd32() : 0;
    uint64_t ptr = bench.rnd64();
    switch (bench.rnd(4)) {
    case 0:  ptr &= ~63ull; break;
    case 1:  ptr = g_addr_mask - bench.rnd(1u << 16); break;
    default: break;
    }
    Job j;
    j.name = fmt("random %u", i);
    j.k = kick(bench.rnd(2), ptr, ldm, m0, n0, mv, nv);
    j.mc = MEM_ALL[bench.rnd(7)];
    if (bench.rnd(4) == 0)
      j.mc = MemCfg{bench.rnd(3) * 45, 1 + bench.rnd(60), bench.rnd(2) != 0, bench.rnd(3) * 45};
    j.preload = (bench.rnd(5) != 0);
    j.delay = (bench.rnd(3) == 0) ? 0 : -1;
    j.filler = (bench.rnd(4) == 0);
    j.disturb = (bench.rnd(4) == 0);
    j.pend = (bench.rnd(8) == 0) ? (1 + bench.rnd(8)) : 0;
    j.quiet = true;
    bench.add(j);
  }
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);

  uint64_t seed = 1;
  uint32_t n_random = 600;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "seed=", 5) == 0)
      seed = std::strtoull(argv[i] + 5, nullptr, 0);
    else if (std::strncmp(argv[i], "random=", 7) == 0)
      n_random = uint32_t(std::strtoul(argv[i] + 7, nullptr, 0));
  }

  // registers without a reset start with random values
  Verilated::randReset(2);
  Verilated::randSeed(int(seed & 0x7fffffff) | 1);
  // DTCU_RAND_RESET selects the initial values of registers without reset:
  // 0 = all zeros, 1 = all ones, 2 = random (seed DTCU_RAND_SEED)
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));

  Bench bench(seed);
  std::printf("DTCU store test: ENGINE=%d (tile %ux%u, %u accumulator banks), %llu-bit addresses, seed %llu\n", ENGINE,
              TILE_M, N_MAX, NB, (unsigned long long)bench.addr_bits(), (unsigned long long)seed);

  std::printf("per kick: half, tile rows x columns, D lines (shared by two or more rows), accumulator read cycles,\n"
              "          first read (cycles after the kick), last line taken (cycles after the first read), st_done (cycles after the kick)\n");

  bench.init_accumulator();
  directed(bench);
  bench.run();
  const uint64_t n_directed = bench.totals().kicks;

  random_jobs(bench, n_random);
  bench.run();

  const Totals& t = bench.totals();
  std::printf("random kicks: %llu\n", (unsigned long long)(t.kicks - n_directed));
  std::printf("totals: %llu kicks, %llu D lines (%llu shared by rows), %llu read cycles\n", (unsigned long long)t.kicks,
              (unsigned long long)t.lines, (unsigned long long)t.merged, (unsigned long long)t.reads);
  std::printf("        requests waited %llu cycles for the load channel and %llu for the port\n",
              (unsigned long long)t.yields, (unsigned long long)t.stalls);
  std::printf("        %llu cycles with a store read and a line write on the other half\n", (unsigned long long)t.two_ports);
  std::printf("        %llu cycles waited for queued array writes\n", (unsigned long long)t.pend_waits);
  std::printf("        %llu foreign reads and %llu overwrites of a stored half with its lines still in the store\n",
              (unsigned long long)t.disturbs, (unsigned long long)t.poison);
  std::printf("        %llu kicks offered early, %llu taken in the cycle after st_done\n", (unsigned long long)t.early,
              (unsigned long long)t.back2back);
  CHECK(t.yields != 0 && t.stalls != 0 && t.two_ports != 0 && t.pend_waits != 0 && t.disturbs != 0 && t.poison != 0
        && t.early != 0 && t.back2back != 0 && t.merged != 0, "a situation the test is built for did not occur");

  std::printf("PASSED! (%llu kicks, %llu cycles)\n", (unsigned long long)t.kicks, (unsigned long long)bench.cycle());
  return 0;
}
