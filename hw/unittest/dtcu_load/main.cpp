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

// Unit test of the DTCU load path: address generator, request window and fill,
// writing into the streaming-operand buffer, the accumulator and a record of
// the stationary operand registers.
//
// The bench plays the control unit (load kicks, the two write blocks, the load
// gate) and the memory port arbiter with a functional memory behind it (random
// back-pressure per port, random latency, responses in order or not, two in
// one cycle on the two-port engine). The memory is only read here and a word's
// content is a hash of its address, so every word found in the engine's
// storage tells which address it was loaded from.
//
// Per kick it checks
//  1. the line requests: per stream exactly the lines of a word-by-word walk in
//     first-touch order (consecutive duplicates merged, nothing else), every A
//     line before the first B line;
//  2. on a first K tile, the choice between operand lines and C lines;
//  3. the window: no slot reused before its line is written, never more than
//     16 lines outstanding or unwritten, responses in any order;
//  4. the storage after the kick against the address formulas, with the upper
//     element of a partial last K word cleared and every other location still
//     holding the poison it was preloaded with;
//  5. every write cycle: which writer writes, how many words, when a line is
//     done, and that a block stops exactly the writes of its cycle;
//  6. the kick protocol: ld_ready, one ld_done after the last write, constants
//     for the writers stable;
//  7. the cost of a full K tile with an always-ready memory.

#include "VVX_dtcu_load_top.h"
#include <verilated.h>
#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifndef ENGINE
#define ENGINE 0
#endif

#if ENGINE == 1
static const bool     STAT_A    = true;  // cluster: A stationary, B streams
static const bool     HAS_DPORT = false; // one memory port
static const uint32_t TILE_M    = 64;
static const uint32_t N_MAX     = 128;
static const uint32_t ACC_BANKS = 16;
#else
static const bool     STAT_A    = false; // socket: B stationary, A streams
static const bool     HAS_DPORT = true;  // C lines use the D port
static const uint32_t TILE_M    = 32;
static const uint32_t N_MAX     = 16;
static const uint32_t ACC_BANKS = 4;
#endif

static const uint32_t KW         = 8;   // K words per K tile
static const uint32_t LINE_WORDS = 16;
static const uint32_t WINDOW     = 16;
static const uint32_t OP_CAP     = 6;
static const uint32_t SETUP      = 5;   // first line request: this many cycles after the kick transfer
static const uint32_t STRM_VECS  = STAT_A ? N_MAX : TILE_M; // vectors in the streaming SRAM
static const uint32_t ST_VECS    = STAT_A ? TILE_M : N_MAX; // vectors in the stationary registers
static const uint32_t OPB_DEPTH  = STRM_VECS * KW / 2;
static const uint32_t ACC_DEPTH  = TILE_M * N_MAX / ACC_BANKS;
static const uint32_t AW_STEP    = LINE_WORDS / ACC_BANKS;  // write cycles of a full C line
static const uint32_t NUM_PORTS  = HAS_DPORT ? 2 : 1;
static const uint64_t ADDR_MASK  = (uint64_t(1) << 48) - 1; // DTCU_ADDR_W at XLEN 64
static const uint32_t POISON     = 0xdeadc0de;
static const uint64_t WATCHDOG   = 200000;

enum { KIND_A = 0, KIND_B = 1, KIND_C = 2 };
static const char* const KIND_NAME[3] = {"A", "B", "C"};

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

bool sim_trace_enabled() {
  return true;
}

// where a failure happened: test and kick, cycle, cycles since the kick transfer
static std::string g_context;
static uint64_t    g_cycle = 0, g_kick_cycle = 0;

#define CHECK(x, ...)                                                  \
  do {                                                                 \
    if (x)                                                             \
      break;                                                           \
    std::printf("FAILED: %s (line %d): ", #x, __LINE__);               \
    std::printf(__VA_ARGS__);                                          \
    std::printf("\n  in %s\n  cycle %llu, %llu after the last kick transfer\n", g_context.c_str(), \
                (unsigned long long)g_cycle, (unsigned long long)(g_cycle - g_kick_cycle));       \
    std::exit(1);                                                      \
  } while (false)

///////////////////////////////////////////////////////////////////////////////

struct Kick {
  bool     buf_sel = false, half = false, first_k = false, zero_acc = false;
  uint64_t ptrA = 0, ptrB = 0, ptrC = 0;
  uint32_t ldmA = 0, ldmB = 0, ldmC = 0;
  uint32_t m0 = 0, n0 = 0, k_idx = 0;
  uint32_t m_valid = 1, n_valid = 1, k_valid = 1;
  bool     k_partial = false;

  bool has_c() const { return first_k && !zero_acc; }
};

// part of a slice inside one line
struct Seg {
  uint32_t vec, idx, pos, len;
};

struct Line {
  uint64_t line;
  std::vector<Seg> segs;
};

// one operand stream of a kick: nvec slices of `len` words, `stride` bytes apart
struct Stream {
  uint64_t base = 0, stride = 0;
  uint32_t nvec = 0, len = 0;
  std::vector<Line> lines;
};

struct KickRef {
  Kick     k;
  uint64_t salt = 0;
  Stream   strm[3];
  uint64_t op_words = 0, acc_words = 0;
};

struct MemCfg {
  uint32_t bp_pct[2] = {0, 0}; // request back-pressure per port
  uint32_t lmax = 1;           // response latency 1..lmax
  bool     random_order = false;
};

// a control input: 1 for the first `hold` cycles of every kick, and in random pulses
struct Toggle {
  uint32_t start_pct = 0; // chance per cycle to start a pulse
  uint32_t max_len = 1;   // pulse length 1..max_len
  uint32_t hold = 0;
};

struct Scenario {
  std::string       name;
  std::vector<Kick> kicks;        // loaded back to back, storage checked after the last one
  MemCfg            mem;
  Toggle            opw, accw, gate;
  uint32_t          gap = 0;          // idle cycles between ld_done and the next ld_valid
  bool              early_valid = false; // offer the next kick while the previous one runs
  bool              check_rate = false;  // always-ready memory, one segment per line: a line per cycle
  uint32_t          max_cycles = 0;      // bound on kick transfer to ld_done (0: none)
  uint64_t          salt = 0;            // memory content selector (0: a fresh one)
  bool              quiet = false;
};

struct Request {
  uint32_t kind;
  uint64_t line;
  bool operator==(const Request& o) const { return kind == o.kind && line == o.line; }
};

struct Result {
  std::vector<std::vector<Request>> requests; // per kick, in transfer order
  std::vector<uint32_t> opb, acc, st;         // storage after the last kick
  uint64_t cycles = 0;                        // last kick: transfer to ld_done
  uint64_t lines = 0;
};

///////////////////////////////////////////////////////////////////////////////
// Reference

static uint32_t mix32(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  x ^= x >> 31;
  return uint32_t(x ^ (x >> 32));
}

// memory content: a function of the word address, different in every run
static uint32_t mem_word(uint64_t byte_addr, uint64_t salt) {
  uint32_t v = mix32(((byte_addr & ADDR_MASK) >> 2) ^ (salt << 48) ^ (salt * 0x1234567));
  if ((v >> 16) == 0)
    v |= 0x00010000; // a cleared upper element must be visible
  if (v == POISON)
    v ^= 1;
  return v;
}

// The line walk of one stream: slices in order, each from its first word to
// its last; consecutive segments in the same line share the line.
static void walk(Stream& s) {
  s.lines.clear();
  uint64_t row_addr = s.base, addr = s.base;
  uint32_t rem = s.len, row = 0;
  while (row < s.nvec) {
    const uint64_t line = (addr & ADDR_MASK) >> 6;
    const uint32_t pos = uint32_t(addr >> 2) & 15;
    const uint32_t take = std::min(rem, LINE_WORDS - pos);
    if (s.lines.empty() || s.lines.back().line != line)
      s.lines.push_back(Line{line, {}});
    s.lines.back().segs.push_back(Seg{row, s.len - rem, pos, take});
    rem -= take;
    addr += 4 * take;
    if (rem == 0) {
      ++row;
      row_addr = (row_addr + s.stride) & ADDR_MASK;
      addr = row_addr;
      rem = s.len;
    }
  }
}

// The same lines found word by word, without the notion of a segment.
static std::vector<uint64_t> first_touch(const Stream& s) {
  std::vector<uint64_t> out;
  for (uint32_t v = 0; v < s.nvec; ++v) {
    for (uint32_t i = 0; i < s.len; ++i) {
      const uint64_t line = ((s.base + uint64_t(v) * s.stride + 4 * i) & ADDR_MASK) >> 6;
      if (out.empty() || out.back() != line)
        out.push_back(line);
    }
  }
  return out;
}

static KickRef make_ref(const Kick& k, uint64_t salt) {
  KickRef r;
  r.k = k;
  r.salt = salt;
  Stream& a = r.strm[KIND_A];
  a.base   = (k.ptrA + ((uint64_t(k.m0) * k.ldmA) << 1) + (uint64_t(k.k_idx) << 5)) & ADDR_MASK;
  a.stride = uint64_t(k.ldmA) << 1;
  a.nvec   = k.m_valid;
  a.len    = k.k_valid;
  Stream& b = r.strm[KIND_B];
  b.base   = (k.ptrB + ((uint64_t(k.n0) * k.ldmB) << 1) + (uint64_t(k.k_idx) << 5)) & ADDR_MASK;
  b.stride = uint64_t(k.ldmB) << 1;
  b.nvec   = k.n_valid;
  b.len    = k.k_valid;
  Stream& c = r.strm[KIND_C];
  c.base   = (k.ptrC + ((uint64_t(k.m0) * k.ldmC + k.n0) << 2)) & ADDR_MASK;
  c.stride = uint64_t(k.ldmC) << 2;
  c.nvec   = k.has_c() ? k.m_valid : 0;
  c.len    = k.n_valid;
  for (int s = 0; s < 3; ++s) {
    walk(r.strm[s]);
    const std::vector<uint64_t> ft = first_touch(r.strm[s]);
    CHECK(ft.size() == r.strm[s].lines.size(), "reference walks disagree on stream %s", KIND_NAME[s]);
    for (size_t i = 0; i < ft.size(); ++i)
      CHECK(ft[i] == r.strm[s].lines[i].line, "reference walks disagree on stream %s", KIND_NAME[s]);
  }
  r.op_words  = uint64_t(k.m_valid) * k.k_valid + uint64_t(k.n_valid) * k.k_valid;
  r.acc_words = k.has_c() ? uint64_t(k.m_valid) * k.n_valid : 0;
  return r;
}

static uint32_t popcount(uint32_t v) {
  return uint32_t(__builtin_popcount(v));
}

///////////////////////////////////////////////////////////////////////////////

class Bench {
public:
  Bench(uint64_t seed) : rng_(seed) {
    dut_ = new VVX_dtcu_load_top();
  #ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    dut_->trace(tfp_, 99);
    tfp_->open("trace.vcd");
  #endif
    exp_opb_.assign(2 * 2 * OPB_DEPTH, POISON);
    exp_acc_.assign(2 * ACC_BANKS * ACC_DEPTH, POISON);
    exp_st_.assign(2 * ST_VECS * KW, POISON);
    this->idle_inputs();
    dut_->reset = 1;
    for (int i = 0; i < 4; ++i) {
      this->settle();
      this->edge();
    }
    dut_->reset = 0;
    static const Scenario idle;
    sc_ = &idle;
    for (int i = 0; i < 4; ++i)
      this->step(false);
    this->build_maps();
  }

  ~Bench() {
  #ifdef VCD_OUTPUT
    tfp_->close();
    delete tfp_;
  #endif
    dut_->final();
    delete dut_;
  }

  uint64_t cycle() const { return now_; }
  uint64_t kicks() const { return num_kicks_; }
  std::mt19937_64& rng() { return rng_; }
  uint32_t rnd(uint32_t n) { return uint32_t(rng_() % n); }

  // coverage of the whole run
  struct Cover {
    uint64_t two_rsp = 0;      // responses on both ports in one cycle
    uint64_t dup_line = 0;     // two entries with the same line address
    uint64_t window_full = 0;  // cycles with all 16 entries in use
    uint64_t c_before_op = 0;  // C line issued while operand lines were left
    uint64_t op_at_cap = 0;    // cycles at the operand cap with operand lines left
    uint64_t opw_blocked = 0;  // cycles in which opw_block held a write
    uint64_t accw_blocked = 0;
    uint64_t opw_mid_line = 0; // ... in the middle of a line
    uint64_t accw_mid_line = 0;
    uint64_t gated = 0;        // cycles in which ld_gate was set during a walk
    uint64_t max_nseg = 0;
    uint64_t multi_seg = 0;    // lines with more than one segment
    uint64_t partial = 0;      // kicks with a partial last K word
    uint64_t c_kicks = 0;
    uint64_t early = 0;        // kicks offered before the previous ld_done
    uint64_t back2back = 0;    // kicks taken in the cycle after ld_done
    uint64_t lines = 0;
    uint64_t reordered = 0;    // responses that overtook an older request
  } cov;

  Result run(const Scenario& sc) {
    Result res;
    sc_ = &sc;
    gate_left_ = opw_left_ = accw_left_ = 0;
    this->poison_all();

    size_t next = 0, done = 0;
    uint32_t gap_left = sc.gap;
    uint64_t early_at = 0;
    bool offered_early = false;
    uint64_t last_progress = now_;
    while (done < sc.kicks.size()) {
      bool offer = false;
      if (next < sc.kicks.size()) {
        if (!kick_busy_) {
          if (gap_left == 0)
            offer = true;
          else
            --gap_left;
        } else if (sc.early_valid && now_ >= early_at) {
          offer = true;
          offered_early = true;
        }
      }
      if (offer && !offering_) {
        pend_ = make_ref(sc.kicks[next], sc.salt ? sc.salt + next : ++salt_);
        this->drive_kick(pend_.k);
      }
      offering_ = offer;
      const uint64_t events = events_;
      const StepOut o = this->step(offer);
      if (o.kick_fire) {
        ++next;
        gap_left = sc.gap;
        early_at = now_ + 6 + this->rnd(100);
        if (offered_early)
          ++cov.early;
        offered_early = false;
        offering_ = false;
      }
      if (o.done) {
        ++done;
        res.requests.push_back(req_log_);
        res.cycles = now_ - 1 - kick_cycle_;
        res.lines += req_log_.size();
        if (sc.max_cycles != 0)
          CHECK(res.cycles <= sc.max_cycles, "kick took %llu cycles, at most %u allowed",
                (unsigned long long)res.cycles, sc.max_cycles);
      }
      if (events_ != events)
        last_progress = now_;
      CHECK(now_ - last_progress < WATCHDOG, "no request, response, write or kick event for %llu cycles",
            (unsigned long long)WATCHDOG);
    }
    // nothing may follow the last ld_done
    for (uint32_t i = 0, n = 2 + this->rnd(5); i < n; ++i)
      this->step(false);

    this->readback(res);
    this->compare(res);
    if (!sc.quiet) {
      std::printf("  %-52s %zu kick(s), %5llu lines, last kick %5llu cycles\n", sc.name.c_str(), sc.kicks.size(),
                  (unsigned long long)res.lines, (unsigned long long)res.cycles);
    }
    return res;
  }

private:
  struct StepOut {
    bool kick_fire = false;
    bool done = false;
  };

  enum { SLOT_FREE, SLOT_WAIT, SLOT_ARRIVED };

  struct Slot {
    int      state = SLOT_FREE;
    uint32_t kind = 0;
    uint32_t ref = 0; // index of its line in the stream's walk
    uint64_t line = 0;
    uint64_t seq = 0;
  };

  struct Pending {
    uint32_t slot;
    uint64_t line;
    uint64_t ready_at;
    uint64_t seq;
  };

  // position of a writer inside the line at the head of its queue
  struct Writer {
    uint32_t seg = 0, off = 0;
    bool mid() const { return seg != 0 || off != 0; }
  };

  static size_t opb_i(uint32_t buf, uint32_t bank, uint32_t addr) { return (size_t(buf) * 2 + bank) * OPB_DEPTH + addr; }
  static size_t acc_i(uint32_t half, uint32_t bank, uint32_t addr) { return (size_t(half) * ACC_BANKS + bank) * ACC_DEPTH + addr; }
  static size_t st_i(uint32_t set, uint32_t vec, uint32_t kw) { return (size_t(set) * ST_VECS + vec) * KW + kw; }

  void settle() {
    dut_->clk = 0;
    dut_->eval();
  }

  void edge() {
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
    ++now_;
  }

  void idle_inputs() {
    dut_->clk = 0;
    dut_->ld_valid = 0;
    this->drive_kick(Kick());
    dut_->ld_gate = 0;
    dut_->opw_block = 0;
    dut_->accw_block = 0;
    dut_->lr_ready = 0;
    dut_->lrsp0_valid = 0;
    dut_->lrsp1_valid = 0;
    dut_->tb_opb_wr = 0;
    dut_->tb_opb_rd = 0;
    dut_->tb_opb_buf = 0;
    dut_->tb_opb_addr = 0;
    dut_->tb_opb_wdata = 0;
    dut_->tb_acc_wr = 0;
    dut_->tb_acc_rd = 0;
    dut_->tb_acc_half = 0;
    dut_->tb_acc_addr = 0;
    dut_->tb_acc_wdata = 0;
    dut_->tb_st_clear = 0;
    dut_->tb_st_wdata = 0;
    dut_->tb_st_set = 0;
    dut_->tb_st_vec = 0;
    dut_->tb_st_kw = 0;
    dut_->tb_map_x = 0;
    dut_->tb_map_kw = 0;
    dut_->tb_map_m = 0;
    dut_->tb_map_n = 0;
  }

  void drive_kick(const Kick& k) {
    dut_->ld_buf_sel   = k.buf_sel;
    dut_->ld_half      = k.half;
    dut_->ld_first_k   = k.first_k;
    dut_->ld_zero_acc  = k.zero_acc;
    dut_->ld_ptrA      = k.ptrA;
    dut_->ld_ptrB      = k.ptrB;
    dut_->ld_ptrC      = k.ptrC;
    dut_->ld_ldmA      = k.ldmA;
    dut_->ld_ldmB      = k.ldmB;
    dut_->ld_ldmC      = k.ldmC;
    dut_->ld_m0        = k.m0;
    dut_->ld_n0        = k.n0;
    dut_->ld_k_idx     = k.k_idx;
    dut_->ld_m_valid   = k.m_valid;
    dut_->ld_n_valid   = k.n_valid;
    dut_->ld_k_valid   = k.k_valid;
    dut_->ld_k_partial = k.k_partial;
  }

  // a kick is sampled at its transfer only: afterwards its ports carry noise
  void scramble_kick() {
    Kick k;
    k.buf_sel = rng_() & 1;
    k.half = rng_() & 1;
    k.first_k = rng_() & 1;
    k.zero_acc = rng_() & 1;
    k.ptrA = rng_() & ADDR_MASK;
    k.ptrB = rng_() & ADDR_MASK;
    k.ptrC = rng_() & ADDR_MASK;
    k.ldmA = uint32_t(rng_());
    k.ldmB = uint32_t(rng_());
    k.ldmC = uint32_t(rng_());
    k.m0 = rng_() & 0xffff;
    k.n0 = rng_() & 0xffff;
    k.k_idx = rng_() & 0xfff;
    k.m_valid = rng_() & 0x7f;
    k.n_valid = rng_() & 0xff;
    k.k_valid = rng_() & 0xf;
    k.k_partial = rng_() & 1;
    this->drive_kick(k);
  }

  // where the design keeps streaming word (x, kw) and accumulator element (m, n)
  void build_maps() {
    opb_map_.resize(STRM_VECS * KW);
    std::vector<bool> used_opb(2 * OPB_DEPTH, false);
    for (uint32_t x = 0; x < STRM_VECS; ++x) {
      for (uint32_t kw = 0; kw < KW; ++kw) {
        dut_->tb_map_x = x;
        dut_->tb_map_kw = kw;
        dut_->eval();
        const uint32_t bank = dut_->tb_map_opb_bank, addr = dut_->tb_map_opb_addr;
        CHECK(addr < OPB_DEPTH && !used_opb[bank * OPB_DEPTH + addr], "operand map: (x=%u, kw=%u) collides", x, kw);
        used_opb[bank * OPB_DEPTH + addr] = true;
        opb_map_[x * KW + kw] = {bank, addr};
      }
    }
    acc_map_.resize(TILE_M * N_MAX);
    std::vector<bool> used_acc(ACC_BANKS * ACC_DEPTH, false);
    for (uint32_t m = 0; m < TILE_M; ++m) {
      for (uint32_t n = 0; n < N_MAX; ++n) {
        dut_->tb_map_m = m;
        dut_->tb_map_n = n;
        dut_->eval();
        const uint32_t bank = dut_->tb_map_acc_bank, addr = dut_->tb_map_acc_addr;
        CHECK(bank < ACC_BANKS && addr < ACC_DEPTH && !used_acc[bank * ACC_DEPTH + addr],
              "accumulator map: (m=%u, n=%u) collides", m, n);
        used_acc[bank * ACC_DEPTH + addr] = true;
        acc_map_[m * N_MAX + n] = {bank, addr};
      }
    }
  }

  // every word of every storage holds the poison value
  void poison_all() {
    g_context = sc_->name + ", poison";
    std::fill(exp_opb_.begin(), exp_opb_.end(), POISON);
    std::fill(exp_acc_.begin(), exp_acc_.end(), POISON);
    std::fill(exp_st_.begin(), exp_st_.end(), POISON);
    dut_->tb_st_clear = 1;
    dut_->tb_st_wdata = POISON;
    dut_->tb_opb_wdata = POISON;
    dut_->tb_acc_wdata = POISON;
    for (uint32_t i = 0; i < 2 * std::max(OPB_DEPTH, ACC_DEPTH); ++i) {
      dut_->tb_opb_wr = (i < 2 * OPB_DEPTH);
      dut_->tb_opb_buf = (i / OPB_DEPTH) & 1;
      dut_->tb_opb_addr = i % OPB_DEPTH;
      dut_->tb_acc_wr = (i < 2 * ACC_DEPTH);
      dut_->tb_acc_half = (i / ACC_DEPTH) & 1;
      dut_->tb_acc_addr = i % ACC_DEPTH;
      this->step(false);
      dut_->tb_st_clear = 0;
    }
    dut_->tb_opb_wr = 0;
    dut_->tb_acc_wr = 0;
  }

  void readback(Result& res) {
    g_context = sc_->name + ", readback";
    res.opb.assign(exp_opb_.size(), 0);
    res.acc.assign(exp_acc_.size(), 0);
    res.st.assign(exp_st_.size(), 0);
    for (uint32_t i = 0; i < 2 * std::max(OPB_DEPTH, ACC_DEPTH); ++i) {
      const bool opb = (i < 2 * OPB_DEPTH), acc = (i < 2 * ACC_DEPTH);
      const uint32_t buf = (i / OPB_DEPTH) & 1, oaddr = i % OPB_DEPTH;
      const uint32_t half = (i / ACC_DEPTH) & 1, aaddr = i % ACC_DEPTH;
      dut_->tb_opb_rd = opb;
      dut_->tb_opb_buf = buf;
      dut_->tb_opb_addr = oaddr;
      dut_->tb_acc_rd = acc;
      dut_->tb_acc_half = half;
      dut_->tb_acc_addr = aaddr;
      this->step(false);
      // read data follows the clock edge
      if (opb) {
        const uint64_t d = dut_->tb_opb_rdata;
        res.opb[opb_i(buf, 0, oaddr)] = uint32_t(d);
        res.opb[opb_i(buf, 1, oaddr)] = uint32_t(d >> 32);
      }
      if (acc) {
        for (uint32_t b = 0; b < ACC_BANKS; ++b)
          res.acc[acc_i(half, b, aaddr)] = dut_->tb_acc_rdata[b];
      }
    }
    dut_->tb_opb_rd = 0;
    dut_->tb_acc_rd = 0;
    for (uint32_t set = 0; set < 2; ++set) {
      for (uint32_t vec = 0; vec < ST_VECS; ++vec) {
        for (uint32_t kw = 0; kw < KW; ++kw) {
          dut_->tb_st_set = set;
          dut_->tb_st_vec = vec;
          dut_->tb_st_kw = kw;
          dut_->eval();
          res.st[st_i(set, vec, kw)] = dut_->tb_st_rdata;
        }
      }
    }
    CHECK(!dut_->tb_st_stray, "a stationary write named a vector beyond %u", ST_VECS);
  }

  void compare(const Result& res) {
    g_context = sc_->name + ", storage check";
    uint32_t errors = 0;
    auto report = [&](const char* what, uint32_t a, uint32_t b, uint32_t c, uint32_t got, uint32_t exp) {
      if (errors < 12) {
        std::printf("  %s: got 0x%08x, expected 0x%08x%s\n",
                    this->where(what, a, b, c).c_str(), got, exp, (exp == POISON) ? " (poison: must not be written)" : "");
      }
      ++errors;
    };
    for (uint32_t buf = 0; buf < 2; ++buf)
      for (uint32_t bank = 0; bank < 2; ++bank)
        for (uint32_t addr = 0; addr < OPB_DEPTH; ++addr) {
          const size_t i = opb_i(buf, bank, addr);
          if (res.opb[i] != exp_opb_[i])
            report("operand SRAM", buf, bank, addr, res.opb[i], exp_opb_[i]);
        }
    for (uint32_t half = 0; half < 2; ++half)
      for (uint32_t bank = 0; bank < ACC_BANKS; ++bank)
        for (uint32_t addr = 0; addr < ACC_DEPTH; ++addr) {
          const size_t i = acc_i(half, bank, addr);
          if (res.acc[i] != exp_acc_[i])
            report("accumulator", half, bank, addr, res.acc[i], exp_acc_[i]);
        }
    for (uint32_t set = 0; set < 2; ++set)
      for (uint32_t vec = 0; vec < ST_VECS; ++vec)
        for (uint32_t kw = 0; kw < KW; ++kw) {
          const size_t i = st_i(set, vec, kw);
          if (res.st[i] != exp_st_[i])
            report("stationary", set, vec, kw, res.st[i], exp_st_[i]);
        }
    CHECK(errors == 0, "%u storage words differ", errors);
  }

  // names a storage location by the element it holds
  std::string where(const char* what, uint32_t a, uint32_t b, uint32_t c) const {
    char buf[160];
    if (what[0] == 'o') {
      for (uint32_t i = 0; i < opb_map_.size(); ++i)
        if (opb_map_[i].first == b && opb_map_[i].second == c) {
          std::snprintf(buf, sizeof(buf), "%s buffer %u, %s %u, K word %u", what, a, STAT_A ? "B column" : "A row", i / KW, i % KW);
          return buf;
        }
    } else if (what[0] == 'a') {
      for (uint32_t i = 0; i < acc_map_.size(); ++i)
        if (acc_map_[i].first == b && acc_map_[i].second == c) {
          std::snprintf(buf, sizeof(buf), "%s half %u, row %u, column %u", what, a, i / N_MAX, i % N_MAX);
          return buf;
        }
    } else {
      std::snprintf(buf, sizeof(buf), "%s set %u, %s %u, K word %u", what, a, STAT_A ? "A row" : "B column", b, c);
      return buf;
    }
    std::snprintf(buf, sizeof(buf), "%s %u, bank %u, address %u", what, a, b, c);
    return buf;
  }

  // what the kick must leave in the storage, by the address formulas
  void apply_expected(const KickRef& r) {
    const Kick& k = r.k;
    auto word = [&](uint64_t addr, uint32_t kw) {
      uint32_t v = mem_word(addr, r.salt);
      if (k.k_partial && kw == k.k_valid - 1)
        v &= 0xffff;
      return v;
    };
    for (uint32_t m = 0; m < k.m_valid; ++m) {
      for (uint32_t kw = 0; kw < k.k_valid; ++kw) {
        const uint64_t addr = k.ptrA + (uint64_t(k.m0) + m) * k.ldmA * 2 + uint64_t(k.k_idx) * 32 + kw * 4;
        if (STAT_A)
          exp_st_[st_i(k.buf_sel, m, kw)] = word(addr, kw);
        else
          exp_opb_[opb_i(k.buf_sel, opb_map_[m * KW + kw].first, opb_map_[m * KW + kw].second)] = word(addr, kw);
      }
    }
    for (uint32_t n = 0; n < k.n_valid; ++n) {
      for (uint32_t kw = 0; kw < k.k_valid; ++kw) {
        const uint64_t addr = k.ptrB + (uint64_t(k.n0) + n) * k.ldmB * 2 + uint64_t(k.k_idx) * 32 + kw * 4;
        if (STAT_A)
          exp_opb_[opb_i(k.buf_sel, opb_map_[n * KW + kw].first, opb_map_[n * KW + kw].second)] = word(addr, kw);
        else
          exp_st_[st_i(k.buf_sel, n, kw)] = word(addr, kw);
      }
    }
    if (k.has_c()) {
      for (uint32_t m = 0; m < k.m_valid; ++m) {
        for (uint32_t n = 0; n < k.n_valid; ++n) {
          const uint64_t addr = k.ptrC + ((uint64_t(k.m0) + m) * k.ldmC + k.n0 + n) * 4;
          exp_acc_[acc_i(k.half, acc_map_[m * N_MAX + n].first, acc_map_[m * N_MAX + n].second)] = mem_word(addr, r.salt);
        }
      }
    }
  }

  bool toggle(const Toggle& t, uint32_t& left, bool in_hold) {
    bool v = in_hold;
    if (left > 0) {
      --left;
      v = true;
    } else if (t.start_pct != 0 && this->rnd(100) < t.start_pct) {
      left = this->rnd(t.max_len);
      v = true;
    }
    return v;
  }

  // oldest ready response of a port, or a random ready one
  int pick_response(uint32_t port) {
    std::vector<Pending>& q = mem_[port];
    int first = -1;
    uint32_t ready = 0;
    for (size_t i = 0; i < q.size(); ++i) {
      if (q[i].ready_at <= now_) {
        if (first < 0)
          first = int(i);
        ++ready;
      }
    }
    if (first < 0 || !sc_->mem.random_order)
      return first;
    uint32_t pick = this->rnd(ready);
    for (size_t i = 0; i < q.size(); ++i) {
      if (q[i].ready_at <= now_ && pick-- == 0)
        return int(i);
    }
    return first;
  }

  void drive_response(uint32_t port, int slot, uint64_t line) {
    const bool valid = (slot >= 0);
    // an idle response port carries noise
    const uint32_t s = valid ? uint32_t(slot) : this->rnd(WINDOW);
    uint32_t noise = uint32_t(rng_());
    if (port == 0) {
      dut_->lrsp0_valid = valid;
      dut_->lrsp0_slot = s;
      for (uint32_t p = 0; p < LINE_WORDS; ++p)
        dut_->lrsp0_data[p] = valid ? mem_word((line << 6) + 4 * p, cur_.salt) : (noise = noise * 1664525u + 1013904223u);
    } else {
      dut_->lrsp1_valid = valid;
      dut_->lrsp1_slot = s;
      for (uint32_t p = 0; p < LINE_WORDS; ++p)
        dut_->lrsp1_data[p] = valid ? mem_word((line << 6) + 4 * p, cur_.salt) : (noise = noise * 1664525u + 1013904223u);
    }
  }

  // One clock cycle: drive, let the outputs settle, check them against the
  // mirror of the previous edge, then clock.
  StepOut step(bool offer) {
    StepOut out;
    const Scenario& sc = *sc_;
    const uint64_t since = now_ - kick_cycle_;

    // ---- control unit inputs
    const bool in_kick = kick_busy_ && since >= 1;
    const bool gate = this->toggle(sc.gate, gate_left_, in_kick && since <= sc.gate.hold);
    const bool ob   = this->toggle(sc.opw, opw_left_, in_kick && since <= sc.opw.hold);
    const bool ab   = this->toggle(sc.accw, accw_left_, in_kick && since <= sc.accw.hold);
    dut_->ld_valid   = offer;
    dut_->ld_gate    = gate;
    dut_->opw_block  = ob;
    dut_->accw_block = ab;

    // ---- memory responses, at most one per port
    int rsp_slot[2] = {-1, -1};
    for (uint32_t p = 0; p < NUM_PORTS; ++p) {
      const int i = this->pick_response(p);
      uint64_t line = 0;
      if (i >= 0) {
        rsp_slot[p] = int(mem_[p][i].slot);
        line = mem_[p][i].line;
        for (int j = 0; j < i; ++j)
          cov.reordered += (mem_[p][j].seq < mem_[p][i].seq);
        mem_[p].erase(mem_[p].begin() + i);
      }
      this->drive_response(p, rsp_slot[p], line);
    }
    if (!HAS_DPORT)
      this->drive_response(1, -1, 0); // the unused port carries noise only

    // ---- the arbiter: a line goes to the port of its kind in this cycle
    this->settle();
    const bool     lr_valid = dut_->lr_valid;
    const uint32_t lr_tag   = dut_->lr_tag;
    const uint64_t lr_line  = dut_->lr_line;
    const uint32_t kind     = lr_tag >> 4, slot = lr_tag & 15;
    const uint32_t port     = (HAS_DPORT && kind == KIND_C) ? 1 : 0;
    bool port_ok[2];
    for (uint32_t p = 0; p < 2; ++p)
      port_ok[p] = (this->rnd(100) >= sc.mem.bp_pct[p]);
    const bool lr_ready = port_ok[port];
    dut_->lr_ready = lr_ready;
    dut_->eval();
    CHECK(bool(dut_->lr_valid) == lr_valid && (!lr_valid || (dut_->lr_tag == lr_tag && dut_->lr_line == lr_line)),
          "the line request depends on its own ready");
    const bool lr_fire = lr_valid && lr_ready;

    // ---- registered status against the mirror
    CHECK(bool(dut_->ld_ready) == !kick_busy_, "ld_ready is %d, kick %s", dut_->ld_ready, kick_busy_ ? "in progress" : "not in progress");
    CHECK(bool(dut_->win_empty) == (busy_ == 0), "win_empty is %d with %u entries in use", dut_->win_empty, busy_);
    CHECK(bool(dut_->op_below_cap) == (op_unw_ < OP_CAP), "op_below_cap is %d with %u operand lines unwritten", dut_->op_below_cap, op_unw_);
    CHECK(bool(dut_->opl_valid) == !opq_.empty(), "opl_valid is %d with %zu arrived operand lines", dut_->opl_valid, opq_.size());
    CHECK(bool(dut_->acl_valid) == !acq_.empty(), "acl_valid is %d with %zu arrived C lines", dut_->acl_valid, acq_.size());
    cov.window_full += (busy_ == WINDOW);

    // ---- constants for the writers
    if (have_fk_ && since >= 1) {
      const Kick& k = cur_.k;
      CHECK(dut_->fk_buf_sel == k.buf_sel && dut_->fk_half == k.half && dut_->fk_k_valid == k.k_valid
            && dut_->fk_k_partial == k.k_partial && dut_->fk_n_valid == k.n_valid, "fk does not hold the kick's fields");
      const uint32_t gaps = (uint32_t(dut_->fk_gap_a) << 8) | (uint32_t(dut_->fk_gap_b) << 4) | dut_->fk_gap_c;
      if (since == 1)
        fk_gaps_ = gaps;
      CHECK(gaps == fk_gaps_, "fk gaps changed during the kick");
      // a gap is defined when its stream has more than one slice
      if (k.m_valid > 1)
        CHECK(dut_->fk_gap_a == std::min<uint64_t>(15, k.ldmA / 2 - k.k_valid), "fk.gap_a = %u", dut_->fk_gap_a);
      if (k.n_valid > 1)
        CHECK(dut_->fk_gap_b == std::min<uint64_t>(15, k.ldmB / 2 - k.k_valid), "fk.gap_b = %u", dut_->fk_gap_b);
      if (k.m_valid > 1 && k.has_c())
        CHECK(dut_->fk_gap_c == std::min<uint64_t>(15, k.ldmC - k.n_valid), "fk.gap_c = %u", dut_->fk_gap_c);
    }

    // ---- kick transfer
    const bool kick_fire = offer && dut_->ld_ready;

    // ---- line request
    const uint32_t total_op = uint32_t(cur_.strm[KIND_A].lines.size() + cur_.strm[KIND_B].lines.size());
    const uint32_t total_c  = uint32_t(cur_.strm[KIND_C].lines.size());
    const bool op_left = kick_busy_ && (issued_[KIND_A] + issued_[KIND_B] < total_op);
    const bool c_left  = kick_busy_ && (issued_[KIND_C] < total_c);
    if (lr_valid) {
      CHECK(kick_busy_ && since >= SETUP, "line request %llu cycles after the kick transfer", (unsigned long long)since);
      CHECK(!gate, "line request while ld_gate is set");
      CHECK(busy_ < WINDOW, "line request with all %u entries in use", WINDOW);
    }
    if (kick_busy_ && (op_left || c_left)) {
      cov.gated += gate;
      cov.op_at_cap += (op_left && c_left && op_unw_ >= OP_CAP);
      if (sc.check_rate && since >= SETUP)
        CHECK(lr_valid == (busy_ < WINDOW), "one line per cycle expected: lr_valid is %d with %u entries in use", lr_valid, busy_);
    }
    if (lr_fire) {
      CHECK(kind <= KIND_C, "request tag kind %u", kind);
      CHECK(slots_[slot].state == SLOT_FREE, "slot %u allocated again before its line was written", slot);
      const Stream& st = cur_.strm[kind];
      CHECK(issued_[kind] < st.lines.size(), "%s line 0x%llx requested after the last line of the stream",
            KIND_NAME[kind], (unsigned long long)lr_line);
      CHECK(lr_line == st.lines[issued_[kind]].line, "%s line %u is 0x%llx, expected 0x%llx", KIND_NAME[kind], issued_[kind],
            (unsigned long long)lr_line, (unsigned long long)st.lines[issued_[kind]].line);
      if (kind == KIND_B)
        CHECK(issued_[KIND_A] == cur_.strm[KIND_A].lines.size(), "B line before the last A line");
      // an operand line goes first unless OP_CAP of them are issued and unwritten
      if (kind == KIND_C) {
        CHECK(!op_left || op_unw_ >= OP_CAP, "C line issued with an operand line available and only %u unwritten", op_unw_);
        cov.c_before_op += op_left;
      } else {
        CHECK(!c_left || op_unw_ < OP_CAP, "operand line issued with %u operand lines unwritten and C lines left", op_unw_);
      }
      for (uint32_t s = 0; s < WINDOW; ++s)
        cov.dup_line += (slots_[s].state != SLOT_FREE && slots_[s].line == lr_line);
      cov.max_nseg = std::max<uint64_t>(cov.max_nseg, st.lines[issued_[kind]].segs.size());
      cov.multi_seg += (st.lines[issued_[kind]].segs.size() > 1);
      ++cov.lines;
    }

    // ---- operand writer: two words per cycle, never across a segment
    const uint32_t opb_en = dut_->opb_wr_en, st_en = dut_->st_wr_en;
    const uint32_t n_op = popcount(opb_en) + popcount(st_en);
    const bool opl_done = dut_->opl_done;
    CHECK((n_op != 0) == (!opq_.empty() && !ob), "operand writer wrote %u words: line %s, opw_block %d", n_op,
          opq_.empty() ? "absent" : "present", ob);
    cov.opw_blocked += (!opq_.empty() && ob);
    cov.opw_mid_line += (!opq_.empty() && ob && opw_.mid());
    if (n_op != 0) {
      const Slot& s = slots_[opq_.front()];
      const Line& ln = cur_.strm[s.kind].lines[s.ref];
      const bool to_sram = STAT_A ? (s.kind == KIND_B) : (s.kind == KIND_A);
      CHECK(to_sram ? (st_en == 0) : (opb_en == 0 && st_en != 2), "%s line written to the wrong storage (SRAM strobes %u, register strobes %u)",
            KIND_NAME[s.kind], opb_en, st_en);
      const Seg& sg = ln.segs[opw_.seg];
      const uint32_t exp_n = std::min<uint32_t>(2, sg.len - opw_.off);
      CHECK(n_op == exp_n, "operand writer wrote %u words, expected %u (segment %u of %zu, word %u of %u)", n_op, exp_n,
            opw_.seg, ln.segs.size(), opw_.off, sg.len);
      opw_.off += n_op;
      if (opw_.off == sg.len) {
        ++opw_.seg;
        opw_.off = 0;
      }
      const bool last = (opw_.seg == ln.segs.size());
      CHECK(opl_done == last, "opl_done is %d, line %s", opl_done, last ? "finished" : "not finished");
      op_words_ += n_op;
      last_write_ = now_;
      ++events_;
    } else {
      CHECK(!opl_done, "opl_done without a write");
    }

    // ---- accumulator writer: one word per bank, columns AW_STEP apart
    const uint32_t lwr_en = dut_->lwr_en;
    const uint32_t n_acc = popcount(lwr_en);
    const bool acl_done = dut_->acl_done;
    CHECK((n_acc != 0) == (!acq_.empty() && !ab), "accumulator writer wrote %u words: line %s, accw_block %d", n_acc,
          acq_.empty() ? "absent" : "present", ab);
    cov.accw_blocked += (!acq_.empty() && ab);
    cov.accw_mid_line += (!acq_.empty() && ab && accw_.mid());
    if (n_acc != 0) {
      const Slot& s = slots_[acq_.front()];
      const Line& ln = cur_.strm[KIND_C].lines[s.ref];
      const Seg& sg = ln.segs[accw_.seg];
      const uint32_t exp_n = (sg.len - accw_.off + AW_STEP - 1) / AW_STEP; // off counts the write cycles of the segment
      CHECK(n_acc == exp_n, "accumulator writer wrote %u words, expected %u (segment %u of %zu, cycle %u, %u words)", n_acc, exp_n,
            accw_.seg, ln.segs.size(), accw_.off, sg.len);
      ++accw_.off;
      if (accw_.off == std::min(sg.len, AW_STEP)) {
        ++accw_.seg;
        accw_.off = 0;
      }
      const bool last = (accw_.seg == ln.segs.size());
      CHECK(acl_done == last, "acl_done is %d, line %s", acl_done, last ? "finished" : "not finished");
      acc_words_ += n_acc;
      last_write_ = now_;
      ++events_;
    } else {
      CHECK(!acl_done, "acl_done without a write");
    }

    // ---- end of the kick
    const bool ld_done = dut_->ld_done;
    if (ld_done) {
      CHECK(kick_busy_, "ld_done without a kick in progress");
      CHECK(!op_left && !c_left, "ld_done with lines left to request");
      CHECK(busy_ == 0, "ld_done with %u window entries in use", busy_);
      CHECK(op_words_ == cur_.op_words, "%llu operand words written, expected %llu", (unsigned long long)op_words_,
            (unsigned long long)cur_.op_words);
      CHECK(acc_words_ == cur_.acc_words, "%llu accumulator words written, expected %llu", (unsigned long long)acc_words_,
            (unsigned long long)cur_.acc_words);
      CHECK(last_write_ < now_, "ld_done in the cycle of a write");
      CHECK(!kick_fire, "kick taken in the cycle of ld_done");
    }

    // ---- clock edge; then bring the mirror up to date
    this->edge();

    if (rsp_slot[0] >= 0 && rsp_slot[1] >= 0)
      ++cov.two_rsp;
    for (uint32_t p = 0; p < NUM_PORTS; ++p) {
      if (rsp_slot[p] < 0)
        continue;
      Slot& s = slots_[rsp_slot[p]];
      s.state = SLOT_ARRIVED;
      (s.kind == KIND_C ? acq_ : opq_).push_back(uint32_t(rsp_slot[p]));
      ++events_;
    }
    if (opl_done) {
      slots_[opq_.front()].state = SLOT_FREE;
      opq_.pop_front();
      opw_ = Writer();
      --busy_;
      --op_unw_;
    }
    if (acl_done) {
      slots_[acq_.front()].state = SLOT_FREE;
      acq_.pop_front();
      accw_ = Writer();
      --busy_;
    }
    if (lr_fire) {
      slots_[slot] = Slot{SLOT_WAIT, kind, issued_[kind], lr_line, ++seq_};
      ++issued_[kind];
      ++busy_;
      op_unw_ += (kind != KIND_C);
      mem_[port].push_back(Pending{slot, lr_line, now_ - 1 + 1 + this->rnd(sc.mem.lmax), seq_});
      req_log_.push_back(Request{kind, lr_line});
      ++events_;
    }
    if (ld_done) {
      kick_busy_ = false;
      done_cycle_ = now_ - 1;
      out.done = true;
      ++events_;
    }
    if (kick_fire) {
      CHECK(busy_ == 0 && opq_.empty() && acq_.empty(), "kick taken with lines of the previous one in the window");
      cov.back2back += (num_kicks_ != 0 && now_ - 1 == done_cycle_ + 1);
      cur_ = pend_;
      this->apply_expected(cur_);
      kick_busy_ = true;
      kick_cycle_ = now_ - 1;
      have_fk_ = true;
      issued_[KIND_A] = issued_[KIND_B] = issued_[KIND_C] = 0;
      op_words_ = acc_words_ = 0;
      req_log_.clear();
      ++num_kicks_;
      cov.partial += cur_.k.k_partial;
      cov.c_kicks += cur_.k.has_c();
      out.kick_fire = true;
      ++events_;
      char buf[320];
      const Kick& k = cur_.k;
      std::snprintf(buf, sizeof(buf),
                    "%s, kick %llu (buf %d half %d first_k %d zero_acc %d ptrA 0x%llx ptrB 0x%llx ptrC 0x%llx ldm %u/%u/%u "
                    "m0 %u n0 %u k %u valid %u/%u/%u partial %d)",
                    sc.name.c_str(), (unsigned long long)num_kicks_, k.buf_sel, k.half, k.first_k, k.zero_acc,
                    (unsigned long long)k.ptrA, (unsigned long long)k.ptrB, (unsigned long long)k.ptrC, k.ldmA, k.ldmB, k.ldmC,
                    k.m0, k.n0, k.k_idx, k.m_valid, k.n_valid, k.k_valid, k.k_partial);
      g_context = buf;
      g_kick_cycle = kick_cycle_;
      this->scramble_kick();
    }
    g_cycle = now_;
    return out;
  }

  VVX_dtcu_load_top* dut_;
#ifdef VCD_OUTPUT
  VerilatedVcdC* tfp_;
#endif
  std::mt19937_64 rng_;
  uint64_t now_ = 0; // cycles since the start; the current cycle ends at edge now_

  // storage model
  std::vector<std::pair<uint32_t, uint32_t>> opb_map_, acc_map_; // element -> (bank, address)
  std::vector<uint32_t> exp_opb_, exp_acc_, exp_st_;

  // scenario in progress
  const Scenario* sc_ = nullptr;
  uint32_t gate_left_ = 0, opw_left_ = 0, accw_left_ = 0;
  bool     offering_ = false;
  uint64_t salt_ = 0;

  // mirror of the kick in progress
  KickRef  cur_, pend_;
  bool     kick_busy_ = false;
  bool     have_fk_ = false;
  uint32_t fk_gaps_ = 0;
  uint64_t kick_cycle_ = 0, done_cycle_ = 0;
  uint64_t num_kicks_ = 0;
  uint32_t issued_[3] = {0, 0, 0};
  Slot     slots_[WINDOW];
  std::deque<uint32_t> opq_, acq_; // arrived lines in arrival order
  uint32_t busy_ = 0;              // entries in use
  uint32_t op_unw_ = 0;            // A and B lines issued and not yet written
  Writer   opw_, accw_;
  uint64_t op_words_ = 0, acc_words_ = 0;
  uint64_t last_write_ = 0;
  uint64_t seq_ = 0;
  uint64_t events_ = 0;
  std::vector<Pending> mem_[2];
  std::vector<Request> req_log_;
};

///////////////////////////////////////////////////////////////////////////////
// Kicks

static const uint64_t PTR_A = 0x000010000000ull;
static const uint64_t PTR_B = 0x000020000000ull;
static const uint64_t PTR_C = 0x000030000000ull;

// a full tile, every slice in a line of its own
static Kick full_kick(uint32_t tile_n = N_MAX) {
  Kick k;
  k.ptrA = PTR_A;
  k.ptrB = PTR_B;
  k.ptrC = PTR_C;
  k.ldmA = 32; // 64 bytes per A row
  k.ldmB = 32;
  k.ldmC = (tile_n + 15) & ~15u;
  k.k_idx = 1;
  k.m_valid = TILE_M;
  k.n_valid = tile_n;
  k.k_valid = KW;
  return k;
}

static Scenario scn(const std::string& name, const Kick& k) {
  Scenario sc;
  sc.name = name;
  sc.kicks.push_back(k);
  return sc;
}

static MemCfg mem_cfg(uint32_t bp0, uint32_t bp1, uint32_t lmax, bool random_order) {
  MemCfg m;
  m.bp_pct[0] = bp0;
  m.bp_pct[1] = bp1;
  m.lmax = lmax;
  m.random_order = random_order;
  return m;
}

static void same_result(const Result& x, const Result& y, const char* what) {
  g_context = what;
  CHECK(x.requests == y.requests, "the two kicks requested different lines");
  CHECK(x.opb == y.opb && x.acc == y.acc && x.st == y.st, "the two kicks left different storage contents");
}

static void directed(Bench& bench) {
  std::printf("directed cases\n");
  const uint32_t full_lines = TILE_M + N_MAX;

  // cost and rate: a full K tile, memory always ready, latency 1
  {
    Scenario sc = scn("full tile, K tile > 0, fast memory", full_kick());
    sc.check_rate = true;
    sc.max_cycles = full_lines * 4 + 16;
    Result r = bench.run(sc);
    CHECK(r.lines == full_lines, "%llu lines, expected %u", (unsigned long long)r.lines, full_lines);
  }
  {
    Kick k = full_kick();
    k.first_k = true;
    k.k_idx = 0;
    Scenario sc = scn("full tile, first K tile with C, fast memory", k);
    sc.check_rate = true;
    Result r = bench.run(sc);
    const uint32_t c_lines = TILE_M * N_MAX / LINE_WORDS;
    CHECK(r.lines == full_lines + c_lines, "%llu lines, expected %u", (unsigned long long)r.lines, full_lines + c_lines);
  }
  {
    Kick k = full_kick();
    k.first_k = true;
    k.zero_acc = true;
    k.k_idx = 0;
    k.ptrC = PTR_C + 3; // not used, need not be aligned
    k.ldmC = 0;
    Result r = bench.run(scn("full tile, first K tile with ZERO_ACC", k));
    CHECK(r.lines == full_lines, "%llu lines, expected %u", (unsigned long long)r.lines, full_lines);
  }

  // ragged tiles
  {
    static const uint32_t shapes[][4] = { // m_valid, n_valid, k_valid, k_partial
      {1, 1, 1, 1}, {1, N_MAX, 8, 0}, {TILE_M, 1, 1, 0}, {TILE_M - 1, N_MAX - 1, 7, 1}, {19, 11, 5, 0},
      {2, 3, 2, 1}, {TILE_M, N_MAX, 8, 1}, {TILE_M / 2 + 1, N_MAX / 2 + 1, 4, 0}, {3, 2, 8, 1}};
    for (const auto& s : shapes) {
      for (int first = 0; first < 2; ++first) {
        Kick k = full_kick();
        k.m_valid = s[0];
        k.n_valid = s[1];
        k.k_valid = s[2];
        k.k_partial = s[3];
        k.first_k = first;
        k.k_idx = first ? 0 : 3;
        k.m0 = TILE_M * 2;
        k.n0 = N_MAX;
        k.buf_sel = first;
        k.half = !first;
        char name[96];
        std::snprintf(name, sizeof(name), "ragged %ux%u, %u K words%s%s", s[0], s[1], s[2], s[3] ? ", partial" : "", first ? ", with C" : "");
        Scenario sc = scn(name, k);
        sc.mem = mem_cfg(30, 30, 8, true);
        bench.run(sc);
      }
    }
  }

  // every legal alignment of the three pointers
  for (uint32_t off = 0; off < 16; ++off) {
    Kick k = full_kick();
    k.first_k = true;
    k.k_idx = 0;
    k.ptrA = PTR_A + 4 * off;
    k.ptrB = PTR_B + 4 * ((off + 5) % 16);
    k.ptrC = PTR_C + 4 * ((off + 11) % 16);
    k.m_valid = TILE_M - (off % 3);
    k.n_valid = N_MAX - (off % 5);
    k.ldmC = N_MAX;
    k.buf_sel = off & 1;
    k.half = (off >> 1) & 1;
    char name[96];
    std::snprintf(name, sizeof(name), "pointer offsets %u/%u/%u bytes", 4 * off, 4 * ((off + 5) % 16), 4 * ((off + 11) % 16));
    Scenario sc = scn(name, k);
    sc.mem = mem_cfg(off % 2 ? 30 : 0, 0, 1 + off % 4, off % 2);
    sc.quiet = (off % 4 != 0);
    bench.run(sc);
  }

  // small leading dimensions: several slices per line
  {
    Kick k = full_kick();
    k.k_idx = 0;
    k.first_k = true;
    k.k_valid = 3; // K = 6
    k.ldmA = k.ldmB = 6;
    k.n_valid = std::min<uint32_t>(N_MAX, 3); // N = 3
    k.ldmC = 3;
    bench.run(scn("K = 6 with ldm 6, N = 3 with ldmC 3", k));
    k.ptrA += 20;
    k.ptrB += 44;
    k.ptrC += 8;
    Scenario sc = scn("the same, unaligned, blocks toggling", k);
    sc.opw.start_pct = 40;
    sc.opw.max_len = 3;
    sc.accw.start_pct = 40;
    sc.accw.max_len = 3;
    sc.mem = mem_cfg(30, 30, 8, true);
    bench.run(sc);
  }
  {
    Kick k = full_kick();
    k.k_idx = 0;
    k.first_k = true;
    k.k_valid = 1; // K = 2: sixteen slices per line
    k.ldmA = k.ldmB = 2;
    k.n_valid = 1; // N = 1: sixteen C rows per line
    k.ldmC = 1;
    bench.run(scn("K = 2 with ldm 2, N = 1 with ldmC 1 (16 slices per line)", k));
    k.k_partial = true; // K = 1
    k.ptrA += 12;
    k.ptrC += 36;
    k.n_valid = N_MAX;
    k.ldmC = N_MAX;
    Scenario sc = scn("K = 1 with ldm 2, unaligned, blocks toggling", k);
    sc.opw.start_pct = 50;
    sc.opw.max_len = 2;
    sc.accw.start_pct = 50;
    sc.accw.max_len = 2;
    bench.run(sc);
  }
  {
    Kick k = full_kick();
    k.k_idx = 0;
    k.first_k = true;
    k.ldmA = k.ldmB = 16; // K = 16: two slices per line
    k.ldmC = N_MAX;       // C rows back to back
    bench.run(scn("K = 16 with ldm 16, ldmC = N", k));
    k.ptrA += 16;
    k.ptrB += 36;
    k.ptrC += 20;
    Scenario sc = scn("the same, unaligned (rows share and straddle lines)", k);
    sc.mem = mem_cfg(0, 30, 8, true);
    bench.run(sc);
  }

  // large leading dimensions
  {
    static const uint32_t ldms[] = {46, 48, 0x000ffffe, 0x00100000, 0x00100006, 0x40000002, 0x80000000, 0xfffffffe};
    int i = 0;
    for (uint32_t ldm : ldms) {
      Kick k = full_kick();
      k.first_k = true;
      k.k_idx = (i % 2) ? 4095 : 0;
      k.ldmA = ldm;
      k.ldmB = ldm - 2 * (i % 2);
      k.ldmC = (ldm < 0x100) ? (N_MAX + ldm / 2 - 8) : (ldm + 1);
      k.m0 = TILE_M * ((i % 2) ? 1023 : 3);
      k.n0 = N_MAX * ((i % 2) ? 5 : 255);
      k.ptrA += 4 * i;
      k.ptrC += 8 * i;
      k.m_valid = TILE_M - i;
      k.n_valid = N_MAX - i;
      char name[96];
      std::snprintf(name, sizeof(name), "ldm 0x%x / 0x%x / 0x%x, m0 %u, n0 %u", k.ldmA, k.ldmB, k.ldmC, k.m0, k.n0);
      Scenario sc = scn(name, k);
      sc.mem = mem_cfg(0, 0, 4, true);
      bench.run(sc);
      ++i;
    }
    // slices that cross the end of the address space
    Kick k = full_kick();
    k.first_k = true;
    k.k_idx = 0;
    k.ptrA = (ADDR_MASK + 1) - 64 * 5 + 24;
    k.ptrB = (ADDR_MASK + 1) - 64 * 3 - 8;
    k.ptrC = (ADDR_MASK + 1) - 64 * (TILE_M / 2) * (N_MAX / 16) + 12;
    k.ldmC = N_MAX;
    bench.run(scn("operands across the end of the address space", k));
  }

  // one row or one column: the leading dimension is not used
  {
    Kick k = full_kick();
    k.first_k = true;
    k.k_idx = 0;
    k.m_valid = 1;
    k.m0 = 0;
    k.ptrA += 40;
    k.ptrC += 28;
    Scenario legal = scn("one row, legal ldmA and ldmC", k);
    legal.salt = 0x5a5a;
    Result r0 = bench.run(legal);
    k.ldmA = 0;
    k.ldmC = 0;
    Scenario zero = scn("one row, ldmA = ldmC = 0", k);
    zero.salt = 0x5a5a;
    Result r1 = bench.run(zero);
    same_result(r0, r1, "one row with a legal and with a zero leading dimension");
  }
  {
    Kick k = full_kick();
    k.first_k = true;
    k.k_idx = 0;
    k.n_valid = 1;
    k.n0 = 0;
    k.ptrB += 44;
    Scenario legal = scn("one column, legal ldmB", k);
    legal.salt = 0x7b7b;
    Result r0 = bench.run(legal);
    k.ldmB = 0;
    Scenario zero = scn("one column, ldmB = 0", k);
    zero.salt = 0x7b7b;
    Result r1 = bench.run(zero);
    same_result(r0, r1, "one column with a legal and with a zero leading dimension");
  }

  // two streams of one kick that share a line: one request per stream
  {
    const uint64_t dup = bench.cov.dup_line;
    Kick k = full_kick();
    k.first_k = true;
    k.k_idx = 0;
    k.ldmA = 16;
    k.ptrA = PTR_A + 32;                         // the last A row ends in the middle of a line
    k.ptrB = k.ptrA + uint64_t(TILE_M) * 32;     // B follows A directly
    Scenario sc = scn("B directly after A in memory", k);
    sc.mem = mem_cfg(0, 0, 40, true);
    bench.run(sc);
    k.ptrB = PTR_B;
    k.ptrC = k.ptrA + uint64_t(TILE_M) * 32;     // C follows A directly
    sc = scn("C directly after A in memory", k);
    sc.mem = mem_cfg(0, 0, 40, true);
    bench.run(sc);
    k.ptrB = k.ptrA;                             // A, B and C on the same lines
    k.ptrC = k.ptrA;
    k.ldmA = k.ldmB = 32;
    sc = scn("A, B and C at the same address", k);
    sc.mem = mem_cfg(30, 30, 40, true);
    bench.run(sc);
    CHECK(bench.cov.dup_line > dup, "no two window entries ever held the same line address");
  }

#if ENGINE == 1
  // tile widths of the cluster engine
  for (uint32_t tile_n : {16u, 48u, 128u, 47u, 100u}) {
    Kick k = full_kick(tile_n);
    k.first_k = true;
    k.k_idx = 0;
    k.ldmC = tile_n;
    k.ptrC += 4 * (tile_n % 16);
    char name[64];
    std::snprintf(name, sizeof(name), "tile width %u", tile_n);
    bench.run(scn(name, k));
  }
#endif

  // the load gate, the two blocks and a slow memory
  {
    Kick k = full_kick();
    k.first_k = true;
    k.k_idx = 0;
    k.ptrA += 8;
    k.ldmC = N_MAX;
    Scenario sc = scn("ld_gate held and pulsed", k);
    sc.gate.hold = 150;
    sc.gate.start_pct = 5;
    sc.gate.max_len = 60;
    bench.run(sc);

    sc = scn("opw_block and accw_block held, then pulsed", k);
    sc.opw.hold = 400;
    sc.opw.start_pct = 30;
    sc.opw.max_len = 6;
    sc.accw.hold = 700;
    sc.accw.start_pct = 30;
    sc.accw.max_len = 6;
    sc.mem = mem_cfg(0, 0, 8, true);
    bench.run(sc);

    for (uint32_t bp : {0u, 30u, 90u}) {
      for (uint32_t lmax : {1u, 8u, 60u}) {
        char name[96];
        std::snprintf(name, sizeof(name), "back-pressure %u %%, latency up to %u, %s", bp, lmax, (bp + lmax) % 2 ? "any order" : "in order");
        sc = scn(name, k);
        sc.mem = mem_cfg(bp, bp ? 90 - bp : 0, lmax, (bp + lmax) % 2);
        sc.quiet = !(bp == 90 && lmax == 60);
        bench.run(sc);
      }
    }
  }

  // kicks back to back, alternating buffers and halves, also offered early
  {
    Scenario sc;
    sc.name = "four kicks back to back";
    for (int i = 0; i < 4; ++i) {
      Kick k = full_kick();
      k.first_k = (i % 2 == 0);
      k.k_idx = i % 2;
      k.buf_sel = i & 1;
      k.half = (i >> 1) & 1;
      k.ptrA += 64 * 1000 * i + 4 * i;
      k.ptrB += 64 * 2000 * i;
      k.ptrC += 64 * 3000 * i + 8 * i;
      k.m_valid = TILE_M - 3 * i;
      k.n_valid = N_MAX - i;
      k.k_valid = KW - i;
      k.k_partial = (i == 3);
      k.ldmC = N_MAX;
      sc.kicks.push_back(k);
    }
    const uint64_t b2b = bench.cov.back2back;
    bench.run(sc);
    CHECK(bench.cov.back2back >= b2b + 3, "the kicks did not follow each other in the cycle after ld_done");
    sc.name = "four kicks, each offered while the previous one runs";
    sc.early_valid = true;
    sc.mem = mem_cfg(30, 0, 8, true);
    const uint64_t early = bench.cov.early;
    bench.run(sc);
    CHECK(bench.cov.early >= early + 3, "the kicks were not offered early");
  }
  {
    // the shortest kicks: one row, one column, one K word
    Scenario sc;
    sc.name = "twelve one-word kicks back to back";
    uint32_t lines = 0;
    for (int i = 0; i < 12; ++i) {
      Kick k = full_kick();
      k.first_k = (i % 3 == 0);
      k.zero_acc = (i % 6 == 3);
      k.k_idx = k.first_k ? 0 : i;
      k.buf_sel = (i >> 1) & 1;
      k.half = i & 1;
      k.ptrA += 4 * i;
      k.ptrB += 60 - 4 * i;
      k.ptrC += 8 * i;
      k.m_valid = k.n_valid = k.k_valid = 1;
      k.k_partial = (i % 2 == 0);
      k.m0 = TILE_M * i;
      k.n0 = N_MAX * (11 - i);
      sc.kicks.push_back(k);
      lines += k.has_c() ? 3 : 2;
    }
    const uint64_t b2b = bench.cov.back2back;
    Result r = bench.run(sc);
    CHECK(bench.cov.back2back >= b2b + 11, "the kicks did not follow each other in the cycle after ld_done");
    CHECK(r.lines == lines, "%llu lines, expected %u", (unsigned long long)r.lines, lines);
  }
}

///////////////////////////////////////////////////////////////////////////////
// Random kicks

class Random {
public:
  Random(Bench& bench) : b_(bench) {}

  uint32_t rnd(uint32_t n) { return b_.rnd(n); }

  // a matrix dimension against its tile size
  uint32_t dim(uint32_t tile) {
    switch (rnd(8)) {
    case 0:  return 1;
    case 1:  return 1 + rnd(tile);
    case 2:  return tile;
    case 3:  return tile + 1 + rnd(tile);
    case 4:  return tile * (1 + rnd(8));
    case 5:  return 1 + rnd(4 * tile);
    case 6:  return 65535 - rnd(tile);
    default: return 1 + rnd(65535);
    }
  }

  // a leading dimension of at least `min` elements
  uint32_t ldm(uint32_t min, bool even) {
    uint64_t v;
    switch (rnd(10)) {
    case 0: case 1: case 2: v = min; break;
    case 3: case 4: v = uint64_t(min) + rnd(8); break;
    case 5:  v = uint64_t(min) + rnd(80); break;
    case 6:  v = (uint64_t(min) + 31) & ~uint64_t(31); break;
    case 7:  v = uint64_t(min) + (1u << 20) - 8 + rnd(16); break;
    case 8:  v = 0x80000000ull - 8 + rnd(16); break;
    default: v = 0xffffffffull - rnd(64); break;
    }
    if (min == 0 && rnd(4) == 0)
      v = rnd(4); // not used: anything goes
    v = std::max<uint64_t>(v, min);
    if (even)
      v = (v + 1) & ~uint64_t(1);
    if (v > 0xffffffffull)
      v = even ? 0xfffffffeull : 0xffffffffull;
    return uint32_t(v);
  }

  uint64_t ptr() {
    uint64_t v;
    switch (rnd(8)) {
    case 0: case 1: v = (b_.rng()() & ADDR_MASK) & ~uint64_t(63); break;       // line aligned
    case 2:  v = (ADDR_MASK + 1) - 4 * (1 + rnd(4096)); break;                  // just below the top
    case 3:  v = 4 * rnd(4096); break;
    default: v = (b_.rng()() & ADDR_MASK) & ~uint64_t(3); break;
    }
    return v & ADDR_MASK;
  }

  Kick kick() {
    Kick k;
    const uint32_t tile_n = STAT_A ? 16 * (1 + rnd(8)) : 16;
    k.buf_sel = rnd(2);
    k.half = rnd(2);
    k.zero_acc = (rnd(4) == 0);
    if (rnd(10) < 6) {
      // a tile and a K tile of a descriptor, as the control unit cuts them
      const uint32_t M = dim(TILE_M), N = dim(tile_n);
      static const uint32_t ks[] = {1, 2, 3, 5, 6, 15, 16, 17, 31, 32, 33, 47, 48};
      const uint32_t K = (rnd(4) == 0) ? 1 + rnd(65535) : (rnd(3) == 0) ? 1 + rnd(64) : ks[rnd(13)];
      const uint32_t m_idx = pick_idx((M - 1) / TILE_M), n_idx = pick_idx((N - 1) / tile_n);
      const uint32_t k_last = (K - 1) >> 4;
      k.m0 = m_idx * TILE_M;
      k.n0 = n_idx * tile_n;
      k.m_valid = std::min(TILE_M, M - k.m0);
      k.n_valid = std::min(tile_n, N - k.n0);
      k.k_idx = pick_idx(k_last);
      k.k_valid = (k.k_idx == k_last) ? (((K - 1) & 15) >> 1) + 1 : KW;
      k.k_partial = (k.k_idx == k_last) && (K & 1);
      k.first_k = (k.k_idx == 0);
      k.ldmA = ldm(M > 1 ? K : 0, true);
      k.ldmB = ldm(N > 1 ? K : 0, true);
      k.ldmC = ldm((M > 1 && !k.zero_acc) ? N : 0, false);
    } else {
      // any kick the address generator accepts: a stream with more than one
      // slice has a stride of at least the slice
      k.m_valid = rnd(3) ? 1 + rnd(TILE_M) : (rnd(2) ? TILE_M : 1);
      k.n_valid = rnd(3) ? 1 + rnd(tile_n) : (rnd(2) ? tile_n : 1);
      k.k_valid = rnd(3) ? 1 + rnd(KW) : (rnd(2) ? KW : 1);
      k.k_partial = (rnd(3) == 0);
      k.m0 = rnd(4) ? TILE_M * rnd(8) : rnd(65536);
      k.n0 = rnd(4) ? tile_n * rnd(8) : rnd(65536);
      k.k_idx = rnd(3) ? rnd(8) : rnd(4096);
      k.first_k = rnd(2);
      k.ldmA = 2 * stride(k.m_valid > 1 ? k.k_valid : 0);
      k.ldmB = 2 * stride(k.n_valid > 1 ? k.k_valid : 0);
      k.ldmC = stride(k.m_valid > 1 ? k.n_valid : 0);
    }
    k.ptrA = ptr();
    k.ptrB = ptr();
    k.ptrC = ptr();
    // sometimes the streams meet in memory
    const uint64_t a_end = k.ptrA + ((uint64_t(k.m0) + k.m_valid - 1) * k.ldmA << 1) + (uint64_t(k.k_idx) << 5) + 4 * k.k_valid;
    switch (rnd(12)) {
    case 0: k.ptrB = (a_end - ((uint64_t(k.n0) * k.ldmB) << 1) - (uint64_t(k.k_idx) << 5)) & ADDR_MASK; break;
    case 1: k.ptrC = (a_end - ((uint64_t(k.m0) * k.ldmC + k.n0) << 2)) & ADDR_MASK; break;
    case 2: k.ptrB = k.ptrA; break;
    default: break;
    }
    if (k.zero_acc && rnd(2))
      k.ptrC = (k.ptrC + rnd(4)) & ADDR_MASK; // not used under ZERO_ACC
    return k;
  }

  Scenario scenario(int id) {
    Scenario sc;
    sc.name = "random " + std::to_string(id);
    sc.quiet = true;
    const uint32_t n = (rnd(4) == 0) ? 2 + rnd(2) : 1;
    for (uint32_t i = 0; i < n; ++i)
      sc.kicks.push_back(this->kick());
    static const uint32_t bps[] = {0, 0, 30, 90}, lats[] = {1, 1, 8, 60};
    sc.mem = mem_cfg(bps[rnd(4)], bps[rnd(4)], lats[rnd(4)], rnd(2));
    sc.opw = block();
    sc.accw = block();
    if (rnd(5) == 0) {
      sc.gate.start_pct = 1 + rnd(10);
      sc.gate.max_len = 1 + rnd(80);
      sc.gate.hold = rnd(2) ? rnd(60) : 0;
    }
    sc.gap = rnd(3) ? 0 : rnd(6);
    sc.early_valid = (rnd(5) == 0);
    return sc;
  }

private:
  uint32_t pick_idx(uint32_t last) {
    switch (rnd(4)) {
    case 0:  return 0;
    case 1:  return last;
    default: return rnd(last + 1);
    }
  }

  // slice-to-slice distance in words, at least the slice
  uint32_t stride(uint32_t slice) {
    switch (rnd(6)) {
    case 0: case 1: return slice;
    case 2: case 3: return slice + rnd(4);
    case 4:  return slice + rnd(40);
    default: return slice + (rnd(2) ? 16 * (1 + rnd(4)) : (1u << 20) + rnd(64));
    }
  }

  Toggle block() {
    Toggle t;
    switch (rnd(6)) {
    case 0: t.start_pct = 10; t.max_len = 3; break;
    case 1: t.start_pct = 50; t.max_len = 4; break;
    case 2: t.start_pct = 2;  t.max_len = 300; break;
    case 3: t.hold = 20 + rnd(1000); break;
    default: break;
    }
    return t;
  }

  Bench& b_;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);

  // options (make run OPTS="..."): --seed=<n>, --random=<scenarios>, --no-directed
  uint64_t seed = 20261210;
  int num_random = (ENGINE == 1) ? 800 : 3000;
  bool run_directed = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--seed=", 7) == 0)
      seed = std::strtoull(argv[i] + 7, nullptr, 0);
    if (std::strncmp(argv[i], "--random=", 9) == 0)
      num_random = std::atoi(argv[i] + 9);
    if (std::strcmp(argv[i], "--no-directed") == 0)
      run_directed = false;
  }

  // registers without a reset and don't-care assignments start with random values
  Verilated::randReset(2);
  Verilated::randSeed(int(seed & 0x7fffffff));
  // DTCU_RAND_RESET selects the initial values of registers without reset:
  // 0 = all zeros, 1 = all ones, 2 = random (seed DTCU_RAND_SEED)
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));

  std::printf("DTCU load path, %s engine, seed %llu\n", (ENGINE == 1) ? "cluster" : "socket", (unsigned long long)seed);

  Bench bench(seed);
  if (run_directed)
    directed(bench);

  std::printf("random kicks\n");
  Random random(bench);
  uint64_t lines = 0;
  for (int i = 0; i < num_random; ++i)
    lines += bench.run(random.scenario(i)).lines;
  std::printf("  %d scenarios, %llu lines\n", num_random, (unsigned long long)lines);

  const Bench::Cover& c = bench.cov;
  std::printf("coverage: %llu kicks (%llu with C, %llu with a partial K word), %llu lines (%llu with several segments, at most %llu),\n"
              "  window full %llu cycles, C line ahead of an operand line %llu times, operand cap reached %llu cycles,\n"
              "  two entries with one line address %llu times, responses on both ports in a cycle %llu, reordered %llu,\n"
              "  opw_block held a write %llu cycles (%llu inside a line), accw_block %llu (%llu), ld_gate set %llu cycles,\n"
              "  kicks taken right after ld_done %llu, offered early %llu\n",
              (unsigned long long)bench.kicks(), (unsigned long long)c.c_kicks, (unsigned long long)c.partial,
              (unsigned long long)c.lines, (unsigned long long)c.multi_seg, (unsigned long long)c.max_nseg,
              (unsigned long long)c.window_full, (unsigned long long)c.c_before_op, (unsigned long long)c.op_at_cap,
              (unsigned long long)c.dup_line, (unsigned long long)c.two_rsp, (unsigned long long)c.reordered,
              (unsigned long long)c.opw_blocked, (unsigned long long)c.opw_mid_line, (unsigned long long)c.accw_blocked,
              (unsigned long long)c.accw_mid_line, (unsigned long long)c.gated, (unsigned long long)c.back2back,
              (unsigned long long)c.early);
  g_context = "coverage";
  if (!run_directed || num_random < 100) {
    std::printf("PASSED! (%llu kicks, %llu cycles; partial run, coverage not required)\n", (unsigned long long)bench.kicks(),
                (unsigned long long)bench.cycle());
    return 0;
  }
  CHECK(c.max_nseg == 16 && c.window_full != 0 && c.c_before_op != 0 && c.op_at_cap != 0 && c.dup_line != 0 && c.reordered != 0
        && c.opw_mid_line != 0 && c.accw_mid_line != 0 && c.gated != 0 && c.partial != 0 && c.back2back != 0 && c.early != 0,
        "a situation the test must reach did not occur");
  if (HAS_DPORT)
    CHECK(c.two_rsp != 0, "responses never arrived on both ports in one cycle");

  std::printf("PASSED! (%llu kicks, %llu cycles)\n", (unsigned long long)bench.kicks(), (unsigned long long)bench.cycle());
  return 0;
}
