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

// Unit test of the DTCU memory port arbiter (VX_dtcu_mem_arb is the top).
//
// The testbench plays the four requesters (done flag, descriptor read,
// operand line, D store) and the memory behind each port.
//
// Checked in every cycle:
//  - grants: at most one requester per port is served, and never one that has
//    a waiting requester of higher priority on its port; the four ready
//    outputs agree with each other (the port's buffer either accepts or not);
//  - the operand line channel: the port is the one of the tag offered in that
//    cycle, also when the offered line changes its kind while it waits;
//  - port outputs: every served request appears once at its port, in order,
//    with its address, data, byte enables, tag and acknowledgement bit; a
//    waiting request does not change; outputs come from registers;
//  - responses: routed by tag and port, a done-flag acknowledgement is
//    dropped, rsp_ready is 1.

#include "VVX_dtcu_mem_arb.h"
#include <verilated.h>
#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

#ifndef ENGINE
#define ENGINE 0
#endif

static const bool HAS_D_PORT = (ENGINE == 0);

static const uint32_t KIND_A = 0, KIND_B = 1, KIND_C = 2, KIND_X = 3;
static const uint32_t TAG_DESC = (KIND_X << 4) | 0, TAG_STORE = (KIND_X << 4) | 1, TAG_DONE = (KIND_X << 4) | 2;
static const uint64_t LINE_MASK = (1ull << 42) - 1;
static const uint64_t ADDR_MASK = (1ull << 48) - 1;

static uint64_t timestamp = 0;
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

typedef std::array<uint32_t, 16> Data;

struct Req {
  bool     rw = false;
  uint64_t line = 0;
  Data     data{};
  uint64_t be = 0;
  uint32_t tag = 0;
  bool     wack = false;
  bool operator==(const Req& o) const {
    return rw == o.rw && line == o.line && data == o.data && be == o.be && tag == o.tag && wack == o.wack;
  }
};

struct Phase {
  const char* name;
  int cycles;
  int p_df, p_dr, p_lr, p_sr; // chance per cycle that an idle requester raises a request, percent
  int bp[2];                  // cycles with req_ready = 0 per port, percent
  int lr_change;              // chance per cycle that a waiting line offer is replaced, percent
  bool lr_alternate;          // the offered line alternates between kind A and kind C every cycle
};

class Bench {
public:
  Bench() : rng_(2026) {
    dut_ = new VVX_dtcu_mem_arb();
  #ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    dut_->trace(tfp_, 99);
    tfp_->open("trace.vcd");
  #endif
    dut_->clk = 0;
    this->drive_requesters();
    this->drive_memory(nullptr);
    dut_->reset = 1;
    for (int i = 0; i < 4; ++i) this->tick();
    dut_->reset = 0;
  }

  ~Bench() {
  #ifdef VCD_OUTPUT
    tfp_->close();
    delete tfp_;
  #endif
    dut_->final();
    delete dut_;
  }

  uint64_t cycle() const { return g_cycle; }

  void run(const Phase& ph) {
    g_phase = ph.name;
    std::memset(cnt_, 0, sizeof(cnt_));
    for (int i = 0; i < ph.cycles; ++i) this->step(&ph);
    // drain: no new request, ports ready
    for (int i = 0; df_v_ || dr_v_ || lr_v_ || sr_v_ || !fifo_[0].empty() || !fifo_[1].empty(); ++i) {
      CHECK(i < 1000, "requests left after the drain");
      this->step(nullptr);
    }
    this->step(nullptr);
    CHECK(!dut_->mem_req_valid && !dut_->d_req_valid, "a port request after everything was taken");

    std::printf("%s: %d cycles; served: done flag %llu, descriptor %llu, line %llu (read port %llu, D port %llu), store %llu\n",
                ph.name, ph.cycles, u(cnt_[C_DF]), u(cnt_[C_DR]), u(cnt_[C_LR]), u(cnt_[C_LR_M]), u(cnt_[C_LR_D]), u(cnt_[C_SR]));
    std::printf("  yields: descriptor to flag %llu, line to flag or descriptor %llu, store to line %llu; "
                "line offer changed port while it waited %llu times; port buffer full %llu / %llu cycles\n",
                u(cnt_[C_DR_YIELD]), u(cnt_[C_LR_YIELD]), u(cnt_[C_SR_YIELD]), u(cnt_[C_LR_SWITCH]), u(cnt_[C_M_FULL]), u(cnt_[C_D_FULL]));

    // the phase must have reached what it is for
    if (ph.p_df && ph.p_dr) CHECK(cnt_[C_DR_YIELD] > 0, "a descriptor read never waited for a done flag");
    if (ph.p_lr && (ph.p_df || ph.p_dr)) CHECK(cnt_[C_LR_YIELD] > 0, "a line never waited for a flag or a descriptor read");
    if (ph.p_lr && ph.p_sr) CHECK(cnt_[C_SR_YIELD] > 0, "a store never waited for a line");
    if (ph.p_df) CHECK(cnt_[C_DF] > 0, "no done flag served");
    if (ph.p_dr) CHECK(cnt_[C_DR] > 0, "no descriptor read served");
    if (ph.p_sr) CHECK(cnt_[C_SR] > 0, "no store served");
    if (ph.p_lr) CHECK(cnt_[C_LR_M] > 0 && (!HAS_D_PORT || cnt_[C_LR_D] > 0), "lines did not reach every port");
    if (ph.lr_alternate && HAS_D_PORT) CHECK(cnt_[C_LR_SWITCH] > 0, "the line offer never changed its port while it waited");
    if (ph.bp[0] == 0) CHECK(cnt_[C_M_FULL] == 0, "the read port buffer refused a request although the port is always ready");
    if (ph.bp[1] == 0 && HAS_D_PORT) CHECK(cnt_[C_D_FULL] == 0, "the D port buffer refused a request although the port is always ready");
    if (ph.bp[0] >= 90) CHECK(cnt_[C_M_FULL] > 0, "the read port buffer never filled up");
    CHECK(cnt_[C_RSP_DONE] > 0 && cnt_[C_RSP_LINE] > 0 && cnt_[C_RSP_DESC] > 0 && cnt_[C_RSP_ACK] > 0, "a kind of response did not occur");
    total_ += cnt_[C_DF] + cnt_[C_DR] + cnt_[C_LR] + cnt_[C_SR];
  }

  uint64_t total() const { return total_; }

private:
  enum { C_DF, C_DR, C_LR, C_LR_M, C_LR_D, C_SR, C_DR_YIELD, C_LR_YIELD, C_SR_YIELD, C_LR_SWITCH,
         C_M_FULL, C_D_FULL, C_RSP_DONE, C_RSP_LINE, C_RSP_DESC, C_RSP_ACK, C_NUM };

  static unsigned long long u(uint64_t v) { return v; }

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
  }

  bool chance(int pct) { return int(rng_() % 100) < pct; }

  uint32_t line_tag(uint32_t kind) { return (kind << 4) | (rng_() & 15); }

  void new_line(bool alternate) {
    lr_line_ = (uint64_t(rng_()) << 20 | rng_()) & LINE_MASK;
    if (alternate) {
      lr_tag_ = this->line_tag(((lr_tag_ >> 4) == KIND_A) ? KIND_C : KIND_A);
    } else {
      lr_tag_ = this->line_tag(rng_() % 3);
    }
  }

  void drive_requesters() {
    dut_->df_valid = df_v_;
    dut_->df_addr = df_addr_;
    dut_->df_value = df_value_;
    dut_->dr_valid = dr_v_;
    dut_->dr_line = dr_line_;
    dut_->lr_valid = lr_v_;
    dut_->lr_line = lr_line_;
    dut_->lr_tag = lr_tag_;
    dut_->sr_valid = sr_v_;
    dut_->sr_line = sr_line_;
    dut_->sr_byteen = sr_be_;
    for (int i = 0; i < 16; ++i) dut_->sr_data[i] = sr_data_[i];
  }

  // readies and one response per port; with ph == nullptr the ports are ready
  void drive_memory(const Phase* ph) {
    dut_->mem_req_ready = ph ? !this->chance(ph->bp[0]) : 1;
    dut_->d_req_ready = ph ? !this->chance(ph->bp[1]) : 1;
    // only tags the port can have requested: any other one is a protocol error
    static const uint32_t m_socket[] = {KIND_A, KIND_B, TAG_DESC, TAG_DONE};
    static const uint32_t m_cluster[] = {KIND_A, KIND_B, KIND_C, TAG_DESC, TAG_DONE, TAG_STORE};
    static const uint32_t d_socket[] = {KIND_C, TAG_STORE};
    auto pick = [&](const uint32_t* set, uint32_t n) {
      uint32_t t = set[rng_() % n];
      return (t < 3) ? this->line_tag(t) : t;
    };
    dut_->mem_rsp_valid = this->chance(60);
    dut_->mem_rsp_tag = HAS_D_PORT ? pick(m_socket, 4) : pick(m_cluster, 6);
    for (int i = 0; i < 16; ++i) dut_->mem_rsp_data[i] = rng_();
    dut_->d_rsp_valid = HAS_D_PORT && this->chance(60);
    dut_->d_rsp_tag = pick(d_socket, 2);
    for (int i = 0; i < 16; ++i) dut_->d_rsp_data[i] = rng_();
  }

  Req port_req(int p) {
    Req r;
    if (p == 0) {
      r.rw = dut_->mem_req_rw; r.line = dut_->mem_req_addr; r.be = dut_->mem_req_byteen;
      r.tag = dut_->mem_req_tag; r.wack = dut_->mem_req_wack;
      for (int i = 0; i < 16; ++i) r.data[i] = dut_->mem_req_data[i];
    } else {
      r.rw = dut_->d_req_rw; r.line = dut_->d_req_addr; r.be = dut_->d_req_byteen;
      r.tag = dut_->d_req_tag; r.wack = dut_->d_req_wack;
      for (int i = 0; i < 16; ++i) r.data[i] = dut_->d_req_data[i];
    }
    return r;
  }

  void step(const Phase* ph) {
    // port outputs right after the clock edge
    const bool pv0[2] = {bool(dut_->mem_req_valid), bool(dut_->d_req_valid)};
    const Req pr0[2] = {this->port_req(0), this->port_req(1)};

    // requesters
    if (ph) {
      if (!df_v_ && this->chance(ph->p_df)) {
        df_v_ = true;
        df_addr_ = ((uint64_t(rng_()) << 24 | rng_()) & ADDR_MASK & ~3ull) | (rng_() & 3); // the two low bits are not used
        df_value_ = rng_();
      }
      if (!dr_v_ && this->chance(ph->p_dr)) {
        dr_v_ = true;
        dr_line_ = (uint64_t(rng_()) << 20 | rng_()) & LINE_MASK;
      }
      if (!lr_v_ && this->chance(ph->p_lr)) {
        lr_v_ = true;
        this->new_line(ph->lr_alternate);
      } else if (lr_v_ && (ph->lr_alternate || this->chance(ph->lr_change))) {
        // the address generator may offer another line while the first one waits
        const uint32_t old_kind = lr_tag_ >> 4;
        this->new_line(ph->lr_alternate);
        if (HAS_D_PORT && ((old_kind == KIND_C) != ((lr_tag_ >> 4) == KIND_C))) ++cnt_[C_LR_SWITCH];
      }
      if (!sr_v_ && this->chance(ph->p_sr)) {
        sr_v_ = true;
        sr_line_ = (uint64_t(rng_()) << 20 | rng_()) & LINE_MASK;
        sr_be_ = (uint64_t(rng_()) << 32) | rng_();
        for (auto& w : sr_data_) w = rng_();
      }
    }
    this->drive_requesters();
    this->drive_memory(ph);
    dut_->eval();

    // port outputs are register outputs: the inputs of this cycle do not reach them
    for (int p = 0; p < 2; ++p) {
      const bool v = p ? dut_->d_req_valid : dut_->mem_req_valid;
      CHECK(v == pv0[p], "port %d: req_valid follows an input of the same cycle", p);
      if (v) CHECK(this->port_req(p) == pr0[p], "port %d: request follows an input of the same cycle", p);
    }
    CHECK(dut_->mem_rsp_ready && dut_->d_rsp_ready, "rsp_ready is 0");
    if (!HAS_D_PORT) CHECK(!dut_->d_req_valid, "request on a D port that does not exist");

    // readies: the port buffers accept or not, everything else follows
    const bool lr_on_d = HAS_D_PORT && ((lr_tag_ >> 4) == KIND_C);
    const bool m_ok = dut_->df_ready;
    const bool m_free = m_ok && !df_v_ && !dr_v_;
    CHECK(dut_->dr_ready == (m_ok && !df_v_), "dr_ready");
    bool d_ok = false;
    if (HAS_D_PORT) {
      if (lr_on_d) {
        d_ok = dut_->lr_ready;
        CHECK(dut_->sr_ready == (d_ok && !lr_v_), "sr_ready with a C line offered");
      } else {
        d_ok = dut_->sr_ready;
        CHECK(dut_->lr_ready == m_free, "lr_ready for a line of the read port");
      }
    } else {
      CHECK(dut_->lr_ready == m_free, "lr_ready");
      CHECK(dut_->sr_ready == (m_free && !lr_v_), "sr_ready");
    }
    // the buffer's ready is a register: it does not follow the port's ready of this cycle
    {
      const bool r0 = dut_->mem_req_ready, r1 = dut_->d_req_ready;
      dut_->mem_req_ready = !r0;
      dut_->d_req_ready = !r1;
      dut_->eval();
      CHECK(bool(dut_->df_ready) == m_ok, "the read port's ready reaches the requesters in the same cycle");
      if (HAS_D_PORT) CHECK(bool(lr_on_d ? dut_->lr_ready : dut_->sr_ready) == d_ok, "the D port's ready reaches the requesters in the same cycle");
      dut_->mem_req_ready = r0;
      dut_->d_req_ready = r1;
      dut_->eval();
    }
    if (!m_ok) ++cnt_[C_M_FULL];
    if (HAS_D_PORT && !d_ok) ++cnt_[C_D_FULL];

    // grants: what is served goes to the tail of its port
    const bool df_fire = df_v_ && dut_->df_ready;
    const bool dr_fire = dr_v_ && dut_->dr_ready;
    const bool lr_fire = lr_v_ && dut_->lr_ready;
    const bool sr_fire = sr_v_ && dut_->sr_ready;
    const int n_m = df_fire + dr_fire + (lr_fire && !lr_on_d) + (sr_fire && !HAS_D_PORT);
    const int n_d = (lr_fire && lr_on_d) + (sr_fire && HAS_D_PORT);
    CHECK(n_m <= 1 && n_d <= 1, "two requesters served on one port in one cycle");
    CHECK(!(dr_fire && df_v_), "descriptor read served before a waiting done flag");
    CHECK(!(lr_fire && !lr_on_d && (df_v_ || dr_v_)), "line served before a waiting done flag or descriptor read");
    if (HAS_D_PORT) {
      CHECK(!(sr_fire && lr_v_ && lr_on_d), "store served before a waiting C line");
    } else {
      CHECK(!(sr_fire && (df_v_ || dr_v_ || lr_v_)), "store served before a waiting request of higher priority");
    }
    // nothing waits while its port's buffer accepts and no one above it asks
    CHECK(!(df_v_ && m_ok && !df_fire), "done flag not served by a free port");
    if (dr_v_ && !dr_fire && m_ok) ++cnt_[C_DR_YIELD];
    if (lr_v_ && !lr_fire && !lr_on_d && m_ok) ++cnt_[C_LR_YIELD];
    if (sr_v_ && !sr_fire && (HAS_D_PORT ? d_ok : m_ok)) ++cnt_[C_SR_YIELD];

    if (df_fire) {
      Req r;
      r.rw = true; r.wack = false; r.tag = TAG_DONE;
      r.line = df_addr_ >> 6;
      const uint32_t w = (df_addr_ >> 2) & 15;
      r.data[w] = df_value_;
      r.be = 0xFull << (4 * w);
      fifo_[0].push_back(r);
      df_v_ = false;
      ++cnt_[C_DF];
    }
    if (dr_fire) {
      Req r;
      r.tag = TAG_DESC; r.line = dr_line_; r.be = ~0ull;
      fifo_[0].push_back(r);
      dr_v_ = false;
      ++cnt_[C_DR];
    }
    if (lr_fire) {
      Req r;
      r.tag = lr_tag_; r.line = lr_line_; r.be = ~0ull;
      fifo_[lr_on_d ? 1 : 0].push_back(r);
      lr_v_ = false;
      ++cnt_[C_LR];
      ++cnt_[lr_on_d ? C_LR_D : C_LR_M];
    }
    if (sr_fire) {
      Req r;
      r.rw = true; r.wack = true; r.tag = TAG_STORE;
      r.line = sr_line_; r.be = sr_be_; r.data = sr_data_;
      fifo_[HAS_D_PORT ? 1 : 0].push_back(r);
      sr_v_ = false;
      ++cnt_[C_SR];
    }

    // ports: the oldest served request, unchanged until it is taken
    for (int p = 0; p < 2; ++p) {
      const bool v = pv0[p];
      const bool rdy = p ? dut_->d_req_ready : dut_->mem_req_ready;
      if (hold_[p]) CHECK(v && pr0[p] == held_[p], "port %d: a request changed or went away while it waited", p);
      hold_[p] = v && !rdy;
      if (hold_[p]) held_[p] = pr0[p];
      if (v && rdy) {
        // a request served in this cycle cannot be at the port yet
        const size_t older = fifo_[p].size() - (((p == 0) ? n_m : n_d) ? 1 : 0);
        CHECK(older > 0, "port %d: a request that no requester was served for", p);
        CHECK(pr0[p] == fifo_[p].front(), "port %d: request differs from the oldest one served "
              "(tag 0x%02x line 0x%llx, expected tag 0x%02x line 0x%llx)", p, pr0[p].tag,
              (unsigned long long)pr0[p].line, fifo_[p].front().tag, (unsigned long long)fifo_[p].front().line);
        fifo_[p].pop_front();
      }
    }

    // responses, by tag and port
    {
      const uint32_t tag = dut_->mem_rsp_tag, kind = tag >> 4;
      const bool v = dut_->mem_rsp_valid;
      const bool line = v && (kind != KIND_X);
      CHECK(bool(dut_->lrsp0_valid) == line, "lrsp0_valid for tag 0x%02x", tag);
      if (line) {
        CHECK(dut_->lrsp0_slot == (tag & 15), "lrsp0_slot");
        for (int i = 0; i < 16; ++i) CHECK(dut_->lrsp0_data[i] == dut_->mem_rsp_data[i], "lrsp0_data");
        ++cnt_[C_RSP_LINE];
      }
      CHECK(bool(dut_->dr_rsp_valid) == (v && tag == TAG_DESC), "dr_rsp_valid for tag 0x%02x", tag);
      if (v && tag == TAG_DESC) {
        for (int i = 0; i < 16; ++i) CHECK(dut_->dr_rsp_data[i] == dut_->mem_rsp_data[i], "dr_rsp_data");
        ++cnt_[C_RSP_DESC];
      }
      if (v && tag == TAG_DONE) ++cnt_[C_RSP_DONE]; // dropped: none of the outputs above is set
      const uint32_t dtag = dut_->d_rsp_tag;
      const bool dv = dut_->d_rsp_valid;
      const bool dline = HAS_D_PORT && dv && ((dtag >> 4) == KIND_C);
      CHECK(bool(dut_->lrsp1_valid) == dline, "lrsp1_valid for tag 0x%02x", dtag);
      if (dline) {
        CHECK(dut_->lrsp1_slot == (dtag & 15), "lrsp1_slot");
        for (int i = 0; i < 16; ++i) CHECK(dut_->lrsp1_data[i] == dut_->d_rsp_data[i], "lrsp1_data");
        ++cnt_[C_RSP_LINE];
      }
      const bool ack = HAS_D_PORT ? (dv && dtag == TAG_STORE) : (v && tag == TAG_STORE);
      CHECK(bool(dut_->sr_ack) == ack, "sr_ack");
      if (ack) ++cnt_[C_RSP_ACK];
    }

    this->tick();
    ++g_cycle;
  }

  VVX_dtcu_mem_arb* dut_;
#ifdef VCD_OUTPUT
  VerilatedVcdC* tfp_;
#endif
  std::mt19937 rng_;

  bool     df_v_ = false, dr_v_ = false, lr_v_ = false, sr_v_ = false;
  uint64_t df_addr_ = 0, dr_line_ = 0, lr_line_ = 0, sr_line_ = 0, sr_be_ = 0;
  uint32_t df_value_ = 0, lr_tag_ = 0;
  Data     sr_data_{};

  std::deque<Req> fifo_[2]; // served, not yet taken by the port's memory
  bool hold_[2] = {false, false};
  Req  held_[2];
  uint64_t cnt_[C_NUM] = {};
  uint64_t total_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Verilated::randSeed(7);
  Verilated::randReset(2);
  // DTCU_RAND_RESET selects the initial values of registers without reset:
  // 0 = all zeros, 1 = all ones, 2 = random (seed DTCU_RAND_SEED)
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));

  std::printf("DTCU memory arbiter test: %s\n", HAS_D_PORT ? "socket engine (read port and D port)" : "cluster engine (one port)");

  Bench bench;
  static const Phase phases[] = {
    // name                                   cycles  df  dr  lr  sr   bp0 bp1  chg  alt
    {"all requesters, ports always ready",     20000, 30, 30, 70, 70, {0,  0},   30, false},
    {"all requesters, 30% back-pressure",      40000, 20, 20, 60, 60, {30, 30},  30, false},
    {"all requesters, 90% back-pressure",      60000, 10, 10, 50, 50, {90, 90},  30, false},
    {"unequal ports",                          40000, 20, 20, 60, 60, {90, 0},   50, false},
    {"unequal ports, the other way",           40000, 20, 20, 60, 60, {0,  90},  50, false},
    {"line offer alternates between A and C",  60000, 10, 10, 100, 50, {90, 90}, 0,  true},
    {"lines and stores only",                  20000, 0,  0,  80, 80, {30, 30},  20, false},
    {"flags and descriptor reads only",        20000, 60, 60, 0,  0,  {30, 30},  0,  false},
  };
  for (const Phase& ph : phases) bench.run(ph);

  std::printf("PASSED! (%llu requests, %llu cycles)\n", (unsigned long long)bench.total(), (unsigned long long)bench.cycle());
  return 0;
}
