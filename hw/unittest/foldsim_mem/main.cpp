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

// foldsim's memory endpoint (Foldsim shell/rtl/foldsim_mem.sv), driven as the
// simulator and the control endpoint drive it -- one token per channel per
// target cycle -- by a model of an AXI4 master, against a model of HBM with
// random ready and latency that checks the AXI4 protocol on the device side.
// Under a range of the bank model's settings:
//   * every target cycle's outputs equal the C++ model's
//     (sim/common/dram_bank_model.h's DramBankAxi), the model stepped on the
//     same requests;
//   * read data, write acknowledgements and ids are right, including a read
//     of a block whose write the target has been acknowledged and HBM has not;
//   * a reset with HBM transactions in flight finishes only once HBM has
//     answered them all, takes no request, and delivers nothing from before
//     it to the target after it;
//   * a burst sets `error` and reaches HBM in no part, and a reset clears it.
//
// FOLDSIM_MEM_GATE: the endpoint is a synthesized netlist of the RTL before the stall-reason word (no `dbg`).
//
//   ./foldsim_mem            every setup
//   ./foldsim_mem <name>     one setup

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <dram_bank_model.h>

#include "Vfoldsim_mem.h"
#include "verilated.h"
#ifdef FOLDSIM_MEM_COVER
#include "Vfoldsim_mem___024root.h"
#endif
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

using namespace vortex;

namespace {

constexpr int kWords = 16; // DATA_W = 512
#ifndef FOLDSIM_MEM_ID_W
#define FOLDSIM_MEM_ID_W 4
#endif
constexpr int kIdW = FOLDSIM_MEM_ID_W; // ID_W

// With SPEC, the endpoint takes R's ready SPEC cycles late and offers R and
// AR's ready (and with SPEC 2, AW and W's too) as candidates, by R having fired
// the cycle before (bit 0) and, with SPEC 2, the one before that (bit 1): the
// test picks one as the simulator does.
// The endpoint's read slots (its SLOTS): fewer than the reads the test keeps
// in flight, the port runs out of them.
#ifndef FOLDSIM_MEM_READ_SLOTS
#define FOLDSIM_MEM_READ_SLOTS 32
#endif
#ifndef FOLDSIM_MEM_SPEC
#define FOLDSIM_MEM_SPEC 0
#endif
constexpr uint64_t kBase = 0x10000000ull;
constexpr uint64_t kMagic = 0x3ff7f000ull;     // offered only in reset cycles
constexpr uint64_t kBurstAddr = 0x3ff7e000ull; // offered only as a burst

using Line = std::array<uint32_t, kWords>;

// The endpoint's CH_SHIFT: the port is one of 2^shift, and the bank model
// sees the block within the port's channel.
#ifndef FOLDSIM_MEM_CH_SHIFT
#define FOLDSIM_MEM_CH_SHIFT 0
#endif
uint64_t channel_addr(uint64_t a) {
  return ((a >> (6 + FOLDSIM_MEM_CH_SHIFT)) << 6) | (a & 63);
}

// The traffic a setup makes: the addresses its requests take.
enum class Traffic {
  Small,   // 64 lines, 4 KB: row hits
  Random,  // anywhere in 64 MB
  Rows,    // random rows 32 KB apart: row conflicts
  Stream,  // sequential, a few streams
  OneBank, // random rows of one bank: conflicts back to back, to the horizon
};

struct Setup {
  const char *name;
  dram_timing::Standard type;
  uint32_t core_clock, data_rate, latency, queue;
  uint32_t rq, wq, wr_high, wr_low;
  Traffic traffic;
  double p_read, p_write, p_ready;
  uint64_t cycles;
  // Refresh, and its interval and busy time if not the standard's (0).
  DramBankModel::Refresh refresh = DramBankModel::Refresh::Off;
  uint32_t refi = 0, rfc = 0;
  // HBM's slowest answer, in host cycles, outside the busy windows.
  int hbm_lat = 40;
  // The reads the target keeps in flight (+reads overrides): more than the read slots holds every one.
  int reads = 16;
};

const Setup kSetups[] = {
    {"bank", dram_timing::Standard::HBM2, 400, 800, 0, 0, 32, 32, 26, 7,
     Traffic::Small, 0.3, 0.25, 1.0, 3000},
    {"bank_random", dram_timing::Standard::HBM2, 400, 800, 0, 0, 32, 32, 26, 7,
     Traffic::Random, 0.5, 0.3, 0.8, 4000},
    {"bank_rows", dram_timing::Standard::HBM2, 400, 800, 3, 0, 32, 32, 26, 7,
     Traffic::Rows, 0.6, 0.2, 0.9, 4000},
    {"bank_stream", dram_timing::Standard::HBM2, 400, 800, 0, 0, 32, 32, 26, 7,
     Traffic::Stream, 0.7, 0.4, 0.9, 4000},
    {"bank_a100", dram_timing::Standard::HBM2, 1410, 3038, 190, 257, 32, 32, 26, 7,
     Traffic::Random, 0.5, 0.3, 0.8, 4000},
    {"bank_h100", dram_timing::Standard::HBM3, 1980, 6545, 0, 0, 32, 32, 26, 7,
     Traffic::Rows, 0.5, 0.3, 0.8, 4000},
    {"bank_h100_s", dram_timing::Standard::HBM3, 1980, 6545, 0, 0, 32, 32, 26, 7,
     Traffic::Stream, 0.8, 0.5, 0.95, 4000},
    {"bank_queues", dram_timing::Standard::HBM2, 700, 3200, 7, 5, 6, 4, 3, 2,
     Traffic::Random, 0.6, 0.5, 0.7, 4000},
    {"bank_reads", dram_timing::Standard::HBM2, 400, 800, 0, 0, 32, 32, 26, 7,
     Traffic::Random, 0.9, 0.05, 0.9, 4000},
    // R seldom taken: every read slot held, AR's ready turning on R's fires.
    {"bank_full", dram_timing::Standard::HBM2, 400, 800, 0, 0, 32, 32, 26, 7,
     Traffic::Random, 0.9, 0.1, 0.15, 4000},
    {"bank_onebank", dram_timing::Standard::HBM3, 1980, 6545, 0, 0, 32, 32, 26, 7,
     Traffic::OneBank, 0.9, 0.1, 0.9, 4000},
    {"bank_onebank2", dram_timing::Standard::HBM2, 400, 800, 11, 3, 32, 32, 26, 7,
     Traffic::OneBank, 0.7, 0.3, 0.8, 4000},
    {"bank_v100", dram_timing::Standard::HBM2, 1530, 1752, 0, 0, 32, 32, 26, 7,
     Traffic::Rows, 0.8, 0.2, 0.9, 4000},
    {"ref_bank", dram_timing::Standard::HBM2, 400, 800, 0, 0, 32, 32, 26, 7,
     Traffic::Random, 0.5, 0.3, 0.8, 4000, DramBankModel::Refresh::PerBank},
    {"ref_bank_s", dram_timing::Standard::HBM2, 1410, 3038, 190, 257, 32, 32, 26, 7,
     Traffic::Stream, 0.8, 0.4, 0.9, 4000, DramBankModel::Refresh::PerBank},
    {"ref_all", dram_timing::Standard::HBM3, 1980, 6545, 0, 0, 32, 32, 26, 7,
     Traffic::Rows, 0.5, 0.3, 0.8, 4000, DramBankModel::Refresh::AllBank},
    {"ref_all_fast", dram_timing::Standard::HBM2, 400, 800, 3, 0, 32, 32, 26, 7,
     Traffic::Random, 0.6, 0.3, 0.9, 4000, DramBankModel::Refresh::AllBank, 600, 0},
    {"ref_bank_fast", dram_timing::Standard::HBM3, 1980, 6545, 0, 0, 32, 32, 26, 7,
     Traffic::Rows, 0.8, 0.2, 0.9, 4000, DramBankModel::Refresh::PerBank, 60, 0},
    // Conflicts back to back between frequent all-bank refreshes: an activate's
    // search starts from its precharge's clock and the refresh's floor.
    {"ref_all_onebank", dram_timing::Standard::HBM2, 400, 800, 3, 0, 32, 32, 26, 7,
     Traffic::OneBank, 0.7, 0.3, 0.9, 4000, DramBankModel::Refresh::AllBank, 600, 0},
    // Few blocks read and written back to back: reads that meet a write the
    // model has acknowledged and HBM has not taken yet.
    {"early_b", dram_timing::Standard::HBM2, 400, 800, 0, 0, 32, 32, 26, 7,
     Traffic::Small, 0.9, 0.3, 1.0, 4000, DramBankModel::Refresh::Off, 0, 0, 300},
    // The mini A100-class platform (s4x, B4): HBM2 at 900 MT/s under a 1410 MHz core, 190 cycles' latency, mostly
    // reads as a matrix load is; HBM as fast as the V80's (9 host cycles) and twice the reads the port has slots for:
    // the slots stay held, an AR's fire turns on R's fire the cycle before (the bank model's late AR), and the read
    // buffer fills.
    {"bank_s4x", dram_timing::Standard::HBM2, 1410, 900, 190, 257, 32, 32, 26, 7,
     Traffic::Random, 0.9, 0.05, 0.9, 6000, DramBankModel::Refresh::Off, 0, 0, 9, 64},
    {"bank_s4x_rd", dram_timing::Standard::HBM2, 1410, 900, 190, 257, 32, 32, 26, 7,
     Traffic::Stream, 1.0, 0.0, 1.0, 6000, DramBankModel::Refresh::Off, 0, 0, 9, 64},
    {"bank_s4x_rows", dram_timing::Standard::HBM2, 1410, 900, 190, 257, 32, 32, 26, 7,
     Traffic::Rows, 1.0, 0.0, 1.0, 6000, DramBankModel::Refresh::Off, 0, 0, 9, 64},
    {"bank_s4x_1b", dram_timing::Standard::HBM2, 1410, 900, 190, 257, 32, 32, 26, 7,
     Traffic::OneBank, 1.0, 0.0, 1.0, 6000, DramBankModel::Refresh::Off, 0, 0, 9, 64},
};

// Sweep knobs (plusargs): +seed=<n> the random stream; +tail=<p> the probability an HBM answer (R or B) takes
// 100 .. +tailmax=<n> (600) host cycles instead of its usual latency; +blat=<n> B's latency range added on top of
// R's (B behind later reads); +ready=<p> AR / AW / W ready probability outside the busy windows (0.7).
// +reads=<n> the reads the target keeps in flight, each with its own id (the setup's, up to 2^ID_W): more than SLOTS
// holds every slot; +hbmlo=<n> / +hbmhi=<n> HBM's answer latency range in host cycles (1 .. the setup's);
// +rrlag=<n> (SPEC) R's ready reaches the endpoint up to n host cycles after its cycle starts, as late as SPEC
// cycles behind, as the simulator may deliver it (0: with its cycle); +tokdelay=<n> every other input token
// arrives, and every output is taken, up to n host cycles into its cycle, and +tokmin=<m> at least m, as a fold's
// initiation interval spaces them; +idle=<n> n target cycles with no request before the traffic starts and before
// each reset phase's (a kernel launched long after reset); +arstall=<n> now and then (1 in 64 host cycles) HBM
// takes no AR for up to n host cycles, as a NoC's credits run out.
// +war=<p>: the probability a write may go to a block with reads outstanding (none by an AXI-careful master; a
// target's reads and later writes of one block, as a simulated GPU makes them); a read the target made before the
// write must return the block before it, which only an HBM that answers a read with the block as its data leaves
// (+rdepart) can get wrong: the endpoint must keep the read ahead of the write. Without a pending write, a read
// fired after the write's AW is not checked (its data depends on the write's place).
uint32_t g_seed = 7;
int g_arstall = 0;
double g_tail = 0.0, g_ready = 0.7, g_war = 0.0;
int g_tailmax = 600, g_blat = 0;
int g_reads = 0, g_hbm_lo = 1, g_hbm_hi = 0;
int g_rrlag = 0, g_tokdelay = 0, g_tokmin = 0, g_idle = 0;
bool g_rdepart = false;
#ifdef FOLDSIM_MEM_WAR
// The write-after-read test (hw/unittest/foldsim_mem_war): reads and later writes of one block outstanding at
// once, against an HBM answering at departure with long tails.
struct WarDefaults {
  WarDefaults() {
    g_war = 0.6;
    g_rdepart = true;
    g_tail = 0.05;
  }
} war_defaults;
#endif

const Setup *setup = nullptr;
Vfoldsim_mem *dut = nullptr;
std::mt19937 rng(7);
uint64_t host_cycle = 0;
uint64_t tcycle = 0;
int failures = 0;

#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      if (failures++ < 20) {                                      \
        printf("FAIL %s host %lu target %lu: ", setup->name,      \
               (unsigned long)host_cycle, (unsigned long)tcycle); \
        printf(__VA_ARGS__);                                      \
        printf("\n");                                             \
      }                                                           \
    }                                                             \
  } while (0)

bool chance(double p) { return std::uniform_real_distribution<>(0, 1)(rng) < p; }
int rand_int(int lo, int hi) { return std::uniform_int_distribution<>(lo, hi)(rng); }

Line make_line(uint64_t addr, uint32_t version) {
  Line l;
  for (int i = 0; i < kWords; ++i) {
    l[i] = uint32_t(addr * 2654435761u) ^ (version << 12) ^ (uint32_t(i) * 0x9e3779b9u);
  }
  return l;
}

// ---- The C++ models, stepped on what the target offered ----
std::unique_ptr<DramBankAxi> golden_bank;

DramBankAxi::Config bank_config(const Setup &s) {
  DramBankAxi::Config c;
  c.model = DramBankModel::Config::make(s.type, s.data_rate, 64, s.refresh);
  if (s.refi) {
    c.model.refi = s.refi;
  }
  if (s.rfc) {
    c.model.rfc = s.rfc;
  }
  c.model.read_queue = s.rq;
  c.model.write_queue = s.wq;
  c.model.wr_high = s.wr_high;
  c.model.wr_low = s.wr_low;
  c.core_clock = s.core_clock;
  c.data_rate = s.data_rate;
  c.latency = s.latency;
  c.queue = s.queue;
  c.read_slots = FOLDSIM_MEM_READ_SLOTS;
  c.write_slots = 16;
  return c;
}

// ---- HBM: an AXI4 slave with random ready and latency ----
struct Hbm {
  std::map<uint64_t, Line> mem;
  double ready_p = 0.7;
  int lat_lo = 1, lat_hi = 40;
  struct Pending {
    uint64_t at;
    Line data;
    uint64_t addr;
  };
  std::deque<Pending> r;
  std::deque<uint64_t> b;
  std::deque<uint64_t> aw;
  std::deque<std::pair<Line, uint64_t>> w;
  std::set<uint64_t> ar_seen;
  uint64_t n_ar = 0, n_aw = 0, n_w = 0, n_r = 0, n_b = 0;
  bool arready = false, awready = false, wready = false;
  bool ar_held = false, aw_held = false, w_held = false;
  uint64_t ar_a = 0, aw_a = 0;
  Line w_d{};

  size_t outstanding() const { return r.size() + b.size() + aw.size() + w.size(); }

  uint64_t when(uint64_t last, int extra = 0) {
    int lat = rand_int(lat_lo, lat_hi) + (extra > 0 ? rand_int(0, extra) : 0);
    if (g_tail > 0 && chance(g_tail)) {
      lat = rand_int(100, g_tailmax);
    }
    return std::max(last, host_cycle + uint64_t(lat));
  }

  uint64_t ar_stall_until = 0;
  void drive() {
    if (g_arstall > 0 && host_cycle >= ar_stall_until && chance(1.0 / 64)) {
      ar_stall_until = host_cycle + uint64_t(rand_int(1, g_arstall));
    }
    arready = host_cycle >= ar_stall_until && chance(ready_p);
    awready = chance(ready_p);
    wready = chance(ready_p);
    dut->m_arready = arready;
    dut->m_awready = awready;
    dut->m_wready = wready;
    dut->m_rvalid = !r.empty() && r.front().at <= host_cycle;
    // +rdepart: the block as the read leaves, not as it arrived.
    Line rd = r.empty() ? Line{} : r.front().data;
    if (g_rdepart && !r.empty()) {
      const auto it = mem.find(r.front().addr);
      rd = (it != mem.end()) ? it->second : Line{};
    }
    for (int i = 0; i < kWords; ++i) {
      dut->m_rdata[i] = rd[i];
    }
    dut->m_bvalid = !b.empty() && b.front() <= host_cycle;
  }

  Line wdata() const {
    Line l;
    for (int i = 0; i < kWords; ++i) {
      l[i] = dut->m_wdata[i];
    }
    return l;
  }

  void sample() {
    if (ar_held) {
      CHECK(dut->m_arvalid && dut->m_araddr == ar_a, "HBM: AR withdrawn or changed");
    }
    if (aw_held) {
      CHECK(dut->m_awvalid && dut->m_awaddr == aw_a, "HBM: AW withdrawn or changed");
    }
    if (w_held) {
      CHECK(dut->m_wvalid && wdata() == w_d, "HBM: W withdrawn or changed");
    }
    if (dut->m_arvalid) {
      CHECK(dut->m_arlen == 0, "HBM: AR burst");
    }
    if (dut->m_awvalid) {
      CHECK(dut->m_awlen == 0, "HBM: AW burst");
    }
    if (dut->m_wvalid) {
      CHECK(dut->m_wlast, "HBM: W without WLAST");
    }
    CHECK(dut->m_rready && dut->m_bready, "HBM: R or B not ready");

    const bool ar_hs = dut->m_arvalid && arready;
    const bool aw_hs = dut->m_awvalid && awready;
    const bool w_hs = dut->m_wvalid && wready;
    ar_held = dut->m_arvalid && !arready;
    aw_held = dut->m_awvalid && !awready;
    w_held = dut->m_wvalid && !wready;
    ar_a = dut->m_araddr;
    aw_a = dut->m_awaddr;
    w_d = wdata();

    if (dut->m_rvalid) {
      r.pop_front();
      ++n_r;
    }
    if (dut->m_bvalid) {
      b.pop_front();
      ++n_b;
    }
    if (ar_hs) {
      ++n_ar;
      const uint64_t a = dut->m_araddr;
      ar_seen.insert(a);
      auto it = mem.find(a);
      r.push_back({when(r.empty() ? 0 : r.back().at), it != mem.end() ? it->second : Line{}, a});
    }
    if (aw_hs) {
      ++n_aw;
      aw.push_back(dut->m_awaddr);
    }
    if (w_hs) {
      ++n_w;
      w.push_back({wdata(), dut->m_wstrb});
    }
    while (!aw.empty() && !w.empty()) {
      Line &m = mem[aw.front()];
      const Line &d = w.front().first;
      const uint64_t strb = w.front().second;
      for (int i = 0; i < kWords; ++i) {
        for (int k = 0; k < 4; ++k) {
          if ((strb >> (4 * i + k)) & 1) {
            m[i] = (m[i] & ~(0xffu << (8 * k))) | (d[i] & (0xffu << (8 * k)));
          }
        }
      }
      aw.pop_front();
      w.pop_front();
      b.push_back(when(b.empty() ? 0 : b.back(), g_blat));
    }
  }
};

Hbm hbm;

int max_reads_() { return g_reads > 0 ? g_reads : (setup ? setup->reads : 16); }

// ---- The target: an AXI4 master issuing single-beat reads and writes ----
// Like Vortex's AXI adapter, it has no two reads with one id outstanding.
struct Op {
  uint64_t addr;
  int id;
  Line data;
};

struct Master {
  bool generate = false;
  bool reset = false;
  bool offer_magic = false;
  int burst = 0; // 0 none, 1 AR, 2 AW, 3 a W without WLAST
  bool rready = true, bready = true;

  bool ar_v = false, aw_v = false, w_v = false;
  Op ar{}, aw{}, w{};
  int ar_len = 0, aw_len = 0;
  bool w_last = true;

  std::deque<Op> ar_q, aw_q, w_q;
  struct ReadExp {
    Op op;
    bool known;
    uint64_t fired;
  };
  std::map<int, ReadExp> reads; // fired, awaiting R, by id
  std::deque<Op> aw_only, w_only;
  struct WriteExp {
    Op op;
    uint64_t formed;
  };
  std::deque<WriteExp> writes;

  std::map<uint64_t, Line> known;
  std::set<uint64_t> unknown;
  std::map<uint64_t, int> busy;
  std::set<uint64_t> pending_writes;
  std::set<int> free_rids;
  uint32_t version = 1;
  int next_wid = 0;
  uint64_t stream = 0;
  uint64_t n_r = 0, n_b = 0, stale = 0;
  size_t max_reads = 0;
  // Reads made of a block whose acknowledged write HBM does not hold yet.
  uint64_t early_reads = 0;

  Master() { this->clear_ids(); }

  void clear_ids() {
    free_rids.clear();
    for (int i = 0; i < std::min(max_reads_(), 1 << kIdW); ++i) {
      free_rids.insert(i);
    }
  }

  bool idle() const {
    return ar_q.empty() && aw_q.empty() && w_q.empty() && reads.empty() && aw_only.empty() && w_only.empty() && writes.empty() && !ar_v && !aw_v && !w_v;
  }

  uint64_t pick_addr() {
    switch (setup->traffic) {
    case Traffic::Small:
      return uint64_t(rand_int(0, 63)) * 64;
    case Traffic::Random:
      return uint64_t(rand_int(0, (1 << 20) - 1)) * 64;
    case Traffic::Rows:
      return uint64_t(rand_int(0, 63)) * 32768 + uint64_t(rand_int(0, 3)) * 64;
    case Traffic::Stream: {
      uint64_t s = uint64_t(rand_int(0, 3));
      return (s << 22) + ((stream++ & 0xfff) * 64);
    }
    case Traffic::OneBank: {
      // A random row, and the block of it the bank model maps to bank 5.
      for (;;) {
        uint64_t a = uint64_t(rand_int(0, 255)) * 32768 + uint64_t(rand_int(0, 511)) * 64;
        uint32_t bank, row;
        golden_bank->model().decode(a, &bank, &row);
        if (bank == 5) {
          return a;
        }
      }
    }
    }
    return 0;
  }

  void make_requests() {
    if (!generate || reset) {
      return;
    }
    if (ar_q.size() + reads.size() < size_t(max_reads_()) && !free_rids.empty() && chance(setup->p_read)) {
      const uint64_t a = this->pick_addr();
      if (!pending_writes.count(a)) {
        ++busy[a];
        const int id = *free_rids.begin();
        free_rids.erase(free_rids.begin());
        ar_q.push_back({a, id, {}});
      }
    }
    if (aw_q.size() + writes.size() < 24 && chance(setup->p_write)) {
      const uint64_t a = this->pick_addr();
      if (busy[a] == 0 || (g_war > 0 && !pending_writes.count(a) && chance(g_war))) {
        ++busy[a];
        Op op{a, next_wid++ & 15, make_line(a, version++)};
        aw_q.push_back(op);
        w_q.push_back(op);
        pending_writes.insert(a);
      }
    }
  }

  void offer() {
    rready = chance(setup->p_ready);
    bready = chance(setup->p_ready);
    if (reset) {
      ar_v = offer_magic;
      ar = {kMagic, 0, {}};
      ar_len = 0;
      aw_v = w_v = false;
      return;
    }
    if (burst == 1 && !ar_v) {
      ar_v = true;
      ar = {kBurstAddr, 1, {}};
      ar_len = 3;
    } else if (burst == 2 && !aw_v) {
      aw_v = true;
      aw = {kBurstAddr, 2, {}};
      aw_len = 1;
    } else if (burst == 3 && !w_v) {
      w_v = true;
      w = {kBurstAddr, 3, make_line(kBurstAddr, 0)};
      w_last = false;
    }
    if (!ar_v && !ar_q.empty() && chance(0.8)) {
      ar_v = true;
      ar = ar_q.front();
      ar_len = 0;
      ar_q.pop_front();
    }
    if (!aw_v && !aw_q.empty() && chance(0.6)) {
      aw_v = true;
      aw = aw_q.front();
      aw_len = 0;
      aw_q.pop_front();
    }
    if (!w_v && !w_q.empty() && chance(0.6)) {
      w_v = true;
      w = w_q.front();
      w_last = true;
      w_q.pop_front();
    }
  }

  void read_done(uint64_t a) {
    if (--busy[a] == 0) {
      busy.erase(a);
    }
  }

  void cycle(bool arready, bool awready, bool wready, bool rvalid, const Line &rdata, int rid,
             bool bvalid, int bid) {
    if (reset) {
      for (auto &kv : reads) {
        read_done(kv.second.op.addr);
      }
      for (auto *q : {&aw_only, &w_only}) {
        for (auto &op : *q) {
          unknown.insert(op.addr);
        }
      }
      for (auto &wr : writes) {
        unknown.insert(wr.op.addr);
      }
      for (auto &op : ar_q) {
        read_done(op.addr);
      }
      for (auto &op : aw_q) {
        unknown.insert(op.addr);
      }
      for (auto &op : w_q) {
        unknown.insert(op.addr);
      }
      if (aw_v) {
        unknown.insert(aw.addr);
      }
      if (w_v) {
        unknown.insert(w.addr);
      }
      if (ar_v && ar.addr != kMagic) {
        read_done(ar.addr);
      }
      reads.clear();
      aw_only.clear();
      w_only.clear();
      writes.clear();
      ar_q.clear();
      aw_q.clear();
      w_q.clear();
      ar_v = aw_v = w_v = false;
      busy.clear();
      pending_writes.clear();
      this->clear_ids();
      return;
    }
    if (rvalid && rready) {
      ++n_r;
      auto it = reads.find(rid);
      if (it == reads.end()) {
        ++stale;
        CHECK(false, "R id %d with no read outstanding", rid);
      } else {
        const ReadExp e = it->second;
        reads.erase(it);
        free_rids.insert(rid);
        if (e.known) {
          CHECK(rdata == e.op.data, "R data wrong at 0x%lx", (unsigned long)e.op.addr);
        }
        read_done(e.op.addr);
      }
    }
    if (bvalid && bready) {
      ++n_b;
      if (writes.empty()) {
        ++stale;
        CHECK(false, "B with no write outstanding");
      } else {
        const WriteExp e = writes.front();
        writes.pop_front();
        CHECK(bid == e.op.id, "B id %d, expected %d", bid, e.op.id);
        known[e.op.addr] = e.op.data;
        unknown.erase(e.op.addr);
        pending_writes.erase(e.op.addr);
        read_done(e.op.addr);
      }
    }
    // +war: a read fired from the write's AW on, until its B, may see the write
    // or not (a read and a write of one cycle are not ordered): not checked.
    if (g_war > 0 && aw_v && awready && aw_len == 0) {
      unknown.insert(aw.addr);
    }
    if (ar_v && arready) {
      ar_v = false;
      if (ar_len == 0) {
        const auto it = known.find(ar.addr);
        const bool k = !unknown.count(ar.addr);
        ReadExp e{ar, k, tcycle};
        e.op.data = (it != known.end()) ? it->second : Line{};
        if (k && it != known.end()) {
          const auto m = hbm.mem.find(kBase + ar.addr);
          if (m == hbm.mem.end() || m->second != it->second) {
            ++early_reads;
          }
        }
        reads[ar.id] = e;
        max_reads = std::max(max_reads, reads.size());
      } else {
        burst = 0;
      }
    }
    const bool aw_fire = aw_v && awready;
    const bool w_fire = w_v && wready;
    if (aw_fire) {
      aw_v = false;
      if (aw_len == 0) {
        aw_only.push_back(aw);
      } else {
        burst = 0;
      }
    }
    if (w_fire) {
      w_v = false;
      if (w_last) {
        w_only.push_back(w);
      } else {
        burst = 0;
      }
    }
    while (!aw_only.empty() && !w_only.empty()) {
      writes.push_back({aw_only.front(), tcycle});
      aw_only.pop_front();
      w_only.pop_front();
    }
  }
};

Master master;

// ---- The token channels ----
enum { I_AWVALID,
       I_AWADDR,
       I_AWID,
       I_AWLEN,
       I_WVALID,
       I_WDATA,
       I_WSTRB,
       I_WLAST,
       I_ARVALID,
       I_ARADDR,
       I_ARID,
       I_ARLEN,
       I_RREADY,
       I_BREADY,
       I_TRESET,
       NUM_IN };
enum { O_AWREADY,
       O_WREADY,
       O_ARREADY,
       O_RVALID,
       O_RDATA,
       O_RLAST,
       O_RID,
       O_RRESP,
       O_BVALID,
       O_BRESP,
       O_BID,
       NUM_OUT };

bool taken[NUM_IN], got[NUM_OUT];
uint64_t in_at[NUM_IN], out_at[NUM_OUT];
// R's readies on their way to the endpoint (+rrlag): value, the host cycle it arrives.
std::deque<std::pair<bool, uint64_t>> rr_q;
uint64_t rr_last = 0;
bool rr_lagged() { return FOLDSIM_MEM_SPEC != 0 && g_rrlag > 0; }
bool o_awready, o_wready, o_arready, o_rvalid, o_bvalid;
int o_rid, o_bid;
Line o_rdata;
bool after_reset = false;
bool prev_fire = false, prev_fire2 = false;
uint64_t reset_cycles_done = 0, drained_at_reset = 0, compared = 0;
uint64_t total_early_reads = 0;

void drive_tokens() {
  const Master &m = master;
#define IN(ch, name, value)                                  \
  dut->name##_valid = !taken[ch] && host_cycle >= in_at[ch]; \
  dut->name##_bits = (value)
  IN(I_AWVALID, awvalid, m.aw_v);
  IN(I_AWADDR, awaddr, m.aw.addr);
  IN(I_AWID, awid, m.aw.id);
  IN(I_AWLEN, awlen, m.aw_len);
  IN(I_WVALID, wvalid, m.w_v);
  dut->wdata_valid = !taken[I_WDATA] && host_cycle >= in_at[I_WDATA];
  for (int i = 0; i < kWords; ++i) {
    dut->wdata_bits[i] = m.w.data[i];
  }
  IN(I_WSTRB, wstrb, ~0ull);
  IN(I_WLAST, wlast, m.w_last);
  IN(I_ARVALID, arvalid, m.ar_v);
  IN(I_ARADDR, araddr, m.ar.addr);
  IN(I_ARID, arid, m.ar.id);
  IN(I_ARLEN, arlen, m.ar_len);
  if (rr_lagged()) {
    dut->rready_valid = !rr_q.empty() && rr_q.front().second <= host_cycle;
    dut->rready_bits = !rr_q.empty() && rr_q.front().first;
  } else {
    IN(I_RREADY, rready, m.rready);
  }
  IN(I_BREADY, bready, m.bready);
  IN(I_TRESET, treset, m.reset);
#undef IN
#define OUT(ch, name) dut->name##_ready = !got[ch] && host_cycle >= out_at[ch]
  OUT(O_AWREADY, awready);
  OUT(O_WREADY, wready);
  OUT(O_ARREADY, arready);
  OUT(O_RVALID, rvalid);
  OUT(O_RDATA, rdata);
  OUT(O_RLAST, rlast);
  OUT(O_RID, rid);
  OUT(O_RRESP, rresp);
  OUT(O_BVALID, bvalid);
  OUT(O_BRESP, bresp);
  OUT(O_BID, bid);
#undef OUT
}

void sample_tokens(bool in_take[NUM_IN], bool out_take[NUM_OUT]) {
#define IN(ch, name) in_take[ch] = dut->name##_valid && dut->name##_ready
  IN(I_AWVALID, awvalid);
  IN(I_AWADDR, awaddr);
  IN(I_AWID, awid);
  IN(I_AWLEN, awlen);
  IN(I_WVALID, wvalid);
  IN(I_WDATA, wdata);
  IN(I_WSTRB, wstrb);
  IN(I_WLAST, wlast);
  IN(I_ARVALID, arvalid);
  IN(I_ARADDR, araddr);
  IN(I_ARID, arid);
  IN(I_ARLEN, arlen);
  IN(I_RREADY, rready);
  IN(I_BREADY, bready);
  IN(I_TRESET, treset);
#undef IN
#define OUT(ch, name) out_take[ch] = dut->name##_valid && dut->name##_ready
  OUT(O_AWREADY, awready);
  OUT(O_WREADY, wready);
  OUT(O_ARREADY, arready);
  OUT(O_RVALID, rvalid);
  OUT(O_RDATA, rdata);
  OUT(O_RLAST, rlast);
  OUT(O_RID, rid);
  OUT(O_RRESP, rresp);
  OUT(O_BVALID, bvalid);
  OUT(O_BRESP, bresp);
  OUT(O_BID, bid);
#undef OUT
  const int sel = FOLDSIM_MEM_SPEC
                      ? (prev_fire ? 1 : 0) + ((FOLDSIM_MEM_SPEC == 2 && prev_fire2) ? 2 : 0)
                      : 0;
  const int wsel = (FOLDSIM_MEM_SPEC == 2) ? sel : 0;
  if (out_take[O_AWREADY]) {
    o_awready = (dut->awready_bits >> wsel) & 1;
  }
  if (out_take[O_WREADY]) {
    o_wready = (dut->wready_bits >> wsel) & 1;
  }
  if (out_take[O_ARREADY]) {
    o_arready = (dut->arready_bits >> sel) & 1;
  }
  if (out_take[O_RVALID]) {
    o_rvalid = (dut->rvalid_bits >> sel) & 1;
  }
  if (out_take[O_RDATA]) {
    for (int i = 0; i < kWords; ++i) {
      o_rdata[i] = dut->rdata_bits[sel * kWords + i];
    }
  }
  if (out_take[O_RID]) {
    o_rid = (dut->rid_bits >> (sel * kIdW)) & ((1 << kIdW) - 1);
  }
  if (out_take[O_BVALID]) {
    o_bvalid = dut->bvalid_bits;
  }
  if (out_take[O_BID]) {
    o_bid = dut->bid_bits;
  }
  if (out_take[O_RLAST]) {
    CHECK((dut->rlast_bits >> sel) & 1, "RLAST low");
  }
  if (out_take[O_RRESP]) {
    CHECK(((dut->rresp_bits >> (2 * sel)) & 3) == 0, "RRESP not OKAY");
  }
  if (out_take[O_BRESP]) {
    CHECK(dut->bresp_bits == 0, "BRESP not OKAY");
  }
}

#ifdef FOLDSIM_MEM_COVER
// Coverage (a --public-flat-rw build): late ARs, and those with every slot held; host cycles stalled.
uint64_t cov_res_take = 0, cov_res_full = 0, cov_stall = 0, cov_take = 0, cov_aroom = 0, cov_froom = 0, cov_noroom = 0;
#endif

#if VM_TRACE
// A --trace build: FOLDSIM_MEM_VCD=<file> dumps the first FOLDSIM_MEM_VCD_CYCLES (20000) host cycles of a setup.
VerilatedVcdC *vcd = nullptr;
uint64_t vcd_cycles = 0;
void vcd_dump(int half) {
  if (vcd != nullptr && host_cycle < vcd_cycles) {
    vcd->dump(2 * host_cycle + uint64_t(half));
  }
}
#else
void vcd_dump(int) {}
#endif

void host_step() {
  drive_tokens();
  hbm.drive();
  dut->clk = 0;
  dut->eval();
  vcd_dump(0);
#ifdef FOLDSIM_MEM_COVER
  {
    auto *r = dut->rootp;
    if (r->foldsim_mem__DOT__bank_model__DOT__res_take) {
      ++cov_res_take;
      if (r->foldsim_mem__DOT__bank_model__DOT__slots_used >= FOLDSIM_MEM_READ_SLOTS - 1) {
        ++cov_res_full;
      }
    }
    cov_stall += dut->stall;
    cov_take += dut->m_arvalid && dut->m_arready;
    cov_aroom += r->foldsim_mem__DOT__bank_model__DOT__a_wait_room;
    cov_froom += r->foldsim_mem__DOT__bank_model__DOT__f_wait_room;
    cov_noroom += (r->foldsim_mem__DOT__bank_model__DOT__iq_count != 0) && !r->foldsim_mem__DOT__bank_model__DOT__ih_room;
  }
#endif
  bool in_take[NUM_IN], out_take[NUM_OUT];
  sample_tokens(in_take, out_take);
  bool any_out = false;
  for (int j = 0; j < NUM_OUT; ++j) {
    any_out |= out_take[j];
  }
  if (after_reset && any_out) {
    after_reset = false;
    ++reset_cycles_done;
    CHECK(hbm.outstanding() == 0, "reset cycle finished with %zu HBM transactions open",
          hbm.outstanding());
    CHECK(!dut->m_arvalid && !dut->m_awvalid && !dut->m_wvalid,
          "reset cycle finished with requests offered to HBM");
  }
  hbm.sample();
#ifndef FOLDSIM_MEM_GATE
  const bool stall_before = dut->stall, error_before = dut->error;
#endif
  dut->clk = 1;
  dut->eval();
  vcd_dump(1);
#ifndef FOLDSIM_MEM_GATE
  // The stall-reason word holds the host cycle before.
  CHECK(((dut->dbg >> 7) & 1) == stall_before, "dbg stall bit %u, stall was %d", (dut->dbg >> 7) & 1, stall_before);
  CHECK((dut->dbg >> 31) == error_before, "dbg error bit %u, error was %d", dut->dbg >> 31, error_before);
#endif
  ++host_cycle;
  if (rr_lagged() && in_take[I_RREADY]) {
    rr_q.pop_front();
  }
  for (int i = 0; i < NUM_IN; ++i) {
    taken[i] |= in_take[i];
  }
  for (int j = 0; j < NUM_OUT; ++j) {
    got[j] |= out_take[j];
  }
}

// The cycle's outputs against the C++ model's; then the model takes the
// cycle's requests.
void golden_cycle() {
  const Master &m = master;
  auto &g = *golden_bank;
  if (m.reset) {
    g.reset();
    return;
  }
  ++compared;
  CHECK(o_arready == g.ar_ready(), "ARREADY %d, model %d", o_arready, g.ar_ready());
  CHECK(o_awready == g.aw_ready(), "AWREADY %d, model %d", o_awready, g.aw_ready());
  CHECK(o_wready == g.w_ready(), "WREADY %d, model %d", o_wready, g.w_ready());
  CHECK(o_rvalid == g.r_valid(), "RVALID %d, model %d", o_rvalid, g.r_valid());
  if (o_rvalid && g.r_valid()) {
    CHECK(uint32_t(o_rid) == g.r_id(), "RID %d, model %u", o_rid, g.r_id());
  }
  CHECK(o_bvalid == g.b_valid(), "BVALID %d, model %d", o_bvalid, g.b_valid());
  if (o_bvalid && g.b_valid()) {
    CHECK(uint32_t(o_bid) == g.b_id(), "BID %d, model %u", o_bid, g.b_id());
  }
  DramBankAxi::Inputs in;
  in.ar_valid = m.ar_v;
  in.ar_id = m.ar.id;
  in.ar_addr = channel_addr(m.ar.addr);
  in.ar_len = m.ar_len;
  in.aw_valid = m.aw_v;
  in.aw_id = m.aw.id;
  in.aw_addr = channel_addr(m.aw.addr);
  in.aw_len = m.aw_len;
  in.w_valid = m.w_v;
  in.w_last = m.w_last;
  in.r_ready = m.rready;
  in.b_ready = m.bready;
  g.step(in);
}

void run(uint64_t n) {
  for (uint64_t k = 0; k < n; ++k) {
    master.make_requests();
    master.offer();
    if (rr_lagged()) {
      rr_last = std::max(rr_last, host_cycle + uint64_t(g_tokmin + rand_int(0, g_rrlag)));
      rr_q.push_back({master.rready, rr_last});
    }
    if (master.reset && hbm.outstanding() != 0) {
      ++drained_at_reset;
    }
    for (int i = 0; i < NUM_IN; ++i) {
      taken[i] = false;
      in_at[i] = host_cycle + uint64_t(g_tokmin + (g_tokdelay ? rand_int(0, g_tokdelay) : 0));
    }
    for (int j = 0; j < NUM_OUT; ++j) {
      got[j] = false;
      out_at[j] = host_cycle + uint64_t(g_tokmin + (g_tokdelay ? rand_int(0, g_tokdelay) : 0));
    }
    // A lagged R ready is not this cycle's to give: the endpoint waits for the one it needs.
    if (rr_lagged()) {
      taken[I_RREADY] = true;
    }
    uint64_t spins = 0;
    for (;;) {
      bool all = true;
      for (int i = 0; i < NUM_IN; ++i) {
        all &= taken[i];
      }
      for (int j = 0; j < NUM_OUT; ++j) {
        all &= got[j];
      }
      if (all) {
        break;
      }
      host_step();
      if (++spins > 200000) {
        printf("FAIL %s: target cycle %lu never completes\n", setup->name, (unsigned long)tcycle);
#if VM_TRACE
        if (vcd != nullptr) {
          vcd->close();
        }
#endif
        exit(1);
      }
    }
    if (master.reset) {
      after_reset = true;
    }
    golden_cycle();
    const bool fire = o_rvalid && master.rready;
    master.cycle(o_arready, o_awready, o_wready, o_rvalid, o_rdata, o_rid, o_bvalid, o_bid);
    prev_fire2 = prev_fire;
    prev_fire = fire;
    ++tcycle;
  }
}

void reset_cycles(int n, bool magic) {
  master.reset = true;
  master.offer_magic = magic;
  run(n);
  master.reset = false;
  master.offer_magic = false;
}

void drain() {
  master.generate = false;
  for (int i = 0; i < 100000 && !master.idle(); ++i) {
    run(1);
  }
  CHECK(master.idle(), "the target's transactions never complete");
  // A write acknowledged to the target may still be on its way to HBM.
  for (int i = 0; i < 100000 && !(dut->idle && hbm.outstanding() == 0); ++i) {
    run(1);
  }
  run(4);
}

void burst_case(int kind, const char *what) {
  drain();
  const uint64_t ar = hbm.n_ar, aw = hbm.n_aw, w = hbm.n_w;
  master.burst = kind;
  for (int i = 0; i < 64 && master.burst != 0; ++i) {
    run(1);
  }
  CHECK(master.burst == 0, "%s: never taken", what);
  run(2);
  CHECK(dut->error, "%s: no error", what);
  CHECK(!o_arready && !o_awready && !o_wready, "%s: still ready after the error", what);
  master.generate = true;
  run(50);
  master.generate = false;
  CHECK(hbm.n_ar == ar && hbm.n_aw == aw && hbm.n_w == w, "%s: reached HBM", what);
  CHECK(dut->error, "%s: error cleared without a reset", what);
  reset_cycles(3, false);
  CHECK(!dut->error, "%s: reset left the error", what);
  master.generate = true;
  run(800);
}

void configure() {
  const Setup &s = *setup;
  dut->base = kBase;
  const auto cfg = bank_config(s);
  const auto &t = cfg.model.t;
  const auto &g = cfg.model.geom;
  dut->cfg_data_rate = s.data_rate;
  dut->cfg_core_clock = s.core_clock;
  dut->cfg_latency = s.latency;
  dut->cfg_queue = s.queue;
  dut->cfg_rq = s.rq;
  dut->cfg_wq = s.wq;
  dut->cfg_wr_high = s.wr_high;
  dut->cfg_wr_low = s.wr_low;
  dut->cfg_geom = g.log2_pcs | (g.log2_bgs << 2) | (g.log2_banks << 4) | (g.log2_row_bursts << 6) | (g.log2_visit << 10) | (uint32_t(g.two_clock_act) << 12);
  dut->cfg_refresh = (cfg.model.refresh != DramBankModel::Refresh::Off) | (uint32_t(cfg.model.refresh == DramBankModel::Refresh::AllBank) << 1);
  dut->cfg_refi = cfg.model.refi;
  dut->cfg_rfc = cfg.model.rfc;
  const uint32_t v[18] = {t.BL, t.CCDS, t.CCDL, t.CL, t.CWL, t.RCDRD, t.RCDWR, t.RP, t.RAS, t.RC,
                          t.RTP, t.WR, t.RRDS, t.RRDL, t.FAW, t.WTRS, t.WTRL, g.rtw_extra};
  for (int w = 0; w < 7; ++w) {
    dut->cfg_t[w] = 0;
  }
  for (int i = 0; i < 18; ++i) {
    for (int b = 0; b < 12; ++b) {
      if ((v[i] >> b) & 1) {
        dut->cfg_t[(i * 12 + b) / 32] |= 1u << ((i * 12 + b) % 32);
      }
    }
  }
  golden_bank = std::make_unique<DramBankAxi>(cfg);
}

int run_setup(const Setup &s) {
  setup = &s;
  rng.seed(g_seed);
  host_cycle = tcycle = 0;
  prev_fire = prev_fire2 = false;
  reset_cycles_done = drained_at_reset = compared = 0;
  hbm = Hbm();
  hbm.lat_lo = g_hbm_lo;
  hbm.lat_hi = g_hbm_hi ? g_hbm_hi : s.hbm_lat;
  hbm.ready_p = g_ready;
  master = Master();
  for (int i = 0; i < NUM_IN; ++i) {
    taken[i] = false;
    in_at[i] = 0;
  }
  for (int j = 0; j < NUM_OUT; ++j) {
    got[j] = false;
    out_at[j] = 0;
  }
  rr_q.clear();
  rr_last = 0;
  after_reset = false;
  const int failures_before = failures;

  dut = new Vfoldsim_mem();
#if VM_TRACE
  if (const char *path = getenv("FOLDSIM_MEM_VCD")) {
    Verilated::traceEverOn(true);
    vcd = new VerilatedVcdC();
    dut->trace(vcd, 99);
    vcd->open(path);
    const char *n = getenv("FOLDSIM_MEM_VCD_CYCLES");
    vcd_cycles = n ? std::strtoull(n, nullptr, 0) : 20000;
  }
#endif
  configure();
  dut->reset = 1;
  for (int i = 0; i < 8; ++i) {
    hbm.drive();
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
  }
  dut->reset = 0;

  reset_cycles(4, true);
  run(uint64_t(g_idle));
  master.generate = true;
  run(s.cycles);

  // Resets with HBM slow and busy, at random points.
  for (int k = 0; k < 8; ++k) {
    hbm.lat_lo = 100;
    hbm.lat_hi = 400;
    hbm.ready_p = 0.3;
    run(rand_int(50, 300));
    // Few read slots can leave HBM idle at the random point; reset once it is not.
    for (int t = 0; t < 2000 && hbm.outstanding() == 0; ++t) {
      run(1);
    }
    hbm.lat_lo = g_hbm_lo;
    hbm.lat_hi = g_hbm_hi ? g_hbm_hi : s.hbm_lat;
    hbm.ready_p = g_ready;
    reset_cycles(rand_int(1, 4), true);
    master.generate = false;
    run(uint64_t(g_idle));
    master.generate = true;
    run(s.cycles / 2);
  }

  burst_case(1, "AR burst");
  burst_case(2, "AW burst");
  burst_case(3, "W without WLAST");

  drain();
  CHECK(hbm.n_aw == hbm.n_w, "HBM took %lu AWs and %lu Ws", (unsigned long)hbm.n_aw,
        (unsigned long)hbm.n_w);
  CHECK(hbm.outstanding() == 0, "HBM left with %zu transactions", hbm.outstanding());
  CHECK(!hbm.ar_seen.count(kBase + kMagic), "a request made in reset reached HBM");
  CHECK(!hbm.ar_seen.count(kBase + kBurstAddr), "a burst reached HBM");
  CHECK(dut->idle, "endpoint not idle at the end");
#ifndef FOLDSIM_MEM_GATE
  // Idle: no R candidate, so R's data is in for all; no write or reset waits for memory.
  CHECK(((dut->dbg >> 8) & 0xf) == 0 && (dut->dbg & 1) && ((dut->dbg >> 4) & 0x3) == 0, "dbg 0x%08x at idle",
        dut->dbg);
#endif
  // The device-memory telemetry counts what HBM saw, and reads nothing in flight once idle.
  const uint64_t tel[5] = {hbm.n_ar, hbm.n_r, hbm.n_aw, hbm.n_w, hbm.n_b};
  const char *tel_name[5] = {"AR", "R", "AW", "W", "B"};
  for (int i = 0; i < 5; ++i) {
    CHECK(dut->axi_stats[i] == uint32_t(tel[i]), "telemetry %s %u, HBM saw %lu", tel_name[i],
          dut->axi_stats[i], (unsigned long)tel[i]);
  }
  CHECK(dut->axi_stats[6] == 0, "telemetry: R offered and not taken %u times", dut->axi_stats[6]);
  CHECK(dut->axi_stats[7] == 0, "telemetry occupancy 0x%08x at idle", dut->axi_stats[7]);
  CHECK(master.stale == 0, "%lu stale responses", (unsigned long)master.stale);
  // One bank's conflicts leave too little in flight for every reset to meet.
  if (s.traffic != Traffic::OneBank) {
    CHECK(drained_at_reset >= 4, "only %lu resets found HBM busy", (unsigned long)drained_at_reset);
  }

  total_early_reads += master.early_reads;
#ifdef FOLDSIM_MEM_COVER
  printf("cover %s: late ARs %lu (%lu with the slots full), stalled host cycles %lu, ARs to HBM %lu; room waits clock %lu "
         "fast %lu, ingress head without room %lu\n",
         s.name,
         (unsigned long)cov_res_take, (unsigned long)cov_res_full, (unsigned long)cov_stall, (unsigned long)cov_take,
         (unsigned long)cov_aroom, (unsigned long)cov_froom, (unsigned long)cov_noroom);
  cov_res_take = cov_res_full = cov_stall = cov_take = cov_aroom = cov_froom = cov_noroom = 0;
#endif
  const auto &st = golden_bank->model().stats();
  printf("%-12s target cycles %lu, host cycles %lu, %lu compared; %lu reads (%lu ahead of HBM's "
         "write), %lu writes; "
         "%lu reset cycles, %lu with HBM busy; model since last reset: %lu reads, %lu writes, "
         "%lu hits, %lu misses, %lu conflicts, %lu refreshes, %lu deferred; at most %zu reads in flight, "
         "%lu cycles every slot held: %s\n",
         s.name, (unsigned long)tcycle, (unsigned long)host_cycle, (unsigned long)compared,
         (unsigned long)master.n_r, (unsigned long)master.early_reads, (unsigned long)master.n_b,
         (unsigned long)reset_cycles_done,
         (unsigned long)drained_at_reset, (unsigned long)st.reads, (unsigned long)st.writes,
         (unsigned long)st.hits, (unsigned long)st.misses, (unsigned long)st.conflicts,
         (unsigned long)st.refreshes, (unsigned long)st.deferred, master.max_reads,
         (unsigned long)(uint64_t(dut->stats[14]) | (uint64_t(dut->stats[15]) << 32)),
         failures == failures_before ? "ok" : "FAILED");
#if VM_TRACE
  if (vcd != nullptr) {
    vcd->close();
    delete vcd;
    vcd = nullptr;
  }
#endif
  delete dut;
  dut = nullptr;
  return failures - failures_before;
}

} // namespace

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  const char *only = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (argv[i][0] != '+') {
      only = argv[i];
      continue;
    }
    std::string a = argv[i];
    auto val = [&](const char *k) -> const char * {
      const size_t n = std::strlen(k);
      return a.compare(0, n, k) == 0 ? a.c_str() + n : nullptr;
    };
    if (const char *v = val("+seed=")) {
      g_seed = uint32_t(std::strtoul(v, nullptr, 0));
    }
    if (const char *v = val("+tail=")) {
      g_tail = std::atof(v);
    }
    if (const char *v = val("+tailmax=")) {
      g_tailmax = std::atoi(v);
    }
    if (const char *v = val("+blat=")) {
      g_blat = std::atoi(v);
    }
    if (const char *v = val("+ready=")) {
      g_ready = std::atof(v);
    }
    if (const char *v = val("+reads=")) {
      g_reads = std::atoi(v);
    }
    if (const char *v = val("+hbmlo=")) {
      g_hbm_lo = std::atoi(v);
    }
    if (const char *v = val("+hbmhi=")) {
      g_hbm_hi = std::atoi(v);
    }
    if (const char *v = val("+rrlag=")) {
      g_rrlag = std::atoi(v);
    }
    if (const char *v = val("+tokdelay=")) {
      g_tokdelay = std::atoi(v);
    }
    if (const char *v = val("+idle=")) {
      g_idle = std::atoi(v);
    }
    if (const char *v = val("+tokmin=")) {
      g_tokmin = std::atoi(v);
    }
    if (const char *v = val("+arstall=")) {
      g_arstall = std::atoi(v);
    }
    if (const char *v = val("+war=")) {
      g_war = std::atof(v);
    }
    if (a == "+rdepart") {
      g_rdepart = true;
    }
  }
  for (const auto &s : kSetups) {
    if (only && std::strcmp(only, s.name)) {
      continue;
    }
    run_setup(s);
  }
  // Writes are acknowledged by the model, ahead of HBM: some reads must have
  // met a block HBM did not hold yet.
  if (!only) {
    CHECK(total_early_reads != 0, "no read was made ahead of HBM's write");
  }
  if (failures != 0) {
    printf("FAILED: %d check(s)\n", failures);
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
