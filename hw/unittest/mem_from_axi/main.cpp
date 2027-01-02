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

// The properties under test, for VX_mem_from_axi at 1, 4, 16 and 2 transactions
// in flight, against a memory that answers reads in any order:
//  * every INCR burst becomes one request per line, at the burst's lines;
//  * R beats carry the data the memory read for them, every burst in order,
//    with its id and RLAST on its last beat;
//  * a write's data and strobes reach the memory unchanged, and its B (in AW
//    order) follows the memory's acceptance of its last line;
//  * no more than MAX_PENDING transactions per direction, nor line reads,
//    are outstanding, and no two outstanding reads share a tag;
//  * reads keep MAX_PENDING lines in flight; writes move one beat a cycle;
//  * under back-to-back write bursts, a waiting read takes every other
//    request with several in flight, and with one waits for one burst at most.

#include "VVX_mem_from_axi_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <deque>
#include <unordered_map>
#include <vector>

namespace {

constexpr int NUM_DUTS = 4;
constexpr int MAX_PENDING[NUM_DUTS] = {1, 4, 16, 2};
constexpr int ADDR_W = 20, DATA_W = 16, ID_W = 4, TAG_W = 4, STRB_W = DATA_W / 8;
constexpr int LINE_W = ADDR_W - 1;
constexpr uint32_t NUM_LINES = 1u << LINE_W;
constexpr uint32_t PAGE_LINES = 4096 / STRB_W; // an AXI burst stays in its 4 KB page

VVX_mem_from_axi_top *dut = nullptr;
int failures = 0;
uint32_t rng = 1;

uint32_t rnd() {
  rng = rng * 1103515245u + 12345u;
  return rng >> 8;
}

bool chance(int pct) { return int(rnd() % 100) < pct; }

void check(bool ok, const char *what) {
  printf("  %-66s %s\n", what, ok ? "PASS" : "*** FAIL ***");
  if (!ok) {
    ++failures;
  }
}

// Packed [NUM_DUTS][W] port helpers.
uint32_t get(uint64_t v, int i, int w) { return uint32_t((v >> (i * w)) & ((1ull << w) - 1)); }
template <typename T>
void put(T &v, int i, int w, uint32_t x) {
  uint64_t m = ((1ull << w) - 1) << (i * w);
  v = T((uint64_t(v) & ~m) | ((uint64_t(x) << (i * w)) & m));
}
// The address ports pass 64 bits across the four bridges.
template <std::size_t N>
uint32_t get(const VlWide<N> &v, int i, int w) {
  uint32_t x = 0;
  for (int b = 0; b < w; ++b) {
    int p = i * w + b;
    x |= uint32_t((v[p / 32] >> (p % 32)) & 1) << b;
  }
  return x;
}
template <std::size_t N>
void put(VlWide<N> &v, int i, int w, uint32_t x) {
  for (int b = 0; b < w; ++b) {
    int p = i * w + b;
    v[p / 32] = (v[p / 32] & ~(1u << (p % 32))) | (((x >> b) & 1u) << (p % 32));
  }
}
bool bit(uint64_t v, int i) { return (v >> i) & 1; }
template <typename T>
void set(T &v, int i, bool b) { put(v, i, 1, b); }

struct Txn {
  uint32_t line, id, len;
};

struct Cfg {
  int aw_pct = 60, w_pct = 80, ar_pct = 60, b_pct = 70, r_pct = 70;
  int max_len = 7, long_pct = 10; // len 0..max_len, or now and then up to 255
  int fixed_len = -1;             // every burst this len instead
  int writes = 300, reads = 300;
  int req_pct = 70, lat_min = 1, lat_max = 20;
  bool in_order = false;         // the memory answers in issue order
  bool single_reads = false;     // reads are one line
  bool lines_contiguous = false; // each burst follows the previous one
};

// One bridge: the AXI master, the memory and the checks.
struct Bench {
  int i = 0, cap = 1;
  Cfg cfg;
  std::unordered_map<uint32_t, uint32_t> mem;
  // master
  std::deque<Txn> aw_to_issue, w_to_send, b_expect, ar_to_issue, r_expect;
  int writes_issued = 0, reads_issued = 0;
  bool aw_off = false, w_off = false, ar_off = false;
  uint32_t w_data = 0, w_strb = 0;
  int w_beat = 0, r_beat = 0;
  uint32_t next_line = 0;
  // memory
  struct Pend {
    long when;
    uint32_t tag, data;
  };
  std::vector<Pend> pend;
  std::deque<std::pair<uint32_t, uint32_t>> read_log; // (line, data), issue order
  std::deque<Txn> wr_lines;                           // write bursts whose lines the memory has yet to take
  int wr_line = 0, wr_bursts_taken = 0;
  std::deque<std::pair<uint32_t, uint32_t>> w_sent; // (data, strb) of each beat, in order
  bool rsp_valid = false;
  size_t rsp_pick = 0;
  // counters
  int aw_taken = 0, b_seen = 0, ar_taken = 0, rlast_seen = 0, rd_issued = 0, r_seen = 0;
  int peak_lines = 0, errors = 0;
  long first_ar = -1, last_r = -1, first_w = -1, last_w = -1, beats = 0, lines_read = 0;
  std::deque<long> ar_time;
  long max_rd_wait = 0;

  void error(const char *msg, long a = 0, long b = 0) {
    if (errors < 8) {
      printf("    dut %d error: %s (%ld, %ld)\n", i, msg, a, b);
    }
    ++errors;
  }

  uint32_t len() {
    if (cfg.fixed_len >= 0) {
      return uint32_t(cfg.fixed_len);
    }
    if (chance(cfg.long_pct)) {
      return chance(20) ? 255u : rnd() % 64;
    }
    return rnd() % (cfg.max_len + 1);
  }
  uint32_t line(uint32_t l) {
    uint32_t a = cfg.lines_contiguous ? next_line : rnd() % NUM_LINES;
    if (a % PAGE_LINES + l >= PAGE_LINES) {
      a = (a / PAGE_LINES + 1) % (NUM_LINES / PAGE_LINES) * PAGE_LINES;
    }
    next_line = (a + l + 1) % NUM_LINES;
    return a;
  }
  bool done() const {
    return writes_issued == cfg.writes && b_seen == cfg.writes && reads_issued == cfg.reads && rlast_seen == cfg.reads;
  }

  void drive(long cycle) {
    if (!aw_off && writes_issued < cfg.writes && chance(cfg.aw_pct)) {
      uint32_t l = len();
      Txn t = {line(l), rnd() % (1u << ID_W), l};
      aw_to_issue.push_back(t);
      w_to_send.push_back(t);
      ++writes_issued;
      aw_off = true;
    }
    // Data may lead its address: the beats of every write already offered.
    if (!w_off && !w_to_send.empty() && chance(cfg.w_pct)) {
      w_off = true;
      w_data = rnd() & 0xffff;
      w_strb = chance(70) ? 3 : (rnd() & 3);
    }
    if (!ar_off && reads_issued < cfg.reads && chance(cfg.ar_pct)) {
      uint32_t l = cfg.single_reads ? 0 : len();
      ar_to_issue.push_back({line(l), rnd() % (1u << ID_W), l});
      ++reads_issued;
      ar_off = true;
    }
    set(dut->s_awvalid, i, aw_off);
    if (aw_off) {
      const Txn &t = aw_to_issue.front();
      put(dut->s_awaddr, i, ADDR_W, t.line << 1);
      put(dut->s_awid, i, ID_W, t.id);
      put(dut->s_awlen, i, 8, t.len);
    }
    set(dut->s_wvalid, i, w_off);
    put(dut->s_wdata, i, DATA_W, w_data);
    put(dut->s_wstrb, i, STRB_W, w_strb);
    set(dut->s_wlast, i, w_off && uint32_t(w_beat) == w_to_send.front().len);
    set(dut->s_arvalid, i, ar_off);
    if (ar_off) {
      const Txn &t = ar_to_issue.front();
      put(dut->s_araddr, i, ADDR_W, t.line << 1);
      put(dut->s_arid, i, ID_W, t.id);
      put(dut->s_arlen, i, 8, t.len);
    }
    set(dut->s_bready, i, chance(cfg.b_pct));
    set(dut->s_rready, i, chance(cfg.r_pct));
    set(dut->mem_req_ready, i, chance(cfg.req_pct));
    // memory: one response a cycle, the oldest due one or any due one
    rsp_valid = false;
    for (size_t k = 0; k < pend.size(); ++k) {
      if (pend[k].when <= cycle) {
        if (!rsp_valid || (!cfg.in_order && chance(50))) {
          rsp_valid = true;
          rsp_pick = k;
        }
        if (cfg.in_order) {
          break;
        }
      } else if (cfg.in_order) {
        break;
      }
    }
    set(dut->mem_rsp_valid, i, rsp_valid);
    put(dut->mem_rsp_data, i, DATA_W, rsp_valid ? pend[rsp_pick].data : 0);
    put(dut->mem_rsp_tag, i, TAG_W, rsp_valid ? pend[rsp_pick].tag : 0);
  }

  void sample(long cycle) {
    bool aw_f = aw_off && bit(dut->s_awready, i);
    bool w_f = w_off && bit(dut->s_wready, i);
    bool ar_f = ar_off && bit(dut->s_arready, i);
    bool b_f = bit(dut->s_bvalid, i) && bit(dut->s_bready, i);
    bool r_f = bit(dut->s_rvalid, i) && bit(dut->s_rready, i);
    bool q_f = bit(dut->mem_req_valid, i) && bit(dut->mem_req_ready, i);

    if (rsp_valid && !bit(dut->mem_rsp_ready, i)) {
      error("response port backpressured");
    }
    if (q_f) {
      uint32_t a = get(dut->mem_req_addr, i, LINE_W);
      if (bit(dut->mem_req_rw, i)) {
        if (!w_f) {
          error("write request without its W beat", cycle);
        }
        if (wr_lines.empty()) {
          error("write request before its AW", cycle);
        } else {
          if (a != wr_lines.front().line + uint32_t(wr_line)) {
            error("write to the wrong line", a, wr_lines.front().line + wr_line);
          }
          uint32_t d = get(dut->mem_req_data, i, DATA_W), s = get(dut->mem_req_byteen, i, STRB_W);
          if (d != w_data || s != w_strb) {
            error("write data or strobe changed", d, w_data);
          }
          uint32_t old = mem.count(a) ? mem[a] : (a * 2654435761u) & 0xffff;
          uint32_t m = ((s & 1) ? 0xff : 0) | ((s & 2) ? 0xff00 : 0);
          mem[a] = (old & ~m) | (d & m);
          if (uint32_t(wr_line) == wr_lines.front().len) {
            wr_lines.pop_front();
            wr_line = 0;
            ++wr_bursts_taken;
          } else {
            ++wr_line;
          }
        }
        if (first_w < 0) {
          first_w = cycle;
        }
        last_w = cycle;
        ++beats;
      } else {
        uint32_t tag = get(dut->mem_req_tag, i, TAG_W);
        for (auto &p : pend) {
          if (p.tag == tag) {
            error("tag reused while outstanding", tag);
          }
        }
        uint32_t d = mem.count(a) ? mem[a] : (a * 2654435761u) & 0xffff;
        long lat = cfg.lat_min + long(rnd() % (cfg.lat_max - cfg.lat_min + 1));
        pend.push_back({cycle + lat, tag, d});
        read_log.push_back({a, d});
        ++rd_issued;
        if (!ar_time.empty()) {
          max_rd_wait = std::max(max_rd_wait, cycle - ar_time.front());
          ar_time.pop_front();
        }
      }
    } else if (w_f) {
      error("W beat taken without a request", cycle);
    }
    if (rsp_valid) {
      pend.erase(pend.begin() + long(rsp_pick));
    }
    if (aw_f) {
      wr_lines.push_back(aw_to_issue.front());
      b_expect.push_back(aw_to_issue.front());
      aw_to_issue.pop_front();
      aw_off = false;
      ++aw_taken;
    }
    if (w_f) {
      w_off = false;
      if (uint32_t(w_beat) == w_to_send.front().len) {
        w_to_send.pop_front();
        w_beat = 0;
      } else {
        ++w_beat;
      }
    }
    if (b_f) {
      if (b_expect.empty()) {
        error("B without a write", cycle);
      } else {
        if (get(dut->s_bid, i, ID_W) != b_expect.front().id) {
          error("B out of order", get(dut->s_bid, i, ID_W), b_expect.front().id);
        }
        b_expect.pop_front();
      }
      if (b_seen + 1 > wr_bursts_taken) {
        error("B before the memory took the burst's last line", cycle);
      }
      ++b_seen;
    }
    if (ar_f) {
      r_expect.push_back(ar_to_issue.front());
      if (cfg.single_reads) {
        ar_time.push_back(cycle);
      }
      ar_to_issue.pop_front();
      ar_off = false;
      ++ar_taken;
      if (first_ar < 0) {
        first_ar = cycle;
      }
    }
    if (r_f) {
      if (r_expect.empty() || read_log.empty()) {
        error("R without a read", cycle);
      } else {
        const Txn &t = r_expect.front();
        uint32_t want_line = t.line + uint32_t(r_beat);
        bool last = uint32_t(r_beat) == t.len;
        if (read_log.front().first != want_line) {
          error("line read out of order", read_log.front().first, want_line);
        }
        if (get(dut->s_rdata, i, DATA_W) != read_log.front().second) {
          error("R data is not the line's", get(dut->s_rdata, i, DATA_W), read_log.front().second);
        }
        if (get(dut->s_rid, i, ID_W) != t.id || bit(dut->s_rlast, i) != last) {
          error("R id or RLAST wrong", get(dut->s_rid, i, ID_W), t.id);
        }
        read_log.pop_front();
        if (last) {
          r_expect.pop_front();
          r_beat = 0;
          ++rlast_seen;
        } else {
          ++r_beat;
        }
      }
      ++r_seen;
      ++lines_read;
      last_r = cycle;
    }
    int lines = rd_issued - r_seen;
    peak_lines = std::max(peak_lines, lines);
    if (lines > cap || ar_taken - rlast_seen > cap || aw_taken - b_seen > cap) {
      error("more than MAX_PENDING outstanding", lines, cap);
    }
  }
};

void do_reset() {
  dut->reset = 1;
  for (int k = 0; k < 4; ++k) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
  }
  dut->reset = 0;
  dut->clk = 0;
  dut->eval();
}

// Runs every bridge with its configuration until all are done.
bool run(Bench *b, long max_cycles, long *cycles = nullptr) {
  do_reset();
  long cycle = 0;
  for (; cycle < max_cycles; ++cycle) {
    bool all = true;
    for (int k = 0; k < NUM_DUTS; ++k) {
      all = all && b[k].done();
    }
    if (all) {
      break;
    }
    for (int k = 0; k < NUM_DUTS; ++k) {
      b[k].drive(cycle);
    }
    dut->clk = 0;
    dut->eval();
    for (int k = 0; k < NUM_DUTS; ++k) {
      b[k].sample(cycle);
    }
    dut->clk = 1;
    dut->eval();
  }
  if (cycles) {
    *cycles = cycle;
  }
  return cycle < max_cycles;
}

void init(Bench *b, const Cfg &cfg, uint32_t seed) {
  rng = seed;
  for (int k = 0; k < NUM_DUTS; ++k) {
    b[k] = Bench();
    b[k].i = k;
    b[k].cap = MAX_PENDING[k];
    b[k].cfg = cfg;
  }
}

} // namespace

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VVX_mem_from_axi_top;
  char what[128];
  Bench b[NUM_DUTS];

  printf("1. bursts, random back-pressure, a memory that answers out of order\n");
  for (uint32_t seed = 1; seed <= 6; ++seed) {
    Cfg cfg;
    cfg.aw_pct = cfg.ar_pct = 20 + 15 * int(seed % 4);
    init(b, cfg, seed);
    bool ok = run(b, 2000000);
    for (int k = 0; k < NUM_DUTS; ++k) {
      snprintf(what, sizeof(what), "seed %u, MAX_PENDING %2d: data, order, B, bounds (peak %d lines)", seed,
               MAX_PENDING[k], b[k].peak_lines);
      check(ok && b[k].errors == 0, what);
    }
  }

  printf("2. read stream: 32 bursts of 16 lines, memory latency 12\n");
  {
    Cfg cfg;
    cfg.aw_pct = 0;
    cfg.writes = 0;
    cfg.ar_pct = 100;
    cfg.r_pct = 100;
    cfg.req_pct = 100;
    cfg.reads = 32;
    cfg.fixed_len = 15;
    cfg.lat_min = cfg.lat_max = 12;
    cfg.in_order = true;
    cfg.lines_contiguous = true;
    init(b, cfg, 31);
    bool ok = run(b, 100000);
    double tp[NUM_DUTS];
    for (int k = 0; k < NUM_DUTS; ++k) {
      tp[k] = double(b[k].lines_read) / double(b[k].last_r - b[k].first_ar + 1);
      snprintf(what, sizeof(what), "MAX_PENDING %2d: %ld lines, %.3f lines/cycle, peak %d in flight", MAX_PENDING[k],
               b[k].lines_read, tp[k], b[k].peak_lines);
      // all slots fill unless one line a cycle already covers the latency
      check(ok && b[k].errors == 0 && (b[k].peak_lines == MAX_PENDING[k] || tp[k] >= 0.95), what);
    }
    check(tp[2] >= 0.9 && tp[3] > 1.5 * tp[0] && tp[1] > 1.5 * tp[3] && tp[2] > 3.0 * tp[1],
          "lines in flight scale the read rate; 16 keep one line a cycle");
  }

  printf("3. write stream: 32 bursts of 16 beats, always ready\n");
  {
    Cfg cfg;
    cfg.ar_pct = 0;
    cfg.reads = 0;
    cfg.aw_pct = 100;
    cfg.w_pct = 100;
    cfg.b_pct = 100;
    cfg.req_pct = 100;
    cfg.writes = 32;
    cfg.fixed_len = 15;
    init(b, cfg, 41);
    bool ok = run(b, 100000);
    for (int k = 0; k < NUM_DUTS; ++k) {
      double r = double(b[k].beats) / double(b[k].last_w - b[k].first_w + 1);
      snprintf(what, sizeof(what), "MAX_PENDING %2d: %ld beats, %.3f beats/cycle", MAX_PENDING[k], b[k].beats, r);
      check(ok && b[k].errors == 0 && (MAX_PENDING[k] == 1 || r >= 0.95), what);
    }
  }

  printf("4. single-line reads among back-to-back 16-beat write bursts\n");
  {
    Cfg cfg;
    cfg.aw_pct = 100;
    cfg.w_pct = 100;
    cfg.b_pct = 100;
    cfg.req_pct = 100;
    cfg.r_pct = 100;
    cfg.writes = 400;
    cfg.fixed_len = 15;
    cfg.ar_pct = 30;
    cfg.reads = 200;
    cfg.single_reads = true;
    cfg.lat_min = 2;
    cfg.lat_max = 8;
    init(b, cfg, 51);
    bool ok = run(b, 400000);
    for (int k = 0; k < NUM_DUTS; ++k) {
      snprintf(what, sizeof(what), "MAX_PENDING %2d: longest wait from AR to issue %ld cycles", MAX_PENDING[k],
               b[k].max_rd_wait);
      // with turns, a read waits for the reads ahead of it and one beat each;
      // with one in flight, for the rest of the write burst under way
      check(ok && b[k].errors == 0 && b[k].max_rd_wait <= (MAX_PENDING[k] == 1 ? 16 + 4 : 2 * MAX_PENDING[k]), what);
    }
  }

  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
  delete dut;
  return failures ? 1 : 0;
}
