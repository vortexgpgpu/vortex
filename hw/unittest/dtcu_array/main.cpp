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

// Unit test of the DTCU compute core (array + operand buffer + accumulator).
//
// The expected accumulator contents follow SimX's Dtcu::execute_mma() exactly:
// per output element, two chained FEDPs per K tile (K words 0-3, then 4-7),
// rows and columns outside the matrix zero-filled, K words beyond K zeroed in
// both operands. The FEDP arithmetic itself comes from a stand-alone instance
// of the same RTL cell, so the comparison is bit-exact for any FEDP type and
// checks what this unit owns: schedule, operand routing, masks, bank maps and
// the accumulator read/write ordering.
//
// It also measures the K-tile time: back-to-back K tiles must be exactly
// 16 * groups cycles apart (256 on the socket engine, 8 * tile_n on the cluster).

#include "VVX_dtcu_array_top.h"
#include <verilated.h>
#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef ENGINE
#define ENGINE 0
#endif

#if ENGINE == 1
static const bool     STAT_A  = true;  // cluster: A stationary, B streams
static const uint32_t NUM_PE  = 16;
static const uint32_t TILE_M  = 64;
static const uint32_t N_MAX   = 128;
#else
static const bool     STAT_A  = false; // socket: B stationary, A streams
static const uint32_t NUM_PE  = 4;
static const uint32_t TILE_M  = 32;
static const uint32_t N_MAX   = 16;
#endif

static const uint32_t KW      = 8;  // K words per K tile
static const uint32_t FEDP_K  = 4;  // words per FEDP
static const uint32_t FMT_FP16 = 2; // VX_tcu_pkg::TCU_FP16_ID

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

bool sim_trace_enabled() {
  return true;
}

#define CHECK(x, ...)                                     \
  do {                                                    \
    if (x)                                                \
      break;                                              \
    std::printf("FAILED: %s (line %d): ", #x, __LINE__);  \
    std::printf(__VA_ARGS__);                             \
    std::printf("\n");                                    \
    std::exit(1);                                         \
  } while (false)

struct KTile {
  std::vector<uint32_t> a; // [m][kw], full TILE_M rows
  std::vector<uint32_t> b; // [kw][n], N_MAX columns
  uint32_t& A(uint32_t m, uint32_t kw) { return a[m * KW + kw]; }
  uint32_t& B(uint32_t kw, uint32_t n) { return b[kw * N_MAX + n]; }
};

struct TestCase {
  uint32_t tile_n;    // native tile width used (16 on the socket engine)
  uint32_t m_valid;   // rows inside the matrix
  uint32_t n_valid;   // columns inside the matrix
  uint32_t k_valid;   // K words inside the matrix
  bool     zero_acc;
  bool     back2back; // preload the second K tile so it follows without a gap
  uint32_t num_k;     // K tiles
};

class Bench {
public:
  Bench() : rng_(12345) {
    dut_ = new VVX_dtcu_array_top();
  #ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    dut_->trace(tfp_, 99);
    tfp_->open("trace.vcd");
  #endif
    this->idle_inputs();
    dut_->reset = 1;
    for (int i = 0; i < 4; ++i) this->tick();
    dut_->reset = 0;
    for (int i = 0; i < 2; ++i) this->tick();
    this->check_idle(32);
  }

  ~Bench() {
  #ifdef VCD_OUTPUT
    tfp_->close();
    delete tfp_;
  #endif
    dut_->final();
    delete dut_;
  }

  uint64_t cycle() const { return cycle_; }

  // without a kick the array does nothing: no K tile, no FEDP operation, no accumulator write
  void check_idle(int cycles) {
    for (int i = 0; i < cycles; ++i) {
      CHECK(!dut_->busy && !dut_->ktile_done && !dut_->fedp_fire && dut_->acc_wr_pending == 0,
            "array active without a kick: busy=%d ktile_done=%d fedp_fire=%d acc_wr_pending=%d",
            int(dut_->busy), int(dut_->ktile_done), int(dut_->fedp_fire), int(dut_->acc_wr_pending));
      this->tick();
    }
  }

  // measure the reference FEDP latency once
  void calibrate() {
    const uint32_t one_one = 0x3c003c00; // two fp16 1.0
    uint32_t a[FEDP_K] = {one_one, 0, 0, 0};
    uint32_t b[FEDP_K] = {one_one, 0, 0, 0};
    for (int i = 0; i < 8; ++i) { this->set_ref(nullptr, nullptr, 0); this->tick(); }
    this->set_ref(a, b, 0);
    uint32_t lat = 0;
    for (; lat < 16; ) {
      this->tick();
      ++lat;
      this->set_ref(nullptr, nullptr, 0);
      if (dut_->ref_d != 0) break;
    }
    CHECK(dut_->ref_d == 0x40000000, "reference FEDP: 1*1 + 1*1 gave 0x%08x", (unsigned)dut_->ref_d);
    ref_latency_ = lat;
    std::printf("reference FEDP latency: %u cycles\n", lat);
  }

  // run a batch through the reference FEDP (one operation per cycle)
  void ref_batch(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                 const std::vector<uint32_t>& c, std::vector<uint32_t>& d) {
    const size_t n = c.size();
    d.resize(n);
    for (size_t t = 0; t < n + ref_latency_ - 1; ++t) {
      if (t < n) {
        this->set_ref(&a[t * FEDP_K], &b[t * FEDP_K], c[t]);
      } else {
        this->set_ref(nullptr, nullptr, 0);
      }
      this->tick();
      if (t + 1 >= ref_latency_) {
        d[t + 1 - ref_latency_] = dut_->ref_d;
      }
    }
    this->set_ref(nullptr, nullptr, 0);
  }

  uint32_t rand_fp16() {
    // moderate magnitudes (2^-3 .. 2^2), occasional zero
    if ((rng_() % 16) == 0) return 0;
    uint32_t sign = rng_() & 1;
    uint32_t exp  = 12 + (rng_() % 6);
    uint32_t man  = rng_() & 0x3ff;
    return (sign << 15) | (exp << 10) | man;
  }

  uint32_t rand_word() {
    return (rand_fp16() << 16) | rand_fp16();
  }

  uint32_t rand_fp32() {
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    float f = dist(rng_);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
  }

  // values the array must never use: NaN payloads
  static uint32_t garbage_word() { return 0x7e007e00; }
  static uint32_t garbage_fp32() { return 0x7fc00000; }

  void run(const TestCase& tc, int id) {
    std::printf("test %d: tile_n=%u m_valid=%u n_valid=%u k_valid=%u zero_acc=%d num_k=%u back2back=%d\n",
                id, tc.tile_n, tc.m_valid, tc.n_valid, tc.k_valid, tc.zero_acc, tc.num_k, tc.back2back);

    this->check_idle(4);

    const uint32_t groups = (STAT_A ? tc.tile_n : TILE_M) / 2;
    const uint32_t ktile_cycles = 16 * groups;
    const uint32_t elems = TILE_M * tc.tile_n;

    // operands: random inside the matrix, NaN outside (the array must mask them)
    std::vector<KTile> kt(tc.num_k);
    for (auto& t : kt) {
      t.a.assign(TILE_M * KW, garbage_word());
      t.b.assign(KW * N_MAX, garbage_word());
      for (uint32_t m = 0; m < tc.m_valid; ++m)
        for (uint32_t kw = 0; kw < tc.k_valid; ++kw)
          t.A(m, kw) = rand_word();
      for (uint32_t kw = 0; kw < tc.k_valid; ++kw)
        for (uint32_t n = 0; n < tc.n_valid; ++n)
          t.B(kw, n) = rand_word();
    }
    std::vector<uint32_t> c(elems, garbage_fp32());
    for (uint32_t m = 0; m < tc.m_valid; ++m)
      for (uint32_t n = 0; n < tc.n_valid; ++n)
        c[m * tc.tile_n + n] = rand_fp32();

    // expected values, SimX order
    std::vector<uint32_t> acc(elems);
    for (uint32_t m = 0; m < TILE_M; ++m)
      for (uint32_t n = 0; n < tc.tile_n; ++n) {
        bool inside = (m < tc.m_valid) && (n < tc.n_valid);
        acc[m * tc.tile_n + n] = (tc.zero_acc || !inside) ? 0 : c[m * tc.tile_n + n];
      }
    for (auto& t : kt) {
      for (uint32_t half = 0; half < KW / FEDP_K; ++half) {
        std::vector<uint32_t> av(elems * FEDP_K), bv(elems * FEDP_K), dv;
        for (uint32_t m = 0; m < TILE_M; ++m)
          for (uint32_t n = 0; n < tc.tile_n; ++n)
            for (uint32_t z = 0; z < FEDP_K; ++z) {
              uint32_t kw = half * FEDP_K + z;
              size_t i = (size_t(m) * tc.tile_n + n) * FEDP_K + z;
              av[i] = (m < tc.m_valid && kw < tc.k_valid) ? t.A(m, kw) : 0;
              bv[i] = (n < tc.n_valid && kw < tc.k_valid) ? t.B(kw, n) : 0;
            }
        this->ref_batch(av, bv, acc, dv);
        acc = dv;
      }
    }

    // device run
    const uint32_t half = rng_() & 1;
    const uint32_t buf0 = rng_() & 1;

    // accumulator preload: C inside the matrix, NaN elsewhere and under ZERO_ACC
    for (uint32_t m = 0; m < TILE_M; ++m)
      for (uint32_t n = 0; n < tc.tile_n; ++n)
        this->acc_write(half, m, n, tc.zero_acc ? garbage_fp32() : c[m * tc.tile_n + n]);

    std::vector<uint64_t> done_at;
    std::vector<uint64_t> fire_at;
    uint64_t fedp_cycles = 0;
    std::vector<bool> released(tc.num_k, false);

    auto observe = [&]() {
      // sampled after a clock edge: status of the cycle that just started
      if (dut_->ktile_done) done_at.push_back(cycle_);
      if (dut_->fedp_fire) ++fedp_cycles;
    };

    uint32_t loaded = 0;   // K tiles loaded so far
    uint32_t started = 0;  // K tiles kicked so far

    // loader state: one word per cycle on each of the two write ports
    struct Loader { bool active = false; uint32_t k = 0; uint32_t si = 0, ti = 0; } ld;
    const uint32_t strm_vecs = STAT_A ? tc.tile_n : TILE_M;
    const uint32_t stat_vecs = STAT_A ? TILE_M : N_MAX;

    auto loader_step = [&]() {
      dut_->opb_wr_en = 0;
      dut_->st_wr_en = 0;
      if (!ld.active) return;
      KTile& t = kt[ld.k];
      const uint32_t bsel = (buf0 ^ ld.k) & 1;
      if (ld.si < strm_vecs * KW) {
        uint32_t x = ld.si / KW, kw = ld.si % KW;
        dut_->opb_wr_en   = 1;
        dut_->opb_wr_buf  = bsel;
        dut_->opb_wr_x    = x;
        dut_->opb_wr_kw   = kw;
        dut_->opb_wr_data = STAT_A ? t.B(kw, x) : t.A(x, kw);
        ++ld.si;
      }
      if (ld.ti < stat_vecs * KW) {
        uint32_t v = ld.ti / KW, kw = ld.ti % KW;
        dut_->st_wr_en   = 1;
        dut_->st_wr_set  = bsel;
        dut_->st_wr_vec  = v;
        dut_->st_wr_kw   = kw;
        dut_->st_wr_data = STAT_A ? t.A(v, kw) : t.B(kw, v);
        ++ld.ti;
      }
      if (ld.si >= strm_vecs * KW && ld.ti >= stat_vecs * KW) {
        ld.active = false;
        ++loaded;
      }
    };

    // a buffer may be reloaded once the K tile that used it two kicks ago is done
    auto can_load = [&](uint32_t k) {
      return (k < 2) || (done_at.size() >= k - 1);
    };

    uint64_t guard = 0;
    while (done_at.size() < tc.num_k) {
      CHECK(++guard < 400000, "timeout");

      // start loading the next K tile
      if (!ld.active && loaded < tc.num_k && can_load(loaded)) {
        ld.active = true;
        ld.k = loaded;
        ld.si = ld.ti = 0;
      }
      loader_step();

      // kick: needs its operands; back2back also waits for the second K tile
      bool want = (started < tc.num_k) && (loaded > started);
      if (want && tc.back2back && started == 0 && tc.num_k > 1 && loaded < 2) want = false;
      dut_->start_valid    = want;
      dut_->start_buf      = (buf0 ^ started) & 1;
      dut_->start_half     = half;
      dut_->start_first_k  = (started == 0);
      dut_->start_zero_acc = tc.zero_acc;
      dut_->start_fmt_s    = FMT_FP16;
      dut_->start_tile_n   = tc.tile_n;
      dut_->start_m_valid  = tc.m_valid;
      dut_->start_n_valid  = tc.n_valid;
      dut_->start_k_valid  = tc.k_valid;
      dut_->eval();
      bool fire = want && dut_->start_ready;

      this->tick();
      if (fire) {
        fire_at.push_back(cycle_);
        ++started;
      }
      observe();
    }
    dut_->start_valid = 0;
    dut_->opb_wr_en = 0;
    dut_->st_wr_en = 0;

    // drain
    for (guard = 0; dut_->busy || dut_->acc_wr_pending; ++guard) {
      CHECK(guard < 1000, "array did not drain");
      this->tick();
      observe();
    }
    this->tick();

    // timing
    CHECK(fedp_cycles == uint64_t(ktile_cycles) * tc.num_k,
          "FEDP cycles %llu, expected %llu", (unsigned long long)fedp_cycles,
          (unsigned long long)(uint64_t(ktile_cycles) * tc.num_k));
    for (uint32_t k = 0; k < tc.num_k; ++k) {
      uint64_t lat = done_at[k] - fire_at[k];
      CHECK(lat == ktile_cycles + 7, "K tile %u: first control cycle to done %llu cycles, expected %u",
            k, (unsigned long long)lat, ktile_cycles + 7);
    }
    if (tc.back2back && tc.num_k > 1) {
      uint64_t gap = done_at[1] - done_at[0];
      CHECK(gap == ktile_cycles, "back-to-back K tiles %llu cycles apart, expected %u",
            (unsigned long long)gap, ktile_cycles);
    }

    // values
    uint32_t errors = 0;
    for (uint32_t m = 0; m < TILE_M; ++m)
      for (uint32_t n = 0; n < tc.tile_n; ++n) {
        uint32_t got = this->acc_read(half, m, n);
        uint32_t exp = acc[m * tc.tile_n + n];
        if (got != exp) {
          if (errors < 8)
            std::printf("  mismatch at (m=%u, n=%u): got 0x%08x, expected 0x%08x\n", m, n, got, exp);
          ++errors;
        }
      }
    CHECK(errors == 0, "%u of %u accumulator values differ", errors, elems);

    std::printf("  PASSED: %u elements bit-exact, K tile = %u cycles, %u FEDP ops per K tile\n",
                elems, ktile_cycles, ktile_cycles * NUM_PE);
  }

private:
  void idle_inputs() {
    dut_->clk = 0;
    dut_->start_valid = 0;
    dut_->start_buf = 0;
    dut_->start_half = 0;
    dut_->start_first_k = 0;
    dut_->start_zero_acc = 0;
    dut_->start_fmt_s = FMT_FP16;
    dut_->start_tile_n = N_MAX;
    dut_->start_m_valid = TILE_M;
    dut_->start_n_valid = N_MAX;
    dut_->start_k_valid = KW;
    dut_->opb_wr_en = 0;
    dut_->st_wr_en = 0;
    dut_->acc_en = 0;
    dut_->acc_wr = 0;
    dut_->ref_fmt_s = FMT_FP16;
    this->set_ref(nullptr, nullptr, 0);
  }

  void set_ref(const uint32_t* a, const uint32_t* b, uint32_t c) {
    for (uint32_t z = 0; z < FEDP_K; ++z) {
      dut_->ref_a[z] = a ? a[z] : 0;
      dut_->ref_b[z] = b ? b[z] : 0;
    }
    dut_->ref_c = c;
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
    ++cycle_;
  }

  void acc_write(uint32_t half, uint32_t m, uint32_t n, uint32_t data) {
    dut_->acc_en = 1;
    dut_->acc_wr = 1;
    dut_->acc_half = half;
    dut_->acc_m = m;
    dut_->acc_n = n;
    dut_->acc_wdata = data;
    this->tick();
    dut_->acc_en = 0;
    dut_->acc_wr = 0;
  }

  uint32_t acc_read(uint32_t half, uint32_t m, uint32_t n) {
    dut_->acc_en = 1;
    dut_->acc_wr = 0;
    dut_->acc_half = half;
    dut_->acc_m = m;
    dut_->acc_n = n;
    this->tick();
    dut_->acc_en = 0;
    dut_->eval();
    return dut_->acc_rdata;
  }

  VVX_dtcu_array_top* dut_;
#ifdef VCD_OUTPUT
  VerilatedVcdC* tfp_;
#endif
  std::mt19937 rng_;
  uint64_t cycle_ = 0;
  uint32_t ref_latency_ = 4;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  // registers without reset start with random values
  Verilated::randSeed(1);
  Verilated::randReset(2);
  // DTCU_RAND_RESET selects the initial values of registers without reset:
  // 0 = all zeros, 1 = all ones, 2 = random (seed DTCU_RAND_SEED)
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));

  Bench bench;
  bench.calibrate();

  std::vector<TestCase> tests;
#if ENGINE == 1
  // cluster engine: tile widths 16..128
  tests.push_back({128, TILE_M, 128, KW, true,  false, 1});
  tests.push_back({128, TILE_M, 128, KW, false, true,  2});
  tests.push_back({ 64, TILE_M,  64, KW, false, true,  3});
  tests.push_back({ 16, TILE_M,  16, KW, true,  true,  2});
  tests.push_back({ 48,     37,  41,  5, false, true,  2});
  tests.push_back({128,      1, 100,  8, true,  false, 2});
  tests.push_back({ 32,     64,   3,  1, false, true,  3});
#else
  // socket engine: tile is always 32 x 16
  tests.push_back({16, TILE_M, 16, KW, true,  false, 1});
  tests.push_back({16, TILE_M, 16, KW, false, true,  2});
  tests.push_back({16, TILE_M, 16, KW, false, true,  4});
  tests.push_back({16,     19, 11,  5, false, true,  2});
  tests.push_back({16,      1, 16,  8, true,  false, 3});
  tests.push_back({16,     32,  1,  1, false, true,  3});
  tests.push_back({16,     31, 15,  7, true,  true,  2});
#endif

  int id = 0;
  for (auto& tc : tests) {
    bench.run(tc, id++);
  }

  std::printf("PASSED! (%d tests, %llu cycles)\n", id, (unsigned long long)bench.cycle());
  return 0;
}
