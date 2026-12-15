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

// Two-channel DXA write path, VX_dxa_half_wr on the dual-half fill port of VX_lmem_unit, checked by reading the
// rows back: two lines on disjoint bank halves of two rows write in one cycle; two lines on one half write in two
// cycles, the older first (channel 0 on a tie), with a half conflict; the 128 B swizzle moves a line to one half;
// a full-row write; a stalled port holds two lines a channel and loses none; an unaligned line leaves on the
// generic channel; the last lines of two contexts write apart. Built with NEG=1 or NEG=2 (negative controls) it
// must fail.

#include "VVX_dxa_half_wr_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

double sc_time_stamp() { return 0; }

static VVX_dxa_half_wr_top *t;
static uint8_t mem[128][128]; // expected LMEM rows
static int fails = 0;

struct Obs {
  int fires = 0, duals = 0, conflicts = 0, lasts = 0, gens = 0;
  std::vector<int> first_tags;
};
static Obs obs;

#define CHECK(c, ...)                 \
  do {                                \
    if (!(c)) {                       \
      printf("FAILED: " __VA_ARGS__); \
      printf("\n");                   \
      ++fails;                        \
    }                                 \
  } while (0)

struct Line {
  int tag;
  uint32_t addr; // LMEM byte address
  int len;
  int ctx;
  uint8_t data[64];
};

static void set_lane(int l, const Line *ln) {
  uint32_t v = t->lane_valid & ~(1u << l);
  if (ln) {
    v |= 1u << l;
    t->lane_tag = (t->lane_tag & ~(0xffu << (8 * l))) | (uint32_t(ln->tag) << (8 * l));
    t->lane_addr = (t->lane_addr & ~(0x3fffu << (14 * l))) | (ln->addr << (14 * l));
    t->lane_len = (t->lane_len & ~(0x7fu << (7 * l))) | (uint32_t(ln->len) << (7 * l));
    t->lane_ctx = (t->lane_ctx & ~(1u << l)) | (uint32_t(ln->ctx) << l);
    for (int w = 0; w < 16; ++w) {
      uint32_t x;
      memcpy(&x, ln->data + 4 * w, 4);
      t->lane_data[16 * l + w] = x;
    }
  }
  t->lane_valid = v;
}

// one cycle: sample the combinational outputs, then the rising edge; returns the lanes accepted
static uint32_t step() {
  t->clk = 0;
  t->eval();
  uint32_t acc = t->lane_valid & t->lane_ready;
  if (t->wr_fire) {
    ++obs.fires;
    obs.duals += t->wr_dual;
    obs.lasts += t->wr_last;
    obs.first_tags.push_back(t->rel0_tag);
  }
  obs.conflicts += t->conflict;
  obs.gens += t->gen_valid;
  t->clk = 1;
  t->eval();
  return acc;
}

static void idle(int n) {
  for (int i = 0; i < n; ++i) {
    step();
  }
}

// present the lines (index l = lane, nullptr = none) until each lane takes its own
static void send(const Line *l0, const Line *l1) {
  const Line *p[2] = {l0, l1};
  for (int l = 0; l < 2; ++l) {
    set_lane(l, p[l]);
  }
  for (int n = 0; n < 100 && t->lane_valid; ++n) {
    uint32_t acc = step();
    for (int l = 0; l < 2; ++l) {
      if (acc & (1u << l)) {
        set_lane(l, nullptr);
      }
    }
  }
  CHECK(t->lane_valid == 0, "lines not taken");
}

static uint32_t swz(uint32_t a, bool on) {
  return on ? (a ^ (((a >> 7) & 7u) << 4)) : a;
}

static void expect_line(const Line &ln, bool swz_on) {
  for (int b = 0; b < 64; ++b) {
    uint32_t d = swz(ln.addr + b, swz_on);
    mem[d >> 7][d & 127] = ln.data[b];
  }
}

static Line mk(int tag, int row, int half, int ctx = 0, int len = 64) {
  Line ln;
  ln.tag = tag;
  ln.addr = uint32_t(row * 128 + half * 64);
  ln.len = len;
  ln.ctx = ctx;
  for (int b = 0; b < 64; ++b) {
    ln.data[b] = uint8_t(tag * 37 + b * 11 + 1);
  }
  return ln;
}

static void raw_write(int row, const uint8_t *data, bool all) {
  t->raw_valid = 1;
  t->raw_row = row;
  for (int w = 0; w < 32; ++w) {
    uint32_t x;
    memcpy(&x, data + 4 * w, 4);
    t->raw_data[w] = x;
  }
  for (int w = 0; w < 4; ++w) {
    t->raw_byteen[w] = all ? ~0u : 0u;
  }
  for (int n = 0; n < 100; ++n) {
    t->clk = 0;
    t->eval();
    bool go = t->raw_ready;
    t->clk = 1;
    t->eval();
    if (go) {
      break;
    }
  }
  t->raw_valid = 0;
  if (all) {
    memcpy(mem[row], data, 128);
  }
}

static void check_row(int row, const char *what) {
  t->rd_valid = 1;
  t->rd_row = row;
  bool sent = false;
  for (int n = 0; n < 100; ++n) {
    t->clk = 0;
    t->eval();
    if (!sent && t->rd_ready) {
      sent = true;
    } else if (sent && t->rd_rsp_valid) {
      uint8_t got[128];
      for (int w = 0; w < 32; ++w) {
        uint32_t x = t->rd_rsp_data[w];
        memcpy(got + 4 * w, &x, 4);
      }
      int bad = -1;
      for (int b = 0; b < 128; ++b) {
        if (got[b] != mem[row][b]) {
          bad = b;
          break;
        }
      }
      CHECK(bad < 0, "%s: row %d byte %d is 0x%02x, expected 0x%02x", what, row, bad, bad < 0 ? 0 : got[bad],
            bad < 0 ? 0 : mem[row][bad]);
      t->clk = 1;
      t->eval();
      t->rd_valid = 0;
      return;
    }
    t->clk = 1;
    t->eval();
    if (sent) {
      t->rd_valid = 0;
    }
  }
  CHECK(false, "%s: no read response for row %d", what, row);
}

static void clear_rows(std::initializer_list<int> rows) {
  uint8_t z[128] = {0};
  for (int r : rows) {
    raw_write(r, z, true);
  }
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  t = new VVX_dxa_half_wr_top;
  t->reset = 1;
  for (int i = 0; i < 8; ++i) {
    t->clk = 0;
    t->eval();
    t->clk = 1;
    t->eval();
  }
  t->reset = 0;
  memset(mem, 0, sizeof(mem));

  // A: disjoint halves of two rows in one cycle
  {
    clear_rows({5, 9});
    Line a = mk(1, 5, 0), b = mk(2, 9, 1);
    obs = Obs();
    send(&a, &b);
    idle(6);
    expect_line(a, false);
    expect_line(b, false);
    CHECK(obs.fires == 1 && obs.duals == 1, "A: %d writes, %d dual (expected one dual write)", obs.fires, obs.duals);
    check_row(5, "A");
    check_row(9, "A");
  }
  // B: one half twice: two writes, the older first, channel 0 on a tie
  {
    clear_rows({12, 20, 30, 31});
    Line a = mk(10, 12, 0), b = mk(11, 20, 0);
    obs = Obs();
    send(&a, &b);
    idle(6);
    expect_line(a, false);
    expect_line(b, false);
    CHECK(obs.fires == 2 && obs.duals == 0 && obs.conflicts >= 1, "B: %d writes, %d dual, %d conflicts", obs.fires,
          obs.duals, obs.conflicts);
    CHECK(!obs.first_tags.empty() && obs.first_tags[0] == 10, "B: tie: first write tag %d, expected 10",
          obs.first_tags.empty() ? -1 : obs.first_tags[0]);
    check_row(12, "B");
    check_row(20, "B");
    Line c = mk(21, 30, 1), d = mk(20, 31, 1);
    obs = Obs();
    send(nullptr, &c);
    send(&d, nullptr);
    idle(6);
    expect_line(c, false);
    expect_line(d, false);
    CHECK(obs.fires == 2 && !obs.first_tags.empty() && obs.first_tags[0] == 21,
          "B: older (channel 1) first: %d writes, first tag %d", obs.fires, obs.first_tags.empty() ? -1 : obs.first_tags[0]);
    check_row(30, "B");
    check_row(31, "B");
  }
  // C: the 128 B swizzle: row 44 (key 4) moves half 0 to half 1; row 45 (key 5) half 1 to half 0, chunks permuted
  {
    clear_rows({44, 45});
    t->ctx_swz = 2;
    Line a = mk(30, 44, 0, 1), b = mk(31, 45, 1, 1);
    obs = Obs();
    send(&a, &b);
    idle(6);
    expect_line(a, true);
    expect_line(b, true);
    CHECK(obs.fires == 1 && obs.duals == 1, "C: %d writes, %d dual (expected one dual write)", obs.fires, obs.duals);
    check_row(44, "C");
    check_row(45, "C");
    t->ctx_swz = 0;
  }
  // D: a full-row write
  {
    uint8_t r[128];
    for (int b = 0; b < 128; ++b) {
      r[b] = uint8_t(0xa5 ^ b);
    }
    raw_write(50, r, true);
    check_row(50, "D");
  }
  // E: a stalled port: each channel holds two lines, takes no third, and loses none
  {
    clear_rows({60, 61, 62, 63, 64, 65});
    t->stall = 1;
    Line a = mk(40, 60, 0), b = mk(41, 61, 1), c = mk(42, 62, 0), d = mk(43, 63, 1), e = mk(44, 64, 0);
    obs = Obs();
    send(&a, &b);
    send(&c, &d);
    idle(3);
    set_lane(0, &e);
    int took = 0;
    for (int n = 0; n < 5; ++n) {
      took |= step() & 1;
    }
    CHECK(!took && obs.fires == 0, "E: a third line taken (%d) or a write under stall (%d)", took, obs.fires);
    t->stall = 0;
    for (int n = 0; n < 20 && t->lane_valid; ++n) {
      if (step() & 1) {
        set_lane(0, nullptr);
      }
    }
    idle(8);
    for (const Line *x : {&a, &b, &c, &d, &e}) {
      expect_line(*x, false);
    }
    CHECK(obs.fires == 3 && obs.duals == 2, "E: %d writes, %d dual (expected 3 and 2)", obs.fires, obs.duals);
    for (int r = 60; r <= 64; ++r) {
      check_row(r, "E");
    }
  }
  // F: a line shorter than 64 bytes takes the generic channel
  {
    Line a = mk(50, 70, 0, 0, 32);
    obs = Obs();
    send(&a, nullptr);
    idle(4);
    CHECK(obs.gens >= 1 && obs.fires == 0, "F: generic %d, writes %d", obs.gens, obs.fires);
  }
  // G: the last lines of two contexts write in two cycles, each completing its context
  {
    clear_rows({72, 73});
    t->ctx_last = 3;
    Line a = mk(60, 72, 0, 0), b = mk(61, 73, 1, 1);
    obs = Obs();
    send(&a, &b);
    idle(6);
    t->ctx_last = 0;
    expect_line(a, false);
    expect_line(b, false);
    CHECK(obs.fires == 2 && obs.duals == 0 && obs.lasts == 2, "G: %d writes, %d dual, %d last", obs.fires, obs.duals,
          obs.lasts);
    check_row(72, "G");
    check_row(73, "G");
  }

  delete t;
  if (fails) {
    printf("FAILED: %d checks\n", fails);
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
