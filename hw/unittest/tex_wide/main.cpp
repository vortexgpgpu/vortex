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

// VX_tex_wide (the wide filter) against the golden model's tex_wide_apply, bit
// for bit, two lanes a cycle, two- and four-channel forms. Lanes: one and two
// levels (level fraction 0 or not), point and bilinear taps, zero U/V weights;
// tap halves random, or drawn from the specials -- subnormals, both zeros,
// infinities and NaNs (also on zero-weight taps, which must have no effect),
// the largest finite values, mixed signs that cancel. The tap set a lane reads
// is the one the unit fetches (TexCore's need mask), so the filter's "a tap
// takes part iff its weight is nonzero" is checked against it too.

#include "VVX_tex_wide_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <gfx_frag_tex.h>

static VVX_tex_wide_top *dut;
static uint64_t checks = 0, specials = 0, two_level = 0, points = 0;
static int errors = 0;
static uint64_t rng = 0x452821e638d01377ull;
static uint32_t rnd32() {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return (uint32_t)rng;
}

static const uint16_t kSpecial[] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x7bff, 0xfbff,
    0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7c01, 0x7fff, 0x3c00, 0xbc00, 0x3bff, 0xbbff,
    0x0200, 0x8200, 0x5000, 0xd000};

static uint16_t rnd_half(int mode) {
  switch (mode) {
  case 0:
    return (uint16_t)rnd32(); // anything
  case 1: {
    uint16_t h = (uint16_t)rnd32();
    if (((h >> 10) & 31) == 31) {
      h ^= 0x4000;
    }
    return h;
  } // finite
  case 2:
    return kSpecial[rnd32() % (sizeof(kSpecial) / sizeof(kSpecial[0]))];
  case 3:
    return (uint16_t)(rnd32() & 0x83ff); // subnormals and zeros
  default: {
    uint16_t h = (uint16_t)(0x3800 + (rnd32() & 0x7ff));
    return (rnd32() & 1) ? (h | 0x8000) : h;
  } // near 1, mixed signs
  }
}

struct Lane {
  gfx_tex::TexelRequest rq[2];
  uint64_t taps[8];
  uint32_t lodfrac, need, levels;
  bool bil;
  uint32_t want2;
  uint64_t want4;
};

static Lane make_lane() {
  Lane l{};
  l.bil = rnd32() & 3;
  const bool mip = rnd32() & 1;
  l.lodfrac = mip ? ((rnd32() & 3) ? (rnd32() & 0xff) : 0) : 0;
  l.levels = l.lodfrac ? 2 : 1;
  for (int k = 0; k < 2; ++k) {
    auto &r = l.rq[k];
    r.filter = l.bil ? VX_TEX_FILTER_BILINEAR : VX_TEX_FILTER_POINT;
    const uint32_t ma = rnd32() & 7, mb = rnd32() & 7;
    r.alpha = (ma == 0) ? 0 : (ma == 1 ? 255 : (ma == 2 ? 1 : (rnd32() & 0xff)));
    r.beta = (mb == 0) ? 0 : (mb == 1 ? 255 : (mb == 2 ? 1 : (rnd32() & 0xff)));
    if (!l.bil) {
      r.alpha = 0;
      r.beta = 0;
    }
  }
  // TexCore's need mask: the taps the unit fetches
  l.need = 0;
  for (uint32_t k = 0; k < l.levels; ++k) {
    if (!l.bil) {
      l.need |= 1u << (k * 4);
      continue;
    }
    for (uint32_t j = 0; j < 4; ++j) {
      if (((j & 1) && l.rq[k].alpha == 0) || ((j & 2) && l.rq[k].beta == 0)) {
        continue;
      }
      l.need |= 1u << (k * 4 + j);
    }
  }
  const int mode = rnd32() % 5;
  for (int t = 0; t < 8; ++t) {
    uint64_t w = 0;
    for (int c = 0; c < 4; ++c) {
      int m = (rnd32() % 6 == 0) ? 2 : mode;
      w |= (uint64_t)rnd_half(m) << (16 * c);
    }
    // a tap the unit did not fetch holds whatever the fallback read (any bits)
    l.taps[t] = w;
  }
  uint32_t lo[8], hi[8];
  for (int t = 0; t < 8; ++t) {
    lo[t] = (uint32_t)l.taps[t];
    hi[t] = (uint32_t)(l.taps[t] >> 32);
  }
  l.want2 = gfx_tex::tex_wide_apply(l.rq, lo, l.need, l.levels, l.lodfrac);
  l.want4 = (uint64_t)l.want2 | ((uint64_t)gfx_tex::tex_wide_apply(l.rq, hi, l.need, l.levels, l.lodfrac) << 32);
  for (int c = 0; c < 4; ++c) {
    uint16_t h = (uint16_t)(l.want4 >> (16 * c));
    if (((h >> 10) & 31) == 31) {
      ++specials;
    }
  }
  two_level += (l.levels == 2);
  points += !l.bil;
  return l;
}

static void tick() {
  dut->clk = 0;
  dut->eval();
  dut->clk = 1;
  dut->eval();
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VVX_tex_wide_top;
  dut->reset = 1;
  for (int i = 0; i < 4; ++i) {
    tick();
  }
  dut->reset = 0;
  std::deque<std::pair<Lane, Lane>> q;
  // a form of S registers answers after 2S - 1 (two passes)
  const size_t lat2 = 2 * 5 - 1, lat4 = 2 * TEX_WIDE4_STAGES - 1;
  const int N = 2000000;
  for (int n = 0; n < N + (int)lat4; ++n) {
    Lane a = make_lane(), b = make_lane();
    const Lane *ls[2] = {&a, &b};
    uint64_t blends = 0;
    for (int s = 0; s < 2; ++s) {
      const Lane &l = *ls[s];
      for (int t = 0; t < 8; ++t) {
        dut->taps[(s * 8 + t) * 2] = (uint32_t)l.taps[t];
        dut->taps[(s * 8 + t) * 2 + 1] = (uint32_t)(l.taps[t] >> 32);
      }
      uint64_t bl = 0;
      for (int k = 0; k < 2; ++k) {
        bl |= (uint64_t)(l.rq[k].alpha | (l.rq[k].beta << 8)) << (16 * k);
      }
      blends |= bl << (32 * s);
    }
    dut->blends = blends;
    dut->lodfrac = a.lodfrac | (b.lodfrac << 8);
    dut->bilinear = (a.bil ? 1 : 0) | (b.bil ? 2 : 0);
    dut->tag_in = n & 0xff;
    // either level's pass first (the hi channel pair takes the other order)
    dut->swap = (n >> 1) & 1;
    q.push_back({a, b});
    tick();
    // the two-channel form has five registers, the four-channel form TEX_WIDE4_STAGES
    for (int form = 0; form < 2; ++form) {
      const size_t lat = form ? lat4 : lat2;
      if (q.size() < lat) {
        continue;
      }
      const auto &e = q[q.size() - lat];
      const Lane *es[2] = {&e.first, &e.second};
      for (int s = 0; s < 2; ++s) {
        ++checks;
        bool bad;
        uint64_t got, want;
        if (form == 0) {
          got = (uint32_t)(dut->result2 >> (32 * s));
          want = es[s]->want2;
          bad = got != want || dut->tag2 != ((n - (int)(lat2 - 1)) & 0xff);
        } else {
          got = (uint64_t)dut->result4[s * 2] | ((uint64_t)dut->result4[s * 2 + 1] << 32);
          want = es[s]->want4;
          bad = got != want || dut->tag4 != ((n - (int)(lat4 - 1)) & 0xff);
        }
        if (bad) {
          if (errors < 20) {
            const Lane &l = *es[s];
            printf("MISMATCH form %d lane bil=%d levels=%u frac=%u a0=%u b0=%u a1=%u b1=%u need=0x%02x taps:",
                   form, l.bil, l.levels, l.lodfrac, l.rq[0].alpha, l.rq[0].beta, l.rq[1].alpha, l.rq[1].beta, l.need);
            for (int t = 0; t < 8; ++t) {
              printf(" %016llx", (unsigned long long)l.taps[t]);
            }
            printf(" rtl %016llx golden %016llx\n", (unsigned long long)got, (unsigned long long)want);
          }
          ++errors;
        }
      }
    }
    if (q.size() == lat4) {
      q.pop_front();
    }
  }
  printf("tex_wide: %llu lane results checked (%llu two-level lanes, %llu point lanes, %llu inf/NaN channels), %d mismatches\n",
         (unsigned long long)checks, (unsigned long long)two_level, (unsigned long long)points,
         (unsigned long long)specials, errors);
  delete dut;
  if (errors) {
    printf("FAILED\n");
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
