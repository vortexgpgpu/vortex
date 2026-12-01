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

// VX_tex_bc15_dec against the golden model, bit for bit: every texel of random
// BC1/BC1A/BC2/BC3/BC4/BC4SN/BC5/BC5SN blocks (and their sRGB twins' 8-bit
// values), every BC1 colour-mode boundary (c0 vs c1), and every pair of BC4
// endpoints (unsigned and signed) at all eight ramp indices.

#include "VVX_tex_bc15_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gfx_frag_tex.h>
#include <gfx_tex_bc.h>

static VVX_tex_bc15_top *dut;
static uint64_t checks = 0;
static int errors = 0;
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd32() {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return (uint32_t)rng;
}

static void check(uint32_t fmt, const uint32_t w[4], uint32_t t) {
  dut->format = fmt;
  for (int i = 0; i < 4; ++i) {
    dut->block[i] = w[i];
  }
  dut->sub = t;
  dut->eval();
  uint32_t want_rgba = 0, want_half = 0, got;
  bool rgba = true;
  switch (fmt) {
  case VX_TEX_FORMAT_BC1:
  case VX_TEX_FORMAT_BC1_SRGB:
    want_rgba = gfx_tex::BcDecodeBc1(w, t, false);
    break;
  case VX_TEX_FORMAT_BC1A:
  case VX_TEX_FORMAT_BC1A_SRGB:
    want_rgba = gfx_tex::BcDecodeBc1(w, t, true);
    break;
  case VX_TEX_FORMAT_BC2:
  case VX_TEX_FORMAT_BC2_SRGB:
    want_rgba = gfx_tex::BcDecodeBc2(w, t);
    break;
  case VX_TEX_FORMAT_BC3:
  case VX_TEX_FORMAT_BC3_SRGB:
    want_rgba = gfx_tex::BcDecodeBc3(w, t);
    break;
  default:
    rgba = false;
    want_half = gfx_tex::TexFmtDecodeWide(fmt, w, t, 0);
    break;
  }
  got = rgba ? dut->rgba8 : dut->rg_half;
  const uint32_t want = rgba ? want_rgba : want_half;
  ++checks;
  if (got != want) {
    if (errors < 16) {
      std::printf("MISMATCH fmt=%u t=%u block=%08x %08x %08x %08x: rtl 0x%08x, golden 0x%08x\n",
                  fmt, t, w[0], w[1], w[2], w[3], got, want);
    }
    ++errors;
  }
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VVX_tex_bc15_top;
  const uint32_t fmts[] = {VX_TEX_FORMAT_BC1, VX_TEX_FORMAT_BC1A, VX_TEX_FORMAT_BC2, VX_TEX_FORMAT_BC3,
                           VX_TEX_FORMAT_BC1_SRGB, VX_TEX_FORMAT_BC1A_SRGB, VX_TEX_FORMAT_BC2_SRGB,
                           VX_TEX_FORMAT_BC3_SRGB, VX_TEX_FORMAT_BC4, VX_TEX_FORMAT_BC4SN,
                           VX_TEX_FORMAT_BC5, VX_TEX_FORMAT_BC5SN};
  uint32_t w[4];
  // random blocks, every texel
  for (uint32_t f : fmts) {
    for (int n = 0; n < 20000; ++n) {
      for (int i = 0; i < 4; ++i) {
        w[i] = rnd32();
      }
      if (n & 1) {
        w[0] = (w[0] & 0xffff0000u) | ((w[0] & 0xffu) * 0x101u); // equal endpoints / c0 == c1
      }
      for (uint32_t t = 0; t < 16; ++t) {
        check(f, w, t);
      }
    }
  }
  // BC4/BC5: every endpoint pair, texels 0..7 on ramp indices 0..7
  const uint64_t idx = 0 | (1ull << 3) | (2ull << 6) | (3ull << 9) | (4ull << 12) | (5ull << 15) | (6ull << 18) | (7ull << 21);
  for (uint32_t e0 = 0; e0 < 256; ++e0) {
    for (uint32_t e1 = 0; e1 < 256; ++e1) {
      const uint64_t b = e0 | (e1 << 8) | (idx << 16);
      w[0] = (uint32_t)b;
      w[1] = (uint32_t)(b >> 32);
      w[2] = w[0] ^ 0x5a5a;
      w[3] = w[1];
      for (uint32_t t = 0; t < 8; ++t) {
        check(VX_TEX_FORMAT_BC4, w, t);
        check(VX_TEX_FORMAT_BC4SN, w, t);
        check(VX_TEX_FORMAT_BC5SN, w, t);
      }
    }
  }
  // BC1: colour modes around c0 == c1, all four indices
  for (int n = 0; n < 200000; ++n) {
    const uint32_t c0 = rnd32() & 0xffff;
    const uint32_t c1 = (n % 3 == 0) ? c0 : ((n % 3 == 1) ? ((c0 + 1) & 0xffff) : ((c0 - 1) & 0xffff));
    w[0] = c0 | (c1 << 16);
    w[1] = 0xe4e4e4e4u;
    w[2] = rnd32();
    w[3] = rnd32();
    for (uint32_t t = 0; t < 4; ++t) {
      check(VX_TEX_FORMAT_BC1, w, t);
      check(VX_TEX_FORMAT_BC1A, w, t);
    }
  }
  std::printf("tex_bc15: %llu texels checked, %d mismatches\n", (unsigned long long)checks, errors);
  delete dut;
  if (errors) {
    std::printf("FAILED\n");
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
