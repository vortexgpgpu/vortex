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

// VX_tex_decode (the decoder at the tcache response) against the golden model,
// bit for bit: every format the unit reads with the TEX format extension -- the
// FF colour and depth formats (the legacy expand, the raw depth texel), the
// narrow formats (TexFmtDecodeNarrow) and the wide formats in both channel
// pairs (TexFmtDecodeWide), BC6H and BC7 included (VX_CFG_TEX_FMT_BPTC_ENABLE) -- on random 16-byte words at every texel offset,
// block texel and block half, plus specials: half NaNs/infinities/subnormals
// and both zeros, the packed floats' NaN/infinity codes, -128 snorm, every
// byte value of the 8-bit formats. The one-pair (32-bit) and the pair-buffer
// (64-bit, both pairs) forms are checked on every tap.

#include "VVX_tex_decode_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gfx_frag_tex.h>
#include <vector>

static VVX_tex_decode_top *dut;
static uint64_t checks = 0;
static int errors = 0;
static uint64_t rng = 0x243f6a8885a308d3ull;
static uint32_t rnd32() {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return (uint32_t)rng;
}

struct Tap {
  uint32_t fmt, meta, line[4];
  uint32_t want32;
  uint64_t want64;
};
static std::vector<Tap> inflight; // expected results, in issue order

static void tick() {
  dut->clk = 0;
  dut->eval();
  dut->clk = 1;
  dut->eval();
}

static uint32_t expect_narrow(uint32_t fmt, const uint8_t *p, uint32_t sub, uint32_t stride) {
  uint32_t w[4] = {0, 0, 0, 0};
  memcpy(w, p, 16);
  if (fmt == VX_TEX_FORMAT_D16 || fmt == VX_TEX_FORMAT_D32F || fmt == VX_TEX_FORMAT_D24) {
    uint32_t v = 0;
    memcpy(&v, p, stride);
    return v;
  }
  return gfx_tex::TexFmtDecodeNarrow(fmt, w, sub);
}

// issue one tap; compare the results that come out this cycle
static uint32_t cyc = 0;
static uint32_t tag_seq = 0;
static void issue(uint32_t fmt, const uint8_t line[16], uint32_t off, uint32_t sub, uint32_t pair) {
  const bool blk = gfx_tex::TexIsBlockFormat(fmt);
  const uint32_t stride = blk ? gfx_tex::TexBlockBytes(fmt) : gfx_tex::FormatStride(fmt);
  Tap t{};
  t.fmt = fmt;
  t.meta = blk ? ((((off >> 3) & 1u) << 5) | (sub << 1) | pair) : ((off << 2) | pair);
  memcpy(t.line, line, 16);
  uint8_t buf[32] = {0};
  memcpy(buf, line + off, 16 - off);
  const uint32_t cls = gfx_tex::TexFmtClass(fmt);
  if (cls >= gfx_tex::TEX_FMT_CLASS_WIDE2) {
    uint32_t w[4];
    memcpy(w, buf, 16);
    t.want32 = gfx_tex::TexFmtDecodeWide(fmt, w, sub, pair);
    t.want64 = (uint64_t)gfx_tex::TexFmtDecodeWide(fmt, w, sub, 0) | ((uint64_t)gfx_tex::TexFmtDecodeWide(fmt, w, sub, 1) << 32);
  } else {
    t.want32 = expect_narrow(fmt, buf, sub, stride);
    t.want64 = t.want32;
  }
  dut->format = fmt;
  dut->meta = t.meta;
  for (int i = 0; i < 4; ++i) {
    dut->data[i] = t.line[i];
  }
  dut->tag_in = tag_seq & 0xff;
  inflight.push_back(t);
  ++tag_seq;
  tick();
  ++cyc;
  // the 32-bit form returns a tap one cycle after it, the 64-bit form three
  const size_t n = inflight.size();
  if (n >= 1) {
    const Tap &e = inflight[n - 1];
    ++checks;
    if (dut->texel32 != e.want32 || dut->tag32 != ((tag_seq - 1) & 0xff)) {
      if (errors < 20) {
        printf("MISMATCH32 fmt=%u meta=0x%02x line=%08x %08x %08x %08x: rtl 0x%08x, golden 0x%08x\n",
               e.fmt, e.meta, e.line[0], e.line[1], e.line[2], e.line[3], dut->texel32, e.want32);
      }
      ++errors;
    }
  }
  if (n >= 3) {
    const Tap &e = inflight[n - 3];
    ++checks;
    if (dut->texel64 != e.want64 || dut->tag64 != ((tag_seq - 3) & 0xff)) {
      if (errors < 20) {
        printf("MISMATCH64 fmt=%u meta=0x%02x line=%08x %08x %08x %08x: rtl 0x%016llx, golden 0x%016llx\n",
               e.fmt, e.meta, e.line[0], e.line[1], e.line[2], e.line[3],
               (unsigned long long)dut->texel64, (unsigned long long)e.want64);
      }
      ++errors;
    }
  }
  if (n >= (size_t)TEX_DEC_DEEP) {
    const Tap &e = inflight[n - TEX_DEC_DEEP];
    ++checks;
    if (dut->texeld != e.want64 || dut->tagd != ((tag_seq - TEX_DEC_DEEP) & 0xff)) {
      if (errors < 20) {
        printf("MISMATCHD fmt=%u meta=0x%02x line=%08x %08x %08x %08x: rtl 0x%016llx, golden 0x%016llx\n",
               e.fmt, e.meta, e.line[0], e.line[1], e.line[2], e.line[3],
               (unsigned long long)dut->texeld, (unsigned long long)e.want64);
      }
      ++errors;
    }
  }
  if (inflight.size() > 16) {
    inflight.erase(inflight.begin());
  }
}

static void issue_all(uint32_t fmt, const uint8_t line[16]) {
  const bool blk = gfx_tex::TexIsBlockFormat(fmt);
  const uint32_t stride = blk ? gfx_tex::TexBlockBytes(fmt) : gfx_tex::FormatStride(fmt);
  for (uint32_t off = 0; off < 16; off += stride) {
    for (uint32_t sub = 0; sub < (blk ? 16u : 1u); ++sub) {
      for (uint32_t pair = 0; pair < 2; ++pair) {
        issue(fmt, line, off, sub, pair);
      }
    }
  }
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VVX_tex_decode_top;
  dut->reset = 1;
  for (int i = 0; i < 4; ++i) {
    tick();
  }
  dut->reset = 0;
  std::vector<uint32_t> fmts;
  for (uint32_t f = 0; f <= 6; ++f) {
    fmts.push_back(f); // FF colour
  }
  fmts.push_back(VX_TEX_FORMAT_D16);
  fmts.push_back(VX_TEX_FORMAT_D32F);
  fmts.push_back(VX_TEX_FORMAT_D24);
  for (uint32_t f = 0; f < 128; ++f) {
    const uint32_t c = gfx_tex::TexFmtClass(f);
    if (c == 0) {
      continue;
    }
    fmts.push_back(f);
  }
  uint8_t line[16];
  for (uint32_t f : fmts) {
    // random words
    for (int n = 0; n < 3000; ++n) {
      for (int i = 0; i < 16; ++i) {
        line[i] = (uint8_t)rnd32();
      }
      if (n % 4 == 1) {
        line[0] = line[1]; // BC endpoints equal / colour-mode edges
      }
      issue_all(f, line);
    }
    // every byte value in every byte position, and half/float specials
    for (uint32_t v = 0; v < 256; ++v) {
      memset(line, (int)v, 16);
      issue_all(f, line);
    }
    static const uint16_t sp[] = {0x0000, 0x8000, 0x7c00, 0xfc00, 0x7c01, 0xfe00, 0x7fff, 0x0001,
                                  0x83ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0xbc00, 0x03ff, 0x8001};
    for (uint32_t a = 0; a < 16; ++a) {
      for (uint32_t c = 0; c < 16; ++c) {
        uint16_t h[8];
        for (int i = 0; i < 8; ++i) {
          h[i] = sp[(a + c * i) & 15];
        }
        memcpy(line, h, 16);
        issue_all(f, line);
      }
    }
  }
  for (int i = 0; i < TEX_DEC_DEEP + 1; ++i) {
    issue(0, line, 0, 0, 0); // drain the pipelines
  }
  printf("tex_decode: %llu taps checked over %zu formats, %d mismatches\n", (unsigned long long)checks, fmts.size(), errors);
  delete dut;
  if (errors) {
    printf("FAILED\n");
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
