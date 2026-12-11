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

// VX_tex_bc7_dec and VX_tex_bc6_dec (the BPTC decoders, combinational and
// fully pipelined) against the golden model (gfx_tex::BcDecodeBc7/Bc6), bit for
// bit: random blocks of every BC7 mode 0-7 and the reserved mode, every BC6H
// mode (14) and the four reserved codes, unsigned and signed, every texel, so
// every partition of each mode is walked; plus the blocks' extremes (all-zero
// and all-one fields).

#include "VVX_tex_bptc_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <gfx_frag_tex.h>
#include <gfx_tex_bc.h>

static VVX_tex_bptc_top *dut;
static uint64_t rng = 0x13198a2e03707344ull;
static uint64_t rnd64() {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return rng;
}

struct In {
  uint8_t b7[16], b6[16];
  uint32_t t;
  bool sign;
  uint32_t want7;
  uint64_t want6;
};

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VVX_tex_bptc_top;
  static const uint8_t M6[18] = {0x00, 0x01, 0x02, 0x06, 0x0a, 0x0e, 0x12, 0x16, 0x1a, 0x1e, 0x03, 0x07, 0x0b, 0x0f,
                                 0x13, 0x17, 0x1b, 0x1f};
  std::deque<In> q;
  long err7c = 0, err7p = 0, err6c = 0, err6p = 0, n = 0;
  const long N = 3000000;
  for (long it = 0; it < N + 8; ++it) {
    In x{};
    uint64_t lo = rnd64(), hi = rnd64();
    const uint32_t kind = (uint32_t)(rnd64() % 64);
    if (kind == 0) {
      lo = 0;
      hi = 0;
    } else if (kind == 1) {
      lo = ~0ull;
      hi = ~0ull;
    }
    memcpy(x.b7, &lo, 8);
    memcpy(x.b7 + 8, &hi, 8);
    memcpy(x.b6, x.b7, 16);
    const int mode = (int)(it % 9);
    if (mode < 8) {
      x.b7[0] = (uint8_t)((x.b7[0] & ~((2u << mode) - 1u)) | (1u << mode));
    } else {
      x.b7[0] = 0;
    }
    const uint8_t c6 = M6[(it / 9) % 18];
    x.b6[0] = (uint8_t)((x.b6[0] & ~(c6 < 2 ? 3u : 31u)) | c6);
    x.t = (uint32_t)((it / 162) & 15) ^ (uint32_t)(rnd64() & 15);
    x.sign = rnd64() & 1;
    x.want7 = gfx_tex::BcDecodeBc7(x.b7, x.t);
    uint16_t r6[3];
    gfx_tex::BcDecodeBc6(x.b6, x.t, x.sign, r6);
    x.want6 = (uint64_t)r6[0] | ((uint64_t)r6[1] << 16) | ((uint64_t)r6[2] << 32);
    for (int w = 0; w < 4; ++w) {
      uint32_t a, b;
      memcpy(&a, x.b7 + 4 * w, 4);
      memcpy(&b, x.b6 + 4 * w, 4);
      dut->blk7[w] = a;
      dut->blk6[w] = b;
    }
    dut->t = x.t;
    dut->sign = x.sign;
    dut->clk = 0;
    dut->eval();
    // the combinational forms answer now
    if (it < N) {
      ++n;
      if (dut->rgba_c != x.want7 && err7c++ < 5) {
        printf("BC7 mode %d t %u rtl %08x golden %08x\n", mode, x.t, dut->rgba_c, x.want7);
      }
      if ((uint64_t)dut->rgb_c != x.want6 && err6c++ < 5) {
        printf("BC6 code %02x t %u s %d rtl %012llx golden %012llx\n", c6, x.t, x.sign,
               (unsigned long long)dut->rgb_c, (unsigned long long)x.want6);
      }
    }
    dut->clk = 1;
    dut->eval();
    q.push_back(x);
    // the pipelined forms: BC7 four registers, BC6H BC6_PLAT (6, or 7 with
    // the TEX_XCUTS product cut; the last one's result shows once the clock
    // edge that loads it has passed)
    static_assert(BC6_PLAT >= 4, "the queue pops at the BC6H depth");
    if (q.size() >= 4) {
      const In &e = q[q.size() - 4];
      if (dut->rgba_p != e.want7 && err7p++ < 5) {
        printf("BC7 pipelined: rtl %08x golden %08x\n", dut->rgba_p, e.want7);
      }
    }
    if (q.size() >= BC6_PLAT) {
      const In &e = q[q.size() - BC6_PLAT];
      if ((uint64_t)dut->rgb_p != e.want6 && err6p++ < 5) {
        printf("BC6 pipelined: rtl %012llx golden %012llx\n", (unsigned long long)dut->rgb_p, (unsigned long long)e.want6);
      }
      q.pop_front();
    }
  }
  printf("tex_bptc: %ld blocks x texel; BC7 %ld / %ld mismatches (combinational / pipelined), BC6H %ld / %ld\n",
         n, err7c, err7p, err6c, err6p);
  delete dut;
  if (err7c || err7p || err6c || err6p) {
    printf("FAILED\n");
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
