// Copyright © 2019-2026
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

// Functional test for VX_serial_div as VX_alu_muldiv builds it, two lanes at
// once: the 64-bit and 32-bit dividers against the RISC-V DIV/DIVU/REM/REMU
// definitions,
// including division by zero, the signed overflow and operands whose bit 31
// differs from their sign bit. Random and edge operands; one operation at a
// time through strobe/busy, both lanes at once; the step count is reported.

#include "VVX_serial_div_lanes_top.h"
#include "vl_simulator.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

typedef unsigned __int128 u128;
typedef __int128 s128;

// bit fields of Verilator's wide ports (lane i of a packed array at [W*i +: W])
template <typename T>
static void set_bits(T &w, int pos, int width, u128 v) {
  for (int b = 0; b < width; ++b, ++pos) {
    uint32_t bit = uint32_t((v >> b) & 1);
    w[pos / 32] = (w[pos / 32] & ~(1u << (pos % 32))) | (bit << (pos % 32));
  }
}
template <typename T>
static u128 get_bits(const T &w, int pos, int width) {
  u128 v = 0;
  for (int b = 0; b < width; ++b, ++pos) {
    v |= u128((w[pos / 32] >> (pos % 32)) & 1) << b;
  }
  return v;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  size_t n = 200000;
  if (argc > 1) {
    n = std::strtoull(argv[1], nullptr, 0);
  }

  vl_simulator<VVX_serial_div_lanes_top> sim;
  std::mt19937_64 rng(0x5E41A1u);
  const uint64_t edges[] = {0, 1, 2, 3, 0x7fffffffull, 0x80000000ull, 0xffffffffull, 0x100000000ull,
                            0x7fffffffffffffffull, 0x8000000000000000ull, ~0ull, ~1ull,
                            0x00000000ffffffffull, 0x0000000080000000ull, 0xffffffff80000000ull,
                            0x80000000ffffffffull, 0x123456789abcdef0ull};
  const int ne = sizeof(edges) / sizeof(edges[0]);
  auto operand = [&](size_t i) -> uint64_t {
    switch (i % 5) {
    case 0:
      return edges[rng() % ne];
    case 1:
      return rng() & ((1ull << (rng() % 64)) - 1); // small magnitudes
    default:
      return rng();
    }
  };

  sim->div_strobe = 0;
  sim->div_signed = 0;
  sim->div32_strobe = 0;
  sim->div32_signed = 0;
  uint64_t ticks = sim.reset(0);

  size_t errors = 0, divs = 0, div_steps = 0, div32_steps = 0;
  for (size_t i = 0; i < n; ++i) {
    // ---- divide
    {
      bool sgn = rng() & 1;
      uint64_t nn[2], dd[2];
      for (int l = 0; l < 2; ++l) {
        nn[l] = operand(i + 1 + l);
        dd[l] = (i % 7 == 3) ? 0 : (i % 11 == 5 ? ~0ull : operand(i + 3 + l));
        if (i % 13 == 6) {
          nn[l] = 0x8000000000000000ull;
          dd[l] = ~0ull;
        } // signed overflow
      }
      for (int l = 0; l < 2; ++l) {
        set_bits(sim->div_n, 64 * l, 64, nn[l]);
        set_bits(sim->div_d, 64 * l, 64, dd[l]);
      }
      sim->div_signed = sgn;
      sim->div_strobe = 1;
      ticks = sim.step(ticks, 2);
      sim->div_strobe = 0;
      size_t steps = 0;
      while (sim->div_busy) {
        ticks = sim.step(ticks, 2);
        ++steps;
        if (steps > 200) {
          break;
        }
      }
      div_steps = steps;
      for (int l = 0; l < 2; ++l) {
        uint64_t q, r;
        if (dd[l] == 0) {
          q = ~0ull;
          r = nn[l];
        } else if (sgn) {
          int64_t a = int64_t(nn[l]), b = int64_t(dd[l]);
          if (a == INT64_MIN && b == -1) {
            q = uint64_t(a);
            r = 0;
          } else {
            q = uint64_t(a / b);
            r = uint64_t(a % b);
          }
        } else {
          q = nn[l] / dd[l];
          r = nn[l] % dd[l];
        }
        uint64_t gq = uint64_t(get_bits(sim->div_q, 64 * l, 64));
        uint64_t gr = uint64_t(get_bits(sim->div_r, 64 * l, 64));
        if (gq != q || gr != r) {
          if (errors < 16) {
            printf("MISMATCH div s=%d lane=%d n=%016llx d=%016llx: got q=%016llx r=%016llx exp q=%016llx r=%016llx\n",
                   int(sgn), l, (unsigned long long)nn[l], (unsigned long long)dd[l],
                   (unsigned long long)gq, (unsigned long long)gr, (unsigned long long)q, (unsigned long long)r);
          }
          ++errors;
        }
      }
      ++divs;
    }
    // ---- 32-bit divide
    {
      bool sgn = rng() & 1;
      uint32_t nn[2], dd[2];
      for (int l = 0; l < 2; ++l) {
        nn[l] = uint32_t(operand(i + 2 + l) >> ((rng() & 1) * 32));
        dd[l] = (i % 7 == 2) ? 0 : (i % 11 == 4 ? ~0u : uint32_t(operand(i + 4 + l) >> ((rng() & 1) * 32)));
        if (i % 13 == 7) {
          nn[l] = 0x80000000u;
          dd[l] = ~0u;
        } // signed overflow
      }
      // two 32-bit lanes fit one 64-bit Verilator port
      sim->div32_n = (uint64_t(nn[1]) << 32) | nn[0];
      sim->div32_d = (uint64_t(dd[1]) << 32) | dd[0];
      sim->div32_signed = sgn;
      sim->div32_strobe = 1;
      ticks = sim.step(ticks, 2);
      sim->div32_strobe = 0;
      size_t steps = 0;
      while (sim->div32_busy) {
        ticks = sim.step(ticks, 2);
        ++steps;
        if (steps > 200) {
          break;
        }
      }
      div32_steps = steps;
      for (int l = 0; l < 2; ++l) {
        uint32_t q, r;
        if (dd[l] == 0) {
          q = ~0u;
          r = nn[l];
        } else if (sgn) {
          int32_t a = int32_t(nn[l]), b = int32_t(dd[l]);
          if (a == INT32_MIN && b == -1) {
            q = uint32_t(a);
            r = 0;
          } else {
            q = uint32_t(a / b);
            r = uint32_t(a % b);
          }
        } else {
          q = nn[l] / dd[l];
          r = nn[l] % dd[l];
        }
        uint32_t gq = uint32_t(sim->div32_q >> (32 * l));
        uint32_t gr = uint32_t(sim->div32_r >> (32 * l));
        if (gq != q || gr != r) {
          if (errors < 16) {
            printf("MISMATCH div32 s=%d lane=%d n=%08x d=%08x: got q=%08x r=%08x exp q=%08x r=%08x\n",
                   int(sgn), l, nn[l], dd[l], gq, gr, q, r);
          }
          ++errors;
        }
      }
    }
  }
  printf("checked=%zu divs, %zu div32s (x2 lanes); div busy %zu cycles, div32 busy %zu cycles; errors=%zu\n",
         divs, divs, div_steps, div32_steps, errors);
  printf("%s\n", errors ? "FAILED" : "PASSED");
  return errors ? 1 : 0;
}
