// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// vx_wmma decode under register windows.
//
// rd, rs1 and rs2 name the first registers of the C/D, A and B groups, each
// widened by its field's window. C/D and B start at 0 mod 4, A at 2 mod 4,
// every group stays inside its window, and a group holding x0 is illegal,
// whether a sticky vx_rwin or a one-shot vx_rpfx set the window (field 0 is
// legal only under a non-zero window). The windows come from real vx_rwin /
// vx_rpfx words through Decoder::decode_rwin, as the core's decode stage
// takes them. The decoder's other x0 tests (a CSR write, a barrier arrive)
// take the windowed field as well.

#include <cstdint>
#include <cstdio>

#include "decode.h"
#include "fragment_layout.h"
#include "instr.h"
#include "tensor_cfg.h"

using namespace vortex;

namespace {

int failures = 0;

// vx_rwin (funct7 1) or vx_rpfx (funct7 2): one window per field.
uint32_t window_op(uint32_t funct7, uint32_t w_rd, uint32_t w_rs1,
                   uint32_t w_rs2, uint32_t w_rs3) {
  return (funct7 << 25) | (w_rs2 << 20) | (w_rs1 << 15) | (w_rs3 << 12) |
         (w_rd << 7) | uint32_t(Opcode::EXT3);
}

uint32_t win_of(uint32_t code) {
  auto op = Decoder::decode_rwin(code);
  return op.valid ? op.win : ~0u;
}

struct Wmma {
  uint32_t rd, rs1, rs2;
  uint32_t fmt_s = tensor::fp16::id;
  uint32_t sparse = 0;
  uint32_t funct3 = 0;
};

// vx_wmma: custom-0, funct7 = {1, sparse, fmt_s}.
uint32_t encode(const Wmma &w) {
  uint32_t funct7 = 0x40 | (w.sparse << 5) | w.fmt_s;
  return (funct7 << 25) | (w.rs2 << 20) | (w.rs1 << 15) | (w.funct3 << 12) |
         (w.rd << 7) | 0x0b;
}

bool is_illegal(const Instr &instr) {
  auto op = instr.get_op_type();
  return std::holds_alternative<BrType>(op) &&
         std::get<BrType>(op) == BrType::ILLEGAL;
}

// want_c < 0: illegal; otherwise the C/D, A and B group bases.
void expect(Decoder &dec, const char *what, uint32_t win, const Wmma &w,
            int want_c, int want_a = 0, int want_b = 0) {
  auto instr = dec.decode(encode(w), 0, win);
  bool illegal = is_illegal(*instr);
  if (want_c < 0) {
    if (!illegal) {
      printf("FAILED: %s: decoded, expected illegal\n", what);
      ++failures;
    }
    return;
  }
  if (illegal) {
    printf("FAILED: %s: illegal, expected x%d, x%d, x%d\n", what, want_c,
           want_a, want_b);
    ++failures;
    return;
  }
  uint32_t c = instr->get_dest_reg().idx;
  uint32_t a = instr->get_src_reg(0).idx;
  uint32_t b = instr->get_src_reg(1).idx;
  if (c != uint32_t(want_c) || a != uint32_t(want_a) || b != uint32_t(want_b)) {
    printf("FAILED: %s: groups at x%u, x%u, x%u, expected x%d, x%d, x%d\n",
           what, c, a, b, want_c, want_a, want_b);
    ++failures;
  }
}

} // namespace

int main() {
  PoolAllocator<Instr, 64> pool;
  auto dec = SimPlatform::instance().create_object<Decoder>("decoder", pool);

  uint32_t pfx111 = win_of(window_op(2, 1, 1, 1, 0));
  uint32_t pfx011 = win_of(window_op(2, 0, 1, 1, 0));
  uint32_t pfx110 = win_of(window_op(2, 1, 1, 0, 0));
  uint32_t rwin111 = win_of(window_op(1, 1, 1, 1, 0));
  uint32_t pfx212 = win_of(window_op(2, 2, 1, 2, 0));

  // Groups in window 1: C/D at x32, A at x42, B at x56.
  expect(*dec, "fixed map, vx_rpfx", pfx111, {0, 10, 24}, 32, 42, 56);
  expect(*dec, "fixed map, vx_rwin", rwin111, {0, 10, 24}, 32, 42, 56);
  expect(*dec, "windows 2/1/2", pfx212, {8, 22, 16}, 72, 54, 80);
  expect(*dec, "window 0 groups off x0", 0, {8, 2, 16}, 8, 2, 16);
  // No group may hold x0.
  expect(*dec, "C at x0, no window", 0, {0, 10, 24}, -1);
  expect(*dec, "C at x0, vx_rpfx windows on rs1/rs2 only", pfx011, {0, 10, 24}, -1);
  expect(*dec, "B at x0, vx_rpfx rs2 window 0", pfx110, {8, 10, 0}, -1);
  expect(*dec, "B field 0 in window 1", pfx111, {8, 10, 0}, 40, 42, 32);
  // Bank residues and window bounds.
  expect(*dec, "C at 2 mod 4", pfx111, {2, 10, 24}, -1);
  expect(*dec, "A at 0 mod 4", pfx111, {0, 8, 24}, -1);
  expect(*dec, "B at 2 mod 4", pfx111, {0, 10, 26}, -1);
  // At XLEN 64 a dense group is half as long (fragment_layout.h): C/D and A
  // are 4 registers, so C/D at field 28 and A at field 26 fit their windows.
  if (frag::kPacked) {
    expect(*dec, "C at field 28, packed", pfx111, {28, 10, 16}, 60, 42, 48);
    expect(*dec, "A at field 26, packed", pfx111, {0, 26, 16}, 32, 58, 48);
  } else {
    expect(*dec, "C crosses its window", pfx111, {28, 10, 16}, -1);
    expect(*dec, "A crosses its window", pfx111, {0, 26, 16}, -1);
  }
  expect(*dec, "A at field 30 crosses its window", pfx111, {0, 30, 16}, -1);
  Wmma sp_c{28, 10, 16};
  sp_c.sparse = 1;
  expect(*dec, "sparse C crosses its window", pfx111, sp_c, -1);
  // The MMA range (funct7 64..127) is illegal outside funct3 0 and 1.
  for (uint32_t f3 = 2; f3 < 8; ++f3) {
    Wmma w{0, 10, 24};
    w.funct3 = f3;
    expect(*dec, "funct3 2..7", pfx111, w, -1);
  }
  // Format codes no format has are reserved.
  for (uint32_t f : {6u, 7u, 13u, 14u, 15u, 21u, 31u}) {
    Wmma w{0, 10, 24};
    w.fmt_s = f;
    expect(*dec, "reserved fmt_s", pfx111, w, -1);
  }
  Wmma sp{0, 10, 24};
  sp.sparse = 1;
  expect(*dec, "sparse A", pfx111, sp, 32, 42, 56);
  // The fixed-register form (funct7 2, funct3 0: rd = fmt_d, rs1 = fmt_s,
  // rs2 = flags) is gone: it traps, dense or sparse, under any window.
  for (uint32_t flags : {0u, 1u}) {
    uint32_t code = (2u << 25) | (flags << 20) | (tensor::fp16::id << 15) |
                    (0u << 12) | (tensor::fp32::id << 7) | 0x0b;
    if (!is_illegal(*dec->decode(code, 0, 0)) || !is_illegal(*dec->decode(code, 0, pfx111))) {
      printf("FAILED: fixed-register vx_wmma (flags %u) decoded, expected illegal\n", flags);
      ++failures;
    }
  }

  // Zero-register tests take the windowed field: field 0 under window 1 is
  // x32. csrrs x5, cycle, x32 writes, so it is illegal on the read-only CSR;
  // csrrs x5, cycle, x0 and csrrsi x5, cycle, 0 (an immediate, not windowed)
  // only read. vx_bar x32, ... arrives; vx_bar x0, ... waits.
  {
    const uint32_t rs1_w1 = win_of(window_op(2, 0, 1, 0, 0));
    const uint32_t rd_w1 = win_of(window_op(2, 1, 0, 0, 0));
    const uint32_t csrrs = (0xC00u << 20) | (0u << 15) | (2u << 12) | (5u << 7) | 0x73;
    const uint32_t csrrsi = (0xC00u << 20) | (0u << 15) | (6u << 12) | (5u << 7) | 0x73;
    if (is_illegal(*dec->decode(csrrs, 0, 0))) {
      printf("FAILED: csrrs x5, cycle, x0 illegal, expected a read\n");
      ++failures;
    }
    if (!is_illegal(*dec->decode(csrrs, 0, rs1_w1))) {
      printf("FAILED: csrrs x5, cycle, x32 decoded, expected illegal (a write)\n");
      ++failures;
    }
    if (is_illegal(*dec->decode(csrrsi, 0, rs1_w1))) {
      printf("FAILED: csrrsi x5, cycle, 0 under an rs1 window illegal, expected a read\n");
      ++failures;
    }
    // vx_bar: custom-0 (EXT1), funct7 0, funct3 6
    const uint32_t bar = (0u << 25) | (6u << 20) | (5u << 15) | (6u << 12) | (0u << 7) | 0x0b;
    auto arrive = [&](uint32_t win) {
      auto instr = dec->decode(bar, 0, win);
      return !is_illegal(*instr) && std::get<IntrWctlArgs>(instr->get_args()).is_bar_arrive;
    };
    if (arrive(0) || !arrive(rd_w1)) {
      printf("FAILED: vx_bar arrive: rd x0 %d (expected 0), rd x32 %d (expected 1)\n",
             arrive(0), arrive(rd_w1));
      ++failures;
    }
  }

  if (failures != 0) {
    printf("%d failure(s)\n", failures);
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
