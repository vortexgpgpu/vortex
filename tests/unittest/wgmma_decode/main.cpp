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

// vx_wgmma decode under register windows.
//
// The rd field names the first register of the C/D group, widened by the rd
// window. A group at x0 is illegal, so rd field 0 is legal only under a
// non-zero rd window, whether a sticky vx_rwin or a one-shot vx_rpfx set it.
// The windows come from real vx_rwin / vx_rpfx words through
// Decoder::decode_rwin, as the core's decode stage takes them.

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

// vx_wgmma (funct3 1), A in shared memory, 8-word group.
uint32_t wgmma_r(uint32_t rd, uint32_t funct3 = 1,
                 uint32_t fmt_s = tensor::fp16::id) {
  uint32_t funct7 = 0x40 | fmt_s;
  uint32_t rs2 = 1u << 3;
  return (funct7 << 25) | (rs2 << 20) | (funct3 << 12) | (rd << 7) | 0x0b;
}

bool is_illegal(const Instr &instr) {
  auto op = instr.get_op_type();
  return std::holds_alternative<BrType>(op) &&
         std::get<BrType>(op) == BrType::ILLEGAL;
}

void expect(Decoder &dec, const char *what, uint32_t win, uint32_t rd,
            int want_reg, uint32_t funct3 = 1,
            uint32_t fmt_s = tensor::fp16::id) {
  auto instr = dec.decode(wgmma_r(rd, funct3, fmt_s), 0, win);
  bool illegal = is_illegal(*instr);
  if (want_reg < 0) {
    if (!illegal) {
      printf("FAILED: %s: decoded, expected illegal\n", what);
      ++failures;
    }
    return;
  }
  if (illegal || instr->get_dest_reg().idx != uint32_t(want_reg)) {
    printf("FAILED: %s: %s x%u, expected x%d\n", what,
           illegal ? "illegal" : "group at", instr->get_dest_reg().idx,
           want_reg);
    ++failures;
  }
}

uint32_t win_of(uint32_t code) {
  auto op = Decoder::decode_rwin(code);
  return op.valid ? op.win : ~0u;
}

} // namespace

int main() {
  PoolAllocator<Instr, 64> pool;
  auto dec = SimPlatform::instance().create_object<Decoder>("decoder", pool);

  uint32_t pfx1 = win_of(window_op(2, 1, 0, 0, 0));
  uint32_t pfx_rs1 = win_of(window_op(2, 0, 1, 1, 1));
  uint32_t rwin1 = win_of(window_op(1, 1, 0, 0, 0));

  expect(*dec, "rd 0, no window", 0, 0, -1);
  expect(*dec, "rd 0, vx_rpfx rd window 1", pfx1, 0, 32);
  expect(*dec, "rd 8, vx_rpfx rd window 1", pfx1, 8, 40);
  expect(*dec, "rd 0, vx_rpfx windows on rs1..rs3 only", pfx_rs1, 0, -1);
  expect(*dec, "rd 0, vx_rwin rd window 1", rwin1, 0, 32);
  expect(*dec, "rd 8, no window", 0, 8, 8);
  // The group starts at a multiple of its length: 8 registers, or 4 at XLEN
  // 64, where a dense group holds two words a register (fragment_layout.h).
  if (frag::kPacked) {
    expect(*dec, "rd 4, packed", pfx1, 4, 36);
  } else {
    expect(*dec, "rd 4, unaligned", pfx1, 4, -1);
  }
  expect(*dec, "rd 2, unaligned", pfx1, 2, -1);
  // The MMA range (funct7 64..127) is illegal outside funct3 0 and 1.
  for (uint32_t f3 = 2; f3 < 8; ++f3) {
    expect(*dec, "funct3 2..7", pfx1, 0, -1, f3);
  }
  // Format codes no format has are reserved.
  for (uint32_t f : {6u, 7u, 13u, 14u, 15u, 21u, 31u}) {
    expect(*dec, "reserved fmt_s", pfx1, 0, -1, 1, f);
  }
  expect(*dec, "fmt_s bf16", pfx1, 0, 32, 1, tensor::bf16::id);
  // The fixed-register form (funct7 2, funct3 1: rd = fmt_d, rs1 = fmt_s,
  // rs2 = flags, accumulator at x32) is gone: it traps for every flags value.
  for (uint32_t flags = 0; flags < 16; ++flags) {
    uint32_t code = (2u << 25) | (flags << 20) | (tensor::fp16::id << 15) |
                    (1u << 12) | (tensor::fp32::id << 7) | 0x0b;
    if (!is_illegal(*dec->decode(code, 0, 0))) {
      printf("FAILED: fixed-register vx_wgmma (flags %u) decoded, expected illegal\n", flags);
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
