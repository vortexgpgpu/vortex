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

// VX_serial_div against the RISC-V DIV/DIVU/REM/REMU definition at the
// operand width WIDTH: the sign corrections of the quotient and remainder,
// division by zero and the signed overflow, then random operands.

#include "VVX_serial_div.h"
#include "vl_simulator.h"
#include <cstdint>
#include <iostream>
#include <random>

static_assert(WIDTH == 32 || WIDTH == 64, "WIDTH is 32 or 64");

static constexpr uint64_t kMask = (WIDTH == 64) ? ~0ull : ((1ull << WIDTH) - 1);
static constexpr uint64_t kSignBit = 1ull << (WIDTH - 1);

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

using Device = VVX_serial_div;

static int64_t to_signed(uint64_t x) {
  x &= kMask;
  return (x & kSignBit) ? int64_t(x | ~kMask) : int64_t(x);
}

static void reference(uint64_t a, uint64_t b, bool is_signed, uint64_t *q, uint64_t *r) {
  a &= kMask;
  b &= kMask;
  if (b == 0) {
    *q = kMask;
    *r = a;
  } else if (!is_signed) {
    *q = a / b;
    *r = a % b;
  } else if (a == kSignBit && b == kMask) {
    *q = a;
    *r = 0;
  } else {
    int64_t sa = to_signed(a);
    int64_t sb = to_signed(b);
    *q = uint64_t(sa / sb) & kMask;
    *r = uint64_t(sa % sb) & kMask;
  }
}

static vl_simulator<Device> *sim;
static uint32_t failures = 0;

static void divide(uint64_t a, uint64_t b, bool is_signed) {
  (*sim)->numer = a & kMask;
  (*sim)->denom = b & kMask;
  (*sim)->is_signed = is_signed;
  (*sim)->strobe = 1;
  timestamp = sim->step(timestamp, 2);
  (*sim)->strobe = 0;
  uint32_t cycles = 0;
  while ((*sim)->busy) {
    timestamp = sim->step(timestamp, 2);
    if (++cycles > 2 * WIDTH) {
      std::cout << "FAILED: busy did not fall" << std::endl;
      std::abort();
    }
  }
  (*sim)->eval();
  uint64_t q = uint64_t((*sim)->quotient) & kMask;
  uint64_t r = uint64_t((*sim)->remainder) & kMask;
  uint64_t eq, er;
  reference(a, b, is_signed, &eq, &er);
  if (q != eq || r != er) {
    if (++failures <= 10) {
      std::cout << std::hex << (is_signed ? "signed " : "unsigned ") << "0x" << (a & kMask)
                << " / 0x" << (b & kMask) << ": q=0x" << q << " r=0x" << r << ", expected q=0x"
                << eq << " r=0x" << er << std::dec << std::endl;
    }
  }
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);

  vl_simulator<Device> device;
  sim = &device;
  device->strobe = 0;
  timestamp = device.reset(0);

  // Operands whose sign bit and bit 31 disagree, the edges of each sign, zero
  // and the signed overflow.
  const uint64_t edges[] = {0,
                            1,
                            2,
                            3,
                            7,
                            0x7fffffffull,
                            0x80000000ull,
                            0x80000001ull,
                            0xffffffffull,
                            0x100000000ull,
                            kSignBit,
                            kSignBit + 1,
                            kSignBit - 1,
                            kMask,
                            kMask - 1,
                            kMask - 2,
                            uint64_t(-0x100000000ll),
                            uint64_t(-0x80000000ll)};
  for (int s = 0; s < 2; ++s) {
    for (uint64_t a : edges) {
      for (uint64_t b : edges) {
        divide(a, b, s != 0);
      }
    }
  }

  std::mt19937_64 rng(1);
  for (uint32_t i = 0; i < 20000; ++i) {
    uint64_t a = rng();
    uint64_t b = rng() >> (rng() % WIDTH);
    divide(a, b, (i & 1) != 0);
  }

  if (failures != 0) {
    std::cout << "FAILED: " << failures << " mismatches" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
