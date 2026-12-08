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

// foldsim's control endpoint (Foldsim shell/rtl/foldsim_ctrl.sv) as the
// runtime sees it, through the shell's include/foldsim_regs.h over AXI4-Lite: the id and
// version, the DRAM timings read back, every memory port's counters at its
// place in the stats window, every class's finishes, zero past the end of each
// window, the idle-slot rate: kept with BUBBLES, 0 without; and the virtual
// memories' region: VMEM_BYTES of them, placed (and on) by a write of the high
// word of its base, off again by one of the low; with none, all of it 0; and
// their known-zero state: set and cleared by VMEM_ZERO, cleared by a write
// of VMEM_BASE_LO and by the reset, never with no virtual memories, and
// VMEM_BYTES still read at its offset; a write of VMEM_BASE_LO, and no other,
// tells the controllers the region moves (one cycle of vmem_move), and STATUS
// shows their move under way (FOLDSIM_STATUS_VMEM_MOVE).

#include <cstdint>
#include <cstdio>
#include <memory>

#include <foldsim_regs.h>

#include "Vfoldsim_ctrl.h"
#include "verilated.h"

namespace {

std::unique_ptr<Vfoldsim_ctrl> dut;
int failures = 0;
// Cycles vmem_move was high.
uint32_t moves = 0;

#ifndef VMEM_TEL_N
#define VMEM_TEL_N 0
#endif

// Controller k's telemetry counter c, as the kernel would hold it: 48 bits.
uint64_t tel_val(uint32_t k, int c) { return ((uint64_t(k) * 7 + c + 1) * 0x9E3779B97F4Bull) & 0xFFFFFFFFFFFFull; }

// The kernel's selection of vmem_tel: the pick registered, then the counters.
uint32_t tel_idx = 0;
// (A variable: a compile-time 0 makes the bound check a warning.)
uint32_t tel_n = VMEM_TEL_N;

void tick() {
  dut->clk = 0;
  dut->eval();
  moves += dut->vmem_move;
  const uint32_t sel = dut->vmem_tel_sel;
  for (int c = 0; c < 7; ++c) {
    const uint64_t v = tel_idx < tel_n ? tel_val(tel_idx, c) : 0;
    for (int b = 0; b < 48; ++b) {
      const int bit = 48 * c + b;
      if ((v >> b) & 1) {
        dut->vmem_tel[bit / 32] |= 1u << (bit % 32);
      } else {
        dut->vmem_tel[bit / 32] &= ~(1u << (bit % 32));
      }
    }
  }
  tel_idx = sel;
  dut->clk = 1;
  dut->eval();
}

void check(bool ok, const char *what, uint32_t addr, uint32_t got, uint32_t want) {
  if (!ok) {
    printf("  %s at 0x%03x: 0x%08x, want 0x%08x\n", what, addr, got, want);
    ++failures;
  }
}

void reg_write(uint32_t addr, uint32_t data) {
  dut->s_awvalid = 1;
  dut->s_awaddr = addr;
  dut->s_wvalid = 1;
  dut->s_wdata = data;
  dut->s_bready = 1;
  for (int i = 0; i < 16 && (dut->s_awvalid || dut->s_wvalid); ++i) {
    dut->eval();
    const bool aw = dut->s_awready, w = dut->s_wready;
    tick();
    if (aw) {
      dut->s_awvalid = 0;
    }
    if (w) {
      dut->s_wvalid = 0;
    }
  }
  for (int i = 0; i < 16 && !dut->s_bvalid; ++i) {
    tick();
  }
  tick();
  dut->s_bready = 0;
}

uint32_t reg_read(uint32_t addr) {
  dut->s_arvalid = 1;
  dut->s_araddr = addr;
  for (int i = 0; i < 16 && dut->s_arvalid; ++i) {
    dut->eval();
    const bool ar = dut->s_arready;
    tick();
    if (ar) {
      dut->s_arvalid = 0;
    }
  }
  for (int i = 0; i < 16 && !dut->s_rvalid; ++i) {
    tick();
  }
  const uint32_t data = dut->s_rdata;
  dut->s_rready = 1;
  tick();
  dut->s_rready = 0;
  return data;
}

// Port p's 32-bit word k of its 512 counter bits.
uint32_t stat_word(int p, int k) { return 0xA0000000u | (uint32_t(p) << 16) | uint32_t(k); }

} // namespace

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = std::make_unique<Vfoldsim_ctrl>();

  for (int p = 0; p < MEM_PORTS; ++p) {
    for (int k = 0; k < 16; ++k) {
      dut->mem_stats[p * 16 + k] = stat_word(p, k);
    }
  }
  dut->reset = 1;
  for (int i = 0; i < 8; ++i) {
    tick();
  }
  dut->reset = 0;
  // Every class finishes on c + 1 host cycles, the last for longest.
  for (int i = 0; i < NUM_CLASSES; ++i) {
    for (int c = 0; c < NUM_CLASSES; ++c) {
      const bool on = c >= i;
#if NUM_CLASSES > 64
      dut->profile_finish[c / 32] = (dut->profile_finish[c / 32] & ~(1u << (c % 32))) | (uint32_t(on) << (c % 32));
#else
      const uint64_t v = dut->profile_finish;
      dut->profile_finish = (v & ~(uint64_t(1) << c)) | (uint64_t(on) << c);
#endif
    }
    tick();
  }
#if NUM_CLASSES > 64
  for (int w = 0; w < (NUM_CLASSES + 31) / 32; ++w) {
    dut->profile_finish[w] = 0;
  }
#else
  dut->profile_finish = 0;
#endif
  tick();

  uint32_t got;
  got = reg_read(FOLDSIM_REG_ID);
  check(got == FOLDSIM_ID, "id", FOLDSIM_REG_ID, got, FOLDSIM_ID);
  got = reg_read(FOLDSIM_REG_VERSION);
  check(got == FOLDSIM_VERSION, "version", FOLDSIM_REG_VERSION, got, FOLDSIM_VERSION);
  got = reg_read(FOLDSIM_REG_NUM_CLASSES);
  check(got == NUM_CLASSES, "classes", FOLDSIM_REG_NUM_CLASSES, got, NUM_CLASSES);

  for (uint32_t i = 0; i < FOLDSIM_MEM_NUM_TIMINGS; ++i) {
    reg_write(FOLDSIM_REG_MEM_TIMING(i), 0x100u + i);
  }
  for (uint32_t i = 0; i < FOLDSIM_MEM_NUM_TIMINGS; ++i) {
    got = reg_read(FOLDSIM_REG_MEM_TIMING(i));
    check(got == 0x100u + i, "timing", FOLDSIM_REG_MEM_TIMING(i), got, 0x100u + i);
  }
  got = reg_read(FOLDSIM_REG_BUBBLE);
  check(got == 0, "idle slots at reset", FOLDSIM_REG_BUBBLE, got, 0);
  reg_write(FOLDSIM_REG_BUBBLE, 0x1C0);
  got = reg_read(FOLDSIM_REG_BUBBLE);
  check(got == (BUBBLES ? 0xC0u : 0u), "idle slots", FOLDSIM_REG_BUBBLE, got, BUBBLES ? 0xC0u : 0u);
  check(dut->bubble == (BUBBLES ? 0xC0 : 0), "idle-slot output", FOLDSIM_REG_BUBBLE, dut->bubble, BUBBLES ? 0xC0u : 0u);

  {
    const bool vm = VMEM_BYTES != 0;
    got = reg_read(FOLDSIM_REG_VMEM_BYTES);
    check(got == uint32_t(VMEM_BYTES), "virtual memories' bytes", FOLDSIM_REG_VMEM_BYTES, got, uint32_t(VMEM_BYTES));
    check(!dut->vmem_on, "virtual memories on at reset", FOLDSIM_REG_VMEM_BASE_HI, dut->vmem_on, 0);
    check(!dut->vmem_zero, "virtual memories zero at reset", FOLDSIM_REG_VMEM_ZERO, dut->vmem_zero, 0);
    reg_write(FOLDSIM_REG_VMEM_ZERO, 1);
    check(dut->vmem_zero == vm, "virtual memories zero", FOLDSIM_REG_VMEM_ZERO, dut->vmem_zero, vm);
    got = reg_read(FOLDSIM_REG_VMEM_BYTES);
    check(got == uint32_t(VMEM_BYTES), "virtual memories' bytes after VMEM_ZERO", FOLDSIM_REG_VMEM_BYTES, got,
          uint32_t(VMEM_BYTES));
    reg_write(FOLDSIM_REG_VMEM_ZERO, 0);
    check(!dut->vmem_zero, "virtual memories zero, taken back", FOLDSIM_REG_VMEM_ZERO, dut->vmem_zero, 0);
    reg_write(FOLDSIM_REG_VMEM_ZERO, 1);
    reg_write(FOLDSIM_REG_VMEM_BASE_LO, 0x12345000u);
    check(!dut->vmem_on, "virtual memories on with half a base", FOLDSIM_REG_VMEM_BASE_LO, dut->vmem_on, 0);
    check(!dut->vmem_zero, "virtual memories zero after a move", FOLDSIM_REG_VMEM_BASE_LO, dut->vmem_zero, 0);
    reg_write(FOLDSIM_REG_VMEM_ZERO, 1);
    reg_write(FOLDSIM_REG_VMEM_BASE_HI, 0x41u);
    check(dut->vmem_on == vm, "virtual memories on", FOLDSIM_REG_VMEM_BASE_HI, dut->vmem_on, vm);
    check(dut->vmem_zero == vm, "virtual memories zero, placed", FOLDSIM_REG_VMEM_BASE_HI, dut->vmem_zero, vm);
    const uint64_t base = vm ? 0x4112345000ull : 0;
    check(dut->vmem_base == base, "virtual memories' base output", FOLDSIM_REG_VMEM_BASE_LO,
          uint32_t(dut->vmem_base), uint32_t(base));
    got = reg_read(FOLDSIM_REG_VMEM_BASE_LO);
    check(got == uint32_t(base), "virtual memories' base, low", FOLDSIM_REG_VMEM_BASE_LO, got, uint32_t(base));
    got = reg_read(FOLDSIM_REG_VMEM_BASE_HI);
    check(got == uint32_t(base >> 32), "virtual memories' base, high", FOLDSIM_REG_VMEM_BASE_HI, got,
          uint32_t(base >> 32));
    reg_write(FOLDSIM_REG_VMEM_BASE_LO, 0x2000u);
    check(!dut->vmem_on, "virtual memories on while moved", FOLDSIM_REG_VMEM_BASE_LO, dut->vmem_on, 0);
    reg_write(FOLDSIM_REG_VMEM_BASE_HI, 0x41u);
    check(dut->vmem_on == vm, "virtual memories on, moved", FOLDSIM_REG_VMEM_BASE_HI, dut->vmem_on, vm);
    got = reg_read(FOLDSIM_REG_VMEM_BASE_LO);
    check(got == (vm ? 0x2000u : 0u), "virtual memories' moved base", FOLDSIM_REG_VMEM_BASE_LO, got,
          vm ? 0x2000u : 0u);
    // Two writes of VMEM_BASE_LO above, each one cycle of vmem_move.
    check(moves == (vm ? 2u : 0u), "virtual memories' move pulses", FOLDSIM_REG_VMEM_BASE_LO, moves, vm ? 2u : 0u);
    moves = 0;
    reg_write(FOLDSIM_REG_VMEM_BASE_HI, 0x42u);
    reg_write(FOLDSIM_REG_VMEM_ZERO, 1);
    reg_write(FOLDSIM_REG_VMEM_ZERO, 0);
    check(moves == 0, "a move pulse from another register", FOLDSIM_REG_VMEM_BASE_HI, moves, 0);
    got = reg_read(FOLDSIM_REG_STATUS) & FOLDSIM_STATUS_VMEM_MOVE;
    check(got == 0, "a move under way with none", FOLDSIM_REG_STATUS, got, 0);
    dut->vmem_moving = 1;
    got = reg_read(FOLDSIM_REG_STATUS) & FOLDSIM_STATUS_VMEM_MOVE;
    check(got == (vm ? FOLDSIM_STATUS_VMEM_MOVE : 0u), "a move under way", FOLDSIM_REG_STATUS, got,
          vm ? FOLDSIM_STATUS_VMEM_MOVE : 0u);
    dut->vmem_moving = 0;
    got = reg_read(FOLDSIM_REG_STATUS) & FOLDSIM_STATUS_VMEM_MOVE;
    check(got == 0, "a move over", FOLDSIM_REG_STATUS, got, 0);
  }

  // Past the timings: the telemetry counters' window, else nothing.
  if (VMEM_TEL_N == 0) {
    got = reg_read(FOLDSIM_REG_MEM_TIMING(FOLDSIM_MEM_NUM_TIMINGS));
    check(got == 0, "past the timings", FOLDSIM_REG_MEM_TIMING(FOLDSIM_MEM_NUM_TIMINGS), got, 0);
  }

  for (int p = 0; p < MEM_PORTS; ++p) {
    for (uint32_t i = 0; i < FOLDSIM_MEM_NUM_STATS; ++i) {
      const uint32_t a = FOLDSIM_REG_MEM_STATS(p, i);
      got = reg_read(a);
      check(got == stat_word(p, 2 * i), "counter, low", a, got, stat_word(p, 2 * i));
      got = reg_read(a + 4);
      check(got == stat_word(p, 2 * i + 1), "counter, high", a + 4, got, stat_word(p, 2 * i + 1));
    }
  }
  if (MEM_PORTS < 32) {
    const uint32_t a = FOLDSIM_REG_MEM_STATS(MEM_PORTS, 0);
    got = reg_read(a);
    check(got == 0, "past the ports", a, got, 0);
  }

  for (int c = 0; c < NUM_CLASSES; ++c) {
    got = reg_read(FOLDSIM_REG_FINISH(c));
    check(got == uint32_t(c + 1), "finishes", FOLDSIM_REG_FINISH(c), got, c + 1);
    got = reg_read(FOLDSIM_REG_FINISH(c) + 4);
    check(got == 0, "finishes, high", FOLDSIM_REG_FINISH(c) + 4, got, 0);
  }
  // At 96 classes the window is full: the timings follow.
  if (NUM_CLASSES < 96) {
    got = reg_read(FOLDSIM_REG_FINISH(NUM_CLASSES));
    check(got == 0, "past the classes", FOLDSIM_REG_FINISH(NUM_CLASSES), got, 0);
  }

  // The virtual memories' telemetry: the count, then each controller's counters by its pick.
  got = reg_read(FOLDSIM_REG_VMEM_TEL_SEL);
  check(got == (VMEM_TEL_N ? (48u << 24 | 7u << 16 | VMEM_TEL_N) : 0u), "telemetry controllers", FOLDSIM_REG_VMEM_TEL_SEL,
        got, VMEM_TEL_N ? (48u << 24 | 7u << 16 | VMEM_TEL_N) : 0u);
  for (uint32_t k = 0; k < (VMEM_TEL_N ? VMEM_TEL_N : 1u); ++k) {
    reg_write(FOLDSIM_REG_VMEM_TEL_SEL, k);
    check(dut->vmem_tel_sel == (VMEM_TEL_N ? k : 0u), "telemetry pick", FOLDSIM_REG_VMEM_TEL_SEL, dut->vmem_tel_sel,
          VMEM_TEL_N ? k : 0u);
    for (int c = 0; c < FOLDSIM_VMEM_NUM_TEL; ++c) {
      const uint64_t v = VMEM_TEL_N ? tel_val(k, c) : 0;
      got = reg_read(FOLDSIM_REG_VMEM_TEL(c));
      check(got == uint32_t(v), "telemetry counter, low", FOLDSIM_REG_VMEM_TEL(c), got, uint32_t(v));
      got = reg_read(FOLDSIM_REG_VMEM_TEL(c) + 4);
      check(got == uint32_t(v >> 32), "telemetry counter, high", FOLDSIM_REG_VMEM_TEL(c) + 4, got, uint32_t(v >> 32));
    }
  }

  // A reset takes the virtual memories' known-zero state back.
  if (VMEM_BYTES != 0) {
    reg_write(FOLDSIM_REG_VMEM_ZERO, 1);
    check(dut->vmem_zero, "virtual memories zero before the reset", FOLDSIM_REG_VMEM_ZERO, dut->vmem_zero, 1);
    dut->reset = 1;
    tick();
    dut->reset = 0;
    tick();
    check(!dut->vmem_zero, "virtual memories zero after the reset", FOLDSIM_REG_VMEM_ZERO, dut->vmem_zero, 0);
  }

  dut->final();
  dut.reset();
  if (failures != 0) {
    printf("FAILED: %d check(s)\n", failures);
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
