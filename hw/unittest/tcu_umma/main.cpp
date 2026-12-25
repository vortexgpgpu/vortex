#include "VVX_tcu_umma_top.h"
#include <cstdlib>
#include <cstdio>

// One TCU block per issue slot
static constexpr unsigned kAll = (1u << VX_CFG_ISSUE_WIDTH) - 1;

int main() {
  VVX_tcu_umma_top dut;
  int cycle = 0;
  auto tick = [&]() {
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
    ++cycle;
  };
  auto check = [&](bool ok, const char* what) {
    if (!ok) {
      fprintf(stderr, "cycle %d: %s\n", cycle, what);
      std::exit(1);
    }
  };
  dut.clk = 0;
  dut.alloc_cols = dut.free_cols = dut.free_base = 0;
  dut.reset = 1;
  dut.copy = dut.mma = dut.stores = dut.results = dut.cp_response = 0;
  dut.eval();
  tick();
  dut.reset = 0;
  auto submit = [&](unsigned alloc, unsigned release, unsigned base) {
    dut.alloc_cols = alloc;
    dut.free_cols = release;
    dut.free_base = base;
    dut.eval();
    check(dut.ready & 1, "allocator input stalled");
    tick();
    dut.alloc_cols = dut.free_cols = dut.free_base = 0;
    dut.eval();
  };
  auto expect = [&](unsigned column) {
    for (int wait = 0; !dut.response && wait < 8; ++wait)
      tick();
    check(dut.response && dut.column == column, "wrong or missing allocator result");
    tick();
  };

  // A request for the whole store must wait while smaller requests still fit.
  submit(64, 0, 0);
  expect(0);
  submit(128, 0, 0);
  tick();
  check(!dut.response, "oversubscribed allocation completed");
  submit(32, 0, 0);
  expect(64);
  submit(0, 64, 0);
  expect(0);
  check(!dut.response, "parked allocation passed an outstanding owner");
  submit(0, 32, 64);
  expect(0);
  expect(0);
  submit(0, 128, 0);
  expect(0);

  // Allocations in consecutive cycles: the second must not get the run the
  // first was just given.
  submit(32, 0, 0);
  submit(32, 0, 0);
  expect(0);
  expect(32);
  // A free followed at once by an allocation of its size: the allocation
  // takes the lowest free run, the one just freed.
  submit(0, 32, 0);
  submit(32, 0, 0);
  expect(0);
  expect(0);
  submit(0, 32, 0);
  expect(0);
  submit(0, 32, 32);
  expect(0);

  dut.mma = 1;
  dut.eval();
  check(dut.ready == 1, "MMA not accepted");
  tick();
  dut.mma = 0;
  dut.eval();
  for (int wait = 0; !dut.load && wait < 12; ++wait) {
    tick();
  }
  printf("first load %d\n", cycle);
  for (int step = 0; step < 16; ++step) {
    check(dut.load, "early step stall");
    tick();
    check(dut.jobs == kAll, "step not presented to every block");
  }
  printf("full %d\n", cycle);
  check(!dut.load, "step 17 loaded with no results");
  tick();
  for (unsigned b = 0; b < VX_CFG_ISSUE_WIDTH; ++b) {
    dut.results = 1u << b;
    dut.eval();
    check(!dut.load, (b + 1 < VX_CFG_ISSUE_WIDTH) ? "step 17 loaded before every block returned"
                                                  : "last result bypassed the pending register");
    tick();
  }
  dut.results = 0;
  dut.eval();
  check(dut.load, "step 17 did not resume after every result");
  printf("resumed %d\n", cycle);

  dut.reset = 1;
  tick();
  dut.reset = 0;
  dut.copy = 1;
  dut.eval();
  check(dut.ready == 1, "copy not accepted");
  tick();
  dut.copy = 0;
  dut.eval();
  for (int wait = 0; !dut.cp_request && wait < 12; ++wait) {
    tick();
  }
  check(dut.cp_request, "missing copy request");
  tick();
  dut.cp_response = 1;
  dut.stores = kAll;
  dut.eval();
  check(dut.cp_accept && dut.ready == (kAll & ~1u), "row zero must block only store zero");
  printf("copy response %d, store mask %u\n", cycle, dut.ready);
  tick();
  dut.cp_response = 0;
  dut.stores = 1;
  dut.eval();
  check(dut.ready == 1, "store zero did not resume");
  printf("next cycle %d, store mask %u\n", cycle, dut.ready);
  tick();
  dut.final();
}
