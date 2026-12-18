// Copyright © 2019-2026
// Licensed under the Apache License, Version 2.0.
#include "VVX_stall_hold_top.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  VVX_stall_hold_top dut;
  auto tick = [&]() {
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
  };
  int errors = 0;
  for (int m = 0; m < 4; ++m) {
    if (argc > 1 && m != atoi(argv[1])) {
      continue;
    }
    dut.mode = m;
    dut.reset = 1;
    dut.requests = 0;
    dut.workers = 3;
    dut.ready = 0;
    tick();
    tick();
    dut.reset = 0;
    tick();
    if (m == 3) {
      dut.requests = 1;
      dut.eval();
      int before = dut.selected;
      dut.workers = 1;
      dut.eval();
      printf("DXA preferred worker ready toggled, valid %d -> %d\n", before, dut.selected);
      errors += before != 2 || before != dut.selected;
      tick();
      tick();
      errors += dut.selected != 2;
      dut.workers = 3;
      dut.eval();
      errors += dut.selected != 2;
      tick();
      // Worker 1 just accepted. Its stale ready must not win again.
      errors += dut.selected != 1;
      continue;
    }
    if (m == 0) {
      // Issue warp 0 so it waits for its decode unlock.
      dut.ready = 1;
      dut.requests = 1;
      tick();
    }
    dut.requests = 2;
    tick();
    dut.ready = 0;
    dut.eval();
    if (m == 1) {
      dut.requests = 0;
      for (int i = 0; i < 6; ++i) {
        tick();
      }
    }
    int before = dut.offered;
    dut.requests = m == 1 ? 1 : 3;
    tick();
    if (m == 1) {
      dut.requests = 0;
      for (int i = 0; i < 6; ++i) {
        tick();
      }
    }
    if (m == 0) {
      dut.requests = 0;
    }
    dut.ready = 1;
    dut.eval();
    printf("mode %d: offer %d -> %d\n", m, before, dut.offered);
    errors += before != 3 || before != dut.offered;
    tick();
    if (m == 2) {
      dut.requests = 1;
      dut.eval();
    }
    // The waiting lower-numbered source must now be able to fire.
    printf("mode %d: next offer %d\n", m, dut.offered);
    errors += dut.offered != 2;
  }
  return errors != 0;
}
