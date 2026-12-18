#include "VVX_cache_repl.h"
#include <cstdio>

int main() {
  VVX_cache_repl dut;
  auto tick = [&]() {
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
  };
  dut.reset = 0;
  dut.stall = 0;
  dut.repl_line = dut.repl_line_n = dut.touch_line = 0;
  dut.repl_valid = 0;
  dut.init = dut.touch_init = dut.touch_valid = 1;
  dut.touch_way = 0;
  dut.way_valid = 0;
  dut.clk = 0;
  dut.eval();
  tick();
  dut.init = dut.touch_init = dut.touch_valid = 0;
  tick();

  // The oldest hit and the next victim read use the same set on this edge.
  dut.way_valid = 0b11111;
  dut.touch_valid = 1;
  dut.touch_way = 0;
  tick();
  dut.touch_valid = 0;
  dut.repl_valid = 1;
  dut.eval();
  bool forwarded = dut.repl_way == 4;
  if (!forwarded) {
    fprintf(stderr, "same-set hit on way 0, victim %u (expected 4)\n", dut.repl_way);
  }

  // Touching way 4 points to an empty subtree on its side.
  dut.repl_valid = 0;
  dut.touch_valid = 1;
  dut.touch_way = 4;
  tick();
  dut.touch_way = 0;
  tick();
  dut.touch_valid = 0;
  tick();
  dut.repl_valid = 1;
  dut.eval();
  bool pruned = dut.repl_way == 4;
  if (!pruned) {
    fprintf(stderr, "partial tree chose way %u (expected 4)\n", dut.repl_way);
  }

  dut.way_valid = 0b11101;
  dut.eval();
  bool free_first = dut.repl_way == 1;
  if (!free_first) {
    fprintf(stderr, "evicted way %u while way 1 was free\n", dut.repl_way);
  }
  dut.final();
  return !(forwarded && pruned && free_first);
}
