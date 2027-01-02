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

// DXA row arbiter against its behavioural reference, on random inputs driven
// inside the SV top (VX_dxa_lmem_arb_eq_top), so any input count runs.
// Usage: dxa_lmem_arb_eq [cycles] [+verilator+seed+N]. Fails on any cycle where
// the two disagree, or when the run made no write or no partner pair.

#include "VVX_dxa_lmem_arb_eq_top.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <verilated.h>

double sc_time_stamp() { return 0; }

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  uint64_t cycles = 300000;
  if (argc > 1 && argv[1][0] != '+') {
    cycles = strtoull(argv[1], nullptr, 10);
  }
  VVX_dxa_lmem_arb_eq_top top;
  top.clk = 0;
  top.reset = 1;
  for (int i = 0; i < 8; ++i) {
    top.clk = !top.clk;
    top.eval();
  }
  top.reset = 0;
  for (uint64_t c = 0; c < cycles; ++c) {
    top.clk = 1;
    top.eval();
    top.clk = 0;
    top.eval();
  }
  top.final();
  std::printf("inputs=%d parts=%d cycles=%llu writes=%llu pairs=%llu mismatches=%llu first_bad=%llu\n", ARB_INPUTS,
              ARB_PARTS, (unsigned long long)cycles, (unsigned long long)top.writes, (unsigned long long)top.pairs,
              (unsigned long long)top.mismatches, (unsigned long long)top.first_bad);
  if (top.mismatches != 0 || top.writes == 0 || top.pairs == 0) {
    std::printf("FAILED!\n");
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
