#include "VVX_cache_top.h"
#include <cstdio>

int main() {
  VVX_cache_top dut;
  unsigned tag = 0;
  unsigned accepted = 0;
  for (int cycle = -512; cycle < 100; ++cycle) {
    dut.reset = cycle < -508;
    dut.clk = 0;
    for (unsigned p = 0; p < 2; ++p) {
      dut.core_req_valid[p] = p == 0 && (cycle == 0 || cycle >= 32);
      dut.core_req_rw[p] = cycle >= 32;
      dut.core_req_addr[p] = 0;
      dut.core_req_attr[p] = cycle >= 32 ? 2 : 0;
      dut.core_req_byteen[p] = ~uint64_t{0};
      dut.core_req_tag[p] = accepted;
      dut.core_rsp_ready[p] = 1;
    }
    for (unsigned p = 0; p < CHANNELS; ++p) {
      dut.mem_req_ready[p] = cycle < 32;
      dut.mem_rsp_valid[p] = p == 0 && cycle == 16;
      dut.mem_rsp_tag[p] = tag;
    }
    dut.eval();
    if (dut.core_req_valid[0] && dut.core_req_ready[0]) {
      printf("core req %d\n", cycle);
      ++accepted;
    }
    if (dut.mem_req_valid[0] && dut.mem_req_ready[0]) {
      printf("mem req %d\n", cycle);
      tag = dut.mem_req_tag[0];
    }
    if (dut.mem_rsp_valid[0] && dut.mem_rsp_ready[0]) {
      printf("mem rsp %d\n", cycle);
    }
    if (dut.core_rsp_valid[0]) {
      printf("core rsp %d\n", cycle);
    }
    dut.clk = 1;
    dut.eval();
  }
  dut.final();
}
