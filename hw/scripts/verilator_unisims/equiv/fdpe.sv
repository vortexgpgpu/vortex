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

// FDPE with every INIT / IS_*_INVERTED combination; PRE active 1/4 of cycles.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'h9e3779b97f4a8015;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg clk = 1'b0;
  reg [15:0] ce, d, r;
  wire [15:0] q_ref, q_dut;
  for (genvar g = 0; g < 16; g = g + 1) begin : g_ff
    FDPE #(.INIT(g[0]), .IS_C_INVERTED(g[1]), .IS_D_INVERTED(g[2]), .IS_PRE_INVERTED(g[3]))
      u_ref (.Q(q_ref[g]), .C(clk), .CE(ce[g]), .D(d[g]), .PRE(r[g]));
    VXM_FDPE #(.INIT(g[0]), .IS_C_INVERTED(g[1]), .IS_D_INVERTED(g[2]), .IS_PRE_INVERTED(g[3]))
      u_dut (.Q(q_dut[g]), .C(clk), .CE(ce[g]), .D(d[g]), .PRE(r[g]));
  end

  task automatic check();
    if (q_ref !== q_dut) begin
      mismatches = mismatches + 1;
      if (mismatches <= 10)
        $display("mismatch @%0t: ref=%h model=%h", $time, q_ref, q_dut);
    end
  endtask

  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    ce = rnd();
    d = rnd();
    r = rnd();
    r = (r & rnd()) ^ 16'hFF00;
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      ce = rnd();
      d = rnd();
      r = rnd();
      r = (r & rnd()) ^ 16'hFF00;
      #1 check();
      #1 clk = 1'b1;
      #3 check();
      #2 clk = 1'b0;
      #2 check();
      #1;
    end
    $display("EQUIV fdpe cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
