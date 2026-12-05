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

// SRLC32E with both clock polarities.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'h9e3779b97f4abc15;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg clk = 1'b0;
  reg [4:0] a [2];
  reg [1:0] ce, d;
  wire [3:0] q_ref, q_dut;
  for (genvar g = 0; g < 2; g = g + 1) begin : g_srl
    SRLC32E #(.INIT(32'h8F3A_61D5 ^ (g * 32'h5A5A_0FF0)), .IS_CLK_INVERTED(g))
      u_ref (.Q(q_ref[2*g]), .Q31(q_ref[2*g+1]), .A(a[g]), .CE(ce[g]), .CLK(clk), .D(d[g]));
    VXM_SRLC32E #(.INIT(32'h8F3A_61D5 ^ (g * 32'h5A5A_0FF0)), .IS_CLK_INVERTED(g))
      u_dut (.Q(q_dut[2*g]), .Q31(q_dut[2*g+1]), .A(a[g]), .CE(ce[g]), .CLK(clk), .D(d[g]));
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
    a[0] = rnd();
    a[1] = rnd();
    ce = rnd();
    d = rnd();
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      a[0] = rnd();
      a[1] = rnd();
      ce = rnd();
      d = rnd();
      #1 check();
      #1 clk = 1'b1;
      #3 check();
      #2 clk = 1'b0;
      #2 check();
      #1;
    end
    $display("EQUIV srlc32e cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
