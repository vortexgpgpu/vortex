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

// MUXF7.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'h9e3779b97f4a9c15;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg clk = 1'b0;
  reg [2:0] a;
  wire o_ref, o_dut;
  MUXF7 u_ref (.O(o_ref), .I0(a[0]), .I1(a[1]), .S(a[2]));
  VXM_MUXF7 u_dut (.O(o_dut), .I0(a[0]), .I1(a[1]), .S(a[2]));

  task automatic check();
    if (o_ref !== o_dut) begin
      mismatches = mismatches + 1;
      if (mismatches <= 10)
        $display("mismatch @%0t: ref=%h model=%h", $time, o_ref, o_dut);
    end
  endtask

  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    a = rnd();
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      a = rnd();
      #1 check();
      #1 clk = 1'b1;
      #3 check();
      #2 clk = 1'b0;
      #2 check();
      #1;
    end
    $display("EQUIV muxf7 cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
