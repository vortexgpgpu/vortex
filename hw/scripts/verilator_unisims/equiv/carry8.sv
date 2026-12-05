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

// CARRY8 in SINGLE_CY8 and DUAL_CY4 modes.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'h9e3779b97f4a8c15;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg clk = 1'b0;
  reg [7:0] s [2], di [2];
  reg [1:0] ci, ci_top;
  wire [15:0] co_ref [2], co_dut [2];
  for (genvar g = 0; g < 2; g = g + 1) begin : g_c
    localparam TYPE = g ? "DUAL_CY4" : "SINGLE_CY8";
    CARRY8 #(.CARRY_TYPE(TYPE)) u_ref (.CO(co_ref[g][15:8]), .O(co_ref[g][7:0]), .CI(ci[g]), .CI_TOP(ci_top[g]), .DI(di[g]), .S(s[g]));
    VXM_CARRY8 #(.CARRY_TYPE(TYPE)) u_dut (.CO(co_dut[g][15:8]), .O(co_dut[g][7:0]), .CI(ci[g]), .CI_TOP(ci_top[g]), .DI(di[g]), .S(s[g]));
  end

  task automatic check();
    if ({co_ref[0], co_ref[1]} !== {co_dut[0], co_dut[1]}) begin
      mismatches = mismatches + 1;
      if (mismatches <= 10)
        $display("mismatch @%0t: ref=%h model=%h", $time, {co_ref[0], co_ref[1]}, {co_dut[0], co_dut[1]});
    end
  endtask

  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    s[0] = rnd();
    s[1] = rnd();
    di[0] = rnd();
    di[1] = rnd();
    ci = rnd();
    ci_top = rnd();
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      s[0] = rnd();
      s[1] = rnd();
      di[0] = rnd();
      di[1] = rnd();
      ci = rnd();
      ci_top = rnd();
      #1 check();
      #1 clk = 1'b1;
      #3 check();
      #2 clk = 1'b0;
      #2 check();
      #1;
    end
    $display("EQUIV carry8 cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
