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

// LUT6 with four random INIT values.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'h9e3779b97f4a7c1b;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg clk = 1'b0;
  reg [5:0] a [4];
  wire [3:0] o_ref, o_dut;
  localparam [255:0] INITS = 256'h6a09e667f3bcc908bb67ae8584caa73b3c6ef372fe94f82ba54ff53a5f1d36f1;
  for (genvar g = 0; g < 4; g = g + 1) begin : g_lut
    localparam [63:0] INIT = INITS[g*64 +: 64];
    LUT6 #(.INIT(INIT)) u_ref (.O(o_ref[g]), .I0(a[g][0]), .I1(a[g][1]), .I2(a[g][2]), .I3(a[g][3]), .I4(a[g][4]), .I5(a[g][5]));
    VXM_LUT6 #(.INIT(INIT)) u_dut (.O(o_dut[g]), .I0(a[g][0]), .I1(a[g][1]), .I2(a[g][2]), .I3(a[g][3]), .I4(a[g][4]), .I5(a[g][5]));
  end

  task automatic check();
    if (o_ref !== o_dut) begin
      mismatches = mismatches + 1;
      if (mismatches <= 10)
        $display("mismatch @%0t: ref=%h model=%h", $time, o_ref, o_dut);
    end
  endtask

  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    a[0] = rnd();
    a[1] = rnd();
    a[2] = rnd();
    a[3] = rnd();
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      a[0] = rnd();
      a[1] = rnd();
      a[2] = rnd();
      a[3] = rnd();
      #1 check();
      #1 clk = 1'b1;
      #3 check();
      #2 clk = 1'b0;
      #2 check();
      #1;
    end
    $display("EQUIV lut6 cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
