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

// RAM64X1D with random INIT, both WCLK polarities.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'hd1b54a32d192ee06;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg clk = 1'b0;
  reg [5:0] a [2], dpra [2];
  reg [1:0] d, we;
  wire [3:0] o_ref, o_dut;
  localparam [63:0] INIT = 64'h13198a2e03707344;
  for (genvar g = 0; g < 2; g = g + 1) begin : g_ram
    RAM64X1D #(.INIT(INIT ^ {2{g * 32'h1F2E3D4C}}), .IS_WCLK_INVERTED(g))
      u_ref (.SPO(o_ref[2*g]), .DPO(o_ref[2*g+1]), .A0(a[g][0]), .A1(a[g][1]), .A2(a[g][2]), .A3(a[g][3]), .A4(a[g][4]), .A5(a[g][5]), .D(d[g]), .WCLK(clk), .WE(we[g]),
        .DPRA0(dpra[g][0]), .DPRA1(dpra[g][1]), .DPRA2(dpra[g][2]), .DPRA3(dpra[g][3]), .DPRA4(dpra[g][4]), .DPRA5(dpra[g][5]));
    VXM_RAM64X1D #(.INIT(INIT ^ {2{g * 32'h1F2E3D4C}}), .IS_WCLK_INVERTED(g))
      u_dut (.SPO(o_dut[2*g]), .DPO(o_dut[2*g+1]), .A0(a[g][0]), .A1(a[g][1]), .A2(a[g][2]), .A3(a[g][3]), .A4(a[g][4]), .A5(a[g][5]), .D(d[g]), .WCLK(clk), .WE(we[g]),
        .DPRA0(dpra[g][0]), .DPRA1(dpra[g][1]), .DPRA2(dpra[g][2]), .DPRA3(dpra[g][3]), .DPRA4(dpra[g][4]), .DPRA5(dpra[g][5]));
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
    dpra[0] = rnd();
    dpra[1] = rnd();
    d = rnd();
    we = rnd();
    // An inverted WCLK sees an X->1 edge at time 0 in xsim; keep WE low until the clock runs.
    we = 0;
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      a[0] = rnd();
      a[1] = rnd();
      dpra[0] = rnd();
      dpra[1] = rnd();
      d = rnd();
      we = rnd();
      #1 check();
      #1 clk = 1'b1;
      #3 check();
      #2 clk = 1'b0;
      #2 check();
      #1;
    end
    $display("EQUIV ram64x1d cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
