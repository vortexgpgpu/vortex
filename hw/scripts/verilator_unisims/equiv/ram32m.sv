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

// RAM32M with random INIT, both WCLK polarities.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'hd1b54a32d192ed03;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg clk = 1'b0;
  reg [19:0] addr [2];
  reg [7:0] di [2];
  reg [1:0] we;
  wire [7:0] do_ref [2], do_dut [2];
  for (genvar g = 0; g < 2; g = g + 1) begin : g_ram
    RAM32M #(.INIT_A(64'h243f6a8885a308d3 ^ (g * 64'h9e3779b97f4a7c15)), .INIT_B(64'h13198a2e03707344 ^ (g * 64'h4f1bbcdcbfa53e0a)), .INIT_C(64'ha4093822299f31d0 ^ (g * 64'h278dde6e5fd29f05)), .INIT_D(64'h082efa98ec4e6c89 ^ (g * 64'h13c6ef372fe94f82)),
      .IS_WCLK_INVERTED(g))
      u_ref (.DOA(do_ref[g][0 +: 2]), .DOB(do_ref[g][2 +: 2]), .DOC(do_ref[g][4 +: 2]), .DOD(do_ref[g][6 +: 2]),
        .ADDRA(addr[g][0 +: 5]), .ADDRB(addr[g][5 +: 5]), .ADDRC(addr[g][10 +: 5]), .ADDRD(addr[g][15 +: 5]),
        .DIA(di[g][0 +: 2]), .DIB(di[g][2 +: 2]), .DIC(di[g][4 +: 2]), .DID(di[g][6 +: 2]),
        .WCLK(clk), .WE(we[g]));
    VXM_RAM32M #(.INIT_A(64'h243f6a8885a308d3 ^ (g * 64'h9e3779b97f4a7c15)), .INIT_B(64'h13198a2e03707344 ^ (g * 64'h4f1bbcdcbfa53e0a)), .INIT_C(64'ha4093822299f31d0 ^ (g * 64'h278dde6e5fd29f05)), .INIT_D(64'h082efa98ec4e6c89 ^ (g * 64'h13c6ef372fe94f82)),
      .IS_WCLK_INVERTED(g))
      u_dut (.DOA(do_dut[g][0 +: 2]), .DOB(do_dut[g][2 +: 2]), .DOC(do_dut[g][4 +: 2]), .DOD(do_dut[g][6 +: 2]),
        .ADDRA(addr[g][0 +: 5]), .ADDRB(addr[g][5 +: 5]), .ADDRC(addr[g][10 +: 5]), .ADDRD(addr[g][15 +: 5]),
        .DIA(di[g][0 +: 2]), .DIB(di[g][2 +: 2]), .DIC(di[g][4 +: 2]), .DID(di[g][6 +: 2]),
        .WCLK(clk), .WE(we[g]));
  end

  task automatic check();
    if ({do_ref[0], do_ref[1]} !== {do_dut[0], do_dut[1]}) begin
      mismatches = mismatches + 1;
      if (mismatches <= 10)
        $display("mismatch @%0t: ref=%h model=%h", $time, {do_ref[0], do_ref[1]}, {do_dut[0], do_dut[1]});
    end
  endtask

  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    addr[0] = rnd();
    addr[1] = rnd();
    di[0] = rnd();
    di[1] = rnd();
    we = rnd();
    // An inverted WCLK sees an X->1 edge at time 0 in xsim; keep WE low until the clock runs.
    we = 0;
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      addr[0] = rnd();
      addr[1] = rnd();
      di[0] = rnd();
      di[1] = rnd();
      we = rnd();
      #1 check();
      #1 clk = 1'b1;
      #3 check();
      #2 clk = 1'b0;
      #2 check();
      #1;
    end
    $display("EQUIV ram32m cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
