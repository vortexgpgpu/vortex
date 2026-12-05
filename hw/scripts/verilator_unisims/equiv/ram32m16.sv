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

// RAM32M16 with random INIT, both WCLK polarities.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'hd1b54a32d192ed04;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg clk = 1'b0;
  reg [39:0] addr [2];
  reg [15:0] di [2];
  reg [1:0] we;
  wire [15:0] do_ref [2], do_dut [2];
  for (genvar g = 0; g < 2; g = g + 1) begin : g_ram
    RAM32M16 #(.INIT_A(64'h243f6a8885a308d3 ^ (g * 64'h9e3779b97f4a7c15)), .INIT_B(64'h13198a2e03707344 ^ (g * 64'h4f1bbcdcbfa53e0a)), .INIT_C(64'ha4093822299f31d0 ^ (g * 64'h278dde6e5fd29f05)), .INIT_D(64'h082efa98ec4e6c89 ^ (g * 64'h13c6ef372fe94f82)), .INIT_E(64'h452821e638d01377 ^ (g * 64'h09e3779b97f4a7c1)), .INIT_F(64'hbe5466cf34e90c6c ^ (g * 64'h04f1bbcdcbfa53e0)), .INIT_G(64'hc0ac29b7c97c50dd ^ (g * 64'h0278dde6e5fd29f0)), .INIT_H(64'h3f84d5b5b5470917 ^ (g * 64'h013c6ef372fe94f8)),
      .IS_WCLK_INVERTED(g))
      u_ref (.DOA(do_ref[g][0 +: 2]), .DOB(do_ref[g][2 +: 2]), .DOC(do_ref[g][4 +: 2]), .DOD(do_ref[g][6 +: 2]),
        .DOE(do_ref[g][8 +: 2]), .DOF(do_ref[g][10 +: 2]), .DOG(do_ref[g][12 +: 2]), .DOH(do_ref[g][14 +: 2]),
        .ADDRA(addr[g][0 +: 5]), .ADDRB(addr[g][5 +: 5]), .ADDRC(addr[g][10 +: 5]), .ADDRD(addr[g][15 +: 5]),
        .ADDRE(addr[g][20 +: 5]), .ADDRF(addr[g][25 +: 5]), .ADDRG(addr[g][30 +: 5]), .ADDRH(addr[g][35 +: 5]),
        .DIA(di[g][0 +: 2]), .DIB(di[g][2 +: 2]), .DIC(di[g][4 +: 2]), .DID(di[g][6 +: 2]),
        .DIE(di[g][8 +: 2]), .DIF(di[g][10 +: 2]), .DIG(di[g][12 +: 2]), .DIH(di[g][14 +: 2]),
        .WCLK(clk), .WE(we[g]));
    VXM_RAM32M16 #(.INIT_A(64'h243f6a8885a308d3 ^ (g * 64'h9e3779b97f4a7c15)), .INIT_B(64'h13198a2e03707344 ^ (g * 64'h4f1bbcdcbfa53e0a)), .INIT_C(64'ha4093822299f31d0 ^ (g * 64'h278dde6e5fd29f05)), .INIT_D(64'h082efa98ec4e6c89 ^ (g * 64'h13c6ef372fe94f82)), .INIT_E(64'h452821e638d01377 ^ (g * 64'h09e3779b97f4a7c1)), .INIT_F(64'hbe5466cf34e90c6c ^ (g * 64'h04f1bbcdcbfa53e0)), .INIT_G(64'hc0ac29b7c97c50dd ^ (g * 64'h0278dde6e5fd29f0)), .INIT_H(64'h3f84d5b5b5470917 ^ (g * 64'h013c6ef372fe94f8)),
      .IS_WCLK_INVERTED(g))
      u_dut (.DOA(do_dut[g][0 +: 2]), .DOB(do_dut[g][2 +: 2]), .DOC(do_dut[g][4 +: 2]), .DOD(do_dut[g][6 +: 2]),
        .DOE(do_dut[g][8 +: 2]), .DOF(do_dut[g][10 +: 2]), .DOG(do_dut[g][12 +: 2]), .DOH(do_dut[g][14 +: 2]),
        .ADDRA(addr[g][0 +: 5]), .ADDRB(addr[g][5 +: 5]), .ADDRC(addr[g][10 +: 5]), .ADDRD(addr[g][15 +: 5]),
        .ADDRE(addr[g][20 +: 5]), .ADDRF(addr[g][25 +: 5]), .ADDRG(addr[g][30 +: 5]), .ADDRH(addr[g][35 +: 5]),
        .DIA(di[g][0 +: 2]), .DIB(di[g][2 +: 2]), .DIC(di[g][4 +: 2]), .DID(di[g][6 +: 2]),
        .DIE(di[g][8 +: 2]), .DIF(di[g][10 +: 2]), .DIG(di[g][12 +: 2]), .DIH(di[g][14 +: 2]),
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
    $display("EQUIV ram32m16 cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
