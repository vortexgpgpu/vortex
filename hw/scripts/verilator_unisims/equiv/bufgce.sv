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

// BUFGCE in every CE_TYPE, with both STARTUP_SYNC settings and inverted pins.

`timescale 1ns/1ps
module tb;
  reg [63:0] state = 64'h2545f4914f6cdd1d;
  function automatic [63:0] rnd();
    state = state ^ (state << 13);
    state = state ^ (state >> 7);
    state = state ^ (state << 17);
    return state;
  endfunction

  integer cycles, mismatches = 0;
  reg [5:0] ce, i;
  wire [5:0] o_ref, o_dut;
  localparam string TYPES [6] = '{"SYNC", "ASYNC", "HARDSYNC", "SYNC", "ASYNC", "HARDSYNC"};
  for (genvar g = 0; g < 6; g = g + 1) begin : g_buf
    BUFGCE #(.CE_TYPE(TYPES[g]), .STARTUP_SYNC(g >= 3 ? "TRUE" : "FALSE"),
             .IS_CE_INVERTED(g % 2), .IS_I_INVERTED(g == 4))
      u_ref (.O(o_ref[g]), .CE(ce[g]), .I(i[g]));
    VXM_BUFGCE #(.CE_TYPE(TYPES[g]), .STARTUP_SYNC(g >= 3 ? "TRUE" : "FALSE"),
                 .IS_CE_INVERTED(g % 2), .IS_I_INVERTED(g == 4))
      u_dut (.O(o_dut[g]), .CE(ce[g]), .I(i[g]));
  end

  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    ce = 6'h3f;
    i = 6'h0;
    #200;
    for (integer n = 0; n < cycles; n = n + 1) begin
      ce = rnd();
      #1 i = rnd();
      #1;
      // the reference's enable latch starts X and settles once it is transparent
      if (n >= 8 && o_ref !== o_dut) begin
        mismatches = mismatches + 1;
        if (mismatches <= 10) $display("mismatch @%0t: ref=%b model=%b", $time, o_ref, o_dut);
      end
    end
    $display("EQUIV bufgce cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
