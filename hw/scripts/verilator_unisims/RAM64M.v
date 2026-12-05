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

// Zero-delay Verilator model of the Xilinx UNISIM primitive (see README.md).

`timescale 1ps/1ps
module RAM64M #(parameter [63:0] INIT_A = 64'h0, parameter [63:0] INIT_B = 64'h0, parameter [63:0] INIT_C = 64'h0, parameter [63:0] INIT_D = 64'h0,
  parameter [0:0] IS_WCLK_INVERTED = 1'b0)
  (output DOA, output DOB, output DOC, output DOD,
   input [5:0] ADDRA, input [5:0] ADDRB, input [5:0] ADDRC, input [5:0] ADDRD,
   input DIA, input DIB, input DIC, input DID,
   input WCLK, input WE);
  reg [63:0] mem_a = INIT_A;
  reg [63:0] mem_b = INIT_B;
  reg [63:0] mem_c = INIT_C;
  reg [63:0] mem_d = INIT_D;
  assign DOA = mem_a[ADDRA*1 +: 1];
  assign DOB = mem_b[ADDRB*1 +: 1];
  assign DOC = mem_c[ADDRC*1 +: 1];
  assign DOD = mem_d[ADDRD*1 +: 1];
  always @(posedge (WCLK ^ IS_WCLK_INVERTED))
    if (WE) begin
      mem_a[ADDRD*1 +: 1] <= DIA;
      mem_b[ADDRD*1 +: 1] <= DIB;
      mem_c[ADDRD*1 +: 1] <= DIC;
      mem_d[ADDRD*1 +: 1] <= DID;
    end
endmodule
