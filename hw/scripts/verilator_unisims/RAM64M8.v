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
module RAM64M8 #(parameter [63:0] INIT_A = 64'h0, parameter [63:0] INIT_B = 64'h0, parameter [63:0] INIT_C = 64'h0, parameter [63:0] INIT_D = 64'h0,
  parameter [63:0] INIT_E = 64'h0, parameter [63:0] INIT_F = 64'h0, parameter [63:0] INIT_G = 64'h0, parameter [63:0] INIT_H = 64'h0,
  parameter [0:0] IS_WCLK_INVERTED = 1'b0)
  (output DOA, output DOB, output DOC, output DOD,
   output DOE, output DOF, output DOG, output DOH,
   input [5:0] ADDRA, input [5:0] ADDRB, input [5:0] ADDRC, input [5:0] ADDRD,
   input [5:0] ADDRE, input [5:0] ADDRF, input [5:0] ADDRG, input [5:0] ADDRH,
   input DIA, input DIB, input DIC, input DID,
   input DIE, input DIF, input DIG, input DIH,
   input WCLK, input WE);
  reg [63:0] mem_a = INIT_A;
  reg [63:0] mem_b = INIT_B;
  reg [63:0] mem_c = INIT_C;
  reg [63:0] mem_d = INIT_D;
  reg [63:0] mem_e = INIT_E;
  reg [63:0] mem_f = INIT_F;
  reg [63:0] mem_g = INIT_G;
  reg [63:0] mem_h = INIT_H;
  assign DOA = mem_a[ADDRA*1 +: 1];
  assign DOB = mem_b[ADDRB*1 +: 1];
  assign DOC = mem_c[ADDRC*1 +: 1];
  assign DOD = mem_d[ADDRD*1 +: 1];
  assign DOE = mem_e[ADDRE*1 +: 1];
  assign DOF = mem_f[ADDRF*1 +: 1];
  assign DOG = mem_g[ADDRG*1 +: 1];
  assign DOH = mem_h[ADDRH*1 +: 1];
  always @(posedge (WCLK ^ IS_WCLK_INVERTED))
    if (WE) begin
      mem_a[ADDRH*1 +: 1] <= DIA;
      mem_b[ADDRH*1 +: 1] <= DIB;
      mem_c[ADDRH*1 +: 1] <= DIC;
      mem_d[ADDRH*1 +: 1] <= DID;
      mem_e[ADDRH*1 +: 1] <= DIE;
      mem_f[ADDRH*1 +: 1] <= DIF;
      mem_g[ADDRH*1 +: 1] <= DIG;
      mem_h[ADDRH*1 +: 1] <= DIH;
    end
endmodule
