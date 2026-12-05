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
module RAM32M16 #(parameter [63:0] INIT_A = 64'h0, parameter [63:0] INIT_B = 64'h0, parameter [63:0] INIT_C = 64'h0, parameter [63:0] INIT_D = 64'h0,
  parameter [63:0] INIT_E = 64'h0, parameter [63:0] INIT_F = 64'h0, parameter [63:0] INIT_G = 64'h0, parameter [63:0] INIT_H = 64'h0,
  parameter [0:0] IS_WCLK_INVERTED = 1'b0)
  (output [1:0] DOA, output [1:0] DOB, output [1:0] DOC, output [1:0] DOD,
   output [1:0] DOE, output [1:0] DOF, output [1:0] DOG, output [1:0] DOH,
   input [4:0] ADDRA, input [4:0] ADDRB, input [4:0] ADDRC, input [4:0] ADDRD,
   input [4:0] ADDRE, input [4:0] ADDRF, input [4:0] ADDRG, input [4:0] ADDRH,
   input [1:0] DIA, input [1:0] DIB, input [1:0] DIC, input [1:0] DID,
   input [1:0] DIE, input [1:0] DIF, input [1:0] DIG, input [1:0] DIH,
   input WCLK, input WE);
  reg [63:0] mem_a = INIT_A;
  reg [63:0] mem_b = INIT_B;
  reg [63:0] mem_c = INIT_C;
  reg [63:0] mem_d = INIT_D;
  reg [63:0] mem_e = INIT_E;
  reg [63:0] mem_f = INIT_F;
  reg [63:0] mem_g = INIT_G;
  reg [63:0] mem_h = INIT_H;
  assign DOA = mem_a[ADDRA*2 +: 2];
  assign DOB = mem_b[ADDRB*2 +: 2];
  assign DOC = mem_c[ADDRC*2 +: 2];
  assign DOD = mem_d[ADDRD*2 +: 2];
  assign DOE = mem_e[ADDRE*2 +: 2];
  assign DOF = mem_f[ADDRF*2 +: 2];
  assign DOG = mem_g[ADDRG*2 +: 2];
  assign DOH = mem_h[ADDRH*2 +: 2];
  always @(posedge (WCLK ^ IS_WCLK_INVERTED))
    if (WE) begin
      mem_a[ADDRH*2 +: 2] <= DIA;
      mem_b[ADDRH*2 +: 2] <= DIB;
      mem_c[ADDRH*2 +: 2] <= DIC;
      mem_d[ADDRH*2 +: 2] <= DID;
      mem_e[ADDRH*2 +: 2] <= DIE;
      mem_f[ADDRH*2 +: 2] <= DIF;
      mem_g[ADDRH*2 +: 2] <= DIG;
      mem_h[ADDRH*2 +: 2] <= DIH;
    end
endmodule
