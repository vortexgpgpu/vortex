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
// Four 32x2 LUT RAMs: asynchronous reads at ADDRA..ADDRD, a common write at ADDRD.

`timescale 1ps/1ps
module RAM32M #(
  parameter [63:0] INIT_A = 64'h0, parameter [63:0] INIT_B = 64'h0,
  parameter [63:0] INIT_C = 64'h0, parameter [63:0] INIT_D = 64'h0,
  parameter [0:0] IS_WCLK_INVERTED = 1'b0
) (
  output [1:0] DOA, output [1:0] DOB, output [1:0] DOC, output [1:0] DOD,
  input [4:0] ADDRA, input [4:0] ADDRB, input [4:0] ADDRC, input [4:0] ADDRD,
  input [1:0] DIA, input [1:0] DIB, input [1:0] DIC, input [1:0] DID, input WCLK, input WE
);
  reg [63:0] mem_a = INIT_A, mem_b = INIT_B, mem_c = INIT_C, mem_d = INIT_D;
  assign DOA = mem_a[2*ADDRA +: 2];
  assign DOB = mem_b[2*ADDRB +: 2];
  assign DOC = mem_c[2*ADDRC +: 2];
  assign DOD = mem_d[2*ADDRD +: 2];
  always @(posedge (WCLK ^ IS_WCLK_INVERTED)) if (WE) begin
    mem_a[2*ADDRD +: 2] <= DIA;
    mem_b[2*ADDRD +: 2] <= DIB;
    mem_c[2*ADDRD +: 2] <= DIC;
    mem_d[2*ADDRD +: 2] <= DID;
  end
endmodule
