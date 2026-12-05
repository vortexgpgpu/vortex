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
module RAM32X1D #(parameter [31:0] INIT = 32'h0, parameter [0:0] IS_WCLK_INVERTED = 1'b0)
  (output DPO, output SPO, input A0, input A1, input A2, input A3, input A4, input D,
   input DPRA0, input DPRA1, input DPRA2, input DPRA3, input DPRA4, input WCLK, input WE);
  reg [31:0] mem = INIT;
  wire [4:0] a = {A4, A3, A2, A1, A0};
  wire [4:0] dpra = {DPRA4, DPRA3, DPRA2, DPRA1, DPRA0};
  assign SPO = mem[a];
  assign DPO = mem[dpra];
  always @(posedge (WCLK ^ IS_WCLK_INVERTED)) if (WE) mem[a] <= D;
endmodule
