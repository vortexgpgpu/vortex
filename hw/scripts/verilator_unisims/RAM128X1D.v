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
module RAM128X1D #(parameter [127:0] INIT = 128'h0, parameter [0:0] IS_WCLK_INVERTED = 1'b0)
  (output DPO, output SPO, input [6:0] A, input D,
   input [6:0] DPRA, input WCLK, input WE);
  reg [127:0] mem = INIT;
  wire [6:0] a = A;
  wire [6:0] dpra = DPRA;
  assign SPO = mem[a];
  assign DPO = mem[dpra];
  always @(posedge (WCLK ^ IS_WCLK_INVERTED)) if (WE) mem[a] <= D;
endmodule
