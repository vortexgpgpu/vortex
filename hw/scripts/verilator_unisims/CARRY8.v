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
module CARRY8 #(parameter CARRY_TYPE = "SINGLE_CY8")
  (output [7:0] CO, output [7:0] O, input CI, input CI_TOP, input [7:0] DI, input [7:0] S);
  wire [8:0] c;
  assign c[0] = CI;
  for (genvar i = 0; i < 8; i++) begin : g
    wire cin = (i == 4 && CARRY_TYPE == "DUAL_CY4") ? CI_TOP : c[i];
    assign O[i]   = S[i] ^ cin;
    assign c[i+1] = S[i] ? cin : DI[i];
  end
  assign CO = c[8:1];
endmodule
