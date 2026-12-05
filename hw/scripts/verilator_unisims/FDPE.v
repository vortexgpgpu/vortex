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
module FDPE #(parameter [0:0] INIT = 1'b1, parameter [0:0] IS_C_INVERTED = 1'b0,
              parameter [0:0] IS_D_INVERTED = 1'b0, parameter [0:0] IS_PRE_INVERTED = 1'b0)
  (output reg Q = INIT, input C, input CE, input PRE, input D);
  wire c   = C ^ IS_C_INVERTED;
  // Gating with GSR turns the release of GSR under an active PRE into an edge, keeping PRE level-sensitive.
  wire pre = (PRE ^ IS_PRE_INVERTED) & ~glbl.GSR;
  always @(posedge c or posedge pre or posedge glbl.GSR)
    if (glbl.GSR) Q <= INIT;
    else if (pre) Q <= 1'b1;
    else if (CE) Q <= D ^ IS_D_INVERTED;
endmodule
