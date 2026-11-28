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
module SRL16E #(parameter [15:0] INIT = 16'h0, parameter [0:0] IS_CLK_INVERTED = 1'b0)
  (output Q, input A0, input A1, input A2, input A3, input CE, input CLK, input D);
  reg [15:0] data = INIT;
  assign Q = data[{A3, A2, A1, A0}];
  always @(posedge (CLK ^ IS_CLK_INVERTED)) if (CE) data <= {data[14:0], D};
endmodule
