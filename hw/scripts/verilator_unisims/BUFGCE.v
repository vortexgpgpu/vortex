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
// Zero-delay Verilator model of the Xilinx UNISIM primitive (see README.md).

`timescale 1ps/1ps
module BUFGCE #(
  parameter LOC = "UNPLACED", parameter CE_TYPE = "SYNC", parameter [0:0] IS_CE_INVERTED = 1'b0,
  parameter [0:0] IS_I_INVERTED = 1'b0, parameter SIM_DEVICE = "ULTRASCALE",
  parameter STARTUP_SYNC = "FALSE"
) (output O, input CE, input I);
  initial begin
    if (!(CE_TYPE == "SYNC" || CE_TYPE == "ASYNC" || CE_TYPE == "HARDSYNC") ||
        !(STARTUP_SYNC == "FALSE" || STARTUP_SYNC == "TRUE"))
      $fatal(1, "BUFGCE model: illegal CE_TYPE/STARTUP_SYNC in %m");
  end
  wire i = I ^ IS_I_INVERTED;
  wire ce = CE ^ IS_CE_INVERTED;
  reg [2:0] ce_sync = 3'b0, gwe_sync = 3'b0;
  always @(posedge i) begin
    ce_sync  <= {ce_sync[1:0], ce};
    gwe_sync <= {gwe_sync[1:0], ~glbl.GSR};
  end
  wire gwe = (STARTUP_SYNC == "TRUE") ? gwe_sync[2] : ~glbl.GSR;
  wire ce_in = (CE_TYPE == "HARDSYNC") ? ce_sync[2] : ce;
  // The enable latch is transparent only while I is low (except ASYNC), so a
  // CE change cannot cut a high pulse short.
  reg en = 1'b0;
  always @* if (gwe && (CE_TYPE == "ASYNC" || !i)) en = ce_in;
  assign O = en & i;
endmodule
