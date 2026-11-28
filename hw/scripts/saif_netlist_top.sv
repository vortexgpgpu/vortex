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

// Top for the Verilator netlist-SAIF run (hw/syn/xilinx/dut 'netlist-saif').
// Instantiates the funcsim netlist's glbl (its GSR drives the primitive models)
// and the user testbench, and starts SAIF capture at VX_SAIF_START ns.
//   VX_SAIF_TB    testbench top module
//   VX_SAIF_DUT   DUT instance path inside the testbench
//   VX_SAIF_START capture start time in ns (skip reset / warm-up)
// The SAIF file name comes from +SAIF=<file>.

`timescale 1ns/1ps

module vx_saif_top;
    glbl glbl ();
    `VX_SAIF_TB tb ();

    string saif_file = "netlist_raw.saif";

    initial begin
        void'($value$plusargs("SAIF=%s", saif_file));
        #(`VX_SAIF_START);
        $dumpfile(saif_file);
        $dumpvars(0, tb.`VX_SAIF_DUT);
    end
endmodule
