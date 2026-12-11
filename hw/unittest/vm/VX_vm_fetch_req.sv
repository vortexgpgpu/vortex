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

`include "VX_define.vh"

// The write fields of a fetch request as the core's icache port carries them
// when its L1 word is wider than an instruction: the harness drives the fetch
// side's (an instruction wide, as a core without the fetch L0 does), and a
// fetch writes nothing, so the wider word's fields are zero, as the core's L0
// makes them.
module VX_vm_fetch_req #(
    parameter FETCH_SIZE = 4,
    parameter L1_SIZE    = 8,
    parameter ATTR_WIDTH = 1
) (
    input  wire                    rw_in,
    input  wire [FETCH_SIZE*8-1:0] data_in,
    input  wire [FETCH_SIZE-1:0]   byteen_in,
    input  wire [ATTR_WIDTH-1:0]   attr_in,

    output wire                    rw_out,
    output wire [L1_SIZE*8-1:0]    data_out,
    output wire [L1_SIZE-1:0]      byteen_out,
    output wire [ATTR_WIDTH-1:0]   attr_out
);
    `UNUSED_VAR ({data_in, byteen_in})

    assign rw_out     = rw_in;
    assign data_out   = '0;
    assign byteen_out = '0;
    assign attr_out   = attr_in;

endmodule
