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

`include "VX_platform.vh"

// Brings each bit of data_in into clk's domain through STAGES flip-flops.
// Bits are synchronized independently, so a multi-bit value must change one
// bit at a time (a level, a toggle or a Gray code).
`TRACING_OFF
module VX_cdc_sync #(
    parameter DATAW            = 1,
    parameter STAGES           = 2,
    parameter [DATAW-1:0] INIT = '0
) (
    input  wire             clk,
    input  wire             reset,
    input  wire [DATAW-1:0] data_in,
    output wire [DATAW-1:0] data_out
);
    `STATIC_ASSERT(STAGES >= 2, ("invalid parameter: STAGES=%0d", STAGES))

    (* ASYNC_REG = "TRUE" *) reg [STAGES-1:0][DATAW-1:0] sync_r;

    always @(posedge clk) begin
        if (reset) begin
            sync_r <= {STAGES{INIT}};
        end else begin
            sync_r <= {sync_r[STAGES-2:0], data_in};
        end
    end

    assign data_out = sync_r[STAGES-1];

endmodule
`TRACING_ON
