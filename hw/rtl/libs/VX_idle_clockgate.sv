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

// Clock gate of a whole unit, owned by its parent: open during reset, while
// `active` is high, and for LINGER cycles after it falls. The parent builds
// `active` from the unit's registered busy and the valids of every port, so a
// request wakes the unit in the cycle it arrives. clk_en is the gate's enable,
// for the parent's assertions. Built only with clock gating (see VX_clockgate).

`TRACING_OFF

module VX_idle_clockgate #(
    parameter LINGER = 16
) (
    input  wire clk_in,
    input  wire reset,
    input  wire active,
    output wire clk_en,
    output wire clk_out
);
    `STATIC_ASSERT (LINGER > 0, ("invalid parameter"))

    localparam CNTW = `CLOG2(LINGER + 1);

    reg [CNTW-1:0] linger_r;
    always @(posedge clk_in) begin
        if (reset || active) begin
            linger_r <= CNTW'(LINGER);
        end else if (linger_r != 0) begin
            linger_r <= linger_r - CNTW'(1);
        end
    end

    assign clk_en = reset || active || (linger_r != 0);

    VX_clockgate cg (
        .clk_in  (clk_in),
        .en      (clk_en),
        .clk_out (clk_out)
    );

endmodule

`TRACING_ON
