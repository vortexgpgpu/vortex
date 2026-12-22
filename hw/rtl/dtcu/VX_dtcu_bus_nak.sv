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

// DTCU start bus end for an engine that is not built: every start request
// gets ticket 0, the same answer a full queue gives. Software is expected to
// read the capability bits and not to submit to an absent engine; with this
// answer a program that does so anyway sees a rejected submission, not a hang
// inside the instruction.

module VX_dtcu_bus_nak import VX_gpu_pkg::*; #(
    parameter TAG_WIDTH = 1
) (
    input wire              clk,
    input wire              reset,

    VX_dtcu_bus_if.slave    bus_if
);
    reg                 rsp_valid_r;
    reg [TAG_WIDTH-1:0] rsp_tag_r;

    assign bus_if.req_ready = ~rsp_valid_r || bus_if.rsp_ready;

    wire req_fire = bus_if.req_valid && bus_if.req_ready;

    always @(posedge clk) begin
        if (reset) begin
            rsp_valid_r <= 1'b0;
        end else begin
            if (req_fire) begin
                rsp_valid_r <= 1'b1;
            end else if (bus_if.rsp_ready) begin
                rsp_valid_r <= 1'b0;
            end
        end
        if (req_fire) begin
            rsp_tag_r <= bus_if.req_data.tag;
        end
    end

    assign bus_if.rsp_valid       = rsp_valid_r;
    assign bus_if.rsp_data.ticket = 32'd0;
    assign bus_if.rsp_data.tag    = rsp_tag_r;

    `UNUSED_VAR (bus_if.req_data.engine)
    `UNUSED_VAR (bus_if.req_data.addr)

endmodule
