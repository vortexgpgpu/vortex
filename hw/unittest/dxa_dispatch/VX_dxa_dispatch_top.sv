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

// The DXA dispatcher with flat ports for the checks in main.cpp: one request
// stream, and each worker's setup-slot ready and idle (no active transfer)
// levels. A request is told apart by the output that takes it.
module VX_dxa_dispatch_top import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter NUM_OUTPUTS = 2
) (
    input  wire                                   clk,
    input  wire                                   reset,

    input  wire                                   in_valid,
    output wire                                   in_ready,

    input  wire [NUM_OUTPUTS-1:0]                 idle,
    output wire [NUM_OUTPUTS-1:0]                 out_valid,
    input  wire [NUM_OUTPUTS-1:0]                 out_ready
);
    VX_dxa_worker_req_if in_if[1]();
    VX_dxa_worker_req_if out_if[NUM_OUTPUTS]();

    assign in_if[0].valid     = in_valid;
    assign in_if[0].req_data  = '0;
    assign in_if[0].desc_data = '0;
    assign in_ready           = in_if[0].ready;

    for (genvar i = 0; i < NUM_OUTPUTS; ++i) begin : g_out
        assign out_valid[i]    = out_if[i].valid;
        assign out_if[i].ready = out_ready[i];
        `UNUSED_VAR (out_if[i].req_data)
        `UNUSED_VAR (out_if[i].desc_data)
    end

    VX_dxa_dispatch #(
        .NUM_INPUTS  (1),
        .NUM_OUTPUTS (NUM_OUTPUTS)
    ) dispatch (
        .clk     (clk),
        .reset   (reset),
        .req_in  (in_if),
        .prefer  (idle),
        .req_out (out_if)
    );

endmodule
