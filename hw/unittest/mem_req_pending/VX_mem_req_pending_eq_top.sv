// Copyright © 2019-2026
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

// VX_mem_req_pending beside its previous implementation (VX_mem_req_pending_ref:
// the lagged VX_pending_size counter and a sum compare): main.cpp checks that
// both report the same empty in every cycle.
module VX_mem_req_pending_eq_top #(
    parameter NUM_INPUTS  = 1,
    parameter NUM_OUTPUTS = 1
) (
    input wire                   clk,
    input wire                   reset,
    input wire [NUM_INPUTS-1:0]  in_fire,
    input wire [NUM_OUTPUTS-1:0] out_fire,
    output wire                  empty,
    output wire                  empty_ref
);
    VX_mem_req_pending #(
        .NUM_INPUTS  (NUM_INPUTS),
        .NUM_OUTPUTS (NUM_OUTPUTS)
    ) dut (
        .clk      (clk),
        .reset    (reset),
        .in_fire  (in_fire),
        .out_fire (out_fire),
        .empty    (empty)
    );

    VX_mem_req_pending_ref #(
        .NUM_INPUTS  (NUM_INPUTS),
        .NUM_OUTPUTS (NUM_OUTPUTS)
    ) ref_i (
        .clk      (clk),
        .reset    (reset),
        .in_fire  (in_fire),
        .out_fire (out_fire),
        .empty    (empty_ref)
    );
endmodule
