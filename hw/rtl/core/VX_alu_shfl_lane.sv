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

// One lane of SHFL in an ALU as wide as the warp: the source lane's value when
// in bounds and active, the lane's own otherwise. The lane's id is an input, so
// every lane is the same module.
module VX_alu_shfl_lane import VX_gpu_pkg::*; #(
    parameter NUM_LANES = 2,
    parameter LANE_BITS = `CLOG2(NUM_LANES)
) (
    input wire [LANE_BITS-1:0] lane_id,
    input wire [1:0]        op,
    // the lane's packed select operand: {mask, cval, bval} at 6-bit strides
    input wire [`VX_CFG_XLEN-1:0] sel,
    input wire [NUM_LANES-1:0] tmask,
    input wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] data,
    // the lane's own value, wired apart so it needs no lane mux
    input wire [`VX_CFG_XLEN-1:0] self_data,
    output wire [`VX_CFG_XLEN-1:0] result
);
    // The source lane is read before its bound check resolves, which
    // only picks between that read and the lane's own value.
    shfl_src_t src;
    assign src = shfl_src(lane_id, op, sel);
    wire take_lane = src.in_bounds && tmask[src.lane];
    assign result = take_lane ? data[src.lane] : self_data;

endmodule
