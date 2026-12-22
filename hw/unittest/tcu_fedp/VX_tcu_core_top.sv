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

module VX_tcu_core_top import VX_gpu_pkg::*, VX_tcu_pkg::*; (
    `SCOPE_IO_DECL

    input wire clk,
    input wire reset,

`ifdef TCU_META_ENABLE
    // Metadata write port (MX scales, sparse masks), as VX_tcu_agu drives it
    input wire                     ext_meta_wr_en,
    input wire [NW_WIDTH-1:0]      ext_meta_wr_wid,
    input wire [4:0]               ext_meta_wr_idx,
    input wire [TCU_BLOCK_CAP-1:0] ext_meta_wr_mask,
    input wire [TCU_BLOCK_CAP-1:0][31:0] ext_meta_wr_data,
`endif

    // Dispatch Interface
    input wire execute_valid,
    input wire [execute_data_bits(`VX_CFG_NUM_TCU_LANES)-1:0] execute_data,
    output wire execute_ready,

    // Commit Interface
    output wire result_valid,
    output wire [result_data_bits(`VX_CFG_NUM_TCU_LANES)-1:0] result_data,
    input wire result_ready
);
    VX_execute_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) execute_if();

    VX_result_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) result_if();

    assign execute_if.valid = execute_valid;
    assign execute_if.data = execute_data;
    assign execute_ready = execute_if.ready;

    VX_tcu_core #(
        .INSTANCE_ID ("tcu")
    ) tcu_core (
        `SCOPE_IO_BIND (0)
        .clk        (clk),
        .reset      (reset),
    `ifdef TCU_META_ENABLE
        .ext_meta_wr_en   (ext_meta_wr_en),
        .ext_meta_wr_wid  (ext_meta_wr_wid),
        .ext_meta_wr_idx  (ext_meta_wr_idx),
        .ext_meta_wr_mask (ext_meta_wr_mask),
        .ext_meta_wr_data (ext_meta_wr_data),
    `endif
        .execute_if (execute_if),
        .result_if  (result_if)
    );

    assign result_valid = result_if.valid;
    assign result_data = result_if.data;
    assign result_if.ready = result_ready;

endmodule
