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

`include "VX_fpu_define.vh"

// The core's FPU unit as a synthesis DUT: VX_fpu_unit (lane dispatch, the FPU
// blocks, lane gather) with its interfaces as ports, at the configured issue
// width, FPU blocks and lanes. The FPU type is the build's (the gates use STD).
module VX_fpu_unit_top import VX_gpu_pkg::*, VX_fpu_pkg::*; #(
    parameter DISPATCH_DATAW = $bits(dispatch_t),
    parameter COMMIT_DATAW   = $bits(commit_t),
    parameter FFLAGS_W       = $bits(fflags_t)
) (
    input  wire                                                  clk,
    input  wire                                                  reset,

    input  wire [`VX_CFG_ISSUE_WIDTH-1:0]                        dispatch_valid,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][DISPATCH_DATAW-1:0]    dispatch_data,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0]                        dispatch_ready,

    output wire [`VX_CFG_ISSUE_WIDTH-1:0]                        commit_valid,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][COMMIT_DATAW-1:0]      commit_data,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0]                        commit_ready,

    output wire [`VX_CFG_NUM_FPU_BLOCKS-1:0]                     csr_write_enable,
    output wire [`VX_CFG_NUM_FPU_BLOCKS-1:0][NW_WIDTH-1:0]       csr_write_wid,
    output wire [`VX_CFG_NUM_FPU_BLOCKS-1:0][FFLAGS_W-1:0]       csr_write_fflags,
    output wire [`VX_CFG_NUM_FPU_BLOCKS-1:0][NW_WIDTH-1:0]       csr_read_wid,
    input  wire [`VX_CFG_NUM_FPU_BLOCKS-1:0][INST_FRM_BITS-1:0]  csr_read_frm
);
    VX_dispatch_if dispatch_if [`VX_CFG_ISSUE_WIDTH] ();
    VX_commit_if   commit_if   [`VX_CFG_ISSUE_WIDTH] ();
    VX_fpu_csr_if  fpu_csr_if  [`VX_CFG_NUM_FPU_BLOCKS] ();

    for (genvar i = 0; i < `VX_CFG_ISSUE_WIDTH; ++i) begin : g_ports
        assign dispatch_if[i].valid = dispatch_valid[i];
        assign dispatch_if[i].data  = dispatch_data[i];
        assign dispatch_ready[i]    = dispatch_if[i].ready;

        assign commit_valid[i]      = commit_if[i].valid;
        assign commit_data[i]       = commit_if[i].data;
        assign commit_if[i].ready   = commit_ready[i];
    end

    for (genvar b = 0; b < `VX_CFG_NUM_FPU_BLOCKS; ++b) begin : g_csr
        assign csr_write_enable[b]    = fpu_csr_if[b].write_enable;
        assign csr_write_wid[b]       = fpu_csr_if[b].write_wid;
        assign csr_write_fflags[b]    = fpu_csr_if[b].write_fflags;
        assign csr_read_wid[b]        = fpu_csr_if[b].read_wid;
        assign fpu_csr_if[b].read_frm = csr_read_frm[b];
    end

    VX_fpu_unit #(
        .INSTANCE_ID ("fpu_unit_top")
    ) fpu_unit (
        .clk         (clk),
        .reset       (reset),
        .dispatch_if (dispatch_if),
        .commit_if   (commit_if),
        .fpu_csr_if  (fpu_csr_if)
    );

endmodule
