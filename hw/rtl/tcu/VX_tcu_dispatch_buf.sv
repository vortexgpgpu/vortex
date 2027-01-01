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

// A TCU block's dispatch output buffer, with one copy of the micro-op's
// control ({op_type, op_args}, and at XLEN 64 its packed word selects) per
// FEDP array row beside it: one register would drive the operand selects of
// the whole array, across its full width. The copies take the buffer's inputs
// and handshake, so they hold its control fields (VX_tcu_core decodes each
// row's selects from its copy).
module VX_tcu_dispatch_buf import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter OUT_BUF = 3
) (
    input wire clk,
    input wire reset,

    VX_execute_if.slave  in_if,
    VX_execute_if.master out_if,
    output wire [TCU_PE_M-1:0][TCU_PE_CTRL_W-1:0] pe_ctrl
);
    `UNUSED_SPARAM (INSTANCE_ID)

    VX_elastic_buffer #(
        .DATAW   (execute_data_bits(`VX_CFG_NUM_TCU_LANES)),
        .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF))
    ) out_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (in_if.valid),
        .ready_in  (in_if.ready),
        .data_in   (in_if.data),
        .data_out  (out_if.data),
        .valid_out (out_if.valid),
        .ready_out (out_if.ready)
    );

    wire [TCU_PE_CTRL_W-1:0] ctrl_in = tcu_row_ctrl(in_if.data.op_type, in_if.data.op_args, in_if.data.header.wb);

    for (genvar r = 0; r < TCU_PE_M; ++r) begin : g_rows
        wire ctrl_valid, ctrl_ready;
        `PRESERVE_CELL VX_elastic_buffer #(
            .DATAW   (TCU_PE_CTRL_W),
            .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
            .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF))
        ) ctrl_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (in_if.valid),
            .ready_in  (ctrl_ready),
            .data_in   (ctrl_in),
            .data_out  (pe_ctrl[r]),
            .valid_out (ctrl_valid),
            .ready_out (out_if.ready)
        );
        `UNUSED_VAR ({ctrl_valid, ctrl_ready})
        `RUNTIME_ASSERT((ctrl_valid == out_if.valid) && (ctrl_ready == in_if.ready)
                     && (~ctrl_valid || (pe_ctrl[r] == tcu_row_ctrl(out_if.data.op_type, out_if.data.op_args, out_if.data.header.wb))),
            ("%t: %s: dispatch control copy %0d left the output buffer's state", $time, INSTANCE_ID, r))
    end

endmodule
