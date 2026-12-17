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

module VX_split_join import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_WARPS = `VX_CFG_NUM_WARPS,
    parameter WID_W     = `LOG2UP(NUM_WARPS),
    parameter OUT_REG   = 0
) (
    input  wire                     clk,
    input  wire                     reset,
    input  wire [NUM_WARPS-1:0]     active_warps,
    input  wire                     split_valid,
    input  wire                     sjoin_valid,
    input  wire [WID_W-1:0]         wid,
    input  split_t                  split,
    input  join_t                   sjoin,
    input  wire [WID_W-1:0]         stack_wid,
    output wire                     join_valid,
    output wire                     join_is_dvg,
    output wire                     join_is_else,
    output wire [WID_W-1:0]         join_wid,
    output wire [`VX_CFG_NUM_THREADS-1:0]  join_tmask,
    output wire [PC_BITS-1:0]       join_pc,
    output wire [DV_STACK_SIZEW-1:0] stack_ptr
);
    `UNUSED_SPARAM (INSTANCE_ID)

    if (NT_BITS != 0) begin : g_enable
        wire [NUM_WARPS-1:0][DV_STACK_SIZEW-1:0] ipdom_wr_ptr;
        wire [`VX_CFG_NUM_THREADS-1:0] orig_tmask;
        wire [PC_BITS-1:0] next_pc;
        wire ipdom_idx;

        wire [(`VX_CFG_NUM_THREADS + PC_BITS)-1:0] ipdom_val = {split.then_tmask | split.else_tmask, split.next_pc};

        wire sjoin_is_dvg = (sjoin.stack_ptr != ipdom_wr_ptr[wid]);

        VX_ipdom_stack #(
            .WIDTH     (`VX_CFG_NUM_THREADS + PC_BITS),
            .DEPTH     (DV_STACK_SIZE),
            .NUM_WARPS (NUM_WARPS),
            .WID_W     (WID_W)
        ) ipdom_stack (
            .clk   (clk),
            .reset (reset),
            .clear (~active_warps), // a launch never finds the previous warp's entries
            .wid   (wid),
            .d_val (ipdom_val),
            .push  (split_valid && split.is_dvg),
            .pop   (sjoin_valid && sjoin_is_dvg),
            .rd_ptr(sjoin.stack_ptr),
            .q_val ({orig_tmask, next_pc}),
            .q_idx (ipdom_idx),
            .wr_ptr(ipdom_wr_ptr),
            `UNUSED_PIN (empty),
            `UNUSED_PIN (full)
        );

        wire [`VX_CFG_NUM_THREADS-1:0] join_tmask_n = ipdom_idx ? orig_tmask : (~sjoin.tmask & orig_tmask);

        VX_pipe_register #(
            .DATAW  (1 + WID_W + 1 +  1 + `VX_CFG_NUM_THREADS + PC_BITS),
            .RESETW (1),
            .DEPTH  (OUT_REG)
        ) pipe_reg (
            .clk      (clk),
            .reset    (reset),
            .enable   (1'b1),
            .data_in  ({sjoin_valid, wid,      sjoin_is_dvg, ~ipdom_idx,   join_tmask_n, next_pc}),
            .data_out ({join_valid,  join_wid, join_is_dvg,  join_is_else, join_tmask,   join_pc})
        );

        assign stack_ptr = ipdom_wr_ptr[stack_wid];

    end else begin : g_disable

        `UNUSED_VAR ({clk, reset, active_warps, split, sjoin, stack_wid, split_valid})
        assign join_valid = sjoin_valid;
        assign join_wid = wid;
        assign join_is_dvg = 0;
        assign join_is_else = 0;
        assign join_tmask = 1'b1;
        assign join_pc = '0;
        assign stack_ptr = '0;

    end

endmodule
