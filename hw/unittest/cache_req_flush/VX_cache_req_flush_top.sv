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

`include "VX_cache_define.vh"

// One VX_cache_req_port per cache role, instance {SHARED_LLC, WRITEBACK}, all
// shown the same request: a flush token of the given fence operation, or a
// plain read. main.cpp checks what each says the token owes its level.
module VX_cache_req_flush_top import VX_gpu_pkg::*; (
    input wire                          clk,
    input wire                          reset,
    input wire                          in_valid,
    input wire                          is_flush,
    input wire [`VX_FENCE_OP_BITS-1:0]  op,
    input wire                          pending_load,
    input wire                          pending_owed,
    input wire                          rsp_take,
    output wire [3:0]                   flush,
    output wire [3:0]                   flush_walk,
    output wire [3:0]                   flush_work,
    output wire [3:0][`VX_FENCE_OP_BITS-1:0] flush_op,
    output wire [3:0]                   pending,
    output wire [3:0]                   bank_valid    // a request reaches the banks
);
    mem_bus_attr_t attr;
    always_comb begin
        attr = '0;
        if (is_flush) begin
            attr = mem_flush_attr(fence_op_t'(op));
        end
    end

    for (genvar i = 0; i < 4; ++i) begin : g_port
        wire unused_in_ready, unused_req_valid, unused_req_ready, unused_stage_valid;
        wire [`UP(MEM_ATTR_WIDTH)-1:0] in_attr = `UP(MEM_ATTR_WIDTH)'(attr);
        wire bank_valid_w;
        fence_op_t op_w;

        VX_cache_req_port #(
            .SHARED_LLC (i / 2),
            .WRITEBACK  (i % 2)
        ) port (
            .clk            (clk),
            .reset          (reset),
            .in_valid       (in_valid),
            .in_rw          (1'b0),
            .in_addr        ('0),
            .in_data        ('0),
            .in_byteen      ('0),
            .in_attr        (in_attr),
            .in_tag         ('0),
            .in_ready       (unused_in_ready),
            .flush          (flush[i]),
            .flush_walk     (flush_walk[i]),
            .flush_work     (flush_work[i]),
            .flush_op       (op_w),
            .flush_hold     (1'b0),
            .dbg_stall      (1'b0),
            .pending_load   (pending_load),
            .pending_owed   (pending_owed),
            .rsp_take       (rsp_take),
            .pending        (pending[i]),
            .req_valid      (unused_req_valid),
            .req_ready      (unused_req_ready),
            .merge_follower (1'b0),
            .merge_ready    (1'b0),
            .merge_mask     ('0),
            .merge_slots    ('0),
            .stage_valid    (unused_stage_valid),
            .bank_valid     (bank_valid_w),
            `UNUSED_PIN     (bank_data),
            .bank_ready     (1'b1)
        );
        assign flush_op[i]   = op_w;
        assign bank_valid[i] = bank_valid_w;
        `UNUSED_VAR ({unused_in_ready, unused_req_valid, unused_req_ready, unused_stage_valid})
    end

endmodule
