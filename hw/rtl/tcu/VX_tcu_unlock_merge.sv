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

`ifdef VX_CFG_TCU_ASYNC_ENABLE

// Merges the warp releases of several registered raisers (the TCU blocks and
// the SFU block serving the same warps) onto one VX_sched_unlock_if port. A
// release sets its warp's pending bit; a round-robin sends one pending warp per
// cycle from the output register. A sole raiser drives the port directly.
//
// Forward progress (V-FP-1): the port has no ready, so a pending bit waits at
// most NUM_WARPS cycles; a warp is held by at most one op, so it is never
// pending twice. Stress: NUM_SFU_BLOCKS=1 with ISSUE_WIDTH=4.
module VX_tcu_unlock_merge import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_REQS = 2
) (
    input wire                              clk,
    input wire                              reset,

    input wire [NUM_REQS-1:0]               req_valid,
    input wire [NUM_REQS-1:0][NW_WIDTH-1:0] req_wid,

    VX_sched_unlock_if.master               sched_unlock_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    if (NUM_REQS == 1) begin : g_direct

        `UNUSED_VAR ({clk, reset})
        assign sched_unlock_if.valid = req_valid[0];
        assign sched_unlock_if.wid   = req_wid[0];

    end else begin : g_merge

        localparam NW = `VX_CFG_NUM_WARPS;

        reg [NW-1:0] pending_r;
        logic [NW-1:0] raised;
        always_comb begin
            raised = '0;
            for (int i = 0; i < NUM_REQS; ++i) begin
                if (req_valid[i]) begin
                    raised[req_wid[i]] = 1'b1;
                end
            end
        end
        wire [NW-1:0] pending = pending_r | raised;

        wire [NW_WIDTH-1:0] grant_index;
        wire [NW-1:0]       grant_onehot;
        wire                grant_valid;

        // OR-tree priority masks: the same grants as the carry chains, in
        // log depth over the warps.
        VX_rr_arbiter #(
            .NUM_REQS (NW),
            .OR_TREE  (1)
        ) arbiter (
            .clk          (clk),
            .reset        (reset),
            .requests     (pending),
            .grant_index  (grant_index),
            .grant_onehot (grant_onehot),
            .grant_valid  (grant_valid),
            .grant_ready  (1'b1)
        );

        reg                valid_r;
        reg [NW_WIDTH-1:0] wid_r;
        always @(posedge clk) begin
            if (reset) begin
                pending_r <= '0;
                valid_r   <= 1'b0;
            end else begin
                pending_r <= pending & ~grant_onehot;
                valid_r   <= grant_valid;
            end
            wid_r <= grant_index;
        end

        assign sched_unlock_if.valid = valid_r;
        assign sched_unlock_if.wid   = wid_r;

        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_once
            `RUNTIME_ASSERT (~(req_valid[i] && pending_r[req_wid[i]]),
                ("%t: *** %s: warp %0d released while a release is pending", $time, INSTANCE_ID, req_wid[i]))
        end
    end

endmodule

`endif // VX_CFG_TCU_ASYNC_ENABLE
