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

`ifdef VX_CFG_TCU_WGMMA_ENABLE

// Warpgroup barrier commits of one TCU block.
//
// A WG_COMMIT arrives on a local barrier once its warp's earlier WGMMAs have
// read their operands. The block takes micro-ops in order and reads their
// operands as it takes them, so the array taking the commit is the milestone
// and no per-warp count is kept. Accumulators need no milestone: the
// scoreboard orders their reads. The commit passes through the array as a
// micro-op without a writeback. This module holds the arrivals, in order,
// until the barrier unit takes them.

module VX_tcu_wg_bar import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

    // the array's micro-ops
    VX_execute_if.monitor   execute_if,

    // a commit may enter the array, and enters it
    output wire             commit_ready,
    input wire              commit_fire,

    // barrier arrivals
    VX_txbar_bus_if.master  txbar_bus_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam NUM_LANES   = `VX_CFG_NUM_TCU_LANES;
    localparam QUEUE_DEPTH = 2;
    localparam TXBAR_DATAW = $bits(txbar_t);

    // The commit's arrival: the last active lane's operands, as for a barrier.
    txbar_t [NUM_LANES-1:0] lane_arrivals;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane_arrivals
        wire [`VX_CFG_XLEN-1:0] rs1 = execute_if.data.rs1_data[i];
        wire [`VX_CFG_XLEN-1:0] rs2 = execute_if.data.rs2_data[i];
        wire [BAR_ADDR_W-1:0] bar_addr;
        `CONCAT(bar_addr, rs1[NW_BITS-1:0], rs1[BAR_ID_SHIFT +: NB_BITS], NW_BITS, NB_BITS)
        assign lane_arrivals[i].addr      = bar_addr;
        assign lane_arrivals[i].is_done   = 1'b0;
        assign lane_arrivals[i].is_arrive = 1'b1;
        assign lane_arrivals[i].phase     = rs2[31];
        assign lane_arrivals[i].size_m1   = rs2[BAR_SIZE_W-1:0] - BAR_SIZE_W'(1);
        `UNUSED_VAR ({rs1, rs2})
    end

    txbar_t exec_arrival;
    VX_find_first #(
        .N       (NUM_LANES),
        .DATAW   (TXBAR_DATAW),
        .REVERSE (1)
    ) last_lane_sel (
        .valid_in   (execute_if.data.header.tmask),
        .data_in    (lane_arrivals),
        .data_out   (exec_arrival),
        `UNUSED_PIN (valid_out)
    );

    wire queue_full, queue_empty;
    wire arrival_fire = txbar_bus_if.valid && txbar_bus_if.ready;

    VX_fifo_queue #(
        .DATAW (TXBAR_DATAW),
        .DEPTH (QUEUE_DEPTH)
    ) arrival_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (commit_fire),
        .pop      (arrival_fire),
        .data_in  (exec_arrival),
        .data_out (txbar_bus_if.data),
        .empty    (queue_empty),
        .full     (queue_full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    assign commit_ready       = ~queue_full;
    assign txbar_bus_if.valid = ~queue_empty;

    `RUNTIME_ASSERT (~(commit_fire && queue_full),
        ("%t: *** %s a WG_COMMIT was taken with its arrival queue full", $time, INSTANCE_ID))

`ifndef SYNTHESIS
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_operand_checks
        wire [31:0] rs1 = execute_if.data.rs1_data[i][31:0];
        wire [31:0] rs2 = execute_if.data.rs2_data[i][31:0];
        wire bar_ok  = ~rs1[31] && (32'(rs1[BAR_ID_SHIFT-1:0]) < `VX_CFG_NUM_WARPS)
                    && ((rs1 >> BAR_ID_SHIFT) < `VX_CFG_NUM_BARRIERS);
        // The count is of arrivals, as for a local barrier: a warp may also
        // arrive, or commit again, in the same generation.
        wire size_ok = (rs2[30:0] != 0) && (32'(rs2[30:0]) <= (32'd1 << BAR_SIZE_W));
        `RUNTIME_ASSERT (~(commit_fire && execute_if.data.header.tmask[i]) || (bar_ok && size_ok),
            ("%t: *** %s WG_COMMIT needs a local barrier and 1 to %0d arrivals: wid=%0d, bar=0x%0h, arg=0x%0h",
                $time, INSTANCE_ID, 32'd1 << BAR_SIZE_W, execute_if.data.header.wid, rs1, rs2))
    end
`endif

`ifdef DBG_TRACE_PIPELINE
    always @(posedge clk) begin
        if (txbar_bus_if.valid && txbar_bus_if.ready) begin
            `TRACE(2, ("%t: %s arrival: bar=0x%0h, phase=%b, size_m1=%0d\n",
                $time, INSTANCE_ID, txbar_bus_if.data.addr, txbar_bus_if.data.phase, txbar_bus_if.data.size_m1))
        end
    end
`endif

endmodule

`endif
