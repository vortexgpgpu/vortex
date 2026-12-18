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

module VX_operands import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] perf_stalls,
`endif

    VX_writeback_if.slave   writeback_if,
    VX_scoreboard_if.slave  scoreboard_if,
    VX_operands_if.master   operands_if
);

    localparam OUT_DATAW = $bits(operands_t);

    // Several collectors and multi-packet instructions: an instruction's packets
    // must leave together (g_packet_lock).
    localparam OUT_ARB_STICKY = (`VX_CFG_NUM_OPCS != 1) && (SIMD_COUNT != 1);

`ifdef PERF_ENABLE
    wire [`VX_CFG_NUM_OPCS-1:0][PERF_CTR_BITS-1:0] per_opc_perf_stalls;
`endif

    VX_operands_if per_opc_operands_if[`VX_CFG_NUM_OPCS]();

    wire [NUM_OPCS_W-1:0] sb_opc, wb_opc;
    if (`VX_CFG_NUM_OPCS != 1) begin : g_wis_opc
        assign sb_opc = NUM_OPCS_W'(scoreboard_if.data.wis % `VX_CFG_NUM_OPCS);
        assign wb_opc = NUM_OPCS_W'(writeback_if.data.wis % `VX_CFG_NUM_OPCS);
    end else begin : g_wis_opc
        assign sb_opc = 0;
        assign wb_opc = 0;
    end

    wire [`VX_CFG_NUM_OPCS-1:0] scoreboard_ready_in;
    assign scoreboard_if.ready = scoreboard_ready_in[sb_opc];

    for (genvar i = 0; i < `VX_CFG_NUM_OPCS; i++) begin : g_collectors
        // select scoreboard interface
        VX_scoreboard_if opc_scoreboard_if();
        assign opc_scoreboard_if.valid = scoreboard_if.valid && (sb_opc == i);
        assign opc_scoreboard_if.data  = scoreboard_if.data;
        assign scoreboard_ready_in[i]  = opc_scoreboard_if.ready;

        // select writeback interface
        VX_writeback_if opc_writeback_if();
        assign opc_writeback_if.valid = writeback_if.valid && writeback_if.data.wb && (wb_opc == i);
        assign opc_writeback_if.data  = writeback_if.data;

        VX_opc_unit #(
            .INSTANCE_ID  (`SFORMATF(("%s-collector%0d", INSTANCE_ID, i))),
            .NUM_BANKS    (`VX_CFG_NUM_GPR_BANKS),
            .OUT_BUF      (3)
        ) opc_unit (
            .clk          (clk),
            .reset        (reset),
        `ifdef PERF_ENABLE
            .perf_stalls  (per_opc_perf_stalls[i]),
        `endif
            .writeback_if (opc_writeback_if),
            .scoreboard_if(opc_scoreboard_if),
            .operands_if  (per_opc_operands_if[i])
        );
    end

    `ITF_TO_AOS (per_opc_operands, per_opc_operands_if, `VX_CFG_NUM_OPCS, OUT_DATAW)

    // An instruction leaves its collector as SIMD-wide packets (sop..eop), and
    // they must reach the units back to back: the LSU tracks one open
    // instruction per block. The arbiter's stickiness holds the grant only
    // while the granted collector keeps its request up, and a collector can
    // pause between two packets of one instruction (a bank conflict on the
    // next packet's operands), which would let another collector's packets in.
    // The lock holds the grant from an instruction's first packet to its last.
    wire [`VX_CFG_NUM_OPCS-1:0] arb_valid_in;
    if (OUT_ARB_STICKY) begin : g_packet_lock
        reg [`VX_CFG_NUM_OPCS-1:0] lock_r; // owning collector, one-hot; 0 = open
        operands_t [`VX_CFG_NUM_OPCS-1:0] opc_data;
        assign opc_data = per_opc_operands_data;
        always @(posedge clk) begin
            if (reset) begin
                lock_r <= '0;
            end else begin
                for (integer i = 0; i < `VX_CFG_NUM_OPCS; ++i) begin
                    if (per_opc_operands_valid[i] && per_opc_operands_ready[i]) begin
                        lock_r <= opc_data[i].eop ? '0
                                : (`VX_CFG_NUM_OPCS'(1) << i);
                    end
                end
            end
        end
        assign arb_valid_in = per_opc_operands_valid & ((lock_r == '0) ? '1 : lock_r);
    end else begin : g_no_packet_lock
        assign arb_valid_in = per_opc_operands_valid;
    end

    // Round-robin (not fixed-priority): collectors are fed by wis % NUM_OPCS,
    // so a fixed-priority merge starves the highest-index collector once
    // NUM_OPCS > 2 (e.g. warp 3 -> OPC 3 at 16 warps), stalling its operand
    // reads indefinitely. Round-robin guarantees each collector is served.
    VX_stream_arb #(
        .NUM_INPUTS  (`VX_CFG_NUM_OPCS),
        .NUM_OUTPUTS (1),
        .DATAW       (OUT_DATAW),
        .ARBITER     ("R"),
        .STICKY      (OUT_ARB_STICKY),
        .HOLD_STALL  (`VX_CFG_OPC_MERGE_BUF == 0),
        .OUT_BUF     (((`VX_CFG_NUM_OPCS > 1) && (`VX_CFG_OPC_MERGE_BUF != 0)) ? 3 : 0)
    ) output_arb (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (arb_valid_in),
        .data_in   (per_opc_operands_data),
        .ready_in  (per_opc_operands_ready),
        .valid_out (operands_if.valid),
        .data_out  (operands_if.data),
        .ready_out (operands_if.ready),
        `UNUSED_PIN (sel_out)
    );

    `ASSERT_STALL_HOLD(operands_if.valid, operands_if.ready, operands_if.data)

`ifdef PERF_ENABLE
    wire [PERF_CTR_BITS-1:0] perf_stalls_w;
    VX_reduce_tree #(
        .IN_W (PERF_CTR_BITS),
        .N    (`VX_CFG_NUM_OPCS),
        .OP   ("+")
    ) perf_stalls_reduce (
        .data_in  (per_opc_perf_stalls),
        .data_out (perf_stalls_w)
    );
    `BUFFER(perf_stalls, perf_stalls_w);
`endif

endmodule
