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

module VX_dispatcher import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

    input wire [ISSUE_ISW_W-1:0] slice_id,

`ifdef PERF_ENABLE
    output wire [NUM_EX_UNITS-1:0][PERF_CTR_BITS-1:0] perf_stalls,
    output wire [NUM_EX_UNITS-1:0][PERF_CTR_BITS-1:0] perf_instrs,
`endif
    // inputs
    VX_operands_if.slave    operands_if,

    // outputs
    output wire [NUM_EX_UNITS-1:0] fu_release,
    VX_dispatch_if.master   dispatch_if [NUM_EX_UNITS]
);
    `UNUSED_SPARAM (INSTANCE_ID)
`ifndef DBG_TRACE_PIPELINE
    `UNUSED_VAR (slice_id)
`endif

    localparam OUT_DATAW = $bits(dispatch_t);

    wire [NUM_EX_UNITS-1:0] operands_ready_in;
    assign operands_if.ready = operands_ready_in[operands_if.data.ex_type];

    // Per-FU dispatch credit returned to the scoreboard on FU accept. The
    // scoreboard spends one credit per issued instruction, which reaches the
    // unit as one SIMD packet per active slice (sop..eop): the credit returns
    // with the last packet.
    for (genvar i = 0; i < NUM_EX_UNITS; ++i) begin : g_fu_release
        // A unit narrower than a wide SIMD slice takes an instruction off its
        // queue as the last packet enters the lane dispatcher's output
        // register, which the packet leaves a cycle later at the earliest: the
        // credit comes back registered, from that cycle.
        localparam UNIT_LANES = (i == EX_ALU) ? `VX_CFG_NUM_ALU_LANES
                              : (i == EX_LSU) ? `VX_CFG_NUM_LSU_LANES
                              : (i == EX_SFU) ? `VX_CFG_NUM_SFU_LANES
                              : ((`VX_CFG_EXT_F_ENABLED != 0) && (i == EX_FPU)) ? `VX_CFG_NUM_FPU_LANES
                              : `VX_CFG_NUM_TCU_LANES;
        localparam CREDIT_REG = (UNIT_LANES != `VX_CFG_SIMD_WIDTH)
                             && (`VX_CFG_SIMD_WIDTH > (`MAX_FANOUT + `MAX_FANOUT / 2));
        wire last_pkt = (SIMD_COUNT == 1) || dispatch_if[i].data.eop;
        wire dispatch_fire = dispatch_if[i].valid && dispatch_if[i].ready && last_pkt;
        if (CREDIT_REG) begin : g_reg
            reg release_r;
            always @(posedge clk) begin
                if (reset) begin
                    release_r <= 1'b0;
                end else begin
                    release_r <= dispatch_fire;
                end
            end
            assign fu_release[i] = release_r;
        end else begin : g_comb
            assign fu_release[i] = dispatch_fire;
        end
    end

    // All execution units pass operand data straight through; LSU address
    // generation (pack-load included) lives in VX_lsu_block.
    for (genvar i = 0; i < NUM_EX_UNITS; ++i) begin : g_buffers
        // A unit whose lane dispatch registers its input reads the queue head
        // straight from LUTRAM: an output register here would only duplicate
        // that buffer and put its ready on the enable of both.
        localparam LANE_BUF = (i == EX_ALU) ? ALU_PARTIAL_BW
                            : ((`VX_CFG_EXT_F_ENABLED != 0) && (i == EX_FPU)) ? FPU_PARTIAL_BW
                            : 1;
        VX_elastic_buffer #(
            .DATAW   (OUT_DATAW),
            .SIZE    (((`VX_CFG_EXT_TCU_ENABLED != 0) && (i == EX_TCU)) ? DISPATCH_TCU_QSTORE : DISPATCH_QSIZE),
            .OUT_REG (LANE_BUF ? 0 : 1)
        ) buffer (
            .clk        (clk),
            .reset      (reset),
            .valid_in   (operands_if.valid && (operands_if.data.ex_type == EX_BITS'(i))),
            .ready_in   (operands_ready_in[i]),
            .data_in    ({
                operands_if.data.uuid,
                operands_if.data.wis,
                operands_if.data.cta_id,
                operands_if.data.sid,
                operands_if.data.tmask,
                operands_if.data.PC,
                operands_if.data.wb,
                operands_if.data.wr_xregs,
                operands_if.data.rd,
                operands_if.data.bytesel,
                operands_if.data.op_type,
                operands_if.data.op_args,
                operands_if.data.rs1_data,
                operands_if.data.rs2_data,
                operands_if.data.rs3_data,
                operands_if.data.sop,
                operands_if.data.eop
            }),
            .data_out   (dispatch_if[i].data),
            .valid_out  (dispatch_if[i].valid),
            .ready_out  (dispatch_if[i].ready)
        );
    end

`ifdef PERF_ENABLE
    reg [NUM_EX_UNITS-1:0][PERF_CTR_BITS-1:0] perf_stalls_r;
    reg [NUM_EX_UNITS-1:0][PERF_CTR_BITS-1:0] perf_instrs_r;

    wire operands_if_fire  = operands_if.valid && operands_if.ready;
    wire operands_if_stall = operands_if.valid && ~operands_if.ready;

    for (genvar i = 0; i < NUM_EX_UNITS; ++i) begin : g_perf_stalls
        always @(posedge clk) begin
            if (reset) begin
                perf_stalls_r[i] <= '0;
                perf_instrs_r[i] <= '0;
            end else begin
                perf_stalls_r[i] <= perf_stalls_r[i] + PERF_CTR_BITS'(operands_if_stall && operands_if.data.ex_type == EX_BITS'(i));
                perf_instrs_r[i] <= perf_instrs_r[i] + PERF_CTR_BITS'(operands_if_fire && operands_if.data.ex_type == EX_BITS'(i) && operands_if.data.eop);
            end
        end
        assign perf_stalls[i] = perf_stalls_r[i];
        assign perf_instrs[i] = perf_instrs_r[i];
    end
`endif

`ifdef DBG_TRACE_PIPELINE
    for (genvar ex = 0; ex < NUM_EX_UNITS; ++ex) begin : g_dispatch_trace
        always @(posedge clk) begin
            if (dispatch_if[ex].valid && dispatch_if[ex].ready) begin
                `TRACE(1, ("%t: %s dispatch: wid=%0d, cta_id=%0d, sid=%0d, PC=0x%0h, ex=", $time, INSTANCE_ID, wis_to_wid(dispatch_if[ex].data.wis, slice_id), dispatch_if[ex].data.cta_id, dispatch_if[ex].data.sid, to_fullPC(dispatch_if[ex].data.PC)))
                VX_trace_pkg::trace_ex_type(1, ex);
                `TRACE(1, (", op="))
                VX_trace_pkg::trace_ex_op(1, ex, dispatch_if[ex].data.op_type, dispatch_if[ex].data.op_args);
                `TRACE(1, (", tmask=%b, wb=%b, wr_xregs=%b, rd=%0d, rs1_data=", dispatch_if[ex].data.tmask, dispatch_if[ex].data.wb, dispatch_if[ex].data.wr_xregs, dispatch_if[ex].data.rd))
                `TRACE_ARRAY1D(1, "0x%0h", dispatch_if[ex].data.rs1_data, `VX_CFG_SIMD_WIDTH)
                `TRACE(1, (", rs2_data="))
                `TRACE_ARRAY1D(1, "0x%0h", dispatch_if[ex].data.rs2_data, `VX_CFG_SIMD_WIDTH)
                `TRACE(1, (", rs3_data="))
                `TRACE_ARRAY1D(1, "0x%0h", dispatch_if[ex].data.rs3_data, `VX_CFG_SIMD_WIDTH)
            VX_trace_pkg::trace_op_args(1, ex, dispatch_if[ex].data.op_type, dispatch_if[ex].data.op_args);
                `TRACE(1, (", sop=%b, eop=%b (#%0d)\n", dispatch_if[ex].data.sop, dispatch_if[ex].data.eop, dispatch_if[ex].data.uuid))
            end
        end
    end
`endif

endmodule
