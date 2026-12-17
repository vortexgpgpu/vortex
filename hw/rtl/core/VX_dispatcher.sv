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
        wire last_pkt = (SIMD_COUNT == 1) || dispatch_if[i].data.eop;
        assign fu_release[i] = dispatch_if[i].valid && dispatch_if[i].ready && last_pkt;
    end

    // All execution units pass operand data straight through, except a SHFL's
    // select operand on a narrow ALU (g_shfl); LSU address generation
    // (pack-load included) lives in VX_lsu_block.
    for (genvar i = 0; i < NUM_EX_UNITS; ++i) begin : g_buffers
        // A unit whose lane dispatch registers its input reads the queue head
        // straight from LUTRAM: an output register here would only duplicate
        // that buffer and put its ready on the enable of both. g_shfl registers
        // the fields that a SHFL's lane select reads.
        localparam LANE_BUF = (i == EX_ALU) ? ALU_PARTIAL_BW
                            : ((`VX_CFG_EXT_F_ENABLED != 0) && (i == EX_FPU)) ? FPU_PARTIAL_BW
                            : 1;
        wire valid_in = operands_if.valid && (operands_if.data.ex_type == EX_BITS'(i));
        dispatch_t data_in;
        assign data_in = {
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
        };

        // SHFL on an ALU narrower than the warp: what the lane dispatch picks a
        // packet's rs1 with, and rs1 itself, leave the queue from an output
        // register; the rest of the entry moves in step in LUTRAM.
        localparam SHFL = (i == EX_ALU) && SHFL_AT_DISPATCH;
        localparam HEAD_DATAW = `VX_CFG_SIMD_WIDTH * (1 + NT_BITS + `VX_CFG_XLEN);
        localparam QUEUE_DATAW = SHFL ? (OUT_DATAW - HEAD_DATAW) : OUT_DATAW;
        wire [QUEUE_DATAW-1:0] queue_in, queue_out;
        dispatch_t data_out;
        assign dispatch_if[i].data = data_out;

        if (SHFL) begin : g_shfl
            // Each lane's select operand is resolved to its source lane (its
            // own when that one is out of bounds or inactive), in the low bits
            // of rs2. The trace below prints rs2 as resolved.
            wire is_shfl = inst_is_shfl(INST_ALU_BITS'(data_in.op_type), data_in.op_args.alu.xtype);
            wire [`VX_CFG_SIMD_WIDTH-1:0][NT_BITS-1:0] rs2_lo, rs2_lo_q;
            wire [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-NT_BITS-1:0] rs2_hi, rs2_hi_q;
            for (genvar j = 0; j < `VX_CFG_SIMD_WIDTH; ++j) begin : g_j
                shfl_src_t src;
                assign src = shfl_src(NT_BITS'(j), data_in.op_type[1:0], data_in.rs2_data[j]);
                wire take_lane = src.in_bounds && data_in.tmask[src.lane];
                assign rs2_lo[j] = is_shfl ? (take_lane ? src.lane : NT_BITS'(j)) : data_in.rs2_data[j][NT_BITS-1:0];
                assign rs2_hi[j] = data_in.rs2_data[j][`VX_CFG_XLEN-1:NT_BITS];
                assign data_out.rs2_data[j] = {rs2_hi_q[j], rs2_lo_q[j]};
            end

            VX_elastic_buffer #(
                .DATAW   (HEAD_DATAW),
                .SIZE    (DISPATCH_QSIZE),
                .OUT_REG (1)
            ) head_buffer (
                .clk        (clk),
                .reset      (reset),
                .valid_in   (valid_in),
                `UNUSED_PIN (ready_in),
                .data_in    ({data_in.tmask, data_in.rs1_data, rs2_lo}),
                .data_out   ({data_out.tmask, data_out.rs1_data, rs2_lo_q}),
                `UNUSED_PIN (valid_out),
                .ready_out  (dispatch_if[i].ready)
            );

            assign queue_in = {
                data_in.uuid, data_in.wis, data_in.cta_id, data_in.sid, data_in.PC,
                data_in.wb, data_in.wr_xregs, data_in.rd, data_in.bytesel, data_in.op_type,
                data_in.op_args, rs2_hi, data_in.rs3_data, data_in.sop, data_in.eop
            };
            assign {
                data_out.uuid, data_out.wis, data_out.cta_id, data_out.sid, data_out.PC,
                data_out.wb, data_out.wr_xregs, data_out.rd, data_out.bytesel, data_out.op_type,
                data_out.op_args, rs2_hi_q, data_out.rs3_data, data_out.sop, data_out.eop
            } = queue_out;
        end else begin : g_no_shfl
            assign queue_in = data_in;
            assign data_out = queue_out;
        end

        VX_elastic_buffer #(
            .DATAW   (QUEUE_DATAW),
            .SIZE    (DISPATCH_QSIZE),
            .OUT_REG (LANE_BUF ? 0 : 1)
        ) buffer (
            .clk        (clk),
            .reset      (reset),
            .valid_in   (valid_in),
            .ready_in   (operands_ready_in[i]),
            .data_in    (queue_in),
            .data_out   (queue_out),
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
