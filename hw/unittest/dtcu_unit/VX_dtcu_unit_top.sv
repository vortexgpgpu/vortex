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

// Test wrapper of the DTCU start path: NUM_CORES SFU units, the start bus
// arbiter, the engine switch and, in place of the two engines, their
// descriptor queues (VX_dtcu_req). With HAS_SOCKET = 0 the socket engine is
// absent and its side of the switch ends in VX_dtcu_bus_nak.
//
// The testbench cannot drive the wide per-lane operands directly, so rs1 of
// lane l is derived here from one 32-bit value per core:
//   rs1[l] = {16'hFFFF ^ l, base[15:0] ^ (l * 16'h9E37), base + l * 32'h01000193}
// Its low 48 bits are the descriptor address the unit must submit; the upper
// 16 bits are never zero and must be dropped.

module VX_dtcu_unit_top import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter NUM_CORES     = 3,
    parameter HAS_SOCKET    = 1,
    parameter NUM_LANES     = `VX_CFG_NUM_SFU_LANES
) (
    input wire clk,
    input wire reset,

    // one execute port per core
    input  wire [NUM_CORES-1:0]         exe_valid,
    output wire [NUM_CORES-1:0]         exe_ready,
    input  wire [NUM_CORES-1:0][7:0]    exe_wid,
    input  wire [NUM_CORES-1:0][31:0]   exe_tmask,  // low NUM_LANES bits
    input  wire [NUM_CORES-1:0]         exe_sop,
    input  wire [NUM_CORES-1:0]         exe_eop,
    input  wire [NUM_CORES-1:0]         exe_engine,
    input  wire [NUM_CORES-1:0][31:0]   exe_id,     // carried in the PC field
    input  wire [NUM_CORES-1:0][31:0]   exe_base,

    // one result port per core
    output wire [NUM_CORES-1:0]         res_valid,
    input  wire [NUM_CORES-1:0]         res_ready,
    output wire [NUM_CORES-1:0][7:0]    res_wid,
    output wire [NUM_CORES-1:0][31:0]   res_tmask,
    output wire [NUM_CORES-1:0]         res_sop,
    output wire [NUM_CORES-1:0]         res_eop,
    output wire [NUM_CORES-1:0][31:0]   res_id,
    output wire [NUM_CORES-1:0][31:0]   res_ticket,  // lane 0
    output wire [NUM_CORES-1:0]         res_uniform, // every lane holds the zero-extended ticket of lane 0

    // start requests as each engine sees them, and the descriptor queues
    output wire [1:0]                   eng_fire,
    output wire [1:0][47:0]             eng_addr,
    output wire [1:0]                   q_valid,
    output wire [1:0][47:0]             q_addr,
    input  wire [1:0]                   q_pop
);
    localparam CORE_TAGW   = 1;
    localparam SOCKET_TAGW = CORE_TAGW + `CLOG2(NUM_CORES);

    `STATIC_ASSERT (DTCU_ADDR_W == 48, ("the wrapper assumes 48-bit addresses"))
    `STATIC_ASSERT (NUM_LANES <= 32, ("the wrapper carries at most 32 lanes"))

    VX_dtcu_bus_if #(.TAG_WIDTH (CORE_TAGW))   core_bus_if[NUM_CORES]();
    VX_dtcu_bus_if #(.TAG_WIDTH (SOCKET_TAGW)) arb_bus_if();
    VX_dtcu_bus_if #(.TAG_WIDTH (SOCKET_TAGW)) socket_bus_if();
    VX_dtcu_bus_if #(.TAG_WIDTH (SOCKET_TAGW)) cluster_bus_if();

    for (genvar c = 0; c < NUM_CORES; ++c) begin : g_cores
        VX_execute_if #(.data_t (sfu_execute_t)) execute_if();
        VX_result_if  #(.data_t (sfu_result_t))  result_if();

        sfu_execute_t exe;
        always @(*) begin
            exe = '0;
            exe.header.wid   = NW_WIDTH'(exe_wid[c]);
            exe.header.tmask = exe_tmask[c][NUM_LANES-1:0];
            exe.header.sop   = exe_sop[c];
            exe.header.eop   = exe_eop[c];
            exe.header.PC    = PC_BITS'(exe_id[c]);
            exe.header.wb    = 1'b1;
            exe.op_type      = INST_OP_BITS'(INST_SFU_DTCU);
            exe.op_args.dtcu.engine = exe_engine[c];
            for (int l = 0; l < NUM_LANES; ++l) begin
                exe.rs1_data[l] = `VX_CFG_XLEN'({16'hFFFF ^ 16'(l), exe_base[c][15:0] ^ (16'(l) * 16'h9E37), exe_base[c] + 32'(l) * 32'h01000193});
                exe.rs2_data[l] = '1;
                exe.rs3_data[l] = '1;
            end
        end

        assign execute_if.valid = exe_valid[c];
        assign execute_if.data  = exe;
        assign exe_ready[c]     = execute_if.ready;

        VX_dtcu_unit #(
            .INSTANCE_ID ($sformatf("core%0d-dtcu", c)),
            .NUM_LANES   (NUM_LANES)
        ) dtcu_unit (
            .clk         (clk),
            .reset       (reset),
            .execute_if  (execute_if),
            .result_if   (result_if),
            .dtcu_bus_if (core_bus_if[c])
        );

        assign res_valid[c]    = result_if.valid;
        assign result_if.ready = res_ready[c];
        assign res_wid[c]      = 8'(result_if.data.header.wid);
        assign res_tmask[c]    = 32'(result_if.data.header.tmask);
        assign res_sop[c]      = result_if.data.header.sop;
        assign res_eop[c]      = result_if.data.header.eop;
        assign res_id[c]       = 32'(result_if.data.header.PC);
        assign res_ticket[c]   = result_if.data.data[0][31:0];

        wire [NUM_LANES-1:0] lane_ok;
        for (genvar l = 0; l < NUM_LANES; ++l) begin : g_lane
            assign lane_ok[l] = (result_if.data.data[l] == `VX_CFG_XLEN'(result_if.data.data[0][31:0]));
        end
        assign res_uniform[c] = (& lane_ok);
    end

    VX_dtcu_bus_arb #(
        .NUM_INPUTS  (NUM_CORES),
        .TAG_WIDTH   (CORE_TAGW),
        .ARBITER     ("R"),
        .OUT_BUF_REQ ((NUM_CORES > 1) ? 3 : 0),
        .OUT_BUF_RSP ((NUM_CORES > 1) ? 3 : 0)
    ) start_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (core_bus_if),
        .bus_out_if (arb_bus_if)
    );

    VX_dtcu_bus_switch #(
        .TAG_WIDTH (SOCKET_TAGW)
    ) start_switch (
        .clk            (clk),
        .reset          (reset),
        .bus_in_if      (arb_bus_if),
        .socket_bus_if  (socket_bus_if),
        .cluster_bus_if (cluster_bus_if)
    );

    if (HAS_SOCKET != 0) begin : g_socket
        VX_dtcu_req #(
            .QUEUE_DEPTH     (DTCU_SOCKET_QUEUE_DEPTH),
            .START_TAG_WIDTH (SOCKET_TAGW)
        ) socket_req (
            .clk              (clk),
            .reset            (reset),
            .start_req_valid  (socket_bus_if.req_valid),
            .start_req_ready  (socket_bus_if.req_ready),
            .start_req_addr   (socket_bus_if.req_data.addr),
            .start_req_tag    (socket_bus_if.req_data.tag),
            .start_rsp_valid  (socket_bus_if.rsp_valid),
            .start_rsp_ready  (socket_bus_if.rsp_ready),
            .start_rsp_ticket (socket_bus_if.rsp_data.ticket),
            .start_rsp_tag    (socket_bus_if.rsp_data.tag),
            .q_valid          (q_valid[0]),
            .q_addr           (q_addr[0]),
            .q_pop            (q_pop[0])
        );
    end else begin : g_no_socket
        VX_dtcu_bus_nak #(
            .TAG_WIDTH (SOCKET_TAGW)
        ) socket_nak (
            .clk    (clk),
            .reset  (reset),
            .bus_if (socket_bus_if)
        );
        assign q_valid[0] = 1'b0;
        assign q_addr[0]  = '0;
        `UNUSED_VAR (q_pop[0])
    end

    VX_dtcu_req #(
        .QUEUE_DEPTH     (DTCU_CLUSTER_QUEUE_DEPTH),
        .START_TAG_WIDTH (SOCKET_TAGW)
    ) cluster_req (
        .clk              (clk),
        .reset            (reset),
        .start_req_valid  (cluster_bus_if.req_valid),
        .start_req_ready  (cluster_bus_if.req_ready),
        .start_req_addr   (cluster_bus_if.req_data.addr),
        .start_req_tag    (cluster_bus_if.req_data.tag),
        .start_rsp_valid  (cluster_bus_if.rsp_valid),
        .start_rsp_ready  (cluster_bus_if.rsp_ready),
        .start_rsp_ticket (cluster_bus_if.rsp_data.ticket),
        .start_rsp_tag    (cluster_bus_if.rsp_data.tag),
        .q_valid          (q_valid[1]),
        .q_addr           (q_addr[1]),
        .q_pop            (q_pop[1])
    );

    assign eng_fire[0] = socket_bus_if.req_valid && socket_bus_if.req_ready;
    assign eng_addr[0] = socket_bus_if.req_data.addr;
    assign eng_fire[1] = cluster_bus_if.req_valid && cluster_bus_if.req_ready;
    assign eng_addr[1] = cluster_bus_if.req_data.addr;

    `UNUSED_VAR (socket_bus_if.req_data.engine)
    `UNUSED_VAR (cluster_bus_if.req_data.engine)

endmodule
