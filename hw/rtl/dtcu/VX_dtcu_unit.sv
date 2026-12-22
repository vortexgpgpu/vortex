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

// DTCU start instruction in the SFU.
//
// DTENSOR.START hands the address of a GEMM descriptor to one of the two
// engines and writes the ticket to rd: a running number, or 0 when the
// engine's queue was full and the descriptor was not taken. The GEMM itself
// runs after the instruction has retired.
//
// The instruction is submitted once per warp, whatever the thread mask: the
// address comes from the first active thread and every active thread receives
// the same ticket, so a retry loop on the ticket does not diverge the warp.
// When a warp is issued in several packets (fewer SFU lanes than threads),
// only the first packet submits; the later packets write the ticket that the
// first one received.
//
// An instruction with no active thread submits nothing and returns ticket 0,
// as in SimX: no thread supplied a descriptor address. The scheduler does not
// issue such an instruction today (an active warp has a non-empty mask); the
// case is defined so that the unit can never submit an address of its own.

module VX_dtcu_unit import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 1
) (
    input wire              clk,
    input wire              reset,

    VX_execute_if.slave     execute_if,
    VX_result_if.master     result_if,
    VX_dtcu_bus_if.master   dtcu_bus_if
);
    `UNUSED_SPARAM (INSTANCE_ID)
    localparam ADDRW       = `VX_CFG_MEM_ADDR_WIDTH;
    localparam MULTI_PKT   = (NUM_LANES < `VX_CFG_NUM_THREADS) ? 1 : 0;
    localparam LANE_BITS   = `LOG2UP(NUM_LANES);

    `UNUSED_VAR (execute_if.data.rs2_data)
    `UNUSED_VAR (execute_if.data.rs3_data)
    `UNUSED_VAR (execute_if.data.op_type)

    wire is_first  = execute_if.data.header.sop || (MULTI_PKT == 0);
    wire do_submit = is_first && (| execute_if.data.header.tmask);

    // descriptor address: rs1 of the first active thread
    wire [LANE_BITS-1:0] lead_lane;
    VX_priority_encoder #(
        .N (NUM_LANES)
    ) lead_sel (
        .data_in   (execute_if.data.header.tmask),
        .index_out (lead_lane),
        `UNUSED_PIN (onehot_out),
        `UNUSED_PIN (valid_out)
    );
    wire [`VX_CFG_XLEN-1:0] lead_rs1 = execute_if.data.rs1_data[lead_lane];
    `UNUSED_VAR (lead_rs1)

    // One request per first packet. req_sent_r covers the time between the
    // request and the end of the packet, so a packet held by back-pressure
    // is not submitted twice.
    reg        req_sent_r;
    reg        rsp_got_r;
    reg [31:0] rsp_ticket_r;

    assign dtcu_bus_if.req_valid       = execute_if.valid && do_submit && ~req_sent_r;
    assign dtcu_bus_if.req_data.engine = execute_if.data.op_args.dtcu.engine;
    assign dtcu_bus_if.req_data.addr   = lead_rs1[ADDRW-1:0];
    assign dtcu_bus_if.req_data.tag    = '0;
    assign dtcu_bus_if.rsp_ready       = 1'b1;
    `UNUSED_VAR (dtcu_bus_if.rsp_data.tag)
    `UNUSED_VAR (execute_if.data.op_args)

    wire req_fire = dtcu_bus_if.req_valid && dtcu_bus_if.req_ready;
    wire rsp_fire = dtcu_bus_if.rsp_valid && dtcu_bus_if.rsp_ready;

    // ticket of the first packet, kept per warp for the later packets
    wire [31:0] held_ticket;
    wire [31:0] out_ticket;
    wire        exe_fire;

    if (MULTI_PKT != 0) begin : g_held
        reg [`VX_CFG_NUM_WARPS-1:0][31:0] warp_ticket_r;
        always @(posedge clk) begin
            if (exe_fire && execute_if.data.header.sop) begin
                warp_ticket_r[execute_if.data.header.wid] <= out_ticket;
            end
        end
        assign held_ticket = warp_ticket_r[execute_if.data.header.wid];
    end else begin : g_no_held
        assign held_ticket = '0;
    end

    wire        out_valid  = execute_if.valid && (do_submit ? rsp_got_r : 1'b1);
    wire        out_ready;

    assign out_ticket       = do_submit ? rsp_ticket_r : (is_first ? 32'd0 : held_ticket);
    assign exe_fire         = out_valid && out_ready;
    assign execute_if.ready = out_ready && (do_submit ? rsp_got_r : 1'b1);

    always @(posedge clk) begin
        if (reset) begin
            req_sent_r <= 1'b0;
            rsp_got_r  <= 1'b0;
        end else begin
            if (exe_fire) begin
                req_sent_r <= 1'b0;
                rsp_got_r  <= 1'b0;
            end else begin
                if (req_fire) begin
                    req_sent_r <= 1'b1;
                end
                if (rsp_fire) begin
                    rsp_got_r <= 1'b1;
                end
            end
        end
        if (rsp_fire) begin
            rsp_ticket_r <= dtcu_bus_if.rsp_data.ticket;
        end
    end

    sfu_header_t header_out;
    wire [31:0]  ticket_out;

    VX_elastic_buffer #(
        .DATAW ($bits(sfu_header_t) + 32),
        .SIZE  (2)
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (out_valid),
        .ready_in  (out_ready),
        .data_in   ({execute_if.data.header, out_ticket}),
        .data_out  ({header_out, ticket_out}),
        .valid_out (result_if.valid),
        .ready_out (result_if.ready)
    );

    assign result_if.data.header = header_out;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_result
        assign result_if.data.data[i] = `VX_CFG_XLEN'(ticket_out);
    end

    `RUNTIME_ASSERT (~(rsp_fire && (~req_sent_r || rsp_got_r)), ("%t: %s ticket without a pending start request", $time, INSTANCE_ID))

`ifdef DBG_TRACE_DTCU
    always @(posedge clk) begin
        if (~reset && req_fire) begin
            `TRACE(1, ("%t: %s dtcu-start: wid=%0d, engine=%0d, desc=0x%0h (#%0d)\n", $time, INSTANCE_ID,
                execute_if.data.header.wid, dtcu_bus_if.req_data.engine, dtcu_bus_if.req_data.addr, execute_if.data.header.uuid))
        end
        if (~reset && rsp_fire) begin
            `TRACE(1, ("%t: %s dtcu-ticket: wid=%0d, ticket=%0d (#%0d)\n", $time, INSTANCE_ID,
                execute_if.data.header.wid, dtcu_bus_if.rsp_data.ticket, execute_if.data.header.uuid))
        end
    end
`endif

endmodule
