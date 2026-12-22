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

// DTCU descriptor queue and tickets.
//
// A core submits the address of a GEMM descriptor and gets a ticket back in
// the next cycle: a running number starting at 1, or 0 when the queue is full
// and the descriptor was not taken (the software retries). Every accepted
// address goes through the queue, also when the engine is idle, so the control
// unit has a single place to take its next descriptor from.
//
// "Full" is the queue state at the start of the cycle: a request that meets a
// full queue is rejected even if the control unit pops an entry in that cycle.

module VX_dtcu_req import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter QUEUE_DEPTH     = DTCU_SOCKET_QUEUE_DEPTH,
    parameter START_TAG_WIDTH = 1
) (
    input wire clk,
    input wire reset,

    // start request from a core
    input  wire                       start_req_valid,
    output wire                       start_req_ready,
    input  wire [DTCU_ADDR_W-1:0]     start_req_addr,
    input  wire [START_TAG_WIDTH-1:0] start_req_tag,

    // ticket for the request transferred in the previous cycle
    output wire                       start_rsp_valid,
    input  wire                       start_rsp_ready,
    output wire [31:0]                start_rsp_ticket,
    output wire [START_TAG_WIDTH-1:0] start_rsp_tag,

    // oldest accepted descriptor, for the control unit
    output wire                       q_valid,
    output wire [DTCU_ADDR_W-1:0]     q_addr,
    input  wire                       q_pop
);
    wire q_empty, q_full;

    reg                       rsp_valid_r;
    reg [31:0]                rsp_ticket_r;
    reg [START_TAG_WIDTH-1:0] rsp_tag_r;
    reg [31:0]                ticket_r; // ticket of the next accepted request

    // one response register: a new request waits only while a ticket is held
    assign start_req_ready = ~rsp_valid_r || start_rsp_ready;

    wire req_fire = start_req_valid && start_req_ready;
    wire accept   = req_fire && ~q_full;

    always @(posedge clk) begin
        if (reset) begin
            rsp_valid_r <= 0;
            ticket_r    <= 32'd1;
        end else begin
            if (req_fire) begin
                rsp_valid_r <= 1;
            end else if (start_rsp_ready) begin
                rsp_valid_r <= 0;
            end
            if (accept) begin
                // 0 means "rejected", so the counter wraps to 1
                ticket_r <= (ticket_r == '1) ? 32'd1 : (ticket_r + 32'd1);
            end
        end
        if (req_fire) begin
            rsp_ticket_r <= accept ? ticket_r : 32'd0;
            rsp_tag_r    <= start_req_tag;
        end
    end

    assign start_rsp_valid  = rsp_valid_r;
    assign start_rsp_ticket = rsp_ticket_r;
    assign start_rsp_tag    = rsp_tag_r;

    VX_fifo_queue #(
        .DATAW  (DTCU_ADDR_W),
        .DEPTH  (QUEUE_DEPTH),
        .LUTRAM (1)
    ) desc_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (accept),
        .pop      (q_pop),
        .data_in  (start_req_addr),
        .data_out (q_addr),
        .empty    (q_empty),
        .full     (q_full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    assign q_valid = ~q_empty;

    `RUNTIME_ASSERT (~(q_pop && q_empty), ("%t: descriptor queue popped while empty", $time))

endmodule
