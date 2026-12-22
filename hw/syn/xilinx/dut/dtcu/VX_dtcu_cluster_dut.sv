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

// Synthesis top for the cluster DTCU engine (64 x (16..128) output tile, 16 PEs, one memory port): VX_dtcu_engine with
// its ENGINE parameter fixed. The engine's own ports are flat already, so this
// module adds nothing to it.

module VX_dtcu_cluster_dut import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter START_TAG_WIDTH = 4
) (
    input wire clk,
    input wire reset,

    // start request: descriptor address in, ticket out (0 = queue full)
    input  wire                         start_req_valid,
    output wire                         start_req_ready,
    input  wire [DTCU_ADDR_W-1:0]       start_req_addr,
    input  wire [START_TAG_WIDTH-1:0]   start_req_tag,
    output wire                         start_rsp_valid,
    input  wire                         start_rsp_ready,
    output wire [31:0]                  start_rsp_ticket,
    output wire [START_TAG_WIDTH-1:0]   start_rsp_tag,

    // read port
    output wire                         mem_req_valid,
    input  wire                         mem_req_ready,
    output wire                         mem_req_rw,
    output wire [DTCU_LINE_AW-1:0]      mem_req_addr,
    output wire [DTCU_LINE_DATAW-1:0]   mem_req_data,
    output wire [DTCU_LINE_BYTES-1:0]   mem_req_byteen,
    output wire [DTCU_TAG_W-1:0]        mem_req_tag,
    output wire                         mem_req_wack, // the engine waits for this write's response
    input  wire                         mem_rsp_valid,
    output wire                         mem_rsp_ready,
    input  wire [DTCU_LINE_DATAW-1:0]   mem_rsp_data,
    input  wire [DTCU_TAG_W-1:0]        mem_rsp_tag,

    // D port (socket engine only)
    output wire                         d_req_valid,
    input  wire                         d_req_ready,
    output wire                         d_req_rw,
    output wire [DTCU_LINE_AW-1:0]      d_req_addr,
    output wire [DTCU_LINE_DATAW-1:0]   d_req_data,
    output wire [DTCU_LINE_BYTES-1:0]   d_req_byteen,
    output wire [DTCU_TAG_W-1:0]        d_req_tag,
    output wire                         d_req_wack,
    input  wire                         d_rsp_valid,
    output wire                         d_rsp_ready,
    input  wire [DTCU_LINE_DATAW-1:0]   d_rsp_data,
    input  wire [DTCU_TAG_W-1:0]        d_rsp_tag,

    // a descriptor, a ticket or a memory request is still inside the engine
    output wire                         busy,

    output wire [PERF_CTR_BITS-1:0]     perf_op_reqs,          // operand lines requested (A, B, C)
    output wire [PERF_CTR_BITS-1:0]     perf_out_reqs,         // D lines stored
    output wire [PERF_CTR_BITS-1:0]     perf_instr_tcu,        // FEDP operations started
    output wire [PERF_CTR_BITS-1:0]     perf_busy_cycles,
    output wire [PERF_CTR_BITS-1:0]     perf_desc_wait_cycles  // cycles spent waiting for a descriptor read
);
    VX_dtcu_engine #(
        .INSTANCE_ID     ("dtcu_cluster"),
        .ENGINE          (DTCU_ENGINE_CLUSTER),
        .START_TAG_WIDTH (START_TAG_WIDTH)
    ) engine (
        .clk                    (clk),
        .reset                  (reset),
        .start_req_valid        (start_req_valid),
        .start_req_ready        (start_req_ready),
        .start_req_addr         (start_req_addr),
        .start_req_tag          (start_req_tag),
        .start_rsp_valid        (start_rsp_valid),
        .start_rsp_ready        (start_rsp_ready),
        .start_rsp_ticket       (start_rsp_ticket),
        .start_rsp_tag          (start_rsp_tag),
        .mem_req_valid          (mem_req_valid),
        .mem_req_ready          (mem_req_ready),
        .mem_req_rw             (mem_req_rw),
        .mem_req_addr           (mem_req_addr),
        .mem_req_data           (mem_req_data),
        .mem_req_byteen         (mem_req_byteen),
        .mem_req_tag            (mem_req_tag),
        .mem_req_wack           (mem_req_wack),
        .mem_rsp_valid          (mem_rsp_valid),
        .mem_rsp_ready          (mem_rsp_ready),
        .mem_rsp_data           (mem_rsp_data),
        .mem_rsp_tag            (mem_rsp_tag),
        .d_req_valid            (d_req_valid),
        .d_req_ready            (d_req_ready),
        .d_req_rw               (d_req_rw),
        .d_req_addr             (d_req_addr),
        .d_req_data             (d_req_data),
        .d_req_byteen           (d_req_byteen),
        .d_req_tag              (d_req_tag),
        .d_req_wack             (d_req_wack),
        .d_rsp_valid            (d_rsp_valid),
        .d_rsp_ready            (d_rsp_ready),
        .d_rsp_data             (d_rsp_data),
        .d_rsp_tag              (d_rsp_tag),
        .busy                   (busy),
        .perf_op_reqs           (perf_op_reqs),
        .perf_out_reqs          (perf_out_reqs),
        .perf_instr_tcu         (perf_instr_tcu),
        .perf_busy_cycles       (perf_busy_cycles),
        .perf_desc_wait_cycles  (perf_desc_wait_cycles)
    );

endmodule
