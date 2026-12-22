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

// One DTCU engine behind the buses of the memory system.
//
// The engine speaks in 64-byte lines with a 6-bit tag. This wrapper puts its
// start port on a VX_dtcu_bus_if and its memory ports on VX_mem_bus_if: the
// read port (descriptor, A, B, done flag; on the cluster engine also C and D)
// and, on the socket engine, the D port (C and D) that goes to the socket's
// dcache. A D store asks the memory for an acknowledgement with the wack
// attribute; the engine writes the done flag only after every store of the
// GEMM has been acknowledged. On the D port a store also carries the dstore
// attribute, which lets the socket hold the done flag until L2 has the stores
// (VX_dtcu_fence). The cluster engine leaves the D port idle.

module VX_dtcu_wrap import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter ENGINE          = DTCU_ENGINE_SOCKET,
    parameter START_TAG_WIDTH = 1,
    parameter LOOKAHEAD       = 1,
    parameter DONE_LOAD_GATE  = 0
) (
    input wire              clk,
    input wire              reset,

    VX_dtcu_bus_if.slave    start_bus_if,

    VX_mem_bus_if.master    mem_bus_if,
    VX_mem_bus_if.master    d_bus_if,

`ifdef PERF_ENABLE
    output dtcu_perf_t      dtcu_perf,
`endif

    output wire             busy
);
    `STATIC_ASSERT (DTCU_MEM_TAG_BITS == DTCU_TAG_W, ("the memory system reserves %0d tag bits for the DTCU, the engine uses %0d", DTCU_MEM_TAG_BITS, DTCU_TAG_W))
    `STATIC_ASSERT (`VX_CFG_L1_LINE_SIZE == DTCU_LINE_BYTES, ("the DTCU moves 64-byte lines"))

    wire                         mem_req_valid, mem_req_ready, mem_req_rw, mem_req_wack;
    wire [DTCU_LINE_AW-1:0]      mem_req_addr;
    wire [DTCU_LINE_DATAW-1:0]   mem_req_data;
    wire [DTCU_LINE_BYTES-1:0]   mem_req_byteen;
    wire [DTCU_TAG_W-1:0]        mem_req_tag;
    wire                         mem_rsp_ready;

    wire                         d_req_valid, d_req_ready, d_req_rw, d_req_wack;
    wire [DTCU_LINE_AW-1:0]      d_req_addr;
    wire [DTCU_LINE_DATAW-1:0]   d_req_data;
    wire [DTCU_LINE_BYTES-1:0]   d_req_byteen;
    wire [DTCU_TAG_W-1:0]        d_req_tag;
    wire                         d_rsp_ready;

    VX_dtcu_engine #(
        .INSTANCE_ID     (INSTANCE_ID),
        .ENGINE          (ENGINE),
        .START_TAG_WIDTH (START_TAG_WIDTH),
        .LOOKAHEAD       (LOOKAHEAD),
        .DONE_LOAD_GATE  (DONE_LOAD_GATE)
    ) engine (
        .clk              (clk),
        .reset            (reset),

        .start_req_valid  (start_bus_if.req_valid),
        .start_req_ready  (start_bus_if.req_ready),
        .start_req_addr   (start_bus_if.req_data.addr),
        .start_req_tag    (start_bus_if.req_data.tag),
        .start_rsp_valid  (start_bus_if.rsp_valid),
        .start_rsp_ready  (start_bus_if.rsp_ready),
        .start_rsp_ticket (start_bus_if.rsp_data.ticket),
        .start_rsp_tag    (start_bus_if.rsp_data.tag),

        .mem_req_valid    (mem_req_valid),
        .mem_req_ready    (mem_req_ready),
        .mem_req_rw       (mem_req_rw),
        .mem_req_addr     (mem_req_addr),
        .mem_req_data     (mem_req_data),
        .mem_req_byteen   (mem_req_byteen),
        .mem_req_tag      (mem_req_tag),
        .mem_req_wack     (mem_req_wack),
        .mem_rsp_valid    (mem_bus_if.rsp_valid),
        .mem_rsp_ready    (mem_rsp_ready),
        .mem_rsp_data     (mem_bus_if.rsp_data.data),
        .mem_rsp_tag      (mem_bus_if.rsp_data.tag.value),

        .d_req_valid      (d_req_valid),
        .d_req_ready      (d_req_ready),
        .d_req_rw         (d_req_rw),
        .d_req_addr       (d_req_addr),
        .d_req_data       (d_req_data),
        .d_req_byteen     (d_req_byteen),
        .d_req_tag        (d_req_tag),
        .d_req_wack       (d_req_wack),
        .d_rsp_valid      (d_bus_if.rsp_valid),
        .d_rsp_ready      (d_rsp_ready),
        .d_rsp_data       (d_bus_if.rsp_data.data),
        .d_rsp_tag        (d_bus_if.rsp_data.tag.value),

        .busy             (busy),

    `ifdef PERF_ENABLE
        .perf_op_reqs          (dtcu_perf.op_reqs),
        .perf_out_reqs         (dtcu_perf.out_reqs),
        .perf_instr_tcu        (dtcu_perf.instr_tcu),
        .perf_busy_cycles      (dtcu_perf.busy_cycles),
        .perf_desc_wait_cycles (dtcu_perf.desc_wait_cycles)
    `else
        `UNUSED_PIN (perf_op_reqs),
        `UNUSED_PIN (perf_out_reqs),
        `UNUSED_PIN (perf_instr_tcu),
        `UNUSED_PIN (perf_busy_cycles),
        `UNUSED_PIN (perf_desc_wait_cycles)
    `endif
    );

    // the engine is chosen by the route the request took, not by this bit
    `UNUSED_VAR (start_bus_if.req_data.engine)

    // read port
    mem_bus_attr_t mem_req_attr;
    always @(*) begin
        mem_req_attr      = '0;
        mem_req_attr.wack = mem_req_wack;
    end
    assign mem_bus_if.req_valid          = mem_req_valid;
    assign mem_bus_if.req_data.rw        = mem_req_rw;
    assign mem_bus_if.req_data.addr      = mem_req_addr;
    assign mem_bus_if.req_data.data      = mem_req_data;
    assign mem_bus_if.req_data.byteen    = mem_req_byteen;
    assign mem_bus_if.req_data.attr      = mem_req_attr;
    assign mem_bus_if.req_data.tag.uuid  = '0;
    assign mem_bus_if.req_data.tag.value = mem_req_tag;
    assign mem_req_ready                 = mem_bus_if.req_ready;
    assign mem_bus_if.rsp_ready          = mem_rsp_ready;
    `UNUSED_VAR (mem_bus_if.rsp_data.tag.uuid)

    // D port
    mem_bus_attr_t d_req_attr;
    always @(*) begin
        d_req_attr        = '0;
        d_req_attr.wack   = d_req_wack;
        d_req_attr.dstore = d_req_rw;
    end
    assign d_bus_if.req_valid          = d_req_valid;
    assign d_bus_if.req_data.rw        = d_req_rw;
    assign d_bus_if.req_data.addr      = d_req_addr;
    assign d_bus_if.req_data.data      = d_req_data;
    assign d_bus_if.req_data.byteen    = d_req_byteen;
    assign d_bus_if.req_data.attr      = d_req_attr;
    assign d_bus_if.req_data.tag.uuid  = '0;
    assign d_bus_if.req_data.tag.value = d_req_tag;
    assign d_req_ready                 = d_bus_if.req_ready;
    assign d_bus_if.rsp_ready          = d_rsp_ready;
    `UNUSED_VAR (d_bus_if.rsp_data.tag.uuid)

    // The engine has a line buffer per request and takes every response in
    // the cycle it arrives.
    `RUNTIME_ASSERT (mem_rsp_ready && d_rsp_ready, ("%t: %s the engine held back a memory response", $time, INSTANCE_ID))

endmodule
