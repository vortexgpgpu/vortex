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

`include "VX_platform.vh"

// Harness for VX_mem_from_axi: four bridges, one transaction in flight (the
// default), 4, 16 and 2 (whose queues are stream buffers), each driven on its
// own by the testbench, which plays the AXI master and the memory.
module VX_mem_from_axi_top #(
    parameter NUM_DUTS = 4,
    parameter ADDR_W   = 20,
    parameter DATA_W   = 16,
    parameter ID_W     = 4,
    parameter TAG_W    = 4,
    parameter LINE_W   = ADDR_W - `CLOG2(DATA_W/8)
) (
    input  wire clk,
    input  wire reset,

    input  wire [NUM_DUTS-1:0]                  s_awvalid,
    output wire [NUM_DUTS-1:0]                  s_awready,
    input  wire [NUM_DUTS-1:0][ADDR_W-1:0]      s_awaddr,
    input  wire [NUM_DUTS-1:0][ID_W-1:0]        s_awid,
    input  wire [NUM_DUTS-1:0][7:0]             s_awlen,

    input  wire [NUM_DUTS-1:0]                  s_wvalid,
    output wire [NUM_DUTS-1:0]                  s_wready,
    input  wire [NUM_DUTS-1:0][DATA_W-1:0]      s_wdata,
    input  wire [NUM_DUTS-1:0][DATA_W/8-1:0]    s_wstrb,
    input  wire [NUM_DUTS-1:0]                  s_wlast,

    output wire [NUM_DUTS-1:0]                  s_bvalid,
    input  wire [NUM_DUTS-1:0]                  s_bready,
    output wire [NUM_DUTS-1:0][ID_W-1:0]        s_bid,

    input  wire [NUM_DUTS-1:0]                  s_arvalid,
    output wire [NUM_DUTS-1:0]                  s_arready,
    input  wire [NUM_DUTS-1:0][ADDR_W-1:0]      s_araddr,
    input  wire [NUM_DUTS-1:0][ID_W-1:0]        s_arid,
    input  wire [NUM_DUTS-1:0][7:0]             s_arlen,

    output wire [NUM_DUTS-1:0]                  s_rvalid,
    input  wire [NUM_DUTS-1:0]                  s_rready,
    output wire [NUM_DUTS-1:0][DATA_W-1:0]      s_rdata,
    output wire [NUM_DUTS-1:0][ID_W-1:0]        s_rid,
    output wire [NUM_DUTS-1:0]                  s_rlast,

    output wire [NUM_DUTS-1:0]                  mem_req_valid,
    output wire [NUM_DUTS-1:0]                  mem_req_rw,
    output wire [NUM_DUTS-1:0][LINE_W-1:0]      mem_req_addr,
    output wire [NUM_DUTS-1:0][DATA_W-1:0]      mem_req_data,
    output wire [NUM_DUTS-1:0][DATA_W/8-1:0]    mem_req_byteen,
    output wire [NUM_DUTS-1:0][TAG_W-1:0]       mem_req_tag,
    input  wire [NUM_DUTS-1:0]                  mem_req_ready,

    input  wire [NUM_DUTS-1:0]                  mem_rsp_valid,
    input  wire [NUM_DUTS-1:0][DATA_W-1:0]      mem_rsp_data,
    input  wire [NUM_DUTS-1:0][TAG_W-1:0]       mem_rsp_tag,
    output wire [NUM_DUTS-1:0]                  mem_rsp_ready
);
    `STATIC_ASSERT(NUM_DUTS == 4, ("invalid parameter: NUM_DUTS=%0d", NUM_DUTS))

    for (genvar i = 0; i < NUM_DUTS; ++i) begin : g_duts
        wire [1:0] bresp, rresp;
        `UNUSED_VAR ({bresp, rresp})

        VX_mem_from_axi #(
            .ADDR_W      (ADDR_W),
            .DATA_W      (DATA_W),
            .ID_W        (ID_W),
            .MAX_PENDING ((i == 0) ? 1 : ((i == 1) ? 4 : ((i == 2) ? 16 : 2))),
            .TAG_W       (TAG_W)
        ) dut (
            .clk            (clk),
            .reset          (reset),
            .s_awvalid      (s_awvalid[i]),
            .s_awready      (s_awready[i]),
            .s_awaddr       (s_awaddr[i]),
            .s_awid         (s_awid[i]),
            .s_awlen        (s_awlen[i]),
            .s_wvalid       (s_wvalid[i]),
            .s_wready       (s_wready[i]),
            .s_wdata        (s_wdata[i]),
            .s_wstrb        (s_wstrb[i]),
            .s_wlast        (s_wlast[i]),
            .s_bvalid       (s_bvalid[i]),
            .s_bready       (s_bready[i]),
            .s_bid          (s_bid[i]),
            .s_bresp        (bresp),
            .s_arvalid      (s_arvalid[i]),
            .s_arready      (s_arready[i]),
            .s_araddr       (s_araddr[i]),
            .s_arid         (s_arid[i]),
            .s_arlen        (s_arlen[i]),
            .s_rvalid       (s_rvalid[i]),
            .s_rready       (s_rready[i]),
            .s_rdata        (s_rdata[i]),
            .s_rid          (s_rid[i]),
            .s_rlast        (s_rlast[i]),
            .s_rresp        (rresp),
            .mem_req_valid  (mem_req_valid[i]),
            .mem_req_rw     (mem_req_rw[i]),
            .mem_req_addr   (mem_req_addr[i]),
            .mem_req_data   (mem_req_data[i]),
            .mem_req_byteen (mem_req_byteen[i]),
            .mem_req_tag    (mem_req_tag[i]),
            .mem_req_ready  (mem_req_ready[i]),
            .mem_rsp_valid  (mem_rsp_valid[i]),
            .mem_rsp_data   (mem_rsp_data[i]),
            .mem_rsp_tag    (mem_rsp_tag[i]),
            .mem_rsp_ready  (mem_rsp_ready[i])
        );
    end

endmodule
