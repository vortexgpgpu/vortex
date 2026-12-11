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

// VX_display with its AXI master flattened to plain ports.
module VX_display_top import VX_gpu_pkg::*; #(
    parameter ADDR_W     = 64,
    parameter DATA_W     = 512,
    parameter ID_W       = 4,
    parameter FIFO_DEPTH = 256
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire                         dcr_req_valid,
    input  wire                         dcr_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0] dcr_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0] dcr_req_data,
    output wire                         dcr_rsp_valid,
    output wire [VX_DCR_DATA_WIDTH-1:0] dcr_rsp_data,

    input  wire                         mmio_req_valid,
    output wire                         mmio_req_ready,
    input  wire                         mmio_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0] mmio_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0] mmio_req_data,
    output wire                         mmio_rsp_valid,
    output wire [VX_DCR_DATA_WIDTH-1:0] mmio_rsp_data,
    output wire                         disp_irq,
    // the timebase the engine stamps (a free-running clk counter, as CP_CYCLE)
    output wire [63:0]                  cycle,

    output wire                         m_axi_awvalid,
    input  wire                         m_axi_awready,
    output wire [ADDR_W-1:0]            m_axi_awaddr,
    output wire [ID_W-1:0]              m_axi_awid,
    output wire [7:0]                   m_axi_awlen,
    output wire                         m_axi_wvalid,
    input  wire                         m_axi_wready,
    output wire [DATA_W-1:0]            m_axi_wdata,
    output wire [DATA_W/8-1:0]          m_axi_wstrb,
    output wire                         m_axi_wlast,
    input  wire                         m_axi_bvalid,
    output wire                         m_axi_bready,
    input  wire [ID_W-1:0]              m_axi_bid,
    input  wire [1:0]                   m_axi_bresp,
    output wire                         m_axi_arvalid,
    input  wire                         m_axi_arready,
    output wire [ADDR_W-1:0]            m_axi_araddr,
    output wire [ID_W-1:0]              m_axi_arid,
    output wire [7:0]                   m_axi_arlen,
    input  wire                         m_axi_rvalid,
    output wire                         m_axi_rready,
    input  wire [DATA_W-1:0]            m_axi_rdata,
    input  wire                         m_axi_rlast,
    input  wire [ID_W-1:0]              m_axi_rid,
    input  wire [1:0]                   m_axi_rresp,

    input  wire                         vid_clk,
    input  wire                         vid_reset,
    output wire [23:0]                  vid_rgb,
    output wire                         vid_de,
    output wire                         vid_hsync,
    output wire                         vid_vsync
);
    VX_mem_axi_if #(
        .ADDR_W (ADDR_W),
        .DATA_W (DATA_W),
        .ID_W   (ID_W)
    ) axi ();

    reg [63:0] cycle_r;
    always @(posedge clk) begin
        if (reset) begin
            cycle_r <= '0;
        end else begin
            cycle_r <= cycle_r + 64'd1;
        end
    end
    assign cycle = cycle_r;

    VX_display #(
        .ADDR_W     (ADDR_W),
        .WORD_W     (DATA_W),
        .FIFO_DEPTH (FIFO_DEPTH)
    ) display (
        .clk            (clk),
        .reset          (reset),
        .dcr_req_valid  (dcr_req_valid),
        .dcr_req_rw     (dcr_req_rw),
        .dcr_req_addr   (dcr_req_addr),
        .dcr_req_data   (dcr_req_data),
        .dcr_rsp_valid  (dcr_rsp_valid),
        .dcr_rsp_data   (dcr_rsp_data),
        .mmio_req_valid (mmio_req_valid),
        .mmio_req_ready (mmio_req_ready),
        .mmio_req_rw    (mmio_req_rw),
        .mmio_req_addr  (mmio_req_addr),
        .mmio_req_data  (mmio_req_data),
        .mmio_rsp_valid (mmio_rsp_valid),
        .mmio_rsp_data  (mmio_rsp_data),
        .interrupt      (disp_irq),
        .timestamp      (cycle_r),
        .axi_m          (axi),
        .vid_clk        (vid_clk),
        .vid_reset      (vid_reset),
        .vid_rgb        (vid_rgb),
        .vid_de         (vid_de),
        .vid_hsync      (vid_hsync),
        .vid_vsync      (vid_vsync)
    );

    assign m_axi_awvalid = axi.awvalid;
    assign axi.awready   = m_axi_awready;
    assign m_axi_awaddr  = axi.awaddr;
    assign m_axi_awid    = axi.awid;
    assign m_axi_awlen   = axi.awlen;
    assign m_axi_wvalid  = axi.wvalid;
    assign axi.wready    = m_axi_wready;
    assign m_axi_wdata   = axi.wdata;
    assign m_axi_wstrb   = axi.wstrb;
    assign m_axi_wlast   = axi.wlast;
    assign axi.bvalid    = m_axi_bvalid;
    assign m_axi_bready  = axi.bready;
    assign axi.bid       = m_axi_bid;
    assign axi.bresp     = m_axi_bresp;
    assign m_axi_arvalid = axi.arvalid;
    assign axi.arready   = m_axi_arready;
    assign m_axi_araddr  = axi.araddr;
    assign m_axi_arid    = axi.arid;
    assign m_axi_arlen   = axi.arlen;
    assign axi.rvalid    = m_axi_rvalid;
    assign m_axi_rready  = axi.rready;
    assign axi.rdata     = m_axi_rdata;
    assign axi.rlast     = m_axi_rlast;
    assign axi.rid       = m_axi_rid;
    assign axi.rresp     = m_axi_rresp;

    `UNUSED_VAR ({axi.awsize, axi.awburst, axi.arsize, axi.arburst})

endmodule
