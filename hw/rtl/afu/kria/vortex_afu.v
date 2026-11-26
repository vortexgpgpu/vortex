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

`include "vortex_afu.vh"

// Kria (Zynq UltraScale+ SoC) AFU top. Every master is a PS slave port:
// m_axi_mem_<i> and m_axi_disp to HP ports, m_axi_host to the coherent HPC
// port, s_axi_ctrl from HPM0. The video output feeds the PS DisplayPort
// controller's live input on its pixel clock, vid_clk.
module vortex_afu #(
    // 16 bits: the AFU routes s_axi_ctrl by address bit 12 (legacy block
    // vs. Command Processor AXI-Lite window) — must match VX_afu_wrap.
    parameter C_S_AXI_CTRL_ADDR_WIDTH = 16,
    parameter C_S_AXI_CTRL_DATA_WIDTH = 32,
    parameter C_M_AXI_MEM_ID_WIDTH    = `PLATFORM_MEMORY_ID_WIDTH,
    parameter C_M_AXI_MEM_DATA_WIDTH  = (`VX_CFG_PLATFORM_MEMORY_DATA_SIZE * 8),
    parameter C_M_AXI_MEM_ADDR_WIDTH  = 64,
    parameter C_M_AXI_MEM_NUM_BANKS   = `AFU_MEM_PORTS
) (
    input  wire                                 ap_clk,
    input  wire                                 ap_rst_n,

    // AXI4 master interface, one per GPU memory port
    `MP_REPEAT (`AFU_MEM_PORTS, GEN_AXI_MEM, MP_COMMA),

    // AXI4 host-memory master interface (CP command ring + host side of DMA)
    `GEN_AXI_HOST,

    // Display engine scanout master
    `GEN_AXI_DISP,

    // AXI4-Lite slave interface
    input  wire                                 s_axi_ctrl_awvalid,
    output wire                                 s_axi_ctrl_awready,
    input  wire [C_S_AXI_CTRL_ADDR_WIDTH-1:0]   s_axi_ctrl_awaddr,

    input  wire                                 s_axi_ctrl_wvalid,
    output wire                                 s_axi_ctrl_wready,
    input  wire [C_S_AXI_CTRL_DATA_WIDTH-1:0]   s_axi_ctrl_wdata,
    input  wire [C_S_AXI_CTRL_DATA_WIDTH/8-1:0] s_axi_ctrl_wstrb,

    input  wire                                 s_axi_ctrl_arvalid,
    output wire                                 s_axi_ctrl_arready,
    input  wire [C_S_AXI_CTRL_ADDR_WIDTH-1:0]   s_axi_ctrl_araddr,

    output wire                                 s_axi_ctrl_rvalid,
    input  wire                                 s_axi_ctrl_rready,
    output wire [C_S_AXI_CTRL_DATA_WIDTH-1:0]   s_axi_ctrl_rdata,
    output wire [1:0]                           s_axi_ctrl_rresp,

    output wire                                 s_axi_ctrl_bvalid,
    input  wire                                 s_axi_ctrl_bready,
    output wire [1:0]                           s_axi_ctrl_bresp,

    // Video to the DisplayPort live input: three 12-bit components, R in the
    // top bits, each carrying its 8-bit value in its upper bits.
    input  wire                                 vid_clk,
    input  wire                                 vid_rst_n,
    output wire [35:0]                          vid_pixel,
    output wire                                 vid_hsync,
    output wire                                 vid_vsync,
    output wire                                 vid_de,

    output wire                                 interrupt
);
    `STATIC_ASSERT(`VX_CFG_DISPLAY_ENABLED != 0, ("the Kria AFU needs VX_CFG_DISPLAY_ENABLE"))

    // Each reset is registered once in its own domain, asserted from
    // configuration until the first edge.
    reg reset_r;
    reg vid_reset_r;

    initial begin
        reset_r     = 1'b1;
        vid_reset_r = 1'b1;
    end

    always @(posedge ap_clk) begin
        reset_r <= ~ap_rst_n;
    end

    always @(posedge vid_clk) begin
        vid_reset_r <= ~vid_rst_n;
    end

    wire [23:0] vid_rgb;

    `AXI_MEM_BUSES (C_M_AXI_MEM_NUM_BANKS)
    `MP_REPEAT (`AFU_MEM_PORTS, AXI_MEM_TO_BUS, MP_SEMI);

    VX_afu_wrap #(
        .C_S_AXI_CTRL_ADDR_WIDTH (C_S_AXI_CTRL_ADDR_WIDTH),
        .C_S_AXI_CTRL_DATA_WIDTH (C_S_AXI_CTRL_DATA_WIDTH),
        .C_M_AXI_MEM_ID_WIDTH    (C_M_AXI_MEM_ID_WIDTH),
        .C_M_AXI_MEM_ADDR_WIDTH  (C_M_AXI_MEM_ADDR_WIDTH),
        .C_M_AXI_MEM_DATA_WIDTH  (C_M_AXI_MEM_DATA_WIDTH),
        .C_M_AXI_MEM_NUM_BANKS   (C_M_AXI_MEM_NUM_BANKS)
    ) afu_wrap (
        .clk                (ap_clk),
        .reset              (reset_r),
        `AXI_MEM_BUS_ARGS,
        `AXI_HOST_ARGS,
        `AXI_DISP_ARGS,
        .s_axi_ctrl_awvalid (s_axi_ctrl_awvalid),
        .s_axi_ctrl_awready (s_axi_ctrl_awready),
        .s_axi_ctrl_awaddr  (s_axi_ctrl_awaddr),

        .s_axi_ctrl_wvalid  (s_axi_ctrl_wvalid),
        .s_axi_ctrl_wready  (s_axi_ctrl_wready),
        .s_axi_ctrl_wdata   (s_axi_ctrl_wdata),
        .s_axi_ctrl_wstrb   (s_axi_ctrl_wstrb),

        .s_axi_ctrl_arvalid (s_axi_ctrl_arvalid),
        .s_axi_ctrl_arready (s_axi_ctrl_arready),
        .s_axi_ctrl_araddr  (s_axi_ctrl_araddr),

        .s_axi_ctrl_rvalid  (s_axi_ctrl_rvalid),
        .s_axi_ctrl_rready  (s_axi_ctrl_rready),
        .s_axi_ctrl_rdata   (s_axi_ctrl_rdata),
        .s_axi_ctrl_rresp   (s_axi_ctrl_rresp),

        .s_axi_ctrl_bvalid  (s_axi_ctrl_bvalid),
        .s_axi_ctrl_bready  (s_axi_ctrl_bready),
        .s_axi_ctrl_bresp   (s_axi_ctrl_bresp),

        .vid_clk            (vid_clk),
        .vid_reset          (vid_reset_r),
        .vid_rgb            (vid_rgb),
        .vid_de             (vid_de),
        .vid_hsync          (vid_hsync),
        .vid_vsync          (vid_vsync),

        .interrupt          (interrupt)
    );

    assign vid_pixel = {vid_rgb[23:16], 4'b0, vid_rgb[15:8], 4'b0, vid_rgb[7:0], 4'b0};

endmodule
