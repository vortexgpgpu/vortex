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
//
// Reference: https://www.xilinx.com/developer/articles/porting-rtl-designs-to-vitis-rtl-kernels.html

`include "vortex_afu.vh"

// ============================================================================
// Vortex_gpu: the GPU as it ships. The Command Processor, the display engine
// (VX_CFG_DISPLAY_ENABLE), Vortex with its caches, and the host adapters
// (reset sequencer, request gates, per-port AXI memory masters). Every FPGA
// platform top (hw/rtl/afu/<platform>/vortex_afu.v, opae's vortex_afu.sv) and
// every simulator of the shipped device (xrtsim, kriasim, avedsim, opaesim,
// Foldsim) instantiates it; rtlsim and FireSim simulate Vortex without it.
// The Command Processor is the sole command path.
//
// It lives beside its building blocks (VX_afu_*) and their header
// (vortex_afu.vh): flows that build Vortex alone never put this directory on
// their source path, so they never see it.
//
// AXI-Lite address space:
//   0x0000..0x0FFF — VX_afu_ctrl: a minimal ap_ctrl stub (0x00) plus the
//                    SCOPE bit-serial register pair (0x28/0x2C).
//   0x2000..0x2FFF — with VX_CFG_DISPLAY_ENABLE, the display engine's
//                    registers (VX_display_axil).
//   0x1000..0x1FFF — Command Processor regfile, mapped to CP's native
//                    0x000..0xFFF address space (CP sees addr - 0x1000).
//                    The bit-12 split keeps CP_CTRL at CP-offset 0x000
//                    reachable without colliding with the ap_ctrl stub
//                    register at host-offset 0x000.
//
// Data plane:
//   * One platform AXI4 master per GPU memory port (AFU_MEM_PORTS_OF);
//     port i owns the i-th contiguous 1/N of device memory.
//   * The CP's device master shares them with Vortex: at the AXI port when
//     there is one, upstream of bank selection when there are several.
//   * With VX_CFG_DISPLAY_ENABLE, the display engine's scanout master on its
//     own port, m_axi_disp; it answers the display DCRs.
//
// Launch / DCR: driven solely by the CP through cp_gpu_if (start + DCR).
// ============================================================================

module Vortex_gpu import VX_gpu_pkg::*; #(
    parameter C_S_AXI_CTRL_ADDR_WIDTH = 16,
    parameter C_S_AXI_CTRL_DATA_WIDTH = 32,
    parameter C_M_AXI_MEM_ID_WIDTH    = `PLATFORM_MEMORY_ID_WIDTH,
    parameter C_M_AXI_MEM_DATA_WIDTH  = `VX_CFG_PLATFORM_MEMORY_DATA_SIZE * 8,
    parameter C_M_AXI_MEM_ADDR_WIDTH  = 64,
    parameter C_M_AXI_MEM_NUM_BANKS   = `AFU_MEM_PORTS_OF(VX_MEM_PORTS)
) (
    // System signals
    input wire clk,
    input wire reset,

    // AXI4 memory masters, port i in slice i of each bus
    output wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_awvalid_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_awready_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS*C_M_AXI_MEM_ADDR_WIDTH-1:0] m_axi_mem_awaddr_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS*C_M_AXI_MEM_ID_WIDTH-1:0]   m_axi_mem_awid_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS*8-1:0]                      m_axi_mem_awlen_bus,

    output wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_wvalid_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_wready_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS*C_M_AXI_MEM_DATA_WIDTH-1:0] m_axi_mem_wdata_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS*(C_M_AXI_MEM_DATA_WIDTH/8)-1:0] m_axi_mem_wstrb_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_wlast_bus,

    input  wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_bvalid_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_bready_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS*C_M_AXI_MEM_ID_WIDTH-1:0]   m_axi_mem_bid_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS*2-1:0]                      m_axi_mem_bresp_bus,

    output wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_arvalid_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_arready_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS*C_M_AXI_MEM_ADDR_WIDTH-1:0] m_axi_mem_araddr_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS*C_M_AXI_MEM_ID_WIDTH-1:0]   m_axi_mem_arid_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS*8-1:0]                      m_axi_mem_arlen_bus,

    input  wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_rvalid_bus,
    output wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_rready_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS*C_M_AXI_MEM_DATA_WIDTH-1:0] m_axi_mem_rdata_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS-1:0]                        m_axi_mem_rlast_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS*C_M_AXI_MEM_ID_WIDTH-1:0]   m_axi_mem_rid_bus,
    input  wire [C_M_AXI_MEM_NUM_BANKS*2-1:0]                      m_axi_mem_rresp_bus,

    // AXI4 host-memory master interface (CP command ring + host side of DMA)
    `GEN_AXI_HOST,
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

`ifdef VX_CFG_DISPLAY_ENABLE
    // Display engine: scanout master and the video output on vid_clk
    `GEN_AXI_DISP,
    input  wire                                 vid_clk,
    input  wire                                 vid_reset,
    output wire [23:0]                          vid_rgb,
    output wire                                 vid_de,
    output wire                                 vid_hsync,
    output wire                                 vid_vsync,
    output wire                                 disp_interrupt,
`endif

    output wire                                 interrupt
);
    localparam M_AXI_MEM_ADDR_WIDTH = `VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH;

    // The platform top declares one AXI master per GPU memory port; a count
    // that disagrees with the GPU would leave ports idle or requests unrouted.
    if (L2_SLICE_BIND) begin : g_unsupported_slice_binding
        `ELABORATION_ERROR("L2 slice binding is unsupported by the XRT memory adapter")
    end
    `STATIC_ASSERT(C_M_AXI_MEM_NUM_BANKS == `AFU_MEM_PORTS_OF(VX_MEM_PORTS),
        ("AXI memory port count %0d does not match the GPU's %0d", C_M_AXI_MEM_NUM_BANKS, `AFU_MEM_PORTS_OF(VX_MEM_PORTS)))

    wire                                      m_axi_mem_awvalid_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_awready_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_ADDR_WIDTH-1:0]         m_axi_mem_awaddr_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_ID_WIDTH-1:0]           m_axi_mem_awid_a [C_M_AXI_MEM_NUM_BANKS];
    wire [7:0]                                m_axi_mem_awlen_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_wvalid_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_wready_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_DATA_WIDTH-1:0]         m_axi_mem_wdata_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_DATA_WIDTH/8-1:0]       m_axi_mem_wstrb_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_wlast_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_bvalid_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_bready_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_ID_WIDTH-1:0]           m_axi_mem_bid_a [C_M_AXI_MEM_NUM_BANKS];
    wire [1:0]                                m_axi_mem_bresp_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_arvalid_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_arready_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_ADDR_WIDTH-1:0]         m_axi_mem_araddr_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_ID_WIDTH-1:0]           m_axi_mem_arid_a [C_M_AXI_MEM_NUM_BANKS];
    wire [7:0]                                m_axi_mem_arlen_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_rvalid_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_rready_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_DATA_WIDTH-1:0]         m_axi_mem_rdata_a [C_M_AXI_MEM_NUM_BANKS];
    wire                                      m_axi_mem_rlast_a [C_M_AXI_MEM_NUM_BANKS];
    wire [C_M_AXI_MEM_ID_WIDTH-1:0]           m_axi_mem_rid_a [C_M_AXI_MEM_NUM_BANKS];
    wire [1:0]                                m_axi_mem_rresp_a [C_M_AXI_MEM_NUM_BANKS];

    for (genvar i = 0; i < C_M_AXI_MEM_NUM_BANKS; ++i) begin : g_axi_mem_bus
        assign m_axi_mem_awvalid_bus[i] = m_axi_mem_awvalid_a[i];
        assign m_axi_mem_awready_a[i] = m_axi_mem_awready_bus[i];
        assign m_axi_mem_awaddr_bus[i * C_M_AXI_MEM_ADDR_WIDTH +: C_M_AXI_MEM_ADDR_WIDTH] = m_axi_mem_awaddr_a[i];
        assign m_axi_mem_awid_bus[i * C_M_AXI_MEM_ID_WIDTH +: C_M_AXI_MEM_ID_WIDTH] = m_axi_mem_awid_a[i];
        assign m_axi_mem_awlen_bus[i * 8 +: 8] = m_axi_mem_awlen_a[i];
        assign m_axi_mem_wvalid_bus[i] = m_axi_mem_wvalid_a[i];
        assign m_axi_mem_wready_a[i] = m_axi_mem_wready_bus[i];
        assign m_axi_mem_wdata_bus[i * C_M_AXI_MEM_DATA_WIDTH +: C_M_AXI_MEM_DATA_WIDTH] = m_axi_mem_wdata_a[i];
        assign m_axi_mem_wstrb_bus[i * (C_M_AXI_MEM_DATA_WIDTH/8) +: (C_M_AXI_MEM_DATA_WIDTH/8)] = m_axi_mem_wstrb_a[i];
        assign m_axi_mem_wlast_bus[i] = m_axi_mem_wlast_a[i];
        assign m_axi_mem_bvalid_a[i] = m_axi_mem_bvalid_bus[i];
        assign m_axi_mem_bready_bus[i] = m_axi_mem_bready_a[i];
        assign m_axi_mem_bid_a[i] = m_axi_mem_bid_bus[i * C_M_AXI_MEM_ID_WIDTH +: C_M_AXI_MEM_ID_WIDTH];
        assign m_axi_mem_bresp_a[i] = m_axi_mem_bresp_bus[i * 2 +: 2];
        assign m_axi_mem_arvalid_bus[i] = m_axi_mem_arvalid_a[i];
        assign m_axi_mem_arready_a[i] = m_axi_mem_arready_bus[i];
        assign m_axi_mem_araddr_bus[i * C_M_AXI_MEM_ADDR_WIDTH +: C_M_AXI_MEM_ADDR_WIDTH] = m_axi_mem_araddr_a[i];
        assign m_axi_mem_arid_bus[i * C_M_AXI_MEM_ID_WIDTH +: C_M_AXI_MEM_ID_WIDTH] = m_axi_mem_arid_a[i];
        assign m_axi_mem_arlen_bus[i * 8 +: 8] = m_axi_mem_arlen_a[i];
        assign m_axi_mem_rvalid_a[i] = m_axi_mem_rvalid_bus[i];
        assign m_axi_mem_rready_bus[i] = m_axi_mem_rready_a[i];
        assign m_axi_mem_rdata_a[i] = m_axi_mem_rdata_bus[i * C_M_AXI_MEM_DATA_WIDTH +: C_M_AXI_MEM_DATA_WIDTH];
        assign m_axi_mem_rlast_a[i] = m_axi_mem_rlast_bus[i];
        assign m_axi_mem_rid_a[i] = m_axi_mem_rid_bus[i * C_M_AXI_MEM_ID_WIDTH +: C_M_AXI_MEM_ID_WIDTH];
        assign m_axi_mem_rresp_a[i] = m_axi_mem_rresp_bus[i * 2 +: 2];
    end

    reg [`VX_CFG_RESET_DELAY-1:0] vx_reset_shift_r;
    wire vx_reset;
    wire vx_start;
    wire vx_busy;

    // ---- Final DCR signals delivered to Vortex (legacy ∪ CP) ----
    wire                         dcr_req_valid;
    wire                         dcr_req_rw;
    wire [VX_DCR_ADDR_WIDTH-1:0] dcr_req_addr;
    wire [VX_DCR_DATA_WIDTH-1:0] dcr_req_data;
    wire                         dcr_rsp_valid;
    wire [VX_DCR_DATA_WIDTH-1:0] dcr_rsp_data;

    // ========================================================================
    // AXI-Lite demux: bit 12 picks the slave — addr[12]=0 → legacy AFU_ctrl,
    // addr[12]=1 → CP regfile (which sees its own 0x000-based window).
    // See VX_afu_axil_demux for why W routing must fall through from AW.
    // ========================================================================
    wire                                 lg_awvalid, lg_awready;
    wire [7:0]                           lg_awaddr;
    wire                                 lg_wvalid, lg_wready;
    wire [C_S_AXI_CTRL_DATA_WIDTH-1:0]   lg_wdata;
    wire [C_S_AXI_CTRL_DATA_WIDTH/8-1:0] lg_wstrb;
    wire                                 lg_bvalid, lg_bready;
    wire [1:0]                           lg_bresp;
    wire                                 lg_arvalid, lg_arready;
    wire [7:0]                           lg_araddr;
    wire                                 lg_rvalid, lg_rready;
    wire [C_S_AXI_CTRL_DATA_WIDTH-1:0]   lg_rdata;
    wire [1:0]                           lg_rresp;

    // ---- AXI-Lite: 0x2000.. the display engine's registers (with a display),
    // the rest split below by bit 12 ----
    wire                                 ctl_awvalid, ctl_awready;
    wire [C_S_AXI_CTRL_ADDR_WIDTH-1:0]   ctl_awaddr;
    wire                                 ctl_wvalid, ctl_wready;
    wire [C_S_AXI_CTRL_DATA_WIDTH-1:0]   ctl_wdata;
    wire [C_S_AXI_CTRL_DATA_WIDTH/8-1:0] ctl_wstrb;
    wire                                 ctl_bvalid, ctl_bready;
    wire [1:0]                           ctl_bresp;
    wire                                 ctl_arvalid, ctl_arready;
    wire [C_S_AXI_CTRL_ADDR_WIDTH-1:0]   ctl_araddr;
    wire                                 ctl_rvalid, ctl_rready;
    wire [C_S_AXI_CTRL_DATA_WIDTH-1:0]   ctl_rdata;
    wire [1:0]                           ctl_rresp;

`ifdef VX_CFG_DISPLAY_ENABLE
    wire                                 disp_awvalid, disp_awready;
    wire [C_S_AXI_CTRL_ADDR_WIDTH-1:0]   disp_awaddr;
    wire                                 disp_wvalid, disp_wready;
    wire [C_S_AXI_CTRL_DATA_WIDTH-1:0]   disp_wdata;
    wire [C_S_AXI_CTRL_DATA_WIDTH/8-1:0] disp_wstrb;
    wire                                 disp_bvalid, disp_bready;
    wire [1:0]                           disp_bresp;
    wire                                 disp_arvalid, disp_arready;
    wire [C_S_AXI_CTRL_ADDR_WIDTH-1:0]   disp_araddr;
    wire                                 disp_rvalid, disp_rready;
    wire [C_S_AXI_CTRL_DATA_WIDTH-1:0]   disp_rdata;
    wire [1:0]                           disp_rresp;

    VX_afu_axil_demux #(
        .ADDR_WIDTH (C_S_AXI_CTRL_ADDR_WIDTH),
        .DATA_WIDTH (C_S_AXI_CTRL_DATA_WIDTH),
        .SEL_BIT    (13)
    ) disp_axil_demux (
        .clk        (clk),
        .reset      (reset),
        .s_awvalid  (s_axi_ctrl_awvalid),
        .s_awready  (s_axi_ctrl_awready),
        .s_awaddr   (s_axi_ctrl_awaddr),
        .s_wvalid   (s_axi_ctrl_wvalid),
        .s_wready   (s_axi_ctrl_wready),
        .s_wdata    (s_axi_ctrl_wdata),
        .s_wstrb    (s_axi_ctrl_wstrb),
        .s_bvalid   (s_axi_ctrl_bvalid),
        .s_bready   (s_axi_ctrl_bready),
        .s_bresp    (s_axi_ctrl_bresp),
        .s_arvalid  (s_axi_ctrl_arvalid),
        .s_arready  (s_axi_ctrl_arready),
        .s_araddr   (s_axi_ctrl_araddr),
        .s_rvalid   (s_axi_ctrl_rvalid),
        .s_rready   (s_axi_ctrl_rready),
        .s_rdata    (s_axi_ctrl_rdata),
        .s_rresp    (s_axi_ctrl_rresp),
        .m0_awvalid (ctl_awvalid),
        .m0_awready (ctl_awready),
        .m0_awaddr  (ctl_awaddr),
        .m0_wvalid  (ctl_wvalid),
        .m0_wready  (ctl_wready),
        .m0_wdata   (ctl_wdata),
        .m0_wstrb   (ctl_wstrb),
        .m0_bvalid  (ctl_bvalid),
        .m0_bready  (ctl_bready),
        .m0_bresp   (ctl_bresp),
        .m0_arvalid (ctl_arvalid),
        .m0_arready (ctl_arready),
        .m0_araddr  (ctl_araddr),
        .m0_rvalid  (ctl_rvalid),
        .m0_rready  (ctl_rready),
        .m0_rdata   (ctl_rdata),
        .m0_rresp   (ctl_rresp),
        .m1_awvalid (disp_awvalid),
        .m1_awready (disp_awready),
        .m1_awaddr  (disp_awaddr),
        .m1_wvalid  (disp_wvalid),
        .m1_wready  (disp_wready),
        .m1_wdata   (disp_wdata),
        .m1_wstrb   (disp_wstrb),
        .m1_bvalid  (disp_bvalid),
        .m1_bready  (disp_bready),
        .m1_bresp   (disp_bresp),
        .m1_arvalid (disp_arvalid),
        .m1_arready (disp_arready),
        .m1_araddr  (disp_araddr),
        .m1_rvalid  (disp_rvalid),
        .m1_rready  (disp_rready),
        .m1_rdata   (disp_rdata),
        .m1_rresp   (disp_rresp)
    );
`else
    assign ctl_awvalid = s_axi_ctrl_awvalid;
    assign s_axi_ctrl_awready = ctl_awready;
    assign ctl_awaddr = s_axi_ctrl_awaddr;
    assign ctl_wvalid = s_axi_ctrl_wvalid;
    assign s_axi_ctrl_wready = ctl_wready;
    assign ctl_wdata = s_axi_ctrl_wdata;
    assign ctl_wstrb = s_axi_ctrl_wstrb;
    assign s_axi_ctrl_bvalid = ctl_bvalid;
    assign ctl_bready = s_axi_ctrl_bready;
    assign s_axi_ctrl_bresp = ctl_bresp;
    assign ctl_arvalid = s_axi_ctrl_arvalid;
    assign s_axi_ctrl_arready = ctl_arready;
    assign ctl_araddr = s_axi_ctrl_araddr;
    assign s_axi_ctrl_rvalid = ctl_rvalid;
    assign ctl_rready = s_axi_ctrl_rready;
    assign s_axi_ctrl_rdata = ctl_rdata;
    assign s_axi_ctrl_rresp = ctl_rresp;
`endif

    VX_cp_axil_s_if #(.ADDR_W(16)) cp_axil ();

    wire [C_S_AXI_CTRL_ADDR_WIDTH-1:0] lg_awaddr_w, lg_araddr_w;

    VX_afu_axil_demux #(
        .ADDR_WIDTH (C_S_AXI_CTRL_ADDR_WIDTH),
        .DATA_WIDTH (C_S_AXI_CTRL_DATA_WIDTH),
        .SEL_BIT    (12)
    ) axil_demux (
        .clk        (clk),
        .reset      (reset),

        .s_awvalid  (ctl_awvalid),
        .s_awready  (ctl_awready),
        .s_awaddr   (ctl_awaddr),
        .s_wvalid   (ctl_wvalid),
        .s_wready   (ctl_wready),
        .s_wdata    (ctl_wdata),
        .s_wstrb    (ctl_wstrb),
        .s_bvalid   (ctl_bvalid),
        .s_bready   (ctl_bready),
        .s_bresp    (ctl_bresp),
        .s_arvalid  (ctl_arvalid),
        .s_arready  (ctl_arready),
        .s_araddr   (ctl_araddr),
        .s_rvalid   (ctl_rvalid),
        .s_rready   (ctl_rready),
        .s_rdata    (ctl_rdata),
        .s_rresp    (ctl_rresp),

        // port 0 — legacy AFU_ctrl (only the low 8 address bits are decoded)
        .m0_awvalid (lg_awvalid),
        .m0_awready (lg_awready),
        .m0_awaddr  (lg_awaddr_w),
        .m0_wvalid  (lg_wvalid),
        .m0_wready  (lg_wready),
        .m0_wdata   (lg_wdata),
        .m0_wstrb   (lg_wstrb),
        .m0_bvalid  (lg_bvalid),
        .m0_bready  (lg_bready),
        .m0_bresp   (lg_bresp),
        .m0_arvalid (lg_arvalid),
        .m0_arready (lg_arready),
        .m0_araddr  (lg_araddr_w),
        .m0_rvalid  (lg_rvalid),
        .m0_rready  (lg_rready),
        .m0_rdata   (lg_rdata),
        .m0_rresp   (lg_rresp),

        // port 1 — CP regfile
        .m1_awvalid (cp_axil.awvalid),
        .m1_awready (cp_axil.awready),
        .m1_awaddr  (cp_axil.awaddr),
        .m1_wvalid  (cp_axil.wvalid),
        .m1_wready  (cp_axil.wready),
        .m1_wdata   (cp_axil.wdata),
        .m1_wstrb   (cp_axil.wstrb),
        .m1_bvalid  (cp_axil.bvalid),
        .m1_bready  (cp_axil.bready),
        .m1_bresp   (cp_axil.bresp),
        .m1_arvalid (cp_axil.arvalid),
        .m1_arready (cp_axil.arready),
        .m1_araddr  (cp_axil.araddr),
        .m1_rvalid  (cp_axil.rvalid),
        .m1_rready  (cp_axil.rready),
        .m1_rdata   (cp_axil.rdata),
        .m1_rresp   (cp_axil.rresp)
    );

    // AFU_ctrl decodes only the low 8 bits of its window.
    assign lg_awaddr = lg_awaddr_w[7:0];
    assign lg_araddr = lg_araddr_w[7:0];
    `UNUSED_VAR (lg_awaddr_w[C_S_AXI_CTRL_ADDR_WIDTH-1:8])
    `UNUSED_VAR (lg_araddr_w[C_S_AXI_CTRL_ADDR_WIDTH-1:8])

`ifdef SCOPE
    wire scope_bus_in;
    wire scope_bus_out;
    wire scope_reset = reset;
`endif

    initial begin
        vx_reset_shift_r = {`VX_CFG_RESET_DELAY{1'b1}};
    end
    assign vx_reset = vx_reset_shift_r[`VX_CFG_RESET_DELAY-1];

    wire ap_reset;
    wire rst_stop_req;
    wire rst_assert;
    wire rst_busy;
    wire rst_timeout_error;
    wire masters_idle;

    // Vortex reset-delay shift register. The platform reset reloads it
    // directly; a host soft-reset request reaches it only through
    // VX_afu_reset_seq, which first drains the AXI masters. Resetting a
    // master with a transaction in flight is what breaks the interconnect.
    always @(posedge clk) begin
        if (reset || rst_assert) begin
            vx_reset_shift_r <= {`VX_CFG_RESET_DELAY{1'b1}};
        end else begin
            vx_reset_shift_r <= {vx_reset_shift_r[`VX_CFG_RESET_DELAY-2:0], 1'b0};
        end
    end

    // Host-port drain counters, declared before their first use in afu_ctrl
    // below. An implicit-net footgun lives here: connecting these in a port
    // map before the declaration makes Vivado mint 1-bit implicit wires at
    // the use site and keep BOTH nets -- afu_ctrl then reads floating 1-bit
    // stubs while host_drain drives the real vectors, and the debug registers
    // read zero forever. That is not hypothetical; it cost a bitstream.
    wire [9:0] dbg_host_aw_count, dbg_host_w_count, dbg_host_b_count;
    wire [9:0] dbg_host_ar_count, dbg_host_r_count;

    VX_afu_reset_seq reset_seq (
        .clk             (clk),
        .reset           (reset),
        .ap_reset_req    (ap_reset),
        .masters_idle    (masters_idle),
        .vx_reset_active (vx_reset),
        .stop_req        (rst_stop_req),
        .rst_assert      (rst_assert),
        .busy            (rst_busy),
        .timeout_error   (rst_timeout_error)
    );

    // Soft-resettable subsystem domain: every block holding state that must
    // clear on a device soft reset (CP command state, the shared memory path).
    // The AXI-Lite control path stays on `reset` alone so it can complete
    // the very write that triggers the sequence.
    wire subsys_reset = reset || vx_reset;

    VX_afu_ctrl #(
        .S_AXI_ADDR_WIDTH (8),
        .S_AXI_DATA_WIDTH (C_S_AXI_CTRL_DATA_WIDTH)
    ) afu_ctrl (
        .clk       		(clk),
        .reset     		(reset),

        .s_axi_awvalid  (lg_awvalid),
        .s_axi_awready  (lg_awready),
        .s_axi_awaddr   (lg_awaddr),

        .s_axi_wvalid   (lg_wvalid),
        .s_axi_wready   (lg_wready),
        .s_axi_wdata    (lg_wdata),
        .s_axi_wstrb    (lg_wstrb),

        .s_axi_arvalid  (lg_arvalid),
        .s_axi_arready  (lg_arready),
        .s_axi_araddr   (lg_araddr),

        .s_axi_rvalid   (lg_rvalid),
        .s_axi_rready   (lg_rready),
        .s_axi_rdata    (lg_rdata),
        .s_axi_rresp    (lg_rresp),

        .s_axi_bvalid   (lg_bvalid),
        .s_axi_bready   (lg_bready),
        .s_axi_bresp    (lg_bresp),

        .ap_reset        (ap_reset),
        .soft_reset_busy (rst_busy),
        .reset_error     (rst_timeout_error)

    `ifdef SCOPE
      , .scope_bus_in   (scope_bus_out),
        .scope_bus_out  (scope_bus_in)
    `endif
    );

    // ========================================================================
    // Command Processor
    // ========================================================================
    VX_cp_gpu_if cp_gpu_if ();
    // CP device-memory master.
    VX_mem_axi_if #(.ADDR_W(64), .DATA_W(C_M_AXI_MEM_DATA_WIDTH), .ID_W(`VX_CP_AXI_TID_WIDTH))
        cp_axi_dev ();
    // CP host-memory master (command ring + host side of DMA → m_axi_host).
    VX_mem_axi_if #(.ADDR_W(64), .DATA_W(C_M_AXI_MEM_DATA_WIDTH), .ID_W(`VX_CP_AXI_TID_WIDTH))
        cp_axi_host ();

    wire cp_interrupt;
    wire [63:0] cp_cycle;   // CP_CYCLE, the display engine's timestamps

    // With several memory ports the CP's device master enters the
    // last-level cache's client slot when the configuration has one; with a
    // single port it keeps sharing that port below the caches.
    localparam CP_DMA_LLC = ((C_M_AXI_MEM_NUM_BANKS > 1) && ((CP_ON_L2 != 0) || (CP_ON_L3 != 0))) ? 1 : 0;

    VX_cp_core #(
        .DMA_LLC_CLIENT (CP_DMA_LLC),
        .DISPLAY        (`VX_CFG_DISPLAY_ENABLED)
    ) cp_core (
        .clk        (clk),
        .reset      (subsys_reset),
        .axil_s     (cp_axil),
        .axi_host   (cp_axi_host),
        .axi_dev    (cp_axi_dev),
        .dbg_host_w_counts ({2'b0, dbg_host_b_count, dbg_host_w_count,
                             dbg_host_aw_count}),
        .dbg_host_r_counts ({12'b0, dbg_host_r_count, dbg_host_ar_count}),
        .gpu_if     (cp_gpu_if),
        .irq        (cp_interrupt),
        .cycle      (cp_cycle)
    );

    // ---- CP host-memory master → m_axi_host AFU port ----
    // XRT pins m_axi_host to HOST[0]; host addresses pass straight through
    // (no PLATFORM_MEMORY_OFFSET — that offset is device-memory specific).
    // Gated like the bank ports: no new host-side request leaves the AFU while
    // the reset sequencer is draining. The gates never withdraw an offer
    // already made to the shell and never split a write -- see their headers.
    VX_afu_wr_gate host_wr_gate (
        .clk         (clk),
        .reset       (reset),
        .stop_req    (rst_stop_req),
        .in_awvalid  (cp_axi_host.awvalid),
        .in_awready  (cp_axi_host.awready),
        .out_awvalid (m_axi_host_awvalid),
        .out_awready (m_axi_host_awready),
        .in_wvalid   (cp_axi_host.wvalid),
        .in_wlast    (cp_axi_host.wlast),
        .in_wready   (cp_axi_host.wready),
        .out_wvalid  (m_axi_host_wvalid),
        .out_wready  (m_axi_host_wready)
    );
    assign m_axi_host_awaddr  = cp_axi_host.awaddr;
    assign m_axi_host_awid    = {{(C_M_AXI_MEM_ID_WIDTH-`VX_CP_AXI_TID_WIDTH){1'b0}}, cp_axi_host.awid};
    assign m_axi_host_awlen   = cp_axi_host.awlen;
    assign m_axi_host_wdata   = cp_axi_host.wdata;
    assign m_axi_host_wstrb   = cp_axi_host.wstrb;
    assign m_axi_host_wlast   = cp_axi_host.wlast;
    assign cp_axi_host.bvalid = m_axi_host_bvalid;
    assign cp_axi_host.bid    = m_axi_host_bid[`VX_CP_AXI_TID_WIDTH-1:0];
    assign cp_axi_host.bresp  = m_axi_host_bresp;
    assign m_axi_host_bready  = cp_axi_host.bready;
    VX_afu_req_gate host_ar_gate (
        .clk       (clk),
        .reset     (reset),
        .stop_req  (rst_stop_req),
        .in_valid  (cp_axi_host.arvalid),
        .in_ready  (cp_axi_host.arready),
        .out_valid (m_axi_host_arvalid),
        .out_ready (m_axi_host_arready)
    );
    assign m_axi_host_araddr  = cp_axi_host.araddr;
    assign m_axi_host_arid    = {{(C_M_AXI_MEM_ID_WIDTH-`VX_CP_AXI_TID_WIDTH){1'b0}}, cp_axi_host.arid};
    assign m_axi_host_arlen   = cp_axi_host.arlen;
    assign cp_axi_host.rvalid = m_axi_host_rvalid;
    assign cp_axi_host.rdata  = m_axi_host_rdata;
    assign cp_axi_host.rid    = m_axi_host_rid[`VX_CP_AXI_TID_WIDTH-1:0];
    assign cp_axi_host.rlast  = m_axi_host_rlast;
    assign cp_axi_host.rresp  = m_axi_host_rresp;
    assign m_axi_host_rready  = cp_axi_host.rready;
    `UNUSED_VAR (m_axi_host_bid)
    `UNUSED_VAR (m_axi_host_rid)
    `UNUSED_VAR (cp_axi_host.awsize)
    `UNUSED_VAR (cp_axi_host.awburst)
    `UNUSED_VAR (cp_axi_host.arsize)
    `UNUSED_VAR (cp_axi_host.arburst)

    // AFU interrupt pin reflects the Command Processor — one-cycle pulse per retired command.
    assign interrupt = cp_interrupt;

    // ---- gpu_if → Vortex DCR (the CP is the sole DCR source) ----
`ifdef VX_CFG_DISPLAY_ENABLE
    // The display DCRs go to the display engine and never reach Vortex. The
    // address decode is registered, so both destinations see flop outputs.
    // A write still reaches Vortex at least two cycles ahead of the start
    // that follows it.
    wire dcr_is_disp = (cp_gpu_if.dcr_req_addr >= VX_DCR_ADDR_WIDTH'(`VX_DCR_DISP_STATE_BEGIN))
                    && (cp_gpu_if.dcr_req_addr <  VX_DCR_ADDR_WIDTH'(`VX_DCR_DISP_STATUS_END));
    wire                         disp_rsp_valid;
    wire [VX_DCR_DATA_WIDTH-1:0] disp_rsp_data;
    reg                          dcr_req_valid_r;
    reg                          disp_req_valid_r;
    reg                          dcr_req_rw_r;
    reg [VX_DCR_ADDR_WIDTH-1:0]  dcr_req_addr_r;
    reg [VX_DCR_DATA_WIDTH-1:0]  dcr_req_data_r;

    always @(posedge clk) begin
        if (subsys_reset) begin
            dcr_req_valid_r  <= 1'b0;
            disp_req_valid_r <= 1'b0;
        end else begin
            dcr_req_valid_r  <= cp_gpu_if.dcr_req_valid && !dcr_is_disp;
            disp_req_valid_r <= cp_gpu_if.dcr_req_valid && dcr_is_disp;
        end
        dcr_req_rw_r   <= cp_gpu_if.dcr_req_rw;
        dcr_req_addr_r <= cp_gpu_if.dcr_req_addr;
        dcr_req_data_r <= cp_gpu_if.dcr_req_data;
    end

    assign dcr_req_valid = dcr_req_valid_r;
    assign dcr_req_rw    = dcr_req_rw_r;
    assign dcr_req_addr  = dcr_req_addr_r;
    assign dcr_req_data  = dcr_req_data_r;
`else
    `UNUSED_VAR (cp_cycle)
    assign dcr_req_valid = cp_gpu_if.dcr_req_valid;
    assign dcr_req_rw    = cp_gpu_if.dcr_req_rw;
    assign dcr_req_addr  = cp_gpu_if.dcr_req_addr;
    assign dcr_req_data  = cp_gpu_if.dcr_req_data;
`endif

    assign cp_gpu_if.dcr_req_ready = 1'b1;          // Vortex DCR always accepts
`ifdef VX_CFG_DISPLAY_ENABLE
    assign cp_gpu_if.dcr_rsp_valid = dcr_rsp_valid || disp_rsp_valid;
    assign cp_gpu_if.dcr_rsp_data  = disp_rsp_valid ? disp_rsp_data : dcr_rsp_data;
`else
    assign cp_gpu_if.dcr_rsp_valid = dcr_rsp_valid;
    assign cp_gpu_if.dcr_rsp_data  = dcr_rsp_data;
`endif
`ifdef VX_CFG_DISPLAY_ENABLE
    // ---- Display engine ----
    // On the platform reset only: a device soft reset must not blank the screen.
    VX_mem_axi_if #(
        .ADDR_W (C_M_AXI_MEM_ADDR_WIDTH),
        .DATA_W (C_M_AXI_MEM_DATA_WIDTH),
        .ID_W   (C_M_AXI_MEM_ID_WIDTH)
    ) disp_axi ();

    wire                         disp_mmio_req_valid;
    wire                         disp_mmio_req_ready;
    wire                         disp_mmio_req_rw;
    wire [VX_DCR_ADDR_WIDTH-1:0] disp_mmio_req_addr;
    wire [VX_DCR_DATA_WIDTH-1:0] disp_mmio_req_data;
    wire                         disp_mmio_rsp_valid;
    wire [VX_DCR_DATA_WIDTH-1:0] disp_mmio_rsp_data;

    VX_display_axil #(
        .ADDR_WIDTH (C_S_AXI_CTRL_ADDR_WIDTH),
        .DATA_WIDTH (C_S_AXI_CTRL_DATA_WIDTH)
    ) display_axil (
        .clk       (clk),
        .reset     (reset),
        .s_awvalid (disp_awvalid),
        .s_awready (disp_awready),
        .s_awaddr  (disp_awaddr),
        .s_wvalid  (disp_wvalid),
        .s_wready  (disp_wready),
        .s_wdata   (disp_wdata),
        .s_wstrb   (disp_wstrb),
        .s_bvalid  (disp_bvalid),
        .s_bready  (disp_bready),
        .s_bresp   (disp_bresp),
        .s_arvalid (disp_arvalid),
        .s_arready (disp_arready),
        .s_araddr  (disp_araddr),
        .s_rvalid  (disp_rvalid),
        .s_rready  (disp_rready),
        .s_rdata   (disp_rdata),
        .s_rresp   (disp_rresp),
        .req_valid (disp_mmio_req_valid),
        .req_ready (disp_mmio_req_ready),
        .req_rw    (disp_mmio_req_rw),
        .req_addr  (disp_mmio_req_addr),
        .req_data  (disp_mmio_req_data),
        .rsp_valid (disp_mmio_rsp_valid),
        .rsp_data  (disp_mmio_rsp_data)
    );

    VX_display #(
        .ADDR_W      (C_M_AXI_MEM_ADDR_WIDTH),
        .WORD_W      (C_M_AXI_MEM_DATA_WIDTH),
        .ADDR_OFFSET (C_M_AXI_MEM_ADDR_WIDTH'(`PLATFORM_MEMORY_OFFSET))
    ) display (
        .clk            (clk),
        .reset          (reset),
        .dcr_req_valid  (disp_req_valid_r),
        .dcr_req_rw     (dcr_req_rw),
        .dcr_req_addr   (dcr_req_addr),
        .dcr_req_data   (dcr_req_data),
        .dcr_rsp_valid  (disp_rsp_valid),
        .dcr_rsp_data   (disp_rsp_data),
        .mmio_req_valid (disp_mmio_req_valid),
        .mmio_req_ready (disp_mmio_req_ready),
        .mmio_req_rw    (disp_mmio_req_rw),
        .mmio_req_addr  (disp_mmio_req_addr),
        .mmio_req_data  (disp_mmio_req_data),
        .mmio_rsp_valid (disp_mmio_rsp_valid),
        .mmio_rsp_data  (disp_mmio_rsp_data),
        .interrupt      (disp_interrupt),
        .timestamp      (cp_cycle),
        .axi_m          (disp_axi),
        .vid_clk        (vid_clk),
        .vid_reset      (vid_reset),
        .vid_rgb        (vid_rgb),
        .vid_de         (vid_de),
        .vid_hsync      (vid_hsync),
        .vid_vsync      (vid_vsync)
    );

    assign m_axi_disp_awvalid = disp_axi.awvalid;
    assign disp_axi.awready   = m_axi_disp_awready;
    assign m_axi_disp_awaddr  = disp_axi.awaddr;
    assign m_axi_disp_awid    = disp_axi.awid;
    assign m_axi_disp_awlen   = disp_axi.awlen;
    assign m_axi_disp_wvalid  = disp_axi.wvalid;
    assign disp_axi.wready    = m_axi_disp_wready;
    assign m_axi_disp_wdata   = disp_axi.wdata;
    assign m_axi_disp_wstrb   = disp_axi.wstrb;
    assign m_axi_disp_wlast   = disp_axi.wlast;
    assign disp_axi.bvalid    = m_axi_disp_bvalid;
    assign m_axi_disp_bready  = disp_axi.bready;
    assign disp_axi.bid       = m_axi_disp_bid;
    assign disp_axi.bresp     = m_axi_disp_bresp;
    assign m_axi_disp_arvalid = disp_axi.arvalid;
    assign disp_axi.arready   = m_axi_disp_arready;
    assign m_axi_disp_araddr  = disp_axi.araddr;
    assign m_axi_disp_arid    = disp_axi.arid;
    assign m_axi_disp_arlen   = disp_axi.arlen;
    assign disp_axi.rvalid    = m_axi_disp_rvalid;
    assign m_axi_disp_rready  = disp_axi.rready;
    assign disp_axi.rdata     = m_axi_disp_rdata;
    assign disp_axi.rlast     = m_axi_disp_rlast;
    assign disp_axi.rid       = m_axi_disp_rid;
    assign disp_axi.rresp     = m_axi_disp_rresp;
    `UNUSED_VAR ({disp_axi.awsize, disp_axi.awburst, disp_axi.arsize, disp_axi.arburst})
`endif

    // Declared here, well before this first use (the implicit-net footgun);
    // computed next to the drain instances below.
    reg mem_idle_all;

    // Busy must cover the memory system, not just the pipelines: Vortex
    // deasserts busy when its warps retire, while stores can still be
    // draining through the cache hierarchy toward HBM. The CP retires the
    // launch on this signal, and a chained download DMA then reads device
    // memory -- reading it before the stores land is the intermittent
    // stale-readback failure. The drain counters already know when the
    // memory ports owe nothing; include them.
    assign cp_gpu_if.busy          = vx_busy || !mem_idle_all;

    // The CP is the sole launch source.
    assign vx_start = cp_gpu_if.start;

    wire [M_AXI_MEM_ADDR_WIDTH-1:0] m_axi_mem_awaddr_u [C_M_AXI_MEM_NUM_BANKS];
    wire [M_AXI_MEM_ADDR_WIDTH-1:0] m_axi_mem_araddr_u [C_M_AXI_MEM_NUM_BANKS];

    // Port i owns the i-th contiguous 1/N of the device address space, which
    // the platform maps to that port's own group of memory channels, so no
    // port reaches across another's. Lines interleave across the ports, so
    // within the group a line sits at its index divided by N: drop the port
    // field from the line address and put the port number on top.
    // Without interleaving the bank adapter already sends each port only its
    // own share. PLATFORM_MEMORY_OFFSET then rebases every port by the same
    // aperture.
    `STATIC_ASSERT(`IS_POW2(C_M_AXI_MEM_NUM_BANKS),
        ("AXI memory port count %0d is not a power of two", C_M_AXI_MEM_NUM_BANKS))
    localparam MEM_PORT_BITS  = `CLOG2(C_M_AXI_MEM_NUM_BANKS);
    localparam MEM_LINE_BITS  = `CLOG2(C_M_AXI_MEM_DATA_WIDTH / 8);
    localparam MEM_GROUP_BITS = M_AXI_MEM_ADDR_WIDTH - MEM_PORT_BITS - MEM_LINE_BITS;

    wire [M_AXI_MEM_ADDR_WIDTH-1:0] m_axi_mem_awaddr_g [C_M_AXI_MEM_NUM_BANKS];
    wire [M_AXI_MEM_ADDR_WIDTH-1:0] m_axi_mem_araddr_g [C_M_AXI_MEM_NUM_BANKS];

    for (genvar i = 0; i < C_M_AXI_MEM_NUM_BANKS; ++i) begin : g_addressing
        if (C_M_AXI_MEM_NUM_BANKS > 1 && `VX_CFG_PLATFORM_MEMORY_INTERLEAVE != 0) begin : g_group
            assign m_axi_mem_awaddr_g[i] = {MEM_PORT_BITS'(i),
                                            m_axi_mem_awaddr_u[i][MEM_LINE_BITS + MEM_PORT_BITS +: MEM_GROUP_BITS],
                                            m_axi_mem_awaddr_u[i][MEM_LINE_BITS-1:0]};
            assign m_axi_mem_araddr_g[i] = {MEM_PORT_BITS'(i),
                                            m_axi_mem_araddr_u[i][MEM_LINE_BITS + MEM_PORT_BITS +: MEM_GROUP_BITS],
                                            m_axi_mem_araddr_u[i][MEM_LINE_BITS-1:0]};
            `UNUSED_VAR (m_axi_mem_awaddr_u[i][MEM_LINE_BITS +: MEM_PORT_BITS])
            `UNUSED_VAR (m_axi_mem_araddr_u[i][MEM_LINE_BITS +: MEM_PORT_BITS])
        end else begin : g_linear
            assign m_axi_mem_awaddr_g[i] = m_axi_mem_awaddr_u[i];
            assign m_axi_mem_araddr_g[i] = m_axi_mem_araddr_u[i];
        end
        assign m_axi_mem_awaddr_a[i] = C_M_AXI_MEM_ADDR_WIDTH'(m_axi_mem_awaddr_g[i]) + C_M_AXI_MEM_ADDR_WIDTH'(`PLATFORM_MEMORY_OFFSET);
        assign m_axi_mem_araddr_a[i] = C_M_AXI_MEM_ADDR_WIDTH'(m_axi_mem_araddr_g[i]) + C_M_AXI_MEM_ADDR_WIDTH'(`PLATFORM_MEMORY_OFFSET);
    end

    // ========================================================================
    // Device memory.
    //
    // With one memory port the CP shares it with Vortex through an AXI
    // arbiter, and its DMA bursts reach the platform as bursts.
    //
    // With more than one, the two meet upstream of the bank adapter instead,
    // so a single bank-select function routes every request whichever master
    // issued it. Merging the CP at one bank's port would confine it to that
    // bank: a line Vortex fetches from bank k would never see the image the
    // host uploaded. The CP's bursts are split into lines on the way, since
    // consecutive lines of a burst belong to different banks.
    // ========================================================================
    `SCOPE_IO_SWITCH (2);

    // Address and write-data requests ahead of the request gates.
    wire pre_awvalid_a [C_M_AXI_MEM_NUM_BANKS];
    wire pre_awready_a [C_M_AXI_MEM_NUM_BANKS];
    wire pre_wvalid_a  [C_M_AXI_MEM_NUM_BANKS];
    wire pre_wready_a  [C_M_AXI_MEM_NUM_BANKS];
    wire pre_arvalid_a [C_M_AXI_MEM_NUM_BANKS];
    wire pre_arready_a [C_M_AXI_MEM_NUM_BANKS];

    if (C_M_AXI_MEM_NUM_BANKS == 1) begin : g_single_port

        // The arbiter carries the source index in the top ID bit, so each
        // master gets the rest of the platform ID.
        localparam ARB_SRC_BITS   = 1;
        localparam SRC_ID_WIDTH   = C_M_AXI_MEM_ID_WIDTH - ARB_SRC_BITS;
        `STATIC_ASSERT(`VX_CP_AXI_TID_WIDTH <= SRC_ID_WIDTH, ("CP device-master ID does not fit the platform ID"))

        // ---- Vortex's AXI port, ahead of the arbiter ----
        wire                              vx_awvalid_a [C_M_AXI_MEM_NUM_BANKS];
        wire                              vx_awready_a [C_M_AXI_MEM_NUM_BANKS];
        wire [M_AXI_MEM_ADDR_WIDTH-1:0]   vx_awaddr_a  [C_M_AXI_MEM_NUM_BANKS];
        wire [SRC_ID_WIDTH-1:0]           vx_awid_a    [C_M_AXI_MEM_NUM_BANKS];
        wire [7:0]                        vx_awlen_a   [C_M_AXI_MEM_NUM_BANKS];

        wire                              vx_wvalid_a  [C_M_AXI_MEM_NUM_BANKS];
        wire                              vx_wready_a  [C_M_AXI_MEM_NUM_BANKS];
        wire [C_M_AXI_MEM_DATA_WIDTH-1:0] vx_wdata_a   [C_M_AXI_MEM_NUM_BANKS];
        wire [C_M_AXI_MEM_DATA_WIDTH/8-1:0] vx_wstrb_a [C_M_AXI_MEM_NUM_BANKS];
        wire                              vx_wlast_a   [C_M_AXI_MEM_NUM_BANKS];

        wire                              vx_bvalid_a  [C_M_AXI_MEM_NUM_BANKS];
        wire                              vx_bready_a  [C_M_AXI_MEM_NUM_BANKS];
        wire [SRC_ID_WIDTH-1:0]           vx_bid_a     [C_M_AXI_MEM_NUM_BANKS];
        wire [1:0]                        vx_bresp_a   [C_M_AXI_MEM_NUM_BANKS];

        wire                              vx_arvalid_a [C_M_AXI_MEM_NUM_BANKS];
        wire                              vx_arready_a [C_M_AXI_MEM_NUM_BANKS];
        wire [M_AXI_MEM_ADDR_WIDTH-1:0]   vx_araddr_a  [C_M_AXI_MEM_NUM_BANKS];
        wire [SRC_ID_WIDTH-1:0]           vx_arid_a    [C_M_AXI_MEM_NUM_BANKS];
        wire [7:0]                        vx_arlen_a   [C_M_AXI_MEM_NUM_BANKS];

        wire                              vx_rvalid_a  [C_M_AXI_MEM_NUM_BANKS];
        wire                              vx_rready_a  [C_M_AXI_MEM_NUM_BANKS];
        wire [C_M_AXI_MEM_DATA_WIDTH-1:0] vx_rdata_a   [C_M_AXI_MEM_NUM_BANKS];
        wire                              vx_rlast_a   [C_M_AXI_MEM_NUM_BANKS];
        wire [SRC_ID_WIDTH-1:0]           vx_rid_a     [C_M_AXI_MEM_NUM_BANKS];
        wire [1:0]                        vx_rresp_a   [C_M_AXI_MEM_NUM_BANKS];

        Vortex_axi #(
            .AXI_DATA_WIDTH (C_M_AXI_MEM_DATA_WIDTH),
            .AXI_ADDR_WIDTH (M_AXI_MEM_ADDR_WIDTH),
            .AXI_TID_WIDTH  (SRC_ID_WIDTH),
            .AXI_NUM_BANKS  (C_M_AXI_MEM_NUM_BANKS)
        ) vortex_axi (
            `SCOPE_IO_BIND  (1)

            .clk			(clk),
            .reset			(vx_reset),

            .m_axi_awvalid	(vx_awvalid_a),
            .m_axi_awready	(vx_awready_a),
            .m_axi_awaddr	(vx_awaddr_a),
            .m_axi_awid		(vx_awid_a),
            .m_axi_awlen    (vx_awlen_a),
            `UNUSED_PIN (m_axi_awsize),
            `UNUSED_PIN (m_axi_awburst),
            `UNUSED_PIN (m_axi_awlock),
            `UNUSED_PIN (m_axi_awcache),
            `UNUSED_PIN (m_axi_awprot),
            `UNUSED_PIN (m_axi_awqos),
            `UNUSED_PIN (m_axi_awregion),

            .m_axi_wvalid	(vx_wvalid_a),
            .m_axi_wready	(vx_wready_a),
            .m_axi_wdata	(vx_wdata_a),
            .m_axi_wstrb	(vx_wstrb_a),
            .m_axi_wlast	(vx_wlast_a),

            .m_axi_bvalid	(vx_bvalid_a),
            .m_axi_bready	(vx_bready_a),
            .m_axi_bid		(vx_bid_a),
            .m_axi_bresp	(vx_bresp_a),

            .m_axi_arvalid	(vx_arvalid_a),
            .m_axi_arready	(vx_arready_a),
            .m_axi_araddr	(vx_araddr_a),
            .m_axi_arid		(vx_arid_a),
            .m_axi_arlen	(vx_arlen_a),
            `UNUSED_PIN (m_axi_arsize),
            `UNUSED_PIN (m_axi_arburst),
            `UNUSED_PIN (m_axi_arlock),
            `UNUSED_PIN (m_axi_arcache),
            `UNUSED_PIN (m_axi_arprot),
            `UNUSED_PIN (m_axi_arqos),
            `UNUSED_PIN (m_axi_arregion),

            .m_axi_rvalid	(vx_rvalid_a),
            .m_axi_rready	(vx_rready_a),
            .m_axi_rdata	(vx_rdata_a),
            .m_axi_rlast	(vx_rlast_a),
            .m_axi_rid    	(vx_rid_a),
            .m_axi_rresp	(vx_rresp_a),

            .dcr_req_valid	(dcr_req_valid),
            .dcr_req_rw		(dcr_req_rw),
            .dcr_req_addr	(dcr_req_addr),
            .dcr_req_data	(dcr_req_data),
            .dcr_rsp_valid	(dcr_rsp_valid),
            .dcr_rsp_data	(dcr_rsp_data),

            .start          (vx_start),
            .busy			(vx_busy)
        );

        // ---- 2:1 arbiter merges Vortex + CP axi_dev ----
        // Zero-extend both sources' IDs to the platform width; the arbiter
        // overwrites the top bit with the source index.
        wire [C_M_AXI_MEM_ID_WIDTH-1:0] vx_awid_padded = C_M_AXI_MEM_ID_WIDTH'(vx_awid_a[0]);
        wire [C_M_AXI_MEM_ID_WIDTH-1:0] vx_arid_padded = C_M_AXI_MEM_ID_WIDTH'(vx_arid_a[0]);
        wire [C_M_AXI_MEM_ID_WIDTH-1:0] cp_awid_padded = C_M_AXI_MEM_ID_WIDTH'(cp_axi_dev.awid);
        wire [C_M_AXI_MEM_ID_WIDTH-1:0] cp_arid_padded = C_M_AXI_MEM_ID_WIDTH'(cp_axi_dev.arid);

        // The CP's device addresses come from the same host-side allocator as the
        // pointers handed to the cores -- Device::global_mem_, based at
        // VX_MEM_USER_BASE_ADDR -- so they are offset-relative already, exactly
        // like vx_awaddr_a[0]. Feed them to the arbiter unchanged and let
        // PLATFORM_MEMORY_OFFSET be applied once, at the bank port, for both
        // masters. Subtracting it here would cancel that re-offset and leave every
        // CP DMA pointed outside the platform's memory aperture.
        wire [M_AXI_MEM_ADDR_WIDTH-1:0] cp_awaddr_dev =
            M_AXI_MEM_ADDR_WIDTH'(cp_axi_dev.awaddr);
        wire [M_AXI_MEM_ADDR_WIDTH-1:0] cp_araddr_dev =
            M_AXI_MEM_ADDR_WIDTH'(cp_axi_dev.araddr);

        // Packed 2-master AXI arbiter: index 0 = Vortex bank-0 (priority via
        // ARBITER="P"), index 1 = CP device master. Input channels are packed
        // {cp, vx}; the arbiter's slave-side outputs land in local packed wires
        // and are split back to the two masters below. Responses are routed by
        // the source bit of their ID, so both masters keep as many transactions
        // in flight as they issue.
        localparam BANK0_STRB_W = C_M_AXI_MEM_DATA_WIDTH/8;

        wire [1:0]                            b0_awready;
        wire [1:0]                            b0_wready;
        wire [1:0]                            b0_bvalid;
        wire [1:0][C_M_AXI_MEM_ID_WIDTH-1:0]  b0_bid;
        wire [1:0][1:0]                       b0_bresp;
        wire [1:0]                            b0_arready;
        wire [1:0]                            b0_rvalid;
        wire [1:0][C_M_AXI_MEM_DATA_WIDTH-1:0] b0_rdata;
        wire [1:0]                            b0_rlast;
        wire [1:0][C_M_AXI_MEM_ID_WIDTH-1:0]  b0_rid;
        wire [1:0][1:0]                       b0_rresp;

        VX_mm_axi_arb #(
            .NUM_INPUTS (2),
            .ADDR_WIDTH (M_AXI_MEM_ADDR_WIDTH),
            .DATA_WIDTH (C_M_AXI_MEM_DATA_WIDTH),
            .ID_WIDTH   (C_M_AXI_MEM_ID_WIDTH),
            .ARBITER    ("P"),          // index 0 (Vortex bank-0) > index 1 (CP)
            .MULTI_OUT  (1),
            .STRB_WIDTH (BANK0_STRB_W)
        ) bank0_arb (
            .clk   (clk),
            .reset (subsys_reset),

            .s_awvalid ({cp_axi_dev.awvalid, vx_awvalid_a[0]}),
            .s_awready (b0_awready),
            .s_awaddr  ({cp_awaddr_dev,   vx_awaddr_a[0]}),
            .s_awid    ({cp_awid_padded,     vx_awid_padded}),
            .s_awlen   ({cp_axi_dev.awlen,   vx_awlen_a[0]}),

            .s_wvalid  ({cp_axi_dev.wvalid,  vx_wvalid_a[0]}),
            .s_wready  (b0_wready),
            .s_wdata   ({cp_axi_dev.wdata,   vx_wdata_a[0]}),
            .s_wstrb   ({cp_axi_dev.wstrb,   vx_wstrb_a[0]}),
            .s_wlast   ({cp_axi_dev.wlast,   vx_wlast_a[0]}),

            .s_bvalid  (b0_bvalid),
            .s_bready  ({cp_axi_dev.bready,  vx_bready_a[0]}),
            .s_bid     (b0_bid),
            .s_bresp   (b0_bresp),

            .s_arvalid ({cp_axi_dev.arvalid, vx_arvalid_a[0]}),
            .s_arready (b0_arready),
            .s_araddr  ({cp_araddr_dev,   vx_araddr_a[0]}),
            .s_arid    ({cp_arid_padded,     vx_arid_padded}),
            .s_arlen   ({cp_axi_dev.arlen,   vx_arlen_a[0]}),

            .s_rvalid  (b0_rvalid),
            .s_rready  ({cp_axi_dev.rready,  vx_rready_a[0]}),
            .s_rdata   (b0_rdata),
            .s_rlast   (b0_rlast),
            .s_rid     (b0_rid),
            .s_rresp   (b0_rresp),

            .m_awvalid  (pre_awvalid_a[0]),       .m_awready (pre_awready_a[0]),
            .m_awaddr   (m_axi_mem_awaddr_u[0]),  .m_awid    (m_axi_mem_awid_a[0]),
            .m_awlen    (m_axi_mem_awlen_a[0]),
            .m_wvalid   (pre_wvalid_a[0]),        .m_wready  (pre_wready_a[0]),
            .m_wdata    (m_axi_mem_wdata_a[0]),   .m_wstrb   (m_axi_mem_wstrb_a[0]),
            .m_wlast    (m_axi_mem_wlast_a[0]),
            .m_bvalid   (m_axi_mem_bvalid_a[0]),  .m_bready  (m_axi_mem_bready_a[0]),
            .m_bid      (m_axi_mem_bid_a[0]),     .m_bresp   (m_axi_mem_bresp_a[0]),
            .m_arvalid  (pre_arvalid_a[0]),       .m_arready (pre_arready_a[0]),
            .m_araddr   (m_axi_mem_araddr_u[0]),  .m_arid    (m_axi_mem_arid_a[0]),
            .m_arlen    (m_axi_mem_arlen_a[0]),
            .m_rvalid   (m_axi_mem_rvalid_a[0]),  .m_rready  (m_axi_mem_rready_a[0]),
            .m_rdata    (m_axi_mem_rdata_a[0]),   .m_rlast   (m_axi_mem_rlast_a[0]),
            .m_rid      (m_axi_mem_rid_a[0]),     .m_rresp   (m_axi_mem_rresp_a[0])
        );

        // ---- Split the arbiter's packed slave-side outputs to the two masters ----
        // index 0 = Vortex bank-0, index 1 = CP device master.
        // Declared before their first assignment below (the implicit-net footgun:
        // a pre-declaration use makes Vivado mint 1-bit nets and keep both).
        wire [C_M_AXI_MEM_ID_WIDTH-1:0] vx_bid_full;
        wire [C_M_AXI_MEM_ID_WIDTH-1:0] vx_rid_full;
        wire [C_M_AXI_MEM_ID_WIDTH-1:0] cp_axi_dev_bid_full;
        wire [C_M_AXI_MEM_ID_WIDTH-1:0] cp_axi_dev_rid_full;
        assign vx_awready_a[0]     = b0_awready[0];
        assign cp_axi_dev.awready  = b0_awready[1];
        assign vx_wready_a[0]      = b0_wready[0];
        assign cp_axi_dev.wready   = b0_wready[1];
        assign vx_bvalid_a[0]      = b0_bvalid[0];
        assign cp_axi_dev.bvalid   = b0_bvalid[1];
        assign vx_bid_full         = b0_bid[0];
        assign cp_axi_dev_bid_full = b0_bid[1];
        assign vx_bresp_a[0]       = b0_bresp[0];
        assign cp_axi_dev.bresp    = b0_bresp[1];
        assign vx_arready_a[0]     = b0_arready[0];
        assign cp_axi_dev.arready  = b0_arready[1];
        assign vx_rvalid_a[0]      = b0_rvalid[0];
        assign cp_axi_dev.rvalid   = b0_rvalid[1];
        assign vx_rdata_a[0]       = b0_rdata[0];
        assign cp_axi_dev.rdata    = b0_rdata[1];
        assign vx_rlast_a[0]       = b0_rlast[0];
        assign cp_axi_dev.rlast    = b0_rlast[1];
        assign vx_rid_full         = b0_rid[0];
        assign cp_axi_dev_rid_full = b0_rid[1];
        assign vx_rresp_a[0]       = b0_rresp[0];
        assign cp_axi_dev.rresp    = b0_rresp[1];

        // Truncate the arbiter's platform-width IDs back to each master's own.
        assign vx_bid_a[0]    = vx_bid_full[SRC_ID_WIDTH-1:0];
        assign vx_rid_a[0]    = vx_rid_full[SRC_ID_WIDTH-1:0];
        assign cp_axi_dev.bid = cp_axi_dev_bid_full[`VX_CP_AXI_TID_WIDTH-1:0];
        assign cp_axi_dev.rid = cp_axi_dev_rid_full[`VX_CP_AXI_TID_WIDTH-1:0];
        `UNUSED_VAR (vx_bid_full)
        `UNUSED_VAR (vx_rid_full)
        `UNUSED_VAR (cp_axi_dev_bid_full)
        `UNUSED_VAR (cp_axi_dev_rid_full)

        // The optional AXI4 sideband signals (size/burst) are unused by the
        // reduced VX_mm_axi_arb view — pin them sink-side so lint stays clean.
        `UNUSED_VAR (cp_axi_dev.awsize)
        `UNUSED_VAR (cp_axi_dev.awburst)
        `UNUSED_VAR (cp_axi_dev.arsize)
        `UNUSED_VAR (cp_axi_dev.arburst)

    end else begin : g_multi_port

        localparam DST_LDATAW = `CLOG2(C_M_AXI_MEM_DATA_WIDTH);
        localparam SRC_LDATAW = `CLOG2(VX_MEM_DATA_WIDTH);
        localparam SUB_LDATAW = DST_LDATAW - SRC_LDATAW;
        localparam VX_MEM_TAG_A_WIDTH  = VX_MEM_TAG_WIDTH + `MAX(SUB_LDATAW, 0);
        localparam VX_MEM_ADDR_A_WIDTH = VX_MEM_ADDR_WIDTH - SUB_LDATAW;

        localparam FAB_NUM_PORTS  = VX_MEM_PORTS + (CP_DMA_LLC ? 0 : 1);
        localparam FAB_CP_PORT    = VX_MEM_PORTS;
        localparam FAB_TAG_WIDTH  = `MAX(VX_MEM_TAG_A_WIDTH, `VX_CP_AXI_TID_WIDTH);
        localparam FAB_DATA_SIZE  = C_M_AXI_MEM_DATA_WIDTH / 8;
        localparam CP_LINE_ADDRW  = 64 - `CLOG2(FAB_DATA_SIZE);

        wire                            vx_mem_req_valid [VX_MEM_PORTS];
        wire                            vx_mem_req_rw [VX_MEM_PORTS];
        wire [VX_MEM_BYTEEN_WIDTH-1:0]  vx_mem_req_byteen [VX_MEM_PORTS];
        wire [VX_MEM_ADDR_WIDTH-1:0]    vx_mem_req_addr [VX_MEM_PORTS];
        wire [VX_MEM_DATA_WIDTH-1:0]    vx_mem_req_data [VX_MEM_PORTS];
        wire [VX_MEM_TAG_WIDTH-1:0]     vx_mem_req_tag [VX_MEM_PORTS];
        wire                            vx_mem_req_ready [VX_MEM_PORTS];

        wire                            vx_mem_rsp_valid [VX_MEM_PORTS];
        wire [VX_MEM_DATA_WIDTH-1:0]    vx_mem_rsp_data [VX_MEM_PORTS];
        wire [VX_MEM_TAG_WIDTH-1:0]     vx_mem_rsp_tag [VX_MEM_PORTS];
        wire                            vx_mem_rsp_ready [VX_MEM_PORTS];

        wire                            cp_llc_req_valid;
        wire                            cp_llc_req_rw;
        wire [CP_MEM_ADDR_WIDTH-1:0]    cp_llc_req_addr;
        wire [CP_MEM_DATA_SIZE*8-1:0]   cp_llc_req_data;
        wire [CP_MEM_DATA_SIZE-1:0]     cp_llc_req_byteen;
        wire [CP_MEM_TAG_WIDTH-1:0]     cp_llc_req_tag;
        wire                            cp_llc_req_ready;
        wire                            cp_llc_rsp_valid;
        wire [CP_MEM_DATA_SIZE*8-1:0]   cp_llc_rsp_data;
        wire [CP_MEM_TAG_WIDTH-1:0]     cp_llc_rsp_tag;
        wire                            cp_llc_rsp_ready;

        Vortex vortex (
            `SCOPE_IO_BIND  (1)

            .clk            (clk),
            .reset          (vx_reset),

            .mem_req_valid  (vx_mem_req_valid),
            .mem_req_rw     (vx_mem_req_rw),
            .mem_req_byteen (vx_mem_req_byteen),
            .mem_req_addr   (vx_mem_req_addr),
            .mem_req_data   (vx_mem_req_data),
            .mem_req_tag    (vx_mem_req_tag),
            .mem_req_ready  (vx_mem_req_ready),

            .mem_rsp_valid  (vx_mem_rsp_valid),
            .mem_rsp_data   (vx_mem_rsp_data),
            .mem_rsp_tag    (vx_mem_rsp_tag),
            .mem_rsp_ready  (vx_mem_rsp_ready),

            .dcr_req_valid  (dcr_req_valid),
            .dcr_req_rw     (dcr_req_rw),
            .dcr_req_addr   (dcr_req_addr),
            .dcr_req_data   (dcr_req_data),

            .dcr_rsp_valid  (dcr_rsp_valid),
            .dcr_rsp_data   (dcr_rsp_data),

            .cp_mem_req_valid   (cp_llc_req_valid),
            .cp_mem_req_rw      (cp_llc_req_rw),
            .cp_mem_req_noalloc (1'b0),
            .cp_mem_req_addr    (cp_llc_req_addr),
            .cp_mem_req_data    (cp_llc_req_data),
            .cp_mem_req_byteen  (cp_llc_req_byteen),
            .cp_mem_req_tag     (cp_llc_req_tag),
            .cp_mem_req_ready   (cp_llc_req_ready),
            .cp_mem_rsp_valid   (cp_llc_rsp_valid),
            .cp_mem_rsp_data    (cp_llc_rsp_data),
            .cp_mem_rsp_tag     (cp_llc_rsp_tag),
            .cp_mem_rsp_ready   (cp_llc_rsp_ready),

            .start          (vx_start),
            .busy           (vx_busy)
        );

        wire                            fab_req_valid [FAB_NUM_PORTS];
        wire                            fab_req_rw [FAB_NUM_PORTS];
        wire [FAB_DATA_SIZE-1:0]        fab_req_byteen [FAB_NUM_PORTS];
        wire [VX_MEM_ADDR_A_WIDTH-1:0]  fab_req_addr [FAB_NUM_PORTS];
        wire [C_M_AXI_MEM_DATA_WIDTH-1:0] fab_req_data [FAB_NUM_PORTS];
        wire [FAB_TAG_WIDTH-1:0]        fab_req_tag [FAB_NUM_PORTS];
        wire                            fab_req_ready [FAB_NUM_PORTS];

        wire                            fab_rsp_valid [FAB_NUM_PORTS];
        wire [C_M_AXI_MEM_DATA_WIDTH-1:0] fab_rsp_data [FAB_NUM_PORTS];
        wire [FAB_TAG_WIDTH-1:0]        fab_rsp_tag [FAB_NUM_PORTS];
        wire                            fab_rsp_ready [FAB_NUM_PORTS];

        // The GPU and the bank adapter can sit in different SLRs: both
        // directions leave this adapter fully registered, data included.
        for (genvar i = 0; i < VX_MEM_PORTS; ++i) begin : g_vx_mem_adapter
            VX_mem_data_adapter #(
                .SRC_DATA_WIDTH (VX_MEM_DATA_WIDTH),
                .DST_DATA_WIDTH (C_M_AXI_MEM_DATA_WIDTH),
                .SRC_ADDR_WIDTH (VX_MEM_ADDR_WIDTH),
                .DST_ADDR_WIDTH (VX_MEM_ADDR_A_WIDTH),
                .SRC_TAG_WIDTH  (VX_MEM_TAG_WIDTH),
                .DST_TAG_WIDTH  (FAB_TAG_WIDTH),
                .REQ_OUT_BUF    (3),
                .RSP_OUT_BUF    (3)
            ) mem_data_adapter (
                .clk                (clk),
                .reset              (vx_reset),

                .mem_req_valid_in   (vx_mem_req_valid[i]),
                .mem_req_addr_in    (vx_mem_req_addr[i]),
                .mem_req_rw_in      (vx_mem_req_rw[i]),
                .mem_req_byteen_in  (vx_mem_req_byteen[i]),
                .mem_req_data_in    (vx_mem_req_data[i]),
                .mem_req_tag_in     (vx_mem_req_tag[i]),
                .mem_req_ready_in   (vx_mem_req_ready[i]),

                .mem_rsp_valid_in   (vx_mem_rsp_valid[i]),
                .mem_rsp_data_in    (vx_mem_rsp_data[i]),
                .mem_rsp_tag_in     (vx_mem_rsp_tag[i]),
                .mem_rsp_ready_in   (vx_mem_rsp_ready[i]),

                .mem_req_valid_out  (fab_req_valid[i]),
                .mem_req_addr_out   (fab_req_addr[i]),
                .mem_req_rw_out     (fab_req_rw[i]),
                .mem_req_byteen_out (fab_req_byteen[i]),
                .mem_req_data_out   (fab_req_data[i]),
                .mem_req_tag_out    (fab_req_tag[i]),
                .mem_req_ready_out  (fab_req_ready[i]),

                .mem_rsp_valid_out  (fab_rsp_valid[i]),
                .mem_rsp_data_out   (fab_rsp_data[i]),
                .mem_rsp_tag_out    (fab_rsp_tag[i]),
                .mem_rsp_ready_out  (fab_rsp_ready[i])
            );
        end

        // The CP's device addresses come from the same host-side allocator as the
        // pointers handed to the cores -- Device::global_mem_, based at
        // VX_MEM_USER_BASE_ADDR -- so they are offset-relative already, exactly
        // like Vortex's own. They enter the fabric (or the last-level cache)
        // unchanged and PLATFORM_MEMORY_OFFSET is applied once, at the bank
        // port, for both masters.
        wire                              cp_mem_req_valid;
        wire                              cp_mem_req_rw;
        wire [CP_LINE_ADDRW-1:0]          cp_mem_req_addr;
        wire [C_M_AXI_MEM_DATA_WIDTH-1:0] cp_mem_req_data;
        wire [FAB_DATA_SIZE-1:0]          cp_mem_req_byteen;
        wire [`VX_CP_AXI_TID_WIDTH-1:0]   cp_mem_req_tag;
        wire                              cp_mem_req_ready;
        wire                              cp_mem_rsp_valid;
        wire [C_M_AXI_MEM_DATA_WIDTH-1:0] cp_mem_rsp_data;
        wire [`VX_CP_AXI_TID_WIDTH-1:0]   cp_mem_rsp_tag;
        wire                              cp_mem_rsp_ready;

        VX_membus_from_axi #(
            .ADDR_W (64),
            .DATA_W (C_M_AXI_MEM_DATA_WIDTH),
            .ID_W   (`VX_CP_AXI_TID_WIDTH)
        ) cp_dev_bridge (
            .clk            (clk),
            .reset          (subsys_reset),
            .axi_s          (cp_axi_dev),
            .mem_req_valid  (cp_mem_req_valid),
            .mem_req_rw     (cp_mem_req_rw),
            .mem_req_addr   (cp_mem_req_addr),
            .mem_req_data   (cp_mem_req_data),
            .mem_req_byteen (cp_mem_req_byteen),
            .mem_req_tag    (cp_mem_req_tag),
            .mem_req_ready  (cp_mem_req_ready),
            .mem_rsp_valid  (cp_mem_rsp_valid),
            .mem_rsp_data   (cp_mem_rsp_data),
            .mem_rsp_tag    (cp_mem_rsp_tag),
            .mem_rsp_ready  (cp_mem_rsp_ready)
        );

        if (CP_DMA_LLC != 0) begin : g_cp_llc
            `STATIC_ASSERT(CP_MEM_DATA_SIZE == FAB_DATA_SIZE, ("CP DMA beat must match the last-level cache word"))
            `STATIC_ASSERT(CP_MEM_TAG_WIDTH >= `VX_CP_AXI_TID_WIDTH, ("CP DMA id does not fit the last-level cache slot tag"))
            // The bridge's request valid is combinational; register the
            // request before it enters the last-level cache's slot.
            VX_elastic_buffer #(
                .DATAW   (1 + CP_MEM_ADDR_WIDTH + CP_MEM_DATA_SIZE * 9 + CP_MEM_TAG_WIDTH),
                .SIZE    (`TO_OUT_BUF_SIZE(3)),
                .OUT_REG (`TO_OUT_BUF_REG(3))
            ) cp_llc_req_buf (
                .clk       (clk),
                .reset     (subsys_reset),
                .valid_in  (cp_mem_req_valid),
                .ready_in  (cp_mem_req_ready),
                .data_in   ({cp_mem_req_rw, cp_mem_req_addr[CP_MEM_ADDR_WIDTH-1:0], cp_mem_req_data,
                             cp_mem_req_byteen, CP_MEM_TAG_WIDTH'(cp_mem_req_tag)}),
                .data_out  ({cp_llc_req_rw, cp_llc_req_addr, cp_llc_req_data, cp_llc_req_byteen, cp_llc_req_tag}),
                .valid_out (cp_llc_req_valid),
                .ready_out (cp_llc_req_ready)
            );
            assign cp_mem_rsp_valid  = cp_llc_rsp_valid;
            assign cp_mem_rsp_data   = cp_llc_rsp_data;
            assign cp_mem_rsp_tag    = cp_llc_rsp_tag[`VX_CP_AXI_TID_WIDTH-1:0];
            assign cp_llc_rsp_ready  = cp_mem_rsp_ready;
            `UNUSED_VAR (cp_mem_req_addr[CP_LINE_ADDRW-1:CP_MEM_ADDR_WIDTH])
            `UNUSED_VAR (cp_llc_rsp_tag)
        end else begin : g_cp_fabric
            assign fab_req_valid[FAB_CP_PORT]  = cp_mem_req_valid;
            assign fab_req_rw[FAB_CP_PORT]     = cp_mem_req_rw;
            assign fab_req_addr[FAB_CP_PORT]   = cp_mem_req_addr[VX_MEM_ADDR_A_WIDTH-1:0];
            assign fab_req_data[FAB_CP_PORT]   = cp_mem_req_data;
            assign fab_req_byteen[FAB_CP_PORT] = cp_mem_req_byteen;
            assign fab_req_tag[FAB_CP_PORT]    = FAB_TAG_WIDTH'(cp_mem_req_tag);
            assign cp_mem_req_ready            = fab_req_ready[FAB_CP_PORT];
            assign cp_mem_rsp_valid            = fab_rsp_valid[FAB_CP_PORT];
            assign cp_mem_rsp_data             = fab_rsp_data[FAB_CP_PORT];
            assign cp_mem_rsp_tag              = fab_rsp_tag[FAB_CP_PORT][`VX_CP_AXI_TID_WIDTH-1:0];
            assign fab_rsp_ready[FAB_CP_PORT]  = cp_mem_rsp_ready;
            `UNUSED_VAR (cp_mem_req_addr[CP_LINE_ADDRW-1:VX_MEM_ADDR_A_WIDTH])
            `UNUSED_VAR (fab_rsp_tag[FAB_CP_PORT])

            assign cp_llc_req_valid  = 1'b0;
            assign cp_llc_req_rw     = 1'b0;
            assign cp_llc_req_addr   = '0;
            assign cp_llc_req_data   = '0;
            assign cp_llc_req_byteen = '0;
            assign cp_llc_req_tag    = '0;
            assign cp_llc_rsp_ready  = 1'b1;
            `UNUSED_VAR ({cp_llc_req_ready, cp_llc_rsp_valid, cp_llc_rsp_data, cp_llc_rsp_tag})
        end

        // The optional AXI4 sideband signals (size/burst) are unused by the
        // bridge's reduced view — pin them sink-side so lint stays clean.
        `UNUSED_VAR (cp_axi_dev.awsize)
        `UNUSED_VAR (cp_axi_dev.awburst)
        `UNUSED_VAR (cp_axi_dev.arsize)
        `UNUSED_VAR (cp_axi_dev.arburst)


        VX_mem_to_axi #(
            .DATA_WIDTH     (C_M_AXI_MEM_DATA_WIDTH),
            .ADDR_WIDTH_IN  (VX_MEM_ADDR_A_WIDTH),
            .ADDR_WIDTH_OUT (M_AXI_MEM_ADDR_WIDTH),
            .TAG_WIDTH_IN   (FAB_TAG_WIDTH),
            .TAG_WIDTH_OUT  (C_M_AXI_MEM_ID_WIDTH),
            .NUM_PORTS_IN   (FAB_NUM_PORTS),
            .NUM_BANKS_OUT  (C_M_AXI_MEM_NUM_BANKS),
            .INTERLEAVE     (`VX_CFG_PLATFORM_MEMORY_INTERLEAVE),
            .REQ_OUT_BUF    ((VX_MEM_PORTS > 1) ? 2 : 0),
            .RSP_OUT_BUF    ((VX_MEM_PORTS > 1 || C_M_AXI_MEM_NUM_BANKS > 1) ? 2 : 0)
        ) bank_adapter (
            .clk            (clk),
            .reset          (subsys_reset),

            .mem_req_valid  (fab_req_valid),
            .mem_req_rw     (fab_req_rw),
            .mem_req_byteen (fab_req_byteen),
            .mem_req_addr   (fab_req_addr),
            .mem_req_data   (fab_req_data),
            .mem_req_tag    (fab_req_tag),
            .mem_req_ready  (fab_req_ready),

            .mem_rsp_valid  (fab_rsp_valid),
            .mem_rsp_data   (fab_rsp_data),
            .mem_rsp_tag    (fab_rsp_tag),
            .mem_rsp_ready  (fab_rsp_ready),

            .m_axi_awvalid  (pre_awvalid_a),
            .m_axi_awready  (pre_awready_a),
            .m_axi_awaddr   (m_axi_mem_awaddr_u),
            .m_axi_awid     (m_axi_mem_awid_a),
            .m_axi_awlen    (m_axi_mem_awlen_a),
            `UNUSED_PIN (m_axi_awsize),
            `UNUSED_PIN (m_axi_awburst),
            `UNUSED_PIN (m_axi_awlock),
            `UNUSED_PIN (m_axi_awcache),
            `UNUSED_PIN (m_axi_awprot),
            `UNUSED_PIN (m_axi_awqos),
            `UNUSED_PIN (m_axi_awregion),

            .m_axi_wvalid   (pre_wvalid_a),
            .m_axi_wready   (pre_wready_a),
            .m_axi_wdata    (m_axi_mem_wdata_a),
            .m_axi_wstrb    (m_axi_mem_wstrb_a),
            .m_axi_wlast    (m_axi_mem_wlast_a),

            .m_axi_bvalid   (m_axi_mem_bvalid_a),
            .m_axi_bready   (m_axi_mem_bready_a),
            .m_axi_bid      (m_axi_mem_bid_a),
            .m_axi_bresp    (m_axi_mem_bresp_a),

            .m_axi_arvalid  (pre_arvalid_a),
            .m_axi_arready  (pre_arready_a),
            .m_axi_araddr   (m_axi_mem_araddr_u),
            .m_axi_arid     (m_axi_mem_arid_a),
            .m_axi_arlen    (m_axi_mem_arlen_a),
            `UNUSED_PIN (m_axi_arsize),
            `UNUSED_PIN (m_axi_arburst),
            `UNUSED_PIN (m_axi_arlock),
            `UNUSED_PIN (m_axi_arcache),
            `UNUSED_PIN (m_axi_arprot),
            `UNUSED_PIN (m_axi_arqos),
            `UNUSED_PIN (m_axi_arregion),

            .m_axi_rvalid   (m_axi_mem_rvalid_a),
            .m_axi_rready   (m_axi_mem_rready_a),
            .m_axi_rdata    (m_axi_mem_rdata_a),
            .m_axi_rlast    (m_axi_mem_rlast_a),
            .m_axi_rid      (m_axi_mem_rid_a),
            .m_axi_rresp    (m_axi_mem_rresp_a)
        );

    end

    // ========================================================================
    // Request gate + drain tracking.
    //
    // Everything upstream drives pre_* instead of the bank port directly. The
    // gates below withhold new reads and writes while the reset sequencer is
    // quiescing, so the outstanding counts can reach zero in bounded time.
    // A write already begun on either channel completes on both, and B and R
    // are never gated: a transaction the interconnect has seen must finish.
    // ========================================================================
    wire mem_idle_a [C_M_AXI_MEM_NUM_BANKS];

    for (genvar i = 0; i < C_M_AXI_MEM_NUM_BANKS; ++i) begin : g_axi_gate
        VX_afu_wr_gate mem_wr_gate (
            .clk         (clk),
            .reset       (reset),
            .stop_req    (rst_stop_req),
            .in_awvalid  (pre_awvalid_a[i]),
            .in_awready  (pre_awready_a[i]),
            .out_awvalid (m_axi_mem_awvalid_a[i]),
            .out_awready (m_axi_mem_awready_a[i]),
            .in_wvalid   (pre_wvalid_a[i]),
            .in_wlast    (m_axi_mem_wlast_a[i]),
            .in_wready   (pre_wready_a[i]),
            .out_wvalid  (m_axi_mem_wvalid_a[i]),
            .out_wready  (m_axi_mem_wready_a[i])
        );

        VX_afu_req_gate mem_ar_gate (
            .clk       (clk),
            .reset     (reset),
            .stop_req  (rst_stop_req),
            .in_valid  (pre_arvalid_a[i]),
            .in_ready  (pre_arready_a[i]),
            .out_valid (m_axi_mem_arvalid_a[i]),
            .out_ready (m_axi_mem_arready_a[i])
        );

        // A memory port carries every miss the last-level caches hold in
        // flight, so its counters are sized well past any MSHR total.
        VX_afu_axi_drain #(
            .COUNT_WIDTH  (16)
        ) mem_drain (
            .clk          (clk),
            .reset        (reset),
            .aw_fire      (m_axi_mem_awvalid_a[i] && m_axi_mem_awready_a[i]),
            .w_fire       (m_axi_mem_wvalid_a[i] && m_axi_mem_wready_a[i]),
            .w_fire_last  (m_axi_mem_wvalid_a[i] && m_axi_mem_wready_a[i]
                                                 && m_axi_mem_wlast_a[i]),
            .b_fire       (m_axi_mem_bvalid_a[i] && m_axi_mem_bready_a[i]),
            .ar_fire      (m_axi_mem_arvalid_a[i] && m_axi_mem_arready_a[i]),
            .r_fire_last  (m_axi_mem_rvalid_a[i] && m_axi_mem_rready_a[i]
                                                 && m_axi_mem_rlast_a[i]),
            .idle         (mem_idle_a[i]),
            `UNUSED_PIN (dbg_aw_count),
            `UNUSED_PIN (dbg_w_count),
            `UNUSED_PIN (dbg_b_count),
            `UNUSED_PIN (dbg_ar_count),
            `UNUSED_PIN (dbg_r_count)
        );
    end

    wire host_idle;

    VX_afu_axi_drain host_drain (
        .clk          (clk),
        .reset        (reset),
        .aw_fire      (m_axi_host_awvalid && m_axi_host_awready),
        .w_fire       (m_axi_host_wvalid && m_axi_host_wready),
        .w_fire_last  (m_axi_host_wvalid && m_axi_host_wready && m_axi_host_wlast),
        .b_fire       (m_axi_host_bvalid && m_axi_host_bready),
        .ar_fire      (m_axi_host_arvalid && m_axi_host_arready),
        .r_fire_last  (m_axi_host_rvalid && m_axi_host_rready && m_axi_host_rlast),
        .idle         (host_idle),
        .dbg_aw_count (dbg_host_aw_count),
        .dbg_w_count  (dbg_host_w_count),
        .dbg_b_count  (dbg_host_b_count),
        .dbg_ar_count (dbg_host_ar_count),
        .dbg_r_count  (dbg_host_r_count)
    );

    // masters_idle gates the reset assertion, so it must cover every master.
    always @(*) begin
        mem_idle_all = 1'b1;
        for (int b = 0; b < C_M_AXI_MEM_NUM_BANKS; ++b) begin
            if (!mem_idle_a[b]) begin
                mem_idle_all = 1'b0;
            end
        end
    end
    assign masters_idle = mem_idle_all && host_idle;

    // We only use addr[12:0] of the AXI-Lite address space; bits 15:13 are
    // always 0 from the kernel.xml-advertised slave size but Verilator
    // still flags them — pin to UNUSED.
    `UNUSED_VAR (s_axi_ctrl_awaddr[15:13])
    `UNUSED_VAR (s_axi_ctrl_araddr[15:13])

    // SCOPE //////////////////////////////////////////////////////////////////////

`ifdef SCOPE
`ifdef DBG_SCOPE_AFU
    wire m_axi_mem_awfire_0 = m_axi_mem_awvalid_a[0] & m_axi_mem_awready_a[0];
    wire m_axi_mem_arfire_0 = m_axi_mem_arvalid_a[0] & m_axi_mem_arready_a[0];
    wire m_axi_mem_wfire_0  = m_axi_mem_wvalid_a[0]  & m_axi_mem_wready_a[0];
    wire m_axi_mem_bfire_0  = m_axi_mem_bvalid_a[0]  & m_axi_mem_bready_a[0];
    wire reset_negedge;
    `NEG_EDGE (reset_negedge, reset);
    `SCOPE_TAP (0, 0, {
            vx_start,
            interrupt,
            vx_reset,
            vx_busy,
            m_axi_mem_awvalid_a[0],
            m_axi_mem_awready_a[0],
            m_axi_mem_wvalid_a[0],
            m_axi_mem_wready_a[0],
            m_axi_mem_bvalid_a[0],
            m_axi_mem_bready_a[0],
            m_axi_mem_arvalid_a[0],
            m_axi_mem_arready_a[0],
            m_axi_mem_rvalid_a[0],
            m_axi_mem_rready_a[0]
        }, {
            dcr_req_valid,
            m_axi_mem_awfire_0,
            m_axi_mem_arfire_0,
            m_axi_mem_wfire_0,
            m_axi_mem_bfire_0
        }, {
            dcr_req_addr,
            dcr_req_data,
            m_axi_mem_awaddr_u[0],
            m_axi_mem_awid_a[0],
            m_axi_mem_bid_a[0],
            m_axi_mem_araddr_u[0],
            m_axi_mem_arid_a[0],
            m_axi_mem_rid_a[0]
        },
        reset_negedge, 1'b0, 4096
    );
`else
    `SCOPE_IO_UNUSED(0)
`endif
`endif

`ifdef CHIPSCOPE
`ifdef DBG_SCOPE_AFU
    ila_afu ila_afu_inst (
        .clk (clk),
        .probe0 ({
            vx_start,
            interrupt
        }),
        .probe1 ({
            vx_busy,
            vx_reset,
            dcr_req_valid,
            dcr_req_addr,
            dcr_req_data
        })
    );
`endif
`endif

`ifdef SIMULATION
`ifndef VERILATOR
    // disable assertions until full reset
    reg [`CLOG2(`VX_CFG_RESET_DELAY+1)-1:0] assert_delay_ctr;
    reg assert_enabled;
    wire assert_turn_off = (reset || vx_reset) && assert_enabled;
    wire assert_turn_on  = ~(reset || vx_reset) && ~assert_enabled
                        && (assert_delay_ctr == (`VX_CFG_RESET_DELAY-1));
    always @(posedge clk) begin
        if (reset || vx_reset) begin
            assert_delay_ctr <= '0;
            assert_enabled   <= 0;
        end else begin
            if (~assert_enabled) begin
                if (assert_turn_on) begin
                    assert_enabled <= 1;
                end else begin
                    assert_delay_ctr <= assert_delay_ctr + 1;
                end
            end
        end
    end
    if (C_M_AXI_MEM_NUM_BANKS == 1) begin : g_assert_single_port
        initial begin
            $assertoff(0, g_single_port.vortex_axi);
        end
        always @(posedge clk) begin
            if (assert_turn_off) begin
                $assertoff(0, g_single_port.vortex_axi);
            end
            if (assert_turn_on) begin
                $asserton(0, g_single_port.vortex_axi);
            end
        end
    end else begin : g_assert_multi_port
        initial begin
            $assertoff(0, g_multi_port.vortex);
        end
        always @(posedge clk) begin
            if (assert_turn_off) begin
                $assertoff(0, g_multi_port.vortex);
            end
            if (assert_turn_on) begin
                $asserton(0, g_multi_port.vortex);
            end
        end
    end
`endif
`endif

`ifdef DBG_TRACE_AFU
    always @(posedge clk) begin
        for (integer i = 0; i < C_M_AXI_MEM_NUM_BANKS; ++i) begin
            if (m_axi_mem_awvalid_a[i] && m_axi_mem_awready_a[i]) begin
                `TRACE(2, ("%t: AXI Wr Req [%0d]: addr=0x%0h, id=0x%0h\n", $time, i, m_axi_mem_awaddr_a[i], m_axi_mem_awid_a[i]))
            end
            if (m_axi_mem_wvalid_a[i] && m_axi_mem_wready_a[i]) begin
                `TRACE(2, ("%t: AXI Wr Req [%0d]: strb=0x%h, data=0x%h\n", $time, i, m_axi_mem_wstrb_a[i], m_axi_mem_wdata_a[i]))
            end
            if (m_axi_mem_bvalid_a[i] && m_axi_mem_bready_a[i]) begin
                `TRACE(2, ("%t: AXI Wr Rsp [%0d]: id=0x%0h\n", $time, i, m_axi_mem_bid_a[i]))
            end
            if (m_axi_mem_arvalid_a[i] && m_axi_mem_arready_a[i]) begin
                `TRACE(2, ("%t: AXI Rd Req [%0d]: addr=0x%0h, id=0x%0h\n", $time, i, m_axi_mem_araddr_a[i], m_axi_mem_arid_a[i]))
            end
            if (m_axi_mem_rvalid_a[i] && m_axi_mem_rready_a[i]) begin
                `TRACE(2, ("%t: AXI Rd Rsp [%0d]: data=0x%h, id=0x%0h\n", $time, i, m_axi_mem_rdata_a[i], m_axi_mem_rid_a[i]))
            end
        end
    end
`endif

endmodule
