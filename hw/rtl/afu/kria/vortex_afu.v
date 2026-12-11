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

// AXI memory attributes of a PS slave port, which the AFU's masters hold
// constant: AxCACHE (Arm memory type) and AxPROT (non-secure data).
`define KRIA_AXI_ATTR(p) \
    output wire [3:0] p``_awcache, \
    output wire [3:0] p``_arcache, \
    output wire [2:0] p``_awprot, \
    output wire [2:0] p``_arprot

`define KRIA_AXI_MEM_ATTR(i) `KRIA_AXI_ATTR(m_axi_mem_``i)

`define KRIA_AXI_MEM_ATTR_TIE(i) \
    assign m_axi_mem_``i``_awcache = AXCACHE_DEVICE; \
    assign m_axi_mem_``i``_arcache = AXCACHE_DEVICE; \
    assign m_axi_mem_``i``_awprot  = AXPROT_NONSECURE; \
    assign m_axi_mem_``i``_arprot  = AXPROT_NONSECURE

// Kria (Zynq UltraScale+ SoC) AFU top. Every master is a PS slave port:
// m_axi_mem_<i> and m_axi_disp to HP ports, m_axi_host to the coherent HPC
// port, s_axi_ctrl from HPM0. With VX_CFG_DISPLAY_ENABLE, the display engine's
// scanout master m_axi_disp and its video output, which feeds the PS
// DisplayPort controller's live input on its pixel clock vid_clk; without it,
// a compute-only AFU with neither.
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
    `MP_REPEAT (`AFU_MEM_PORTS, KRIA_AXI_MEM_ATTR, MP_COMMA),

    // AXI4 host-memory master interface (CP command ring + host side of DMA)
    `GEN_AXI_HOST,
    `KRIA_AXI_ATTR(m_axi_host),

`ifdef VX_CFG_DISPLAY_ENABLE
    // Display engine scanout master
    `GEN_AXI_DISP,
    `KRIA_AXI_ATTR(m_axi_disp),
`endif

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
    // Video to the DisplayPort live input: three 12-bit components, R in the
    // top bits, each carrying its 8-bit value in its upper bits.
    input  wire                                 vid_clk,
    input  wire                                 vid_rst_n,
    output wire [35:0]                          vid_pixel,
    output wire                                 vid_hsync,
    output wire                                 vid_vsync,
    output wire                                 vid_de,

    // The display's pending vblank (a level)
    output wire                                 disp_interrupt,
`endif

    // CP completions (a held pulse)
    output wire                                 interrupt
);

    // Each reset is registered once in its own domain, asserted from
    // configuration until the first edge.
    reg reset_r;

    initial begin
        reset_r = 1'b1;
    end

    always @(posedge ap_clk) begin
        reset_r <= ~ap_rst_n;
    end

`ifdef VX_CFG_DISPLAY_ENABLE
    reg vid_reset_r;

    initial begin
        vid_reset_r = 1'b1;
    end

    always @(posedge vid_clk) begin
        vid_reset_r <= ~vid_rst_n;
    end
`endif

    // Device memory and scanout are normal non-cacheable memory, on ports the
    // CPU caches do not snoop. Host memory (the CP ring, completion and DMA
    // staging) is write-back cacheable on the I/O-coherent HPC port, so the
    // CPU's cached view and the CP's agree without cache maintenance.
    localparam [3:0] AXCACHE_DEVICE   = 4'b0011;
    localparam [3:0] AXCACHE_COHERENT = 4'b1111;
    localparam [2:0] AXPROT_NONSECURE = 3'b010;

    `MP_REPEAT (`AFU_MEM_PORTS, KRIA_AXI_MEM_ATTR_TIE, MP_SEMI);

    assign m_axi_host_awcache = AXCACHE_COHERENT;
    assign m_axi_host_arcache = AXCACHE_COHERENT;
    assign m_axi_host_awprot  = AXPROT_NONSECURE;
    assign m_axi_host_arprot  = AXPROT_NONSECURE;
`ifdef VX_CFG_DISPLAY_ENABLE
    assign m_axi_disp_awcache = AXCACHE_DEVICE;
    assign m_axi_disp_arcache = AXCACHE_DEVICE;
    assign m_axi_disp_awprot  = AXPROT_NONSECURE;
    assign m_axi_disp_arprot  = AXPROT_NONSECURE;

    wire [23:0] vid_rgb;
`endif
    wire        afu_interrupt;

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
    `ifdef VX_CFG_DISPLAY_ENABLE
        `AXI_DISP_ARGS,
    `endif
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

    `ifdef VX_CFG_DISPLAY_ENABLE
        .vid_clk            (vid_clk),
        .vid_reset          (vid_reset_r),
        .vid_rgb            (vid_rgb),
        .vid_de             (vid_de),
        .vid_hsync          (vid_hsync),
        .vid_vsync          (vid_vsync),
        .disp_interrupt     (disp_interrupt),
    `endif

        .interrupt          (afu_interrupt)
    );

    // The AFU pulses its interrupt for one cycle per retired command; the GIC
    // takes PL interrupts as edges sampled on its own clock, so the pulse is
    // held long enough to be seen. Retirements within the window coalesce.
    localparam IRQ_HOLD_CYCLES = 32;
    localparam IRQ_HOLD_W      = `CLOG2(IRQ_HOLD_CYCLES+1);
    localparam [IRQ_HOLD_W-1:0] IRQ_HOLD_IDLE = 0;
    localparam [IRQ_HOLD_W-1:0] IRQ_HOLD_FULL = IRQ_HOLD_CYCLES;
    reg [IRQ_HOLD_W-1:0] irq_hold_r;

    always @(posedge ap_clk) begin
        if (reset_r) begin
            irq_hold_r <= IRQ_HOLD_IDLE;
        end else if (afu_interrupt) begin
            irq_hold_r <= IRQ_HOLD_FULL;
        end else if (irq_hold_r != IRQ_HOLD_IDLE) begin
            irq_hold_r <= irq_hold_r - 1'b1;
        end
    end

    assign interrupt = (irq_hold_r != IRQ_HOLD_IDLE);

`ifdef VX_CFG_DISPLAY_ENABLE
    assign vid_pixel = {vid_rgb[23:16], 4'b0, vid_rgb[15:8], 4'b0, vid_rgb[7:0], 4'b0};
`endif

endmodule
