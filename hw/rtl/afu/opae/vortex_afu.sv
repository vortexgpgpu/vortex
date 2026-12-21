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
`include "vortex_afu.vh"

`ifndef NOPAE
`include "afu_json_info.vh"
`else
`include "vortex_opae.vh"
`endif

// ============================================================================
// OPAE AFU: Vortex_gpu on CCI-P and the Avalon local memory.
//
//   * MMIO: host bytes 0x0000..0x0FFF hold the AFU Device Feature Header
//     OPAE requires; host bytes 0x10000..0x1FFFF are Vortex_gpu's AXI-Lite
//     control map (VX_WINDOW: AFU control and SCOPE at 0x10000, the Command
//     Processor at 0x11000, the display engine at 0x12000). Each MMIO access
//     in the window is one 32-bit AXI-Lite transaction; a 64-bit MMIO write
//     carries its register's value in the low half.
//   * Device memory: Vortex_gpu's AXI4 memory masters (the Command
//     Processor's DMA bursts included), and with VX_CFG_DISPLAY_ENABLE its
//     scanout master, share the local-memory banks through VX_mem_to_avs;
//     VX_mem_from_axi turns each master's transactions into line requests.
//   * Host memory: Vortex_gpu's m_axi_host (the CP's command ring and the
//     host side of its DMA) reaches host memory over CCI-P, c0 reads and c1
//     writes, one cache line at a time.
//   * The display engine's video clock is the AFU clock and its video output
//     goes nowhere: the card has no video output. Its registers and scanout
//     still run, so software sees the same device as on every platform.
//   * CCI-P has no interrupt line here: the CP's and the display's stay
//     unconnected, and the runtime polls.
// ============================================================================

module vortex_afu import ccip_if_pkg::*; import local_mem_cfg_pkg::*; import VX_gpu_pkg::*; #(
    parameter NUM_LOCAL_MEM_BANKS = 2
) (
    // global signals
    input wire clk,
    input wire reset,

    // IF signals between CCI and AFU
    input   t_if_ccip_Rx  cp2af_sRxPort,
    output  t_if_ccip_Tx  af2cp_sTxPort,

    // Avalon signals for local memory access
    output  t_local_mem_data      avs_writedata [NUM_LOCAL_MEM_BANKS],
    input   t_local_mem_data      avs_readdata [NUM_LOCAL_MEM_BANKS],
    output  t_local_mem_addr      avs_address [NUM_LOCAL_MEM_BANKS],
    input   wire                  avs_waitrequest [NUM_LOCAL_MEM_BANKS],
    output  wire                  avs_write [NUM_LOCAL_MEM_BANKS],
    output  wire                  avs_read [NUM_LOCAL_MEM_BANKS],
    output  t_local_mem_byte_mask avs_byteenable [NUM_LOCAL_MEM_BANKS],
    output  t_local_mem_burst_cnt avs_burstcount [NUM_LOCAL_MEM_BANKS],
    input   wire                  avs_readdatavalid [NUM_LOCAL_MEM_BANKS]
);
    localparam LMEM_DATA_WIDTH = $bits(t_local_mem_data);
    localparam LMEM_ADDR_WIDTH = $bits(t_local_mem_addr);
    localparam LMEM_BURST_CTRW = $bits(t_local_mem_burst_cnt);

    localparam CCI_DATA_WIDTH  = $bits(t_ccip_clData);

    localparam AXI_ADDR_W      = 64;
    localparam AXI_DATA_W      = `VX_CFG_PLATFORM_MEMORY_DATA_SIZE * 8;
    localparam AXI_ID_W        = `PLATFORM_MEMORY_ID_WIDTH;
    localparam CTRL_ADDR_W     = 16;
    localparam CTRL_DATA_W     = 32;
    localparam MEM_PORTS       = `AFU_MEM_PORTS_OF(VX_MEM_PORTS);

`ifdef VX_CFG_DISPLAY_ENABLE
    localparam AVS_PORTS       = MEM_PORTS + 1;   // the last one is the scanout
`else
    localparam AVS_PORTS       = MEM_PORTS;
`endif
    // Line address into the banks: the local memory's, plus the bank index.
    localparam AVS_ADDR_IN_W   = LMEM_ADDR_WIDTH + `CLOG2(NUM_LOCAL_MEM_BANKS);
    localparam AVS_RD_QUEUE_SIZE = 32;
    // Transactions in flight per memory master: as many as Vortex's AXI
    // adapter keeps per port (its tag buffer's 16 entries).
    localparam AVS_PORT_PENDING = 16;
    localparam AVS_TAG_W       = `CLOG2(AVS_PORT_PENDING);

    // Host byte 0x10000 = MMIO dword address 0x4000.
    localparam VX_WINDOW_BIT   = 14;

    `STATIC_ASSERT(AXI_DATA_W == LMEM_DATA_WIDTH,
        ("the GPU's memory width (%0d) must be the local memory's (%0d)", AXI_DATA_W, LMEM_DATA_WIDTH))
    `STATIC_ASSERT(AXI_DATA_W == CCI_DATA_WIDTH,
        ("the GPU's host-memory width (%0d) must be a CCI-P line (%0d)", AXI_DATA_W, CCI_DATA_WIDTH))
    `STATIC_ASSERT(NUM_LOCAL_MEM_BANKS == `VX_CFG_PLATFORM_MEMORY_NUM_BANKS,
        ("local memory banks (%0d) must be the configuration's (%0d)", NUM_LOCAL_MEM_BANKS, `VX_CFG_PLATFORM_MEMORY_NUM_BANKS))

    localparam AFU_ID_L = 16'h0002;      // AFU ID Lower
    localparam AFU_ID_H = 16'h0004;      // AFU ID Higher

    wire [127:0] afu_id = `AFU_ACCEL_UUID;

    if (L2_SLICE_BIND) begin : g_unsupported_slice_binding
        `ELABORATION_ERROR("L2 slice binding is unsupported by the OPAE memory adapter")
    end

    // MMIO ///////////////////////////////////////////////////////////////////

    t_ccip_c0_ReqMmioHdr mmio_req_hdr;
    assign mmio_req_hdr = t_ccip_c0_ReqMmioHdr'(cp2af_sRxPort.c0.hdr[$bits(t_ccip_c0_ReqMmioHdr)-1:0]);
    `UNUSED_VAR (mmio_req_hdr)

    wire is_vx_mmio = mmio_req_hdr.address[VX_WINDOW_BIT];
    wire vx_mmio_wr = cp2af_sRxPort.c0.mmioWrValid && is_vx_mmio;
    wire vx_mmio_rd = cp2af_sRxPort.c0.mmioRdValid && is_vx_mmio;
    wire [CTRL_ADDR_W-1:0] vx_mmio_addr = {mmio_req_hdr.address[VX_WINDOW_BIT-1:0], 2'b00};

    // Vortex_gpu's AXI-Lite slave
    wire                        s_axi_ctrl_awvalid, s_axi_ctrl_awready;
    wire [CTRL_ADDR_W-1:0]      s_axi_ctrl_awaddr;
    wire                        s_axi_ctrl_wvalid, s_axi_ctrl_wready;
    wire [CTRL_DATA_W-1:0]      s_axi_ctrl_wdata;
    wire [CTRL_DATA_W/8-1:0]    s_axi_ctrl_wstrb;
    wire                        s_axi_ctrl_bvalid, s_axi_ctrl_bready;
    wire [1:0]                  s_axi_ctrl_bresp;
    wire                        s_axi_ctrl_arvalid, s_axi_ctrl_arready;
    wire [CTRL_ADDR_W-1:0]      s_axi_ctrl_araddr;
    wire                        s_axi_ctrl_rvalid, s_axi_ctrl_rready;
    wire [CTRL_DATA_W-1:0]      s_axi_ctrl_rdata;
    wire [1:0]                  s_axi_ctrl_rresp;

    // CCI-P posts MMIO writes without backpressure: they queue here and leave
    // as AXI-Lite writes, AW and W each held until taken, one at a time. The
    // queue cannot overflow because a read waits for every earlier write
    // (below) and the runtime reads after every 8 writes in a row
    // (sw/runtime/opae/vortex.cpp); in simulation an overflow is an error.
    // Reads queue as deep as CCI-P lets them be outstanding, 64.
    localparam MMIO_WQ_DEPTH = 16;
    localparam MMIO_RQ_DEPTH = 64;

    wire                   wq_empty, wq_full;
    wire [CTRL_ADDR_W-1:0] wq_addr;
    wire [CTRL_DATA_W-1:0] wq_data;
    reg                    wq_aw_done, wq_w_done, wq_b_wait;

    wire wq_aw_fire = s_axi_ctrl_awvalid && s_axi_ctrl_awready;
    wire wq_w_fire  = s_axi_ctrl_wvalid && s_axi_ctrl_wready;
    wire wq_b_fire  = s_axi_ctrl_bvalid && s_axi_ctrl_bready;
    wire wq_pop     = wq_b_fire;

    VX_fifo_queue #(
        .DATAW (CTRL_ADDR_W + CTRL_DATA_W),
        .DEPTH (MMIO_WQ_DEPTH)
    ) mmio_wq (
        .clk      (clk),
        .reset    (reset),
        .push     (vx_mmio_wr),
        .pop      (wq_pop),
        .data_in  ({vx_mmio_addr, cp2af_sRxPort.c0.data[CTRL_DATA_W-1:0]}),
        .data_out ({wq_addr, wq_data}),
        .empty    (wq_empty),
        `UNUSED_PIN (alm_empty),
        .full     (wq_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    always @(posedge clk) begin
        if (reset) begin
            wq_aw_done <= 1'b0;
            wq_w_done  <= 1'b0;
            wq_b_wait  <= 1'b0;
        end else begin
            if (wq_b_fire) begin
                wq_aw_done <= 1'b0;
                wq_w_done  <= 1'b0;
                wq_b_wait  <= 1'b0;
            end else begin
                if (wq_aw_fire) begin
                    wq_aw_done <= 1'b1;
                end
                if (wq_w_fire) begin
                    wq_w_done <= 1'b1;
                end
                if ((wq_aw_done || wq_aw_fire) && (wq_w_done || wq_w_fire)) begin
                    wq_b_wait <= 1'b1;
                end
            end
        end
    end

    assign s_axi_ctrl_awvalid = ~wq_empty && ~wq_aw_done && ~wq_b_wait;
    assign s_axi_ctrl_awaddr  = wq_addr;
    assign s_axi_ctrl_wvalid  = ~wq_empty && ~wq_w_done && ~wq_b_wait;
    assign s_axi_ctrl_wdata   = wq_data;
    assign s_axi_ctrl_wstrb   = '1;
    assign s_axi_ctrl_bready  = 1'b1;
    `UNUSED_VAR (s_axi_ctrl_bresp)

    // MMIO reads in the window queue with their tid; one is in flight at a
    // time and its R answers it on c2. As on PCIe, a read never passes a
    // write: it is offered only once every queued write has been answered.
    wire                   rq_empty, rq_full;
    wire [CTRL_ADDR_W-1:0] rq_addr;
    t_ccip_tid             rq_tid;
    reg                    rq_busy;
    reg                    rq_ar_hold;   // AR offered and not yet taken: keep it
    t_ccip_tid             rq_tid_r;

    wire rq_ar_fire = s_axi_ctrl_arvalid && s_axi_ctrl_arready;

    VX_fifo_queue #(
        .DATAW ($bits(t_ccip_tid) + CTRL_ADDR_W),
        .DEPTH (MMIO_RQ_DEPTH)
    ) mmio_rq (
        .clk      (clk),
        .reset    (reset),
        .push     (vx_mmio_rd),
        .pop      (rq_ar_fire),
        .data_in  ({mmio_req_hdr.tid, vx_mmio_addr}),
        .data_out ({rq_tid, rq_addr}),
        .empty    (rq_empty),
        `UNUSED_PIN (alm_empty),
        .full     (rq_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    // The DFH answer goes out the cycle after its request; an R arriving then
    // waits a cycle.
    reg dfh_rsp_valid;

    always @(posedge clk) begin
        if (reset) begin
            rq_busy    <= 1'b0;
            rq_ar_hold <= 1'b0;
            rq_tid_r   <= '0;
        end else begin
            rq_ar_hold <= s_axi_ctrl_arvalid && ~s_axi_ctrl_arready;
            if (rq_ar_fire) begin
                rq_busy  <= 1'b1;
                rq_tid_r <= rq_tid;
            end else if (s_axi_ctrl_rvalid && s_axi_ctrl_rready) begin
                rq_busy  <= 1'b0;
            end
        end
    end

    // A write queued after the AR was offered does not withdraw it.
    assign s_axi_ctrl_arvalid = ~rq_empty && ~rq_busy && (wq_empty || rq_ar_hold);
    assign s_axi_ctrl_araddr  = rq_addr;
    assign s_axi_ctrl_rready  = ~dfh_rsp_valid;
    `UNUSED_VAR (s_axi_ctrl_rresp)

`ifdef SIMULATION
    always @(posedge clk) begin
        if (~reset) begin
            if (vx_mmio_wr && wq_full) begin
                `ERROR(("%t: AFU: MMIO write queue overflow", $time));
            end
            if (vx_mmio_rd && rq_full) begin
                `ERROR(("%t: AFU: MMIO read queue overflow", $time));
            end
        end
    end
`endif

    // The Device Feature Header page.
    t_ccip_mmioData dfh_rsp_data;
    t_ccip_tid      dfh_rsp_tid;

    always @(posedge clk) begin
        if (reset) begin
            dfh_rsp_valid <= 1'b0;
        end else begin
            dfh_rsp_valid <= cp2af_sRxPort.c0.mmioRdValid && ~is_vx_mmio;
        end
        dfh_rsp_tid <= mmio_req_hdr.tid;
        if (cp2af_sRxPort.c0.mmioRdValid) begin
            case (mmio_req_hdr.address)
            16'h0000: dfh_rsp_data <= {
                4'b0001, // Feature type = AFU
                8'b0,    // reserved
                4'b0,    // afu minor revision = 0
                7'b0,    // reserved
                1'b1,    // end of DFH list = 1
                24'b0,   // next DFH offset = 0
                4'b0,    // afu major revision = 0
                12'b0    // feature ID = 0
            };
            AFU_ID_L: dfh_rsp_data <= afu_id[63:0];   // afu id low
            AFU_ID_H: dfh_rsp_data <= afu_id[127:64]; // afu id hi
            default:  dfh_rsp_data <= 64'h0;          // next AFU, reserved
            endcase
        end
    end

    always @(*) begin
        af2cp_sTxPort.c2 = '0;
        if (dfh_rsp_valid) begin
            af2cp_sTxPort.c2.mmioRdValid = 1'b1;
            af2cp_sTxPort.c2.hdr.tid     = dfh_rsp_tid;
            af2cp_sTxPort.c2.data        = dfh_rsp_data;
        end else if (s_axi_ctrl_rvalid) begin
            af2cp_sTxPort.c2.mmioRdValid = 1'b1;
            af2cp_sTxPort.c2.hdr.tid     = rq_tid_r;
            af2cp_sTxPort.c2.data        = t_ccip_mmioData'(s_axi_ctrl_rdata);
        end
    end

`ifdef DBG_TRACE_AFU
    always @(posedge clk) begin
        if (cp2af_sRxPort.c0.mmioWrValid) begin
            `TRACE(2, ("%t: AFU: MMIO Wr: addr=0x%0h, data=0x%h\n", $time, mmio_req_hdr.address, 64'(cp2af_sRxPort.c0.data)))
        end
        if (cp2af_sRxPort.c0.mmioRdValid) begin
            `TRACE(2, ("%t: AFU: MMIO Rd: addr=0x%0h\n", $time, mmio_req_hdr.address))
        end
    end
`endif

    // Vortex_gpu ////////////////////////////////////////////////////////////

    wire [MEM_PORTS-1:0]                m_axi_mem_awvalid_bus, m_axi_mem_awready_bus;
    wire [MEM_PORTS*AXI_ADDR_W-1:0]     m_axi_mem_awaddr_bus;
    wire [MEM_PORTS*AXI_ID_W-1:0]       m_axi_mem_awid_bus;
    wire [MEM_PORTS*8-1:0]              m_axi_mem_awlen_bus;
    wire [MEM_PORTS-1:0]                m_axi_mem_wvalid_bus, m_axi_mem_wready_bus;
    wire [MEM_PORTS*AXI_DATA_W-1:0]     m_axi_mem_wdata_bus;
    wire [MEM_PORTS*(AXI_DATA_W/8)-1:0] m_axi_mem_wstrb_bus;
    wire [MEM_PORTS-1:0]                m_axi_mem_wlast_bus;
    wire [MEM_PORTS-1:0]                m_axi_mem_bvalid_bus, m_axi_mem_bready_bus;
    wire [MEM_PORTS*AXI_ID_W-1:0]       m_axi_mem_bid_bus;
    wire [MEM_PORTS*2-1:0]              m_axi_mem_bresp_bus;
    wire [MEM_PORTS-1:0]                m_axi_mem_arvalid_bus, m_axi_mem_arready_bus;
    wire [MEM_PORTS*AXI_ADDR_W-1:0]     m_axi_mem_araddr_bus;
    wire [MEM_PORTS*AXI_ID_W-1:0]       m_axi_mem_arid_bus;
    wire [MEM_PORTS*8-1:0]              m_axi_mem_arlen_bus;
    wire [MEM_PORTS-1:0]                m_axi_mem_rvalid_bus, m_axi_mem_rready_bus;
    wire [MEM_PORTS*AXI_DATA_W-1:0]     m_axi_mem_rdata_bus;
    wire [MEM_PORTS-1:0]                m_axi_mem_rlast_bus;
    wire [MEM_PORTS*AXI_ID_W-1:0]       m_axi_mem_rid_bus;
    wire [MEM_PORTS*2-1:0]              m_axi_mem_rresp_bus;

    wire                    m_axi_host_awvalid, m_axi_host_awready;
    wire [AXI_ADDR_W-1:0]   m_axi_host_awaddr;
    wire [AXI_ID_W-1:0]     m_axi_host_awid;
    wire [7:0]              m_axi_host_awlen;
    wire                    m_axi_host_wvalid, m_axi_host_wready;
    wire [AXI_DATA_W-1:0]   m_axi_host_wdata;
    wire [AXI_DATA_W/8-1:0] m_axi_host_wstrb;
    wire                    m_axi_host_wlast;
    wire                    m_axi_host_bvalid, m_axi_host_bready;
    wire [AXI_ID_W-1:0]     m_axi_host_bid;
    wire [1:0]              m_axi_host_bresp;
    wire                    m_axi_host_arvalid, m_axi_host_arready;
    wire [AXI_ADDR_W-1:0]   m_axi_host_araddr;
    wire [AXI_ID_W-1:0]     m_axi_host_arid;
    wire [7:0]              m_axi_host_arlen;
    wire                    m_axi_host_rvalid, m_axi_host_rready;
    wire [AXI_DATA_W-1:0]   m_axi_host_rdata;
    wire                    m_axi_host_rlast;
    wire [AXI_ID_W-1:0]     m_axi_host_rid;
    wire [1:0]              m_axi_host_rresp;

`ifdef VX_CFG_DISPLAY_ENABLE
    wire                    m_axi_disp_awvalid, m_axi_disp_awready;
    wire [AXI_ADDR_W-1:0]   m_axi_disp_awaddr;
    wire [AXI_ID_W-1:0]     m_axi_disp_awid;
    wire [7:0]              m_axi_disp_awlen;
    wire                    m_axi_disp_wvalid, m_axi_disp_wready;
    wire [AXI_DATA_W-1:0]   m_axi_disp_wdata;
    wire [AXI_DATA_W/8-1:0] m_axi_disp_wstrb;
    wire                    m_axi_disp_wlast;
    wire                    m_axi_disp_bvalid, m_axi_disp_bready;
    wire [AXI_ID_W-1:0]     m_axi_disp_bid;
    wire [1:0]              m_axi_disp_bresp;
    wire                    m_axi_disp_arvalid, m_axi_disp_arready;
    wire [AXI_ADDR_W-1:0]   m_axi_disp_araddr;
    wire [AXI_ID_W-1:0]     m_axi_disp_arid;
    wire [7:0]              m_axi_disp_arlen;
    wire                    m_axi_disp_rvalid, m_axi_disp_rready;
    wire [AXI_DATA_W-1:0]   m_axi_disp_rdata;
    wire                    m_axi_disp_rlast;
    wire [AXI_ID_W-1:0]     m_axi_disp_rid;
    wire [1:0]              m_axi_disp_rresp;

    wire [23:0] vid_rgb;
    wire        vid_de, vid_hsync, vid_vsync;
    wire        disp_interrupt;
    `UNUSED_VAR ({vid_rgb, vid_de, vid_hsync, vid_vsync, disp_interrupt})
`endif

    wire gpu_interrupt;
    `UNUSED_VAR (gpu_interrupt)

    Vortex_gpu #(
        .C_S_AXI_CTRL_ADDR_WIDTH (CTRL_ADDR_W),
        .C_S_AXI_CTRL_DATA_WIDTH (CTRL_DATA_W),
        .C_M_AXI_MEM_ID_WIDTH    (AXI_ID_W),
        .C_M_AXI_MEM_ADDR_WIDTH  (AXI_ADDR_W),
        .C_M_AXI_MEM_DATA_WIDTH  (AXI_DATA_W),
        .C_M_AXI_MEM_NUM_BANKS   (MEM_PORTS)
    ) gpu (
        .clk                (clk),
        .reset              (reset),

        .m_axi_mem_awvalid_bus (m_axi_mem_awvalid_bus),
        .m_axi_mem_awready_bus (m_axi_mem_awready_bus),
        .m_axi_mem_awaddr_bus  (m_axi_mem_awaddr_bus),
        .m_axi_mem_awid_bus    (m_axi_mem_awid_bus),
        .m_axi_mem_awlen_bus   (m_axi_mem_awlen_bus),
        .m_axi_mem_wvalid_bus  (m_axi_mem_wvalid_bus),
        .m_axi_mem_wready_bus  (m_axi_mem_wready_bus),
        .m_axi_mem_wdata_bus   (m_axi_mem_wdata_bus),
        .m_axi_mem_wstrb_bus   (m_axi_mem_wstrb_bus),
        .m_axi_mem_wlast_bus   (m_axi_mem_wlast_bus),
        .m_axi_mem_bvalid_bus  (m_axi_mem_bvalid_bus),
        .m_axi_mem_bready_bus  (m_axi_mem_bready_bus),
        .m_axi_mem_bid_bus     (m_axi_mem_bid_bus),
        .m_axi_mem_bresp_bus   (m_axi_mem_bresp_bus),
        .m_axi_mem_arvalid_bus (m_axi_mem_arvalid_bus),
        .m_axi_mem_arready_bus (m_axi_mem_arready_bus),
        .m_axi_mem_araddr_bus  (m_axi_mem_araddr_bus),
        .m_axi_mem_arid_bus    (m_axi_mem_arid_bus),
        .m_axi_mem_arlen_bus   (m_axi_mem_arlen_bus),
        .m_axi_mem_rvalid_bus  (m_axi_mem_rvalid_bus),
        .m_axi_mem_rready_bus  (m_axi_mem_rready_bus),
        .m_axi_mem_rdata_bus   (m_axi_mem_rdata_bus),
        .m_axi_mem_rlast_bus   (m_axi_mem_rlast_bus),
        .m_axi_mem_rid_bus     (m_axi_mem_rid_bus),
        .m_axi_mem_rresp_bus   (m_axi_mem_rresp_bus),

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
        .vid_clk            (clk),
        .vid_reset          (reset),
        .vid_rgb            (vid_rgb),
        .vid_de             (vid_de),
        .vid_hsync          (vid_hsync),
        .vid_vsync          (vid_vsync),
        .disp_interrupt     (disp_interrupt),
    `endif

        .interrupt          (gpu_interrupt)
    );

    // Host memory over CCI-P ////////////////////////////////////////////////
    // m_axi_host -> VX_mem_from_axi (bursts as line requests, one at a
    // time) -> one CCI-P line read (c0) or write (c1) per request.

    localparam HB_ADDR_W = AXI_ADDR_W - `CLOG2(AXI_DATA_W/8);

    wire                    hb_req_valid;
    wire                    hb_req_rw;
    wire [HB_ADDR_W-1:0]    hb_req_addr;
    wire [AXI_DATA_W-1:0]   hb_req_data;
    wire [AXI_DATA_W/8-1:0] hb_req_byteen;
    wire [AXI_ID_W-1:0]     hb_req_tag;
    wire                    hb_req_ready;
    wire                    hb_rsp_valid;
    wire [AXI_DATA_W-1:0]   hb_rsp_data;
    wire [AXI_ID_W-1:0]     hb_rsp_tag;
    wire                    hb_rsp_ready;

    VX_mem_from_axi #(
        .ADDR_W (AXI_ADDR_W),
        .DATA_W (AXI_DATA_W),
        .ID_W   (AXI_ID_W)
    ) host_bridge (
        .clk            (clk),
        .reset          (reset),
        .s_awvalid      (m_axi_host_awvalid),
        .s_awready      (m_axi_host_awready),
        .s_awaddr       (m_axi_host_awaddr),
        .s_awid         (m_axi_host_awid),
        .s_awlen        (m_axi_host_awlen),
        .s_wvalid       (m_axi_host_wvalid),
        .s_wready       (m_axi_host_wready),
        .s_wdata        (m_axi_host_wdata),
        .s_wstrb        (m_axi_host_wstrb),
        .s_wlast        (m_axi_host_wlast),
        .s_bvalid       (m_axi_host_bvalid),
        .s_bready       (m_axi_host_bready),
        .s_bid          (m_axi_host_bid),
        .s_bresp        (m_axi_host_bresp),
        .s_arvalid      (m_axi_host_arvalid),
        .s_arready      (m_axi_host_arready),
        .s_araddr       (m_axi_host_araddr),
        .s_arid         (m_axi_host_arid),
        .s_arlen        (m_axi_host_arlen),
        .s_rvalid       (m_axi_host_rvalid),
        .s_rready       (m_axi_host_rready),
        .s_rdata        (m_axi_host_rdata),
        .s_rid          (m_axi_host_rid),
        .s_rlast        (m_axi_host_rlast),
        .s_rresp        (m_axi_host_rresp),
        .mem_req_valid  (hb_req_valid),
        .mem_req_rw     (hb_req_rw),
        .mem_req_addr   (hb_req_addr),
        .mem_req_data   (hb_req_data),
        .mem_req_byteen (hb_req_byteen),
        .mem_req_tag    (hb_req_tag),
        .mem_req_ready  (hb_req_ready),
        .mem_rsp_valid  (hb_rsp_valid),
        .mem_rsp_data   (hb_rsp_data),
        .mem_rsp_tag    (hb_rsp_tag),
        .mem_rsp_ready  (hb_rsp_ready)
    );
    `UNUSED_VAR (hb_req_byteen)   // CCI-P writes whole cache lines
    `UNUSED_VAR (hb_req_addr)     // bits above t_ccip_clAddr are zero

    localparam [1:0] HB_IDLE = 2'd0, HB_RD = 2'd1, HB_RD_RSP = 2'd2, HB_WR = 2'd3;
    reg [1:0]               hb_state;
    reg [AXI_DATA_W-1:0]    hb_data_r;
    reg [AXI_ID_W-1:0]      hb_tag_r;

    wire hb_c0_rsp = cp2af_sRxPort.c0.rspValid
                  && (cp2af_sRxPort.c0.hdr.resp_type == eRSP_RDLINE);
    wire hb_c1_rsp = cp2af_sRxPort.c1.rspValid
                  && (cp2af_sRxPort.c1.hdr.resp_type == eRSP_WRLINE);

    wire hb_rd_go = (hb_state == HB_IDLE) && hb_req_valid && !hb_req_rw
                 && !cp2af_sRxPort.c0TxAlmFull;
    wire hb_wr_go = (hb_state == HB_IDLE) && hb_req_valid && hb_req_rw
                 && !cp2af_sRxPort.c1TxAlmFull;

    always @(posedge clk) begin
        if (reset) begin
            hb_state  <= HB_IDLE;
            hb_data_r <= '0;
            hb_tag_r  <= '0;
        end else begin
            case (hb_state)
            HB_IDLE: begin
                if (hb_rd_go) begin
                    hb_state <= HB_RD;
                    hb_tag_r <= hb_req_tag;
                end else if (hb_wr_go) begin
                    hb_state <= HB_WR;
                end
            end
            HB_RD: begin
                if (hb_c0_rsp) begin
                    hb_data_r <= cp2af_sRxPort.c0.data;
                    hb_state  <= HB_RD_RSP;
                end
            end
            HB_RD_RSP: begin
                if (hb_rsp_ready) hb_state <= HB_IDLE;
            end
            HB_WR: begin
                if (hb_c1_rsp) hb_state <= HB_IDLE;
            end
            default: hb_state <= HB_IDLE;
            endcase
        end
    end

    assign hb_req_ready = hb_rd_go || (hb_state == HB_WR && hb_c1_rsp);
    assign hb_rsp_valid = (hb_state == HB_RD_RSP);
    assign hb_rsp_data  = hb_data_r;
    assign hb_rsp_tag   = hb_tag_r;

    always @(*) begin
        af2cp_sTxPort.c0             = '0;
        af2cp_sTxPort.c0.valid       = hb_rd_go;
        af2cp_sTxPort.c0.hdr         = t_ccip_c0_ReqMemHdr'(0);
        af2cp_sTxPort.c0.hdr.address = t_ccip_clAddr'(hb_req_addr);

        af2cp_sTxPort.c1             = '0;
        af2cp_sTxPort.c1.valid       = hb_wr_go;
        af2cp_sTxPort.c1.hdr         = t_ccip_c1_ReqMemHdr'(0);
        af2cp_sTxPort.c1.hdr.sop     = 1'b1;            // single-line write
        af2cp_sTxPort.c1.hdr.address = t_ccip_clAddr'(hb_req_addr);
        af2cp_sTxPort.c1.data        = t_ccip_clData'(hb_req_data);
    end

    // Device memory /////////////////////////////////////////////////////////
    // Each of Vortex_gpu's memory masters (and the scanout master) becomes a
    // request/response port of the local-memory adapter, which picks a
    // request's bank from its address (the masters carry full addresses).

    wire                     mem_req_valid [AVS_PORTS];
    wire                     mem_req_rw [AVS_PORTS];
    wire [AVS_ADDR_IN_W-1:0] mem_req_addr [AVS_PORTS];
    wire [AXI_DATA_W/8-1:0]  mem_req_byteen [AVS_PORTS];
    wire [AXI_DATA_W-1:0]    mem_req_data [AVS_PORTS];
    wire [AVS_TAG_W-1:0]     mem_req_tag [AVS_PORTS];
    wire                     mem_req_ready [AVS_PORTS];

    wire                     mem_rsp_valid [AVS_PORTS];
    wire [AXI_DATA_W-1:0]    mem_rsp_data [AVS_PORTS];
    wire [AVS_TAG_W-1:0]     mem_rsp_tag [AVS_PORTS];
    wire                     mem_rsp_ready [AVS_PORTS];

    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_ports
        VX_mem_from_axi #(
            .ADDR_W      (AXI_ADDR_W),
            .DATA_W      (AXI_DATA_W),
            .ID_W        (AXI_ID_W),
            .MEM_ADDR_W  (AVS_ADDR_IN_W),
            .MAX_PENDING (AVS_PORT_PENDING),
            .TAG_W       (AVS_TAG_W)
        ) axi_to_mem (
            .clk            (clk),
            .reset          (reset),
            .s_awvalid      (m_axi_mem_awvalid_bus[i]),
            .s_awready      (m_axi_mem_awready_bus[i]),
            .s_awaddr       (m_axi_mem_awaddr_bus[i * AXI_ADDR_W +: AXI_ADDR_W]),
            .s_awid         (m_axi_mem_awid_bus[i * AXI_ID_W +: AXI_ID_W]),
            .s_awlen        (m_axi_mem_awlen_bus[i * 8 +: 8]),
            .s_wvalid       (m_axi_mem_wvalid_bus[i]),
            .s_wready       (m_axi_mem_wready_bus[i]),
            .s_wdata        (m_axi_mem_wdata_bus[i * AXI_DATA_W +: AXI_DATA_W]),
            .s_wstrb        (m_axi_mem_wstrb_bus[i * (AXI_DATA_W/8) +: (AXI_DATA_W/8)]),
            .s_wlast        (m_axi_mem_wlast_bus[i]),
            .s_bvalid       (m_axi_mem_bvalid_bus[i]),
            .s_bready       (m_axi_mem_bready_bus[i]),
            .s_bid          (m_axi_mem_bid_bus[i * AXI_ID_W +: AXI_ID_W]),
            .s_bresp        (m_axi_mem_bresp_bus[i * 2 +: 2]),
            .s_arvalid      (m_axi_mem_arvalid_bus[i]),
            .s_arready      (m_axi_mem_arready_bus[i]),
            .s_araddr       (m_axi_mem_araddr_bus[i * AXI_ADDR_W +: AXI_ADDR_W]),
            .s_arid         (m_axi_mem_arid_bus[i * AXI_ID_W +: AXI_ID_W]),
            .s_arlen        (m_axi_mem_arlen_bus[i * 8 +: 8]),
            .s_rvalid       (m_axi_mem_rvalid_bus[i]),
            .s_rready       (m_axi_mem_rready_bus[i]),
            .s_rdata        (m_axi_mem_rdata_bus[i * AXI_DATA_W +: AXI_DATA_W]),
            .s_rid          (m_axi_mem_rid_bus[i * AXI_ID_W +: AXI_ID_W]),
            .s_rlast        (m_axi_mem_rlast_bus[i]),
            .s_rresp        (m_axi_mem_rresp_bus[i * 2 +: 2]),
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

`ifdef VX_CFG_DISPLAY_ENABLE
    // The scanout reads in bursts; VX_mem_from_axi splits them into lines,
    // AVS_PORT_PENDING in flight as on the memory ports.
    localparam DISP_PORT = MEM_PORTS;
    wire [HB_ADDR_W-1:0] disp_req_addr;

    VX_mem_from_axi #(
        .ADDR_W      (AXI_ADDR_W),
        .DATA_W      (AXI_DATA_W),
        .ID_W        (AXI_ID_W),
        .MAX_PENDING (AVS_PORT_PENDING),
        .TAG_W       (AVS_TAG_W)
    ) disp_bridge (
        .clk            (clk),
        .reset          (reset),
        .s_awvalid      (m_axi_disp_awvalid),
        .s_awready      (m_axi_disp_awready),
        .s_awaddr       (m_axi_disp_awaddr),
        .s_awid         (m_axi_disp_awid),
        .s_awlen        (m_axi_disp_awlen),
        .s_wvalid       (m_axi_disp_wvalid),
        .s_wready       (m_axi_disp_wready),
        .s_wdata        (m_axi_disp_wdata),
        .s_wstrb        (m_axi_disp_wstrb),
        .s_wlast        (m_axi_disp_wlast),
        .s_bvalid       (m_axi_disp_bvalid),
        .s_bready       (m_axi_disp_bready),
        .s_bid          (m_axi_disp_bid),
        .s_bresp        (m_axi_disp_bresp),
        .s_arvalid      (m_axi_disp_arvalid),
        .s_arready      (m_axi_disp_arready),
        .s_araddr       (m_axi_disp_araddr),
        .s_arid         (m_axi_disp_arid),
        .s_arlen        (m_axi_disp_arlen),
        .s_rvalid       (m_axi_disp_rvalid),
        .s_rready       (m_axi_disp_rready),
        .s_rdata        (m_axi_disp_rdata),
        .s_rid          (m_axi_disp_rid),
        .s_rlast        (m_axi_disp_rlast),
        .s_rresp        (m_axi_disp_rresp),
        .mem_req_valid  (mem_req_valid[DISP_PORT]),
        .mem_req_rw     (mem_req_rw[DISP_PORT]),
        .mem_req_addr   (disp_req_addr),
        .mem_req_data   (mem_req_data[DISP_PORT]),
        .mem_req_byteen (mem_req_byteen[DISP_PORT]),
        .mem_req_tag    (mem_req_tag[DISP_PORT]),
        .mem_req_ready  (mem_req_ready[DISP_PORT]),
        .mem_rsp_valid  (mem_rsp_valid[DISP_PORT]),
        .mem_rsp_data   (mem_rsp_data[DISP_PORT]),
        .mem_rsp_tag    (mem_rsp_tag[DISP_PORT]),
        .mem_rsp_ready  (mem_rsp_ready[DISP_PORT])
    );
    assign mem_req_addr[DISP_PORT] = AVS_ADDR_IN_W'(disp_req_addr);
    `UNUSED_VAR (disp_req_addr)
`endif

    VX_mem_to_avs #(
        .DATA_WIDTH     (LMEM_DATA_WIDTH),
        .ADDR_WIDTH_IN  (AVS_ADDR_IN_W),
        .ADDR_WIDTH_OUT (LMEM_ADDR_WIDTH),
        .BURST_WIDTH    (LMEM_BURST_CTRW),
        .NUM_PORTS_IN   (AVS_PORTS),
        .NUM_BANKS_OUT  (NUM_LOCAL_MEM_BANKS),
        .TAG_WIDTH      (AVS_TAG_W),
        .RD_QUEUE_SIZE  (AVS_RD_QUEUE_SIZE),
        .INTERLEAVE     (`VX_CFG_PLATFORM_MEMORY_INTERLEAVE),
        .REQ_OUT_BUF    (2),
        .RSP_OUT_BUF    ((AVS_PORTS > 1 || NUM_LOCAL_MEM_BANKS > 1) ? 2 : 0)
    ) avs_adapter (
        .clk              (clk),
        .reset            (reset),

        .mem_req_valid    (mem_req_valid),
        .mem_req_rw       (mem_req_rw),
        .mem_req_byteen   (mem_req_byteen),
        .mem_req_addr     (mem_req_addr),
        .mem_req_data     (mem_req_data),
        .mem_req_tag      (mem_req_tag),
        .mem_req_ready    (mem_req_ready),

        .mem_rsp_valid    (mem_rsp_valid),
        .mem_rsp_data     (mem_rsp_data),
        .mem_rsp_tag      (mem_rsp_tag),
        .mem_rsp_ready    (mem_rsp_ready),

        .avs_writedata    (avs_writedata),
        .avs_readdata     (avs_readdata),
        .avs_address      (avs_address),
        .avs_waitrequest  (avs_waitrequest),
        .avs_write        (avs_write),
        .avs_read         (avs_read),
        .avs_byteenable   (avs_byteenable),
        .avs_burstcount   (avs_burstcount),
        .avs_readdatavalid(avs_readdatavalid)
    );

`ifdef DBG_TRACE_AFU
    always @(posedge clk) begin
        for (integer i = 0; i < NUM_LOCAL_MEM_BANKS; ++i) begin
            if (avs_write[i] && ~avs_waitrequest[i]) begin
                `TRACE(2, ("%t: AVS Wr Req[%0d]: addr=0x%0h, byteen=0x%0h, burst=0x%0h\n", $time, i, `TO_FULL_ADDR(avs_address[i]), avs_byteenable[i], avs_burstcount[i]))
            end
            if (avs_read[i] && ~avs_waitrequest[i]) begin
                `TRACE(2, ("%t: AVS Rd Req[%0d]: addr=0x%0h, burst=0x%0h\n", $time, i, `TO_FULL_ADDR(avs_address[i]), avs_burstcount[i]))
            end
            if (avs_readdatavalid[i]) begin
                `TRACE(2, ("%t: AVS Rd Rsp[%0d]: data=0x%h\n", $time, i, avs_readdata[i]))
            end
        end
    end
`endif

endmodule
