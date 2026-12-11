// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

`include "VX_define.vh"

// ============================================================================
// VX_cp_event_top — verilator-friendly wrapper around VX_cp_event_unit: its
// AXI master flattened to m_* ports the C++ harness drives.
// ============================================================================

module VX_cp_event_top
  import VX_cp_pkg::*;
#(
  parameter int ADDR_W = 64,
  parameter int DATA_W = 512,
  parameter int ID_W   = VX_CP_AXI_TID_WIDTH_C
)(
  input  wire                       clk,
  input  wire                       reset,

  input  wire                       grant,
  input  wire [$bits(cmd_t)-1:0]    cmd_packed,
  output wire                       done,

  output wire                       m_awvalid,
  input  wire                       m_awready,
  output wire [ADDR_W-1:0]          m_awaddr,
  output wire [ID_W-1:0]            m_awid,
  output wire [7:0]                 m_awlen,
  output wire [2:0]                 m_awsize,
  output wire [1:0]                 m_awburst,

  output wire                       m_wvalid,
  input  wire                       m_wready,
  output wire [DATA_W-1:0]          m_wdata,
  output wire [DATA_W/8-1:0]        m_wstrb,
  output wire                       m_wlast,

  input  wire                       m_bvalid,
  output wire                       m_bready,
  input  wire [ID_W-1:0]            m_bid,
  input  wire [1:0]                 m_bresp,

  output wire                       m_arvalid,
  input  wire                       m_arready,
  output wire [ADDR_W-1:0]          m_araddr,
  output wire [ID_W-1:0]            m_arid,
  output wire [7:0]                 m_arlen,
  output wire [2:0]                 m_arsize,
  output wire [1:0]                 m_arburst,

  input  wire                       m_rvalid,
  output wire                       m_rready,
  input  wire [DATA_W-1:0]          m_rdata,
  input  wire [ID_W-1:0]            m_rid,
  input  wire                       m_rlast,
  input  wire [1:0]                 m_rresp
);

  VX_mem_axi_if #(.ADDR_W(ADDR_W), .DATA_W(DATA_W), .ID_W(ID_W)) axi_m ();

  assign m_awvalid     = axi_m.awvalid;
  assign axi_m.awready = m_awready;
  assign m_awaddr      = axi_m.awaddr;
  assign m_awid        = axi_m.awid;
  assign m_awlen       = axi_m.awlen;
  assign m_awsize      = axi_m.awsize;
  assign m_awburst     = axi_m.awburst;

  assign m_wvalid      = axi_m.wvalid;
  assign axi_m.wready  = m_wready;
  assign m_wdata       = axi_m.wdata;
  assign m_wstrb       = axi_m.wstrb;
  assign m_wlast       = axi_m.wlast;

  assign axi_m.bvalid  = m_bvalid;
  assign m_bready      = axi_m.bready;
  assign axi_m.bid     = m_bid;
  assign axi_m.bresp   = m_bresp;

  assign m_arvalid     = axi_m.arvalid;
  assign axi_m.arready = m_arready;
  assign m_araddr      = axi_m.araddr;
  assign m_arid        = axi_m.arid;
  assign m_arlen       = axi_m.arlen;
  assign m_arsize      = axi_m.arsize;
  assign m_arburst     = axi_m.arburst;

  assign axi_m.rvalid  = m_rvalid;
  assign m_rready      = axi_m.rready;
  assign axi_m.rdata   = m_rdata;
  assign axi_m.rid     = m_rid;
  assign axi_m.rlast   = m_rlast;
  assign axi_m.rresp   = m_rresp;

  VX_cp_event_unit #(
    .ID_W   (ID_W),
    .DATA_W (DATA_W)
  ) u_event (
    .clk   (clk),
    .reset (reset),
    .grant (grant),
    .cmd   (cmd_t'(cmd_packed)),
    .done  (done),
    .axi_m (axi_m)
  );

endmodule : VX_cp_event_top
