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

// Shared block RAM core of the RAMB18E2 / RAMB36E2 models (see README.md).
// The array is kept as 64 data + 8 parity bits per word; every read or write
// of any width falls inside one word.

`timescale 1ps/1ps
module vx_ramb_e2 #(
  parameter integer AW = 15,
  parameter integer DW = 32,
  parameter integer PW = 4,
  parameter integer NW = 512,
  parameter integer UW = 1,
  parameter [NW*64-1:0] INIT_ALL = '0,
  parameter [NW*8-1:0] INITP_ALL = '0,
  parameter [DW+PW-1:0] INIT_A = '0,
  parameter [DW+PW-1:0] INIT_B = '0,
  parameter [DW+PW-1:0] SRVAL_A = '0,
  parameter [DW+PW-1:0] SRVAL_B = '0,
  parameter CASCADE_ORDER_A = "NONE",
  parameter CASCADE_ORDER_B = "NONE",
  parameter CLOCK_DOMAINS = "INDEPENDENT",
  parameter integer DOA_REG = 1,
  parameter integer DOB_REG = 1,
  parameter ENADDRENA = "FALSE",
  parameter ENADDRENB = "FALSE",
  parameter EN_ECC_PIPE = "FALSE",
  parameter EN_ECC_READ = "FALSE",
  parameter EN_ECC_WRITE = "FALSE",
  parameter INIT_FILE = "NONE",
  parameter [0:0] IS_CLKARDCLK_INVERTED = 1'b0,
  parameter [0:0] IS_CLKBWRCLK_INVERTED = 1'b0,
  parameter [0:0] IS_ENARDEN_INVERTED = 1'b0,
  parameter [0:0] IS_ENBWREN_INVERTED = 1'b0,
  parameter [0:0] IS_RSTRAMARSTRAM_INVERTED = 1'b0,
  parameter [0:0] IS_RSTRAMB_INVERTED = 1'b0,
  parameter [0:0] IS_RSTREGARSTREG_INVERTED = 1'b0,
  parameter [0:0] IS_RSTREGB_INVERTED = 1'b0,
  parameter RDADDRCHANGEA = "FALSE",
  parameter RDADDRCHANGEB = "FALSE",
  parameter integer READ_WIDTH_A = 0,
  parameter integer READ_WIDTH_B = 0,
  parameter RSTREG_PRIORITY_A = "RSTREG",
  parameter RSTREG_PRIORITY_B = "RSTREG",
  parameter SIM_COLLISION_CHECK = "ALL",
  parameter SLEEP_ASYNC = "FALSE",
  parameter WRITE_MODE_A = "NO_CHANGE",
  parameter WRITE_MODE_B = "NO_CHANGE",
  parameter integer WRITE_WIDTH_A = 0,
  parameter integer WRITE_WIDTH_B = 0
) (
  output [DW-1:0] DOUTADOUT,
  output [DW-1:0] DOUTBDOUT,
  output [PW-1:0] DOUTPADOUTP,
  output [PW-1:0] DOUTPBDOUTP,
  input [AW-1:0] ADDRARDADDR,
  input [AW-1:0] ADDRBWRADDR,
  input CLKARDCLK,
  input CLKBWRCLK,
  input [DW-1:0] DINADIN,
  input [DW-1:0] DINBDIN,
  input [PW-1:0] DINPADINP,
  input [PW-1:0] DINPBDINP,
  input ENARDEN,
  input ENBWREN,
  input REGCEAREGCE,
  input REGCEB,
  input RSTRAMARSTRAM,
  input RSTRAMB,
  input RSTREGARSTREG,
  input RSTREGB,
  input SLEEP,
  input [PW-1:0] WEA,
  input [2*PW-1:0] WEBWE,
  input [UW-1:0] UNMODELED
);
  localparam integer MAXW = 2 * (DW + PW);
  localparam integer VD = 2 * DW;
  localparam integer VP = 2 * PW;

  function automatic integer dbits(input integer w);
    dbits = (w == 0) ? 1 : (w < 9) ? w : w / 9 * 8;
  endfunction

  function automatic legal_width(input integer w, input integer sdp);
    legal_width = (w == 0 || w == 1 || w == 2 || w == 4 || w == 9 || w == 18 ||
                   (w == 36 && DW == 32) || (sdp != 0 && w == MAXW));
  endfunction

  localparam integer RDA = dbits(READ_WIDTH_A);
  localparam integer RDB = dbits(READ_WIDTH_B);
  localparam integer WRA = dbits(WRITE_WIDTH_A);
  localparam integer WRB = dbits(WRITE_WIDTH_B);
  localparam [5:0] RMA = ~6'(RDA - 1);
  localparam [5:0] RMB = ~6'(RDB - 1);
  localparam [5:0] WMA = ~6'(WRA - 1);
  localparam [5:0] WMB = ~6'(WRB - 1);
  localparam SDP_RD = (READ_WIDTH_A == MAXW);
  localparam SDP = SDP_RD || (WRITE_WIDTH_B == MAXW);
  localparam WFA = (WRITE_MODE_A == "WRITE_FIRST");
  localparam WFB = (WRITE_MODE_B == "WRITE_FIRST");
  localparam NCA = (WRITE_MODE_A == "NO_CHANGE");
  localparam NCB = (WRITE_MODE_B == "NO_CHANGE");

  initial begin
    if (CASCADE_ORDER_A != "NONE" || CASCADE_ORDER_B != "NONE")
      $fatal(1, "%m: CASCADE_ORDER_A/B other than NONE is not modeled");
    if (EN_ECC_PIPE != "FALSE" || EN_ECC_READ != "FALSE" || EN_ECC_WRITE != "FALSE")
      $fatal(1, "%m: ECC (EN_ECC_PIPE/READ/WRITE) is not modeled");
    if (ENADDRENA != "FALSE" || ENADDRENB != "FALSE")
      $fatal(1, "%m: ENADDRENA/B other than FALSE is not modeled");
    if (RDADDRCHANGEA != "FALSE" || RDADDRCHANGEB != "FALSE")
      $fatal(1, "%m: RDADDRCHANGEA/B other than FALSE is not modeled");
    if (INIT_FILE != "NONE")
      $fatal(1, "%m: INIT_FILE is not modeled");
    if (CLOCK_DOMAINS != "INDEPENDENT" && CLOCK_DOMAINS != "COMMON")
      $fatal(1, "%m: CLOCK_DOMAINS %s is not modeled", CLOCK_DOMAINS);
    if (SLEEP_ASYNC != "FALSE" && SLEEP_ASYNC != "TRUE")
      $fatal(1, "%m: SLEEP_ASYNC %s is not modeled", SLEEP_ASYNC);
    if (SIM_COLLISION_CHECK != "ALL" && SIM_COLLISION_CHECK != "NONE" &&
        SIM_COLLISION_CHECK != "WARNING_ONLY" && SIM_COLLISION_CHECK != "GENERATE_X_ONLY")
      $fatal(1, "%m: SIM_COLLISION_CHECK %s is not modeled", SIM_COLLISION_CHECK);
    if ((DOA_REG != 0 && DOA_REG != 1) || (DOB_REG != 0 && DOB_REG != 1))
      $fatal(1, "%m: DOA_REG/DOB_REG must be 0 or 1");
    if ((RSTREG_PRIORITY_A != "RSTREG" && RSTREG_PRIORITY_A != "REGCE") ||
        (RSTREG_PRIORITY_B != "RSTREG" && RSTREG_PRIORITY_B != "REGCE"))
      $fatal(1, "%m: RSTREG_PRIORITY_A/B must be RSTREG or REGCE");
    if (!WFA && !NCA && WRITE_MODE_A != "READ_FIRST")
      $fatal(1, "%m: WRITE_MODE_A %s is not modeled", WRITE_MODE_A);
    if (!WFB && !NCB && WRITE_MODE_B != "READ_FIRST")
      $fatal(1, "%m: WRITE_MODE_B %s is not modeled", WRITE_MODE_B);
    if (!legal_width(READ_WIDTH_A, 1) || !legal_width(READ_WIDTH_B, 0) ||
        !legal_width(WRITE_WIDTH_A, 0) || !legal_width(WRITE_WIDTH_B, 1))
      $fatal(1, "%m: READ_WIDTH/WRITE_WIDTH %0d/%0d/%0d/%0d is not modeled",
             READ_WIDTH_A, READ_WIDTH_B, WRITE_WIDTH_A, WRITE_WIDTH_B);
  end

  // INIT_x / SRVAL_x as seen on the output latch: {parity, data}; data and
  // parity bits above the read width are don't-care.
  function automatic [VP+VD-1:0] out_view(input [DW+PW-1:0] va, input [DW+PW-1:0] vb, input integer w);
    reg [VD-1:0] d;
    reg [VP-1:0] p;
    d = '0;
    p = '0;
    if (w == MAXW) begin
      d = {vb[DW-1:0], va[DW-1:0]};
      p = {vb[DW+PW-1:DW], va[DW+PW-1:DW]};
    end else begin
      d[DW-1:0] = va[DW-1:0];
      for (integer i = 0; i < PW; i = i + 1)
        if (w >= 9 && i < dbits(w) / 8) p[i] = va[dbits(w) + i];
    end
    out_view = {p, d};
  endfunction

  function automatic [63:0] data_mask(input integer dw, input [7:0] we);
    for (integer i = 0; i < 64; i = i + 1)
      data_mask[i] = (i < dw) && ((dw < 8) ? we[0] : we[i / 8]);
  endfunction

  function automatic [7:0] par_mask(input integer dw, input [7:0] we);
    for (integer i = 0; i < 8; i = i + 1)
      par_mask[i] = (dw >= 8) && (i < dw / 8) && we[i];
  endfunction

  localparam [VP+VD-1:0] INIT_AV = out_view(INIT_A, INIT_B, READ_WIDTH_A);
  localparam [VP+VD-1:0] SRVAL_AV = out_view(SRVAL_A, SRVAL_B, READ_WIDTH_A);
  localparam [VP+VD-1:0] INIT_BF = out_view(INIT_B, INIT_B, READ_WIDTH_B);
  localparam [VP+VD-1:0] SRVAL_BF = out_view(SRVAL_B, SRVAL_B, READ_WIDTH_B);
  localparam [PW+DW-1:0] INIT_BV = {INIT_BF[VD+PW-1:VD], INIT_BF[DW-1:0]};
  localparam [PW+DW-1:0] SRVAL_BV = {SRVAL_BF[VD+PW-1:VD], SRVAL_BF[DW-1:0]};

  reg [63:0] mem [0:NW-1];
  reg [7:0] memp [0:NW-1];
  initial begin
    for (integer i = 0; i < NW; i = i + 1) begin
      mem[i] = INIT_ALL[i*64 +: 64];
      memp[i] = INITP_ALL[i*8 +: 8];
    end
  end

  wire gsr = glbl.GSR;
  wire clka = CLKARDCLK ^ IS_CLKARDCLK_INVERTED;
  wire clkb = CLKBWRCLK ^ IS_CLKBWRCLK_INVERTED;
  wire ena = ENARDEN ^ IS_ENARDEN_INVERTED;
  wire enb = ENBWREN ^ IS_ENBWREN_INVERTED;
  wire rstram_a = RSTRAMARSTRAM ^ IS_RSTRAMARSTRAM_INVERTED;
  wire rstram_b = RSTRAMB ^ IS_RSTRAMB_INVERTED;
  wire rstreg_a_in = RSTREGARSTREG ^ IS_RSTREGARSTREG_INVERTED;
  wire rstreg_b_in = RSTREGB ^ IS_RSTREGB_INVERTED;
  wire rstreg_a = (RSTREG_PRIORITY_A == "RSTREG") ? rstreg_a_in : (rstreg_a_in && REGCEAREGCE);
  wire rstreg_b = (RSTREG_PRIORITY_B == "RSTREG") ? rstreg_b_in : (rstreg_b_in && REGCEB);

  wire wr_en_a = !SDP && ena && (|WEA);
  wire wr_en_b = enb && (SDP ? (|WEBWE) : (|WEBWE[PW-1:0]));
  wire rd_en_a = NCA ? (ena && (!wr_en_a || rstram_a)) : ena;
  wire rd_en_b = !SDP && (NCB ? (enb && (!wr_en_b || rstram_b)) : enb);

  wire [AW-7:0] word_a = ADDRARDADDR[AW-1:6];
  wire [AW-7:0] word_b = ADDRBWRADDR[AW-1:6];
  wire [5:0] roff_a = ADDRARDADDR[5:0] & RMA;
  wire [5:0] roff_b = ADDRBWRADDR[5:0] & RMB;
  wire [5:0] woff_a = ADDRARDADDR[5:0] & WMA;
  wire [5:0] woff_b = ADDRBWRADDR[5:0] & WMB;

  localparam WIDE_B = (WRITE_WIDTH_B == MAXW);
  wire [63:0] din_b = WIDE_B ? 64'({DINBDIN, DINADIN}) : 64'(DINBDIN);
  wire [7:0] dinp_b = WIDE_B ? 8'({DINPBDINP, DINPADINP}) : 8'(DINPBDINP);
  wire [63:0] wd_a = 64'(DINADIN) << woff_a;
  wire [63:0] wd_b = din_b << woff_b;
  wire [7:0] wp_a = 8'(DINPADINP) << woff_a[5:3];
  wire [7:0] wp_b = dinp_b << woff_b[5:3];
  wire [63:0] wm_a = data_mask(WRA, 8'(WEA)) << woff_a;
  wire [63:0] wm_b = data_mask(WRB, 8'(SDP ? WEBWE : WEBWE[PW-1:0])) << woff_b;
  wire [7:0] pm_a = par_mask(WRA, 8'(WEA)) << woff_a[5:3];
  wire [7:0] pm_b = par_mask(WRB, 8'(SDP ? WEBWE : WEBWE[PW-1:0])) << woff_b[5:3];

  // Port A: output latch, WRITE_FIRST bypass, output register.
  reg [VP+VD-1:0] lat_a = INIT_AV, wfv_a = '0, reg_a = INIT_AV;
  reg wf_a = 1'b0;
  wire [VP+VD-1:0] latv_a = wf_a ? wfv_a : lat_a;
  wire [63:0] old_a = mem[word_a];
  wire [7:0] oldp_a = memp[word_a];
  wire [63:0] new_a = (old_a & ~wm_a) | (wd_a & wm_a);
  wire [7:0] newp_a = (oldp_a & ~pm_a) | (wp_a & pm_a);

  // As in UNISIM, the output registers also load on the release of GSR.
  always @(posedge clka or posedge gsr or negedge gsr) begin
    if (gsr !== 1'b0) reg_a <= INIT_AV;
    else if (rstreg_a) reg_a <= SRVAL_AV;
    else if (REGCEAREGCE) reg_a <= latv_a;
  end

  always @(posedge clka or posedge gsr) begin
    if (gsr !== 1'b0) begin
      lat_a <= INIT_AV;
    end else begin
      if (rd_en_a) lat_a <= rstram_a ? SRVAL_AV : {VP'(oldp_a >> roff_a[5:3]), VD'(old_a >> roff_a)};
      if (WFA && !SDP && rd_en_a) wf_a <= wr_en_a && !rstram_a;
      if (wr_en_a) begin
        for (integer i = 0; i < 64; i = i + 1) if (wm_a[i]) mem[word_a][i] <= wd_a[i];
        for (integer i = 0; i < 8; i = i + 1) if (pm_a[i]) memp[word_a][i] <= wp_a[i];
        if (WFA) wfv_a <= {VP'(newp_a >> roff_a[5:3]), VD'(new_a >> roff_a)};
      end
    end
  end

  // Port B (write-only in simple dual-port mode).
  reg [PW+DW-1:0] lat_b = INIT_BV, wfv_b = '0, reg_b = INIT_BV;
  reg wf_b = 1'b0;
  wire [PW+DW-1:0] latv_b = wf_b ? wfv_b : lat_b;
  wire [63:0] old_b = mem[word_b];
  wire [7:0] oldp_b = memp[word_b];
  wire [63:0] new_b = (old_b & ~wm_b) | (wd_b & wm_b);
  wire [7:0] newp_b = (oldp_b & ~pm_b) | (wp_b & pm_b);

  always @(posedge clkb or posedge gsr or negedge gsr) begin
    if (gsr !== 1'b0 || SDP) reg_b <= INIT_BV;
    else if (rstreg_b) reg_b <= SRVAL_BV;
    else if (REGCEB) reg_b <= latv_b;
  end

  always @(posedge clkb or posedge gsr) begin
    if (gsr !== 1'b0) begin
      lat_b <= INIT_BV;
    end else begin
      if (rd_en_b) lat_b <= rstram_b ? SRVAL_BV : {PW'(oldp_b >> roff_b[5:3]), DW'(old_b >> roff_b)};
      if (WFB && rd_en_b) wf_b <= wr_en_b && !rstram_b;
      if (wr_en_b) begin
        for (integer i = 0; i < 64; i = i + 1) if (wm_b[i]) mem[word_b][i] <= wd_b[i];
        for (integer i = 0; i < 8; i = i + 1) if (pm_b[i]) memp[word_b][i] <= wp_b[i];
        if (WFB) wfv_b <= {PW'(newp_b >> roff_b[5:3]), DW'(new_b >> roff_b)};
      end
    end
  end

  wire [VP+VD-1:0] out_a = DOA_REG ? reg_a : latv_a;
  wire [PW+DW-1:0] out_b = DOB_REG ? reg_b : latv_b;
  assign DOUTADOUT = out_a[DW-1:0];
  assign DOUTPADOUTP = out_a[VD +: PW];
  assign DOUTBDOUT = SDP_RD ? out_a[DW +: DW] : out_b[DW-1:0];
  assign DOUTPBDOUTP = SDP_RD ? out_a[VD+PW +: PW] : out_b[DW +: PW];

  // SLEEP and the cascade / ECC / address-enable pins have no model: they
  // must stay at the value they hold when GSR is released.
  reg [UW-1:0] unmodeled_gsr;
  always @(negedge gsr) unmodeled_gsr <= UNMODELED;
  always @(posedge clka or posedge clkb)
    if (gsr === 1'b0 && (SLEEP || UNMODELED != unmodeled_gsr))
      $fatal(1, "%m: SLEEP, cascade, ECC and address-enable pins are not modeled");
endmodule
