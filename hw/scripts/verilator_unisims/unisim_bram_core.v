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

// Zero-delay block RAM shared by the RAMB18E2 and RAMB36E2 models (see README.md).
//
// 2^AW data bits and 2^AW/8 parity bits. Port A reads and writes on CLKA, port B
// on CLKB; in simple dual-port mode (READ_WIDTH_A or WRITE_WIDTH_B is the full
// width, 2*H data bits) port A only reads and port B only writes. Each port has
// an output latch loaded on an enabled read (SRVAL on RSTRAM), WRITE_FIRST /
// READ_FIRST / NO_CHANGE behavior for its own writes, and the optional output
// register (DO*_REG, REGCE, RSTREG with RSTREG_PRIORITY). A read sees the memory
// as it was before the writes of the same clock edge on the other port; Vivado's
// model returns X for such a collision, except in simple dual-port READ_FIRST.
module unisim_bram_core #(
  parameter integer AW = 14,                 // data address width (bit granularity)
  parameter integer H = 16,                  // data bits of one port's data pins
  parameter integer HP = 2,                  // parity bits of one port's data pins
  parameter [(1 << AW) - 1:0] INIT_DATA = '0,
  parameter [(1 << AW) / 8 - 1:0] INIT_PAR = '0,
  parameter [H + HP - 1:0] INIT_A = '0, parameter [H + HP - 1:0] INIT_B = '0,
  parameter [H + HP - 1:0] SRVAL_A = '0, parameter [H + HP - 1:0] SRVAL_B = '0,
  parameter integer READ_WIDTH_A = 0, parameter integer READ_WIDTH_B = 0,
  parameter integer WRITE_WIDTH_A = 0, parameter integer WRITE_WIDTH_B = 0,
  parameter WRITE_MODE_A = "NO_CHANGE", parameter WRITE_MODE_B = "NO_CHANGE",
  parameter integer DOA_REG = 1, parameter integer DOB_REG = 1,
  parameter RSTREG_PRIORITY_A = "RSTREG", parameter RSTREG_PRIORITY_B = "RSTREG"
) (
  input clka, input ena, input rstrama, input rstrega, input regcea,
  input [AW-1:0] addra, input [H-1:0] dina, input [HP-1:0] dinpa, input [HP-1:0] wea,
  input clkb, input enb, input rstramb, input rstregb, input regceb,
  input [AW-1:0] addrb, input [H-1:0] dinb, input [HP-1:0] dinpb, input [2*HP-1:0] web,
  output [H-1:0] douta, output [HP-1:0] doutpa, output [H-1:0] doutb, output [HP-1:0] doutpb
);
  localparam integer FULL = (H + HP) * 2;   // the simple dual-port width: 36 or 72
  localparam SDP_RD = (READ_WIDTH_A == FULL);
  localparam SDP = SDP_RD || (WRITE_WIDTH_B == FULL);

  // Data and parity bits of a port width (0 behaves as 1, as in Vivado's model).
  function automatic integer dbits(input integer w);
    dbits = (w >= 9) ? (w / 9) * 8 : (w == 0) ? 1 : w;
  endfunction
  function automatic integer pbits(input integer w);
    pbits = (w >= 9) ? w / 9 : 0;
  endfunction
  function automatic integer min2(input integer a, input integer b);
    min2 = (a < b) ? a : b;
  endfunction

  localparam integer RDA = dbits(READ_WIDTH_A), RPA = pbits(READ_WIDTH_A);
  localparam integer RDB = dbits(READ_WIDTH_B), RPB = pbits(READ_WIDTH_B);
  localparam integer WDA = dbits(WRITE_WIDTH_A), WPA = pbits(WRITE_WIDTH_A);
  localparam integer WDB = dbits(WRITE_WIDTH_B), WPB = pbits(WRITE_WIDTH_B);
  // Storage granularity: the narrowest data width of a port in use, at most a
  // byte (the write-enable granularity), so every write replaces whole entries
  // and writes of different bytes by the two ports on one edge both land.
  localparam integer G = min2(8, min2(min2(RDA, SDP ? RDA : RDB), min2(SDP ? WDB : WDA, WDB)));
  localparam integer NW = (1 << AW) / G;
  localparam integer NP = (1 << AW) / 8;
  localparam integer DMAX = 2 * H, PMAX = 2 * HP;

  // Initial value and reset value of an output latch/register.
  // Where a port's parity bits sit in INIT_*/SRVAL_*: after its data bits, or at bit 8.
  localparam integer RDA8 = SDP_RD ? H : (RDA < 8) ? 8 : RDA, RDB8 = (RDB < 8 || RDB > H) ? 8 : RDB;
  localparam [DMAX + PMAX - 1:0] INIT_A_INT = SDP_RD ?
      {INIT_B[H +: HP], INIT_A[H +: HP], INIT_B[H-1:0], INIT_A[H-1:0]} :
      {{HP{1'b0}}, INIT_A[RDA8 +: HP], {H{1'b0}}, INIT_A[H-1:0]};
  localparam [DMAX + PMAX - 1:0] SRVAL_A_INT = SDP_RD ?
      {SRVAL_B[H +: HP], SRVAL_A[H +: HP], SRVAL_B[H-1:0], SRVAL_A[H-1:0]} :
      {{HP{1'b0}}, SRVAL_A[RDA8 +: HP], {H{1'b0}}, SRVAL_A[H-1:0]};
  localparam [H + HP - 1:0] INIT_B_INT = {INIT_B[RDB8 +: HP], INIT_B[H-1:0]};
  localparam [H + HP - 1:0] SRVAL_B_INT = {SRVAL_B[RDB8 +: HP], SRVAL_B[H-1:0]};

  reg [G-1:0] mem [NW];
  reg memp [NP];
  integer i;
  initial begin
    for (i = 0; i < NW; i = i + 1) mem[i] = INIT_DATA[i * G +: G];
    for (i = 0; i < NP; i = i + 1) memp[i] = INIT_PAR[i];
  end

  // Read `dw` data and `pw` parity bits at bit address `addr` (low bits ignored).
  function automatic [DMAX + PMAX - 1:0] rd(input [AW-1:0] addr, input integer dw, input integer pw);
    integer k, base;
    reg [DMAX-1:0] d;
    reg [PMAX-1:0] p;
    d = '0; p = '0;
    base = addr / dw * dw;
    for (k = 0; k < dw / G; k = k + 1) d[k * G +: G] = mem[base / G + k];
    for (k = 0; k < pw; k = k + 1) p[k] = memp[base / 8 + k];
    rd = {p, d};
  endfunction

  // A write: data, parity and per-bit enables of one port, at its bit address.
  wire wr_en_a = !SDP && ena && (|wea);
  wire wr_en_b = enb && (SDP ? (|web) : (|web[HP-1:0]));
  wire [DMAX-1:0] wd_a = {{H{1'b0}}, dina};
  wire [PMAX-1:0] wp_a = {{HP{1'b0}}, dinpa};
  wire [DMAX-1:0] wd_b = (WRITE_WIDTH_B == FULL) ? {dinb, dina} : {{H{1'b0}}, dinb};
  wire [PMAX-1:0] wp_b = (WRITE_WIDTH_B == FULL) ? {dinpb, dinpa} : {{HP{1'b0}}, dinpb};
  wire [PMAX-1:0] we_a = {{HP{1'b0}}, wea};
  wire [PMAX-1:0] we_b = web;
  wire [DMAX-1:0] wm_a, wm_b;
  for (genvar g = 0; g < DMAX; g = g + 1) begin : g_wm
    assign wm_a[g] = we_a[g / 8];
    assign wm_b[g] = we_b[g / 8];
  end

  // Port A: read port (and write port in true dual-port mode).
  localparam integer RDA_P = SDP_RD ? DMAX : RDA, RPA_P = SDP_RD ? PMAX : RPA;
  wire rd_en_a = (WRITE_MODE_A == "NO_CHANGE") ? ena && (!wr_en_a || rstrama) : ena;
  reg [DMAX + PMAX - 1:0] lat_a = INIT_A_INT, reg_a = INIT_A_INT, wfd_a = '0;
  reg wf_a = 1'b0, wf_ev_a = 1'b0;
  reg [AW-1:0] wf_addr_a = '0;
  wire [DMAX + PMAX - 1:0] lat_mux_a = wf_a ? wfd_a : lat_a;
  wire [DMAX + PMAX - 1:0] out_a = (DOA_REG != 0) ? reg_a : lat_mux_a;
  wire rstreg_a = (RSTREG_PRIORITY_A == "RSTREG") ? rstrega : (rstrega && regcea);
  integer ka, kpa;
  always @(posedge clka or posedge glbl.GSR) begin
    if (glbl.GSR) begin
      lat_a <= INIT_A_INT;
      reg_a <= INIT_A_INT;
      wf_a <= 1'b0;
    end else begin
      if (rstreg_a) reg_a <= SRVAL_A_INT;
      else if (regcea) reg_a <= lat_mux_a;
      if (rd_en_a) begin
        if (rstrama) lat_a <= SRVAL_A_INT;
        else lat_a <= rd(addra, RDA_P, RPA_P);
        if (WRITE_MODE_A == "WRITE_FIRST") wf_a <= wr_en_a && !rstrama;
      end
      if (wr_en_a) begin
        if (WRITE_MODE_A == "WRITE_FIRST") begin
          wf_addr_a <= addra;
          wf_ev_a <= ~wf_ev_a;
        end
        for (ka = 0; ka < WDA / G; ka = ka + 1)
          if (wm_a[ka * G]) mem[addra / WDA * WDA / G + ka] <= wd_a[ka * G +: G];
        for (kpa = 0; kpa < WPA; kpa = kpa + 1)
          if (we_a[kpa]) memp[addra / WDA * WDA / 8 + kpa] <= wp_a[kpa];
      end
    end
  end

  // WRITE_FIRST: the read-back of a write, taken once the writes of the clock
  // edge (on both ports) are in the memory, as Vivado's model does.
  always @(posedge wf_ev_a or negedge wf_ev_a) wfd_a <= rd(wf_addr_a, RDA_P, RPA_P);

  // Port B: write port (and read port in true dual-port mode).
  wire rd_en_b = !SDP && ((WRITE_MODE_B == "NO_CHANGE") ? enb && (!wr_en_b || rstramb) : enb);
  reg [H + HP - 1:0] lat_b = INIT_B_INT, reg_b = INIT_B_INT, wfd_b = '0;
  reg wf_b = 1'b0, wf_ev_b = 1'b0;
  reg [AW-1:0] wf_addr_b = '0;
  wire [H + HP - 1:0] lat_mux_b = wf_b ? wfd_b : lat_b;
  wire [H + HP - 1:0] out_b = (DOB_REG != 0) ? reg_b : lat_mux_b;
  wire rstreg_b = (RSTREG_PRIORITY_B == "RSTREG") ? rstregb : (rstregb && regceb);
  reg [DMAX + PMAX - 1:0] rd_b, wrd_b;
  integer kb, kpb;
  always @(posedge clkb or posedge glbl.GSR) begin
    if (glbl.GSR || SDP) begin
      lat_b <= INIT_B_INT;
      reg_b <= INIT_B_INT;
      wf_b <= 1'b0;
    end else begin
      if (rstreg_b) reg_b <= SRVAL_B_INT;
      else if (regceb) reg_b <= lat_mux_b;
      if (rd_en_b) begin
        if (rstramb) lat_b <= SRVAL_B_INT;
        else begin
          rd_b = rd(addrb, RDB, RPB);
          lat_b <= {rd_b[DMAX +: HP], rd_b[H-1:0]};
        end
        if (WRITE_MODE_B == "WRITE_FIRST") wf_b <= wr_en_b && !rstramb;
      end
      if (wr_en_b && WRITE_MODE_B == "WRITE_FIRST") begin
        wf_addr_b <= addrb;
        wf_ev_b <= ~wf_ev_b;
      end
    end
    if (!glbl.GSR && wr_en_b) begin
      for (kb = 0; kb < WDB / G; kb = kb + 1)
        if (wm_b[kb * G]) mem[addrb / WDB * WDB / G + kb] <= wd_b[kb * G +: G];
      for (kpb = 0; kpb < WPB; kpb = kpb + 1)
        if (we_b[kpb]) memp[addrb / WDB * WDB / 8 + kpb] <= wp_b[kpb];
    end
  end

  always @(posedge wf_ev_b or negedge wf_ev_b) begin
    wrd_b = rd(wf_addr_b, RDB, RPB);
    wfd_b <= {wrd_b[DMAX +: HP], wrd_b[H-1:0]};
  end

  assign douta = out_a[H-1:0];
  assign doutpa = out_a[DMAX +: HP];
  assign doutb = SDP_RD ? out_a[H +: H] : out_b[H-1:0];
  assign doutpb = SDP_RD ? out_a[DMAX + HP +: HP] : out_b[H +: HP];
endmodule
