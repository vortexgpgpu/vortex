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

// DSP48E2: Three-DSP cascade: ACOUT/BCOUT/PCOUT/CARRYCASCOUT/MULTSIGNOUT of each stage feed
// ACIN/BCIN/PCIN/CARRYCASCIN/MULTSIGNIN of the next; the last stage is combinational.

`timescale 1ns/1ps
module tb;
  localparam N = 3;

  reg [63:0] seed = 64'h082EFA98EC4E6C89;
  function bit [63:0] rnd();
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
  endfunction

  reg clk = 1'b0;
  reg [29:0] A [N], ACIN0;
  reg [17:0] B [N], BCIN0;
  reg [47:0] C [N], PCIN0;
  reg [26:0] D [N];
  reg [8:0] OPMODE [N];
  reg [3:0] ALUMODE [N];
  reg [4:0] INMODE [N];
  reg [2:0] CARRYINSEL [N];
  reg CARRYIN [N], CCIN0, MSIN0;
  reg [12:0] CE [N];
  reg [9:0] RST [N];

  wire [29:0] r_ACIN [N], r_ACOUT [N];
  wire [17:0] r_BCIN [N], r_BCOUT [N];
  wire [47:0] r_PCIN [N], r_PCOUT [N], r_P [N];
  wire [3:0] r_CO [N];
  wire [7:0] r_XOR [N];
  wire r_CCIN [N], r_CCOUT [N], r_MSIN [N], r_MSOUT [N], r_OVF [N], r_UNF [N], r_PD [N], r_PBD [N];
  assign r_ACIN[0] = ACIN0;
  assign r_BCIN[0] = BCIN0;
  assign r_PCIN[0] = PCIN0;
  assign r_CCIN[0] = CCIN0;
  assign r_MSIN[0] = MSIN0;
  assign r_ACIN[1] = r_ACOUT[0];
  assign r_BCIN[1] = r_BCOUT[0];
  assign r_PCIN[1] = r_PCOUT[0];
  assign r_CCIN[1] = r_CCOUT[0];
  assign r_MSIN[1] = r_MSOUT[0];
  assign r_ACIN[2] = r_ACOUT[1];
  assign r_BCIN[2] = r_BCOUT[1];
  assign r_PCIN[2] = r_PCOUT[1];
  assign r_CCIN[2] = r_CCOUT[1];
  assign r_MSIN[2] = r_MSOUT[1];

  wire [29:0] m_ACIN [N], m_ACOUT [N];
  wire [17:0] m_BCIN [N], m_BCOUT [N];
  wire [47:0] m_PCIN [N], m_PCOUT [N], m_P [N];
  wire [3:0] m_CO [N];
  wire [7:0] m_XOR [N];
  wire m_CCIN [N], m_CCOUT [N], m_MSIN [N], m_MSOUT [N], m_OVF [N], m_UNF [N], m_PD [N], m_PBD [N];
  assign m_ACIN[0] = ACIN0;
  assign m_BCIN[0] = BCIN0;
  assign m_PCIN[0] = PCIN0;
  assign m_CCIN[0] = CCIN0;
  assign m_MSIN[0] = MSIN0;
  assign m_ACIN[1] = m_ACOUT[0];
  assign m_BCIN[1] = m_BCOUT[0];
  assign m_PCIN[1] = m_PCOUT[0];
  assign m_CCIN[1] = m_CCOUT[0];
  assign m_MSIN[1] = m_MSOUT[0];
  assign m_ACIN[2] = m_ACOUT[1];
  assign m_BCIN[2] = m_BCOUT[1];
  assign m_PCIN[2] = m_PCOUT[1];
  assign m_CCIN[2] = m_CCOUT[1];
  assign m_MSIN[2] = m_MSOUT[1];

  DSP48E2 #(
      .AREG(1), .BREG(1), .ACASCREG(1), .BCASCREG(1), .MREG(1), .PREG(1)) r0 (
    .A(A[0]), .ACIN(r_ACIN[0]), .ALUMODE(ALUMODE[0]), .B(B[0]), .BCIN(r_BCIN[0]), .C(C[0]),
    .CARRYCASCIN(r_CCIN[0]), .CARRYIN(CARRYIN[0]), .CARRYINSEL(CARRYINSEL[0]), .CLK(clk), .D(D[0]),
    .INMODE(INMODE[0]), .MULTSIGNIN(r_MSIN[0]), .OPMODE(OPMODE[0]), .PCIN(r_PCIN[0]),
    .CEA1(CE[0][0]), .CEA2(CE[0][1]), .CEAD(CE[0][2]), .CEALUMODE(CE[0][3]), .CEB1(CE[0][4]),
    .CEB2(CE[0][5]), .CEC(CE[0][6]), .CECARRYIN(CE[0][7]), .CECTRL(CE[0][8]), .CED(CE[0][9]),
    .CEINMODE(CE[0][10]), .CEM(CE[0][11]), .CEP(CE[0][12]),
    .RSTA(RST[0][0]), .RSTALLCARRYIN(RST[0][1]), .RSTALUMODE(RST[0][2]), .RSTB(RST[0][3]), .RSTC(RST[0][4]),
    .RSTCTRL(RST[0][5]), .RSTD(RST[0][6]), .RSTINMODE(RST[0][7]), .RSTM(RST[0][8]), .RSTP(RST[0][9]),
    .ACOUT(r_ACOUT[0]), .BCOUT(r_BCOUT[0]), .CARRYCASCOUT(r_CCOUT[0]), .CARRYOUT(r_CO[0]),
    .MULTSIGNOUT(r_MSOUT[0]), .OVERFLOW(r_OVF[0]), .P(r_P[0]), .PATTERNBDETECT(r_PBD[0]),
    .PATTERNDETECT(r_PD[0]), .PCOUT(r_PCOUT[0]), .UNDERFLOW(r_UNF[0]), .XOROUT(r_XOR[0]));

  VXM_DSP48E2 #(
      .AREG(1), .BREG(1), .ACASCREG(1), .BCASCREG(1), .MREG(1), .PREG(1)) m0 (
    .A(A[0]), .ACIN(m_ACIN[0]), .ALUMODE(ALUMODE[0]), .B(B[0]), .BCIN(m_BCIN[0]), .C(C[0]),
    .CARRYCASCIN(m_CCIN[0]), .CARRYIN(CARRYIN[0]), .CARRYINSEL(CARRYINSEL[0]), .CLK(clk), .D(D[0]),
    .INMODE(INMODE[0]), .MULTSIGNIN(m_MSIN[0]), .OPMODE(OPMODE[0]), .PCIN(m_PCIN[0]),
    .CEA1(CE[0][0]), .CEA2(CE[0][1]), .CEAD(CE[0][2]), .CEALUMODE(CE[0][3]), .CEB1(CE[0][4]),
    .CEB2(CE[0][5]), .CEC(CE[0][6]), .CECARRYIN(CE[0][7]), .CECTRL(CE[0][8]), .CED(CE[0][9]),
    .CEINMODE(CE[0][10]), .CEM(CE[0][11]), .CEP(CE[0][12]),
    .RSTA(RST[0][0]), .RSTALLCARRYIN(RST[0][1]), .RSTALUMODE(RST[0][2]), .RSTB(RST[0][3]), .RSTC(RST[0][4]),
    .RSTCTRL(RST[0][5]), .RSTD(RST[0][6]), .RSTINMODE(RST[0][7]), .RSTM(RST[0][8]), .RSTP(RST[0][9]),
    .ACOUT(m_ACOUT[0]), .BCOUT(m_BCOUT[0]), .CARRYCASCOUT(m_CCOUT[0]), .CARRYOUT(m_CO[0]),
    .MULTSIGNOUT(m_MSOUT[0]), .OVERFLOW(m_OVF[0]), .P(m_P[0]), .PATTERNBDETECT(m_PBD[0]),
    .PATTERNDETECT(m_PD[0]), .PCOUT(m_PCOUT[0]), .UNDERFLOW(m_UNF[0]), .XOROUT(m_XOR[0]));

  DSP48E2 #(
      .A_INPUT("CASCADE"), .B_INPUT("CASCADE"), .AREG(2), .BREG(2), .ACASCREG(2), .BCASCREG(1), .MREG(1),
      .PREG(1)) r1 (
    .A(A[1]), .ACIN(r_ACIN[1]), .ALUMODE(ALUMODE[1]), .B(B[1]), .BCIN(r_BCIN[1]), .C(C[1]),
    .CARRYCASCIN(r_CCIN[1]), .CARRYIN(CARRYIN[1]), .CARRYINSEL(CARRYINSEL[1]), .CLK(clk), .D(D[1]),
    .INMODE(INMODE[1]), .MULTSIGNIN(r_MSIN[1]), .OPMODE(OPMODE[1]), .PCIN(r_PCIN[1]),
    .CEA1(CE[1][0]), .CEA2(CE[1][1]), .CEAD(CE[1][2]), .CEALUMODE(CE[1][3]), .CEB1(CE[1][4]),
    .CEB2(CE[1][5]), .CEC(CE[1][6]), .CECARRYIN(CE[1][7]), .CECTRL(CE[1][8]), .CED(CE[1][9]),
    .CEINMODE(CE[1][10]), .CEM(CE[1][11]), .CEP(CE[1][12]),
    .RSTA(RST[1][0]), .RSTALLCARRYIN(RST[1][1]), .RSTALUMODE(RST[1][2]), .RSTB(RST[1][3]), .RSTC(RST[1][4]),
    .RSTCTRL(RST[1][5]), .RSTD(RST[1][6]), .RSTINMODE(RST[1][7]), .RSTM(RST[1][8]), .RSTP(RST[1][9]),
    .ACOUT(r_ACOUT[1]), .BCOUT(r_BCOUT[1]), .CARRYCASCOUT(r_CCOUT[1]), .CARRYOUT(r_CO[1]),
    .MULTSIGNOUT(r_MSOUT[1]), .OVERFLOW(r_OVF[1]), .P(r_P[1]), .PATTERNBDETECT(r_PBD[1]),
    .PATTERNDETECT(r_PD[1]), .PCOUT(r_PCOUT[1]), .UNDERFLOW(r_UNF[1]), .XOROUT(r_XOR[1]));

  VXM_DSP48E2 #(
      .A_INPUT("CASCADE"), .B_INPUT("CASCADE"), .AREG(2), .BREG(2), .ACASCREG(2), .BCASCREG(1), .MREG(1),
      .PREG(1)) m1 (
    .A(A[1]), .ACIN(m_ACIN[1]), .ALUMODE(ALUMODE[1]), .B(B[1]), .BCIN(m_BCIN[1]), .C(C[1]),
    .CARRYCASCIN(m_CCIN[1]), .CARRYIN(CARRYIN[1]), .CARRYINSEL(CARRYINSEL[1]), .CLK(clk), .D(D[1]),
    .INMODE(INMODE[1]), .MULTSIGNIN(m_MSIN[1]), .OPMODE(OPMODE[1]), .PCIN(m_PCIN[1]),
    .CEA1(CE[1][0]), .CEA2(CE[1][1]), .CEAD(CE[1][2]), .CEALUMODE(CE[1][3]), .CEB1(CE[1][4]),
    .CEB2(CE[1][5]), .CEC(CE[1][6]), .CECARRYIN(CE[1][7]), .CECTRL(CE[1][8]), .CED(CE[1][9]),
    .CEINMODE(CE[1][10]), .CEM(CE[1][11]), .CEP(CE[1][12]),
    .RSTA(RST[1][0]), .RSTALLCARRYIN(RST[1][1]), .RSTALUMODE(RST[1][2]), .RSTB(RST[1][3]), .RSTC(RST[1][4]),
    .RSTCTRL(RST[1][5]), .RSTD(RST[1][6]), .RSTINMODE(RST[1][7]), .RSTM(RST[1][8]), .RSTP(RST[1][9]),
    .ACOUT(m_ACOUT[1]), .BCOUT(m_BCOUT[1]), .CARRYCASCOUT(m_CCOUT[1]), .CARRYOUT(m_CO[1]),
    .MULTSIGNOUT(m_MSOUT[1]), .OVERFLOW(m_OVF[1]), .P(m_P[1]), .PATTERNBDETECT(m_PBD[1]),
    .PATTERNDETECT(m_PD[1]), .PCOUT(m_PCOUT[1]), .UNDERFLOW(m_UNF[1]), .XOROUT(m_XOR[1]));

  DSP48E2 #(
      .A_INPUT("CASCADE"), .B_INPUT("CASCADE"), .AREG(0), .BREG(0), .ACASCREG(0), .BCASCREG(0), .MREG(1),
      .PREG(0), .CREG(0), .INMODEREG(0), .OPMODEREG(0), .ALUMODEREG(0), .CARRYINREG(0), .CARRYINSELREG(0)) r2 (
    .A(A[2]), .ACIN(r_ACIN[2]), .ALUMODE(ALUMODE[2]), .B(B[2]), .BCIN(r_BCIN[2]), .C(C[2]),
    .CARRYCASCIN(r_CCIN[2]), .CARRYIN(CARRYIN[2]), .CARRYINSEL(CARRYINSEL[2]), .CLK(clk), .D(D[2]),
    .INMODE(INMODE[2]), .MULTSIGNIN(r_MSIN[2]), .OPMODE(OPMODE[2]), .PCIN(r_PCIN[2]),
    .CEA1(CE[2][0]), .CEA2(CE[2][1]), .CEAD(CE[2][2]), .CEALUMODE(CE[2][3]), .CEB1(CE[2][4]),
    .CEB2(CE[2][5]), .CEC(CE[2][6]), .CECARRYIN(CE[2][7]), .CECTRL(CE[2][8]), .CED(CE[2][9]),
    .CEINMODE(CE[2][10]), .CEM(CE[2][11]), .CEP(CE[2][12]),
    .RSTA(RST[2][0]), .RSTALLCARRYIN(RST[2][1]), .RSTALUMODE(RST[2][2]), .RSTB(RST[2][3]), .RSTC(RST[2][4]),
    .RSTCTRL(RST[2][5]), .RSTD(RST[2][6]), .RSTINMODE(RST[2][7]), .RSTM(RST[2][8]), .RSTP(RST[2][9]),
    .ACOUT(r_ACOUT[2]), .BCOUT(r_BCOUT[2]), .CARRYCASCOUT(r_CCOUT[2]), .CARRYOUT(r_CO[2]),
    .MULTSIGNOUT(r_MSOUT[2]), .OVERFLOW(r_OVF[2]), .P(r_P[2]), .PATTERNBDETECT(r_PBD[2]),
    .PATTERNDETECT(r_PD[2]), .PCOUT(r_PCOUT[2]), .UNDERFLOW(r_UNF[2]), .XOROUT(r_XOR[2]));

  VXM_DSP48E2 #(
      .A_INPUT("CASCADE"), .B_INPUT("CASCADE"), .AREG(0), .BREG(0), .ACASCREG(0), .BCASCREG(0), .MREG(1),
      .PREG(0), .CREG(0), .INMODEREG(0), .OPMODEREG(0), .ALUMODEREG(0), .CARRYINREG(0), .CARRYINSELREG(0)) m2 (
    .A(A[2]), .ACIN(m_ACIN[2]), .ALUMODE(ALUMODE[2]), .B(B[2]), .BCIN(m_BCIN[2]), .C(C[2]),
    .CARRYCASCIN(m_CCIN[2]), .CARRYIN(CARRYIN[2]), .CARRYINSEL(CARRYINSEL[2]), .CLK(clk), .D(D[2]),
    .INMODE(INMODE[2]), .MULTSIGNIN(m_MSIN[2]), .OPMODE(OPMODE[2]), .PCIN(m_PCIN[2]),
    .CEA1(CE[2][0]), .CEA2(CE[2][1]), .CEAD(CE[2][2]), .CEALUMODE(CE[2][3]), .CEB1(CE[2][4]),
    .CEB2(CE[2][5]), .CEC(CE[2][6]), .CECARRYIN(CE[2][7]), .CECTRL(CE[2][8]), .CED(CE[2][9]),
    .CEINMODE(CE[2][10]), .CEM(CE[2][11]), .CEP(CE[2][12]),
    .RSTA(RST[2][0]), .RSTALLCARRYIN(RST[2][1]), .RSTALUMODE(RST[2][2]), .RSTB(RST[2][3]), .RSTC(RST[2][4]),
    .RSTCTRL(RST[2][5]), .RSTD(RST[2][6]), .RSTINMODE(RST[2][7]), .RSTM(RST[2][8]), .RSTP(RST[2][9]),
    .ACOUT(m_ACOUT[2]), .BCOUT(m_BCOUT[2]), .CARRYCASCOUT(m_CCOUT[2]), .CARRYOUT(m_CO[2]),
    .MULTSIGNOUT(m_MSOUT[2]), .OVERFLOW(m_OVF[2]), .P(m_P[2]), .PATTERNBDETECT(m_PBD[2]),
    .PATTERNDETECT(m_PD[2]), .PCOUT(m_PCOUT[2]), .UNDERFLOW(m_UNF[2]), .XOROUT(m_XOR[2]));

  // A random OPMODE/CARRYINSEL pair the model accepts: X and Y select M together, not
  // with CARRYINSEL=010; no_p excludes P feedback (PREG=0), no_ab X=A:B (USE_MULT=MULTIPLY
  // without enough registers), no_m the multiplier.
  task automatic ctrl(input bit no_p, input bit no_ab, input bit no_m, output bit [8:0] op, output bit [2:0] ci);
    bit [1:0] xs, ys, ws;
    bit [2:0] zs;
    do begin
      xs = rnd();
      ys = rnd();
      zs = rnd();
      ws = rnd();
      ci = rnd();
    end while ((xs == 1) != (ys == 1) || (xs == 1 && (no_m || ci == 2)) || (no_ab && xs == 3) ||
               (no_p && (xs == 2 || zs == 2 || zs == 4 || zs >= 6 || ws == 1 || ci == 4 || ci == 5 || ci == 7)));
    op = {ws, zs, ys, xs};
  endtask

  task drive();
    bit [8:0] op;
    bit [2:0] ci;
    ACIN0 = rnd();
    BCIN0 = rnd();
    PCIN0 = rnd();
    CCIN0 = rnd();
    MSIN0 = rnd();
    for (int s = 0; s < N; s++) begin
      A[s] = rnd();
      B[s] = rnd();
      C[s] = rnd();
      D[s] = rnd();
      INMODE[s] = rnd();
      CARRYIN[s] = rnd();
      for (int i = 0; i < 13; i++) CE[s][i] = (rnd() % 8) != 0;
      for (int i = 0; i < 10; i++) RST[s][i] = (rnd() % 64) == 0;
    end
    ctrl(0, 0, 0, op, ci);
    OPMODE[0] = op;
    CARRYINSEL[0] = ci;
    ALUMODE[0] = rnd();
    ctrl(0, 0, 0, op, ci);
    OPMODE[1] = op;
    CARRYINSEL[1] = ci;
    ALUMODE[1] = rnd();
    ctrl(1, 1, 0, op, ci);
    OPMODE[2] = op;
    CARRYINSEL[2] = ci;
    ALUMODE[2] = rnd();
  endtask

  // CARRYOUT[2:0] (USE_SIMD=ONE48), OVERFLOW and UNDERFLOW (no pattern detector) are X in UNISIM.
  function bit differ(int s);
    return {r_P[s], r_PCOUT[s], r_ACOUT[s], r_BCOUT[s], r_CCOUT[s], r_CO[s][3], r_MSOUT[s],
            r_PD[s], r_PBD[s], r_XOR[s]}
       !== {m_P[s], m_PCOUT[s], m_ACOUT[s], m_BCOUT[s], m_CCOUT[s], m_CO[s][3], m_MSOUT[s],
            m_PD[s], m_PBD[s], m_XOR[s]};
  endfunction

  int cycles, mismatches = 0;
  initial begin
    if (!$value$plusargs("CYCLES=%d", cycles)) cycles = 200000;
    drive();
    while (glbl.GSR !== 1'b0) begin
      #5 clk = 1'b1;
      #5 clk = 1'b0;
      drive();
    end
    for (int i = 0; i < cycles; i++) begin
      #2 drive();
      #3 clk = 1'b1;
      #3 for (int s = 0; s < N; s++) begin
        if (differ(s)) begin
          if (mismatches < 10) begin
            $write("mismatch cycle %0d stage %0d (ref/model): P %h/%h ACOUT %h/%h BCOUT %h/%h ",
                   i, s, r_P[s], m_P[s], r_ACOUT[s], m_ACOUT[s], r_BCOUT[s], m_BCOUT[s]);
            $display("CCOUT %b/%b CO3 %b/%b MSOUT %b/%b PD %b%b/%b%b", r_CCOUT[s], m_CCOUT[s],
                     r_CO[s][3], m_CO[s][3], r_MSOUT[s], m_MSOUT[s], r_PD[s], r_PBD[s], m_PD[s], m_PBD[s]);
          end
          mismatches++;
        end
      end
      #2 clk = 1'b0;
    end
    $display("EQUIV dsp48e2_cascade cycles=%0d mismatches=%0d", cycles, mismatches);
    $finish;
  end
endmodule
