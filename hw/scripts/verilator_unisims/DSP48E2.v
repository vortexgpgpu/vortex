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

`timescale 1ps/1ps

// Zero-delay Verilator model of DSP48E2 for netlist SAIF runs (see README.md).
// Models the multiply-add datapath Vivado infers: the A/B input pipelines
// (AREG/BREG 0-2 with A1/B1 selection by INMODE) and their ACIN/BCIN/ACOUT/BCOUT
// cascade, the C, M and P registers,
// registered or direct OPMODE/ALUMODE/INMODE/CARRYIN controls, the X/Y/Z/W
// muxes with PCIN and the 17-bit shifts, RND, CARRYIN, and every IS_*_INVERTED
// attribute. Not modeled: the pre-adder and D port, ALUMODE other than Z+W+X+Y+CIN,
// carry-in sources other than CARRYIN, SIMD, and the cascade and status pins.
// An unsupported parameter stops the simulation at start-up, an unsupported
// control value or a driven cascade input at the first clock edge it is in
// use, and saif_netlist.py shorten refuses a netlist in which an unmodeled
// output (CARRYOUT, CARRYCASCOUT, MULTSIGNOUT, pattern detect, XOROUT) drives
// a net.
module DSP48E2 #(
  parameter LOC = "UNPLACED",
  parameter integer ACASCREG = 1, parameter integer ADREG = 1, parameter integer ALUMODEREG = 1,
  parameter AMULTSEL = "A", parameter integer AREG = 1, parameter AUTORESET_PATDET = "NO_RESET",
  parameter AUTORESET_PRIORITY = "RESET", parameter A_INPUT = "DIRECT", parameter integer BCASCREG = 1,
  parameter BMULTSEL = "B", parameter integer BREG = 1, parameter B_INPUT = "DIRECT",
  parameter integer CARRYINREG = 1, parameter integer CARRYINSELREG = 1, parameter integer CREG = 1,
  parameter integer DREG = 1, parameter integer INMODEREG = 1,
  parameter [3:0] IS_ALUMODE_INVERTED = 4'b0000, parameter [0:0] IS_CARRYIN_INVERTED = 1'b0,
  parameter [0:0] IS_CLK_INVERTED = 1'b0, parameter [4:0] IS_INMODE_INVERTED = 5'b00000,
  parameter [8:0] IS_OPMODE_INVERTED = 9'b000000000, parameter [0:0] IS_RSTALLCARRYIN_INVERTED = 1'b0,
  parameter [0:0] IS_RSTALUMODE_INVERTED = 1'b0, parameter [0:0] IS_RSTA_INVERTED = 1'b0,
  parameter [0:0] IS_RSTB_INVERTED = 1'b0, parameter [0:0] IS_RSTCTRL_INVERTED = 1'b0,
  parameter [0:0] IS_RSTC_INVERTED = 1'b0, parameter [0:0] IS_RSTD_INVERTED = 1'b0,
  parameter [0:0] IS_RSTINMODE_INVERTED = 1'b0, parameter [0:0] IS_RSTM_INVERTED = 1'b0,
  parameter [0:0] IS_RSTP_INVERTED = 1'b0, parameter [47:0] MASK = 48'h3FFFFFFFFFFF,
  parameter integer MREG = 1, parameter integer OPMODEREG = 1, parameter [47:0] PATTERN = 48'h0,
  parameter PREADDINSEL = "A", parameter integer PREG = 1, parameter [47:0] RND = 48'h0,
  parameter SEL_MASK = "MASK", parameter SEL_PATTERN = "PATTERN", parameter USE_MULT = "MULTIPLY",
  parameter USE_PATTERN_DETECT = "NO_PATDET", parameter USE_SIMD = "ONE48",
  parameter USE_WIDEXOR = "FALSE", parameter XORSIMD = "XOR24_48_96"
) (
  output [29:0] ACOUT, output [17:0] BCOUT, output CARRYCASCOUT, output [3:0] CARRYOUT,
  output MULTSIGNOUT, output OVERFLOW, output [47:0] P, output PATTERNBDETECT, output PATTERNDETECT,
  output [47:0] PCOUT, output UNDERFLOW, output [7:0] XOROUT,
  input [29:0] A, input [29:0] ACIN, input [3:0] ALUMODE, input [17:0] B, input [17:0] BCIN,
  input [47:0] C, input CARRYCASCIN, input CARRYIN, input [2:0] CARRYINSEL,
  input CEA1, input CEA2, input CEAD, input CEALUMODE, input CEB1, input CEB2, input CEC,
  input CECARRYIN, input CECTRL, input CED, input CEINMODE, input CEM, input CEP, input CLK,
  input [26:0] D, input [4:0] INMODE, input MULTSIGNIN, input [8:0] OPMODE, input [47:0] PCIN,
  input RSTA, input RSTALLCARRYIN, input RSTALUMODE, input RSTB, input RSTC, input RSTCTRL,
  input RSTD, input RSTINMODE, input RSTM, input RSTP
);

  // Configuration checks. The pre-adder (AMULTSEL/BMULTSEL = "AD"), SIMD, the
  // dynamic multiplier and the pattern-detect auto-reset are not modeled.
  initial begin
    if (AREG > 2 || BREG > 2 || MREG > 1 || PREG > 1 || CREG > 1 || OPMODEREG > 1 || ALUMODEREG > 1 ||
        CARRYINREG > 1 || CARRYINSELREG > 1 || INMODEREG > 1 ||
        (USE_MULT != "MULTIPLY" && USE_MULT != "NONE") || USE_SIMD != "ONE48" ||
        AMULTSEL != "A" || BMULTSEL != "B" ||
        (A_INPUT != "DIRECT" && A_INPUT != "CASCADE") || (B_INPUT != "DIRECT" && B_INPUT != "CASCADE") ||
        AUTORESET_PATDET != "NO_RESET")
      $fatal(1, "DSP48E2 model: unsupported configuration in %m (see hw/scripts/verilator_unisims/README.md)");
  end

  wire clk = CLK ^ IS_CLK_INVERTED;
  wire gsr = glbl.GSR;
  wire [8:0] opmode_in = OPMODE ^ IS_OPMODE_INVERTED;
  wire [3:0] alumode_in = ALUMODE ^ IS_ALUMODE_INVERTED;
  wire [4:0] inmode_in = INMODE ^ IS_INMODE_INVERTED;
  wire carryin_in = CARRYIN ^ IS_CARRYIN_INVERTED;
  wire rsta = RSTA ^ IS_RSTA_INVERTED, rstb = RSTB ^ IS_RSTB_INVERTED, rstc = RSTC ^ IS_RSTC_INVERTED;
  wire rstm = RSTM ^ IS_RSTM_INVERTED, rstp = RSTP ^ IS_RSTP_INVERTED;
  wire rstctrl = RSTCTRL ^ IS_RSTCTRL_INVERTED, rstalumode = RSTALUMODE ^ IS_RSTALUMODE_INVERTED;
  wire rstinmode = RSTINMODE ^ IS_RSTINMODE_INVERTED, rstcarryin = RSTALLCARRYIN ^ IS_RSTALLCARRYIN_INVERTED;

  // Registers, all synchronous; the global set/reset clears them like UNISIM does.
  reg [29:0] a1_r = 30'h0, a2_r = 30'h0;
  reg [17:0] b1_r = 18'h0, b2_r = 18'h0;
  reg [47:0] c_r = 48'h0, m_r = 48'h0, p_r = 48'h0;
  reg [8:0] opmode_r = 9'h0;
  reg [3:0] alumode_r = 4'h0;
  reg [4:0] inmode_r = 5'h0;
  reg [2:0] carryinsel_r = 3'h0;
  reg carryin_r = 1'b0;

  wire [29:0] a_src = (A_INPUT == "CASCADE") ? ACIN : A;
  wire [17:0] b_src = (B_INPUT == "CASCADE") ? BCIN : B;
  wire [29:0] a_alu = (AREG != 0) ? a2_r : a_src;
  wire [17:0] b_alu = (BREG != 0) ? b2_r : b_src;
  wire [47:0] c_v = (CREG != 0) ? c_r : C;
  wire [8:0] opm = (OPMODEREG != 0) ? opmode_r : opmode_in;
  wire [3:0] alum = (ALUMODEREG != 0) ? alumode_r : alumode_in;
  wire [4:0] inm = (INMODEREG != 0) ? inmode_r : inmode_in;
  wire [2:0] cisel = (CARRYINSELREG != 0) ? carryinsel_r : CARRYINSEL;
  wire cin = (CARRYINREG != 0) ? carryin_r : carryin_in;

  // Multiplier operands: INMODE[0] picks A1 over A2, INMODE[4] B1 over B2 and
  // INMODE[1] zeroes the PREADDINSEL operand; INMODE[3:2] only steer the
  // pre-adder, which does not feed the multiplier with AMULTSEL/BMULTSEL = A/B.
  wire [26:0] a_mul = (PREADDINSEL == "A" && inm[1]) ? 27'h0 : inm[0] ? a1_r[26:0] : a_alu[26:0];
  wire [17:0] b_mul = (PREADDINSEL == "B" && inm[1]) ? 18'h0 : inm[4] ? b1_r : b_alu;
  wire signed [44:0] mult = (USE_MULT == "NONE") ? 45'sh0 : $signed(a_mul) * $signed(b_mul);
  wire [47:0] m48 = {{3{mult[44]}}, mult};
  // The multiplier's two partial products, summed: X and Y both select M.
  wire [47:0] m_v = (MREG != 0) ? m_r : m48;

  reg [47:0] xy, z, w;
  always @* begin
    xy = 48'h0;
    if (opm[3:0] == 4'b0101) xy = m_v;
    else begin
      case (opm[1:0]) 2'b10: xy = p_r; 2'b11: xy = {a_alu, b_alu}; default: ; endcase
      case (opm[3:2]) 2'b10: xy = xy + 48'hFFFFFFFFFFFF; 2'b11: xy = xy + c_v; default: ; endcase
    end
    case (opm[6:4])
      3'b001: z = PCIN;
      3'b010, 3'b100: z = p_r;
      3'b011: z = c_v;
      3'b101: z = {{17{PCIN[47]}}, PCIN[47:17]};
      3'b110, 3'b111: z = {{17{p_r[47]}}, p_r[47:17]};
      default: z = 48'h0;
    endcase
    case (opm[8:7]) 2'b01: w = p_r; 2'b10: w = RND; 2'b11: w = c_v; default: w = 48'h0; endcase
  end
  wire [47:0] alu = z + w + xy + {47'h0, cin};

  always @(posedge clk) begin
    if (gsr || rsta || AREG == 0) a1_r <= 30'h0; else if (CEA1) a1_r <= a_src;
    if (gsr || rsta || AREG == 0) a2_r <= 30'h0; else if (CEA2) a2_r <= (AREG == 2) ? a1_r : a_src;
    if (gsr || rstb || BREG == 0) b1_r <= 18'h0; else if (CEB1) b1_r <= b_src;
    if (gsr || rstb) b2_r <= 18'h0; else if (CEB2) b2_r <= (BREG == 2) ? b1_r : b_src;
    if (gsr || rstc || CREG == 0) c_r <= 48'h0; else if (CEC) c_r <= C;
    if (gsr || rstm || MREG == 0) m_r <= 48'h0; else if (CEM) m_r <= m48;
    if (gsr || rstp) p_r <= 48'h0; else if (CEP && PREG != 0) p_r <= alu;
    if (gsr || rstctrl) begin opmode_r <= 9'h0; carryinsel_r <= 3'h0; end
    else if (CECTRL) begin opmode_r <= opmode_in; carryinsel_r <= CARRYINSEL; end
    if (gsr || rstalumode) alumode_r <= 4'h0; else if (CEALUMODE) alumode_r <= alumode_in;
    if (gsr || rstinmode || INMODEREG == 0) inmode_r <= 5'h0; else if (CEINMODE) inmode_r <= inmode_in;
    if (gsr || rstcarryin) carryin_r <= 1'b0; else if (CECARRYIN) carryin_r <= carryin_in;
  end

  // Run-time checks on the values in use at each clock edge.
  always @(posedge clk) if (!gsr) begin
    if (alum != 4'b0 || cisel != 3'b0)
      $fatal(1, "DSP48E2 model: unsupported ALUMODE %b / CARRYINSEL %b in %m", alum, cisel);
    if (CARRYCASCIN != 1'b0 || MULTSIGNIN != 1'b0)
      $fatal(1, "DSP48E2 model: CARRYCASCIN/MULTSIGNIN driven in %m");
    if ((opm[1:0] == 2'b01) != (opm[3:2] == 2'b01))
      $fatal(1, "DSP48E2 model: OPMODE %b selects M in only one of X/Y in %m", opm);
    if (PREG == 0 && (opm[1:0] == 2'b10 || opm[6:4] == 3'b010 || opm[6:4] == 3'b100 ||
                      opm[6:4] == 3'b110 || opm[6:4] == 3'b111 || opm[8:7] == 2'b01))
      $fatal(1, "DSP48E2 model: P feedback without PREG in %m");
  end

  assign P = (PREG != 0) ? p_r : alu;
  assign PCOUT = P;
  // The cascade outputs: the multiplier operand, or the first stage of a
  // two-stage pipeline (ACASCREG/BCASCREG 1 with AREG/BREG 2).
  assign ACOUT = (ACASCREG == AREG) ? a_alu : a1_r;
  assign BCOUT = (BCASCREG == BREG) ? b_alu : b1_r;
  // Not modeled. saif_netlist.py refuses a netlist in which any of these drives
  // a net (only NLW_*_UNCONNECTED is accepted), so the zeros are never observed.
  assign CARRYCASCOUT = 1'b0; assign CARRYOUT = 4'h0;
  assign MULTSIGNOUT = 1'b0; assign OVERFLOW = 1'b0; assign UNDERFLOW = 1'b0;
  assign PATTERNBDETECT = 1'b0; assign PATTERNDETECT = 1'b0; assign XOROUT = 8'h0;
endmodule
