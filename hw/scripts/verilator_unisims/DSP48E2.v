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

// Zero-delay Verilator model of DSP48E2 (UG579) for netlist SAIF runs (see README.md).
// Cycle-exact against the Vivado UNISIM model for USE_SIMD="ONE48" without the pattern
// detector or wide XOR. Every other setting, and every input combination the hardware
// leaves undefined, stops the simulation with a fatal error naming the instance.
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
  localparam A_CASC = (A_INPUT == "CASCADE"), B_CASC = (B_INPUT == "CASCADE");
  localparam AMUL_AD = (AMULTSEL == "AD"), BMUL_AD = (BMULTSEL == "AD"), PRE_B = (PREADDINSEL == "B");
  localparam NO_MULT = (USE_MULT == "NONE");
  localparam PREADD = (AMUL_AD || BMUL_AD) && !NO_MULT;
  localparam [43:0] UMASK = {22{2'b01}};

  initial begin
    if (!(AREG >= 0 && AREG <= 2 && BREG >= 0 && BREG <= 2 &&
          (AREG == 2 ? (ACASCREG == 1 || ACASCREG == 2) : ACASCREG == AREG) &&
          (BREG == 2 ? (BCASCREG == 1 || BCASCREG == 2) : BCASCREG == BREG) &&
          ADREG >= 0 && ADREG <= 1 && ALUMODEREG >= 0 && ALUMODEREG <= 1 &&
          CARRYINREG >= 0 && CARRYINREG <= 1 && CARRYINSELREG >= 0 && CARRYINSELREG <= 1 &&
          CREG >= 0 && CREG <= 1 && DREG >= 0 && DREG <= 1 && INMODEREG >= 0 && INMODEREG <= 1 &&
          MREG >= 0 && MREG <= 1 && OPMODEREG >= 0 && OPMODEREG <= 1 && PREG >= 0 && PREG <= 1 &&
          (A_INPUT == "DIRECT" || A_CASC) && (B_INPUT == "DIRECT" || B_CASC) &&
          (AMULTSEL == "A" || AMUL_AD) && (BMULTSEL == "B" || BMUL_AD) &&
          (PREADDINSEL == "A" || PRE_B) && (AUTORESET_PRIORITY == "RESET" || AUTORESET_PRIORITY == "CEP") &&
          (SEL_MASK == "MASK" || SEL_MASK == "C" || SEL_MASK == "ROUNDING_MODE1" || SEL_MASK == "ROUNDING_MODE2") &&
          (SEL_PATTERN == "PATTERN" || SEL_PATTERN == "C") && (XORSIMD == "XOR24_48_96" || XORSIMD == "XOR12") &&
          (USE_MULT == "MULTIPLY" || USE_MULT == "DYNAMIC" || NO_MULT) && !(NO_MULT && MREG != 0)))
      $fatal(1, "DSP48E2 model: illegal attribute combination in %m");
    // OVERFLOW, UNDERFLOW and CARRYOUT[2:0] carry data only with these features (UNISIM drives
    // X without them), so rejecting the features is what makes tying those outputs to 0 safe.
    if (USE_SIMD != "ONE48" || USE_PATTERN_DETECT != "NO_PATDET" || USE_WIDEXOR != "FALSE" ||
        AUTORESET_PATDET != "NO_RESET")
      $fatal(1, "DSP48E2 model: USE_SIMD/USE_PATTERN_DETECT/USE_WIDEXOR/AUTORESET_PATDET not modeled in %m");
  end

  wire gsr = glbl.GSR;
  wire clk = CLK ^ IS_CLK_INVERTED;
  wire [4:0] inmode_i = INMODE ^ IS_INMODE_INVERTED;
  wire [8:0] opmode_i = OPMODE ^ IS_OPMODE_INVERTED;
  wire [3:0] alumode_i = ALUMODE ^ IS_ALUMODE_INVERTED;
  wire carryin_i = CARRYIN ^ IS_CARRYIN_INVERTED;
  wire rsta = gsr | (RSTA ^ IS_RSTA_INVERTED), rstb = gsr | (RSTB ^ IS_RSTB_INVERTED);
  wire rstc = gsr | (RSTC ^ IS_RSTC_INVERTED), rstd = gsr | (RSTD ^ IS_RSTD_INVERTED);
  wire rstm = gsr | (RSTM ^ IS_RSTM_INVERTED), rstp = gsr | (RSTP ^ IS_RSTP_INVERTED);
  wire rstinmode = gsr | (RSTINMODE ^ IS_RSTINMODE_INVERTED);
  wire rstctrl = gsr | (RSTCTRL ^ IS_RSTCTRL_INVERTED);
  wire rstalumode = gsr | (RSTALUMODE ^ IS_RSTALUMODE_INVERTED);
  wire rstcarry = gsr | (RSTALLCARRYIN ^ IS_RSTALLCARRYIN_INVERTED);

  // The first A/B stage exists only with AREG/BREG != 0; it also feeds INMODE[0]/[4].
  wire [29:0] a_in = A_CASC ? ACIN : A;
  wire [17:0] b_in = B_CASC ? BCIN : B;
  reg [29:0] a1 = 0, a2 = 0;
  reg [17:0] b1 = 0, b2 = 0;
  always @(posedge clk) begin
    if (rsta || AREG == 0) begin a1 <= 0; a2 <= 0; end
    else begin
      if (CEA1) a1 <= a_in;
      if (CEA2) a2 <= (AREG == 2) ? a1 : a_in;
    end
    if (rstb || BREG == 0) begin b1 <= 0; b2 <= 0; end
    else begin
      if (CEB1) b1 <= b_in;
      if (CEB2) b2 <= (BREG == 2) ? b1 : b_in;
    end
  end
  wire [29:0] a_alu = (AREG == 0) ? a_in : a2;
  wire [17:0] b_alu = (BREG == 0) ? b_in : b2;
  assign ACOUT = (ACASCREG == AREG) ? a_alu : a1;
  assign BCOUT = (BCASCREG == BREG) ? b_alu : b1;

  // DREG/ADREG only take effect when the pre-adder feeds the multiplier.
  reg [4:0] inmode_r = 0;
  reg [26:0] d_r = 0, ad_r = 0;
  wire [4:0] inm = (INMODEREG != 0) ? inmode_r : inmode_i;
  wire [26:0] a_sel = (!PRE_B && inm[1]) ? 27'h0 : inm[0] ? a1[26:0] : a_alu[26:0];
  wire [17:0] b_sel = (PRE_B && inm[1]) ? 18'h0 : inm[4] ? b1 : b_alu;
  wire [26:0] d_v = (PREADD && DREG != 0) ? d_r : D;
  wire [26:0] d_g = inm[2] ? d_v : 27'h0;
  wire [26:0] pre_ab = PRE_B ? {{9{b_sel[17]}}, b_sel} : a_sel;
  wire [26:0] ad_in = inm[3] ? d_g - pre_ab : d_g + pre_ab;
  wire [26:0] ad_v = (PREADD && ADREG != 0) ? ad_r : ad_in;
  always @(posedge clk) begin
    if (rstinmode) inmode_r <= 0; else if (CEINMODE) inmode_r <= inmode_i;
    if (rstd) begin d_r <= 0; ad_r <= 0; end
    else begin
      if (CED) d_r <= D;
      if (CEAD) ad_r <= ad_in;
    end
  end

  // The product is kept as the two partial products U and V that X and Y add up;
  // their encoding is what CARRYOUT, CARRYCASCOUT and MULTSIGNOUT see.
  wire [26:0] mx = AMUL_AD ? ad_v : a_sel;
  wire [17:0] my = BMUL_AD ? ad_v[17:0] : b_sel;
  wire [44:0] prod = {{18{mx[26]}}, mx} * {{27{my[17]}}, my};
  wire [44:0] m = NO_MULT ? 45'h0 : prod;
  wire [44:0] u_in = {1'b1, m[43:0] & UMASK};
  wire [44:0] v_in = {~m[44], m[43:0] & ~UMASK};
  wire mc_in = ~(mx[26] ^ my[17]);
  reg [44:0] u_r = 0, v_r = 0;
  reg mc_r = 0;
  always @(posedge clk) begin
    if (rstm) begin u_r <= 0; v_r <= 0; end
    else if (CEM) begin u_r <= u_in; v_r <= v_in; end
    if (rstcarry) mc_r <= 0; else if (CEM) mc_r <= mc_in;
  end
  wire [44:0] u = (MREG != 0) ? u_r : u_in;
  wire [44:0] v = (MREG != 0) ? v_r : v_in;
  wire mc = (MREG != 0) ? mc_r : mc_in;

  reg [47:0] c_r = 0;
  reg [8:0] opmode_r = 0;
  reg [2:0] carryinsel_r = 0;
  reg [3:0] alumode_r = 0;
  reg carryin_r = 0;
  always @(posedge clk) begin
    if (rstc) c_r <= 0; else if (CEC) c_r <= C;
    if (rstctrl) begin opmode_r <= 0; carryinsel_r <= 0; end
    else if (CECTRL) begin opmode_r <= opmode_i; carryinsel_r <= CARRYINSEL; end
    if (rstalumode) alumode_r <= 0; else if (CEALUMODE) alumode_r <= alumode_i;
    if (rstcarry) carryin_r <= 0; else if (CECARRYIN) carryin_r <= carryin_i;
  end
  wire [47:0] c_v = (CREG != 0) ? c_r : C;
  wire [8:0] opm = (OPMODEREG != 0) ? opmode_r : opmode_i;
  wire [2:0] cis = (CARRYINSELREG != 0) ? carryinsel_r : CARRYINSEL;
  wire [3:0] alm = (ALUMODEREG != 0) ? alumode_r : alumode_i;
  wire cyin = (CARRYINREG != 0) ? carryin_r : carryin_i;

  reg [47:0] p_r = 0;
  reg cout_r = 0, ccout_r = 0, msign_r = 0, pdet_r = 0;

  reg [47:0] w, x, y, z;
  reg cin;
  always @* begin
    case (opm[8:7])
      2'b00: w = 48'h0;
      2'b01: w = p_r;
      2'b10: w = RND;
      default: w = c_v;
    endcase
    case (opm[1:0])
      2'b00: x = (opm[6:4] == 3'b100) ? {46'h0, MULTSIGNIN, 1'b0} : 48'h0;
      2'b01: x = {{3{u[44]}}, u};
      2'b10: x = p_r;
      default: x = {a_alu, b_alu};
    endcase
    case (opm[3:2])
      2'b00: y = 48'h0;
      2'b01: y = {3'b000, v};
      2'b10: y = {48{1'b1}};
      default: y = c_v;
    endcase
    case (opm[6:4])
      3'b000: z = 48'h0;
      3'b001: z = PCIN;
      3'b010, 3'b100: z = p_r;
      3'b011: z = c_v;
      3'b101: z = {{17{PCIN[47]}}, PCIN[47:17]};
      default: z = {{17{p_r[47]}}, p_r[47:17]};
    endcase
    case (cis)
      3'd0: cin = cyin;
      3'd1: cin = ~PCIN[47];
      3'd2: cin = CARRYCASCIN;
      3'd3: cin = PCIN[47];
      3'd4: cin = ccout_r;
      3'd5: cin = ~p_r[47];
      3'd6: cin = mc;
      default: cin = p_r[47];
    endcase
  end

  // A carry-save stage over X, Y and Z (inverted by ALUMODE[0]) whose sum and carry
  // vectors ALUMODE[3:2] repurpose for the logic modes, then the adder with W and CIN.
  wire logic_op = alm[3] | alm[2];
  wire [47:0] zi = z ^ {48{alm[0]}};
  wire [47:0] cs_s = x ^ y ^ zi;
  wire [47:0] cs_c = (x & y) | (x & zi) | (y & zi);
  wire [47:0] sm = alm[3] ? cs_c : cs_s;
  wire [47:0] cm = alm[2] ? 48'h0 : cs_c;
  wire [49:0] t = {2'b00, sm} + {2'b00, w} + {1'b0, cm, 1'b0} + {49'h0, cin & ~logic_op};
  wire [47:0] alu = t[47:0] ^ {48{alm[1]}};
  wire cout = t[48] ^ (alm[1] & alm[0]);

  always @(posedge clk) begin
    if (rstp) begin p_r <= 0; cout_r <= 0; ccout_r <= 0; msign_r <= 0; pdet_r <= 0; end
    else if (CEP && PREG != 0) begin
      p_r <= alu; cout_r <= cout; ccout_r <= t[48]; msign_r <= t[49]; pdet_r <= 1'b1;
    end
  end

  // Modes UG579 or the UNISIM model's DRCs declare illegal, whose hardware result is undefined.
  always @(posedge clk) if (!gsr) begin
    if ((opm[1:0] == 2'b01) != (opm[3:2] == 2'b01) || (opm[3:0] == 4'b0101 && (NO_MULT || cis == 3'd2)))
      $fatal(1, "DSP48E2 model: illegal multiply OPMODE/CARRYINSEL in %m");
    if (opm[1:0] == 2'b11 && USE_MULT == "MULTIPLY" && (MREG == 0 || PREG == 0) &&
        ((AREG == 0 && BREG == 0) || (MREG == 0 && PREG == 0)))
      $fatal(1, "DSP48E2 model: OPMODE X=A:B with USE_MULT=MULTIPLY needs a registered path in %m");
    if (PREG == 0 && (opm[1:0] == 2'b10 || opm[6:4] == 3'b010 || opm[6:4] == 3'b100 ||
                      opm[6:5] == 2'b11 || opm[8:7] == 2'b01 || cis == 3'd4 || cis == 3'd5 || cis == 3'd7))
      $fatal(1, "DSP48E2 model: P feedback selected with PREG=0 in %m");
  end

  assign P = (PREG != 0) ? p_r : alu;
  assign PCOUT = P;
  assign CARRYOUT = {(PREG != 0) ? cout_r : cout, 3'b000};
  assign CARRYCASCOUT = (PREG != 0) ? ccout_r : t[48];
  assign MULTSIGNOUT = (PREG != 0) ? msign_r : t[49];
  // The pattern detector's mask is all ones when it is off, so both detects read 1.
  assign PATTERNDETECT = (PREG != 0) ? pdet_r : 1'b1;
  assign PATTERNBDETECT = PATTERNDETECT;
  assign OVERFLOW = 1'b0;
  assign UNDERFLOW = 1'b0;
  assign XOROUT = 8'h00;
endmodule
