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
// Supports the subset Vivado infers for plain A*B (+C/+P) mappings:
// AREG=BREG=MREG=0, no pre-adder (INMODE=0), ALUMODE=0, CARRYIN=0,
// optional CREG/PREG, OPMODE X/Y/Z/W muxes, PCIN. Anything else is a fatal error:
// unsupported parameters at start-up, unsupported control values or a driven
// cascade input (ACIN/BCIN/CARRYCASCIN/MULTSIGNIN) at the first clock edge, and
// used ACOUT/BCOUT/CARRYOUT/CARRYCASCOUT/MULTSIGNOUT/pattern-detect/XOROUT
// outputs before the build (saif_netlist.py shorten).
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
  initial begin
    if (AREG != 0 || BREG != 0 || ACASCREG != 0 || BCASCREG != 0 || MREG != 0 || INMODEREG != 0 ||
        OPMODEREG != 0 || ALUMODEREG != 0 || CARRYINREG != 0 || CARRYINSELREG != 0 ||
        USE_MULT != "MULTIPLY" || USE_SIMD != "ONE48" || AMULTSEL != "A" || BMULTSEL != "B" ||
        A_INPUT != "DIRECT" || B_INPUT != "DIRECT" || IS_CLK_INVERTED != 0 || IS_OPMODE_INVERTED != 0 ||
        IS_ALUMODE_INVERTED != 0 || IS_INMODE_INVERTED != 0 || IS_RSTP_INVERTED != 0 || IS_RSTC_INVERTED != 0 ||
        IS_CARRYIN_INVERTED != 0)
      $fatal(1, "DSP48E2 fast model: unsupported configuration in %m");
  end

  wire [8:0] opm = OPMODE;
  wire signed [44:0] m = $signed(A[26:0]) * $signed(B[17:0]);
  wire [47:0] m48 = {{3{m[44]}}, m};

  reg [47:0] c_r = 48'h0, p_r = 48'h0;
  wire [47:0] c_v = (CREG != 0) ? c_r : C;
  wire [47:0] p_fb = p_r;

  reg [47:0] xy, z, w;
  always @* begin
    case ({opm[3:2], opm[1:0]})
      4'b0101: xy = m48;                         // X=M, Y=M: full product
      default: begin
        xy = 48'h0;
        case (opm[1:0]) 2'b10: xy = p_fb; 2'b11: xy = {A, B}; default: ; endcase
        case (opm[3:2]) 2'b10: xy = xy + 48'hFFFFFFFFFFFF; 2'b11: xy = xy + c_v; default: ; endcase
      end
    endcase
    case (opm[6:4])
      3'b000: z = 48'h0;
      3'b001: z = PCIN;
      3'b010, 3'b100: z = p_fb;
      3'b011: z = c_v;
      3'b101: z = {{17{PCIN[47]}}, PCIN[47:17]};
      3'b110: z = {{17{p_fb[47]}}, p_fb[47:17]};
      default: z = 48'h0;
    endcase
    case (opm[8:7]) 2'b01: w = p_fb; 2'b10: w = RND; 2'b11: w = c_v; default: w = 48'h0; endcase
  end
  wire [47:0] alu = z + w + xy;

  always @(posedge CLK or posedge glbl.GSR)
    if (glbl.GSR) begin c_r <= 48'h0; p_r <= 48'h0; end
    else begin
      if (RSTC) c_r <= 48'h0; else if (CEC) c_r <= C;
      if (RSTP) p_r <= 48'h0; else if (CEP) p_r <= alu;
    end

  always @(posedge CLK) if (!glbl.GSR) begin
    if (INMODE != 5'b0 || ALUMODE != 4'b0 || CARRYIN != 1'b0 || CARRYINSEL != 3'b0)
      $fatal(1, "DSP48E2 fast model: unsupported INMODE/ALUMODE/CARRYIN in %m");
    if (ACIN != 30'b0 || BCIN != 18'b0 || CARRYCASCIN != 1'b0 || MULTSIGNIN != 1'b0) begin
      $fatal(1, "DSP48E2 fast model: cascade input driven in %m");
    end
    if ((opm[1:0] == 2'b01) != (opm[3:2] == 2'b01))
      $fatal(1, "DSP48E2 fast model: X/Y must both select M in %m");
    if (PREG == 0 && (opm[1:0] == 2'b10 || opm[6:4] == 3'b010 || opm[6:4] == 3'b100 || opm[6:4] == 3'b110 || opm[8:7] == 2'b01))
      $fatal(1, "DSP48E2 fast model: P feedback without PREG in %m");
  end

  assign P = (PREG != 0) ? p_r : alu;
  assign PCOUT = P;
  // Not modeled. saif_netlist.py refuses a netlist in which any of these drives
  // a net (only NLW_*_UNCONNECTED is accepted), so the zeros are never observed.
  assign ACOUT = 30'h0; assign BCOUT = 18'h0; assign CARRYCASCOUT = 1'b0; assign CARRYOUT = 4'h0;
  assign MULTSIGNOUT = 1'b0; assign OVERFLOW = 1'b0; assign UNDERFLOW = 1'b0;
  assign PATTERNBDETECT = 1'b0; assign PATTERNDETECT = 1'b0; assign XOROUT = 8'h0;
endmodule
