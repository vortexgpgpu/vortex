//!/bin/bash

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

`include "VX_tex_define.vh"

// TEX format extension: the narrow uncompressed formats -- 8-bit
// R/RG/RGBA/BGRA/RGBX/BGRX, the packed 16-bit formats in every order and
// A8_UNORM -- to the sampler's A8R8G8B8 working texel, as the reference
// decode gives it: each channel's unorm value c/(2^w-1)
// rounded to 8 bits (a 5- or 6-bit field by table, a 4-bit one is c*17, a 1-bit
// one 0 or 255), a channel the format lacks 0 and a missing alpha 255.
module VX_tex_fmt_narrow import VX_tex_pkg::*; (
    input wire [TEX_FORMAT_BITS-1:0] format,
    input wire [31:0]                texel_in,
    output wire [31:0]               texel_out
);
    function automatic logic [7:0] unorm5(input logic [4:0] c);
        case (c)
        5'd0: return 8'd0;
        5'd1: return 8'd8;
        5'd2: return 8'd16;
        5'd3: return 8'd25;
        5'd4: return 8'd33;
        5'd5: return 8'd41;
        5'd6: return 8'd49;
        5'd7: return 8'd58;
        5'd8: return 8'd66;
        5'd9: return 8'd74;
        5'd10: return 8'd82;
        5'd11: return 8'd90;
        5'd12: return 8'd99;
        5'd13: return 8'd107;
        5'd14: return 8'd115;
        5'd15: return 8'd123;
        5'd16: return 8'd132;
        5'd17: return 8'd140;
        5'd18: return 8'd148;
        5'd19: return 8'd156;
        5'd20: return 8'd165;
        5'd21: return 8'd173;
        5'd22: return 8'd181;
        5'd23: return 8'd189;
        5'd24: return 8'd197;
        5'd25: return 8'd206;
        5'd26: return 8'd214;
        5'd27: return 8'd222;
        5'd28: return 8'd230;
        5'd29: return 8'd239;
        5'd30: return 8'd247;
        5'd31: return 8'd255;
        default: return 8'd0;
        endcase
    endfunction

    function automatic logic [7:0] unorm6(input logic [5:0] c);
        case (c)
        6'd0: return 8'd0;
        6'd1: return 8'd4;
        6'd2: return 8'd8;
        6'd3: return 8'd12;
        6'd4: return 8'd16;
        6'd5: return 8'd20;
        6'd6: return 8'd24;
        6'd7: return 8'd28;
        6'd8: return 8'd32;
        6'd9: return 8'd36;
        6'd10: return 8'd40;
        6'd11: return 8'd45;
        6'd12: return 8'd49;
        6'd13: return 8'd53;
        6'd14: return 8'd57;
        6'd15: return 8'd61;
        6'd16: return 8'd65;
        6'd17: return 8'd69;
        6'd18: return 8'd73;
        6'd19: return 8'd77;
        6'd20: return 8'd81;
        6'd21: return 8'd85;
        6'd22: return 8'd89;
        6'd23: return 8'd93;
        6'd24: return 8'd97;
        6'd25: return 8'd101;
        6'd26: return 8'd105;
        6'd27: return 8'd109;
        6'd28: return 8'd113;
        6'd29: return 8'd117;
        6'd30: return 8'd121;
        6'd31: return 8'd125;
        6'd32: return 8'd130;
        6'd33: return 8'd134;
        6'd34: return 8'd138;
        6'd35: return 8'd142;
        6'd36: return 8'd146;
        6'd37: return 8'd150;
        6'd38: return 8'd154;
        6'd39: return 8'd158;
        6'd40: return 8'd162;
        6'd41: return 8'd166;
        6'd42: return 8'd170;
        6'd43: return 8'd174;
        6'd44: return 8'd178;
        6'd45: return 8'd182;
        6'd46: return 8'd186;
        6'd47: return 8'd190;
        6'd48: return 8'd194;
        6'd49: return 8'd198;
        6'd50: return 8'd202;
        6'd51: return 8'd206;
        6'd52: return 8'd210;
        6'd53: return 8'd215;
        6'd54: return 8'd219;
        6'd55: return 8'd223;
        6'd56: return 8'd227;
        6'd57: return 8'd231;
        6'd58: return 8'd235;
        6'd59: return 8'd239;
        6'd60: return 8'd243;
        6'd61: return 8'd247;
        6'd62: return 8'd251;
        6'd63: return 8'd255;
        default: return 8'd0;
        endcase
    endfunction

    // Per channel: the field's width class and its bits, selected by format;
    // then one conversion per channel (a single 5-bit and, for G, 6-bit table
    // each), so the tables are not repeated per format.
    localparam K0 = 3'd0, K8 = 3'd1, K5 = 3'd2, K6 = 3'd3, K4 = 3'd4, K1 = 3'd5, KONE = 3'd6;

    function automatic logic [7:0] conv(input logic [2:0] k, input logic [7:0] v,
                                        input logic [7:0] u5, input logic [7:0] u6);
        case (k)
        K8:      return v;
        K5:      return u5;
        K6:      return u6;
        K4:      return {v[3:0], v[3:0]};
        K1:      return {8{v[0]}};
        KONE:    return 8'hff;
        default: return 8'h00;
        endcase
    endfunction

    wire [15:0] t = texel_in[15:0];
    reg [2:0] kr, kg, kb, ka;
    reg [7:0] vr, vg, vb, va;

    always @(*) begin
        kr = K0; kg = K0; kb = K0; ka = KONE;
        vr = 8'd0; vg = 8'd0; vb = 8'd0; va = 8'd0;
        case (format)
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R8): begin
            kr = K8; vr = texel_in[7:0];
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RG8): begin
            kr = K8; vr = texel_in[7:0]; kg = K8; vg = texel_in[15:8];
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBA8): begin
            kr = K8; vr = texel_in[7:0]; kg = K8; vg = texel_in[15:8];
            kb = K8; vb = texel_in[23:16]; ka = K8; va = texel_in[31:24];
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BGRA8): begin
            kb = K8; vb = texel_in[7:0]; kg = K8; vg = texel_in[15:8];
            kr = K8; vr = texel_in[23:16]; ka = K8; va = texel_in[31:24];
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBX8): begin
            kr = K8; vr = texel_in[7:0]; kg = K8; vg = texel_in[15:8]; kb = K8; vb = texel_in[23:16];
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BGRX8): begin
            kb = K8; vb = texel_in[7:0]; kg = K8; vg = texel_in[15:8]; kr = K8; vr = texel_in[23:16];
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_B5G6R5_PACK16): begin   // R [4:0], G [10:5], B [15:11]
            kr = K5; vr = 8'(t[4:0]); kg = K6; vg = 8'(t[10:5]); kb = K5; vb = 8'(t[15:11]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R5G6B5_PACK16): begin   // B [4:0], G [10:5], R [15:11]
            kb = K5; vb = 8'(t[4:0]); kg = K6; vg = 8'(t[10:5]); kr = K5; vr = 8'(t[15:11]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R5G5B5A1_PACK16): begin // A [0], B [5:1], G [10:6], R [15:11]
            ka = K1; va = 8'(t[0]); kb = K5; vb = 8'(t[5:1]); kg = K5; vg = 8'(t[10:6]); kr = K5; vr = 8'(t[15:11]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_B5G5R5A1_PACK16): begin // A [0], R [5:1], G [10:6], B [15:11]
            ka = K1; va = 8'(t[0]); kr = K5; vr = 8'(t[5:1]); kg = K5; vg = 8'(t[10:6]); kb = K5; vb = 8'(t[15:11]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A1B5G5R5_PACK16): begin // R [4:0], G [9:5], B [14:10], A [15]
            kr = K5; vr = 8'(t[4:0]); kg = K5; vg = 8'(t[9:5]); kb = K5; vb = 8'(t[14:10]); ka = K1; va = 8'(t[15]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A1R5G5B5_PACK16): begin // B [4:0], G [9:5], R [14:10], A [15]
            kb = K5; vb = 8'(t[4:0]); kg = K5; vg = 8'(t[9:5]); kr = K5; vr = 8'(t[14:10]); ka = K1; va = 8'(t[15]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A4R4G4B4_PACK16): begin // B [3:0], G [7:4], R [11:8], A [15:12]
            kb = K4; vb = 8'(t[3:0]); kg = K4; vg = 8'(t[7:4]); kr = K4; vr = 8'(t[11:8]); ka = K4; va = 8'(t[15:12]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A4B4G4R4_PACK16): begin // R [3:0], G [7:4], B [11:8], A [15:12]
            kr = K4; vr = 8'(t[3:0]); kg = K4; vg = 8'(t[7:4]); kb = K4; vb = 8'(t[11:8]); ka = K4; va = 8'(t[15:12]);
        end
        TEX_FORMAT_BITS'(`VX_TEX_FORMAT_B4G4R4A4_PACK16): begin // A [3:0], R [7:4], G [11:8], B [15:12]
            ka = K4; va = 8'(t[3:0]); kr = K4; vr = 8'(t[7:4]); kg = K4; vg = 8'(t[11:8]); kb = K4; vb = 8'(t[15:12]);
        end
        default: begin                                          // A8_UNORM: (0, 0, 0, a)
            ka = K8; va = texel_in[7:0];
        end
        endcase
    end

    wire [7:0] r = conv(kr, vr, unorm5(vr[4:0]), 8'd0);
    wire [7:0] g = conv(kg, vg, unorm5(vg[4:0]), unorm6(vg[5:0]));
    wire [7:0] b = conv(kb, vb, unorm5(vb[4:0]), 8'd0);
    wire [7:0] a = conv(ka, va, 8'd0, 8'd0);

    assign texel_out = {a, r, g, b};

endmodule
