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

// Unit-test wrapper: the decoder at the tcache response, in its one-pair form
// (32-bit tap word, one register), its pair-buffer form (64-bit, the
// three-register pipeline) and a deep form (64-bit, TEX_DEC_DEEP registers,
// every cut a deep target takes), fed the same tap.
`ifndef TEX_DEC_DEEP
`define TEX_DEC_DEEP 8
`endif
module VX_tex_decode_top import VX_tex_pkg::*; (
    input wire                       clk,
    input wire                       reset,
    input wire [TEX_FORMAT_BITS-1:0] format,
    input wire [5:0]                 meta,
    input wire [3:0][31:0]           data,
    input wire [7:0]                 tag_in,
    output wire [7:0]                tag32,
    output wire [31:0]               texel32,
    output wire [7:0]                tag64,
    output wire [63:0]               texel64,
    output wire [7:0]                tagd,
    output wire [63:0]               texeld
);
    // package parameters this test does not reach
    `UNUSED_PARAM (TEX_LOD_BITS)
    `UNUSED_PARAM (TEX_ARG_BITS)
    `UNUSED_PARAM (TEX_LAYOUT_BITS)

    wire v32, v64, vd;
    VX_tex_decode #(
        .STAGES (1),
        .SIDE_W (9),
        .OUT_W  (32)
    ) dec32 (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .side_in  ({1'b1, tag_in}),
        .format   (format),
        .meta     (meta),
        .data     (data),
        .side_out ({v32, tag32}),
        .texel    (texel32)
    );
    VX_tex_decode #(
        .STAGES (3),
        .SIDE_W (9),
        .OUT_W  (64)
    ) dec64 (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .side_in  ({1'b1, tag_in}),
        .format   (format),
        .meta     (meta),
        .data     (data),
        .side_out ({v64, tag64}),
        .texel    (texel64)
    );
    VX_tex_decode #(
        .STAGES (`TEX_DEC_DEEP),
        .SIDE_W (9),
        .OUT_W  (64)
    ) decd (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .side_in  ({1'b1, tag_in}),
        .format   (format),
        .meta     (meta),
        .data     (data),
        .side_out ({vd, tagd}),
        .texel    (texeld)
    );
    `UNUSED_VAR ({v32, v64, vd})
endmodule
