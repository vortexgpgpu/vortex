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

// Unit-test wrapper: the BC1-BC5 texel decoder, combinational.
module VX_tex_bc15_top import VX_tex_pkg::*; (
    input wire                       clk,
    input wire [TEX_FORMAT_BITS-1:0] format,
    input wire [3:0][31:0]           block,
    input wire [3:0]                 sub,
    output wire [31:0]               rgba8,
    output wire [31:0]               rg_half
);
    // package parameters this test does not reach
    `UNUSED_PARAM (TEX_LOD_BITS)
    `UNUSED_PARAM (TEX_ARG_BITS)
    `UNUSED_PARAM (TEX_FMT_D16)
    `UNUSED_PARAM (TEX_FMT_D32F)
    `UNUSED_PARAM (TEX_FMT_D24)
    `UNUSED_PARAM (TEX_LAYOUT_BITS)
    VX_tex_bc15_dec #(
        .LATENCY (0)
    ) dec (
        .clk     (clk),
        .enable  (1'b1),
        .format  (format),
        .block   (block),
        .sub     (sub),
        .rgba8   (rgba8),
        .rg_half (rg_half)
    );
endmodule
