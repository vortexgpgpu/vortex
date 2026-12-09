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

// Unit-test wrapper: the BC7 and BC6H decoders, each combinational and fully
// pipelined (4 and 6 cut registers), fed the same block and texel.
module VX_tex_bptc_top import VX_tex_pkg::*; (
    input wire          clk,
    input wire [127:0]  blk7,
    input wire [127:0]  blk6,
    input wire [3:0]    t,
    input wire          sign,
    output wire [31:0]  rgba_c,
    output wire [31:0]  rgba_p,
    output wire [47:0]  rgb_c,
    output wire [47:0]  rgb_p
);
    `UNUSED_PARAM (TEX_LOD_BITS)
    `UNUSED_PARAM (TEX_ARG_BITS)
    `UNUSED_PARAM (TEX_LAYOUT_BITS)
    `UNUSED_PARAM (TEX_FMT_D16)
    `UNUSED_PARAM (TEX_FMT_D32F)
    `UNUSED_PARAM (TEX_FMT_D24)
    VX_tex_bc7_dec #(.LATENCY (0)) bc7_c (.clk (clk), .enable (1'b1), .blk (blk7), .t (t), .rgba (rgba_c));
    VX_tex_bc7_dec #(.LATENCY (4)) bc7_p (.clk (clk), .enable (1'b1), .blk (blk7), .t (t), .rgba (rgba_p));
    VX_tex_bc6_dec #(.LATENCY (0)) bc6_c (.clk (clk), .enable (1'b1), .blk (blk6), .t (t), .sign (sign), .rgb (rgb_c));
    VX_tex_bc6_dec #(.LATENCY (`BC6_PLAT)) bc6_p (.clk (clk), .enable (1'b1), .blk (blk6), .t (t), .sign (sign), .rgb (rgb_p));
endmodule
