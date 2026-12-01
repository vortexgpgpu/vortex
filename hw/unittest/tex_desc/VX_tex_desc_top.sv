// Copyright © 2019-2026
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

// VX_tex_desc with its slot state as plain ports, for the unit test.
module VX_tex_desc_top import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter NUM_LANES = 4
) (
    input wire                              clk,
    input wire                              reset,
    input wire                              flush,
    input wire                              head_valid,
    input wire [31:0]                       head_handle,
    input wire [NUM_LANES-1:0][31:0]        head_lod,
    input wire                              head_fire,
    output wire                             resolved,
    output wire [7:0]                       slot,
    output wire [31:0]                      st_base,
    output wire [31:0]                      st_dims,
    output wire [31:0]                      st_wraps,
    output wire [7:0]                       st_format,
    output wire [7:0]                       st_filter,
    output wire [7:0]                       st_reduction,
    output wire [31:0]                      st_border,
    output wire [7:0]                       st_layout,
    output wire [31:0]                      st_layer_stride,
    output wire [15:0][31:0]                st_mipoff,
    output wire [NUM_LANES-1:0][1:0][31:0]  mip_off,
    output wire                             fin,
    output wire                             fill_req_valid,
    output wire [31:0]                      fill_req_addr,
    output wire [2:0]                       fill_req_k,
    input wire                              fill_req_ready,
    input wire                              fill_rsp_valid,
    input wire [2:0]                        fill_rsp_k,
    input wire [3:0][31:0]                  fill_rsp_data
);
    `STATIC_ASSERT (TEX_ARG_BITS == 32, ("invalid parameter"))
    tex_desc_slot_t slot_state;
    wire [NUM_LANES-1:0][1:0][`TEX_MIPOFF_BITS-1:0] mip_off_w;
    wire [`LOG2UP(`TEX_DESC_SLOTS)-1:0] slot_w;
    wire [TCACHE_ADDR_WIDTH-1:0] fill_addr_w;

    VX_tex_desc #(
        .INSTANCE_ID ("tex_desc"),
        .NUM_LANES   (NUM_LANES)
    ) tex_desc (
        .clk            (clk),
        .reset          (reset),
        .flush          (flush),
        .head_valid     (head_valid),
        .head_handle    (head_handle),
        .head_lod       (head_lod),
        .head_fire      (head_fire),
        .resolved       (resolved),
        .slot           (slot_w),
        .slot_state     (slot_state),
        .mip_off        (mip_off_w),
        .fin            (fin),
        .fill_req_valid (fill_req_valid),
        .fill_req_addr  (fill_addr_w),
        .fill_req_k     (fill_req_k),
        .fill_req_ready (fill_req_ready),
        .fill_rsp_valid (fill_rsp_valid),
        .fill_rsp_k     (fill_rsp_k),
        .fill_rsp_data  (fill_rsp_data)
    );

    // the slot as the core's select sees it (tex_desc_slot_dcrs)
    tex_dcrs_t d;
    assign d = tex_desc_slot_dcrs(slot_state);

    assign slot            = 8'(slot_w);
    assign fill_req_addr   = 32'(fill_addr_w);
    assign st_base         = 32'({d.baseaddr, 6'b0}) + d.layer_stride;
    assign st_dims         = 32'(d.dims[0]) | (32'(d.dims[1]) << 16);
    assign st_wraps        = 32'(d.wraps[0]) | (32'(d.wraps[1]) << 16);
    assign st_format       = 8'(d.format);
    assign st_filter       = 8'(d.filter);
    assign st_reduction    = 8'(d.reduction);
    assign st_border       = d.border;
    assign st_layout       = {4'(d.layout.row_align), d.layout.canonical, d.layout.align_y, d.layout.align_x, 1'b0};
    assign st_layer_stride = d.layer_stride;
`ifdef ASIC
    for (genvar l = 0; l < 16; ++l) begin : g_mip
        assign st_mipoff[l] = 32'(d.mipoff[l]);
    end
`else
    assign st_mipoff = '0;
    `UNUSED_VAR (d.mipoff)
`endif
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane
        assign mip_off[i][0] = 32'(mip_off_w[i][0]);
        assign mip_off[i][1] = 32'(mip_off_w[i][1]);
    end
    `UNUSED_VAR ({d.compare})

endmodule
