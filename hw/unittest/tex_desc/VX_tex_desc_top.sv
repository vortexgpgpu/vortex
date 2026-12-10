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

// The TEX core's texture-state store, as VX_tex_core connects it: VX_tex_desc
// with VX_tex_dcr's shadow on a DCR bus, the row state as plain ports, for the
// unit test.
module VX_tex_desc_top import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter NUM_LANES = 4
) (
    input wire                              clk,
    input wire                              reset,
    input wire                              flush,
    input wire                              head_valid,
    input wire                              head_desc,
    input wire [7:0]                        head_stage,
    input wire [63:0]                       head_handle,
    input wire [NUM_LANES-1:0][31:0]        head_arg,
    input wire                              head_cmp,
    input wire                              head_fire,
    input wire                              dcr_valid,
    input wire [31:0]                       dcr_addr,
    input wire [31:0]                       dcr_data,
    output wire                             resolved,
    output wire [7:0]                       slot,
    output wire [63:0]                      st_baseaddr,
    output wire [31:0]                      st_dims,
    output wire [31:0]                      st_wraps,
    output wire [7:0]                       st_format,
    output wire [7:0]                       st_filter,
    output wire [7:0]                       st_reduction,
    output wire [7:0]                       st_compare,
    output wire [31:0]                      st_border,
    output wire [7:0]                       st_layout,
    output wire [31:0]                      st_layer_stride,
    output wire [15:0][31:0]                st_mipoff,
    output wire [NUM_LANES-1:0][1:0][31:0]  mip_off,
    output wire                             fin,
    output wire                             fill_req_valid,
    output wire [63:0]                      fill_req_addr,
    output wire [7:0]                       fill_req_k,
    input wire                              fill_req_ready,
    input wire                              fill_rsp_valid,
    input wire [7:0]                        fill_rsp_k,
    input wire [3:0][31:0]                  fill_rsp_data
);
    `STATIC_ASSERT (TEX_ARG_BITS == 32, ("invalid parameter"))
    localparam WPW = TCACHE_WORD_SIZE / 4;

    tex_state_t d;
    wire [NUM_LANES-1:0][1:0][`TEX_MIPOFF_BITS-1:0] mip_off_w;
    wire [`LOG2UP(`TEX_DESC_SLOTS + `VX_TEX_STAGE_COUNT)-1:0] slot_w;
    wire [TCACHE_ADDR_WIDTH-1:0] fill_addr_w;
    wire [TEX_DESC_FILL_K_BITS-1:0] fill_req_k_w;

    VX_dcr_bus_if dcr_bus_if();
    assign dcr_bus_if.req_valid     = dcr_valid;
    assign dcr_bus_if.req_data.rw   = 1'b1;
    assign dcr_bus_if.req_data.addr = VX_DCR_ADDR_WIDTH'(dcr_addr);
    assign dcr_bus_if.req_data.data = VX_DCR_DATA_WIDTH'(dcr_data);
    `UNUSED_VAR ({dcr_addr, dcr_data, dcr_bus_if.rsp_valid, dcr_bus_if.rsp_data})

    wire dcr_wr_valid;
    wire [TEX_STAGE_BITS-1:0] dcr_wr_stage, ref_stage;
    tex_state_t ref_state;
`ifndef ASIC
    wire [1:0] ref_k;
    wire [3:0][`TEX_MIPOFF_BITS-1:0] ref_mipoff;
`endif

    VX_tex_dcr #(
        .INSTANCE_ID ("tex_dcr"),
        .NUM_STAGES  (`VX_TEX_STAGE_COUNT)
    ) tex_dcr (
        .clk        (clk),
        .reset      (reset),
        .dcr_bus_if (dcr_bus_if),
        .wr_valid   (dcr_wr_valid),
        .wr_stage   (dcr_wr_stage),
        .rd_stage   (ref_stage),
    `ifndef ASIC
        .rd_k       (ref_k),
        .rd_mipoff  (ref_mipoff),
    `endif
        .rd_state   (ref_state)
    );

    VX_tex_desc #(
        .INSTANCE_ID ("tex_desc"),
        .NUM_LANES   (NUM_LANES)
    ) tex_desc (
        .clk            (clk),
        .reset          (reset),
        .flush          (flush),
        .head_valid     (head_valid),
        .head_desc      (head_desc),
        .head_stage     (TEX_STAGE_BITS'(head_stage)),
        .head_handle    (TEX_HANDLE_BITS'(head_handle)),
        .head_arg       (head_arg),
        .head_cmp       (head_cmp),
        .head_fire      (head_fire),
        .resolved       (resolved),
        .slot           (slot_w),
        .slot_state     (d),
    `ifdef ASIC
        `UNUSED_PIN (mip_off),
    `else
        .mip_off        (mip_off_w),
    `endif
        .fin            (fin),
        .dcr_wr_valid   (dcr_wr_valid),
        .dcr_wr_stage   (dcr_wr_stage),
        .ref_stage      (ref_stage),
        .ref_state      (ref_state),
    `ifndef ASIC
        .ref_k          (ref_k),
        .ref_mipoff     (ref_mipoff),
    `endif
        .fill_req_valid (fill_req_valid),
        .fill_req_addr  (fill_addr_w),
        .fill_req_k     (fill_req_k_w),
        .fill_req_ready (fill_req_ready),
        .fill_rsp_valid (fill_rsp_valid),
        .fill_rsp_k     (TEX_DESC_FILL_K_BITS'(fill_rsp_k)),
        .fill_rsp_data  (fill_rsp_data[WPW-1:0])
    );
    `UNUSED_VAR ({head_stage, head_handle, fill_rsp_k, fill_rsp_data})

    assign slot            = 8'(slot_w);
    assign fill_req_addr   = 64'(fill_addr_w);
    assign fill_req_k      = 8'(fill_req_k_w);
    assign st_baseaddr     = 64'(d.baseaddr);
    assign st_dims         = 32'(d.dims[0]) | (32'(d.dims[1]) << 16);
    assign st_wraps        = 32'(d.wraps[0]) | (32'(d.wraps[1]) << 16);
    assign st_format       = 8'(d.format);
    assign st_filter       = 8'(d.filter);
    assign st_reduction    = 8'(d.reduction);
    assign st_compare      = 8'(d.compare);
    assign st_border       = d.border;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    assign st_layout       = {4'(d.layout.row_align), d.layout.canonical, d.layout.align_y, d.layout.align_x, 1'b0};
`else
    assign st_layout       = '0;
`endif
    assign st_layer_stride = d.layer_stride;
`ifdef ASIC
    for (genvar l = 0; l < 16; ++l) begin : g_mip
        assign st_mipoff[l] = 32'(d.mipoff[l]);
    end
    assign mip_off = '0;
    `UNUSED_VAR (mip_off_w)
`else
    assign st_mipoff = '0;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane
        assign mip_off[i][0] = 32'(mip_off_w[i][0]);
        assign mip_off[i][1] = 32'(mip_off_w[i][1]);
    end
`endif

endmodule
