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

`include "VX_define.vh"

// Two-channel DXA write path: the direct half-row writer (VX_dxa_half_wr) on
// the dual-half row write of a 16 KB LMEM (VX_lmem_unit, WR_HALVES), with a
// raw full-row write path and a row-read path to check the banks.
// NEG (negative controls, must fail): 1 = the high bank half takes the low
// half's row; 2 = the two channels' lines swap before the writer.
module VX_dxa_half_wr_top import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter NEG = 0,
    // 0 = DMA turns on single-port banks, 1 = the fill port
    parameter FILL_PORT = 0
) (
    input  wire              clk,
    input  wire              reset,

    input  wire [1:0]        lane_valid,
    output wire [1:0]        lane_ready,
    input  wire [1:0][7:0]   lane_tag,
    input  wire [1:0][511:0] lane_data,
    input  wire [1:0][13:0]  lane_addr,
    input  wire [1:0][6:0]   lane_len,
    input  wire [1:0]        lane_ctx,
    input  wire [1:0]        ctx_swz,
    input  wire [1:0]        ctx_last,
    input  wire [1:0]        ctx_last2,
    input  wire              stall,

    input  wire              raw_valid,
    input  wire [6:0]        raw_row,
    input  wire [1023:0]     raw_data,
    input  wire [127:0]      raw_byteen,
    output wire              raw_ready,

    input  wire              rd_valid,
    input  wire [6:0]        rd_row,
    output wire              rd_ready,
    output wire              rd_rsp_valid,
    output wire [1023:0]     rd_rsp_data,

    output wire              wr_fire,
    output wire              wr_dual,
    output wire              wr_last,
    output wire              conflict,
    output wire [7:0]        rel0_tag,
    output wire              rel1_en,
    output wire [7:0]        rel1_tag,
    output wire              gen_valid
);
    localparam ROW_W = 7;

    dxa_ctx_meta_t [1:0] ctx_meta;
    for (genvar c = 0; c < 2; ++c) begin : g_meta
        assign ctx_meta[c].core_id  = '0;
        assign ctx_meta[c].uuid     = '0;
        assign ctx_meta[c].bar_addr = '0;
        assign ctx_meta[c].notify   = 1'b1;
        assign ctx_meta[c].swizzle  = ctx_swz[c] ? 2'd3 : 2'd0;
        assign ctx_meta[c].cfill    = '0;
    end

    // NEG 2: the channels swap
    wire [1:0]        l_valid;
    wire [1:0]        l_ready;
    wire [1:0][7:0]   l_tag;
    wire [1:0][511:0] l_data;
    wire [1:0][DXA_SMEM_ADDR_W-1:0] l_addr;
    wire [1:0][6:0]   l_len;
    wire [1:0]        l_ctx;
    for (genvar l = 0; l < 2; ++l) begin : g_lane
        localparam S = (NEG == 2) ? (1 - l) : l;
        assign l_valid[l] = lane_valid[S];
        assign l_tag[l]   = lane_tag[S];
        assign l_data[l]  = lane_data[S];
        assign l_addr[l]  = DXA_SMEM_ADDR_W'(lane_addr[S]);
        assign l_len[l]   = lane_len[S];
        assign l_ctx[l]   = lane_ctx[S];
        assign lane_ready[S] = l_ready[l];
    end

    wire              w_valid, w_ready;
    wire [1023:0]     w_data;
    wire [127:0]      w_byteen;
    wire [ROW_W-1:0]  w_addr, w_addr_hi;
    wire              w_last;
    wire              w_ctx;
    wire              w_dual;
    wire              rel0_en, rel1_en_w;
    wire [7:0]        rel0_tag_w, rel1_tag_w;
    wire              rel0_ctx, rel1_ctx;
    wire              g_valid;
    wire [7:0]        g_tag;
    wire [511:0]      g_data;
    wire [DXA_SMEM_ADDR_W-1:0] g_addr;
    wire [5:0]        g_boff;
    wire [6:0]        g_len;
    wire              g_last;
    wire [15:0]       g_krow, g_nbase;
    wire              g_ctx;

    VX_dxa_half_wr #(
        .TAG_W      (8),
        .CTXS       (2),
        .CL_SIZE    (64),
        .ROW_SIZE   (128),
        .ROW_ADDR_W (ROW_W)
    ) half_wr (
        .clk           (clk),
        .reset         (reset),
        .lane_valid    (l_valid),
        .lane_ready    (l_ready),
        .lane_tag      (l_tag),
        .lane_data     (l_data),
        .lane_addr     (l_addr),
        .lane_boff     ('0),
        .lane_len      (l_len),
        .lane_oob      ('0),
        .lane_last     ('0),
        .lane_krow     ('0),
        .lane_nbase    ('0),
        .lane_ctx      (l_ctx),
        .scatter       (1'b0),
        .is_multicast  (1'b0),
        .ctx_meta      (ctx_meta),
        .ctx_last      (ctx_last),
        .ctx_last2     (ctx_last2),
        .gen_valid     (g_valid),
        .gen_ready     (1'b1),
        .gen_tag       (g_tag),
        .gen_data      (g_data),
        .gen_addr      (g_addr),
        .gen_boff      (g_boff),
        .gen_len       (g_len),
        .gen_last      (g_last),
        .gen_krow      (g_krow),
        .gen_nbase     (g_nbase),
        .gen_ctx       (g_ctx),
        .wr_valid      (w_valid),
        .wr_ready      (w_ready),
        .wr_data       (w_data),
        .wr_byteen     (w_byteen),
        .wr_addr       (w_addr),
        .wr_addr_hi    (w_addr_hi),
        .wr_last       (w_last),
        .wr_ctx        (w_ctx),
        .wr_dual       (w_dual),
        .rel0_en       (rel0_en),
        .rel0_tag      (rel0_tag_w),
        .rel0_ctx      (rel0_ctx),
        .rel1_en       (rel1_en_w),
        .rel1_tag      (rel1_tag_w),
        .rel1_ctx      (rel1_ctx),
        .half_conflict (conflict)
    );
    `UNUSED_VAR ({g_tag, g_data, g_addr, g_boff, g_len, g_last, g_krow, g_nbase, g_ctx, w_ctx, rel0_en, rel0_ctx, rel1_ctx})
    assign gen_valid = g_valid;

    // the LMEM: the writer, or else a raw row write, on the row-write port
    VX_lsu_mem_if #(
        .NUM_LANES (4),
        .DATA_SIZE (8),
        .TAG_WIDTH (8)
    ) lsu_mem_if[1]();
    assign lsu_mem_if[0].req_valid = 1'b0;
    assign lsu_mem_if[0].req_data  = '0;
    assign lsu_mem_if[0].rsp_ready = 1'b1;
    `UNUSED_VAR (lsu_mem_if[0].req_ready)
    `UNUSED_VAR (lsu_mem_if[0].rsp_valid)
    `UNUSED_VAR (lsu_mem_if[0].rsp_data)

    // the attr carries the high half's row
    VX_mem_bus_if #(
        .DATA_SIZE  (128),
        .TAG_WIDTH  (LMEM_DMA_RD_TAG_W),
        .ATTR_WIDTH (ROW_W),
        .ADDR_WIDTH (ROW_W)
    ) dma_wr_if();
    VX_mem_bus_if #(
        .DATA_SIZE  (128),
        .TAG_WIDTH  (LMEM_DMA_RD_TAG_W),
        .ADDR_WIDTH (ROW_W)
    ) dma_rd_if();

    wire use_w = w_valid && ~stall;
    wire [ROW_W-1:0] hi_addr = use_w ? ((NEG == 1) ? w_addr : w_addr_hi) : raw_row;
    assign dma_wr_if.req_valid       = use_w || raw_valid;
    assign dma_wr_if.req_data.rw     = 1'b1;
    assign dma_wr_if.req_data.addr   = use_w ? w_addr : raw_row;
    assign dma_wr_if.req_data.data   = use_w ? w_data : raw_data;
    assign dma_wr_if.req_data.byteen = use_w ? w_byteen : raw_byteen;
    assign dma_wr_if.req_data.attr   = hi_addr;
    assign dma_wr_if.req_data.tag    = '0;
    assign dma_wr_if.rsp_ready       = 1'b1;
    `UNUSED_VAR (dma_wr_if.rsp_valid)
    `UNUSED_VAR (dma_wr_if.rsp_data)
    assign w_ready   = ~stall && dma_wr_if.req_ready;
    assign raw_ready = ~use_w && dma_wr_if.req_ready;

    assign dma_rd_if.req_valid       = rd_valid;
    assign dma_rd_if.req_data.rw     = 1'b0;
    assign dma_rd_if.req_data.addr   = rd_row;
    assign dma_rd_if.req_data.data   = '0;
    assign dma_rd_if.req_data.byteen = '0;  // a plain row read, not a gather
    assign dma_rd_if.req_data.attr   = '0;
    assign dma_rd_if.req_data.tag    = '0;
    assign rd_ready                  = dma_rd_if.req_ready;
    assign rd_rsp_valid              = dma_rd_if.rsp_valid;
    assign rd_rsp_data               = dma_rd_if.rsp_data.data;
    assign dma_rd_if.rsp_ready       = 1'b1;
    `UNUSED_VAR (dma_rd_if.rsp_data.tag)

    VX_lmem_unit #(
        .SIZE          (16384),
        .NUM_BLOCKS    (1),
        .NUM_LANES     (4),
        .NUM_BANKS     (16),
        .WORD_SIZE     (8),
        .TAG_WIDTH     (8),
        .DMA_WR_ENABLE (1),
        .DMA_RD_ENABLE (1),
        .DMA_TAG_WIDTH (LMEM_DMA_RD_TAG_W),
        .FILL_PORT     (FILL_PORT),
        .WR_HALVES     (1)
    ) lmem_unit (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        `UNUSED_PIN (lmem_perf),
    `endif
        .lsu_mem_if     (lsu_mem_if),
        .dma_wr_if      (dma_wr_if),
        .dma_rd_if      (dma_rd_if)
    );

    assign wr_fire  = w_valid && w_ready;
    assign wr_dual  = w_dual;
    assign wr_last  = w_last;
    assign rel0_tag = rel0_tag_w;
    assign rel1_en  = rel1_en_w;
    assign rel1_tag = rel1_tag_w;

endmodule
