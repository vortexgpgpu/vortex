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

// The local memory with the fill port (sub-banked single-port SRAMs and fill
// buffers), its ports straight to the test: one LSU block of NUM_LANES lanes,
// the DMA row-write port (writes only) and the DMA row-read port (plain row
// reads). A request's handshake is the cycle it is taken.
module VX_lmem_fill_top import VX_gpu_pkg::*; #(
    parameter SIZE         = 16384,
    parameter NUM_LANES    = 4,
    parameter NUM_BANKS    = 16,
    parameter WORD_SIZE    = 8,
    parameter FILL_BUF     = 4,
    parameter TAG_WIDTH    = UUID_WIDTH + 8,
    parameter DMA_TAG_WIDTH = UUID_WIDTH + 8,
    parameter ADDR_WIDTH   = `CLOG2(SIZE / WORD_SIZE),
    parameter WORD_WIDTH   = WORD_SIZE * 8,
    parameter DMA_ADDR_WIDTH = ADDR_WIDTH - `CLOG2(NUM_BANKS),
    parameter DMA_DATA_SIZE  = NUM_BANKS * WORD_SIZE,
    parameter LSU_ADDR_W   = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(WORD_SIZE)
) (
    input wire clk,
    input wire reset,

    // warp requests (word addresses)
    input  wire                                  req_valid,
    input  wire                                  req_rw,
    input  wire [NUM_LANES-1:0]                  req_mask,
    input  wire [NUM_LANES-1:0][WORD_SIZE-1:0]   req_byteen,
    input  wire [NUM_LANES-1:0][ADDR_WIDTH-1:0]  req_addr,
    input  wire [NUM_LANES-1:0][WORD_WIDTH-1:0]  req_data,
    input  wire [TAG_WIDTH-1:0]                  req_tag,
    output wire                                  req_ready,

    output wire                                  rsp_valid,
    output wire [NUM_LANES-1:0]                  rsp_mask,
    output wire [NUM_LANES-1:0][WORD_WIDTH-1:0]  rsp_data,
    output wire [TAG_WIDTH-1:0]                  rsp_tag,
    input  wire                                  rsp_ready,

    // DMA row writes
    input  wire                                  dma_wr_valid,
    input  wire [DMA_ADDR_WIDTH-1:0]             dma_wr_addr,
    input  wire [DMA_DATA_SIZE*8-1:0]            dma_wr_data,
    input  wire [DMA_DATA_SIZE-1:0]              dma_wr_byteen,
    output wire                                  dma_wr_ready,

    // DMA row reads and their responses
    input  wire                                  dma_rd_valid,
    input  wire [DMA_ADDR_WIDTH-1:0]             dma_rd_addr,
    input  wire [DMA_TAG_WIDTH-1:0]              dma_rd_tag,
    output wire                                  dma_rd_ready,
    output wire                                  dma_rsp_valid,
    output wire [DMA_DATA_SIZE*8-1:0]            dma_rsp_data,
    output wire [DMA_TAG_WIDTH-1:0]              dma_rsp_tag,
    input  wire                                  dma_rsp_ready
);
    VX_lsu_mem_if #(
        .NUM_LANES (NUM_LANES),
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) lsu_mem_if[1]();

    VX_mem_bus_if #(
        .DATA_SIZE  (DMA_DATA_SIZE),
        .TAG_WIDTH  (DMA_TAG_WIDTH),
        .ADDR_WIDTH (DMA_ADDR_WIDTH)
    ) dma_wr_if();

    VX_mem_bus_if #(
        .DATA_SIZE  (DMA_DATA_SIZE),
        .TAG_WIDTH  (DMA_TAG_WIDTH),
        .ADDR_WIDTH (DMA_ADDR_WIDTH)
    ) dma_rd_if();

    assign lsu_mem_if[0].req_valid       = req_valid;
    assign lsu_mem_if[0].req_data.mask   = req_mask;
    assign lsu_mem_if[0].req_data.rw     = req_rw;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
        assign lsu_mem_if[0].req_data.addr[i] = LSU_ADDR_W'(req_addr[i]);
    end
    assign lsu_mem_if[0].req_data.data   = req_data;
    assign lsu_mem_if[0].req_data.byteen = req_byteen;
    assign lsu_mem_if[0].req_data.user   = '0;
    assign lsu_mem_if[0].req_data.tag    = req_tag;
    assign req_ready = lsu_mem_if[0].req_ready;
    assign rsp_valid = lsu_mem_if[0].rsp_valid;
    assign rsp_mask  = lsu_mem_if[0].rsp_data.mask;
    assign rsp_data  = lsu_mem_if[0].rsp_data.data;
    assign rsp_tag   = lsu_mem_if[0].rsp_data.tag;
    assign lsu_mem_if[0].rsp_ready = rsp_ready;

    assign dma_wr_if.req_valid       = dma_wr_valid;
    assign dma_wr_if.req_data.rw     = 1'b1;
    assign dma_wr_if.req_data.addr   = dma_wr_addr;
    assign dma_wr_if.req_data.data   = dma_wr_data;
    assign dma_wr_if.req_data.byteen = dma_wr_byteen;
    assign dma_wr_if.req_data.attr   = '0;
    assign dma_wr_if.req_data.tag    = '0;
    assign dma_wr_ready = dma_wr_if.req_ready;
    assign dma_wr_if.rsp_ready = 1'b1;
    `UNUSED_VAR ({dma_wr_if.rsp_valid, dma_wr_if.rsp_data})

    assign dma_rd_if.req_valid       = dma_rd_valid;
    assign dma_rd_if.req_data.rw     = 1'b0;
    assign dma_rd_if.req_data.addr   = dma_rd_addr;
    assign dma_rd_if.req_data.data   = '0;
    assign dma_rd_if.req_data.byteen = '0;
    assign dma_rd_if.req_data.attr   = '0;
    assign dma_rd_if.req_data.tag    = dma_rd_tag;
    assign dma_rd_ready  = dma_rd_if.req_ready;
    assign dma_rsp_valid = dma_rd_if.rsp_valid;
    assign dma_rsp_data  = dma_rd_if.rsp_data.data;
    assign dma_rsp_tag   = dma_rd_if.rsp_data.tag;
    assign dma_rd_if.rsp_ready = dma_rsp_ready;

    VX_lmem_unit #(
        .INSTANCE_ID   ("lmem_fill"),
        .SIZE          (SIZE),
        .NUM_BLOCKS    (1),
        .NUM_LANES     (NUM_LANES),
        .NUM_BANKS     (NUM_BANKS),
        .WORD_SIZE     (WORD_SIZE),
        .ADDR_WIDTH    (ADDR_WIDTH),
        .TAG_WIDTH     (TAG_WIDTH),
        .DMA_WR_ENABLE (1),
        .DMA_RD_ENABLE (1),
        .DMA_TAG_WIDTH (DMA_TAG_WIDTH),
        .AMO_ENABLE    (0),
        .WF_ENABLE     (0),
        .STORE_MERGE   (0),
        .FILL_PORT     (1),
        .FILL_BUF      (FILL_BUF)
    ) lmem_unit (
        .clk        (clk),
        .reset      (reset),
    `ifdef PERF_ENABLE
        `UNUSED_PIN (lmem_perf),
    `endif
        .lsu_mem_if (lsu_mem_if),
        .dma_wr_if  (dma_wr_if),
        .dma_rd_if  (dma_rd_if),
        .dma_wr_hi_addr ('0)
    );

endmodule
