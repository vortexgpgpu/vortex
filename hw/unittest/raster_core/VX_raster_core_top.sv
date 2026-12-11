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

`include "VX_raster_define.vh"

module VX_raster_core_top import VX_gpu_pkg::*; import VX_raster_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter INSTANCE_IDX    = 0,
    parameter NUM_INSTANCES   = 1,
    parameter NUM_SLICES      = 1, // number of slices
    parameter TILE_LOGSIZE    = 5, // tile log size
    parameter BLOCK_LOGSIZE   = 2, // block log size
    parameter MEM_FIFO_DEPTH  = 8, // memory queue size
    parameter QUAD_FIFO_DEPTH = 8, // quad queue size
    parameter OUTPUT_QUADS    = 4   // number of output quads
) (
    input wire                              clk,
    input wire                              reset,

    input wire                              dcr_write_valid,
    input wire [VX_DCR_ADDR_WIDTH-1:0]     dcr_write_addr,
    input wire [VX_DCR_DATA_WIDTH-1:0]     dcr_write_data,

    input  wire                             launch_valid,
    input  wire [KMU_CTX_ID_BITS-1:0]       launch_ctx_id,
    output wire                             launch_ready,

    // The raster core emits fragment LAUNCHES now (header + stamp payload beats
    // on the KMU bus), not a stamp data bus.
    output wire                             raster_req_valid,
    output wire                             raster_busy,
    input wire                              raster_req_ready,

    output wire [RCACHE_NUM_REQS-1:0]       cache_req_valid,
    output wire [RCACHE_NUM_REQS-1:0]       cache_req_rw,
    output wire [RCACHE_NUM_REQS-1:0][RCACHE_WORD_SIZE-1:0] cache_req_byteen,
    output wire [RCACHE_NUM_REQS-1:0][RCACHE_ADDR_WIDTH-1:0] cache_req_addr,
    output wire [RCACHE_NUM_REQS-1:0][RCACHE_WORD_SIZE*8-1:0] cache_req_data,
    output wire [RCACHE_NUM_REQS-1:0][RCACHE_TAG_WIDTH-1:0] cache_req_tag,
    input  wire [RCACHE_NUM_REQS-1:0]       cache_req_ready,

    input wire  [RCACHE_NUM_REQS-1:0]       cache_rsp_valid,
    input wire  [RCACHE_NUM_REQS-1:0][RCACHE_WORD_SIZE*8-1:0] cache_rsp_data,
    input wire  [RCACHE_NUM_REQS-1:0][RCACHE_TAG_WIDTH-1:0] cache_rsp_tag,
    output wire [RCACHE_NUM_REQS-1:0]       cache_rsp_ready
`ifdef VX_CFG_EXT_GEOM_ENABLE
    ,
    // Geometry front end line port (to the L2).
    output wire                             geom_req_valid,
    output wire                             geom_req_rw,
    output wire [`VX_CFG_MEM_ADDR_WIDTH-`CLOG2(`VX_CFG_L1_LINE_SIZE)-1:0] geom_req_addr,
    output wire [`VX_CFG_L1_LINE_SIZE*8-1:0] geom_req_data,
    output wire [`VX_CFG_L1_LINE_SIZE-1:0]  geom_req_byteen,
    output wire [MEM_ATTR_WIDTH-1:0]        geom_req_attr,
    output wire [7:0]                       geom_req_tag,
    input  wire                             geom_req_ready,
    input  wire                             geom_rsp_valid,
    input  wire [`VX_CFG_L1_LINE_SIZE*8-1:0] geom_rsp_data,
    input  wire [7:0]                       geom_rsp_tag,
    output wire                             geom_rsp_ready
`endif
`ifdef VX_CFG_RASTER_EARLYZ_ENABLE
    ,
    // Early-Z committed-depth reads, on the OM's cache.
    output wire [OCACHE_NUM_REQS-1:0]       ez_req_valid,
    output wire [OCACHE_NUM_REQS-1:0][OCACHE_ADDR_WIDTH-1:0] ez_req_addr,
    output wire [OCACHE_NUM_REQS-1:0][OCACHE_EARLYZ_TAG_WIDTH-1:0] ez_req_tag,
    input  wire [OCACHE_NUM_REQS-1:0]       ez_req_ready,

    input wire  [OCACHE_NUM_REQS-1:0]       ez_rsp_valid,
    input wire  [OCACHE_NUM_REQS-1:0][OCACHE_WORD_SIZE*8-1:0] ez_rsp_data,
    input wire  [OCACHE_NUM_REQS-1:0][OCACHE_EARLYZ_TAG_WIDTH-1:0] ez_rsp_tag,
    output wire [OCACHE_NUM_REQS-1:0]       ez_rsp_ready
`endif
);

    VX_raster_perf_if perf_raster_if();
`ifndef PERF_ENABLE
    assign perf_raster_if.mem_reads    = '0;
    assign perf_raster_if.mem_latency  = '0;
    assign perf_raster_if.stall_cycles = '0;
    `UNUSED_VAR (perf_raster_if.mem_reads)
    `UNUSED_VAR (perf_raster_if.mem_latency)
    `UNUSED_VAR (perf_raster_if.stall_cycles)
`endif

    VX_dcr_bus_if dcr_bus_if();

    assign dcr_bus_if.req_valid     = dcr_write_valid;
    assign dcr_bus_if.req_data.rw   = 1'b1;
    assign dcr_bus_if.req_data.addr = dcr_write_addr;
    assign dcr_bus_if.req_data.data = dcr_write_data;
    `UNUSED_VAR (dcr_bus_if.rsp_valid)
    `UNUSED_VAR (dcr_bus_if.rsp_data)

    VX_raster_launch_if launch_if();

    assign launch_if.valid  = launch_valid;
    assign launch_if.ctx_id = launch_ctx_id;
    assign launch_ready    = launch_if.ready;

    VX_kmu_bus_if kmu_bus_if();

    assign raster_req_valid  = kmu_bus_if.valid;
    assign kmu_bus_if.ready  = raster_req_ready;
    `UNUSED_VAR (kmu_bus_if.data)
    `UNUSED_VAR (kmu_bus_if.kind)
    `UNUSED_VAR (kmu_bus_if.eop)
    `UNUSED_VAR (kmu_bus_if.dest)
    `UNUSED_VAR (kmu_bus_if.tail)

    VX_mem_bus_if #(
        .DATA_SIZE (RCACHE_WORD_SIZE),
        .TAG_WIDTH (RCACHE_TAG_WIDTH)
    ) cache_bus_if[RCACHE_NUM_REQS]();

    assign cache_req_valid = cache_bus_if[0].req_valid;
    assign cache_req_rw = cache_bus_if[0].req_data.rw;
    assign cache_req_byteen = cache_bus_if[0].req_data.byteen;
    assign cache_req_addr = cache_bus_if[0].req_data.addr;
    assign cache_req_data = cache_bus_if[0].req_data.data;
    assign cache_req_tag = cache_bus_if[0].req_data.tag;
    assign cache_bus_if[0].req_ready = cache_req_ready;
    `UNUSED_VAR (cache_bus_if[0].req_data.attr)

    assign cache_bus_if[0].rsp_valid = cache_rsp_valid;
    assign cache_bus_if[0].rsp_data.tag = cache_rsp_tag;
    assign cache_bus_if[0].rsp_data.data = cache_rsp_data;
    assign cache_rsp_ready = cache_bus_if[0].rsp_ready;

`ifdef VX_CFG_RASTER_EARLYZ_ENABLE
    VX_mem_bus_if #(
        .DATA_SIZE (OCACHE_WORD_SIZE),
        .TAG_WIDTH (OCACHE_EARLYZ_TAG_WIDTH)
    ) ez_bus_if[OCACHE_NUM_REQS]();

    for (genvar i = 0; i < OCACHE_NUM_REQS; ++i) begin : g_ez
        assign ez_req_valid[i] = ez_bus_if[i].req_valid;
        assign ez_req_addr[i]  = ez_bus_if[i].req_data.addr;
        assign ez_req_tag[i]   = ez_bus_if[i].req_data.tag;
        assign ez_bus_if[i].req_ready = ez_req_ready[i];
        `UNUSED_VAR (ez_bus_if[i].req_data.rw)
        `UNUSED_VAR (ez_bus_if[i].req_data.byteen)
        `UNUSED_VAR (ez_bus_if[i].req_data.data)
        `UNUSED_VAR (ez_bus_if[i].req_data.attr)

        assign ez_bus_if[i].rsp_valid     = ez_rsp_valid[i];
        assign ez_bus_if[i].rsp_data.tag  = ez_rsp_tag[i];
        assign ez_bus_if[i].rsp_data.data = ez_rsp_data[i];
        assign ez_rsp_ready[i] = ez_bus_if[i].rsp_ready;
    end
`endif

`ifdef VX_CFG_EXT_GEOM_ENABLE
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (UUID_WIDTH + 8)
    ) geom_bus_if();
    assign geom_req_valid  = geom_bus_if.req_valid;
    assign geom_req_rw     = geom_bus_if.req_data.rw;
    assign geom_req_addr   = geom_bus_if.req_data.addr;
    assign geom_req_data   = geom_bus_if.req_data.data;
    assign geom_req_byteen = geom_bus_if.req_data.byteen;
    assign geom_req_attr   = geom_bus_if.req_data.attr;
    assign geom_req_tag    = geom_bus_if.req_data.tag.value;
    assign geom_bus_if.req_ready = geom_req_ready;
    `UNUSED_VAR (geom_bus_if.req_data.tag.uuid)
    assign geom_bus_if.rsp_valid = geom_rsp_valid;
    assign geom_bus_if.rsp_data.data = geom_rsp_data;
    assign geom_bus_if.rsp_data.tag.value = geom_rsp_tag;
    assign geom_bus_if.rsp_data.tag.uuid = '0;
    assign geom_rsp_ready = geom_bus_if.rsp_ready;
`endif

    VX_raster_core #(
        .INSTANCE_ID     (INSTANCE_ID),
        .NUM_INSTANCES   (NUM_INSTANCES),
        .NUM_SLICES      (NUM_SLICES),
        .TILE_LOGSIZE    (TILE_LOGSIZE),
        .BLOCK_LOGSIZE   (BLOCK_LOGSIZE),
        .MEM_FIFO_DEPTH  (MEM_FIFO_DEPTH),
        .QUAD_FIFO_DEPTH (QUAD_FIFO_DEPTH),
        .OUTPUT_QUADS    (OUTPUT_QUADS)
    ) raster_core (
        `SCOPE_IO_BIND (0)
        .clk           (clk),
        .reset         (reset),
        .instance_idx  (`LOG2UP(NUM_INSTANCES)'(INSTANCE_IDX)),
    `ifdef PERF_ENABLE
        .perf_raster_if(perf_raster_if),
    `endif
        .dcr_bus_if    (dcr_bus_if),
        .launch_if     (launch_if),
        .kmu_bus_if    (kmu_bus_if),
        .cache_bus_if  (cache_bus_if),
    `ifdef VX_CFG_EXT_GEOM_ENABLE
        .geom_bus_if   (geom_bus_if),
    `endif
    `ifdef VX_CFG_RASTER_EARLYZ_ENABLE
        .earlyz_cache_bus_if (ez_bus_if),
    `endif
        .busy          (raster_busy)
    );

endmodule
