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

`include "VX_cache_define.vh"

module VX_cache_top import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID    = "",

    // Number of Word requests per cycle
    parameter NUM_REQS              = 4,

    // Number of memory ports
    parameter MEM_PORTS             = 1,

    // Size of cache in bytes (sectored LLC dcache config)
    parameter CACHE_SIZE            = `VX_CFG_DCACHE_SIZE,
    // Size of line inside a bank in bytes (128B when sectoring is active)
    parameter LINE_SIZE             = `VX_CFG_DCACHE_LINE_SIZE,
    // Sector = mem-transaction granule (64B => 2 sectors/128B line)
    parameter SECTOR_SIZE           = `VX_CFG_DCACHE_SECTOR_SIZE,
    // Number of banks
    parameter NUM_BANKS             = 4,
    // Number of associative ways
    parameter NUM_WAYS              = `VX_CFG_DCACHE_NUM_WAYS,
    // Size of a word in bytes (dcache request / coalescer-output granule)
    parameter WORD_SIZE             = `VX_CFG_DCACHE_WORD_SIZE,

    // Core Response Queue Size
    parameter CRSQ_SIZE             = 0,
    // Miss Reserv Queue Knob
    parameter MSHR_SIZE             = 16,
    // Memory Response Queue Size
    parameter MRSQ_SIZE             = 8,
    parameter MREQ_SIZE             = 0,

    // Enable cache writeable
    parameter WRITE_ENABLE          = 1,

    // Enable cache writeback (LLC dcache is writeback)
    parameter WRITEBACK             = `VX_CFG_DCACHE_WRITEBACK,

    // Enable dirty bytes on writeback
    parameter DIRTY_BYTES           = `VX_CFG_DCACHE_DIRTYBYTES,

    // Write misses allocate without a fill (write-validate)
    parameter LAZY_FETCH            = `VX_CFG_DCACHE_LAZY_FETCH,

    // Same-word read merge across the ports, as the dcache merges the
    // channels of one LSU block
    parameter READ_MERGE            = `VX_CFG_DCACHE_READ_MERGE ? NUM_REQS : 0,

    // Bank pipeline depth (capacity-scaled)
    parameter LATENCY               = `VX_CFG_DCACHE_LATENCY,

    // core request tag size
    parameter TAG_WIDTH             = 16 + UUID_WIDTH,

    // Core response output buffer
    parameter CORE_OUT_BUF          = 3,

    // Enable AMO support (synth #1 = 0; flip to 1 for the AMO timing run)
    parameter AMO_ENABLE            = 1,

    // LLC role: 1 exercises the local AMO read-modify-write commit (g_commit),
    // the path that interacts with the deferred data pipeline.
    parameter IS_LLC                = 1,

    // Memory request output buffer
    parameter MEM_OUT_BUF           = 3,

    // Hashed bank select
    parameter BANK_HASH             = (NUM_BANKS >= 4),
    // Hashed set index
    parameter SET_HASH              = `VX_CFG_DCACHE_SET_HASH,
    parameter NC_ENABLE             = 0,
    parameter bit SLICE_BIND            = 0,
    parameter SLICE_GRANULE         = L2_SLICE_GRANULE,

    // The cache's memory tag; the uncached bypass widens it by a select bit
    // over the wider of the fill and bypass tags (as in VX_cache_wrap)
    parameter MEM_TAG_WIDTH         = NC_ENABLE ? (`MAX(cache_mem_tag_width(MSHR_SIZE, NUM_BANKS, MEM_PORTS, UUID_WIDTH),
                                                        cache_bypass_tag_width(NUM_REQS, (SLICE_BIND ? 1 : MEM_PORTS), SECTOR_SIZE, WORD_SIZE, TAG_WIDTH)) + 1)
                                                : cache_mem_tag_width(MSHR_SIZE, NUM_BANKS, MEM_PORTS, UUID_WIDTH)
 ) (
    input wire clk,
    input wire reset,

// PERF
`ifdef PERF_ENABLE
    output cache_perf_t cache_perf,
`endif

    // Core request
    input  wire                     core_req_valid [NUM_REQS],
    input  wire                     core_req_rw [NUM_REQS],
    input  wire[WORD_SIZE-1:0]      core_req_byteen [NUM_REQS],
    input  wire[`CS_WORD_ADDR_WIDTH-1:0] core_req_addr [NUM_REQS],
    input  wire[MEM_ATTR_WIDTH-1:0] core_req_attr [NUM_REQS],
    input  wire[`CS_WORD_WIDTH-1:0] core_req_data [NUM_REQS],
    input  wire[TAG_WIDTH-1:0]      core_req_tag [NUM_REQS],
    output wire                     core_req_ready [NUM_REQS],

    // Core response
    output wire                     core_rsp_valid [NUM_REQS],
    output wire[`CS_WORD_WIDTH-1:0] core_rsp_data [NUM_REQS],
    output wire[TAG_WIDTH-1:0]      core_rsp_tag [NUM_REQS],
    input  wire                     core_rsp_ready [NUM_REQS],

    // Memory request (sector-granular; = line when 1 sector/line)
    output wire                     mem_req_valid [MEM_PORTS],
    output wire                     mem_req_rw [MEM_PORTS],
    output wire [SECTOR_SIZE-1:0]   mem_req_byteen [MEM_PORTS],
    output wire [`CS_MEM_SECTOR_ADDR_WIDTH-1:0] mem_req_addr [MEM_PORTS],
    output wire [`CS_SECTOR_WIDTH-1:0] mem_req_data [MEM_PORTS],
    output wire [MEM_TAG_WIDTH-1:0] mem_req_tag [MEM_PORTS],
    input  wire                     mem_req_ready [MEM_PORTS],

    // Memory response
    input  wire                     mem_rsp_valid [MEM_PORTS],
    input  wire [`CS_SECTOR_WIDTH-1:0] mem_rsp_data [MEM_PORTS],
    input  wire [MEM_TAG_WIDTH-1:0] mem_rsp_tag [MEM_PORTS],
    output wire                     mem_rsp_ready [MEM_PORTS]
);
    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) core_bus_if[NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (SECTOR_SIZE),
        .TAG_WIDTH (MEM_TAG_WIDTH)
    ) mem_bus_if[MEM_PORTS]();

    // Core request
    for (genvar i = 0; i < NUM_REQS; ++i) begin
        assign core_bus_if[i].req_valid = core_req_valid[i];
        assign core_bus_if[i].req_data.rw = core_req_rw[i];
        assign core_bus_if[i].req_data.byteen = core_req_byteen[i];
        assign core_bus_if[i].req_data.addr = core_req_addr[i];
        assign core_bus_if[i].req_data.attr = core_req_attr[i];
        assign core_bus_if[i].req_data.data = core_req_data[i];
        assign core_bus_if[i].req_data.tag = core_req_tag[i];
        assign core_req_ready[i] = core_bus_if[i].req_ready;
    end

    // Core response
    for (genvar i = 0; i < NUM_REQS; ++i) begin
        assign core_rsp_valid[i]= core_bus_if[i].rsp_valid;
        assign core_rsp_data[i] = core_bus_if[i].rsp_data.data;
        assign core_rsp_tag[i]  = core_bus_if[i].rsp_data.tag;
        assign core_bus_if[i].rsp_ready = core_rsp_ready[i];
    end

    // Memory request
    for (genvar i = 0; i < MEM_PORTS; ++i) begin
        assign mem_req_valid[i] = mem_bus_if[i].req_valid;
        assign mem_req_rw[i]  = mem_bus_if[i].req_data.rw;
        assign mem_req_byteen[i]= mem_bus_if[i].req_data.byteen;
        assign mem_req_addr[i] = mem_bus_if[i].req_data.addr;
        assign mem_req_data[i] = mem_bus_if[i].req_data.data;
        assign mem_req_tag[i] = mem_bus_if[i].req_data.tag;
        assign mem_bus_if[i].req_ready = mem_req_ready[i];
    end

    // Memory response
    for (genvar i = 0; i < MEM_PORTS; ++i) begin
        assign mem_bus_if[i].rsp_valid = mem_rsp_valid[i];
        assign mem_bus_if[i].rsp_data.data = mem_rsp_data[i];
        assign mem_bus_if[i].rsp_data.tag = mem_rsp_tag[i];
        assign mem_rsp_ready[i] = mem_bus_if[i].rsp_ready;
    end

    VX_cache_wrap #(
        .INSTANCE_ID    (INSTANCE_ID),
        .CACHE_SIZE     (CACHE_SIZE),
        .LINE_SIZE      (LINE_SIZE),
        .SECTOR_SIZE    (SECTOR_SIZE),
        .NUM_BANKS      (NUM_BANKS),
        .NUM_WAYS       (NUM_WAYS),
        .WORD_SIZE      (WORD_SIZE),
        .NUM_REQS       (NUM_REQS),
        .MEM_PORTS      (MEM_PORTS),
        .CRSQ_SIZE      (CRSQ_SIZE),
        .MSHR_SIZE      (MSHR_SIZE),
        .MRSQ_SIZE      (MRSQ_SIZE),
        .MREQ_SIZE      (MREQ_SIZE),
        .LATENCY        (LATENCY),
        .TAG_WIDTH      (TAG_WIDTH),
        .WRITE_ENABLE   (WRITE_ENABLE),
        .WRITEBACK      (WRITEBACK),
        .DIRTY_BYTES    (DIRTY_BYTES),
        .LAZY_FETCH     (LAZY_FETCH),
        .READ_MERGE     (READ_MERGE),
        .AMO_ENABLE     (AMO_ENABLE),
        .IS_LLC         (IS_LLC),
        .BANK_HASH      (BANK_HASH),
        .SET_HASH       (SLICE_BIND ? 0 : SET_HASH),
        .NC_ENABLE      (NC_ENABLE),
        .SLICE_BIND     (SLICE_BIND),
        .SLICE_GRANULE  (SLICE_GRANULE),
        .CORE_OUT_BUF   (CORE_OUT_BUF),
        .MEM_OUT_BUF    (MEM_OUT_BUF)
    ) cache (
    `ifdef PERF_ENABLE
        .cache_perf     (cache_perf),
    `endif
        .clk            (clk),
        .reset          (reset),
        .core_bus_if    (core_bus_if),
        .mem_bus_if     (mem_bus_if),
        `UNUSED_PIN (req_empty),
        `UNUSED_PIN (store_staged_empty)
    );

endmodule
