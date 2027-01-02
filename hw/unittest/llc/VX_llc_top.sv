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

// The last-level cache as one cluster builds it: VX_cluster's L2 instance,
// with its parameters, its request ports (sockets, graphics, page walker,
// command processor) and its memory ports flattened to wires.
module VX_llc_top import VX_gpu_pkg::*; #(
    parameter CORE_ADDR_W = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(L2_WORD_SIZE),
    parameter MEM_ADDR_W  = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(L2_SECTOR_SIZE),
    parameter CORE_REQ_W  = 1 + CORE_ADDR_W + L2_WORD_SIZE * 9 + `UP(MEM_ATTR_WIDTH) + L2_TAG_WIDTH,
    parameter CORE_RSP_W  = L2_WORD_SIZE * 8 + L2_TAG_WIDTH,
    parameter MEM_REQ_W   = 1 + MEM_ADDR_W + L2_SECTOR_SIZE * 9 + `UP(MEM_ATTR_WIDTH) + L2_MEM_TAG_WIDTH,
    parameter MEM_RSP_W   = L2_SECTOR_SIZE * 8 + L2_MEM_TAG_WIDTH
) (
    input  wire                  clk,
    input  wire                  reset,

`ifdef PERF_ENABLE
    output cache_perf_t          cache_perf,
`endif

    input  wire [L2_CACHE_REQS-1:0]                 core_req_valid,
    input  wire [L2_CACHE_REQS-1:0][CORE_REQ_W-1:0] core_req_data,
    output wire [L2_CACHE_REQS-1:0]                 core_req_ready,
    output wire [L2_CACHE_REQS-1:0]                 core_rsp_valid,
    output wire [L2_CACHE_REQS-1:0][CORE_RSP_W-1:0] core_rsp_data,
    input  wire [L2_CACHE_REQS-1:0]                 core_rsp_ready,

    output wire [L2_MEM_PORTS-1:0]                  mem_req_valid,
    output wire [L2_MEM_PORTS-1:0][MEM_REQ_W-1:0]   mem_req_data,
    input  wire [L2_MEM_PORTS-1:0]                  mem_req_ready,
    input  wire [L2_MEM_PORTS-1:0]                  mem_rsp_valid,
    input  wire [L2_MEM_PORTS-1:0][MEM_RSP_W-1:0]   mem_rsp_data,
    output wire [L2_MEM_PORTS-1:0]                  mem_rsp_ready,

    output wire                  req_empty
);
    VX_mem_bus_if #(
        .DATA_SIZE (L2_WORD_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) core_bus_if[L2_CACHE_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (L2_SECTOR_SIZE),
        .TAG_WIDTH (L2_MEM_TAG_WIDTH)
    ) mem_bus_if[L2_MEM_PORTS]();

    `STATIC_ASSERT($bits(core_bus_if[0].req_data) == CORE_REQ_W, ("core request width"))
    `STATIC_ASSERT($bits(mem_bus_if[0].req_data) == MEM_REQ_W, ("memory request width"))

    for (genvar i = 0; i < L2_CACHE_REQS; ++i) begin : g_core
        assign core_bus_if[i].req_valid = core_req_valid[i];
        assign core_bus_if[i].req_data  = core_req_data[i];
        assign core_req_ready[i]        = core_bus_if[i].req_ready;
        assign core_rsp_valid[i]        = core_bus_if[i].rsp_valid;
        assign core_rsp_data[i]         = core_bus_if[i].rsp_data;
        assign core_bus_if[i].rsp_ready = core_rsp_ready[i];
    end

    for (genvar i = 0; i < L2_MEM_PORTS; ++i) begin : g_mem
        assign mem_req_valid[i]        = mem_bus_if[i].req_valid;
        assign mem_req_data[i]         = mem_bus_if[i].req_data;
        assign mem_bus_if[i].req_ready = mem_req_ready[i];
        assign mem_bus_if[i].rsp_valid = mem_rsp_valid[i];
        assign mem_bus_if[i].rsp_data  = mem_rsp_data[i];
        assign mem_rsp_ready[i]        = mem_bus_if[i].rsp_ready;
    end

    // parameters as VX_cluster's l2cache
    VX_cache_wrap #(
        .INSTANCE_ID    ("llc_top"),
        .CACHE_SIZE     (`VX_CFG_L2_SIZE),
        .LINE_SIZE      (`VX_CFG_L2_LINE_SIZE),
        .SECTOR_SIZE    (L2_SECTOR_SIZE),
        .NUM_BANKS      (L2_NUM_BANKS),
        .NUM_WAYS       (`VX_CFG_L2_NUM_WAYS),
        .WORD_SIZE      (L2_WORD_SIZE),
        .NUM_REQS       (L2_CACHE_REQS),
        .MEM_PORTS      (L2_MEM_PORTS),
        .CRSQ_SIZE      (`VX_CFG_L2_CRSQ_SIZE),
        .MSHR_SIZE      (`VX_CFG_L2_MSHR_SIZE),
        .MRSQ_SIZE      (`VX_CFG_L2_MRSQ_SIZE),
        .MREQ_SIZE      (`VX_CFG_L2_MREQ_SIZE),
        .LATENCY        (`VX_CFG_L2_LATENCY),
        .TAG_WIDTH      (L2_TAG_WIDTH),
        .WRITE_ENABLE   (1),
        .WRITEBACK      (`VX_CFG_L2_WRITEBACK),
        .DIRTY_BYTES    (`VX_CFG_L2_DIRTYBYTES),
        .LAZY_FETCH     (`VX_CFG_L2_LAZY_FETCH),
        .WRITE_AROUND   (CP_ON_L2),
        .REPL_POLICY    (`VX_CFG_L2_REPL_POLICY),
        .CORE_OUT_BUF   (3),
        .MEM_OUT_BUF    (3),
        .CORE_REQ_SKID  (1),
        .NC_ENABLE      (1),
        .PASSTHRU       (!`VX_CFG_L2_ENABLED),
        .IS_LLC         (L2_IS_LLC),
        .SHARED_LLC     (L2_SHARED_LLC),
        .SLICE_BIND     (L2_SLICE_BIND),
        .SLICE_GRANULE  (L2_SLICE_GRANULE),
        .BANK_HASH      (`VX_CFG_L2_BANK_HASH),
        .AMO_ENABLE     (`VX_CFG_EXT_A_ENABLED),
        .WRSP_PORTS     (L2_CACHE_REQS'(`VX_CFG_EXT_GEOM_ENABLED) << L2_GFX_GEOM_IDX)
    ) l2cache (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .cache_perf     (cache_perf),
    `endif
        .core_bus_if    (core_bus_if),
        .mem_bus_if     (mem_bus_if),
        .req_empty      (req_empty),
        `UNUSED_PIN (store_staged_empty)
    );

endmodule
