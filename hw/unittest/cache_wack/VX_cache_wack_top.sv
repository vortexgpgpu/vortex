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

// Test wrapper of the cache for the write acknowledgement (wack attribute of
// the memory bus): the cache with flat ports, and the wack bit of its memory
// side brought out so the testbench can see that it never leaves the cache.
// Words are whole 64-byte lines, as on the DTCU's ports.

// The cache under test is chosen with macros (the cache's parameters are
// meant to be given as literals):
//   WACK_KIND_WB undefined: write-through, one sector per line, not the last
//     level: the socket dcache under an L2. WACK_LATENCY sets its pipeline
//     depth (2; 3 is the depth of the paper machine's 32 KB dcache).
//   WACK_KIND_WB defined:   writeback last-level cache with two 64-byte
//     sectors per line and one memory port per bank: the L2.
//   WACK_BANKS: number of banks.

`ifndef WACK_BANKS
`define WACK_BANKS 2
`endif
`ifndef WACK_LATENCY
`define WACK_LATENCY 2
`endif

module VX_cache_wack_top import VX_gpu_pkg::*; #(
`ifdef WACK_KIND_WB
    parameter NUM_REQS     = 3,
    parameter MEM_PORTS    = `WACK_BANKS,
    parameter CACHE_SIZE   = 4096,
    parameter LINE_SIZE    = 128,
    parameter WRITEBACK    = 1,
    parameter LATENCY      = 4,
    parameter IS_LLC       = 1,
`else
    parameter NUM_REQS     = 4,
    parameter MEM_PORTS    = 1,
    parameter CACHE_SIZE   = 2048,
    parameter LINE_SIZE    = 64,
    parameter WRITEBACK    = 0,
    parameter LATENCY      = `WACK_LATENCY,
    parameter IS_LLC       = 0,
`endif
    parameter SECTOR_SIZE  = 64,
    parameter NUM_BANKS    = `WACK_BANKS,
    parameter NUM_WAYS     = 2,
    parameter WORD_SIZE    = 64,
    parameter MSHR_SIZE    = 16,
    parameter AMO_ENABLE   = 1,
    parameter TAG_WIDTH    = 16 + UUID_WIDTH,
    parameter MEM_TAG_WIDTH = `CACHE_MEM_TAG_WIDTH(MSHR_SIZE, NUM_BANKS, MEM_PORTS, UUID_WIDTH)
) (
    input wire clk,
    input wire reset,

    input  wire                     core_req_valid [NUM_REQS],
    input  wire                     core_req_rw [NUM_REQS],
    input  wire                     core_req_wack [NUM_REQS],
    input  wire                     core_req_amo [NUM_REQS],  // an atomic operation on the enabled bytes:
    input  wire                     core_req_add [NUM_REQS],  // an add (1) or an OR (0)
    input  wire [WORD_SIZE-1:0]     core_req_byteen [NUM_REQS],
    input  wire [`CS_WORD_ADDR_WIDTH-1:0] core_req_addr [NUM_REQS],
    input  wire [`CS_WORD_WIDTH-1:0] core_req_data [NUM_REQS],
    input  wire [15:0]              core_req_tag [NUM_REQS],
    output wire                     core_req_ready [NUM_REQS],

    output wire                     core_rsp_valid [NUM_REQS],
    output wire [`CS_WORD_WIDTH-1:0] core_rsp_data [NUM_REQS],
    output wire [15:0]              core_rsp_tag [NUM_REQS],
    input  wire                     core_rsp_ready [NUM_REQS],

    output wire                     mem_req_valid [MEM_PORTS],
    output wire                     mem_req_rw [MEM_PORTS],
    output wire                     mem_req_wack [MEM_PORTS],
    output wire [SECTOR_SIZE-1:0]   mem_req_byteen [MEM_PORTS],
    output wire [`CS_MEM_SECTOR_ADDR_WIDTH-1:0] mem_req_addr [MEM_PORTS],
    output wire [`CS_SECTOR_WIDTH-1:0] mem_req_data [MEM_PORTS],
    output wire [63:0]              mem_req_tag [MEM_PORTS],
    input  wire                     mem_req_ready [MEM_PORTS],

    input  wire                     mem_rsp_valid [MEM_PORTS],
    input  wire [`CS_SECTOR_WIDTH-1:0] mem_rsp_data [MEM_PORTS],
    input  wire [63:0]              mem_rsp_tag [MEM_PORTS],
    output wire                     mem_rsp_ready [MEM_PORTS]
);
    `STATIC_ASSERT (MEM_TAG_WIDTH <= 64, ("the wrapper carries memory tags of at most 64 bits"))

    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) core_bus_if[NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (SECTOR_SIZE),
        .TAG_WIDTH (MEM_TAG_WIDTH)
    ) mem_bus_if[MEM_PORTS]();

    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core
        mem_bus_attr_t attr;
        always @(*) begin
            attr      = '0;
            attr.wack = core_req_wack[i];
            attr.amo.amo_valid = core_req_amo[i];
            attr.amo.amo_op    = core_req_add[i] ? AMO_OP_ADD : AMO_OP_OR;
            attr.amo.hart_id   = HART_ID_WIDTH'(i);
        end
        assign core_bus_if[i].req_valid       = core_req_valid[i];
        assign core_bus_if[i].req_data.rw     = core_req_rw[i];
        assign core_bus_if[i].req_data.byteen = core_req_byteen[i];
        assign core_bus_if[i].req_data.addr   = core_req_addr[i];
        assign core_bus_if[i].req_data.attr   = attr;
        assign core_bus_if[i].req_data.data   = core_req_data[i];
        assign core_bus_if[i].req_data.tag    = TAG_WIDTH'(core_req_tag[i]);
        assign core_req_ready[i]              = core_bus_if[i].req_ready;

        assign core_rsp_valid[i] = core_bus_if[i].rsp_valid;
        assign core_rsp_data[i]  = core_bus_if[i].rsp_data.data;
        assign core_rsp_tag[i]   = 16'(core_bus_if[i].rsp_data.tag);
        assign core_bus_if[i].rsp_ready = core_rsp_ready[i];
    end

    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem
        assign mem_req_valid[i]  = mem_bus_if[i].req_valid;
        assign mem_req_rw[i]     = mem_bus_if[i].req_data.rw;
        assign mem_req_wack[i]   = mem_bus_if[i].req_data.attr[MEM_ATTR_WACK_OFFS];
        assign mem_req_byteen[i] = mem_bus_if[i].req_data.byteen;
        assign mem_req_addr[i]   = mem_bus_if[i].req_data.addr;
        assign mem_req_data[i]   = mem_bus_if[i].req_data.data;
        assign mem_req_tag[i]    = 64'(mem_bus_if[i].req_data.tag);
        assign mem_bus_if[i].req_ready = mem_req_ready[i];

        assign mem_bus_if[i].rsp_valid     = mem_rsp_valid[i];
        assign mem_bus_if[i].rsp_data.data = mem_rsp_data[i];
        assign mem_bus_if[i].rsp_data.tag  = MEM_TAG_WIDTH'(mem_rsp_tag[i]);
        assign mem_rsp_ready[i]            = mem_bus_if[i].rsp_ready;
    end

    VX_cache_wrap #(
        .INSTANCE_ID  ("cache"),
        .CACHE_SIZE   (CACHE_SIZE),
        .LINE_SIZE    (LINE_SIZE),
        .SECTOR_SIZE  (SECTOR_SIZE),
        .NUM_BANKS    (NUM_BANKS),
        .NUM_WAYS     (NUM_WAYS),
        .WORD_SIZE    (WORD_SIZE),
        .NUM_REQS     (NUM_REQS),
        .MEM_PORTS    (MEM_PORTS),
        .MSHR_SIZE    (MSHR_SIZE),
        .LATENCY      (LATENCY),
        .TAG_WIDTH    (TAG_WIDTH),
        .WRITE_ENABLE (1),
        .WRITEBACK    (WRITEBACK),
        .DIRTY_BYTES  (0),
        .AMO_ENABLE   (AMO_ENABLE),
        .IS_LLC       (IS_LLC),
        .NC_ENABLE    (0),
        .CORE_OUT_BUF (3),
        .MEM_OUT_BUF  (3)
    ) cache (
        .clk          (clk),
        .reset        (reset),
        .core_bus_if  (core_bus_if),
        .mem_bus_if   (mem_bus_if)
    );

endmodule
