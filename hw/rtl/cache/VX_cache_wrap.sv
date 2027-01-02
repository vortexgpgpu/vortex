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

module VX_cache_wrap import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID    = "",

    parameter TAG_SEL_IDX           = 0,

    parameter NUM_REQS              = 4,      // Number of Word requests per cycle

    parameter MEM_PORTS             = 1,      // Number of memory ports

    parameter CACHE_SIZE            = 4096,   // Size of cache in bytes
    parameter LINE_SIZE             = 64,     // Size of line inside a bank in bytes
    parameter NUM_BANKS             = 4,      // Number of banks
    parameter NUM_WAYS              = 4,      // Number of associative ways
    parameter WORD_SIZE             = 16,     // Size of a word in bytes
    parameter SECTOR_SIZE           = LINE_SIZE, // Size of a sector in bytes (mem-request granule); = LINE_SIZE => 1 sector

    parameter CRSQ_SIZE             = 0,      // Core Response Queue Size
    parameter MSHR_SIZE             = 16,     // Miss Reserv Queue Knob
    parameter MRSQ_SIZE             = 4,      // Memory Response Queue Size
    parameter MREQ_SIZE             = 0,      // Memory Request Queue Size (0 = derived minimum)

    parameter LATENCY               = 2,      // Bank pipeline depth (2 = classic lookup+commit; larger defers the data array)

    parameter WRITE_ENABLE          = 1,      // Enable cache writeable

    parameter WRITEBACK             = 0,      // Enable cache writeback

    parameter DIRTY_BYTES           = 0,      // Enable dirty bytes on writeback

    parameter LAZY_FETCH            = 0,      // Write misses allocate without a fill (write-validate)

    parameter WRITE_AROUND          = 0,      // Write misses flagged no-allocate go to memory (write-back only)

    parameter REPL_POLICY           = `CS_REPL_FIFO, // Replacement policy

    parameter TAG_WIDTH             = UUID_WIDTH + 1, // core request tag size

    parameter NC_ENABLE             = 0,      // enable bypass for non-cacheable addresses

    parameter PASSTHRU              = 0,      // Force bypass for all requests

    parameter CORE_OUT_BUF          = 3,      // Core response output buffer

    parameter MEM_OUT_BUF           = 3,      // Memory request output buffer

    parameter CORE_REQ_SKID         = 0,      // Banks behind an unbuffered request crossbar take requests through a skid register

    parameter IS_LLC                = 0,      // Set when this cache is the LLC (enables AMO completion at this level).
    parameter SHARED_LLC            = 0,      // The LLC serves every memory client alone (point of coherence).
    parameter NEXT_IS_POC           = 1,      // The next level is the point of coherence: an acquire alone stops here.
    parameter FLUSH_FORWARD         = 1,      // A flush also flushes the next level.
    parameter BANK_HASH             = 0,      // Hashed bank select (cache_bank_hash).
    parameter SET_HASH              = 0,      // Hashed set index (cache_set_hash).
    parameter bit SLICE_BIND            = 0,
    parameter SLICE_GRANULE         = 1,
    parameter READ_MERGE            = 0,      // Merge same-word reads within groups of this many adjacent ports (0: off).
    parameter READ_MERGE_LINE       = 0,      // Merge any reads of the same line instead, each port keeping its own tag and word.
    parameter PORT_STAGES           = 1,      // A request stage at the ports over more than four, and with read merging a response stage over more than two.

    parameter AMO_ENABLE            = 0,      // Enable atomic operations in cache banks.

    // Core ports whose writes may ask for a response (mem_bus_attr_t::is_wrsp);
    // the bit is cleared on every other port.
    parameter [NUM_REQS-1:0] WRSP_PORTS = '0,

    // Requesters whose stores are counted apart past the request stage, told
    // by the tag bits at TAG_SEL_IDX (zero: not counted), each in groups of
    // adjacent ports.
    parameter STORE_OWNERS          = 0,
    parameter STORE_GROUPS          = 1
 ) (

    input wire clk,
    input wire reset,

`ifdef PERF_ENABLE
    output cache_perf_t     cache_perf,
`endif
    VX_mem_bus_if.slave     core_bus_if [NUM_REQS],
    VX_mem_bus_if.master    mem_bus_if [MEM_PORTS],

    // no uncached or outgoing request waiting in the bypass path
    output wire             req_empty,
    // per owner and port group: none of its stores from the group's ports is
    // between a port's request stage and its bank (always set without the
    // cache)
    output wire [`UP(STORE_OWNERS)-1:0][STORE_GROUPS-1:0] store_staged_empty
);
    `STATIC_ASSERT(NUM_BANKS == (1 << `CLOG2(NUM_BANKS)), ("invalid parameter"))
    localparam CACHE_MEM_TAG_WIDTH = cache_mem_tag_width(MSHR_SIZE, NUM_BANKS, MEM_PORTS, UUID_WIDTH);
    localparam BYPASS_TAG_WIDTH = cache_bypass_tag_width(NUM_REQS, (SLICE_BIND ? 1 : MEM_PORTS), SECTOR_SIZE, WORD_SIZE, TAG_WIDTH);
    localparam NC_TAG_WIDTH = `MAX(CACHE_MEM_TAG_WIDTH, BYPASS_TAG_WIDTH) + 1;
    localparam MEM_TAG_WIDTH = PASSTHRU ? BYPASS_TAG_WIDTH : (NC_ENABLE ? NC_TAG_WIDTH : CACHE_MEM_TAG_WIDTH);
    localparam BYPASS_ENABLE = (NC_ENABLE || PASSTHRU);
    // Under the bypass, its arbiters sit behind the cache's outputs, so the
    // crossbars feeding them need a registered ready. An omega crossbar (more
    // than two inputs or outputs) already has one at its inner stages; a single
    // switch, and the merged response arbiters, take a 2-entry output instead.
    localparam MEM_XBAR_OMEGA = (NUM_BANKS > 2) || (MEM_PORTS > 2);
    localparam RSP_XBAR_OMEGA = !(READ_MERGE > 1 && NUM_REQS > 1) && ((NUM_BANKS > 2) || (NUM_REQS > 2));
    localparam BYPASS_MEM_OUT_BUF  = (NUM_BANKS > 1 && !MEM_XBAR_OMEGA) ? 2 : 1;
    localparam BYPASS_CORE_OUT_BUF = RSP_XBAR_OMEGA ? 1 : 2;

    // the core requests, is_wrsp kept only on the WRSP_PORTS
    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) core_bus_in_if[NUM_REQS]();
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_bus_in
        assign core_bus_in_if[i].req_valid = core_bus_if[i].req_valid;
        if (MEM_ATTR_WRSP) begin : g_wrsp
            always_comb begin
                core_bus_in_if[i].req_data = core_bus_if[i].req_data;
                core_bus_in_if[i].req_data.attr[MEM_ATTR_WRSP_OFFS] = core_bus_if[i].req_data.attr[MEM_ATTR_WRSP_OFFS] && WRSP_PORTS[i];
            end
        end else begin : g_no_wrsp
            `UNUSED_PARAM (WRSP_PORTS)
            assign core_bus_in_if[i].req_data = core_bus_if[i].req_data;
        end
        assign core_bus_if[i].req_ready = core_bus_in_if[i].req_ready;
        assign core_bus_if[i].rsp_valid = core_bus_in_if[i].rsp_valid;
        assign core_bus_if[i].rsp_data  = core_bus_in_if[i].rsp_data;
        assign core_bus_in_if[i].rsp_ready = core_bus_if[i].rsp_ready;
    end

    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) core_bus_cache_if[NUM_REQS]();
    VX_mem_bus_if #(
        .DATA_SIZE (SECTOR_SIZE),
        .TAG_WIDTH (CACHE_MEM_TAG_WIDTH)
    ) mem_bus_cache_if[MEM_PORTS]();
    VX_mem_bus_if #(
        .DATA_SIZE (SECTOR_SIZE),
        .TAG_WIDTH (MEM_TAG_WIDTH)
    ) mem_bus_tmp_if[MEM_PORTS]();
    if (BYPASS_ENABLE) begin : g_bypass
        VX_cache_bypass #(
            .NUM_REQS          (NUM_REQS),
            .MEM_PORTS         (MEM_PORTS),
            .TAG_SEL_IDX       (TAG_SEL_IDX),
            .CACHE_ENABLE      (!PASSTHRU),
            .SLICE_BIND        (SLICE_BIND),
            .SLICE_GRANULE     (SLICE_GRANULE),
            .WORD_SIZE         (WORD_SIZE),
            .LINE_SIZE         (SECTOR_SIZE),
            .CORE_ADDR_WIDTH   (`CS_WORD_ADDR_WIDTH),
            .CORE_TAG_WIDTH    (TAG_WIDTH),
            .MEM_ADDRW    (`CS_MEM_SECTOR_ADDR_WIDTH),
            .MEM_TAG_IN_WIDTH  (CACHE_MEM_TAG_WIDTH),
            .CORE_OUT_BUF      (CORE_OUT_BUF),
            .MEM_OUT_BUF       (MEM_OUT_BUF)
        ) cache_bypass (
            .clk            (clk),
            .reset          (reset),
            .core_bus_in_if (core_bus_in_if),
            .core_bus_out_if(core_bus_cache_if),
            .mem_bus_in_if  (mem_bus_cache_if),
            .mem_bus_out_if (mem_bus_tmp_if),
            .req_empty      (req_empty)
        );
    end else begin : g_no_bypass
        assign req_empty = 1'b1;
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_bus_cache_if
            VX_mem_bus_connect core_bus_cache_connect (
                .bus_in_if  (core_bus_in_if[i]),
                .bus_out_if (core_bus_cache_if[i])
            );
        end
        for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_bus_tmp_if
            VX_mem_bus_connect mem_bus_tmp_connect (
                .bus_in_if  (mem_bus_cache_if[i]),
                .bus_out_if (mem_bus_tmp_if[i])
            );
        end
    end
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_bus_if
        if (WRITE_ENABLE) begin : g_we
            VX_mem_bus_connect mem_bus_connect (
                .bus_in_if  (mem_bus_tmp_if[i]),
                .bus_out_if (mem_bus_if[i])
            );
        end else begin : g_ro
            VX_mem_bus_connect #(
                .READ_ONLY (1)
            ) mem_bus_connect (
                .bus_in_if  (mem_bus_tmp_if[i]),
                .bus_out_if (mem_bus_if[i])
            );
        end
    end
    if (PASSTHRU == 0) begin : g_cache
    `ifdef VX_CFG_CLOCK_GATING_ENABLE
        // The cache's clock runs while it is busy, while a valid is on any of its
        // ports in either direction (so a waiting handshake completes on both
        // sides), and for the gate's linger after that.
        wire cache_clk;
        wire cache_cg_busy;
        wire [2*NUM_REQS+2*MEM_PORTS-1:0] wake;
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_wake
            assign wake[2*i+0] = core_bus_cache_if[i].req_valid;
            assign wake[2*i+1] = core_bus_cache_if[i].rsp_valid;
        end
        for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_wake
            assign wake[2*NUM_REQS+2*i+0] = mem_bus_cache_if[i].req_valid;
            assign wake[2*NUM_REQS+2*i+1] = mem_bus_cache_if[i].rsp_valid;
        end

        wire clk_en;
        VX_idle_clockgate cache_cg (
            .clk_in  (clk),
            .reset   (reset),
            .active  (cache_cg_busy || (| wake)),
            .clk_en  (clk_en),
            .clk_out (cache_clk)
        );

        // Each port is checked on its own, so a port missing from wake fires.
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_check
            `RUNTIME_ASSERT(clk_en || ~core_bus_cache_if[i].req_valid,
                ("%t: %s clock gated with a core request on port %0d", $time, INSTANCE_ID, i))
            `RUNTIME_ASSERT(clk_en || ~core_bus_cache_if[i].rsp_valid,
                ("%t: %s clock gated with a core response on port %0d", $time, INSTANCE_ID, i))
        end
        for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_check
            `RUNTIME_ASSERT(clk_en || ~mem_bus_cache_if[i].req_valid,
                ("%t: %s clock gated with a memory request on port %0d", $time, INSTANCE_ID, i))
            `RUNTIME_ASSERT(clk_en || ~mem_bus_cache_if[i].rsp_valid,
                ("%t: %s clock gated with a memory response on port %0d", $time, INSTANCE_ID, i))
        end
    `endif

        VX_cache #(
            .INSTANCE_ID  (INSTANCE_ID),
            .CACHE_SIZE   (CACHE_SIZE),
            .LINE_SIZE    (LINE_SIZE),
            .NUM_BANKS    (NUM_BANKS),
            .NUM_WAYS     (NUM_WAYS),
            .WORD_SIZE    (WORD_SIZE),
            .SECTOR_SIZE  (SECTOR_SIZE),
            .NUM_REQS     (NUM_REQS),
            .MEM_PORTS    (MEM_PORTS),
            .WRITE_ENABLE (WRITE_ENABLE),
            .WRITEBACK    (WRITEBACK),
            .DIRTY_BYTES  (DIRTY_BYTES),
            .LAZY_FETCH   (LAZY_FETCH),
            .WRITE_AROUND (WRITE_AROUND),
            .REPL_POLICY  (REPL_POLICY),
            .CRSQ_SIZE    (CRSQ_SIZE),
            .MSHR_SIZE    (MSHR_SIZE),
            .MRSQ_SIZE    (MRSQ_SIZE),
            .MREQ_SIZE    (MREQ_SIZE),
            .LATENCY      (LATENCY),
            .TAG_WIDTH    (TAG_WIDTH),
            .CORE_OUT_BUF (BYPASS_ENABLE ? BYPASS_CORE_OUT_BUF : CORE_OUT_BUF),
            .MEM_OUT_BUF  (BYPASS_ENABLE ? BYPASS_MEM_OUT_BUF : MEM_OUT_BUF),
            .CORE_REQ_SKID (CORE_REQ_SKID),
            .IS_LLC       (IS_LLC),
            .SHARED_LLC   (SHARED_LLC),
            .NEXT_IS_POC  (NEXT_IS_POC),
            .FLUSH_FORWARD (FLUSH_FORWARD),
            .BANK_HASH    (BANK_HASH),
            .SLICE_BIND   (SLICE_BIND),
            .SLICE_GRANULE(SLICE_GRANULE),
            .SET_HASH     (SET_HASH),
            .READ_MERGE   (READ_MERGE),
            .READ_MERGE_LINE (READ_MERGE_LINE),
            .PORT_STAGES     (PORT_STAGES),
            .AMO_ENABLE   (AMO_ENABLE),
            .WRSP_ENABLE  (WRSP_PORTS != '0),
            .STORE_OWNERS (STORE_OWNERS),
            .STORE_OWNER_IDX (TAG_SEL_IDX),
            .STORE_GROUPS (STORE_GROUPS)
        ) cache (
            .clk            (`GATED_CLK(clk, cache_clk)),
            .reset          (reset),
        `ifdef PERF_ENABLE
            .cache_perf     (cache_perf),
        `endif
            .core_bus_if    (core_bus_cache_if),
            .mem_bus_if     (mem_bus_cache_if),
        `ifdef VX_CFG_CLOCK_GATING_ENABLE
            .cg_busy        (cache_cg_busy),
        `endif
            .nc_req_empty   (req_empty),
            .store_staged_empty (store_staged_empty)
        );
    end else begin : g_passthru
        assign store_staged_empty = '1;
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_bus_cache_if
            VX_mem_bus_idle_slave core_bus_cache_idle (
                .bus_if (core_bus_cache_if[i])
            );
        end
        for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_bus_cache_if
            VX_mem_bus_idle_master mem_bus_cache_idle (
                .bus_if (mem_bus_cache_if[i])
            );
        end
    `ifdef PERF_ENABLE
        wire [NUM_REQS-1:0]  perf_core_reads_per_req;
        wire [NUM_REQS-1:0]  perf_core_writes_per_req;
        wire [NUM_REQS-1:0]  perf_crsp_stall_per_req;
        wire [MEM_PORTS-1:0] perf_mem_stall_per_port;
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_perf_crsp_stall_per_req
            assign perf_core_reads_per_req[i] = core_bus_in_if[i].req_valid && core_bus_in_if[i].req_ready && ~core_bus_in_if[i].req_data.rw;
            assign perf_core_writes_per_req[i] = core_bus_in_if[i].req_valid && core_bus_in_if[i].req_ready && core_bus_in_if[i].req_data.rw;
            assign perf_crsp_stall_per_req[i] = core_bus_in_if[i].rsp_valid && ~core_bus_in_if[i].rsp_ready;
        end
        for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_perf_mem_stall_per_port
            assign perf_mem_stall_per_port[i] = mem_bus_if[i].req_valid && ~mem_bus_if[i].req_ready;
        end
        wire [`CLOG2(NUM_REQS+1)-1:0]  perf_core_reads_per_cycle;
        wire [`CLOG2(NUM_REQS+1)-1:0]  perf_core_writes_per_cycle;
        wire [`CLOG2(NUM_REQS+1)-1:0]  perf_crsp_stall_per_cycle;
        wire [`CLOG2(MEM_PORTS+1)-1:0] perf_mem_stall_per_cycle;
        `POP_COUNT(perf_core_reads_per_cycle, perf_core_reads_per_req);
        `POP_COUNT(perf_core_writes_per_cycle, perf_core_writes_per_req);
        `POP_COUNT(perf_crsp_stall_per_cycle, perf_crsp_stall_per_req);
        `POP_COUNT(perf_mem_stall_per_cycle, perf_mem_stall_per_port);
        reg [PERF_CTR_BITS-1:0] perf_core_reads;
        reg [PERF_CTR_BITS-1:0] perf_core_writes;
        reg [PERF_CTR_BITS-1:0] perf_mem_stalls;
        reg [PERF_CTR_BITS-1:0] perf_crsp_stalls;
        always @(posedge clk) begin
            if (reset) begin
                perf_core_reads   <= '0;
                perf_core_writes  <= '0;
                perf_mem_stalls   <= '0;
                perf_crsp_stalls  <= '0;
            end else begin
                perf_core_reads   <= perf_core_reads   + PERF_CTR_BITS'(perf_core_reads_per_cycle);
                perf_core_writes  <= perf_core_writes  + PERF_CTR_BITS'(perf_core_writes_per_cycle);
                perf_mem_stalls   <= perf_mem_stalls   + PERF_CTR_BITS'(perf_mem_stall_per_cycle);
                perf_crsp_stalls  <= perf_crsp_stalls  + PERF_CTR_BITS'(perf_crsp_stall_per_cycle);
            end
        end
        assign cache_perf.reads        = perf_core_reads;
        assign cache_perf.writes       = perf_core_writes;
        assign cache_perf.read_misses  = '0;
        assign cache_perf.write_misses = '0;
        assign cache_perf.evictions    = '0;
        assign cache_perf.bank_stalls  = '0;
        assign cache_perf.mshr_stalls  = '0;
        assign cache_perf.mem_stalls   = perf_mem_stalls;
        assign cache_perf.crsp_stalls  = perf_crsp_stalls;
    `endif
    end
`ifdef DBG_TRACE_CACHE
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_trace_core
        always @(posedge clk) begin
            if (core_bus_in_if[i].req_valid && core_bus_in_if[i].req_ready) begin
                if (core_bus_in_if[i].req_data.rw) begin
                    `TRACE(2, ("%t: %s core-wr-req[%0d]: addr=0x%0h, tag=0x%0h, byteen=0x%h, data=0x%h (#%0d)\n", $time, INSTANCE_ID, i, `TO_FULL_ADDR(core_bus_in_if[i].req_data.addr), core_bus_in_if[i].req_data.tag.value, core_bus_in_if[i].req_data.byteen, core_bus_in_if[i].req_data.data, core_bus_in_if[i].req_data.tag.uuid))
                end else begin
                    `TRACE(2, ("%t: %s core-rd-req[%0d]: addr=0x%0h, tag=0x%0h (#%0d)\n", $time, INSTANCE_ID, i, `TO_FULL_ADDR(core_bus_in_if[i].req_data.addr), core_bus_in_if[i].req_data.tag.value, core_bus_in_if[i].req_data.tag.uuid))
                end
            end
            if (core_bus_in_if[i].rsp_valid && core_bus_in_if[i].rsp_ready) begin
                `TRACE(2, ("%t: %s core-rd-rsp[%0d]: tag=0x%0h, data=0x%h (#%0d)\n", $time, INSTANCE_ID, i, core_bus_in_if[i].rsp_data.tag.value, core_bus_in_if[i].rsp_data.data, core_bus_in_if[i].rsp_data.tag.uuid))
            end
        end
    end
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_trace_mem
        always @(posedge clk) begin
            if (mem_bus_if[i].req_valid && mem_bus_if[i].req_ready) begin
                if (mem_bus_if[i].req_data.rw) begin
                    `TRACE(2, ("%t: %s mem-wr-req[%0d]: addr=0x%0h, tag=0x%0h, byteen=0x%h, data=0x%h (#%0d)\n",
                        $time, INSTANCE_ID, i, `TO_FULL_ADDR(mem_bus_if[i].req_data.addr), mem_bus_if[i].req_data.tag.value, mem_bus_if[i].req_data.byteen, mem_bus_if[i].req_data.data, mem_bus_if[i].req_data.tag.uuid))
                end else begin
                    `TRACE(2, ("%t: %s mem-rd-req[%0d]: addr=0x%0h, tag=0x%0h (#%0d)\n",
                        $time, INSTANCE_ID, i, `TO_FULL_ADDR(mem_bus_if[i].req_data.addr), mem_bus_if[i].req_data.tag.value, mem_bus_if[i].req_data.tag.uuid))
                end
            end
            if (mem_bus_if[i].rsp_valid && mem_bus_if[i].rsp_ready) begin
                `TRACE(2, ("%t: %s mem-rd-rsp[%0d]: data=0x%h, tag=0x%0h (#%0d)\n",
                    $time, INSTANCE_ID, i, mem_bus_if[i].rsp_data.data, mem_bus_if[i].rsp_data.tag.value, mem_bus_if[i].rsp_data.tag.uuid))
            end
        end
    end
`endif
endmodule
