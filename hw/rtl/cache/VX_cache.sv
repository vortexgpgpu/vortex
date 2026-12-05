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

module VX_cache import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID   = "",

    parameter NUM_REQS              = 4,      // Number of Word requests per cycle

    parameter MEM_PORTS             = 1,      // Number of memory ports

    parameter CACHE_SIZE            = 32768,  // Size of cache in bytes
    parameter LINE_SIZE             = 64,     // Size of line inside a bank in bytes
    parameter NUM_BANKS             = 4,      // Number of banks
    parameter NUM_WAYS              = 4,      // Number of associative ways
    parameter WORD_SIZE             = 16,     // Size of a word in bytes
    parameter SECTOR_SIZE           = LINE_SIZE, // Size of a sector in bytes (fill/eviction/mem-request granule); = LINE_SIZE => 1 sector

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

    parameter CORE_OUT_BUF          = 3,      // core response output buffer (bank-level buffering derived internally)
    parameter MEM_OUT_BUF           = 3,

    parameter CORE_REQ_SKID         = 0,      // banks behind an unbuffered request crossbar take requests through a skid register

    parameter IS_LLC                = 0,      // last-level cache: banks own AMO commit + RVA reservation tracking
    parameter SHARED_LLC            = 0,      // the LLC serves every memory client alone (point of coherence)
    parameter NEXT_IS_POC           = 1,      // the next level is the point of coherence: an acquire alone stops here

    parameter FLUSH_FORWARD         = 1,      // a flush also flushes the next level

    parameter BANK_HASH             = 0,      // hashed bank select (cache_bank_hash)
    parameter SET_HASH              = 0,      // hashed set index (cache_set_hash)

    parameter READ_MERGE            = 0,      // merge same-word reads within groups of this many adjacent ports (0: off)
    parameter READ_MERGE_LINE       = 0,      // merge any reads of the same line instead, each port keeping its own tag and word

    parameter AMO_ENABLE            = 0       // synthesize atomic-op logic in the banks
 ) (
`ifdef PERF_ENABLE
    output cache_perf_t     cache_perf,
`endif
    input wire clk,
    input wire reset,
    VX_mem_bus_if.slave     core_bus_if [NUM_REQS],
    VX_mem_bus_if.master    mem_bus_if [MEM_PORTS],
    // nothing held between this level's inputs and its memory side, on either path
    input wire              nc_req_empty
);
    `STATIC_ASSERT(NUM_BANKS == (1 << `CLOG2(NUM_BANKS)), ("invalid parameter: number of banks must be power of 2"))
    `STATIC_ASSERT(WRITE_ENABLE || !WRITEBACK, ("invalid parameter: writeback requires write enable"))
    `STATIC_ASSERT(WRITEBACK || !DIRTY_BYTES, ("invalid parameter: dirty bytes require writeback"))
    `STATIC_ASSERT(!LAZY_FETCH || (WRITEBACK && DIRTY_BYTES && IS_LLC), ("invalid parameter: lazy fetch requires a write-back LLC with dirty bytes"))
    `STATIC_ASSERT(!WRITE_AROUND || WRITEBACK, ("invalid parameter: write-around requires a write-back cache"))
    `STATIC_ASSERT(NUM_BANKS >= MEM_PORTS, ("invalid parameter: number of banks must be greater or equal to number of memory ports"))
    `STATIC_ASSERT(!BANK_HASH || NUM_BANKS <= 256, ("invalid parameter: bank hash supports up to 256 banks"))
    // any number of ways, but a power-of-two number of sets that fills the size
    `STATIC_ASSERT(`IS_POW2(`CS_LINES_PER_BANK) && (CACHE_SIZE == (`CS_LINES_PER_BANK * LINE_SIZE * NUM_WAYS * NUM_BANKS)),
        ("invalid parameter: size %0d is not a power-of-two number of sets of %0d ways of %0d-byte lines in %0d banks", CACHE_SIZE, NUM_WAYS, LINE_SIZE, NUM_BANKS))
    localparam REQ_SEL_WIDTH   = `UP(`CS_REQ_SEL_BITS);
    localparam WORD_SEL_WIDTH  = `UP(`CS_WORD_SEL_BITS);
    localparam MSHR_ADDR_WIDTH = `LOG2UP(MSHR_SIZE);
    localparam MEM_TAG_WIDTH   = cache_mem_tag_width(MSHR_SIZE, NUM_BANKS, MEM_PORTS, UUID_WIDTH);
    localparam WORDS_PER_LINE  = LINE_SIZE / WORD_SIZE;
    localparam WORD_WIDTH      = WORD_SIZE * 8;
    localparam WORD_SEL_BITS   = `CLOG2(WORDS_PER_LINE);
    localparam BANK_SEL_BITS   = `CLOG2(NUM_BANKS);
    localparam BANK_SEL_WIDTH  = `UP(BANK_SEL_BITS);
    localparam LINE_ADDR_WIDTH = (`CS_WORD_ADDR_WIDTH - BANK_SEL_BITS - WORD_SEL_BITS);
    // Read merging carries the merged ports' mask (one bit per port of the
    // leader's group) below the request tag through the bank.
    localparam MERGE_GROUP     = (READ_MERGE != 0) ? `MIN(READ_MERGE, NUM_REQS) : 1;
    localparam DO_READ_MERGE   = (MERGE_GROUP > 1);
    // Line merging also carries every group port's {tag, word select}, one
    // slot per port above the mask, and the bank answers with one word per slot.
    localparam MERGE_LINE      = DO_READ_MERGE && (READ_MERGE_LINE != 0);
    localparam SLOT_WIDTH      = TAG_WIDTH + WORD_SEL_WIDTH;
    localparam SLOTS_WIDTH     = MERGE_LINE ? (MERGE_GROUP * SLOT_WIDTH) : 0;
    localparam RSP_WORDS       = MERGE_LINE ? MERGE_GROUP : 1;
    localparam BANK_TAG_WIDTH  = TAG_WIDTH + SLOTS_WIDTH + (DO_READ_MERGE ? MERGE_GROUP : 0);
    localparam CORE_REQ_DATAW  = LINE_ADDR_WIDTH + 1 + WORD_SEL_WIDTH + WORD_SIZE + WORD_WIDTH + BANK_TAG_WIDTH + `UP(MEM_ATTR_WIDTH);
    localparam CORE_RSP_DATAW  = WORD_WIDTH + TAG_WIDTH;
    localparam BANK_MEM_TAG_WIDTH = UUID_WIDTH + MSHR_ADDR_WIDTH;
    localparam MEM_REQ_DATAW   = (`UP(BANK_SEL_BITS) + `CS_LINE_SECTOR_ADDR_WIDTH + 1 + SECTOR_SIZE + `CS_SECTOR_WIDTH + BANK_MEM_TAG_WIDTH + `UP(MEM_ATTR_WIDTH));
    localparam MEM_RSP_DATAW   = `CS_SECTOR_WIDTH + MEM_TAG_WIDTH;
    localparam MEM_PORTS_SEL_BITS = `CLOG2(MEM_PORTS);
    localparam MEM_PORTS_SEL_WIDTH = `UP(MEM_PORTS_SEL_BITS);
    localparam MEM_ARB_SEL_BITS = `CLOG2(`CDIV(NUM_BANKS, MEM_PORTS));
    localparam REQ_XBAR_BUF    = (NUM_REQS > 2) ? 2 : 0;
    // A bank's request arbiter splits a fan-in wider than 1.5 x MAX_FANOUT
    // into registered two-entry slices, where requests from different inputs
    // wait apart: entries per bank over all slice levels (0 without slices).
    function automatic integer req_xbar_slice_slots(integer n);
        integer m, slots;
        m = n;
        slots = 0;
        while (m > (`MAX_FANOUT + `MAX_FANOUT / 2)) begin
            m = `CDIV(m, `MAX_FANOUT);
            slots = slots + 2 * m;
        end
        return slots;
    endfunction
    localparam REQ_XBAR_SLICE_SLOTS = req_xbar_slice_slots(NUM_REQS);
    // requests the crossbar can hold when slices let them pass each other;
    // the flush sequencer drains them before it walks or answers a token
    localparam REQ_XBAR_SIZE   = (REQ_XBAR_SLICE_SLOTS != 0) ? (NUM_BANKS * (REQ_XBAR_SLICE_SLOTS + `TO_OUT_BUF_SIZE(REQ_XBAR_BUF))) : 0;
    // a buffered crossbar already registers the banks' ready
    localparam CORE_REQ_SKID_ON = (CORE_REQ_SKID != 0) && (REQ_XBAR_BUF == 0);
    localparam CORE_RSP_BUF_ENABLE = (NUM_BANKS != 1) || (NUM_REQS != 1);
    localparam MEM_REQ_BUF_ENABLE = (NUM_BANKS != 1);
    `STATIC_ASSERT(!DO_READ_MERGE || (`IS_POW2(MERGE_GROUP) && `IS_DIVISBLE(NUM_REQS, MERGE_GROUP)), ("invalid parameter: read merge group"))
`ifdef PERF_ENABLE
    wire [NUM_BANKS-1:0] perf_read_miss_per_bank;
    wire [NUM_BANKS-1:0] perf_write_miss_per_bank;
    wire [NUM_BANKS-1:0] perf_evictions_per_bank;
    wire [NUM_BANKS-1:0] perf_mshr_stall_per_bank;
`endif
    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) core_bus2_if[NUM_REQS]();
    wire [NUM_BANKS-1:0] per_bank_flush_begin;
    wire                 flush_skip;
    wire [`UP(UUID_WIDTH)-1:0] flush_uuid;
    wire [NUM_BANKS-1:0] per_bank_flush_end;
    wire [NUM_BANKS-1:0] per_bank_busy;
    wire                 init_busy;
    wire                 cache_clk;   // the cache body's clock, gated on ASIC (see cache_cg)
    wire [NUM_REQS-1:0]  core_req_xbar_fire;
    wire [NUM_BANKS-1:0] per_bank_core_req_fire;
    wire [NUM_BANKS-1:0] per_bank_core_req_held;
    wire                     mem_req_empty;
    wire [MEM_PORTS-1:0]     mem_flush_valid;
    fence_op_t               mem_flush_op;
    wire [MEM_PORTS-1:0]     mem_flush_ready;
    wire                     mem_flush_rsp_phase;
    wire [MEM_PORTS-1:0]     mem_flush_rsp_valid;
    wire                     flush_rsp_valid;
    wire [REQ_SEL_WIDTH-1:0] flush_rsp_idx;
    wire [TAG_WIDTH-1:0]     flush_rsp_tag;
    wire                     flush_rsp_ready;
    VX_cache_init #(
        .NUM_REQS         (NUM_REQS),
        .NUM_BANKS        (NUM_BANKS),
        .MEM_PORTS        (MEM_PORTS),
        .FLUSH_FORWARD    (FLUSH_FORWARD),
        .SHARED_LLC       (SHARED_LLC),
        .NEXT_IS_POC      (NEXT_IS_POC),
        .WRITEBACK        (WRITEBACK),
        .TAG_WIDTH        (TAG_WIDTH),
        .XBAR_SIZE        (REQ_XBAR_SIZE),
        .REQ_SEL_WIDTH    (REQ_SEL_WIDTH)
    ) cache_init (
        .clk                 (cache_clk),
        .reset               (reset),
        .core_bus_in_if      (core_bus_if),
        .core_bus_out_if     (core_bus2_if),
        .xbar_req_fire       (core_req_xbar_fire),
        .bank_req_fire       (per_bank_core_req_fire),
        .bank_req_held       (per_bank_core_req_held),
        .flush_begin         (per_bank_flush_begin),
        .flush_skip          (flush_skip),
        .flush_uuid          (flush_uuid),
        .flush_end           (per_bank_flush_end),
        .mem_req_empty       (mem_req_empty),
        .nc_req_empty        (nc_req_empty),
        .mem_flush_valid     (mem_flush_valid),
        .mem_flush_op        (mem_flush_op),
        .mem_flush_ready     (mem_flush_ready),
        .mem_flush_rsp_phase (mem_flush_rsp_phase),
        .mem_flush_rsp_valid (mem_flush_rsp_valid),
        .flush_rsp_valid     (flush_rsp_valid),
        .flush_rsp_idx       (flush_rsp_idx),
        .flush_rsp_tag       (flush_rsp_tag),
        .flush_rsp_ready     (flush_rsp_ready),
        .busy                (init_busy)
    );
    VX_mem_bus_if #(
        .DATA_SIZE (SECTOR_SIZE),
        .TAG_WIDTH (MEM_TAG_WIDTH)
    ) mem_bus_tmp_if[MEM_PORTS]();
    wire [MEM_PORTS-1:0]                    mem_rsp_queue_valid;
    wire [MEM_PORTS-1:0][MEM_RSP_DATAW-1:0] mem_rsp_queue_data;
    wire [MEM_PORTS-1:0]                    mem_rsp_queue_ready;
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_rsp_queue
        VX_elastic_buffer #(
            .DATAW   (MEM_RSP_DATAW),
            .SIZE    (MRSQ_SIZE),
            .OUT_REG (MRSQ_SIZE > 2)
        ) mem_rsp_queue (
            .clk        (cache_clk),
            .reset      (reset),
            .valid_in   (mem_bus_tmp_if[i].rsp_valid),
            .data_in    (mem_bus_tmp_if[i].rsp_data),
            .ready_in   (mem_bus_tmp_if[i].rsp_ready),
            .valid_out  (mem_rsp_queue_valid[i]),
            .data_out   (mem_rsp_queue_data[i]),
            .ready_out  (mem_rsp_queue_ready[i])
        );
    end
    wire [MEM_PORTS-1:0][MEM_RSP_DATAW-MEM_ARB_SEL_BITS-1:0] mem_rsp_queue_data_s;
    wire [MEM_PORTS-1:0][BANK_SEL_WIDTH-1:0] mem_rsp_queue_sel;
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_rsp_queue_data_s
        wire [BANK_MEM_TAG_WIDTH-1:0] mem_rsp_tag_s = mem_rsp_queue_data[i][MEM_TAG_WIDTH-1:MEM_ARB_SEL_BITS];
        wire [`CS_SECTOR_WIDTH-1:0] mem_rsp_data_s = mem_rsp_queue_data[i][MEM_RSP_DATAW-1:MEM_TAG_WIDTH];
        assign mem_rsp_queue_data_s[i] = {mem_rsp_data_s, mem_rsp_tag_s};
    end
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_rsp_queue_sel
        if (NUM_BANKS > 1) begin : g_multibanks
            if (NUM_BANKS != MEM_PORTS) begin : g_arb_sel
                VX_bits_concat #(
                    .L (MEM_ARB_SEL_BITS),
                    .R (MEM_PORTS_SEL_BITS)
                ) mem_rsp_sel_concat (
                    .left_in  (mem_rsp_queue_data[i][MEM_ARB_SEL_BITS-1:0]),
                    .right_in (MEM_PORTS_SEL_WIDTH'(i)),
                    .data_out (mem_rsp_queue_sel[i])
                );
            end else begin : g_no_arb_sel
                assign mem_rsp_queue_sel[i] = MEM_PORTS_SEL_WIDTH'(i);
            end
        end else begin : g_singlebank
            assign mem_rsp_queue_sel[i] = 0;
        end
    end
    // While the flush tokens are out the cache is quiescent (inputs blocked,
    // MSHRs empty), so every memory response is a token's.
    wire [MEM_PORTS-1:0] mem_rsp_xbar_valid;
    wire [MEM_PORTS-1:0] mem_rsp_xbar_ready;
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_flush_rsp
        assign mem_flush_rsp_valid[i]  = mem_flush_rsp_phase && mem_rsp_queue_valid[i];
        assign mem_rsp_xbar_valid[i]   = mem_rsp_queue_valid[i] && ~mem_flush_rsp_phase;
        assign mem_rsp_queue_ready[i]  = mem_flush_rsp_phase || mem_rsp_xbar_ready[i];
    end
    wire [NUM_BANKS-1:0] per_bank_mem_rsp_valid;
    wire [NUM_BANKS-1:0][MEM_RSP_DATAW-MEM_ARB_SEL_BITS-1:0] per_bank_mem_rsp_pdata;
    wire [NUM_BANKS-1:0] per_bank_mem_rsp_ready;
    VX_stream_omega #(
        .NUM_INPUTS  (MEM_PORTS),
        .NUM_OUTPUTS (NUM_BANKS),
        .DATAW       (MEM_RSP_DATAW-MEM_ARB_SEL_BITS),
        .ARBITER     ("R"),
        // Registered at the input handshake, so the wide fill payload does not
        // load on the bank's late ready.
        .OUT_BUF     (2)
    ) mem_rsp_xbar (
        .clk       (cache_clk),
        .reset     (reset),
        .valid_in  (mem_rsp_xbar_valid),
        .data_in   (mem_rsp_queue_data_s),
        .sel_in    (mem_rsp_queue_sel),
        .ready_in  (mem_rsp_xbar_ready),
        .valid_out (per_bank_mem_rsp_valid),
        .data_out  (per_bank_mem_rsp_pdata),
        `UNUSED_PIN (sel_out),
        .ready_out (per_bank_mem_rsp_ready),
        `UNUSED_PIN (collisions),
        `UNUSED_PIN (empty)
    );
    wire [NUM_BANKS-1:0][`CS_SECTOR_WIDTH-1:0] per_bank_mem_rsp_data;
    wire [NUM_BANKS-1:0][BANK_MEM_TAG_WIDTH-1:0] per_bank_mem_rsp_tag;
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_per_bank_mem_rsp_data
        assign {
            per_bank_mem_rsp_data[i],
            per_bank_mem_rsp_tag[i]
        } = per_bank_mem_rsp_pdata[i];
    end
    wire [NUM_BANKS-1:0]                        per_bank_core_req_valid;
    wire [NUM_BANKS-1:0][`CS_LINE_ADDR_WIDTH-1:0] per_bank_core_req_addr;
    wire [NUM_BANKS-1:0]                        per_bank_core_req_rw;
    wire [NUM_BANKS-1:0][WORD_SEL_WIDTH-1:0]    per_bank_core_req_wsel;
    wire [NUM_BANKS-1:0][WORD_SIZE-1:0]         per_bank_core_req_byteen;
    wire [NUM_BANKS-1:0][`CS_WORD_WIDTH-1:0]    per_bank_core_req_data;
    wire [NUM_BANKS-1:0][BANK_TAG_WIDTH-1:0]    per_bank_core_req_tag;
    wire [NUM_BANKS-1:0][REQ_SEL_WIDTH-1:0]     per_bank_core_req_idx;
    wire [NUM_BANKS-1:0][`UP(MEM_ATTR_WIDTH)-1:0]  per_bank_core_req_attr;
    wire [NUM_BANKS-1:0]                        per_bank_core_req_ready;
    wire [NUM_BANKS-1:0]                        per_bank_core_rsp_valid;
    wire [NUM_BANKS-1:0][RSP_WORDS-1:0][`CS_WORD_WIDTH-1:0] per_bank_core_rsp_data;
    wire [NUM_BANKS-1:0][BANK_TAG_WIDTH-1:0]    per_bank_core_rsp_tag;
    wire [NUM_BANKS-1:0][REQ_SEL_WIDTH-1:0]     per_bank_core_rsp_idx;
    wire [NUM_BANKS-1:0][NUM_REQS-1:0]          per_bank_core_rsp_targets;
    wire [NUM_BANKS-1:0]                        per_bank_core_rsp_ready;
    wire [NUM_BANKS-1:0]                        per_bank_mem_req_valid;
    wire [NUM_BANKS-1:0][`CS_LINE_SECTOR_ADDR_WIDTH-1:0] per_bank_mem_req_addr;
    wire [NUM_BANKS-1:0]                        per_bank_mem_req_rw;
    wire [NUM_BANKS-1:0][SECTOR_SIZE-1:0]       per_bank_mem_req_byteen;
    wire [NUM_BANKS-1:0][`CS_SECTOR_WIDTH-1:0]  per_bank_mem_req_data;
    wire [NUM_BANKS-1:0][BANK_MEM_TAG_WIDTH-1:0] per_bank_mem_req_tag;
    wire [NUM_BANKS-1:0][`UP(MEM_ATTR_WIDTH)-1:0]  per_bank_mem_req_attr;
    wire [NUM_BANKS-1:0]                        per_bank_mem_req_ready;
    wire [NUM_REQS-1:0]                      core_req_valid;
    wire [NUM_REQS-1:0][`CS_WORD_ADDR_WIDTH-1:0] core_req_addr;
    wire [NUM_REQS-1:0]                      core_req_rw;
    wire [NUM_REQS-1:0][WORD_SIZE-1:0]       core_req_byteen;
    wire [NUM_REQS-1:0][`CS_WORD_WIDTH-1:0]  core_req_data;
    wire [NUM_REQS-1:0][TAG_WIDTH-1:0]       core_req_tag;
    wire [NUM_REQS-1:0][`UP(MEM_ATTR_WIDTH)-1:0] core_req_attr;
    wire [NUM_REQS-1:0]                      core_req_ready;
    wire [NUM_REQS-1:0][LINE_ADDR_WIDTH-1:0] core_req_line_addr;
    wire [NUM_REQS-1:0][BANK_SEL_WIDTH-1:0]  core_req_bid;
    wire [NUM_REQS-1:0][WORD_SEL_WIDTH-1:0]  core_req_wsel;
    wire [NUM_REQS-1:0][CORE_REQ_DATAW-1:0]  core_req_data_in;
    wire [NUM_BANKS-1:0][CORE_REQ_DATAW-1:0] core_req_data_out;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_req
        assign core_req_valid[i]  = core_bus2_if[i].req_valid;
        assign core_req_rw[i]     = core_bus2_if[i].req_data.rw;
        assign core_req_byteen[i] = core_bus2_if[i].req_data.byteen;
        assign core_req_addr[i]   = core_bus2_if[i].req_data.addr;
        assign core_req_data[i]   = core_bus2_if[i].req_data.data;
        assign core_req_tag[i]    = core_bus2_if[i].req_data.tag;
        assign core_req_attr[i]  = `UP(MEM_ATTR_WIDTH)'(core_bus2_if[i].req_data.attr);
        assign core_bus2_if[i].req_ready = core_req_ready[i];
    end
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_req_wsel
        if (WORDS_PER_LINE > 1) begin : g_wsel
            assign core_req_wsel[i] = core_req_addr[i][0 +: WORD_SEL_BITS];
        end else begin : g_no_wsel
            assign core_req_wsel[i] = '0;
        end
    end
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_req_line_addr
        assign core_req_line_addr[i] = core_req_addr[i][(BANK_SEL_BITS + WORD_SEL_BITS) +: LINE_ADDR_WIDTH];
    end
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_req_bid
        if (NUM_BANKS > 1) begin : g_multibanks
            wire [BANK_SEL_BITS-1:0] raw_bid = core_req_addr[i][WORD_SEL_BITS +: BANK_SEL_BITS];
            if (BANK_HASH != 0) begin : g_hash
                assign core_req_bid[i] = raw_bid ^ BANK_SEL_BITS'(cache_bank_hash(32'(core_req_line_addr[i]), BANK_SEL_BITS));
            end else begin : g_raw
                assign core_req_bid[i] = raw_bid;
            end
        end else begin : g_singlebank
            assign core_req_bid[i] = '0;
        end
    end
    // Read merging: plain reads of the same word with the same tag (or, under
    // line merging, of the same line) from ports of one group in the same cycle
    // are served by one bank access. The lowest such port leads; the others
    // stay out of the request crossbar and are accepted in the cycle their
    // leader is, so every port keeps its own request order into the bank.
    wire [NUM_REQS-1:0]                     core_req_follower;
    wire [NUM_REQS-1:0]                     core_req_xbar_ready;
    wire [NUM_REQS-1:0][BANK_TAG_WIDTH-1:0] core_req_bank_tag;
    wire [NUM_REQS-1:0]                     core_req_realign;
    wire [NUM_REQS-1:0]                     core_req_live = core_req_valid & ~core_req_realign;
    if (DO_READ_MERGE) begin : g_read_merge
        // a plain read has no flush, I/O, local, OM or atomic attribute
        localparam [`UP(MEM_ATTR_WIDTH)-1:0] SPECIAL_ATTRS = `UP(MEM_ATTR_WIDTH)'((1 << MEM_ATTR_FLUSH_OFFS)
                                                                                | (1 << MEM_ATTR_IO_OFFS)
                                                                                | (1 << MEM_ATTR_LOCAL_OFFS)
                                                                                | (1 << MEM_ATTR_OM_OFFS)
                                                                                | (1 << MEM_ATTR_AMO_OFFS));
        wire [NUM_REQS-1:0] plain_read;
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_plain_read
            assign plain_read[i] = core_req_live[i] && ~core_req_rw[i] && ((core_req_attr[i] & SPECIAL_ATTRS) == '0);
        end
        // Pair realignment. A same-word pair of ports carries the two parts of one
        // LSU request in order, and a bank serves two parts of one request in one
        // line a cycle apart. A port that moved past such a part its partner still
        // holds waits for the partner, so the pair's next same-word reads reach the
        // merge in the same cycle. The wait is decided from registered copies of
        // the heads, off the crossbar's grant path. Stores can share a tag, so the
        // line tells a part from a later store, and a pair that waited on each
        // other is released. A line-merge group's ports are independent clients.
        // A wider group waits on more parts, and the wait costs the overlap of the
        // next request's parts on other banks more than the merges it restores.
        if (!MERGE_LINE && (MERGE_GROUP == 2)) begin : g_realign
            wire [NUM_REQS-1:0] regular_req;
            wire [NUM_REQS-1:0] waits;
            for (genvar i = 0; i < NUM_REQS; ++i) begin : g_regular
                assign regular_req[i] = core_req_valid[i] && ((core_req_attr[i] & SPECIAL_ATTRS) == '0);
            end
            for (genvar i = 0; i < NUM_REQS; ++i) begin : g_port
                localparam PARTNER = i ^ 1;
                reg                       head_valid_r;
                reg [TAG_WIDTH-1:0]       head_tag_r;
                reg [LINE_ADDR_WIDTH-1:0] head_line_r;
                reg [BANK_SEL_WIDTH-1:0]  head_bid_r;
                reg                       shared_r;
                reg                       ahead_r;
                reg [TAG_WIDTH-1:0]       ahead_tag_r;
                reg [LINE_ADDR_WIDTH-1:0] ahead_line_r;
                reg [BANK_SEL_WIDTH-1:0]  ahead_bid_r;
                reg                       mutual_r;
                // the port moved past its last cycle's head, whose line the partner's
                // part of the same request shared
                wire start = shared_r && head_valid_r && ~(core_req_valid[i] && (core_req_tag[i] == head_tag_r)
                                                            && (core_req_line_addr[i] == head_line_r) && (core_req_bid[i] == head_bid_r));
                wire owes_head  = regular_req[PARTNER] && (core_req_tag[PARTNER] == head_tag_r)
                               && (core_req_line_addr[PARTNER] == head_line_r) && (core_req_bid[PARTNER] == head_bid_r);
                wire owes_ahead = regular_req[PARTNER] && (core_req_tag[PARTNER] == ahead_tag_r)
                               && (core_req_line_addr[PARTNER] == ahead_line_r) && (core_req_bid[PARTNER] == ahead_bid_r);
                assign waits[i] = (start && owes_head) || (ahead_r && owes_ahead);
                assign core_req_realign[i] = waits[i] && ~mutual_r;
                always @(posedge cache_clk) begin
                    if (reset) begin
                        head_valid_r <= 1'b0;
                        ahead_r      <= 1'b0;
                        mutual_r     <= 1'b0;
                    end else begin
                        head_valid_r <= core_req_valid[i];
                        ahead_r      <= waits[i];
                        mutual_r     <= waits[i] && waits[PARTNER];
                    end
                end
                always @(posedge cache_clk) begin
                    head_tag_r  <= core_req_tag[i];
                    head_line_r <= core_req_line_addr[i];
                    head_bid_r  <= core_req_bid[i];
                    shared_r    <= regular_req[i] && regular_req[PARTNER]
                                && (core_req_tag[PARTNER] == core_req_tag[i])
                                && (core_req_line_addr[PARTNER] == core_req_line_addr[i])
                                && (core_req_bid[PARTNER] == core_req_bid[i]);
                    if (start && owes_head) begin
                        ahead_tag_r  <= head_tag_r;
                        ahead_line_r <= head_line_r;
                        ahead_bid_r  <= head_bid_r;
                    end
                end
            end
        end else begin : g_no_realign
            assign core_req_realign = '0;
        end
        // same_word[i][j]: port i reads what a lower port j of its group reads
        wire [NUM_REQS-1:0][NUM_REQS-1:0] same_word;
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_same_i
            for (genvar j = 0; j < NUM_REQS; ++j) begin : g_same_j
                if (j < i && (j / MERGE_GROUP) == (i / MERGE_GROUP)) begin : g_cmp
                    if (MERGE_LINE) begin : g_line
                        assign same_word[i][j] = plain_read[i] && plain_read[j]
                                              && (core_req_line_addr[i] == core_req_line_addr[j])
                                              && (core_req_bid[i] == core_req_bid[j]);
                    end else begin : g_word
                        assign same_word[i][j] = plain_read[i] && plain_read[j]
                                              && (core_req_addr[i] == core_req_addr[j])
                                              && (core_req_tag[i] == core_req_tag[j]);
                    end
                end else begin : g_none
                    assign same_word[i][j] = 1'b0;
                end
            end
        end
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_merge
            localparam GROUP_BASE = (i / MERGE_GROUP) * MERGE_GROUP;
            wire [MERGE_GROUP-1:0] merged_mask;
            wire [NUM_REQS-1:0] leader_fire;
            for (genvar k = 0; k < MERGE_GROUP; ++k) begin : g_merged_mask
                assign merged_mask[k] = same_word[GROUP_BASE + k][i];
            end
            for (genvar j = 0; j < NUM_REQS; ++j) begin : g_leader_fire
                assign leader_fire[j] = same_word[i][j] && ~core_req_follower[j] && core_req_xbar_ready[j];
            end
            wire [`UP(SLOTS_WIDTH)-1:0] slots;
            if (MERGE_LINE) begin : g_slots
                for (genvar k = 0; k < MERGE_GROUP; ++k) begin : g_slot
                    assign slots[k * SLOT_WIDTH +: SLOT_WIDTH] = {core_req_tag[GROUP_BASE + k], core_req_wsel[GROUP_BASE + k]};
                end
                assign core_req_bank_tag[i] = {core_req_tag[i], slots, merged_mask};
            end else begin : g_no_slots
                assign slots = '0;
                `UNUSED_VAR (slots)
                assign core_req_bank_tag[i] = {core_req_tag[i], merged_mask};
            end
            assign core_req_follower[i] = (| same_word[i]);
            assign core_req_ready[i]    = ~core_req_realign[i] && (core_req_follower[i] ? (| leader_fire) : core_req_xbar_ready[i]);
        end
    end else begin : g_no_read_merge
        assign core_req_realign  = '0;
        assign core_req_follower = '0;
        assign core_req_bank_tag = core_req_tag;
        assign core_req_ready    = core_req_xbar_ready;
    end
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_req_data_in
        assign core_req_data_in[i] = {
            `CS_LINE_SET_HASH(core_req_line_addr[i]),
            core_req_rw[i],
            core_req_wsel[i],
            core_req_byteen[i],
            core_req_data[i],
            core_req_bank_tag[i],
            core_req_attr[i]
        };
    end
    // a merged read enters the crossbar once, as its leader
    assign core_req_xbar_fire     = core_req_live & ~core_req_follower & core_req_xbar_ready;
    wire [NUM_BANKS-1:0]                     xbar_bank_valid;
    wire [NUM_BANKS-1:0][CORE_REQ_DATAW-1:0] xbar_bank_data;
    wire [NUM_BANKS-1:0][REQ_SEL_WIDTH-1:0]  xbar_bank_idx;
    wire [NUM_BANKS-1:0]                     xbar_bank_ready;
    assign per_bank_core_req_fire = per_bank_core_req_valid & per_bank_core_req_ready;
`ifdef PERF_ENABLE
    wire [PERF_CTR_BITS-1:0] perf_collisions;
`endif
    VX_stream_xbar #(
        .NUM_INPUTS  (NUM_REQS),
        .NUM_OUTPUTS (NUM_BANKS),
        .DATAW       (CORE_REQ_DATAW),
        .PERF_CTR_BITS (PERF_CTR_BITS),
        .ARBITER     ("R"),
        .OUT_BUF     (REQ_XBAR_BUF)
    ) core_req_xbar (
        .clk       (cache_clk),
        .reset     (reset),
    `ifdef PERF_ENABLE
        .collisions(perf_collisions),
    `else
        `UNUSED_PIN(collisions),
    `endif
        .valid_in  (core_req_live & ~core_req_follower),
        .data_in   (core_req_data_in),
        .sel_in    (core_req_bid),
        .ready_in  (core_req_xbar_ready),
        .valid_out (xbar_bank_valid),
        .data_out  (xbar_bank_data),
        .sel_out   (xbar_bank_idx),
        .ready_out (xbar_bank_ready)
    );
    // A bank's ready follows its lookup of the request it is offered. Without
    // a crossbar output buffer it reaches the requesters' output registers in
    // the same cycle; a skid register per bank cuts it there, with no added
    // latency and a registered ready toward the crossbar.
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_core_req_skid
        VX_bypass_buffer #(
            .DATAW    (REQ_SEL_WIDTH + CORE_REQ_DATAW),
            .PASSTHRU (!CORE_REQ_SKID_ON)
        ) req_skid (
            .clk       (cache_clk),
            .reset     (reset),
            .valid_in  (xbar_bank_valid[i]),
            .ready_in  (xbar_bank_ready[i]),
            .data_in   ({xbar_bank_idx[i], xbar_bank_data[i]}),
            .data_out  ({per_bank_core_req_idx[i], core_req_data_out[i]}),
            .valid_out (per_bank_core_req_valid[i]),
            .ready_out (per_bank_core_req_ready[i])
        );
        // the skid holds a request exactly while it refuses the crossbar
        assign per_bank_core_req_held[i] = CORE_REQ_SKID_ON && ~xbar_bank_ready[i];
    end
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_core_req_data_out
        assign {
            per_bank_core_req_addr[i],
            per_bank_core_req_rw[i],
            per_bank_core_req_wsel[i],
            per_bank_core_req_byteen[i],
            per_bank_core_req_data[i],
            per_bank_core_req_tag[i],
            per_bank_core_req_attr[i]
        } = core_req_data_out[i];
    end
    for (genvar bank_id = 0; bank_id < NUM_BANKS; ++bank_id) begin : g_banks
        VX_cache_bank #(
            .BANK_ID      (bank_id),
            .BANK_HASH    (BANK_HASH),
            .SET_HASH     (SET_HASH),
            .INSTANCE_ID  (`SFORMATF(("%s-bank%0d", INSTANCE_ID, bank_id))),
            .CACHE_SIZE   (CACHE_SIZE),
            .LINE_SIZE    (LINE_SIZE),
            .NUM_BANKS    (NUM_BANKS),
            .NUM_WAYS     (NUM_WAYS),
            .WORD_SIZE    (WORD_SIZE),
            .SECTOR_SIZE  (SECTOR_SIZE),
            .NUM_REQS     (NUM_REQS),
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
            .MERGE_GROUP  (DO_READ_MERGE ? MERGE_GROUP : 0),
            .TAG_WIDTH    (BANK_TAG_WIDTH),
            .RSP_WORDS    (RSP_WORDS),
            .RSP_WSEL_OFFS (DO_READ_MERGE ? MERGE_GROUP : 0),
            .RSP_WSEL_STRIDE (SLOT_WIDTH),
            .CORE_OUT_BUF (CORE_RSP_BUF_ENABLE ? 3 : 0),
            .MEM_OUT_BUF  (MEM_REQ_BUF_ENABLE ? 3 : 0),
            .IS_LLC       (IS_LLC),
            .AMO_ENABLE   (AMO_ENABLE)
        ) bank (
            .clk                (cache_clk),
            .reset              (reset),
        `ifdef PERF_ENABLE
            .perf_read_miss     (perf_read_miss_per_bank[bank_id]),
            .perf_write_miss    (perf_write_miss_per_bank[bank_id]),
            .perf_evictions     (perf_evictions_per_bank[bank_id]),
            .perf_mshr_stall    (perf_mshr_stall_per_bank[bank_id]),
        `endif
            .core_req_valid     (per_bank_core_req_valid[bank_id]),
            .core_req_addr      (per_bank_core_req_addr[bank_id]),
            .core_req_rw        (per_bank_core_req_rw[bank_id]),
            .core_req_wsel      (per_bank_core_req_wsel[bank_id]),
            .core_req_byteen    (per_bank_core_req_byteen[bank_id]),
            .core_req_data      (per_bank_core_req_data[bank_id]),
            .core_req_tag       (per_bank_core_req_tag[bank_id]),
            .core_req_idx       (per_bank_core_req_idx[bank_id]),
            .core_req_attr      (per_bank_core_req_attr[bank_id]),
            .core_req_ready     (per_bank_core_req_ready[bank_id]),
            .core_rsp_valid     (per_bank_core_rsp_valid[bank_id]),
            .core_rsp_data      (per_bank_core_rsp_data[bank_id]),
            .core_rsp_tag       (per_bank_core_rsp_tag[bank_id]),
            .core_rsp_idx       (per_bank_core_rsp_idx[bank_id]),
            .core_rsp_targets   (per_bank_core_rsp_targets[bank_id]),
            .core_rsp_ready     (per_bank_core_rsp_ready[bank_id]),
            .mem_req_valid      (per_bank_mem_req_valid[bank_id]),
            .mem_req_addr       (per_bank_mem_req_addr[bank_id]),
            .mem_req_rw         (per_bank_mem_req_rw[bank_id]),
            .mem_req_byteen     (per_bank_mem_req_byteen[bank_id]),
            .mem_req_data       (per_bank_mem_req_data[bank_id]),
            .mem_req_tag        (per_bank_mem_req_tag[bank_id]),
            .mem_req_attr      (per_bank_mem_req_attr[bank_id]),
            .mem_req_ready      (per_bank_mem_req_ready[bank_id]),
            .mem_rsp_valid      (per_bank_mem_rsp_valid[bank_id]),
            .mem_rsp_data       (per_bank_mem_rsp_data[bank_id]),
            .mem_rsp_tag        (per_bank_mem_rsp_tag[bank_id]),
            .mem_rsp_ready      (per_bank_mem_rsp_ready[bank_id]),
            .flush_begin        (per_bank_flush_begin[bank_id]),
            .flush_skip         (flush_skip),
            .flush_uuid         (flush_uuid),
            .flush_end          (per_bank_flush_end[bank_id]),
            .busy               (per_bank_busy[bank_id])
        );
    end
    wire [NUM_REQS-1:0]                  core_rsp_valid;
    wire [NUM_REQS-1:0][CORE_RSP_DATAW-1:0] core_rsp_pdata;
    wire [NUM_REQS-1:0]                  core_rsp_ready;
    wire [NUM_BANKS-1:0][CORE_RSP_DATAW-1:0] per_bank_core_rsp_pdata;
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_per_bank_core_rsp_pdata
        assign per_bank_core_rsp_pdata[i] = {per_bank_core_rsp_data[i][0], per_bank_core_rsp_tag[i][BANK_TAG_WIDTH-1 -: TAG_WIDTH]};
    end
    // A flush token's answer takes bank 0's lane into the response crossbar
    // when the bank has no response of its own, so it leaves through the same
    // registered outputs as every other response.
    wire [NUM_BANKS-1:0]                     core_rsp_xbar_valid;
    wire [NUM_BANKS-1:0][CORE_RSP_DATAW-1:0] core_rsp_xbar_pdata;
    wire [NUM_BANKS-1:0][REQ_SEL_WIDTH-1:0]  core_rsp_xbar_idx;
    wire [NUM_BANKS-1:0]                     core_rsp_xbar_ready;
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_core_rsp_xbar_in
        if (i == 0) begin : g_flush_rsp
            wire flush_rsp_sel = flush_rsp_valid && ~per_bank_core_rsp_valid[0];
            assign core_rsp_xbar_valid[0] = per_bank_core_rsp_valid[0] || flush_rsp_valid;
            assign core_rsp_xbar_pdata[0] = flush_rsp_sel ? {`CS_WORD_WIDTH'(0), flush_rsp_tag} : per_bank_core_rsp_pdata[0];
            assign core_rsp_xbar_idx[0]   = flush_rsp_sel ? flush_rsp_idx : per_bank_core_rsp_idx[0];
            assign per_bank_core_rsp_ready[0] = core_rsp_xbar_ready[0];
            assign flush_rsp_ready = core_rsp_xbar_ready[0] && ~per_bank_core_rsp_valid[0];
        end else begin : g_bank_rsp
            assign core_rsp_xbar_valid[i] = per_bank_core_rsp_valid[i];
            assign core_rsp_xbar_pdata[i] = per_bank_core_rsp_pdata[i];
            assign core_rsp_xbar_idx[i]   = per_bank_core_rsp_idx[i];
            assign per_bank_core_rsp_ready[i] = core_rsp_xbar_ready[i];
        end
    end
    if (DO_READ_MERGE) begin : g_core_rsp_mcast
        // A merged read's response goes to its leader's port and to every
        // merged port: each output takes it when its arbiter grants it, and the
        // bank's response is released once all its targets have taken it.
        // the targets carry the port index; only line merging reads it, for the leader
        `UNUSED_VAR (core_rsp_xbar_idx)
        wire [NUM_BANKS-1:0][NUM_REQS-1:0] lane_pending;
        wire [NUM_BANKS-1:0][NUM_REQS-1:0] lane_taken;
        wire [NUM_REQS-1:0][NUM_BANKS-1:0] per_output_valid;
        wire [NUM_REQS-1:0][NUM_BANKS-1:0] per_output_ready;
        wire [NUM_REQS-1:0][NUM_BANKS-1:0][CORE_RSP_DATAW-1:0] per_output_pdata;
        // Under line merging each port takes its own slot's word and tag; the
        // leader keeps the lane's tag, which a flush answer also uses.
        for (genvar j = 0; j < NUM_REQS; ++j) begin : g_output_pdata
            for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_lane
                if (MERGE_LINE) begin : g_slot
                    localparam K = j % MERGE_GROUP;
                    wire [TAG_WIDTH-1:0] lane_tag = core_rsp_xbar_pdata[i][TAG_WIDTH-1:0];
                    wire [TAG_WIDTH-1:0] slot_tag = per_bank_core_rsp_tag[i][MERGE_GROUP + K * SLOT_WIDTH + WORD_SEL_WIDTH +: TAG_WIDTH];
                    wire is_leader = (core_rsp_xbar_idx[i] == REQ_SEL_WIDTH'(j));
                    assign per_output_pdata[j][i] = {per_bank_core_rsp_data[i][K], (is_leader ? lane_tag : slot_tag)};
                end else begin : g_word
                    assign per_output_pdata[j][i] = core_rsp_xbar_pdata[i];
                end
            end
        end
        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_lanes
            wire [NUM_REQS-1:0] targets;
            if (i == 0) begin : g_flush_targets
                assign targets = per_bank_core_rsp_valid[0] ? per_bank_core_rsp_targets[0]
                                                           : (NUM_REQS'(1) << flush_rsp_idx);
            end else begin : g_bank_targets
                assign targets = per_bank_core_rsp_targets[i];
            end
            reg [NUM_REQS-1:0] sent_r;
            assign lane_pending[i] = targets & ~sent_r & {NUM_REQS{core_rsp_xbar_valid[i]}};
            for (genvar j = 0; j < NUM_REQS; ++j) begin : g_taken
                assign per_output_valid[j][i] = lane_pending[i][j];
                assign lane_taken[i][j] = lane_pending[i][j] && per_output_ready[j][i];
            end
            assign core_rsp_xbar_ready[i] = core_rsp_xbar_valid[i] && ((lane_pending[i] & ~lane_taken[i]) == '0);
            always @(posedge cache_clk) begin
                if (reset) begin
                    sent_r <= '0;
                end else if (core_rsp_xbar_valid[i]) begin
                    sent_r <= core_rsp_xbar_ready[i] ? '0 : (sent_r | lane_taken[i]);
                end
            end
        end
        for (genvar j = 0; j < NUM_REQS; ++j) begin : g_outputs
            VX_stream_arb #(
                .NUM_INPUTS  (NUM_BANKS),
                .NUM_OUTPUTS (1),
                .DATAW       (CORE_RSP_DATAW),
                .ARBITER     ("R"),
                .OUT_BUF     (CORE_OUT_BUF)
            ) core_rsp_arb (
                .clk       (cache_clk),
                .reset     (reset),
                .valid_in  (per_output_valid[j]),
                .data_in   (per_output_pdata[j]),
                .ready_in  (per_output_ready[j]),
                .valid_out (core_rsp_valid[j]),
                .data_out  (core_rsp_pdata[j]),
                `UNUSED_PIN (sel_out),
                .ready_out (core_rsp_ready[j])
            );
        end
    end else begin : g_core_rsp_xbar
        `UNUSED_VAR (per_bank_core_rsp_targets)
        VX_stream_omega #(
            .NUM_INPUTS  (NUM_BANKS),
            .NUM_OUTPUTS (NUM_REQS),
            .DATAW       (CORE_RSP_DATAW),
            .ARBITER     ("R"),
            .OUT_BUF     (CORE_OUT_BUF)
        ) core_rsp_xbar (
            .clk       (cache_clk),
            .reset     (reset),
            .valid_in  (core_rsp_xbar_valid),
            .data_in   (core_rsp_xbar_pdata),
            .sel_in    (core_rsp_xbar_idx),
            .ready_in  (core_rsp_xbar_ready),
            .valid_out (core_rsp_valid),
            .data_out  (core_rsp_pdata),
            `UNUSED_PIN (sel_out),
            .ready_out (core_rsp_ready),
            `UNUSED_PIN (collisions),
            `UNUSED_PIN (empty)
        );
    end
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_rsp
        assign core_bus2_if[i].rsp_valid = core_rsp_valid[i];
        assign {core_bus2_if[i].rsp_data.data, core_bus2_if[i].rsp_data.tag} = core_rsp_pdata[i];
        assign core_rsp_ready[i] = core_bus2_if[i].rsp_ready;
    end
    wire [NUM_BANKS-1:0][MEM_REQ_DATAW-1:0] per_bank_mem_req_pdata;
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_per_bank_mem_req_pdata
        // the raw line address and bank bits of the memory address, formed
        // while the bank id is a constant
        wire [`CS_LINE_ADDR_WIDTH-1:0] bank_line = per_bank_mem_req_addr[i][`CS_LINE_SECTOR_ADDR_WIDTH-1 -: `CS_LINE_ADDR_WIDTH];
        wire [`CS_LINE_ADDR_WIDTH-1:0] raw_line  = `CS_LINE_SET_HASH(bank_line);
        wire [`CS_LINE_SECTOR_ADDR_WIDTH-1:0] raw_addr;
        if (`CS_SECTOR_SEL_BITS != 0) begin : g_sector
            assign raw_addr = {raw_line, per_bank_mem_req_addr[i][`CS_SECTOR_SEL_BITS-1:0]};
        end else begin : g_line
            assign raw_addr = raw_line;
        end
        wire [`UP(BANK_SEL_BITS)-1:0] raw_bid;
        if (NUM_BANKS > 1 && BANK_HASH != 0) begin : g_hash
            assign raw_bid = BANK_SEL_BITS'(i) ^ BANK_SEL_BITS'(cache_bank_hash(32'(raw_line), BANK_SEL_BITS));
        end else begin : g_raw
            assign raw_bid = `UP(BANK_SEL_BITS)'(i);
        end
        assign per_bank_mem_req_pdata[i] = {
            raw_bid,
            raw_addr,
            per_bank_mem_req_rw[i],
            per_bank_mem_req_byteen[i],
            per_bank_mem_req_data[i],
            per_bank_mem_req_tag[i],
            per_bank_mem_req_attr[i]
        };
    end
    wire [NUM_BANKS-1:0][MEM_PORTS_SEL_WIDTH-1:0] per_bank_mem_req_bid;
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_per_bank_mem_req_bid
        if (MEM_PORTS > 1) begin : g_multiports
            assign per_bank_mem_req_bid[i] = MEM_PORTS_SEL_WIDTH'(i[MEM_PORTS_SEL_BITS-1:0]);
        end else begin : g_singleport
            assign per_bank_mem_req_bid[i] = 0;
        end
    end
    wire [MEM_PORTS-1:0][MEM_REQ_DATAW-1:0] mem_req_pdata;
    wire [MEM_PORTS-1:0]                    mem_req_tmp_valid;
    wire [MEM_PORTS-1:0][`UP(`LOG2UP(NUM_BANKS))-1:0] mem_req_tmp_idx;
    wire [MEM_PORTS-1:0]                    mem_req_tmp_ready;
    // The flush token for port i is a read of the port's first line with the
    // flush attribute and the round's fence operation. It takes bank i's lane
    // into the request crossbar (bank i maps to port i), so the crossbar forms
    // its address and it leaves through the same registered outputs as the
    // write-backs ahead of it.
    wire [NUM_BANKS-1:0]                    mem_req_xbar_valid;
    wire [NUM_BANKS-1:0][MEM_REQ_DATAW-1:0] mem_req_xbar_pdata;
    wire [NUM_BANKS-1:0]                    mem_req_xbar_ready;

    // Debug: a write-through cache holds each write of bank 0 for a fixed
    // delay before it leaves, so requests through the other banks overtake it
    // unless something orders them.
    wire [NUM_BANKS-1:0] dbg_mem_req_hold;
`ifdef DBG_MEM_BANK0_WDELAY
    if (WRITEBACK == 0) begin : g_dbg_wdelay
        localparam DBG_WDELAY = 2048;
        reg [`CLOG2(DBG_WDELAY+1)-1:0] dbg_wdelay_cnt;
        wire dbg_wait = per_bank_mem_req_valid[0] && per_bank_mem_req_rw[0];
        always @(posedge cache_clk) begin
            if (reset || ~dbg_wait || (mem_req_xbar_valid[0] && mem_req_xbar_ready[0])) begin
                dbg_wdelay_cnt <= '0;
            end else if (dbg_wdelay_cnt != DBG_WDELAY) begin
                dbg_wdelay_cnt <= dbg_wdelay_cnt + 1;
            end
        end
        assign dbg_mem_req_hold = NUM_BANKS'(dbg_wait && (dbg_wdelay_cnt != DBG_WDELAY));
    end else begin : g_no_dbg_wdelay
        assign dbg_mem_req_hold = '0;
    end
`else
    assign dbg_mem_req_hold = '0;
`endif
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_mem_req_xbar_in
        if (i < MEM_PORTS) begin : g_flush_req
            // line 0 hashes to 0, so the raw bank bits are the lane's bank id
            wire [MEM_REQ_DATAW-1:0] mem_flush_pdata = {
                `UP(BANK_SEL_BITS)'(i),
                `CS_LINE_SECTOR_ADDR_WIDTH'(0),
                1'b0,
                SECTOR_SIZE'(0),
                `CS_SECTOR_WIDTH'(0),
                BANK_MEM_TAG_WIDTH'(0),
                `UP(MEM_ATTR_WIDTH)'(mem_flush_attr(mem_flush_op))
            };
            assign mem_req_xbar_valid[i] = (per_bank_mem_req_valid[i] && ~dbg_mem_req_hold[i]) || mem_flush_valid[i];
            assign mem_req_xbar_pdata[i] = per_bank_mem_req_valid[i] ? per_bank_mem_req_pdata[i] : mem_flush_pdata;
            assign mem_flush_ready[i]    = mem_req_xbar_ready[i] && ~per_bank_mem_req_valid[i];
            `RUNTIME_ASSERT (~(mem_flush_valid[i] && per_bank_mem_req_valid[i]), ("%t: %s flush token collides with a bank %0d request", $time, INSTANCE_ID, i))
        end else begin : g_bank_req
            assign mem_req_xbar_valid[i] = per_bank_mem_req_valid[i] && ~dbg_mem_req_hold[i];
            assign mem_req_xbar_pdata[i] = per_bank_mem_req_pdata[i];
        end
        assign per_bank_mem_req_ready[i] = mem_req_xbar_ready[i] && ~dbg_mem_req_hold[i];
    end
    // Write-backs from different banks are not ordered with each other inside
    // the crossbar, so the tokens wait until it has drained.
    wire mem_req_xbar_empty;
    assign mem_req_empty = (FLUSH_FORWARD != 0) ? mem_req_xbar_empty : 1'b1;
    VX_stream_omega #(
        .NUM_INPUTS  (NUM_BANKS),
        .NUM_OUTPUTS (MEM_PORTS),
        .DATAW       (MEM_REQ_DATAW),
        .ARBITER     ("R"),
        .OUT_BUF     (MEM_OUT_BUF)
    ) mem_req_xbar (
        .clk       (cache_clk),
        .reset     (reset),
        .valid_in  (mem_req_xbar_valid),
        .data_in   (mem_req_xbar_pdata),
        .sel_in    (per_bank_mem_req_bid),
        .ready_in  (mem_req_xbar_ready),
        .valid_out (mem_req_tmp_valid),
        .data_out  (mem_req_pdata),
        .sel_out   (mem_req_tmp_idx),
        .ready_out (mem_req_tmp_ready),
        `UNUSED_PIN (collisions),
        .empty     (mem_req_xbar_empty)
    );
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_bus_tmp_if
        wire [`UP(BANK_SEL_BITS)-1:0]   mem_req_raw_bid_w;
        wire                            mem_req_rw_w;
        wire [`CS_LINE_SECTOR_ADDR_WIDTH-1:0] mem_req_addr_w;
        wire [SECTOR_SIZE-1:0]          mem_req_byteen_w;
        wire [`CS_SECTOR_WIDTH-1:0]     mem_req_data_w;
        wire [BANK_MEM_TAG_WIDTH-1:0]   mem_req_tag_w;
        wire [`UP(MEM_ATTR_WIDTH)-1:0]  mem_req_attr_w;
        assign {
            mem_req_raw_bid_w,
            mem_req_addr_w,
            mem_req_rw_w,
            mem_req_byteen_w,
            mem_req_data_w,
            mem_req_tag_w,
            mem_req_attr_w
        } = mem_req_pdata[i];
        assign mem_bus_tmp_if[i].req_valid       = mem_req_tmp_valid[i];
        assign mem_bus_tmp_if[i].req_data.rw     = mem_req_rw_w;
        assign mem_bus_tmp_if[i].req_data.byteen = mem_req_byteen_w;
        assign mem_bus_tmp_if[i].req_data.data   = mem_req_data_w;
        assign mem_bus_tmp_if[i].req_data.attr   = mem_req_attr_w;
        wire [`CS_LINE_ADDR_WIDTH-1:0] mem_req_line_w = mem_req_addr_w[`CS_LINE_SECTOR_ADDR_WIDTH-1 -: `CS_LINE_ADDR_WIDTH];
        wire [`UP(`CS_SECTOR_SEL_BITS)-1:0] mem_req_sec_w;
        if (`CS_SECTOR_SEL_BITS != 0) begin : g_sec_w
            assign mem_req_sec_w = mem_req_addr_w[`CS_SECTOR_SEL_BITS-1:0];
        end else begin : g_no_sec_w
            assign mem_req_sec_w = '0;
        end
        if (NUM_BANKS > 1) begin : g_multibanks
            if (NUM_BANKS != MEM_PORTS) begin : g_arb_sel
                wire [MEM_ARB_SEL_BITS-1:0] mem_req_arb_sel;
                assign mem_req_arb_sel = mem_req_tmp_idx[i][`LOG2UP(NUM_BANKS)-1 -: MEM_ARB_SEL_BITS];
                assign mem_bus_tmp_if[i].req_data.tag  = {mem_req_tag_w, mem_req_arb_sel};
            end else begin : g_no_arb_sel
                `UNUSED_VAR (mem_req_tmp_idx)
                assign mem_bus_tmp_if[i].req_data.tag  = MEM_TAG_WIDTH'(mem_req_tag_w);
            end
            assign mem_bus_tmp_if[i].req_data.addr = (`CS_MEM_SECTOR_ADDR_WIDTH'({mem_req_line_w, mem_req_raw_bid_w}) << `CS_SECTOR_SEL_BITS)
                                                   | `CS_MEM_SECTOR_ADDR_WIDTH'(mem_req_sec_w);
        end else begin : g_singlebank
            `UNUSED_VAR (mem_req_tmp_idx)
            `UNUSED_VAR (mem_req_raw_bid_w)
            `UNUSED_VAR (mem_req_line_w)
            `UNUSED_VAR (mem_req_sec_w)
            assign mem_bus_tmp_if[i].req_data.addr = `CS_MEM_SECTOR_ADDR_WIDTH'(mem_req_addr_w);
            assign mem_bus_tmp_if[i].req_data.tag  = MEM_TAG_WIDTH'(mem_req_tag_w);
        end
        assign mem_req_tmp_ready[i] = mem_bus_tmp_if[i].req_ready;
    end
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_bus_if
        if (WRITE_ENABLE) begin : g_rw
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
`ifdef PERF_ENABLE
    wire [NUM_REQS-1:0]  perf_core_reads_per_req;
    wire [NUM_REQS-1:0]  perf_core_writes_per_req;
    wire [NUM_REQS-1:0]  perf_crsp_stall_per_req;
    wire [MEM_PORTS-1:0] perf_mem_stall_per_port;
    // a merged read counts once, as the bank access that serves it
    `BUFFER(perf_core_reads_per_req, core_req_live & core_req_ready & ~core_req_rw & ~core_req_follower);
    `BUFFER(perf_core_writes_per_req, core_req_live & core_req_ready & core_req_rw);
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_perf_crsp_stall_per_req
        assign perf_crsp_stall_per_req[i] = core_bus_if[i].rsp_valid && ~core_bus_if[i].rsp_ready;
    end
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_perf_mem_stall_per_port
        assign perf_mem_stall_per_port[i] = mem_bus_if[i].req_valid && ~mem_bus_if[i].req_ready;
    end
    wire [`CLOG2(NUM_REQS+1)-1:0]  perf_core_reads_per_cycle;
    wire [`CLOG2(NUM_REQS+1)-1:0]  perf_core_writes_per_cycle;
    wire [`CLOG2(NUM_REQS+1)-1:0]  perf_crsp_stall_per_cycle;
    wire [`CLOG2(NUM_BANKS+1)-1:0] perf_read_miss_per_cycle;
    wire [`CLOG2(NUM_BANKS+1)-1:0] perf_write_miss_per_cycle;
    wire [`CLOG2(NUM_BANKS+1)-1:0] perf_evictions_per_cycle;
    wire [`CLOG2(NUM_BANKS+1)-1:0] perf_mshr_stall_per_cycle;
    wire [`CLOG2(MEM_PORTS+1)-1:0] perf_mem_stall_per_cycle;
    `POP_COUNT(perf_core_reads_per_cycle, perf_core_reads_per_req);
    `POP_COUNT(perf_core_writes_per_cycle, perf_core_writes_per_req);
    `POP_COUNT(perf_read_miss_per_cycle, perf_read_miss_per_bank);
    `POP_COUNT(perf_write_miss_per_cycle, perf_write_miss_per_bank);
    `POP_COUNT(perf_evictions_per_cycle, perf_evictions_per_bank);
    `POP_COUNT(perf_mshr_stall_per_cycle, perf_mshr_stall_per_bank);
    `POP_COUNT(perf_crsp_stall_per_cycle, perf_crsp_stall_per_req);
    `POP_COUNT(perf_mem_stall_per_cycle, perf_mem_stall_per_port);
    reg [PERF_CTR_BITS-1:0] perf_core_reads;
    reg [PERF_CTR_BITS-1:0] perf_core_writes;
    reg [PERF_CTR_BITS-1:0] perf_read_misses;
    reg [PERF_CTR_BITS-1:0] perf_write_misses;
    reg [PERF_CTR_BITS-1:0] perf_evictions;
    reg [PERF_CTR_BITS-1:0] perf_mshr_stalls;
    reg [PERF_CTR_BITS-1:0] perf_mem_stalls;
    reg [PERF_CTR_BITS-1:0] perf_crsp_stalls;
    always @(posedge cache_clk) begin
        if (reset) begin
            perf_core_reads   <= '0;
            perf_core_writes  <= '0;
            perf_read_misses  <= '0;
            perf_write_misses <= '0;
            perf_evictions    <= '0;
            perf_mshr_stalls  <= '0;
            perf_mem_stalls   <= '0;
            perf_crsp_stalls  <= '0;
        end else begin
            perf_core_reads   <= perf_core_reads   + PERF_CTR_BITS'(perf_core_reads_per_cycle);
            perf_core_writes  <= perf_core_writes  + PERF_CTR_BITS'(perf_core_writes_per_cycle);
            perf_read_misses  <= perf_read_misses  + PERF_CTR_BITS'(perf_read_miss_per_cycle);
            perf_write_misses <= perf_write_misses + PERF_CTR_BITS'(perf_write_miss_per_cycle);
            perf_evictions    <= perf_evictions    + PERF_CTR_BITS'(perf_evictions_per_cycle);
            perf_mshr_stalls  <= perf_mshr_stalls  + PERF_CTR_BITS'(perf_mshr_stall_per_cycle);
            perf_mem_stalls   <= perf_mem_stalls   + PERF_CTR_BITS'(perf_mem_stall_per_cycle);
            perf_crsp_stalls  <= perf_crsp_stalls  + PERF_CTR_BITS'(perf_crsp_stall_per_cycle);
        end
    end
    assign cache_perf.reads        = perf_core_reads;
    assign cache_perf.writes       = perf_core_writes;
    assign cache_perf.read_misses  = perf_read_misses;
    assign cache_perf.write_misses = perf_write_misses;
    assign cache_perf.evictions    = perf_evictions;
    assign cache_perf.bank_stalls  = perf_collisions;
    assign cache_perf.mshr_stalls  = perf_mshr_stalls;
    assign cache_perf.mem_stalls   = perf_mem_stalls;
    assign cache_perf.crsp_stalls  = perf_crsp_stalls;
`endif

    // Whole-cache clock gate. The cache is clocked while a request or response
    // is on any of its ports or on any bank's ports (in either direction, so a
    // waiting handshake completes), while a bank or the flush/fence unit is
    // busy, and for CACHE_CG_LINGER cycles after the last of these, which
    // covers the short pipeline tails that show on no port.
`ifdef VX_CFG_CLOCK_GATING_ENABLE
    localparam CACHE_CG_LINGER = 16;
    wire [NUM_REQS-1:0]  core_port_act;
    wire [MEM_PORTS-1:0] mem_port_act;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_port_act
        assign core_port_act[i] = core_bus_if[i].req_valid || core_bus_if[i].rsp_valid;
    end
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_port_act
        assign mem_port_act[i] = mem_bus_if[i].req_valid || mem_bus_if[i].rsp_valid;
    end
    wire cache_act = (| core_port_act) || (| mem_port_act) || (| mem_rsp_queue_valid)
                  || (| per_bank_core_req_valid) || (| per_bank_core_rsp_valid)
                  || (| per_bank_mem_req_valid) || (| per_bank_mem_rsp_valid)
                  || (| per_bank_busy) || init_busy;
    reg [`CLOG2(CACHE_CG_LINGER+1)-1:0] cache_linger_r;
    always @(posedge clk) begin
        if (reset || cache_act) begin
            cache_linger_r <= CACHE_CG_LINGER;
        end else if (cache_linger_r != 0) begin
            cache_linger_r <= cache_linger_r - 1;
        end
    end
`ifdef DBG_FLUSH_STALL
    // the flush stress mode's backpressure pattern runs free
    wire cache_cg_en = 1'b1;
    `UNUSED_VAR (cache_act)
`else
    wire cache_cg_en = reset || cache_act || (cache_linger_r != 0);
`endif
    VX_clockgate cache_cg (
        .clk_in  (clk),
        .en      (cache_cg_en),
        .clk_out (cache_clk)
    );
`else
    assign cache_clk = clk;
    `UNUSED_VAR ({per_bank_busy, init_busy})
`endif

endmodule
