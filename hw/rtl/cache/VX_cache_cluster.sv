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

module VX_cache_cluster import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID    = "",

    parameter NUM_UNITS             = 1,
    parameter NUM_INPUTS            = 1,
    parameter TAG_SEL_IDX           = 0,

    parameter NUM_REQS              = 4,      // Number of requests per cycle

    parameter MEM_PORTS             = 1,      // Number of memory ports

    parameter CACHE_SIZE            = 32768,  // Size of cache in bytes
    parameter LINE_SIZE             = 64,     // Size of line inside a bank in bytes
    parameter NUM_BANKS             = 4,      // Number of banks
    parameter NUM_WAYS              = 4,      // Number of associative ways
    parameter WORD_SIZE             = 16,     // Size of a word in bytes
    parameter SECTOR_SIZE           = LINE_SIZE, // Size of a sector in bytes (mem-request granule); = LINE_SIZE => 1 sector
    parameter MEM_DATA_SIZE         = SECTOR_SIZE, // Memory bus word in bytes; a narrower sector rides its slot of the word

    parameter CRSQ_SIZE             = 0,      // Core Response Queue Size
    parameter MSHR_SIZE             = 16,     // Miss Reserv Queue Knob
    parameter MRSQ_SIZE             = 4,      // Memory Response Queue Size
    parameter MREQ_SIZE             = 0,      // Memory Request Queue Size (0 = derived minimum)

    parameter LATENCY               = 2,      // Bank pipeline depth (2 = classic lookup+commit; larger defers the data array)

    parameter WRITE_ENABLE          = 1,      // Enable cache writeable

    parameter WRITEBACK             = 0,      // Enable cache writeback

    parameter DIRTY_BYTES           = 0,      // Enable dirty bytes on writeback

    parameter LAZY_FETCH            = 0,      // Write misses allocate without a fill (write-validate)

    parameter REPL_POLICY           = `CS_REPL_FIFO, // Replacement policy

    parameter TAG_WIDTH             = UUID_WIDTH + 1, // core request tag size

    parameter NC_ENABLE             = 0,      // enable bypass for non-cacheable addresses

    parameter CORE_OUT_BUF          = 3,      // Core response output buffer

    parameter MEM_OUT_BUF           = 3,      // Memory request output buffer

    parameter IS_LLC                = 0,      // Indicates this cache cluster is the LLC (handles AMO completion).
    parameter SHARED_LLC            = 0,      // The LLC serves every memory client alone (point of coherence).
    parameter NEXT_IS_POC           = 1,      // The next level is the point of coherence: an acquire alone stops here.
    parameter FLUSH_FORWARD         = 1,      // A flush also flushes the next level.
    parameter BANK_HASH             = 0,      // Hashed bank select (cache_bank_hash).
    parameter SET_HASH              = 0,      // Hashed set index (cache_set_hash).
    parameter READ_MERGE            = 0,      // Merge same-word reads within groups of this many adjacent ports (0: off).
    parameter READ_MERGE_LINE       = 0,      // Merge any reads of the same line instead, each port keeping its own tag and word.
    parameter PORT_STAGES           = 1,      // A request stage at the ports over more than four, and with read merging a response stage over more than two.
    parameter STORE_GROUPS          = 1,      // Groups of adjacent ports whose stores core_staged_empty reports apart.
    parameter ARB_STORE_GROUPS      = 1,      // Groups of adjacent ports whose stores core_store_empty reports apart, each count from registers.

    parameter AMO_ENABLE            = 0       // Enable atomic memory operations.
 ) (
    input wire clk,
    input wire reset,

`ifdef PERF_ENABLE
    output cache_perf_t     cache_perf,
`endif
    VX_mem_bus_if.slave     core_bus_if [NUM_INPUTS * NUM_REQS],
    VX_mem_bus_if.master    mem_bus_if [MEM_PORTS],

    // per input and port group: none of that input's own stores from the
    // group's ports is waiting in the input arbiters (req_empty below covers
    // every input's requests)
    output wire [NUM_INPUTS-1:0][ARB_STORE_GROUPS-1:0] core_store_empty,
    // per input and port group: none of that input's own stores from the
    // group's ports is past a cache port's request stage short of its bank
    output wire [NUM_INPUTS-1:0][STORE_GROUPS-1:0] core_staged_empty,
    // no uncached or outgoing request waiting in the arbiters or bypass paths
    output wire             req_empty
);
    localparam NUM_CACHES = `UP(NUM_UNITS);
    localparam PASSTHRU   = (NUM_UNITS == 0);
    localparam ARB_TAG_WIDTH = TAG_WIDTH + arb_sel_bits(NUM_INPUTS, NUM_CACHES);
    localparam CACHE_MEM_TAG_WIDTH = cache_mem_tag_width(MSHR_SIZE, NUM_BANKS, MEM_PORTS, UUID_WIDTH);
    localparam BYPASS_TAG_WIDTH = cache_bypass_tag_width(NUM_REQS, MEM_PORTS, SECTOR_SIZE, WORD_SIZE, ARB_TAG_WIDTH);
    localparam NC_TAG_WIDTH = `MAX(CACHE_MEM_TAG_WIDTH, BYPASS_TAG_WIDTH) + 1;
    localparam MEM_TAG_WIDTH = PASSTHRU ? BYPASS_TAG_WIDTH : (NC_ENABLE ? NC_TAG_WIDTH : CACHE_MEM_TAG_WIDTH);
    // A sector narrower than the memory word is widened (VX_mem_bus_widen)
    // ahead of the memory-request output register, so the cluster's memory
    // arbiter holds that register and the cache's own output is left
    // unbuffered: the same latency, with the widening inside the owner.
    localparam MEM_SLOT_BITS = `CLOG2(MEM_DATA_SIZE / SECTOR_SIZE);
    localparam MEM_WIDEN     = (MEM_DATA_SIZE != SECTOR_SIZE);
    localparam MEM_ARB_BUF   = (NUM_CACHES > 1) || MEM_WIDEN;
    `STATIC_ASSERT(NUM_INPUTS >= NUM_CACHES, ("invalid parameter"))
`ifdef PERF_ENABLE
    cache_perf_t perf_cache_unit[NUM_CACHES];
    `PERF_CACHE_ADD (cache_perf, perf_cache_unit, NUM_CACHES)
`endif
    VX_mem_bus_if #(
        .DATA_SIZE (SECTOR_SIZE),
        .TAG_WIDTH (MEM_TAG_WIDTH)
    ) cache_mem_bus_if[NUM_CACHES * MEM_PORTS]();
    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (ARB_TAG_WIDTH)
    ) arb_core_bus_if[NUM_CACHES * NUM_REQS]();
    wire [NUM_REQS-1:0]   core_arb_empty;
    wire [NUM_CACHES-1:0] cache_req_empty;
    wire [MEM_PORTS-1:0]  mem_arb_empty;
    assign req_empty = (& core_arb_empty) && (& cache_req_empty) && (& mem_arb_empty);
    // Ports that read-merge in pairs take both parts of a request from the
    // same core: each core's turn passes its part on either port, and the
    // turn ends once both ports have passed theirs. A port with no part for
    // the core gives up the turn, after waiting one cycle for a late part when
    // the other port's part is a plain read, the only kind that merges, and
    // the core's last turn with a plain read passed two; a core that sends
    // single parts costs no wait. A core whose late part shows up the cycle
    // after a turn that ended without waiting waits again, from its turn after
    // the one that passes the late part; a part that comes later than the wait
    // does not bring it back. A turn holds the other cores' parts until the
    // cache takes the core's part, and the cache takes a port's head without
    // waiting on a request still in this arbiter, so every turn ends.
    // Stressed by two cores on one socket: parity-vm-vecadd-wide-socket2.
    localparam PAIR_ARB = !PASSTHRU && (NUM_CACHES == 1) && (NUM_INPUTS > 1)
                       && (READ_MERGE == 2) && (READ_MERGE_LINE == 0) && (NUM_REQS >= 2);
    localparam LOG_NUM_INPUTS = `LOG2UP(NUM_INPUTS);
    wire [NUM_REQS-1:0][NUM_INPUTS-1:0] core_req_allow;
    if (PAIR_ARB) begin : g_pair_arb
        // a plain read has no flush, I/O, local, OM or atomic attribute
        localparam [`UP(MEM_ATTR_WIDTH)-1:0] SPECIAL_ATTRS = `UP(MEM_ATTR_WIDTH)'((1 << MEM_ATTR_FLUSH_OFFS)
                                                                                | (1 << MEM_ATTR_IO_OFFS)
                                                                                | (1 << MEM_ATTR_LOCAL_OFFS)
                                                                                | (1 << MEM_ATTR_OM_OFFS)
                                                                                | (1 << MEM_ATTR_AMO_OFFS));
        wire [NUM_REQS-1:0][NUM_INPUTS-1:0] core_req_valid, core_req_fire, core_req_plain;
        for (genvar i = 0; i < NUM_REQS; ++i) begin : g_req
            for (genvar j = 0; j < NUM_INPUTS; ++j) begin : g_in
                assign core_req_valid[i][j] = core_bus_if[j * NUM_REQS + i].req_valid;
                assign core_req_fire[i][j]  = core_req_valid[i][j] && core_bus_if[j * NUM_REQS + i].req_ready;
                assign core_req_plain[i][j] = core_req_valid[i][j] && ~core_bus_if[j * NUM_REQS + i].req_data.rw
                                           && ((core_bus_if[j * NUM_REQS + i].req_data.attr & SPECIAL_ATTRS) == '0);
            end
        end
        for (genvar g = 0; g < NUM_REQS / 2; ++g) begin : g_pairs
            reg turn_r;
            reg [LOG_NUM_INPUTS-1:0] cur_r;
            reg [1:0] done_r;
            reg [1:0] passed_r;                 // [port]: passed a plain read this turn
            reg [NUM_INPUTS-1:0] paired_r;      // [core]: its plain reads come in two parts
            reg [NUM_INPUTS-1:0] owed_r;        // [core]: its next turn passes a late part
            reg waited_r;                       // the turn waits for a late part
            wire [LOG_NUM_INPUTS-1:0] pick;
            wire pick_valid;
            VX_generic_arbiter #(
                .NUM_REQS (NUM_INPUTS),
                .TYPE     ("R")
            ) turn_arb (
                .clk          (clk),
                .reset        (reset),
                .requests     (core_req_valid[2 * g] | core_req_valid[2 * g + 1]),
                .grant_index  (pick),
                `UNUSED_PIN   (grant_onehot),
                .grant_valid  (pick_valid),
                .grant_ready  (~turn_r)
            );
            wire active = turn_r || pick_valid;
            wire [LOG_NUM_INPUTS-1:0] sel = turn_r ? cur_r : pick;
            wire [1:0] done_n, served, passed_n, missed;
            for (genvar p = 0; p < 2; ++p) begin : g_port
                wire late = paired_r[sel] && core_req_plain[2 * g + (p ^ 1)][sel];
                // the last cycle ended cur_r's turn, which had no wait, with the
                // other port's plain read alone, and this port's part comes now
                assign missed[p] = ~turn_r && ~waited_r && passed_r[p ^ 1] && ~passed_r[p] && core_req_plain[2 * g + p][cur_r];
                assign done_n[p] = (~core_req_valid[2 * g + p][sel] && (turn_r || ~late))
                                || (turn_r && done_r[p]);
                assign served[p] = done_n[p] || core_req_fire[2 * g + p][sel];
                assign passed_n[p] = (turn_r && passed_r[p])
                                  || (core_req_fire[2 * g + p][sel] && core_req_plain[2 * g + p][sel]);
                assign core_req_allow[2 * g + p] = (active && ~(turn_r && done_r[p])) ? (NUM_INPUTS'(1) << sel) : '0;
            end
            wire turn_end = active && (& served);
            always @(posedge clk) begin
                if (reset) begin
                    turn_r   <= 1'b0;
                    paired_r <= '1;
                    owed_r   <= '0;
                end else begin
                    turn_r <= active && ~(& served);
                    if (| missed) begin
                        owed_r[cur_r] <= 1'b1;
                    end
                    if (turn_end && (| passed_n)) begin
                        paired_r[sel] <= (& passed_n) || owed_r[sel] || ((| missed) && (sel == cur_r));
                        owed_r[sel]   <= 1'b0;
                    end
                end
                cur_r    <= sel;
                done_r   <= served;
                passed_r <= passed_n;
                waited_r <= paired_r[sel];
            end
        end
    end else begin : g_no_pair_arb
        assign core_req_allow = '1;
    end
    // A barrier must not wait for other cores to stop issuing requests.
    // The owner decode below, like the response return, reads the input row
    // from the arbiter's select, which its fan-in slices build in
    // power-of-two steps.
    `STATIC_ASSERT(`IS_POW2(`MAX_FANOUT), ("invalid parameter: MAX_FANOUT=%0d is not a power of two", `MAX_FANOUT))
    // A cache counts each input's stores past its request stage apart, told by
    // the same select bits.
    localparam STORE_OWNERS = 1 << arb_sel_bits(NUM_INPUTS, NUM_CACHES);
    wire [NUM_CACHES-1:0][STORE_OWNERS-1:0][STORE_GROUPS-1:0] cache_store_staged_empty;
    wire [NUM_INPUTS-1:0][NUM_REQS-1:0] store_in, store_out;
    for (genvar j = 0; j < NUM_INPUTS; ++j) begin : g_core_store
        assign core_staged_empty[j] = cache_store_staged_empty[j % NUM_CACHES][j / NUM_CACHES];
        if (NUM_INPUTS != NUM_CACHES && WRITE_ENABLE) begin : g_shared
            // A port's arbiter keeps each input's requests in order, so a
            // group's count covers its own ports' arbiters.
            localparam GROUP_PORTS = NUM_REQS / ARB_STORE_GROUPS;
            `STATIC_ASSERT(GROUP_PORTS * ARB_STORE_GROUPS == NUM_REQS, ("invalid parameter: ARB_STORE_GROUPS=%0d", ARB_STORE_GROUPS))
            for (genvar g = 0; g < ARB_STORE_GROUPS; ++g) begin : g_group
                VX_mem_req_pending #(
                    .NUM_INPUTS  (GROUP_PORTS),
                    .NUM_OUTPUTS (GROUP_PORTS),
                    .LAG_EMPTY   (1)
                ) pending (
                    .clk      (clk),
                    .reset    (reset),
                    .in_fire  (store_in[j][g * GROUP_PORTS +: GROUP_PORTS]),
                    .out_fire (store_out[j][g * GROUP_PORTS +: GROUP_PORTS]),
                    .empty    (core_store_empty[j][g])
                );
            end
        end else begin : g_direct
            assign store_in[j]  = '0;
            assign store_out[j] = '0;
            assign core_store_empty[j] = '1;
            `UNUSED_VAR ({store_in[j], store_out[j]})
        end
    end
    // Over two or more caches, with up to 12 cores per cache, a request waits at most
    // 2 * CORE_ARB_EPOCH cycles and then rows - 1 of its cache's transfers; SimX:
    // CLUSTER_ARB_EPOCH in sim/simx/constants.h.
    localparam CORE_ARB_EPOCH = 1024;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_core_arb
        VX_mem_bus_if #(
            .DATA_SIZE (WORD_SIZE),
            .TAG_WIDTH (TAG_WIDTH)
        ) core_bus_tmp_if[NUM_INPUTS]();
        VX_mem_bus_if #(
            .DATA_SIZE (WORD_SIZE),
            .TAG_WIDTH (ARB_TAG_WIDTH)
        ) arb_core_bus_tmp_if[NUM_CACHES]();
        for (genvar j = 0; j < NUM_INPUTS; ++j) begin : g_core_bus_tmp_if
            assign core_bus_tmp_if[j].req_valid = core_bus_if[j * NUM_REQS + i].req_valid && core_req_allow[i][j];
            assign core_bus_tmp_if[j].req_data  = core_bus_if[j * NUM_REQS + i].req_data;
            assign core_bus_if[j * NUM_REQS + i].req_ready = core_bus_tmp_if[j].req_ready && core_req_allow[i][j];
            assign core_bus_if[j * NUM_REQS + i].rsp_valid = core_bus_tmp_if[j].rsp_valid;
            assign core_bus_if[j * NUM_REQS + i].rsp_data  = core_bus_tmp_if[j].rsp_data;
            assign core_bus_tmp_if[j].rsp_ready = core_bus_if[j * NUM_REQS + i].rsp_ready;
        end
        // a paired port shows it only the core whose turn it is
        VX_mem_bus_arb #(
            .NUM_INPUTS   (NUM_INPUTS),
            .NUM_OUTPUTS  (NUM_CACHES),
            .DATA_SIZE    (WORD_SIZE),
            .TAG_WIDTH    (TAG_WIDTH),
            .TAG_SEL_IDX  (TAG_SEL_IDX),
            .ARBITER      (PAIR_ARB ? "P" : "R"),
            .REQ_OUT_BUF  ((NUM_INPUTS != NUM_CACHES) ? 3 : 0),
            .RSP_OUT_BUF  ((NUM_INPUTS != NUM_CACHES) ? CORE_OUT_BUF : 0),
            .REQ_FAIR_EPOCH (CORE_ARB_EPOCH)
        ) core_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (core_bus_tmp_if),
            .bus_out_if (arb_core_bus_tmp_if)
        );
        if (NUM_INPUTS != NUM_CACHES) begin : g_core_arb_pending
            wire [NUM_INPUTS-1:0] in_fire;
            wire [NUM_CACHES-1:0] out_fire;
            for (genvar j = 0; j < NUM_INPUTS; ++j) begin : g_in_fire
                assign in_fire[j] = core_bus_tmp_if[j].req_valid && core_bus_tmp_if[j].req_ready;
                if (WRITE_ENABLE) begin : g_store
                    // VX_stream_arb interleaves inputs across outputs and puts
                    // the selected input's row in the returning tag.
                    localparam K = j % NUM_CACHES;
                    localparam SEL_BITS = ARB_TAG_WIDTH - TAG_WIDTH;
                    wire [SEL_BITS-1:0] owner = arb_core_bus_tmp_if[K].req_data.tag[TAG_SEL_IDX +: SEL_BITS];
                    assign store_in[j][i] = in_fire[j] && core_bus_tmp_if[j].req_data.rw;
                    assign store_out[j][i] = out_fire[K] && arb_core_bus_tmp_if[K].req_data.rw
                                           && (owner == SEL_BITS'(j / NUM_CACHES));
                end
            end
            for (genvar k = 0; k < NUM_CACHES; ++k) begin : g_out_fire
                assign out_fire[k] = arb_core_bus_tmp_if[k].req_valid && arb_core_bus_tmp_if[k].req_ready;
            end
            VX_mem_req_pending #(
                .NUM_INPUTS  (NUM_INPUTS),
                .NUM_OUTPUTS (NUM_CACHES)
            ) core_arb_pending (
                .clk      (clk),
                .reset    (reset),
                .in_fire  (in_fire),
                .out_fire (out_fire),
                .empty    (core_arb_empty[i])
            );
        end else begin : g_no_core_arb_pending
            assign core_arb_empty[i] = 1'b1;
        end
        for (genvar k = 0; k < NUM_CACHES; ++k) begin : g_arb_core_bus_if
            VX_mem_bus_connect arb_core_bus_k_num_reqs_i_connect (
                .bus_in_if  (arb_core_bus_tmp_if[k]),
                .bus_out_if (arb_core_bus_if[k * NUM_REQS + i])
            );
        end
    end
    for (genvar i = 0; i < NUM_CACHES; ++i) begin : g_cache_wrap
        VX_cache_wrap #(
            .INSTANCE_ID  (`SFORMATF(("%s%0d", INSTANCE_ID, i))),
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
            .REPL_POLICY  (REPL_POLICY),
            .CRSQ_SIZE    (CRSQ_SIZE),
            .MSHR_SIZE    (MSHR_SIZE),
            .MRSQ_SIZE    (MRSQ_SIZE),
            .MREQ_SIZE    (MREQ_SIZE),
            .LATENCY      (LATENCY),
            .TAG_WIDTH    (ARB_TAG_WIDTH),
            .TAG_SEL_IDX  (TAG_SEL_IDX),
            .CORE_OUT_BUF ((NUM_INPUTS != NUM_CACHES) ? 2 : CORE_OUT_BUF),
            .MEM_OUT_BUF  ((NUM_CACHES > 1) ? 2 : (MEM_WIDEN ? 0 : MEM_OUT_BUF)),
            .NC_ENABLE (NC_ENABLE),
            .PASSTHRU     (PASSTHRU),
            .IS_LLC       (IS_LLC),
            .SHARED_LLC   (SHARED_LLC),
            .NEXT_IS_POC  (NEXT_IS_POC),
            .FLUSH_FORWARD (FLUSH_FORWARD),
            .BANK_HASH    (BANK_HASH),
            .SET_HASH     (SET_HASH),
            .READ_MERGE   (READ_MERGE),
            .READ_MERGE_LINE (READ_MERGE_LINE),
            .PORT_STAGES     (PORT_STAGES),
            .AMO_ENABLE   (AMO_ENABLE),
            .STORE_OWNERS (STORE_OWNERS),
            .STORE_GROUPS (STORE_GROUPS)
        ) cache_wrap (
        `ifdef PERF_ENABLE
            .cache_perf  (perf_cache_unit[i]),
        `endif
            .clk         (clk),
            .reset       (reset),
            .core_bus_if (arb_core_bus_if[i * NUM_REQS +: NUM_REQS]),
            .mem_bus_if  (cache_mem_bus_if[i * MEM_PORTS +: MEM_PORTS]),
            .req_empty   (cache_req_empty[i]),
            .store_staged_empty (cache_store_staged_empty[i])
        );
    end
    for (genvar i = 0; i < MEM_PORTS; ++i) begin : g_mem_bus_if
        VX_mem_bus_if #(
            .DATA_SIZE (MEM_DATA_SIZE),
            .TAG_WIDTH (MEM_TAG_WIDTH + MEM_SLOT_BITS)
        ) arb_core_bus_tmp_if[NUM_CACHES]();
        VX_mem_bus_if #(
            .DATA_SIZE (MEM_DATA_SIZE),
            .TAG_WIDTH (MEM_TAG_WIDTH + MEM_SLOT_BITS + arb_sel_bits(NUM_CACHES, 1))
        ) mem_bus_tmp_if[1]();
        for (genvar j = 0; j < NUM_CACHES; ++j) begin : g_arb_core_bus_tmp_if
            VX_mem_bus_widen cache_mem_widen (
                .bus_in_if  (cache_mem_bus_if[j * MEM_PORTS + i]),
                .bus_out_if (arb_core_bus_tmp_if[j])
            );
        end
        VX_mem_bus_arb #(
            .NUM_INPUTS  (NUM_CACHES),
            .NUM_OUTPUTS (1),
            .DATA_SIZE   (MEM_DATA_SIZE),
            .TAG_WIDTH   (MEM_TAG_WIDTH + MEM_SLOT_BITS),
            .TAG_SEL_IDX (TAG_SEL_IDX),
            .ARBITER     ("R"),
            .REQ_OUT_BUF (MEM_ARB_BUF ? MEM_OUT_BUF : 0),
            .RSP_OUT_BUF ((NUM_CACHES > 1) ? 3 : 0)
        ) mem_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (arb_core_bus_tmp_if),
            .bus_out_if (mem_bus_tmp_if)
        );
        if (MEM_ARB_BUF) begin : g_mem_arb_pending
            wire [NUM_CACHES-1:0] in_fire;
            for (genvar j = 0; j < NUM_CACHES; ++j) begin : g_in_fire
                assign in_fire[j] = arb_core_bus_tmp_if[j].req_valid && arb_core_bus_tmp_if[j].req_ready;
            end
            VX_mem_req_pending #(
                .NUM_INPUTS  (NUM_CACHES),
                .NUM_OUTPUTS (1)
            ) mem_arb_pending (
                .clk      (clk),
                .reset    (reset),
                .in_fire  (in_fire),
                .out_fire (mem_bus_tmp_if[0].req_valid && mem_bus_tmp_if[0].req_ready),
                .empty    (mem_arb_empty[i])
            );
        end else begin : g_no_mem_arb_pending
            assign mem_arb_empty[i] = 1'b1;
        end
        if (WRITE_ENABLE) begin : g_we
            VX_mem_bus_connect mem_bus_connect (
                .bus_in_if  (mem_bus_tmp_if[0]),
                .bus_out_if (mem_bus_if[i])
            );
        end else begin : g_ro
            VX_mem_bus_connect #(
                .READ_ONLY (1)
            ) mem_bus_connect (
                .bus_in_if  (mem_bus_tmp_if[0]),
                .bus_out_if (mem_bus_if[i])
            );
        end
    end
endmodule
