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

// This is an implementation of a MSHR for pipelined multi-banked cache.
// We allocate a free slot from the MSHR before processing a core request
// and release the slot when we get a cache hit. This ensure that we do not
// enter the cache bank pipeline when the MSHR is full.
// During a memory fill response, we initiate the replay sequence
// and dequeue all pending entries for the given cache line.
//
// Pending core requests stored in the MSHR are sorted by the order of
// arrival and are dequeued in the same order.
// Each entry has a next pointer to the next entry pending for the same cache line.
//
// During the fill request, the MSHR will dequue the MSHR entry at the fill_id location
// which represents the first request in the pending list that initiated the memory fill.
//
// The dequeue response directly follows the fill request and will release
// all the subsequent entries linked to fill_id (pending the same cache line).
//
// During the allocation request, the MSHR will allocate the next free slot
// for the incoming core request. We return the allocated slot id as well as
// the slot id of the previous entry for the same cache line. This is used to
// link the new entry to the pending list.
//
// The finalize request is used to persit or release the currently allocated MSHR entry
// if we had a cache miss or a hit, respectively.
//
// Warning: This MSHR implementation is strongly coupled with the bank pipeline
// and as such changes to either module requires careful evaluation.
//

module VX_cache_mshr import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID= "",
    parameter BANK_HASH         = 0,          // hashed bank select (cache_bank_hash)
    parameter SET_HASH          = 0,          // hashed set index (cache_set_hash)
    parameter bit SLICE_BIND        = 0,
    parameter SLICE_GRANULE     = 1,
    parameter CACHE_SIZE        = 1024,       // cache size in bytes (set-index width)
    parameter NUM_WAYS          = 1,          // associativity (set-index width)
    parameter LINE_SIZE         = 16,         // Size of line inside a bank in bytes
    parameter SECTOR_SIZE       = LINE_SIZE,  // Size of a sector in bytes (coalescing/fill granule); = LINE_SIZE => 1 sector
    parameter NUM_BANKS         = 1,          // Number of banks
    parameter MSHR_SIZE         = 4,          // Miss Reserv Queue Knob
    parameter DATA_WIDTH        = 1,          // MSHR parameters
    parameter AMO_ENABLE        = 0,          // Per-entry AMO tracking (probe outputs)
    parameter AMO_PASSTHRU      = 0,          // Non-LLC passthrough: AMO entries never coalesce
    parameter WORD_SEL_WIDTH    = 1,          // word-in-line select width (order-hazard granularity)
    parameter LAZY_FETCH        = 0,          // Chains may park and refetch a partial sector

    parameter MSHR_ADDR_WIDTH   = `LOG2UP(MSHR_SIZE)
) (
    input wire clk,
    input wire reset,

    // names the bank in traces and assertion messages only
    input wire [`UP(`CS_BANK_SEL_BITS)-1:0] bank_id,

`IGNORE_UNUSED_BEGIN
    input wire[`UP(UUID_WIDTH)-1:0]     deq_req_uuid,
    input wire[`UP(UUID_WIDTH)-1:0]     alc_req_uuid,
    input wire[`UP(UUID_WIDTH)-1:0]     fin_req_uuid,
`IGNORE_UNUSED_END

    // memory fill
    input wire                          fill_valid,
    input wire [MSHR_ADDR_WIDTH-1:0]    fill_id,
    output wire [`CS_LINE_ADDR_WIDTH-1:0] fill_addr,
    // sector of the entry that initiated this fill (which sector to install)
    output wire [`UP(`CS_SECTOR_SEL_BITS)-1:0] fill_sector,
    // the entry that initiated this fill refetches a resident partial sector
    output wire                         fill_refetch,
    // ... after a refetch found it evicted: the sector it re-reads stayed clean
    output wire                         fill_retry,

    // probe: pending requests for `probe_addr`'s line, split by type.
    //   probe_pending_ld  : a non-AMO (line-filling) request is pending —
    //     age-order an incoming AMO behind it so its local invalidate lands
    //     on the installed line.
    //   probe_pending_amo : an AMO passthrough is pending — age-order an
    //     incoming plain load behind it so the load observes the AMO
    //     (same-hart same-address program order).
    input wire [`CS_LINE_ADDR_WIDTH-1:0] probe_addr,
    output wire                         probe_pending_ld,
    output wire                         probe_pending_amo,
    // payload-free companions for a registered consumer of the probes: any
    // persisted entry of the class, and the cycle an entry becomes persisted
    // (the transition a result registered last cycle cannot have seen).
    output wire                         probe_any_ld,
    output wire                         probe_any_amo,
    output wire                         persist_ld,
    output wire                         persist_amo,

    // dequeue
    output wire                         dequeue_valid,
    output wire [`CS_LINE_ADDR_WIDTH-1:0] dequeue_addr,
    output wire                         dequeue_rw,
    output wire                         dequeue_reads, // the head reads its sector (load or AMO)
    output wire [DATA_WIDTH-1:0]        dequeue_data,
    output wire [MSHR_ADDR_WIDTH-1:0]   dequeue_id,
    input wire                          dequeue_ready,
    // dequeue_ready as the allocate lookups see it: the bank's stall left out
    // (as finalize_lookup).
    input wire                          dequeue_lookup,
    // the dequeue this cycle is the bank's fill-forward port, not a replay,
    // as the allocate lookups see it (the bank's stall left out)
    input wire                          dequeue_fwd_lookup,
    // park the chain at its head instead of consuming it: the entry stays
    // allocated (it becomes the root of a refetch) and the walk stops.
    input wire                          dequeue_park,
    input wire                          dequeue_park_retry,
    // withhold the head this cycle (registered-only inputs)
    input wire                          dequeue_block,

    // allocate
    input wire                          allocate_valid,
    input wire [`CS_LINE_ADDR_WIDTH-1:0] allocate_addr,
    input wire [`UP(`CS_SECTOR_SEL_BITS)-1:0] allocate_sector,
    // the core request entering S0 next cycle, and the S0 advance enable
    input wire [`CS_LINE_ADDR_WIDTH-1:0] allocate_addr_n,
    input wire [`UP(`CS_SECTOR_SEL_BITS)-1:0] allocate_sector_n,
    input wire                          allocate_adv,
    input wire [WORD_SEL_WIDTH-1:0]     allocate_word_idx,
    input wire                          allocate_rw,
    input wire                          allocate_is_amo, // AMO: never coalesce
    input wire                          allocate_refetch, // reads a resident partial sector
    input wire [DATA_WIDTH-1:0]         allocate_data,
    output wire [MSHR_ADDR_WIDTH-1:0]   allocate_id,
    output wire                         allocate_pending,
    output wire                         allocate_pending_wr,
    output wire                         allocate_pending_ovl,
    output wire [MSHR_ADDR_WIDTH-1:0]   allocate_previd,
    output wire                         allocate_ready,

    // finalize
    input wire                          finalize_valid,
    // The finalize as the allocate lookups see it: the bank's stall left out.
    // A stall also holds the stage that consumes the lookups, so they only
    // count in cycles where it equals finalize_valid.
    input wire                          finalize_lookup,
    input wire                          finalize_is_release,
    input wire                          finalize_is_pending,
    input wire [MSHR_ADDR_WIDTH-1:0]    finalize_previd,
    input wire [MSHR_ADDR_WIDTH-1:0]    finalize_id,

    // Authoritative occupancy. The bank also tracks outstanding requests with a
    // VX_pending_size counter, but that counter is a proxy fed by separate
    // increment and decrement events and can drift from the entries actually
    // held. A flush gated on the proxy alone hangs forever when it drifts high.
    output wire                         empty
);
    `UNUSED_VAR (bank_id)
    `UNUSED_PARAM (BANK_HASH)
    `UNUSED_PARAM (SET_HASH)
    `UNUSED_PARAM (SLICE_BIND)
    `UNUSED_PARAM (SLICE_GRANULE)
    `UNUSED_PARAM (CACHE_SIZE)
    `UNUSED_PARAM (NUM_WAYS)

    // Per-entry word-in-line select, kept outside the payload RAM so the
    // allocate probe can compare it: the hit-demotion order hazard is
    // word-granular (a chained entry constrains only requests that touch
    // the same word), and demoting on the {line, sector} match alone costs
    // streaming workloads their hits-under-drain.
    reg [WORD_SEL_WIDTH-1:0] word_table [0:MSHR_SIZE-1];
    reg [MSHR_ADDR_WIDTH-1:0] next_index [0:MSHR_SIZE-1];

    reg [MSHR_SIZE-1:0] valid_table, valid_table_n;
    reg [MSHR_SIZE-1:0] next_table, next_table_x, next_table_n;
    reg [MSHR_SIZE-1:0] write_table;
    // AMO entries must never coalesce: each atomic needs its own
    // downstream round-trip (RVA is non-commutative). Excluding them
    // from addr_matches keeps later requests from linking onto an AMO
    // entry; the bank separately forces the AMO requester non-pending.
    // amo_mask is the per-entry AMO flag, zero when AMO_ENABLE=0 so the
    // mask folds out of addr_matches and the probe logic disappears.
    wire [MSHR_SIZE-1:0] amo_mask;
    wire [MSHR_SIZE-1:0] amo_entries;

    reg allocate_rdy, allocate_rdy_n;
    reg [MSHR_ADDR_WIDTH-1:0] allocate_id_r, allocate_id_n;

    reg dequeue_val, dequeue_val_n;
    reg [MSHR_ADDR_WIDTH-1:0] dequeue_id_r, dequeue_id_n;

    wire [MSHR_ADDR_WIDTH-1:0] prev_idx;

    wire allocate_fire = allocate_valid && allocate_ready;
    wire dequeue_fire = dequeue_valid && dequeue_ready;
    wire dequeue_park_fire = (LAZY_FETCH != 0) && dequeue_fire && dequeue_park;
    wire dequeue_free = dequeue_fire && ~dequeue_park_fire;
    wire dequeue_free_lk = dequeue_valid && dequeue_lookup && ~((LAZY_FETCH != 0) && dequeue_park);

    // Entry holds the allocate request's {line, sector}.
    // Coalescing matches on {line, sector} so same-line different-sector misses
    // get independent fills (each replay then hits its own filled sector).
    wire [MSHR_SIZE-1:0] entry_match;

    wire [MSHR_SIZE-1:0] addr_matches;
    for (genvar i = 0; i < MSHR_SIZE; ++i) begin : g_addr_matches
        // Exclude the entry being consumed this cycle: an allocate that links
        // behind a chain tail draining right now would finalize one cycle
        // after the tail is invalidated and be orphaned (nothing would wake
        // it). Excluded, the requester proceeds as a fresh hit/miss, which is
        // safe — a draining chain implies its fill has already completed.
        // The same hazard applies to an entry being released (a hit) this
        // cycle: a released head never fills, so a request that linked behind
        // it would wait forever. Exclude it too — the requester re-looks-up
        // and hits the line the releasing entry just installed.
        assign addr_matches[i] = valid_table[i] && entry_match[i] && ~amo_mask[i]
                              && ~(dequeue_free_lk && (dequeue_id == MSHR_ADDR_WIDTH'(i)))
                              && ~(finalize_lookup && finalize_is_release && (finalize_id == MSHR_ADDR_WIDTH'(i)));
    end

    // Free-slot select input, retimed off the bank replay chain. Rather than
    // deriving the next-free id from valid_table_n -- which is assembled inside
    // the multi-purpose dequeue/finalize/allocate update block, downstream of the
    // combinational dequeue_ready -- build it directly from the registered
    // occupancy plus this cycle's at-most-one-per-source slot deltas. free_set is
    // bit-identical to ~valid_table_n: a dequeue or a release frees its slot, and
    // the allocate self-set (which wins in valid_table_n) masks its slot out so
    // the next id never re-selects the slot being allocated this cycle.
    wire [MSHR_SIZE-1:0] dequeue_free_oh, finalize_free_oh, allocate_set_oh;
    for (genvar i = 0; i < MSHR_SIZE; ++i) begin : g_free_delta
        assign dequeue_free_oh[i]  = dequeue_free && (dequeue_id == MSHR_ADDR_WIDTH'(i));
        assign finalize_free_oh[i] = finalize_valid && finalize_is_release && (finalize_id == MSHR_ADDR_WIDTH'(i));
        assign allocate_set_oh[i]  = allocate_fire && (allocate_id == MSHR_ADDR_WIDTH'(i));
    end
    wire [MSHR_SIZE-1:0] free_set = (~valid_table | dequeue_free_oh | finalize_free_oh) & ~allocate_set_oh;

    VX_priority_encoder #(
        .N (MSHR_SIZE)
    ) allocate_sel (
        .data_in   (free_set),
        .index_out (allocate_id_n),
        .valid_out (allocate_rdy_n),
        `UNUSED_PIN (onehot_out)
    );

    // find matching tail-entry
    VX_priority_encoder #(
        .N (MSHR_SIZE)
    ) prev_sel (
        .data_in (addr_matches & ~next_table_x),
        .index_out (prev_idx),
        `UNUSED_PIN (valid_out),
        `UNUSED_PIN (onehot_out)
    );

    always @(*) begin
        valid_table_n = valid_table;
        next_table_x  = next_table;
        dequeue_val_n = dequeue_val;
        dequeue_id_n  = dequeue_id;

        if (fill_valid) begin
            dequeue_val_n = 1;
            dequeue_id_n = fill_id;
        end

        if (dequeue_park_fire) begin
            dequeue_val_n = 0;
        end else if (dequeue_fire) begin
            valid_table_n[dequeue_id] = 0;
            if (next_table[dequeue_id]) begin
                dequeue_id_n = next_index[dequeue_id];
            end else if (finalize_valid && finalize_is_pending && (finalize_previd == dequeue_id)) begin
                dequeue_id_n = finalize_id;
            end else begin
                dequeue_val_n = 0;
            end
        end

        if (finalize_valid) begin
            if (finalize_is_release) begin
                valid_table_n[finalize_id] = 0;
            end
            // 'finalize_is_pending' may be asserted regardless of hit/miss to reduce its
            // propagation delay; any spurious next_table_n updates are corrected at allocate_fire.
            if (finalize_is_pending) begin
                next_table_x[finalize_previd] = 1;
            end
        end

        next_table_n = next_table_x;
        if (allocate_fire) begin
            valid_table_n[allocate_id] = 1;
            next_table_n[allocate_id] = 0;
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            valid_table  <= '0;
            allocate_rdy <= 0;
            dequeue_val  <= 0;
            // Indexes the tables and the store's read port every cycle, valid or
            // not: with a non-power-of-two MSHR_SIZE a power-on value can name
            // no entry, and it holds until the first fill.
            dequeue_id_r <= '0;
        end else begin
            valid_table  <= valid_table_n;
            allocate_rdy <= allocate_rdy_n;
            dequeue_val  <= dequeue_val_n;
            dequeue_id_r <= dequeue_id_n;
        end

        if (allocate_fire) begin
            word_table[allocate_id] <= allocate_word_idx;
            write_table[allocate_id] <= allocate_rw;
        end

        if (finalize_valid && finalize_is_pending) begin
            next_index[finalize_previd] <= finalize_id;
        end

        allocate_id_r <= allocate_id_n;
        next_table    <= next_table_n;
    end

    reg [`CS_LINE_ADDR_WIDTH-1:0]      addr_table   [0:MSHR_SIZE-1];
    reg [`UP(`CS_SECTOR_SEL_BITS)-1:0] sector_table [0:MSHR_SIZE-1];

    always @(posedge clk) begin
        if (allocate_fire) begin
            addr_table[allocate_id]   <= allocate_addr;
            sector_table[allocate_id] <= allocate_sector;
        end
    end

    // The allocate match is taken a cycle early, against the core request
    // entering S0 and the table as it stands after this cycle's allocate,
    // so S0 starts it from flops: it gates the data array's write enable
    // through the order-hazard probes. A request of another kind entering
    // S0 does not allocate, so its match is never used. Nothing allocates
    // while S0 holds.
    wire alloc_self_match = (allocate_addr == allocate_addr_n) && (allocate_sector == allocate_sector_n);
    reg [MSHR_SIZE-1:0] entry_match_r;
    for (genvar i = 0; i < MSHR_SIZE; ++i) begin : g_entry_match
        wire match_n = (allocate_fire && (allocate_id == MSHR_ADDR_WIDTH'(i))) ? alloc_self_match
                     : ((addr_table[i] == allocate_addr_n) && (sector_table[i] == allocate_sector_n));
        always @(posedge clk) begin
            if (allocate_adv) begin
                entry_match_r[i] <= match_n;
            end
        end
        assign entry_match[i] = entry_match_r[i];
        `RUNTIME_ASSERT (~allocate_valid || (entry_match_r[i] == ((addr_table[i] == allocate_addr) && (sector_table[i] == allocate_sector))),
            ("%t: *** %s allocate match out of sync: id=%0d", $time, INSTANCE_ID, i))
    end

    assign fill_addr   = addr_table[fill_id];
    assign fill_sector = sector_table[fill_id];

    `RUNTIME_ASSERT(~(allocate_fire && valid_table[allocate_id_r]), ("*** %s inuse allocation: addr=0x%0h, id=%0d (#%0d)", INSTANCE_ID,
        `CS_BANK_TO_FULL_ADDR(allocate_addr, bank_id), allocate_id_r, alc_req_uuid))

    `RUNTIME_ASSERT(~(finalize_valid && ~valid_table[finalize_id]), ("*** %s invalid release: addr=0x%0h, id=%0d (#%0d)", INSTANCE_ID,
        `CS_BANK_TO_FULL_ADDR(addr_table[finalize_id], bank_id), finalize_id, fin_req_uuid))

    `RUNTIME_ASSERT(~(fill_valid && ~valid_table[fill_id]), ("*** %s invalid fill: addr=0x%0h, id=%0d", INSTANCE_ID,
        `CS_BANK_TO_FULL_ADDR(addr_table[fill_id], bank_id), fill_id))

    // A walk confined to its own live chain never lands on an entry that is
    // already invalid. next_table and next_index are cleared only at allocate,
    // so an entry that is dequeued or released keeps its successor link; a walk
    // that reaches it follows that stale link back into entries already
    // replayed and re-emits their payloads.
    `RUNTIME_ASSERT(~(dequeue_fire && ~valid_table[dequeue_id]), ("*** %s dequeue on invalid entry: id=%0d, next=%0b", INSTANCE_ID,
        dequeue_id, next_table[dequeue_id]))

`ifdef SIMULATION
    // The slot the dequeue pointer names must not be handed to another line
    // while the pointer still rests on it: a combinational `dequeue_addr` on
    // the entry at `dequeue_id_r` would retarget an in-flight replay.
    `RUNTIME_ASSERT(~(allocate_fire && dequeue_val && (allocate_id == dequeue_id)), ("*** %s allocate over live dequeue pointer: id=%0d, addr=0x%0h", INSTANCE_ID,
        allocate_id, `CS_BANK_TO_FULL_ADDR(allocate_addr, bank_id)))
`endif

    VX_dp_ram #(
        .DATAW (DATA_WIDTH),
        .SIZE  (MSHR_SIZE),
        .OUT_REG (1),
        .RDW_MODE ("W")
    ) mshr_store (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (allocate_valid),
        .wren  (1'b1),
        .waddr (allocate_id_r),
        .wdata (allocate_data),
        .raddr (dequeue_id_n),
        .rdata (dequeue_data)
    );

    if (LAZY_FETCH != 0) begin : g_refetch
        reg [MSHR_SIZE-1:0] refetch_table, retry_table;
        always @(posedge clk) begin
            if (allocate_fire) begin
                refetch_table[allocate_id] <= allocate_refetch;
                retry_table[allocate_id]   <= 1'b0;
            end
            if (dequeue_park_fire) begin
                refetch_table[dequeue_id] <= 1'b1;
                retry_table[dequeue_id]   <= dequeue_park_retry;
            end
        end
        assign fill_refetch = refetch_table[fill_id];
        assign fill_retry   = retry_table[fill_id];
        // registered with the pointer so the park decision stays off the
        // payload read
        reg dequeue_reads_r;
        always @(posedge clk) begin
            dequeue_reads_r <= ~write_table[dequeue_id_n] || amo_entries[dequeue_id_n];
        end
        assign dequeue_reads = dequeue_reads_r;
    end else begin : g_no_refetch
        assign fill_refetch  = 1'b0;
        assign fill_retry    = 1'b0;
        assign dequeue_reads = 1'b0;
        `UNUSED_VAR ({allocate_refetch, dequeue_park, dequeue_park_retry, dequeue_park_fire, amo_entries})
    end

    if (AMO_ENABLE != 0) begin : g_amo
        reg [MSHR_SIZE-1:0] amo_table;
        // An entry only participates in the pending-AMO probe once it has
        // persisted as a miss: transient hit-path pre-allocations (S0 to
        // finalize) are ordered by the bank's commit path, and probing them
        // would serialize hit AMOs at the input (starving LR/SC forward
        // progress under contention).
        reg [MSHR_SIZE-1:0] persisted_table;
        always @(posedge clk) begin
            if (reset) begin
                amo_table <= '0;
            end else if (allocate_fire) begin
                amo_table[allocate_id] <= allocate_is_amo;
            end
        end
        always @(posedge clk) begin
            if (reset) begin
                persisted_table <= '0;
            end else begin
                if (allocate_fire) begin
                    persisted_table[allocate_id] <= 1'b0;
                end
                if (finalize_valid && ~finalize_is_release) begin
                    persisted_table[finalize_id] <= 1'b1;
                end
            end
        end
        // Never-coalesce applies only to passthrough entries (non-LLC): each
        // atomic needs its own downstream round-trip. At the LLC, AMOs chain
        // in arrival order like any request; the probe outputs alone provide
        // the same-line ordering guard.
        assign amo_mask = (AMO_PASSTHRU != 0) ? amo_table : '0;
        assign amo_entries = amo_table;
        // At the LLC no request links behind a pending AMO: the bank defers
        // every request to a line while an AMO to it waits here.
        `RUNTIME_ASSERT (~((AMO_PASSTHRU == 0) && finalize_valid && ~finalize_is_release && finalize_is_pending
                        && valid_table[finalize_previd] && persisted_table[finalize_previd] && amo_table[finalize_previd]),
            ("%t: *** %s request linked behind a pending AMO: id=%0d", $time, INSTANCE_ID, finalize_previd))

        wire [MSHR_SIZE-1:0] probe_ld, probe_amo;
        for (genvar i = 0; i < MSHR_SIZE; ++i) begin : g_probe_matches
            wire addr_match = valid_table[i] && persisted_table[i] && (addr_table[i] == probe_addr);
            assign probe_ld[i]  = addr_match && ~amo_table[i];
            assign probe_amo[i] = addr_match && amo_table[i];
        end
        // Balanced OR-tree (depth ceil(log2(MSHR_SIZE))) keeps the associative
        // probe result off the serial LUT chain Vivado infers for a wide `|`.
        VX_reduce_tree #(
            .IN_W  (1),
            .OUT_W (1),
            .N     (MSHR_SIZE),
            .OP    ("|")
        ) probe_ld_reduce (
            .data_in  (probe_ld),
            .data_out (probe_pending_ld)
        );
        VX_reduce_tree #(
            .IN_W  (1),
            .OUT_W (1),
            .N     (MSHR_SIZE),
            .OP    ("|")
        ) probe_amo_reduce (
            .data_in  (probe_amo),
            .data_out (probe_pending_amo)
        );

        assign probe_any_ld  = |(valid_table & persisted_table & ~amo_table);
        assign probe_any_amo = |(valid_table & persisted_table &  amo_table);
        assign persist_ld  = finalize_valid && ~finalize_is_release && ~amo_table[finalize_id];
        assign persist_amo = finalize_valid && ~finalize_is_release &&  amo_table[finalize_id];
    end else begin : g_no_amo
        assign amo_mask = '0;
        assign amo_entries = '0;
        assign probe_pending_ld  = 1'b0;
        assign probe_pending_amo = 1'b0;
        assign {probe_any_ld, probe_any_amo, persist_ld, persist_amo} = '0;
        `UNUSED_PARAM (AMO_PASSTHRU)
        `UNUSED_VAR ({allocate_is_amo, probe_addr})
    end

    assign allocate_ready = allocate_rdy;
    assign allocate_id = allocate_id_r;
    assign allocate_previd = prev_idx;

    // The probes below exclude the entries a replay (or, for the order-hazard
    // probes, the forward port) and a release free this cycle, but the dequeue
    // and the release resolve late (they wait on the bank's input arbitration)
    // and the probes' results gate the bank's data array. Each reduction is
    // therefore formed from early terms, without those entries and with each
    // alone, and the late frees select at the end. The frees are taken as the
    // lookups see them (dequeue_lookup, dequeue_fwd_lookup, finalize_lookup:
    // the bank's stall left out), since a stall also holds S0.
    wire [MSHR_SIZE-1:0] probe_base;
    wire [MSHR_SIZE-1:0] dequeue_oh;
    wire [MSHR_SIZE-1:0] finalize_oh;
    for (genvar i = 0; i < MSHR_SIZE; ++i) begin : g_probe_base
        assign probe_base[i]  = valid_table[i] && entry_match[i] && ~amo_mask[i];
        assign dequeue_oh[i]  = (dequeue_id == MSHR_ADDR_WIDTH'(i));
        assign finalize_oh[i] = (finalize_id == MSHR_ADDR_WIDTH'(i));
    end
    wire fin_free   = finalize_lookup && finalize_is_release;
    wire deq_is_fin = (dequeue_id == finalize_id);
    wire fwd_free_lk = dequeue_valid && dequeue_fwd_lookup && ~((LAZY_FETCH != 0) && dequeue_park);
    wire [MSHR_SIZE-1:0] probe_rest = probe_base & ~dequeue_oh & ~finalize_oh;
    wire [MSHR_SIZE-1:0] probe_deq  = probe_base &  dequeue_oh & ~finalize_oh;
    wire [MSHR_SIZE-1:0] probe_fin  = probe_base &  finalize_oh;
    `define MSHR_PROBE(mask, dfree) ((| (probe_rest & (mask))) \
                                  || ((| (probe_deq & (mask))) && ~(dfree)) \
                                  || ((| (probe_fin & (mask))) && ~fin_free && ~(deq_is_fin && (dfree))))

    // Any undrained entry of the line is pending, writes included. On a
    // write-through cache a write entry only lives behind a read root, so once
    // the root has replayed the writes still waiting are a chain mid-drain: a
    // same-word access must link behind them, not overtake them through the
    // array. (= |addr_matches)
    assign allocate_pending = `MSHR_PROBE({MSHR_SIZE{1'b1}}, dequeue_free_lk);

    // Word-granular order-hazard probes. A chained entry only constrains a
    // requester that touches the SAME word: the entry's replay reads or
    // writes exactly its own word, so disjoint-word hits under a draining
    // chain are hazard-free and keep the fast release path.
    wire [MSHR_SIZE-1:0] word_matches;
    for (genvar i = 0; i < MSHR_SIZE; ++i) begin : g_word_matches
        assign word_matches[i] = (word_table[i] == allocate_word_idx);
    end
    // These probes gate the data array's write enable at S0, so they leave the
    // replay dequeue out of their exclusion: a replay that could change them (a
    // same-word entry, with a write on either side, against an allocating core
    // request) is held that cycle by the bank's link hold, so the exclusion
    // never alters them, and dropping it takes the S0 address compare behind
    // that hold out of the write-enable cone. The forward port is not held, so
    // its dequeue stays excluded, as does a release (MSHR_PROBE above).
    // The probed word's chain holds a WRITE that has not reached the data array
    // yet. A same-word hit completing ahead of it would read pre-store data (or
    // a write-hit would be overwritten by the older store's replay), inverting
    // arrival order — the bank demotes such a hit to a chained miss.
    assign allocate_pending_wr  = `MSHR_PROBE(write_table & word_matches, fwd_free_lk);
    // Any undrained same-word entry: an incoming WRITE hit must not land ahead
    // of an older chained read of the same word.
    assign allocate_pending_ovl = `MSHR_PROBE(word_matches, fwd_free_lk);
    `undef MSHR_PROBE
    // the order hazard the bank derives from the two probes is the one the full
    // exclusion gives
    `RUNTIME_ASSERT (~allocate_valid
                  || ((allocate_pending_wr || (allocate_rw && allocate_pending_ovl))
                   == (allocate_pending && (|(addr_matches & write_table & word_matches)
                                        || (allocate_rw && |(addr_matches & word_matches))))),
        ("%t: *** %s order-hazard probe diverged from the full exclusion", $time, INSTANCE_ID))

    assign dequeue_valid = dequeue_val && ~((LAZY_FETCH != 0) && dequeue_block);
    // Coalescing keys on the line, so every entry a chain walks (the fill's
    // root, its next_index successors, a late joiner spliced in) holds the
    // fill's line: the address is captured once, at the fill, and the late
    // dequeue pointer stays off it. Being a register, it also cannot follow a
    // slot that is freed and reallocated while the pointer still names it,
    // which would retarget an in-flight replay onto the new occupant's line.
    // Withholding that slot from the free set instead deadlocks: the pointer
    // can park on a blocked replay, and if that slot is the last free one the
    // core stalls and the replay never drains.
    // The pointer's next write flag, as the update above chooses the pointer:
    // a fill opens a chain, a dequeue walks to the chained successor or to a
    // late joiner spliced this cycle. The dequeue handshake and the fill grant
    // arrive late, so every candidate's flag is looked up and the same choice
    // selects among them, instead of the late pointer indexing write_table.
    wire deq_to_next = ~dequeue_park_fire && dequeue_fire && next_table[dequeue_id];
    wire deq_to_fin  = ~dequeue_park_fire && dequeue_fire && ~next_table[dequeue_id]
                    && finalize_valid && finalize_is_pending && (finalize_previd == dequeue_id);
    wire deq_rw_fill = write_table[fill_id];
    wire deq_rw_cur  = write_table[dequeue_id];
    wire deq_rw_base = fill_valid ? deq_rw_fill : deq_rw_cur;
    wire dequeue_rw_n = deq_to_next ? write_table[next_index[dequeue_id]] : (deq_to_fin ? write_table[finalize_id] : deq_rw_base);
    `RUNTIME_ASSERT(dequeue_rw_n == write_table[dequeue_id_n], ("%t: *** %s dequeue candidate select out of sync: id=%0d", $time, INSTANCE_ID, dequeue_id_n))

    reg [`CS_LINE_ADDR_WIDTH-1:0] dequeue_addr_r;
    reg dequeue_rw_r;
    always @(posedge clk) begin
        if (fill_valid) begin
            dequeue_addr_r <= fill_addr;
        end
        dequeue_rw_r <= dequeue_rw_n;
    end
    `RUNTIME_ASSERT(~(dequeue_val && ~fill_valid && (addr_table[dequeue_id] != dequeue_addr_r)), ("*** %s chain entry on foreign line: dequeue_id=%0d, entry=0x%0h, chain=0x%0h", INSTANCE_ID,
        dequeue_id, `CS_BANK_TO_FULL_ADDR(addr_table[dequeue_id], bank_id), `CS_BANK_TO_FULL_ADDR(dequeue_addr_r, bank_id)))

    assign dequeue_addr  = dequeue_addr_r;
    assign dequeue_rw    = dequeue_rw_r;
    assign dequeue_id    = dequeue_id_r;

`ifdef DBG_TRACE_CACHE
    reg show_table;
    always @(posedge clk) begin
        if (reset) begin
            show_table <= 0;
        end else begin
            show_table <= allocate_fire || finalize_valid || fill_valid || dequeue_fire;
        end
        if (allocate_fire) begin
            `TRACE(3, ("%t: %s allocate: addr=0x%0h, id=%0d, pending=%b, prev=%0d (#%0d)\n", $time, INSTANCE_ID,
                `CS_BANK_TO_FULL_ADDR(allocate_addr, bank_id), allocate_id, allocate_pending, prev_idx, alc_req_uuid))
        end
        if (finalize_valid && finalize_is_release) begin
            `TRACE(3, ("%t: %s release: id=%0d (#%0d)\n", $time, INSTANCE_ID, finalize_id, fin_req_uuid))
        end
        if (finalize_valid && finalize_is_pending) begin
            `TRACE(3, ("%t: %s finalize: id=%0d (#%0d)\n", $time, INSTANCE_ID, finalize_id, fin_req_uuid))
        end
        if (fill_valid) begin
            `TRACE(3, ("%t: %s fill: addr=0x%0h, id=%0d\n", $time, INSTANCE_ID,
                `CS_BANK_TO_FULL_ADDR(fill_addr, bank_id), fill_id))
        end
        if (dequeue_fire) begin
            `TRACE(3, ("%t: %s dequeue: addr=0x%0h, id=%0d (#%0d)\n", $time, INSTANCE_ID,
                `CS_BANK_TO_FULL_ADDR(dequeue_addr, bank_id), dequeue_id_r, deq_req_uuid))
        end
        if (show_table) begin
            `TRACE(3, ("%t: %s table: ", $time, INSTANCE_ID))
            for (integer i = 0; i < MSHR_SIZE; ++i) begin
                if (valid_table[i]) begin
                    `TRACE(3, (" %0d=0x%0h", i, `CS_BANK_TO_FULL_ADDR(addr_table[i], bank_id)))
                    if (write_table[i]) begin
                        `TRACE(3, ("(w)"))
                    end else begin
                        `TRACE(3, ("(r)"))
                    end
                    if (next_table[i])  begin
                        `TRACE(3, ("->%0d", next_index[i]))
                    end
                end
            end
            `TRACE(3, ("\n"))
        end
    end
`endif

    // No entry held. Reported straight off the valid mask so a consumer that
    // needs the truth -- the flush sweep, which must not start while an entry is
    // outstanding and must not be blocked forever when none is -- does not have
    // to trust a separately-maintained count.
    assign empty = ~(| valid_table);

endmodule
