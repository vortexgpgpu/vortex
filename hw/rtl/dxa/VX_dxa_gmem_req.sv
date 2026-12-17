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

// DXA GMEM Request Issuer & In-Flight Tracker.
//
// Manages a slot-table-indexed pool of MAX_OUTSTANDING in-flight tags. On
// each accept, allocates a free slot and writes per-tag metadata. GMEM
// responses (out-of-order from the L1) are streamed directly to smem_wr
// via the `sw_*` channel — no rsp_buf BRAM. OOB entries skip the bus and
// are presented to smem_wr via an oob_pending[] bitvector.
//
// Tag reuse is per-slot via a busy[] bitvector and outstanding counter;
// release order is independent of issue order (OOO drain in smem_wr).
//
// With CTXS = 2 each tag also records its transfer context, and each context
// counts its lines in flight; a context's last write is the one that leaves
// it none once its last line is issued (ctx_last).
//
// TAGLESS: a dense copy's line (addr_gen's ag_dense) takes no table entry.
// Its read is tagged {context, line index}, and its response rebuilds the
// line's metadata from the context's base: LMEM address = base + 64 x index,
// a whole line, in bounds. MAX_OUTSTANDING is then a counter of the lines in
// flight. An out-of-bounds dense line waits in a 2-entry queue of {context,
// index} for its turn into smem_wr. Other copies' lines take one of
// DXA_TL_TABLE entries, tagged {context, entry}; a context's lines are all of
// one kind, which its dense flag records. The index wraps every
// 2^DXA_TL_IDX_W lines: the line after the wrap waits until its context has
// no line in flight, and the base moves on.
//
// LANES = 2 (needs TAGLESS): two 64-byte channels. A dense line whose next
// line is its 128-byte LMEM row's other half (ag_mate_next) issues with it
// in one cycle; the row's two reads go out back to back on one channel's
// port, and the rows alternate between the channels. Each channel presents
// its own responses, and smem_wr writes two lines a cycle as half-row
// writes, of any contexts (two releases). Other lines issue one a cycle.

`include "VX_define.vh"

module VX_dxa_gmem_req import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter MAX_OUTSTANDING = 8,
    parameter GMEM_ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(`VX_CFG_L2_WORD_SIZE),
    parameter GMEM_TAG_WIDTH  = SOCKET_MEM_TAG_WIDTH,
    parameter CL_OFF_BITS     = `CLOG2(`VX_CFG_L2_WORD_SIZE),
    parameter SMEM_ADDR_W     = DXA_SMEM_ADDR_W,
    parameter CTXS            = 1,
    parameter LANES           = 1,
    parameter TAGLESS         = 0,
    localparam NUM_TAGS       = TAGLESS ? DXA_TL_TABLE : MAX_OUTSTANDING,
    localparam TAG_W          = `CLOG2(NUM_TAGS),
    localparam SEQ_W          = `CLOG2(MAX_OUTSTANDING + 1),
    localparam GMEM_BYTES     = 2**CL_OFF_BITS,
    localparam GMEM_DATAW     = GMEM_BYTES * 8
) (
    input  wire                        clk,
    input  wire                        reset,
    input  wire                        transfer_active,
    input  wire                        transfer_start,

    // UUID for GMEM request tagging.
    input  wire [UUID_WIDTH-1:0]       active_uuid,

    // From addr_gen (valid/ready).
    input  wire                        ag_valid,
    output wire                        ag_ready,
    input  wire [GMEM_ADDR_WIDTH-1:0]  ag_cl_addr,
    input  wire [SMEM_ADDR_W-1:0]      ag_smem_byte_addr,
    input  wire [CL_OFF_BITS-1:0]      ag_byte_offset,
    input  wire [CL_OFF_BITS:0]        ag_valid_length,
    input  wire                        ag_oob,
    input  wire                        ag_last,
    input  wire                        ag_dense,    // TAGLESS: the line's copy is dense
    input  wire [15:0]                 ag_k_row,    // tiled scatter: K-row of this CL
    input  wire [15:0]                 ag_n_base,   // tiled scatter: N index of CL element 0
    input  wire [`LOG2UP(CTXS)-1:0]    ag_ctx,      // transfer context of the line
    // LANES = 2: the next line is this line's LMEM row's other half, and the
    // ag1_* line; ag_ready2 takes it beside this one.
    input  wire                        ag_mate_next,
    output wire                        ag_ready2,
    input  wire [GMEM_ADDR_WIDTH-1:0]  ag1_cl_addr,
    input  wire                        ag1_last,

    // GMEM bus interface (reads only), one per channel.
    VX_mem_bus_if.master               gmem_bus_if [LANES],

    // Direct drain channel to smem_wr, one per channel.
    output wire [LANES-1:0]            sw_valid,
    input  wire [LANES-1:0]            sw_ready,
    output wire [LANES-1:0][TAG_W-1:0] sw_tag,
    output wire [LANES-1:0][GMEM_DATAW-1:0] sw_data,
    output wire [LANES-1:0][SMEM_ADDR_W-1:0] sw_smem_byte_addr,
    output wire [LANES-1:0][CL_OFF_BITS-1:0] sw_byte_offset,
    output wire [LANES-1:0][CL_OFF_BITS:0] sw_valid_length,
    output wire [LANES-1:0]            sw_oob,
    output wire [LANES-1:0]            sw_last,
    output wire [LANES-1:0][15:0]      sw_k_row,
    output wire [LANES-1:0][15:0]      sw_n_base,
    output wire [LANES-1:0][`LOG2UP(CTXS)-1:0] sw_ctx,
    output wire [SEQ_W-1:0]            sw_outstanding,  // # lines in flight (incl. presented-to-smem_wr).
    // Per context: every line is issued and one (ctx_last2, LANES = 2: two)
    // left in flight.
    output wire [CTXS-1:0]             ctx_last,
    output wire [CTXS-1:0]             ctx_last2,

    // Resource release (from smem_wr) — per-tag, OOO; LANES = 2: release2
    // is a second line, of any context, beside the first.
    input  wire                        release_en,
    input  wire [TAG_W-1:0]            release_tag,
    input  wire [`LOG2UP(CTXS)-1:0]    release_ctx,
    input  wire                        release2_en,
    input  wire [TAG_W-1:0]            release2_tag,
    input  wire [`LOG2UP(CTXS)-1:0]    release2_ctx,

    // Progress events.
    output wire                        gmem_req_fire,
    output wire                        gmem_req_fire1,   // a second read, beside the first
    output wire                        stall_no_slot

`ifdef PERF_ENABLE
    ,
    output wire [31:0]                 perf_gmem_reqs,
    output wire [31:0]                 perf_gmem_span_cycles
`endif
);
    localparam GMEM_TAG_VALUEW = GMEM_TAG_WIDTH - UUID_WIDTH;
    localparam CTX_W           = `LOG2UP(CTXS);
    // TAGLESS read tag: {context (none with one), line index or table entry}
    localparam TL_CTX_TW       = (CTXS > 1) ? CTX_W : 0;
    localparam BUS_TAG_W       = TAGLESS ? (TL_CTX_TW + DXA_TL_IDX_W) : TAG_W;

    `STATIC_ASSERT(GMEM_TAG_VALUEW >= BUS_TAG_W, ("gmem tag too narrow for slot encoding (TAGLESS: {context, line index})"))
    `STATIC_ASSERT(~TAGLESS || (DXA_TL_IDX_W >= TAG_W), ("TAGLESS line index narrower than a table entry"))
    `STATIC_ASSERT(~TAGLESS || ((NUM_TAGS >= 2) && `IS_POW2(NUM_TAGS)), ("DXA_TL_TABLE must be a power of two of at least 2"))
    `STATIC_ASSERT((LANES == 1) || (LANES == 2), ("invalid parameter"))
    `STATIC_ASSERT((LANES == 1) || (TAGLESS && (CTXS > 1)), ("two channels need TAGLESS and two contexts"))

    // Pre-register buses: the combinational request datapath drives these,
    // then a register slice per lane flops it out onto gmem_bus_if so this
    // module presents a clean registered producer boundary (terminates the
    // addr-gen cone here).
    VX_mem_bus_if #(
        .DATA_SIZE (GMEM_BYTES),
        .TAG_WIDTH (GMEM_TAG_WIDTH)
    ) mem_bus_w [LANES] ();

    // ════════════════════════════════════════════════════════════════════
    // Slot table: per-tag metadata.
    // ════════════════════════════════════════════════════════════════════
    typedef struct packed {
        logic [SMEM_ADDR_W-1:0]   smem_lo;
        logic [CL_OFF_BITS-1:0]   byte_offset;
        logic [CL_OFF_BITS:0]     valid_length;
        logic                     oob;
        logic                     last;
    } tag_slot_t;
    typedef struct packed {
        logic [15:0]              k_row;     // tiled scatter
        logic [15:0]              n_base;    // tiled scatter
    } ent_slot_t;

    tag_slot_t slot_table_r [NUM_TAGS];
    ent_slot_t ent_table_r [NUM_TAGS];
    // per entry, only in the builds that read it: the transfer context (CTXS > 1, g_ctx_tab)

    // ════════════════════════════════════════════════════════════════════
    // Per-tag occupancy bookkeeping.
    //   busy[T]         : slot is currently in flight (issued, not released).
    //   oob_pending[T]  : OOB slot that hasn't been presented to smem_wr yet.
    //   outstanding_count_r : # of lines in flight.
    // ════════════════════════════════════════════════════════════════════
    reg [NUM_TAGS-1:0] busy_r;
    reg [NUM_TAGS-1:0] oob_pending_r;
    reg [SEQ_W-1:0]    outstanding_count_r;

    // Free-entry picker: priority-encode the entries with no tag busy.
    wire [NUM_TAGS-1:0] ent_free = ~busy_r;
    wire [TAG_W-1:0] free_ent;
    wire             have_free_ent;
    VX_priority_encoder #(
        .N (NUM_TAGS)
    ) free_pe (
        .data_in   (ent_free),
        .index_out (free_ent),
        .valid_out (have_free_ent),
        `UNUSED_PIN (onehot_out)
    );

    // OOB-tag picker: priority-encode oob_pending_r.
    wire [TAG_W-1:0] oob_tag;
    wire             have_oob;
    VX_priority_encoder #(
        .N (NUM_TAGS)
    ) oob_pe (
        .data_in   (oob_pending_r),
        .index_out (oob_tag),
        .valid_out (have_oob),
        `UNUSED_PIN (onehot_out)
    );

    // ════════════════════════════════════════════════════════════════════
    // Issue logic
    // ════════════════════════════════════════════════════════════════════
    // TAGLESS: a dense copy's line takes a count instead of an entry (tl_ok:
    // the count has room, the index wrap allows it, an out-of-bounds line has
    // queue room); every line takes a count (tl_cnt_ok). A row pair needs
    // room for two and an index below the wrap (tl_pair_ok).
    wire tl_dense    = TAGLESS && ag_dense;
    wire tab_line    = ~tl_dense;
    wire tl_cnt_ok;
    wire tl_ok;
    wire tl_pair_ok;
    wire tl_oobq_valid;
    wire [LANES-1:0] tl_pd;   // the line presented is a dense copy's
    wire tl_rel_tab;          // the released line holds a table entry
    wire tl_rel_tab2;         // ... and the second released line
    wire agu_idle;            // the address generator's context has no line in flight
    wire [BUS_TAG_W-1:0] bus_tag;
    wire [BUS_TAG_W-1:0] bus_tag1;

    wire can_alloc   = tl_dense ? tl_ok : (have_free_ent && tl_cnt_ok);
    wire [TAG_W-1:0] alloc_tag = free_ent;

    // The row's second line issues beside the first in one cycle. The two
    // reads enter one channel's request buffer together, so neither waits on
    // the other's ready (one ready, registered).
    wire lane1_pair  = (LANES == 2) && tl_dense && ag_mate_next && ~ag_oob && tl_pair_ok;
    wire issue_base  = ag_valid && can_alloc;
    wire req_buf_valid = issue_base && ~ag_oob;
    wire req_buf_ready;
    wire accept;
    if (LANES == 1) begin : g_acc1
        // the same function as below, in the one-lane form, which maps two levels shallower into the AGU
        assign accept = (ag_valid && ~ag_oob && can_alloc && req_buf_ready) || (ag_valid && ag_oob && can_alloc);
    end else begin : g_acc2
        assign accept = issue_base && (ag_oob || req_buf_ready);
    end
    wire accept1     = accept && lane1_pair;
    wire normal_fire = accept && ~ag_oob;
    wire oob_fire    = accept &&  ag_oob;
    if (LANES == 1) begin : g_lane1_none
        `UNUSED_VAR ({ag_mate_next, ag1_cl_addr, ag1_last})
    end

    assign ag_ready       = accept;
    assign ag_ready2      = accept1;
    assign gmem_req_fire  = normal_fire;
    assign gmem_req_fire1 = accept1;
    assign stall_no_slot  = ag_valid && ~ag_oob && ~can_alloc;

    if (CTXS > 1) begin : g_ctx_tab
        reg [CTX_W-1:0] ctx_r [NUM_TAGS];
        always @(posedge clk) begin
            if (accept && tab_line) begin
                ctx_r[alloc_tag] <= ag_ctx;
            end
        end
    end

    // ════════════════════════════════════════════════════════════════════
    // Direct-drain channel arbitration, per channel.
    // Prefer real GMEM responses (so the bus never stalls when smem_wr is
    // ready). One OOB-synthetic CL fills a channel with no bus rsp (channel 0
    // first; a queued dense line only channel 0).
    // ════════════════════════════════════════════════════════════════════
    wire [LANES-1:0] lane_oob;
    wire [LANES-1:0][TAG_W-1:0] present_tag;
    // TAGLESS: a dense line's rebuilt LMEM address, last flag and context
    wire [LANES-1:0][SMEM_ADDR_W-1:0] tl_addr;
    wire [LANES-1:0] tl_last;
    wire [LANES-1:0][CTX_W-1:0] tl_ctx;
    for (genvar l = 0; l < LANES; ++l) begin : g_present
        wire bus_rsp_present = mem_bus_w[l].rsp_valid;
        wire [TAG_W-1:0] bus_rsp_tag = TAG_W'(mem_bus_w[l].rsp_data.tag.value);
        if (l == 0) begin : g_l0
            assign lane_oob[l] = ~bus_rsp_present && (have_oob || tl_oobq_valid);
        end else begin : g_l1
            // a table line not taken by channel 0
            assign lane_oob[l] = ~bus_rsp_present && have_oob && ~(lane_oob[0] && ~tl_oobq_valid);
        end
        assign present_tag[l] = bus_rsp_present ? bus_rsp_tag : oob_tag;

        tag_slot_t pt;
        ent_slot_t pe;
        assign pt = slot_table_r[present_tag[l]];
        assign pe = ent_table_r[present_tag[l]];

        assign sw_valid[l]          = bus_rsp_present || lane_oob[l];
        assign sw_tag[l]            = present_tag[l];
        assign sw_data[l]           = mem_bus_w[l].rsp_data.data;  // don't-care when sw_oob.
        // a dense line is whole, at its rebuilt address, and in bounds unless queued
        assign sw_smem_byte_addr[l] = tl_pd[l] ? tl_addr[l] : pt.smem_lo;
        assign sw_byte_offset[l]    = tl_pd[l] ? '0 : pt.byte_offset;
        assign sw_valid_length[l]   = tl_pd[l] ? (CL_OFF_BITS+1)'(GMEM_BYTES) : pt.valid_length;
        assign sw_oob[l]            = tl_pd[l] ? ~bus_rsp_present : pt.oob;
        assign sw_last[l]           = tl_pd[l] ? tl_last[l] : pt.last;
        assign sw_k_row[l]          = tl_pd[l] ? '0 : pe.k_row;
        assign sw_n_base[l]         = tl_pd[l] ? '0 : pe.n_base;
        if (CTXS > 1) begin : g_ctx
            assign sw_ctx[l] = tl_pd[l] ? tl_ctx[l] : g_ctx_tab.ctx_r[present_tag[l]];
        end else begin : g_no_ctx
            assign sw_ctx[l] = '0;
            `UNUSED_VAR (tl_ctx[l])
        end

        // The bus is accepted by smem_wr (via sw_ready) only when we present
        // a real rsp; OOB presentations don't touch the bus port.
        assign mem_bus_w[l].rsp_ready = sw_ready[l] && bus_rsp_present;
    end
    assign sw_outstanding = outstanding_count_r;

    // ════════════════════════════════════════════════════════════════════
    // TAGLESS: per context, the dense flag and the LMEM line of index 0; the
    // address generator's next line index; the out-of-bounds dense queue.
    // ════════════════════════════════════════════════════════════════════
    // lines taken this cycle (a pair implies its first line): no adder on the accept
    wire [1:0] n_alloc = {accept1, accept && ~accept1};
    if (TAGLESS) begin : g_tl
        localparam LINE_W  = SMEM_ADDR_W - CL_OFF_BITS;
        localparam NCTX    = 1 << CTX_W;
        localparam IDX_W   = DXA_TL_IDX_W;
        reg [NCTX-1:0]    dense_r;
        reg [LINE_W-1:0]  base_r [NCTX];
        reg [IDX_W-1:0]   idx_r;    // the index the next accepted line takes
        reg               first_r;  // ... and it is its copy's first
        wire              ep_wrap;  // ... and it starts a new index wrap
        // the index after this cycle's lines, with its wrap carry: both sums
        // come from the register, the accept only selects
        wire [IDX_W:0]    idx_p1   = (IDX_W+1)'(idx_r) + (IDX_W+1)'(1);
        wire [IDX_W:0]    idx_p2   = (IDX_W+1)'(idx_r) + (IDX_W+1)'(2);
        wire [IDX_W:0]    idx_next = accept1 ? idx_p2 : idx_p1;

        always @(posedge clk) begin
            if (reset) begin
                dense_r <= '0;
                idx_r   <= '0;
                first_r <= 1'b0;
            end else if (transfer_start) begin
                idx_r   <= '0;
                first_r <= 1'b1;
            end else if (accept) begin
                idx_r   <= idx_next[IDX_W-1:0];
                first_r <= 1'b0;
                if (first_r) begin
                    dense_r[ag_ctx] <= ag_dense;
                end
            end
        end
        always @(posedge clk) begin
            if (accept && first_r) begin
                base_r[ag_ctx] <= ag_smem_byte_addr[SMEM_ADDR_W-1:CL_OFF_BITS];
            end else if (accept && ep_wrap) begin
                base_r[ag_ctx] <= base_r[ag_ctx] + LINE_W'(1 << IDX_W);
            end
        end
        `RUNTIME_ASSERT(~(transfer_start && accept), ("%t: *** DXA gmem_req: a line accepted at a transfer start", $time))

        // The index wraps: the line after a wrap waits until its context has
        // no line in flight (released by smem_wr's writes, which never wait on
        // the address generator), then the base moves on.
        reg wait_r;
        always @(posedge clk) begin
            if (reset || transfer_start) begin
                wait_r <= 1'b0;
            end else if (accept) begin
                wait_r <= ag_dense && idx_next[IDX_W];
            end
        end
        assign ep_wrap = wait_r;
        wire   ep_ok   = ~wait_r || agu_idle;

        // Out-of-bounds dense lines wait for a cycle with no response.
        localparam OQ_W = CTX_W + IDX_W;
        wire oq_empty, oq_full;
        wire [OQ_W-1:0] oq_dout;
        wire oq_push = oob_fire && ag_dense;
        wire oq_pop  = lane_oob[0] && sw_ready[0] && ~oq_empty;
        // a registered head (same timing) keeps the RAM read off the response path
        VX_fifo_queue #(
            .DATAW   (OQ_W),
            .DEPTH   (2),
            .OUT_REG (1)
        ) oob_q (
            .clk       (clk),
            .reset     (reset),
            .push      (oq_push),
            .pop       (oq_pop),
            .data_in   ({ag_ctx, idx_r}),
            .data_out  (oq_dout),
            .empty     (oq_empty),
            `UNUSED_PIN (alm_empty),
            .full      (oq_full),
            `UNUSED_PIN (alm_full),
            `UNUSED_PIN (size)
        );
        assign tl_oobq_valid = ~oq_empty;

        // MAX_OUTSTANDING is a power of two: room for one line below it, for
        // two below MAX_OUTSTANDING - 1
        assign tl_cnt_ok  = ~outstanding_count_r[SEQ_W-1];
        assign tl_ok      = tl_cnt_ok && ep_ok && (~ag_oob || ~oq_full);
        assign tl_pair_ok = ~outstanding_count_r[SEQ_W-1] && ~(&outstanding_count_r[SEQ_W-2:0])
                         && (idx_r != '1);

        // read tags {context, line index or table entry}; the pair's second
        // line takes the next index
        wire [IDX_W-1:0] pay  = tl_dense ? idx_r : IDX_W'(free_ent);
        wire [IDX_W-1:0] pay1 = idx_r + IDX_W'(1);
        if (CTXS > 1) begin : g_tag_ctx
            assign bus_tag  = {ag_ctx, pay};
            assign bus_tag1 = {ag_ctx, pay1};
        end else begin : g_tag_one
            assign bus_tag  = pay;
            assign bus_tag1 = pay1;
        end

        // Per channel, the presented line: a response, else (channel 0) a
        // queued dense line.
        wire [CTX_W-1:0] oq_ctx;
        wire [IDX_W-1:0] oq_idx;
        assign {oq_ctx, oq_idx} = oq_dout;
        wire [LANES-1:0][IDX_W-1:0] d_idx;
        for (genvar l = 0; l < LANES; ++l) begin : g_rsp
            wire             bus_rsp = mem_bus_w[l].rsp_valid;
            wire [IDX_W-1:0] rsp_idx = mem_bus_w[l].rsp_data.tag.value[IDX_W-1:0];
            wire [CTX_W-1:0] rsp_ctx;
            if (CTXS > 1) begin : g_rsp_ctx
                assign rsp_ctx = mem_bus_w[l].rsp_data.tag.value[BUS_TAG_W-1:IDX_W];
            end else begin : g_rsp_one
                assign rsp_ctx = '0;
            end
            wire [CTX_W-1:0] d_ctx;
            if (l == 0) begin : g_q
                assign d_ctx    = bus_rsp ? rsp_ctx : oq_ctx;
                assign d_idx[l] = bus_rsp ? rsp_idx : oq_idx;
                assign tl_pd[l] = bus_rsp ? dense_r[rsp_ctx] : ~oq_empty;
            end else begin : g_nq
                assign d_ctx    = rsp_ctx;
                assign d_idx[l] = rsp_idx;
                assign tl_pd[l] = bus_rsp && dense_r[rsp_ctx];
            end
            wire [LINE_W-1:0] d_line = base_r[d_ctx] + LINE_W'(d_idx[l]);
            assign tl_ctx[l]  = d_ctx;
            assign tl_addr[l] = {d_line, CL_OFF_BITS'(0)};
        end

        // One context (one channel): the line the address generator flagged last.
        if (CTXS == 1) begin : g_last
            reg [IDX_W-1:0] last_idx_r;
            reg             last_set_r;
            always @(posedge clk) begin
                if (reset || transfer_start) begin
                    last_set_r <= 1'b0;
                end else if (accept && ag_last) begin
                    last_set_r <= 1'b1;
                end
                if (accept && ag_last) begin
                    last_idx_r <= idx_r;
                end
            end
            assign tl_last = last_set_r && (d_idx[0] == last_idx_r);
        end else begin : g_no_last
            assign tl_last = '0;
            `UNUSED_VAR (d_idx)
        end

        assign tl_rel_tab  = ~dense_r[release_ctx];
        assign tl_rel_tab2 = ~dense_r[release2_ctx];
    end else begin : g_no_tl
        assign tl_cnt_ok     = 1'b1;
        assign tl_ok         = 1'b0;
        assign tl_pair_ok    = 1'b0;
        assign tl_oobq_valid = 1'b0;
        assign tl_pd         = '0;
        assign tl_rel_tab    = 1'b1;
        assign tl_rel_tab2   = 1'b1;
        assign bus_tag       = alloc_tag;
        assign bus_tag1      = '0;
        assign tl_addr       = '0;
        assign tl_last       = '0;
        assign tl_ctx        = '0;
        `UNUSED_VAR (ag_dense)
        `UNUSED_VAR (agu_idle)
        `UNUSED_VAR (tl_dense)
        `UNUSED_VAR (tl_pair_ok)
    end

    // ════════════════════════════════════════════════════════════════════
    // GMEM bus wiring (read-only requests)
    // ════════════════════════════════════════════════════════════════════
    for (genvar l = 0; l < LANES; ++l) begin : g_req
        assign mem_bus_w[l].req_data.rw     = 1'b0;
        assign mem_bus_w[l].req_data.data   = '0;
        assign mem_bus_w[l].req_data.byteen = {GMEM_BYTES{1'b1}};
        assign mem_bus_w[l].req_data.attr   = '0;
        assign mem_bus_w[l].req_data.tag.uuid = active_uuid;
    end
    assign mem_bus_w[0].req_valid       = req_buf_valid;
    assign mem_bus_w[0].req_data.addr   = ag_cl_addr;
    assign mem_bus_w[0].req_data.tag.value = GMEM_TAG_VALUEW'(bus_tag);

    // A count stepped by up to +2 / -2: the four neighbours come from the
    // count, and one-hot selects decoded straight from inc and the two
    // release bits (no adder) pick one.
    function automatic logic [SEQ_W-1:0] cnt_step(input logic [SEQ_W-1:0] cnt, input logic [1:0] inc,
                                                  input logic dec_a, input logic dec_b);
        logic i0, i1, i2, i3, d0, d1, d2;
        logic p1, p2, m1, m2, z;
        i0 = (inc == 2'd0);
        i1 = (inc == 2'd1);
        i2 = (inc == 2'd2);
        i3 = (inc == 2'd3);
        d0 = ~dec_a && ~dec_b; // dec_a + dec_b = 0
        d1 = dec_a ^ dec_b;    // 1
        d2 = dec_a && dec_b;   // 2
        p1 = (i1 && d0) || (i2 && d1) || (i3 && d2); // inc - dec = +1
        p2 = (i2 && d0) || (i3 && d1);               // +2
        m1 = (i0 && d1) || (i1 && d2);               // -1
        m2 = i0 && d2;                               // -2
        z  = ~(p1 || p2 || m1 || m2);
        cnt_step = ({SEQ_W{p1}} & (cnt + SEQ_W'(1))) | ({SEQ_W{p2}} & (cnt + SEQ_W'(2)))
                 | ({SEQ_W{m1}} & (cnt - SEQ_W'(1))) | ({SEQ_W{m2}} & (cnt - SEQ_W'(2)))
                 | ({SEQ_W{z}} & cnt);
    endfunction

    // ════════════════════════════════════════════════════════════════════
    // Sequential update
    // ════════════════════════════════════════════════════════════════════
    wire [LANES-1:0] oob_present_fire = lane_oob & sw_ready;
    wire tab_accept = accept && tab_line;
    wire [NUM_TAGS-1:0] busy_set = tab_accept ? (NUM_TAGS'(1) << alloc_tag) : '0;
    wire [NUM_TAGS-1:0] busy_clr;
    if (LANES == 2) begin : g_rel2
        assign busy_clr  = ((release_en  && tl_rel_tab)  ? (NUM_TAGS'(1) << release_tag)  : '0)
                         | ((release2_en && tl_rel_tab2) ? (NUM_TAGS'(1) << release2_tag) : '0);
        `RUNTIME_ASSERT(~release2_en || release_en, ("%t: *** DXA gmem_req: second release alone", $time))
    end else begin : g_rel1
        assign busy_clr  = (release_en && tl_rel_tab) ? (NUM_TAGS'(1) << release_tag) : '0;
        `UNUSED_VAR ({release2_en, release2_tag, release2_ctx, tl_rel_tab2})
    end
    wire [NUM_TAGS-1:0] oob_pending_set = (oob_fire && tab_line) ? (NUM_TAGS'(1) << alloc_tag) : '0;
    // a queued dense line goes before a table entry's on channel 0
    wire tab_oob_clr0 = oob_present_fire[0] && ~tl_oobq_valid;
    wire tab_oob_clr;
    if (LANES == 2) begin : g_oclr2
        assign tab_oob_clr = tab_oob_clr0 || oob_present_fire[1];
    end else begin : g_oclr1
        assign tab_oob_clr = tab_oob_clr0;
    end
    wire [NUM_TAGS-1:0] oob_pending_clr = tab_oob_clr ? (NUM_TAGS'(1) << oob_tag) : '0;

    always @(posedge clk) begin
        if (reset) begin
            busy_r              <= '0;
            oob_pending_r       <= '0;
            outstanding_count_r <= '0;
        end else begin
            if (tab_accept) begin
                slot_table_r[alloc_tag].smem_lo      <= ag_smem_byte_addr;
                slot_table_r[alloc_tag].byte_offset  <= ag_byte_offset;
                slot_table_r[alloc_tag].valid_length <= ag_valid_length;
                slot_table_r[alloc_tag].oob          <= ag_oob;
                slot_table_r[alloc_tag].last         <= ag_last;
                ent_table_r[alloc_tag].k_row         <= ag_k_row;
                ent_table_r[alloc_tag].n_base        <= ag_n_base;
            end

            busy_r        <= (busy_r        | busy_set       ) & ~busy_clr;
            oob_pending_r <= (oob_pending_r | oob_pending_set) & ~oob_pending_clr;
            // Outstanding count: +1 / -1 with one channel; up to +2 / -2 with two
            if (LANES == 1) begin
                case ({accept, release_en})
                2'b10: outstanding_count_r <= outstanding_count_r + SEQ_W'(1);
                2'b01: outstanding_count_r <= outstanding_count_r - SEQ_W'(1);
                default:;
                endcase
            end else begin
                outstanding_count_r <= cnt_step(outstanding_count_r, n_alloc, release_en, release2_en);
            end
        end
    end

    // ════════════════════════════════════════════════════════════════════
    // Transfer contexts
    // ════════════════════════════════════════════════════════════════════
    if (CTXS == 1) begin : g_ctx1
        assign ctx_last  = 1'b0;
        assign ctx_last2 = 1'b0;
        assign agu_idle  = (outstanding_count_r == '0);
        `UNUSED_VAR (ag_ctx)
        `UNUSED_VAR (release_ctx)
    end else begin : g_ctxn
        reg [CTXS-1:0][SEQ_W-1:0] ctx_count_r;
        reg [CTXS-1:0]   ctx_issued_r;
        for (genvar c = 0; c < CTXS; ++c) begin : g_count
            if (LANES == 1) begin : g_one
                wire inc = accept && (ag_ctx == CTX_W'(c));
                wire dec = release_en && (release_ctx == CTX_W'(c));
                always @(posedge clk) begin
                    if (reset) begin
                        ctx_count_r[c]  <= '0;
                        ctx_issued_r[c] <= 1'b0;
                    end else begin
                        // +1 / -1 from the register, selected by inc and dec
                        if (inc && ~dec) begin
                            ctx_count_r[c] <= ctx_count_r[c] + SEQ_W'(1);
                        end else if (dec && ~inc) begin
                            ctx_count_r[c] <= ctx_count_r[c] - SEQ_W'(1);
                        end
                        // the start pulse carries the new context in ag_ctx
                        if (transfer_start && (ag_ctx == CTX_W'(c))) begin
                            ctx_issued_r[c] <= 1'b0;
                        end else if (inc && ag_last) begin
                            ctx_issued_r[c] <= 1'b1;
                        end
                    end
                end
            end else begin : g_two
                // the two released lines may be of two contexts
                wire [1:0] inc = (ag_ctx == CTX_W'(c)) ? n_alloc : 2'd0;
                wire dec_a = release_en && (release_ctx == CTX_W'(c));
                wire dec_b = release2_en && (release2_ctx == CTX_W'(c));
                always @(posedge clk) begin
                    if (reset) begin
                        ctx_count_r[c]  <= '0;
                        ctx_issued_r[c] <= 1'b0;
                    end else begin
                        // +n / -n from the register
                        ctx_count_r[c] <= cnt_step(ctx_count_r[c], inc, dec_a, dec_b);
                        if (transfer_start && (ag_ctx == CTX_W'(c))) begin
                            ctx_issued_r[c] <= 1'b0;
                        end else if ((inc != 2'd0) && ((accept && ag_last) || (accept1 && ag1_last))) begin
                            ctx_issued_r[c] <= 1'b1;
                        end
                    end
                end
            end
            assign ctx_last[c]  = ctx_issued_r[c] && (ctx_count_r[c] == SEQ_W'(1));
            assign ctx_last2[c] = (LANES == 2) && ctx_issued_r[c] && (ctx_count_r[c] == SEQ_W'(2));
        end
        assign agu_idle = (ctx_count_r[ag_ctx] == '0);
        `RUNTIME_ASSERT(~(release_en && (ctx_count_r[release_ctx] == '0)),
            ("%t: *** DXA gmem_req: release with no line of the context in flight", $time))
    end

    if (LANES == 1) begin : g_slice1
        assign req_buf_ready = mem_bus_w[0].req_ready;
        VX_mem_bus_slice #(
            .DATA_SIZE   (GMEM_BYTES),
            .TAG_WIDTH   (GMEM_TAG_WIDTH),
            .REQ_OUT_BUF (3),
            .RSP_OUT_BUF (0)
        ) gmem_out_slice (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (mem_bus_w[0]),
            .bus_out_if (gmem_bus_if[0])
        );
        `UNUSED_VAR (bus_tag1)
    end else begin : g_slice2
        // A request buffer per channel: an entry holds a row's one or two
        // reads, sent back to back on the channel's port; the next row goes
        // to the other channel.
        localparam RB_DATAW = UUID_WIDTH + 2 * (GMEM_ADDR_WIDTH + BUS_TAG_W) + 1;
        wire [RB_DATAW-1:0] rb_in = {active_uuid, ag1_cl_addr, bus_tag1, ag_cl_addr, bus_tag, lane1_pair};
        reg        ch_r;
        wire [1:0] ch_ready;
        assign req_buf_ready = ch_ready[ch_r];
        always @(posedge clk) begin
            if (reset) begin
                ch_r <= 1'b0;
            end else if (accept) begin
                ch_r <= ~ch_r;
            end
        end
        for (genvar c = 0; c < 2; ++c) begin : g_ch
            wire [RB_DATAW-1:0] rb_out;
            wire rb_valid, rb_pop;
            VX_elastic_buffer #(
                .DATAW   (RB_DATAW),
                .SIZE    (2),
                .OUT_REG (1)
            ) req_buf (
                .clk       (clk),
                .reset     (reset),
                .valid_in  (req_buf_valid && (ch_r == 1'(c))),
                .ready_in  (ch_ready[c]),
                .data_in   (rb_in),
                .data_out  (rb_out),
                .ready_out (rb_pop),
                .valid_out (rb_valid)
            );
            wire [UUID_WIDTH-1:0]      rb_uuid;
            wire [GMEM_ADDR_WIDTH-1:0] rb_addr1, rb_addr0;
            wire [BUS_TAG_W-1:0]       rb_tag1, rb_tag0;
            wire                       rb_has1;
            assign {rb_uuid, rb_addr1, rb_tag1, rb_addr0, rb_tag0, rb_has1} = rb_out;
            // the row's first read, then its second
            reg  sent0_r;
            assign gmem_bus_if[c].req_valid       = rb_valid;
            assign gmem_bus_if[c].req_data.rw     = 1'b0;
            assign gmem_bus_if[c].req_data.addr   = sent0_r ? rb_addr1 : rb_addr0;
            assign gmem_bus_if[c].req_data.data   = '0;
            assign gmem_bus_if[c].req_data.byteen = {GMEM_BYTES{1'b1}};
            assign gmem_bus_if[c].req_data.attr   = '0;
            assign gmem_bus_if[c].req_data.tag.uuid  = rb_uuid;
            assign gmem_bus_if[c].req_data.tag.value = GMEM_TAG_VALUEW'(sent0_r ? rb_tag1 : rb_tag0);
            wire fire = gmem_bus_if[c].req_valid && gmem_bus_if[c].req_ready;
            assign rb_pop = fire && (sent0_r || ~rb_has1);
            always @(posedge clk) begin
                if (reset || rb_pop) begin
                    sent0_r <= 1'b0;
                end else if (fire) begin
                    sent0_r <= 1'b1;
                end
            end
            // responses pass straight through
            assign mem_bus_w[c].rsp_valid   = gmem_bus_if[c].rsp_valid;
            assign mem_bus_w[c].rsp_data    = gmem_bus_if[c].rsp_data;
            assign gmem_bus_if[c].rsp_ready = mem_bus_w[c].rsp_ready;
        end
        // the pre-register request side of the lane buses is unused
        assign mem_bus_w[0].req_ready = req_buf_ready;
        assign mem_bus_w[1].req_valid = 1'b0;
        assign mem_bus_w[1].req_data.addr = '0;
        assign mem_bus_w[1].req_data.tag.value = '0;
        assign mem_bus_w[1].req_ready = 1'b0;
        `UNUSED_VAR (mem_bus_w[0].req_valid)
        `UNUSED_VAR (mem_bus_w[0].req_data)
        `UNUSED_VAR (mem_bus_w[1].req_valid)
        `UNUSED_VAR (mem_bus_w[1].req_data)
        `UNUSED_VAR (mem_bus_w[1].req_ready)
    end

`ifdef PERF_ENABLE
    reg [31:0] rdp_total_gmem_req_r;
    reg [31:0] rdp_cycle_ctr_r;
    reg [31:0] rdp_first_req_cycle_r;
    reg [31:0] rdp_last_rsp_cycle_r;
    reg        rdp_has_req_r;

    always @(posedge clk) begin
        if (reset || transfer_start) begin
            rdp_total_gmem_req_r  <= '0;
            rdp_cycle_ctr_r       <= '0;
            rdp_first_req_cycle_r <= '0;
            rdp_last_rsp_cycle_r  <= '0;
            rdp_has_req_r         <= 1'b0;
        end else begin
            rdp_cycle_ctr_r <= rdp_cycle_ctr_r + 32'd1;
            if (normal_fire) begin
                rdp_total_gmem_req_r <= rdp_total_gmem_req_r + 32'(normal_fire) + 32'(accept1);
                if (!rdp_has_req_r) begin
                    rdp_first_req_cycle_r <= rdp_cycle_ctr_r;
                    rdp_has_req_r <= 1'b1;
                end
            end
            if (release_en) begin
                rdp_last_rsp_cycle_r <= rdp_cycle_ctr_r;
            end
        end
    end

    assign perf_gmem_reqs        = rdp_total_gmem_req_r;
    assign perf_gmem_span_cycles = (rdp_has_req_r && rdp_last_rsp_cycle_r >= rdp_first_req_cycle_r)
                                 ? (rdp_last_rsp_cycle_r - rdp_first_req_cycle_r + 32'd1) : 32'd0;
`endif

`ifdef DBG_TRACE_DXA
    always @(posedge clk) begin
        if (~reset && transfer_active) begin
            if (normal_fire) begin
                $write("DXA_PIPE,%0d,GMEM_REQ,addr=0x%0h,tag=%0d,smem=0x%0h\n",
                    $time, ag_cl_addr, bus_tag, ag_smem_byte_addr);
            end
            if (oob_fire) begin
                $write("DXA_PIPE,%0d,GMEM_OOB,tag=%0d,smem=0x%0h,last=%0d\n",
                    $time, bus_tag, ag_smem_byte_addr, ag_last);
            end
        end
    end
`endif

    `UNUSED_VAR (transfer_active)
    `UNUSED_VAR (transfer_start)
    for (genvar l = 0; l < LANES; ++l) begin : g_tag_unused
        if (GMEM_TAG_VALUEW > BUS_TAG_W) begin : g_hi
            // the tag bits above the slot encoding (none when the slots fill the tag)
            `UNUSED_VAR (mem_bus_w[l].rsp_data.tag.value[GMEM_TAG_VALUEW-1:BUS_TAG_W])
        end
        `UNUSED_VAR (mem_bus_w[l].rsp_data.tag.uuid)
    end

endmodule
