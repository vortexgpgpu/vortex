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

`ifdef VX_CFG_TCU_STREAM_ENABLE

// Streaming per-block A buffer, for the async WGMMA uops whose A is a dense
// row-major slab in the 128-byte swizzle with a 128-byte row stride.
//
// NSLOTS slots each hold one k-stripe (a unit): M_STEPS x TC_M rows of FEDP_K
// words. A slot is keyed by (te, offset, unit): te is the block's turn epoch
// (VX_tcu_tbuf), offset the descriptor's LMEM offset. A turn's stages are
// stable from its WG_ARRIVE to its close, so a slot serves only the turn it
// was fetched in.
//
// One allocation per cycle, in priority:
//   1. the uop's own stripe, into a free slot or over an idle slot that is
//      not its own;
//   2. the WGMMA's next stripes [k+1, k+NSLOTS), into a free slot;
//   3. the prefetch target's stripes [0, NSLOTS) (the block's next WGMMA),
//      into a free slot.
// A slot that is neither at or after the block's position in its turn nor
// the target's is dropped, with its unsent reads; it is free once its reads
// in flight have returned. Reads issue from the slot of lowest (not current,
// stripe), all of a slot's reads may be in flight, and they carry {read,
// slot} in their tag. The blocks' buffers compete on that key: each slot
// with reads left shows it (sk_pend, sk_key, from registered state, with the
// position before this cycle's uop), and VX_tcu_tbuf holds a slot
// (sk_hold) while another block's slot has a lower key, or the same key in a
// lower block. A read gathers 8 rows' 16 B segments, or with FEDP2K's
// 32 B segments the 4 rows of one parity in an 8-row group.
//
// An async sparse WGMMA's A is a dense-shaped stripe of its compressed rows,
// one per WGMMA, keyed also by its metadata offset: its slot's reads go on
// past the stripe's to its metadata words (an LMEM bank row of them each),
// and a uop's tile carries its step_m's metadata bank above it.
module VX_tcu_abuf_stream import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID     = "",
    parameter         NUM_BANKS       = 4,
    parameter         BANK_ADDR_WIDTH = 12
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] abuf_stalls,
    output wire [PERF_CTR_BITS-1:0] lmem_reads,
`endif

    // The block's turn epoch, and its uop when that streams A.
    input  wire [TCU_STREAM_TE_W-1:0]        te,
    input  wire                              req_valid,
    input  wire [TCU_SMEM_DESC_OFF_BITS-1:0] req_off,
    input  wire [3:0]                        req_step_m,
    input  wire [3:0]                        req_step_k,
    input  wire [UUID_WIDTH-1:0]             req_uuid,
`ifdef TCU_SP_STREAM_ENABLE
    input  wire                              req_sp,
    input  wire [TCU_SMEM_DESC_OFF_BITS-1:0] req_meta,
    input  wire [3:0]                        req_rw,
`endif

    // The block's next WGMMA, when its A streams.
    input  wire                              tg_valid,
    input  wire [TCU_STREAM_TE_W-1:0]        tg_te,
    input  wire [TCU_SMEM_DESC_OFF_BITS-1:0] tg_off,
`ifdef TCU_SP_STREAM_ENABLE
    input  wire                              tg_sp,
    input  wire [TCU_SMEM_DESC_OFF_BITS-1:0] tg_meta,
    input  wire [3:0]                        tg_rw,
`endif

    // Port competition between the blocks' buffers.
    output wire [TCU_STREAM_ASLOTS-1:0]      sk_pend,
    output wire [TCU_STREAM_ASLOTS-1:0][4:0] sk_key,
    input  wire [TCU_STREAM_ASLOTS-1:0]      sk_hold,

    VX_mem_bus_if.master                     tcu_lmem_if,

    output wire                              abuf_ready,
    output wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] abuf_rs1_data
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam NSLOTS          = TCU_STREAM_ASLOTS;
    localparam SLOT_W          = `UP($clog2(NSLOTS));
    localparam TE_W            = TCU_STREAM_TE_W;
    localparam OFF_W           = TCU_SMEM_DESC_OFF_BITS;
    localparam XLEN_RATIO      = `VX_CFG_XLEN / 32;
    localparam BANK_ROW_WORDS  = NUM_BANKS * XLEN_RATIO;
    localparam SEG_WORDS       = TCU_WG_FEDP_K;               // one row's segment
    localparam bit SEG32       = (SEG_WORDS == 8);
    localparam GATHER_ROWS     = SEG32 ? 4 : LMEM_SWZ_ROWS;
    localparam KEY_W           = `CLOG2(LMEM_SWZ_ROWS);       // the 128-byte row key
    localparam LG_SEG          = `CLOG2(LMEM_SWZ_SEG_BYTES);  // the swizzle chunk
    localparam LG_ROW          = `CLOG2(BANK_ROW_WORDS * 4);  // the LMEM bank row
    localparam LG_RPT          = 7 - LG_ROW;                  // LMEM rows per 128-byte row
    localparam BANKS_PER_SEG   = (SEG_WORDS * 4) / (`VX_CFG_XLEN / 8);
    localparam ROWS            = TCU_WG_M_STEPS * TCU_TC_M;
    localparam A_BLOCK_WORDS   = TCU_TC_M * SEG_WORDS;
    localparam STRIPE_WORDS    = ROWS * SEG_WORDS;
    localparam NREADS          = ROWS / GATHER_ROWS;          // the stripe's
    // a sparse WGMMA's metadata, at most: its words per step_m up to a block's
`ifdef TCU_SP_STREAM_ENABLE
    localparam META_WORDS      = TCU_WG_M_STEPS * TCU_WG_A_META_WORDS;
`else
    localparam META_WORDS      = 0;
`endif
    localparam NMREADS         = (META_WORDS + BANK_ROW_WORDS - 1) / BANK_ROW_WORDS;
    localparam NREADS_ALL      = NREADS + NMREADS;
    localparam LG_BRW          = $clog2(BANK_ROW_WORDS);
    localparam RD_W            = `UP($clog2(NREADS_ALL));
    localparam CNT_W           = $clog2(NREADS_ALL + 1);
    localparam K_STEPS         = TCU_WG_K_STEPS;
    localparam K_W             = `UP($clog2(K_STEPS));
    localparam U_W             = K_W + 1;                     // a stripe index past the WGMMA
    localparam WIN             = (K_STEPS < NSLOTS) ? K_STEPS : NSLOTS;

    `STATIC_ASSERT (SEG32 ? (BANK_ROW_WORDS * 4 == 128) : (SEG_WORDS * 4 == LMEM_SWZ_SEG_BYTES && LG_ROW <= 7 && GATHER_ROWS >= 2),
        ("streaming A buffer needs one swizzle chunk per row segment, or 32 B segments on a 128-byte LMEM row"))
    `STATIC_ASSERT (ROWS % (SEG32 ? 8 : GATHER_ROWS) == 0, ("streaming A buffer gathers whole groups of rows"))
    `STATIC_ASSERT (SLOT_W + RD_W <= TCU_LMEM_TAG_VALUE_W, ("LMEM tag too narrow for {read, slot}"))
    `STATIC_ASSERT ((META_WORDS == 0) || (XLEN_RATIO == 1), ("streamed sparse metadata assumes a word per bank"))

`ifdef TCU_SP_STREAM_ENABLE
    wire              r_sp   = req_sp;
    wire [OFF_W-1:0]  r_meta = req_meta;
    wire [3:0]        r_rw   = req_rw;
    wire              t_sp   = tg_sp;
    wire [OFF_W-1:0]  t_meta = tg_meta;
    wire [3:0]        t_rw   = tg_rw;
`else
    wire              r_sp   = 1'b0;
    wire [OFF_W-1:0]  r_meta = '0;
    wire [3:0]        r_rw   = '0;
    wire              t_sp   = 1'b0;
    wire [OFF_W-1:0]  t_meta = '0;
    wire [3:0]        t_rw   = '0;
    `UNUSED_VAR ({r_rw, t_rw})
`endif

    // A WGMMA's stripes, and its slots' reads: the stripe's, then a sparse
    // one's metadata words, a bank row a read.
    function automatic logic [K_W:0] units_of(input logic sp);
        return sp ? (K_W+1)'(1) : (K_W+1)'(K_STEPS);
    endfunction
    function automatic logic [CNT_W-1:0] nreads_of(input logic sp, input logic [3:0] rw);
        logic [7:0] mw;
        mw = 8'(TCU_WG_M_STEPS) * 8'(rw);
        return sp ? CNT_W'(NREADS + ((32'(mw) + BANK_ROW_WORDS - 1) >> LG_BRW)) : CNT_W'(NREADS);
    endfunction

    // First stripe row of read g: GATHER_ROWS consecutive rows with one-chunk
    // segments; with 32 B segments the rows of parity g[0] in the 8-row group g >> 1.
    function automatic logic [BANK_ADDR_WIDTH-1:0] rd_row_off(input logic [RD_W-1:0] g);
        if (SEG32) begin
            rd_row_off = BANK_ADDR_WIDTH'(g >> 1) * BANK_ADDR_WIDTH'(8) + BANK_ADDR_WIDTH'(g[0]);
        end else begin
            rd_row_off = BANK_ADDR_WIDTH'(g) * BANK_ADDR_WIDTH'(GATHER_ROWS);
        end
    endfunction

    wire [K_W-1:0] req_k = K_W'(req_step_k);
    if (4 > K_W) begin : g_k_unused
        `UNUSED_VAR (req_step_k[3:K_W])
    end
    if (K_STEPS == 1) begin : g_k1_unused
        `UNUSED_VAR (req_k)
    end

    // -----------------------------------------------------------------------
    // Slot state and the block's position
    // -----------------------------------------------------------------------

    logic [NSLOTS-1:0]                      live_r;
    logic [NSLOTS-1:0][TE_W-1:0]            te_r;
    logic [NSLOTS-1:0][OFF_W-1:0]           off_r;
    logic [NSLOTS-1:0][K_W-1:0]             unit_r;
    logic [NSLOTS-1:0][CNT_W-1:0]           sent_r;   // reads issued
    logic [NSLOTS-1:0][CNT_W-1:0]           got_r;    // reads returned
    logic [NSLOTS-1:0][CNT_W-1:0]           pend_r;   // reads in flight
    logic [NSLOTS-1:0][BANK_ADDR_WIDTH-1:0] row0_r;
    logic [NSLOTS-1:0][KEY_W-1:0]           c0_r;
    logic [NSLOTS-1:0]                      sp_r;
    logic [NSLOTS-1:0][OFF_W-1:0]           meta_r;
    logic [NSLOTS-1:0][CNT_W-1:0]           nrd_r;    // reads of the slot

    logic                 pos_valid_r;
    logic [TE_W-1:0]      pos_te_r;
    logic [OFF_W-1:0]     pos_off_r;
    logic [K_W-1:0]       pos_unit_r;

    // The position includes this cycle's uop. Each slot's match is formed
    // both ways, with the uop (own, req_k) and with the registered position,
    // and req_valid picks one last: it is the latest input.
    // A slot is kept by its (te, offset); it is the uop's or the target's own
    // with its sparse key too.
    logic [NSLOTS-1:0] own, ownx, cur_q, kept_q, cur, is_tg, is_tgx, alive, done, idle, free, exact, evict_ok;
    always_comb begin
        for (int i = 0; i < NSLOTS; ++i) begin
            own[i]      = (te_r[i] == te) && (off_r[i] == req_off);
            ownx[i]     = own[i] && (sp_r[i] == r_sp) && (meta_r[i] == r_meta);
            cur_q[i]    = pos_valid_r && (te_r[i] == pos_te_r) && (off_r[i] == pos_off_r);
            kept_q[i]   = cur_q[i] && (pos_te_r == te) && (unit_r[i] >= pos_unit_r);
            cur[i]      = req_valid ? own[i] : cur_q[i];
            is_tg[i]    = tg_valid && (te_r[i] == tg_te) && (off_r[i] == tg_off);
            is_tgx[i]   = is_tg[i] && (sp_r[i] == t_sp) && (meta_r[i] == t_meta);
            alive[i]    = live_r[i] && ((req_valid ? (own[i] && (unit_r[i] >= req_k)) : kept_q[i]) || is_tg[i]);
            done[i]     = (got_r[i] == nrd_r[i]);
            idle[i]     = (pend_r[i] == '0);
            free[i]     = !alive[i] && idle[i];
            exact[i]    = req_valid && alive[i] && ownx[i] && (unit_r[i] == req_k);
            evict_ok[i] = alive[i] && idle[i] && !exact[i];
        end
    end

    // The uop's stripe, once all its reads have returned.
    logic              hit_valid;
    logic [SLOT_W-1:0] hit_slot;
    always_comb begin
        hit_valid = 1'b0;
        hit_slot  = '0;
        for (int i = 0; i < NSLOTS; ++i) begin
            if (exact[i] && done[i]) begin
                hit_valid = 1'b1;
                hit_slot  = SLOT_W'(i);
            end
        end
    end

    // -----------------------------------------------------------------------
    // Allocation
    // -----------------------------------------------------------------------

    logic              any_free, any_evict;
    logic [SLOT_W-1:0] free_slot, evict_slot;
    always_comb begin
        any_free   = 1'b0;
        any_evict  = 1'b0;
        free_slot  = '0;
        evict_slot = '0;
        for (int i = NSLOTS-1; i >= 0; --i) begin
            if (free[i]) begin
                any_free  = 1'b1;
                free_slot = SLOT_W'(i);
            end
        end
        for (int i = 0; i < NSLOTS; ++i) begin
            if (evict_ok[i]) begin
                any_evict  = 1'b1;
                evict_slot = SLOT_W'(i);
            end
        end
    end

    // The first stripe missing from the WGMMA's window and from the target's.
    logic           win_found, tgu_found;
    logic [K_W-1:0] win_u, tg_u;
    always_comb begin
        win_found = 1'b0;
        tgu_found = 1'b0;
        win_u     = '0;
        tg_u      = '0;
        for (int d = WIN-1; d >= 1; --d) begin
            automatic logic [U_W-1:0] u = U_W'(req_k) + U_W'(d);
            automatic logic present = 1'b0;
            for (int i = 0; i < NSLOTS; ++i) begin
                present |= alive[i] && ownx[i] && (U_W'(unit_r[i]) == u);
            end
            if ((u < U_W'(units_of(r_sp))) && !present) begin
                win_found = 1'b1;
                win_u     = K_W'(u);
            end
        end
        for (int d = WIN-1; d >= 0; --d) begin
            automatic logic present = 1'b0;
            for (int i = 0; i < NSLOTS; ++i) begin
                present |= alive[i] && is_tgx[i] && (unit_r[i] == K_W'(d));
            end
            if ((U_W'(d) < U_W'(units_of(t_sp))) && !present) begin
                tgu_found = 1'b1;
                tg_u      = K_W'(d);
            end
        end
    end

    wire need_miss = req_valid && ~(|exact);

    logic              alloc_valid;
    logic [SLOT_W-1:0] alloc_slot;
    logic [TE_W-1:0]   alloc_te;
    logic [OFF_W-1:0]  alloc_off;
    logic [K_W-1:0]    alloc_unit;
    logic              alloc_sp;
    logic [OFF_W-1:0]  alloc_meta;
    logic [3:0]        alloc_rw;
    always_comb begin
        alloc_valid = 1'b0;
        alloc_slot  = free_slot;
        alloc_te    = te;
        alloc_off   = req_off;
        alloc_unit  = req_k;
        alloc_sp    = r_sp;
        alloc_meta  = r_meta;
        alloc_rw    = r_rw;
        if (need_miss) begin
            alloc_valid = any_free || any_evict;
            alloc_slot  = any_free ? free_slot : evict_slot;
        end else if (req_valid && win_found) begin
            alloc_valid = any_free;
            alloc_unit  = win_u;
        end else if (tg_valid && tgu_found) begin
            alloc_valid = any_free;
            alloc_te    = tg_te;
            alloc_off   = tg_off;
            alloc_unit  = tg_u;
            alloc_sp    = t_sp;
            alloc_meta  = t_meta;
            alloc_rw    = t_rw;
        end
    end

    // The stripe's first LMEM row and swizzle chunk in it: byte offset
    // offset + unit * FEDP_K * 4 of a slab with 128 B rows.
    wire [OFF_W-1:0] alloc_byte = alloc_off + OFF_W'(alloc_unit) * OFF_W'(SEG_WORDS * 4);

    // -----------------------------------------------------------------------
    // Read issue
    // -----------------------------------------------------------------------

    // Reads left, from registered state only, and not held for another block.
    logic [NSLOTS-1:0]      left_ok, sk_pend_w;
    logic [NSLOTS-1:0][4:0] sk_key_w;
    always_comb begin
        for (int i = 0; i < NSLOTS; ++i) begin
            sk_pend_w[i] = live_r[i] && (sent_r[i] != nrd_r[i]);
            sk_key_w[i]  = {!cur_q[i], 4'(unit_r[i])};
            left_ok[i]   = (sent_r[i] != nrd_r[i]) && !sk_hold[i];
        end
    end
    assign sk_pend = sk_pend_w;
    assign sk_key  = sk_key_w;

    // The slot allocated this cycle does not issue. Only an eviction can
    // take an alive slot (a free one is not alive), so that is the slot
    // excluded: the highest evictable one, on a miss with no slot free.
    logic [NSLOTS-1:0] evict_oh;
    always_comb begin
        for (int i = 0; i < NSLOTS; ++i) begin
            evict_oh[i] = evict_ok[i];
            for (int j = i + 1; j < NSLOTS; ++j) begin
                evict_oh[i] &= !evict_ok[j];
            end
        end
    end
    wire [NSLOTS-1:0] iss_cand = alive & left_ok & ~({NSLOTS{need_miss && !any_free}} & evict_oh);

    // The slot of lowest (not current, stripe), the lowest such slot on a tie,
    // as a one-hot: each candidate against every other, in parallel.
    logic [NSLOTS-1:0] iss_oh;
    always_comb begin
        for (int i = 0; i < NSLOTS; ++i) begin
            iss_oh[i] = iss_cand[i];
            for (int j = 0; j < NSLOTS; ++j) begin
                if (j < i) begin
                    iss_oh[i] &= !(iss_cand[j] && ({!cur[j], unit_r[j]} <= {!cur[i], unit_r[i]}));
                end else if (j > i) begin
                    iss_oh[i] &= !(iss_cand[j] && ({!cur[j], unit_r[j]} < {!cur[i], unit_r[i]}));
                end
            end
        end
    end
    wire iss_valid = (| iss_cand);

    // Each slot's next read, from registered state only, so that no adder
    // follows the issue choice. Row j of a read (128-byte row t0 + j, LMEM row
    // R + j * 2^LG_RPT, or R + 2j with 32 B segments) keeps its segment at
    // chunk c0 ^ (t0 + j), or at 32 B column c0[2:1] ^ (R[2:1] + j). The banks
    // of chunk p read row j = (p ^ c0) - t0; those of column q row
    // R + 2 * ((q ^ c0[2:1]) - R[2:1])[1:0].
    logic [NSLOTS-1:0][RD_W-1:0]                         slot_rd;
    logic [NSLOTS-1:0][BANK_ADDR_WIDTH-1:0]              slot_row;
    logic [NSLOTS-1:0][NUM_BANKS-1:0][`VX_CFG_XLEN-1:0] slot_addrs;
    // A metadata read m takes the bank row's worth of words from word m of
    // the slot's metadata on: bank b holds the one at (b - base) mod banks.
    always_comb begin
        for (int i = 0; i < NSLOTS; ++i) begin
            slot_rd[i]  = RD_W'(sent_r[i]);
            slot_row[i] = row0_r[i] + (rd_row_off(slot_rd[i]) << LG_RPT);
            for (int b = 0; b < NUM_BANKS; ++b) begin
                if (SEG32) begin
                    automatic logic [1:0] c0h = 2'(c0_r[i] >> 1);
                    automatic logic [1:0] q = 2'(b / BANKS_PER_SEG);
                    automatic logic [1:0] j = (q ^ c0h) - slot_row[i][2:1];
                    slot_addrs[i][b] = `VX_CFG_XLEN'(slot_row[i] + BANK_ADDR_WIDTH'({j, 1'b0}));
                end else begin
                    automatic logic [KEY_W-1:0] t0 = KEY_W'(slot_row[i] >> LG_RPT);
                    automatic logic [KEY_W-1:0] p = KEY_W'(b / BANKS_PER_SEG);
                    automatic logic [KEY_W-1:0] j = (p ^ c0_r[i]) - t0;
                    automatic logic [BANK_ADDR_WIDTH-1:0] roff = BANK_ADDR_WIDTH'(j) << LG_RPT;
                    slot_addrs[i][b] = `VX_CFG_XLEN'(slot_row[i] + roff);
                end
            end
            if ((NMREADS != 0) && (32'(slot_rd[i]) >= NREADS)) begin
                automatic logic [OFF_W-1:0] mw = (meta_r[i] >> 2) + (OFF_W'(32'(slot_rd[i]) - NREADS) << LG_BRW);
                slot_row[i] = BANK_ADDR_WIDTH'(mw >> LG_BRW);
                for (int b = 0; b < NUM_BANKS; ++b) begin
                    automatic logic [LG_BRW-1:0] o = LG_BRW'(b) - LG_BRW'(mw);
                    automatic logic [OFF_W-1:0] bw = mw + OFF_W'(o);
                    slot_addrs[i][b] = `VX_CFG_XLEN'(bw >> LG_BRW);
                end
            end
        end
    end
    logic [SLOT_W-1:0]                      iss_slot;
    logic [RD_W-1:0]                        iss_rd;
    logic [BANK_ADDR_WIDTH-1:0]             iss_row;
    logic [NUM_BANKS-1:0][`VX_CFG_XLEN-1:0] g_req_addrs;
    always_comb begin
        iss_slot    = '0;
        iss_rd      = '0;
        iss_row     = '0;
        g_req_addrs = '0;
        for (int i = 0; i < NSLOTS; ++i) begin
            iss_slot    |= {SLOT_W{iss_oh[i]}} & SLOT_W'(i);
            iss_rd      |= {RD_W{iss_oh[i]}} & slot_rd[i];
            iss_row     |= {BANK_ADDR_WIDTH{iss_oh[i]}} & slot_row[i];
            g_req_addrs |= {NUM_BANKS * `VX_CFG_XLEN{iss_oh[i]}} & slot_addrs[i];
        end
    end

    wire iss_fire = tcu_lmem_if.req_valid && tcu_lmem_if.req_ready;

    assign tcu_lmem_if.req_valid          = iss_valid;
    assign tcu_lmem_if.req_data.rw        = 1'b0;
    assign tcu_lmem_if.req_data.addr      = iss_row;
    assign tcu_lmem_if.req_data.data      = g_req_addrs;
    assign tcu_lmem_if.req_data.byteen    = '1;
    assign tcu_lmem_if.req_data.attr      = '0;
    assign tcu_lmem_if.req_data.tag.uuid  = req_uuid;
    assign tcu_lmem_if.req_data.tag.value = TCU_LMEM_TAG_VALUE_W'({iss_rd, iss_slot});
    assign tcu_lmem_if.rsp_ready          = 1'b1;
    `UNUSED_VAR (tcu_lmem_if.rsp_data.tag.uuid)

    // -----------------------------------------------------------------------
    // Responses and storage
    // -----------------------------------------------------------------------

    wire [SLOT_W-1:0] rsp_slot = tcu_lmem_if.rsp_data.tag.value[SLOT_W-1:0];
    wire [RD_W-1:0]   rsp_rd   = RD_W'(tcu_lmem_if.rsp_data.tag.value >> SLOT_W);
    if (NREADS == 1) begin : g_rd_unused
        `UNUSED_VAR (rsp_rd)
    end
    if (TCU_LMEM_TAG_VALUE_W > SLOT_W + RD_W) begin : g_tag_unused
        `UNUSED_VAR (tcu_lmem_if.rsp_data.tag.value[TCU_LMEM_TAG_VALUE_W-1:SLOT_W+RD_W])
    end
    wire rsp_fire  = tcu_lmem_if.rsp_valid;
    wire rsp_write = rsp_fire && live_r[rsp_slot];

    wire [BANK_ROW_WORDS-1:0][31:0] rsp_words = tcu_lmem_if.rsp_data.data;
    wire [BANK_ADDR_WIDTH-1:0] rsp_lrow = row0_r[rsp_slot] + (rd_row_off(rsp_rd) << LG_RPT);
    wire [BANK_ADDR_WIDTH-1:0] rsp_row128 = rsp_lrow >> LG_RPT;
    wire [KEY_W-1:0] rsp_row = rsp_row128[KEY_W-1:0];
    wire [KEY_W-1:0] rsp_c0  = c0_r[rsp_slot];
    `UNUSED_VAR (rsp_row128)
    if (SEG32) begin : g_rsp_c0_unused
        `UNUSED_VAR (rsp_c0[0])
    end

    // Row j's segment: chunk c0 ^ (row + j); 32 B column
    // c0[2:1] ^ (row[2:1] + j), its halves swapped on odd rows.
    wire [GATHER_ROWS-1:0][SEG_WORDS-1:0][31:0] g_rows;
    for (genvar j = 0; j < GATHER_ROWS; ++j) begin : g_gather_rows
        if (SEG32) begin : g_seg32
            wire [1:0] qj = rsp_c0[2:1] ^ (rsp_row[2:1] + 2'(j));
            for (genvar k = 0; k < SEG_WORDS; ++k) begin : g_k
                assign g_rows[j][k] = rsp_words[{qj, 1'(k / 4) ^ rsp_row[0], 2'(k % 4)}];
            end
        end else begin : g_seg16
            wire [KEY_W-1:0] pj = rsp_c0 ^ (rsp_row + KEY_W'(j));
            for (genvar k = 0; k < SEG_WORDS; ++k) begin : g_k
                assign g_rows[j][k] = rsp_words[int'(pj) * SEG_WORDS + k];
            end
        end
    end

    // Stripe word (row r, k) = r * FEDP_K + k; row r comes from read
    // RD_OF_ROW as its row J_OF_ROW. Metadata word w follows the stripe, from
    // read NREADS + w / banks, bank (base + w) mod banks.
    localparam SLOT_WORDS = STRIPE_WORDS + META_WORDS;
    wire [SLOT_WORDS-1:0][31:0] st_wdata;
    wire [SLOT_WORDS-1:0]       st_wren;
    for (genvar w = 0; w < STRIPE_WORDS; ++w) begin : g_st_wr
        localparam ROW       = w / SEG_WORDS;
        localparam K         = w % SEG_WORDS;
        localparam RD_OF_ROW = SEG32 ? (2 * (ROW / 8) + (ROW % 2)) : (ROW / GATHER_ROWS);
        localparam J_OF_ROW  = SEG32 ? ((ROW % 8) / 2) : (ROW % GATHER_ROWS);
        assign st_wren[w]  = (int'(rsp_rd) == RD_OF_ROW);
        assign st_wdata[w] = g_rows[J_OF_ROW][K];
    end
    if (META_WORDS != 0) begin : g_meta_wr
        wire [LG_BRW-1:0] rsp_mw = LG_BRW'(meta_r[rsp_slot] >> 2);
        for (genvar w = 0; w < META_WORDS; ++w) begin : g_w
            wire [LG_BRW-1:0] bank = rsp_mw + LG_BRW'(w);
            assign st_wren[STRIPE_WORDS + w]  = (int'(rsp_rd) == NREADS + w / BANK_ROW_WORDS);
            assign st_wdata[STRIPE_WORDS + w] = rsp_words[bank];
        end
    end

    wire [SLOT_WORDS-1:0][31:0] st_rdata;

    VX_dp_ram #(
        .DATAW   (SLOT_WORDS * 32),
        .SIZE    (NSLOTS),
        .WRENW   (SLOT_WORDS),
        .LUTRAM  (1),
        .OUT_REG (0),
        .RDW_MODE("W")
    ) storage_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (rsp_write),
        .wren  (st_wren),
        .waddr (rsp_slot),
        .wdata (st_wdata),
        .raddr (hit_slot),
        .rdata (st_rdata)
    );

    // Output: A block step_m, and a sparse uop's metadata bank above it:
    // its column c is metadata word step_m * rw + c, c < rw.
    logic [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] rs1_mux;
    always_comb begin
        rs1_mux = '0;
        for (int lane = 0; lane < A_BLOCK_WORDS; ++lane) begin
            rs1_mux[lane] = `VX_CFG_XLEN'(st_rdata[int'(req_step_m) * A_BLOCK_WORDS + lane]);
        end
        for (int c = 0; c < TCU_WG_A_META_WORDS; ++c) begin
            for (int m = 0; m < TCU_WG_M_STEPS; ++m) begin
                for (int rw = 1; rw <= TCU_WG_A_META_WORDS; ++rw) begin
                    if (r_sp && (c < rw) && (int'(req_step_m) == m) && (int'(r_rw) == rw)
                     && (m * rw + c < META_WORDS)) begin
                        rs1_mux[TCU_WG_A_TILE_WORDS + c] = `VX_CFG_XLEN'(st_rdata[STRIPE_WORDS + m * rw + c]);
                    end
                end
            end
        end
    end
    assign abuf_rs1_data = rs1_mux;
    assign abuf_ready    = !req_valid || hit_valid;

    // -----------------------------------------------------------------------
    // State update
    // -----------------------------------------------------------------------

    logic [NSLOTS-1:0][CNT_W-1:0] pend_inc, pend_dec;
    for (genvar i = 0; i < NSLOTS; ++i) begin : g_pend_step
        assign pend_inc[i] = pend_r[i] + CNT_W'(1);
        assign pend_dec[i] = pend_r[i] - CNT_W'(1);
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            live_r      <= '0;
            sent_r      <= '0;
            got_r       <= '0;
            pend_r      <= '0;
            pos_valid_r <= 1'b0;
        end else begin
            for (int i = 0; i < NSLOTS; ++i) begin
                automatic logic is_iss = iss_fire && iss_oh[i];
                automatic logic is_rsp = rsp_fire && (rsp_slot == SLOT_W'(i));
                // the issue is late: both moves are formed ahead, it picks
                if (is_iss != is_rsp) begin
                    pend_r[i] <= is_iss ? pend_inc[i] : pend_dec[i];
                end
                if (alloc_valid && (alloc_slot == SLOT_W'(i))) begin
                    live_r[i] <= 1'b1;
                    sent_r[i] <= '0;
                    got_r[i]  <= '0;
                end else begin
                    if (!alive[i]) begin
                        live_r[i] <= 1'b0;
                    end
                    if (is_iss) begin
                        sent_r[i] <= sent_r[i] + CNT_W'(1);
                    end
                    if (is_rsp && live_r[i]) begin
                        got_r[i] <= got_r[i] + CNT_W'(1);
                    end
                end
            end
            if (req_valid) begin
                pos_valid_r <= 1'b1;
            end
        end
        for (int i = 0; i < NSLOTS; ++i) begin
            if (alloc_valid && (alloc_slot == SLOT_W'(i))) begin
                te_r[i]   <= alloc_te;
                off_r[i]  <= alloc_off;
                unit_r[i] <= alloc_unit;
                sp_r[i]   <= alloc_sp;
                meta_r[i] <= alloc_sp ? alloc_meta : '0;
                nrd_r[i]  <= nreads_of(alloc_sp, alloc_rw);
                row0_r[i] <= BANK_ADDR_WIDTH'(alloc_byte >> LG_ROW);
                c0_r[i]   <= KEY_W'(alloc_byte >> LG_SEG);
            end
        end
        if (req_valid) begin
            pos_te_r   <= te;
            pos_off_r  <= req_off;
            pos_unit_r <= req_k;
        end
    end

    // -----------------------------------------------------------------------
    // Counters, checks
    // -----------------------------------------------------------------------

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] stall_ctr_r;
    reg [PERF_CTR_BITS-1:0] reads_ctr_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            stall_ctr_r <= '0;
            reads_ctr_r <= '0;
        end else begin
            if (req_valid && !abuf_ready)
                stall_ctr_r <= stall_ctr_r + PERF_CTR_BITS'(1);
            if (iss_fire)
                reads_ctr_r <= reads_ctr_r + PERF_CTR_BITS'(1);
        end
    end
    assign abuf_stalls = stall_ctr_r;
    assign lmem_reads  = reads_ctr_r;
`endif

`ifdef DBG_TRACE_TCU
    always @(posedge clk) begin
        if (!reset) begin
            if (alloc_valid)
                `TRACE(3, ("%t: %s sabuf: alloc slot=%0d te=%0d off=0x%0h stripe=%0d\n",
                    $time, INSTANCE_ID, alloc_slot, alloc_te, alloc_off, alloc_unit))
            if (iss_fire)
                `TRACE(3, ("%t: %s sabuf: rd_req slot=%0d read=%0d row=0x%0h\n",
                    $time, INSTANCE_ID, iss_slot, iss_rd, iss_row))
            if (rsp_fire)
                `TRACE(3, ("%t: %s sabuf: rd_rsp slot=%0d read=%0d live=%0d\n",
                    $time, INSTANCE_ID, rsp_slot, rsp_rd, live_r[rsp_slot]))
        end
    end
`endif

    `RUNTIME_ASSERT (~(alloc_valid && SEG32 && alloc_byte[4]),
        ("%t: *** %s: streaming A needs 32-byte aligned row segments", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~(alloc_valid && alloc_sp && (SEG32 || (alloc_meta[1:0] != 2'b0))),
        ("%t: *** %s: streamed sparse A needs one-chunk row segments and word-aligned metadata", $time, INSTANCE_ID))

endmodule

`endif // VX_CFG_TCU_STREAM_ENABLE
