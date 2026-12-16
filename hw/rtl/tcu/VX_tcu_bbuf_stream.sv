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

// Streaming B ring, shared by the TCU blocks, for the async WGMMA uops whose B
// is a dense K-major slab in the 128-byte swizzle with a 128-byte row stride.
//
// NSLOTS slots each hold one unit: UNIT_ROWS K-major rows of FEDP_K words
// (a bank row's worth of swizzle chunks, 8 on a 128-byte row), the
// BPU = UNIT_ROWS / TC_N consecutive (step_k, step_n) blocks starting at block
// u * BPU, where block (k, n) is k * N_STEPS + n. A slot is keyed by
// (te, offset, cd_nregs, unit), as in VX_tcu_abuf_stream; each block matches
// its uop against its own turn epoch and serves from its own read port, so
// blocks may be at different units.
//
// One allocation per cycle, in priority:
//   1. a uop's own unit (lowest block first), into a free slot or over an
//      idle slot that is no uop's own;
//   2. the lowest presenting block's next units [u+1, u+NSLOTS), into a free
//      slot;
//   3. the prefetch target's units [0, NSLOTS), into a free slot.
// A slot that is neither at or after some block's position in its turn nor
// the target's is dropped, with its unsent reads. Reads issue from the slot
// of lowest (not current, unit). A unit is one gather read of UNIT_ROWS rows'
// one-chunk segments, or two of 4 rows' 32 B segments (one per row parity).
//
// An async sparse WGMMA's B rows are 256 bytes apart, each holding the
// sparse block's two K slices: its unit, keyed also as sparse, is one gather
// of UNIT_ROWS / 2 rows' two-chunk segments, the BPU_SP blocks of step_n
// u * BPU_SP on, and a block goes out as VX_tcu_bbuf's sparse B row.
module VX_tcu_bbuf_stream import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID     = "",
    parameter         NUM_BANKS       = 4,
    parameter         BANK_ADDR_WIDTH = 12,
    parameter         BLOCK_SIZE      = `VX_CFG_NUM_TCU_BLOCKS
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] bbuf_stalls,
    output wire [PERF_CTR_BITS-1:0] lmem_reads,
`endif

    // Each block's turn epoch, and its uop when that streams B.
    input  wire [BLOCK_SIZE-1:0][TCU_STREAM_TE_W-1:0]        te,
    input  wire [BLOCK_SIZE-1:0]                             req_valid,
    input  wire [BLOCK_SIZE-1:0][TCU_SMEM_DESC_OFF_BITS-1:0] req_off,
    input  wire [BLOCK_SIZE-1:0][1:0]                        req_cd_nregs,
    input  wire [BLOCK_SIZE-1:0][3:0]                        req_step_k,
    input  wire [BLOCK_SIZE-1:0][3:0]                        req_step_n,
    input  wire [UUID_WIDTH-1:0]                             req_uuid,
`ifdef TCU_SP_STREAM_ENABLE
    input  wire [BLOCK_SIZE-1:0]                             req_sp,
`endif

    // The next WGMMA of the lowest block that has one, when its B streams.
    input  wire                              tg_valid,
    input  wire [TCU_STREAM_TE_W-1:0]        tg_te,
    input  wire [TCU_SMEM_DESC_OFF_BITS-1:0] tg_off,
    input  wire [1:0]                        tg_cd_nregs,
`ifdef TCU_SP_STREAM_ENABLE
    input  wire                              tg_sp,
`endif

    VX_mem_bus_if.master                     tcu_lmem_if,

    output wire [BLOCK_SIZE-1:0]             bbuf_ready,
    output wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] bbuf_rs2_data
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam NSLOTS          = TCU_STREAM_BSLOTS;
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
    localparam UNIT_ROWS       = SEG32 ? 8 : LMEM_SWZ_ROWS;
    localparam BPU             = UNIT_ROWS / TCU_TC_N;        // blocks per unit
    localparam LG_BPU          = $clog2(BPU);
    localparam UNIT_WORDS      = UNIT_ROWS * SEG_WORDS;
    localparam BLK_WORDS       = TCU_WG_B_BLOCK_SIZE;
    localparam LG_BLK_WORDS    = $clog2(BLK_WORDS);
    localparam LG_B_SUB_BLOCKS = $clog2(TCU_WG_B_SUB_BLOCKS);
    localparam NREADS          = UNIT_ROWS / GATHER_ROWS;
    localparam RD_W            = `UP($clog2(NREADS));
    localparam CNT_W           = $clog2(NREADS + 1);
    localparam K_STEPS         = TCU_WG_K_STEPS;
    localparam U_W             = 6;                           // units of a WGMMA: up to 2 x 16 / 1, plus a window
    localparam BLK_W           = 5;                           // block index k * N_STEPS + n
    localparam SP_ROWS         = UNIT_ROWS / 2;               // a sparse unit's rows
    localparam BPU_SP          = `MAX(SP_ROWS / TCU_TC_N, 1);
    localparam LG_BPU_SP       = $clog2(BPU_SP);

    `STATIC_ASSERT (SEG32 ? (BANK_ROW_WORDS * 4 == 128) : (SEG_WORDS * 4 == LMEM_SWZ_SEG_BYTES && LG_ROW <= 7 && GATHER_ROWS >= 2),
        ("streaming B buffer needs one swizzle chunk per row segment, or 32 B segments on a 128-byte LMEM row"))
    `STATIC_ASSERT (TCU_TC_N <= UNIT_ROWS && (UNIT_ROWS % TCU_TC_N) == 0, ("a streaming B unit holds whole blocks of TC_N rows"))
    `STATIC_ASSERT (K_STEPS == 1 || K_STEPS == 2, ("the B block index assumes K_STEPS of 1 or 2"))
    `STATIC_ASSERT (((8 * TCU_NT) / TCU_WG_TILE_M) / TCU_TC_N == 4, ("the B block index assumes N_STEPS = 4 << cd_nregs"))
    `STATIC_ASSERT (TCU_WG_B_SUB_BLOCKS * BLK_WORDS <= TCU_WG_RS2_WIDTH, ("a B block must fit the rs2 bus"))
    `STATIC_ASSERT (SLOT_W + RD_W <= TCU_LMEM_TAG_VALUE_W, ("LMEM tag too narrow for {read, slot}"))

`ifdef TCU_SP_STREAM_ENABLE
    localparam bit SP_OK = !SEG32 && (SP_ROWS >= TCU_TC_N) && ((SP_ROWS % TCU_TC_N) == 0)
                        && (SEG_WORDS == TCU_TC_K) && (TCU_WG_B_BLOCK_SIZE_SP <= TCU_WG_RS2_WIDTH);
    wire [BLOCK_SIZE-1:0] r_sp = req_sp;
    wire                  t_sp = tg_sp;
`else
    localparam bit SP_OK = 1'b0;
    wire [BLOCK_SIZE-1:0] r_sp = '0;
    wire                  t_sp = 1'b0;
`endif

    // First unit row of read g (see VX_tcu_abuf_stream).
    function automatic logic [BANK_ADDR_WIDTH-1:0] rd_row_off(input logic [RD_W-1:0] g);
        if (SEG32) begin
            rd_row_off = BANK_ADDR_WIDTH'(g[0]);
        end else begin
            rd_row_off = '0;
        end
    endfunction

    // Block index k * N_STEPS + n, N_STEPS = 4 << cd_nregs (k is 0 or 1).
    function automatic logic [BLK_W-1:0] blk_of(input logic [1:0] cdn, input logic k, input logic [3:0] n);
        logic kb;
        kb = (K_STEPS == 2) ? k : 1'b0;
        case (cdn)
            2'd0:    blk_of = {2'b0, kb, n[1:0]};
            2'd1:    blk_of = {1'b0, kb, n[2:0]};
            default: blk_of = {kb, n[3:0]};
        endcase
    endfunction

    // Units of a WGMMA.
    function automatic logic [U_W-1:0] n_units_of(input logic [1:0] cdn, input logic sp);
        if (sp) begin
            case (cdn)
                2'd0:    n_units_of = U_W'(4  / BPU_SP);
                2'd1:    n_units_of = U_W'(8  / BPU_SP);
                default: n_units_of = U_W'(16 / BPU_SP);
            endcase
        end else begin
            case (cdn)
                2'd0:    n_units_of = U_W'((4  * K_STEPS) / BPU);
                2'd1:    n_units_of = U_W'((8  * K_STEPS) / BPU);
                default: n_units_of = U_W'((16 * K_STEPS) / BPU);
            endcase
        end
    endfunction

    // Byte offset of unit u's first row and K slice: its first block (k, n)
    // starts at row n * TC_N and word k * FEDP_K of a slab with 128 B rows.
    function automatic logic [OFF_W-1:0] unit_byte(input logic [OFF_W-1:0] off, input logic [U_W-1:0] u, input logic [1:0] cdn);
        logic [BLK_W-1:0] b;
        logic [3:0]       n;
        logic             k;
        b = BLK_W'(u << LG_BPU);
        case (cdn)
            2'd0:    begin k = b[2]; n = 4'(b[1:0]); end
            2'd1:    begin k = b[3]; n = 4'(b[2:0]); end
            default: begin k = b[4]; n = b[3:0];     end
        endcase
        if (K_STEPS == 1) begin
            k = 1'b0;
        end
        unit_byte = off + OFF_W'(k) * OFF_W'(SEG_WORDS * 4) + ((OFF_W'(n) * OFF_W'(TCU_TC_N)) << 7);
    endfunction

    // A sparse unit's first row: block u * BPU_SP's, rows 256 bytes apart.
    function automatic logic [OFF_W-1:0] unit_byte_sp(input logic [OFF_W-1:0] off, input logic [U_W-1:0] u);
        unit_byte_sp = off + ((OFF_W'(u) * OFF_W'(BPU_SP * TCU_TC_N)) << 8);
    endfunction

    // -----------------------------------------------------------------------
    // Request decode
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0][BLK_W-1:0] req_blk;
    wire [BLOCK_SIZE-1:0][U_W-1:0]   req_u;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_dec
        assign req_blk[b] = blk_of(req_cd_nregs[b], req_step_k[b][0], req_step_n[b]);
        assign req_u[b]   = r_sp[b] ? U_W'(req_step_n[b] >> LG_BPU_SP) : U_W'(req_blk[b] >> LG_BPU);
        `UNUSED_VAR (req_step_k[b][3:1])
        if (K_STEPS == 1) begin : g_k_unused
            `UNUSED_VAR (req_step_k[b][0])
        end
    end

    // The lowest presenting block.
    logic                          rep_valid;
    logic [`UP($clog2(BLOCK_SIZE))-1:0] rep;
    always_comb begin
        rep_valid = 1'b0;
        rep       = '0;
        for (int b = BLOCK_SIZE-1; b >= 0; --b) begin
            if (req_valid[b]) begin
                rep_valid = 1'b1;
                rep       = $bits(rep)'(b);
            end
        end
    end

    // -----------------------------------------------------------------------
    // Slot state and the blocks' positions
    // -----------------------------------------------------------------------

    logic [NSLOTS-1:0]                      live_r;
    logic [NSLOTS-1:0][TE_W-1:0]            te_r;
    logic [NSLOTS-1:0][OFF_W-1:0]           off_r;
    logic [NSLOTS-1:0][1:0]                 cdn_r;
    logic [NSLOTS-1:0][U_W-1:0]             unit_r;
    logic [NSLOTS-1:0][CNT_W-1:0]           sent_r;
    logic [NSLOTS-1:0][CNT_W-1:0]           got_r;
    logic [NSLOTS-1:0][CNT_W-1:0]           pend_r;
    logic [NSLOTS-1:0][BANK_ADDR_WIDTH-1:0] row0_r;
    logic [NSLOTS-1:0][KEY_W-1:0]           c0_r;
    logic [NSLOTS-1:0]                      sp_r;
    logic [NSLOTS-1:0][CNT_W-1:0]           nrd_r;

    logic [BLOCK_SIZE-1:0]             pos_valid_r;
    logic [BLOCK_SIZE-1:0][TE_W-1:0]   pos_te_r;
    logic [BLOCK_SIZE-1:0][OFF_W-1:0]  pos_off_r;
    logic [BLOCK_SIZE-1:0][1:0]        pos_cdn_r;
    logic [BLOCK_SIZE-1:0][U_W-1:0]    pos_unit_r;

    // The positions include this cycle's uops. Each slot's match with a
    // block is formed both ways, with the block's uop (own_b, req_u) and with
    // its registered position, and req_valid picks one last: it is the
    // latest input.
    // A slot is kept by its (te, offset, cd_nregs) at a block's position, or
    // with its sparse key too as the target's; a uop's own with its sparse key.
    logic [NSLOTS-1:0][BLOCK_SIZE-1:0] own_b, exact_b;
    logic [NSLOTS-1:0] cur, kept, is_tg, alive, done, idle, free, exact, evict_ok, rep_own;
    always_comb begin
        for (int i = 0; i < NSLOTS; ++i) begin
            cur[i]  = 1'b0;
            kept[i] = 1'b0;
            for (int b = 0; b < BLOCK_SIZE; ++b) begin
                automatic logic at_q = pos_valid_r[b] && (te_r[i] == pos_te_r[b]) && (off_r[i] == pos_off_r[b])
                                    && (cdn_r[i] == pos_cdn_r[b]);
                automatic logic kept_q = at_q && (pos_te_r[b] == te[b]) && (unit_r[i] >= pos_unit_r[b]);
                own_b[i][b] = (te_r[i] == te[b]) && (off_r[i] == req_off[b]) && (cdn_r[i] == req_cd_nregs[b]);
                cur[i]  |= req_valid[b] ? own_b[i][b] : at_q;
                kept[i] |= req_valid[b] ? (own_b[i][b] && (unit_r[i] >= req_u[b])) : kept_q;
            end
            is_tg[i] = tg_valid && (te_r[i] == tg_te) && (off_r[i] == tg_off) && (cdn_r[i] == tg_cd_nregs)
                    && (sp_r[i] == t_sp);
            alive[i] = live_r[i] && (kept[i] || is_tg[i]);
            done[i]  = (got_r[i] == nrd_r[i]);
            idle[i]  = (pend_r[i] == '0);
            free[i]  = !alive[i] && idle[i];
            for (int b = 0; b < BLOCK_SIZE; ++b) begin
                exact_b[i][b] = req_valid[b] && alive[i] && own_b[i][b] && (sp_r[i] == r_sp[b]) && (unit_r[i] == req_u[b]);
            end
            exact[i]    = |exact_b[i];
            evict_ok[i] = alive[i] && idle[i] && !exact[i];
            rep_own[i]  = alive[i] && own_b[i][rep] && (sp_r[i] == r_sp[rep]);
        end
    end

    // Each block's unit, once all its reads have returned.
    logic [BLOCK_SIZE-1:0]             hit_valid;
    logic [BLOCK_SIZE-1:0]             need_miss;
    logic [BLOCK_SIZE-1:0][SLOT_W-1:0] hit_slot;
    always_comb begin
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            automatic logic any = 1'b0;
            hit_valid[b] = 1'b0;
            hit_slot[b]  = '0;
            for (int i = 0; i < NSLOTS; ++i) begin
                any |= exact_b[i][b];
                if (exact_b[i][b] && done[i]) begin
                    hit_valid[b] = 1'b1;
                    hit_slot[b]  = SLOT_W'(i);
                end
            end
            need_miss[b] = req_valid[b] && !any;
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

    // The lowest block missing its unit.
    logic                               need_valid;
    logic [`UP($clog2(BLOCK_SIZE))-1:0] need_blk;
    always_comb begin
        need_valid = 1'b0;
        need_blk   = '0;
        for (int b = BLOCK_SIZE-1; b >= 0; --b) begin
            if (need_miss[b]) begin
                need_valid = 1'b1;
                need_blk   = $bits(need_blk)'(b);
            end
        end
    end

    // The first unit missing from the lowest block's window and from the
    // target's.
    wire [U_W-1:0] rep_u      = req_u[rep];
    wire [U_W-1:0] rep_nunits = n_units_of(req_cd_nregs[rep], r_sp[rep]);
    wire [U_W-1:0] tg_nunits  = n_units_of(tg_cd_nregs, t_sp);
    logic           win_found, tgu_found;
    logic [U_W-1:0] win_u, tg_u;
    always_comb begin
        win_found = 1'b0;
        tgu_found = 1'b0;
        win_u     = '0;
        tg_u      = '0;
        for (int d = NSLOTS-1; d >= 1; --d) begin
            automatic logic [U_W-1:0] u = rep_u + U_W'(d);
            automatic logic present = 1'b0;
            for (int i = 0; i < NSLOTS; ++i) begin
                present |= rep_own[i] && (unit_r[i] == u);
            end
            if ((u < rep_nunits) && !present) begin
                win_found = 1'b1;
                win_u     = u;
            end
        end
        for (int d = NSLOTS-1; d >= 0; --d) begin
            automatic logic present = 1'b0;
            for (int i = 0; i < NSLOTS; ++i) begin
                present |= alive[i] && is_tg[i] && (unit_r[i] == U_W'(d));
            end
            if ((U_W'(d) < tg_nunits) && !present) begin
                tgu_found = 1'b1;
                tg_u      = U_W'(d);
            end
        end
    end

    logic              alloc_valid;
    logic [SLOT_W-1:0] alloc_slot;
    logic [TE_W-1:0]   alloc_te;
    logic [OFF_W-1:0]  alloc_off;
    logic [1:0]        alloc_cdn;
    logic [U_W-1:0]    alloc_unit;
    logic              alloc_sp;
    always_comb begin
        alloc_valid = 1'b0;
        alloc_slot  = free_slot;
        alloc_te    = te[rep];
        alloc_off   = req_off[rep];
        alloc_cdn   = req_cd_nregs[rep];
        alloc_unit  = win_u;
        alloc_sp    = r_sp[rep];
        if (need_valid) begin
            alloc_valid = any_free || any_evict;
            alloc_slot  = any_free ? free_slot : evict_slot;
            alloc_te    = te[need_blk];
            alloc_off   = req_off[need_blk];
            alloc_cdn   = req_cd_nregs[need_blk];
            alloc_unit  = req_u[need_blk];
            alloc_sp    = r_sp[need_blk];
        end else if (rep_valid && win_found) begin
            alloc_valid = any_free;
        end else if (tg_valid && tgu_found) begin
            alloc_valid = any_free;
            alloc_te    = tg_te;
            alloc_off   = tg_off;
            alloc_cdn   = tg_cd_nregs;
            alloc_unit  = tg_u;
            alloc_sp    = t_sp;
        end
    end

    wire [OFF_W-1:0] alloc_byte = alloc_sp ? unit_byte_sp(alloc_off, alloc_unit)
                                           : unit_byte(alloc_off, alloc_unit, alloc_cdn);

    // -----------------------------------------------------------------------
    // Read issue
    // -----------------------------------------------------------------------

    // The slot allocated this cycle does not issue: only an eviction can take
    // an alive slot (see VX_tcu_abuf_stream).
    logic [NSLOTS-1:0] evict_oh;
    always_comb begin
        for (int i = 0; i < NSLOTS; ++i) begin
            evict_oh[i] = evict_ok[i];
            for (int j = i + 1; j < NSLOTS; ++j) begin
                evict_oh[i] &= !evict_ok[j];
            end
        end
    end
    logic [NSLOTS-1:0] iss_cand;
    always_comb begin
        for (int i = 0; i < NSLOTS; ++i) begin
            iss_cand[i] = alive[i] && (sent_r[i] != nrd_r[i])
                       && !(need_valid && !any_free && evict_oh[i]);
        end
    end

    // The slot of lowest (not current, unit), the lowest such slot on a tie.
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

    // Each slot's next read, from registered state only (see VX_tcu_abuf_stream).
    logic [NSLOTS-1:0][RD_W-1:0]                         slot_rd;
    logic [NSLOTS-1:0][BANK_ADDR_WIDTH-1:0]              slot_row;
    logic [NSLOTS-1:0][NUM_BANKS-1:0][`VX_CFG_XLEN-1:0] slot_addrs;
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
                // sparse: chunk p holds row j's segment s, p ^ c0 = s ^ (t0 + 2j)
                if (SP_OK && sp_r[i]) begin
                    automatic logic [KEY_W-1:0] t0 = KEY_W'(slot_row[i] >> LG_RPT);
                    automatic logic [KEY_W-1:0] x  = KEY_W'(b / BANKS_PER_SEG) ^ c0_r[i];
                    automatic logic [KEY_W-1:0] sg = KEY_W'(x[0] ^ t0[0]);
                    automatic logic [KEY_W-1:0] j2 = (x ^ sg) - t0;
                    automatic logic [BANK_ADDR_WIDTH-1:0] roff = BANK_ADDR_WIDTH'(j2) << LG_RPT;
                    slot_addrs[i][b] = `VX_CFG_XLEN'(slot_row[i] + roff);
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

    // Row j's segment (see VX_tcu_abuf_stream).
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

    // Unit word (row r, k) = r * FEDP_K + k; row r comes from read RD_OF_ROW
    // as its row J_OF_ROW. A sparse unit's word (row j, s * FEDP_K + k) =
    // j * 2 * FEDP_K + s * FEDP_K + k: the segment at chunk c0 ^ s ^ (row + 2j).
    wire rsp_sp = SP_OK && sp_r[rsp_slot];
    wire [UNIT_WORDS-1:0][31:0] st_wdata;
    wire [UNIT_WORDS-1:0]       st_wren;
    for (genvar w = 0; w < UNIT_WORDS; ++w) begin : g_st_wr
        localparam ROW       = w / SEG_WORDS;
        localparam K         = w % SEG_WORDS;
        localparam RD_OF_ROW = SEG32 ? (ROW % 2) : 0;
        localparam J_OF_ROW  = SEG32 ? (ROW / 2) : ROW;
        localparam SP_J      = w / (2 * SEG_WORDS);
        localparam SP_S      = (w / SEG_WORDS) % 2;
        wire [KEY_W-1:0] sp_p = rsp_c0 ^ KEY_W'(SP_S) ^ (rsp_row + KEY_W'(2 * SP_J));
        wire [31:0] sp_word = rsp_words[int'(sp_p) * SEG_WORDS + K];
        assign st_wren[w]  = (int'(rsp_rd) == RD_OF_ROW);
        assign st_wdata[w] = rsp_sp ? sp_word : g_rows[J_OF_ROW][K];
    end

    // One read port per block. A block's words go out where VX_tcu_bbuf's B row
    // holds them: block (step_n % B_SUB_BLOCKS) of the bus, word j * FEDP_K + k.
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_ports
        wire [UNIT_WORDS-1:0][31:0] st_rdata;

        VX_dp_ram #(
            .DATAW   (UNIT_WORDS * 32),
            .SIZE    (NSLOTS),
            .WRENW   (UNIT_WORDS),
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
            .raddr (hit_slot[b]),
            .rdata (st_rdata)
        );

        wire [`UP(LG_BPU)-1:0] bi = `UP(LG_BPU)'(req_blk[b] & BLK_W'(BPU - 1));
        wire [`UP(LG_B_SUB_BLOCKS)-1:0] sub = `UP(LG_B_SUB_BLOCKS)'(req_step_n[b] & 4'(TCU_WG_B_SUB_BLOCKS - 1));
        if (LG_BPU == 0) begin : g_bi_unused
            `UNUSED_VAR (bi)
        end
        if (LG_B_SUB_BLOCKS == 0) begin : g_sub_unused
            `UNUSED_VAR (sub)
        end

        // Every (sub-block, block in unit) pair at its fixed positions, the
        // pair selected by a one-hot: an AND-OR on the read data, with no
        // variable write index.
        localparam NSUB = (LG_B_SUB_BLOCKS == 0) ? 1 : TCU_WG_B_SUB_BLOCKS;
        localparam NBI  = (LG_BPU == 0) ? 1 : BPU;
        logic [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] rs2_mux;
        always_comb begin
            rs2_mux = '0;
            for (int s = 0; s < NSUB; ++s) begin
                for (int u = 0; u < NBI; ++u) begin
                    automatic logic sel = ((LG_B_SUB_BLOCKS == 0) || (int'(sub) == s))
                                       && ((LG_BPU == 0) || (int'(bi) == u));
                    for (int j = 0; j < TCU_TC_N; ++j) begin
                        for (int k = 0; k < SEG_WORDS; ++k) begin
                            rs2_mux[(s << LG_BLK_WORDS) + j * SEG_WORDS + k] |=
                                {`VX_CFG_XLEN{sel}} & `VX_CFG_XLEN'(st_rdata[(u * TCU_TC_N + j) * SEG_WORDS + k]);
                        end
                    end
                end
            end
        end
        // sparse: column j's word 2z + c of block bi at z * 2 * TC_N + j * 2 + c
        logic [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] rs2_sp;
        always_comb begin
            rs2_sp = '0;
            for (int u = 0; u < BPU_SP; ++u) begin
                automatic logic sel = (BPU_SP == 1) || (int'(req_step_n[b]) % BPU_SP == u);
                for (int j = 0; j < TCU_TC_N; ++j) begin
                    for (int kk = 0; kk < 2 * SEG_WORDS; ++kk) begin
                        automatic int dst = (kk / 2) * TCU_TC_N * 2 + j * 2 + (kk % 2);
                        automatic int src = (u * TCU_TC_N + j) * 2 * SEG_WORDS + kk;
                        if (SP_OK && (dst < TCU_WG_RS2_WIDTH) && (src < UNIT_WORDS)) begin
                            rs2_sp[dst] |= {`VX_CFG_XLEN{sel}} & `VX_CFG_XLEN'(st_rdata[src]);
                        end
                    end
                end
            end
        end
        assign bbuf_rs2_data[b] = r_sp[b] ? rs2_sp : rs2_mux;
        assign bbuf_ready[b]    = !req_valid[b] || hit_valid[b];
    end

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
            pos_valid_r <= '0;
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
            pos_valid_r <= pos_valid_r | req_valid;
        end
        for (int i = 0; i < NSLOTS; ++i) begin
            if (alloc_valid && (alloc_slot == SLOT_W'(i))) begin
                te_r[i]   <= alloc_te;
                off_r[i]  <= alloc_off;
                cdn_r[i]  <= alloc_cdn;
                unit_r[i] <= alloc_unit;
                sp_r[i]   <= alloc_sp;
                nrd_r[i]  <= alloc_sp ? CNT_W'(1) : CNT_W'(NREADS);
                row0_r[i] <= BANK_ADDR_WIDTH'(alloc_byte >> LG_ROW);
                c0_r[i]   <= KEY_W'(alloc_byte >> LG_SEG);
            end
        end
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            if (req_valid[b]) begin
                pos_te_r[b]   <= te[b];
                pos_off_r[b]  <= req_off[b];
                pos_cdn_r[b]  <= req_cd_nregs[b];
                pos_unit_r[b] <= req_u[b];
            end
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
            if (|(req_valid & ~bbuf_ready))
                stall_ctr_r <= stall_ctr_r + PERF_CTR_BITS'(1);
            if (iss_fire)
                reads_ctr_r <= reads_ctr_r + PERF_CTR_BITS'(1);
        end
    end
    assign bbuf_stalls = stall_ctr_r;
    assign lmem_reads  = reads_ctr_r;
`endif

`ifdef DBG_TRACE_TCU
    always @(posedge clk) begin
        if (!reset) begin
            if (alloc_valid)
                `TRACE(3, ("%t: %s sbbuf: alloc slot=%0d te=%0d off=0x%0h cdn=%0d unit=%0d\n",
                    $time, INSTANCE_ID, alloc_slot, alloc_te, alloc_off, alloc_cdn, alloc_unit))
            if (iss_fire)
                `TRACE(3, ("%t: %s sbbuf: rd_req slot=%0d read=%0d row=0x%0h\n",
                    $time, INSTANCE_ID, iss_slot, iss_rd, iss_row))
            if (rsp_fire)
                `TRACE(3, ("%t: %s sbbuf: rd_rsp slot=%0d read=%0d live=%0d\n",
                    $time, INSTANCE_ID, rsp_slot, rsp_rd, live_r[rsp_slot]))
        end
    end
`endif

    `RUNTIME_ASSERT (~(alloc_valid && SEG32 && alloc_byte[4]),
        ("%t: *** %s: streaming B needs 32-byte aligned row segments", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~(alloc_valid && alloc_sp && (!SP_OK || alloc_byte[LG_SEG])),
        ("%t: *** %s: streamed sparse B needs one-chunk segments in pairs, %0d rows a gather", $time, INSTANCE_ID, SP_ROWS))

endmodule

`endif // VX_CFG_TCU_STREAM_ENABLE
