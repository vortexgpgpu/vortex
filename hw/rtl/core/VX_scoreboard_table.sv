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

// One warp's in-use register table: registers are reserved when the staged
// instruction issues and released at writeback; operands_ready tells whether
// the staged instruction can issue next cycle.
//
// The registers in use are held one of two ways, by SB_ENTRIES (K) and
// SB_SECTOR (S):
//  - in-use bits, one per register, when K * S covers every register (or K
//    is 0): the table is direct-mapped and each sector's entry is its bits;
//  - otherwise an in-flight table of K entries, each an aligned sector of S
//    registers {tag, a pending bit per register}. Writes in flight to one
//    sector share its entry, which frees when its last write is back. The
//    pending bits are exact per register, so the table stalls only when a
//    write to a sector without an entry finds every entry in use.
// K and S come from the register count (SB_TABLE_SIZE and SB_TABLE_SECTOR in
// VX_gpu_pkg.sv): direct-mapped up to 128 registers, a table sized to never
// fill on the regression suite above.
module VX_scoreboard_table import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    // the in-flight table's entries and registers per entry
    parameter SB_ENTRIES = SB_TABLE_SIZE,
    parameter SB_SECTOR  = SB_TABLE_SECTOR
) (
    input wire              clk,
    input wire              reset,

    input wire [ISSUE_WIS_W-1:0] wid,

    input wire [NUM_EX_UNITS-1:0] fu_goingfull,

    // the ibuffer's instruction entering staging
    input wire              ibf_valid,
    input wire              ibf_ready,
    input ibuffer_t         ibf_data,

    // the staged instruction
    input wire              stg_valid,
    input wire              stg_ready,
    input ibuffer_t         stg_data,

    // writeback
    input wire              wb_valid,
    input wire              wb_eop,
    input wire              wb_wb,
    input wire [NUM_REGS_BITS-1:0] wb_rd,
`ifdef WB_GROUP_ENABLE
    // log2 of the registers of the group written from wb_rd
    input wire [WB_CNT_BITS-1:0] wb_grp,
`endif
    // wb_rd decoded, shared by every warp's table
    input wire [NUM_REGS-1:0] wb_rd_onehot,
    input wire [NUM_XREGS-1:0] wb_wr_xregs,
    input wire [PC_BITS-1:0] wb_PC,
    input wire [`VX_CFG_SIMD_WIDTH-1:0] wb_tmask,
    input wire [UUID_WIDTH-1:0] wb_uuid,

    output wire             operands_ready
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_VAR ({ibf_data.uuid, ibf_data.wid, ibf_data.cta_id, ibf_data.tmask, ibf_data.PC, ibf_data.op_type,
                  ibf_data.op_args, ibf_data.bytesel, ibf_data.fu_lock, ibf_data.fu_unlock})
    `UNUSED_VAR ({stg_data.wid, stg_data.cta_id, stg_data.op_type, stg_data.op_args, stg_data.bytesel,
                  stg_data.used_rs, stg_data.fu_lock, stg_data.fu_unlock})
`ifndef SIMULATION
    `UNUSED_VAR ({wid, stg_data.uuid, stg_data.tmask, stg_data.PC, wb_PC, wb_tmask, wb_uuid})
`endif

    localparam NUM_OPDS     = NUM_SRC_OPDS + 1;
    // The xregs below XREG_ACC are exclusive bits; XREG_ACC is a count.
    localparam XREG_ACC     = NUM_XREGS - 1;
    localparam FFLAGS_CNT_W = 6;
    `STATIC_ASSERT (XREG_FFLAGS_ACC == XREG_ACC, ("invalid parameter: XREG_FFLAGS_ACC must be the last xreg"))

    // an in-flight table, or the in-use bits when its entries cover every register
    localparam SB_TABLE     = (SB_ENTRIES != 0) && (SB_ENTRIES * SB_SECTOR < NUM_REGS);

    reg [XREG_ACC-1:0]     inuse_xregs, inuse_xregs_n;
    reg [FFLAGS_CNT_W-1:0] fflags_cnt;

    wire ibuffer_fire = ibf_valid && ibf_ready;
    wire staging_fire = stg_valid && stg_ready;

    wire writeback_fire = wb_valid && wb_eop;

    wire [NUM_OPDS-1:0] [NUM_REGS_BITS-1:0] ibf_opds, stg_opds;
    assign ibf_opds = {ibf_data.rs3, ibf_data.rs2, ibf_data.rs1, ibf_data.rd};
    assign stg_opds = {stg_data.rs3, stg_data.rs2, stg_data.rs1, stg_data.rd};

    wire [NUM_OPDS-1:0] ibf_used_rs = {ibf_data.used_rs, ibf_data.wb};

    // Special-register dependency masks
    wire [XREG_ACC-1:0] ibf_xregs_mask = ibf_data.rd_xregs[XREG_ACC-1:0] | ibf_data.wr_xregs[XREG_ACC-1:0];
    wire [XREG_ACC-1:0] stg_xregs_mask = stg_data.rd_xregs[XREG_ACC-1:0] | stg_data.wr_xregs[XREG_ACC-1:0];

    // Writeback release feeds wb_inuse_xregs; the staging reserve is added on
    // top to form the next state, inuse_xregs_n.
    reg [XREG_ACC-1:0] wb_inuse_xregs;
    always @(*) begin
        wb_inuse_xregs = inuse_xregs;
        if (writeback_fire) begin
            wb_inuse_xregs &= ~wb_wr_xregs[XREG_ACC-1:0]; // release special regs
        end
    end

`ifdef WB_GROUP_ENABLE
    // A register group names rd and the registers after it, aligned:
    // a register is in a group when it matches rd above the group's low bits.
    function automatic logic [1:0] grp_low(input logic [WB_CNT_BITS-1:0] grp);
        return (grp == 2) ? 2'b11 : ((grp == 1) ? 2'b01 : 2'b00);
    endfunction
    wire [1:0] ibf_grp_low = grp_low(bytesel_grp(ibf_data.bytesel));
    wire [1:0] stg_grp_low = grp_low(bytesel_grp(stg_data.bytesel));
    wire [1:0] wb_grp_low  = grp_low(wb_grp);
`endif

    always @(*) begin
        inuse_xregs_n = wb_inuse_xregs;
        if (staging_fire) begin
            inuse_xregs_n |= stg_data.wr_xregs[XREG_ACC-1:0]; // reserve special regs
        end
    end

    // In-flight fflags writers: counted up at issue and down at their
    // writeback. A reader of fflags waits for the count to drain.
    wire fflags_inc  = staging_fire && stg_data.wr_xregs[XREG_FFLAGS_ACC];
    wire fflags_dec  = writeback_fire && wb_wr_xregs[XREG_FFLAGS_ACC];
    wire fflags_busy = (| fflags_cnt[FFLAGS_CNT_W-1:1]) || (fflags_cnt[0] && ~fflags_dec);
    // A full count holds the next fflags writer: full now, or one short of
    // it when the staged writer issues this cycle. The writers in flight
    // release it at writeback, and none of them waits on the held one.
    wire fflags_full = & fflags_cnt;
    wire fflags_near = & fflags_cnt[FFLAGS_CNT_W-1:1];

    // fflags_inc follows the issue arbitration (staging_fire), so both of its
    // outcomes are counted from the count and the writeback alone and it only
    // selects one, as operands_ready_n does below.
    wire [FFLAGS_CNT_W-1:0] fflags_cnt_inc  = fflags_dec ? fflags_cnt : (fflags_cnt + FFLAGS_CNT_W'(1));
    wire [FFLAGS_CNT_W-1:0] fflags_cnt_hold = fflags_dec ? (fflags_cnt - FFLAGS_CNT_W'(1)) : fflags_cnt;
    wire [FFLAGS_CNT_W-1:0] fflags_cnt_n    = fflags_inc ? fflags_cnt_inc : fflags_cnt_hold;

    // Readiness folds data hazards and FU-congestion into one flop; FU-lock
    // is enforced downstream by masking the arbiter requests.
    //
    // Whether this warp issues this cycle is decided by the out_arb grant,
    // which depends on every warp's operands_ready_r. Computing readiness
    // after that decision puts the whole arbitration in front of a
    // NUM_REGS-wide hazard reduction. Instead readiness is evaluated for both
    // instrs that can be staged next cycle, from state that does not depend
    // on the grant, and the staging register's enable (ibf_ready: staging is
    // empty or fires) only selects:
    //   enter: the ibuffer instr moves in, behind the rd and xregs the staged
    //          instr reserves when it fires
    //   keep:  staging keeps its instr
    // Whenever an instr is staged next cycle the flop gets the value a
    // post-grant evaluation would; with staging empty it is not read.
    //
    // Only the ibuffer instr reads the table: each operand reads its in-use
    // bit by index and compares its index with this cycle's release, which is
    // shallower than reducing the operand masks against the whole released
    // set. The staged instr's busy bits are latched (below).
    wire wb_release = writeback_fire && wb_wb;
    wire [NUM_OPDS-1:0] ibf_opd_busy, stg_opd_busy;
    // The ibuffer instr's write needs a table entry it will not find next
    // cycle (ibf_full), and the staged instr's still does (stg_full).
    wire ibf_full, stg_full;
`ifdef SIMULATION
    wire wb_rd_inuse; // the written-back register is in use
`endif
`ifdef WB_GROUP_ENABLE
    // An operand is busy when a register of its group (a group's rd: its
    // aligned group; any other operand: itself) is in use and this cycle's
    // writeback, whose own group is aligned too, does not release it. Both
    // groups lie in one aligned nibble of registers.
    localparam NIB_BITS = NUM_REGS_BITS - 2;
    function automatic logic low_match(input logic [1:0] a, input logic [1:0] b, input logic [1:0] low);
        return ((a ^ b) & ~low) == '0;
    endfunction
    // the registers of a nibble in the aligned group of r_lo
    function automatic logic [3:0] grp_sel(input logic [1:0] r_lo, input logic [1:0] low);
        logic [3:0] sel;
        for (integer k = 0; k < 4; ++k) begin
            sel[k] = low_match(2'(k), r_lo, low);
        end
        return sel;
    endfunction
    wire [3:0] wb_sel = grp_sel(wb_rd[1:0], wb_grp_low);
    // per operand, its group's registers still in use after this cycle's release
    wire [NUM_OPDS-1:0][3:0] ibf_opd_nib;
`endif

    if (SB_TABLE) begin : g_table
        `UNUSED_VAR (wb_rd_onehot)
        // An entry holds an aligned sector: tag_r is its register number
        // above the sector bits, pend_r a bit per register of the sector
        // with a write in flight. An entry is free when no bit is set, and a
        // sector has at most one entry with bits set.
        localparam SEC_BITS = `CLOG2(SB_SECTOR);
        localparam TAG_BITS = NUM_REGS_BITS - SEC_BITS;
        `STATIC_ASSERT (SB_SECTOR >= 4 && (1 << SEC_BITS) == SB_SECTOR,
            ("invalid parameter: the scoreboard's table sectors are a power of two of at least 4 registers"))

        reg [SB_ENTRIES-1:0][TAG_BITS-1:0]  tag_r;
        reg [SB_ENTRIES-1:0][SB_SECTOR-1:0] pend_r;
        reg [SB_ENTRIES-1:0] live_r; // = an entry has a bit set

        // the registers of a sector in the aligned group (low: the group's
        // low register bits) of the register at offset off
        function automatic logic [SB_SECTOR-1:0] sec_sel(input logic [SEC_BITS-1:0] off, input logic [1:0] low);
            logic [SB_SECTOR-1:0] sel;
            for (integer k = 0; k < SB_SECTOR; ++k) begin
                sel[k] = ((SEC_BITS'(k) ^ off) & ~SEC_BITS'(low)) == '0;
            end
            return sel;
        endfunction
    `ifdef WB_GROUP_ENABLE
        wire [1:0] ibf_rd_low = ibf_grp_low;
        wire [1:0] stg_rd_low = stg_grp_low;
        wire [1:0] wb_low     = wb_grp_low;
    `else
        wire [1:0] ibf_rd_low = 2'b00;
        wire [1:0] stg_rd_low = 2'b00;
        wire [1:0] wb_low     = 2'b00;
    `endif

        // this cycle's release: the written-back group's bits in its sector
        wire [TAG_BITS-1:0]  wb_tag  = wb_rd[NUM_REGS_BITS-1:SEC_BITS];
        wire [SB_SECTOR-1:0] wb_ssel = sec_sel(wb_rd[SEC_BITS-1:0], wb_low);
        wire [SB_ENTRIES-1:0][SB_SECTOR-1:0] pend_rel;
        for (genvar k = 0; k < SB_ENTRIES; ++k) begin : g_pend_rel
            wire rel = wb_release && (tag_r[k] == wb_tag);
            assign pend_rel[k] = pend_r[k] & ~({SB_SECTOR{rel}} & wb_ssel);
        end

        // Each ibuffer operand compares its sector with every entry's tag and,
        // in parallel, reduces each entry's pending bits of its group less
        // this cycle's release of its sector; an entry whose tag matches
        // gives the operand's busy bits. A free entry has no bit set, so its
        // stale tag matches nothing in use.
        wire [SB_ENTRIES-1:0] ibf_rd_hit;
        for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_opd_busy
            wire [TAG_BITS-1:0] tag = ibf_opds[i][NUM_REGS_BITS-1:SEC_BITS];
            wire [SEC_BITS-1:0] off = ibf_opds[i][SEC_BITS-1:0];
            wire release_sec = wb_release && (tag == wb_tag);
            wire [SB_SECTOR-1:0] sel = {SB_SECTOR{ibf_used_rs[i]}} & sec_sel(off, (i == 0) ? ibf_rd_low : 2'b00)
                                     & ~({SB_SECTOR{release_sec}} & wb_ssel);
            wire [SB_ENTRIES-1:0] hit;
            for (genvar k = 0; k < SB_ENTRIES; ++k) begin : g_hit
                assign hit[k] = (tag_r[k] == tag);
            end
        `ifdef WB_GROUP_ENABLE
            // the operand's group lies in its nibble: its busy bits there
            wire [SB_SECTOR/4-1:0] nib_sel = (SB_SECTOR/4)'(1) << off[SEC_BITS-1:2];
            wire [3:0] sel_nib = sel[off[SEC_BITS-1:2] * 4 +: 4];
            reg [3:0] nib;
            always @(*) begin
                nib = '0;
                for (integer k = 0; k < SB_ENTRIES; ++k) begin
                    for (integer j = 0; j < SB_SECTOR / 4; ++j) begin
                        nib |= {4{hit[k] && nib_sel[j]}} & pend_r[k][j * 4 +: 4];
                    end
                end
            end
            assign ibf_opd_nib[i] = nib & sel_nib;
            assign ibf_opd_busy[i] = | ibf_opd_nib[i];
        `else
            wire [SB_ENTRIES-1:0] any;
            for (genvar k = 0; k < SB_ENTRIES; ++k) begin : g_any
                assign any[k] = (| (pend_r[k] & sel));
            end
            assign ibf_opd_busy[i] = (| (hit & any));
        `endif
            if (i == 0) begin : g_rd
                assign ibf_rd_hit = hit;
            end
        end

        // The staged instr's write sets its group's bits in its sector's
        // entry, or in the lowest free entry when the sector has none.
        wire [TAG_BITS-1:0]  stg_tag  = stg_opds[0][NUM_REGS_BITS-1:SEC_BITS];
        wire [SB_SECTOR-1:0] stg_ssel = sec_sel(stg_opds[0][SEC_BITS-1:0], stg_rd_low);
        wire [SB_ENTRIES-1:0] stg_match;
        for (genvar k = 0; k < SB_ENTRIES; ++k) begin : g_stg_match
            assign stg_match[k] = live_r[k] && (tag_r[k] == stg_tag);
        end
        wire stg_hit = (| stg_match);
        wire [SB_ENTRIES-1:0] free = ~live_r;
        wire [SB_ENTRIES-1:0] first_free;
        for (genvar k = 0; k < SB_ENTRIES; ++k) begin : g_first_free
            if (k == 0) begin : g_first
                assign first_free[k] = free[k];
            end else begin : g_next
                assign first_free[k] = free[k] && ~(| free[k-1:0]);
            end
        end
        wire [SB_ENTRIES-1:0] rsv_entry = stg_hit ? stg_match : first_free;
        wire rsv_fire = staging_fire && stg_data.wb;

        // the entries free after this cycle's release
        wire [SB_ENTRIES-1:0] free_rel;
        for (genvar k = 0; k < SB_ENTRIES; ++k) begin : g_free_rel
            assign free_rel[k] = ~(| pend_rel[k]);
        end

        // The staged instr's entry takes its sector's tag whether or not it
        // fires: the tag of an entry without a bit set is not read.
        wire stg_rsv = stg_valid && stg_data.wb;
        always @(posedge clk) begin
            for (integer k = 0; k < SB_ENTRIES; ++k) begin
                if (reset) begin
                    pend_r[k] <= '0;
                    live_r[k] <= 1'b0;
                end else begin
                    pend_r[k] <= pend_rel[k] | ({SB_SECTOR{rsv_fire && rsv_entry[k]}} & stg_ssel);
                    live_r[k] <= ~free_rel[k] || (rsv_fire && rsv_entry[k]);
                end
                if (stg_rsv && rsv_entry[k]) begin
                    tag_r[k] <= stg_tag;
                end
            end
        end

        // Table full. The entries free after this cycle's release, less the
        // one the staged instr takes when it fires, each case from state
        // alone and selected by the staged instr:
        wire free_any    = (| free_rel);
        wire free_match  = (| (free_rel & ~stg_match));  // it writes a sector with an entry
        wire free_other  = (| (free_rel & ~first_free)); // it takes the lowest free entry
        wire enter_free  = ~stg_rsv ? free_any : (stg_hit ? free_match : free_other);
        // The ibuffer instr, entering behind the staged one's fire, finds an
        // entry for its write when its sector has one now (an entry whose
        // last write is released this cycle is free next cycle, and the
        // staged instr does not take it unless it writes the same sector),
        // gets one from the staged instr's write, or finds one free.
        wire ibf_live = (| (ibf_rd_hit & live_r)) || (stg_rsv && (ibf_opds[0][NUM_REGS_BITS-1:SEC_BITS] == stg_tag));
        assign ibf_full = ibf_used_rs[0] && ~ibf_live && ~enter_free;
        // The staged instr, kept, finds one when its sector has one now or
        // one is free after this cycle's release.
        assign stg_full = stg_data.wb && ~stg_hit && ~free_any;

    `ifdef SIMULATION
        reg [SB_SECTOR-1:0] wb_pend;
        always @(*) begin
            wb_pend = '0;
            for (integer k = 0; k < SB_ENTRIES; ++k) begin
                wb_pend |= {SB_SECTOR{tag_r[k] == wb_tag}} & pend_r[k];
            end
        end
        assign wb_rd_inuse = wb_pend[wb_rd[SEC_BITS-1:0]];

        wire [SB_ENTRIES-1:0] pend_any;
        for (genvar k = 0; k < SB_ENTRIES; ++k) begin : g_pend_any
            assign pend_any[k] = (| pend_r[k]);
        end
        `RUNTIME_ASSERT(reset || (live_r == pend_any),
            ("scoreboard table liveness out of step: wid=%0d, live=%b, pending=%b", wid, live_r, pend_any))
        `RUNTIME_ASSERT(~rsv_fire || stg_hit || (| free),
            ("scoreboard table full at issue: wid=%0d, PC=0x%0h, rd=%0d (#%0d)",
                wid, to_fullPC(stg_data.PC), stg_data.rd, stg_data.uuid))
        `RUNTIME_ASSERT($onehot0(stg_match),
            ("scoreboard table holds a sector twice: wid=%0d, rd=%0d", wid, stg_data.rd))
        reg [SB_SECTOR-1:0] rsv_pend;
        always @(*) begin
            rsv_pend = '0;
            for (integer k = 0; k < SB_ENTRIES; ++k) begin
                rsv_pend |= {SB_SECTOR{rsv_entry[k]}} & pend_rel[k];
            end
        end
        `RUNTIME_ASSERT(~rsv_fire || ((rsv_pend & stg_ssel) == '0),
            ("scoreboard write over a pending register: wid=%0d, PC=0x%0h, rd=%0d (#%0d)",
                wid, to_fullPC(stg_data.PC), stg_data.rd, stg_data.uuid))
    `endif
    end else begin : g_bits
        `UNUSED_PARAM (SB_ENTRIES)
        reg [NUM_REGS-1:0] inuse_regs, inuse_regs_n;
        // Writeback release feeds wb_inuse_regs; the staging reserve is added
        // on top to form the next state, inuse_regs_n.
        reg [NUM_REGS-1:0] wb_inuse_regs;
        always @(*) begin
            wb_inuse_regs = inuse_regs;
            if (wb_release) begin
                wb_inuse_regs &= ~wb_rd_onehot; // release rd
            end
        end
    `ifdef WB_GROUP_ENABLE
        wire [3:0] stg_rd_grp = {{2{stg_grp_low[1]}}, stg_grp_low[0], 1'b1};
        // the staged instr's rd and its group
        wire [NUM_REGS-1:0] stg_rd_mask = NUM_REGS'(stg_rd_grp) << stg_data.rd;
    `else
        wire [NUM_REGS-1:0] stg_rd_mask = NUM_REGS'(1) << stg_data.rd;
    `endif
        always @(*) begin
            inuse_regs_n = wb_inuse_regs;
            if (staging_fire && stg_data.wb) begin
                inuse_regs_n |= stg_rd_mask; // reserve rd (and its register group)
            end
        end
        always @(posedge clk) begin
            if (reset) begin
                inuse_regs <= '0;
            end else begin
                inuse_regs <= inuse_regs_n;
            end
        end

        // Each operand reads its in-use bit by index and compares its index
        // with this cycle's release, which is shallower than reducing the
        // operand masks against the whole released set.
    `ifdef WB_GROUP_ENABLE
        // The register file is read a nibble at a time and only the low two
        // bits are matched per register, as deep as one register's check.
        wire [NUM_REGS/4-1:0][3:0] inuse_nibs = inuse_regs;
        for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_opd_busy
            wire [NIB_BITS-1:0] ibf_nib = ibf_opds[i][NUM_REGS_BITS-1:2];
            wire [1:0] ibf_low = (i == 0) ? ibf_grp_low : 2'b00;
            wire ibf_release = wb_release && (ibf_nib == wb_rd[NUM_REGS_BITS-1:2]);
            assign ibf_opd_nib[i] = {4{ibf_used_rs[i]}} & grp_sel(ibf_opds[i][1:0], ibf_low) & inuse_nibs[ibf_nib]
                                  & ~({4{ibf_release}} & wb_sel);
            assign ibf_opd_busy[i] = | ibf_opd_nib[i];
        end
    `else
        for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_opd_busy
            assign ibf_opd_busy[i] = ibf_used_rs[i] && inuse_regs[ibf_opds[i]]
                                  && ~(wb_release && (wb_rd == ibf_opds[i]));
        end
    `endif
        // the in-use bits cover every register: no write waits for an entry
        assign ibf_full = 1'b0;
        assign stg_full = 1'b0;
    `ifdef SIMULATION
        assign wb_rd_inuse = inuse_regs[wb_rd];
    `endif
    end

    wire ibf_busy  = | ibf_opd_busy;
    wire ibf_xbusy = (| (wb_inuse_xregs & ibf_xregs_mask))
                  || (fflags_busy && ibf_data.rd_xregs[XREG_FFLAGS_ACC])
                  || (fflags_full && ibf_data.wr_xregs[XREG_FFLAGS_ACC]);
    wire stg_xbusy = (| (wb_inuse_xregs & stg_xregs_mask))
                  || (fflags_busy && stg_data.rd_xregs[XREG_FFLAGS_ACC])
                  || (fflags_full && stg_data.wr_xregs[XREG_FFLAGS_ACC]);

    // On fire the staged instr also reserves its rd and wr_xregs. Its
    // successor sees that reservation only through a register it names.
    wire [NUM_OPDS-1:0] ibf_reads_rd;
`ifdef WB_GROUP_ENABLE
    // an operand of the ibuffer instr overlaps the staged instr's rd group
    for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_ibf_reads_rd
        wire [1:0] low = (i == 0) ? (ibf_grp_low | stg_grp_low) : stg_grp_low;
        assign ibf_reads_rd[i] = ibf_used_rs[i] && (((ibf_opds[i] ^ stg_opds[0]) & ~NUM_REGS_BITS'(low)) == '0);
    end
`else
    for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_ibf_reads_rd
        assign ibf_reads_rd[i] = ibf_used_rs[i] && (ibf_opds[i] == stg_opds[0]);
    end
`endif
    wire stg_rsv_rd  = stg_data.wb;
    wire stg_rsv_acc = stg_data.wr_xregs[XREG_FFLAGS_ACC];
    wire ibf_rsv     = (stg_rsv_rd && (| ibf_reads_rd))
                    || (| (stg_data.wr_xregs[XREG_ACC-1:0] & ibf_xregs_mask))
                    || (stg_rsv_acc && ibf_data.rd_xregs[XREG_FFLAGS_ACC])
                    || (stg_rsv_acc && fflags_near && ibf_data.wr_xregs[XREG_FFLAGS_ACC]);

    // Only the staged instr's own fire reserves in this table, so nothing
    // reserves a register it names while it waits: its operands only get
    // less busy. Their busy bits are latched whenever the staging register
    // loads (ibf_ready), from the ibuffer instr's lookup above plus the rd
    // the instr firing out of staging reserves in that cycle, then cleared
    // by the writeback compare while it waits; the staged operands read no
    // in-use bit. Each bit is the operand's in-use bit before this cycle's
    // release, as a lookup would read it, on every cycle.
`ifdef WB_GROUP_ENABLE
    for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_stg_busy
        wire [NIB_BITS-1:0] stg_nib = stg_opds[i][NUM_REGS_BITS-1:2];
        wire stg_release = wb_release && (stg_nib == wb_rd[NUM_REGS_BITS-1:2]);
        if (i == 0) begin : g_rd
            // Several writers can hold registers of rd's group, so each of its
            // registers keeps its own bit, in the group's nibble.
            reg [3:0] busy_r;
            wire [3:0] busy = busy_r & ~({4{stg_release}} & wb_sel);
            wire [3:0] ibf_rsv_nib = {4{stg_rsv_rd && ibf_used_rs[0]
                                       && (ibf_opds[0][NUM_REGS_BITS-1:2] == stg_nib)}}
                                   & grp_sel(ibf_opds[0][1:0], ibf_grp_low) & grp_sel(stg_opds[0][1:0], stg_grp_low);
            wire [3:0] busy_in = ibf_opd_nib[0] | ({4{stg_valid}} & ibf_rsv_nib);
            always @(posedge clk) begin
                if (reset) begin
                    busy_r <= '0;
                end else begin
                    busy_r <= ibf_ready ? busy_in : busy;
                end
            end
            assign stg_opd_busy[i] = | busy;
        end else begin : g_rs
            reg busy_r;
            wire busy = busy_r && ~(stg_release && low_match(stg_opds[i][1:0], wb_rd[1:0], wb_grp_low));
            wire busy_in = ibf_opd_busy[i] || (stg_valid && stg_rsv_rd && ibf_reads_rd[i]);
            always @(posedge clk) begin
                if (reset) begin
                    busy_r <= 1'b0;
                end else begin
                    busy_r <= ibf_ready ? busy_in : busy;
                end
            end
            assign stg_opd_busy[i] = busy;
        end
    end
`else
    reg [NUM_OPDS-1:0] stg_busy_r;
    for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_stg_busy
        assign stg_opd_busy[i] = stg_busy_r[i] && ~(wb_release && (wb_rd == stg_opds[i]));
    end
    wire [NUM_OPDS-1:0] stg_busy_in = ibf_opd_busy | ({NUM_OPDS{stg_valid && stg_rsv_rd}} & ibf_reads_rd);
    always @(posedge clk) begin
        if (reset) begin
            stg_busy_r <= '0;
        end else begin
            stg_busy_r <= ibf_ready ? stg_busy_in : stg_opd_busy;
        end
    end
`endif
    wire stg_busy = | stg_opd_busy;

    wire ibf_goingfull = fu_goingfull[ibf_data.ex_type];
    wire stg_goingfull = fu_goingfull[stg_data.ex_type];

    wire enter_ready = ~(ibf_busy || ibf_xbusy || (stg_valid && ibf_rsv) || ibf_full) && ~ibf_goingfull;
    wire keep_ready  = ~(stg_busy || stg_xbusy || stg_full) && ~stg_goingfull;
    wire operands_ready_n = ibf_ready ? enter_ready : keep_ready;
    reg operands_ready_r;

`ifdef SIMULATION
    // The staged instr's busy operands after this cycle's release, for the
    // stall trace.
    wire [NUM_OPDS-1:0] operands_busy = stg_opd_busy;
    wire [NUM_XREGS-1:0] trc_rd_xregs = ibuffer_fire ? ibf_data.rd_xregs : stg_data.rd_xregs;
    wire [NUM_XREGS-1:0] trc_wr_xregs = ibuffer_fire ? ibf_data.wr_xregs : stg_data.wr_xregs;
    wire xregs_busy = (| (inuse_xregs_n & (ibuffer_fire ? ibf_xregs_mask : stg_xregs_mask)))
                   || ((fflags_cnt_n != '0) && trc_rd_xregs[XREG_FFLAGS_ACC])
                   || ((& fflags_cnt_n) && trc_wr_xregs[XREG_FFLAGS_ACC]);
    `UNUSED_VAR (xregs_busy)
`else
    `UNUSED_VAR (ibuffer_fire)
`endif

    always @(posedge clk) begin
        if (reset) begin
            inuse_xregs <= '0;
            fflags_cnt  <= '0;
        end else begin
            inuse_xregs <= inuse_xregs_n;
            fflags_cnt  <= fflags_cnt_n;
        end
        operands_ready_r <= operands_ready_n;
    end

    assign operands_ready = operands_ready_r;

`ifdef SIMULATION
    reg [31:0] timeout_ctr;

    always @(posedge clk) begin
        if (reset) begin
            timeout_ctr <= '0;
        end else begin
            if (stg_valid && ~stg_ready) begin
            `ifdef DBG_TRACE_PIPELINE
                `TRACE(4, ("%t: *** %s-stall: wid=%0d, PC=0x%0h, tmask=%b, cycles=%0d, opds_busy=%b, xregs_busy=%b (#%0d)\n",
                    $time, INSTANCE_ID, wid, to_fullPC(stg_data.PC), stg_data.tmask, timeout_ctr,
                    operands_busy, xregs_busy, stg_data.uuid))
            `endif
                timeout_ctr <= timeout_ctr + 1;
            end else if (ibuffer_fire) begin
                timeout_ctr <= '0;
            end
        end
    end

    `RUNTIME_ASSERT((timeout_ctr < STALL_TIMEOUT),
        ("timeout: wid=%0d, PC=0x%0h, tmask=%b, cycles=%0d, inuse=%b (#%0d)",
            wid, to_fullPC(stg_data.PC), stg_data.tmask, timeout_ctr,
            operands_busy, stg_data.uuid))

    `RUNTIME_ASSERT(~(writeback_fire && wb_wb) || wb_rd_inuse,
        ("invalid writeback register: wid=%0d, PC=0x%0h, tmask=%b, rd=%0d (#%0d)",
            wid, to_fullPC(wb_PC), wb_tmask, wb_rd, wb_uuid))

    `RUNTIME_ASSERT(~writeback_fire || ((wb_wr_xregs[XREG_ACC-1:0] & ~inuse_xregs) == '0),
        ("invalid writeback special register: wid=%0d, PC=0x%0h, tmask=%b, xregs=%b (#%0d)",
            wid, to_fullPC(wb_PC), wb_tmask, wb_wr_xregs, wb_uuid))

    `RUNTIME_ASSERT(~(writeback_fire && wb_wr_xregs[XREG_FFLAGS_ACC]) || (fflags_cnt != '0),
        ("invalid writeback fflags accumulator: wid=%0d, PC=0x%0h, tmask=%b (#%0d)",
            wid, to_fullPC(wb_PC), wb_tmask, wb_uuid))

    `RUNTIME_ASSERT(~(staging_fire && stg_data.wr_xregs[XREG_FFLAGS_ACC]) || ~(&fflags_cnt) || fflags_dec,
        ("fflags_cnt overflow: wid=%0d, PC=0x%0h, tmask=%b (#%0d)",
            wid, to_fullPC(stg_data.PC), stg_data.tmask, stg_data.uuid))
`endif

endmodule
