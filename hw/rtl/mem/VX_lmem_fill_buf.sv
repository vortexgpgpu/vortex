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

// The fill buffer of one bank group of the local memory's fill port
// (VX_lmem_unit FILL_PORT): DEPTH half-row writes of the DXA, a word per
// bank of the group. Each bank of the group is two single-port SRAMs, its
// even and odd rows (VX_lmem_bank), so a bank's buffered word can be written
// beside a read side access of the other sub-bank.
//
// Each cycle each bank writes the oldest entry word pending in it whose
// sub-bank (row bit 0) the read side's access of the bank this cycle (a pass,
// a DMA row read, an atomic) leaves free; while blk (an atomic's window) none
// writes. Two entries of one word share its sub-bank, so a word's buffered
// writes land in order. A row write taken this cycle drains from the next.
// For timing, each bank's two candidates, its oldest pending word of each
// sub-bank, come from registers only, and the read side only gates their
// writes (dr_we); a written word leaves its entry through drained_r.
//
// A read side read of a word an entry holds gets the entry's bytes, the
// youngest entry's where several hold one: they are registered with the read
// for the bank's SRAM output the next cycle (fwd_*). A write of the bank's
// own (a store, an atomic's write-back: kill_*) drops the entries' bytes it
// covers, so the newer write stays.
module VX_lmem_fill_buf #(
    // banks of the group
    parameter NUM_BANKS       = 8,
    parameter WORD_SIZE       = 8,
    parameter BANK_ADDR_WIDTH = 10,
    // entries
    parameter DEPTH           = 4,

    parameter WORD_WIDTH      = WORD_SIZE * 8
) (
    input wire clk,
    input wire reset,

    // the group's half row of a row write, taken on wr_fire (needs wr_free)
    output wire                                     wr_free,
    input wire                                      wr_fire,
    input wire [BANK_ADDR_WIDTH-1:0]                wr_row,
    input wire [NUM_BANKS-1:0][WORD_WIDTH-1:0]      wr_data,
    input wire [NUM_BANKS-1:0][WORD_SIZE-1:0]       wr_byteen,

    // the read side this cycle: every bank held, or each bank's access
    input wire                                      blk,
    input wire [NUM_BANKS-1:0]                      acc_valid,
    input wire [NUM_BANKS-1:0]                      acc_rd,
    input wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] acc_row,
    // each bank's own write this cycle (a store or an atomic's write-back)
    input wire [NUM_BANKS-1:0]                      kill_valid,
    input wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] kill_row,
    input wire [NUM_BANKS-1:0][WORD_SIZE-1:0]       kill_byteen,

    // each bank's candidate word per sub-bank, and its write this cycle
    output wire [NUM_BANKS-1:0][1:0]                       dr_we,
    output wire [NUM_BANKS-1:0][1:0][BANK_ADDR_WIDTH-1:0]  dr_row,
    output wire [NUM_BANKS-1:0][1:0][WORD_WIDTH-1:0]       dr_data,
    output wire [NUM_BANKS-1:0][1:0][WORD_SIZE-1:0]        dr_byteen,

    // each bank's forwarded bytes, for its last read's SRAM output
    output wire [NUM_BANKS-1:0][WORD_WIDTH-1:0]     fwd_data,
    output wire [NUM_BANKS-1:0][WORD_SIZE-1:0]      fwd_byteen,

    output wire                                     empty
);
    `STATIC_ASSERT(DEPTH >= 1, ("invalid parameter"))
    `STATIC_ASSERT(BANK_ADDR_WIDTH >= 2, ("invalid parameter"))

    reg [DEPTH-1:0]                                 valid_r;
    reg [DEPTH-1:0][BANK_ADDR_WIDTH-1:0]            row_r;
    reg [DEPTH-1:0][NUM_BANKS-1:0]                  pend_r;
    // words written last cycle, still set in pend_r
    reg [DEPTH-1:0][NUM_BANKS-1:0]                  drained_r;
    reg [DEPTH-1:0][NUM_BANKS-1:0][WORD_SIZE-1:0]   be_r;
    reg [DEPTH-1:0][NUM_BANKS-1:0][WORD_WIDTH-1:0]  data_r;
    // older_r[e][k]: entry k was taken before entry e
    reg [DEPTH-1:0][DEPTH-1:0]                      older_r;

    // the words still to write, and the entries holding any
    wire [DEPTH-1:0][NUM_BANKS-1:0] pend;
    wire [DEPTH-1:0]                live;
    for (genvar e = 0; e < DEPTH; ++e) begin : g_live
        assign pend[e] = valid_r[e] ? (pend_r[e] & ~drained_r[e]) : '0;
        assign live[e] = (| pend[e]);
    end

    // the lowest free entry takes a row write
    wire [DEPTH-1:0] alloc_oh = ~live & ~(~live - DEPTH'(1));
    assign wr_free = ~(& live);
    assign empty   = ~(| live);

    // same_row[e][k]: entries e and k hold one row (registers only)
    wire [DEPTH-1:0][DEPTH-1:0] same_row;
    for (genvar e = 0; e < DEPTH; ++e) begin : g_same_row
        for (genvar k = 0; k < DEPTH; ++k) begin : g_k
            assign same_row[e][k] = (row_r[e] == row_r[k]);
        end
    end

    wire [DEPTH-1:0][NUM_BANKS-1:0] drain;    // entry e writes bank j
    wire [DEPTH-1:0][NUM_BANKS-1:0] kill_hit; // the bank's own write meets e's word in bank j

    for (genvar j = 0; j < NUM_BANKS; ++j) begin : g_banks
        // the candidates: per sub-bank, the oldest entry with a word pending
        wire [1:0][DEPTH-1:0] csel;
        wire [1:0]            cvalid;
        for (genvar k = 0; k < 2; ++k) begin : g_cand
            wire [DEPTH-1:0] c;
            for (genvar e = 0; e < DEPTH; ++e) begin : g_c
                assign c[e] = pend[e][j] && (row_r[e][0] == 1'(k));
            end
            for (genvar e = 0; e < DEPTH; ++e) begin : g_sel
                assign csel[k][e] = c[e] && ~(| (c & older_r[e]));
            end
            assign cvalid[k] = (| c);
            reg [BANK_ADDR_WIDTH-1:0] row_m;
            reg [WORD_WIDTH-1:0]      data_m;
            reg [WORD_SIZE-1:0]       be_m;
            always @(*) begin
                row_m  = '0;
                data_m = '0;
                be_m   = '0;
                for (integer e = 0; e < DEPTH; ++e) begin
                    row_m  = row_m  | ({BANK_ADDR_WIDTH{csel[k][e]}} & row_r[e]);
                    data_m = data_m | ({WORD_WIDTH{csel[k][e]}} & data_r[e][j]);
                    be_m   = be_m   | ({WORD_SIZE{csel[k][e]}} & be_r[e][j]);
                end
            end
            assign dr_row[j][k]    = row_m;
            assign dr_data[j][k]   = data_m;
            assign dr_byteen[j][k] = be_m;
        end
        // the even candidate was taken before the odd one
        wire [DEPTH-1:0] even_older;
        for (genvar e = 0; e < DEPTH; ++e) begin : g_age
            assign even_older[e] = csel[1][e] && (| (older_r[e] & csel[0]));
        end
        wire c0_first = (| even_older);

        // one write a bank: the older candidate of a free sub-bank
        wire [1:0] busy;
        for (genvar k = 0; k < 2; ++k) begin : g_busy
            assign busy[k] = acc_valid[j] && (acc_row[j][0] == 1'(k));
        end
        assign dr_we[j][0] = cvalid[0] && ~blk && ~busy[0] && (busy[1] || ~cvalid[1] || c0_first);
        assign dr_we[j][1] = cvalid[1] && ~blk && ~busy[1] && (busy[0] || ~cvalid[0] || ~c0_first);
        for (genvar e = 0; e < DEPTH; ++e) begin : g_drain
            assign drain[e][j] = (csel[0][e] && dr_we[j][0]) || (csel[1][e] && dr_we[j][1]);
            assign kill_hit[e][j] = pend[e][j] && kill_valid[j] && (row_r[e] == kill_row[j]);
        end

        // forwarding: per byte, the youngest entry holding it
        wire fwd_take = acc_valid[j] && acc_rd[j];
        // e's row is the one read: the read's row compare (late) gates each
        // byte's pending term (registers only), so a byte's terms take the
        // compare as one input
        wire [DEPTH-1:0] row_eq;
        for (genvar e = 0; e < DEPTH; ++e) begin : g_same
            assign row_eq[e] = (row_r[e] == acc_row[j]);
        end
        wire [WORD_WIDTH-1:0] fdata_m;
        wire [WORD_SIZE-1:0]  fbe_m;
        for (genvar b = 0; b < WORD_SIZE; ++b) begin : g_fwd_bytes
            wire [DEPTH-1:0] has;  // e holds byte b of the word read
            wire [DEPTH-1:0] pick; // and no younger entry does
            for (genvar e = 0; e < DEPTH; ++e) begin : g_has
                wire pb = pend[e][j] && be_r[e][j][b]; // registers only
                assign has[e] = row_eq[e] && pb;
            end
            // from registers only: e holds byte b and no younger entry of
            // its row does, so the read's row compare only gates it
            for (genvar e = 0; e < DEPTH; ++e) begin : g_pick
                wire [DEPTH-1:0] ymask; // a younger entry of e's row holds byte b
                for (genvar k = 0; k < DEPTH; ++k) begin : g_younger
                    assign ymask[k] = older_r[k][e] && same_row[e][k] && pend[k][j] && be_r[k][j][b];
                end
                assign pick[e] = has[e] && ~(| ymask);
            end
            reg [7:0] byte_m;
            always @(*) begin
                byte_m = '0;
                for (integer e = 0; e < DEPTH; ++e) begin
                    byte_m = byte_m | ({8{pick[e]}} & data_r[e][j][b*8 +: 8]);
                end
            end
            assign fbe_m[b] = (| has);
            assign fdata_m[b*8 +: 8] = byte_m;
        end
        reg [WORD_WIDTH-1:0] fwd_data_r;
        reg [WORD_SIZE-1:0]  fwd_be_r;
        always @(posedge clk) begin
            if (reset) begin
                fwd_be_r <= '0;
            end else if (fwd_take) begin
                fwd_be_r <= fbe_m;
            end
            if (fwd_take) begin
                fwd_data_r <= fdata_m;
            end
        end
        assign fwd_data[j]   = fwd_data_r;
        assign fwd_byteen[j] = fwd_be_r;
    end

    // entries: the bank's own write drops the bytes it covers; a word written
    // last cycle, or with no bytes left, leaves the entry, which is free when
    // none is left
    wire [DEPTH-1:0][NUM_BANKS-1:0][WORD_SIZE-1:0] be_n;
    wire [DEPTH-1:0][NUM_BANKS-1:0]                pend_n;
    for (genvar e = 0; e < DEPTH; ++e) begin : g_next
        for (genvar j = 0; j < NUM_BANKS; ++j) begin : g_word
            assign be_n[e][j]   = kill_hit[e][j] ? (be_r[e][j] & ~kill_byteen[j]) : be_r[e][j];
            assign pend_n[e][j] = pend[e][j] && (| be_n[e][j]);
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            valid_r <= '0;
        end else begin
            for (integer e = 0; e < DEPTH; ++e) begin
                if (wr_fire && alloc_oh[e]) begin
                    valid_r[e] <= 1'b1;
                end else begin
                    valid_r[e] <= (| pend_n[e]);
                end
            end
        end
        for (integer e = 0; e < DEPTH; ++e) begin
            if (wr_fire && alloc_oh[e]) begin
                row_r[e]     <= wr_row;
                data_r[e]    <= wr_data;
                be_r[e]      <= wr_byteen;
                drained_r[e] <= '0;
                for (integer j = 0; j < NUM_BANKS; ++j) begin
                    pend_r[e][j] <= (| wr_byteen[j]);
                end
                // every entry still holding words is older; the new one is the youngest
                older_r[e] <= live;
            end else begin
                be_r[e]      <= be_n[e];
                pend_r[e]    <= pend_n[e];
                drained_r[e] <= drain[e];
                if (wr_fire) begin
                    older_r[e] <= older_r[e] & ~alloc_oh;
                end
            end
        end
    end

    `RUNTIME_ASSERT(~wr_fire || wr_free, ("%t: *** fill buffer taken full", $time))

endmodule
