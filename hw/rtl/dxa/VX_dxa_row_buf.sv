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

// DXA worker row output buffer (DXA_LMEM_ROW): two registered entries that
// assemble bank rows from the worker's beats before they are written.
//
// A worker writes one beat per line and bank row it touches; a tile row
// narrower than a bank row leaves most of the row's bytes unused, and each
// beat costs a full shared-memory cycle. A beat to the same row and core as
// the newest entry merges into it, its bytes replacing the entry's (the
// writes' order is kept), unless that entry is the head and may leave this
// cycle. A lone head waits up to HOLD cycles for such beats; the head goes
// when a newer entry queues behind it (the worker moved on to other rows),
// when it fills the row (seen a cycle later), when it completes a transfer,
// when its newest beat says no more of the row follows (row_end_in), or when
// it has waited HOLD cycles. A held head may also leave with a beat of
// another worker that writes the rest of its row (VX_dxa_lmem_arb):
// head_out flags it, and a ready takes the head whether it goes or is held.
// A beat that merges into a held head as it leaves stays as a new entry in
// its place, so the arbiter's ready does not reach the merge.
//
// The entries stay in place (read and write pointers), so a write is the
// input under byte enables; ready_in is the free-slot flag, and valid_out
// and head_out functions of registers only. The head's address, data, byte
// enables, completion and meta come through the read pointer's select.
//
// Two entries, no more: a beat merges only while the buffer has a free
// entry, so with two the newest entry it merges into is a lone head, which
// goes at once when it holds a completion. With three, the newest entry could
// sit behind the head holding an earlier transfer's completion, and a
// merging last beat would write over it.

`include "VX_define.vh"

module VX_dxa_row_buf #(
    parameter WORD_SIZE   = 1,  // bytes per row
    parameter ADDR_WIDTH  = 1,
    parameter DONE_WIDTH  = 1,  // {last, bar}: last is the top bit
    parameter META_WIDTH  = 1,  // carried from the entry's first beat (tag, uuid)
    parameter MATCH_WIDTH = 1,  // low META bits that must match to merge (core)
    parameter DEPTH       = 2,  // two only (see above)
    parameter HOLD        = 16
) (
    input  wire                     clk,
    input  wire                     reset,

    input  wire                     valid_in,
    output wire                     ready_in,
    input  wire [ADDR_WIDTH-1:0]    addr_in,
    input  wire [ADDR_WIDTH-1:0]    addr_add_in, // added to addr_in: the beat's address is their sum
    input  wire [WORD_SIZE*8-1:0]   data_in,
    input  wire [WORD_SIZE-1:0]     byteen_in,
    input  wire [DONE_WIDTH-1:0]    done_in,
    input  wire [META_WIDTH-1:0]    meta_in,
    input  wire                     row_end_in, // the worker writes no more of this row

    output wire                     valid_out,
    output wire                     head_out,   // a head, going or held
    input  wire                     ready_out,  // takes the head (only with head_out)
    output wire [ADDR_WIDTH-1:0]    addr_out,
    output wire [WORD_SIZE*8-1:0]   data_out,
    output wire [WORD_SIZE-1:0]     byteen_out,
    output wire [DONE_WIDTH-1:0]    done_out,
    output wire [META_WIDTH-1:0]    meta_out
);
    `STATIC_ASSERT (HOLD >= 1, ("invalid parameter"))
    `STATIC_ASSERT (DEPTH == 2, ("the row buffer keeps completions with two entries only"))
    `STATIC_ASSERT (MATCH_WIDTH <= META_WIDTH, ("invalid parameter"))

    localparam AGE_W = `CLOG2(HOLD + 1);
    localparam PTR_W = `LOG2UP(DEPTH);
    localparam CNT_W = `CLOG2(DEPTH + 1);

    reg [DEPTH-1:0][ADDR_WIDTH-1:0]  addr_r;
    reg [DEPTH-1:0][WORD_SIZE*8-1:0] data_r;
    reg [DEPTH-1:0][WORD_SIZE-1:0]   byteen_r;
    reg [DEPTH-1:0][DONE_WIDTH-1:0]  done_r;
    reg [DEPTH-1:0][META_WIDTH-1:0]  meta_r;
    reg [DEPTH-1:0]                  row_end_r;

    reg [PTR_W-1:0] rd_ptr_r;  // the head
    reg [PTR_W-1:0] wr_ptr_r;  // the next free entry
    reg [PTR_W-1:0] new_ptr_r; // the newest entry
    reg [CNT_W-1:0] count_r;
    reg             filled_r;  // every entry taken: ready_in is a register
    reg             full_r;    // the head filled its row, a cycle late
    reg [AGE_W-1:0] age_r;     // cycles the head has been the head

    function automatic [PTR_W-1:0] next_ptr(input [PTR_W-1:0] p);
        next_ptr = (p == PTR_W'(DEPTH - 1)) ? '0 : (p + PTR_W'(1));
    endfunction

    wire empty  = (count_r == '0);
    wire alone  = (count_r == CNT_W'(1));

    wire head_last = done_r[rd_ptr_r][DONE_WIDTH-1];
    wire head_end  = row_end_r[rd_ptr_r];
    wire head_go   = ~alone || head_last || head_end || full_r || (age_r == AGE_W'(HOLD));

    assign valid_out = ~empty && head_go;
    assign head_out  = ~empty;
    assign ready_in  = ~filled_r;

    wire take   = ~empty && ready_out;
    wire accept = valid_in && ready_in;

    // merge into the newest entry, unless it is the head and may leave
    // The beat's address is addr_in + addr_add_in. The merge compares the
    // newest entry's address with the sum without forming it: a + b == c
    // exactly when each bit of a ^ b ^ c equals the carry into it, and that
    // carry follows from the bit below alone when the sum is c. The compare
    // is then a LUT per bit and a reduce, with no carry chain ahead of it.
    wire [ADDR_WIDTH-1:0] addr_sum = addr_in + addr_add_in;
    wire [ADDR_WIDTH-1:0] addr_new = addr_r[new_ptr_r];
    wire [ADDR_WIDTH-1:0] addr_cin;
    if (ADDR_WIDTH > 1) begin : g_addr_cin
        wire [ADDR_WIDTH-2:0] a = addr_in[ADDR_WIDTH-2:0];
        wire [ADDR_WIDTH-2:0] b = addr_add_in[ADDR_WIDTH-2:0];
        wire [ADDR_WIDTH-2:0] c = addr_new[ADDR_WIDTH-2:0];
        assign addr_cin = {((a & b) | ((a ^ b) & ~c)), 1'b0};
    end else begin : g_addr_cin1
        assign addr_cin = 1'b0;
    end
    wire addr_match = ((addr_in ^ addr_add_in ^ addr_new) == addr_cin);

    wire merge = accept && ~empty && ~(alone && head_go)
              && addr_match
              && (meta_r[new_ptr_r][MATCH_WIDTH-1:0] == meta_in[MATCH_WIDTH-1:0]);

    wire push = accept && ~merge;

    // a held head taken as a beat merges into it: the head's bytes leave, and
    // its slot stays, holding the beat alone (a lone head is the newest entry)
    wire refill = take && alone && merge;

    // A new entry becomes the head: the next one on a pop, the pushed one
    // when the buffer is empty or its only entry leaves, or a refilled one.
    // Each is formed for both outcomes of the merge's address compare, which
    // selects last: a merge pushes nothing, and its take pops only a head
    // with an entry behind it (a lone head taken is refilled).
    wire pop_m       = take && ~alone;
    wire pop         = merge ? pop_m : take;
    wire new_head_m  = take;
    wire new_head_nm = (take && ~alone) || (accept && (empty || (take && alone)));
    wire new_head    = merge ? new_head_m : new_head_nm;

    // The count moves by one at most: up on a push the head keeps, down on a
    // pop that brings nothing in. Both neighbours come from the registers, so
    // the late take (the arbiter's grant) and merge (the address compare) only
    // select. A merge accepts, so the buffer was not filled, and it leaves
    // it not filled; otherwise it is filled when the last free entry takes a
    // beat the head keeps, or when it was filled and nothing leaves.
    wire count_up   = ~merge && accept && ~take;
    wire count_down = merge ? pop_m : (take && ~accept);
    wire [CNT_W-1:0] count_inc = count_r + CNT_W'(1);
    wire [CNT_W-1:0] count_dec = count_r - CNT_W'(1);
    wire last_free  = (count_r == CNT_W'(DEPTH - 1));
    wire filled_n   = ~merge && ~take && (filled_r || (last_free && accept));

    always @(posedge clk) begin
        if (reset) begin
            rd_ptr_r  <= '0;
            wr_ptr_r  <= '0;
            new_ptr_r <= '0;
            count_r   <= '0;
            filled_r  <= 1'b0;
            age_r     <= '0;
            full_r    <= 1'b0;
        end else begin
            if (pop) begin
                rd_ptr_r <= next_ptr(rd_ptr_r);
            end
            if (push) begin
                wr_ptr_r  <= next_ptr(wr_ptr_r);
                new_ptr_r <= wr_ptr_r;
            end
            count_r  <= count_up ? count_inc : (count_down ? count_dec : count_r);
            filled_r <= filled_n;
            if (new_head) begin
                age_r <= '0;
            end else if (~empty && (age_r != AGE_W'(HOLD))) begin
                age_r <= age_r + AGE_W'(1);
            end
            full_r <= ~new_head && ~empty && (& byteen_r[rd_ptr_r]);
        end
    end

    for (genvar i = 0; i < DEPTH; ++i) begin : g_entries
        wire load_i  = push && (wr_ptr_r == PTR_W'(i));
        wire merge_i = merge && (new_ptr_r == PTR_W'(i));
        wire [WORD_SIZE-1:0] byte_we = {WORD_SIZE{load_i}} | ({WORD_SIZE{merge_i}} & byteen_in);
        always @(posedge clk) begin
            if (load_i) begin
                addr_r[i] <= addr_sum;
            end
            if (load_i || (merge_i && refill)) begin
                meta_r[i] <= meta_in;
            end
            // the newest beat says whether more of the row follows
            if (load_i || merge_i) begin
                row_end_r[i] <= row_end_in;
            end
            if (load_i || (merge_i && refill)) begin
                byteen_r[i] <= byteen_in;
            end else if (merge_i) begin
                byteen_r[i] <= byteen_r[i] | byteen_in;
            end
            // a merging beat that completes the transfer brings its completion
            if (load_i || (merge_i && (refill || done_in[DONE_WIDTH-1]))) begin
                done_r[i] <= done_in;
            end
        end
        for (genvar b = 0; b < WORD_SIZE; ++b) begin : g_byte
            always @(posedge clk) begin
                if (byte_we[b]) begin
                    data_r[i][b * 8 +: 8] <= data_in[b * 8 +: 8];
                end
            end
        end
    end

    assign addr_out   = addr_r[rd_ptr_r];
    assign data_out   = data_r[rd_ptr_r];
    assign byteen_out = byteen_r[rd_ptr_r];
    assign done_out   = done_r[rd_ptr_r];
    assign meta_out   = meta_r[rd_ptr_r];

`ifdef SIMULATION
    // the carry-free compare is the compare of the sum
    `RUNTIME_ASSERT(addr_match == (addr_new == addr_sum), ("%t: *** DXA row buffer address compare mismatch", $time))
    // the filled flag is the count at the depth
    `RUNTIME_ASSERT(filled_r == (count_r == CNT_W'(DEPTH)), ("%t: *** DXA row buffer filled flag out of step", $time))
    // a merge never meets a leaving head
    `RUNTIME_ASSERT(~(merge && pop && alone), ("%t: *** DXA row buffer merged into a leaving head", $time))
`endif

endmodule
