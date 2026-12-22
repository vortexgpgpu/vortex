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

// DTCU load address generator: turns one load kick into line requests.
//
// A load kick names one K tile of one output tile. Its operands are three
// streams of slices: the K words of every A row, the K words of every B column
// and, when the tile starts from C, the tile columns of every C row. The words
// of a slice are consecutive in memory and the slices of a stream are one
// stride apart. The part of a slice inside one 64-byte line is a segment.
//
// A cursor visits the segments of its stream in order and keeps one line open:
// a segment in the same line joins it, a segment in another line (or the end
// of the stream) closes it, and a closed line is offered as one request. Only
// consecutive segments are compared, so a line is requested once per stream.
// The line carries the position of its first segment and the segment count;
// the writers rebuild the rest from the stride.
//
// Two cursors run side by side: the operand cursor (all A lines, then all B
// lines) and the C cursor. Which one issues is decided anew every cycle:
// operand lines go first while fewer than DTCU_FILL_OP_CAP of them wait to be
// written, so the two-words-per-cycle operand writer stays busy without its
// lines filling the request window ahead of the C lines.
//
// The base addresses need row * ldmA, column * ldmB and row * ldmC. One
// multiplier computes them in the three cycles after the kick.

module VX_dtcu_ld_agu import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; (
    input wire clk,
    input wire reset,

    // load kick
    input  wire           ld_valid,
    output wire           ld_ready,
    input  dtcu_ld_kick_t ld_kick,
    output wire           ld_done,    // every line of the kick has been written

    // line offered to the request window; it may change while it waits
    output wire                    ag_valid,
    input  wire                    ag_ready,
    output wire [DTCU_LINE_AW-1:0] ag_line,
    output dtcu_lmeta_t            ag_meta,

    // request window status
    input wire win_empty,
    input wire op_below_cap,

    // constants of the kick in progress, for the writers
    output dtcu_fill_ctx_t fk
);
    localparam ADDR_W  = DTCU_ADDR_W;
    localparam LINE_AW = DTCU_LINE_AW;
    localparam OFFW    = DTCU_LINE_OFFW;
    localparam LEN_W   = DTCU_N_BITS; // words in a slice: up to 8 (A, B) or 128 (C)

    // One-hot state. The states form a ring, so the register only rotates.
    localparam S_IDLE  = 0;
    localparam S_MUL_A = 1; // base of the A rows
    localparam S_MUL_B = 2; // base of the B columns
    localparam S_MUL_C = 3; // base of the C rows
    localparam S_WALK  = 4; // lines are offered
    localparam S_DRAIN = 5; // all lines issued, some not yet written
    localparam S_NUM   = 6;

    reg [S_NUM-1:0] state;

    wire [1:0] crs_left;   // the cursor still has a line to issue
    wire [1:0] crs_closed; // its open line is complete
    wire [1:0] crs_issue;  // its line is transferred in this cycle

    assign ld_ready = state[S_IDLE];
    assign ld_done  = state[S_DRAIN] && win_empty;

    wire kick_fire = ld_valid && ld_ready;

    // The window status is registered, so the wait for the empty window starts
    // one cycle after the last transfer, when it already counts that line.
    wire state_step = state[S_IDLE]  ? ld_valid :
                      state[S_WALK]  ? ~(| crs_left) :
                      state[S_DRAIN] ? win_empty :
                                       1'b1;

    always @(posedge clk) begin
        if (reset) begin
            state <= S_NUM'(1) << S_IDLE;
        end else if (state_step) begin
            state <= {state[S_NUM-2:0], state[S_NUM-1]};
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Kick fields kept for the walk

    reg [31:0]               ldm_a, ldm_b, ldm_c;
    reg [15:0]               m0, n0;
    reg [DTCU_KIDX_BITS-1:0] k_idx;
    reg [DTCU_M_BITS-1:0]    m_valid;
    reg                      has_c;
    dtcu_fill_ctx_t          fk_r;

    // Words between the end of one slice and the start of the next. A line
    // holds 16 words, so larger distances are all the same to the writers.
    function automatic logic [3:0] slice_gap (
        input logic [31:0]      stride_words,
        input logic [LEN_W-1:0] slice_words
    );
        logic [31:0] gap;
        gap = stride_words - 32'(slice_words);
        return (gap > 32'd15) ? 4'd15 : gap[3:0];
    endfunction

    always @(posedge clk) begin
        if (kick_fire) begin
            ldm_a          <= ld_kick.ldmA;
            ldm_b          <= ld_kick.ldmB;
            ldm_c          <= ld_kick.ldmC;
            m0             <= ld_kick.m0;
            n0             <= ld_kick.n0;
            k_idx          <= ld_kick.k_idx;
            m_valid        <= ld_kick.m_valid;
            has_c          <= ld_kick.first_k && ~ld_kick.zero_acc;
            fk_r.buf_sel   <= ld_kick.buf_sel;
            fk_r.half      <= ld_kick.half;
            fk_r.k_valid   <= ld_kick.k_valid;
            fk_r.k_partial <= ld_kick.k_partial;
            fk_r.n_valid   <= ld_kick.n_valid;
            fk_r.gap_a     <= slice_gap({1'b0, ld_kick.ldmA[31:1]}, LEN_W'(ld_kick.k_valid));
            fk_r.gap_b     <= slice_gap({1'b0, ld_kick.ldmB[31:1]}, LEN_W'(ld_kick.k_valid));
            fk_r.gap_c     <= slice_gap(ld_kick.ldmC, ld_kick.n_valid);
        end
    end

    assign fk = fk_r;

    `RUNTIME_ASSERT (~kick_fire || (ld_kick.m_valid != 0 && ld_kick.n_valid != 0
                                 && ld_kick.k_valid != 0 && ld_kick.k_valid <= 4'(DTCU_TILE_K_WORDS)),
        ("%t: load kick with an empty stream: m_valid=%0d n_valid=%0d k_valid=%0d", $time, ld_kick.m_valid, ld_kick.n_valid, ld_kick.k_valid))

    ///////////////////////////////////////////////////////////////////////////
    // Base addresses, all modulo 2^ADDR_W:
    //   A: ptrA + ((m0 * ldmA) << 1) + (k_idx << 5)     2-byte elements, 32-byte K tiles
    //   B: ptrB + ((n0 * ldmB) << 1) + (k_idx << 5)
    //   C: ptrC + ((m0 * ldmC + n0) << 2)               4-byte elements

    wire [15:0] mul_a = state[S_MUL_B] ? n0 : m0;
    wire [31:0] mul_b = state[S_MUL_A] ? ldm_a :
                        state[S_MUL_B] ? ldm_b :
                                         ldm_c;
    wire [47:0] mul_p;

    VX_multiplier #(
        .A_WIDTH (16),
        .B_WIDTH (32),
        .R_WIDTH (48),
        .LATENCY (0)
    ) base_mul (
        .clk    (clk),
        .enable (1'b1),
        .dataa  (mul_a),
        .datab  (mul_b),
        .result (mul_p)
    );

    wire [47:0] mul_p_n0 = mul_p + 48'(n0);

    wire [ADDR_W-1:0] off_ab = ADDR_W'({mul_p, 1'b0}) + ADDR_W'({k_idx, 5'd0});
    wire [ADDR_W-1:0] off_c  = ADDR_W'({mul_p_n0, 2'b00});

    // Until its base is computed, a stream's base register holds the pointer.
    reg [ADDR_W-1:0]       base_b;
    wire [1:0][ADDR_W-1:0] crs_row;

    wire [ADDR_W-1:0] setup_base = state[S_MUL_A] ? crs_row[0] :
                                   state[S_MUL_B] ? base_b :
                                                    crs_row[1];
    wire [ADDR_W-1:0] setup_sum  = setup_base + (state[S_MUL_C] ? off_c : off_ab);

    always @(posedge clk) begin
        if (kick_fire) begin
            base_b <= ld_kick.ptrB;
        end else if (state[S_MUL_B]) begin
            base_b <= setup_sum;
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Cursors: 0 = operand cursor (A rows, then B columns), 1 = C cursor

    reg                     op_strm_b;    // the operand cursor is in the B stream
    wire [1:0]              crs_strm_end; // the last segment of the stream is placed
    wire [1:0][LINE_AW-1:0] crs_line;
    dtcu_lmeta_t [1:0]      crs_meta;

    always @(posedge clk) begin
        if (reset || kick_fire) begin
            op_strm_b <= 0;
        end else if (crs_strm_end[0]) begin
            op_strm_b <= 1;
        end
    end

    for (genvar c = 0; c < 2; ++c) begin : g_cursor

        // the stream being walked
        wire [DTCU_KIND_BITS-1:0] s_kind;
        wire [DTCU_N_BITS-1:0]    s_nvec;   // slices
        wire [LEN_W-1:0]          s_len;    // words per slice
        wire [ADDR_W-1:0]         s_stride; // bytes from slice to slice
        wire                      s_setup;  // its base is computed in this cycle
        wire                      s_chain;  // another stream follows on this cursor

        if (c == 0) begin : g_op
            assign s_kind   = op_strm_b ? DTCU_KIND_BITS'(DTCU_KIND_B) : DTCU_KIND_BITS'(DTCU_KIND_A);
            assign s_nvec   = op_strm_b ? fk_r.n_valid : DTCU_N_BITS'(m_valid);
            assign s_len    = LEN_W'(fk_r.k_valid);
            assign s_stride = ADDR_W'({op_strm_b ? ldm_b : ldm_a, 1'b0});
            assign s_setup  = state[S_MUL_A];
            assign s_chain  = ~op_strm_b;
        end else begin : g_c
            assign s_kind   = DTCU_KIND_BITS'(DTCU_KIND_C);
            assign s_nvec   = DTCU_N_BITS'(m_valid);
            assign s_len    = fk_r.n_valid;
            assign s_stride = ADDR_W'({ldm_c, 2'b00});
            assign s_setup  = state[S_MUL_C];
            assign s_chain  = 1'b0;
        end

        // the segment waiting to be placed in a line
        reg                   seg_valid;
        reg [ADDR_W-1:0]      seg_addr; // its first word
        reg [ADDR_W-1:0]      row_addr; // first word of its slice
        reg [LEN_W-1:0]       seg_rem;  // words of the slice from seg_addr on
        reg [DTCU_N_BITS-1:0] seg_vec;  // slice number

        // the open line
        reg                   pl_valid;
        reg [LINE_AW-1:0]     pl_line;
        dtcu_lmeta_t          pl_meta;

        wire [LINE_AW-1:0] seg_line  = seg_addr[ADDR_W-1:OFFW];
        wire [3:0]         seg_pos   = seg_addr[OFFW-1:2];
        wire [4:0]         seg_len   = dtcu_seg_len(seg_rem, seg_pos);
        wire               slice_end = (seg_rem == LEN_W'(seg_len));
        wire               last_vec  = (seg_vec + DTCU_N_BITS'(1) == s_nvec);

        // Slices that overlap in memory (a stride smaller than the slice)
        // cannot share a line request: the next slice starts before the end
        // of this one, so every slice gets requests of its own.
        wire s_overlap = (s_stride < ADDR_W'({s_len, 2'b00}));

        // A line carries segments of one stream only: the first B column
        // never joins the last A line, even at the same line address.
        wire pl_join = pl_valid && seg_valid && (seg_line == pl_line) && (s_kind == pl_meta.kind) && ~s_overlap;
        wire pl_open = seg_valid && (~pl_valid || crs_issue[c]);
        wire seg_take = pl_open || pl_join;

        assign crs_closed[c]   = pl_valid && ~pl_join;
        assign crs_left[c]     = pl_valid || seg_valid;
        assign crs_line[c]     = pl_line;
        assign crs_meta[c]     = pl_meta;
        assign crs_row[c]      = row_addr;
        assign crs_strm_end[c] = seg_take && slice_end && last_vec;

        wire [ADDR_W-1:0] next_row = row_addr + s_stride;

        always @(posedge clk) begin
            if (reset) begin
                seg_valid <= 0;
                pl_valid  <= 0;
            end else begin
                if (state[S_MUL_C]) begin
                    seg_valid <= (c == 0) || has_c;
                end else if (crs_strm_end[c] && ~s_chain) begin
                    seg_valid <= 0;
                end
                if (pl_open) begin
                    pl_valid <= 1;
                end else if (crs_issue[c]) begin
                    pl_valid <= 0;
                end
            end

            if (kick_fire) begin
                row_addr <= (c == 0) ? ld_kick.ptrA : ld_kick.ptrC;
            end else if (s_setup) begin
                row_addr <= setup_sum;
                seg_addr <= setup_sum;
                seg_rem  <= s_len;
                seg_vec  <= '0;
            end else if (seg_take) begin
                if (~slice_end) begin
                    // the slice continues at the start of the next line
                    seg_addr <= seg_addr + ADDR_W'({seg_len, 2'b00});
                    seg_rem  <= seg_rem - LEN_W'(seg_len);
                end else if (~last_vec) begin
                    row_addr <= next_row;
                    seg_addr <= next_row;
                    seg_rem  <= s_len;
                    seg_vec  <= seg_vec + DTCU_N_BITS'(1);
                end else if (s_chain) begin
                    // operand cursor: the B columns follow the A rows
                    row_addr <= base_b;
                    seg_addr <= base_b;
                    seg_rem  <= s_len;
                    seg_vec  <= '0;
                end
            end

            if (pl_open) begin
                pl_line      <= seg_line;
                pl_meta.kind <= s_kind;
                pl_meta.vec  <= seg_vec;
                pl_meta.idx  <= s_len - seg_rem;
                pl_meta.pos  <= seg_pos;
                pl_meta.nseg <= 5'd1;
            end else if (pl_join) begin
                pl_meta.nseg <= pl_meta.nseg + 5'd1;
            end
        end

        // Slices of one stream do not overlap, so only the start of the next
        // slice can fall into the line the previous slice ended in.
        `RUNTIME_ASSERT (~pl_join || (seg_rem == s_len && pl_meta.nseg != 5'd16),
            ("%t: load cursor %0d: overlapping slices (stride smaller than the slice)", $time, c))
    end

    ///////////////////////////////////////////////////////////////////////////
    // Issue order: the operand cursor while it has lines and either the C
    // cursor has none or fewer than DTCU_FILL_OP_CAP operand lines are issued
    // and unwritten; the C cursor otherwise. Only the chosen cursor may issue:
    // while its line is still open, nothing is offered.

    wire       sel_op  = crs_left[0] && (~crs_left[1] || op_below_cap);
    wire [1:0] crs_sel = {crs_left[1] && ~sel_op, sel_op};

    assign ag_valid  = (| (crs_sel & crs_closed));
    assign ag_line   = crs_sel[0] ? crs_line[0] : crs_line[1];
    assign ag_meta   = crs_sel[0] ? crs_meta[0] : crs_meta[1];
    assign crs_issue = crs_sel & crs_closed & {2{ag_ready}};

endmodule
