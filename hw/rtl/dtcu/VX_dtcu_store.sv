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

// DTCU output store.
//
// Writes one output tile from an accumulator half to D. The rows of the tile
// are walked in order. The part of a row that lies in one 64-byte line is a
// segment: its words are read from the accumulator through the line read
// port, placed at their word positions in the line under assembly, and their
// bytes are enabled. Segments of consecutive rows that fall in the same line
// are merged into one write, and a byte outside the matrix is never enabled.
//
// A bank returns one word per cycle. Words of a segment that are on different
// banks are read together: the whole segment on the cluster engine (16
// consecutive columns of a row are on 16 banks), every fourth word on the
// socket engine (a bank holds four consecutive columns).
//
// Read data is valid only in the cycle after the read, because the output
// register of a bank belongs to whoever reads the bank next. Every read is
// therefore captured in the following cycle, whatever the state of the output
// queue, and back-pressure acts on the issue of reads instead: the first read
// of a line needs room in the queue. A finished line enters the queue in the
// cycle of its last capture. If the queue has filled up by then, the line
// waits in the assembly register, which no other line can need while the
// queue is full.
//
// The half is locked against writers and against the array from the kick
// until the last read has been issued. The kick ends when every line has been
// transferred and acknowledged.

module VX_dtcu_store import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE    = DTCU_ENGINE_SOCKET,
    // derived from ENGINE
    parameter ACC_BANKS = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_ACC_BANKS : DTCU_SOCKET_ACC_BANKS,
    parameter ACC_ADDRW = `CLOG2(((ENGINE == DTCU_ENGINE_CLUSTER) ? (DTCU_CLUSTER_TILE_M * DTCU_CLUSTER_TILE_N_MAX)
                                                                  : (DTCU_SOCKET_TILE_M * DTCU_SOCKET_TILE_N_MAX)) / ACC_BANKS)
) (
    input wire clk,
    input wire reset,

    // store kick: accepted when idle, answered by one st_done pulse
    input  wire                st_valid,
    output wire                st_ready,
    input  wire dtcu_st_kick_t st_kick,
    output wire                st_done,

    // per accumulator half: a store still has reads to issue on it
    output wire [1:0]          st_rd_lock,

    // array results still queued in the accumulator, per half
    input  wire [1:0]          acc_wr_pending,

    // accumulator line read port: data valid in the cycle after the read only
    output wire [ACC_BANKS-1:0]                lrd_en,
    output wire                                lrd_half,
    output wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] lrd_addr,
    input  wire [ACC_BANKS-1:0][31:0]          lrd_data,

    // D line store requests
    output wire                       sr_valid,
    input  wire                       sr_ready,
    output wire [DTCU_LINE_AW-1:0]    sr_line,
    output wire [DTCU_LINE_DATAW-1:0] sr_data,
    output wire [DTCU_LINE_BYTES-1:0] sr_byteen,

    // one D store was acknowledged by the memory
    input  wire                       sr_ack
);
    localparam STATIONARY_A = (ENGINE == DTCU_ENGINE_CLUSTER) ? 1 : 0;
    localparam TILE_M       = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_M     : DTCU_SOCKET_TILE_M;
    localparam TILE_N_MAX   = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_N_MAX : DTCU_SOCKET_TILE_N_MAX;
    localparam BANK_BITS    = `CLOG2(ACC_BANKS);

    localparam LINE_WORDS   = DTCU_LINE_WORDS;
    localparam POS_BITS     = `CLOG2(LINE_WORDS);
    localparam LEN_BITS     = POS_BITS + 1;
    localparam WADDR_W      = DTCU_ADDR_W - 2; // addresses in 4-byte words

    // Read cycles of a full segment. The words read in one cycle are
    // RD_PHASES apart: on the socket engine (bank = column / 4) they are on
    // different banks, on the cluster engine every word has its own bank.
    localparam RD_PHASES    = LINE_WORDS / ACC_BANKS;
    localparam PH_BITS      = `LOG2UP(RD_PHASES);

    // lines of one tile: a row of TILE_N_MAX words touches at most
    // TILE_N_MAX / 16 + 1 lines
    localparam CNT_BITS     = 10;

    localparam QUEUE_DATAW  = DTCU_LINE_AW + LINE_WORDS + DTCU_LINE_DATAW;

    localparam [2:0] ST_IDLE  = 3'd0;
    localparam [2:0] ST_SETUP = 3'd1; // row address product
    localparam [2:0] ST_WAITQ = 3'd2; // queued array results drain into the half
    localparam [2:0] ST_WALK  = 3'd3; // reads, until the last line is queued
    localparam [2:0] ST_FLUSH = 3'd4; // transfers and acknowledgements

    `STATIC_ASSERT (ACC_BANKS == ((ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_ACC_BANKS : DTCU_SOCKET_ACC_BANKS),
        ("ACC_BANKS does not match ENGINE"))
    `STATIC_ASSERT (ACC_ADDRW == `CLOG2(TILE_M * TILE_N_MAX / ACC_BANKS), ("ACC_ADDRW does not match ENGINE"))
    `STATIC_ASSERT (LINE_WORDS == 16, ("dtcu_seg_len assumes 16 words per line"))
    `STATIC_ASSERT (RD_PHASES * ACC_BANKS == LINE_WORDS, ("the accumulator banks must divide the words of a line"))
    `STATIC_ASSERT (TILE_M * (TILE_N_MAX / LINE_WORDS + 1) < (1 << CNT_BITS), ("line counters too narrow"))

    ///////////////////////////////////////////////////////////////////////////
    // Kick and state

    reg [2:0]               state;
    reg [1:0]               lock_r;
    reg                     k_half;
    reg [WADDR_W-1:0]       k_ptr;  // ptrD in words
    reg [31:0]              k_ldm;  // row stride in words
    reg [15:0]              k_m0, k_n0;
    reg [DTCU_M_BITS-1:0]   k_m_valid;
    reg [DTCU_N_BITS-1:0]   k_n_valid;
    reg [WADDR_W-1:0]       k_prod; // m0 * ldmD

    wire st_fire = st_valid && st_ready;

    assign st_ready   = (state == ST_IDLE);
    assign st_rd_lock = lock_r;
    assign lrd_half   = k_half;

    `RUNTIME_ASSERT (~st_fire || (st_kick.m_valid != 0 && st_kick.m_valid <= DTCU_M_BITS'(TILE_M)
                               && st_kick.n_valid != 0 && st_kick.n_valid <= DTCU_N_BITS'(TILE_N_MAX)),
        ("%t: store kick with %0d rows and %0d columns", $time, st_kick.m_valid, st_kick.n_valid))
    `RUNTIME_ASSERT (~st_fire || (st_kick.ptrD[1:0] == 2'd0), ("%t: store kick with a D pointer that is not word aligned", $time))
    `RUNTIME_ASSERT (~st_fire || st_kick.m_valid == DTCU_M_BITS'(1) || st_kick.ldmD >= 32'(st_kick.n_valid),
        ("%t: store kick with rows that overlap in memory (ldmD=%0d, columns=%0d)", $time, st_kick.ldmD, st_kick.n_valid))

    // address of the tile's first word: ptrD + (m0 * ldmD + n0) * 4, modulo the
    // address space. The product is registered, the sum is formed while the
    // store waits for the accumulator write queue.
    wire [WADDR_W-1:0] base_addr = k_ptr + k_prod + WADDR_W'(k_n0);

    // with an address narrower than the row stride field, the upper stride
    // bits fall outside the address space
    if (WADDR_W < 32) begin : g_ldm_upper
        `UNUSED_VAR (k_ldm[31:WADDR_W])
    end

    ///////////////////////////////////////////////////////////////////////////
    // Walk: one segment at a time, in row order

    reg [DTCU_M_BITS-1:0]   w_m;     // tile row
    reg [DTCU_N_BITS-1:0]   w_idx;   // tile column of the segment's first word
    reg [DTCU_N_BITS-1:0]   w_rem;   // words of the row from there on
    reg [WADDR_W-1:0]       w_addr;  // word address of the segment
    reg [WADDR_W-1:0]       w_nrow;  // word address of the next row
    reg                     w_open;  // the next read starts a new line
    reg                     w_done;  // all reads of the tile issued

    wire [POS_BITS-1:0]     seg_pos  = w_addr[POS_BITS-1:0];
    wire [DTCU_LINE_AW-1:0] seg_line = w_addr[WADDR_W-1:POS_BITS];
    wire [LEN_BITS-1:0]     seg_len  = dtcu_seg_len(w_rem, seg_pos);

    wire seg_row_end   = (w_rem == DTCU_N_BITS'(seg_len));
    wire seg_last_row  = (w_m == (k_m_valid - DTCU_M_BITS'(1)));
    wire seg_walk_end  = seg_row_end && seg_last_row;
    // the next segment is the rest of this row in the next line, or the start
    // of the next row, which may lie in the same line
    wire seg_nrow_same = (w_nrow[WADDR_W-1:POS_BITS] == seg_line);
    wire seg_line_end  = ~seg_row_end || seg_last_row || ~seg_nrow_same;

    wire queue_empty, queue_full;

    wire                    rd_phase_last;
    wire [LINE_WORDS-1:0]   rd_phase_sel; // segment words read in this phase
    wire [LINE_WORDS-1:0]   rd_word;      // segment words read in this cycle

    // A read is issued only if its data has a place one cycle later. Later
    // reads of a line go to the assembly register that already holds the
    // line. The first read of a line needs the register to be free, which a
    // queue that is not full guarantees: a line finished in this cycle
    // enters the queue now.
    wire rd_go       = (state == ST_WALK) && ~w_done && ~(w_open && queue_full);
    wire rd_seg_last = rd_go && rd_phase_last;
    wire rd_last     = rd_seg_last && seg_walk_end;

    `RUNTIME_ASSERT (~(rd_go && acc_wr_pending[k_half]),
        ("%t: array results queued for accumulator half %0d while it is stored", $time, k_half))

    // capture stage: the read issued in the previous cycle
    reg                     c_valid;
    reg                     c_first; // first read of its line
    reg                     c_last;  // last read of its line
    reg [DTCU_LINE_AW-1:0]  c_line;  // its line, which is also the line under assembly
    reg [DTCU_M_BITS-1:0]   c_m;
    reg [DTCU_N_BITS-1:0]   c_nbase; // tile column of line word 0
    reg [LINE_WORDS-1:0]    c_wen;   // line words it returns

    wire queue_push;

    always @(posedge clk) begin
        if (reset) begin
            state   <= ST_IDLE;
            lock_r  <= '0;
            k_half  <= 1'b0;
            w_done  <= 1'b0;
            c_valid <= 1'b0;
        end else begin
            c_valid <= rd_go;
            case (state)
            ST_IDLE: begin
                if (st_fire) begin
                    state  <= ST_SETUP;
                    k_half <= st_kick.half;
                    lock_r[st_kick.half] <= 1'b1;
                end
            end
            ST_SETUP: begin
                state <= ST_WAITQ;
            end
            ST_WAITQ: begin
                w_done <= 1'b0;
                if (~acc_wr_pending[k_half]) begin
                    state <= ST_WALK;
                end
            end
            ST_WALK: begin
                if (rd_last) begin
                    w_done <= 1'b1;
                    lock_r[k_half] <= 1'b0;
                end
                // after the last read the only line left is the last one
                if (w_done && queue_push) begin
                    state <= ST_FLUSH;
                end
            end
            ST_FLUSH: begin
                if (st_done) begin
                    state <= ST_IDLE;
                end
            end
            default: begin
                state <= ST_IDLE;
            end
            endcase
        end

        if (st_fire) begin
            k_ptr     <= st_kick.ptrD[DTCU_ADDR_W-1:2];
            k_ldm     <= st_kick.ldmD;
            k_m0      <= st_kick.m0;
            k_n0      <= st_kick.n0;
            k_m_valid <= st_kick.m_valid;
            k_n_valid <= st_kick.n_valid;
        end

        k_prod <= WADDR_W'(k_m0) * WADDR_W'(k_ldm);

        if (state == ST_WAITQ) begin
            w_m    <= '0;
            w_idx  <= '0;
            w_rem  <= k_n_valid;
            w_addr <= base_addr;
            w_nrow <= base_addr + WADDR_W'(k_ldm);
            w_open <= 1'b1;
        end else if (rd_seg_last) begin
            if (seg_row_end) begin
                w_m    <= w_m + DTCU_M_BITS'(1);
                w_idx  <= '0;
                w_rem  <= k_n_valid;
                w_addr <= w_nrow;
                w_nrow <= w_nrow + WADDR_W'(k_ldm);
                w_open <= ~seg_nrow_same;
            end else begin
                w_idx  <= w_idx + DTCU_N_BITS'(seg_len);
                w_rem  <= w_rem - DTCU_N_BITS'(seg_len);
                w_addr <= w_addr + WADDR_W'(seg_len);
                w_open <= 1'b1;
            end
        end else if (rd_go) begin
            w_open <= 1'b0;
        end

        if (rd_go) begin
            c_first <= w_open;
            c_last  <= rd_phase_last && seg_line_end;
            c_line  <= seg_line;
            c_m     <= w_m;
            c_nbase <= w_idx - DTCU_N_BITS'(seg_pos);
            c_wen   <= rd_word << seg_pos;
        end
    end

    // read phases of a segment: min(words, RD_PHASES). Phase c reads the
    // segment words c, c + RD_PHASES, c + 2 * RD_PHASES, ...
    if (RD_PHASES > 1) begin : g_phased
        reg [PH_BITS-1:0] phase_r;

        wire [PH_BITS-1:0] phase_end = (seg_len > LEN_BITS'(RD_PHASES)) ? PH_BITS'(RD_PHASES - 1)
                                                                        : PH_BITS'(seg_len - LEN_BITS'(1));
        always @(posedge clk) begin
            if (state == ST_WAITQ || rd_seg_last) begin
                phase_r <= '0;
            end else if (rd_go) begin
                phase_r <= phase_r + PH_BITS'(1);
            end
        end

        assign rd_phase_last = (phase_r == phase_end);
        for (genvar j = 0; j < LINE_WORDS; ++j) begin : g_sel
            assign rd_phase_sel[j] = (phase_r == PH_BITS'(j));
        end
    end else begin : g_single
        assign rd_phase_last = 1'b1;
        assign rd_phase_sel  = '1;
    end

    ///////////////////////////////////////////////////////////////////////////
    // Accumulator read: segment word j is tile element (w_m, w_idx + j)

    wire [LINE_WORDS-1:0][BANK_BITS-1:0] rd_bank;
    wire [LINE_WORDS-1:0][ACC_ADDRW-1:0] rd_addr;

    for (genvar j = 0; j < LINE_WORDS; ++j) begin : g_rd
        wire [DTCU_N_BITS-1:0] n = w_idx + DTCU_N_BITS'(j);
        assign rd_word[j] = rd_go && (LEN_BITS'(j) < seg_len) && rd_phase_sel[j];
        assign rd_bank[j] = BANK_BITS'(dtcu_acc_bank(STATIONARY_A, w_m, n));
        assign rd_addr[j] = ACC_ADDRW'(dtcu_acc_addr(STATIONARY_A, w_m, n));
    end

    reg [ACC_BANKS-1:0]                lrd_en_w;
    reg [ACC_BANKS-1:0][ACC_ADDRW-1:0] lrd_addr_w;
    always @(*) begin
        lrd_en_w   = '0;
        lrd_addr_w = '0;
        for (integer j = 0; j < LINE_WORDS; ++j) begin
            if (rd_word[j]) begin
                lrd_en_w[rd_bank[j]]   = 1'b1;
                lrd_addr_w[rd_bank[j]] = rd_addr[j];
            end
        end
    end
    assign lrd_en   = lrd_en_w;
    assign lrd_addr = lrd_addr_w;

    ///////////////////////////////////////////////////////////////////////////
    // Capture and line assembly: line word p is tile element (c_m, c_nbase + p)

    reg                         asm_done; // a finished line waits for the queue
    reg [LINE_WORDS-1:0]        asm_wen;
    reg [LINE_WORDS-1:0][31:0]  asm_data;

    wire [LINE_WORDS-1:0]       cap_wen;
    wire [LINE_WORDS-1:0]       mrg_wen;
    wire [LINE_WORDS-1:0][31:0] mrg_data;

    for (genvar p = 0; p < LINE_WORDS; ++p) begin : g_cap
        wire [DTCU_N_BITS-1:0] n    = c_nbase + DTCU_N_BITS'(p);
        wire [BANK_BITS-1:0]   bank = BANK_BITS'(dtcu_acc_bank(STATIONARY_A, c_m, n));
        // words of the line assembled so far; the first read of a line starts over
        wire                   keep = asm_wen[p] && ~c_first;

        assign cap_wen[p]  = c_valid && c_wen[p];
        assign mrg_wen[p]  = cap_wen[p] || keep;
        // a word that is not enabled is zero
        assign mrg_data[p] = cap_wen[p] ? lrd_data[bank] : (keep ? asm_data[p] : 32'd0);
    end

    // A finished line goes to the queue at once, or waits in the assembly
    // register while the queue is full.
    wire cap_push = c_valid && c_last && ~asm_done && ~queue_full;
    wire asm_push = asm_done && ~queue_full;
    assign queue_push = cap_push || asm_push;

    always @(posedge clk) begin
        if (reset) begin
            asm_done <= 1'b0;
        end else begin
            if (c_valid) begin
                asm_done <= c_last && ~cap_push;
            end else if (asm_push) begin
                asm_done <= 1'b0;
            end
        end
        if (c_valid) begin
            asm_wen  <= mrg_wen;
            asm_data <= mrg_data;
        end
    end

    // No read is issued while a finished line waits in the assembly register:
    // nothing overwrites the line, and c_line keeps its address.
    `RUNTIME_ASSERT (~(c_valid && asm_done), ("%t: store capture into an occupied line register", $time))

    ///////////////////////////////////////////////////////////////////////////
    // Output queue

    wire [LINE_WORDS-1:0] sr_wen;
    wire sr_fire = sr_valid && sr_ready;

    VX_fifo_queue #(
        .DATAW  (QUEUE_DATAW),
        .DEPTH  (2),
        .LUTRAM (1)
    ) out_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (queue_push),
        .pop      (sr_fire),
        .data_in  ({c_line, asm_done ? {asm_wen, asm_data} : {mrg_wen, mrg_data}}),
        .data_out ({sr_line, sr_wen, sr_data}),
        .empty    (queue_empty),
        .full     (queue_full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    assign sr_valid = ~queue_empty;

    for (genvar p = 0; p < LINE_WORDS; ++p) begin : g_byteen
        assign sr_byteen[4 * p +: 4] = {4{sr_wen[p]}};
    end

    ///////////////////////////////////////////////////////////////////////////
    // End of the kick: every line transferred and acknowledged

    reg [CNT_BITS-1:0] sent_cnt, ack_cnt;

    always @(posedge clk) begin
        if (reset || st_fire) begin
            sent_cnt <= '0;
            ack_cnt  <= '0;
        end else begin
            sent_cnt <= sent_cnt + CNT_BITS'(sr_fire);
            ack_cnt  <= ack_cnt + CNT_BITS'(sr_ack);
        end
    end

    assign st_done = (state == ST_FLUSH) && queue_empty && (ack_cnt == sent_cnt);

    `RUNTIME_ASSERT (~(sr_ack && (ack_cnt == sent_cnt)), ("%t: store acknowledgement without an outstanding D line", $time))

endmodule
