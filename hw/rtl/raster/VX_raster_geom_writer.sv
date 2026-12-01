// Copyright © 2019-2026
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

// Record writer and release window of the geometry front end.
//
// Each record the setup keeps gets the next primitive index (pid). Its
// rast_prim_t words the fragment stage reads (GFX_FS_PRIM_READ_MASK; every
// word with FULL_RECORD) and, when the pass has a varying buffer, its whole
// rast_vary_t are packed into line writes, one line per cycle, each carrying
// its byte enables, into a STORE_QUEUE-deep queue. Every write asks for an
// acknowledgement from where it is performed (the L2, or memory without one).
// The record itself (its head: scissor rectangle, edges, depth plane, and its
// bbox) waits in an OUT_FIFO-deep queue for the walk.
//
// Release rule: the walk may take record r only once the writes of r and of the
// RELEASE_AHEAD records after it are acknowledged, since a line the fragment
// stage caches can hold bytes of a record and of the records after it (a
// 64-byte line spans up to three 56-byte rast_vary_t), or once the pass has no
// more records and every write is acknowledged. The queue must therefore hold
// RELEASE_AHEAD + 1 records, or its head is never released.
//
// A record's writes are counted while it is packed; it counts as written only
// when packed and every write acknowledged. Pending records are a subset of the
// queue, so a slot per queue entry tracks them; acknowledgements come back
// tagged with the slot.
module VX_raster_geom_writer import VX_gpu_pkg::*; #(
    parameter PRIM_WORDS    = 55,   // sizeof(rast_prim_t) / 4
    parameter VARY_WORDS    = 14,   // sizeof(rast_vary_t) / 4
    parameter HEAD_WORDS    = 14,   // what the walk takes: scissor x/y, 3 edges, depth plane
    parameter LINE_SIZE     = 64,
    parameter ADDR_WIDTH    = `VX_CFG_MEM_ADDR_WIDTH,   // byte address
    parameter OUT_FIFO      = 4,
    parameter STORE_QUEUE   = 4,
    parameter RELEASE_AHEAD = 2,
    parameter TAG_WIDTH     = 8,
    parameter PID_BITS      = `VX_RASTER_PID_BITS,
    parameter BBOX_BITS     = 4 * 16,
    // known-bad control only: allow a release window shorter than a line's span
    parameter DBG_UNSAFE_RELEASE = 0
) (
    input  wire clk,
    input  wire reset,

    // pass
    input  wire                     start,          // a new pass: counters reset
    input  wire [ADDR_WIDTH-1:0]    prim_addr,      // rast_prim_t array (byte address, 4-aligned)
    input  wire [ADDR_WIDTH-1:0]    vary_addr,      // rast_vary_t array (0: none)
    input  wire [ADDR_WIDTH-1:0]    meta_addr,      // the pass's counters: P, and word 3 the stipple run
    input  wire                     stipple_strip,  // write the stipple run for the next pass
    input  wire [31:0]              stipple_run,
    input  wire                     full_record,    // debug: every rast_prim_t word
    input  wire                     producer_done,  // no more records this pass
    output wire                     pass_done,      // every record taken, every write acknowledged

    // records from setup (after the small-primitive cull)
    input  wire                     rec_valid,
    output wire                     rec_ready,
    input  wire [PRIM_WORDS-1:0][31:0] rec_prim,    // rast_prim_t words (head, read set; the rest 0)
    input  wire [VARY_WORDS-1:0][31:0] rec_vary,    // rast_vary_t
    input  wire [BBOX_BITS-1:0]     rec_bbox,

    // line writes (to the front end's memory port)
    output wire                     st_valid,
    output wire [ADDR_WIDTH-`CLOG2(LINE_SIZE)-1:0] st_addr,
    output wire [LINE_SIZE*8-1:0]   st_data,
    output wire [LINE_SIZE-1:0]     st_byteen,
    output wire [TAG_WIDTH-1:0]     st_tag,
    input  wire                     st_ready,

    // write acknowledgements
    input  wire                     ack_valid,
    input  wire [TAG_WIDTH-1:0]     ack_tag,

    // records to the walk
    output wire                     out_valid,
    output wire [PID_BITS-1:0]      out_pid,
    output wire [HEAD_WORDS-1:0][31:0] out_head,
    output wire [BBOX_BITS-1:0]     out_bbox,
    input  wire                     out_ready
);
    localparam LINE_WORDS = LINE_SIZE / 4;
    localparam LW_BITS    = `CLOG2(LINE_WORDS);
    localparam LA_BITS    = `CLOG2(LINE_SIZE);
    localparam LINE_ADDR_W = ADDR_WIDTH - LA_BITS;
    localparam PRIM_LINES = (PRIM_WORDS + LINE_WORDS - 1) / LINE_WORDS + 1;   // 5 at 64 B
    localparam VARY_LINES = (VARY_WORDS + LINE_WORDS - 1) / LINE_WORDS + 1;   // 2 at 64 B
    localparam NSLOTS     = 1 << `CLOG2(OUT_FIFO);
    localparam SLOT_BITS  = `UP(`CLOG2(NSLOTS));
    localparam CNT_BITS   = `CLOG2(PRIM_LINES + VARY_LINES + 1);
    localparam REC_BITS   = PID_BITS + 1;
    // tag: {meta, slot, sequence within the record}
    localparam SEQ_BITS   = CNT_BITS;
    `STATIC_ASSERT (TAG_WIDTH >= 1 + SLOT_BITS + SEQ_BITS, ("TAG_WIDTH too small"))
    `STATIC_ASSERT (OUT_FIFO >= RELEASE_AHEAD + 1, ("the record queue must hold RELEASE_AHEAD + 1 records"))
    `STATIC_ASSERT (DBG_UNSAFE_RELEASE || LINE_SIZE != 64 || RELEASE_AHEAD >= 2, ("a 64-byte line spans three rast_vary_t records"))

    // The fragment stage's read set (GFX_FS_PRIM_READ_MASK, gfx_frontend_abi.h):
    // zplane 11-13, bias 14, point 17-19, stipple 20-22, across 23-25, along 26-28,
    // smooth 29-31, zfloat 35-37, zorigin 38-39, facing 53.
    localparam logic [PRIM_WORDS-1:0] READ_MASK = PRIM_WORDS'(
        (64'h7 << 11) | (64'h1 << 14) | (64'h7 << 17) | (64'h7 << 20) | (64'h7 << 23) |
        (64'h7 << 26) | (64'h7 << 29) | (64'h7 << 35) | (64'h3 << 38) | (64'h1 << 53));

    // ── record intake and packing ─────────────────────────────────────

    typedef enum logic [2:0] { PK_IDLE, PK_PRIM, PK_VARY, PK_META, PK_DONE } pk_state_t;
    pk_state_t pk_state;
    logic [PRIM_WORDS-1:0][31:0] pk_prim;
    logic [VARY_WORDS-1:0][31:0] pk_vary;
    logic [ADDR_WIDTH-1:0] pk_paddr, pk_vaddr;       // this record's addresses
    logic [ADDR_WIDTH-1:0] next_paddr, next_vaddr;   // the next record's
    logic [2:0]            pk_line;                  // line within the record part
    logic [SLOT_BITS-1:0]  pk_slot;
    logic [SEQ_BITS-1:0]   pk_seq;
    logic [REC_BITS-1:0]   rec_count;                // records emitted this pass (= next pid)
    logic                  meta_word;                // 0: P, 1: the stipple run
    logic [1:0]            meta_pending;

    // out FIFO and per-slot write accounting
    logic [OUT_FIFO-1:0][PID_BITS-1:0]      q_pid;
    logic [OUT_FIFO-1:0][HEAD_WORDS*32-1:0] q_head;
    logic [OUT_FIFO-1:0][BBOX_BITS-1:0]     q_bbox;
    logic [`CLOG2(OUT_FIFO+1)-1:0] q_count;
    logic [`UP(`CLOG2(OUT_FIFO))-1:0] q_rd, q_wr;
    logic [NSLOTS-1:0]                slot_open;     // being packed
    logic [NSLOTS-1:0][CNT_BITS-1:0]  slot_pend;     // writes not yet acknowledged
    logic [REC_BITS-1:0]   ack_front;                // records 0 .. ack_front-1 fully written

    wire store_q_full;
    wire pk_push;              // a line write enters the store queue
    logic producer_done_r;     // the producer has no more records
    logic [ADDR_WIDTH-1:0] meta_a;
    assign meta_a = meta_addr + (meta_word ? ADDR_WIDTH'(12) : ADDR_WIDTH'(0));
    `UNUSED_VAR ({pk_paddr[1:0], pk_vaddr[1:0], meta_a[1:0]})   // word aligned

    // A record is accepted when the packer is idle and the queue has room.
    assign rec_ready = (pk_state == PK_IDLE) && (q_count < OUT_FIFO) && ~producer_done_r;
    wire rec_fire = rec_valid && rec_ready;

    // the line `pk_line` of the current part: word p of the line holds word
    // k = 16 x pk_line + p - o of the part, o the part's word offset in its first
    // line, when 0 <= k < the part's words (and k is in the read set for rast_prim_t)
    localparam IDX_W = LW_BITS + 3;   // pk_line and the word
    logic [LINE_SIZE*8-1:0] ln_data;
    logic [LINE_SIZE-1:0]   ln_byteen;
    logic [LINE_ADDR_W-1:0] ln_addr;
    logic                   ln_last;
    wire [LW_BITS-1:0] p_off = pk_paddr[LA_BITS-1:2];
    wire [LW_BITS-1:0] v_off = pk_vaddr[LA_BITS-1:2];
    always_comb begin
        ln_data   = '0;
        ln_byteen = '0;
        ln_addr   = '0;
        ln_last   = 1'b0;
        case (pk_state)
        PK_PRIM: begin
            ln_addr = pk_paddr[ADDR_WIDTH-1:LA_BITS] + LINE_ADDR_W'(pk_line);
            for (integer p = 0; p < LINE_WORDS; ++p) begin
                logic [IDX_W-1:0] k;
                k = {pk_line, LW_BITS'(p)} - IDX_W'(p_off);
                if ({pk_line, LW_BITS'(p)} >= IDX_W'(p_off) && k < IDX_W'(PRIM_WORDS)
                 && (full_record || READ_MASK[k[5:0]])) begin
                    ln_data[p*32 +: 32] = pk_prim[k[5:0]];
                    ln_byteen[p*4 +: 4] = 4'hf;
                end
            end
            ln_last = ({1'b0, pk_line} == 4'((32'(p_off) + PRIM_WORDS - 1) >> LW_BITS));
        end
        PK_VARY: begin
            ln_addr = pk_vaddr[ADDR_WIDTH-1:LA_BITS] + LINE_ADDR_W'(pk_line);
            for (integer p = 0; p < LINE_WORDS; ++p) begin
                logic [IDX_W-1:0] k;
                k = {pk_line, LW_BITS'(p)} - IDX_W'(v_off);
                if ({pk_line, LW_BITS'(p)} >= IDX_W'(v_off) && k < IDX_W'(VARY_WORDS)) begin
                    ln_data[p*32 +: 32] = pk_vary[k[3:0]];
                    ln_byteen[p*4 +: 4] = 4'hf;
                end
            end
            ln_last = ({1'b0, pk_line} == 4'((32'(v_off) + VARY_WORDS - 1) >> LW_BITS));
        end
        PK_META: begin
            // P at meta_addr, the stipple run at meta_addr + 12
            ln_addr = meta_a[ADDR_WIDTH-1:LA_BITS];
            ln_data[meta_a[LA_BITS-1:2]*32 +: 32] = meta_word ? stipple_run : 32'(rec_count);
            ln_byteen[meta_a[LA_BITS-1:2]*4 +: 4] = 4'hf;
            ln_last = meta_word || ~stipple_strip;
        end
        default:;
        endcase
    end

    // A line with no enabled byte (outside the read set) is skipped.
    // A packed line waits in a register (lq) for the store queue, so the packing
    // logic and the queue's write are in separate cycles.
    wire pk_active = (pk_state == PK_PRIM) || (pk_state == PK_VARY) || (pk_state == PK_META);
    wire ln_any    = (| ln_byteen);
    logic lq_valid;
    wire lq_pop    = lq_valid && ~store_q_full;
    wire lq_free   = ~lq_valid || lq_pop;
    assign pk_push = pk_active && ln_any && lq_free;
    wire pk_adv    = pk_active && (~ln_any || lq_free);

    always_ff @(posedge clk) begin
        if (reset || start) begin
            pk_state     <= PK_IDLE;
            pk_line      <= '0;
            pk_seq       <= '0;
            rec_count    <= '0;
            meta_word    <= 1'b0;
            next_paddr   <= prim_addr;
            next_vaddr   <= vary_addr;
            producer_done_r <= 1'b0;
        end else begin
            if (producer_done) begin
                producer_done_r <= 1'b1;
            end
            case (pk_state)
            PK_IDLE: begin
                if (rec_fire) begin
                    pk_state   <= PK_PRIM;
                    pk_prim    <= rec_prim;
                    pk_vary    <= rec_vary;
                    pk_paddr   <= next_paddr;
                    pk_vaddr   <= next_vaddr;
                    pk_slot    <= SLOT_BITS'(rec_count);
                    next_paddr <= next_paddr + ADDR_WIDTH'(PRIM_WORDS * 4);
                    next_vaddr <= next_vaddr + ADDR_WIDTH'(VARY_WORDS * 4);
                    pk_line    <= '0;
                    pk_seq     <= '0;
                    rec_count  <= rec_count + REC_BITS'(1);
                end else if (producer_done_r && ~rec_valid) begin
                    pk_state  <= PK_META;
                    meta_word <= 1'b0;
                end
            end
            PK_PRIM, PK_VARY: begin
                if (pk_adv) begin
                    if (pk_push) begin
                        pk_seq <= pk_seq + SEQ_BITS'(1);
                    end
                    if (ln_last) begin
                        pk_line  <= '0;
                        pk_state <= (pk_state == PK_PRIM && vary_addr != '0) ? PK_VARY : PK_IDLE;
                    end else begin
                        pk_line <= pk_line + 3'd1;
                    end
                end
            end
            PK_META: begin
                if (pk_adv) begin
                    if (ln_last) begin
                        pk_state <= PK_DONE;
                    end else begin
                        meta_word <= 1'b1;
                    end
                end
            end
            default:;
            endcase
        end
    end

    // ── store queue ───────────────────────────────────────────────────

    localparam ST_DATAW = LINE_ADDR_W + LINE_SIZE * 8 + LINE_SIZE + TAG_WIDTH;
    wire [TAG_WIDTH-1:0] pk_tag = TAG_WIDTH'({(pk_state == PK_META), pk_slot, pk_seq});
    wire st_empty;
    wire st_pop = st_valid && st_ready;
    logic [ST_DATAW-1:0] lq_data;
    always_ff @(posedge clk) begin
        if (reset || start) begin
            lq_valid <= 1'b0;
        end else begin
            if (lq_pop) begin
                lq_valid <= 1'b0;
            end
            if (pk_push) begin
                lq_valid <= 1'b1;
            end
        end
        if (pk_push) begin
            lq_data <= {ln_addr, ln_data, ln_byteen, pk_tag};
        end
    end
    VX_fifo_queue #(
        .DATAW (ST_DATAW),
        .DEPTH (STORE_QUEUE)
    ) store_queue (
        .clk      (clk),
        .reset    (reset || start),
        .push     (lq_pop),
        .pop      (st_pop),
        .data_in  (lq_data),
        .data_out ({st_addr, st_data, st_byteen, st_tag}),
        .empty    (st_empty),
        `UNUSED_PIN (alm_empty),
        .full     (store_q_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
    assign st_valid = ~st_empty;

    // ── write accounting and the release window ───────────────────────

    wire ack_meta = ack_valid && ack_tag[SLOT_BITS + SEQ_BITS];
    wire [SLOT_BITS-1:0] ack_slot = ack_tag[SEQ_BITS +: SLOT_BITS];
    wire ack_rec = ack_valid && ~ack_meta;
    wire pk_rec_push = pk_push && (pk_state != PK_META);
    wire [SLOT_BITS-1:0] front_slot = SLOT_BITS'(ack_front);
    wire front_done = (ack_front != rec_count) && ~slot_open[front_slot] && (slot_pend[front_slot] == '0);

    wire q_push = rec_fire;
    wire q_pop  = out_valid && out_ready;

    logic [NSLOTS-1:0][CNT_BITS-1:0] slot_pend_n;
    always_comb begin
        for (integer s = 0; s < NSLOTS; ++s) begin
            slot_pend_n[s] = slot_pend[s]
                           + CNT_BITS'((pk_rec_push && pk_slot == SLOT_BITS'(s)) ? 1 : 0)
                           - CNT_BITS'((ack_rec && ack_slot == SLOT_BITS'(s)) ? 1 : 0);
        end
    end

    always_ff @(posedge clk) begin
        if (reset || start) begin
            slot_open    <= '0;
            slot_pend    <= '0;
            ack_front    <= '0;
            meta_pending <= '0;
            q_count      <= '0;
            q_rd         <= '0;
            q_wr         <= '0;
        end else begin
            slot_pend <= slot_pend_n;
            if (rec_fire) begin
                slot_open[SLOT_BITS'(rec_count)] <= 1'b1;
            end
            if ((pk_state == PK_PRIM || pk_state == PK_VARY) && pk_adv && ln_last
             && ~(pk_state == PK_PRIM && vary_addr != '0)) begin
                slot_open[pk_slot] <= 1'b0;
            end
            if (front_done) begin
                ack_front <= ack_front + REC_BITS'(1);
            end
            meta_pending <= meta_pending + 2'((pk_push && pk_state == PK_META) ? 1 : 0) - 2'(ack_meta ? 1 : 0);
            if (q_push) begin
                q_wr <= (q_wr == $bits(q_wr)'(OUT_FIFO-1)) ? '0 : q_wr + 1'b1;
            end
            if (q_pop) begin
                q_rd <= (q_rd == $bits(q_rd)'(OUT_FIFO-1)) ? '0 : q_rd + 1'b1;
            end
            q_count <= q_count + $bits(q_count)'(q_push) - $bits(q_count)'(q_pop);
        end
    end

    always_ff @(posedge clk) begin
        if (q_push) begin
            q_pid[q_wr]  <= PID_BITS'(rec_count);
            q_head[q_wr] <= rec_prim[HEAD_WORDS-1:0];
            q_bbox[q_wr] <= rec_bbox;
        end
    end

    // The head record is released once it and the RELEASE_AHEAD records after it
    // are written, or once the pass has nothing more to write and all is written.
    wire [REC_BITS-1:0] head_rec = REC_BITS'(q_pid[q_rd]);
    wire all_packed  = (pk_state == PK_META) || (pk_state == PK_DONE);
    wire tail_flush  = all_packed && (ack_front == rec_count);
    wire released    = ({1'b0, ack_front} >= ({1'b0, head_rec} + (REC_BITS+1)'(1 + RELEASE_AHEAD))) || tail_flush;
    assign out_valid = (q_count != 0) && released;
    assign out_pid   = q_pid[q_rd];
    assign out_head  = q_head[q_rd];
    assign out_bbox  = q_bbox[q_rd];

    assign pass_done = (pk_state == PK_DONE) && (q_count == 0) && ~lq_valid && st_empty && (meta_pending == 0);

    // a record leaves only once released, so its writes are all acknowledged
    `RUNTIME_ASSERT (~q_pop || (ack_front > head_rec), ("%t: geometry record %0d released before its writes were acknowledged", $time, head_rec))
    `RUNTIME_ASSERT (~ack_rec || (slot_pend[ack_slot] != 0), ("%t: geometry write acknowledged with none outstanding", $time))

endmodule
