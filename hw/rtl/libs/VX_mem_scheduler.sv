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

`include "VX_platform.vh"

`TRACING_OFF
module VX_mem_scheduler #(
    parameter `STRING INSTANCE_ID = "",
    parameter CORE_REQS     = 1,
    parameter MEM_CHANNELS  = 1,
    parameter WORD_SIZE     = 4,
    parameter LINE_SIZE     = WORD_SIZE,
    parameter ADDR_WIDTH    = 32 - `CLOG2(WORD_SIZE),
    parameter USER_WIDTH    = 0,
    parameter TAG_WIDTH     = 8,
    parameter UUID_WIDTH    = 0, // upper section of the request tag contains the UUID
    // upper section of the request tag passed through to memory, not held in
    // the index table; the UUID is its top bits
    parameter TAG_PASS_WIDTH = UUID_WIDTH,
    parameter CORE_QUEUE_SIZE= 8,
    parameter MEM_QUEUE_SIZE= CORE_QUEUE_SIZE,
    // Outstanding pool depth (read slots in flight), decoupled from the
    // staging depth so clients can provision extra memory-level parallelism.
    parameter PENDING_SIZE  = CORE_QUEUE_SIZE,
    parameter RSP_PARTIAL   = 0,
    // 0 for a client that only ever reads: the staging queue then drops the
    // write-data field, which is the bulk of an entry once CORE_REQS is large.
    parameter RW_ENABLE     = 1,
    parameter CORE_OUT_BUF  = 0,
    parameter MEM_OUT_BUF   = 0,
    parameter LUTRAM        = 0,
    // Distributed RAM for the staging queue, kept separate from LUTRAM above
    // because the two differ by orders of magnitude in width. A staging entry
    // is CORE_REQS requests wide; once that is large, block RAM holds a few
    // entries across dozens of tiles at a percent of their capacity, scattered,
    // all feeding the one output register -- which then cannot be placed near
    // its own data. Distributed RAM lands in the slices that hold that register.
    parameter REQQ_LUTRAM   = 0,
    // the pending table's allocator takes its next slot from registers only
    // (VX_allocator FREE_REG): the response handshake leaves its encoder
    parameter IBUF_FREE_REG = 0,
    // the batch walk's dequeue takes the current batch's mask bit and its
    // last-batch test from registers: a side queue holds each entry's last
    // batch, so the staging queue's pop waits on neither the batch mask mux
    // nor the last-batch search (no coalescer only)
    parameter BATCH_REG     = 0,
    parameter REPORT_SENT   = 0,

    parameter WORD_WIDTH    = WORD_SIZE * 8,
    parameter LINE_WIDTH    = LINE_SIZE * 8,
    parameter COALESCE_ENABLE = (CORE_REQS > 1) && (LINE_SIZE != WORD_SIZE),
    parameter PER_LINE_REQS = LINE_SIZE / WORD_SIZE,
    parameter MERGED_REQS   = CORE_REQS / PER_LINE_REQS,
    parameter MEM_BATCHES   = `CDIV(MERGED_REQS, MEM_CHANNELS),
    parameter MEM_BATCH_BITS= `CLOG2(MEM_BATCHES),
    parameter MEM_QUEUE_ADDRW= `LOG2UP(COALESCE_ENABLE ? MEM_QUEUE_SIZE : PENDING_SIZE),
    parameter MEM_ADDR_WIDTH= ADDR_WIDTH - `CLOG2(PER_LINE_REQS),
    parameter MEM_TAG_WIDTH = TAG_PASS_WIDTH + MEM_QUEUE_ADDRW + MEM_BATCH_BITS,
    parameter PENDING_ADDRW = `LOG2UP(PENDING_SIZE)
) (
    input wire clk,
    input wire reset,

    // Core request
    input wire                              core_req_valid,
    input wire                              core_req_rw,
    input wire [CORE_REQS-1:0]              core_req_mask,
    input wire [CORE_REQS-1:0][WORD_SIZE-1:0] core_req_byteen,
    input wire [CORE_REQS-1:0][ADDR_WIDTH-1:0] core_req_addr,
    input wire [CORE_REQS-1:0][`UP(USER_WIDTH)-1:0] core_req_user,
    input wire [CORE_REQS-1:0][WORD_WIDTH-1:0] core_req_data,
    input wire [TAG_WIDTH-1:0]              core_req_tag,
    output wire                             core_req_ready,
    // core_req_ready for a read and for a write request: a requester whose
    // rw is known ahead of a shared request mux can take its own
    output wire                             core_req_ready_rd,
    output wire                             core_req_ready_wr,

    // REPORT_SENT distinguishes unsent requests from reads waiting for replies.
    output wire                             req_queue_empty,
    output wire                             req_queue_sent,
    output wire                             req_queue_rw_notify,

    // Core response
    output wire                             core_rsp_valid,
    output wire [CORE_REQS-1:0]             core_rsp_mask,
    output wire [CORE_REQS-1:0][WORD_WIDTH-1:0] core_rsp_data,
    output wire [TAG_WIDTH-1:0]             core_rsp_tag,
    output wire                             core_rsp_sop,
    output wire                             core_rsp_eop,
    input wire                              core_rsp_ready,

    // Memory request
    output wire                             mem_req_valid,
    output wire                             mem_req_rw,
    output wire [MEM_CHANNELS-1:0]          mem_req_mask,
    output wire [MEM_CHANNELS-1:0][LINE_SIZE-1:0] mem_req_byteen,
    output wire [MEM_CHANNELS-1:0][MEM_ADDR_WIDTH-1:0] mem_req_addr,
    output wire [MEM_CHANNELS-1:0][`UP(USER_WIDTH)-1:0] mem_req_user,
    output wire [MEM_CHANNELS-1:0][LINE_WIDTH-1:0] mem_req_data,
    output wire [MEM_TAG_WIDTH-1:0]         mem_req_tag,
    input wire                              mem_req_ready,

    // Memory response
    input wire                              mem_rsp_valid,
    input wire [MEM_CHANNELS-1:0]           mem_rsp_mask,
    input wire [MEM_CHANNELS-1:0][LINE_WIDTH-1:0] mem_rsp_data,
    input wire [MEM_TAG_WIDTH-1:0]          mem_rsp_tag,
    output wire                             mem_rsp_ready
);
    localparam BATCH_SEL_WIDTH = `UP(MEM_BATCH_BITS);
    localparam STALL_TIMEOUT   = 10000000;
    localparam TAG_ID_WIDTH    = TAG_WIDTH - TAG_PASS_WIDTH;
    localparam REQQ_TAG_WIDTH  = TAG_PASS_WIDTH + PENDING_ADDRW;
    localparam MERGED_TAG_WIDTH= TAG_PASS_WIDTH + MEM_QUEUE_ADDRW;
    localparam CORE_CHANNELS   = COALESCE_ENABLE ? CORE_REQS : MEM_CHANNELS;
    localparam CORE_BATCHES    = COALESCE_ENABLE ? 1 : MEM_BATCHES;
    localparam CORE_BATCH_BITS = `CLOG2(CORE_BATCHES);

    `STATIC_ASSERT ((MEM_CHANNELS <= CORE_REQS), ("invalid parameter"))
    `STATIC_ASSERT (`IS_DIVISBLE(CORE_REQS * WORD_SIZE, LINE_SIZE), ("invalid parameter"))
    `STATIC_ASSERT ((TAG_WIDTH >= TAG_PASS_WIDTH), ("invalid parameter"))
    `STATIC_ASSERT ((UUID_WIDTH <= TAG_PASS_WIDTH), ("invalid parameter"))
    `STATIC_ASSERT ((REPORT_SENT == 0) || (MEM_OUT_BUF == 0), ("REPORT_SENT requires an unbuffered memory request output"))
    `RUNTIME_ASSERT((~core_req_valid || core_req_mask != 0), ("invalid request mask"))

    wire                            ibuf_push;
    wire                            ibuf_pop;
    wire [PENDING_ADDRW-1:0]        ibuf_waddr;
    wire [PENDING_ADDRW-1:0]        ibuf_raddr;
    wire                            ibuf_full;
    wire                            ibuf_empty;
    wire [TAG_ID_WIDTH-1:0]         ibuf_din;
    wire [TAG_ID_WIDTH-1:0]         ibuf_dout;

    wire                            reqq_valid;
    wire [CORE_REQS-1:0]            reqq_mask;
    wire                            reqq_rw;
    wire [CORE_REQS-1:0][WORD_SIZE-1:0] reqq_byteen;
    wire [CORE_REQS-1:0][ADDR_WIDTH-1:0] reqq_addr;
    wire [CORE_REQS-1:0][`UP(USER_WIDTH)-1:0] reqq_user;
    wire [CORE_REQS-1:0][WORD_WIDTH-1:0] reqq_data;
    wire [REQQ_TAG_WIDTH-1:0]       reqq_tag;
    wire                            reqq_ready;

    wire                            reqq_valid_s;
    wire [MERGED_REQS-1:0]          reqq_mask_s;
    wire                            reqq_rw_s;
    wire [MERGED_REQS-1:0][LINE_SIZE-1:0] reqq_byteen_s;
    wire [MERGED_REQS-1:0][MEM_ADDR_WIDTH-1:0] reqq_addr_s;
    wire [MERGED_REQS-1:0][`UP(USER_WIDTH)-1:0] reqq_user_s;
    wire [MERGED_REQS-1:0][LINE_WIDTH-1:0] reqq_data_s;
    wire [MERGED_TAG_WIDTH-1:0]     reqq_tag_s;
    wire                            reqq_ready_s;

    wire                            mem_req_valid_s;
    wire [MEM_CHANNELS-1:0]         mem_req_mask_s;
    wire                            mem_req_rw_s;
    wire [MEM_CHANNELS-1:0][LINE_SIZE-1:0] mem_req_byteen_s;
    wire [MEM_CHANNELS-1:0][MEM_ADDR_WIDTH-1:0] mem_req_addr_s;
    wire [MEM_CHANNELS-1:0][`UP(USER_WIDTH)-1:0] mem_req_user_s;
    wire [MEM_CHANNELS-1:0][LINE_WIDTH-1:0] mem_req_data_s;
    wire [MEM_TAG_WIDTH-1:0]        mem_req_tag_s;
    wire                            mem_req_ready_s;

    wire                            mem_rsp_valid_s;
    wire [CORE_CHANNELS-1:0]        mem_rsp_mask_s;
    wire [CORE_CHANNELS-1:0][WORD_WIDTH-1:0] mem_rsp_data_s;
    wire [MEM_TAG_WIDTH-1:0]        mem_rsp_tag_s;
    wire                            mem_rsp_ready_s;

    wire                            crsp_valid;
    wire [CORE_REQS-1:0]            crsp_mask;
    wire [CORE_REQS-1:0][WORD_WIDTH-1:0] crsp_data;
    wire [TAG_WIDTH-1:0]            crsp_tag;
    wire                            crsp_sop;
    wire                            crsp_eop;
    wire                            crsp_ready;

    // Request queue //////////////////////////////////////////////////////////

    wire req_sent_all;

    wire ibuf_ready = (core_req_rw || ~ibuf_full);
    wire reqq_valid_in = core_req_valid && ibuf_ready;
    wire reqq_ready_in;

    wire [REQQ_TAG_WIDTH-1:0] reqq_tag_u;
    if (TAG_PASS_WIDTH != 0) begin : g_reqq_tag_u_pass
        assign reqq_tag_u = {core_req_tag[TAG_WIDTH-1 -: TAG_PASS_WIDTH], ibuf_waddr};
    end else begin : g_reqq_tag_u
        assign reqq_tag_u = ibuf_waddr;
    end

    if (RW_ENABLE != 0) begin : g_req_queue_rw
        VX_elastic_buffer #(
            .DATAW   (1 + CORE_REQS * (1 + WORD_SIZE + ADDR_WIDTH + `UP(USER_WIDTH) + WORD_WIDTH) + REQQ_TAG_WIDTH),
            .SIZE    (CORE_QUEUE_SIZE),
            .OUT_REG (1),
            .LUTRAM  (REQQ_LUTRAM)
        ) req_queue (
            .clk      (clk),
            .reset    (reset),
            .valid_in (reqq_valid_in),
            .ready_in (reqq_ready_in),
            .data_in  ({core_req_rw, core_req_mask, core_req_byteen, core_req_addr, core_req_user, core_req_data, reqq_tag_u}),
            .data_out ({reqq_rw,     reqq_mask,     reqq_byteen,     reqq_addr,     reqq_user,     reqq_data,     reqq_tag}),
            .valid_out(reqq_valid),
            .ready_out(reqq_ready)
        );
    end else begin : g_req_queue_ro
        `UNUSED_VAR (core_req_rw)
        `UNUSED_VAR (core_req_data)
        assign reqq_rw   = 1'b0;
        assign reqq_data = '0;
        VX_elastic_buffer #(
            .DATAW   (CORE_REQS * (1 + WORD_SIZE + ADDR_WIDTH + `UP(USER_WIDTH)) + REQQ_TAG_WIDTH),
            .SIZE    (CORE_QUEUE_SIZE),
            .OUT_REG (1),
            .LUTRAM  (REQQ_LUTRAM)
        ) req_queue (
            .clk      (clk),
            .reset    (reset),
            .valid_in (reqq_valid_in),
            .ready_in (reqq_ready_in),
            .data_in  ({core_req_mask, core_req_byteen, core_req_addr, core_req_user, reqq_tag_u}),
            .data_out ({reqq_mask,     reqq_byteen,     reqq_addr,     reqq_user,     reqq_tag}),
            .valid_out(reqq_valid),
            .ready_out(reqq_ready)
        );
    end

    // each entry's first batch is degenerate, its last batch, and whether
    // that is the first: formed at the queue input, held beside the entry
    wire                       reqq_deg0;
    wire                       reqq_last0;
    wire [BATCH_SEL_WIDTH-1:0] reqq_last;

    if (BATCH_REG != 0) begin : g_batch_side
        `STATIC_ASSERT (!COALESCE_ENABLE && (MEM_BATCHES > 1), ("invalid parameter"))
        wire [MEM_BATCHES-1:0] in_valids;
        wire [MEM_BATCHES-1:0][MEM_BATCH_BITS-1:0] in_idxs;
        wire [MEM_BATCH_BITS-1:0] in_last;
        for (genvar i = 0; i < MEM_BATCHES; ++i) begin : g_in_batch
            localparam LO = i * MEM_CHANNELS;
            localparam HI = `MIN(LO + MEM_CHANNELS, CORE_REQS);
            assign in_valids[i] = (| core_req_mask[HI-1:LO]);
            assign in_idxs[i]   = MEM_BATCH_BITS'(i);
        end
        VX_find_first #(
            .N       (MEM_BATCHES),
            .DATAW   (MEM_BATCH_BITS),
            .REVERSE (1)
        ) in_find_last (
            .valid_in  (in_valids),
            .data_in   (in_idxs),
            .data_out  (in_last),
            `UNUSED_PIN (valid_out)
        );
        // same depth and handshake as the staging queue, so the two hold the
        // same entries
        wire side_valid, side_ready_in;
        VX_elastic_buffer #(
            .DATAW   (2 + MEM_BATCH_BITS),
            .SIZE    (CORE_QUEUE_SIZE),
            .OUT_REG (1),
            .LUTRAM  (REQQ_LUTRAM)
        ) side_queue (
            .clk      (clk),
            .reset    (reset),
            .valid_in (reqq_valid_in),
            .ready_in (side_ready_in),
            .data_in  ({~in_valids[0], (in_last == '0), in_last}),
            .data_out ({reqq_deg0,     reqq_last0,      reqq_last}),
            .valid_out(side_valid),
            .ready_out(reqq_ready)
        );
        `RUNTIME_ASSERT(side_valid == reqq_valid && side_ready_in == reqq_ready_in, ("%t: side queue out of step", $time))
        `UNUSED_VAR ({side_valid, side_ready_in})
    end else begin : g_no_batch_side
        assign reqq_deg0  = 1'b0;
        assign reqq_last0 = 1'b0;
        assign reqq_last  = '0;
    end

    // can accept another request?
    assign core_req_ready = reqq_ready_in && ibuf_ready;
    assign core_req_ready_rd = reqq_ready_in && ~ibuf_full;
    assign core_req_ready_wr = reqq_ready_in;

    // request queue status. `coalescer_empty` (1 when no coalescer) keeps a
    // store still buffered in the coalescer from prematurely signalling empty.
    wire coalescer_empty;
    assign req_queue_rw_notify = reqq_valid && reqq_ready && reqq_rw;
    assign req_queue_empty = !reqq_valid && ibuf_empty && coalescer_empty;
    assign req_queue_sent  = (REPORT_SENT != 0) && !reqq_valid && coalescer_empty;

    // Index buffer ///////////////////////////////////////////////////////////

    wire core_req_fire = core_req_valid && core_req_ready;
    wire crsp_fire = crsp_valid && crsp_ready;

    assign ibuf_push  = core_req_fire && ~core_req_rw;
    assign ibuf_pop   = crsp_fire && crsp_eop;
    assign ibuf_raddr = mem_rsp_tag_s[CORE_BATCH_BITS +: PENDING_ADDRW];
    assign ibuf_din   = core_req_tag[TAG_ID_WIDTH-1:0];

    VX_index_buffer #(
        .DATAW (TAG_ID_WIDTH),
        .SIZE  (PENDING_SIZE),
        .LUTRAM(LUTRAM),
        .FREE_REG (IBUF_FREE_REG)
    ) req_ibuf (
        .clk          (clk),
        .reset        (reset),
        .acquire_en   (ibuf_push),
        .write_addr   (ibuf_waddr),
        .write_data   (ibuf_din),
        .read_data    (ibuf_dout),
        .read_addr    (ibuf_raddr),
        .release_en   (ibuf_pop),
        .full         (ibuf_full),
        .empty        (ibuf_empty)
    );

    `UNUSED_VAR (ibuf_empty)

    // Handle memory coalescing ///////////////////////////////////////////////

    if (COALESCE_ENABLE) begin : g_coalescer

        VX_mem_coalescer #(
            .INSTANCE_ID    (`SFORMATF(("%s-coalescer", INSTANCE_ID))),
            .NUM_REQS       (CORE_REQS),
            .DATA_IN_SIZE   (WORD_SIZE),
            .DATA_OUT_SIZE  (LINE_SIZE),
            .ADDR_WIDTH     (ADDR_WIDTH),
            .USER_WIDTH     (USER_WIDTH),
            .TAG_WIDTH      (REQQ_TAG_WIDTH),
            .TAG_PASS_WIDTH (TAG_PASS_WIDTH),
            .UUID_WIDTH     (UUID_WIDTH),
            .QUEUE_SIZE     (MEM_QUEUE_SIZE)
        ) coalescer (
            .clk            (clk),
            .reset          (reset),

            `UNUSED_PIN (misses),

            .empty          (coalescer_empty),

            // Input request
            .in_req_valid   (reqq_valid),
            .in_req_mask    (reqq_mask),
            .in_req_rw      (reqq_rw),
            .in_req_byteen  (reqq_byteen),
            .in_req_addr    (reqq_addr),
            .in_req_user    (reqq_user),
            .in_req_no_merge('0),
            .in_req_data    (reqq_data),
            .in_req_tag     (reqq_tag),
            .in_req_ready   (reqq_ready),

            // Input response
            .in_rsp_valid   (mem_rsp_valid_s),
            .in_rsp_mask    (mem_rsp_mask_s),
            .in_rsp_data    (mem_rsp_data_s),
            .in_rsp_tag     (mem_rsp_tag_s),
            .in_rsp_ready   (mem_rsp_ready_s),

            // Output request
            .out_req_valid  (reqq_valid_s),
            .out_req_mask   (reqq_mask_s),
            .out_req_rw     (reqq_rw_s),
            .out_req_byteen (reqq_byteen_s),
            .out_req_addr   (reqq_addr_s),
            .out_req_user   (reqq_user_s),
            .out_req_data   (reqq_data_s),
            .out_req_tag    (reqq_tag_s),
            .out_req_ready  (reqq_ready_s),

            // Output response
            .out_rsp_valid  (mem_rsp_valid),
            .out_rsp_mask   (mem_rsp_mask),
            .out_rsp_data   (mem_rsp_data),
            .out_rsp_tag    (mem_rsp_tag),
            .out_rsp_ready  (mem_rsp_ready)
        );

    end else begin : g_no_coalescer
        assign coalescer_empty = 1'b1;
        assign reqq_valid_s = reqq_valid;
        assign reqq_mask_s  = reqq_mask;
        assign reqq_rw_s    = reqq_rw;
        assign reqq_byteen_s= reqq_byteen;
        assign reqq_addr_s  = reqq_addr;
        assign reqq_user_s  = reqq_user;
        assign reqq_data_s  = reqq_data;
        assign reqq_tag_s   = reqq_tag;
        assign reqq_ready   = reqq_ready_s;

        assign mem_rsp_valid_s = mem_rsp_valid;
        assign mem_rsp_mask_s  = mem_rsp_mask;
        assign mem_rsp_data_s  = mem_rsp_data;
        assign mem_rsp_tag_s   = mem_rsp_tag;
        assign mem_rsp_ready   = mem_rsp_ready_s;

    end

    // Handle memory requests /////////////////////////////////////////////////

    wire [MEM_BATCHES-1:0][MEM_CHANNELS-1:0] mem_req_mask_b;
    wire [MEM_BATCHES-1:0][MEM_CHANNELS-1:0][LINE_SIZE-1:0] mem_req_byteen_b;
    wire [MEM_BATCHES-1:0][MEM_CHANNELS-1:0][MEM_ADDR_WIDTH-1:0] mem_req_addr_b;
    wire [MEM_BATCHES-1:0][MEM_CHANNELS-1:0][`UP(USER_WIDTH)-1:0] mem_req_user_b;
    wire [MEM_BATCHES-1:0][MEM_CHANNELS-1:0][LINE_WIDTH-1:0] mem_req_data_b;

    wire [BATCH_SEL_WIDTH-1:0] req_batch_idx;

    for (genvar i = 0; i < MEM_BATCHES; ++i) begin : g_mem_req_data_b
        for (genvar j = 0; j < MEM_CHANNELS; ++j) begin : g_j
            localparam r = i * MEM_CHANNELS + j;
            if (r < MERGED_REQS) begin : g_valid
                assign mem_req_mask_b[i][j]   = reqq_mask_s[r];
                assign mem_req_byteen_b[i][j] = reqq_byteen_s[r];
                assign mem_req_addr_b[i][j]   = reqq_addr_s[r];
                assign mem_req_user_b[i][j]   = reqq_user_s[r];
                assign mem_req_data_b[i][j]   = reqq_data_s[r];
            end else begin : g_padding
                assign mem_req_mask_b[i][j]   = 0;
                assign mem_req_byteen_b[i][j] = '0;
                assign mem_req_addr_b[i][j]   = '0;
                assign mem_req_user_b[i][j]   = '0;
                assign mem_req_data_b[i][j]   = '0;
            end
        end
    end

    assign mem_req_mask_s   = mem_req_mask_b[req_batch_idx];
    assign mem_req_rw_s     = reqq_rw_s;
    assign mem_req_byteen_s = mem_req_byteen_b[req_batch_idx];
    assign mem_req_addr_s   = mem_req_addr_b[req_batch_idx];
    assign mem_req_user_s   = mem_req_user_b[req_batch_idx];
    assign mem_req_data_s   = mem_req_data_b[req_batch_idx];

    if (MEM_BATCHES != 1) begin : g_batch
        reg [MEM_BATCH_BITS-1:0] req_batch_idx_r;

        wire is_degenerate_batch;
        wire is_last_batch;
        wire mem_req_valid_b = reqq_valid_s && ~is_degenerate_batch;
        wire mem_req_ready_b = mem_req_ready_s || is_degenerate_batch;

        always @(posedge clk) begin
            if (reset) begin
                req_batch_idx_r <= '0;
            end else begin
                if (reqq_valid_s && mem_req_ready_b) begin
                    if (req_sent_all) begin
                        req_batch_idx_r <= '0;
                    end else begin
                        req_batch_idx_r <= req_batch_idx_r + MEM_BATCH_BITS'(1);
                    end
                end
            end
        end

        wire [MEM_BATCHES-1:0] req_batch_valids;
        for (genvar i = 0; i < MEM_BATCHES; ++i) begin : g_req_batch
            assign req_batch_valids[i] = (| mem_req_mask_b[i]);
        end

        if (BATCH_REG != 0) begin : g_batch_reg
            // An entry's first batch takes the queued fields; each later one
            // takes registers formed as the walk advances to it. The queue
            // output holds while the walk is past the first batch.
            reg first_r, deg_r, last_r;
            wire [MEM_BATCHES-1:0] next_valids = req_batch_valids >> 1;
            always @(posedge clk) begin
                if (reset) begin
                    first_r <= 1'b1;
                end else if (reqq_valid_s && mem_req_ready_b) begin
                    first_r <= req_sent_all;
                end
                if (reqq_valid_s && mem_req_ready_b) begin
                    deg_r  <= ~next_valids[req_batch_idx_r];
                    last_r <= ((req_batch_idx_r + MEM_BATCH_BITS'(1)) == MEM_BATCH_BITS'(reqq_last));
                end
            end
            assign is_degenerate_batch = first_r ? reqq_deg0 : deg_r;
            assign is_last_batch       = first_r ? reqq_last0 : last_r;
        `ifdef SIMULATION
            wire [MEM_BATCHES-1:0][MEM_BATCH_BITS-1:0] chk_idxs;
            wire [MEM_BATCH_BITS-1:0] chk_last;
            for (genvar i = 0; i < MEM_BATCHES; ++i) begin : g_chk_idx
                assign chk_idxs[i] = MEM_BATCH_BITS'(i);
            end
            VX_find_first #(
                .N       (MEM_BATCHES),
                .DATAW   (MEM_BATCH_BITS),
                .REVERSE (1)
            ) chk_find_last (
                .valid_in  (req_batch_valids),
                .data_in   (chk_idxs),
                .data_out  (chk_last),
                `UNUSED_PIN (valid_out)
            );
            `RUNTIME_ASSERT(~reqq_valid_s || (first_r == (req_batch_idx_r == '0)
                         && is_degenerate_batch == ~(| mem_req_mask_s)
                         && is_last_batch == (req_batch_idx_r == chk_last)),
                            ("%t: registered batch control mismatch", $time))
        `endif
        end else begin : g_batch_comb
            wire [MEM_BATCHES-1:0][MEM_BATCH_BITS-1:0] req_batch_idxs;
            wire [MEM_BATCH_BITS-1:0] req_batch_idx_last;
            for (genvar i = 0; i < MEM_BATCHES; ++i) begin : g_req_batch_idx
                assign req_batch_idxs[i] = MEM_BATCH_BITS'(i);
            end
            VX_find_first #(
                .N       (MEM_BATCHES),
                .DATAW   (MEM_BATCH_BITS),
                .REVERSE (1)
            ) find_last (
                .valid_in  (req_batch_valids),
                .data_in   (req_batch_idxs),
                .data_out  (req_batch_idx_last),
                `UNUSED_PIN (valid_out)
            );
            assign is_degenerate_batch = ~(| mem_req_mask_s);
            assign is_last_batch       = (req_batch_idx_r == req_batch_idx_last);
            `UNUSED_VAR ({reqq_deg0, reqq_last0, reqq_last})
        end

        assign mem_req_valid_s = mem_req_valid_b;
        assign req_batch_idx = req_batch_idx_r;
        assign req_sent_all  = mem_req_ready_b && is_last_batch;
        assign mem_req_tag_s = {reqq_tag_s, req_batch_idx};

    end else begin : g_no_batch

        assign mem_req_valid_s = reqq_valid_s;
        assign req_batch_idx = '0;
        assign req_sent_all  = mem_req_ready_s;
        assign mem_req_tag_s = reqq_tag_s;
        `UNUSED_VAR ({reqq_deg0, reqq_last0, reqq_last})

    end

    assign reqq_ready_s = req_sent_all;

    wire [MEM_CHANNELS-1:0][`UP(USER_WIDTH)-1:0] mem_req_user_u;

    VX_elastic_buffer #(
        .DATAW   (MEM_CHANNELS + 1 + MEM_CHANNELS * (LINE_SIZE + MEM_ADDR_WIDTH + `UP(USER_WIDTH) + LINE_WIDTH) + MEM_TAG_WIDTH),
        .SIZE    (`TO_OUT_BUF_SIZE(MEM_OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(MEM_OUT_BUF))
    ) mem_req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (mem_req_valid_s),
        .ready_in  (mem_req_ready_s),
        .data_in   ({mem_req_mask_s, mem_req_rw_s, mem_req_byteen_s, mem_req_addr_s, mem_req_user_s, mem_req_data_s, mem_req_tag_s}),
        .data_out  ({mem_req_mask,   mem_req_rw,   mem_req_byteen,   mem_req_addr,   mem_req_user_u, mem_req_data,   mem_req_tag}),
        .valid_out (mem_req_valid),
        .ready_out (mem_req_ready)
    );

    if (USER_WIDTH != 0) begin : g_mem_req_user
        assign mem_req_user = mem_req_user_u;
    end else begin : g_mem_req_user_0
        `UNUSED_VAR (mem_req_user_u)
        assign mem_req_user = '0;
    end

    // Handle memory responses ////////////////////////////////////////////////

    wire [BATCH_SEL_WIDTH-1:0] rsp_batch_idx;
    if (CORE_BATCHES > 1) begin : g_rsp_batch_idx
        assign rsp_batch_idx = mem_rsp_tag_s[CORE_BATCH_BITS-1:0];
    end else begin : g_rsp_batch_idx_0
        assign rsp_batch_idx = '0;
    end

    if (CORE_REQS == 1) begin : g_rsp_1
        `UNUSED_VAR (rsp_batch_idx)

        assign crsp_valid = mem_rsp_valid_s;
        assign crsp_mask  = mem_rsp_mask_s;
        assign crsp_sop   = 1'b1;
        assign crsp_eop   = 1'b1;
        assign crsp_data  = mem_rsp_data_s;

        assign mem_rsp_ready_s = crsp_ready;

    end else begin : g_rsp_N

        reg [PENDING_SIZE-1:0][CORE_REQS-1:0] rsp_rem_mask;
        wire [CORE_REQS-1:0] rsp_rem_mask_n, curr_mask;

        for (genvar r = 0; r < CORE_REQS; ++r) begin : g_curr_mask
            localparam i = r / CORE_CHANNELS;
            localparam j = r % CORE_CHANNELS;
            assign curr_mask[r] = (BATCH_SEL_WIDTH'(i) == rsp_batch_idx) && mem_rsp_mask_s[j];
        end

        assign rsp_rem_mask_n = rsp_rem_mask[ibuf_raddr] & ~curr_mask;

        wire mem_rsp_fire_s = mem_rsp_valid_s && mem_rsp_ready_s;

        always @(posedge clk) begin
            if (ibuf_push) begin
                rsp_rem_mask[ibuf_waddr] <= core_req_mask;
            end
            if (mem_rsp_fire_s) begin
                rsp_rem_mask[ibuf_raddr] <= rsp_rem_mask_n;
            end
        end

        // rsp_rem_mask and rsp_sop_r below both write the incoming request's
        // slot before writing the retiring one's, so if a slot is acquired in
        // the same cycle a response for it is consumed, the retiring packet's
        // update lands last and the new occupant inherits its remainder. A zero
        // remainder marks the new load complete on its first beat, releasing the
        // slot while lanes are still outstanding; those later lanes then answer
        // against a reallocated slot and carry another instruction's rd.
        `RUNTIME_ASSERT(~(ibuf_push && mem_rsp_fire_s && (ibuf_waddr == ibuf_raddr)),
            ("%t: *** slot %0d acquired while a response for it is consumed", $time, ibuf_waddr))

        wire rsp_complete = ~(| rsp_rem_mask_n) || (CORE_REQS == 1);

        if (RSP_PARTIAL != 0) begin : g_rsp_partial

            reg [PENDING_SIZE-1:0] rsp_sop_r;

            always @(posedge clk) begin
                if (ibuf_push) begin
                    rsp_sop_r[ibuf_waddr] <= 1;
                end
                if (mem_rsp_fire_s) begin
                    rsp_sop_r[ibuf_raddr] <= 0;
                end
            end

            assign crsp_valid = mem_rsp_valid_s;
            assign crsp_mask  = curr_mask;
            assign crsp_sop   = rsp_sop_r[ibuf_raddr];

            for (genvar r = 0; r < CORE_REQS; ++r) begin : g_crsp_data
                localparam j = r % CORE_CHANNELS;
                assign crsp_data[r] = mem_rsp_data_s[j];
            end

            assign mem_rsp_ready_s = crsp_ready;

        end else begin : g_rsp_full

            wire [CORE_CHANNELS-1:0][CORE_BATCHES-1:0][WORD_WIDTH-1:0] rsp_store_n;
            wire [CORE_REQS-1:0] rsp_orig_mask;

            for (genvar i = 0; i < CORE_CHANNELS; ++i) begin : g_rsp_store
                for (genvar j = 0; j < CORE_BATCHES; ++j) begin : g_j
                    wire [WORD_WIDTH-1:0] rsp_store_rdata;
                    // A lane of the fragment at the input reads its own word
                    // whether or not the fragment fires, so the response
                    // holds its data while the caller stalls it.
                    wire rsp_cur  = (BATCH_SEL_WIDTH'(j) == rsp_batch_idx)
                                 && ((CORE_CHANNELS == 1) || mem_rsp_mask_s[i]);
                    wire rsp_wren = mem_rsp_fire_s && rsp_cur;
                    VX_dp_ram #(
                        .DATAW  (WORD_WIDTH),
                        .SIZE   (PENDING_SIZE),
                        .LUTRAM (LUTRAM)
                    ) rsp_store (
                        .clk   (clk),
                        .reset (reset),
                        .read  (1'b1),
                        .write (rsp_wren),
                        .wren  (1'b1),
                        .waddr (ibuf_raddr),
                        .wdata (mem_rsp_data_s[i]),
                        .raddr (ibuf_raddr),
                        .rdata (rsp_store_rdata)
                    );
                    assign rsp_store_n[i][j] = rsp_cur ? mem_rsp_data_s[i] : rsp_store_rdata;
                end
            end

            VX_dp_ram #(
                .DATAW  (CORE_REQS),
                .SIZE   (PENDING_SIZE),
                .LUTRAM (LUTRAM)
            ) rsp_orig_mask_ram (
                .clk   (clk),
                .reset (reset),
                .read  (1'b1),
                .write (ibuf_push),
                .wren  (1'b1),
                .waddr (ibuf_waddr),
                .wdata (core_req_mask),
                .raddr (ibuf_raddr),
                .rdata (rsp_orig_mask)
            );

            assign crsp_valid = mem_rsp_valid_s && rsp_complete;
            assign crsp_mask  = rsp_orig_mask;
            assign crsp_sop   = 1'b1;

            for (genvar r = 0; r < CORE_REQS; ++r) begin : g_crsp_data
                localparam i = r / CORE_CHANNELS;
                localparam j = r % CORE_CHANNELS;
                assign crsp_data[r] = rsp_store_n[j][i];
            end

            // The completion test reduces over every lane of the request, and
            // this is where that reduction entered the response store's own
            // write enable, once per lane. Gating only on room in the output
            // buffer costs throughput while the caller is already stalling,
            // which is the one time there is nothing to gain by accepting.
            assign mem_rsp_ready_s = crsp_ready;
        end

        assign crsp_eop = rsp_complete;
    end

    if (TAG_PASS_WIDTH != 0) begin : g_crsp_tag
        assign crsp_tag = {mem_rsp_tag_s[MEM_TAG_WIDTH-1 -: TAG_PASS_WIDTH], ibuf_dout};
    end else begin : g_crsp_tag_0
        assign crsp_tag = ibuf_dout;
    end

    // Send response to caller

    VX_elastic_buffer #(
        .DATAW   (CORE_REQS + 1 + 1 + (CORE_REQS * WORD_WIDTH) + TAG_WIDTH),
        .SIZE    (`TO_OUT_BUF_SIZE(CORE_OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(CORE_OUT_BUF))
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (crsp_valid),
        .ready_in  (crsp_ready),
        .data_in   ({crsp_mask,     crsp_sop,     crsp_eop,     crsp_data,     crsp_tag}),
        .data_out  ({core_rsp_mask, core_rsp_sop, core_rsp_eop, core_rsp_data, core_rsp_tag}),
        .valid_out (core_rsp_valid),
        .ready_out (core_rsp_ready)
    );

`ifdef SIMULATION
    wire [`UP(UUID_WIDTH)-1:0] req_dbg_uuid;

    if (UUID_WIDTH != 0) begin : g_req_dbg_uuid
        assign req_dbg_uuid = core_req_tag[TAG_WIDTH-1 -: UUID_WIDTH];
    end else begin : g_req_dbg_uuid_0
        assign req_dbg_uuid = '0;
    end

    reg [(`UP(UUID_WIDTH) + TAG_ID_WIDTH + 64)-1:0] pending_reqs_time [PENDING_SIZE-1:0];
    reg [PENDING_SIZE-1:0] pending_reqs_valid;

    always @(posedge clk) begin
        if (reset) begin
            pending_reqs_valid <= '0;
        end else begin
            if (ibuf_push) begin
                pending_reqs_valid[ibuf_waddr] <= 1'b1;
            end
            if (ibuf_pop) begin
                pending_reqs_valid[ibuf_raddr] <= 1'b0;
            end
        end

        if (ibuf_push) begin
            pending_reqs_time[ibuf_waddr] <= {req_dbg_uuid, ibuf_din, $time};
        end

        for (integer i = 0; i < PENDING_SIZE; ++i) begin
            if (pending_reqs_valid[i]) begin
                `ASSERT(($time - pending_reqs_time[i][63:0]) < STALL_TIMEOUT,
                    ("response timeout: tag=0x%0h (#%0d)", pending_reqs_time[i][64 +: TAG_ID_WIDTH], pending_reqs_time[i][64+TAG_ID_WIDTH +: `UP(UUID_WIDTH)]));
            end
        end
    end
`endif

    ///////////////////////////////////////////////////////////////////////////

`ifdef DBG_TRACE_MEM
    import "DPI-C" function void dpi_trace(input int level, input string format /*verilator sformat*/);

    wire [`UP(UUID_WIDTH)-1:0] mem_req_dbg_uuid;
    wire [`UP(UUID_WIDTH)-1:0] mem_rsp_dbg_uuid;
    wire [`UP(UUID_WIDTH)-1:0] rsp_dbg_uuid;

    if (UUID_WIDTH != 0) begin : g_dbg_uuid
        assign mem_req_dbg_uuid = mem_req_tag_s[MEM_TAG_WIDTH-1 -: UUID_WIDTH];
        assign mem_rsp_dbg_uuid = mem_rsp_tag_s[MEM_TAG_WIDTH-1 -: UUID_WIDTH];
        assign rsp_dbg_uuid     = core_rsp_tag[TAG_WIDTH-1 -: UUID_WIDTH];
    end else begin : g_dbg_uuid_0
        assign mem_req_dbg_uuid = '0;
        assign mem_rsp_dbg_uuid = '0;
        assign rsp_dbg_uuid     = '0;
    end

    wire [PENDING_ADDRW-1:0] ibuf_waddr_s = mem_req_tag_s[MEM_BATCH_BITS +: PENDING_ADDRW];

    wire mem_req_fire_s = mem_req_valid_s && mem_req_ready_s;

    always @(posedge clk) begin
        if (core_req_fire) begin
            if (core_req_rw) begin
                `TRACE(2, ("%t: %s core-req-wr: valid=%b, addr=", $time, INSTANCE_ID, core_req_mask))
                `TRACE_ARRAY1D(2, "0x%h", core_req_addr, CORE_REQS)
                `TRACE(2, (", byteen="))
                `TRACE_ARRAY1D(2, "0x%h", core_req_byteen, CORE_REQS)
                `TRACE(2, (", data="))
                `TRACE_ARRAY1D(2, "0x%0h", core_req_data, CORE_REQS)
            end else begin
                `TRACE(2, ("%t: %s core-req-rd: valid=%b, addr=", $time, INSTANCE_ID, core_req_mask))
                `TRACE_ARRAY1D(2, "0x%h", core_req_addr, CORE_REQS)
            end
            `TRACE(2, (", tag=0x%0h (#%0d)\n", core_req_tag, req_dbg_uuid))
        end
        if (core_rsp_valid && core_rsp_ready) begin
            `TRACE(2, ("%t: %s core-rsp: valid=%b, sop=%b, eop=%b, data=", $time, INSTANCE_ID, core_rsp_mask, core_rsp_sop, core_rsp_eop))
            `TRACE_ARRAY1D(2, "0x%0h", core_rsp_data, CORE_REQS)
            `TRACE(2, (", tag=0x%0h (#%0d)\n", core_rsp_tag, rsp_dbg_uuid))
        end
        if (| mem_req_fire_s) begin
            if (| mem_req_rw_s) begin
                `TRACE(2, ("%t: %s mem-req-wr: valid=%b, addr=", $time, INSTANCE_ID, mem_req_mask_s))
                `TRACE_ARRAY1D(2, "0x%h", mem_req_addr_s, CORE_CHANNELS)
                `TRACE(2, (", byteen="))
                `TRACE_ARRAY1D(2, "0x%h", mem_req_byteen_s, CORE_CHANNELS)
                `TRACE(2, (", data="))
                `TRACE_ARRAY1D(2, "0x%0h", mem_req_data_s, CORE_CHANNELS)
            end else begin
                `TRACE(2, ("%t: %s mem-req-rd: valid=%b, addr=", $time, INSTANCE_ID, mem_req_mask_s))
                `TRACE_ARRAY1D(2, "0x%h", mem_req_addr_s, CORE_CHANNELS)
            end
            `TRACE(2, (", ibuf_idx=%0d, batch_idx=%0d (#%0d)\n", ibuf_waddr_s, req_batch_idx, mem_req_dbg_uuid))
        end
        if (mem_rsp_valid_s && mem_rsp_ready_s) begin
            `TRACE(2, ("%t: %s mem-rsp: valid=%b, data=", $time, INSTANCE_ID, mem_rsp_mask_s))
            `TRACE_ARRAY1D(2, "0x%0h", mem_rsp_data_s, CORE_CHANNELS)
            `TRACE(2, (", ibuf_idx=%0d, batch_idx=%0d (#%0d)\n", ibuf_raddr, rsp_batch_idx, mem_rsp_dbg_uuid))
        end
    end
`endif

endmodule
`TRACING_ON
