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

// Warp-wide local memory. It takes whole warp requests from the LSU blocks and
// serves each in bank-conflict-free passes (VX_lmem_engine): same-word reads
// are broadcast to every lane reading the word, conflicting lanes replay, and
// requests retire in order, so every lane's accesses reach the banks in program
// order.
//
// With several LSU blocks a second engine, for plain reads only, works the
// banks' second port, so two warps' reads go through each cycle. Stores and
// atomics use the first engine alone: one enters it only once the read engine
// has drained, and the read engine takes no read while a store or atomic sits in
// the first engine, while one waited at an input the cycle before, or in a cycle
// the first engine may be taking one. A write therefore never meets a read of
// the other port in a bank, and keeps its order against every read.
//
// Agents other than the LSU (the DXA writing, the TCU reading) take whole bank
// rows through two DMA ports, one for row writes and one for row reads. A DMA
// request seen in one cycle gets the banks the next: no pass is issued in a
// cycle a DMA request is seen, and it is accepted in the cycle that follows.
// With both ports and several LSU blocks, row reads use the banks' second port,
// so a row write and a row read go through in the same cycle; a read of the
// row written in that cycle returns undefined data, as a race the kernel's
// barrier rules out. With one LSU block the banks are single-ported, and the
// two alternate.
// An atomic owns its bank for three cycles (read, capture, write back), so no
// pass or DMA access is issued in the two cycles after an atomic pass.
//
// A 64-bit atomic of a 32-bit hart (AMO64) comes as one request whose two lanes
// hold the low word, on an even word, and the high word: one pass gives them two
// adjacent banks on one row and reads both old words as the response. The
// banks' own atomic stage works a word at a time, so the pair's 64-bit result is
// computed apart, registered to keep the 64-bit ALU off the SRAM write path, and
// written to both banks a cycle later than a word atomic's, so nothing reaches
// the banks in the three cycles after a wide atomic's pass.
module VX_lmem_unit import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",

    // Size in bytes
    parameter SIZE          = (1024*16),
    // Number of LSU blocks
    parameter NUM_BLOCKS    = 1,
    // Lanes of a warp request
    parameter NUM_LANES     = 4,
    // Number of banks
    parameter NUM_BANKS     = 4,
    // Size of a word in bytes
    parameter WORD_SIZE     = `VX_CFG_XLEN/8,
    // Size of a request lane in bytes, a whole number of words
    parameter LANE_SIZE     = WORD_SIZE,
    // Word address width
    parameter ADDR_WIDTH    = `CLOG2(SIZE / WORD_SIZE),
    // Request tag size
    parameter TAG_WIDTH     = 16,

    // Enable the DMA row-write and row-read ports
    parameter DMA_WR_ENABLE = 0,
    parameter DMA_RD_ENABLE = 0,
    // Row-read tag size
    parameter DMA_TAG_WIDTH = 1,

    // Synthesize atomic-op + LR/SC logic in the banks
    parameter AMO_ENABLE    = 0
) (
    input wire clk,
    input wire reset,

`ifdef PERF_ENABLE
    output lmem_perf_t lmem_perf,
`endif

    // LSU blocks' warp requests
    VX_lsu_mem_if.slave lsu_mem_if [NUM_BLOCKS],

    // DMA row writes and row reads
    VX_mem_bus_if.slave dma_wr_if,
    VX_mem_bus_if.slave dma_rd_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam WORD_WIDTH      = WORD_SIZE * 8;
    localparam NUM_WORDS       = SIZE / WORD_SIZE;
    localparam WORDS_PER_BANK  = NUM_WORDS / NUM_BANKS;
    localparam BANK_ADDR_WIDTH = `CLOG2(WORDS_PER_BANK);
    localparam BLOCK_BITS      = `CLOG2(NUM_BLOCKS);
    localparam BLOCK_WIDTH     = `UP(BLOCK_BITS);
    localparam DUAL            = (NUM_BLOCKS > 1);
    // With both DMA ports, row reads take the banks' second port when there is
    // one, and otherwise alternate with row writes on the first.
    localparam DMA_RD_PORT_B   = DMA_WR_ENABLE && DMA_RD_ENABLE && DUAL;
    localparam DMA_SHARED      = DMA_WR_ENABLE && DMA_RD_ENABLE && !DUAL;
    // A pass's response reaches its block's response register four cycles
    // after the pass at the earliest, and its slot is free for a pass the cycle
    // after the block takes it: eight slots keep one pass per cycle going.
    localparam RSP_QUEUE_SIZE  = 8;
    localparam DONE_WIDTH      = `CLOG2(NUM_BLOCKS + 1);
    localparam AMO_OP_WIDTH    = $bits(amo_op_e);
    // Compare-and-swap adds a comparand: the request's data word already
    // carries the swap value, so the third operand needs its own room.
`ifdef VX_CFG_EXT_ZACAS_ENABLE
    localparam AMO_CMP_WIDTH   = AMO_CMP_BITS;
`else
    localparam AMO_CMP_WIDTH   = 0;
`endif
`ifdef VX_CFG_EXT_AMO64_ENABLE
    localparam AMO_WIDE_ENABLE = (AMO_ENABLE != 0) ? 1 : 0;
`else
    localparam AMO_WIDE_ENABLE = 0;
`endif
    // per lane: the hart id that holds a reservation, and the comparand
    localparam LANE_SB_WIDTH   = AMO_ENABLE ? (HART_ID_WIDTH + AMO_CMP_WIDTH) : 0;
    localparam PAYLOAD_WIDTH   = WORD_WIDTH + WORD_SIZE + LANE_SB_WIDTH;
    // common to all lanes: the atomic op, its signedness, and whether it is a
    // 64-bit atomic of a 32-bit hart
    localparam ATTR_WIDTH      = AMO_OP_WIDTH + 1 + AMO_WIDE_ENABLE;
    // A lane of several words accesses the word it addresses, in its first
    // word, or reads all of its aligned words: a request's lanes do one or the
    // other, and the engines serve a whole lane's words in one pass.
    localparam LANE_WORDS      = LANE_SIZE / WORD_SIZE;

    `STATIC_ASSERT(ADDR_WIDTH == (BANK_ADDR_WIDTH + `CLOG2(NUM_BANKS)), ("invalid parameter"))
    `STATIC_ASSERT(`IS_POW2(NUM_BANKS), ("invalid parameter"))
    `STATIC_ASSERT(`IS_POW2(LANE_WORDS) && (LANE_SIZE == LANE_WORDS * WORD_SIZE), ("invalid parameter"))

    // the blocks' requests

    wire [NUM_BLOCKS-1:0]                                   in_valid;
    wire [NUM_BLOCKS-1:0]                                   in_rw;
    wire [NUM_BLOCKS-1:0]                                   in_amo;
    wire [NUM_BLOCKS-1:0]                                   in_read;
    wire [NUM_BLOCKS-1:0][ATTR_WIDTH-1:0]                   in_attr;
    wire [NUM_BLOCKS-1:0][NUM_LANES-1:0]                    in_mask;
    wire [NUM_BLOCKS-1:0][NUM_LANES-1:0][ADDR_WIDTH-1:0]    in_addr;
    wire [NUM_BLOCKS-1:0][NUM_LANES-1:0][PAYLOAD_WIDTH-1:0] in_payload;
    // a read of whole lanes: only it enables a lane's last word
    wire [NUM_BLOCKS-1:0]                                   in_whole;
    wire [NUM_BLOCKS-1:0][TAG_WIDTH-1:0]                    in_tag;
    wire [NUM_BLOCKS-1:0]                                   in_ready;

    for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_in
        // the atomic op is the same on every lane of a request
        mem_bus_attr_t attr0;
        assign attr0 = mem_bus_attr_t'(lsu_mem_if[k].req_data.user[0]);
        assign in_valid[k] = lsu_mem_if[k].req_valid;
        assign in_rw[k]    = lsu_mem_if[k].req_data.rw;
        assign in_amo[k]   = AMO_ENABLE ? attr0.amo.amo_valid : 1'b0;
        assign in_read[k]  = ~in_rw[k] && ~in_amo[k];
    `ifdef VX_CFG_EXT_AMO64_ENABLE
        assign in_attr[k]  = AMO_ENABLE ? {attr0.amo.amo_wide, attr0.amo.amo_op, attr0.amo.amo_unsigned} : '0;
    `else
        assign in_attr[k]  = AMO_ENABLE ? {attr0.amo.amo_op, attr0.amo.amo_unsigned} : '0;
    `endif
        assign in_mask[k]  = lsu_mem_if[k].req_data.mask;
        assign in_tag[k]   = lsu_mem_if[k].req_data.tag;
        assign in_whole[k] = (LANE_WORDS > 1) && lsu_mem_if[k].req_data.byteen[0][LANE_SIZE-1];
        `UNUSED_VAR (attr0)
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
            // a lane's first word carries its access's byte enables and data
            wire [WORD_SIZE-1:0]  lane_byteen = lsu_mem_if[k].req_data.byteen[i][WORD_SIZE-1:0];
            wire [WORD_WIDTH-1:0] lane_data   = lsu_mem_if[k].req_data.data[i][WORD_WIDTH-1:0];
            assign in_addr[k][i] = lsu_mem_if[k].req_data.addr[i][ADDR_WIDTH-1:0];
            if (AMO_ENABLE != 0) begin : g_amo
                mem_bus_attr_t lane_attr;
                assign lane_attr = mem_bus_attr_t'(lsu_mem_if[k].req_data.user[i]);
            `ifdef VX_CFG_EXT_ZACAS_ENABLE
                assign in_payload[k][i] = {lane_attr.amo.hart_id, lane_attr.amo.amo_cmp,
                                           lane_byteen, lane_data};
            `else
                assign in_payload[k][i] = {lane_attr.amo.hart_id,
                                           lane_byteen, lane_data};
            `endif
                `UNUSED_VAR (lane_attr)
            end else begin : g_no_amo
                assign in_payload[k][i] = {lane_byteen, lane_data};
                `UNUSED_VAR (lsu_mem_if[k].req_data.user[i])
            end
            if (LANE_WORDS > 1) begin : g_lane_words
                `UNUSED_VAR (lsu_mem_if[k].req_data.byteen[i][LANE_SIZE-1:WORD_SIZE])
                `UNUSED_VAR (lsu_mem_if[k].req_data.data[i][LANE_SIZE*8-1:WORD_WIDTH])
            end
            `UNUSED_VAR (lsu_mem_if[k].req_data.addr[i])
        end
        assign lsu_mem_if[k].req_ready = in_ready[k];
    end

    // the engines

    wire  pass_en;
    wire  a_pass_amo;

    wire                   a_req_valid;
    wire                   a_req_ready;
    wire                   a_busy;
    wire                   a_holds_write;
    wire [BLOCK_WIDTH-1:0] a_req_block;
    wire                   b_req_valid;
    wire                   b_req_ready;
    wire [BLOCK_WIDTH-1:0] b_req_block;

    wire [NUM_BANKS-1:0]                      a_bank_valid;
    wire                                      a_bank_rw;
    wire                                      a_bank_amo;
    wire [ATTR_WIDTH-1:0]                     a_bank_attr;
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] a_bank_addr;
    wire [NUM_BANKS-1:0][PAYLOAD_WIDTH-1:0]   a_bank_payload;
    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0]      a_bank_rdata;

    wire                                 a_rsp_valid;
    wire                                 a_rsp_take;
    wire [DONE_WIDTH-1:0]                a_rsp_done;
    wire [BLOCK_WIDTH-1:0]               a_rsp_block;
    wire [NUM_LANES-1:0]                 a_rsp_mask;
    wire [NUM_LANES-1:0][LANE_WORDS-1:0][WORD_WIDTH-1:0] a_rsp_data;
    wire [TAG_WIDTH-1:0]                 a_rsp_tag;

    wire [NUM_LANES-1:0] a_perf_served;
    wire                 a_perf_store;
    wire                 a_perf_replay;

    wire                                      b_busy;
    wire [NUM_BANKS-1:0]                      b_bank_valid;
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] b_bank_addr;
    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0]      b_bank_rdata;

    wire                                 b_rsp_valid;
    wire                                 b_rsp_take;
    wire [DONE_WIDTH-1:0]                b_rsp_done;
    wire [BLOCK_WIDTH-1:0]               b_rsp_block;
    wire [NUM_LANES-1:0]                 b_rsp_mask;
    wire [NUM_LANES-1:0][LANE_WORDS-1:0][WORD_WIDTH-1:0] b_rsp_data;
    wire [TAG_WIDTH-1:0]                 b_rsp_tag;

    wire [NUM_LANES-1:0] b_perf_served;
    wire                 b_perf_replay;

    // Block arbitration. The ready each block sees comes from registers only:
    // each engine's block is chosen a cycle ahead, from the requests waiting
    // then, and the engine takes it if it is still there. A block that was
    // just served may present a new request of either kind, so a choice of it
    // counts as a store: the first engine takes a store only while the read
    // engine is idle, and the read engine takes nothing in that cycle.

    wire [NUM_BLOCKS-1:0] in_fire = in_valid & in_ready;

    if (DUAL) begin : g_dual_arb

        reg                   a_sel_valid_r;
        reg [BLOCK_WIDTH-1:0] a_sel_r;
        reg                   a_sel_read_r;
        reg                   b_sel_valid_r;
        reg [BLOCK_WIDTH-1:0] b_sel_r;
        reg                   write_waiting_r;

        wire a_take = a_sel_valid_r && a_req_ready && (a_sel_read_r || ~b_busy);
        wire b_take = b_sel_valid_r && b_req_ready && ~a_holds_write && ~write_waiting_r
                   && ~(a_take && ~a_sel_read_r);

        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_ready
            assign in_ready[k] = (a_take && (a_sel_r == BLOCK_WIDTH'(k)))
                              || (b_take && (b_sel_r == BLOCK_WIDTH'(k)));
        end

        assign a_req_valid = a_take && in_valid[a_sel_r];
        assign a_req_block = a_sel_r;
        assign b_req_valid = b_take && in_valid[b_sel_r];
        assign b_req_block = b_sel_r;

        // the next cycle's choices, from the requests waiting now
        wire [NUM_BLOCKS-1:0] known_read = in_valid & in_read & ~in_fire;
        wire b_busy_n = b_busy || (b_req_valid && b_req_ready);
        wire [NUM_BLOCKS-1:0] a_eligible = known_read | (in_valid & {NUM_BLOCKS{~b_busy_n}});

        wire                   a_next_valid;
        wire [BLOCK_WIDTH-1:0] a_next;
        wire [NUM_BLOCKS-1:0]  a_next_onehot;

        VX_generic_arbiter #(
            .NUM_REQS (NUM_BLOCKS),
            .TYPE     ("R")
        ) a_arbiter (
            .clk          (clk),
            .reset        (reset),
            .requests     (a_eligible),
            .grant_index  (a_next),
            .grant_onehot (a_next_onehot),
            .grant_valid  (a_next_valid),
            .grant_ready  (1'b1)
        );

        wire [NUM_BLOCKS-1:0] b_eligible = known_read & ~a_next_onehot;

        wire                   b_next_valid;
        wire [BLOCK_WIDTH-1:0] b_next;
        wire [NUM_BLOCKS-1:0]  b_next_onehot;

        VX_generic_arbiter #(
            .NUM_REQS (NUM_BLOCKS),
            .TYPE     ("R")
        ) b_arbiter (
            .clk          (clk),
            .reset        (reset),
            .requests     (b_eligible),
            .grant_index  (b_next),
            .grant_onehot (b_next_onehot),
            .grant_valid  (b_next_valid),
            .grant_ready  (1'b1)
        );
        `UNUSED_VAR (b_next_onehot)

        always @(posedge clk) begin
            if (reset) begin
                a_sel_valid_r   <= 1'b0;
                b_sel_valid_r   <= 1'b0;
                write_waiting_r <= 1'b0;
            end else begin
                a_sel_valid_r   <= a_next_valid;
                b_sel_valid_r   <= b_next_valid;
                write_waiting_r <= (| (in_valid & ~in_read & ~in_fire));
            end
            a_sel_r      <= a_next;
            a_sel_read_r <= known_read[a_next];
            b_sel_r      <= b_next;
        end

    end else begin : g_single_arb

        // one block: its request goes straight to the first engine
        assign a_req_valid = in_valid[0];
        assign a_req_block = '0;
        assign in_ready[0] = a_req_ready;
        assign b_req_valid = 1'b0;
        assign b_req_block = '0;
        `UNUSED_VAR (in_fire)
        `UNUSED_VAR (b_req_ready)
        `UNUSED_VAR (b_busy)

    end

    VX_lmem_engine #(
        .INSTANCE_ID    (`SFORMATF(("%s-engine0", INSTANCE_ID))),
        .NUM_LANES      (NUM_LANES),
        .NUM_BANKS      (NUM_BANKS),
        .WORD_SIZE      (WORD_SIZE),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .TAG_WIDTH      (TAG_WIDTH),
        .PAYLOAD_WIDTH  (PAYLOAD_WIDTH),
        .ATTR_WIDTH     (ATTR_WIDTH),
        .NUM_BLOCKS     (NUM_BLOCKS),
        .RSP_QUEUE_SIZE (RSP_QUEUE_SIZE),
        .LANE_WORDS     (LANE_WORDS)
    ) engine_a (
        .clk          (clk),
        .reset        (reset),
        .req_valid    (a_req_valid),
        .req_block    (a_req_block),
        .req_rw       (in_rw[a_req_block]),
        .req_read     (in_read[a_req_block]),
        .req_amo      (in_amo[a_req_block]),
        .req_attr     (in_attr[a_req_block]),
        .req_mask     (in_mask[a_req_block]),
        .req_addr     (in_addr[a_req_block]),
        .req_payload  (in_payload[a_req_block]),
        .req_tag      (in_tag[a_req_block]),
        .req_whole    (in_whole[a_req_block]),
        .req_ready    (a_req_ready),
        .busy         (a_busy),
        .holds_write  (a_holds_write),
        .pass_en      (pass_en),
        .pass_amo     (a_pass_amo),
        .bank_valid   (a_bank_valid),
        .bank_rw      (a_bank_rw),
        .bank_amo     (a_bank_amo),
        .bank_attr    (a_bank_attr),
        .bank_addr    (a_bank_addr),
        .bank_payload (a_bank_payload),
        .bank_rdata   (a_bank_rdata),
        .rsp_valid    (a_rsp_valid),
        .rsp_block    (a_rsp_block),
        .rsp_mask     (a_rsp_mask),
        .rsp_data     (a_rsp_data),
        .rsp_tag      (a_rsp_tag),
        .rsp_take     (a_rsp_take),
        .rsp_done     (a_rsp_done),
        .perf_served  (a_perf_served),
        .perf_store   (a_perf_store),
        .perf_replay  (a_perf_replay)
    );
    `UNUSED_VAR (a_busy)

    if (DUAL) begin : g_read_engine

        wire [NUM_LANES-1:0][0:0] b_req_payload = '0;
        wire                      b_bank_rw;
        wire                      b_bank_amo;
        wire                      b_holds_write;
        wire                      b_pass_amo;
        wire                      b_perf_store;
        wire [ATTR_WIDTH-1:0]     b_bank_attr;
        wire [NUM_BANKS-1:0][0:0] b_bank_payload;

        VX_lmem_engine #(
            .INSTANCE_ID    (`SFORMATF(("%s-engine1", INSTANCE_ID))),
            .NUM_LANES      (NUM_LANES),
            .NUM_BANKS      (NUM_BANKS),
            .WORD_SIZE      (WORD_SIZE),
            .ADDR_WIDTH     (ADDR_WIDTH),
            .TAG_WIDTH      (TAG_WIDTH),
            .PAYLOAD_WIDTH  (1),
            .ATTR_WIDTH     (ATTR_WIDTH),
            .NUM_BLOCKS     (NUM_BLOCKS),
            .RSP_QUEUE_SIZE (RSP_QUEUE_SIZE),
            .LANE_WORDS     (LANE_WORDS)
        ) engine_b (
            .clk          (clk),
            .reset        (reset),
            .req_valid    (b_req_valid),
            .req_block    (b_req_block),
            .req_rw       (1'b0),
            .req_read     (1'b1),
            .req_amo      (1'b0),
            .req_attr     ('0),
            .req_mask     (in_mask[b_req_block]),
            .req_addr     (in_addr[b_req_block]),
            .req_payload  (b_req_payload),
            .req_tag      (in_tag[b_req_block]),
            .req_whole    (in_whole[b_req_block]),
            .req_ready    (b_req_ready),
            .busy         (b_busy),
            .holds_write  (b_holds_write),
            .pass_en      (pass_en),
            .pass_amo     (b_pass_amo),
            .bank_valid   (b_bank_valid),
            .bank_rw      (b_bank_rw),
            .bank_amo     (b_bank_amo),
            .bank_attr    (b_bank_attr),
            .bank_addr    (b_bank_addr),
            .bank_payload (b_bank_payload),
            .bank_rdata   (b_bank_rdata),
            .rsp_valid    (b_rsp_valid),
            .rsp_block    (b_rsp_block),
            .rsp_mask     (b_rsp_mask),
            .rsp_data     (b_rsp_data),
            .rsp_tag      (b_rsp_tag),
            .rsp_take     (b_rsp_take),
            .rsp_done     (b_rsp_done),
            .perf_served  (b_perf_served),
            .perf_store   (b_perf_store),
            .perf_replay  (b_perf_replay)
        );
        `UNUSED_VAR ({b_bank_rw, b_bank_amo, b_holds_write, b_pass_amo, b_bank_attr, b_bank_payload, b_perf_store})

    end else begin : g_no_read_engine

        assign b_busy        = 1'b0;
        assign b_bank_valid  = '0;
        assign b_bank_addr   = '0;
        assign b_rsp_valid   = 1'b0;
        assign b_rsp_block   = '0;
        assign b_rsp_mask    = '0;
        assign b_rsp_data    = '0;
        assign b_rsp_tag     = '0;
        assign b_perf_served = '0;
        assign b_perf_replay = 1'b0;
        `UNUSED_VAR (b_bank_rdata)
        `UNUSED_VAR (b_rsp_take)
        `UNUSED_VAR (b_rsp_done)
        `UNUSED_VAR (a_holds_write)
        `UNUSED_VAR (b_req_valid)
        `UNUSED_VAR (b_req_block)
        assign b_req_ready = 1'b0;

    end

    // Responses. Each block has a response register, which takes the first
    // engine's queue head ahead of the read engine's when it is empty or is
    // being emptied. A response's queue slot is free again once its block has
    // taken it on.

    wire [NUM_BLOCKS-1:0] a_load;
    wire [NUM_BLOCKS-1:0] b_load;
    wire [NUM_BLOCKS-1:0] a_done;
    wire [NUM_BLOCKS-1:0] b_done;

    for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_rsp
        reg                                 rsp_valid_r;
        reg                                 rsp_from_b_r;
        reg [NUM_LANES-1:0]                 rsp_mask_r;
        reg [NUM_LANES-1:0][LANE_WORDS-1:0][WORD_WIDTH-1:0] rsp_data_r;
        reg [TAG_WIDTH-1:0]                 rsp_tag_r;

        wire rsp_fire = rsp_valid_r && lsu_mem_if[k].rsp_ready;
        wire rsp_free = ~rsp_valid_r || lsu_mem_if[k].rsp_ready;
        wire a_hit    = a_rsp_valid && (a_rsp_block == BLOCK_WIDTH'(k));
        wire b_hit    = b_rsp_valid && (b_rsp_block == BLOCK_WIDTH'(k));

        assign a_load[k] = rsp_free && a_hit;
        assign b_load[k] = rsp_free && ~a_hit && b_hit;
        assign a_done[k] = rsp_fire && ~rsp_from_b_r;
        assign b_done[k] = rsp_fire && rsp_from_b_r;

        always @(posedge clk) begin
            if (reset) begin
                rsp_valid_r <= 1'b0;
            end else if (rsp_free) begin
                rsp_valid_r <= a_hit || b_hit;
            end
            if (rsp_free) begin
                rsp_from_b_r <= ~a_hit;
                rsp_mask_r   <= a_hit ? a_rsp_mask : b_rsp_mask;
                rsp_data_r   <= a_hit ? a_rsp_data : b_rsp_data;
                rsp_tag_r    <= a_hit ? a_rsp_tag  : b_rsp_tag;
            end
        end

        assign lsu_mem_if[k].rsp_valid     = rsp_valid_r;
        assign lsu_mem_if[k].rsp_data.mask = rsp_mask_r;
        assign lsu_mem_if[k].rsp_data.data = rsp_data_r;
        assign lsu_mem_if[k].rsp_data.tag  = rsp_tag_r;
    end

    `POP_COUNT(a_rsp_done, a_done);
    `POP_COUNT(b_rsp_done, b_done);
    assign a_rsp_take = (| a_load);
    assign b_rsp_take = (| b_load);

    // DMA and atomic slots

    // a wide atomic's pass reaching the banks, and its write-back to them
    wire                                 wide_pass;
    wire [NUM_BANKS-1:0]                 wide_wr;
    wire [BANK_ADDR_WIDTH-1:0]           wide_row;
    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0] wide_wdata;

    reg [1:0] amo_stall_r;
    wire amo_stall = (amo_stall_r != 2'd0);
    always @(posedge clk) begin
        if (reset) begin
            amo_stall_r <= 2'd0;
        end else if (a_pass_amo) begin
            amo_stall_r <= 2'd2;
        end else if (amo_stall && ~wide_pass) begin
            amo_stall_r <= amo_stall_r - 2'd1;
        end
    end

    // A row read for port B is taken into a register as it arrives and fires
    // from it in the next cycle's slot, so port B's read enable and address
    // come from registers only. Elsewhere a row read fires from the port.
    wire                       dma_rd_req_valid;
    wire [DMA_TAG_WIDTH-1:0]   dma_rd_tag;
    // Each bank's row address of a row read: the request's row, or with the
    // shared-memory swizzle, a gather's own row per bank.
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] dma_rd_bank_addr;

    wire dma_wr_valid = DMA_WR_ENABLE && dma_wr_if.req_valid;
    wire dma_rd_valid = DMA_RD_ENABLE && (dma_rd_if.req_valid || (DMA_RD_PORT_B && dma_rd_req_valid));
    // A DMA request of either port keeps passes off the banks, so the next
    // cycle the banks are free for both ports.
    reg  dma_slot_r;
    always @(posedge clk) begin
        if (reset) begin
            dma_slot_r <= 1'b0;
        end else begin
            dma_slot_r <= (dma_wr_valid || dma_rd_valid) && ~amo_stall;
        end
    end
    assign pass_en = ~dma_wr_valid && ~dma_rd_valid && ~amo_stall;

    // A row write issues no response; a row read is accepted when the
    // response pipe-buffer has space.

    wire dma_rsp_buf_ready;
    wire dma_wr_can = dma_slot_r && dma_wr_valid;
    wire dma_rd_can = dma_slot_r && dma_rd_req_valid && dma_rsp_buf_ready;
    wire dma_wr_grant;
    wire dma_rd_grant;
    wire dma_wr_fire = dma_wr_can && dma_wr_grant;
    wire dma_rd_fire = dma_rd_can && dma_rd_grant;
    if (DMA_SHARED) begin : g_dma_rr
        // one bank port: round-robin between row writes and row reads, the
        // side served last yielding to the other
        reg rd_first_r;
        always @(posedge clk) begin
            if (reset) begin
                rd_first_r <= 1'b0;
            end else if (dma_wr_fire || dma_rd_fire) begin
                rd_first_r <= dma_wr_fire;
            end
        end
        assign dma_wr_grant = ~(dma_rd_can && rd_first_r);
        assign dma_rd_grant = ~(dma_wr_can && ~rd_first_r);
    end else begin : g_dma_no_rr
        assign dma_wr_grant = 1'b1;
        assign dma_rd_grant = 1'b1;
    end
    // A row read on port A when the banks have no second port for it.
    wire dma_rd_a = !DMA_RD_PORT_B && dma_rd_fire;
    wire dma_rd_b = DMA_RD_PORT_B && dma_rd_fire;
    wire [BANK_ADDR_WIDTH-1:0] dma_wr_addr = BANK_ADDR_WIDTH'(dma_wr_if.req_data.addr);

    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0] per_bank_rdata_a;
    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0] per_bank_rdata_b;
    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0] per_bank_rdata_dma = DMA_RD_PORT_B ? per_bank_rdata_b : per_bank_rdata_a;

    if (DMA_WR_ENABLE) begin : g_dma_wr
        `UNUSED_VAR (dma_wr_if.req_data.attr)
        `UNUSED_VAR (dma_wr_if.req_data.tag)
        `UNUSED_VAR (dma_wr_if.req_data.rw)
        `UNUSED_VAR (dma_wr_if.rsp_ready)
        `RUNTIME_ASSERT(~dma_wr_if.req_valid || dma_wr_if.req_data.rw, ("%t: *** %s DMA row-write port given a read", $time, INSTANCE_ID))
        assign dma_wr_if.req_ready = dma_slot_r && dma_wr_grant;
        assign dma_wr_if.rsp_valid = 1'b0;
        assign dma_wr_if.rsp_data  = '0;
    end else begin : g_no_dma_wr
        assign dma_wr_if.req_ready = 1'b0;
        assign dma_wr_if.rsp_valid = 1'b0;
        assign dma_wr_if.rsp_data  = '0;
        `UNUSED_VAR (dma_wr_if.req_valid)
        `UNUSED_VAR (dma_wr_if.req_data)
        `UNUSED_VAR (dma_wr_if.rsp_ready)
    end

    if (DMA_RD_ENABLE) begin : g_dma_rd
        `UNUSED_VAR (dma_rd_if.req_data.attr)
        `UNUSED_VAR (dma_rd_if.req_data.rw)
        `RUNTIME_ASSERT(~dma_rd_if.req_valid || ~dma_rd_if.req_data.rw, ("%t: *** %s DMA row-read port given a write", $time, INSTANCE_ID))

    `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        // The port's per-bank row addresses: a row read with byte enables set
        // is a gather, and each bank takes its own row address from its lane
        // of the otherwise unused write data.
        wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] port_bank_addr;
        wire port_gather = (| dma_rd_if.req_data.byteen);
        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_port_addr
            assign port_bank_addr[i] = port_gather ? dma_rd_if.req_data.data[i*WORD_WIDTH +: BANK_ADDR_WIDTH]
                                                   : BANK_ADDR_WIDTH'(dma_rd_if.req_data.addr);
        end
        if (WORD_WIDTH > BANK_ADDR_WIDTH) begin : g_gather_hi_unused
            for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_lane
                `UNUSED_VAR (dma_rd_if.req_data.data[i*WORD_WIDTH + BANK_ADDR_WIDTH +: (WORD_WIDTH - BANK_ADDR_WIDTH)])
            end
        end
    `else
        `UNUSED_VAR (dma_rd_if.req_data.data)
        `UNUSED_VAR (dma_rd_if.req_data.byteen)
    `endif

        if (DMA_RD_PORT_B) begin : g_rd_reg
            // Taken whenever the register is free or its read fires, which is
            // the cycle before the read could fire straight from the port.
            reg                       rd_valid_r;
        `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
            reg [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] rd_addr_r;
        `else
            reg [BANK_ADDR_WIDTH-1:0] rd_addr_r;
        `endif
            reg [DMA_TAG_WIDTH-1:0]   rd_tag_r;
            wire rd_take = ~rd_valid_r || dma_rd_fire;
            always @(posedge clk) begin
                if (reset) begin
                    rd_valid_r <= 1'b0;
                end else if (rd_take) begin
                    rd_valid_r <= dma_rd_if.req_valid;
                end
                if (rd_take) begin
                `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
                    rd_addr_r <= port_bank_addr;
                `else
                    rd_addr_r <= BANK_ADDR_WIDTH'(dma_rd_if.req_data.addr);
                `endif
                    rd_tag_r  <= dma_rd_if.req_data.tag;
                end
            end
            assign dma_rd_req_valid    = rd_valid_r;
        `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
            assign dma_rd_bank_addr    = rd_addr_r;
        `else
            assign dma_rd_bank_addr    = {NUM_BANKS{rd_addr_r}};
        `endif
            assign dma_rd_tag          = rd_tag_r;
            assign dma_rd_if.req_ready = rd_take;
        end else begin : g_rd_port
            assign dma_rd_req_valid    = dma_rd_if.req_valid;
        `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
            assign dma_rd_bank_addr    = port_bank_addr;
        `else
            assign dma_rd_bank_addr    = {NUM_BANKS{BANK_ADDR_WIDTH'(dma_rd_if.req_data.addr)}};
        `endif
            assign dma_rd_tag          = dma_rd_if.req_data.tag;
            assign dma_rd_if.req_ready = dma_slot_r && dma_rsp_buf_ready && dma_rd_grant;
        end

        // the tag follows the SRAM read to its output register
        VX_pipe_buffer #(
            .DATAW (DMA_TAG_WIDTH)
        ) dma_rsp_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (dma_rd_fire),
            .ready_in  (dma_rsp_buf_ready),
            .data_in   (dma_rd_tag),
            .valid_out (dma_rd_if.rsp_valid),
            .data_out  (dma_rd_if.rsp_data.tag),
            .ready_out (dma_rd_if.rsp_ready)
        );

        // The response buffer holds only the tag; the data is the live SRAM
        // output, which the next pass's reads overwrite. While a response is
        // back-pressured, serve a copy of the row latched on its first cycle.
        reg [NUM_BANKS-1:0][WORD_WIDTH-1:0] dma_rsp_hold_data_r;
        reg                                 dma_rsp_hold_valid_r;
        wire dma_rsp_consumed = dma_rd_if.rsp_valid && dma_rd_if.rsp_ready;
        always @(posedge clk) begin
            if (reset) begin
                dma_rsp_hold_valid_r <= 1'b0;
            end else if (dma_rsp_consumed) begin
                dma_rsp_hold_valid_r <= 1'b0;
            end else if (dma_rd_if.rsp_valid && ~dma_rsp_hold_valid_r) begin
                dma_rsp_hold_data_r  <= per_bank_rdata_dma;
                dma_rsp_hold_valid_r <= 1'b1;
            end
        end
        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_dma_rsp_data
            assign dma_rd_if.rsp_data.data[i*WORD_WIDTH +: WORD_WIDTH] =
                dma_rsp_hold_valid_r ? dma_rsp_hold_data_r[i] : per_bank_rdata_dma[i];
        end

    end else begin : g_no_dma_rd
        assign dma_rsp_buf_ready   = 1'b0;
        assign dma_rd_req_valid    = 1'b0;
        assign dma_rd_bank_addr    = '0;
        assign dma_rd_tag          = '0;
        assign dma_rd_if.req_ready = 1'b0;
        `UNUSED_VAR (dma_rd_tag)
        assign dma_rd_if.rsp_valid = 1'b0;
        assign dma_rd_if.rsp_data  = '0;
        `UNUSED_VAR (dma_rd_if.req_valid)
        `UNUSED_VAR (dma_rd_if.req_data)
        `UNUSED_VAR (dma_rd_if.rsp_ready)
        `UNUSED_VAR (per_bank_rdata_dma)
    end

    if (AMO_WIDE_ENABLE != 0) begin : g_wide_amo
        localparam NUM_PAIRS  = NUM_BANKS / 2;
        localparam PAIR_DATAW = BANK_ADDR_WIDTH + 2 * WORD_WIDTH;

        `STATIC_ASSERT (NUM_BANKS >= 2, ("wide atomics need two banks for one word pair"))
        `STATIC_ASSERT (WORD_WIDTH == 32, ("wide atomics are made of two 32-bit words"))

        assign wide_pass = (| a_bank_valid) && a_bank_amo && a_bank_attr[ATTR_WIDTH-1];

        // the pass's pair of banks, by its even bank
        wire [NUM_PAIRS-1:0] pass_pair;
        wire [NUM_PAIRS-1:0][PAIR_DATAW-1:0] pair_req;
        wire [NUM_PAIRS-1:0][63:0] pair_rdata;
        for (genvar j = 0; j < NUM_PAIRS; ++j) begin : g_pairs
            assign pass_pair[j]  = a_bank_valid[2*j];
            assign pair_req[j]   = {a_bank_addr[2*j],
                                    a_bank_payload[2*j+1][WORD_WIDTH-1:0],
                                    a_bank_payload[2*j][WORD_WIDTH-1:0]};
            assign pair_rdata[j] = {per_bank_rdata_a[2*j+1], per_bank_rdata_a[2*j]};
        end

        // The LSU sends a register pair as a request of its own thread, so a
        // pass carries at most one pair: the one-hot selects below would OR
        // two pairs' operands together and write one result to both.
        `RUNTIME_ASSERT(~wide_pass || $onehot0(pass_pair),
            ("%t: *** %s wide atomic pass with more than one register pair: 0x%0h", $time, INSTANCE_ID, pass_pair))

        wire [BANK_ADDR_WIDTH-1:0] pass_row;
        wire [63:0]                pass_rhs;
        VX_onehot_mux #(
            .DATAW (PAIR_DATAW),
            .N     (NUM_PAIRS)
        ) pair_req_mux (
            .data_in  (pair_req),
            .sel_in   (pass_pair),
            .data_out ({pass_row, pass_rhs})
        );

        wire [63:0] pass_cmp;
    `ifdef VX_CFG_EXT_ZACAS_ENABLE
        // both lanes carry the comparand
        wire [NUM_PAIRS-1:0][63:0] pair_cmp;
        for (genvar j = 0; j < NUM_PAIRS; ++j) begin : g_pair_cmp
            assign pair_cmp[j] = a_bank_payload[2*j][WORD_WIDTH + WORD_SIZE +: AMO_CMP_WIDTH];
        end
        VX_onehot_mux #(
            .DATAW (64),
            .N     (NUM_PAIRS)
        ) pair_cmp_mux (
            .data_in  (pair_cmp),
            .sel_in   (pass_pair),
            .data_out (pass_cmp)
        );
    `else
        assign pass_cmp = '0;
    `endif

        reg                       rd_valid_r;
        reg                       alu_valid_r;
        reg                       wb_valid_r;
        reg [NUM_PAIRS-1:0]       pair_r;
        reg [BANK_ADDR_WIDTH-1:0] row_r;
        reg [AMO_OP_WIDTH-1:0]    op_r;
        reg                       unsigned_r;
        reg [63:0]                rhs_r;
        reg [63:0]                cmp_r;
        reg [63:0]                old_r;
        reg [63:0]                new_r;

        wire [63:0] old_word;
        VX_onehot_mux #(
            .DATAW (64),
            .N     (NUM_PAIRS)
        ) pair_rdata_mux (
            .data_in  (pair_rdata),
            .sel_in   (pair_r),
            .data_out (old_word)
        );

        wire [63:0] new_word;
        wire [63:0] ret_word;
        VX_amo_alu #(
            .DATA_WIDTH (64)
        ) amo_alu (
            .op          (amo_op_e'(op_r)),
            .is_unsigned (unsigned_r),
            .width       (2'd3),
            .old_word    (old_r),
            .rhs         (rhs_r),
            .cmp         (cmp_r),
            .new_word    (new_word),
            .ret_word    (ret_word)
        );
        `UNUSED_VAR (ret_word)

        always @(posedge clk) begin
            if (reset) begin
                rd_valid_r  <= 1'b0;
                alu_valid_r <= 1'b0;
                wb_valid_r  <= 1'b0;
            end else begin
                rd_valid_r  <= wide_pass;
                alu_valid_r <= rd_valid_r;
                wb_valid_r  <= alu_valid_r;
            end
            if (wide_pass) begin
                pair_r     <= pass_pair;
                row_r      <= pass_row;
                op_r       <= a_bank_attr[1 +: AMO_OP_WIDTH];
                unsigned_r <= a_bank_attr[0];
                rhs_r      <= pass_rhs;
                cmp_r      <= pass_cmp;
            end
            if (rd_valid_r) begin
                old_r <= old_word;
            end
            if (alu_valid_r) begin
                new_r <= new_word;
            end
        end

        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_wide_wr
            assign wide_wr[i]    = wb_valid_r && pair_r[i / 2];
            assign wide_wdata[i] = ((i % 2) != 0) ? new_r[63:32] : new_r[31:0];
        end
        assign wide_row = row_r;

    end else begin : g_no_wide_amo
        assign wide_pass  = 1'b0;
        assign wide_wr    = '0;
        assign wide_row   = '0;
        assign wide_wdata = '0;
    end

    // banks: port A takes a row write (or a row read with no second port for
    // it), port B a row read beside the read engine, which no pass uses in a
    // DMA cycle

    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_data_store
        wire dma_a = dma_wr_fire || dma_rd_a;
        // a DMA slot keeps both engines off the banks, so neither port is shared
        `RUNTIME_ASSERT(~(dma_a && a_bank_valid[i]), ("%t: *** %s bank %0d: DMA access meets a pass on port A", $time, INSTANCE_ID, i))
        `RUNTIME_ASSERT(~(dma_rd_b && b_bank_valid[i]), ("%t: *** %s bank %0d: DMA read meets a pass on port B", $time, INSTANCE_ID, i))
        VX_lmem_bank #(
            .SIZE          (WORDS_PER_BANK),
            .WORD_SIZE     (WORD_SIZE),
            .DUAL          (DUAL),
            .DMA_ENABLE    (DMA_WR_ENABLE || DMA_RD_ENABLE),
            .AMO_ENABLE    (AMO_ENABLE),
            .PAYLOAD_WIDTH (PAYLOAD_WIDTH),
            .ATTR_WIDTH    (ATTR_WIDTH)
        ) bank (
            .clk          (clk),
            .reset        (reset),
            .dma_fire     (dma_a),
            .dma_rd_fire  (dma_rd_a),
            .dma_rw       (dma_wr_fire),
            .dma_addr     ((DMA_RD_PORT_B || dma_wr_fire) ? dma_wr_addr : dma_rd_bank_addr[i]),
            .dma_wdata    (dma_wr_if.req_data.data[i*WORD_WIDTH +: WORD_WIDTH]),
            .dma_byteen   (dma_wr_if.req_data.byteen[i*WORD_SIZE +: WORD_SIZE]),
            .a_valid      (a_bank_valid[i]),
            .a_rw         (a_bank_rw),
            .a_amo        (a_bank_amo),
            .a_attr       (a_bank_attr),
            .a_addr       (a_bank_addr[i]),
            .a_payload    (a_bank_payload[i]),
            .sram_rdata_a (per_bank_rdata_a[i]),
            .a_rdata      (a_bank_rdata[i]),
            .b_valid      (dma_rd_b || b_bank_valid[i]),
            .b_addr       (dma_rd_b ? dma_rd_bank_addr[i] : b_bank_addr[i]),
            .b_rdata      (per_bank_rdata_b[i]),
            .wide_pass    (wide_pass),
            .wide_wr      (wide_wr[i]),
            .wide_row     (wide_row),
            .wide_wdata   (wide_wdata[i])
        );
        assign b_bank_rdata[i] = per_bank_rdata_b[i];
    end

`ifdef PERF_ENABLE
    wire [`CLOG2(NUM_LANES+1)-1:0] perf_a_served;
    wire [`CLOG2(NUM_LANES+1)-1:0] perf_b_served;
    `POP_COUNT(perf_a_served, a_perf_served);
    `POP_COUNT(perf_b_served, b_perf_served);

    wire [NUM_BLOCKS-1:0] perf_crsp_stall_per_blk;
    for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_perf_crsp
        assign perf_crsp_stall_per_blk[k] = lsu_mem_if[k].rsp_valid && ~lsu_mem_if[k].rsp_ready;
    end
    wire [`CLOG2(NUM_BLOCKS+1)-1:0] perf_crsp_stalls_per_cycle;
    `POP_COUNT(perf_crsp_stalls_per_cycle, perf_crsp_stall_per_blk);

    reg [PERF_CTR_BITS-1:0] perf_reads;
    reg [PERF_CTR_BITS-1:0] perf_writes;
    reg [PERF_CTR_BITS-1:0] perf_bank_stalls;
    reg [PERF_CTR_BITS-1:0] perf_crsp_stalls;

    always @(posedge clk) begin
        if (reset) begin
            perf_reads       <= '0;
            perf_writes      <= '0;
            perf_bank_stalls <= '0;
            perf_crsp_stalls <= '0;
        end else begin
            perf_reads       <= perf_reads + PERF_CTR_BITS'(a_perf_store ? 0 : perf_a_served) + PERF_CTR_BITS'(perf_b_served);
            perf_writes      <= perf_writes + PERF_CTR_BITS'(a_perf_store ? perf_a_served : 0);
            perf_bank_stalls <= perf_bank_stalls + PERF_CTR_BITS'(a_perf_replay) + PERF_CTR_BITS'(b_perf_replay);
            perf_crsp_stalls <= perf_crsp_stalls + PERF_CTR_BITS'(perf_crsp_stalls_per_cycle);
        end
    end

    assign lmem_perf.reads       = perf_reads;
    assign lmem_perf.writes      = perf_writes;
    assign lmem_perf.bank_stalls = perf_bank_stalls;
    assign lmem_perf.crsp_stalls = perf_crsp_stalls;
`else
    `UNUSED_VAR ({a_perf_served, a_perf_store, a_perf_replay, b_perf_served, b_perf_replay})
`endif

`ifdef DBG_TRACE_MEM
    for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_trace
        always @(posedge clk) begin
            if (lsu_mem_if[k].req_valid && lsu_mem_if[k].req_ready) begin
                `TRACE(2, ("%t: %s req[%0d]: rw=%b, mask=%b, tag=0x%0h\n",
                    $time, INSTANCE_ID, k, lsu_mem_if[k].req_data.rw, lsu_mem_if[k].req_data.mask, lsu_mem_if[k].req_data.tag))
            end
            if (lsu_mem_if[k].rsp_valid && lsu_mem_if[k].rsp_ready) begin
                `TRACE(2, ("%t: %s rsp[%0d]: mask=%b, tag=0x%0h\n",
                    $time, INSTANCE_ID, k, lsu_mem_if[k].rsp_data.mask, lsu_mem_if[k].rsp_data.tag))
            end
        end
    end
`endif

endmodule
