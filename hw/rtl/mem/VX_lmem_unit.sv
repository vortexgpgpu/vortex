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
// order. The banks are single-ported, and one engine serves every block.
//
// Agents other than the LSU (the DXA writing, the TCU reading) take whole bank
// rows through two DMA ports, one for row writes and one for row reads. A DMA
// request seen in one cycle gets the banks the next: no pass is issued in a
// cycle a DMA request is seen, and it is accepted in the cycle that follows.
// With both ports, row writes and row reads alternate.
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
//
// With a fill port (FILL_PORT), DMA row writes take no part in the turns of
// passes and DMA row reads (the read side). Each bank is two single-port SRAMs
// of half depth, its even and odd rows (VX_lmem_bank), and a row write goes to
// the fill buffer of each bank group it writes (VX_lmem_fill_buf: a DMA
// port's half row, FILL_BUF entries), one row write a cycle while each of its
// groups has a free entry. A bank writes its oldest buffered word whose
// sub-bank the read side leaves free that cycle, from the cycle after the
// buffer took it; nothing drains in an atomic's window. A read of a buffered
// word takes the buffer's bytes, and a store or an atomic write-back drops
// the buffered bytes it overwrites. A row write that finds a group full takes
// the banks from the read side for a cycle (no pass is issued, no DMA row read
// accepted), at most every other cycle.
//
// With WR_HALVES the banks of a DMA row write's high half take their own row
// address (the request's attr bits from WR_HI_LSB), on the fill port or in a DMA turn alike, so one row
// write carries two half-row writes to two rows.
//
// With wavefronts (WF_ENABLE), a block's request may be two LSU packets that
// its gather stage joined (VX_lmem_gather): a plain read or store of twice the
// lanes and two tags, which the engine serves like any request, so the two
// packets' words fill one bank row together. A wavefront's response goes to
// its block a packet at a time: its first packet to the block's response
// register, its second to a hold shared by the blocks, which the register
// takes next, before the engine's next response.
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
    // Word address width
    parameter ADDR_WIDTH    = `CLOG2(SIZE / WORD_SIZE),
    // Request tag size
    parameter TAG_WIDTH     = 16,

    // Enable the DMA row-write and row-read ports
    parameter DMA_WR_ENABLE = 0,
    parameter DMA_RD_ENABLE = 0,
    // Row-read tag size
    parameter DMA_TAG_WIDTH = 1,
    // The row-write port also reads rows (rw = 0), answered on that port
    parameter DMA_WR_READS  = 0,

    // Synthesize atomic-op + LR/SC logic in the banks
    parameter AMO_ENABLE    = 0,

    // Wavefronts: the LSU blocks' requests have 2 * NUM_LANES lanes and two
    // tags, a pair of packets'
    parameter WF_ENABLE     = 0,
    // Store merging: a plain store's lanes writing different 4-byte units of
    // one bank word share its bank access
    parameter STORE_MERGE   = 0,
    // Fill port: DMA row writes go to fill buffers and sub-banked SRAMs
    parameter FILL_PORT     = 0,
    // Fill port: buffer entries per bank group
    parameter FILL_BUF      = 4,
    // the high bank half of a DMA row write takes the row in its attr, from
    // bit WR_HI_LSB
    parameter WR_HALVES     = 0,
    parameter WR_HI_LSB     = 0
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
    localparam DMA_SHARED      = DMA_WR_ENABLE && DMA_RD_ENABLE;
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
    // a request's lanes and tag: a pair of packets' with wavefronts
    localparam REQ_LANES       = (WF_ENABLE + 1) * NUM_LANES;
    localparam REQ_TAG_WIDTH   = (WF_ENABLE + 1) * TAG_WIDTH;

    `STATIC_ASSERT(ADDR_WIDTH == (BANK_ADDR_WIDTH + `CLOG2(NUM_BANKS)), ("invalid parameter"))
    `STATIC_ASSERT(`IS_POW2(NUM_BANKS), ("invalid parameter"))
    `STATIC_ASSERT(!WF_ENABLE || (NUM_BANKS >= REQ_LANES), ("a wavefront needs a bank row of two packets' words"))

    // the blocks' requests

    wire [NUM_BLOCKS-1:0]                                   in_valid;
    wire [NUM_BLOCKS-1:0]                                   in_rw;
    wire [NUM_BLOCKS-1:0]                                   in_amo;
    wire [NUM_BLOCKS-1:0]                                   in_read;
    wire [NUM_BLOCKS-1:0][ATTR_WIDTH-1:0]                   in_attr;
    wire [NUM_BLOCKS-1:0][REQ_LANES-1:0]                    in_mask;
    wire [NUM_BLOCKS-1:0][REQ_LANES-1:0][ADDR_WIDTH-1:0]    in_addr;
    wire [NUM_BLOCKS-1:0][REQ_LANES-1:0][PAYLOAD_WIDTH-1:0] in_payload;
    wire [NUM_BLOCKS-1:0][REQ_TAG_WIDTH-1:0]                in_tag;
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
        `UNUSED_VAR (attr0)
        for (genvar i = 0; i < REQ_LANES; ++i) begin : g_lanes
            assign in_addr[k][i] = lsu_mem_if[k].req_data.addr[i][ADDR_WIDTH-1:0];
            if (AMO_ENABLE != 0) begin : g_amo
                mem_bus_attr_t lane_attr;
                assign lane_attr = mem_bus_attr_t'(lsu_mem_if[k].req_data.user[i]);
            `ifdef VX_CFG_EXT_ZACAS_ENABLE
                assign in_payload[k][i] = {lane_attr.amo.hart_id, lane_attr.amo.amo_cmp,
                                           lsu_mem_if[k].req_data.byteen[i], lsu_mem_if[k].req_data.data[i]};
            `else
                assign in_payload[k][i] = {lane_attr.amo.hart_id,
                                           lsu_mem_if[k].req_data.byteen[i], lsu_mem_if[k].req_data.data[i]};
            `endif
                `UNUSED_VAR (lane_attr)
            end else begin : g_no_amo
                assign in_payload[k][i] = {lsu_mem_if[k].req_data.byteen[i], lsu_mem_if[k].req_data.data[i]};
                `UNUSED_VAR (lsu_mem_if[k].req_data.user[i])
            end
            `UNUSED_VAR (lsu_mem_if[k].req_data.addr[i])
        end
        assign lsu_mem_if[k].req_ready = in_ready[k];
    end

    // the engine

    wire  pass_en;
    wire  a_pass_amo;

    wire                   a_req_valid;
    wire                   a_req_ready;
    wire                   a_busy;
    wire                   a_holds_write;
    wire [BLOCK_WIDTH-1:0] a_req_block;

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
    wire [REQ_LANES-1:0]                 a_rsp_mask;
    wire [REQ_LANES-1:0][WORD_WIDTH-1:0] a_rsp_data;
    wire [REQ_TAG_WIDTH-1:0]             a_rsp_tag;
    wire                                 a_rsp_hi;

    wire [REQ_LANES-1:0] a_perf_served;
    wire                 a_perf_store;
    wire                 a_perf_replay;

    // Block arbitration. The ready each block sees comes from a register only:
    // the engine's block is chosen a cycle ahead, from the requests waiting
    // then, and the engine takes it if it is still there.

    if (NUM_BLOCKS > 1) begin : g_multi_arb

        reg                   sel_valid_r;
        reg [BLOCK_WIDTH-1:0] sel_r;

        wire take = sel_valid_r && a_req_ready;

        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_ready
            assign in_ready[k] = take && (sel_r == BLOCK_WIDTH'(k));
        end

        assign a_req_valid = take && in_valid[sel_r];
        assign a_req_block = sel_r;

        wire                   next_valid;
        wire [BLOCK_WIDTH-1:0] next;
        wire [NUM_BLOCKS-1:0]  next_onehot;

        VX_generic_arbiter #(
            .NUM_REQS (NUM_BLOCKS),
            .TYPE     ("R")
        ) arbiter (
            .clk          (clk),
            .reset        (reset),
            .requests     (in_valid),
            .grant_index  (next),
            .grant_onehot (next_onehot),
            .grant_valid  (next_valid),
            .grant_ready  (1'b1)
        );
        `UNUSED_VAR (next_onehot)

        always @(posedge clk) begin
            if (reset) begin
                sel_valid_r <= 1'b0;
            end else begin
                sel_valid_r <= next_valid;
            end
            sel_r <= next;
        end

    end else begin : g_single_arb

        // one block: its request goes straight to the engine
        assign a_req_valid = in_valid[0];
        assign a_req_block = '0;
        assign in_ready[0] = a_req_ready;

    end

    VX_lmem_engine #(
        .INSTANCE_ID    (`SFORMATF(("%s-engine0", INSTANCE_ID))),
        .NUM_LANES      (REQ_LANES),
        .PKT_LANES      (WF_ENABLE ? NUM_LANES : 0),
        .STORE_MERGE    (STORE_MERGE),
        .NUM_BANKS      (NUM_BANKS),
        .WORD_SIZE      (WORD_SIZE),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .TAG_WIDTH      (REQ_TAG_WIDTH),
        .PAYLOAD_WIDTH  (PAYLOAD_WIDTH),
        .ATTR_WIDTH     (ATTR_WIDTH),
        .NUM_BLOCKS     (NUM_BLOCKS),
        .RSP_QUEUE_SIZE (RSP_QUEUE_SIZE)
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
        .rsp_hi       (a_rsp_hi),
        .rsp_take     (a_rsp_take),
        .rsp_done     (a_rsp_done),
        .perf_served  (a_perf_served),
        .perf_store   (a_perf_store),
        .perf_replay  (a_perf_replay)
    );
    `UNUSED_VAR ({a_busy, a_holds_write})

    // Responses. Each block has a response register, which takes the engine's
    // queue head when it is empty or is being emptied. A response's queue slot
    // is free again once its block has taken it on.

    wire [NUM_BLOCKS-1:0] a_load;
    wire [NUM_BLOCKS-1:0] a_done;

    if (WF_ENABLE != 0) begin : g_wf_rsp

        // A wavefront response's first packet goes to its block's register,
        // its second to a hold shared by all blocks, which the block's
        // register takes next; a response with lanes of the second packet only
        // goes to the hold alone. Its queue slot is free again once its last
        // packet goes out.
        wire lo_any = (| a_rsp_mask[NUM_LANES-1:0]);
        wire hi_any = a_rsp_hi;

        reg                                 hold_valid_r;
        reg [BLOCK_WIDTH-1:0]               hold_block_r;
        reg [NUM_LANES-1:0]                 hold_mask_r;
        reg [NUM_LANES-1:0][WORD_WIDTH-1:0] hold_data_r;
        reg [TAG_WIDTH-1:0]                 hold_tag_r;

        wire [NUM_BLOCKS-1:0] rsp_free;
        wire [NUM_BLOCKS-1:0] rsp_fire;
        wire [NUM_BLOCKS-1:0] a_hit;
        wire [NUM_BLOCKS-1:0] hold_mine;
        wire [NUM_BLOCKS-1:0] take_hold;
        wire [NUM_BLOCKS-1:0] blk_ok;
        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_blk
            assign rsp_fire[k]  = lsu_mem_if[k].rsp_valid && lsu_mem_if[k].rsp_ready;
            assign rsp_free[k]  = ~lsu_mem_if[k].rsp_valid || lsu_mem_if[k].rsp_ready;
            assign a_hit[k]     = a_rsp_valid && (a_rsp_block == BLOCK_WIDTH'(k));
            assign hold_mine[k] = hold_valid_r && (hold_block_r == BLOCK_WIDTH'(k));
            assign take_hold[k] = rsp_free[k] && hold_mine[k];
            assign blk_ok[k]    = rsp_free[k] && ~hold_mine[k];
        end

        // The head goes once its block's register is free and not owed the
        // hold, and the hold is free for its second packet. The hold frees
        // when its block's register takes it, which waits only for that
        // block's LSU to take the register's packet; an LSU takes responses
        // without waiting on local memory, so no response waits on another
        // block's. The stress case is four blocks on the engine with its queue
        // full (the a100 and h100 sgemm cells).
        wire hold_free = ~hold_valid_r || rsp_free[hold_block_r];
        // blk_ok depends on no head field: the head's block only selects it,
        // through a mux tree on its bits rather than a compare per block.
        localparam BLOCKS_P2 = 1 << BLOCK_WIDTH;
        wire [BLOCK_WIDTH:0][BLOCKS_P2-1:0] ok_lvl;
        assign ok_lvl[0] = BLOCKS_P2'(blk_ok);
        for (genvar l = 0; l < BLOCK_WIDTH; ++l) begin : g_ok_lvl
            for (genvar j = 0; j < BLOCKS_P2; ++j) begin : g_j
                if (j < (BLOCKS_P2 >> (l + 1))) begin : g_mux
                    assign ok_lvl[l+1][j] = a_rsp_block[l] ? ok_lvl[l][2*j+1] : ok_lvl[l][2*j];
                end else begin : g_pad
                    assign ok_lvl[l+1][j] = 1'b0;
                end
            end
        end
        wire head_ok   = a_rsp_valid && ok_lvl[BLOCK_WIDTH][0] && (~hi_any || hold_free);
        wire hold_load = head_ok && hi_any;
        assign a_rsp_take = head_ok;

        always @(posedge clk) begin
            if (reset) begin
                hold_valid_r <= 1'b0;
            end else if (hold_load) begin
                hold_valid_r <= 1'b1;
            end else if (| take_hold) begin
                hold_valid_r <= 1'b0;
            end
            if (hold_load) begin
                hold_block_r <= a_rsp_block;
                hold_mask_r  <= a_rsp_mask[REQ_LANES-1:NUM_LANES];
                hold_data_r  <= a_rsp_data[REQ_LANES-1:NUM_LANES];
                hold_tag_r   <= a_rsp_tag[REQ_TAG_WIDTH-1:TAG_WIDTH];
            end
        end

        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_rsp
            reg                                 rsp_valid_r;
            reg                                 last_r;
            reg [NUM_LANES-1:0]                 rsp_mask_r;
            reg [NUM_LANES-1:0][WORD_WIDTH-1:0] rsp_data_r;
            reg [TAG_WIDTH-1:0]                 rsp_tag_r;

            assign a_load[k] = head_ok && a_hit[k];
            assign a_done[k] = rsp_fire[k] && last_r;

            always @(posedge clk) begin
                if (reset) begin
                    rsp_valid_r <= 1'b0;
                end else if (rsp_free[k]) begin
                    rsp_valid_r <= take_hold[k] || (a_load[k] && lo_any);
                end
                if (rsp_free[k]) begin
                    last_r <= take_hold[k] || ~hi_any;
                    if (take_hold[k]) begin
                        rsp_mask_r <= hold_mask_r;
                        rsp_data_r <= hold_data_r;
                        rsp_tag_r  <= hold_tag_r;
                    end else begin
                        rsp_mask_r <= a_rsp_mask[NUM_LANES-1:0];
                        rsp_data_r <= a_rsp_data[NUM_LANES-1:0];
                        rsp_tag_r  <= a_rsp_tag[TAG_WIDTH-1:0];
                    end
                end
            end

            assign lsu_mem_if[k].rsp_valid     = rsp_valid_r;
            assign lsu_mem_if[k].rsp_data.mask = {NUM_LANES'(0), rsp_mask_r};
            assign lsu_mem_if[k].rsp_data.data = {(NUM_LANES * WORD_WIDTH)'(0), rsp_data_r};
            assign lsu_mem_if[k].rsp_data.tag  = {TAG_WIDTH'(0), rsp_tag_r};
        end

    end else begin : g_plain_rsp

        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_rsp
            reg                                 rsp_valid_r;
            reg [NUM_LANES-1:0]                 rsp_mask_r;
            reg [NUM_LANES-1:0][WORD_WIDTH-1:0] rsp_data_r;
            reg [TAG_WIDTH-1:0]                 rsp_tag_r;

            wire rsp_fire = rsp_valid_r && lsu_mem_if[k].rsp_ready;
            wire rsp_free = ~rsp_valid_r || lsu_mem_if[k].rsp_ready;
            wire a_hit    = a_rsp_valid && (a_rsp_block == BLOCK_WIDTH'(k));

            assign a_load[k] = rsp_free && a_hit;
            assign a_done[k] = rsp_fire;

            always @(posedge clk) begin
                if (reset) begin
                    rsp_valid_r <= 1'b0;
                end else if (rsp_free) begin
                    rsp_valid_r <= a_hit;
                end
                if (rsp_free) begin
                    rsp_mask_r <= a_rsp_mask;
                    rsp_data_r <= a_rsp_data;
                    rsp_tag_r  <= a_rsp_tag;
                end
            end

            assign lsu_mem_if[k].rsp_valid     = rsp_valid_r;
            assign lsu_mem_if[k].rsp_data.mask = rsp_mask_r;
            assign lsu_mem_if[k].rsp_data.data = rsp_data_r;
            assign lsu_mem_if[k].rsp_data.tag  = rsp_tag_r;
        end

        assign a_rsp_take = (| a_load);
        `UNUSED_VAR (a_rsp_hi)

    end

    `POP_COUNT(a_rsp_done, a_done);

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

    wire                       dma_rd_req_valid;
    wire [DMA_TAG_WIDTH-1:0]   dma_rd_tag;
    // Each bank's row address of a row read: the request's row, or with the
    // shared-memory swizzle, a gather's own row per bank.
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] dma_rd_bank_addr;

    // a row read on the row-write port takes the response path too
    wire dma_wr_is_rd = (DMA_WR_READS != 0) && ~dma_wr_if.req_data.rw;
    // with a fill port, row writes take no part in the read side's turns; the
    // row-write port's row reads still do
    wire dma_wr_valid = DMA_WR_ENABLE && ((FILL_PORT == 0) || dma_wr_is_rd) && dma_wr_if.req_valid;
    wire dma_rd_valid = DMA_RD_ENABLE && dma_rd_if.req_valid;
    // A DMA request of either port keeps passes off the banks, so the next
    // cycle the banks are free for it.
    reg  dma_slot_r;
    always @(posedge clk) begin
        if (reset) begin
            dma_slot_r <= 1'b0;
        end else begin
            dma_slot_r <= (dma_wr_valid || dma_rd_valid) && ~amo_stall;
        end
    end
    wire fill_force; // the fill port takes the banks from the read side
    assign pass_en = ~dma_wr_valid && ~dma_rd_valid && ~amo_stall && ~fill_force;

    // A row write issues no response; a row read is accepted when the
    // response pipe-buffer has space.

    wire dma_rsp_buf_ready;
    wire dma_wr_can = dma_slot_r && dma_wr_valid && (~dma_wr_is_rd || dma_rsp_buf_ready);
    wire [BANK_ADDR_WIDTH-1:0] dma_wr_addr = BANK_ADDR_WIDTH'(dma_wr_if.req_data.addr);
    // each bank's row of a row write: the request's, or with WR_HALVES the
    // high half's row for the high bank half
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] dma_wr_bank_addr;
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_wr_bank_addr
        if ((WR_HALVES != 0) && (i >= NUM_BANKS / 2)) begin : g_hi
            // a row read on the port reads one row
            assign dma_wr_bank_addr[i] = dma_wr_if.req_data.rw ? dma_wr_if.req_data.attr[WR_HI_LSB +: BANK_ADDR_WIDTH]
                                                               : dma_wr_addr;
        end else begin : g_lo
            assign dma_wr_bank_addr[i] = dma_wr_addr;
        end
    end
    // fill port: a row write (not a row read) goes to the fill buffers when
    // each bank group it writes has a free entry
    wire fill_wr_fire;
    wire fill_wr_ready;
    wire [NUM_BANKS-1:0]                      bank_acc_valid;
    wire [NUM_BANKS-1:0]                      bank_acc_rd;
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] bank_acc_addr;
    wire [NUM_BANKS-1:0]                      bank_own_wr;
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] bank_own_addr;
    wire [NUM_BANKS-1:0][WORD_SIZE-1:0]       bank_own_byteen;
    wire [NUM_BANKS-1:0][1:0]                      fill_dr_we;
    wire [NUM_BANKS-1:0][1:0][BANK_ADDR_WIDTH-1:0] fill_dr_row;
    wire [NUM_BANKS-1:0][1:0][WORD_WIDTH-1:0]      fill_dr_data;
    wire [NUM_BANKS-1:0][1:0][WORD_SIZE-1:0]       fill_dr_byteen;
    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0]      fill_fwd_data;
    wire [NUM_BANKS-1:0][WORD_SIZE-1:0]       fill_fwd_byteen;
    if (FILL_PORT != 0) begin : g_fill
        `STATIC_ASSERT(DMA_WR_ENABLE != 0, ("a fill port needs the DMA row-write port"))
        // a bank group: the banks of one DMA port's half row
        localparam ROW_BYTES   = NUM_BANKS * WORD_SIZE;
        localparam FILL_GROUPS = (ROW_BYTES > `VX_CFG_MEM_BLOCK_SIZE) ? (ROW_BYTES / `VX_CFG_MEM_BLOCK_SIZE) : 1;
        localparam GROUP_BANKS = NUM_BANKS / FILL_GROUPS;
        `STATIC_ASSERT(GROUP_BANKS * FILL_GROUPS == NUM_BANKS, ("invalid parameter"))

        reg amo_stall_q;
        always @(posedge clk) begin
            if (reset) begin
                amo_stall_q <= 1'b0;
            end else begin
                amo_stall_q <= amo_stall;
            end
        end
        // an atomic's window, read to write-back, holds every bank
        wire fill_blk = amo_stall || amo_stall_q;

        wire wr_req = dma_wr_if.req_valid && ~dma_wr_is_rd;
        wire [FILL_GROUPS-1:0] grp_need;
        wire [FILL_GROUPS-1:0] grp_free;
        for (genvar g = 0; g < FILL_GROUPS; ++g) begin : g_need
            assign grp_need[g] = (| dma_wr_if.req_data.byteen[g * GROUP_BANKS * WORD_SIZE +: GROUP_BANKS * WORD_SIZE]);
        end
        // the port's ready comes from the buffers' registered state only:
        // every group has a free entry
        assign fill_wr_ready = (& grp_free);
        assign fill_wr_fire  = wr_req && fill_wr_ready;

        // a row write held by a full group takes the banks from the read
        // side, at most every other cycle
        reg  force_last_r;
        wire force_now = wr_req && ~fill_wr_ready && ~force_last_r;
        always @(posedge clk) begin
            if (reset) begin
                force_last_r <= 1'b0;
            end else begin
                force_last_r <= force_now;
            end
        end
        assign fill_force = force_now;

        for (genvar g = 0; g < FILL_GROUPS; ++g) begin : g_bufs
            localparam B0 = g * GROUP_BANKS;
            // each group's row (one per row write today)
            wire [BANK_ADDR_WIDTH-1:0] grp_row = dma_wr_bank_addr[B0];
            wire [GROUP_BANKS-1:0][WORD_WIDTH-1:0] grp_data;
            wire [GROUP_BANKS-1:0][WORD_SIZE-1:0]  grp_byteen;
            for (genvar j = 0; j < GROUP_BANKS; ++j) begin : g_slice
                assign grp_data[j]   = dma_wr_if.req_data.data[(B0 + j) * WORD_WIDTH +: WORD_WIDTH];
                assign grp_byteen[j] = dma_wr_if.req_data.byteen[(B0 + j) * WORD_SIZE +: WORD_SIZE];
            end
            wire grp_empty;
            VX_lmem_fill_buf #(
                .NUM_BANKS       (GROUP_BANKS),
                .WORD_SIZE       (WORD_SIZE),
                .BANK_ADDR_WIDTH (BANK_ADDR_WIDTH),
                .DEPTH           (FILL_BUF)
            ) fill_buf (
                .clk        (clk),
                .reset      (reset),
                .wr_free    (grp_free[g]),
                .wr_fire    (fill_wr_fire && grp_need[g]),
                .wr_row     (grp_row),
                .wr_data    (grp_data),
                .wr_byteen  (grp_byteen),
                .blk        (fill_blk),
                .acc_valid  (bank_acc_valid[B0 +: GROUP_BANKS]),
                .acc_rd     (bank_acc_rd[B0 +: GROUP_BANKS]),
                .acc_row    (bank_acc_addr[B0 +: GROUP_BANKS]),
                .kill_valid (bank_own_wr[B0 +: GROUP_BANKS]),
                .kill_row   (bank_own_addr[B0 +: GROUP_BANKS]),
                .kill_byteen(bank_own_byteen[B0 +: GROUP_BANKS]),
                .dr_we      (fill_dr_we[B0 +: GROUP_BANKS]),
                .dr_row     (fill_dr_row[B0 +: GROUP_BANKS]),
                .dr_data    (fill_dr_data[B0 +: GROUP_BANKS]),
                .dr_byteen  (fill_dr_byteen[B0 +: GROUP_BANKS]),
                .fwd_data   (fill_fwd_data[B0 +: GROUP_BANKS]),
                .fwd_byteen (fill_fwd_byteen[B0 +: GROUP_BANKS]),
                .empty      (grp_empty)
            );
            `UNUSED_VAR (grp_empty)
        end
    end else begin : g_no_fill
        assign fill_wr_fire    = 1'b0;
        assign fill_wr_ready   = 1'b0;
        assign fill_force      = 1'b0;
        assign fill_dr_we      = '0;
        assign fill_dr_row     = '0;
        assign fill_dr_data    = '0;
        assign fill_dr_byteen  = '0;
        assign fill_fwd_data   = '0;
        assign fill_fwd_byteen = '0;
        `UNUSED_VAR ({bank_acc_valid, bank_acc_rd, bank_acc_addr, bank_own_wr, bank_own_addr, bank_own_byteen})
    end
    wire dma_rd_can = dma_slot_r && dma_rd_req_valid && dma_rsp_buf_ready;
    wire dma_wr_grant;
    wire dma_rd_grant;
    wire dma_wr_fire = dma_wr_can && dma_wr_grant;
    wire dma_rd_fire = dma_rd_can && dma_rd_grant;
    wire dma_wr_rd_fire = dma_wr_fire && dma_wr_is_rd;
    if (DMA_SHARED) begin : g_dma_rr
        // round-robin between row writes and row reads, the side served last
        // yielding to the other
        reg rd_first_r;
        always @(posedge clk) begin
            if (reset) begin
                rd_first_r <= 1'b0;
            end else if (dma_wr_fire || dma_rd_fire) begin
                rd_first_r <= dma_wr_fire;
            end
        end
        assign dma_wr_grant = ~fill_force && ~(dma_rd_can && rd_first_r);
        assign dma_rd_grant = ~fill_force && ~(dma_wr_can && ~rd_first_r);
    end else begin : g_dma_no_rr
        assign dma_wr_grant = ~fill_force;
        assign dma_rd_grant = ~fill_force;
    end

    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0] per_bank_rdata_a;

    if (DMA_WR_ENABLE && (DMA_WR_READS != 0)) begin : g_dma_wr_rd
        // the response is the shared read path's (g_dma_rd)
        `UNUSED_VAR (dma_wr_if.req_data.attr)
        // a row read takes a turn on the banks; a row write the fill port when
        // there is one, else a turn
        assign dma_wr_if.req_ready = dma_wr_is_rd ? (dma_slot_r && dma_wr_grant && dma_rsp_buf_ready)
                                   : ((FILL_PORT != 0) ? fill_wr_ready : (dma_slot_r && dma_wr_grant));
        `UNUSED_VAR (fill_wr_fire)
    end else if (DMA_WR_ENABLE) begin : g_dma_wr
        `UNUSED_VAR (dma_wr_if.req_data.attr)
        `UNUSED_VAR (dma_wr_if.req_data.tag)
        `UNUSED_VAR (dma_wr_if.req_data.rw)
        `UNUSED_VAR (dma_wr_if.rsp_ready)
        `RUNTIME_ASSERT(~dma_wr_if.req_valid || dma_wr_if.req_data.rw, ("%t: *** %s DMA row-write port given a read", $time, INSTANCE_ID))
        if (FILL_PORT != 0) begin : g_fill_ready
            assign dma_wr_if.req_ready = fill_wr_ready;
            `UNUSED_VAR (dma_wr_grant)
        end else begin : g_slot_ready
            assign dma_wr_if.req_ready = dma_slot_r && dma_wr_grant;
            `UNUSED_VAR (fill_wr_ready)
        end
        `UNUSED_VAR (fill_wr_fire)
        assign dma_wr_if.rsp_valid = 1'b0;
        assign dma_wr_if.rsp_data  = '0;
    end else begin : g_no_dma_wr
        assign dma_wr_if.req_ready = 1'b0;
        assign dma_wr_if.rsp_valid = 1'b0;
        assign dma_wr_if.rsp_data  = '0;
        `UNUSED_VAR (dma_wr_if.req_valid)
        `UNUSED_VAR (dma_wr_if.req_data)
        `UNUSED_VAR (dma_wr_if.rsp_ready)
        `UNUSED_VAR (fill_wr_fire)
        `UNUSED_VAR (fill_wr_ready)
    end

    if (DMA_WR_READS != 0) begin : g_dma_rd
        // Row reads of both ports share one response path: the pipe buffer
        // carries the port with the tag, and the row hold serves either.
        localparam WR_TAG_W  = $bits(dma_wr_if.rsp_data.tag);
        localparam RSP_TAG_W = `MAX(DMA_TAG_WIDTH, WR_TAG_W);
        `STATIC_ASSERT(DMA_WR_ENABLE, ("row reads on the row-write port need the port"))
        if (DMA_RD_ENABLE) begin : g_rd_port
            `UNUSED_VAR (dma_rd_if.req_data.attr)
            `UNUSED_VAR (dma_rd_if.req_data.rw)
            `RUNTIME_ASSERT(~dma_rd_if.req_valid || ~dma_rd_if.req_data.rw, ("%t: *** %s DMA row-read port given a write", $time, INSTANCE_ID))
        `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
            wire port_gather = (| dma_rd_if.req_data.byteen);
            for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_port_addr
                assign dma_rd_bank_addr[i] = port_gather ? dma_rd_if.req_data.data[i*WORD_WIDTH +: BANK_ADDR_WIDTH]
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
            assign dma_rd_bank_addr = {NUM_BANKS{BANK_ADDR_WIDTH'(dma_rd_if.req_data.addr)}};
        `endif
            assign dma_rd_req_valid    = dma_rd_if.req_valid;
            assign dma_rd_tag          = dma_rd_if.req_data.tag;
            assign dma_rd_if.req_ready = dma_slot_r && dma_rsp_buf_ready && dma_rd_grant;
        end else begin : g_no_rd_port
            assign dma_rd_req_valid    = 1'b0;
            assign dma_rd_bank_addr    = '0;
            assign dma_rd_tag          = '0;
            assign dma_rd_if.req_ready = 1'b0;
            `UNUSED_VAR (dma_rd_tag)
            `UNUSED_VAR (dma_rd_if.req_valid)
            `UNUSED_VAR (dma_rd_if.req_data)
        end

        wire                 rsp_valid;
        wire                 rsp_port;   // 1: the row-write port
        wire [RSP_TAG_W-1:0] rsp_tag;
        wire                 rsp_ready = rsp_port ? dma_wr_if.rsp_ready : (DMA_RD_ENABLE && dma_rd_if.rsp_ready);
        VX_pipe_buffer #(
            .DATAW (1 + RSP_TAG_W)
        ) dma_rsp_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (dma_rd_fire || dma_wr_rd_fire),
            .ready_in  (dma_rsp_buf_ready),
            .data_in   ({dma_wr_rd_fire, (dma_wr_rd_fire ? RSP_TAG_W'(dma_wr_if.req_data.tag) : RSP_TAG_W'(dma_rd_tag))}),
            .valid_out (rsp_valid),
            .data_out  ({rsp_port, rsp_tag}),
            .ready_out (rsp_ready)
        );

        // the live SRAM output, or the row latched while the response waits
        reg [NUM_BANKS-1:0][WORD_WIDTH-1:0] dma_rsp_hold_data_r;
        reg                                 dma_rsp_hold_valid_r;
        always @(posedge clk) begin
            if (reset) begin
                dma_rsp_hold_valid_r <= 1'b0;
            end else if (rsp_valid && rsp_ready) begin
                dma_rsp_hold_valid_r <= 1'b0;
            end else if (rsp_valid && ~dma_rsp_hold_valid_r) begin
                dma_rsp_hold_data_r  <= per_bank_rdata_a;
                dma_rsp_hold_valid_r <= 1'b1;
            end
        end
        wire [NUM_BANKS*WORD_WIDTH-1:0] rsp_row = dma_rsp_hold_valid_r ? dma_rsp_hold_data_r : per_bank_rdata_a;

        assign dma_wr_if.rsp_valid = rsp_valid && rsp_port;
        assign dma_wr_if.rsp_data.data = rsp_row;
        assign dma_wr_if.rsp_data.tag  = $bits(dma_wr_if.rsp_data.tag)'(rsp_tag);
        if (DMA_RD_ENABLE) begin : g_rd_rsp
            assign dma_rd_if.rsp_valid = rsp_valid && ~rsp_port;
            assign dma_rd_if.rsp_data.data = rsp_row;
            assign dma_rd_if.rsp_data.tag  = DMA_TAG_WIDTH'(rsp_tag);
        end else begin : g_no_rd_rsp
            assign dma_rd_if.rsp_valid = 1'b0;
            assign dma_rd_if.rsp_data  = '0;
            `UNUSED_VAR (dma_rd_if.rsp_ready)
        end

    end else if (DMA_RD_ENABLE) begin : g_dma_rd
        `UNUSED_VAR (dma_rd_if.req_data.attr)
        `UNUSED_VAR (dma_rd_if.req_data.rw)
        `RUNTIME_ASSERT(~dma_rd_if.req_valid || ~dma_rd_if.req_data.rw, ("%t: *** %s DMA row-read port given a write", $time, INSTANCE_ID))

    `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        // A row read with byte enables set is a gather: each bank takes its
        // own row address from its lane of the otherwise unused write data.
        wire port_gather = (| dma_rd_if.req_data.byteen);
        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_port_addr
            assign dma_rd_bank_addr[i] = port_gather ? dma_rd_if.req_data.data[i*WORD_WIDTH +: BANK_ADDR_WIDTH]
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
        assign dma_rd_bank_addr    = {NUM_BANKS{BANK_ADDR_WIDTH'(dma_rd_if.req_data.addr)}};
    `endif

        assign dma_rd_req_valid    = dma_rd_if.req_valid;
        assign dma_rd_tag          = dma_rd_if.req_data.tag;
        assign dma_rd_if.req_ready = dma_slot_r && dma_rsp_buf_ready && dma_rd_grant;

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
                dma_rsp_hold_data_r  <= per_bank_rdata_a;
                dma_rsp_hold_valid_r <= 1'b1;
            end
        end
        for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_dma_rsp_data
            assign dma_rd_if.rsp_data.data[i*WORD_WIDTH +: WORD_WIDTH] =
                dma_rsp_hold_valid_r ? dma_rsp_hold_data_r[i] : per_bank_rdata_a[i];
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
        `UNUSED_VAR (per_bank_rdata_a)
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

    // banks: a row write or row read, which no pass uses in a DMA cycle

    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_data_store
        wire dma_acc = dma_wr_fire || dma_rd_fire;
        `RUNTIME_ASSERT(~(dma_acc && a_bank_valid[i]), ("%t: *** %s bank %0d: DMA access meets a pass", $time, INSTANCE_ID, i))
        VX_lmem_bank #(
            .SIZE          (WORDS_PER_BANK),
            .WORD_SIZE     (WORD_SIZE),
            .DMA_ENABLE    (DMA_WR_ENABLE || DMA_RD_ENABLE),
            .AMO_ENABLE    (AMO_ENABLE),
            .FILL_PORT     (FILL_PORT),
            .PAYLOAD_WIDTH (PAYLOAD_WIDTH),
            .ATTR_WIDTH    (ATTR_WIDTH)
        ) bank (
            .clk          (clk),
            .reset        (reset),
            .dma_fire     (dma_acc),
            .dma_rd_fire  (dma_rd_fire || dma_wr_rd_fire),
            .dma_rw       (dma_wr_fire && ~dma_wr_is_rd),
            .dma_addr     (dma_wr_fire ? dma_wr_bank_addr[i] : dma_rd_bank_addr[i]),
            .dma_wdata    (dma_wr_if.req_data.data[i*WORD_WIDTH +: WORD_WIDTH]),
            .dma_byteen   (dma_wr_if.req_data.byteen[i*WORD_SIZE +: WORD_SIZE]),
            .fill_we      (fill_dr_we[i]),
            .fill_addr    (fill_dr_row[i]),
            .fill_wdata   (fill_dr_data[i]),
            .fill_byteen  (fill_dr_byteen[i]),
            .fill_fwd_data   (fill_fwd_data[i]),
            .fill_fwd_byteen (fill_fwd_byteen[i]),
            .acc_valid    (bank_acc_valid[i]),
            .acc_rd       (bank_acc_rd[i]),
            .acc_addr     (bank_acc_addr[i]),
            .own_wr       (bank_own_wr[i]),
            .own_addr     (bank_own_addr[i]),
            .own_byteen   (bank_own_byteen[i]),
            .a_valid      (a_bank_valid[i]),
            .a_rw         (a_bank_rw),
            .a_amo        (a_bank_amo),
            .a_attr       (a_bank_attr),
            .a_addr       (a_bank_addr[i]),
            .a_payload    (a_bank_payload[i]),
            .sram_rdata_a (per_bank_rdata_a[i]),
            .a_rdata      (a_bank_rdata[i]),
            .wide_pass    (wide_pass),
            .wide_wr      (wide_wr[i]),
            .wide_row     (wide_row),
            .wide_wdata   (wide_wdata[i])
        );
    end

`ifdef PERF_ENABLE
    wire [`CLOG2(REQ_LANES+1)-1:0] perf_a_served;
    `POP_COUNT(perf_a_served, a_perf_served);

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
            perf_reads       <= perf_reads + PERF_CTR_BITS'(a_perf_store ? 0 : perf_a_served);
            perf_writes      <= perf_writes + PERF_CTR_BITS'(a_perf_store ? perf_a_served : 0);
            perf_bank_stalls <= perf_bank_stalls + PERF_CTR_BITS'(a_perf_replay);
            perf_crsp_stalls <= perf_crsp_stalls + PERF_CTR_BITS'(perf_crsp_stalls_per_cycle);
        end
    end

    assign lmem_perf.reads       = perf_reads;
    assign lmem_perf.writes      = perf_writes;
    assign lmem_perf.bank_stalls = perf_bank_stalls;
    assign lmem_perf.crsp_stalls = perf_crsp_stalls;
`else
    `UNUSED_VAR ({a_perf_served, a_perf_store, a_perf_replay})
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
