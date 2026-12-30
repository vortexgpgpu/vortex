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
// order. By default the banks are single-ported and one engine serves every block.
//
// Agents other than the LSU (the DXA writing, the TCU reading) take whole bank
// rows through two DMA ports, one for row writes and one for row reads. By
// default a DMA request blocks new passes and competes for the next cycle,
// with round-robin arbitration between reads and writes. With TCU_RDPORT the
// banks get a second port for row reads: a tensor read goes in the same cycle
// as an LSU store or DXA row write that uses a different row in each bank it
// shares. A same-row collision delays the read one cycle, and the read then
// takes the next slot.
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
// With multi-request (MULTI_REQ), the engine takes two blocks' requests in one
// cycle, as one request of two contexts, and arbitrates the banks among the
// lanes of both. The arbiter chooses two blocks a cycle ahead, and pairs them
// only if both requests waiting then stay for the next cycle and neither is an
// atomic, which goes alone; a second block left out comes first in the next
// choice. The round-robin order moves past the blocks taken only. Two
// responses a cycle reach the blocks' response registers.
//
// With row engines (WR_ROW, more than one block), each block has its own
// engine, input queue and response slots, and the engines share the banks. An
// engine with a pass ready claims its banks; an earlier claimant in round-robin
// order blocks a later one whose banks overlap, even if the earlier one does
// not issue, and the first claimant always issues. Atomics, and all reads
// without RD_ROW, go alone. Engines can overtake each other, so a block's
// store_empty is low while its engine holds a store or atomic whose last pass
// has not issued; with one engine it stays high, since the engine keeps order.
//
// With STORE_MERGE, plain stores of one request to different MERGE_UNIT-byte
// units (4 or 1) of a bank word share its access. MULTI_REQ excludes row
// engines, TCU_RDPORT and 1-byte units; row engines or TCU_RDPORT with
// STORE_MERGE need 1-byte units.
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
    // A row read takes each bank's own row address from that bank's word of
    // req_data.data instead of one address for all banks
    parameter DMA_RD_GATHER = 0,
    // Row-read tag size
    parameter DMA_TAG_WIDTH = 1,

    // Synthesize atomic-op + LR/SC logic in the banks
    parameter AMO_ENABLE    = 0,

    // Plain stores to different units of one bank word share its access
    parameter STORE_MERGE   = 0,

    // Take two blocks' requests a cycle, as one request
    parameter MULTI_REQ     = 0,
    // One engine per LSU block; with RD_ROW, loads also use the engines and
    // can issue in the same cycle
    parameter WR_ROW        = 0,
    parameter RD_ROW        = 0,
    // Bytes per merged store unit: 4, or 1 with STORE_MERGE
    parameter MERGE_UNIT    = 4,
    // A second bank port for tensor row reads
    parameter TCU_RDPORT    = 0
) (
    input wire clk,
    input wire reset,

`ifdef PERF_ENABLE
    output lmem_perf_t lmem_perf,
`endif

    // LSU blocks' warp requests
    VX_lsu_mem_if.slave lsu_mem_if [NUM_BLOCKS],
    output wire [NUM_BLOCKS-1:0] store_empty,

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
    localparam TCU_PORT = (TCU_RDPORT != 0) && DMA_RD_ENABLE;
    localparam DMA_SHARED      = DMA_WR_ENABLE && DMA_RD_ENABLE;
    // the blocks' requests the engine takes a cycle
    localparam NUM_CTX         = ((MULTI_REQ != 0) && (NUM_BLOCKS > 1)) ? 2 : 1;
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

    `STATIC_ASSERT(ADDR_WIDTH == (BANK_ADDR_WIDTH + `CLOG2(NUM_BANKS)), ("invalid parameter"))
    `STATIC_ASSERT(`IS_POW2(NUM_BANKS), ("invalid parameter"))

    // the blocks' requests

    wire [NUM_BLOCKS-1:0]                                   in_valid;
    wire [NUM_BLOCKS-1:0]                                   in_rw;
    wire [NUM_BLOCKS-1:0]                                   in_amo;
    wire [NUM_BLOCKS-1:0]                                   in_read;
    wire [NUM_BLOCKS-1:0][ATTR_WIDTH-1:0]                   in_attr;
    wire [NUM_BLOCKS-1:0][NUM_LANES-1:0]                    in_mask;
    wire [NUM_BLOCKS-1:0][NUM_LANES-1:0][ADDR_WIDTH-1:0]    in_addr;
    wire [NUM_BLOCKS-1:0][NUM_LANES-1:0][PAYLOAD_WIDTH-1:0] in_payload;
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
        `UNUSED_VAR (attr0)
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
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

    wire pass_en;

    localparam ROW = (WR_ROW != 0) && (NUM_BLOCKS > 1);
    localparam CUSTOM = WR_ROW || TCU_RDPORT;
    `STATIC_ASSERT(!RD_ROW || WR_ROW, ("LMEM_RD_ROW_ENABLE requires LMEM_WR_ROW_ENABLE"))
    `STATIC_ASSERT(MERGE_UNIT == 4 || (MERGE_UNIT == 1 && STORE_MERGE), ("invalid LMEM store merge unit"))
    `STATIC_ASSERT(!MULTI_REQ || !(CUSTOM || MERGE_UNIT == 1), ("incompatible LMEM engines"))
    `STATIC_ASSERT(!CUSTOM || !STORE_MERGE || MERGE_UNIT == 1, ("row engines require byte merging for merged stores"))
    localparam ENGINES = ROW ? NUM_BLOCKS : 1;
    localparam OWNERS = ROW ? 1 : NUM_BLOCKS;
    // The DMA ports (TCU reads, DXA writes) and independent row engines reach
    // the banks around a block's request queue, so a block waits through its
    // last store pass. Without them every access passes one engine in order.
    localparam STORE_DRAIN = ROW || DMA_RD_ENABLE || DMA_WR_ENABLE;
    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0] a_bank_rdata;
    wire [ENGINES-1:0][NUM_BANKS-1:0] want_banks;
    wire [ENGINES-1:0] want_amo, want_read, grant, pass_allow;
    wire [ENGINES-1:0]  e_pass_amo;

    wire [ENGINES-1:0]                   e_req_valid;
    wire [ENGINES-1:0]                   e_req_ready;
    wire [ENGINES-1:0]                   e_busy;
    wire [ENGINES-1:0][OWNERS-1:0]       e_holds_write;
    wire [ENGINES-1:0][NUM_CTX-1:0][BLOCK_WIDTH-1:0]  e_req_block;

    wire [ENGINES-1:0] [NUM_BANKS-1:0]                      e_bank_valid;
    wire [ENGINES-1:0] [NUM_BANKS-1:0]                      e_bank_rw;
    wire [ENGINES-1:0]                                      e_bank_amo;
    wire [ENGINES-1:0] [ATTR_WIDTH-1:0]                     e_bank_attr;
    wire [ENGINES-1:0] [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] e_bank_addr;
    wire [ENGINES-1:0] [NUM_BANKS-1:0][PAYLOAD_WIDTH-1:0]   e_bank_payload;

    wire [ENGINES-1:0][NUM_CTX-1:0] e_rsp_valid;
    wire [ENGINES-1:0][NUM_CTX-1:0] e_rsp_take;
    wire [ENGINES-1:0] [DONE_WIDTH-1:0]                e_rsp_done;
    wire [ENGINES-1:0][NUM_CTX-1:0][BLOCK_WIDTH-1:0]                e_rsp_block;
    wire [ENGINES-1:0][NUM_CTX-1:0][NUM_LANES-1:0]                  e_rsp_mask;
    wire [ENGINES-1:0][NUM_CTX-1:0][NUM_LANES-1:0][WORD_WIDTH-1:0]  e_rsp_data;
    wire [ENGINES-1:0][NUM_CTX-1:0][TAG_WIDTH-1:0]                  e_rsp_tag;

    wire [ENGINES-1:0][NUM_CTX-1:0][NUM_LANES-1:0]  e_perf_served;
    wire [ENGINES-1:0][NUM_CTX-1:0] e_perf_store;
    wire [ENGINES-1:0]                 e_perf_replay;
    wire [ENGINES-1:0]                 e_perf_held;


    wire [ENGINES-1:0] e_req_pair;

    // Block arbitration. The ready each block sees comes from a register only:
    // the engine's block is chosen a cycle ahead, from the requests waiting
    // then, and the engine takes it if it is still there.

    if (ROW) begin : g_row
        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_direct
            assign in_ready[k] = e_req_ready[k];
            assign e_req_valid[k] = in_valid[k];
            assign e_req_block[k] = BLOCK_WIDTH'(k);
        end
        assign e_req_pair = '0;
    end else if (NUM_CTX > 1) begin : g_pair_arb

        // the two blocks the engine takes from next, whether it takes them as
        // a pair, and the round-robin order's last choice
        reg                   sel_valid_r;
        reg                   pair_r;
        reg [BLOCK_WIDTH-1:0] sel_r;
        reg [BLOCK_WIDTH-1:0] sel2_r;
        reg [BLOCK_WIDTH-1:0] last_r;

        wire take_ready = sel_valid_r && e_req_ready[0];
        wire pair = take_ready && pair_r;

        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_ready
            assign in_ready[k] = (take_ready && (sel_r == BLOCK_WIDTH'(k)))
                              || (pair && (sel2_r == BLOCK_WIDTH'(k)));
        end

        assign e_req_valid[0] = take_ready && in_valid[sel_r];
        assign e_req_pair[0]  = pair;
        assign e_req_block[0] = {sel2_r, sel_r};

        // The first choice is the single arbiter's: the order moves only when
        // the engine takes. A pair taken moves the order past its second
        // block; a second block left out is the next first choice.
        wire [BLOCK_WIDTH-1:0] last_n = pair ? sel2_r : (take_ready ? sel_r : last_r);

        // the first two requesting blocks after last_n, round-robin
        reg                   next_valid;
        reg                   next2_valid;
        reg [BLOCK_WIDTH-1:0] next;
        reg [BLOCK_WIDTH-1:0] next2;
        always @(*) begin
            next_valid  = 1'b0;
            next2_valid = 1'b0;
            next        = '0;
            next2       = '0;
            for (integer i = 1; i <= NUM_BLOCKS; ++i) begin
                logic [BLOCK_WIDTH:0]   pos;
                logic [BLOCK_WIDTH-1:0] blk;
                pos = (BLOCK_WIDTH+1)'(last_n) + (BLOCK_WIDTH+1)'(i);
                if (pos >= (BLOCK_WIDTH+1)'(NUM_BLOCKS)) begin
                    pos = pos - (BLOCK_WIDTH+1)'(NUM_BLOCKS);
                end
                blk = pos[BLOCK_WIDTH-1:0];
                if (in_valid[blk]) begin
                    if (~next_valid) begin
                        next_valid = 1'b1;
                        next       = blk;
                    end else if (~next2_valid) begin
                        next2_valid = 1'b1;
                        next2       = blk;
                    end
                end
            end
        end

        // The two go as a pair only if both requests waiting now stay for the
        // next cycle, untaken, and neither is an atomic, which goes alone. A
        // request that arrives next cycle is not known now: its block goes
        // alone.
        wire next_stays  = in_valid[next] && ~in_ready[next] && ~in_amo[next];
        wire next2_stays = in_valid[next2] && ~in_ready[next2] && ~in_amo[next2];

        always @(posedge clk) begin
            if (reset) begin
                sel_valid_r <= 1'b0;
                pair_r      <= 1'b0;
                last_r      <= BLOCK_WIDTH'(NUM_BLOCKS - 1);
            end else begin
                sel_valid_r <= next_valid;
                pair_r      <= next2_valid && next_stays && next2_stays;
                last_r      <= last_n;
            end
            sel_r  <= next;
            sel2_r <= next2;
        end

    end else if (NUM_BLOCKS > 1) begin : g_multi_arb

        // the block the engine takes from next, and the last one it took
        reg                   sel_valid_r;
        reg [BLOCK_WIDTH-1:0] sel_r;
        reg [BLOCK_WIDTH-1:0] last_r;

        wire take = sel_valid_r && e_req_ready[0];

        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_ready
            assign in_ready[k] = take && (sel_r == BLOCK_WIDTH'(k));
        end

        assign e_req_valid[0] = take && in_valid[sel_r];
        assign e_req_block[0] = sel_r;
        assign e_req_pair[0]  = 1'b0;

        // The round-robin order moves only when the engine takes: a choice
        // made while the engine is busy does not use up the block's turn, or
        // an engine busy for a multiple of the block count would keep finding
        // the same blocks chosen and starve the others.
        wire [BLOCK_WIDTH-1:0] last_n = take ? sel_r : last_r;

        // the first requesting block after last_n, round-robin
        reg                   next_valid;
        reg [BLOCK_WIDTH-1:0] next;
        always @(*) begin
            next_valid = 1'b0;
            next       = '0;
            for (integer i = 1; i <= NUM_BLOCKS; ++i) begin
                logic [BLOCK_WIDTH:0]   pos;
                logic [BLOCK_WIDTH-1:0] blk;
                pos = (BLOCK_WIDTH+1)'(last_n) + (BLOCK_WIDTH+1)'(i);
                if (pos >= (BLOCK_WIDTH+1)'(NUM_BLOCKS)) begin
                    pos = pos - (BLOCK_WIDTH+1)'(NUM_BLOCKS);
                end
                blk = pos[BLOCK_WIDTH-1:0];
                if (in_valid[blk] && ~next_valid) begin
                    next_valid = 1'b1;
                    next       = blk;
                end
            end
        end

        always @(posedge clk) begin
            if (reset) begin
                sel_valid_r <= 1'b0;
                last_r      <= BLOCK_WIDTH'(NUM_BLOCKS - 1);
            end else begin
                sel_valid_r <= next_valid;
                last_r      <= last_n;
            end
            sel_r <= next;
        end

    end else begin : g_single_arb

        // one block: its request goes straight to the engine
        assign e_req_valid[0] = in_valid[0];
        assign e_req_block[0] = '0;
        assign e_req_pair[0]  = 1'b0;
        assign in_ready[0] = e_req_ready[0];

    end

    // An earlier candidate blocks conflicting passes even if it loses.
    // This avoids a chain of grants. The first candidate always advances,
    // then yields priority to its successor, bounding the wait to one turn.
    if (ENGINES > 1) begin : g_reserve
        reg [ENGINES-1:0] high;
        wire [ENGINES-1:0] eligible, exclusive, winner;
        for (genvar e = 0; e < ENGINES; ++e) begin : g_claim
            assign eligible[e] = pass_allow[e] && (| want_banks[e]);
            assign exclusive[e] = want_amo[e] || (!RD_ROW && want_read[e]);

            wire [ENGINES-1:0] earlier, conflict;
            for (genvar j = 0; j < ENGINES; ++j) begin : g_peer
                wire precedes = (j < e) ? (high[j] || !high[e]) : (high[j] && !high[e]);
                assign earlier[j] = eligible[j] && precedes;
                assign conflict[j] = exclusive[e] || exclusive[j] || (| (want_banks[e] & want_banks[j]));
            end
            assign winner[e] = eligible[e] && !(| earlier);
            assign grant[e] = eligible[e] && !(| (earlier & conflict));
            `RUNTIME_ASSERT(!grant[e] || !(| (earlier & grant & conflict)),
                ("%t: *** %s conflicting bank grants", $time, INSTANCE_ID))
        end
        for (genvar e = 0; e < ENGINES; ++e) begin : g_rotate
            always @(posedge clk) begin
                if (reset) begin
                    high[e] <= 1'b1;
                end else if (| winner) begin
                    high[e] <= !(| winner[ENGINES-1:e]);
                end
            end
        end
    end else begin : g_shared
        assign grant = pass_allow;
        `UNUSED_VAR ({want_banks, want_amo, want_read})
    end

    // Only the first engine needs the shared request mux and paired contexts.
    wire [NUM_CTX-1:0]                                   a_req_rw;
    wire [NUM_CTX-1:0]                                   a_req_read;
    wire [NUM_CTX-1:0][NUM_LANES-1:0]                    a_req_mask;
    wire [NUM_CTX-1:0][NUM_LANES-1:0][ADDR_WIDTH-1:0]    a_req_addr;
    wire [NUM_CTX-1:0][NUM_LANES-1:0][PAYLOAD_WIDTH-1:0] a_req_payload;
    wire [NUM_CTX-1:0][TAG_WIDTH-1:0]                    a_req_tag;

    for (genvar c = 0; c < NUM_CTX; ++c) begin : g_req_ctx
        assign a_req_rw[c]      = in_rw[e_req_block[0][c]];
        assign a_req_read[c]    = in_read[e_req_block[0][c]];
        assign a_req_mask[c]    = in_mask[e_req_block[0][c]];
        assign a_req_addr[c]    = in_addr[e_req_block[0][c]];
        assign a_req_payload[c] = in_payload[e_req_block[0][c]];
        assign a_req_tag[c]     = in_tag[e_req_block[0][c]];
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
        .STORE_MERGE    (STORE_MERGE),
        .MERGE_UNIT     (MERGE_UNIT),
        .PREVIEW        (ENGINES > 1 || TCU_PORT),
        .NUM_OWNERS     (OWNERS),
        .WRITE_TRACK    (STORE_DRAIN),
        .NUM_CTX        (NUM_CTX)
    ) engine_a (
        .clk          (clk),
        .reset        (reset),
        .req_valid    (e_req_valid[0]),
        .req_pair     (e_req_pair[0]),
        .req_block    (e_req_block[0]),
        .req_rw       (a_req_rw),
        .req_read     (a_req_read),
        .req_amo      (in_amo[e_req_block[0][0]]),
        .req_attr     (in_attr[e_req_block[0][0]]),
        .req_mask     (a_req_mask),
        .req_addr     (a_req_addr),
        .req_payload  (a_req_payload),
        .req_tag      (a_req_tag),
        .req_ready    (e_req_ready[0]),
        .busy         (e_busy[0]),
        .holds_write  (e_holds_write[0]),
        .pass_en      (grant[0]),
        .want_banks   (want_banks[0]),
        .want_read    (want_read[0]),
        .want_amo     (want_amo[0]),
        .pass_amo     (e_pass_amo[0]),
        .bank_valid   (e_bank_valid[0]),
        .bank_rw      (e_bank_rw[0]),
        .bank_amo     (e_bank_amo[0]),
        .bank_attr    (e_bank_attr[0]),
        .bank_addr    (e_bank_addr[0]),
        .bank_payload (e_bank_payload[0]),
        .bank_rdata   (a_bank_rdata),
        .rsp_valid    (e_rsp_valid[0]),
        .rsp_block    (e_rsp_block[0]),
        .rsp_mask     (e_rsp_mask[0]),
        .rsp_data     (e_rsp_data[0]),
        .rsp_tag      (e_rsp_tag[0]),
        .rsp_take     (e_rsp_take[0]),
        .rsp_done     (e_rsp_done[0]),
        .perf_served  (e_perf_served[0]),
        .perf_store   (e_perf_store[0]),
        .perf_replay  (e_perf_replay[0]),
        .perf_held    (e_perf_held[0])
    );

    for (genvar e = 1; e < ENGINES; ++e) begin : g_extra_engine
        VX_lmem_engine #(
            .INSTANCE_ID    (`SFORMATF(("%s-engine%0d", INSTANCE_ID, e))),
            .NUM_LANES      (NUM_LANES),
            .NUM_BANKS      (NUM_BANKS),
            .WORD_SIZE      (WORD_SIZE),
            .ADDR_WIDTH     (ADDR_WIDTH),
            .TAG_WIDTH      (TAG_WIDTH),
            .PAYLOAD_WIDTH  (PAYLOAD_WIDTH),
            .ATTR_WIDTH     (ATTR_WIDTH),
            .NUM_BLOCKS     (NUM_BLOCKS),
            .RSP_QUEUE_SIZE (RSP_QUEUE_SIZE),
            .STORE_MERGE    (STORE_MERGE),
            .MERGE_UNIT     (MERGE_UNIT),
            .PREVIEW        (1),
            .NUM_OWNERS     (OWNERS),
            .WRITE_TRACK    (STORE_DRAIN),
            .NUM_CTX        (1)
        ) engine (
            .clk          (clk),
            .reset        (reset),
            .req_valid    (e_req_valid[e]),
            .req_pair     (e_req_pair[e]),
            .req_block    (e_req_block[e]),
            .req_rw       (in_rw[e]),
            .req_read     (in_read[e]),
            .req_amo      (in_amo[e]),
            .req_attr     (in_attr[e]),
            .req_mask     (in_mask[e]),
            .req_addr     (in_addr[e]),
            .req_payload  (in_payload[e]),
            .req_tag      (in_tag[e]),
            .req_ready    (e_req_ready[e]),
            .busy         (e_busy[e]),
            .holds_write  (e_holds_write[e]),
            .pass_en      (grant[e]),
            .want_banks   (want_banks[e]),
            .want_read    (want_read[e]),
            .want_amo     (want_amo[e]),
            .pass_amo     (e_pass_amo[e]),
            .bank_valid   (e_bank_valid[e]),
            .bank_rw      (e_bank_rw[e]),
            .bank_amo     (e_bank_amo[e]),
            .bank_attr    (e_bank_attr[e]),
            .bank_addr    (e_bank_addr[e]),
            .bank_payload (e_bank_payload[e]),
            .bank_rdata   (a_bank_rdata),
            .rsp_valid    (e_rsp_valid[e]),
            .rsp_block    (e_rsp_block[e]),
            .rsp_mask     (e_rsp_mask[e]),
            .rsp_data     (e_rsp_data[e]),
            .rsp_tag      (e_rsp_tag[e]),
            .rsp_take     (e_rsp_take[e]),
            .rsp_done     (e_rsp_done[e]),
            .perf_served  (e_perf_served[e]),
            .perf_store   (e_perf_store[e]),
            .perf_replay  (e_perf_replay[e]),
            .perf_held    (e_perf_held[e])
        );
    end
    `UNUSED_VAR (e_busy)
    if (STORE_DRAIN) begin : g_store_drain
        assign store_empty = ~e_holds_write;
    end else begin : g_store_ordered
        assign store_empty = '1;
        `UNUSED_VAR (e_holds_write)
    end

    wire a_pass_amo = | e_pass_amo;
    logic [NUM_BANKS-1:0] a_bank_valid, a_bank_rw;
    logic a_bank_amo;
    logic [ATTR_WIDTH-1:0] a_bank_attr;
    logic [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] a_bank_addr;
    logic [NUM_BANKS-1:0][PAYLOAD_WIDTH-1:0] a_bank_payload;
    if (ENGINES == 1) begin : g_direct_bank
        assign a_bank_valid = e_bank_valid[0];
        assign a_bank_rw = e_bank_rw[0];
        assign a_bank_attr = e_bank_attr[0];
        assign a_bank_amo = e_bank_amo[0];
        assign a_bank_addr = e_bank_addr[0];
        assign a_bank_payload = e_bank_payload[0];
    end else begin : g_bank_mux
        always_comb begin
            a_bank_valid = '0;
            a_bank_addr = '0;
            a_bank_payload = '0;
            a_bank_rw = '0;
            a_bank_attr = '0;
            a_bank_amo = 1'b0;
            for (integer e = 0; e < ENGINES; ++e) begin
                if (| e_bank_valid[e]) begin
                    a_bank_amo |= e_bank_amo[e];
                    a_bank_attr |= e_bank_attr[e];
                end
                for (integer b = 0; b < NUM_BANKS; ++b) begin
                    if (e_bank_valid[e][b]) begin
                        a_bank_valid[b] = 1'b1;
                        a_bank_rw[b] = e_bank_rw[e][b];
                        a_bank_addr[b] = e_bank_addr[e][b];
                        a_bank_payload[b] = e_bank_payload[e][b];
                    end
                end
            end
        end
    end

    // Responses. Each block has a response register, which takes the engine's
    // queue head when it is empty or is being emptied. With two contexts, the
    // second entry goes to another block in the same cycle, if the first is
    // taken. A response's queue slot is free again once its block has taken it
    // on.

    wire [NUM_BLOCKS-1:0] a_load;
    wire [NUM_BLOCKS-1:0] a_load2;
    wire [NUM_BLOCKS-1:0] a_done;

    for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_rsp
        reg                                 rsp_valid_r;
        reg [NUM_LANES-1:0]                 rsp_mask_r;
        reg [NUM_LANES-1:0][WORD_WIDTH-1:0] rsp_data_r;
        reg [TAG_WIDTH-1:0]                 rsp_tag_r;

        wire rsp_fire = rsp_valid_r && lsu_mem_if[k].rsp_ready;
        wire rsp_free = ~rsp_valid_r || lsu_mem_if[k].rsp_ready;
        localparam E = ROW ? k : 0;
        wire a_hit    = e_rsp_valid[E][0] && (e_rsp_block[E][0] == BLOCK_WIDTH'(k));

        assign a_load[k] = rsp_free && a_hit;
        assign a_done[k] = rsp_fire;

        if (NUM_CTX > 1) begin : g_pair
            wire a_hit2 = e_rsp_valid[E][1] && (e_rsp_block[E][1] == BLOCK_WIDTH'(k))
                       && (e_rsp_block[E][0] != BLOCK_WIDTH'(k)) && e_rsp_take[E][0];
            assign a_load2[k] = rsp_free && a_hit2;
            always @(posedge clk) begin
                if (reset) begin
                    rsp_valid_r <= 1'b0;
                end else if (rsp_free) begin
                    rsp_valid_r <= a_hit || a_hit2;
                end
                if (rsp_free) begin
                    rsp_mask_r <= a_hit2 ? e_rsp_mask[E][1] : e_rsp_mask[E][0];
                    rsp_data_r <= a_hit2 ? e_rsp_data[E][1] : e_rsp_data[E][0];
                    rsp_tag_r  <= a_hit2 ? e_rsp_tag[E][1]  : e_rsp_tag[E][0];
                end
            end
        end else begin : g_single
            assign a_load2[k] = 1'b0;
            always @(posedge clk) begin
                if (reset) begin
                    rsp_valid_r <= 1'b0;
                end else if (rsp_free) begin
                    rsp_valid_r <= a_hit;
                end
                if (rsp_free) begin
                    rsp_mask_r <= e_rsp_mask[E][0];
                    rsp_data_r <= e_rsp_data[E][0];
                    rsp_tag_r  <= e_rsp_tag[E][0];
                end
            end
        end

        assign lsu_mem_if[k].rsp_valid     = rsp_valid_r;
        assign lsu_mem_if[k].rsp_data.mask = rsp_mask_r;
        assign lsu_mem_if[k].rsp_data.data = rsp_data_r;
        assign lsu_mem_if[k].rsp_data.tag  = rsp_tag_r;
    end

    if (ROW) begin : g_row_rsp
        assign e_rsp_take = a_load;
        `UNUSED_VAR (a_load2)
        for (genvar k = 0; k < NUM_BLOCKS; ++k) begin : g_done
            assign e_rsp_done[k] = DONE_WIDTH'(a_done[k]);
        end
    end else begin : g_shared_rsp
        wire [DONE_WIDTH-1:0] done;
        `POP_COUNT(done, a_done);
        assign e_rsp_done[0] = done;
        assign e_rsp_take[0][0] = (| a_load);
        if (NUM_CTX > 1) begin : g_pair_take
            assign e_rsp_take[0][1] = (| a_load2);
        end else begin : g_single_take
            `UNUSED_VAR (a_load2)
        end
    end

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
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] dma_rd_addr;
    wire [DMA_TAG_WIDTH-1:0]   dma_rd_tag;

    wire dma_wr_valid = DMA_WR_ENABLE && dma_wr_if.req_valid;
    wire dma_rd_valid = DMA_RD_ENABLE && dma_rd_if.req_valid;
    // A pending row read gets first use of the read port, then alternates
    // with LSU loads. A granted load reaches the banks one cycle later.
    wire read_held;
    if (TCU_PORT) begin : g_tcu_hold
        reg read_held_r;
        always @(posedge clk) begin
            if (reset) begin
                read_held_r <= 1'b0;
            end else begin
                read_held_r <= dma_rd_valid && ~read_held_r;
            end
        end
        assign read_held = read_held_r;
    end else begin : g_no_tcu_hold
        assign read_held = 1'b0;
    end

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
    wire dma_hold_wr, dma_hold_rd;
    wire dma_wr_can = dma_slot_r && dma_wr_valid && !dma_hold_wr;
    wire dma_rd_can = dma_slot_r && dma_rd_req_valid && dma_rsp_buf_ready && !dma_hold_rd;
    wire dma_wr_grant;
    wire dma_rd_grant;
    wire dma_wr_fire = dma_wr_can && dma_wr_grant;
    wire dma_rd_fire = dma_rd_can && dma_rd_grant;
    wire [BANK_ADDR_WIDTH-1:0] dma_wr_addr = BANK_ADDR_WIDTH'(dma_wr_if.req_data.addr);
    wire [NUM_BANKS-1:0][BANK_ADDR_WIDTH-1:0] dma_wr_addr_bank;
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_dma_wr_addr
        localparam PART = i * WORD_SIZE / `VX_CFG_MEM_BLOCK_SIZE;
        if (DMA_WR_ENABLE && (DXA_LMEM_PARTS > 1) && (PART > 0)) begin : g_extra
            localparam OFFSET = DXA_LMEM_DONE_W + (PART - 1) * LMEM_DMA_ADDR_WIDTH;
            assign dma_wr_addr_bank[i] = BANK_ADDR_WIDTH'(dma_wr_if.req_data.attr[OFFSET +: LMEM_DMA_ADDR_WIDTH]);
        end else begin : g_first
            assign dma_wr_addr_bank[i] = dma_wr_addr;
        end
    end

    wire [NUM_BANKS-1:0] tcu_store_hit, tcu_dma_hit;
    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_rd_hit
        assign tcu_store_hit[i] = a_bank_valid[i] && a_bank_rw[i] && (a_bank_addr[i] == dma_rd_addr[i]);
        assign tcu_dma_hit[i] = (| dma_wr_if.req_data.byteen[i*WORD_SIZE +: WORD_SIZE])
                              && (dma_wr_addr_bank[i] == dma_rd_addr[i]);
    end
    // Yield the write port after a collision to let a waiting read see the new row.
    wire tcu_conflict = (| tcu_store_hit) || (dma_wr_can && (| tcu_dma_hit));
    wire tcu_store_slot = TCU_PORT && dma_rd_valid && !dma_wr_valid && !amo_stall && !tcu_conflict;
    // After a collision, also hold off loads so the read can retry next cycle.
    wire tcu_load_slot = tcu_store_slot && read_held;
    // Last cycle's grant still owns the port when a new DMA request arrives.
    assign dma_hold_wr = TCU_PORT && (| a_bank_valid);
    assign dma_hold_rd = TCU_PORT && (| (a_bank_valid & ~a_bank_rw));
    assign pass_allow = {ENGINES{pass_en}}
                      | ({ENGINES{tcu_load_slot}} & want_read)
                      | ({ENGINES{tcu_store_slot}} & ~(want_amo | want_read));
    if (TCU_PORT) begin : g_tcu_port
        reg rd_wait;
        always @(posedge clk) begin
            if (reset) begin
                rd_wait <= 1'b0;
            end else begin
                rd_wait <= dma_rd_can && tcu_conflict && !rd_wait;
            end
        end
        assign dma_wr_grant = !(rd_wait && dma_rd_can);
        assign dma_rd_grant = !tcu_conflict || rd_wait;
        `RUNTIME_ASSERT(!rd_wait || !dma_rsp_buf_ready || dma_rd_fire,
            ("%t: *** %s waiting tensor read lost its reserved slot", $time, INSTANCE_ID))
    end else if (DMA_SHARED) begin : g_dma_rr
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
        assign dma_wr_grant = ~(dma_rd_can && rd_first_r);
        assign dma_rd_grant = ~(dma_wr_can && ~rd_first_r);
    end else begin : g_dma_no_rr
        assign dma_wr_grant = 1'b1;
        assign dma_rd_grant = 1'b1;
    end
    wire [NUM_BANKS-1:0][WORD_WIDTH-1:0] per_bank_rdata_a;

    if (DMA_WR_ENABLE) begin : g_dma_wr
        `UNUSED_VAR (dma_wr_if.req_data.attr)
        `UNUSED_VAR (dma_wr_if.req_data.tag)
        `UNUSED_VAR (dma_wr_if.req_data.rw)
        `UNUSED_VAR (dma_wr_if.rsp_ready)
        `RUNTIME_ASSERT(~dma_wr_if.req_valid || dma_wr_if.req_data.rw, ("%t: *** %s DMA row-write port given a read", $time, INSTANCE_ID))
        assign dma_wr_if.req_ready = dma_slot_r && dma_wr_grant && !dma_hold_wr;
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
        `UNUSED_VAR (dma_rd_if.req_data.byteen)
        `UNUSED_VAR (dma_rd_if.req_data.rw)
        `RUNTIME_ASSERT(~dma_rd_if.req_valid || ~dma_rd_if.req_data.rw, ("%t: *** %s DMA row-read port given a write", $time, INSTANCE_ID))

        assign dma_rd_req_valid    = dma_rd_if.req_valid;
        if (DMA_RD_GATHER) begin : g_gather
            for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_bank_addr
                assign dma_rd_addr[i] = BANK_ADDR_WIDTH'(dma_rd_if.req_data.data[i*WORD_WIDTH +: WORD_WIDTH]);
            end
            `UNUSED_VAR (dma_rd_if.req_data.addr)
        end else begin : g_row
            assign dma_rd_addr = {NUM_BANKS{BANK_ADDR_WIDTH'(dma_rd_if.req_data.addr)}};
            `UNUSED_VAR (dma_rd_if.req_data.data)
        end
        assign dma_rd_tag          = dma_rd_if.req_data.tag;
        assign dma_rd_if.req_ready = dma_slot_r && dma_rsp_buf_ready && dma_rd_grant && !dma_hold_rd;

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
        assign dma_rd_addr         = '0;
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

    // A dual-port bank allows one read and one write to distinct addresses.

    for (genvar i = 0; i < NUM_BANKS; ++i) begin : g_data_store
        wire dma_acc = dma_wr_fire || dma_rd_fire;
        `RUNTIME_ASSERT(~(dma_acc && a_bank_valid[i] && !(TCU_PORT && dma_rd_fire && a_bank_rw[i])), ("%t: *** %s bank %0d: DMA access meets a pass", $time, INSTANCE_ID, i))
        VX_lmem_bank #(
            .SIZE          (WORDS_PER_BANK),
            .WORD_SIZE     (WORD_SIZE),
            .DMA_ENABLE    (DMA_WR_ENABLE || DMA_RD_ENABLE),
            .DUAL_PORT     (TCU_PORT),
            .AMO_ENABLE    (AMO_ENABLE),
            .PAYLOAD_WIDTH (PAYLOAD_WIDTH),
            .ATTR_WIDTH    (ATTR_WIDTH)
        ) bank (
            .clk          (clk),
            .reset        (reset),
            .dma_fire     (dma_acc),
            .dma_rd_fire  (dma_rd_fire),
            .dma_rw       (dma_wr_fire),
            .dma_addr     (dma_wr_fire ? dma_wr_addr_bank[i] : dma_rd_addr[i]),
            .dma_rd_addr  (dma_rd_addr[i]),
            .dma_wdata    (dma_wr_if.req_data.data[i*WORD_WIDTH +: WORD_WIDTH]),
            .dma_byteen   (dma_wr_if.req_data.byteen[i*WORD_SIZE +: WORD_SIZE]),
            .a_valid      (a_bank_valid[i]),
            .a_rw         (a_bank_rw[i]),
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
    wire [ENGINES-1:0][NUM_CTX-1:0][NUM_LANES-1:0] perf_rd, perf_wr;
    wire [ENGINES-1:0] perf_pass;
    for (genvar e = 0; e < ENGINES; ++e) begin : g_perf
        assign perf_pass[e] = | e_perf_served[e];
        for (genvar c = 0; c < NUM_CTX; ++c) begin : g_ctx
            assign perf_rd[e][c] = e_perf_store[e][c] ? '0 : e_perf_served[e][c];
            assign perf_wr[e][c] = e_perf_store[e][c] ? e_perf_served[e][c] : '0;
        end
    end
    wire [`CLOG2(ENGINES*NUM_CTX*NUM_LANES+1)-1:0] rd_count, wr_count;
    wire [`CLOG2(ENGINES+1)-1:0] replay_count, pass_count;
    `POP_COUNT(rd_count, perf_rd);
    `POP_COUNT(wr_count, perf_wr);
    `POP_COUNT(replay_count, e_perf_replay);
    `POP_COUNT(pass_count, perf_pass);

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

    // Bank-row sharing: rows each agent got, and the cycles it waited while
    // another agent held the banks. A pass waits on a DMA request; the DMA
    // ports wait on each other's round-robin turn.
    reg [PERF_CTR_BITS-1:0] perf_pass_rows;
    reg [PERF_CTR_BITS-1:0] perf_pass_dma_stalls;
    reg [PERF_CTR_BITS-1:0] perf_dma_wr_rows;
    reg [PERF_CTR_BITS-1:0] perf_dma_wr_stalls;
    reg [PERF_CTR_BITS-1:0] perf_dma_rd_rows;
    reg [PERF_CTR_BITS-1:0] perf_dma_rd_stalls;

    always @(posedge clk) begin
        if (reset) begin
            perf_reads       <= '0;
            perf_writes      <= '0;
            perf_bank_stalls <= '0;
            perf_crsp_stalls <= '0;
            perf_pass_rows       <= '0;
            perf_pass_dma_stalls <= '0;
            perf_dma_wr_rows     <= '0;
            perf_dma_wr_stalls   <= '0;
            perf_dma_rd_rows     <= '0;
            perf_dma_rd_stalls   <= '0;
        end else begin
            perf_reads       <= perf_reads + PERF_CTR_BITS'(rd_count);
            perf_writes      <= perf_writes + PERF_CTR_BITS'(wr_count);
            perf_bank_stalls <= perf_bank_stalls + PERF_CTR_BITS'(replay_count);
            perf_crsp_stalls <= perf_crsp_stalls + PERF_CTR_BITS'(perf_crsp_stalls_per_cycle);
            perf_pass_rows       <= perf_pass_rows + PERF_CTR_BITS'(pass_count);
            perf_pass_dma_stalls <= perf_pass_dma_stalls + PERF_CTR_BITS'((| (e_perf_held & ~pass_allow)) && ~amo_stall);
            perf_dma_wr_rows     <= perf_dma_wr_rows + PERF_CTR_BITS'(dma_wr_fire);
            perf_dma_wr_stalls   <= perf_dma_wr_stalls + PERF_CTR_BITS'(dma_wr_can && ~dma_wr_grant);
            perf_dma_rd_rows     <= perf_dma_rd_rows + PERF_CTR_BITS'(dma_rd_fire);
            perf_dma_rd_stalls   <= perf_dma_rd_stalls + PERF_CTR_BITS'(dma_rd_can && ~dma_rd_grant);
        end
    end

    assign lmem_perf.reads       = perf_reads;
    assign lmem_perf.writes      = perf_writes;
    assign lmem_perf.bank_stalls = perf_bank_stalls;
    assign lmem_perf.crsp_stalls = perf_crsp_stalls;
    assign lmem_perf.pass_rows       = perf_pass_rows;
    assign lmem_perf.pass_dma_stalls = perf_pass_dma_stalls;
    assign lmem_perf.dma_wr_rows     = perf_dma_wr_rows;
    assign lmem_perf.dma_wr_stalls   = perf_dma_wr_stalls;
    assign lmem_perf.dma_rd_rows     = perf_dma_rd_rows;
    assign lmem_perf.dma_rd_stalls   = perf_dma_rd_stalls;
`else
    `UNUSED_VAR ({e_perf_served, e_perf_store, e_perf_replay, e_perf_held})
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
