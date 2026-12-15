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

// The icache port's flush input (VX_dcr_flush) with a launch prefetch: after
// a flush, the first CTA presented to the core starts a read of LINES lines
// from the line of its startup PC, within the PC's 4 KB page so it touches only
// a mapped page. It reads each line as its LINE_SIZE / FILL_SIZE fills, where
// FILL_SIZE is what one icache miss brings in (the line, or the sector of a
// sectored cache), so every byte of the LINES lines gets filled. The reads
// share the flush token's input to the port, whose responses the core side
// already drops (select bit set), so they fill the cache and its TLB and
// return nothing to fetch. This is the program prefetch an NVIDIA
// launch descriptor requests (QMD PROGRAM_PREFETCH_*) and AMD's INST_PREF_SIZE.
//
// The flush re-arms the prefetch and drops the reads not yet sent; a launch
// with no flush before it keeps its warm cache and prefetches nothing. A read
// goes out only while no flush is requested, and the token only once every
// read has returned, so a response is the token's exactly when no read is in
// flight. The token, done and arbitration are VX_dcr_flush's.
module VX_launch_prefetch import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter LINES       = 1,
    parameter LINE_SIZE   = 64,
    parameter FILL_SIZE   = LINE_SIZE, // the icache's miss fill: its line, or its sector
    parameter PAGE_SIZE   = 4096,
    parameter WORD_SIZE   = 4,
    parameter TAG_WIDTH   = 1,  // pre-arb (core-side) tag width
    parameter REQ_OUT_BUF = 0,
    parameter RSP_OUT_BUF = 0
) (
    input wire clk,
    input wire reset,

    VX_dcr_flush_if.slave  dcr_flush_if,
    input fence_op_t       flush_op,
    VX_mem_bus_if.slave    core_bus_if,   // TAG_WIDTH
    VX_mem_bus_if.master   cache_bus_if,  // TAG_WIDTH+1

    // a CTA presented to the core, and its startup address (bytes)
    input wire                              trigger,
    input wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] base
);
    `UNUSED_SPARAM (INSTANCE_ID)
    // the reads are counted and addressed in fills (one read per fill)
    localparam LINE_W     = `CLOG2(LINE_SIZE);
    localparam FILL_W     = `CLOG2(FILL_SIZE);
    localparam WORD_W     = `CLOG2(WORD_SIZE);
    localparam FILLS      = LINES * (LINE_SIZE / FILL_SIZE);
    localparam PAGE_FILLS = PAGE_SIZE / FILL_SIZE;
    localparam PAGE_W     = `CLOG2(PAGE_FILLS);
    localparam FADDR_W    = `VX_CFG_MEM_ADDR_WIDTH - FILL_W;
    localparam CNT_W      = `CLOG2(PAGE_FILLS + 1);
    localparam PEND_W     = `CLOG2(FILLS + 1);

    `STATIC_ASSERT (LINES > 0 && FILLS <= PAGE_FILLS, ("invalid parameter"))
    `STATIC_ASSERT (`IS_POW2(PAGE_FILLS) && `IS_POW2(LINE_SIZE) && `IS_POW2(FILL_SIZE), ("invalid parameter"))
    `STATIC_ASSERT (LINE_SIZE >= FILL_SIZE && FILL_SIZE >= WORD_SIZE, ("invalid parameter"))

    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) flush_bus_if();

    // Prefetch: the fills left to read from the launch address's line ////////

    // the first fill of the launch address's line
    wire [FADDR_W-1:0] base_fill = FADDR_W'(base[`VX_CFG_MEM_ADDR_WIDTH-1:LINE_W]) << (LINE_W - FILL_W);
    `UNUSED_VAR (base[LINE_W-1:0])
    // the fills from base_fill to its page's end
    wire [CNT_W-1:0] page_left = CNT_W'(PAGE_FILLS) - CNT_W'(base_fill[PAGE_W-1:0]);
    wire [CNT_W-1:0] count     = (page_left < CNT_W'(FILLS)) ? page_left : CNT_W'(FILLS);

    reg               armed_r;
    reg [FADDR_W-1:0] fill_r;
    reg [CNT_W-1:0]   left_r;
    reg [PEND_W-1:0]  pending_r;   // reads sent, not yet answered

    wire pf_open = ~dcr_flush_if.req && (pending_r != PEND_W'(FILLS));
    wire pf_fire = (left_r != '0) && pf_open && flush_bus_if.req_ready;
    wire pf_rsp  = flush_bus_if.rsp_valid && (pending_r != '0);

    always @(posedge clk) begin
        if (reset) begin
            armed_r <= 1'b1;
            left_r  <= '0;
        end else if (dcr_flush_if.req) begin
            armed_r <= 1'b1;
            left_r  <= '0;
        end else if (trigger && armed_r) begin
            armed_r <= 1'b0;
            left_r  <= count;
        end else if (pf_fire) begin
            left_r  <= left_r - CNT_W'(1);
        end
    end

    always @(posedge clk) begin
        if (~dcr_flush_if.req && trigger && armed_r) begin
            fill_r <= base_fill;
        end else if (pf_fire) begin
            fill_r <= fill_r + FADDR_W'(1);
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            pending_r <= '0;
        end else begin
            pending_r <= pending_r + PEND_W'(pf_fire) - PEND_W'(pf_rsp);
        end
    end

    wire [`VX_CFG_MEM_ADDR_WIDTH-WORD_W-1:0] pf_addr;
    if (FILL_W > WORD_W) begin : g_word_addr
        assign pf_addr = {fill_r, (FILL_W - WORD_W)'(0)};
    end else begin : g_fill_addr
        assign pf_addr = fill_r;
    end

    // Flush token, as VX_dcr_flush ///////////////////////////////////////////

    reg flush_inflight_r;
    reg flush_done_r;
    wire token_valid = dcr_flush_if.req && !flush_inflight_r && !flush_done_r && (pending_r == '0);
    wire token_fire  = token_valid && flush_bus_if.req_ready;
    wire token_rsp   = flush_bus_if.rsp_valid && (pending_r == '0);
    always @(posedge clk) begin
        if (reset) begin
            flush_inflight_r <= 1'b0;
            flush_done_r     <= 1'b0;
        end else if (!dcr_flush_if.req) begin
            flush_inflight_r <= 1'b0;
            flush_done_r     <= 1'b0;
        end else begin
            if (token_fire) begin
                flush_inflight_r <= 1'b1;
            end else if (token_rsp) begin
                flush_inflight_r <= 1'b0;
            end
            if (token_rsp) begin
                flush_done_r <= 1'b1;
            end
        end
    end

    assign flush_bus_if.req_valid = token_valid || ((left_r != '0) && pf_open);
    assign flush_bus_if.req_data  = '{
        rw:      1'b0,
        addr:    dcr_flush_if.req ? '0 : pf_addr,
        data:    '0,
        byteen:  dcr_flush_if.req ? '0 : '1,
        attr:    dcr_flush_if.req ? MEM_ATTR_WIDTH'(mem_flush_attr(flush_op)) : '0,
        tag:     '0
    };
    `UNUSED_VAR (flush_bus_if.req_data.rw)
    `UNUSED_VAR (flush_bus_if.req_data.data)
    `UNUSED_VAR (flush_bus_if.req_data.tag)
    assign dcr_flush_if.done      = flush_done_r;
    assign flush_bus_if.rsp_ready = 1'b1;

    // 2-to-1 arb: input 0 = core traffic (priority), input 1 = token and reads
    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) arb_in_if[2]();

    VX_mem_bus_connect arb_in_0_connect (
        .bus_in_if  (core_bus_if),
        .bus_out_if (arb_in_if[0])
    );
    VX_mem_bus_connect arb_in_1_connect (
        .bus_in_if  (flush_bus_if),
        .bus_out_if (arb_in_if[1])
    );

    VX_mem_bus_if #(
        .DATA_SIZE (WORD_SIZE),
        .TAG_WIDTH (TAG_WIDTH + 1)
    ) arb_out_if[1]();

    VX_mem_bus_arb #(
        .NUM_INPUTS  (2),
        .NUM_OUTPUTS (1),
        .DATA_SIZE   (WORD_SIZE),
        .TAG_WIDTH   (TAG_WIDTH),
        .TAG_SEL_IDX (0),
        .ARBITER     ("P"),
        .STICKY      (1),
        .REQ_OUT_BUF (REQ_OUT_BUF),
        .RSP_OUT_BUF (RSP_OUT_BUF)
    ) flush_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (arb_in_if),
        .bus_out_if (arb_out_if)
    );

    VX_mem_bus_connect cache_bus_connect (
        .bus_in_if  (arb_out_if[0]),
        .bus_out_if (cache_bus_if)
    );

endmodule
