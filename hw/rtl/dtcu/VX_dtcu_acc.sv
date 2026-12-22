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

// DTCU accumulator.
//
// Two halves (ping-pong), each a separate set of NUM_BANKS single-port banks:
// the array computes into one half while the other half is stored and then
// preloaded with C for the next output tile.
//
// A bank is fully used by the array: per 16-cycle group it serves 8 reads and
// 8 writes. Reads come at fixed cycles and have priority. A result leaves the
// FEDP pipeline while the bank is reading the next group, so writes wait in a
// small per-bank queue and drain in the cycles the bank does not read (at most
// 7 entries wait; the queue holds 8).
//
// Two line ports serve the output path: the store reads one half through the
// line read port while the C preload of the next output tile writes the other
// half through the line write port. Neither may touch a half the array is
// reading, and the two never address the same half in the same cycle; a queued
// array write simply waits behind them.

module VX_dtcu_acc #(
    parameter NUM_BANKS = 4,
    parameter DEPTH     = 128, // words per bank
    parameter WQ_DEPTH  = 8,
    parameter ADDRW     = `CLOG2(DEPTH)
) (
    input wire clk,
    input wire reset,

    // array read: data valid one cycle later
    input wire [NUM_BANKS-1:0]            cmp_rd_en,
    input wire                            cmp_rd_half,
    input wire [NUM_BANKS-1:0][ADDRW-1:0] cmp_rd_addr,
    output wire [NUM_BANKS-1:0][31:0]     cmp_rd_data,

    // array write: queued
    input wire [NUM_BANKS-1:0]            cmp_wr_en,
    input wire                            cmp_wr_half,
    input wire [NUM_BANKS-1:0][ADDRW-1:0] cmp_wr_addr,
    input wire [NUM_BANKS-1:0][31:0]      cmp_wr_data,

    // line read port (store): data valid one cycle later
    input wire [NUM_BANKS-1:0]            lrd_en,
    input wire                            lrd_half,
    input wire [NUM_BANKS-1:0][ADDRW-1:0] lrd_addr,
    output wire [NUM_BANKS-1:0][31:0]     lrd_data,

    // line write port (C preload)
    input wire [NUM_BANKS-1:0]            lwr_en,
    input wire                            lwr_half,
    input wire [NUM_BANKS-1:0][ADDRW-1:0] lwr_addr,
    input wire [NUM_BANKS-1:0][31:0]      lwr_data,

    // array writes still queued, per half
    output wire [1:0]                     wr_pending
);
    localparam WQ_DATAW = 1 + ADDRW + 32;
    localparam CNTW     = `CLOG2(NUM_BANKS * WQ_DEPTH + 1);
    localparam BCNTW    = `CLOG2(NUM_BANKS + 1);

    wire [1:0][NUM_BANKS-1:0][31:0] ram_rdata; // [half][bank]

    wire [NUM_BANKS-1:0] wq_pop;
    wire [NUM_BANKS-1:0] wq_pop_half;

    for (genvar b = 0; b < NUM_BANKS; ++b) begin : g_bank

        wire             wq_empty, wq_full;
        wire             wq_half;
        wire [ADDRW-1:0] wq_addr;
        wire [31:0]      wq_data;

        // which half does each requester want this cycle
        wire [1:0] cmp_rd_sel  = {2{cmp_rd_en[b]}} & {cmp_rd_half, ~cmp_rd_half};
        wire [1:0] lrd_sel     = {2{lrd_en[b]}}    & {lrd_half,    ~lrd_half};
        wire [1:0] lwr_sel     = {2{lwr_en[b]}}    & {lwr_half,    ~lwr_half};
        wire [1:0] wq_sel      = {2{~wq_empty}}    & {wq_half,     ~wq_half};
        wire [1:0] wq_grant    = wq_sel & ~cmp_rd_sel & ~lrd_sel & ~lwr_sel;

        assign wq_pop[b]      = (| wq_grant);
        assign wq_pop_half[b] = wq_half;

        `RUNTIME_ASSERT (~(cmp_wr_en[b] && wq_full), ("%t: accumulator bank %0d: write queue overflow", $time, b))
        `RUNTIME_ASSERT (~(| (cmp_rd_sel & (lrd_sel | lwr_sel))), ("%t: accumulator bank %0d: array read and line access on the same half", $time, b))
        `RUNTIME_ASSERT (~(| (lrd_sel & lwr_sel)), ("%t: accumulator bank %0d: line read and line write on the same half", $time, b))

        VX_fifo_queue #(
            .DATAW  (WQ_DATAW),
            .DEPTH  (WQ_DEPTH),
            .LUTRAM (1)
        ) write_queue (
            .clk      (clk),
            .reset    (reset),
            .push     (cmp_wr_en[b]),
            .pop      (wq_pop[b]),
            .data_in  ({cmp_wr_half, cmp_wr_addr[b], cmp_wr_data[b]}),
            .data_out ({wq_half, wq_addr, wq_data}),
            .empty    (wq_empty),
            .full     (wq_full),
            `UNUSED_PIN (alm_empty),
            `UNUSED_PIN (alm_full),
            `UNUSED_PIN (size)
        );

        for (genvar h = 0; h < 2; ++h) begin : g_half
            wire do_cmp_rd  = cmp_rd_sel[h];
            wire do_lrd     = lrd_sel[h];
            wire do_lwr     = lwr_sel[h];
            wire do_wq      = wq_grant[h];

            wire ram_read   = do_cmp_rd || do_lrd;
            wire ram_write  = do_lwr || do_wq;

            wire [ADDRW-1:0] ram_addr = do_cmp_rd ? cmp_rd_addr[b] :
                                        do_lrd    ? lrd_addr[b] :
                                        do_lwr    ? lwr_addr[b] :
                                                    wq_addr;

            wire [31:0] ram_wdata = do_lwr ? lwr_data[b] : wq_data;

            VX_sp_ram #(
                .DATAW    (32),
                .SIZE     (DEPTH),
                .OUT_REG  (1),
                .RDW_MODE ("R")
            ) bank_ram (
                .clk   (clk),
                .reset (reset),
                .read  (ram_read),
                .write (ram_write),
                .wren  (1'b1),
                .addr  (ram_addr),
                .wdata (ram_wdata),
                .rdata (ram_rdata[h][b])
            );
        end
    end

    // read data belongs to the half selected one cycle earlier
    reg cmp_rd_half_r, lrd_half_r;
    always @(posedge clk) begin
        cmp_rd_half_r <= cmp_rd_half;
        lrd_half_r    <= lrd_half;
    end

    assign cmp_rd_data = ram_rdata[cmp_rd_half_r];
    assign lrd_data    = ram_rdata[lrd_half_r];

    // queued array writes per half
    reg [1:0][CNTW-1:0] pending_r;

    for (genvar h = 0; h < 2; ++h) begin : g_pending
        wire [NUM_BANKS-1:0] push_h = cmp_wr_en & {NUM_BANKS{cmp_wr_half == 1'(h)}};
        wire [NUM_BANKS-1:0] pop_h  = wq_pop & ~(wq_pop_half ^ {NUM_BANKS{1'(h)}});
        wire [BCNTW-1:0] push_cnt, pop_cnt;
        `POP_COUNT(push_cnt, push_h);
        `POP_COUNT(pop_cnt, pop_h);
        always @(posedge clk) begin
            if (reset) begin
                pending_r[h] <= '0;
            end else begin
                pending_r[h] <= pending_r[h] + CNTW'(push_cnt) - CNTW'(pop_cnt);
            end
        end
        assign wr_pending[h] = (pending_r[h] != 0);
    end

endmodule
