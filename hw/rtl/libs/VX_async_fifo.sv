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

// FIFO between two clock domains. Pointers cross as Gray codes through
// VX_cdc_sync; each side sees the other's pointer a few cycles late, so full
// and wr_space err on the safe side. The read side is first-word fall-through:
// data_out is valid whenever empty is low, and pop consumes it.
`TRACING_OFF
module VX_async_fifo #(
    parameter DATAW  = 1,
    parameter DEPTH  = 16,
    parameter STAGES = 2,
    parameter SIZEW  = `CLOG2(DEPTH) + 1
) (
    input  wire             wclk,
    input  wire             wreset,
    input  wire             push,
    input  wire [DATAW-1:0] data_in,
    output wire             full,
    output wire [SIZEW-1:0] wr_space,

    input  wire             rclk,
    input  wire             rreset,
    input  wire             pop,
    output wire [DATAW-1:0] data_out,
    output wire             empty
);
    `STATIC_ASSERT(`IS_POW2(DEPTH) && DEPTH >= 4, ("invalid parameter: DEPTH=%0d", DEPTH))

    localparam ADDRW = `CLOG2(DEPTH);
    localparam PTRW  = ADDRW + 1;

    function automatic logic [PTRW-1:0] bin2gray(input logic [PTRW-1:0] b);
        return b ^ (b >> 1);
    endfunction

    function automatic logic [PTRW-1:0] gray2bin(input logic [PTRW-1:0] g);
        logic [PTRW-1:0] b;
        for (integer i = PTRW-1; i >= 0; --i) begin
            b[i] = (i == PTRW-1) ? g[i] : (b[i+1] ^ g[i]);
        end
        return b;
    endfunction

    // ---- write domain ----

    reg  [PTRW-1:0] wptr_r;
    reg  [PTRW-1:0] wptr_gray_r;
    wire [PTRW-1:0] rptr_gray_w;

    reg  [PTRW-1:0] rptr_bin_w_r;

    always @(posedge wclk) begin
        rptr_bin_w_r <= gray2bin(rptr_gray_w);
    end

    wire [PTRW-1:0] wr_count = wptr_r - rptr_bin_w_r;
    wire wr_full = (wr_count == PTRW'(DEPTH));
    wire do_push = push && !wr_full;

    always @(posedge wclk) begin
        if (wreset) begin
            wptr_r      <= '0;
            wptr_gray_r <= '0;
        end else if (do_push) begin
            wptr_r      <= wptr_r + PTRW'(1);
            wptr_gray_r <= bin2gray(wptr_r + PTRW'(1));
        end
    end

    assign full     = wr_full;
    assign wr_space = SIZEW'(PTRW'(DEPTH) - wr_count);

    // ---- read domain ----

    reg  [PTRW-1:0] rptr_r;
    reg  [PTRW-1:0] rptr_gray_r;
    reg             out_valid_r;
    wire [PTRW-1:0] wptr_gray_r2;

    reg  [PTRW-1:0] wptr_bin_r_r;

    always @(posedge rclk) begin
        wptr_bin_r_r <= gray2bin(wptr_gray_r2);
    end

    wire [PTRW-1:0] rd_count = wptr_bin_r_r - rptr_r;
    wire do_read = (rd_count != '0) && (!out_valid_r || pop);

    always @(posedge rclk) begin
        if (rreset) begin
            rptr_r      <= '0;
            rptr_gray_r <= '0;
            out_valid_r <= 1'b0;
        end else begin
            if (do_read) begin
                rptr_r      <= rptr_r + PTRW'(1);
                rptr_gray_r <= bin2gray(rptr_r + PTRW'(1));
                out_valid_r <= 1'b1;
            end else if (pop) begin
                out_valid_r <= 1'b0;
            end
        end
    end

    assign empty = !out_valid_r;

    // ---- crossings and storage ----

    VX_cdc_sync #(
        .DATAW  (PTRW),
        .STAGES (STAGES)
    ) rptr_sync (
        .clk      (wclk),
        .reset    (wreset),
        .data_in  (rptr_gray_r),
        .data_out (rptr_gray_w)
    );

    VX_cdc_sync #(
        .DATAW  (PTRW),
        .STAGES (STAGES)
    ) wptr_sync (
        .clk      (rclk),
        .reset    (rreset),
        .data_in  (wptr_gray_r),
        .data_out (wptr_gray_r2)
    );

    VX_async_ram #(
        .DATAW (DATAW),
        .SIZE  (DEPTH)
    ) async_ram (
        .wclk  (wclk),
        .write (do_push),
        .waddr (wptr_r[ADDRW-1:0]),
        .wdata (data_in),
        .rclk  (rclk),
        .read  (do_read),
        .raddr (rptr_r[ADDRW-1:0]),
        .rdata (data_out)
    );

endmodule
`TRACING_ON
