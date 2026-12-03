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

// A fetch slice's next-line instruction prefetcher: a stream window of the
// LINES lines after the last demand fetch, within that fetch's 4 KB page. A
// demand fetch inside the window moves it on; one outside restarts it. At most
// LINES prefetches are in flight. The window is updated a cycle after the
// demand fetch, from registers only.
module VX_fetch_prefetch import VX_gpu_pkg::*; #(
    parameter LINES      = 2,
    parameter ADDR_WIDTH = ICACHE_ADDR_WIDTH,
    parameter WORD_SIZE  = ICACHE_WORD_SIZE,
    parameter LINE_SIZE  = ICACHE_LINE_SIZE
) (
    input  wire                  clk,
    input  wire                  reset,

    // a demand fetch sent, and its word address
    input  wire                  dmd_fire,
    input  wire [ADDR_WIDTH-1:0] dmd_addr,

    // the prefetch request
    output wire                  pf_valid,
    output wire [ADDR_WIDTH-1:0] pf_addr,
    input  wire                  pf_ready,

    // a prefetch response consumed
    input  wire                  pf_rsp
);
    localparam WORD_BITS  = `CLOG2(LINE_SIZE / WORD_SIZE);
    localparam LINE_W     = ADDR_WIDTH - WORD_BITS;
    localparam PAGE_BITS  = `CLOG2(4096 / LINE_SIZE);
    localparam PEND_W     = `CLOG2(LINES + 1);

    `STATIC_ASSERT ((LINES > 0) && (LINES < (1 << PAGE_BITS)), ("invalid parameter: LINES"))

    // the demand fetch's line, its window's first line and its end (exclusive)
    wire [LINE_W-1:0] req_line  = dmd_addr[ADDR_WIDTH-1:WORD_BITS];
    if (WORD_BITS != 0) begin : g_word_unused
        `UNUSED_VAR (dmd_addr[WORD_BITS-1:0])
    end
    wire [LINE_W-1:0] req_page  = {req_line[LINE_W-1:PAGE_BITS], PAGE_BITS'(0)};
    wire              req_cross = ({1'b0, req_line[PAGE_BITS-1:0]} + (PAGE_BITS+1)'(LINES + 1)) > (PAGE_BITS+1)'(1 << PAGE_BITS);

    reg               dmd_valid_r;
    reg [LINE_W-1:0]  dmd_line_r, dmd_next_r, dmd_end_r;

    reg [LINE_W-1:0]  next_r, end_r;
    reg [PEND_W-1:0]  pend_r;
    reg               avail_r;

    wire pf_fire = pf_valid && pf_ready;

    wire [LINE_W-1:0] next_inc = pf_fire ? (next_r + LINE_W'(1)) : next_r;

    // a demand line inside [next - LINES - 1, end) keeps the stream
    wire in_window = (dmd_line_r < end_r) && (dmd_end_r >= next_r);

    reg [LINE_W-1:0] next_n, end_n;
    always @(*) begin
        next_n = next_inc;
        end_n  = end_r;
        if (dmd_valid_r) begin
            if (in_window) begin
                if (next_r < dmd_next_r) begin
                    next_n = dmd_next_r;
                end
                if (end_r < dmd_end_r) begin
                    end_n = dmd_end_r;
                end
            end else begin
                next_n = dmd_next_r;
                end_n  = dmd_end_r;
            end
        end
    end

    wire [PEND_W-1:0] pend_n = pend_r + PEND_W'(pf_fire) - PEND_W'(pf_rsp);

    always @(posedge clk) begin
        if (reset) begin
            dmd_valid_r <= 1'b0;
            next_r      <= '0;
            end_r       <= '0;
            pend_r      <= '0;
            avail_r     <= 1'b0;
        end else begin
            dmd_valid_r <= dmd_fire;
            next_r      <= next_n;
            end_r       <= end_n;
            pend_r      <= pend_n;
            avail_r     <= (next_n != end_n) && (pend_n != PEND_W'(LINES));
        end
        if (dmd_fire) begin
            dmd_line_r <= req_line;
            dmd_next_r   <= req_line + LINE_W'(1);
            dmd_end_r    <= req_cross ? (req_page + LINE_W'(1 << PAGE_BITS)) : (req_line + LINE_W'(LINES + 1));
        end
    end

    assign pf_valid = avail_r;
    if (WORD_BITS != 0) begin : g_pf_addr
        assign pf_addr = {next_r, WORD_BITS'(0)};
    end else begin : g_pf_addr_line
        assign pf_addr = next_r;
    end

endmodule
