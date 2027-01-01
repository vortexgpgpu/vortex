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

// The DXA worker row buffer at a small shape, with flat ports for main.cpp:
// 8-byte rows, 4-bit row addresses, {last, bar} completion bits, and a 3-bit
// meta whose low 2 bits (the core) must match for a beat to join.
module VX_dxa_row_buf_top #(
    parameter DEPTH = 2,
    parameter HOLD  = 4
) (
    input  wire        clk,
    input  wire        reset,

    input  wire        in_valid,
    output wire        in_ready,
    input  wire [3:0]  in_addr,
    input  wire [63:0] in_data,
    input  wire [7:0]  in_byteen,
    input  wire [1:0]  in_done,
    input  wire [2:0]  in_meta,
    input  wire        in_row_end,

    output wire        out_valid,
    output wire        out_head,
    input  wire        out_ready,
    output wire [3:0]  out_addr,
    output wire [63:0] out_data,
    output wire [7:0]  out_byteen,
    output wire [1:0]  out_done,
    output wire [2:0]  out_meta
);
    // The address goes in as a base and an offset that change every cycle,
    // so the buffer's carry-free merge compare meets every carry pattern.
    reg [3:0] off_r;
    always @(posedge clk) begin
        off_r <= reset ? 4'd0 : (off_r + 4'd7);
    end

    VX_dxa_row_buf #(
        .WORD_SIZE   (8),
        .ADDR_WIDTH  (4),
        .DONE_WIDTH  (2),
        .META_WIDTH  (3),
        .MATCH_WIDTH (2),
        .DEPTH       (DEPTH),
        .HOLD        (HOLD)
    ) row_buf (
        .clk        (clk),
        .reset      (reset),
        .valid_in   (in_valid),
        .ready_in   (in_ready),
        .addr_in    (in_addr - off_r),
        .addr_add_in(off_r),
        .data_in    (in_data),
        .byteen_in  (in_byteen),
        .done_in    (in_done),
        .meta_in    (in_meta),
        .row_end_in (in_row_end),
        .valid_out  (out_valid),
        .head_out   (out_head),
        .ready_out  (out_ready),
        .addr_out   (out_addr),
        .data_out   (out_data),
        .byteen_out (out_byteen),
        .done_out   (out_done),
        .meta_out   (out_meta)
    );
endmodule
