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
module VX_allocator #(
    parameter SIZE  = 1,
    // 1: for a late release. The next slot comes from the free slots'
    // registers, the slot released this cycle only when no other is free (the
    // release stays off the encoder; same full/empty timing, another slot
    // choice), and full and empty select on the release last.
    parameter FREE_REG = 0,
    parameter ADDRW = `LOG2UP(SIZE)
) (
    input  wire             clk,
    input  wire             reset,

    input  wire             acquire_en,
    output wire [ADDRW-1:0] acquire_addr,

    input  wire             release_en,
    input  wire [ADDRW-1:0] release_addr,

    output wire             empty,
    output wire             full
);
    reg [SIZE-1:0] free_slots, free_slots_n;
    reg [ADDRW-1:0] acquire_addr_r;
    reg empty_r, full_r;
    wire [ADDRW-1:0] enc_index;
    wire enc_valid;

    always @(*) begin
        free_slots_n = free_slots;
        if (release_en) begin
            free_slots_n[release_addr] = 1;
        end
        if (acquire_en) begin
            free_slots_n[acquire_addr_r] = 0;
        end
    end

    // FREE_REG: a free slot other than the one held for the next acquire,
    // else the one released this cycle.
    wire [SIZE-1:0] free_sel = FREE_REG ? (free_slots & ~(SIZE'(1) << acquire_addr_r)) : free_slots_n;

    VX_priority_encoder #(
        .N (SIZE)
    ) free_slots_sel (
        .data_in   (free_sel),
        .index_out (enc_index),
        .valid_out (enc_valid),
        `UNUSED_PIN (onehot_out)
    );

    wire [ADDRW-1:0] free_index = (FREE_REG && ~enc_valid) ? release_addr : enc_index;

    // the next state's full and empty
    wire empty_n, full_n;
    if (FREE_REG != 0) begin : g_release_last
        // reduced with and without the release, which then selects: the same
        // values as free_slots_n's reductions, with release_en one level deep
        wire [SIZE-1:0] acquire_mask = acquire_en ? (SIZE'(1) << acquire_addr_r) : '0;
        wire [SIZE-1:0] kept_slots   = free_slots & ~acquire_mask;
        wire [SIZE-1:0] freed_slots  = (free_slots | (SIZE'(1) << release_addr)) & ~acquire_mask;
        assign empty_n = release_en ? (& freed_slots) : (& kept_slots);
        assign full_n  = release_en ? ~(| freed_slots) : ~(| kept_slots);
    end else begin : g_release_first
        assign empty_n = (& free_slots_n);
        assign full_n  = ~enc_valid;
    end

    always @(posedge clk) begin
        if (reset) begin
            acquire_addr_r <= ADDRW'(1'b0);
            free_slots     <= {SIZE{1'b1}};
            empty_r        <= 1'b1;
            full_r         <= 1'b0;
        end else begin
            if (release_en) begin
                `ASSERT(0 == free_slots[release_addr], ("releasing invalid addr %d", release_addr));
            end
            if (acquire_en) begin
                `ASSERT(~full_r, ("allocator is full"));
            end

            if (acquire_en || (release_en && full_r)) begin
                acquire_addr_r <= free_index;
            end

            free_slots <= free_slots_n;
            empty_r    <= empty_n;
            full_r     <= full_n;
        end
    end

    assign acquire_addr = acquire_addr_r;
    assign empty        = empty_r;
    assign full         = full_r;

endmodule
`TRACING_ON
