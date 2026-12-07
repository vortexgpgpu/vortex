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

// Modelled by: sim/simx/mem/icache_prefetch.cpp

`include "VX_define.vh"

// Next-line prefetch for the instruction cache, on its memory side.
// A read miss prefetches the next DEGREE lines of its 4 KB page into a buffer
// of 2 x DEGREE lines; a later miss on a buffered line is answered from the
// buffer and moves the stream on to DEGREE lines past it. Every other miss
// passes from cache_bus_if to mem_bus_if, and the prefetches share
// mem_bus_if in the cycles no miss takes it: mem_bus_if's tag has one more
// value bit than the cache's, set on a prefetch, with its buffer entry below.

module VX_icache_prefetch import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter LINE_SIZE  = 64,
    parameter DEGREE     = 2,
    parameter PAGE_SIZE  = 4096
) (
    input wire clk,
    input wire reset,

    // the cache flushes: drop the buffered lines
    input wire flush,

    VX_mem_bus_if.slave  cache_bus_if,
    VX_mem_bus_if.master mem_bus_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam SIZE       = 2 * DEGREE;
    localparam IDX_W      = `LOG2UP(SIZE);
    localparam ADDR_W     = cache_bus_if.ADDR_WIDTH;
    localparam TAG_W      = cache_bus_if.TAG_WIDTH;
    localparam VALUE_W    = TAG_W - UUID_WIDTH;
    localparam DATAW      = LINE_SIZE * 8;
    localparam PAGE_LINES = PAGE_SIZE / LINE_SIZE;
    localparam PAGE_W     = `CLOG2(PAGE_LINES);

    `STATIC_ASSERT (DEGREE > 0 && DEGREE < PAGE_LINES, ("invalid parameter"))
    `STATIC_ASSERT (`IS_POW2(PAGE_LINES), ("invalid parameter"))
    `STATIC_ASSERT (mem_bus_if.TAG_WIDTH == TAG_W + 1, ("invalid parameter"))
    `STATIC_ASSERT (VALUE_W >= IDX_W, ("invalid parameter"))
    `STATIC_ASSERT (cache_bus_if.DATA_SIZE == LINE_SIZE, ("invalid parameter"))

    reg [SIZE-1:0]             valid_r, ready_r, pend_r, drop_r;
    reg [SIZE-1:0][ADDR_W-1:0] line_r;
    reg [SIZE-1:0][TAG_W-1:0]  tag_r;

    reg                gen_valid_r;
    reg                pf_valid_r;
    reg [ADDR_W-1:0]   pf_line_r;
    reg [IDX_W-1:0]    pf_idx_r;
    reg [ADDR_W-1:0]   gen_next_r;
    reg [PAGE_W-1:0]   gen_last_r;
    reg [IDX_W-1:0]    alloc_ptr_r;
    reg                rsp_valid_r;
    reg [IDX_W-1:0]    rsp_idx_r;

    // a miss on a line the buffer holds and no miss waits for

    wire [ADDR_W-1:0] req_line = cache_bus_if.req_data.addr;
    wire req_read = ~cache_bus_if.req_data.rw;

    wire [SIZE-1:0] hit_mask;
    for (genvar i = 0; i < SIZE; ++i) begin : g_hit_mask
        assign hit_mask[i] = valid_r[i] && ~drop_r[i] && ~pend_r[i] && (line_r[i] == req_line);
    end

    wire [IDX_W-1:0] hit_idx;
    wire hit_any;
    VX_priority_encoder #(
        .N (SIZE)
    ) hit_sel (
        .data_in    (hit_mask),
        `UNUSED_PIN (onehot_out),
        .index_out  (hit_idx),
        .valid_out  (hit_any)
    );

    wire req_hit  = req_read && hit_any;
    wire hit_fire = cache_bus_if.req_valid && req_hit;
    wire req_fire = cache_bus_if.req_valid && cache_bus_if.req_ready;
    wire restart  = req_fire && req_read;

    wire miss_out = cache_bus_if.req_valid && ~req_hit;
    assign cache_bus_if.req_ready = req_hit || mem_bus_if.req_ready;

    // the stream's next line, unless the buffer has it or a waiting miss
    // fetches it

    wire [SIZE-1:0] dup_mask, free_mask;
    for (genvar i = 0; i < SIZE; ++i) begin : g_dup_mask
        assign dup_mask[i]  = valid_r[i] && ~drop_r[i] && (line_r[i] == gen_next_r);
        assign free_mask[i] = ~valid_r[i];
    end
    wire dup = (| dup_mask) || (cache_bus_if.req_valid && req_read && (req_line == gen_next_r));

    wire [IDX_W-1:0] free_idx;
    wire free_any;
    VX_priority_encoder #(
        .N (SIZE)
    ) free_sel (
        .data_in    (free_mask),
        `UNUSED_PIN (onehot_out),
        .index_out  (free_idx),
        .valid_out  (free_any)
    );

    // with no free entry, the oldest allocation, once its line has arrived
    // and no miss waits for it
    wire ptr_ok = ready_r[alloc_ptr_r] && ~pend_r[alloc_ptr_r]
               && ~(hit_fire && (hit_idx == alloc_ptr_r));
    wire [IDX_W-1:0] victim = free_any ? free_idx : alloc_ptr_r;
    wire victim_ok = free_any || ptr_ok;

    // a staged prefetch holds its entry until the memory takes it, in a
    // cycle no miss goes out
    wire pf_fire  = pf_valid_r && ~miss_out && mem_bus_if.req_ready;
    wire pf_stage = gen_valid_r && ~dup && victim_ok && (~pf_valid_r || pf_fire);
    wire advance  = gen_valid_r && (dup || pf_stage);

    assign mem_bus_if.req_valid = miss_out || pf_valid_r;
    assign mem_bus_if.req_data.rw        = miss_out && cache_bus_if.req_data.rw;
    assign mem_bus_if.req_data.addr      = miss_out ? cache_bus_if.req_data.addr : pf_line_r;
    assign mem_bus_if.req_data.data      = cache_bus_if.req_data.data;
    assign mem_bus_if.req_data.byteen    = miss_out ? cache_bus_if.req_data.byteen : '1;
    assign mem_bus_if.req_data.attr      = miss_out ? cache_bus_if.req_data.attr : '0;
    assign mem_bus_if.req_data.tag.uuid  = miss_out ? cache_bus_if.req_data.tag.uuid : '0;
    assign mem_bus_if.req_data.tag.value = miss_out ? {1'b0, cache_bus_if.req_data.tag.value}
                                                    : {1'b1, VALUE_W'(pf_idx_r)};

    // the memory's response: a prefetched line, or a miss's on to the cache

    wire rsp_is_pf = mem_bus_if.rsp_data.tag.value[VALUE_W];
    wire [IDX_W-1:0] fill_idx = mem_bus_if.rsp_data.tag.value[IDX_W-1:0];
    wire fill_fire = mem_bus_if.rsp_valid && rsp_is_pf;

    // the next response: a ready line a miss waits for; it goes ahead of the
    // memory's responses

    wire rsp_fire = rsp_valid_r && cache_bus_if.rsp_ready;

    wire [SIZE-1:0] srv_mask;
    for (genvar i = 0; i < SIZE; ++i) begin : g_srv_mask
        assign srv_mask[i] = valid_r[i] && ready_r[i] && pend_r[i]
                          && ~(rsp_valid_r && (rsp_idx_r == IDX_W'(i)));
    end

    wire [IDX_W-1:0] srv_idx;
    wire srv_any;
    VX_priority_encoder #(
        .N (SIZE)
    ) srv_sel (
        .data_in    (srv_mask),
        `UNUSED_PIN (onehot_out),
        .index_out  (srv_idx),
        .valid_out  (srv_any)
    );

    wire [DATAW-1:0] buf_rdata;

    VX_dp_ram #(
        .DATAW   (DATAW),
        .SIZE    (SIZE),
        .OUT_REG (0),
        .LUTRAM  (1)
    ) data_store (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (fill_fire),
        .wren  (1'b1),
        .waddr (fill_idx),
        .wdata (mem_bus_if.rsp_data.data),
        .raddr (rsp_idx_r),
        .rdata (buf_rdata)
    );

    assign cache_bus_if.rsp_valid = rsp_valid_r || (mem_bus_if.rsp_valid && ~rsp_is_pf);
    assign cache_bus_if.rsp_data.data = rsp_valid_r ? buf_rdata : mem_bus_if.rsp_data.data;
    assign cache_bus_if.rsp_data.tag  = rsp_valid_r ? tag_r[rsp_idx_r]
                                      : {mem_bus_if.rsp_data.tag.uuid, mem_bus_if.rsp_data.tag.value[VALUE_W-1:0]};
    assign mem_bus_if.rsp_ready = rsp_is_pf || (cache_bus_if.rsp_ready && ~rsp_valid_r);

    // state

    wire [PAGE_W-1:0] req_page_idx = req_line[PAGE_W-1:0];
    wire [PAGE_W:0]   req_last_sum = {1'b0, req_page_idx} + (PAGE_W+1)'(DEGREE);
    wire [PAGE_W-1:0] req_last = req_last_sum[PAGE_W] ? {PAGE_W{1'b1}} : req_last_sum[PAGE_W-1:0];

    always @(posedge clk) begin
        if (reset) begin
            valid_r     <= '0;
            ready_r     <= '0;
            pend_r      <= '0;
            drop_r      <= '0;
            gen_valid_r <= 1'b0;
            pf_valid_r  <= 1'b0;
            alloc_ptr_r <= '0;
            rsp_valid_r <= 1'b0;
        end else begin
            for (integer i = 0; i < SIZE; ++i) begin
                if (rsp_fire && (rsp_idx_r == IDX_W'(i))) begin
                    valid_r[i] <= 1'b0;
                    ready_r[i] <= 1'b0;
                    pend_r[i]  <= 1'b0;
                end
                if (fill_fire && (fill_idx == IDX_W'(i))) begin
                    if (drop_r[i] || (flush && ~pend_r[i])) begin
                        valid_r[i] <= 1'b0;
                        drop_r[i]  <= 1'b0;
                    end else begin
                        ready_r[i] <= 1'b1;
                    end
                end
                if (hit_fire && (hit_idx == IDX_W'(i))) begin
                    pend_r[i] <= 1'b1;
                end
                if (pf_stage && (victim == IDX_W'(i))) begin
                    valid_r[i] <= 1'b1;
                    ready_r[i] <= 1'b0;
                    pend_r[i]  <= 1'b0;
                    drop_r[i]  <= flush;
                end
                if (flush && valid_r[i] && ~pend_r[i] && ~(fill_fire && (fill_idx == IDX_W'(i)))) begin
                    if (ready_r[i]) begin
                        valid_r[i] <= 1'b0;
                        ready_r[i] <= 1'b0;
                    end else begin
                        drop_r[i] <= 1'b1;
                    end
                end
            end

            if (flush) begin
                gen_valid_r <= 1'b0;
            end else if (restart) begin
                gen_valid_r <= (req_page_idx != {PAGE_W{1'b1}});
            end else if (advance) begin
                gen_valid_r <= (gen_next_r[PAGE_W-1:0] != gen_last_r);
            end

            if (pf_stage) begin
                pf_valid_r  <= 1'b1;
                alloc_ptr_r <= (alloc_ptr_r == IDX_W'(SIZE-1)) ? '0 : (alloc_ptr_r + IDX_W'(1));
            end else if (pf_fire) begin
                pf_valid_r  <= 1'b0;
            end

            if (srv_any && (~rsp_valid_r || rsp_fire)) begin
                rsp_valid_r <= 1'b1;
            end else if (rsp_fire) begin
                rsp_valid_r <= 1'b0;
            end
        end

        for (integer i = 0; i < SIZE; ++i) begin
            if (hit_fire && (hit_idx == IDX_W'(i))) begin
                tag_r[i] <= cache_bus_if.req_data.tag;
            end
            if (pf_stage && (victim == IDX_W'(i))) begin
                line_r[i] <= gen_next_r;
            end
        end

        if (pf_stage) begin
            pf_line_r <= gen_next_r;
            pf_idx_r  <= victim;
        end

        if (restart) begin
            gen_next_r <= req_line + ADDR_W'(1);
            gen_last_r <= req_last;
        end else if (advance) begin
            gen_next_r <= gen_next_r + ADDR_W'(1);
        end

        if (srv_any && (~rsp_valid_r || rsp_fire)) begin
            rsp_idx_r <= srv_idx;
        end
    end

`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (pf_fire) begin
            `TRACE(3, ("%t: %s prefetch: addr=0x%0h, entry=%0d\n", $time, INSTANCE_ID, `TO_FULL_ADDR(pf_line_r), pf_idx_r))
        end
        if (hit_fire) begin
            `TRACE(3, ("%t: %s hit: addr=0x%0h, entry=%0d\n", $time, INSTANCE_ID, `TO_FULL_ADDR(req_line), hit_idx))
        end
    end
`endif

endmodule
