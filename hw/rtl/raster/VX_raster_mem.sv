//!/bin/bash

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

`include "VX_raster_define.vh"

// Rasterizer Memory Unit
// Functionality:
//  1. Send memory request to fetch tile header.
//  2. Send memory request to fetch all primitives overlapping the tile.
//  3. Return the primitives with associated tile, in the order their pids were
//     requested (the bin's API order).
//
// Primitive order: the pid and record fetches go through VX_mem_scheduler and
// the rcache, so a record that hits can complete before an earlier one that
// missed. Each pid request takes a sequence number (seq, CLOG2(QUEUE_SIZE)
// bits) carried in the request tag through the pid fetch, the record address
// multiply and the record (PDATA) fetch; the record is written into slot seq of
// an 8-entry reorder buffer (buf_out, QUEUE_SIZE entries) and the output reads
// the slot at the head, which advances only when that record is present.
// pending_reads reserves a slot per pid in flight (at most QUEUE_SIZE-1, from
// the pid request to the output handshake), so the sequence numbers in flight
// never span more than QUEUE_SIZE slots and a returning record always finds its
// slot free. -DVX_DBG_RASTER_OOO restores the arrival-order elastic FIFO: the
// known-bad control, in which the oldest pending record is held OOO_HOLD_CYCLES
// while later arrivals pass it.

module VX_raster_mem import VX_gpu_pkg::*; import VX_raster_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_INSTANCES = 1,
    parameter TILE_LOGSIZE  = 5,
    parameter QUEUE_SIZE    = 8
) (
    input wire clk,
    input wire reset,

    input wire [`LOG2UP(NUM_INSTANCES)-1:0] instance_idx,

    // Device configurations
    raster_dcrs_t                       dcrs,

    // Memory interface
    VX_mem_bus_if.master                cache_bus_if [RCACHE_NUM_REQS],

    // Inputs
    input wire                          start,
    output wire                         busy,

    // Outputs
    output wire                         valid_out,
    output wire [`VX_RASTER_PID_BITS-1:0] pid_out,
    output wire [`VX_RASTER_DIM_BITS-1:0] xloc_out,
    output wire [`VX_RASTER_DIM_BITS-1:0] yloc_out,
    output wire [2:0][2:0][`RASTER_DATA_BITS-1:0] edges_out,
    // The primitive's scissor rectangle, intersected with the draw's.
    output raster_rect_t                scissor_out,
`ifdef VX_CFG_RASTER_EARLYZ_ENABLE
    // Screen-space depth plane {A',B',C'} (Q7.24), fetched alongside the edges
    // for early-Z. Constant per primitive.
    output wire [2:0][`RASTER_DATA_BITS-1:0] zplane_out,
`endif
    input wire                          ready_out
);
    `UNUSED_VAR (dcrs)

    localparam LOG2_NUM_INSTANCES = `CLOG2(NUM_INSTANCES);

    localparam NUM_REQS         = RASTER_MEM_REQS;
    localparam FSM_BITS         = 2;
    localparam FETCH_FLAG_BITS  = 2;
    localparam SEQ_BITS         = `CLOG2(QUEUE_SIZE);
    localparam TAG_WIDTH        = SEQ_BITS + `VX_RASTER_PID_BITS + FETCH_FLAG_BITS;
    localparam TAG_PID_LSB      = FETCH_FLAG_BITS;
    localparam TAG_SEQ_LSB      = FETCH_FLAG_BITS + `VX_RASTER_PID_BITS;
    localparam W_ADDR_BITS      = (`RASTER_ADDR_BITS + 6) - 2;

    localparam STATE_IDLE       = 2'b00;
    localparam STATE_TILE       = 2'b01;
    localparam STATE_PRIM       = 2'b10;

    localparam FETCH_FLAG_TILE  = 2'b00;
    localparam FETCH_FLAG_PID   = 2'b01;
    localparam FETCH_FLAG_PDATA = 2'b10;

    // Coarse-bin header (rast_bin_header_t):
    //   word0 = {bin_y[31:16], bin_x[15:0]}
    //   word1 = pids_offset (ABSOLUTE u32 index into the sorted-pid array)
    //   word2 = pids_count  (u32)
    // 12 B = 3 words.
    localparam TILE_HEADER_SIZEW = 12 / 4;

    // A primitive data contains (xloc, yloc, pid, scissor, edges[, zplane]). The
    // fetch is the record's leading words: the scissor rectangle (2), the edges
    // (9) and, with early-Z, the depth plane (3).
    localparam PRIM_SCISSOR_WORDS = 2;
    localparam PRIM_DATA_WIDTH = 2 * `VX_RASTER_DIM_BITS + RASTER_RECT_BITS
                               + (NUM_REQS - PRIM_SCISSOR_WORDS) * `RASTER_DATA_BITS + `VX_RASTER_PID_BITS;

    // Storage to cycle through all primitives and tiles
    reg [W_ADDR_BITS-1:0]       next_tbuf_addr;
    reg [W_ADDR_BITS-1:0]       curr_pbuf_addr;
    reg [`VX_RASTER_PID_BITS-1:0] curr_pid_reqs;
    reg [`VX_RASTER_PID_BITS-1:0] curr_pid_rsps;
    reg [`RASTER_TILE_BITS-1:0] curr_num_tiles;
    reg [`VX_RASTER_DIM_BITS-1:0] curr_xloc;
    reg [`VX_RASTER_DIM_BITS-1:0] curr_yloc;

    // Output buffer
    wire buf_in_valid;
    wire buf_in_ready;

    // Memory request
    reg mem_req_valid, mem_req_valid_qual;
    reg [NUM_REQS-1:0] mem_req_mask;
    reg [NUM_REQS-1:0][W_ADDR_BITS-1:0] mem_req_addr;
    reg [TAG_WIDTH-1:0] mem_req_tag;
    wire mem_req_ready;

    // Memory response
    wire mem_rsp_valid;
    wire [NUM_REQS-1:0][`RASTER_DATA_BITS-1:0] mem_rsp_data;
    wire [TAG_WIDTH-1:0] mem_rsp_tag;
    wire mem_rsp_ready;

     // Primitive info
    wire [W_ADDR_BITS-1:0] pids_addr;
    wire prim_id_rsp_valid;
    wire prim_data_rsp_valid;
    wire prim_addr_rsp_valid;
    wire prim_addr_rsp_ready;
    wire [NUM_REQS-1:0][W_ADDR_BITS-1:0] prim_mem_addr;
    wire [`VX_RASTER_PID_BITS-1:0] primitive_id;
    wire [SEQ_BITS-1:0] primitive_seq;

    // Memory fetch FSM

    reg [FSM_BITS-1:0] state;

    wire is_prim_id_req   = (mem_req_tag[FETCH_FLAG_BITS-1:0] == FETCH_FLAG_PID);
    wire is_prim_id_rsp   = (mem_rsp_tag[FETCH_FLAG_BITS-1:0] == FETCH_FLAG_PID);

    wire is_prim_data_req = (mem_req_tag[FETCH_FLAG_BITS-1:0] == FETCH_FLAG_PDATA);
    wire is_prim_data_rsp = (mem_rsp_tag[FETCH_FLAG_BITS-1:0] == FETCH_FLAG_PDATA);

    wire mem_req_fire = mem_req_valid_qual && mem_req_ready;

    wire prim_addr_rsp_fire = prim_addr_rsp_valid && prim_addr_rsp_ready;

    wire prim_data_rsp_fire = prim_data_rsp_valid && mem_rsp_ready;

    // coarse-bin header info (rast_bin_header_t). pids_offset/count are
    // full 32-bit fields.
    wire [15:0] th_tile_pos_x  = mem_rsp_data[0][0  +: 16];
    wire [15:0] th_tile_pos_y  = mem_rsp_data[0][16 +: 16];
    wire [31:0] th_pids_offset = mem_rsp_data[1];
    wire [31:0] th_pids_count  = mem_rsp_data[2];
    `UNUSED_VAR (th_pids_offset)
    `UNUSED_VAR (th_pids_count)

    // calculate tile start info
    wire [`RASTER_TILE_BITS-1:0] start_tile_count = (dcrs.tile_count + (`RASTER_TILE_BITS'(NUM_INSTANCES - 1) - `RASTER_TILE_BITS'(instance_idx))) >> LOG2_NUM_INSTANCES;
    wire [W_ADDR_BITS-1:0] start_tbuf_addr = {dcrs.tbuf_addr, 4'b0} + (W_ADDR_BITS'(instance_idx) * W_ADDR_BITS'(TILE_HEADER_SIZEW));

    // The sorted-pid array is a single dense block that follows ALL bin headers
    // (num_bins == dcrs.tile_count of them, 3 words each), shared across the N
    // striped instances. pids_offset is an ABSOLUTE word index into it.
    wire [W_ADDR_BITS-1:0] pids_array_base = {dcrs.tbuf_addr, 4'b0}
        + W_ADDR_BITS'(dcrs.tile_count) * W_ADDR_BITS'(TILE_HEADER_SIZEW);

    // calculate address of primitive ids
    assign pids_addr = pids_array_base + W_ADDR_BITS'(th_pids_offset);

    // scheduler FSM
    always @(posedge clk) begin
        if (reset) begin
            state <= STATE_IDLE;
            mem_req_valid <= 0;
        end else begin
            // deassert memory request when fired
            if (mem_req_fire) begin
                mem_req_valid <= 0;
            end

            case (state)
            STATE_IDLE: begin
                // fetch the next tile header
                if (start && (start_tile_count != 0)) begin
                    mem_req_valid <= 1;
                    state <= STATE_TILE;
                end
                mem_req_addr[0] <= start_tbuf_addr;
                mem_req_addr[1] <= start_tbuf_addr + W_ADDR_BITS'(1);
                mem_req_addr[2] <= start_tbuf_addr + W_ADDR_BITS'(2);
                mem_req_mask    <= NUM_REQS'('b111);
                mem_req_tag     <= TAG_WIDTH'(FETCH_FLAG_TILE);
                // update tile counters
                next_tbuf_addr  <= start_tbuf_addr + W_ADDR_BITS'(NUM_INSTANCES * TILE_HEADER_SIZEW);
                curr_num_tiles  <= start_tile_count;
            end
            STATE_TILE: begin
                if (mem_rsp_valid) begin
                    // handle tile header response
                    curr_xloc       <= `VX_RASTER_DIM_BITS'(th_tile_pos_x << TILE_LOGSIZE);
                    curr_yloc       <= `VX_RASTER_DIM_BITS'(th_tile_pos_y << TILE_LOGSIZE);
                    if (th_pids_count == '0) begin
                        // Empty bin: no primitives cover this tile. The front
                        // end emits one header per tile over the dense grid, so a
                        // culled / uncovered tile carries pids_count=0. Skip the
                        // pid/prim fetch entirely. Fetching a pid here
                        // would pull a STALE pid from the reused pid pool of a prior
                        // draw (the DCR tbuf/pbuf persist across draws) and rasterize
                        // its primitive.
                        if (curr_num_tiles == 1) begin
                            // last tile — engine drained
                            state <= STATE_IDLE;
                        end else begin
                            // advance to the next tile header
                            state           <= STATE_TILE;
                            mem_req_valid   <= 1;
                            mem_req_mask    <= NUM_REQS'('b111);
                            mem_req_addr[0] <= next_tbuf_addr;
                            mem_req_addr[1] <= next_tbuf_addr + W_ADDR_BITS'(1);
                            mem_req_addr[2] <= next_tbuf_addr + W_ADDR_BITS'(2);
                            mem_req_tag     <= TAG_WIDTH'(FETCH_FLAG_TILE);
                            next_tbuf_addr  <= next_tbuf_addr + W_ADDR_BITS'(NUM_INSTANCES * TILE_HEADER_SIZEW);
                        end
                        curr_num_tiles  <= curr_num_tiles - `RASTER_TILE_BITS'(1);
                    end else begin
                        state           <= STATE_PRIM;
                        // fetch next primitive pid
                        mem_req_valid   <= 1;
                        mem_req_addr[0] <= pids_addr;
                        mem_req_mask    <= NUM_REQS'('b1);
                        mem_req_tag     <= TAG_WIDTH'(FETCH_FLAG_PID);
                        // set primitive counters; a full bin of 2^PID_BITS
                        // primitives loads as 0 and counts down through the wrap
                        curr_pbuf_addr  <= pids_addr;
                        curr_pid_reqs   <= `VX_RASTER_PID_BITS'(th_pids_count);
                        curr_pid_rsps   <= `VX_RASTER_PID_BITS'(th_pids_count);
                    end
                end
            end
            STATE_PRIM: begin
                // handle memory submissions
                if (mem_req_fire) begin
                    if (is_prim_id_req) begin
                        // update pid counters
                        curr_pbuf_addr <= curr_pbuf_addr + W_ADDR_BITS'(1);
                        curr_pid_reqs  <= curr_pid_reqs - `VX_RASTER_PID_BITS'(1);
                    end

                    if ((curr_pid_reqs > 1)
                     || (curr_pid_reqs == 1 && ~is_prim_id_req)) begin
                        // fetch next primitive pid
                        mem_req_valid   <= 1;
                        mem_req_mask    <= NUM_REQS'('b1);
                        mem_req_addr[0] <= curr_pbuf_addr + W_ADDR_BITS'(is_prim_id_req ? 1 : 0);
                        mem_req_tag     <= TAG_WIDTH'(FETCH_FLAG_PID);
                    end
                end

                // handle primitive address response (all edge[+zplane] words)
                if (prim_addr_rsp_fire) begin
                    mem_req_valid <= 1;
                    mem_req_mask  <= {NUM_REQS{1'b1}};
                    mem_req_addr  <= prim_mem_addr;
                    mem_req_tag   <= TAG_WIDTH'({primitive_seq, primitive_id, FETCH_FLAG_PDATA});
                end

                // handle primitive data response
                if (prim_data_rsp_fire) begin
                    if (curr_pid_rsps == 1) begin
                        if (curr_num_tiles == 1) begin
                            // done, return to idle
                            state <= STATE_IDLE;
                        end else begin
                            // fetch the next tile header
                            state           <= STATE_TILE;
                            mem_req_valid   <= 1;
                            mem_req_mask    <= NUM_REQS'('b111);
                            mem_req_addr[0] <= next_tbuf_addr;
                            mem_req_addr[1] <= next_tbuf_addr + W_ADDR_BITS'(1);
                            mem_req_addr[2] <= next_tbuf_addr + W_ADDR_BITS'(2);
                            mem_req_tag     <= TAG_WIDTH'(FETCH_FLAG_TILE);
                            next_tbuf_addr  <= next_tbuf_addr + W_ADDR_BITS'(NUM_INSTANCES * TILE_HEADER_SIZEW);
                        end
                        // update tile counter
                        curr_num_tiles <= curr_num_tiles - `RASTER_TILE_BITS'(1);
                    end
                    // update pid counter
                    curr_pid_rsps <= curr_pid_rsps - `VX_RASTER_PID_BITS'(1);
                end
            end
            default:;
            endcase
        end
    end

    // Memory scheduler

    // The reservation: a pid request issues only while the output buffer has a
    // slot for its record (at most QUEUE_SIZE-1 pids from request to output), so
    // a record response is never refused (no memory deadlock) and, in the
    // reorder buffer, never lands on a slot still in use.
    wire pending_output_full;
    VX_pending_size #(
        .SIZE (QUEUE_SIZE-1)
    ) pending_reads (
        .clk   (clk),
        .reset (reset),
        .incr  (mem_req_fire && is_prim_id_req),
        .decr  (valid_out && ready_out),
        `UNUSED_PIN (empty),
        `UNUSED_PIN (alm_empty),
        .full  (pending_output_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
    assign mem_req_valid_qual = mem_req_valid && (~is_prim_id_req || ~pending_output_full);

    // the memory response is for primitive id
    assign prim_id_rsp_valid = mem_rsp_valid && is_prim_id_rsp;

    // the memory response is for primitive data
    assign prim_data_rsp_valid = mem_rsp_valid && is_prim_data_rsp;

    // stall primitive address handling if primitive data fetch stalls
    wire prim_data_req_stall = mem_req_valid && is_prim_data_req && ~mem_req_ready;
    assign prim_addr_rsp_ready = ~prim_data_req_stall || ~prim_addr_rsp_valid;

    // Push primitive data into output buffer
    assign buf_in_valid = prim_data_rsp_valid;

    // stall the memory response
    assign mem_rsp_ready = (~prim_id_rsp_valid || prim_addr_rsp_ready)
                        && (~prim_data_rsp_valid || buf_in_ready);

    wire [NUM_REQS-1:0][RCACHE_ADDR_WIDTH-1:0] mem_req_addr_w;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_mem_req_addr_w
        assign mem_req_addr_w[i] = RCACHE_ADDR_WIDTH'(mem_req_addr[i]);
    end

    wire [NUM_REQS-1:0][RCACHE_WORD_SIZE-1:0] mem_req_byteen;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_mem_req_byteen
        assign mem_req_byteen[i] = {RCACHE_WORD_SIZE{1'b1}};
    end

    // schedule memory request

    VX_lsu_mem_if #(
        .NUM_LANES (RCACHE_NUM_REQS),
        .DATA_SIZE (`RASTER_DATA_BITS / 8),
        .TAG_WIDTH (RCACHE_FETCH_TAG_WIDTH)
    ) lsu_mem_if();

    // Sequence numbers: a pid request takes the next one as it issues (pid
    // requests issue in pid-list order, one at a time); the record request
    // carries it on from the pid response (mem_req_tag, set above).
    reg [SEQ_BITS-1:0] pid_seq;
    always @(posedge clk) begin
        if (reset) begin
            pid_seq <= '0;
        end else if (mem_req_fire && is_prim_id_req) begin
            pid_seq <= (pid_seq == SEQ_BITS'(QUEUE_SIZE-1)) ? '0 : (pid_seq + SEQ_BITS'(1));
        end
    end
    wire [SEQ_BITS-1:0] mem_req_seq = is_prim_id_req ? pid_seq : mem_req_tag[TAG_SEQ_LSB +: SEQ_BITS];

    // Pad the raster tag with leading UUID zeros so the scheduler can
    // slice off the upper UUID_WIDTH bits unconditionally (matches the
    // tex/om pattern). Raster has no instruction UUID — those bits stay '0.
    localparam SCHED_TAG_WIDTH = UUID_WIDTH + TAG_WIDTH;
    wire [SCHED_TAG_WIDTH-1:0] sched_req_tag = {UUID_WIDTH'(0), mem_req_seq, mem_req_tag[TAG_SEQ_LSB-1:0]};
    wire [SCHED_TAG_WIDTH-1:0] sched_rsp_tag;
    assign mem_rsp_tag = sched_rsp_tag[TAG_WIDTH-1:0];
    `UNUSED_VAR (sched_rsp_tag)

    VX_mem_scheduler #(
        .INSTANCE_ID  (`SFORMATF(("%s-memsched", INSTANCE_ID))),
        .CORE_REQS    (NUM_REQS),
        .MEM_CHANNELS (RCACHE_NUM_REQS),
        .WORD_SIZE    (`RASTER_DATA_BITS / 8),
        .ADDR_WIDTH   (RCACHE_ADDR_WIDTH),
        .USER_WIDTH   (0),
        .TAG_WIDTH    (SCHED_TAG_WIDTH),
        .CORE_QUEUE_SIZE(`VX_CFG_RASTER_MEM_QUEUE_SIZE),
        .UUID_WIDTH   (UUID_WIDTH),
        .RSP_PARTIAL  (0),
        .RW_ENABLE    (0),
        .MEM_OUT_BUF  (3),
        .CORE_OUT_BUF (3)
    ) mem_scheduler (
        .clk            (clk),
        .reset          (reset),

        // Input request
        .core_req_valid (mem_req_valid_qual),
        .core_req_rw    (1'b0),
        .core_req_mask  (mem_req_mask),
        .core_req_byteen(mem_req_byteen),
        .core_req_addr  (mem_req_addr_w),
        .core_req_user  ('0),
        .core_req_data  ('0),
        .core_req_tag   (sched_req_tag),
        .core_req_ready (mem_req_ready),
        `UNUSED_PIN (core_req_ready_rd),
        `UNUSED_PIN (core_req_ready_wr),
        `UNUSED_PIN (req_queue_empty),
        `UNUSED_PIN (req_queue_sent),
        `UNUSED_PIN (req_queue_rw_notify),

        // Output response
        .core_rsp_valid (mem_rsp_valid),
        `UNUSED_PIN (core_rsp_mask),
        .core_rsp_data  (mem_rsp_data),
        .core_rsp_tag   (sched_rsp_tag),
        `UNUSED_PIN (core_rsp_sop),
        `UNUSED_PIN (core_rsp_eop),
        .core_rsp_ready (mem_rsp_ready),

        // Memory request
        .mem_req_valid  (lsu_mem_if.req_valid),
        .mem_req_rw     (lsu_mem_if.req_data.rw),
        .mem_req_mask   (lsu_mem_if.req_data.mask),
        .mem_req_byteen (lsu_mem_if.req_data.byteen),
        .mem_req_addr   (lsu_mem_if.req_data.addr),
        `UNUSED_PIN (mem_req_user),
        .mem_req_data   (lsu_mem_if.req_data.data),
        .mem_req_tag    (lsu_mem_if.req_data.tag),
        .mem_req_ready  (lsu_mem_if.req_ready),

        // Memory response
        .mem_rsp_valid  (lsu_mem_if.rsp_valid),
        .mem_rsp_mask   (lsu_mem_if.rsp_data.mask),
        .mem_rsp_data   (lsu_mem_if.rsp_data.data),
        .mem_rsp_tag    (lsu_mem_if.rsp_data.tag),
        .mem_rsp_ready  (lsu_mem_if.rsp_ready)
    );

    // Raster never sets any memory attr; tie off the scheduler-driven LSU bus.
    assign lsu_mem_if.req_data.user = '0;

    VX_lsu_adapter #(
        .NUM_LANES    (RCACHE_NUM_REQS),
        .DATA_SIZE    (4),
        .TAG_WIDTH    (RCACHE_FETCH_TAG_WIDTH),
        .TAG_SEL_BITS (RCACHE_FETCH_TAG_WIDTH),
        .REQ_OUT_BUF  (0),
        .RSP_OUT_BUF  (0)
    ) lsu_adapter (
        .clk        (clk),
        .reset      (reset),
        .lsu_mem_if (lsu_mem_if),
        .mem_bus_if (cache_bus_if)
    );

    wire [31:0] prim_mem_offset;
    `UNUSED_VAR (prim_mem_offset)

    VX_multiplier #(
        .A_WIDTH (`RASTER_DATA_BITS),
        .B_WIDTH (`VX_RASTER_STRIDE_BITS),
        .R_WIDTH (32),
        .LATENCY (`LATENCY_IMUL)
    ) multiplier (
        .clk    (clk),
        .enable (prim_addr_rsp_ready),
        .dataa  (mem_rsp_data[0]),
        .datab  (dcrs.pbuf_stride),
        .result (prim_mem_offset)
    );

    // Words 0..1 = scissor rectangle, 2..10 = edge coefficients, 11..13 = depth
    // plane {A',B',C'} (contiguous at the head of the primitive record).
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_prim_mem_addr
        wire [W_ADDR_BITS-1:0] offset = W_ADDR_BITS'(prim_mem_offset[31:2]) + W_ADDR_BITS'(1 * i);
        assign prim_mem_addr[i] = {dcrs.pbuf_addr, 4'b0} + offset;
    end

    VX_shift_register #(
        .DATAW  (1 + SEQ_BITS + `VX_RASTER_PID_BITS),
        .DEPTH  (`LATENCY_IMUL),
        .RESETW (1)
    ) mul_shift_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (prim_addr_rsp_ready),
        .data_in  ({prim_id_rsp_valid,   mem_rsp_tag[TAG_SEQ_LSB +: SEQ_BITS], mem_rsp_data[0][`VX_RASTER_PID_BITS-1:0]}),
        .data_out ({prim_addr_rsp_valid, primitive_seq, primitive_id})
    );

    // The record's rectangle ({max[31:16], min[15:0]} per axis) narrowed to the
    // draw's, once per primitive, so every quad test downstream compares against
    // a single rectangle.
    wire [`VX_RASTER_DIM_BITS-1:0] prim_xmin = mem_rsp_data[0][0 +: `VX_RASTER_DIM_BITS];
    wire [`VX_RASTER_DIM_BITS-1:0] prim_xmax = mem_rsp_data[0][16 +: `VX_RASTER_DIM_BITS];
    wire [`VX_RASTER_DIM_BITS-1:0] prim_ymin = mem_rsp_data[1][0 +: `VX_RASTER_DIM_BITS];
    wire [`VX_RASTER_DIM_BITS-1:0] prim_ymax = mem_rsp_data[1][16 +: `VX_RASTER_DIM_BITS];
    `UNUSED_VAR ({mem_rsp_data[0][15], mem_rsp_data[0][31], mem_rsp_data[1][15], mem_rsp_data[1][31]})

    raster_rect_t rsp_scissor;
    assign rsp_scissor.xmin = (prim_xmin > dcrs.dst_xmin) ? prim_xmin : dcrs.dst_xmin;
    assign rsp_scissor.xmax = (prim_xmax < dcrs.dst_xmax) ? prim_xmax : dcrs.dst_xmax;
    assign rsp_scissor.ymin = (prim_ymin > dcrs.dst_ymin) ? prim_ymin : dcrs.dst_ymin;
    assign rsp_scissor.ymax = (prim_ymax < dcrs.dst_ymax) ? prim_ymax : dcrs.dst_ymax;

    wire [8:0][`RASTER_DATA_BITS-1:0] rsp_edges = mem_rsp_data[PRIM_SCISSOR_WORDS +: 9];

    wire [`VX_RASTER_PID_BITS-1:0] rsp_pid = mem_rsp_tag[TAG_PID_LSB +: `VX_RASTER_PID_BITS];
    wire [SEQ_BITS-1:0] rsp_seq = mem_rsp_tag[TAG_SEQ_LSB +: SEQ_BITS];

`ifdef VX_CFG_RASTER_EARLYZ_ENABLE
    wire [2:0][`RASTER_DATA_BITS-1:0] rsp_zplane = mem_rsp_data[PRIM_SCISSOR_WORDS + 9 +: 3];
    wire [PRIM_DATA_WIDTH-1:0] buf_data_in = {curr_xloc, curr_yloc, rsp_scissor, rsp_edges, rsp_zplane, rsp_pid};
    wire [PRIM_DATA_WIDTH-1:0] buf_data_out;
    assign {xloc_out, yloc_out, scissor_out, edges_out, zplane_out, pid_out} = buf_data_out;
`else
    // edges only; no depth plane without early-Z
    wire [PRIM_DATA_WIDTH-1:0] buf_data_in = {curr_xloc, curr_yloc, rsp_scissor, rsp_edges, rsp_pid};
    wire [PRIM_DATA_WIDTH-1:0] buf_data_out;
    assign {xloc_out, yloc_out, scissor_out, edges_out, pid_out} = buf_data_out;
`endif

`ifdef VX_DBG_RASTER_OOO
    // Known-bad control: records leave in memory-completion order, except that
    // the oldest pending one (the lowest sequence number not yet delivered) is
    // held OOO_HOLD_CYCLES, from when it lands or reaches the front of the FIFO
    // as the oldest, while later arrivals pass it. Whether a hit overtakes a
    // miss on its own depends on the DRAM row state the miss meets, a few
    // cycles either way; the hold makes the overtake deterministic, so the
    // control fails whatever that state is. The hold ends on its own count,
    // which waits on nothing; stress case: ctl-gfx-rastorder-ooo.
    localparam OOO_HOLD_CYCLES = 64;
    localparam OOO_HOLD_BITS   = `CLOG2(OOO_HOLD_CYCLES + 1);

    // ooo_head: the oldest sequence number not yet delivered. ooo_done marks
    // the ones delivered past it; the head skips them as they complete.
    reg [QUEUE_SIZE-1:0] ooo_done, ooo_done_n;
    reg [SEQ_BITS-1:0]   ooo_head, ooo_head_n;

    reg                       hold_valid;
    reg [SEQ_BITS-1:0]        hold_seq;
    reg [PRIM_DATA_WIDTH-1:0] hold_data;
    reg [OOO_HOLD_BITS-1:0]   hold_cnt;

    wire fifo_valid_out;
    wire [SEQ_BITS-1:0] fifo_seq_out;
    wire [PRIM_DATA_WIDTH-1:0] fifo_data_out;
    wire fifo_ready_in;

    // A record is held as it lands if it is the oldest, or taken from the FIFO
    // front once it becomes the oldest there; nothing leaves in that cycle.
    wire hold_rsp  = buf_in_valid && (rsp_seq == ooo_head);
    wire hold_fifo = ~hold_valid && fifo_valid_out && (fifo_seq_out == ooo_head);
    wire hold_in   = hold_rsp || hold_fifo;
    wire hold_out  = hold_valid && (hold_cnt == '0);

    VX_elastic_buffer #(
        .DATAW   (SEQ_BITS + PRIM_DATA_WIDTH),
        .SIZE    (QUEUE_SIZE),
        .OUT_REG (1)
    ) buf_out (
        .clk        (clk),
        .reset      (reset),
        .valid_in   (buf_in_valid && ~hold_rsp),
        .ready_in   (fifo_ready_in),
        .data_in    ({rsp_seq, buf_data_in}),
        .data_out   ({fifo_seq_out, fifo_data_out}),
        .valid_out  (fifo_valid_out),
        .ready_out  (hold_fifo || (ready_out && ~hold_out))
    );

    assign buf_in_ready = hold_rsp || fifo_ready_in;
    assign valid_out    = hold_out || (fifo_valid_out && ~hold_fifo);
    assign buf_data_out = hold_out ? hold_data : fifo_data_out;

    wire out_fire = valid_out && ready_out;
    wire [SEQ_BITS-1:0] out_seq = hold_out ? hold_seq : fifo_seq_out;

    always @(*) begin
        ooo_done_n = ooo_done;
        ooo_head_n = ooo_head;
        if (out_fire) begin
            ooo_done_n[out_seq] = 1'b1;
        end
        for (integer i = 0; i < QUEUE_SIZE; ++i) begin
            if (ooo_done_n[ooo_head_n]) begin
                ooo_done_n[ooo_head_n] = 1'b0;
                ooo_head_n = (ooo_head_n == SEQ_BITS'(QUEUE_SIZE-1)) ? '0 : (ooo_head_n + SEQ_BITS'(1));
            end
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            ooo_done   <= '0;
            ooo_head   <= '0;
            hold_valid <= 1'b0;
        end else begin
            ooo_done <= ooo_done_n;
            ooo_head <= ooo_head_n;
            if (hold_in) begin
                hold_valid <= 1'b1;
            end else if (hold_out && ready_out) begin
                hold_valid <= 1'b0;
            end
        end
        if (hold_in) begin
            hold_seq  <= hold_rsp ? rsp_seq : fifo_seq_out;
            hold_data <= hold_rsp ? buf_data_in : fifo_data_out;
            hold_cnt  <= OOO_HOLD_BITS'(OOO_HOLD_CYCLES);
        end else if (hold_valid && hold_cnt != '0) begin
            hold_cnt <= hold_cnt - OOO_HOLD_BITS'(1);
        end
    end

    // The held record is the oldest pending one, so no other record can reach
    // the head while it is held.
    `RUNTIME_ASSERT(~(hold_rsp && hold_valid),
        ("%t: *** %s: record of seq %0d reached the head while seq %0d is held", $time, INSTANCE_ID, rsp_seq, hold_seq))
`else
    // Output reorder buffer: a record is written into slot seq as it returns;
    // the output is the slot at the head once that record has landed (one cycle
    // after its write, as the FIFO's registered output was), and the head
    // advances on the output handshake. pending_reads guarantees the slot is
    // free, so a record response never waits on the buffer.
    // The output is registered: each cycle it loads the slot the head will point
    // at, taking a record written there on the same edge, so the wide slot
    // multiplexer ends at a register instead of feeding the edge multipliers.
    reg [QUEUE_SIZE-1:0] buf_valid;
    reg [SEQ_BITS-1:0]   buf_head;
    reg [PRIM_DATA_WIDTH-1:0] buf_data_r;

    wire buf_push = buf_in_valid;
    wire buf_pop  = valid_out && ready_out;
    wire [SEQ_BITS-1:0] buf_head_n = buf_pop ? ((buf_head == SEQ_BITS'(QUEUE_SIZE-1)) ? '0 : (buf_head + SEQ_BITS'(1)))
                                             : buf_head;
    wire [PRIM_DATA_WIDTH-1:0] buf_rdata;

    always @(posedge clk) begin
        if (reset) begin
            buf_valid <= '0;
            buf_head  <= '0;
        end else begin
            if (buf_push) begin
                buf_valid[rsp_seq] <= 1'b1;
            end
            if (buf_pop) begin
                buf_valid[buf_head] <= 1'b0;
            end
            buf_head <= buf_head_n;
        end
    end

    always @(posedge clk) begin
        buf_data_r <= (buf_push && rsp_seq == buf_head_n) ? buf_data_in : buf_rdata;
    end

    VX_dp_ram #(
        .DATAW    (PRIM_DATA_WIDTH),
        .SIZE     (QUEUE_SIZE),
        .OUT_REG  (0),
        .LUTRAM   (1)
    ) buf_out (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (buf_push),
        .wren  (1'b1),
        .waddr (rsp_seq),
        .wdata (buf_data_in),
        .raddr (buf_head_n),
        .rdata (buf_rdata)
    );

    assign buf_data_out = buf_data_r;

    assign buf_in_ready = 1'b1;
    assign valid_out    = buf_valid[buf_head];

    // A pop and a push in one cycle never meet in a slot: the popped slot is
    // valid, the pushed one is not.
    `RUNTIME_ASSERT(~(buf_push && buf_valid[rsp_seq]),
        ("%t: *** %s: record of pid %0d returned into occupied reorder slot %0d (head %0d)", $time, INSTANCE_ID, rsp_pid, rsp_seq, buf_head))
`endif

    assign busy = (state != STATE_IDLE);

    // A bin lists at most 2^VX_RASTER_PID_BITS primitives and every pid fits
    // VX_RASTER_PID_BITS.
    `RUNTIME_ASSERT(~(state == STATE_TILE && mem_rsp_valid
                   && th_pids_count > 32'(1 << `VX_RASTER_PID_BITS)),
        ("%t: *** %s: a bin lists %0d primitives, more than a pass holds", $time, INSTANCE_ID, th_pids_count))
    `RUNTIME_ASSERT(~(prim_id_rsp_valid && mem_rsp_data[0][`RASTER_DATA_BITS-1:`VX_RASTER_PID_BITS] != '0),
        ("%t: *** %s: pid %0d is outside the pass", $time, INSTANCE_ID, mem_rsp_data[0]))

`ifdef DBG_TRACE_RASTER
    always @(posedge clk) begin
        if (valid_out && ready_out) begin
            `TRACE(2, ("%d: %s-mem-out: x=%0d, y=%0d, pid=%0d, edge={{0x%0h, 0x%0h, 0x%0h}, {0x%0h, 0x%0h, 0x%0h}, {0x%0h, 0x%0h, 0x%0h}}\n",
                $time, INSTANCE_ID, xloc_out, yloc_out, pid_out,
                edges_out[0][0], edges_out[0][1], edges_out[0][2],
                edges_out[1][0], edges_out[1][1], edges_out[1][2],
                edges_out[2][0], edges_out[2][1], edges_out[2][2]))
        end
    end
`endif

endmodule
