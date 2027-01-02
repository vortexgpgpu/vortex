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

`include "VX_tex_define.vh"

module VX_tex_mem import VX_gpu_pkg::*; import VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter REQ_TAGW    = 1,
    parameter NUM_LANES   = 1,
    parameter W_ADDR_BITS = `TEX_ADDR_BITS + 6,
    // the tap word (32 bits)
    parameter TAPW        = 32
) (
    input wire clk,
    input wire reset,

   // memory interface
    VX_mem_bus_if.master                cache_bus_if [TCACHE_NUM_REQS],

    // inputs
    input wire                          req_valid,
    input wire [NUM_LANES-1:0]          req_mask,
    input wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] req_filter,
    input wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0] req_skip_u,
    input wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0] req_skip_v,
    input wire [`TEX_LGSTRIDE_BITS-1:0] req_lgstride,
    input wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] req_baseaddr,
    input wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][31:0] req_addr,
    input wire [REQ_TAGW-1:0]           req_tag,
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // TEX format extension: what the decoder at the tcache response needs per
    // tap -- the format, a block tap's texel and the lane's channel pair.
    input wire [TEX_FORMAT_BITS-1:0]    req_format,
    input wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][3:0] req_sub,
    input wire [NUM_LANES-1:0]          req_pair,
`endif
    output wire                         req_ready,

    // outputs
    output wire                         rsp_valid,
    output wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][TAPW-1:0] rsp_data,
    output wire [REQ_TAGW-1:0]          rsp_tag,
    input wire                          rsp_ready
);

    // Taps run level-major: tap (k * 4 + j) is the bilinear corner j of level k.
    localparam NUM_TAPS  = TEX_NUM_LEVELS * 4;
    localparam TAP_SEL_BITS = `CLOG2(NUM_TAPS);
    localparam SKIP_BITS = 2 * TEX_NUM_LEVELS;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // The scheduler's word address is the tap address: the byte address with,
    // for a block, the texel in the four bits below bit 4 (bit 3 keeps an
    // 8-byte block's half), then the channel pair. The decoder slot
    // (VX_tex_fetch) reads the 16-byte tcache word above bit 6 and decodes the
    // tap from the rest, so no byte alignment rides the tag. The format rides
    // the tag's top, which the scheduler forwards with every memory request.
    localparam TAP_W     = W_ADDR_BITS + 2;
    localparam SADDR_W   = TAP_W;
    localparam ALIGN_W   = 0;
    localparam SFMT_W    = TEX_FORMAT_BITS;
`else
    localparam SADDR_W   = TCACHE_ADDR_WIDTH;
    localparam ALIGN_W   = NUM_LANES * NUM_TAPS * 2;
    localparam SFMT_W    = 0;
`endif
    localparam WSIZE = TAPW / 8;
    `STATIC_ASSERT (TAPW == 32, ("invalid parameter"))
    `STATIC_ASSERT (TEX_NUM_LEVELS == 1, ("a pass reads one level"))
    localparam TAG_WIDTH = SFMT_W + REQ_TAGW + NUM_LANES * (TEX_FILTER_BITS + SKIP_BITS) + `TEX_LGSTRIDE_BITS + ALIGN_W + NUM_TAPS;

    wire                           mem_req_valid;
    wire [NUM_TAPS-1:0][NUM_LANES-1:0] mem_req_mask;
    wire [NUM_TAPS-1:0][NUM_LANES-1:0][SADDR_W-1:0] mem_req_addr;
    wire [NUM_TAPS-1:0][NUM_LANES-1:0][WSIZE-1:0] mem_req_byteen;
`ifndef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [NUM_TAPS-1:0][NUM_LANES-1:0][1:0] mem_req_align;
`endif
    wire [TAG_WIDTH-1:0]           mem_req_tag;
    wire [NUM_TAPS-1:0]            mem_req_dups;
    wire                           mem_req_ready;

    wire                           mem_rsp_valid;
    wire [NUM_TAPS-1:0][NUM_LANES-1:0][TAPW-1:0] mem_rsp_data;
    wire [TAG_WIDTH-1:0]           mem_rsp_tag;
    wire                           mem_rsp_ready;

    // The taps each lane reads: corner 0 alone under point filtering, and no
    // corner whose blend weight is zero: those cannot change the result. (A
    // pass reads one level; VX_tex_core masks the lanes off a pass they skip.)
    wire [NUM_TAPS-1:0][NUM_LANES-1:0] tap_need;
    for (genvar t = 0; t < NUM_TAPS; ++t) begin : g_tap_need
        for (genvar j = 0; j < NUM_LANES; ++j) begin : g_j
            wire corner_ok = req_filter[j][0]
                           ? ~(((t % 4) & 1) != 0 && req_skip_u[j][t / 4])
                             && ~(((t % 4) & 2) != 0 && req_skip_v[j][t / 4])
                           : ((t % 4) == 0);
            assign tap_need[t][j] = req_mask[j] && corner_ok;
        end
    end

    // full address calculation

    wire [NUM_LANES-1:0][NUM_TAPS-1:0][W_ADDR_BITS-1:0] full_addr;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_full_addr
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            for (genvar j = 0; j < 4; ++j) begin  : g_j
                assign full_addr[i][k*4+j] = req_baseaddr[i][k] + W_ADDR_BITS'(req_addr[i][k][j]);
            end
        end
    end

    // reorder addresses into per-quad requests

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire req_blk = tex_fmt_block(req_format);
    wire [NUM_LANES-1:0] tap_pair = req_pair;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mem_req_align
        for (genvar t = 0; t < NUM_TAPS; ++t) begin : g_t
            assign mem_req_addr[t][i]   = req_blk ? {full_addr[i][t][W_ADDR_BITS-1:3], req_sub[i][t/4][t%4], tap_pair[i]}
                                                  : {full_addr[i][t], 1'b0, tap_pair[i]};
            assign mem_req_byteen[t][i] = '1;
        end
    end
`else
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mem_req_align
        for (genvar t = 0; t < NUM_TAPS; ++t) begin : g_t
            assign mem_req_addr[t][i]   = TCACHE_ADDR_WIDTH'(full_addr[i][t][W_ADDR_BITS-1:2]);
            assign mem_req_align[t][i]  = full_addr[i][t][1:0];
            assign mem_req_byteen[t][i] = 4'b1111;
        end
    end
`endif

    // detect duplicate addresses

    // Lanes fetch one texel between them when they address the same one. The
    // level base has to be compared alongside the offset: lanes carry their own
    // lod, so two lanes reading corner 0 of different levels share an offset of
    // zero while addressing different texels. Both operands are pre-adder, so
    // the comparison does not sit behind the full-address sum.
    for (genvar t = 0; t < NUM_TAPS; ++t) begin : g_mem_req_dups
        if (NUM_LANES > 1) begin : g_lanes
            wire [NUM_LANES-2:0] addr_matches;
            for (genvar j = 0; j < (NUM_LANES-1); ++j) begin : g_j
            `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                // the decoder reads one texel of a block, in one channel pair
                wire same_texel = (~req_blk || (req_sub[j+1][t/4][t%4] == req_sub[0][t/4][t%4]))
                               && (tap_pair[j+1] == tap_pair[0]);
            `else
                wire same_texel = 1'b1;
            `endif
                assign addr_matches[j] = ((req_addr[j+1][t/4][t%4] == req_addr[0][t/4][t%4])
                                       && (req_baseaddr[j+1][t/4] == req_baseaddr[0][t/4])
                                       && same_texel)
                                       || ~tap_need[t][j+1];
            end
            assign mem_req_dups[t] = tap_need[t][0] && (& addr_matches);
        end else begin : g_1lane
            assign mem_req_dups[t] = 0;
        end
    end

    for (genvar t = 0; t < NUM_TAPS; ++t) begin : g_mem_req_mask
        for (genvar j = 0; j < NUM_LANES; ++j) begin : g_j
            assign mem_req_mask[t][j] = tap_need[t][j] && (~mem_req_dups[t] || (j == 0));
        end
    end

    // submit request to memory

    assign mem_req_valid = req_valid;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    assign mem_req_tag   = {req_format, req_tag, req_filter, req_skip_u, req_skip_v, req_lgstride, mem_req_dups};
`else
    assign mem_req_tag   = {req_tag, req_filter, req_skip_u, req_skip_v, req_lgstride, mem_req_align, mem_req_dups};
`endif
    assign req_ready     = mem_req_ready;

    // schedule memory request

    // FPGA-only cut (TEX_XCUTS): the deduplicated request is registered ahead
    // of the scheduler, so the lane compares and the full-address sums (from
    // VX_tex_addr's output register) and the scheduler's request queue write
    // take a cycle each (U55C: -0.31 ns, 631 endpoints, before). ASIC flows
    // keep the direct connection.
    wire                           xreq_valid;
    wire [NUM_TAPS-1:0][NUM_LANES-1:0] xreq_mask;
    wire [NUM_TAPS-1:0][NUM_LANES-1:0][SADDR_W-1:0] xreq_addr;
    wire [TAG_WIDTH-1:0]           xreq_tag;
    wire                           xreq_ready;
    VX_elastic_buffer #(
        .DATAW   (NUM_TAPS * NUM_LANES * (1 + SADDR_W) + TAG_WIDTH),
        .SIZE    (`TEX_XCUT_ADDR_MEM ? 1 : 0),
        .OUT_REG (1)
    ) xreq_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (mem_req_valid),
        .ready_in  (mem_req_ready),
        .data_in   ({mem_req_mask, mem_req_addr, mem_req_tag}),
        .data_out  ({xreq_mask,    xreq_addr,    xreq_tag}),
        .valid_out (xreq_valid),
        .ready_out (xreq_ready)
    );

    VX_lsu_mem_if #(
        .NUM_LANES (TCACHE_NUM_REQS),
        .DATA_SIZE (TCACHE_WORD_SIZE),
        .TAG_WIDTH (TEX_MEM_CACHE_TAG_WIDTH)
    ) lsu_mem_if();

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    `STATIC_ASSERT (TCACHE_NUM_REQS == 1, ("the decoder slot serves one tcache port"))
    localparam STAG_W = SFMT_W + TEX_MEM_CACHE_TAG_WIDTH;
    wire                    smem_req_valid;
    wire [SADDR_W-1:0]      smem_req_addr;
    wire [STAG_W-1:0]       smem_req_tag;
    wire                    smem_req_ready;
    wire                    smem_rsp_valid;
    wire [TAPW-1:0]         smem_rsp_data;
    wire [STAG_W-1:0]       smem_rsp_tag;
    wire                    smem_rsp_ready;
`endif

    VX_mem_scheduler #(
        .INSTANCE_ID (`SFORMATF(("%s-memsched", INSTANCE_ID))),
        .CORE_REQS   (TEX_MEM_REQS),
        .MEM_CHANNELS(TCACHE_NUM_REQS),
        .WORD_SIZE   (WSIZE),
        .ADDR_WIDTH  (SADDR_W),
        .USER_WIDTH  (0),
        .TAG_WIDTH   (TAG_WIDTH),
        .CORE_QUEUE_SIZE(`VX_CFG_TEX_MEM_QUEUE_SIZE),
        .UUID_WIDTH  (SFMT_W + UUID_WIDTH),
        .RSP_PARTIAL (0),
        .RW_ENABLE   (0),
        .LUTRAM      (1),
        .REQQ_LUTRAM (1),
        // the decoder's response valid drives the release: the doubled pending
        // table's free-slot encoder stays off it
        .IBUF_FREE_REG (1),
        // the 128-batch walk's dequeue drives every staging-queue output bit:
        // its control comes from registers
        .BATCH_REG   (1),
        // VX_tex_core merges the descriptor fill words into this port and
        // registers the merged port
        .MEM_OUT_BUF (0),
        // A second skid entry on the 128-word response bus costs more logic
        // than the whole address path, and the bus does not leave the unit.
        .CORE_OUT_BUF(1)
    ) mem_scheduler (
        .clk            (clk),
        .reset          (reset),

        // Input request
        .core_req_valid (xreq_valid),
        .core_req_rw    (1'b0),
        .core_req_mask  (xreq_mask),
        .core_req_byteen(mem_req_byteen),
        .core_req_addr  (xreq_addr),
        .core_req_user  ('0),
        .core_req_data  ('0),
        .core_req_tag   (xreq_tag),
        .core_req_ready (xreq_ready),
        `UNUSED_PIN (core_req_ready_rd),
        `UNUSED_PIN (core_req_ready_wr),
        `UNUSED_PIN (req_queue_empty),
        `UNUSED_PIN (req_queue_sent),
        `UNUSED_PIN (req_queue_rw_notify),

        // Output response
        .core_rsp_valid (mem_rsp_valid),
        `UNUSED_PIN (core_rsp_mask),
        .core_rsp_data  (mem_rsp_data),
        .core_rsp_tag   (mem_rsp_tag),
        `UNUSED_PIN (core_rsp_sop),
        `UNUSED_PIN (core_rsp_eop),
        .core_rsp_ready (mem_rsp_ready),

    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        // Memory request: to the decoder slot
        .mem_req_valid  (smem_req_valid),
        `UNUSED_PIN (mem_req_rw),
        `UNUSED_PIN (mem_req_mask),
        `UNUSED_PIN (mem_req_byteen),
        .mem_req_addr   (smem_req_addr),
        `UNUSED_PIN (mem_req_user),
        `UNUSED_PIN (mem_req_data),
        .mem_req_tag    (smem_req_tag),
        .mem_req_ready  (smem_req_ready),

        // Memory response: decoded tap words
        .mem_rsp_valid  (smem_rsp_valid),
        .mem_rsp_mask   (1'b1),
        .mem_rsp_data   (smem_rsp_data),
        .mem_rsp_tag    (smem_rsp_tag),
        .mem_rsp_ready  (smem_rsp_ready)
    `else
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
    `endif
    );

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    VX_tex_fetch #(
        .INSTANCE_ID (`SFORMATF(("%s-fetch", INSTANCE_ID))),
        .TAP_W       (TAP_W),
        .STAG_W      (STAG_W),
        .DEC_STAGES  (`TEX_DEC_STAGES + (`TEX_XCUT_ADDR_MEM ? 1 : 0)),  // TEX_XCUTS: BC6H's product register
        .OUT_W       (TAPW)
    ) tex_fetch (
        .clk       (clk),
        .reset     (reset),
        .req_valid (smem_req_valid),
        .req_addr  (smem_req_addr),
        .req_tag   (smem_req_tag),
        .req_ready (smem_req_ready),
        .rsp_valid (smem_rsp_valid),
        .rsp_data  (smem_rsp_data),
        .rsp_tag   (smem_rsp_tag),
        .rsp_ready (smem_rsp_ready),
        .cache_if  (lsu_mem_if)
    );
`else
    // Tex never sets any memory attr; tie off the scheduler-driven LSU bus.
    assign lsu_mem_if.req_data.user = '0;
`endif

    VX_lsu_adapter #(
        .NUM_LANES    (TCACHE_NUM_REQS),
        .DATA_SIZE    (TCACHE_WORD_SIZE),
        .TAG_WIDTH    (TEX_MEM_CACHE_TAG_WIDTH),
        .TAG_SEL_BITS (TEX_MEM_CACHE_TAG_WIDTH - UUID_WIDTH),
        .REQ_OUT_BUF  (0),
        .RSP_OUT_BUF  (0)
    ) lsu_adapter (
        .clk        (clk),
        .reset      (reset),
        .lsu_mem_if (lsu_mem_if),
        .mem_bus_if (cache_bus_if)
    );

    // handle memory response

    wire [REQ_TAGW-1:0]           rsp_tag_s;
    wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] rsp_filter;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0] rsp_skip_u, rsp_skip_v;
    wire [`TEX_LGSTRIDE_BITS-1:0] rsp_lgstride;
    wire [NUM_TAPS-1:0]           mem_rsp_dups;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [TEX_FORMAT_BITS-1:0]    rsp_format_s;
    assign {rsp_format_s, rsp_tag_s, rsp_filter, rsp_skip_u, rsp_skip_v, rsp_lgstride, mem_rsp_dups} = mem_rsp_tag;
    `UNUSED_VAR (rsp_format_s)
    `UNUSED_VAR (rsp_lgstride)
`else
    wire [NUM_TAPS-1:0][NUM_LANES-1:0][1:0] mem_rsp_align;
    assign {rsp_tag_s, rsp_filter, rsp_skip_u, rsp_skip_v, rsp_lgstride, mem_rsp_align, mem_rsp_dups} = mem_rsp_tag;
`endif

    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][TAPW-1:0] mem_rsp_data_qual;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rsp_filter_unused
        `UNUSED_VAR (rsp_filter[i][TEX_FILTER_BITS-1:1])
    end

    // A tap the lane did not fetch reads one it did in its place: corner 0
    // under point filtering, and with a zero-weight axis the corner on its low
    // side. The weights that select between them downstream are zero in exactly
    // those cases, so the fallback only has to be a defined value.
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mem_rsp_data_qual
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            for (genvar j = 0; j < 4; ++j) begin : g_j
                wire [1:0] corner_mask = {~rsp_skip_v[i][k], ~rsp_skip_u[i][k]};
                wire [1:0] corner = rsp_filter[i][0] ? (2'(j) & corner_mask) : 2'b00;
                wire [TAP_SEL_BITS-1:0] src_tap = TAP_SEL_BITS'((k * 4) + 32'(corner));
                wire use_lane0 = (i == 0) || mem_rsp_dups[src_tap];
                wire [TAPW-1:0] src_data = use_lane0 ? mem_rsp_data[src_tap][0] : mem_rsp_data[src_tap][i];
            `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                // the decoder slot returned the tap word itself
                assign mem_rsp_data_qual[i][k][j] = src_data;
            `else
                wire [1:0]  src_align = use_lane0 ? mem_rsp_align[src_tap][0] : mem_rsp_align[src_tap][i];

                reg [31:0] rsp_data_shifted;
                always @(*) begin
                    rsp_data_shifted[31:16] = src_data[31:16];
                    rsp_data_shifted[15:0]  = src_align[1] ? src_data[31:16]        : src_data[15:0];
                    rsp_data_shifted[7:0]   = src_align[0] ? rsp_data_shifted[15:8] : rsp_data_shifted[7:0];
                end

                reg [31:0] rsp_data_stride;
                always @(*) begin
                    case (rsp_lgstride)
                    0:       rsp_data_stride = 32'(rsp_data_shifted[7:0]);
                    1:       rsp_data_stride = 32'(rsp_data_shifted[15:0]);
                    2:       rsp_data_stride = rsp_data_shifted;
                    default: rsp_data_stride = 'x;
                    endcase
                end

                assign mem_rsp_data_qual[i][k][j] = rsp_data_stride;
            `endif
            end
        end
    end

    VX_pipe_buffer #(
        .DATAW (REQ_TAGW + (NUM_TAPS * NUM_LANES * TAPW))
    ) rsp_pipe_reg (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (mem_rsp_valid),
        .ready_in  (mem_rsp_ready),
        .data_in   ({rsp_tag_s, mem_rsp_data_qual}),
        .data_out  ({rsp_tag,   rsp_data}),
        .valid_out (rsp_valid),
        .ready_out (rsp_ready)
    );

`ifdef DBG_TRACE_TEX
    // The trace macros reach two dimensions, so a level's taps are dumped as
    // their own array rather than one three-dimensional view.
    wire [NUM_LANES-1:0][3:0][31:0] trace_req_addr [TEX_NUM_LEVELS];
    wire [NUM_LANES-1:0][3:0][TAPW-1:0] trace_rsp_data [TEX_NUM_LEVELS];
    wire [NUM_LANES-1:0][W_ADDR_BITS-1:0] trace_baseaddr [TEX_NUM_LEVELS];
    for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_trace
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_i
            assign trace_req_addr[k][i] = req_addr[i][k];
            assign trace_rsp_data[k][i] = rsp_data[i][k];
            assign trace_baseaddr[k][i] = req_baseaddr[i][k];
        end
    end

    always @(posedge clk) begin
        if (req_valid && req_ready) begin
            `TRACE(2, ("%d: %s-mem-req: valid=%b, filter=0x%0h, lgstride=%0d, baseaddr=", $time, INSTANCE_ID, req_mask, req_filter, req_lgstride))
            `TRACE_ARRAY1D(2, "0x%0h", trace_baseaddr[0], NUM_LANES)
            `TRACE(2, (", addr="))
            `TRACE_ARRAY2D(2, "0x%0h", trace_req_addr[0], 4, NUM_LANES)
            `TRACE(2, (" (#%0d)\n", req_tag[REQ_TAGW-1 -: UUID_WIDTH]))
        end
        if (rsp_valid && rsp_ready) begin
            `TRACE(2, ("%d: %s-mem-rsp: data=", $time, INSTANCE_ID))
            `TRACE_ARRAY2D(2, "0x%0h", trace_rsp_data[0], 4, NUM_LANES)
            `TRACE(2, (" (#%0d)\n", rsp_tag[REQ_TAGW-1 -: UUID_WIDTH]))
        end
    end
`endif

endmodule
