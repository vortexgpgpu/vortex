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

// DXA direct half-row writer (DXA_ISSUE_WIDTH 2, two channels).
//
// Each channel (issue lane) delivers one 64-byte line a cycle. A channel holds
// two line registers: the capture register C and the write register W. An
// aligned full row-major unicast line moves from C to W a cycle after its
// capture, placed at its half of the 128-byte LMEM row (the shared-memory
// swizzle moves a whole line to one half, since it flips the half bit only
// together with every chunk of the line). Each cycle the older W writes its
// half-row; the other W writes beside it on the other bank half, so one
// row-write request carries two half-row writes with a row address each. Two
// W lines on the same half: the older goes and the other waits a cycle (a half
// conflict). Any other line leaves C on the generic channel to the pend path.
//
// The second W also waits when it writes another core, or when both lines are
// the last of two different transfer contexts (one completion a cycle).

`include "VX_define.vh"

module VX_dxa_half_wr import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter TAG_W        = 8,
    parameter CTXS         = 2,
    parameter CL_SIZE      = 64,
    parameter ROW_SIZE     = 128,
    parameter ROW_ADDR_W   = DXA_LMEM_ADDR_W,
    localparam CTX_W       = `LOG2UP(CTXS),
    localparam CL_OFF_BITS = `CLOG2(CL_SIZE),
    localparam LINE_W      = CL_SIZE * 8,
    localparam ROW_W       = ROW_SIZE * 8
) (
    input  wire                              clk,
    input  wire                              reset,

    // the two channels' lines
    input  wire [1:0]                        lane_valid,
    output wire [1:0]                        lane_ready,
    input  wire [1:0][TAG_W-1:0]             lane_tag,
    input  wire [1:0][LINE_W-1:0]            lane_data,
    input  wire [1:0][DXA_SMEM_ADDR_W-1:0]   lane_addr,
    input  wire [1:0][CL_OFF_BITS-1:0]       lane_boff,
    input  wire [1:0][CL_OFF_BITS:0]         lane_len,
    input  wire [1:0]                        lane_oob,
    input  wire [1:0]                        lane_last,
    input  wire [1:0][15:0]                  lane_krow,
    input  wire [1:0][15:0]                  lane_nbase,
    input  wire [1:0][CTX_W-1:0]             lane_ctx,

    // the running transfer's mode, and the contexts' state
    input  wire                              scatter,
    input  wire                              is_multicast,
    input  dxa_ctx_meta_t [CTXS-1:0]         ctx_meta,
    input  wire [CTXS-1:0]                   ctx_last,
    input  wire [CTXS-1:0]                   ctx_last2,

    // a line for the pend path (its fill pattern already in)
    output wire                              gen_valid,
    input  wire                              gen_ready,
    output wire [TAG_W-1:0]                  gen_tag,
    output wire [LINE_W-1:0]                 gen_data,
    output wire [DXA_SMEM_ADDR_W-1:0]        gen_addr,
    output wire [CL_OFF_BITS-1:0]            gen_boff,
    output wire [CL_OFF_BITS:0]              gen_len,
    output wire                              gen_last,
    output wire [15:0]                       gen_krow,
    output wire [15:0]                       gen_nbase,
    output wire [CTX_W-1:0]                  gen_ctx,

    // the row-write request: one or two half-row writes
    output wire                              wr_valid,
    input  wire                              wr_ready,
    output wire [ROW_W-1:0]                  wr_data,
    output wire [ROW_SIZE-1:0]               wr_byteen,
    output wire [ROW_ADDR_W-1:0]             wr_addr,     // banks of the low half
    output wire [ROW_ADDR_W-1:0]             wr_addr_hi,  // banks of the high half
    output wire                              wr_last,     // completes context wr_ctx
    output wire [CTX_W-1:0]                  wr_ctx,
    output wire                              wr_dual,     // two half-row writes

    // the written lines' tags (rel1 only beside rel0)
    output wire                              rel0_en,
    output wire [TAG_W-1:0]                  rel0_tag,
    output wire [CTX_W-1:0]                  rel0_ctx,
    output wire                              rel1_en,
    output wire [TAG_W-1:0]                  rel1_tag,
    output wire [CTX_W-1:0]                  rel1_ctx,

    // a write waited for its bank half
    output wire                              half_conflict
);
    localparam HALF_BYTES = ROW_SIZE / 2;
    localparam CHUNKS     = CL_SIZE / 16;
    `STATIC_ASSERT(ROW_SIZE == 2 * CL_SIZE, ("direct half-row writes need two lines to an LMEM row"))
    `STATIC_ASSERT(CTXS > 1, ("direct half-row writes need DXA_CONTEXTS > 1"))

    // ── C registers ──
    reg [1:0]                       c_v;
    reg [1:0][TAG_W-1:0]            c_tag;
    reg [1:0][LINE_W-1:0]           c_data;
    reg [1:0][DXA_SMEM_ADDR_W-1:0]  c_addr;
    reg [1:0][CL_OFF_BITS-1:0]      c_boff;
    reg [1:0][CL_OFF_BITS:0]        c_len;
    reg [1:0]                       c_last;
    reg [1:0][15:0]                 c_krow, c_nbase;
    reg [1:0][CTX_W-1:0]            c_ctx;
    reg [1:0]                       c_fast;

    // ── W registers ──
    reg [1:0]                       w_v;
    reg [1:0]                       w_half;
    reg [1:0][ROW_ADDR_W-1:0]       w_row;
    reg [1:0][LINE_W-1:0]           w_data;
    reg [1:0][TAG_W-1:0]            w_tag;
    reg [1:0][CTX_W-1:0]            w_ctx;

    // ── age: [x][y] = channel 1's line y is older than channel 0's line x
    // (x, y: 0 = W, 1 = C); lines captured in one cycle are equal, channel 0 first
    reg [1:0][1:0]                  old1_r;

    // ── the write: the older W first ──
    wire        f   = old1_r[0][0];     // channel of the first candidate
    wire        s   = ~f;
    wire        vf  = w_v[f];
    wire        vs  = w_v[s];
    wire        same_ctx  = (w_ctx[0] == w_ctx[1]);
    wire [1:0]  w_lst;
    for (genvar c = 0; c < 2; ++c) begin : g_lst
        assign w_lst[c] = ctx_last[w_ctx[c]];
    end
    wire        compat = (w_half[0] != w_half[1])
                      && (ctx_meta[w_ctx[0]].core_id == ctx_meta[w_ctx[1]].core_id)
                      && ~(~same_ctx && w_lst[0] && w_lst[1]);
    wire        pres_s = vs && (~vf || compat);
    wire [1:0]  pres = f ? {vf, pres_s} : {pres_s, vf};
    wire [1:0]  w_go = wr_ready ? pres : 2'b00;

    assign wr_valid = vf || vs;
    assign wr_dual  = (& pres);
    assign half_conflict = wr_ready && vf && vs && (w_half[0] == w_half[1]);

    // each bank half's writer
    wire [1:0] hv;     // half h is written
    wire [1:0] hsrc;   // its channel
    for (genvar h = 0; h < 2; ++h) begin : g_half
        wire by0 = pres[0] && (w_half[0] == 1'(h));
        wire by1 = pres[1] && (w_half[1] == 1'(h));
        assign hv[h]   = by0 || by1;
        assign hsrc[h] = by1;
        assign wr_data[h * LINE_W +: LINE_W]           = w_data[hsrc[h]];
        assign wr_byteen[h * HALF_BYTES +: HALF_BYTES] = {HALF_BYTES{hv[h]}};
    end
    // a half with no write takes the other half's row
    wire [ROW_ADDR_W-1:0] row_lo = w_row[hsrc[0]];
    wire [ROW_ADDR_W-1:0] row_hi = w_row[hsrc[1]];
    assign wr_addr    = hv[0] ? row_lo : row_hi;
    assign wr_addr_hi = hv[1] ? row_hi : row_lo;

    // completion: a pair of one context's last two lines, or one context's last line
    wire [CTX_W-1:0] lst_ctx = (pres[s] && w_lst[s] && ~same_ctx) ? w_ctx[s] : w_ctx[f];
    assign wr_last = wr_dual ? (same_ctx ? ctx_last2[w_ctx[0]] : (w_lst[0] || w_lst[1]))
                             : w_lst[pres[1]];
    assign wr_ctx  = wr_dual ? lst_ctx : w_ctx[pres[1]];

    wire one = (w_go != 2'b00);
    wire rel0_ch = w_go[f] ? f : s;
    assign rel0_en  = one;
    assign rel0_tag = w_tag[rel0_ch];
    assign rel0_ctx = w_ctx[rel0_ch];
    assign rel1_en  = (& w_go);
    assign rel1_tag = w_tag[s];
    assign rel1_ctx = w_ctx[s];

    // ── C → W (fast) or C → pend (generic) ──
    wire [1:0] move, gen_c;
    wire       gsel = (c_v[0] && ~c_fast[0]) ? ((c_v[1] && ~c_fast[1]) ? old1_r[1][1] : 1'b0) : 1'b1;
    assign gen_valid = (c_v[0] && ~c_fast[0]) || (c_v[1] && ~c_fast[1]);
    assign gen_tag   = c_tag[gsel];
    assign gen_data  = c_data[gsel];
    assign gen_addr  = c_addr[gsel];
    assign gen_boff  = c_boff[gsel];
    assign gen_len   = c_len[gsel];
    assign gen_last  = c_last[gsel];
    assign gen_krow  = c_krow[gsel];
    assign gen_nbase = c_nbase[gsel];
    assign gen_ctx   = c_ctx[gsel];

    wire [1:0][ROW_ADDR_W-1:0] p_row;
    wire [1:0]                 p_half;
    wire [1:0][LINE_W-1:0]     p_data;
    wire [1:0]                 cap;
    for (genvar c = 0; c < 2; ++c) begin : g_ch
        assign move[c]  = c_v[c] && c_fast[c] && (~w_v[c] || w_go[c]);
        assign gen_c[c] = gen_valid && gen_ready && (gsel == 1'(c));
        assign lane_ready[c] = ~c_v[c] || move[c] || gen_c[c];
        assign cap[c] = lane_valid[c] && lane_ready[c];

        // place the line at its row half
        wire [ROW_ADDR_W-1:0] row = ROW_ADDR_W'(c_addr[c] >> `CLOG2(ROW_SIZE));
        wire hl = c_addr[c][CL_OFF_BITS];
    `ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        wire [2:0] key = (ctx_meta[c_ctx[c]].swizzle == 2'd3) ? 3'(row) : 3'd0;
    `else
        wire [2:0] key = 3'd0;
    `endif
        assign p_row[c]  = row;
        assign p_half[c] = hl ^ key[2];
        for (genvar j = 0; j < CHUNKS; ++j) begin : g_chunk
            wire [1:0] sj = 2'(j) ^ key[1:0];
            assign p_data[c][j * 128 +: 128] = c_data[c][sj * 128 +: 128];
        end
    end

    // fill pattern of an out-of-bounds line, and the fast test
    wire [1:0][LINE_W-1:0] in_data;
    wire [1:0]             in_fast;
    for (genvar l = 0; l < 2; ++l) begin : g_in
        wire [LINE_W-1:0] fill_rep;
        for (genvar i = 0; i < CL_SIZE / 4; ++i) begin : g_fill
            assign fill_rep[i*32 +: 32] = ctx_meta[lane_ctx[l]].cfill;
        end
        assign in_data[l] = lane_oob[l] ? fill_rep : lane_data[l];
        assign in_fast[l] = ~scatter && ~is_multicast
            && (lane_len[l] == (CL_OFF_BITS+1)'(CL_SIZE)) && (lane_boff[l] == '0)
            && (lane_addr[l][CL_OFF_BITS-1:0] == '0);
    end

    // age of the next contents: a held line keeps its relation, a captured
    // line is younger than every held line, and two captured lines are equal
    // src: 0 = held W, 1 = held C, 2 = captured
    wire [1:0] sw0 = move[0] ? 2'd1 : 2'd0;
    wire [1:0] sc0 = cap[0]  ? 2'd2 : 2'd1;
    wire [1:0] sw1 = move[1] ? 2'd1 : 2'd0;
    wire [1:0] sc1 = cap[1]  ? 2'd2 : 2'd1;
    function automatic logic older1(input logic [1:0] x, input logic [1:0] y, input logic [1:0][1:0] o);
        if (y == 2'd2) begin
            older1 = 1'b0;
        end else if (x == 2'd2) begin
            older1 = 1'b1;
        end else begin
            older1 = o[x[0]][y[0]];
        end
    endfunction

    always @(posedge clk) begin
        if (reset) begin
            c_v    <= '0;
            w_v    <= '0;
            old1_r <= '0;
        end else begin
            for (integer c = 0; c < 2; ++c) begin
                if (cap[c]) begin
                    c_v[c] <= 1'b1;
                end else if (move[c] || gen_c[c]) begin
                    c_v[c] <= 1'b0;
                end
                if (move[c]) begin
                    w_v[c] <= 1'b1;
                end else if (w_go[c]) begin
                    w_v[c] <= 1'b0;
                end
            end
            old1_r[0][0] <= older1(sw0, sw1, old1_r);
            old1_r[0][1] <= older1(sw0, sc1, old1_r);
            old1_r[1][0] <= older1(sc0, sw1, old1_r);
            old1_r[1][1] <= older1(sc0, sc1, old1_r);
        end
        for (integer c = 0; c < 2; ++c) begin
            if (cap[c]) begin
                c_tag[c]   <= lane_tag[c];
                c_data[c]  <= in_data[c];
                c_addr[c]  <= lane_addr[c];
                c_boff[c]  <= lane_boff[c];
                c_len[c]   <= lane_len[c];
                c_last[c]  <= lane_last[c];
                c_krow[c]  <= lane_krow[c];
                c_nbase[c] <= lane_nbase[c];
                c_ctx[c]   <= lane_ctx[c];
                c_fast[c]  <= in_fast[c];
            end
            if (move[c]) begin
                w_half[c] <= p_half[c];
                w_row[c]  <= p_row[c];
                w_data[c] <= p_data[c];
                w_tag[c]  <= c_tag[c];
                w_ctx[c]  <= c_ctx[c];
            end
        end
    end

    `RUNTIME_ASSERT(~(c_v[0] && c_fast[0] && (c_addr[0][CL_OFF_BITS-1:0] != '0)), ("%t: *** DXA half_wr: unaligned fast line", $time))

endmodule
