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

// A fetch slice's L0 instruction cache, between the slice's fetch and its
// icache port: LINES lines in two-way sets, each filled in BEATS L1 reads.
// It takes the fetch from VX_fetch's request register and answers a hit the
// next cycle from the registered read of the line data. A miss asks the L1 for its line,
// the fetch's beat first, which answers the fetch as it arrives; a word hits
// once its beat is in. A miss replaces its set's least recently used way, or
// the other way while that one has beats in flight; with both in flight it
// waits, as does a fetch that needs a beat in flight: the L1 answers every read
// and the L0 takes every response, so the wait ends. Two ways keep code larger
// than the L0 from evicting itself on every fetch. Nothing is fetched that a
// warp did not ask for, so under virtual memory no access reaches a page the
// kernel does not run on.
// Modelled by: sim/simx/icache_l0.cpp
module VX_icache_l0 import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter LINES      = 32,
    parameter LINE_SIZE  = 64,
    // L1 reads per line fill; the L1 word is LINE_SIZE / BEATS
    parameter BEATS      = 4,
    // the fetch side's word, in bytes
    parameter WORD_SIZE  = 4,
    // the fetch side's tag; its bit 0 marks the core's cache-flush response
    parameter TAG_WIDTH  = 8,
    // predecode bits per fetch word: the requester computes them for each word
    // of a beat as it comes in, and they return with the word (0: none)
    parameter PD_WIDTH   = 0,
    parameter CORE_ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(WORD_SIZE),
    parameter MEM_ADDR_WIDTH  = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(LINE_SIZE / BEATS),
    parameter MEM_TAG_WIDTH   = TAG_WIDTH + `CLOG2(LINES) + `CLOG2(LINE_SIZE / WORD_SIZE) + 1
) (
    input  wire             clk,
    input  wire             reset,

    // the L1 is being invalidated
    input  wire             flush,

    VX_mem_bus_if.slave     core_bus_if,
    VX_mem_bus_if.master    mem_bus_if,

    // the predecode of the words of mem_bus_if's beat, and of core_bus_if's word
    input  wire [`UP((LINE_SIZE / BEATS / WORD_SIZE) * PD_WIDTH)-1:0] mem_rsp_pd,
    output wire [`UP(PD_WIDTH)-1:0] core_rsp_pd
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam BEAT_SIZE = LINE_SIZE / BEATS;
    localparam WPB    = BEAT_SIZE / WORD_SIZE;
    localparam WBW    = `CLOG2(WPB);
    localparam WBW_W  = `UP(WBW);
    localparam BW     = `CLOG2(BEATS);
    localparam BW_W   = `UP(BW);
    localparam WSELW  = BW + WBW;
    localparam NW     = `CLOG2(LINES);
    localparam NS     = NW - 1;
    localparam SETS   = LINES / 2;
    localparam LADDRW = CORE_ADDR_WIDTH - WSELW;
    localparam TW     = LADDRW - NS;
    localparam INFO_W = 1 + NW + WSELW;
    localparam CTAG_W = TAG_WIDTH - 1;
    localparam REQ_W  = CORE_ADDR_WIDTH + TAG_WIDTH;

    `STATIC_ASSERT ((LINES >= 4) && (LINES == (1 << NW)), ("invalid parameter: LINES=%0d", LINES))
    `STATIC_ASSERT ((BEATS >= 1) && (BEATS == (1 << BW)), ("invalid parameter: BEATS=%0d", BEATS))
    `STATIC_ASSERT ((WPB >= 1) && (WPB == (1 << WBW)), ("invalid parameter: LINE_SIZE=%0d", LINE_SIZE))
    `STATIC_ASSERT (MEM_ADDR_WIDTH == (CORE_ADDR_WIDTH - WBW), ("invalid parameter"))
    `STATIC_ASSERT (MEM_TAG_WIDTH == (TAG_WIDTH + INFO_W), ("invalid parameter"))

    `UNUSED_VAR ({core_bus_if.req_data.rw, core_bus_if.req_data.data, core_bus_if.req_data.byteen, core_bus_if.req_data.attr})

    // The fetch, held here while the L0 cannot take it; the ready is registered,
    // so the fetch's request handshake does not wait on the lookup.
    wire                       r_valid;
    wire [CORE_ADDR_WIDTH-1:0] r_addr;
    wire [TAG_WIDTH-1:0]       r_tag;
    wire                       r_take;
    VX_bypass_buffer #(
        .DATAW (REQ_W)
    ) req_in (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (core_bus_if.req_valid),
        .ready_in  (core_bus_if.req_ready),
        .data_in   ({core_bus_if.req_data.addr, core_bus_if.req_data.tag}),
        .data_out  ({r_addr, r_tag}),
        .ready_out (r_take),
        .valid_out (r_valid)
    );
    `UNUSED_VAR (r_tag[0])

    // the fetch's line, set, tag, beat and word
    wire [LADDRW-1:0] r_line = r_addr[WSELW +: LADDRW];
    wire [NS-1:0]     r_set  = r_line[NS-1:0];
    wire [TW-1:0]     r_ltag = r_line[NS +: TW];
    wire [WSELW-1:0]  r_wsel = r_addr[WSELW-1:0];
    wire [BW_W-1:0]   r_beat;
    if (BEATS > 1) begin : g_r_beat
        assign r_beat = r_wsel[WBW +: BW];
    end else begin : g_r_beat1
        assign r_beat = '0;
    end

    // a way, indexed {set, way}, is allocated to a line (valid, tag) and holds
    // the beats that are in (bvalid); one not in is in flight. A set's lru is
    // the way it replaces next.
    reg [LINES-1:0]            l0_valid;
    reg [LINES-1:0][TW-1:0]    l0_tag;
    reg [LINES-1:0][BEATS-1:0] l0_bvalid;
    reg [SETS-1:0]             l0_lru;
    wire [LINES-1:0] l0_pend;
    for (genvar i = 0; i < LINES; ++i) begin : g_pend
        assign l0_pend[i] = ~(&l0_bvalid[i]);
    end

    // both ways are looked up side by side
    wire [1:0] r_match, r_bhit, r_pend;
    for (genvar w = 0; w < 2; ++w) begin : g_way
        wire [NW-1:0] idx = {r_set, 1'(w)};
        assign r_match[w] = l0_valid[idx] && (l0_tag[idx] == r_ltag);
        assign r_bhit[w]  = l0_bvalid[idx][r_beat];
        assign r_pend[w]  = l0_pend[idx];
    end
    wire          r_line_hit = (| r_match);
    wire          r_hway     = r_match[1];
    wire [NW-1:0] r_hidx     = {r_set, r_hway};
    wire          r_hit      = (| (r_match & r_bhit));

    // the way a miss refills: the lru one unless its beats are in flight; with
    // both in flight there is none
    wire          r_lru   = l0_lru[r_set];
    wire          r_vway  = r_lru ? ~r_pend[1] : r_pend[0];
    wire [NW-1:0] r_vidx  = {r_set, r_vway};
    wire          r_vfree = ~(& r_pend);

    // the response: a beat, or the core's cache-flush response, which the L0
    // drops; the fetch's beat (fwd) answers it
    wire              rsp_flush = mem_bus_if.rsp_data.tag[0];
    wire [INFO_W-1:0] rsp_info  = mem_bus_if.rsp_data.tag[1 +: INFO_W];
    wire [CTAG_W-1:0] rsp_ctag  = mem_bus_if.rsp_data.tag[1 + INFO_W +: CTAG_W];
    wire [WSELW-1:0]  i_wsel    = rsp_info[WSELW-1:0];
    wire [NW-1:0]     i_idx     = rsp_info[WSELW +: NW];
    wire              i_fwd     = rsp_info[WSELW + NW];
    wire [BW_W-1:0]   i_beat;
    if (BEATS > 1) begin : g_i_beat
        assign i_beat = i_wsel[WBW +: BW];
    end else begin : g_i_beat1
        assign i_beat = '0;
    end
    wire [WPB-1:0][WORD_SIZE*8-1:0] rsp_words = mem_bus_if.rsp_data.data;

    // the fetch's and the response's word in its beat
    wire [WBW_W-1:0] r_wofs, i_wofs;
    if (WPB > 1) begin : g_wofs
        assign r_wofs = r_wsel[WBW-1:0];
        assign i_wofs = i_wsel[WBW-1:0];
    end else begin : g_wofs1
        assign r_wofs = '0;
        assign i_wofs = '0;
    end

    // The response stage: one registered entry, a hit's word from the data
    // RAM's registered read, a fill's from its own register. A fill goes first,
    // so the shared response port never waits on a hit; a beat that answers
    // no fetch does not use the stage.
    reg                   out_valid_r;
    reg [TAG_WIDTH-1:0]   out_tag_r;
    reg                   out_ram_r;
    reg [WBW_W-1:0]       out_wofs_r;
    reg [WORD_SIZE*8-1:0] out_word_r;
    wire out_free   = ~out_valid_r || core_bus_if.rsp_ready;
    wire beat_valid = mem_bus_if.rsp_valid && ~rsp_flush;
    wire fill_valid = beat_valid && i_fwd;
    wire beat_take  = beat_valid && (~i_fwd || out_free);
    wire fill_take  = fill_valid && out_free;
    wire hit_take   = r_valid && r_hit && ~fill_valid && out_free;
    assign mem_bus_if.rsp_ready = ~fill_valid || out_free;
    `UNUSED_VAR (rsp_flush && mem_bus_if.rsp_ready)

    // a flush clears valid, so a beat that returns after it is not installed
    wire install = beat_take && l0_valid[i_idx];

    // A beat is read only once it is in, and written only as it comes in, so no
    // row is read and written on the same edge.
    wire [NW+BW-1:0] ram_waddr, ram_raddr;
    if (BEATS > 1) begin : g_ram_addr
        assign ram_waddr = {i_idx, i_beat};
        assign ram_raddr = {r_hidx, r_beat};
    end else begin : g_ram_addr1
        assign ram_waddr = i_idx;
        assign ram_raddr = r_hidx;
    end
    // a row holds the beat's words, then their predecode bits
    localparam PDW = WPB * PD_WIDTH;
    wire [WPB-1:0][WORD_SIZE*8-1:0] rd_row;
    wire [`UP(PDW)-1:0] rd_pd;
    wire [BEAT_SIZE*8+PDW-1:0] ram_wdata, ram_rdata;
    if (PD_WIDTH != 0) begin : g_ram_pd
        assign ram_wdata = {mem_rsp_pd, mem_bus_if.rsp_data.data};
        assign rd_pd     = ram_rdata[BEAT_SIZE*8 +: PDW];
    end else begin : g_ram_no_pd
        assign ram_wdata = mem_bus_if.rsp_data.data;
        assign rd_pd     = '0;
        `UNUSED_VAR (mem_rsp_pd)
    end
    assign rd_row = ram_rdata[BEAT_SIZE*8-1:0];
    VX_dp_ram #(
        .DATAW    (BEAT_SIZE * 8 + PDW),
        .SIZE     (LINES * BEATS),
        .OUT_REG  (1),
        .RDW_MODE ("R")
    ) data_ram (
        .clk   (clk),
        .reset (reset),
        .read  (hit_take),
        .write (install),
        .wren  (1'b1),
        .waddr (ram_waddr),
        .wdata (ram_wdata),
        .raddr (ram_raddr),
        .rdata (ram_rdata)
    );

    always @(posedge clk) begin
        if (reset) begin
            out_valid_r <= 1'b0;
        end else if (out_free) begin
            out_valid_r <= fill_take || hit_take;
        end
        if (out_free) begin
            out_ram_r  <= ~fill_valid;
            out_tag_r  <= fill_valid ? {rsp_ctag, 1'b0} : r_tag;
            out_wofs_r <= r_wofs;
            out_word_r <= rsp_words[i_wofs];
        end
    end

    assign core_bus_if.rsp_valid     = out_valid_r;
    assign core_bus_if.rsp_data.tag  = out_tag_r;
    assign core_bus_if.rsp_data.data = out_ram_r ? rd_row[out_wofs_r] : out_word_r;

    if (PD_WIDTH != 0) begin : g_out_pd
        wire [WPB-1:0][PD_WIDTH-1:0] rsp_pds = mem_rsp_pd;
        wire [WPB-1:0][PD_WIDTH-1:0] rd_pds  = rd_pd;
        reg [PD_WIDTH-1:0] out_pd_r;
        always @(posedge clk) begin
            if (out_free) begin
                out_pd_r <= rsp_pds[i_wofs];
            end
        end
        assign core_rsp_pd = out_ram_r ? rd_pds[out_wofs_r] : out_pd_r;
    end else begin : g_out_no_pd
        `UNUSED_VAR (rd_pd)
        assign core_rsp_pd = '0;
    end

    // A miss asks the L1 for its line, the fetch's beat first, unless both of
    // its set's ways have beats in flight; the line's other beats follow, one a
    // cycle, and the next miss waits for them to leave.
    wire mreq_ready;
    wire seq_busy;
    wire miss_req  = r_valid && ~r_line_hit && r_vfree;
    wire miss_fire = miss_req && ~seq_busy && mreq_ready;
    assign r_take  = hit_take || miss_fire;

    wire                      breq_valid;
    wire [MEM_ADDR_WIDTH-1:0] breq_addr;
    wire [MEM_TAG_WIDTH-1:0]  breq_tag;

    if (BEATS > 1) begin : g_seq
        reg              seq_busy_r;
        reg [BW-1:0]     seq_left;
        reg [BW-1:0]     seq_beat;
        reg [LADDRW-1:0] seq_line;
        reg [NW-1:0]     seq_idx;
        wire seq_fire = seq_busy_r && mreq_ready;
        always @(posedge clk) begin
            if (reset) begin
                seq_busy_r <= 1'b0;
            end else if (miss_fire) begin
                seq_busy_r <= 1'b1;
            end else if (seq_fire && (seq_left == BW'(1))) begin
                seq_busy_r <= 1'b0;
            end
            if (miss_fire) begin
                seq_left <= BW'(BEATS - 1);
                seq_beat <= r_beat + BW'(1);
                seq_line <= r_line;
                seq_idx  <= r_vidx;
            end else if (seq_fire) begin
                seq_left <= seq_left - BW'(1);
                seq_beat <= seq_beat + BW'(1);
            end
        end
        assign seq_busy   = seq_busy_r;
        assign breq_valid = seq_busy_r || miss_req;
        assign breq_addr  = seq_busy_r ? {seq_line, seq_beat} : r_addr[WBW +: MEM_ADDR_WIDTH];
        wire [WSELW-1:0] seq_wsel = WSELW'(seq_beat) << WBW;
        assign breq_tag   = seq_busy_r ? {CTAG_W'(0), 1'b0, seq_idx, seq_wsel, 1'b0}
                                       : {r_tag[TAG_WIDTH-1:1], 1'b1, r_vidx, r_wsel, 1'b0};
    end else begin : g_no_seq
        assign seq_busy   = 1'b0;
        assign breq_valid = miss_req;
        assign breq_addr  = r_addr[WBW +: MEM_ADDR_WIDTH];
        assign breq_tag   = {r_tag[TAG_WIDTH-1:1], 1'b1, r_vidx, r_wsel, 1'b0};
    end

    VX_elastic_buffer #(
        .DATAW   (MEM_ADDR_WIDTH + MEM_TAG_WIDTH),
        .SIZE    (2),
        .OUT_REG (1)
    ) req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (breq_valid),
        .ready_in  (mreq_ready),
        .data_in   ({breq_addr, breq_tag}),
        .data_out  ({mem_bus_if.req_data.addr, mem_bus_if.req_data.tag}),
        .valid_out (mem_bus_if.req_valid),
        .ready_out (mem_bus_if.req_ready)
    );

    assign mem_bus_if.req_data.rw     = 1'b0;
    assign mem_bus_if.req_data.data   = '0;
    assign mem_bus_if.req_data.byteen = '1;
    assign mem_bus_if.req_data.attr   = '0;

    always @(posedge clk) begin
        if (reset) begin
            l0_bvalid <= '1;
        end else begin
            if (beat_take) begin
                l0_bvalid[i_idx][i_beat] <= 1'b1;
            end
            if (miss_fire) begin
                l0_bvalid[r_vidx] <= '0;
            end
        end
        if (reset) begin
            l0_lru <= '0;
        end else if (miss_fire) begin
            l0_lru[r_set] <= ~r_vway;
        end else if (hit_take) begin
            l0_lru[r_set] <= ~r_hway;
        end
        if (reset || flush) begin
            l0_valid <= '0;
        end else if (miss_fire) begin
            l0_valid[r_vidx] <= 1'b1;
        end
        if (miss_fire) begin
            l0_tag[r_vidx] <= r_ltag;
        end
    end

    `RUNTIME_ASSERT(~beat_take || ~l0_bvalid[i_idx][i_beat], ("%t: %s: a beat returned that was not requested", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~(miss_fire && beat_take && (i_idx == r_vidx)), ("%t: %s: a way was refilled as its beat returned", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~(r_valid && (& r_match)), ("%t: %s: a line is in both ways of its set", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~core_bus_if.req_valid || ~core_bus_if.req_data.rw, ("%t: %s: a write reached the L0", $time, INSTANCE_ID))

endmodule
