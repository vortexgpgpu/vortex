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

// NUM_WARPS is the number of warps this unit fetches for; their ids arrive in
// the low bits of schedule_if.data.wid and leave the same way on fetch_if.
module VX_fetch import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_WARPS = `VX_CFG_NUM_WARPS
) (
    `SCOPE_IO_DECL

    input  wire             clk,
    input  wire             reset,

`ifdef PERF_ENABLE
    output fetch_perf_t     fetch_perf,
`endif

    // Icache interface
    VX_mem_bus_if.master    icache_bus_if,
    // the icache is being invalidated: so is the L0
    input wire              icache_flush,
    // decode found a stalling instruction that an L0 burst ran past
    input wire              burst_kill,
    // per warp: its ibuffer has a free slot (registered); a burst takes one
    // as it is made, or gives it back when decode drops its instruction
    input wire [NUM_WARPS-1:0] ibuf_free,
    output wire [NUM_WARPS-1:0] burst_take,
    output wire [NUM_WARPS-1:0] burst_refund,

    // inputs
    VX_schedule_if.slave    schedule_if,

    // outputs
    VX_fetch_if.master      fetch_if
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_VAR (reset)

    localparam WID_W = `LOG2UP(NUM_WARPS);
    `STATIC_ASSERT (WID_W == ICACHE_TAG_ID_BITS, ("invalid parameter"))

    wire [WID_W-1:0] sched_wid = schedule_if.data.wid[WID_W-1:0];
    if (NW_WIDTH > WID_W) begin : g_sched_wid_unused
        `UNUSED_VAR (schedule_if.data.wid[NW_WIDTH-1:WID_W])
    end

    wire icache_req_valid;
    wire icache_req_ready;
    wire [ICACHE_ADDR_WIDTH-1:0] icache_req_addr;
    // Width matches the elastic_buffer payload below — the per-port
    // tag bits VX_mem_bus_arb adds downstream live in ICACHE_TAG_WIDTH but
    // are not driven by this stage.
    wire [ICACHE_FETCH_TAG_WIDTH-1:0] icache_req_tag;
    wire [WID_W-1:0]             icache_req_wid;
    wire [UUID_WIDTH-1:0]        icache_req_uuid;
    // an L0 prefetch: no warp waits for it
    wire                         icache_req_pf;

    wire [UUID_WIDTH-1:0]   rsp_uuid;
    wire [PC_BITS-1:0]      rsp_PC;
    wire [`VX_CFG_NUM_THREADS-1:0] rsp_tmask;
    wire [WID_W-1:0]        req_tag;
    wire [WID_W-1:0]        rsp_tag;
    wire [NCTA_WIDTH-1:0]   rsp_cta_id;

    wire icache_req_fire = icache_req_valid && icache_req_ready;

    assign req_tag = sched_wid;

    // the prefetch field: {issue tick, icache prefetch, prefetch}
    localparam PFB_W = (ICACHE_FETCH_PF_BITS != 0) ? ICACHE_FETCH_PF_BITS : 1;
    wire rsp_pf;
    wire [PFB_W-1:0] rsp_pfb;
    if (ICACHE_FETCH_PF_BITS != 0) begin : g_rsp_pf
        assign {rsp_uuid, rsp_pfb, rsp_tag} = icache_bus_if.rsp_data.tag;
    end else begin : g_rsp_no_pf
        assign {rsp_uuid, rsp_tag} = icache_bus_if.rsp_data.tag;
        assign rsp_pfb = '0;
    end
    assign rsp_pf = rsp_pfb[0];

    VX_dp_ram #(
        .DATAW (PC_BITS + `VX_CFG_NUM_THREADS + NCTA_WIDTH),
        .SIZE  (NUM_WARPS),
        .RDW_MODE ("R"),
        .LUTRAM (1)
    ) tag_store (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (icache_req_fire && ~icache_req_pf),
        .wren  (1'b1),
        .waddr (req_tag),
        .wdata ({schedule_if.data.PC, schedule_if.data.tmask, schedule_if.data.cta_id}),
        .raddr (rsp_tag),
        .rdata ({rsp_PC, rsp_tmask, rsp_cta_id})
    );

    `RUNTIME_ASSERT((!schedule_if.valid || schedule_if.data.PC != 0),
        ("invalid PC=0x%0h, wid=%0d, tmask=%b (#%0d)", to_fullPC(schedule_if.data.PC), schedule_if.data.wid, schedule_if.data.tmask, schedule_if.data.uuid))

`ifdef VX_CFG_EXT_C_ENABLE
    `UNUSED_VAR (icache_flush)
    `UNUSED_VAR (burst_kill)
    `UNUSED_VAR (ibuf_free)
    assign burst_take   = '0;
    assign burst_refund = '0;
    `UNUSED_VAR (rsp_pf)
    `UNUSED_VAR (rsp_pfb)
    assign icache_req_pf = 1'b0;
    // ------------------------------------------------------------------------
    // RVC path: VX_decompressor + follow-up request mux
    // ------------------------------------------------------------------------

    wire [PC_BITS-1:0]      icache_req_PC;
    wire [`VX_CFG_NUM_THREADS-1:0] icache_req_tmask;
    wire [WID_W-1:0]        rsp_wid;

    wire                    follow_req_valid;
    wire [PC_BITS-1:0]      follow_req_PC;
    wire [`VX_CFG_NUM_THREADS-1:0] follow_req_tmask;
    wire [WID_W-1:0]        follow_req_wid;
    wire [UUID_WIDTH-1:0]   follow_req_uuid;

    wire sched_buffered_match;
    wire sched_buffered;
    assign rsp_wid = rsp_tag;

    // One-outstanding-per-warp (Invariant B): a warp with an icache request in
    // flight must not issue another, else its two responses alias the single
    // tag_store slot. Set on request fire, cleared on response fire.
    reg [NUM_WARPS-1:0] inflight;
    wire icache_rsp_fire = icache_bus_if.rsp_valid && icache_bus_if.rsp_ready;
    always @(posedge clk) begin
        if (reset) begin
            inflight <= '0;
        end else begin
            for (int w = 0; w < NUM_WARPS; ++w) begin
                if (icache_req_fire && (icache_req_wid == WID_W'(w)))
                    inflight[w] <= 1'b1;
                else if (icache_rsp_fire && (rsp_wid == WID_W'(w)))
                    inflight[w] <= 1'b0;
            end
        end
    end
    `UNUSED_VAR (icache_req_tmask)

    // ibuffer occupancy is already gated by VX_warp_sched (schedule_warps
    // masks out warps with full ibufs), so schedule_if.valid implies space.
    // Suppress with the UNGATED sched_buffered (not the st0-gated match): a
    // word already in the decompressor buffer must never be re-fetched, even
    // while stage 0 is stalled, else the icache returns a duplicate word.
    // NOTE: do NOT gate on inflight/BUF_32HI here — the scheduler stalls a warp
    // from schedule until decode, so it never re-presents an in-flight or
    // mid-straddle warp on its own; de-asserting ready for such a warp would
    // instead wedge the (non-rotating) scheduler on it. One-outstanding is thus
    // enforced by the scheduler's stall, not by this suppression.
    wire sched_req_valid = schedule_if.valid && ~sched_buffered;

    // Follow-up has priority; scheduler PC otherwise. Address is 4-byte
    // aligned (the decompressor uses PC[1] to select halfword).
    assign icache_req_valid = follow_req_valid || sched_req_valid;
    assign icache_req_PC    = follow_req_valid ? follow_req_PC    : schedule_if.data.PC;
    assign icache_req_tmask = follow_req_valid ? follow_req_tmask : schedule_if.data.tmask;
    assign icache_req_wid   = follow_req_valid ? follow_req_wid   : sched_wid;
    assign icache_req_uuid  = follow_req_valid ? follow_req_uuid  : schedule_if.data.uuid;
    // NOTE: bind the full PC to a net before part-selecting — Vivado synthesis
    // rejects a bit-select applied directly to a function-call result.
    wire [`VX_CFG_XLEN-1:0] icache_req_full_pc = to_fullPC(icache_req_PC);
    assign icache_req_addr  = icache_req_full_pc[ICACHE_ADDR_WIDTH+1 : 2];
    assign icache_req_tag   = {icache_req_uuid, icache_req_wid};
    // The icache is word-addressed: PC[1:0] (sub-word) is intentionally
    // dropped from icache_req_addr.
    `UNUSED_VAR (icache_req_full_pc)

    // Scheduler is "ready" when icache accepts the request OR when the
    // decompressor already has the data buffered.
    assign schedule_if.ibuf_pop = fetch_if.ibuf_pop;
    // Ack only when the scheduler request actually fires (not merely when the
    // icache is ready) — with the added inflight/BUF_32HI suppression a bare
    // icache_req_ready would falsely retire a suppressed request.
    assign schedule_if.ready = (sched_req_valid && ~follow_req_valid && icache_req_ready)
                             || sched_buffered_match;

    VX_decompressor #(
        .INSTANCE_ID (INSTANCE_ID),
        .NUM_WARPS   (NUM_WARPS)
    ) decompressor (
        .clk                  (clk),
        .reset                (reset),
        .sched_valid          (schedule_if.valid),
        .sched_PC             (schedule_if.data.PC),
        .sched_tmask          (schedule_if.data.tmask),
        .sched_cta_id         (schedule_if.data.cta_id),
        .sched_wid            (sched_wid),
        .sched_buffered_match (sched_buffered_match),
        .sched_buffered       (sched_buffered),
        .inflight             (inflight),
        .rsp_valid            (icache_bus_if.rsp_valid),
        .rsp_word             (icache_bus_if.rsp_data.data),
        .rsp_PC               (rsp_PC),
        .rsp_tmask            (rsp_tmask),
        .rsp_cta_id           (rsp_cta_id),
        .rsp_wid              (rsp_wid),
        .rsp_uuid             (rsp_uuid),
        .rsp_ready            (icache_bus_if.rsp_ready),
        .follow_req_valid     (follow_req_valid),
        .follow_req_PC        (follow_req_PC),
        .follow_req_tmask     (follow_req_tmask),
        .follow_req_wid       (follow_req_wid),
        .follow_req_uuid      (follow_req_uuid),
        .fetch_if             (fetch_if)
    );

`else // !VX_CFG_EXT_C_ENABLE
    // ------------------------------------------------------------------------
    // Direct path (no RVC): scheduler PC → L0 or icache request → fetch_if.
    // ------------------------------------------------------------------------

    localparam PC_LSB    = `VX_CFG_XLEN - PC_BITS;
    localparam FW_WORDS  = ICACHE_WORD_SIZE / 4;
    localparam FW_WORDSW = `CLOG2(FW_WORDS);

    wire [ICACHE_ADDR_WIDTH-1:0] sched_line = schedule_if.data.PC[`CLOG2(ICACHE_WORD_SIZE)-PC_LSB +: ICACHE_ADDR_WIDTH];
    assign icache_req_wid   = sched_wid;
    assign icache_req_uuid  = schedule_if.data.uuid;
    assign schedule_if.ibuf_pop = fetch_if.ibuf_pop;

    // the instruction at a PC in a fetch word
    wire [31:0] rsp_instr;
    if (FW_WORDS > 1) begin : g_rsp_words
        assign rsp_instr = icache_bus_if.rsp_data.data[rsp_PC[2-PC_LSB +: FW_WORDSW] * 32 +: 32];
    end else begin : g_rsp_word
        assign rsp_instr = icache_bus_if.rsp_data.data[0 +: 32];
    end

    if (ICACHE_L0_LINES != 0) begin : g_l0
        // L0: whole icache lines, fully associative, replaced round-robin.
        // Decode reads only a two-entry output buffer, and every handshake into
        // it is registered: a hit enters when the buffer holds at most one entry,
        // no fetch response waits and the front is not bursting; a response
        // enters while the buffer is not full. Once delivered, the front entry
        // becomes the next instruction (a burst), into the next line too when
        // the L0 holds it, up to BURST of them, its warp kept locked; decode
        // drops the one behind a stalling instruction. One prefetch of the next
        // line is in flight at a time, sent in a cycle no fetch misses. Below
        // it, an icache prefetch asks for the line IPF_DIST past the one a
        // fetch or burst enters, and its response is dropped: it streams
        // straight-line code larger than the icache. It runs only while recent
        // prefetches came back late (two or more 16-cycle ticks), i.e. missed
        // the icache. A vx_rwin or vx_rpfx fuses with the next word of its
        // line, whatever its alignment.
        localparam N     = ICACHE_L0_LINES;
        localparam NWW   = `LOG2UP(N);
        localparam BURST = 16;
        localparam BW    = `CLOG2(BURST);
        localparam IPF_DIST = 4;
        localparam AW    = ICACHE_ADDR_WIDTH;
        `STATIC_ASSERT (ICACHE_WORD_SIZE == ICACHE_LINE_SIZE, ("the L0 fetches whole lines"))

        typedef struct packed {
            logic [31:0]                   instr;
            logic [31:0]                   instr2;
            logic [PC_BITS-1:0]            PC;
            logic [`VX_CFG_NUM_THREADS-1:0] tmask;
            logic [NCTA_WIDTH-1:0]         cta_id;
            logic [WID_W-1:0]              wid;
            logic [UUID_WIDTH-1:0]         uuid;
            logic [NWW-1:0]                way;
            logic                          nx;
            logic [NWW-1:0]                nxway;
            logic [BW-1:0]                 burst;
            logic                          cont;
        } l0_entry_t;

        reg [N-1:0]                         l0_valid;
        reg [N-1:0][AW-1:0]                 l0_tag;
        reg [NWW-1:0]                       l0_victim;

        reg [1:0]                           ob_valid_r;
        l0_entry_t [1:0]                    ob_r;

        reg                                 pf_want_r, pf_inflight_r;
        reg [AW-1:0]                        pf_want_line_r, pf_line_r;
        // the icache prefetch wanted next, the last two sent, and how recently
        // a prefetch missed the icache
        reg                                 ipf_want_r;
        reg [AW-1:0]                        ipf_line_r;
        reg [1:0]                           ipf_sent_v_r;
        reg [1:0][AW-1:0]                   ipf_sent_r;
        reg [1:0]                           ipf_conf_r;
        reg [7:0]                           tick_r;
        // a scheduled fetch hit but could not enter the buffer last cycle: a
        // burst yields to it
        reg                                 hit_waited_r;

        // the front entry: its line, its next instruction, and whether it bursts
        wire [AW-1:0]        front_line = ob_r[0].PC[`CLOG2(ICACHE_WORD_SIZE)-PC_LSB +: AW];
        wire [FW_WORDSW-1:0] front_idx  = ob_r[0].PC[2-PC_LSB +: FW_WORDSW];
        wire front_fused = (ob_r[0].instr[6:0] == INST_EXT3)
                        && ((ob_r[0].instr[31:25] == 7'h01) || (ob_r[0].instr[31:25] == 7'h02))
                        && (ob_r[0].instr2 != 32'd0)
                        && ~((ob_r[0].instr2[6:0] == INST_EXT3)
                          && ((ob_r[0].instr2[31:25] == 7'h01) || (ob_r[0].instr2[31:25] == 7'h02)));
        wire [FW_WORDSW:0] front_next = {1'b0, front_idx} + (front_fused ? (FW_WORDSW+1)'(2) : (FW_WORDSW+1)'(1));
        wire front_way_ok = l0_valid[ob_r[0].way] && (l0_tag[ob_r[0].way] == front_line);
        // a burst past the line's end continues in the next line when the L0
        // holds it, and asks for the one after it as a fetch would. Whether it
        // does, and in which way, is looked up when the entry is written (nx,
        // nxway), so the burst decision has no tag compare.
        wire front_cross = front_next[FW_WORDSW];
        wire [AW-1:0] front_line_nx  = front_line + AW'(1);
        wire [AW-1:0] front_line_nx2 = front_line + AW'(2);
        wire [N-1:0] cross2_match;
        for (genvar i = 0; i < N; ++i) begin : g_cross_match
            assign cross2_match[i] = l0_valid[i] && (l0_tag[i] == front_line_nx2);
        end
        wire [NWW-1:0] cross2_way;
        VX_onehot_encoder #(.N (N)) cross2_enc (.data_in (cross2_match), .data_out (cross2_way), `UNUSED_PIN (valid_out));
        wire front_burst  = ob_valid_r[0] && front_way_ok && (~front_cross || ob_r[0].nx)
                         && (ob_r[0].burst != BW'(BURST-1)) && ibuf_free[ob_r[0].wid]
                         && ~hit_waited_r;
        wire front_drop   = ob_valid_r[0] && ob_r[0].cont && burst_kill;

        wire fetch_fire    = fetch_if.valid && fetch_if.ready;
        wire front_rewrite = fetch_fire && front_burst;
        wire front_pop     = front_drop || (fetch_fire && ~front_burst);

        // lookups of the scheduled fetch and of the returned line
        wire [N-1:0] sched_match, rsp_match, next_match, want_match;
        wire [AW-1:0] sched_next_line = sched_line + AW'(1);
        wire [AW-1:0] rsp_line = rsp_pf ? pf_line_r : rsp_PC[`CLOG2(ICACHE_WORD_SIZE)-PC_LSB +: AW];
        for (genvar i = 0; i < N; ++i) begin : g_match
            assign sched_match[i]    = l0_valid[i] && (l0_tag[i] == sched_line);
            assign rsp_match[i]      = l0_valid[i] && (l0_tag[i] == rsp_line);
            assign next_match[i]     = l0_valid[i] && (l0_tag[i] == sched_next_line);
            assign want_match[i]     = l0_valid[i] && (l0_tag[i] == pf_want_line_r);
        end
        wire sched_hit = (| sched_match);
        wire [NWW-1:0] hit_way, rsp_hit_way, next_way;
        VX_onehot_encoder #(.N (N)) hit_enc (.data_in (sched_match), .data_out (hit_way), `UNUSED_PIN (valid_out));
        VX_onehot_encoder #(.N (N)) rsp_enc (.data_in (rsp_match), .data_out (rsp_hit_way), `UNUSED_PIN (valid_out));
        VX_onehot_encoder #(.N (N)) next_enc (.data_in (next_match), .data_out (next_way), `UNUSED_PIN (valid_out));

        // one L0 read: the front's next instruction while it bursts, else the hit
        wire [NWW-1:0]       rd_way  = front_burst ? (front_cross ? ob_r[0].nxway : ob_r[0].way) : hit_way;
        wire [FW_WORDSW-1:0] rd_idx  = front_burst ? front_next[FW_WORDSW-1:0] : schedule_if.data.PC[2-PC_LSB +: FW_WORDSW];
        // the data as one small RAM per word of the line, indexed by the way:
        // an install writes them all, a read takes one way from all of them
        wire [FW_WORDS-1:0][31:0] rd_words;
        for (genvar b = 0; b < FW_WORDS; ++b) begin : g_l0_banks
            VX_dp_ram #(
                .DATAW    (32),
                .SIZE     (N),
                .RDW_MODE ("R"),
                .LUTRAM   (1)
            ) l0_bank (
                .clk   (clk),
                .reset (reset),
                .read  (1'b1),
                .write (install),
                .wren  (1'b1),
                .waddr (l0_victim),
                .wdata (icache_bus_if.rsp_data.data[b * 32 +: 32]),
                .raddr (rd_way),
                .rdata (rd_words[b])
            );
        end
        // each word paired with the one after it, so the second select needs no
        // adder; the last word of a line has none
        wire [FW_WORDS-1:0][31:0] rd_words_nx, rsp_words_nx;
        for (genvar b = 0; b < FW_WORDS; ++b) begin : g_words_nx
            if (b == FW_WORDS-1) begin : g_last
                assign rd_words_nx[b]  = 32'd0;
                assign rsp_words_nx[b] = 32'd0;
            end else begin : g_next
                assign rd_words_nx[b]  = rd_words[b+1];
                assign rsp_words_nx[b] = icache_bus_if.rsp_data.data[(b+1) * 32 +: 32];
            end
        end
        wire [31:0] rd_instr      = rd_words[rd_idx];
        wire [31:0] rd_instr2     = rd_words_nx[rd_idx];
        wire [31:0] rsp_instr2 = rsp_words_nx[rsp_PC[2-PC_LSB +: FW_WORDSW]];

        wire [1:0] ob_count = 2'(ob_valid_r[0]) + 2'(ob_valid_r[1]);
        wire rsp_demand = icache_bus_if.rsp_valid && ~rsp_pf;
        wire hit_take   = schedule_if.valid && sched_hit && (ob_count <= 2'd1) && ~rsp_demand && ~front_burst;
        wire rsp_take   = rsp_demand && (ob_count != 2'd2);
        assign icache_bus_if.rsp_ready = rsp_pf || (ob_count != 2'd2);
        wire rsp_fire   = icache_bus_if.rsp_valid && icache_bus_if.rsp_ready;
        wire rsp_ipf    = rsp_pfb[1];
        wire install    = rsp_fire && ~rsp_ipf && ~(| rsp_match);
        wire [NWW-1:0] rsp_way = (| rsp_match) ? rsp_hit_way : l0_victim;

        // a fetch miss asks the icache; else a prefetch of the line it wants next
        wire demand_req = schedule_if.valid && ~sched_hit;
        wire pf_req     = pf_want_r && ~pf_inflight_r && ~(| want_match) && ~demand_req;
        wire ipf_req    = ipf_want_r && ~demand_req && ~pf_req;
        assign icache_req_valid  = demand_req || pf_req || ipf_req;
        assign icache_req_pf     = ~demand_req;
        assign icache_req_addr   = demand_req ? sched_line : (pf_req ? pf_want_line_r : ipf_line_r);
        assign icache_req_tag    = {icache_req_uuid, tick_r[7:4], ipf_req && ~pf_req && ~demand_req, icache_req_pf, icache_req_wid};
        assign schedule_if.ready = sched_hit ? hit_take : icache_req_ready;
        wire pf_fire  = icache_req_fire && pf_req;
        wire ipf_fire = icache_req_fire && ~demand_req && ~pf_req;

        // the next prefetches wanted: a scheduled fetch's, else a crossing burst's
        wire sched_want = schedule_if.valid && ~(| next_match) && ~(pf_inflight_r && (pf_line_r == sched_next_line));
        wire cross_want = front_rewrite && front_cross && ~(| cross2_match) && ~(pf_inflight_r && (pf_line_r == front_line_nx2));
        wire [AW-1:0] sched_ipf_line = sched_line + AW'(IPF_DIST);
        wire [AW-1:0] cross_ipf_line = front_line_nx + AW'(IPF_DIST);
        wire sched_ipf_sent = (ipf_sent_v_r[0] && (ipf_sent_r[0] == sched_ipf_line)) || (ipf_sent_v_r[1] && (ipf_sent_r[1] == sched_ipf_line));
        wire cross_ipf_sent = (ipf_sent_v_r[0] && (ipf_sent_r[0] == cross_ipf_line)) || (ipf_sent_v_r[1] && (ipf_sent_r[1] == cross_ipf_line));
        wire sched_ipf  = schedule_if.valid && (ipf_conf_r != 2'd0) && ~sched_ipf_sent;
        wire cross_ipf  = front_rewrite && front_cross && (ipf_conf_r != 2'd0) && ~cross_ipf_sent;
        wire [3:0] rsp_tick = rsp_pfb[5:2];
        wire rsp_late = (4'(tick_r[7:4] - rsp_tick) >= 4'd2);

        l0_entry_t enq;
        always @(*) begin
            enq.instr  = rsp_take ? rsp_instr : rd_instr;
            enq.instr2 = rsp_take ? rsp_instr2 : rd_instr2;
            enq.PC     = rsp_take ? rsp_PC : schedule_if.data.PC;
            enq.tmask  = rsp_take ? rsp_tmask : schedule_if.data.tmask;
            enq.cta_id = rsp_take ? rsp_cta_id : schedule_if.data.cta_id;
            enq.wid    = rsp_take ? rsp_tag : sched_wid;
            enq.uuid   = rsp_take ? rsp_uuid : schedule_if.data.uuid;
            enq.way    = rsp_take ? rsp_way : hit_way;
            // a returned line's run stops at its end: looking up the line after
            // it would follow the icache response tag through a tag compare
            enq.nx     = ~rsp_take && (| next_match);
            enq.nxway  = next_way;
            enq.burst  = '0;
            enq.cont   = 1'b0;
        end
        wire enq_valid = rsp_take || hit_take;

        reg [1:0] ob_valid_n;
        l0_entry_t [1:0] ob_n;
        always @(*) begin
            ob_valid_n = ob_valid_r;
            ob_n       = ob_r;
            if (front_rewrite) begin
                ob_n[0].instr  = rd_instr;
                ob_n[0].instr2 = rd_instr2;
                ob_n[0].PC     = ob_r[0].PC + PC_BITS'((front_fused ? 8 : 4) >> PC_LSB);
                ob_n[0].way    = rd_way;
                if (front_cross) begin
                    ob_n[0].nx    = (| cross2_match);
                    ob_n[0].nxway = cross2_way;
                end
                ob_n[0].uuid   = ob_r[0].uuid + UUID_WIDTH'(1);
                ob_n[0].burst  = ob_r[0].burst + BW'(1);
                ob_n[0].cont   = 1'b1;
            end else if (front_pop) begin
                ob_valid_n = {1'b0, ob_valid_r[1]};
                ob_n[0]    = ob_r[1];
            end
            if (enq_valid) begin
                if (~ob_valid_n[0]) begin
                    ob_valid_n[0] = 1'b1;
                    ob_n[0]       = enq;
                end else begin
                    ob_valid_n[1] = 1'b1;
                    ob_n[1]       = enq;
                end
            end
            // a line an entry continues into is gone once its way is replaced
            for (integer i = 0; i < 2; ++i) begin
                if (icache_flush || (install && (ob_n[i].nxway == l0_victim))) begin
                    ob_n[i].nx = 1'b0;
                end
            end
        end

        always @(posedge clk) begin
            if (reset) begin
                ob_valid_r    <= '0;
                pf_want_r     <= 1'b0;
                pf_inflight_r <= 1'b0;
                hit_waited_r  <= 1'b0;
                ipf_want_r    <= 1'b0;
                ipf_sent_v_r  <= '0;
                ipf_conf_r    <= '0;
                tick_r        <= '0;
            end else begin
                ob_valid_r   <= ob_valid_n;
                hit_waited_r <= schedule_if.valid && sched_hit && ~hit_take;
                tick_r       <= tick_r + 8'd1;
                if (sched_want || cross_want) begin
                    pf_want_r <= 1'b1;
                end else if (pf_fire || (| want_match) || icache_flush) begin
                    pf_want_r <= 1'b0;
                end
                if (pf_fire) begin
                    pf_inflight_r <= 1'b1;
                end else if (rsp_fire && rsp_pf && ~rsp_ipf) begin
                    pf_inflight_r <= 1'b0;
                end
                if (icache_flush) begin
                    ipf_want_r <= 1'b0;
                end else if (sched_ipf || cross_ipf) begin
                    ipf_want_r <= 1'b1;
                end else if (ipf_fire) begin
                    ipf_want_r <= 1'b0;
                end
                if (icache_flush) begin
                    ipf_sent_v_r <= '0;
                end else if (ipf_fire) begin
                    ipf_sent_v_r <= {ipf_sent_v_r[0], 1'b1};
                end
                if (rsp_fire && rsp_pf) begin
                    ipf_conf_r <= rsp_late ? 2'd3 : ((ipf_conf_r != 2'd0) ? (ipf_conf_r - 2'd1) : 2'd0);
                end
            end
            ob_r <= ob_n;
            if (sched_want) begin
                pf_want_line_r <= sched_next_line;
            end else if (cross_want) begin
                pf_want_line_r <= front_line_nx2;
            end
            if (pf_fire) begin
                pf_line_r <= pf_want_line_r;
            end
            if (sched_ipf) begin
                ipf_line_r <= sched_ipf_line;
            end else if (cross_ipf) begin
                ipf_line_r <= cross_ipf_line;
            end
            if (ipf_fire) begin
                ipf_sent_r <= {ipf_sent_r[0], ipf_line_r};
            end
        end

        always @(posedge clk) begin
            if (reset || icache_flush) begin
                l0_valid  <= '0;
                l0_victim <= '0;
            end else if (install) begin
                l0_valid[l0_victim] <= 1'b1;
                l0_victim <= (l0_victim == NWW'(N-1)) ? '0 : (l0_victim + NWW'(1));
            end
            if (install) begin
                l0_tag[l0_victim] <= rsp_line;
            end
        end

        assign burst_take   = NUM_WARPS'(front_rewrite) << ob_r[0].wid;
        assign burst_refund = NUM_WARPS'(front_drop) << ob_r[0].wid;

        assign fetch_if.valid           = ob_valid_r[0] && ~front_drop;
        assign fetch_if.data.instr      = ob_r[0].instr;
        assign fetch_if.data.instr2     = ob_r[0].instr2;
        assign fetch_if.data.PC         = ob_r[0].PC;
        assign fetch_if.data.tmask      = ob_r[0].tmask;
        assign fetch_if.data.cta_id     = ob_r[0].cta_id;
        assign fetch_if.data.wid        = NW_WIDTH'(ob_r[0].wid);
        assign fetch_if.data.uuid       = ob_r[0].uuid;
        assign fetch_if.data.burst_more = front_burst;
        assign fetch_if.data.burst_cont = ob_r[0].cont;
    end else begin : g_no_l0
        // the word after the instruction when it is the first of an aligned
        // pair: a vx_rwin there fuses with it
        wire [31:0] rsp_instr2;
        if (FW_WORDS > 1) begin : g_rsp_instr2
            wire [FW_WORDSW-1:0] rsp_idx  = rsp_PC[2-PC_LSB +: FW_WORDSW];
            wire [FW_WORDSW-1:0] rsp_idx2 = rsp_idx | FW_WORDSW'(1);
            assign rsp_instr2 = rsp_idx[0] ? 32'd0 : icache_bus_if.rsp_data.data[rsp_idx2 * 32 +: 32];
        end else begin : g_rsp_instr2_none
            assign rsp_instr2 = 32'd0;
        end
        `UNUSED_VAR (icache_flush)
        `UNUSED_VAR (burst_kill)
        `UNUSED_VAR (ibuf_free)
        assign burst_take   = '0;
        assign burst_refund = '0;
        `UNUSED_VAR (rsp_pf)
        `UNUSED_VAR (rsp_pfb)
        assign icache_req_pf     = 1'b0;
        assign icache_req_valid  = schedule_if.valid;
        assign icache_req_addr   = sched_line;
        assign icache_req_tag    = {icache_req_uuid, icache_req_wid};
        assign schedule_if.ready = icache_req_ready;

        assign fetch_if.valid       = icache_bus_if.rsp_valid;
        assign fetch_if.data.tmask  = rsp_tmask;
        assign fetch_if.data.wid    = NW_WIDTH'(rsp_tag);
        assign fetch_if.data.cta_id = rsp_cta_id;
        assign fetch_if.data.PC     = rsp_PC;
        assign fetch_if.data.instr  = rsp_instr;
    `ifdef VX_CFG_EXT_RWIN_ENABLE
        assign fetch_if.data.instr2     = rsp_instr2;
        assign fetch_if.data.burst_more = 1'b0;
        assign fetch_if.data.burst_cont = 1'b0;
    `else
        `UNUSED_VAR (rsp_instr2)
    `endif
        assign fetch_if.data.uuid   = rsp_uuid;
        assign icache_bus_if.rsp_ready = fetch_if.ready;
    end
`endif

    // ------------------------------------------------------------------------
    // Shared icache request elastic buffer + drives
    // ------------------------------------------------------------------------

    VX_elastic_buffer #(
        .DATAW   (ICACHE_ADDR_WIDTH + ICACHE_FETCH_TAG_WIDTH),
        .SIZE    (2),
        .OUT_REG (1) // external bus should be registered
    ) req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (icache_req_valid),
        .ready_in  (icache_req_ready),
        .data_in   ({icache_req_addr, icache_req_tag}),
        .data_out  ({icache_bus_if.req_data.addr, icache_bus_if.req_data.tag}),
        .valid_out (icache_bus_if.req_valid),
        .ready_out (icache_bus_if.req_ready)
    );

    assign icache_bus_if.req_data.attr   = '0;
    assign icache_bus_if.req_data.rw     = 1'b0;
    assign icache_bus_if.req_data.byteen = '1;
    assign icache_bus_if.req_data.data   = '0;

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] perf_fetch_stalls;

    wire icache_req_stall = icache_req_valid && ~icache_req_ready;

    always @(posedge clk) begin
        if (reset) begin
            perf_fetch_stalls <= '0;
        end else begin
            perf_fetch_stalls <= perf_fetch_stalls + PERF_CTR_BITS'(icache_req_stall);
        end
    end

    assign fetch_perf.stalls = perf_fetch_stalls;
`endif

`ifdef SCOPE
    `SCOPE_IO_SWITCH (1);
`ifdef DBG_SCOPE_FETCH
    wire schedule_fire = schedule_if.valid && schedule_if.ready;
    wire icache_bus_req_fire = icache_bus_if.req_valid && icache_bus_if.req_ready;
    wire icache_bus_rsp_fire = icache_bus_if.rsp_valid && icache_bus_if.rsp_ready;
    wire reset_negedge;
    `NEG_EDGE (reset_negedge, reset);
    `SCOPE_TAP_EX (0, 1, 6, 3, (
            UUID_WIDTH + NW_WIDTH + `VX_CFG_NUM_THREADS + PC_BITS +
            UUID_WIDTH + ICACHE_WORD_SIZE + ICACHE_ADDR_WIDTH +
            UUID_WIDTH + (ICACHE_WORD_SIZE * 8)
        ), {
            schedule_if.valid,
            schedule_if.ready,
            icache_bus_if.req_valid,
            icache_bus_if.req_ready,
            icache_bus_if.rsp_valid,
            icache_bus_if.rsp_ready
        }, {
            schedule_fire,
            icache_bus_req_fire,
            icache_bus_rsp_fire
        }, {
            schedule_if.data.uuid, schedule_if.data.wid, schedule_if.data.tmask, schedule_if.data.PC,
            icache_bus_if.req_data.tag.uuid, icache_bus_if.req_data.byteen, icache_bus_if.req_data.addr,
            icache_bus_if.rsp_data.tag.uuid, icache_bus_if.rsp_data.data
        },
        reset_negedge, 1'b0, 4096
    );
`else
    `SCOPE_IO_UNUSED(0)
`endif
`endif

`ifdef CHIPSCOPE
`ifdef DBG_SCOPE_FETCH
    ila_fetch ila_fetch_inst (
        .clk    (clk),
        .probe0 ({schedule_if.valid, schedule_if.data, schedule_if.ready}),
        .probe1 ({icache_bus_if.req_valid, icache_bus_if.req_data, icache_bus_if.req_ready}),
        .probe2 ({icache_bus_if.rsp_valid, icache_bus_if.rsp_data, icache_bus_if.rsp_ready})
    );
`endif
`endif


`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (schedule_if.valid && schedule_if.ready) begin
            `TRACE(1, ("%t: %s req: wid=%0d, cta_id=%0d, PC=0x%0h, tmask=%b (#%0d)\n", $time, INSTANCE_ID, schedule_if.data.wid, schedule_if.data.cta_id, to_fullPC(schedule_if.data.PC), schedule_if.data.tmask, schedule_if.data.uuid))
        end
        if (fetch_if.valid && fetch_if.ready) begin
            `TRACE(1, ("%t: %s rsp: wid=%0d, cta_id=%0d, PC=0x%0h, tmask=%b, instr=0x%0h (#%0d)\n", $time, INSTANCE_ID, fetch_if.data.wid, fetch_if.data.cta_id, to_fullPC(fetch_if.data.PC), fetch_if.data.tmask, fetch_if.data.instr, fetch_if.data.uuid))
        end
    end
`endif

endmodule
