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
    // decode found a stalling instruction that an L0 run continued past
    input wire              run_kill,
    // per warp: its ibuffer has a free slot (registered); a run takes one as
    // it continues, or gives it back when decode drops its instruction
    input wire [NUM_WARPS-1:0] ibuf_free,
    output wire [NUM_WARPS-1:0] run_take,
    output wire [NUM_WARPS-1:0] run_refund,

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

    wire rsp_pf;
    wire [`UP(ICACHE_FETCH_PF_BITS)-1:0] rsp_pfb;
    if (ICACHE_FETCH_PF_BITS != 0) begin : g_rsp_pf
        assign {rsp_uuid, rsp_pfb, rsp_tag} = icache_bus_if.rsp_data.tag;
        assign rsp_pf = rsp_pfb[ICACHE_FETCH_PF_BITS-1];
    end else begin : g_rsp_no_pf
        assign {rsp_uuid, rsp_tag} = icache_bus_if.rsp_data.tag;
        assign rsp_pfb = '0;
        assign rsp_pf = 1'b0;
    end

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
    `STATIC_ASSERT (ICACHE_L0_LINES == 0, ("the fetch L0 serves the fixed-length fetch path"))
    `UNUSED_VAR (icache_flush)
    `UNUSED_VAR (run_kill)
    `UNUSED_VAR (ibuf_free)
    `UNUSED_VAR (rsp_pf)
    `UNUSED_VAR (rsp_pfb)
    assign run_take      = '0;
    assign run_refund    = '0;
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

    localparam PC_LSB = `VX_CFG_XLEN - PC_BITS;

    wire [ICACHE_ADDR_WIDTH-1:0] sched_line = schedule_if.data.PC[`CLOG2(ICACHE_WORD_SIZE)-PC_LSB +: ICACHE_ADDR_WIDTH];
    assign icache_req_wid   = sched_wid;
    assign icache_req_uuid  = schedule_if.data.uuid;
    assign schedule_if.ibuf_pop = fetch_if.ibuf_pop;

    if (ICACHE_L0_LINES != 0) begin : g_l0
        // L0: direct-mapped icache lines, each filled one icache word (beat) at a
        // time, the fetch's own beat first. Decode reads only a two-entry output
        // buffer, and every handshake into it is registered: a hit enters when the
        // buffer holds at most one entry, no fetch response waits and the front
        // is not running; a response enters while the buffer is not full. Once
        // delivered, the front entry becomes the warp's next instruction (a run),
        // into the next line too when the L0 holds it, up to RUN_MAX of them, its
        // warp kept locked; decode drops the one behind a stalling instruction.
        // A slice's sequencer requests a line's other beats behind a fetch miss,
        // or the beats of the line it wants next, in cycles no fetch misses. A
        // set whose beats are in flight is not replaced, so a beat that returns
        // installs exactly when its set still waits for it. With register
        // windows, a vx_rwin or vx_rpfx reaches decode with the next word of its
        // line when that word's beat is in the L0, and a run steps past both;
        // and while the slice's beat requests come back late (icache misses), it
        // asks the icache for the line IPF_DIST past the one a fetch or a run
        // enters, at the lowest priority, and drops the response.
        localparam N        = ICACHE_L0_LINES;
        localparam NW       = `CLOG2(N);
        localparam B        = ICACHE_L0_BEATS;
        localparam BW       = `CLOG2(B);
        localparam WPB      = ICACHE_WORD_SIZE / 4;
        localparam WPBW     = `CLOG2(WPB);
        localparam LWB      = BW + WPBW;
        localparam LA       = ICACHE_ADDR_WIDTH - BW;
        localparam TW       = LA - NW;
        localparam RUN_MAX  = 16;
        localparam RW       = `CLOG2(RUN_MAX);
        localparam LINE_LSB = `CLOG2(ICACHE_LINE_SIZE) - PC_LSB;
        `STATIC_ASSERT ((N >= 4) && (N == (1 << NW)), ("the L0 needs a power of two of at least four lines"))
        `STATIC_ASSERT ((B >= 2) && (WPB >= 2), ("the L0 fills a line in beats of two or more instructions"))

        typedef struct packed {
            logic [31:0]                   instr;
            // the next word of its line when the L0 holds it, else 0: a vx_rwin
            // or vx_rpfx fuses with it
            logic [31:0]                   instr2;
            logic [PC_BITS-1:0]            PC;
            logic [`VX_CFG_NUM_THREADS-1:0] tmask;
            logic [NCTA_WIDTH-1:0]         cta_id;
            logic [WID_W-1:0]              wid;
            logic [UUID_WIDTH-1:0]         uuid;
            // its line is still in its set
            logic                          ok;
            // the next line is in the next set
            logic                          nx;
            logic [RW-1:0]                 run;
            logic                          cont;
            // its instruction is on the L0 RAM's output this cycle
            logic                          late;
        } l0_entry_t;

        reg [N-1:0]                         l0_valid;
        reg [N-1:0][TW-1:0]                 l0_tag;
        // the tags of sets 0 and 1 minus one: a next-line lookup that wraps past
        // the last set compares its own tag and adds nothing
        reg [1:0][TW-1:0]                   l0_tagm1;
        reg [N-1:0][B-1:0]                  l0_beats, l0_pend;

        reg [1:0]                           ob_valid_r;
        l0_entry_t [1:0]                    ob_r;

        reg                                 pf_want_r;
        reg [LA-1:0]                        pf_want_line_r;
        reg                                 seq_valid_r;
        reg [NW-1:0]                        seq_set_r;
        reg [LA-1:0]                        seq_line_r;
        reg [B-1:0]                         seq_mask_r;
        reg [BW-1:0]                        seq_ptr_r;
        // a scheduled fetch hit but could not enter the buffer last cycle: a
        // run yields to it
        reg                                 hit_waited_r;

        // the L0 RAM's output word for each entry, and the word after it
        wire [1:0][31:0] late_instr, late_instr2;
        // a window write: vx_rwin (custom-2, funct7 1) or vx_rpfx (funct7 2)
        localparam RWIN_FUSE = `VX_CFG_EXT_RWIN_ENABLED;
        function automatic logic is_wwrite(input logic [6:0] opcode, input logic [6:0] funct7);
            is_wwrite = (opcode == INST_EXT3) && ((funct7 == 7'h01) || (funct7 == 7'h02));
        endfunction

        // the icache prefetch: whether one is wanted and its line, its request,
        // the tag bits of a fill beat and of a prefetch, and whether a response
        // is a prefetch's
        localparam IPF_DIST = 4;
        wire          ipf_want;
        wire [LA-1:0] ipf_line;
        wire          ipf_req;
        wire          rsp_ipf;
        wire [ICACHE_FETCH_PF_BITS-1:0] seq_pfb, ipf_pfb;

        // the scheduled fetch's line, set, tag, beat and instruction
        wire [LA-1:0]  s_line = sched_line[BW +: LA];
        wire [BW-1:0]  s_beat = sched_line[BW-1:0];
        wire [NW-1:0]  s_set  = s_line[NW-1:0];
        wire [TW-1:0]  s_tag  = s_line[NW +: TW];

        wire s_line_hit = l0_valid[s_set] && (l0_tag[s_set] == s_tag);
        wire sched_hit  = s_line_hit && l0_beats[s_set][s_beat];
        // its beat is on its way, or its set waits for another line's beats
        wire sched_wait = s_line_hit ? l0_pend[s_set][s_beat] : (| l0_pend[s_set]);
        wire [NW-1:0] s_set1 = s_set + NW'(1);
        wire next_present = l0_valid[s_set1] && (((s_set == NW'(N-1)) ? l0_tagm1[0] : l0_tag[s_set1]) == s_tag);

        // the front entry: its line, its next instruction, and whether it runs on
        wire [LA-1:0]  f_line = ob_r[0].PC[LINE_LSB +: LA];
        wire [NW-1:0]  f_set  = f_line[NW-1:0];
        wire [TW-1:0]  f_tag  = f_line[NW +: TW];
        wire [LWB-1:0] f_idx  = ob_r[0].PC[2-PC_LSB +: LWB];
        wire [31:0]    f_instr  = ob_r[0].late ? late_instr[0] : ob_r[0].instr;
        wire [31:0]    f_instr2 = ob_r[0].late ? late_instr2[0] : ob_r[0].instr2;
        wire           f_fused  = RWIN_FUSE && is_wwrite(f_instr[6:0], f_instr[31:25]) && (f_instr2 != 32'd0) && ~is_wwrite(f_instr2[6:0], f_instr2[31:25]);
        wire [LWB:0]   f_next = {1'b0, f_idx} + (f_fused ? (LWB+1)'(2) : (LWB+1)'(1));
        wire           f_cross = f_next[LWB];
        wire [BW-1:0]  f_nbeat = f_next[WPBW +: BW];
        wire [NW-1:0]  f_set1 = f_set + NW'(1);
        wire [NW-1:0]  f_set2 = f_set + NW'(2);
        wire f_avail = f_cross ? (ob_r[0].nx && l0_beats[f_set1][0]) : (ob_r[0].ok && l0_beats[f_set][f_nbeat]);
        // a run past the line's end asks for the one after it, as a fetch would
        wire cross2_present = l0_valid[f_set2] && (((f_set >= NW'(N-2)) ? l0_tagm1[f_set2[0]] : l0_tag[f_set2]) == f_tag);
        wire front_run  = ob_valid_r[0] && f_avail && (ob_r[0].run != RW'(RUN_MAX-1)) && ibuf_free[ob_r[0].wid] && ~hit_waited_r;
        wire front_drop = ob_valid_r[0] && ob_r[0].cont && run_kill;

        wire fetch_fire    = fetch_if.valid && fetch_if.ready;
        wire front_rewrite = fetch_fire && front_run;
        wire front_pop     = front_drop || (fetch_fire && ~front_run);

        // the returned beat: a fetch's, at its PC, or a fill beat, at its tag
        wire [LA-1:0]  r_line = rsp_PC[LINE_LSB +: LA];
        wire [BW-1:0]  r_beat = rsp_PC[`CLOG2(ICACHE_WORD_SIZE)-PC_LSB +: BW];
        wire [NW-1:0]  i_set  = rsp_pf ? rsp_pfb[BW +: NW] : r_line[NW-1:0];
        wire [BW-1:0]  i_beat = rsp_pf ? rsp_pfb[BW-1:0] : r_beat;
        `UNUSED_VAR (r_line[LA-1:NW])

        wire [1:0] ob_count = 2'(ob_valid_r[0]) + 2'(ob_valid_r[1]);
        wire rsp_demand = icache_bus_if.rsp_valid && ~rsp_pf;
        wire hit_take   = schedule_if.valid && sched_hit && (ob_count <= 2'd1) && ~rsp_demand && ~front_run;
        wire rsp_take   = rsp_demand && (ob_count != 2'd2);
        assign icache_bus_if.rsp_ready = rsp_pf || (ob_count != 2'd2);
        wire rsp_fire   = icache_bus_if.rsp_valid && icache_bus_if.rsp_ready;
        wire install    = rsp_fire && ~rsp_ipf && l0_valid[i_set] && l0_pend[i_set][i_beat];

        // one L0 read: the front's next instruction while it runs, else the hit.
        // The data is one beat per row, read into a register: the entry the read
        // fills takes its instruction from there the next cycle, so a hit still
        // reaches decode the cycle after it is scheduled. A beat is read only once
        // installed and written only while pending, so no row is read and written
        // on the same edge.
        wire [NW-1:0]  rd_set = front_run ? (f_cross ? f_set1 : f_set) : s_set;
        wire [BW-1:0]  rd_beat = front_run ? f_nbeat : s_beat;
        wire           rd_en  = hit_take || front_rewrite;
        wire [WPB-1:0][31:0] rd_row;
        VX_dp_ram #(
            .DATAW    (ICACHE_WORD_SIZE * 8),
            .SIZE     (N * B),
            .OUT_REG  (1),
            .RDW_MODE ("R"),
            .LUTRAM   (1)
        ) l0_data (
            .clk   (clk),
            .reset (reset),
            .read  (rd_en),
            .write (install),
            .wren  (1'b1),
            .waddr ({i_set, i_beat}),
            .wdata (icache_bus_if.rsp_data.data),
            .raddr ({rd_set, rd_beat}),
            .rdata (rd_row)
        );
        // with windows, each beat's first word in a RAM of its own, read with
        // the next beat's address: a beat's last word fuses with it when that
        // beat was in the L0 at the read
        wire [31:0] rd_head;
        if (RWIN_FUSE) begin : g_head
            wire [BW-1:0] rd_beat1 = rd_beat + BW'(1);
            reg rd_head_ok_r;
            wire [31:0] head_word;
            VX_dp_ram #(
                .DATAW    (32),
                .SIZE     (N * B),
                .OUT_REG  (1),
                .RDW_MODE ("R"),
                .LUTRAM   (1)
            ) l0_head (
                .clk   (clk),
                .reset (reset),
                .read  (rd_en),
                .write (install),
                .wren  (1'b1),
                .waddr ({i_set, i_beat}),
                .wdata (icache_bus_if.rsp_data.data[31:0]),
                .raddr ({rd_set, rd_beat1}),
                .rdata (head_word)
            );
            always @(posedge clk) begin
                if (rd_en) begin
                    rd_head_ok_r <= (rd_beat != BW'(B-1)) && l0_beats[rd_set][rd_beat1];
                end
            end
            assign rd_head = rd_head_ok_r ? head_word : 32'd0;
        end else begin : g_no_head
            assign rd_head = 32'd0;
        end

        // each word with the one after it, so the second select needs no adder;
        // a beat's last word has the next beat's head, a returned beat's none
        wire [WPB-1:0][31:0] rd_row_nx, rsp_row_nx;
        for (genvar w = 0; w < WPB; ++w) begin : g_row_nx
            if (w == WPB-1) begin : g_last
                assign rd_row_nx[w]  = rd_head;
                assign rsp_row_nx[w] = 32'd0;
            end else begin : g_next
                assign rd_row_nx[w]  = rd_row[w+1];
                assign rsp_row_nx[w] = icache_bus_if.rsp_data.data[(w+1) * 32 +: 32];
            end
        end
        for (genvar i = 0; i < 2; ++i) begin : g_late
            assign late_instr[i]  = rd_row[ob_r[i].PC[2-PC_LSB +: WPBW]];
            assign late_instr2[i] = rd_row_nx[ob_r[i].PC[2-PC_LSB +: WPBW]];
        end
        wire [31:0] rsp_instr  = icache_bus_if.rsp_data.data[rsp_PC[2-PC_LSB +: WPBW] * 32 +: 32];
        wire [31:0] rsp_instr2 = rsp_row_nx[rsp_PC[2-PC_LSB +: WPBW]];

        // the sequencer's next beat: the first still missing from its pointer on
        wire [B-1:0] seq_need = seq_mask_r & ~(l0_beats[seq_set_r] | l0_pend[seq_set_r]) & {B{l0_valid[seq_set_r]}};
        reg [BW-1:0] seq_pick;
        reg          seq_any;
        always @(*) begin
            seq_pick = '0;
            seq_any  = 1'b0;
            for (integer i = B-1; i >= 0; --i) begin
                if (seq_need[seq_ptr_r + BW'(i)]) begin
                    seq_pick = seq_ptr_r + BW'(i);
                    seq_any  = 1'b1;
                end
            end
        end

        // a fetch miss asks the icache for its beat; else the sequencer for its next
        wire demand_req = schedule_if.valid && ~sched_hit && ~sched_wait;
        wire seq_req    = seq_valid_r && seq_any && ~demand_req;
        wire [ICACHE_FETCH_PF_BITS-1:0] req_pfb = demand_req ? '0 : (seq_req ? seq_pfb : ipf_pfb);
        assign icache_req_valid  = demand_req || seq_req || ipf_req;
        assign icache_req_pf     = ~demand_req;
        assign icache_req_addr   = demand_req ? sched_line : (seq_req ? {seq_line_r, seq_pick} : {ipf_line, BW'(0)});
        assign icache_req_tag    = {icache_req_uuid, req_pfb, icache_req_wid};
        assign schedule_if.ready = sched_hit ? hit_take : (demand_req && icache_req_ready);
        wire demand_fire = icache_req_fire && demand_req;
        wire seq_fire    = icache_req_fire && seq_req;
        wire ipf_fire    = icache_req_fire && ipf_req;

        // the wanted line's sequence begins when the sequencer is idle and no
        // fetch misses; a set waiting for another line's beats drops it
        wire [NW-1:0] w_set = pf_want_line_r[NW-1:0];
        wire [TW-1:0] w_tag = pf_want_line_r[NW +: TW];
        wire w_present = l0_valid[w_set] && (l0_tag[w_set] == w_tag);
        wire pf_start  = pf_want_r && ~seq_valid_r && ~demand_req;
        wire w_realloc = pf_start && ~w_present && ~(| l0_pend[w_set]);
        wire w_begin   = pf_start && (w_present || w_realloc);
        // a new line's sequence sends its first beat the cycle it begins in SimX
        assign ipf_req = ipf_want && ~demand_req && ~seq_req && ~w_realloc;

        wire d_realloc = demand_fire && ~s_line_hit;
        wire realloc   = d_realloc || w_realloc;
        wire [NW-1:0] re_set = d_realloc ? s_set : w_set;
        wire [TW-1:0] re_tag = d_realloc ? s_tag : w_tag;

        // the next line wanted: a scheduled fetch's, else a crossing run's
        wire sched_want = schedule_if.valid && ~next_present;
        wire cross_want = front_rewrite && f_cross && ~cross2_present;

        l0_entry_t enq;
        always @(*) begin
            enq.instr  = rsp_instr;
            enq.instr2 = rsp_instr2;
            enq.PC     = rsp_take ? rsp_PC : schedule_if.data.PC;
            enq.tmask  = rsp_take ? rsp_tmask : schedule_if.data.tmask;
            enq.cta_id = rsp_take ? rsp_cta_id : schedule_if.data.cta_id;
            enq.wid    = rsp_take ? rsp_tag : sched_wid;
            enq.uuid   = rsp_take ? rsp_uuid : schedule_if.data.uuid;
            enq.ok     = rsp_take ? install : 1'b1;
            // a returned beat's run stops at its line's end: looking up the line
            // after it would follow the icache response tag through a tag compare
            enq.nx     = ~rsp_take && next_present;
            enq.run    = '0;
            enq.cont   = 1'b0;
            enq.late   = ~rsp_take;
        end
        wire enq_valid = rsp_take || hit_take;

        reg [1:0] ob_valid_n;
        l0_entry_t [1:0] ob_n;
        always @(*) begin
            ob_valid_n = ob_valid_r;
            ob_n       = ob_r;
            for (integer i = 0; i < 2; ++i) begin
                if (ob_r[i].late) begin
                    ob_n[i].instr  = late_instr[i];
                    ob_n[i].instr2 = late_instr2[i];
                    ob_n[i].late   = 1'b0;
                end
            end
            if (front_rewrite) begin
                ob_n[0].late  = 1'b1;
                ob_n[0].PC    = ob_r[0].PC + PC_BITS'((f_fused ? 8 : 4) >> PC_LSB);
                if (f_cross) begin
                    ob_n[0].ok = 1'b1;
                    ob_n[0].nx = cross2_present;
                end
                ob_n[0].uuid  = ob_r[0].uuid + UUID_WIDTH'(1);
                ob_n[0].run   = ob_r[0].run + RW'(1);
                ob_n[0].cont  = 1'b1;
            end else if (front_pop) begin
                ob_valid_n = {1'b0, ob_valid_r[1]};
                ob_n[0]    = ob_n[1];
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
            // an entry's line, or the next one, is gone once its set is replaced
            for (integer i = 0; i < 2; ++i) begin
                if (icache_flush) begin
                    ob_n[i].ok = 1'b0;
                    ob_n[i].nx = 1'b0;
                end else if (realloc) begin
                    if (ob_n[i].PC[LINE_LSB +: NW] == re_set) begin
                        ob_n[i].ok = 1'b0;
                    end
                    if ((ob_n[i].PC[LINE_LSB +: NW] + NW'(1)) == re_set) begin
                        ob_n[i].nx = 1'b0;
                    end
                end
            end
        end

        always @(posedge clk) begin
            if (reset) begin
                ob_valid_r   <= '0;
                pf_want_r    <= 1'b0;
                seq_valid_r  <= 1'b0;
                hit_waited_r <= 1'b0;
            end else begin
                ob_valid_r   <= ob_valid_n;
                hit_waited_r <= schedule_if.valid && sched_hit && ~hit_take;
                if (icache_flush) begin
                    pf_want_r <= 1'b0;
                end else if (sched_want || cross_want) begin
                    pf_want_r <= 1'b1;
                end else if (pf_start) begin
                    pf_want_r <= 1'b0;
                end
                if (icache_flush) begin
                    seq_valid_r <= 1'b0;
                end else if (demand_fire || w_begin) begin
                    seq_valid_r <= 1'b1;
                end else if (~seq_any) begin
                    seq_valid_r <= 1'b0;
                end
            end
            ob_r <= ob_n;
            if (sched_want) begin
                pf_want_line_r <= s_line + LA'(1);
            end else if (cross_want) begin
                pf_want_line_r <= f_line + LA'(2);
            end
            if (demand_fire) begin
                seq_set_r  <= s_set;
                seq_line_r <= s_line;
                seq_mask_r <= ~(B'(1) << s_beat);
                seq_ptr_r  <= s_beat + BW'(1);
            end else if (w_begin) begin
                seq_set_r  <= w_set;
                seq_line_r <= pf_want_line_r;
                seq_mask_r <= '1;
                seq_ptr_r  <= '0;
            end else if (seq_fire) begin
                seq_mask_r[seq_pick] <= 1'b0;
                seq_ptr_r  <= seq_pick + BW'(1);
            end
        end

        always @(posedge clk) begin
            if (reset) begin
                l0_pend <= '0;
            end else begin
                if (rsp_fire && ~rsp_ipf) begin
                    l0_pend[i_set][i_beat] <= 1'b0;
                end
                if (demand_fire) begin
                    l0_pend[s_set][s_beat] <= 1'b1;
                end
                if (seq_fire) begin
                    l0_pend[seq_set_r][seq_pick] <= 1'b1;
                end
            end
            if (reset || icache_flush) begin
                l0_valid <= '0;
                l0_beats <= '0;
            end else begin
                if (install) begin
                    l0_beats[i_set][i_beat] <= 1'b1;
                end
                if (realloc) begin
                    l0_valid[re_set] <= 1'b1;
                    l0_beats[re_set] <= '0;
                end
            end
            if (realloc) begin
                l0_tag[re_set] <= re_tag;
                if (re_set < NW'(2)) begin
                    l0_tagm1[re_set[0]] <= re_tag - TW'(1);
                end
            end
        end

        if (ICACHE_L0_IPF) begin : g_ipf
            reg               want_r;
            reg [LA-1:0]      line_r;
            reg [1:0]         sent_v_r;
            reg [1:0][LA-1:0] sent_l_r;
            reg [1:0]         conf_r;
            // a free-running cycle count: its upper four bits are the tick a
            // fill beat or prefetch carries in its tag
            reg [7:0]         cycle_r;
            wire [3:0]        tick = cycle_r[7:4];

            assign seq_pfb  = {1'b1, 1'b0, tick, seq_set_r, seq_pick};
            assign ipf_pfb  = {1'b1, 1'b1, tick, line_r[NW-1:0], BW'(0)};
            assign rsp_ipf  = rsp_pf && rsp_pfb[NW+BW+4];
            assign ipf_want = want_r;
            assign ipf_line = line_r;

            // the line IPF_DIST past a scheduled fetch's, else past the one a run
            // enters, unless it is one of the last two sent
            wire [LA-1:0] s_tgt = s_line + LA'(IPF_DIST);
            wire [LA-1:0] r_tgt = f_line + LA'(IPF_DIST + 1);
            wire s_new = schedule_if.valid
                      && ~(sent_v_r[0] && (sent_l_r[0] == s_tgt)) && ~(sent_v_r[1] && (sent_l_r[1] == s_tgt));
            wire r_new = front_rewrite && f_cross
                      && ~(sent_v_r[0] && (sent_l_r[0] == r_tgt)) && ~(sent_v_r[1] && (sent_l_r[1] == r_tgt));
            wire noted = (conf_r != 2'd0) && (s_new || r_new);

            // a fill beat or prefetch back two or more ticks late (the icache
            // missed) keeps the prefetch on for the next three responses
            wire [3:0] rsp_tick = rsp_pfb[NW+BW +: 4];
            wire pf_rsp  = rsp_fire && rsp_pf;
            wire pf_late = ((tick - rsp_tick) >= 4'd2);

            always @(posedge clk) begin
                if (reset) begin
                    want_r     <= 1'b0;
                    sent_v_r   <= '0;
                    conf_r     <= '0;
                    cycle_r    <= '0;
                end else begin
                    cycle_r <= cycle_r + 8'd1;
                    if (icache_flush) begin
                        want_r   <= 1'b0;
                        sent_v_r <= '0;
                    end else begin
                        if (noted) begin
                            want_r <= 1'b1;
                        end else if (ipf_fire) begin
                            want_r <= 1'b0;
                        end
                        if (ipf_fire) begin
                            sent_v_r <= {sent_v_r[0], 1'b1};
                        end
                    end
                    if (pf_rsp) begin
                        conf_r <= pf_late ? 2'd3 : (conf_r - 2'(conf_r != 2'd0));
                    end
                end
                if (noted) begin
                    line_r <= s_new ? s_tgt : r_tgt;
                end
                if (ipf_fire) begin
                    sent_l_r <= {sent_l_r[0], line_r};
                end
            end
        end else begin : g_no_ipf
            assign seq_pfb  = {1'b1, seq_set_r, seq_pick};
            assign ipf_pfb  = '0;
            assign rsp_ipf  = 1'b0;
            assign ipf_want = 1'b0;
            assign ipf_line = '0;
            `UNUSED_VAR (ipf_fire)
        end

        `RUNTIME_ASSERT(~(realloc && (| l0_pend[re_set])), ("%t: an L0 set was replaced while its beats were in flight", $time))
        `RUNTIME_ASSERT(~(demand_fire && l0_pend[s_set][s_beat]), ("%t: an L0 beat was requested twice", $time))

        assign run_take   = NUM_WARPS'(front_rewrite) << ob_r[0].wid;
        assign run_refund = NUM_WARPS'(front_drop) << ob_r[0].wid;

        assign fetch_if.valid         = ob_valid_r[0] && ~front_drop;
        assign fetch_if.data.instr    = f_instr;
    `ifdef VX_CFG_EXT_RWIN_ENABLE
        assign fetch_if.data.instr2   = f_instr2;
    `else
        `UNUSED_VAR (f_instr2)
    `endif
        assign fetch_if.data.PC       = ob_r[0].PC;
        assign fetch_if.data.tmask    = ob_r[0].tmask;
        assign fetch_if.data.cta_id   = ob_r[0].cta_id;
        assign fetch_if.data.wid      = NW_WIDTH'(ob_r[0].wid);
        assign fetch_if.data.uuid     = ob_r[0].uuid;
    `ifdef VX_CFG_ICACHE_L0_ENABLE
        assign fetch_if.data.run_more = front_run;
        assign fetch_if.data.run_cont = ob_r[0].cont;
    `endif
    end else begin : g_no_l0
        // with register windows the icache word is 8 bytes: the instruction at
        // the PC, and the word after it when the PC starts the word, which a
        // vx_rwin there fuses with
        localparam FW_WORDS  = ICACHE_WORD_SIZE / 4;
        localparam FW_WORDSW = `CLOG2(FW_WORDS);
        wire [31:0] rsp_instr, rsp_instr2;
        if (FW_WORDS > 1) begin : g_rsp_words
            wire [FW_WORDSW-1:0] rsp_idx  = rsp_PC[2-PC_LSB +: FW_WORDSW];
            wire [FW_WORDSW-1:0] rsp_idx2 = rsp_idx | FW_WORDSW'(1);
            assign rsp_instr  = icache_bus_if.rsp_data.data[rsp_idx * 32 +: 32];
            assign rsp_instr2 = rsp_idx[0] ? 32'd0 : icache_bus_if.rsp_data.data[rsp_idx2 * 32 +: 32];
        end else begin : g_rsp_word
            assign rsp_instr  = icache_bus_if.rsp_data.data[0 +: 32];
            assign rsp_instr2 = 32'd0;
        end
        `UNUSED_VAR (icache_flush)
        `UNUSED_VAR (run_kill)
        `UNUSED_VAR (ibuf_free)
        `UNUSED_VAR (rsp_pf)
        `UNUSED_VAR (rsp_pfb)
        assign run_take      = '0;
        assign run_refund    = '0;
        assign icache_req_pf = 1'b0;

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
        assign fetch_if.data.instr2 = rsp_instr2;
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
