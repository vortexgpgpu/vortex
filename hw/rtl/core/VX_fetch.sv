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
`ifdef VX_CFG_EXT_RWIN_ENABLE
    // the response word's predecode, a bit per 32-bit slot: a window write
    input  wire [ICACHE_PD_WIDTH-1:0] icache_rsp_pd,
`endif

    // inputs
    VX_schedule_if.slave    schedule_if,

    // outputs
    VX_fetch_if.master      fetch_if
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_VAR (reset)

    localparam WID_W = `LOG2UP(NUM_WARPS);
    localparam WORD_W = `CLOG2(ICACHE_WORD_SIZE / 4);
    `STATIC_ASSERT ((WORD_W + WID_W) == ICACHE_TAG_ID_BITS, ("invalid parameter"))
    // A fetch group is one beat of the L0 and holds no 16-bit instruction.
    `STATIC_ASSERT ((FETCH_GROUP == 1) || ((FETCH_GROUP == 2) && (ICACHE_L0_LINES != 0)), ("invalid parameter: FETCH_GROUP=%0d", FETCH_GROUP))
`ifdef VX_CFG_EXT_C_ENABLE
    `STATIC_ASSERT (FETCH_GROUP == 1, ("invalid parameter: FETCH_GROUP=%0d", FETCH_GROUP))
`endif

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

    wire [UUID_WIDTH-1:0]   rsp_uuid;
    wire [PC_BITS-1:0]      rsp_PC;
    wire [`VX_CFG_NUM_THREADS-1:0] rsp_tmask;
    wire [WID_W-1:0]        req_tag;
    wire [WID_W-1:0]        rsp_tag;
    wire [NCTA_WIDTH-1:0]   rsp_cta_id;

    wire icache_req_fire = icache_req_valid && icache_req_ready;

    assign req_tag = sched_wid;

    VX_dp_ram #(
        .DATAW (PC_BITS + `VX_CFG_NUM_THREADS + NCTA_WIDTH),
        .SIZE  (NUM_WARPS),
        .RDW_MODE ("R"),
        .LUTRAM (1)
    ) tag_store (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (icache_req_fire),
        .wren  (1'b1),
        .waddr (req_tag),
        .wdata ({schedule_if.data.PC, schedule_if.data.tmask, schedule_if.data.cta_id}),
        .raddr (rsp_tag),
        .rdata ({rsp_PC, rsp_tmask, rsp_cta_id})
    );

    `RUNTIME_ASSERT((!schedule_if.valid || schedule_if.data.PC != 0),
        ("invalid PC=0x%0h, wid=%0d, tmask=%b (#%0d)", to_fullPC(schedule_if.data.PC), schedule_if.data.wid, schedule_if.data.tmask, schedule_if.data.uuid))

`ifdef VX_CFG_EXT_C_ENABLE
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
    assign {rsp_uuid, rsp_tag} = icache_bus_if.rsp_data.tag;
    assign rsp_wid = rsp_tag;
    `UNUSED_VAR (fetch_if.group_next)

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
    `ifdef VX_CFG_EXT_RWIN_ENABLE
        .rsp_rwin             (icache_rsp_pd[0]),
    `endif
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
    // Direct path (no RVC): scheduler PC → icache request → fetch_if.
    // ------------------------------------------------------------------------

    assign icache_req_valid = schedule_if.valid;
    assign icache_req_addr  = schedule_if.data.PC[`CLOG2(ICACHE_WORD_SIZE)-(`VX_CFG_XLEN-PC_BITS) +: ICACHE_ADDR_WIDTH];
    assign icache_req_wid   = sched_wid;
    assign icache_req_uuid  = schedule_if.data.uuid;
    assign schedule_if.ibuf_pop = fetch_if.ibuf_pop;
    assign schedule_if.ready = icache_req_ready;

    if (FETCH_GROUP > 1) begin : g_fetch_group
        // The response leaves with the PC's instruction. The second one of its
        // pair waits here one cycle for decode to ask for it (group_next), which
        // it does only while the warp's instruction buffer has room, so decode
        // takes it at once and holds back the next response for that cycle only.
        // The warp stays stalled meanwhile and keeps its tag_store entry.
        localparam WORD_LSB = 2 - (`VX_CFG_XLEN - PC_BITS);

        wire             second = fetch_if.group_next;
        wire             icache_word;
        wire [WID_W-1:0] icache_wid;
        wire [1:0][31:0] icache_instrs = icache_bus_if.rsp_data.data;
        wire [UUID_WIDTH-1:0] icache_uuid;

        assign icache_req_tag = {icache_req_uuid, schedule_if.data.PC[WORD_LSB], icache_req_wid};
        assign {icache_uuid, icache_word, icache_wid} = icache_bus_if.rsp_data.tag;

        reg [31:0]      instr_r;
        reg [WID_W-1:0] wid_r;
        always @(posedge clk) begin
            if (icache_bus_if.rsp_valid && ~second) begin
                instr_r <= icache_instrs[1];
                wid_r   <= icache_wid;
            end
        end

    `ifdef UUID_ENABLE
        // the warp's next id, which the scheduler counts when decode reports the
        // second instruction
        reg [UUID_WIDTH-1:0] uuid_r;
        always @(posedge clk) begin
            if (icache_bus_if.rsp_valid && ~second) begin
                uuid_r <= icache_uuid + UUID_WIDTH'(1);
            end
        end
        assign rsp_uuid = second ? uuid_r : icache_uuid;
    `else
        assign rsp_uuid = icache_uuid;
    `endif

        logic [PC_BITS-1:0] fetch_PC;
        always @(*) begin
            fetch_PC = rsp_PC;
            fetch_PC[WORD_LSB] = second || icache_word;
        end
        `UNUSED_VAR (rsp_PC[WORD_LSB])

        assign rsp_tag             = second ? wid_r : icache_wid;
        assign fetch_if.valid      = second || icache_bus_if.rsp_valid;
        assign fetch_if.data.PC    = fetch_PC;
        assign fetch_if.data.instr = second ? instr_r : icache_instrs[icache_word];
    `ifdef VX_CFG_EXT_RWIN_ENABLE
        // not built: register windows need VX_CFG_ICACHE_L0_FETCH_GROUP 1
        assign fetch_if.data.instr2 = 32'd0;
        assign fetch_if.data.rwin2  = 1'b0;
        assign fetch_if.data.rwin   = 1'b0;
        `UNUSED_VAR (icache_rsp_pd)
    `endif
        assign icache_bus_if.rsp_ready = fetch_if.ready && ~second;

        `RUNTIME_ASSERT(~second || fetch_if.ready, ("%t: *** %s the fetch group's second instruction found its instruction buffer full, wid=%0d", $time, INSTANCE_ID, fetch_if.data.wid))
    end else begin : g_no_fetch_group
        assign fetch_if.valid      = icache_bus_if.rsp_valid;
        if (RWIN_FUSED_FETCH) begin : g_fused_fetch
            // An 8-byte fetch word: the instruction at PC, and with it the
            // word's upper half, so that decode takes a window write and the
            // instruction it names together. Decode reads the second word only
            // when PC is the lower half.
            localparam WORD_LSB = 2 - (`VX_CFG_XLEN - PC_BITS);
            wire [1:0][31:0] rsp_words = icache_bus_if.rsp_data.data;
            // The PC's half of the word travels with the request, as a fetch
            // group's word does, and returns in the L0's registered response
            // tag beside the predecode bits: the word select and decode's
            // fusion test start at a flop, not at the tag store's read.
            wire rsp_hi;
            assign icache_req_tag = {icache_req_uuid, schedule_if.data.PC[WORD_LSB], icache_req_wid};
            assign {rsp_uuid, rsp_hi, rsp_tag} = icache_bus_if.rsp_data.tag;
            logic [PC_BITS-1:0] fetch_PC;
            always @(*) begin
                fetch_PC = rsp_PC;
                fetch_PC[WORD_LSB] = rsp_hi;
            end
            `UNUSED_VAR (rsp_PC[WORD_LSB])
            assign fetch_if.data.PC     = fetch_PC;
            assign fetch_if.data.instr  = rsp_words[rsp_hi];
            assign fetch_if.data.instr2 = rsp_words[1];
        `ifdef VX_CFG_EXT_RWIN_ENABLE
            assign fetch_if.data.rwin   = icache_rsp_pd[rsp_hi];
            assign fetch_if.data.rwin2  = icache_rsp_pd[1];
        `endif
        end else begin : g_word_fetch
            assign icache_req_tag      = {icache_req_uuid, icache_req_wid};
            assign {rsp_uuid, rsp_tag} = icache_bus_if.rsp_data.tag;
            assign fetch_if.data.PC    = rsp_PC;
            assign fetch_if.data.instr = icache_bus_if.rsp_data.data;
        `ifdef VX_CFG_EXT_RWIN_ENABLE
            assign fetch_if.data.instr2 = 32'd0;
            assign fetch_if.data.rwin2  = 1'b0;
            assign fetch_if.data.rwin   = icache_rsp_pd[0];
        `endif
        end
        assign icache_bus_if.rsp_ready = fetch_if.ready;
        `UNUSED_VAR (fetch_if.group_next)
    end

    assign fetch_if.data.tmask  = rsp_tmask;
    assign fetch_if.data.wid    = NW_WIDTH'(rsp_tag);
    assign fetch_if.data.cta_id = rsp_cta_id;
    assign fetch_if.data.uuid   = rsp_uuid;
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
