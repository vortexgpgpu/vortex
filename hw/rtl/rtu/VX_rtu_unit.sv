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

// VX_rtu_unit — the RTU's per-core SFU PE. It is a slot RAM, a beat streamer,
// and the core's trace handles.
//
// The RAM is the hit window, and it holds traversal RESULTS only:
//   the RTU is its ONLY writer    — no instruction writes a slot
//   the shader is its ONLY reader — GETWF/GETW/WAIT read a slot into the FP/GP file
//   the RTU never reads it back   — so it has no read port facing the RTU
// One writer, one reader: a plain 1W1R BRAM, no arbiter, no mirror. It is
// lane-packed (one word holds every lane's copy of a slot) and addressed by
// {warp, slot} — the RTU traces a whole warp, so there is no simd group to index.
// It holds ONE record per warp, whichever of the warp's traces wrote it last.
//
// A ray therefore never lands here. The TRACE burst hands it to the traversal
// datapath directly (see VX_rtu_bus_if): the CFG uop rings the arm doorbell with
// the ray's warp-uniform half, and ORIGIN/DIR/ARM stream the per-lane half out of
// their own register operands as RAY beats. Nothing buffers it on the way — the
// RTU core's staging entry IS the destination. An intersection shader's t and
// hitAttribute come back the same way, on its CONTINUE.
//
// Trace handles. A warp may hold up to RTU_TRACE_DEPTH open traces, each in a
// staging entry of its own: handle = j * NUM_WARPS + wid, j < RTU_TRACE_DEPTH.
// A TRACE's CFG uop takes its warp's first free entry; with none free it holds
// execute until one frees. Entries are the warp's alone, and only the warp's
// own parked WAITs or a flush the RTU core completes by itself free one, so no
// op queued behind the TRACE is ever needed for that and the in-order SFU
// cannot wedge. A handle is released when the WAIT that consumes its terminal
// record completes.
//
// Records land as the RTU core writes them: one whose warp holds a single open
// trace as soon as it is ready, any other when a WAIT asks for it. A WAIT names
// its handle to the core (a WAIT beat) and completes once the window holds that
// handle's record:
//   FETCH   — the record has not reached the window yet
//   REFETCH — it did, and a later record of another handle overwrote it
//   CONSUME — it is in the window now; the core may let its trace go
//
// The core may evict a parked trace to device memory. Its SPILLED notice is
// acknowledged on the req channel, behind every CONTINUE already sent, so the
// core knows none is still on its way. A CONTINUE for a spilled trace waits in
// a one-entry buffer while a RESTORE brings the trace back, and goes out once
// the RESTORED notice lands; a second one, or a WAIT for that trace, waits at
// execute until then.
//
// A warp that starts over (a new program on it) with a trace still open -- a
// lane left without reading its terminal -- flushes it: a FLUSH beat per open
// handle, and the warp does not trace again until the core has let each go.

`include "VX_define.vh"

module VX_rtu_unit import VX_gpu_pkg::*, VX_rtu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = `VX_CFG_NUM_THREADS,
    parameter RTU_TAG_WIDTH = 1
) (
    input wire clk,
    input wire reset,

    input wire [SFU_BLOCK_W-1:0] block_idx,

    // SFU PE-style request/response interfaces
    VX_execute_if.slave     execute_if,
    VX_result_if.master     result_if,

    // socket-shared RTU bus (the RTU core is the master; this unit is its slave)
    VX_rtu_bus_if.master    rtu_bus_if,

    // warp unlock (-> scheduler)
    VX_sched_unlock_if.master sched_unlock_if,

    // the warps running a program: one that starts over finds no trace open
    input  wire [`VX_CFG_NUM_WARPS-1:0] active_warps
);

    typedef result_if.header_t header_t;
    typedef result_if.data_t result_t;

    `UNUSED_SPARAM (INSTANCE_ID)
    // The block's warps are told apart by their wid; the handles and the
    // per-warp state keep the core-wide numbering the RTU core uses.
    `UNUSED_VAR (block_idx)

    localparam NW        = `VX_CFG_NUM_WARPS;
    localparam H         = RTU_HANDLES;
    localparam HB        = RTU_HND_BITS;
    localparam D         = RTU_TRACE_DEPTH;
    localparam DB        = `LOG2UP(D);
    // This SFU block serves the warps with wid mod NUM_SFU_BLOCKS == block_idx;
    // its window holds their records, indexed by the block-local warp id.
    localparam NLW       = SFU_BLOCK_WARPS;
    localparam RAM_SIZE  = NLW * RTUW_SLOT_COUNT;
    localparam RAM_ADDRW = `LOG2UP(RAM_SIZE);
    localparam RAM_DATAW = 32 * NUM_LANES;

    // The address concatenates {warp, slot}; the slot stride must be a power of
    // two or that concatenation degenerates into a multiplier.
    `STATIC_ASSERT(((1 << RTUW_SLOT_BITS) == RTUW_SLOT_COUNT),
        ("window slot count must be a power of two"))

    // The RTU traces a whole warp at a time: one arm hands it one ray per lane.
    // A narrower SFU would split a TRACE into a simd group per doorbell, each
    // group a separate trace with its own staging entry and record, which the
    // warp's single WAIT could not gather. Trace a full warp, or do not build the
    // RTU. (This is also what makes the RAM address a bare {warp, slot}.)
    `STATIC_ASSERT((NUM_LANES == `VX_CFG_NUM_THREADS),
        ("the RTU requires VX_CFG_NUM_SFU_LANES == VX_CFG_NUM_THREADS"))
    `STATIC_ASSERT((H <= (1 << `VX_RT_CB_HANDLE_BITS)),
        ("a trace handle must fit the CONTINUE's handle field"))

    wire [RTUW_OP_BITS-1:0]   op   = execute_if.data.op_args.rtuw.op;
    wire [2:0]                uop  = execute_if.data.op_args.rtuw.uop;
    wire                      pl   = execute_if.data.op_args.rtuw.pl;
    wire [RTUW_SLOT_BITS-1:0] slot = execute_if.data.op_args.rtuw.slot[RTUW_SLOT_BITS-1:0];
    wire [NW_WIDTH-1:0]       wid  = execute_if.data.header.wid;

    // Register the outgoing RTU bus at this module boundary so the core->socket
    // seam launches at a flop (see VX_rtu_bus_slice). We drive the internal
    // working copy; the RTU core registers the direction it sources.
    VX_rtu_bus_if #(
        .NUM_LANES (NUM_LANES),
        .TAG_WIDTH (RTU_TAG_WIDTH)
    ) rtu_bus_w ();

    VX_rtu_bus_slice #(
        .NUM_LANES   (NUM_LANES),
        .TAG_WIDTH   (RTU_TAG_WIDTH),
        .SRC_WIDTH   (1),  // a unit does not know its own index; the arbiter fills it in
        .ARM_OUT_BUF (3),  // the RTU always takes an arm, so this may be registered
        .REQ_OUT_BUF (3),  // register the ray/continue beats we source
        .SLV_OUT_BUF (0)   // win registered by the RTU core output
    ) rtu_bus_reg (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (rtu_bus_w),
        .bus_out_if (rtu_bus_if)
    );

    // ── the slot RAM ───────────────────────────────────────────────────────
    // Written by the RTU, read by the shader. Neither port is ever contended, so
    // the RTU is never made to wait for a write and a read never waits for it.
    wire win_note = (rtu_bus_w.win_data.notice != RTU_WIN_NOTICE_BITS'(RTU_WIN_WRITE));
    wire                      win_v    = rtu_bus_w.win_valid && ~win_note;
    wire [NW_WIDTH-1:0]       win_wid  = rtu_bus_w.win_data.wid;
    wire [SFU_BLOCK_NW_W-1:0] win_lid  = wid_to_sfu_local(win_wid);
    wire [RTUW_SLOT_BITS-1:0] win_slot = rtu_bus_w.win_data.slot;
    wire [HB-1:0]             win_hnd  = rtu_bus_w.win_data.hnd;
    `UNUSED_VAR (rtu_bus_w.win_data.tag)

    assign rtu_bus_w.win_ready = 1'b1;

    wire                       core_rden;
    wire [RTUW_SLOT_BITS-1:0]  core_slot;
    wire [SFU_BLOCK_NW_W-1:0]  core_lid;
    wire [NUM_LANES-1:0][31:0] core_rdata;

    VX_dp_ram #(
        .DATAW    (RAM_DATAW),
        .SIZE     (RAM_SIZE),
        .WRENW    (NUM_LANES),
        .OUT_REG  (1),
        .RDW_MODE ("R")
    ) win_ram (
        .clk   (clk),
        .reset (reset),
        .read  (core_rden),
        .write (win_v),
        .wren  (rtu_bus_w.win_data.mask),
        .waddr (RAM_ADDRW'({win_lid, win_slot})),
        .wdata (rtu_bus_w.win_data.data),
        .raddr (RAM_ADDRW'({core_lid, core_slot})),
        .rdata (core_rdata)
    );

    // ── op classification ──────────────────────────────────────────────────
    wire is_trace = (op == RTUW_OP_TRACE);
    wire is_cfg   = is_trace && (uop == RTUW_UOP_CFG);   // rings the arm
    wire is_ray   = is_trace && ~is_cfg;                 // ORIGIN | DIR | ARM
    wire is_wait  = (op == RTUW_OP_WAIT);
    wire is_cont  = (op == RTUW_OP_CB_RET);              // CONTINUE reuses CB_RET
    wire is_plcfg = is_cfg && pl;                        // + per-lane config beats

    // Ops whose result word comes out of the RAM, AT THE EXECUTE STAGE.
    wire is_read = (op == RTUW_OP_GETWF) || (op == RTUW_OP_GETW);

    // The handle a WAIT or CONTINUE names rides rs1 (above the action bits for a
    // CONTINUE). It is warp-uniform, so it is read from the first active lane,
    // picked by a priority tree over the lanes (no lane index is decoded).
    wire [NUM_LANES-1:0][HB-1:0] ln_wait_hnd, ln_cont_hnd;
    wire [NUM_LANES-1:0][2*HB-1:0] ln_hnds;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_ln_rs1
        wire [31:0] ln_rs1 = execute_if.data.rs1_data[i][31:0];
        assign ln_wait_hnd[i] = HB'(ln_rs1);
        assign ln_cont_hnd[i] = HB'(ln_rs1 >> `VX_RT_CB_HANDLE_SHIFT);
        assign ln_hnds[i]     = {ln_wait_hnd[i], ln_cont_hnd[i]};
        `UNUSED_VAR (ln_rs1)
    end
    wire [HB-1:0] wait_hnd, cont_hnd;
    VX_find_first #(
        .N     (NUM_LANES),
        .DATAW (2 * HB)
    ) first_hnd (
        .valid_in  (execute_if.data.header.tmask),
        .data_in   (ln_hnds),
        .data_out  ({wait_hnd, cont_hnd}),
        `UNUSED_PIN (valid_out)
    );

    // ── handle state ───────────────────────────────────────────────────────
    reg [H-1:0]               h_open;   // a trace holds the handle
    reg [H-1:0]               h_gen;    // toggles with each trace that takes it
    reg [H-1:0]               h_seen;   // a record of its current step reached the window
    reg [H-1:0]               h_cand;   // its last record is a candidate awaiting a CONTINUE
    reg [H-1:0][NUM_LANES-1:0] h_unread; // its lanes yet to read their terminal status
    reg [H-1:0]               h_spl;    // its trace is evicted from its slot
    reg [H-1:0]               h_flq;    // a FLUSH beat is owed
    reg [H-1:0]               h_fls;    // flushing: not handed out until FLUSHED
    reg [NW-1:0]              active_warps_r;
    wire [NW-1:0]             w_start = active_warps & ~active_warps_r;

    // ── spill notices ──────────────────────────────────────────────────────
    wire note_spilled  = rtu_bus_w.win_valid && (rtu_bus_w.win_data.notice == RTU_WIN_NOTICE_BITS'(RTU_WIN_SPILLED));
    wire note_restored = rtu_bus_w.win_valid && (rtu_bus_w.win_data.notice == RTU_WIN_NOTICE_BITS'(RTU_WIN_RESTORED));
    wire note_flushed  = rtu_bus_w.win_valid && (rtu_bus_w.win_data.notice == RTU_WIN_NOTICE_BITS'(RTU_WIN_FLUSHED));
    reg          ack_pend;   // a SPILLED notice to acknowledge
    reg [HB-1:0] ack_hnd;

    // the CONTINUE held for a spilled trace
    reg                       cb_valid;
    reg                       cb_sent;    // its RESTORE is away
    reg [HB-1:0]              cb_hnd;
    reg [NUM_LANES-1:0]       cb_lanes;
    reg [NUM_LANES-1:0][RTU_CB_ACTION_BITS-1:0] cb_act;
    reg [NUM_LANES-1:0][31:0] cb_t, cb_attr;
    reg                       cb_beat;    // replaying: its second beat is next

    // ── per-warp state ─────────────────────────────────────────────────────
    reg [NW-1:0]              resp_ready;   // the window holds an unconsumed record
    reg [NW-1:0][HB-1:0]      resp_hnd;     // ... of this handle
    reg [NW-1:0]              resp_cand;    // ... and it is a candidate
    reg [NW-1:0][NUM_LANES-1:0] resp_term;  // ... lanes whose status in it is terminal
    reg [NW-1:0][HB-1:0]      burst_hnd;    // the handle of the warp's TRACE burst

    // ── the parked WAIT — a long-latency op MUST NOT hold the execute stage ────
    // execute_if is ONE in-order port shared by every warp, so a WAIT that sat
    // there until its record landed would head-of-line block every OTHER warp's
    // TRACE burst — the very ops that would feed the RTU its next ray.
    //
    // So a WAIT RETIRES from execute_if as soon as its WAIT beat is away, and
    // parks here. Its writeback is issued when the window holds its handle's
    // record. The warp does not run on — decode wstalls it at WAIT and the unlock
    // below is what releases it — so the semantics are unchanged; only the
    // execute port is freed. A warp parks at most one WAIT, so one entry per warp
    // is exact.
    reg [NW-1:0]              wait_pend;
    reg [NW-1:0][HB-1:0]      wait_hnd_r;
    header_t [NW-1:0]         wait_hdr;
    reg [NW-1:0]              wait_done;    // parked, and the window holds its handle's record

    // ── result stage (the RAM read is synchronous) ─────────────────────────
    // One op is accepted per cycle into s1; its word arrives from the RAM on the
    // next, where result_if presents it.
    reg          s1_valid;
    reg          s1_from_ram;
    reg [HB-1:0] s1_hnd;      // a CFG uop's result: the trace handle
    header_t     s1_header;

    wire s1_ready = ~s1_valid || result_if.ready;

    // A waking parked WAIT (below) OWNS the result stage in the cycle it fires. Every
    // execute-stage op that needs a writeback must therefore hold off, or it would
    // retire from execute_if with its result silently dropped — and its scoreboard
    // entry would never clear. Only the WAIT *park* itself may proceed alongside a
    // wake: parking produces no word.
    wire wake_fire;
    wire s1_grant = s1_ready && ~wake_fire;
    wire cfg_arm_fire;

    // ── the warp's free entry ──────────────────────────────────────────────
    // A TRACE suspends its warp until its burst is away, so no second TRACE of
    // the warp reaches execute before the first has opened its handle.
    wire [NW-1:0][D-1:0] w_open, w_fls;
    wire [NW-1:0][DB-1:0] w_free_j;
    wire [NW-1:0]        w_has_free;
    wire [NW-1:0][HB-1:0] w_free_hnd;   // the handle the warp's next TRACE takes
    for (genvar w = 0; w < NW; ++w) begin : g_wfree
        for (genvar j = 0; j < D; ++j) begin : g_j
            assign w_open[w][j] = h_open[j * NW + w];
            assign w_fls[w][j]  = h_fls[j * NW + w];
        end
        VX_priority_encoder #(
            .N (D)
        ) free_pe (
            .data_in    (~w_open[w]),
            `UNUSED_PIN (onehot_out),
            .index_out  (w_free_j[w]),
            .valid_out  (w_has_free[w])
        );
        // j * NW + w: with a power-of-two NW the warp's bits sit below j's, no adder
        if ((NW > 1) && `IS_POW2(NW)) begin : g_cat
            assign w_free_hnd[w] = HB'({w_free_j[w], NW_WIDTH'(w)});
        end else begin : g_add
            assign w_free_hnd[w] = HB'(32'(w_free_j[w]) * NW + w);
        end
    end

    // registered, so the lookup stays off execute_if.ready
    reg [NW-1:0] w_free_r;
    always @(posedge clk) begin
        if (reset) begin
            w_free_r <= '0;
        end else begin
            for (integer w = 0; w < NW; ++w) begin
                w_free_r[w] <= w_has_free[w] && ~(| w_fls[w]) && ~w_start[w];
            end
        end
    end

    // ── the arm doorbell: the CFG uop ──────────────────────────────────────
    // Lane-packed config rides lanes 1..3 of rs1 (the implicit vx_wgather layout:
    // lane1=scene, lane2=payload, lane3=flags|cull). The trace ABI requires
    // NUM_LANES >= 4; clamp the indices so narrower builds (which never issue
    // TRACE) still elaborate. A TRACE.PL rings the arm, then streams each lane's
    // flags|cull (rs2) and scene (rs3) as RTU_PL_CFG_BEATS config beats (the
    // scene's XLEN/32 words: two beats on RV32, three on RV64).
    localparam CFG_L1 = (NUM_LANES > 1) ? 1 : 0;
    localparam CFG_L2 = (NUM_LANES > 2) ? 2 : 0;
    localparam CFG_L3 = (NUM_LANES > 3) ? 3 : 0;

    // The ALU does not execute an all-masked packet, so on an ALU narrower than
    // the warp WGATHER writes the config only in packets holding an active
    // lane: the config is read from the first of them.
    localparam CFGW = `VX_CFG_MEM_ADDR_WIDTH + `VX_CFG_XLEN + 32;
    wire [CFGW-1:0] cfg_data;

    if (`VX_CFG_NUM_ALU_LANES < NUM_LANES) begin : g_cfg_select
        localparam GRP_LANES = `VX_CFG_NUM_ALU_LANES;
        localparam NUM_GRPS  = NUM_LANES / GRP_LANES;
        wire [NUM_GRPS-1:0]           grp_live;
        wire [NUM_GRPS-1:0][CFGW-1:0] grp_cfg;
        for (genvar g = 0; g < NUM_GRPS; ++g) begin : g_grps
            assign grp_live[g] = (| execute_if.data.header.tmask[g * GRP_LANES +: GRP_LANES]);
            assign grp_cfg[g]  = {execute_if.data.rs1_data[g * GRP_LANES + 1][`VX_CFG_MEM_ADDR_WIDTH-1:0],
                                  execute_if.data.rs1_data[g * GRP_LANES + 2],
                                  execute_if.data.rs1_data[g * GRP_LANES + 3][31:0]};
        end
        VX_find_first #(
            .N     (NUM_GRPS),
            .DATAW (CFGW)
        ) cfg_select (
            .data_in   (grp_cfg),
            .valid_in  (grp_live),
            .data_out  (cfg_data),
            `UNUSED_PIN (valid_out)
        );
    end else begin : g_cfg_fixed
        assign cfg_data = {execute_if.data.rs1_data[CFG_L1][`VX_CFG_MEM_ADDR_WIDTH-1:0],
                           execute_if.data.rs1_data[CFG_L2],
                           execute_if.data.rs1_data[CFG_L3][31:0]};
    end

    // The handle this TRACE takes: the warp's first free entry.
    wire [HB-1:0] cfg_hnd = w_free_hnd[wid];
    `RUNTIME_ASSERT(~execute_if.valid || (32'(cfg_hnd) == 32'(w_free_j[wid]) * NW + 32'(wid)),
        ("%t: *** %s: wid=%0d free handle %0d is not j * NW + wid", $time, INSTANCE_ID, wid, cfg_hnd))

    // ── the req channel: RAY beats, CONTINUE and WAIT ──────────────────────
    // Each streams one per-lane word per beat straight out of the op's registers,
    // so the op is held at execute_if until its last beat is taken:
    //
    //   CFG.PL : 2 beats — rs2,rs3  = flags|cull, scene (ray beats 8..9);
    //            RV64: 3 beats, + rs3[63:32] = the scene's high word (beat 10)
    //   ORIGIN : 3 beats — rs1..rs3 = f0,f1,f2 (origin)
    //   DIR    : 3 beats — rs1..rs3 = f3,f4,f5 (direction)
    //   ARM    : 2 beats — rs1,rs2  = f6,f7    (t_min, t_max)
    //   CONT   : 2 beats — rs2,rs3  = the shader's t, then its hitAttribute
    //   WAIT   : 1 beat  — the handle it blocks on
    //
    // The RTU is always ready here (it is waiting for exactly these), so a beat
    // only ever waits on the outgoing register slice.
    //
    // A CONTINUE with no open candidate retires as a no-op (defensive — correct
    // kernels only issue one inside the yield loop).
    reg  [1:0] rb_cnt;
    // The handle's candidate/spill state and the held CONTINUE's match are
    // looked up per lane, and the first active lane's are then picked by the
    // priority tree: the same value the first lane's handle would read.
    wire [NUM_LANES-1:0][2:0] ln_look;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_ln_hnd
        assign ln_look[i] = {h_cand[ln_cont_hnd[i]], h_spl[ln_cont_hnd[i]], (cb_hnd == ln_wait_hnd[i])};
    end
    wire cand_f, spl_f, held_f;
    VX_find_first #(
        .N     (NUM_LANES),
        .DATAW (3)
    ) first_look (
        .valid_in  (execute_if.data.header.tmask),
        .data_in   (ln_look),
        .data_out  ({cand_f, spl_f, held_f}),
        `UNUSED_PIN (valid_out)
    );
    wire cont_want = is_cont && cand_f;
    // one for a spilled trace goes to the buffer instead -- decided before its
    // first beat: one already under way finishes, and reaching the trace in
    // its slot calls the eviction off. A WAIT for the trace whose CONTINUE is
    // held waits for it to go out.
    wire cont_spl  = cont_want && spl_f && (rb_cnt == 2'd0);
    wire wait_held = is_wait && cb_valid && held_f;

    wire is_stream = is_ray || is_plcfg || (cont_want && ~cont_spl) || (is_wait && ~wait_held);
    // A TRACE.PL config uop sends RTU_PL_CFG_BEATS beats: flags|cull and the
    // scene's XLEN/32 words (two beats on RV32, three on RV64).
    wire is_2beat  = cont_want || (is_plcfg && (RTU_PL_CFG_BEATS == 2)) || (is_trace && (uop == RTUW_UOP_ARM));

    // Side beats own the req channel between two ops' bursts: the spill
    // acknowledgement, the held CONTINUE's RESTORE, then its replay.
    wire side_ack  = ack_pend;
    wire side_want = cb_valid && ~cb_sent;
`ifdef SIMULATION
    wire side_rep  = cb_valid && cb_sent && ~h_spl[cb_hnd];
`endif
    wire [HB-1:0] flq_hnd;
    wire [H-1:0]  flq_oh;
    wire          side_flush;
    VX_priority_encoder #(
        .N     (H),
        .MODEL (2)
    ) flq_pe (
        .data_in    (h_flq),
        .onehot_out (flq_oh),
        .index_out  (flq_hnd),
        .valid_out  (side_flush)
    );
    // Whether a side beat is owed is registered off the next state of the terms
    // it reads (below), so the flush scan and the held handle's spill lookup
    // stay off every path that waits on side_v.
    reg  side_any_r;
    wire side_v    = (rb_cnt == 2'd0) && side_any_r;
`ifdef SIMULATION
    `RUNTIME_ASSERT(side_any_r == (side_ack || side_want || side_flush || side_rep),
        ("%t: *** %s: the registered side-beat flag disagrees with its terms", $time, INSTANCE_ID))
`endif
    wire side_is_ack   = ~cb_beat && side_ack;
    wire side_is_want  = ~cb_beat && ~side_ack && side_want;
    wire side_is_flush = ~cb_beat && ~side_ack && ~side_want && side_flush;
    wire side_is_rep   = ~side_is_ack && ~side_is_want && ~side_is_flush;   // a replay beat
`ifdef VX_DBG_RTU_REQ_STALL
    // a debug control: the req channel refuses beats on a pseudo-random half
    // of the cycles, so a beat of a burst can be held back while notices land
    reg [15:0] dbg_lfsr;
    always @(posedge clk) begin
        if (reset) begin
            dbg_lfsr <= 16'hACE1;
        end else begin
            dbg_lfsr <= {dbg_lfsr[14:0], dbg_lfsr[15] ^ dbg_lfsr[13] ^ dbg_lfsr[12] ^ dbg_lfsr[10]};
        end
    end
    wire req_ready = rtu_bus_w.req_ready && dbg_lfsr[0];
`else
    wire req_ready = rtu_bus_w.req_ready;
`endif
    wire side_fire = side_v && req_ready;

    wire [1:0] rb_last = is_wait ? 2'd0 : (is_2beat ? 2'd1 : 2'd2);   // index of the final beat

    // Hold the LAST beat until the result stage can take the op with it: then a
    // beat leaving is the op retiring, and there is no "beats done, op still here"
    // state to track. A WAIT produces no word, and a TRACE.PL's last config beat
    // waits for its arm to be away.
    reg  plcfg_armed;

    // A CFG uop arms only with a free entry; a TRACE.PL's config beats follow
    // its arm, which may have taken the warp's last one.
    wire cfg_ok = w_free_r[wid];
    `RUNTIME_ASSERT(~(cfg_arm_fire && ~w_has_free[wid]),
        ("%t: *** %s: wid=%0d issued a TRACE without a staging entry", $time, INSTANCE_ID, wid))
    wire rb_end  = (rb_cnt == rb_last);
    wire last_ok = (is_wait || s1_grant) && (~is_plcfg || plcfg_armed);
    wire rb_more = execute_if.valid && is_stream && (~rb_end || last_ok) && ~side_v
                && (~is_plcfg || plcfg_armed || cfg_ok);
    wire rb_fire = rb_more && req_ready;

    // Beat source select: rs1,rs2,rs3 by index — shifted up one for a CONT or a
    // TRACE.PL config uop. Source 3 is rs3's high word: the third config beat
    // of a TRACE.PL on RV64, which carries the scene's upper half.
    // The beat's fields take the CONTINUE from its decode: a CONTINUE sends a
    // beat of its own only when it holds a candidate, so the candidate lookup
    // stays off the payload.
    wire [1:0] rb_src = (is_cont || is_plcfg) ? (rb_cnt + 2'd1) : rb_cnt;

    reg [NUM_LANES-1:0][31:0] rb_data;
    always @(*) begin
        for (integer i = 0; i < NUM_LANES; ++i) begin
            case (rb_src)
                2'd0:    rb_data[i] = execute_if.data.rs1_data[i][31:0];
                2'd1:    rb_data[i] = execute_if.data.rs2_data[i][31:0];
                2'd2:    rb_data[i] = execute_if.data.rs3_data[i][31:0];
            `ifdef VX_CFG_XLEN_64
                default: rb_data[i] = execute_if.data.rs3_data[i][63:32];
            `else
                default: rb_data[i] = execute_if.data.rs3_data[i][31:0];
            `endif
            endcase
        end
    end

    // A RAY beat's index names the field it carries.
    reg [RTU_REQ_AUX_BITS-1:0] ray_base;
    always @(*) begin
        case (uop)
            RTUW_UOP_ORIGIN: ray_base = RTU_REQ_AUX_BITS'(0);
            RTUW_UOP_DIR:    ray_base = RTU_REQ_AUX_BITS'(3);
            RTUW_UOP_ARM:    ray_base = RTU_REQ_AUX_BITS'(6);
            default:         ray_base = RTU_REQ_AUX_BITS'(RTU_BEAT_PL_CFG);
        endcase
    end

    // What the WAIT tells the core about the record it wants.
    wire wait_present = resp_ready[wid] && (resp_hnd[wid] == wait_hnd);
    wire [1:0] wait_kind = wait_present ? RTU_WAIT_CONSUME
                         : (h_seen[wait_hnd] ? RTU_WAIT_REFETCH : RTU_WAIT_FETCH);
    // Lanes of one trace may read its terminal in different WAITs; the core
    // lets the trace go on the one whose lanes are the last to.
    // (each handle checks its unread lanes against the op's mask; the handle
    // then selects one bit)
    wire [H-1:0] h_last;
    for (genvar k = 0; k < H; ++k) begin : g_h_last
        assign h_last[k] = ~(| (h_unread[k] & ~execute_if.data.header.tmask));
    end
    wire wait_last = h_last[wait_hnd];

    // The CONTINUE carries the action word of every lane it answers for, its
    // active lanes. The scheduler applies an action only to a lane that holds a
    // candidate; a candidate lane not executing this CONTINUE answers in a
    // later one.
    wire [NUM_LANES-1:0][RTU_CB_ACTION_BITS-1:0] cont_act;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_cont_act
        assign cont_act[i] = execute_if.data.rs1_data[i][RTU_CB_ACTION_BITS-1:0];
    end

    wire [HB-1:0] side_hnd = side_is_ack ? ack_hnd : (side_is_flush ? flq_hnd : cb_hnd);

`ifdef VX_DBG_RTU_REQ_STALL
    assign rtu_bus_w.req_valid          = (rb_more || side_v) && dbg_lfsr[0];
`else
    assign rtu_bus_w.req_valid          = rb_more || side_v;
`endif
    assign rtu_bus_w.req_data.kind      = side_v ? (side_is_rep ? RTU_REQ_CONT
                                                  : (side_is_flush ? RTU_REQ_WAIT : RTU_REQ_RESTORE))
                                        : (is_wait ? RTU_REQ_WAIT : (is_cont ? RTU_REQ_CONT : RTU_REQ_RAY));
    assign rtu_bus_w.req_data.src       = 1'b0;  // the arbiter's grant is the real one
    assign rtu_bus_w.req_data.hnd       = side_v ? side_hnd
                                        : (is_wait ? wait_hnd : (is_cont ? cont_hnd
                                        : ((is_plcfg && ~plcfg_armed) ? cfg_hnd : burst_hnd[wid])));
    assign rtu_bus_w.req_data.aux       = side_v ? {(side_is_flush ? RTU_WAIT_FLUSH : 2'b00), h_gen[side_hnd], side_is_ack}
                                        : (is_wait ? {wait_kind, h_gen[wait_hnd], wait_last}
                                                   : (ray_base + RTU_REQ_AUX_BITS'(rb_cnt)));
    assign rtu_bus_w.req_data.lanes     = side_v ? cb_lanes : execute_if.data.header.tmask;
    assign rtu_bus_w.req_data.data      = side_v ? (cb_beat ? cb_attr : cb_t) : rb_data;
    assign rtu_bus_w.req_data.cb_action = side_v ? cb_act : cont_act;

    // the arm: a uniform TRACE's CFG uop retiring, a TRACE.PL's ahead of its beats
    assign rtu_bus_w.arm_valid            = execute_if.valid && is_cfg && cfg_ok
                                         && (pl ? ~plcfg_armed : s1_grant);
    assign rtu_bus_w.arm_data.src         = 1'b0;   // the arbiter's grant is the real one
    assign rtu_bus_w.arm_data.hnd         = cfg_hnd;
    assign rtu_bus_w.arm_data.gen         = ~h_gen[cfg_hnd];
    assign rtu_bus_w.arm_data.pl          = pl;
    assign rtu_bus_w.arm_data.mask        = execute_if.data.header.tmask;
    assign {rtu_bus_w.arm_data.scene_base,
            rtu_bus_w.arm_data.payload_ptr,
            rtu_bus_w.arm_data.cull_mask,
            rtu_bus_w.arm_data.flags}     = cfg_data;
    assign rtu_bus_w.arm_data.tag         = RTU_TAG_WIDTH'(execute_if.data.header.uuid);

    assign cfg_arm_fire = rtu_bus_w.arm_valid && rtu_bus_w.arm_ready;

    // ── the status write ──────────────────────────────────────────────────
    // The last write of a record: the window now holds that handle's record.
    wire status_wr = win_v && (win_slot == RTUW_SLOT_BITS'(`VX_RT_STATUS));
    wire [NUM_LANES-1:0] win_term;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_win_term
        assign win_term[i] = (rtu_bus_w.win_data.data[i] == 32'(`VX_RT_STS_DONE_HIT))
                          || (rtu_bus_w.win_data.data[i] == 32'(`VX_RT_STS_DONE_MISS));
    end

    // ── the parked-WAIT completion: pick a warp whose record has landed ───
    // Its status word comes out of the same RAM port an execute-stage read uses, so
    // the two arbitrate for the result stage. The parked WAIT wins: it has already
    // retired from execute_if and the warp behind it is stalled on nothing else,
    // while a GETW at execute_if can simply wait a cycle. wait_done is
    // registered off the next state of the terms it reads (below), so the
    // handle compare stays off the pick.
`ifdef SIMULATION
    wire [NW-1:0] wait_done_ref;
    for (genvar w = 0; w < NW; ++w) begin : g_wait_done_ref
        assign wait_done_ref[w] = wait_pend[w] && resp_ready[w] && (resp_hnd[w] == wait_hnd_r[w]);
    end
    `RUNTIME_ASSERT(wait_done == wait_done_ref,
        ("%t: *** %s: the registered WAIT wake disagrees with its terms", $time, INSTANCE_ID))
`endif

    wire [NW_WIDTH-1:0] wake_wid;
    wire [NW-1:0]       wake_oh;
    wire                wake_valid;
    VX_priority_encoder #(
        .N     (NW),
        .MODEL (2)   // a prefix-OR one-hot: the per-warp and per-handle updates take it
    ) wake_picker (
        .data_in    (wait_done),
        .onehot_out (wake_oh),
        .index_out  (wake_wid),
        .valid_out  (wake_valid)
    );

    assign wake_fire = wake_valid && s1_ready;

    // A record names a handle of its own warp, so a warp's waking WAIT only ever
    // touches one of that warp's D handles: each warp works out, ahead of the
    // pick, what its wake would leave unread and whether that releases the
    // handle, and the pick only selects.
    wire [NW-1:0][DB-1:0]        resp_j;       // resp_hnd[w] == resp_j[w] * NW + w
    wire [NW-1:0][NUM_LANES-1:0] wk_unread;    // the handle's unread lanes after the wake
    wire [NW-1:0]                wk_release;   // ... and the wake releases it
    for (genvar w = 0; w < NW; ++w) begin : g_wake_w
        wire [D-1:0][NUM_LANES-1:0] w_unread;
        for (genvar j = 0; j < D; ++j) begin : g_j
            assign w_unread[j] = h_unread[j * NW + w];
        end
        assign resp_j[w]     = DB'(32'(resp_hnd[w]) / NW);
        assign wk_unread[w]  = w_unread[resp_j[w]] & ~(wait_hdr[w].tmask & resp_term[w]);
        assign wk_release[w] = ~resp_cand[w] && (wk_unread[w] == '0);
    end

    `RUNTIME_ASSERT(~status_wr || ((32'(win_hnd) % NW) == 32'(win_wid)),
        ("%t: *** %s: a record of handle %0d names warp %0d", $time, INSTANCE_ID, win_hnd, win_wid))

    // ── op completion ─────────────────────────────────────────────────────
    // A stream op retires with its last beat (a WAIT parks with it); a uniform
    // CFG with its arm; everything else needs only the result stage.
    wire read_fire   = execute_if.valid && is_read && s1_grant;
    wire stream_fire = rb_fire && rb_end;
    wire wait_fire   = stream_fire && is_wait;
    wire cont_nop    = execute_if.valid && is_cont && ~cand_f && s1_grant;
    wire cont_hold   = execute_if.valid && cont_spl && ~cb_valid && s1_grant;

    // The op retiring, flattened per op: it is execute_if.ready, which the
    // dispatch buffer's whole payload loads on, so it is written as terms over
    // the decode, the beat count and the first lane's lookups.
    localparam [1:0] PLCFG_LAST = (RTU_PL_CFG_BEATS == 2) ? 2'd1 : 2'd2;
    wire rb_0     = (rb_cnt == 2'd0);
    wire rb_1     = (rb_cnt == 2'd1);
    wire ray_last = is_ray && ((uop == RTUW_UOP_ARM) ? rb_1 : (rb_cnt == 2'd2));
    wire pl_last  = is_plcfg && plcfg_armed && (rb_cnt == PLCFG_LAST);
    wire beat_go  = req_ready && ~side_v;
    // the terms that wait on no lookup, and the guards of those that do
    wire fire_e   = execute_if.valid
                 && ((s1_grant && (is_read
                                || (is_cfg && ~pl && cfg_ok && rtu_bus_w.arm_ready)
                                || ((ray_last || pl_last) && beat_go)
                                || (is_cont && rb_1 && req_ready)))
                  || (is_wait && rb_0 && beat_go && ~cb_valid));
    wire fire_c   = execute_if.valid && s1_grant && is_cont;   // with no candidate
    wire fire_cs  = fire_c && rb_0 && ~cb_valid;               // held for its spilled trace
    wire fire_w   = execute_if.valid && is_wait && rb_0 && beat_go;  // not behind the held one
    // Each lane combines its own lookups with the guards, and the first active
    // lane's bit is picked last, so the lookups meet the guards before the pick.
    wire [NUM_LANES-1:0] ln_fire;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_ln_fire
        assign ln_fire[i] = (fire_c && ~ln_look[i][2]) || (fire_cs && ln_look[i][1]) || (fire_w && ~ln_look[i][0]);
    end
    wire fire_l;
    VX_find_first #(
        .N     (NUM_LANES),
        .DATAW (1)
    ) first_fire (
        .valid_in  (execute_if.data.header.tmask),
        .data_in   (ln_fire),
        .data_out  (fire_l),
        `UNUSED_PIN (valid_out)
    );
    wire op_fire  = fire_e || fire_l;
`ifdef SIMULATION
    wire op_fire_ref = read_fire || stream_fire || cont_nop || cont_hold || (cfg_arm_fire && ~pl);
    `RUNTIME_ASSERT(op_fire == op_fire_ref,
        ("%t: *** %s: wid=%0d the flattened op retire disagrees with its terms", $time, INSTANCE_ID, wid))
`endif

    `RUNTIME_ASSERT(~(op_fire && ~stream_fire && (rb_cnt != 2'd0)),
        ("%t: *** %s: wid=%0d retired an op with its burst half sent", $time, INSTANCE_ID, wid))

    `RUNTIME_ASSERT(~(note_spilled && ack_pend),
        ("%t: *** %s: a second SPILLED notice before the first was acknowledged", $time, INSTANCE_ID))

    `RUNTIME_ASSERT(~(execute_if.valid && is_wait && wait_pend[wid]),
        ("%t: *** %s: wid=%0d issued a second WAIT with one already parked",
            $time, INSTANCE_ID, wid))

    // ── the warp unlock ───────────────────────────────────────────────────
    // Both ops that wstall their warp at decode are released here, by the op
    // itself retiring — never by a traversal event, so the pulse can never race
    // the stall it clears (the stall is set at decode, strictly earlier).
    //
    //   TRACE — the ARM uop's last beat: the RTU now has the ray, so the burst is
    //           done. The warp runs on to its WAIT, which re-stalls it.
    //   WAIT  — the wake: the window holds the record it named.
    //
    // trace_burst_end is stream_fire for an ARM uop, spelled out: an ARM is a
    // 2-beat ray stream, so the handle lookups that decide whether a CONTINUE
    // or WAIT streams (first active lane, rs1, h_cand, cb_hnd) stay off the
    // unlock path into the warp scheduler.
    wire is_arm          = is_trace && (uop == RTUW_UOP_ARM);
    wire trace_burst_end = execute_if.valid && is_arm && (rb_cnt == 2'd1) && s1_grant && ~side_v && req_ready;
    `RUNTIME_ASSERT(trace_burst_end == (stream_fire && is_arm),
        ("%t: *** %s: wid=%0d ARM burst end disagrees with its stream fire", $time, INSTANCE_ID, wid))
    // The release is registered, so no path from the result stage's ready
    // reaches the scheduler's stall state.
    VX_pipe_register #(
        .DATAW  (1 + NW_WIDTH),
        .RESETW (1)
    ) unlock_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({(trace_burst_end || wake_fire), (trace_burst_end ? wid : wake_wid)}),
        .data_out ({sched_unlock_if.valid, sched_unlock_if.wid})
    );

    // The RAM read: a waking WAIT reads its warp's STATUS slot; an execute-stage
    // read reads the slot its op names.
    assign core_rden = read_fire || wake_fire;
    assign core_slot = wake_fire ? RTUW_SLOT_BITS'(`VX_RT_STATUS) : slot;
    assign core_lid  = wid_to_sfu_local(wake_fire ? wake_wid : wid);

    // ── next state of the handle and per-warp state ───────────────────────
    // Each element works out its own next value from the events that name it:
    // handle k = j * NW + w is warp w's j-th, and a write that names a handle
    // by a register (cfg_hnd, resp_hnd, cont_hnd) decodes to k here, reading
    // the element itself where the original lookup read it at that index. The
    // order of the cases is the priority of the events (the later one wins).
    wire cont_rec_fire = execute_if.valid && is_cont && (rb_cnt == 2'd1) && s1_grant && ~side_v && req_ready;
    wire cont_hold_ok  = execute_if.valid && is_cont && (rb_cnt == 2'd0) && ~cb_valid && s1_grant;

    wire [H-1:0]                h_open_n, h_gen_n, h_seen_n, h_cand_n, h_spl_n, h_flq_n, h_fls_n;
    wire [H-1:0][NUM_LANES-1:0] h_unread_n;
`ifdef SIMULATION
    wire [H-1:0]                cont_clr;
`endif
    for (genvar j = 0; j < D; ++j) begin : g_hj
        for (genvar w = 0; w < NW; ++w) begin : g_hw
            localparam k = j * NW + w;
            wire win_k   = (win_hnd == HB'(k));
            wire cfg_k   = cfg_arm_fire && (wid == NW_WIDTH'(w)) && (w_free_j[w] == DB'(j));
            wire wake_k  = wake_fire && wake_oh[w] && (resp_j[w] == DB'(j));
            wire rel_k   = wake_k && wk_release[w];
            wire flush_k = note_flushed && win_k;
            wire stat_k  = status_wr && win_k;
            // a leaked trace is flushed once: a handle already flushing is left as it is
            wire start_k = w_start[w] && h_open[k] && ~h_fls[k];
            // a CONTINUE resolving this handle's candidate: its last beat away, or held
            wire cont_k  = (cont_hnd == HB'(k)) && h_cand[k]
                        && (cont_rec_fire || (cont_hold_ok && h_spl[k]));
        `ifdef SIMULATION
            assign cont_clr[k] = cont_k;
        `endif

            assign h_open_n[k]   = ~(flush_k || rel_k) && (cfg_k || h_open[k]);
            assign h_gen_n[k]    = h_gen[k] ^ cfg_k;
            assign h_seen_n[k]   = stat_k || (~(flush_k || cont_k || rel_k || cfg_k) && h_seen[k]);
            assign h_cand_n[k]   = stat_k ? rtu_bus_w.win_data.is_cand
                                          : (~(flush_k || cont_k || cfg_k) && h_cand[k]);
            assign h_unread_n[k] = flush_k ? '0
                                 : (wake_k ? (h_unread[k] & ~(wait_hdr[w].tmask & resp_term[w]))
                                 : (cfg_k ? execute_if.data.header.tmask : h_unread[k]));
            assign h_spl_n[k]    = ~(flush_k || (note_restored && win_k))
                                && ((note_spilled && win_k) || (~cfg_k && h_spl[k]));
            assign h_flq_n[k]    = start_k || (~(side_fire && side_is_flush && flq_oh[k]) && h_flq[k]);
            assign h_fls_n[k]    = ~flush_k && (start_k || h_fls[k]);
        end
    end

`ifdef SIMULATION
    `RUNTIME_ASSERT(cont_clr == ((((stream_fire && cont_want) || cont_hold) ? H'(1) : H'(0)) << cont_hnd),
        ("%t: *** %s: wid=%0d CONTINUE resolution disagrees with its handle", $time, INSTANCE_ID, wid))
`endif
    `RUNTIME_ASSERT(~wake_fire || (32'(resp_j[wake_wid]) * NW + 32'(wake_wid) == 32'(resp_hnd[wake_wid])),
        ("%t: *** %s: wid=%0d woke on a record of another warp's handle", $time, INSTANCE_ID, wake_wid))

    wire [NW-1:0] wait_pend_n, resp_ready_n, wait_done_n, wait_wr, resp_wr, burst_wr;
    for (genvar w = 0; w < NW; ++w) begin : g_warp_n
        wire wake_w = wake_fire && wake_oh[w];
        wire stat_w = status_wr && (win_wid == NW_WIDTH'(w));
        wire fl_w   = note_flushed && (win_wid == NW_WIDTH'(w)) && (resp_hnd[w] == win_hnd);
        // A warp's WAIT is copied while it waits at execute, so the copy is its
        // own once it parks; nothing reads it before (a warp parks one WAIT).
        assign wait_wr[w]      = execute_if.valid && is_wait && (wid == NW_WIDTH'(w));
        wire   wait_park       = wait_fire && (wid == NW_WIDTH'(w));
        assign burst_wr[w]     = cfg_arm_fire && (wid == NW_WIDTH'(w));
        assign resp_wr[w]      = stat_w;
        assign wait_pend_n[w]  = ~wake_w && (wait_park || wait_pend[w]);
        assign resp_ready_n[w] = stat_w || (~(wake_w || fl_w) && resp_ready[w]);
        // wait_done on the next values, one case per write. A warp with its
        // WAIT at execute has none parked (asserted), so it cannot wake now and
        // is parked next exactly when the WAIT parks.
        wire   eq_new          = resp_wr[w] ? (win_hnd == wait_hnd) : (resp_hnd[w] == wait_hnd);
        wire   eq_old          = resp_wr[w] ? (win_hnd == wait_hnd_r[w]) : (resp_hnd[w] == wait_hnd_r[w]);
        assign wait_done_n[w]  = resp_ready_n[w] && (wait_wr[w] ? (wait_fire && eq_new)
                                                                : (~wake_w && wait_pend[w] && eq_old));
    end

    // a warp starting over drops the CONTINUE held for its trace
    wire [NW-1:0] cb_wstart;
    for (genvar w = 0; w < NW; ++w) begin : g_cb_wstart
        assign cb_wstart[w] = w_start[w] && (((NW > 1) && `IS_POW2(NW)) ? (NW_WIDTH'(cb_hnd) == NW_WIDTH'(w)) : ((32'(cb_hnd) % NW) == w));
    end
    wire cb_drop = cb_valid && ~cb_beat && (| cb_wstart);

    // ── sequential state ───────────────────────────────────────────────────
    always @(posedge clk) begin
        if (reset) begin
            h_open     <= '0;
            h_gen      <= '0;
            h_seen     <= '0;
            h_cand     <= '0;
            h_spl      <= '0;
            h_flq      <= '0;
            h_fls      <= '0;
            resp_ready <= '0;
            wait_pend  <= '0;
            wait_done  <= '0;
        end else begin
            h_open     <= h_open_n;
            h_gen      <= h_gen_n;
            h_seen     <= h_seen_n;
            h_cand     <= h_cand_n;
            h_spl      <= h_spl_n;
            h_flq      <= h_flq_n;
            h_fls      <= h_fls_n;
            h_unread   <= h_unread_n;
            resp_ready <= resp_ready_n;
            wait_pend  <= wait_pend_n;
            wait_done  <= wait_done_n;
            for (integer w = 0; w < NW; ++w) begin
                // park the WAIT: it retires now, and answers later
                if (wait_wr[w]) begin
                    wait_hnd_r[w] <= wait_hnd;
                    wait_hdr[w]   <= execute_if.data.header;
                end
                // a TRACE takes its handle
                if (burst_wr[w]) begin
                    burst_hnd[w] <= w_free_hnd[w];
                end
                // Last, so a record landing in the same cycle as the op it unblocks
                // wins: the record is the newer event.
                if (resp_wr[w]) begin
                    resp_hnd[w]  <= win_hnd;
                    resp_cand[w] <= rtu_bus_w.win_data.is_cand;
                    resp_term[w] <= win_term;
                end
            end
        end
    end

    // the result stage. Its word registers are read only while s1_valid, so
    // they load whenever the stage can take a word (the op that takes it
    // retires that cycle; otherwise s1_valid is clear next).
    header_t     wake_hdr;
    always @(*) begin
        wake_hdr = '0;
        for (integer w = 0; w < NW; ++w) begin
            wake_hdr |= wake_oh[w] ? wait_hdr[w] : '0;
        end
    end
    always @(posedge clk) begin
        if (reset) begin
            s1_valid <= 1'b0;
        end else begin
            if (s1_valid && result_if.ready) begin
                s1_valid <= 1'b0;
            end
            // A waking WAIT owns the result stage; otherwise the execute-stage op does.
            // A parked WAIT does NOT enter s1 when it retires — it has no word yet.
            if (wake_fire || (op_fire && ~wait_fire)) begin
                s1_valid <= 1'b1;
            end
        end
        if (s1_ready) begin
            s1_from_ram <= wake_fire || is_read;
            s1_header   <= wake_fire ? wake_hdr : execute_if.data.header;
        end
        if (s1_grant) begin
            s1_hnd <= is_cfg ? (plcfg_armed ? burst_hnd[wid] : cfg_hnd) : '0;
        end
    end

    // the burst counter and the TRACE.PL arm
    always @(posedge clk) begin
        if (reset) begin
            rb_cnt      <= 2'd0;
            plcfg_armed <= 1'b0;
        end else begin
            // The last beat retires the op, so the counter always lands back at 0.
            if (rb_fire) begin
                rb_cnt <= rb_end ? 2'd0 : (rb_cnt + 2'd1);
            end
            if (cfg_arm_fire && pl) begin
                plcfg_armed <= 1'b1;
            end
            if (stream_fire && is_plcfg) begin
                plcfg_armed <= 1'b0;
            end
        end
    end

    // the side beats: the spill acknowledgement and the held CONTINUE
    always @(posedge clk) begin
        if (reset) begin
            ack_pend <= 1'b0;
            cb_valid <= 1'b0;
            cb_beat  <= 1'b0;
        end else begin
            if (cont_hold) begin
                cb_valid <= 1'b1;
                cb_sent  <= 1'b0;
                cb_beat  <= 1'b0;
            end
            if (side_fire) begin
                if (side_is_ack) begin
                    ack_pend <= 1'b0;
                end else if (side_is_rep) begin
                    cb_beat <= ~cb_beat;
                    if (cb_beat) begin
                        cb_valid <= 1'b0;
                    end
                end else if (~side_is_flush) begin
                    cb_sent <= 1'b1;
                end
            end
            if (note_spilled) begin
                ack_pend <= 1'b1;
                ack_hnd  <= win_hnd;
            end
            if (cb_drop) begin
                cb_valid <= 1'b0;
            end
        end
    end

    // The held CONTINUE's payload follows the op at execute while none is held,
    // so it holds the CONTINUE that cont_hold takes, and its wide enable is a
    // register rather than the spill lookup. It is read only while held: a side
    // beat of another kind carries it, but the RTU core reads a beat's lanes,
    // data and actions only on a CONTINUE.
    always @(posedge clk) begin
        if (~cb_valid) begin
            cb_hnd   <= cont_hnd;
            cb_lanes <= execute_if.data.header.tmask;
            cb_act   <= cont_act;
            for (integer i = 0; i < NUM_LANES; ++i) begin
                cb_t[i]    <= execute_if.data.rs2_data[i][31:0];
                cb_attr[i] <= execute_if.data.rs3_data[i][31:0];
            end
        end
    end

    // the side-beat flag, on the next values of the terms it reads (each in
    // the priority of the block above); a held CONTINUE replays only once its
    // RESTORE is away, so the handle it looks up is the one already held
    wire ack_pend_n = note_spilled || (ack_pend && ~(side_fire && side_is_ack));
    wire cb_valid_n = ~cb_drop && ~(side_fire && side_is_rep && cb_beat) && (cont_hold || cb_valid);
    wire cb_sent_n  = (side_fire && ~side_is_ack && ~side_is_rep && ~side_is_flush) || (~cont_hold && cb_sent);
    wire side_any_n = ack_pend_n
                   || (cb_valid_n && ~cb_sent_n)
                   || (| h_flq_n)
                   || (cb_valid_n && cb_sent_n && ~h_spl_n[cb_hnd]);
    always @(posedge clk) begin
        if (reset) begin
            side_any_r <= 1'b0;
        end else begin
            side_any_r <= side_any_n;
        end
    end

    // a warp that starts over flushes the traces it left open
    always @(posedge clk) begin
        if (reset) begin
            active_warps_r <= '0;
        end else begin
            active_warps_r <= active_warps;
        end
    end

    // ── result path ───────────────────────────────────────────────────────
    // A slot read returns its word; a CFG uop returns the trace handle; the
    // posted stream ops write back zero.
    result_t rsp_data_out;
    assign rsp_data_out.header = s1_header;
`ifdef VX_CFG_XLEN_64
`ifdef VX_CFG_EXT_F_ENABLE
    // A single-precision slot read into a 64-bit FP register must be NaN-boxed.
    wire rsp_is_float = (get_reg_type(s1_header.rd) == REG_TYPE_F);
`else
    wire rsp_is_float = 1'b0;
`endif
`endif
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rsp_data
        wire [31:0] rsp_word = s1_from_ram ? core_rdata[i] : 32'(s1_hnd);
    `ifdef VX_CFG_XLEN_64
        assign rsp_data_out.data[i] = rsp_is_float ? {32'hffffffff, rsp_word} : 64'(rsp_word);
    `else
        assign rsp_data_out.data[i] = rsp_word;
    `endif
    end

    assign result_if.valid  = s1_valid;
    assign result_if.data   = rsp_data_out;
    assign execute_if.ready = op_fire;

`ifdef DBG_TRACE_RTU
    always @(posedge clk) begin
        if (execute_if.valid && execute_if.ready) begin
            `TRACE(1, ("%t: %s rtuw-op: wid=%0d, PC=0x%0h, tmask=%b, op=%0d, slot=%0d (#%0d)\n",
                $time, INSTANCE_ID, execute_if.data.header.wid, execute_if.data.header.PC,
                execute_if.data.header.tmask, op, slot, execute_if.data.header.uuid))
        end
    end
`endif

endmodule
