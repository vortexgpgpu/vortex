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

// VX_rtu_core — socket-shared ray-traversal engine, and the sole WRITER of the
// hit window (see VX_rtu_bus_if). Rays stage on arrival, a pool of SLOTS
// traverses several of them at once, and the scheduler's shared front end
// switches between resident contexts whenever one parks on memory.
//
// Two structures:
//
//   STAGING  one entry per trace handle of every core this RTU serves
//            ({src, hnd}: D entries for each warp).
//            An arm and its RAY beats land here UNCONDITIONALLY: the unit hands
//            out a handle only when its entry is free, so the arm's ready is a
//            constant 1 and a TRACE burst can never stall in the in-order SFU
//            while holding the issue lock. The staging RAM is the SINGLE home of
//            the incoming ray: a slot holds a POINTER to its entry, never a copy,
//            and a record's object-ray and t_max words are read back from these
//            same rows at write-back. An entry is released once its terminal
//            record has been consumed.
//
//   SLOTS    RTU_NUM_SLOTS traversals in flight, P per core served.
//            A slot owns NUM_LANES contexts (NUM_CTX = NUM_SLOTS * NUM_LANES)
//            inside the scheduler, or, with RTU_CTX_POOL_ENABLE, its lanes take
//            contexts from a pool of NUM_CTX as their rays land and a launch
//            waits for the pool to hold its lanes; here it is a small
//            descriptor: the staging pointer, the warp identity, and a
//            record-walk FSM. The fill engine claims a free slot of the
//            trace's core for a staged ray and streams
//            the per-lane rays into the scheduler's ray store, lane by lane — each
//            lane starts traversing as its ray lands. A staged trace may claim a
//            slot only while the core's free slots cover its warp's remaining
//            claim (free >= min(D, P) - k for a warp holding k slots), so traces
//            without nesting traverse one per core; with RTU_CTX_POOL_ENABLE
//            the rule is shared: a warp holding none needs more than
//            RSV = min(1, P - 1) free and a warp holding one any free slot.
//            A warp may hold more open
//            traces (D) than its core has slots: a nested trace that finds none
//            free has a parked one evicted (below).
//
// The result record lives in the scheduler's window store, one field-row (all
// lanes) per word: the record write-back here is an address counter over those
// rows, plus the object-ray rows read from staging, with the status written
// LAST — writing it is what completes the warp's parked WAIT. The unit's window
// holds one record per warp, so a record is written when it is ready only if
// its warp holds no other open trace; otherwise it is held in its slot until a
// WAIT names it.
//
// A parked trace (record held, candidate awaiting its CONTINUE, terminal
// awaiting its consumption) keeps its slot. Only when a staged trace of a core
// cannot be admitted while every occupied slot of that core holds a parked
// trace is the lowest of them evicted: its rows go to its spill
// record in device memory through the RTCache (write-through), and its slot
// frees once the unit has acknowledged the SPILLED notice -- every CONTINUE the
// unit sent before seeing it reaches the trace in its slot, and calls the
// eviction off. A WAIT or the unit's RESTORE brings a spilled trace back: the
// fill engine reloads its rays from staging, its rows come back from memory,
// and it parks as it was. A trace brought back is not evictable until served.

`include "VX_define.vh"

module VX_rtu_core import VX_gpu_pkg::*, VX_rtu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = `VX_CFG_NUM_THREADS,  // = one context per thread of a warp
    parameter NUM_WARPS = `VX_CFG_NUM_WARPS,    // warps a source core can have in flight
    parameter NUM_SRCS  = 1,   // cores this RTU serves
    parameter TAG_WIDTH = 1,
    parameter CACHE_DATA_SIZE = `VX_CFG_MEM_BLOCK_SIZE,
    parameter CACHE_TAG_WIDTH = 1
) (
    input wire clk,
    input wire reset,

    // device-wide index of the first core served
    input wire [CORE_ID_WIDTH-1:0] core_base,

    // the spill region's base
    VX_dcr_bus_if.slave  dcr_bus_if,

`ifdef PERF_ENABLE
    output rtu_perf_t    perf_rtu,
`endif

    // window bus (this core is the master)
    VX_rtu_bus_if.slave  rtu_bus_if,

    // RTCache port
    VX_mem_bus_if.master cache_bus_if
);
    // The slot spans the walk writes must each be contiguous, or the base+index
    // addressing below silently targets the wrong slots.
    `STATIC_ASSERT((`VX_RT_OBJECT_RAY_ORIGIN == RTU_RES_BASE + RTU_RES_HIT),
        ("the object ray must abut the hit attributes"))
    `STATIC_ASSERT((`VX_RT_CB_HANDLE == RTU_RES_BASE + RTU_RES_CAND - 1),
        ("the candidate result slots must be one contiguous span"))

    localparam SRC_WIDTH = `UP(`CLOG2(NUM_SRCS));
    localparam H         = RTU_HANDLES;
    localparam HB        = RTU_HND_BITS;
    localparam D         = RTU_TRACE_DEPTH;

    `STATIC_ASSERT((NUM_WARPS == `VX_CFG_NUM_WARPS),
        ("the trace handles are numbered over VX_CFG_NUM_WARPS"))
    // handle = j * NUM_WARPS + wid: its low bits are its warp only for a power-of-two NUM_WARPS above one
    localparam HND_WID_LOW = (NUM_WARPS > 1) && `IS_POW2(NUM_WARPS);

    // Register the outgoing bus/cache interfaces at this module boundary so the
    // SLR-crossing seams launch/capture at flops (see VX_rtu_bus_slice).
    VX_rtu_bus_if #(
        .NUM_LANES (NUM_LANES),
        .TAG_WIDTH (TAG_WIDTH),
        .SRC_WIDTH (SRC_WIDTH)
    ) rtu_bus_w ();

    VX_rtu_bus_slice #(
        .NUM_LANES   (NUM_LANES),
        .TAG_WIDTH   (TAG_WIDTH),
        .SRC_WIDTH   (SRC_WIDTH),
        .ARM_OUT_BUF (0),  // arm_ready is a constant 1; nothing to register
        .REQ_OUT_BUF (0),  // req already registered upstream (unit/arb)
        .SLV_OUT_BUF (3)   // register our outgoing window accesses
    ) rtu_bus_reg (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (rtu_bus_if),
        .bus_out_if (rtu_bus_w)
    );

    VX_mem_bus_if #(
        .DATA_SIZE (CACHE_DATA_SIZE),
        .TAG_WIDTH (CACHE_TAG_WIDTH)
    ) cache_bus_w ();

    VX_mem_bus_slice #(
        .DATA_SIZE   (CACHE_DATA_SIZE),
        .TAG_WIDTH   (CACHE_TAG_WIDTH),
        .REQ_OUT_BUF (3),  // register our outgoing RTCache request
        .RSP_OUT_BUF (0)   // response registered by the RTCache output
    ) cache_bus_reg (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (cache_bus_w),
        .bus_out_if (cache_bus_if)
    );
    `UNUSED_SPARAM (INSTANCE_ID)
    localparam LINE_BITS = `VX_CFG_MEM_BLOCK_SIZE * 8;

    // ── the slot pool ─────────────────────────────────────────────────
    localparam NUM_SLOTS = `VX_CFG_RTU_NUM_SLOTS;
`ifdef VX_CFG_RTU_CTX_POOL_ENABLE
    localparam CTX_POOL  = 1;
`else
    localparam CTX_POOL  = 0;
`endif
    localparam NUM_CTX   = `VX_CFG_RTU_NUM_CTX;
    localparam NUM_TL    = NUM_SLOTS * NUM_LANES;   // the trace lanes {slot, lane}
    localparam SLOT_W    = `LOG2UP(NUM_SLOTS);
    localparam CTX_TAG_W = `LOG2UP(NUM_CTX);
    localparam TL_W      = `LOG2UP(NUM_TL);
    localparam LANE_W    = `LOG2UP(NUM_LANES);
    localparam NLW       = `CLOG2(NUM_LANES+1);
    localparam AVW       = `CLOG2(NUM_CTX+1);

    `STATIC_ASSERT((CTX_POOL != 0) || (NUM_CTX == NUM_TL),
        ("VX_CFG_RTU_NUM_CTX must equal RTU_NUM_SLOTS * NUM_THREADS: a slot owns its contexts"))
    `STATIC_ASSERT((CTX_POOL == 0) || (((NUM_CTX % NUM_LANES) == 0) && (NUM_CTX >= NUM_LANES)),
        ("the RTU context pool must take a whole warp, in whole warps"))
    `STATIC_ASSERT(((NUM_SLOTS % NUM_SRCS) == 0),
        ("RTU slots must be a whole number per core served"))
    // slots per core served, and how many of them one warp's traces can claim
    localparam P         = NUM_SLOTS / NUM_SRCS;
    localparam KEEP      = (D < P) ? D : P;
    // the shared reserve rule follows the context pool (a pure win there)
    localparam SHARED_RSV = CTX_POOL;

    // MERGE_DEPTH — the MSHR file that merges duplicate node fetches. This core
    // issues one request per context per fetch (per-context tags), which is
    // exactly what MERGE_DEPTH=0 selects; a config that raised it would describe
    // a machine this core is not. Fail the build instead of diverging silently.
    `STATIC_ASSERT((`VX_CFG_RTU_MERGE_DEPTH == 0),
        ("VX_CFG_RTU_MERGE_DEPTH > 0 is not implemented: this core does not merge node fetches"))

    // A trace's warp-uniform config (scene, payload, flags|cull) arrives in
    // lanes 1-3 of a WGATHER'd register. WGATHER writes them under any active
    // mask, but it gathers within groups of 4 lanes, so an ALU narrower than the
    // warp must hold a whole group in each packet.
    `STATIC_ASSERT(((`VX_CFG_NUM_ALU_LANES == `VX_CFG_NUM_THREADS) || ((`VX_CFG_NUM_ALU_LANES % 4) == 0)),
        ("the RTU's config is packed by WGATHER, which gathers within groups of 4 lanes: VX_CFG_NUM_ALU_LANES must be a multiple of 4"))
    `STATIC_ASSERT(((`VX_CFG_NUM_THREADS % `VX_CFG_NUM_ALU_LANES) == 0),
        ("the RTU's config is packed by WGATHER, which gathers within groups of 4 lanes: VX_CFG_NUM_ALU_LANES must divide VX_CFG_NUM_THREADS"))

    // ── ray staging: one entry per {src, hnd} ─────────────────────────
    localparam NUM_STG   = NUM_SRCS * H;
    localparam STG_IDX_W = `LOG2UP(NUM_STG);
    localparam BEAT_W    = RTU_BEAT_BITS;

    function automatic [STG_IDX_W-1:0] stg_index(input [SRC_WIDTH-1:0] src, input [HB-1:0] hnd);
        stg_index = STG_IDX_W'(32'(src) * H + 32'(hnd));
    endfunction

    reg [NUM_STG-1:0]                stg_armed;   // the arm's scalars are here
    reg [NUM_STG-1:0]                stg_full;    // all RTU_RAY_BEATS ray words are here
    reg [NUM_STG-1:0]                stg_gen;     // the trace generation the arm named
    reg [NUM_STG-1:0]                stg_pl;      // a TRACE.PL: config beats 8.. (RTU_BEAT_PL_LAST) are per lane
    reg [NUM_STG-1:0]                stg_waited;  // a WAIT asked for its record before it was ready
    reg [NUM_STG-1:0]                stg_wlast;   // ... and its lanes were the last to read it
    reg [NUM_STG-1:0]                stg_wref;    // ... and it was a REFETCH (a spilled trace's)
    // a trace evicted to its spill record, and how it was parked
    localparam [1:0] SP_HELD = 2'd0, SP_CBWAIT = 2'd1, SP_DELIV = 2'd2;
    reg [NUM_STG-1:0]                stg_spl;
    reg [NUM_STG-1:0][1:0]           stg_spl_st;
    reg [NUM_STG-1:0]                stg_spl_cand;
    reg [NUM_STG-1:0]                stg_rst;     // ... and something asked for it back
    reg [NUM_STG-1:0]                stg_ntc;     // a RESTORED notice is owed to its unit
    // its warp started over with it open: let go once parked, no record written
    reg [NUM_STG-1:0]                stg_orph;
    reg [NUM_STG-1:0]                stg_fntc;    // a FLUSHED notice is owed

    // ── per-slot descriptors ──────────────────────────────────────────
    localparam [3:0] T_IDLE   = 4'd0,  // free
                     T_FILL   = 4'd1,  // the fill engine is streaming its rays
                     T_BUSY   = 4'd2,  // traversing
                     T_WRITE  = 4'd3,  // writing the record back (terminal | candidate)
                     T_CBWAIT = 4'd4,  // candidate returned; await the CONTINUE's t
                     T_CBATTR = 4'd5,  // ... and its hitAttribute (CONT beat 1)
                     T_RESUME = 4'd6,  // release this slot's yield barrier
                     T_RWAIT  = 4'd7,  // await the resume commit -> next batch | terminal record
                     T_HELD   = 4'd8,  // record ready; its warp holds another trace and no WAIT asked yet
                     T_DELIV  = 4'd9,  // terminal record written; await the WAIT that consumes it
                     T_RSTR   = 4'd10; // a spilled trace coming back: rays, rows, walk state
    reg [NUM_SLOTS-1:0][3:0]           tstate;

    reg [NUM_SLOTS-1:0][NUM_LANES-1:0] req_mask;
    reg [NUM_SLOTS-1:0][TAG_WIDTH-1:0] req_tag;
    reg [NUM_SLOTS-1:0][STG_IDX_W-1:0] req_stg;      // the staging entry it launched from
    reg [NUM_SLOTS-1:0][SRC_WIDTH-1:0] req_src;      // its core
    reg [NUM_SLOTS-1:0][HB-1:0]        req_hnd;      // its handle, for the record
    reg [NUM_SLOTS-1:0][NW_WIDTH-1:0]  req_wid;      // its warp, for the window write
    reg [NUM_SLOTS-1:0][`VX_CFG_XLEN-1:0] req_payload;  // warp-uniform; staged for the callbacks
    reg [NUM_SLOTS-1:0]                is_cand;
    reg [NUM_SLOTS-1:0]                wb_waited;    // the record being written was asked for
    reg [NUM_SLOTS-1:0]                wb_last;      // ... by the trace's last reader
    reg [NUM_SLOTS-1:0][NUM_LANES-1:0][RTU_CB_ACTION_BITS-1:0] cont_action;
    reg [NUM_SLOTS-1:0][NUM_LANES-1:0] cont_lanes;   // the lanes the CONTINUE answers for
    reg [NUM_SLOTS-1:0]                pinned;       // brought back, not yet served

    wire [NUM_SLOTS-1:0] parked;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_parked
        assign parked[s] = (tstate[s] == T_HELD) || (tstate[s] == T_CBWAIT) || (tstate[s] == T_DELIV);
    end

    // ── the scheduler ─────────────────────────────────────────────────
    wire                       ss_valid;
    wire [SLOT_W-1:0]          ss_slot;
    wire [NUM_LANES-1:0]       ss_mask;
    wire                       rw_valid;
    wire [TL_W-1:0]            rw_tl;
    wire [RTU_RAY_BEATS*32-1:0] rw_data;
    wire [15:0]                rw_flags;
    wire [7:0]                 rw_cull;
    wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] rw_scene;
    wire                       rw_restore;

    wire                       sc_valid;      // a slot's trace left for its spill record
    wire [SLOT_W-1:0]          sc_slot;
    wire                       sl_valid;      // ... and came back
    wire [SLOT_W-1:0]          sl_slot;
    wire                       sl_running;
    wire [NUM_LANES-1:0]       sl_mask, sl_hit, sl_attr, sl_yld, sl_objv, sl_prs;
    wire [NUM_LANES-1:0][RTU_CB_TYPE_BITS-1:0] sl_cbtype;
    wire                       sd_valid;      // its committed t
    wire [SLOT_W-1:0]          sd_slot;
    wire [NUM_LANES*32-1:0]    sd_data;
    wire [NUM_LANES-1:0]       sd_mask;
    wire                       cl_valid, cl_ready;   // its lanes' walk state
    wire [TL_W-1:0]            cl_tl;
    wire [31:0]                cl_yld_t, cl_yld_ki, cl_yld_ko;

    wire [NUM_SLOTS-1:0]       sch_busy, sch_done, sch_yield;
    wire [NUM_TL-1:0]          sch_hit, sch_yld, sch_attrv, sch_objv, sch_prs;
    wire [NUM_TL-1:0][RTU_CB_TYPE_BITS-1:0] sch_cbtype;
    // the same flags slot by slot: a slot's lanes are one slot-indexed select
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] sch_hit_s, sch_yld_s, sch_attrv_s, sch_objv_s, sch_prs_s;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0][RTU_CB_TYPE_BITS-1:0] sch_cbtype_s;
    assign sch_hit_s    = sch_hit;
    assign sch_yld_s    = sch_yld;
    assign sch_attrv_s  = sch_attrv;
    assign sch_objv_s   = sch_objv;
    assign sch_prs_s    = sch_prs;
    assign sch_cbtype_s = sch_cbtype;
    wire [NUM_SLOTS-1:0]       sch_resume;
    wire [NUM_TL-1:0][RTU_CB_ACTION_BITS-1:0] sch_action;
    wire [NUM_TL-1:0]          sch_answered;
    wire                       ctx_resv_valid;
    wire [NLW-1:0]             ctx_resv_cnt;
    wire [AVW-1:0]             ctx_avail;

    localparam WS_ADDRW = SLOT_W + RTU_WS_WORD_BITS;
    localparam ROW_BITS = NUM_LANES * 32;
    wire                 ww_valid;
    wire [WS_ADDRW-1:0]  ww_addr;
    wire [NUM_LANES-1:0] ww_wren;
    wire [ROW_BITS-1:0]  ww_data;
    wire                 wr_valid;
    wire [WS_ADDRW-1:0]  wr_addr;
    wire [ROW_BITS-1:0]  wr_data;

    wire                              m_req_valid, m_req_ready, m_rsp_valid, m_rsp_ready;
    wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] m_req_addr;
    wire [CTX_TAG_W-1:0]              m_req_tag, m_rsp_tag;
    wire [LINE_BITS-1:0]              m_rsp_data;

    `UNUSED_VAR (sch_busy)

`ifdef PERF_ENABLE
    rtu_sched_events_t sch_events;
`endif

    VX_rtu_scheduler #(
        .INSTANCE_ID (INSTANCE_ID),
        .NUM_SLOTS   (NUM_SLOTS),
        .NUM_CTX     (NUM_CTX),
        .NUM_LANES   (NUM_LANES),
        .CTX_POOL    (CTX_POOL)
    ) scheduler (
        .clk              (clk),
        .reset            (reset),
    `ifdef PERF_ENABLE
        .perf_events      (sch_events),
    `endif
        .slot_start_valid (ss_valid),
        .slot_start_slot  (ss_slot),
        .slot_start_mask  (ss_mask),
        .ray_wr_valid     (rw_valid),
        .ray_wr_tl        (rw_tl),
        .ray_wr_data      (rw_data),
        .ray_wr_flags     (rw_flags),
        .ray_wr_cull      (rw_cull),
        .ray_wr_scene     (rw_scene),
        .ray_wr_restore   (rw_restore),
        .slot_clear_valid (sc_valid),
        .slot_clear_slot  (sc_slot),
        .slot_load_valid  (sl_valid),
        .slot_load_slot   (sl_slot),
        .slot_load_running(sl_running),
        .slot_load_mask   (sl_mask),
        .slot_load_hit    (sl_hit),
        .slot_load_attr   (sl_attr),
        .slot_load_yld    (sl_yld),
        .slot_load_objv   (sl_objv),
        .slot_load_cbtype (sl_cbtype),
        .slot_load_prs    (sl_prs),
        .seed_load_valid  (sd_valid),
        .seed_load_slot   (sd_slot),
        .seed_load_data   (sd_data),
        .seed_load_mask   (sd_mask),
        .ctx_load_valid   (cl_valid),
        .ctx_load_tl      (cl_tl),
        .ctx_load_yld_t   (cl_yld_t),
        .ctx_load_yld_ki  (cl_yld_ki),
        .ctx_load_yld_ko  (cl_yld_ko),
        .ctx_load_ready   (cl_ready),
        .ctx_resv_valid   (ctx_resv_valid),
        .ctx_resv_cnt     (ctx_resv_cnt),
        .ctx_avail        (ctx_avail),
        .busy             (sch_busy),
        .done             (sch_done),
        .yield            (sch_yield),
        .hit_bits         (sch_hit),
        .yld_bits         (sch_yld),
        .cb_types         (sch_cbtype),
        .obj_vld          (sch_objv),
        .attr_vld         (sch_attrv),
        .prs_bits         (sch_prs),
        .resume           (sch_resume),
        .action           (sch_action),
        .answered         (sch_answered),
        .win_wr_valid     (ww_valid),
        .win_wr_addr      (ww_addr),
        .win_wr_wren      (ww_wren),
        .win_wr_data      (ww_data),
        .win_rd_valid     (wr_valid),
        .win_rd_addr      (wr_addr),
        .win_rd_data      (wr_data),
        .mem_req_valid    (m_req_valid),
        .mem_req_addr     (m_req_addr),
        .mem_req_tag      (m_req_tag),
        .mem_req_ready    (m_req_ready),
        .mem_rsp_valid    (m_rsp_valid),
        .mem_rsp_data     (m_rsp_data),
        .mem_rsp_tag      (m_rsp_tag),
        .mem_rsp_ready    (m_rsp_ready)
    );

    // ── RTCache port: node/leaf fetches, spill writes and restore reads ──
    // A spill-record access tags itself with its row, above the contexts'
    // tags; its writes are posted (write-through, no response), and the
    // RTCache keeps a later read of the same line behind them.
    localparam RTU_LINE_SIZE  = `VX_CFG_MEM_BLOCK_SIZE;
    localparam RTU_LINE_ADDRW = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(RTU_LINE_SIZE);
    localparam AW             = `VX_CFG_MEM_ADDR_WIDTH;
    `UNUSED_VAR (m_req_addr[`CLOG2(RTU_LINE_SIZE)-1:0])

    localparam SP_ROWS      = `VX_RT_SPILL_ROWS;
    localparam SP_ROW_W     = `CLOG2(SP_ROWS);
    localparam SP_FLAGS_ROW = SP_ROWS - 1;
    localparam ROW_BYTES    = NUM_LANES * 4;
    localparam ROW_OFF_W    = `CLOG2(RTU_LINE_SIZE);
    // a row wider than a line goes out as line-sized parts, a lane group each
    localparam SP_PARTS     = (ROW_BYTES > RTU_LINE_SIZE) ? (ROW_BYTES / RTU_LINE_SIZE) : 1;
    localparam PART_BYTES   = ROW_BYTES / SP_PARTS;
    localparam PART_BITS    = PART_BYTES * 8;
    localparam PART_LANES   = NUM_LANES / SP_PARTS;
    localparam PART_TW      = `CLOG2(SP_PARTS);   // the part's tag bits (none for one part)
    localparam PART_W       = `UP(PART_TW);
    localparam SP_REQS      = SP_ROWS * SP_PARTS;
    localparam CTAG_VW      = `MAX(CTX_TAG_W, SP_ROW_W + PART_TW);
    localparam CTAG_W       = 1 + CTAG_VW;
    localparam FLAG_BITS    = 5 + RTU_CB_TYPE_BITS;

    localparam CACHE_TAG_VALUE_W = CACHE_TAG_WIDTH - UUID_WIDTH;
    `STATIC_ASSERT(CTAG_W <= CACHE_TAG_VALUE_W,
        ("rtu cache tag (%0d bits) does not fit the rtcache tag field", CTAG_W))
    `STATIC_ASSERT((RTU_LINE_SIZE == CACHE_DATA_SIZE), ("the RTCache word is a line"))
    `STATIC_ASSERT(((ROW_BYTES <= RTU_LINE_SIZE) && ((RTU_LINE_SIZE % ROW_BYTES) == 0))
                || ((ROW_BYTES % RTU_LINE_SIZE) == 0),
        ("a spill row must divide a line, or be a whole number of lines"))
    `STATIC_ASSERT(`IS_POW2(SP_PARTS), ("a spill row must split into a power-of-two number of parts"))
    `STATIC_ASSERT((SP_ROWS == 24) && (RTU_WS_HIT_BASE == 0) && (RTU_WS_YLD_BASE == 8)
                && (RTU_WS_YLD_SBT == 15) && (RTU_WS_RES_ATTR == 18) && (RTU_WS_YLD_OBJ == 19)
                && (RTU_WS_YLD_KO == 25),
        ("the spill record's rows must follow the window-store layout"))
    `STATIC_ASSERT(FLAG_BITS <= 32, ("a lane's walk flags must fit a word"))

    // spill row -> window-store row: hit 0..6, candidate 8..14, SBT 15, bound
    // hitAttribute 18, object ray 19..24, candidate key 25; then the flags row
    function automatic [RTU_WS_WORD_BITS-1:0] sp_ws_word(input [SP_ROW_W-1:0] r);
        if (r < SP_ROW_W'(7)) begin
            sp_ws_word = RTU_WS_WORD_BITS'(r);
        end else if (r < SP_ROW_W'(15)) begin
            sp_ws_word = RTU_WS_WORD_BITS'(r) + RTU_WS_WORD_BITS'(1);
        end else if (r == SP_ROW_W'(15)) begin
            sp_ws_word = RTU_WS_WORD_BITS'(RTU_WS_RES_ATTR);
        end else begin
            sp_ws_word = RTU_WS_WORD_BITS'(r) + RTU_WS_WORD_BITS'(3);
        end
    endfunction

    // the spill region: one record per {core, handle}
    reg [63:0] spill_base;
    always @(posedge clk) begin
        if (reset) begin
            spill_base <= '0;
        end else if (dcr_bus_if.req_valid && dcr_bus_if.req_data.rw) begin
            if (dcr_bus_if.req_data.addr == VX_DCR_ADDR_WIDTH'(`VX_DCR_RTU_SPILL_BASE_LO)) begin
                spill_base[31:0] <= dcr_bus_if.req_data.data;
            end
            if (dcr_bus_if.req_data.addr == VX_DCR_ADDR_WIDTH'(`VX_DCR_RTU_SPILL_BASE_HI)) begin
                spill_base[63:32] <= dcr_bus_if.req_data.data;
            end
        end
    end
    assign dcr_bus_if.rsp_valid = 1'b0;
    assign dcr_bus_if.rsp_data  = '0;
    `UNUSED_VAR (spill_base)

    // A record's address = this core's region base + stage * record size. The
    // region base depends only on the spill-base DCR and the core id, so it is
    // registered here (a DCR write lands before any trace can spill or restore);
    // the per-stage term is a constant multiply (shift-add). Keeps the stage
    // picker -> address path free of a multiplier (a DSP48 on FPGA).
    localparam REC_BYTES = SP_ROWS * ROW_BYTES;
    reg [AW-1:0] rec_base;
    always @(posedge clk) begin
        rec_base <= AW'(spill_base) + AW'(core_base) * AW'(H) * AW'(REC_BYTES);
    end

    // The stage term spans only the low REC_W bits, so only those are summed
    // with it; the bits above take its carry as a select of themselves or
    // their increment, which come straight from rec_base.
    localparam REC_W = `CLOG2(NUM_STG * REC_BYTES);
    wire [AW-REC_W-1:0] rec_hi  = rec_base[AW-1:REC_W];
    wire [AW-REC_W-1:0] rec_hi1 = rec_hi + (AW-REC_W)'(1);
    function automatic [AW-1:0] rec_addr(input [STG_IDX_W-1:0] stg);
        reg [REC_W:0] lo;
        lo = {1'b0, rec_base[REC_W-1:0]} + (REC_W+1)'(32'(stg) * REC_BYTES);
        rec_addr = {(lo[REC_W] ? rec_hi1 : rec_hi), lo[REC_W-1:0]};
    endfunction

    wire                      sp_req_valid, sp_req_rw, sp_req_ready;
    wire [AW-1:0]             sp_req_baddr;   // the row's byte address
    wire [ROW_BITS-1:0]       sp_req_row_data;
    wire [SP_ROW_W-1:0]       sp_req_row;
    wire [PART_W-1:0]         sp_req_part;
    wire                      sp_rsp_valid, sp_rsp_ready;
    wire [SP_ROW_W-1:0]       sp_rsp_row;
    wire [PART_W-1:0]         sp_rsp_part;
    wire [LINE_BITS-1:0]      sp_rsp_line;

    wire [ROW_OFF_W-1:0] sp_req_off = (PART_BYTES == RTU_LINE_SIZE) ? '0 : sp_req_baddr[ROW_OFF_W-1:0];
    wire [RTU_LINE_SIZE-1:0] sp_req_byteen = RTU_LINE_SIZE'({PART_BYTES{1'b1}}) << sp_req_off;
    wire [PART_BITS-1:0] sp_req_part_data = sp_req_row_data[32'(sp_req_part) * PART_BITS +: PART_BITS];

    // the spill/restore port first; a node fetch the port has shown and not
    // yet sent stays selected until it fires, so a spill arriving meanwhile
    // cannot replace it under valid
    reg  m_hold_q;
    wire sel_sp = sp_req_valid && ~m_hold_q;
    always_ff @(posedge clk) begin
        if (reset) begin
            m_hold_q <= 1'b0;
        end else begin
            m_hold_q <= m_req_valid && ~sel_sp && ~cache_bus_w.req_ready;
        end
    end
    assign cache_bus_w.req_valid        = sp_req_valid || m_req_valid;
    assign cache_bus_w.req_data.rw      = sel_sp && sp_req_rw;
    assign cache_bus_w.req_data.addr    = sel_sp ? sp_req_baddr[AW-1 -: RTU_LINE_ADDRW]
                                                 : m_req_addr[AW-1 -: RTU_LINE_ADDRW];
    assign cache_bus_w.req_data.data    = {(RTU_LINE_SIZE / PART_BYTES){sp_req_part_data}};
    assign cache_bus_w.req_data.byteen  = sel_sp ? sp_req_byteen : {RTU_LINE_SIZE{1'b1}};
    assign cache_bus_w.req_data.tag.uuid  = '0;
    assign cache_bus_w.req_data.tag.value = CACHE_TAG_VALUE_W'(
        sel_sp ? {1'b1, CTAG_VW'((32'(sp_req_row) << PART_TW) | 32'(sp_req_part))}
               : {1'b0, CTAG_VW'(m_req_tag)});
    assign cache_bus_w.req_data.attr    = '0;
    assign m_req_ready  = cache_bus_w.req_ready && ~sel_sp;
    assign sp_req_ready = cache_bus_w.req_ready && sel_sp;

    wire [CTAG_W-1:0] rsp_tag = CTAG_W'(cache_bus_w.rsp_data.tag.value);
    wire rsp_is_sp = rsp_tag[CTAG_W-1];
    assign m_rsp_valid  = cache_bus_w.rsp_valid && ~rsp_is_sp;
    assign m_rsp_data   = cache_bus_w.rsp_data.data;
    assign m_rsp_tag    = CTX_TAG_W'(rsp_tag[CTAG_VW-1:0]);
    assign sp_rsp_valid = cache_bus_w.rsp_valid && rsp_is_sp;
    assign sp_rsp_row   = SP_ROW_W'(32'(rsp_tag[CTAG_VW-1:0]) >> PART_TW);
    assign sp_rsp_part  = PART_W'(32'(rsp_tag[CTAG_VW-1:0]) & (SP_PARTS - 1));
    assign sp_rsp_line  = cache_bus_w.rsp_data.data;
    assign cache_bus_w.rsp_ready = rsp_is_sp ? sp_rsp_ready : m_rsp_ready;
    `UNUSED_VAR (cache_bus_w.rsp_data.tag.uuid)

    // ── the req channel: RAY beats, the CONTINUE and WAIT ─────────────
    // Always ready: everything arriving here is something this core is already
    // waiting for, so it can never back-pressure.
    assign rtu_bus_w.req_ready = 1'b1;
    wire req_fire = rtu_bus_w.req_valid;
    wire is_ray   = req_fire && (rtu_bus_w.req_data.kind == RTU_REQ_RAY);
    wire is_cont  = req_fire && (rtu_bus_w.req_data.kind == RTU_REQ_CONT);
    wire is_wait  = req_fire && (rtu_bus_w.req_data.kind == RTU_REQ_WAIT);
    // RESTORE: aux[0] acknowledges a SPILLED notice; otherwise the unit holds a
    // CONTINUE for the trace and wants it back
    wire is_rsto  = req_fire && (rtu_bus_w.req_data.kind == RTU_REQ_RESTORE);
    wire rsto_ack = is_rsto && rtu_bus_w.req_data.aux[0];
    wire rsto_want = is_rsto && ~rtu_bus_w.req_data.aux[0];

    wire [STG_IDX_W-1:0] req_stg_idx = stg_index(rtu_bus_w.req_data.src, rtu_bus_w.req_data.hnd);
    wire [BEAT_W-1:0]    req_beat    = BEAT_W'(rtu_bus_w.req_data.aux);

    // ── the arm channel: ALWAYS ready ─────────────────────────────────
    assign rtu_bus_w.arm_ready = 1'b1;
    wire arm_fire = rtu_bus_w.arm_valid;
    wire [STG_IDX_W-1:0] arm_stg_idx = stg_index(rtu_bus_w.arm_data.src, rtu_bus_w.arm_data.hnd);

    // The unit hands a handle out again once the WAIT consuming its terminal has
    // completed, and the arm can overtake the WAIT beat that says so: an arm onto
    // an entry whose record is delivered is that consumption.
    wire [NUM_SLOTS-1:0] arm_dlv_hit;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_arm_dlv
        assign arm_dlv_hit[s] = arm_fire && (tstate[s] == T_DELIV) && (req_stg[s] == arm_stg_idx);
    end
    // ... and so is one onto a spilled delivered terminal
    wire arm_spl_dlv = stg_spl[arm_stg_idx] && (stg_spl_st[arm_stg_idx] == SP_DELIV);
    `RUNTIME_ASSERT(~(arm_fire && stg_armed[arm_stg_idx] && ~(| arm_dlv_hit) && ~arm_spl_dlv),
        ("%t: *** %s: staging entry %0d armed a second trace while its first is live",
            $time, INSTANCE_ID, arm_stg_idx))

    `RUNTIME_ASSERT(~(is_ray && stg_full[req_stg_idx]),
        ("%t: *** %s: RAY beat for staging entry %0d whose ray is already complete",
            $time, INSTANCE_ID, req_stg_idx))

    // ── WAIT: a warp names the record it blocks on ────────────────────
    // One for an older generation of an armed entry crossed the entry's reuse
    // (the new trace's arm overtook it) and is dropped. One for an entry not yet
    // armed is for a trace whose arm it overtook: the entry's last trace was
    // released by its own consumption, which this unit's earlier beats carried.
    wire [1:0] wait_kind = rtu_bus_w.req_data.aux[3:2];
    wire       is_flush  = is_wait && (wait_kind == RTU_WAIT_FLUSH);
    wire       wait_ok   = is_wait && ~is_flush && (~stg_armed[req_stg_idx]
                        || (stg_gen[req_stg_idx] == rtu_bus_w.req_data.aux[1]));
    wire       wait_asks = wait_ok && (wait_kind != RTU_WAIT_CONSUME);
    // its lanes are the last of the trace still to read their terminal status
    wire       wait_last = rtu_bus_w.req_data.aux[0];
    wire       wait_refetch = wait_ok && (wait_kind == RTU_WAIT_REFETCH);
    // the same two tests where a slot hit already implies wait_ok
    wire       hit_asks    = (wait_kind != RTU_WAIT_CONSUME);
    wire       hit_refetch = (wait_kind == RTU_WAIT_REFETCH);
    // A slot keeps its staging entry's arm flag and generation beside it
    // (g_slot_arm), so its hit test compares the WAIT with them instead of
    // reading the entry's flags through the request's own index.
    reg [NUM_SLOTS-1:0] slot_armed_q, slot_gen_q;
    wire [NUM_SLOTS-1:0] wait_hit, req_slot_hit;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_wait_hit
        assign req_slot_hit[s] = (tstate[s] != T_IDLE) && (req_stg[s] == req_stg_idx);
        assign wait_hit[s]     = is_wait && ~is_flush && req_slot_hit[s]
                              && (~slot_armed_q[s] || (slot_gen_q[s] == rtu_bus_w.req_data.aux[1]));
        `RUNTIME_ASSERT(wait_hit[s] == (wait_ok && req_slot_hit[s]),
            ("%t: *** %s: slot %0d's WAIT hit differs from its staging entry's", $time, INSTANCE_ID, s))
    end

    // ── the reservation rule and the single-trace test ────────────────
    // Both look at every slot and staging entry, so both are registered: a
    // launch or a record decision one cycle behind them is still sound (a new
    // trace arming only makes a just-written record unsafe once it has its own
    // record, and launches are spaced by a whole fill).
    reg [NUM_STG-1:0]   grantable_r;
    wire [NUM_STG-1:0]  slot_fit_r;   // ... with a slot for it (grantable_r less the pool test)
    reg [NUM_SLOTS-1:0] single_r;

    wire [NUM_STG-1:0] ctx_fit;   // the context pool holds the entry's lanes (g_ctx_resv)
    // A spilled trace asked back goes ahead of every fresh trace of its core:
    // an op waits on it, and a held CONTINUE stalls its whole SFU block. While
    // one is asked back (until it is in again), the entry pick grants that
    // core no fresh trace. The slot that frees for the restore frees for a
    // fresh trace in the same cycle, so the hold is in place before the slot
    // frees rather than following the restore's readiness. The eviction engine
    // still sees the reservation rule alone (grantable_r).
    // Release: the restore's rows are in (rst_fin clears stg_spl/stg_rst), or a
    // FLUSH drops the trace. No wait cycle: the restore waits only on a slot,
    // freed by an eviction that reads grantable_r and parked traces, never on a
    // fresh launch. Stress: two slots, 32 warps, four SFU blocks
    // (raytracing rt_evict_race_two_slots_fullgpu64).
    reg [NUM_SRCS-1:0] rst_pend_r;
    reg [NUM_STG-1:0]  grant_go_r;
    for (genvar c = 0; c < NUM_SRCS; ++c) begin : g_rst_pend
        always @(posedge clk) begin
            if (reset) begin
                rst_pend_r[c] <= 1'b0;
            end else begin
                rst_pend_r[c] <= (| (stg_spl[c * H +: H] & stg_rst[c * H +: H]));
            end
        end
    end

    for (genvar i = 0; i < NUM_STG; ++i) begin : g_grantable
        localparam SRC = i / H;
        localparam CNTW = `CLOG2(P + 1);
        wire [P-1:0] part_free, part_held;
        for (genvar k = 0; k < P; ++k) begin : g_part
            localparam S = SRC * P + k;
            assign part_free[k] = (tstate[S] == T_IDLE);
            // an entry's warp is its handle (j * NUM_WARPS + wid) mod NUM_WARPS
            assign part_held[k] = (tstate[S] != T_IDLE) && (req_wid[S] == NW_WIDTH'((i % H) % NUM_WARPS));
        end
        wire [CNTW-1:0] n_free, n_held;
        `POP_COUNT(n_free, part_free);
        `POP_COUNT(n_held, part_held);
        wire slot_ok;
        if (SHARED_RSV != 0) begin : g_shared
            // the core's one reserve: one slot (none when the core has one)
            localparam RSV = (1 < P) ? 1 : (P - 1);
            `UNUSED_PARAM (KEEP)
            assign slot_ok = (n_held != '0) || (n_free > CNTW'(RSV));
        end else begin : g_per_warp
            assign slot_ok = ((n_free + n_held) >= CNTW'(KEEP));
        end
        wire grantable = (n_free != '0) && slot_ok && ctx_fit[i];
        always @(posedge clk) begin
            grantable_r[i] <= grantable;
            grant_go_r[i]  <= grantable && (~rst_pend_r[SRC] || (stg_spl[i] && stg_rst[i]));
        end
        if (CTX_POOL != 0) begin : g_slot_fit
            reg slot_fit_q;
            always @(posedge clk) begin
                slot_fit_q <= (n_free != '0) && slot_ok;
            end
            assign slot_fit_r[i] = slot_fit_q;
        end else begin : g_slot_fit
            // without the pool the two tests are one
            assign slot_fit_r[i] = grantable_r[i];
        end
    end

    // The handle of the last record each warp's window received. A record goes
    // in unasked only over one of its own trace's: the warp may still be
    // reading another trace's record after the WAIT that delivered it.
    reg [NUM_SRCS-1:0][NUM_WARPS-1:0][HB-1:0] win_last;

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_single
        wire [NUM_STG-1:0] other;
        for (genvar i = 0; i < NUM_STG; ++i) begin : g_other
            assign other[i] = stg_armed[i] && (req_stg[s] != STG_IDX_W'(i))
                           && (req_src[s] == SRC_WIDTH'(i / H)) && (NW_WIDTH'((i % H) % NUM_WARPS) == req_wid[s]);
        end
        always @(posedge clk) begin
            single_r[s] <= ~(| other) && (win_last[req_src[s]][req_wid[s]] == req_hnd[s]);
        end
    end

    // ── the staging RAMs ──────────────────────────────────────────────
    // The beat RAM is the single home of the per-lane ray words: the fill
    // engine reads them out to launch, and a record's object-ray and t_max
    // words are read straight back at write-back. Neither reader can collide
    // with a write to the same row: an entry's rows are written only before its
    // ray is whole, and the fill waits for stg_full.
    wire                       stg_rd;
    wire [STG_IDX_W+BEAT_W-1:0] stg_raddr;
    wire [NUM_LANES-1:0][31:0] stg_rdata;

    // On ASIC, and on FPGA once the ray rows reach block-RAM depth (a 512-bit
    // row is width-bound below 1,024 words), the ray beats and a TRACE.PL's
    // config beats sit in two RAMs, each as deep as its beats: one RAM of
    // 16-row entries leaves the rows past RTU_BEAT_PL_LAST empty.
`ifdef ASIC
    localparam STG_SPLIT = 1;
`else
    localparam STG_SPLIT = (NUM_STG * RTU_RAY_BEATS >= 1024);
`endif
    if (STG_SPLIT) begin : g_stg_split
        localparam CFG_ROWS = 1 << `CLOG2(RTU_PL_CFG_BEATS);
        localparam CFG_W    = `LOG2UP(CFG_ROWS);
        `STATIC_ASSERT((RTU_RAY_BEATS == 8) && (RTU_BEAT_PL_CFG == RTU_RAY_BEATS) && (RTU_STG_ROWS == 16)
                    && (RTU_BEAT_PL_LAST < RTU_RAY_BEATS + CFG_ROWS),
            ("the staging rows split at beat 8: rays below, config beats above"))
        wire [STG_IDX_W-1:0] stg_ridx  = stg_raddr[BEAT_W +: STG_IDX_W];
        wire [BEAT_W-1:0]    stg_rbeat = stg_raddr[BEAT_W-1:0];
        wire [NUM_LANES*32-1:0] ray_rdata, cfg_rdata;
        reg cfg_r;   // the captured address is a config beat
        always @(posedge clk) begin
            if (stg_rd) begin
                cfg_r <= stg_rbeat[3];
            end
        end
        assign stg_rdata = cfg_r ? cfg_rdata : ray_rdata;

        VX_dp_ram #(
            .DATAW    (NUM_LANES * 32),
            .SIZE     (NUM_STG * RTU_RAY_BEATS),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) stg_ray_ram (
            .clk   (clk),
            .reset (reset),
            .read  (stg_rd),
            .write (is_ray && ~req_beat[3]),
            .wren  (1'b1),
            .waddr ({req_stg_idx, req_beat[2:0]}),
            .wdata (rtu_bus_w.req_data.data),
            .raddr ({stg_ridx, stg_rbeat[2:0]}),
            .rdata (ray_rdata)
        );

        VX_dp_ram #(
            .DATAW    (NUM_LANES * 32),
            .SIZE     (NUM_STG * CFG_ROWS),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) stg_cfg_ram (
            .clk   (clk),
            .reset (reset),
            .read  (stg_rd),
            .write (is_ray && req_beat[3]),
            .wren  (1'b1),
            .waddr ({req_stg_idx, req_beat[CFG_W-1:0]}),
            .wdata (rtu_bus_w.req_data.data),
            .raddr ({stg_ridx, stg_rbeat[CFG_W-1:0]}),
            .rdata (cfg_rdata)
        );
    end else begin : g_stg_one
        VX_dp_ram #(
            .DATAW    (NUM_LANES * 32),
            .SIZE     (NUM_STG * RTU_STG_ROWS),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) stg_ray_ram (
            .clk   (clk),
            .reset (reset),
            .read  (stg_rd),
            .write (is_ray),
            .wren  (1'b1),
            .waddr ({req_stg_idx, req_beat}),
            .wdata (rtu_bus_w.req_data.data),
            .raddr (stg_raddr),
            .rdata (stg_rdata)
        );
    end

    // warp-uniform scalars of a staged trace (read once, at the claim)
    localparam SCLW = NUM_LANES + TAG_WIDTH + `VX_CFG_XLEN + `VX_CFG_MEM_ADDR_WIDTH + 16 + 16;
    wire [SCLW-1:0] stg_scl_rdata;
    wire [SLOT_W-1:0]    fill_slot_pick;
    wire [STG_IDX_W-1:0] fill_stg_pick;
    VX_dp_ram #(
        .DATAW    (SCLW),
        .SIZE     (NUM_STG),
        .LUTRAM   (1),
        .OUT_REG  (0),
        .RDW_MODE ("W")
    ) stg_scl_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (arm_fire),
        .wren  (1'b1),
        .waddr (arm_stg_idx),
        .wdata ({rtu_bus_w.arm_data.mask,
                 rtu_bus_w.arm_data.tag,
                 rtu_bus_w.arm_data.payload_ptr,
                 rtu_bus_w.arm_data.scene_base,
                 rtu_bus_w.arm_data.flags,
                 rtu_bus_w.arm_data.cull_mask}),
        .raddr (fill_stg_pick),
        .rdata (stg_scl_rdata)
    );
    wire [NUM_LANES-1:0] scl_mask;
    wire [TAG_WIDTH-1:0] scl_tag;
    wire [`VX_CFG_XLEN-1:0] scl_payload;
    wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] scl_scene;
    wire [15:0]          scl_flags, scl_cull;
    assign {scl_mask, scl_tag, scl_payload, scl_scene, scl_flags, scl_cull} = stg_scl_rdata;
    // an entry's index is stg_index(src, hnd), so the pick names its core without the RAM
    wire [SRC_WIDTH-1:0] fill_src = SRC_WIDTH'(32'(fill_stg_pick) / H);
    wire [HB-1:0]        fill_hnd = HB'(32'(fill_stg_pick) % H);
    `RUNTIME_ASSERT(rec_addr(fill_stg_pick) == (rec_base + AW'(fill_stg_pick) * AW'(REC_BYTES)),
        ("%t: *** %s: split record address disagrees with the sum", $time, INSTANCE_ID))
    `UNUSED_VAR (scl_cull[15:8])

    // ── the fill engine ───────────────────────────────────────────────
    // One staged ray at a time streams into one free slot of its core: the slot
    // latches the warp-uniform descriptor, then each active lane's ray words
    // are read from the beat RAM, assembled, and written into the scheduler's
    // ray store with the lane's config — that write IS the lane's launch, so
    // early lanes traverse under the fill. A TRACE.PL's lane also reads its
    // config beats (8..RTU_BEAT_PL_LAST: flags|cull, then the scene's XLEN/32
    // words); a uniform trace's config is the arm's.
    // A spilled trace asked back takes a slot under the same rule, one at a
    // time; its rays reload without starting a walk.
    wire rst_busy;
    wire [NUM_STG-1:0] stg_ready = (stg_armed & stg_full & grant_go_r)
                                 | (stg_spl & stg_rst & grant_go_r & {NUM_STG{~rst_busy}});

    // The pick is registered: a launch takes the entry the encoder chose the
    // cycle before, if that entry is still ready, so the 64-way encoder does
    // not feed the launch, the slot claim and the restore's record address.
    wire [STG_IDX_W-1:0] stg_pick_c;
    wire                 stg_pick_vld_c;
    VX_priority_encoder #(
        .N (NUM_STG)
    ) stg_picker (
        .data_in    (stg_ready),
        `UNUSED_PIN (onehot_out),
        .index_out  (stg_pick_c),
        .valid_out  (stg_pick_vld_c)
    );
    reg [STG_IDX_W-1:0] stg_pick_r;
    reg                 stg_pick_vld_r;
    always @(posedge clk) begin
        if (reset) begin
            stg_pick_vld_r <= 1'b0;
        end else begin
            stg_pick_vld_r <= stg_pick_vld_c;
        end
        stg_pick_r <= stg_pick_c;
    end
    assign fill_stg_pick = stg_pick_r;
    wire fill_stg_valid  = stg_pick_vld_r && stg_ready[stg_pick_r];

    // the lowest free slot of the picked trace's core: every core's pick is
    // made beside the entry pick, which then only selects one
    wire [NUM_SRCS-1:0][SLOT_W-1:0] src_slot_pick;
    wire [NUM_SRCS-1:0]             src_slot_valid;
    for (genvar c = 0; c < NUM_SRCS; ++c) begin : g_slot_picker
        wire [P-1:0] part_free;
        for (genvar k = 0; k < P; ++k) begin : g_free
            assign part_free[k] = (tstate[c * P + k] == T_IDLE);
        end
        wire [`LOG2UP(P)-1:0] part_pick;
        VX_priority_encoder #(
            .N (P)
        ) slot_picker (
            .data_in    (part_free),
            `UNUSED_PIN (onehot_out),
            .index_out  (part_pick),
            .valid_out  (src_slot_valid[c])
        );
        assign src_slot_pick[c] = SLOT_W'(c * P) + SLOT_W'(part_pick);
    end
    assign fill_slot_pick = src_slot_pick[fill_src];
    wire fill_slot_valid  = src_slot_valid[fill_src];

    localparam [0:0] F_IDLE = 1'd0, F_RUN = 1'd1;
    reg                  fstate;
    reg [SLOT_W-1:0]     fill_slot;
    reg [STG_IDX_W-1:0]  fill_stg;
    reg [NUM_LANES-1:0]  fill_mask;
    reg                  fill_pl;
    reg                  fill_rst;      // reloading a spilled trace
    reg [15:0]           fill_flags;
    reg [7:0]            fill_cull;
    reg [`VX_CFG_MEM_ADDR_WIDTH-1:0] fill_scene;
    reg [LANE_W-1:0]     fill_lane;
    reg [BEAT_W-1:0]     fill_beat;
    reg                  fill_cap_vld;
    reg [BEAT_W-1:0]     fill_cap_beat;
    reg                  fill_cap_last;  // fill_cap_beat is the lane's last beat
    // beats 0 .. RTU_BEAT_PL_LAST-1; the last beat rides the write
    reg [RTU_BEAT_PL_LAST-1:0][31:0] fill_asm;

    // no launch beside a FLUSH, so a flushed entry is never the one being claimed
    wire fill_launch = (fstate == F_IDLE) && fill_stg_valid && fill_slot_valid && ~is_flush;

    // With the context pool a launch (a spilled trace's too) also waits for
    // the pool to hold all its lanes: it reserves them at the launch.
    if (CTX_POOL != 0) begin : g_ctx_resv
        reg [NUM_STG-1:0][NLW-1:0] stg_nlanes;   // the arm's lane count
        wire [NUM_LANES-1:0] arm_mask = rtu_bus_w.arm_data.mask;
        wire [NLW-1:0] arm_nlanes;
        `POP_COUNT(arm_nlanes, arm_mask);
        always @(posedge clk) begin
            if (arm_fire) begin
                stg_nlanes[arm_stg_idx] <= arm_nlanes;
            end
        end
        for (genvar i = 0; i < NUM_STG; ++i) begin : g_fit
            assign ctx_fit[i] = (AVW'(stg_nlanes[i]) <= ctx_avail);
        end
        // registered: launches are a whole fill apart, so the next launch's
        // test sees this one's reservation
        reg            resv_valid_r;
        reg [NLW-1:0]  resv_cnt_r;
        always @(posedge clk) begin
            if (reset) begin
                resv_valid_r <= 1'b0;
            end else begin
                resv_valid_r <= fill_launch;
            end
            resv_cnt_r <= stg_nlanes[fill_stg_pick];
        end
        assign ctx_resv_valid = resv_valid_r;
        assign ctx_resv_cnt   = resv_cnt_r;
    end else begin : g_ctx_resv
        assign ctx_fit        = '1;
        assign ctx_resv_valid = 1'b0;
        assign ctx_resv_cnt   = '0;
        `UNUSED_VAR (ctx_avail)
    end

    // The copies take the entry's next value: the launch that hands a slot its
    // entry, else the slot's own entry, each with an arm landing on it this
    // cycle (and, at the launch, a spilled terminal's release). Every other
    // write that clears a live slot's entry also lets that slot go.
    wire unsl_release = wait_ok && ~(| wait_hit) && stg_spl[req_stg_idx] && ~wait_asks
                     && (stg_spl_st[req_stg_idx] == SP_DELIV) && wait_last;
    wire cap_arm   = arm_fire && (arm_stg_idx == fill_stg_pick);
    wire cap_armed = cap_arm || (stg_armed[fill_stg_pick] && ~(unsl_release && (req_stg_idx == fill_stg_pick)));
    wire cap_gen   = cap_arm ? rtu_bus_w.arm_data.gen : stg_gen[fill_stg_pick];
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_slot_arm
        wire launch_s = fill_launch && (fill_slot_pick == SLOT_W'(s));
        wire own_arm  = arm_fire && (arm_stg_idx == req_stg[s]);
        always @(posedge clk) begin
            slot_armed_q[s] <= launch_s ? cap_armed : (own_arm || stg_armed[req_stg[s]]);
            slot_gen_q[s]   <= launch_s ? cap_gen : (own_arm ? rtu_bus_w.arm_data.gen : stg_gen[req_stg[s]]);
        end
        `RUNTIME_ASSERT((tstate[s] == T_IDLE)
                     || ((slot_armed_q[s] == stg_armed[req_stg[s]]) && (slot_gen_q[s] == stg_gen[req_stg[s]])),
            ("%t: *** %s: slot %0d's copy of its staging entry's arm is out of step", $time, INSTANCE_ID, s))
    end

    // write-back has priority on the staging read port; the fill retries
    wire wb_stg_req;
    wire [BEAT_W-1:0]    wb_stg_beat;
    wire [STG_IDX_W-1:0] wb_stg_idx;

    wire [BEAT_W-1:0] fill_last_beat = fill_pl ? BEAT_W'(RTU_BEAT_PL_LAST) : BEAT_W'(RTU_RAY_BEATS - 1);
    // fill_pl holds through a run, so the last-beat compare is taken at issue
    wire fill_lane_done   = fill_cap_vld && fill_cap_last;
    `RUNTIME_ASSERT(~fill_cap_vld || (fill_cap_last == (fill_cap_beat == fill_last_beat)),
        ("%t: *** %s: fill last-beat flag out of step", $time, INSTANCE_ID))
    wire fill_issue = (fstate == F_RUN) && !wb_stg_req && fill_mask[fill_lane] && !fill_lane_done;

    assign stg_rd    = wb_stg_req || fill_issue;
    assign stg_raddr = wb_stg_req ? {wb_stg_idx, wb_stg_beat} : {fill_stg, fill_beat};

    wire [31:0] fill_word = stg_rdata[fill_lane];
    wire fill_skip        = (fstate == F_RUN) && !fill_mask[fill_lane];
    wire fill_last_lane   = (fill_lane == LANE_W'(NUM_LANES - 1));

    // a lane's launch: the assembled 256-bit ray and its config, the last beat
    // straight off the RAM
    wire [31:0] fill_tmax = fill_pl ? fill_asm[RTU_RAY_BEATS - 1] : fill_word;
    assign rw_valid = fill_lane_done;
    assign rw_tl    = TL_W'((32'(fill_slot) * NUM_LANES) + 32'(fill_lane));
    assign rw_data  = {fill_tmax, fill_asm[RTU_RAY_BEATS-2:0]};
    assign rw_flags = fill_pl ? fill_asm[RTU_BEAT_PL_CFG][15:0]  : fill_flags;
    assign rw_cull  = fill_pl ? fill_asm[RTU_BEAT_PL_CFG][23:16] : fill_cull;
    // a TRACE.PL's scene: XLEN/32 beats per lane, the high word (RV64) last
`ifdef VX_CFG_XLEN_64
    assign rw_scene = fill_pl ? `VX_CFG_MEM_ADDR_WIDTH'({fill_word, fill_asm[RTU_BEAT_PL_SCN]}) : fill_scene;
`else
    assign rw_scene = fill_pl ? `VX_CFG_MEM_ADDR_WIDTH'(fill_word) : fill_scene;
`endif
    assign rw_restore = fill_rst;

    // slot claim: latch the descriptor, arm the scheduler's slot (a spilled
    // trace's slot is loaded whole once it is back)
    wire fill_pick_rst = stg_spl[fill_stg_pick];
    assign ss_valid = fill_launch && ~fill_pick_rst;
    assign ss_slot  = fill_slot_pick;
    assign ss_mask  = scl_mask;

    // ── the CONTINUE: route it to the slot whose candidate it answers ─
    wire [NUM_SLOTS-1:0] cont_hit_slot;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_cont_hit
        assign cont_hit_slot[s] = ((tstate[s] == T_CBWAIT) || (tstate[s] == T_CBATTR))
                               && (req_stg[s] == req_stg_idx);
    end
    wire got_cont = is_cont && (| cont_hit_slot);
    `RUNTIME_ASSERT(~(is_cont && ~got_cont),
        ("%t: *** %s: CONTINUE for staging entry %0d with no parked candidate",
            $time, INSTANCE_ID, req_stg_idx))
    `UNUSED_VAR (got_cont)

    wire [SLOT_W-1:0] cont_slot;
    VX_priority_encoder #(
        .N (NUM_SLOTS)
    ) cont_slot_pe (
        .data_in    (cont_hit_slot),
        `UNUSED_PIN (onehot_out),
        .index_out  (cont_slot),
        `UNUSED_PIN (valid_out)
    );
    wire cont_beat0 = is_cont && (tstate[cont_slot] == T_CBWAIT);
    wire cont_beat1 = is_cont && (tstate[cont_slot] == T_CBATTR);

    // ── the restore engine ────────────────────────────────────────────
    // One spilled trace comes back at a time: while the fill engine reloads its
    // rays, its rows are read back from its spill record and land in the
    // window store (the committed-t row also seeds the re-walks), and the flags
    // row is kept for the slot load. A candidate's lanes then get their walk
    // state (the window walk below), and the trace parks as it was.
    reg                      rst_active;
    reg [SLOT_W-1:0]         rst_slot;
    reg [STG_IDX_W-1:0]      rst_stg;
    reg [AW-1:0]             rst_addr;
    reg                      rst_rd_go;
    reg [SP_ROW_W-1:0]       rst_rd_row;
    reg [PART_W-1:0]         rst_rd_part;
    reg [`CLOG2(SP_REQS+1)-1:0] rst_rsp_cnt;
    reg                      rst_cx_req;   // the walk-state load is owed
    reg                      rst_cx_done;
    reg [NUM_LANES-1:0][FLAG_BITS-1:0] rst_flags;
    assign rst_busy = rst_active;

    wire [NUM_LANES-1:0] rst_yld;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rst_yld
        assign rst_yld[i] = rst_flags[i][2];
    end

    wire [AW-1:0] rst_rsp_baddr = rst_addr + AW'(32'(sp_rsp_row) * ROW_BYTES + 32'(sp_rsp_part) * PART_BYTES);
    wire [ROW_OFF_W-1:0] rst_rsp_off = (PART_BYTES == RTU_LINE_SIZE) ? '0 : rst_rsp_baddr[ROW_OFF_W-1:0];
    wire [PART_BITS-1:0] rst_part_data = PART_BITS'(sp_rsp_line >> (32'(rst_rsp_off) * 8));
    // the part lands in its lanes of the row
    wire [ROW_BITS-1:0]  rst_row_data = ROW_BITS'(rst_part_data) << (32'(sp_rsp_part) * PART_BITS);
    wire [NUM_LANES-1:0] rst_part_mask = NUM_LANES'({PART_LANES{1'b1}}) << (32'(sp_rsp_part) * PART_LANES);
    `UNUSED_VAR (rst_rsp_baddr)
    wire rst_rsp_flags = (sp_rsp_row == SP_ROW_W'(SP_FLAGS_ROW));
    // A CONTINUE always answers a parked candidate (asserted at got_cont), so its
    // beat is the CONTINUE itself: the slot match stays off the window store's
    // enable and the response port's ready.
    wire cont_beat     = is_cont;
    `RUNTIME_ASSERT(cont_beat == (cont_beat0 || cont_beat1),
        ("%t: *** %s: a CONTINUE beat with no parked candidate", $time, INSTANCE_ID))
    // a row waits a cycle for the window-store port while a CONTINUE beat lands
    assign sp_rsp_ready  = rst_rsp_flags || ~cont_beat;
    wire rst_rsp_fire  = sp_rsp_valid && sp_rsp_ready;
    wire rst_ws_wr     = rst_rsp_fire && ~rst_rsp_flags;

    assign sd_valid = rst_ws_wr && (sp_rsp_row == '0);   // the committed t
    assign sd_slot  = rst_slot;
    assign sd_data  = rst_row_data;
    assign sd_mask  = rst_part_mask;

    // the CONTINUE's data rows land straight in the window store
    assign ww_valid = cont_beat || rst_ws_wr;
    assign ww_addr  = cont_beat ? {cont_slot, cont_beat0 ? RTU_WS_WORD_BITS'(RTU_WS_CONT_T)
                                                         : RTU_WS_WORD_BITS'(RTU_WS_CONT_ATTR)}
                                : {rst_slot, sp_ws_word(sp_rsp_row)};
    assign ww_wren  = cont_beat0 ? {NUM_LANES{1'b1}}
                    : cont_beat1 ? sch_yld_s[cont_slot]
                                 : rst_part_mask;
    assign ww_data  = cont_beat ? rtu_bus_w.req_data.data : rst_row_data;

    // its rows are back and its rays reloaded: load the walk state, then park
    wire rst_rows_in = rst_active && (rst_rsp_cnt == $bits(rst_rsp_cnt)'(SP_REQS))
                    && (tstate[rst_slot] == T_RSTR);
    // (a WAIT landing on it this cycle is taken first)
    wire rst_fin     = rst_rows_in && (~(| rst_yld) || rst_cx_done) && ~wait_hit[rst_slot];

    // The restored entry's fields hold while its rows come back (a WAIT on it
    // hits its slot); only a flush can orphan it. The park reads them
    // registered, so the entry-index mux stays off the slot-state enables.
    reg       rq_waited, rq_orph, rq_wref, rq_wlast, rq_cand;
    reg [1:0] rq_spl_st;
    wire rst_orph_set = is_flush && stg_armed[req_stg_idx] && (| req_slot_hit) && (req_stg_idx == rst_stg);
    always @(posedge clk) begin
        rq_waited <= stg_waited[rst_stg];
        rq_orph   <= stg_orph[rst_stg] || rst_orph_set;
        rq_wref   <= stg_wref[rst_stg];
        rq_wlast  <= stg_wlast[rst_stg];
        rq_cand   <= stg_spl_cand[rst_stg];
        rq_spl_st <= stg_spl_st[rst_stg];
    end
    `RUNTIME_ASSERT(~rst_fin || ({rq_waited, rq_orph, rq_wref, rq_wlast, rq_cand, rq_spl_st}
        == {stg_waited[rst_stg], stg_orph[rst_stg], stg_wref[rst_stg], stg_wlast[rst_stg], stg_spl_cand[rst_stg], stg_spl_st[rst_stg]}),
        ("%t: *** %s: slot=%0d staging entry %0d changed under its restore", $time, INSTANCE_ID, rst_slot, rst_stg))

    assign sl_valid   = rst_fin;
    assign sl_slot    = rst_slot;
    assign sl_running = stg_spl_cand[rst_stg];
    assign sl_mask    = req_mask[rst_slot];
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_sl
        assign sl_hit[i]    = rst_flags[i][0];
        assign sl_attr[i]   = rst_flags[i][1];
        assign sl_yld[i]    = rst_flags[i][2];
        assign sl_objv[i]   = rst_flags[i][3];
        assign sl_cbtype[i] = rst_flags[i][4 +: RTU_CB_TYPE_BITS];
        assign sl_prs[i]    = rst_flags[i][4 + RTU_CB_TYPE_BITS];
    end

    // ── the eviction engine ───────────────────────────────────────────
    // A staged trace (or a spilled one asked back) that the reservation rule
    // holds back makes the lowest slot of its core holding a parked trace, not
    // pinned, the victim, once every occupied slot of the core is parked (with
    // the pool, one held back only by the pool picks among the parked traces
    // that hold contexts). One eviction at a time.
    localparam [1:0] EV_IDLE = 2'd0, EV_SPILL = 2'd1, EV_ACK = 2'd2;
    reg [1:0]            ev_state;
    reg [SLOT_W-1:0]     ev_slot;
    reg [STG_IDX_W-1:0]  ev_stg;
    reg [3:0]            ev_st;       // the state it was parked in
    reg                  ev_acked;
    reg                  ev_rwant;    // the unit asked for it back: restore it once spilled
    reg                  ev_dirty;    // it moved on: the eviction is off
    reg [AW-1:0]         ev_addr;

    wire [NUM_STG-1:0] stg_wants   = (stg_armed & stg_full) | (stg_spl & stg_rst);
    wire [NUM_STG-1:0] stg_blocked = stg_wants & ~grantable_r;
    wire [NUM_SRCS-1:0] src_blocked;
    // With the pool, an entry short only of contexts evicts only a trace that
    // holds some (a yielded any-hit or procedural lane keeps its context); one
    // short of a slot evicts any parked trace.
    wire [NUM_SLOTS-1:0] ev_frees;
    for (genvar c = 0; c < NUM_SRCS; ++c) begin : g_src_blocked
        assign src_blocked[c] = (| stg_blocked[c * H +: H]);
    end
    if (CTX_POOL != 0) begin : g_ev_ctx
        wire [NUM_SRCS-1:0] src_slot_short;
        for (genvar c = 0; c < NUM_SRCS; ++c) begin : g_src
            assign src_slot_short[c] = (| (stg_wants[c * H +: H] & ~slot_fit_r[c * H +: H]));
        end
        for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_held
            wire [NUM_LANES-1:0] held;
            for (genvar l = 0; l < NUM_LANES; ++l) begin : g_l
                assign held[l] = sch_yld_s[s][l]
                    && ((sch_cbtype_s[s][l] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_ANYHIT))
                     || (sch_cbtype_s[s][l] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC)));
            end
            assign ev_frees[s] = src_slot_short[s / P] || (| held);
        end
    end else begin : g_ev_ctx
        // every block is a slot block
        `UNUSED_VAR (slot_fit_r)
        assign ev_frees = '1;
    end
    // only a partition gone quiet: no trace in its slots traversing, filling,
    // writing a record or resuming, so none of them frees a slot by itself
    wire [NUM_SRCS-1:0] src_quiet;
    for (genvar c = 0; c < NUM_SRCS; ++c) begin : g_src_quiet
        wire [P-1:0] quiet;
        for (genvar k = 0; k < P; ++k) begin : g_k
            assign quiet[k] = (tstate[c * P + k] == T_IDLE) || parked[c * P + k];
        end
        assign src_quiet[c] = (& quiet);
    end
    reg [NUM_SLOTS-1:0] ev_able_r;
`ifdef VX_DBG_RTU_EAGER_EVICT
    // a debug control: any parked trace not just brought back is evicted, a
    // pseudo-random number of cycles into its parking (0 to
    // 2^VX_DBG_RTU_EAGER_EVICT_BITS - 1, at most 16 bits), so evictions start
    // across every op that can meet one: the WAIT or CONTINUE the shader
    // answers with, between a CONTINUE's beats, just after one
`ifndef VX_DBG_RTU_EAGER_EVICT_BITS
`define VX_DBG_RTU_EAGER_EVICT_BITS 8
`endif
    localparam DBG_EV_BITS = `VX_DBG_RTU_EAGER_EVICT_BITS;
    `UNUSED_VAR (src_blocked)
    `UNUSED_VAR (src_quiet)
    `UNUSED_VAR (ev_frees)
    reg [15:0] dbg_ev_lfsr;
    reg [NUM_SLOTS-1:0] dbg_ev_parked;
    reg [NUM_SLOTS-1:0][DBG_EV_BITS-1:0] dbg_ev_wait;
    always @(posedge clk) begin
        if (reset) begin
            dbg_ev_lfsr   <= 16'hB400;
            dbg_ev_parked <= '0;
        end else begin
            dbg_ev_lfsr   <= {dbg_ev_lfsr[14:0], dbg_ev_lfsr[15] ^ dbg_ev_lfsr[13] ^ dbg_ev_lfsr[12] ^ dbg_ev_lfsr[10]};
            dbg_ev_parked <= parked;
        end
        for (integer s = 0; s < NUM_SLOTS; ++s) begin
            if (parked[s] && ~dbg_ev_parked[s]) begin
                dbg_ev_wait[s] <= DBG_EV_BITS'(dbg_ev_lfsr ^ 16'(s * 16'h3579));
            end else if (dbg_ev_wait[s] != '0) begin
                dbg_ev_wait[s] <= dbg_ev_wait[s] - DBG_EV_BITS'(1);
            end
            // (one whose RESTORED notice is still owed goes at once: the
            // notice must still reach the unit first)
            ev_able_r[s] <= parked[s] && ~pinned[s] && dbg_ev_parked[s]
                         && ((dbg_ev_wait[s] == '0) || stg_ntc[req_stg[s]]);
        end
    end
`else
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_ev_able
        always @(posedge clk) begin
            ev_able_r[s] <= parked[s] && ~pinned[s] && src_blocked[s / P] && src_quiet[s / P] && ev_frees[s];
        end
    end
`endif
    wire [SLOT_W-1:0] ev_pick;
    wire              ev_pick_valid;
    VX_priority_encoder #(
        .N (NUM_SLOTS)
    ) ev_picker (
        .data_in    (ev_able_r),
        `UNUSED_PIN (onehot_out),
        .index_out  (ev_pick),
        .valid_out  (ev_pick_valid)
    );
    wire ev_want = (ev_state == EV_IDLE) && ev_pick_valid && parked[ev_pick] && ~pinned[ev_pick];
    // a CONTINUE the unit holds for the trace being evicted (its SPILLED
    // already acknowledged): it is brought back once the eviction commits; a
    // call-off answers it with the RESTORED it sends anyway
    wire rsto_ev = rsto_want && (ev_state != EV_IDLE) && (req_stg_idx == ev_stg);
    `RUNTIME_ASSERT(~(rsto_ev && ~ev_acked),
        ("%t: *** %s: a RESTORE ahead of its spill acknowledgement for staging entry %0d",
            $time, INSTANCE_ID, req_stg_idx))
    // the slot frees once its rows are out and the unit has seen the notice
    wire ev_end    = (ev_state == EV_ACK) && (ev_acked || rsto_ack);
    // (a WAIT or an arm landing on it this cycle calls it off)
    wire ev_commit = ev_end && ~ev_dirty && (tstate[ev_slot] == ev_st)
                  && ~wait_hit[ev_slot] && ~arm_dlv_hit[ev_slot]
                  && ~stg_orph[ev_stg] && ~(is_flush && (req_stg_idx == ev_stg));
    // the CONTINUE beats write tstate last: the eviction is the one other write
    // that can land on a parked slot, and a CONTINUE never meets its commit (the
    // unit holds a CONTINUE once the SPILLED is acknowledged)
    `RUNTIME_ASSERT(~(is_cont && ev_commit && (ev_slot == cont_slot)),
        ("%t: *** %s: a CONTINUE beat for slot %0d meets its eviction's commit", $time, INSTANCE_ID, cont_slot))

    // ── leaked traces ─────────────────────────────────────────────────
    // A warp that started over with a trace open flushes it: one with nothing
    // in flight goes at once, any other once it parks (one slot a cycle).
    // Each slot's copy of its staging entry's orphan bit (g_slot_orph), so the
    // pick does not read the entry array through every slot's entry index.
    reg  [NUM_SLOTS-1:0] slot_orph_q;
    wire [NUM_SLOTS-1:0] orph_parked;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_orph_parked
        assign orph_parked[s] = parked[s] && slot_orph_q[s];
    end
    wire [SLOT_W-1:0] orph_slot;
    wire              orph_any;
    VX_priority_encoder #(
        .N (NUM_SLOTS)
    ) orph_picker (
        .data_in    (orph_parked),
        `UNUSED_PIN (onehot_out),
        .index_out  (orph_slot),
        .valid_out  (orph_any)
    );
    wire orph_rel = orph_any && ~ev_commit && ~wait_hit[orph_slot];
    // nor does a release or an arm's claim: a restarted warp sends no CONTINUE
    // for the trace it left, and an arm claims a delivered slot, never a parked one
    `RUNTIME_ASSERT(~(is_cont && ((orph_rel && (orph_slot == cont_slot)) || arm_dlv_hit[cont_slot])),
        ("%t: *** %s: a CONTINUE beat for slot %0d meets its release or an arm's claim", $time, INSTANCE_ID, cont_slot))

    // The copy takes the entry's next value: the launch that hands a slot its
    // entry, else the slot's own entry, with this cycle's FLUSH (sets it) and
    // release (clears it, last) applied as the control block applies them.
    wire                 orph_set     = is_flush && stg_armed[req_stg_idx] && (| req_slot_hit);
    wire [STG_IDX_W-1:0] orph_rel_stg = req_stg[orph_slot];
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_slot_orph
        wire launch_s = fill_launch && (fill_slot_pick == SLOT_W'(s));
        wire [STG_IDX_W-1:0] ent = launch_s ? fill_stg_pick : req_stg[s];
        always @(posedge clk) begin
            slot_orph_q[s] <= (stg_orph[ent] || (orph_set && (req_stg_idx == ent)))
                           && ~(orph_rel && (orph_rel_stg == ent));
        end
        `RUNTIME_ASSERT((tstate[s] == T_IDLE) || (slot_orph_q[s] == stg_orph[req_stg[s]]),
            ("%t: *** %s: slot %0d's copy of its staging entry's orphan bit is out of step", $time, INSTANCE_ID, s))
    end

    assign sc_valid = ev_commit || orph_rel;
    assign sc_slot  = ev_commit ? ev_slot : orph_slot;

    `RUNTIME_ASSERT(~(rsto_ack && ((ev_state == EV_IDLE) || (req_stg_idx != ev_stg))),
        ("%t: *** %s: spill acknowledgement for staging entry %0d with no eviction",
            $time, INSTANCE_ID, req_stg_idx))
    `RUNTIME_ASSERT(~(ev_commit && pinned[ev_slot]),
        ("%t: *** %s: a trace brought back evicted before it was served", $time, INSTANCE_ID))

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_resume
        assign sch_resume[s] = (tstate[s] == T_RESUME);
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane
            assign sch_action[s * NUM_LANES + i]   = cont_action[s][i];
            assign sch_answered[s * NUM_LANES + i] = cont_lanes[s][i];
        end
    end

    // ── window-write grant (sticky for a whole record) ────────────────
    wire [NUM_SLOTS-1:0] want_win;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_want_win
        assign want_win[s] = (tstate[s] == T_WRITE);
    end

    reg              win_lock;
    reg [SLOT_W-1:0] win_owner_r;

    wire [SLOT_W-1:0] win_grant;
    wire              win_grant_valid;
    VX_priority_encoder #(
        .N (NUM_SLOTS)
    ) win_picker (
        .data_in    (want_win),
        `UNUSED_PIN (onehot_out),
        .index_out  (win_grant),
        .valid_out  (win_grant_valid)
    );

    wire [SLOT_W-1:0] ws = win_owner_r;

    // ── the record write-back walk ────────────────────────────────────
    // One word per step: read the field-row(s), then present the beat. The
    // sources per word index (matching the window-slot record layout):
    //   0..6   hit attrs — terminal: hit row (miss lanes: t_max / 0);
    //          candidate: yld row for candidate lanes, hit row for the rest
    //   7..12  object ray (candidate only) — the staging RAM's beat rows
    //   13,14  cb_type (flag flops), sbt (window row)
    //   15     cb_handle (the trace's handle)
    //   then   payload (descriptor, XLEN/32 words), hitAttribute (window row), status LAST
    //
    // The same walk owns the window store's read port and the window channel
    // for the eviction (the SPILLED notice, then each row read and written to
    // the spill record), for a restored candidate's walk-state load (its
    // candidate t, instance and key rows, then a context load per lane), and
    // for a RESTORED notice.
    localparam [3:0] WB_IDLE   = 4'd0,
                     WB_RD1    = 4'd1,
                     WB_CAP1   = 4'd2,
                     WB_RD2    = 4'd3,
                     WB_CAP2   = 4'd4,
                     WB_SEND   = 4'd5,
                     WB_NOTE   = 4'd6,
                     WB_SP_RD  = 4'd7,
                     WB_SP_CAP = 4'd8,
                     WB_SP_WR  = 4'd9,
                     WB_CX_RD  = 4'd10,
                     WB_CX_CAP = 4'd11,
                     WB_CX_LD  = 4'd12;
    reg [3:0]               wb_state;
    reg [RTU_WIN_NOTICE_BITS-1:0] wb_nkind;   // the notice being sent
    reg [STG_IDX_W-1:0]     wb_nstg;          // ... for this staging entry
    reg [SP_ROW_W-1:0]      sp_row;           // spill row / walk-state row
    reg [PART_W-1:0]        sp_part;          // ... and its part
    reg [LANE_W-1:0]        cx_lane;
    reg [RTU_IDX_BITS-1:0]  wr_idx;
    reg [ROW_BITS-1:0]      wb_d1, wb_d2;
    reg [NUM_LANES-1:0][31:0] wb_ds;

    // The second captured row loads in WB_CAP2 and in WB_CX_CAP's row 1, each
    // entered only from its read state the cycle before: its enable is that
    // state, registered, in one kept copy per WB_D2_GRPS-th of the row, so the
    // wide enable starts from flops placed by their bits.
    localparam WB_D2_GRPS = 8;
    localparam WB_D2_GW   = ROW_BITS / WB_D2_GRPS;
    `STATIC_ASSERT((ROW_BITS % WB_D2_GRPS) == 0, ("invalid parameter"))
    `PRESERVE_NET reg [WB_D2_GRPS-1:0] wb_d2_ld;
    always @(posedge clk) begin
        wb_d2_ld <= {WB_D2_GRPS{~reset && ((wb_state == WB_RD2)
                                        || ((wb_state == WB_CX_RD) && (sp_row == SP_ROW_W'(1))))}};
    end
    always @(posedge clk) begin
        for (integer g = 0; g < WB_D2_GRPS; ++g) begin
            if (wb_d2_ld[g]) begin
                wb_d2[g * WB_D2_GW +: WB_D2_GW] <= wr_data[g * WB_D2_GW +: WB_D2_GW];
            end
        end
    end
    `RUNTIME_ASSERT(wb_d2_ld[0] == ((wb_state == WB_CAP2) || ((wb_state == WB_CX_CAP) && (sp_row == SP_ROW_W'(1)))),
        ("%t: *** %s: the second row's registered load enable is out of step", $time, INSTANCE_ID))

    wire [RTU_IDX_BITS-1:0] n_attrs = is_cand[ws] ? RTU_IDX_BITS'(RTU_RES_CAND)
                                                  : RTU_IDX_BITS'(RTU_RES_HIT);
    wire wr_pl_hi   = (RTU_PAYLOAD_WORDS > 1) && (wr_idx == (n_attrs + RTU_IDX_BITS'(1)));
    wire wr_payload = (wr_idx == n_attrs) || wr_pl_hi;
    wire wr_attr    = (wr_idx == (n_attrs + RTU_IDX_BITS'(RTU_PAYLOAD_WORDS)));
    wire wr_status  = (wr_idx == (n_attrs + RTU_IDX_BITS'(RTU_PAYLOAD_WORDS + 1)));
    wire wr_hitspan = (wr_idx < RTU_IDX_BITS'(RTU_RES_HIT));
    wire wr_objray  = is_cand[ws] && !wr_hitspan && (wr_idx < RTU_IDX_BITS'(13));
    wire wr_cbtype  = is_cand[ws] && (wr_idx == RTU_IDX_BITS'(13));
    wire wr_sbt     = is_cand[ws] && (wr_idx == RTU_IDX_BITS'(14));
    // Object ray: a candidate from inside a BLAS staged its transformed ray in
    // the window store; any other lane's object ray is its world ray (staging).
    wire [NUM_LANES-1:0] ws_objv = sch_objv_s[ws] & sch_yld_s[ws];
    wire wr_objrow  = wr_objray && (ws_objv != '0);

    // reads this word needs
    wire wb_need_w1 = (wb_state == WB_RD1)
                   && (wr_hitspan || wr_sbt || wr_attr || wr_objrow) && !wr_status && !wr_payload;
    wire wb_need_w2 = is_cand[ws] && wr_hitspan;                    // the hit row
    wire wb_need_st = (wr_hitspan && (wr_idx == '0)) || wr_objray;  // t_max / object ray

    localparam [RTU_WS_WORD_BITS-1:0] CX_W0 = RTU_WS_WORD_BITS'(RTU_WS_YLD_BASE + RTU_WS_F_T);
    localparam [RTU_WS_WORD_BITS-1:0] CX_W1 = RTU_WS_WORD_BITS'(RTU_WS_YLD_BASE + RTU_WS_F_INST);
    localparam [RTU_WS_WORD_BITS-1:0] CX_W2 = RTU_WS_WORD_BITS'(RTU_WS_YLD_KO);
    wire [RTU_WS_WORD_BITS-1:0] cx_word = (sp_row == '0) ? CX_W0
                                        : ((sp_row == SP_ROW_W'(1)) ? CX_W1 : CX_W2);
    wire sp_rd_ws = (wb_state == WB_SP_RD) && (sp_row != SP_ROW_W'(SP_FLAGS_ROW));

    assign wr_valid = ((wb_state == WB_RD1) && wb_need_w1)
                   || ((wb_state == WB_RD2))
                   || sp_rd_ws
                   || (wb_state == WB_CX_RD);
    assign wr_addr  = (wb_state == WB_SP_RD) ? {ev_slot, sp_ws_word(sp_row)}
                    : (wb_state == WB_CX_RD) ? {rst_slot, cx_word}
                    : (wb_state == WB_RD2)
                    ? {ws, RTU_WS_WORD_BITS'(RTU_WS_HIT_BASE) + RTU_WS_WORD_BITS'(wr_idx)}
                    : wr_hitspan
                        ? {ws, (is_cand[ws] ? RTU_WS_WORD_BITS'(RTU_WS_YLD_BASE)
                                            : RTU_WS_WORD_BITS'(RTU_WS_HIT_BASE))
                               + RTU_WS_WORD_BITS'(wr_idx)}
                    : wr_sbt  ? {ws, RTU_WS_WORD_BITS'(RTU_WS_YLD_SBT)}
                    : wr_objray ? {ws, RTU_WS_WORD_BITS'(RTU_WS_YLD_OBJ)
                                       + RTU_WS_WORD_BITS'(wr_idx - RTU_IDX_BITS'(RTU_RES_HIT))}
                              : {ws, RTU_WS_WORD_BITS'(RTU_WS_RES_ATTR)};

    assign wb_stg_req  = (wb_state == WB_RD1) && wb_need_st;
    assign wb_stg_idx  = req_stg[ws];
    assign wb_stg_beat = wr_objray ? BEAT_W'(wr_idx - RTU_IDX_BITS'(RTU_RES_HIT))
                                   : BEAT_W'(RTU_RAY_BEATS - 1);   // t_max

    // per-lane word assembly (from the captured rows + the hot flags)
    wire [NUM_LANES-1:0] ws_hit_v   = sch_hit_s[ws];
    wire [NUM_LANES-1:0] ws_yld_v   = sch_yld_s[ws];
    wire [NUM_LANES-1:0] ws_attrv_v = sch_attrv_s[ws];
    wire [NUM_LANES-1:0][RTU_CB_TYPE_BITS-1:0] ws_cbtype_v = sch_cbtype_s[ws];

    reg [NUM_LANES-1:0][31:0] status_word;
    always @(*) begin
        for (integer i = 0; i < NUM_LANES; ++i) begin
            // A candidate record is written once every lane's walk has ended,
            // so a lane with no candidate is final: it reads its terminal
            // status (and its hit, below) and leaves the proceed loop.
            if (is_cand[ws] && ws_yld_v[i]) begin
                status_word[i] = (ws_cbtype_v[i] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC))
                               ? 32'(`VX_RT_STS_YIELD_PROC)
                               : 32'(`VX_RT_STS_YIELD_ANYHIT);
            end else begin
                status_word[i] = ws_hit_v[i] ? 32'(`VX_RT_STS_DONE_HIT)
                                                  : 32'(`VX_RT_STS_DONE_MISS);
            end
        end
    end

    reg [NUM_LANES-1:0][31:0] win_word;
    always @(*) begin
        for (integer i = 0; i < NUM_LANES; ++i) begin
            if (wr_status) begin
                win_word[i] = status_word[i];
            end else if (wr_payload) begin
                win_word[i] = wr_pl_hi ? req_payload[ws][`VX_CFG_XLEN-1 -: 32]
                                       : req_payload[ws][31:0];
            end else if (wr_attr) begin
                win_word[i] = ws_attrv_v[i] ? wb_d1[i*32 +: 32] : 32'd0;
            end else if (wr_hitspan) begin
                if (is_cand[ws] && ws_yld_v[i]) begin
                    win_word[i] = wb_d1[i*32 +: 32];              // the candidate row
                end else if (ws_hit_v[i]) begin
                    win_word[i] = is_cand[ws] ? wb_d2[i*32 +: 32] // the hit row
                                              : wb_d1[i*32 +: 32];
                end else begin
                    // no committed hit: t reads back the ray's own t_max
                    win_word[i] = (wr_idx == '0) ? wb_ds[i] : 32'd0;
                end
            end else if (wr_objray) begin
                win_word[i] = ws_objv[i] ? wb_d1[i*32 +: 32] : wb_ds[i];
            end else if (wr_cbtype) begin
                win_word[i] = {{(32-RTU_CB_TYPE_BITS){1'b0}}, ws_cbtype_v[i]};
            end else if (wr_sbt) begin
                win_word[i] = wb_d1[i*32 +: 32] & 32'hff;
            end else begin
                win_word[i] = 32'(req_hnd[ws]);   // cb_handle
            end
        end
    end

    // A notice names its trace by staging entry; the arbiter routes it by the
    // core index it reads from the tag's low bits.
    wire win_note = (wb_state == WB_NOTE);
    wire [HB-1:0] note_hnd = HB'(32'(wb_nstg) % H);
    wire [SRC_WIDTH-1:0] note_src = SRC_WIDTH'(32'(wb_nstg) / H);
    assign rtu_bus_w.win_valid        = (wb_state == WB_SEND) || win_note;
    assign rtu_bus_w.win_data.notice  = win_note ? wb_nkind : RTU_WIN_NOTICE_BITS'(RTU_WIN_WRITE);
    assign rtu_bus_w.win_data.is_cand = is_cand[ws];
    assign rtu_bus_w.win_data.hnd     = win_note ? note_hnd : req_hnd[ws];
    assign rtu_bus_w.win_data.wid     = win_note ? (HND_WID_LOW ? NW_WIDTH'(note_hnd) : NW_WIDTH'(32'(note_hnd) % NUM_WARPS)) : req_wid[ws];
    assign rtu_bus_w.win_data.tag     = win_note ? TAG_WIDTH'(note_src) : req_tag[ws];
    assign rtu_bus_w.win_data.data    = win_word;
    // A candidate's attributes only exist for its yielding lanes; its status,
    // the hit span (a finished lane's terminal hit) and every whole-trace word
    // cover each active lane.
    wire wr_uniform = wr_status || wr_payload || wr_attr || wr_hitspan;
    wire [NUM_LANES-1:0] wr_cb_mask = sch_yld_s[ws];
    assign rtu_bus_w.win_data.mask    = win_note ? '0
                                      : ((is_cand[ws] && !wr_uniform) ? wr_cb_mask : req_mask[ws]);
    assign rtu_bus_w.win_data.slot    =
          wr_status  ? RTU_SLOT_BITS'(RTU_STATUS_SLOT)
        : wr_payload ? RTU_SLOT_BITS'(RTU_PAYLOAD_SLOT) + RTU_SLOT_BITS'(wr_pl_hi)
        : wr_attr    ? RTU_SLOT_BITS'(RTU_ATTR_SLOT)
                     : RTU_SLOT_BITS'(RTU_RES_BASE) + RTU_SLOT_BITS'(wr_idx);

    wire win_fire = rtu_bus_w.win_valid && rtu_bus_w.win_ready;

    // the eviction's row writes, ahead of the restore's reads
    reg [NUM_LANES-1:0][31:0] flags_row;
    always @(*) begin
        for (integer i = 0; i < NUM_LANES; ++i) begin
            flags_row[i] = 32'({sch_prs_s[ev_slot][i],
                                sch_cbtype_s[ev_slot][i],
                                sch_objv_s[ev_slot][i],
                                sch_yld_s[ev_slot][i],
                                sch_attrv_s[ev_slot][i],
                                sch_hit_s[ev_slot][i]});
        end
    end
    wire sp_wr      = (wb_state == WB_SP_WR);
    wire rst_rd     = rst_active && rst_rd_go && ~sp_wr;
    assign sp_req_valid    = sp_wr || rst_rd;
    assign sp_req_rw       = sp_wr;
    assign sp_req_row      = sp_wr ? sp_row : rst_rd_row;
    assign sp_req_part     = sp_wr ? sp_part : rst_rd_part;
    // record address + the row's offset in it: as rec_addr, only the offset's
    // REC_W bits are summed, and the bits above select their increment
    wire [AW-1:0]       sp_base = sp_wr ? ev_addr : rst_addr;
    wire [AW-REC_W-1:0] ev_hi1  = ev_addr[AW-1:REC_W] + (AW-REC_W)'(1);
    wire [AW-REC_W-1:0] rst_hi1 = rst_addr[AW-1:REC_W] + (AW-REC_W)'(1);
    wire [REC_W:0]      sp_lo   = {1'b0, sp_base[REC_W-1:0]}
                                + (REC_W+1)'(32'(sp_req_row) * ROW_BYTES + 32'(sp_req_part) * PART_BYTES);
    assign sp_req_baddr    = {(sp_lo[REC_W] ? (sp_wr ? ev_hi1 : rst_hi1) : sp_base[AW-1:REC_W]), sp_lo[REC_W-1:0]};
    `RUNTIME_ASSERT(sp_req_baddr == (sp_base + AW'(32'(sp_req_row) * ROW_BYTES + 32'(sp_req_part) * PART_BYTES)),
        ("%t: *** %s: split spill row address disagrees with the sum", $time, INSTANCE_ID))
    assign sp_req_row_data = wb_d1;
    wire sp_wr_fire = sp_wr && sp_req_ready;
    wire rst_rd_fire = rst_rd && sp_req_ready;

    // a restored candidate's lanes' walk state, from the rows just read
    assign cl_valid  = (wb_state == WB_CX_LD) && rst_yld[cx_lane];
    assign cl_tl     = TL_W'((32'(rst_slot) * NUM_LANES) + 32'(cx_lane));
    assign cl_yld_t  = wb_d1[32'(cx_lane)*32 +: 32];
    assign cl_yld_ki = wb_d2[32'(cx_lane)*32 +: 32];
    assign cl_yld_ko = wb_ds[cx_lane];
    wire cx_step = (wb_state == WB_CX_LD) && (~rst_yld[cx_lane] || cl_ready);

    // RESTORED notices owed
    wire [STG_IDX_W-1:0] ntc_pick;
    wire                 ntc_valid;
    VX_priority_encoder #(
        .N (NUM_STG)
    ) ntc_picker (
        .data_in    (stg_ntc | stg_fntc),
        `UNUSED_PIN (onehot_out),
        .index_out  (ntc_pick),
        `UNUSED_PIN (valid_out)
    );
    // (a plain reduction: the eviction it holds back does not wait on the pick)
    assign ntc_valid = | (stg_ntc | stg_fntc);
    // The pick is registered, so the encoder ends at a flop instead of driving
    // the per-entry clears; a registered entry cleared since is re-checked.
    reg [STG_IDX_W-1:0] ntc_pick_r;
    reg                 ntc_valid_r;
    always @(posedge clk) begin
        if (reset) begin
            ntc_valid_r <= 1'b0;
        end else begin
            ntc_valid_r <= ntc_valid;
        end
        ntc_pick_r <= ntc_pick;
    end
    wire ntc_fl_r   = stg_fntc[ntc_pick_r];
    wire ntc_go     = ntc_valid_r && (stg_ntc[ntc_pick_r] || ntc_fl_r);
    // an eviction waits for the notices owed before it, so the unit sees a
    // trace's RESTORED (an eviction called off) before a later SPILLED of it
    wire ev_go = ev_want && ~ntc_valid;

    // a WAIT has asked for the slot's record, now or earlier
    wire [NUM_SLOTS-1:0] rec_asked;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_rec_asked
        assign rec_asked[s] = stg_waited[req_stg[s]] || (wait_hit[s] && hit_asks);
    end

    // ── control ───────────────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (reset) begin
            tstate       <= '0;   // T_IDLE
            stg_full     <= '0;
            stg_spl      <= '0;
            stg_rst      <= '0;
            stg_orph     <= '0;
            stg_fntc     <= '0;
            pinned       <= '0;
            ev_state     <= EV_IDLE;
            ev_rwant     <= 1'b0;
            rst_active   <= 1'b0;
            for (integer c = 0; c < NUM_SRCS; ++c) begin
                for (integer w = 0; w < NUM_WARPS; ++w) begin
                    win_last[c][w] <= HB'(w);   // a warp's first trace takes its first entry
                end
            end
            fstate       <= F_IDLE;
            fill_cap_vld <= 1'b0;
            win_lock     <= 1'b0;
            wb_state     <= WB_IDLE;
        end else begin
            fill_cap_vld <= 1'b0;

            // ── a RAY beat lands in its trace's staging entry ─────────
            if (is_ray && (req_beat == BEAT_W'(RTU_RAY_BEATS - 1))) begin
                stg_full[req_stg_idx] <= 1'b1;
            end

            // ── the fill engine ───────────────────────────────────────
            // The engine's own registers take the pick on every idle cycle, so a
            // launch (an idle cycle) leaves them as its claim, and their wide
            // enables stay off the launch decision; nothing reads them idle.
            if (fstate == F_IDLE) begin
                fill_stg                 <= fill_stg_pick;
                fill_slot                <= fill_slot_pick;
                fill_mask                <= scl_mask;
                fill_pl                  <= stg_pl[fill_stg_pick];
                fill_rst                 <= fill_pick_rst;
                fill_flags               <= scl_flags;
                fill_cull                <= scl_cull[7:0];
                fill_scene               <= scl_scene;
                fill_lane                <= '0;
                fill_beat                <= '0;
            end
            if (fill_launch) begin
                // Claim the entry NOW: stg_ready drops this cycle so the next
                // launch cannot pick the same ray. stg_armed stays up until the
                // terminal record is consumed: it guards the entry for the
                // whole trace.
                stg_full[fill_stg_pick]  <= 1'b0;
                pinned[fill_slot_pick]   <= 1'b0;
                tstate[fill_slot_pick]   <= T_FILL;
                req_mask[fill_slot_pick] <= scl_mask;
                req_tag[fill_slot_pick]  <= scl_tag;
                req_stg[fill_slot_pick]  <= fill_stg_pick;
                req_src[fill_slot_pick]  <= fill_src;
                req_hnd[fill_slot_pick]  <= fill_hnd;
                req_wid[fill_slot_pick]  <= HND_WID_LOW ? NW_WIDTH'(fill_hnd) : NW_WIDTH'(32'(fill_hnd) % NUM_WARPS);
                req_payload[fill_slot_pick] <= scl_payload;
                fstate <= F_RUN;
            end
            // (a launch is an idle cycle: the run's steps never meet it)
            if (fstate == F_RUN) begin
                if (fill_skip || (fill_lane_done && !fill_last_lane)) begin
                    fill_lane <= fill_lane + LANE_W'(1);
                    fill_beat <= '0;
                end
                if (fill_issue) begin
                    fill_beat <= (fill_beat == fill_last_beat) ? fill_beat : (fill_beat + BEAT_W'(1));
                    fill_cap_vld  <= 1'b1;
                    fill_cap_beat <= fill_beat;
                    fill_cap_last <= (fill_beat == fill_last_beat);
                end
                if (fill_cap_vld && ~fill_cap_last) begin
                    fill_asm[fill_cap_beat] <= fill_word;
                end
                if ((fill_skip && fill_last_lane) || (fill_lane_done && fill_last_lane)) begin
                    tstate[fill_slot] <= fill_rst ? T_RSTR : T_BUSY;
                    fstate <= F_IDLE;
                end
            end

            // ── the CONTINUE beats ────────────────────────────────────
            if (cont_beat0) begin
                for (integer i = 0; i < NUM_LANES; ++i) begin
                    cont_action[cont_slot][i] <= rtu_bus_w.req_data.cb_action[i];
                end
                cont_lanes[cont_slot] <= rtu_bus_w.req_data.lanes;
                pinned[cont_slot] <= 1'b0;   // served: it walks again
            end
            // (the beats' state writes are the block's last: see the end)

            // ── a WAIT names its record ───────────────────────────────
            // Before the record is ready it is marked to be written when it is;
            // a held record is written now; a delivered terminal is consumed,
            // or written again if a later record overwrote it in the window,
            // and so is a candidate in the window.
            // One for a spilled trace is kept until the trace is back, which
            // it asks for; a spilled terminal its last readers consume needs
            // nothing back.
            if (wait_ok && ~(| wait_hit)) begin
                if (stg_spl[req_stg_idx]) begin
                    if (wait_asks) begin
                        stg_wlast[req_stg_idx]  <= wait_last;
                        stg_rst[req_stg_idx]    <= 1'b1;
                    end else if (stg_spl_st[req_stg_idx] == SP_DELIV) begin
                        if (wait_last) begin
                            stg_spl[req_stg_idx]   <= 1'b0;
                        end
                    end else if (stg_spl_st[req_stg_idx] == SP_HELD) begin
                        stg_rst[req_stg_idx] <= 1'b1;
                    end
                end else if (wait_asks) begin
                    stg_wlast[req_stg_idx]  <= wait_last;
                end
            end
            // the unit holds a CONTINUE for it: bring it back, or, if its
            // eviction was called off, say so
            if (rsto_want && ~rsto_ev && stg_spl[req_stg_idx]) begin
                stg_rst[req_stg_idx] <= 1'b1;
            end
            for (integer s = 0; s < NUM_SLOTS; s = s + 1) begin
                if (wait_hit[s]) begin
                    case (tstate[s])
                    T_FILL, T_BUSY, T_RESUME, T_RWAIT: begin
                        if (hit_asks) begin
                            stg_wlast[req_stg[s]]  <= wait_last;
                        end
                    end
                    T_HELD: begin
                        if (hit_asks) begin
                            wb_waited[s] <= 1'b1;
                            wb_last[s]   <= wait_last;
                            tstate[s]    <= T_WRITE;
                        end
                    end
                    T_WRITE: begin
                        if (hit_asks) begin
                            wb_waited[s] <= 1'b1;
                            wb_last[s]   <= wait_last;
                        end
                    end
                    T_CBWAIT: begin
                        if (hit_refetch) begin
                            wb_waited[s] <= 1'b1;
                            wb_last[s]   <= wait_last;
                            tstate[s]    <= T_WRITE;
                        end
                    end
                    T_RSTR: begin
                        if (hit_asks) begin
                            stg_wlast[req_stg[s]]  <= wait_last;
                        end
                    end
                    T_DELIV: begin
                        // lanes of the trace may read its terminal in different
                        // WAITs: the last of them lets it go
                        if (hit_refetch) begin
                            wb_waited[s] <= 1'b1;
                            wb_last[s]   <= wait_last;
                            tstate[s]    <= T_WRITE;
                        end else if (wait_last) begin
                            tstate[s]             <= T_IDLE;
                        end
                    end
                    default:;
                    endcase
                end
            end

            // ── the per-slot record FSMs ──────────────────────────────
            // A ready record is written at once when its warp holds no other
            // trace and the window's last record was its own trace's, or when a
            // WAIT has asked for it (now or earlier); otherwise it is held until
            // one does.
            for (integer s = 0; s < NUM_SLOTS; s = s + 1) begin
                case (tstate[s])
                T_BUSY, T_RWAIT: begin
                    // yield takes priority: the walk paused with a candidate
                    if (sch_yield[s] || sch_done[s]) begin
                        is_cand[s] <= sch_yield[s];
                        if ((rec_asked[s] || single_r[s]) && ~stg_orph[req_stg[s]]) begin
                            wb_waited[s]           <= rec_asked[s];
                            wb_last[s]             <= (wait_hit[s] && hit_asks) ? wait_last
                                                                                 : stg_wlast[req_stg[s]];
                            tstate[s]              <= T_WRITE;
                        end else begin
                            tstate[s] <= T_HELD;
                        end
                    end
                end
                T_RESUME: begin
                    tstate[s] <= T_RWAIT;
                end
                default:;
                endcase
            end

            // ── the write-back walk ───────────────────────────────────
            case (wb_state)
            WB_IDLE: begin
                if (ev_go) begin
                    // evict: notice first, so the unit's acknowledgement is
                    // on its way while the rows go out
                    win_lock <= 1'b1;
                    ev_state <= EV_SPILL;
                    ev_slot  <= ev_pick;
                    ev_stg   <= req_stg[ev_pick];
                    ev_st    <= tstate[ev_pick];
                    ev_acked <= 1'b0;
                    ev_rwant <= 1'b0;
                    ev_dirty <= 1'b0;
                    wb_nkind <= RTU_WIN_NOTICE_BITS'(RTU_WIN_SPILLED);
                    wb_nstg  <= req_stg[ev_pick];
                    wb_state <= WB_NOTE;
                end else if (rst_cx_req) begin
                    win_lock   <= 1'b1;
                    rst_cx_req <= 1'b0;
                    sp_row     <= '0;
                    wb_state   <= WB_CX_RD;
                end else if (ntc_valid) begin
                    if (ntc_go) begin
                        win_lock <= 1'b1;
                        if (ntc_fl_r) begin
                            stg_fntc[ntc_pick_r] <= 1'b0;
                            wb_nkind <= RTU_WIN_NOTICE_BITS'(RTU_WIN_FLUSHED);
                        end else begin
                            wb_nkind <= RTU_WIN_NOTICE_BITS'(RTU_WIN_RESTORED);
                        end
                        wb_nstg  <= ntc_pick_r;
                        wb_state <= WB_NOTE;
                    end
                end else if (!win_lock && win_grant_valid) begin
                    win_lock    <= 1'b1;
                    win_owner_r <= win_grant;
                    win_last[req_src[win_grant]][req_wid[win_grant]] <= req_hnd[win_grant];
                    wr_idx      <= '0;
                    wb_state    <= WB_RD1;
                end
            end
            WB_RD1: begin
                // the reads (if any) were issued this cycle
                if (wb_need_w1 || wb_need_st) begin
                    wb_state <= WB_CAP1;
                end else begin
                    wb_state <= WB_SEND;
                end
            end
            WB_CAP1: begin
                wb_d1 <= wr_data;
                wb_ds <= stg_rdata;
                if (wb_need_w2) begin
                    wb_state <= WB_RD2;
                end else begin
                    wb_state <= WB_SEND;
                end
            end
            WB_RD2: begin
                wb_state <= WB_CAP2;
            end
            WB_CAP2: begin
                wb_state <= WB_SEND;
            end
            WB_SEND: begin
                if (win_fire) begin
                    if (wr_status) begin
                        // the record is whole; the channel is free
                        win_lock <= 1'b0;
                        wb_state <= WB_IDLE;
                        pinned[ws] <= 1'b0;
                        if (is_cand[ws]) begin
                            tstate[ws] <= T_CBWAIT;
                        end else if ((wb_waited[ws] && wb_last[ws])
                                  || (wait_hit[ws] && hit_asks && wait_last)) begin
                            // a WAIT is parked on this terminal: it is consumed
                            // as it lands, which releases the trace
                            tstate[ws] <= T_IDLE;
                        end else begin
                            tstate[ws] <= T_DELIV;
                        end
                    end else begin
                        wr_idx   <= wr_idx + RTU_IDX_BITS'(1);
                        wb_state <= WB_RD1;
                    end
                end
            end
            WB_NOTE: begin
                if (win_fire) begin
                    if (wb_nkind == RTU_WIN_NOTICE_BITS'(RTU_WIN_SPILLED)) begin
                        sp_row   <= '0;
                        sp_part  <= '0;
                        wb_state <= WB_SP_RD;
                    end else begin
                        win_lock <= 1'b0;
                        wb_state <= WB_IDLE;
                    end
                end
            end
            WB_SP_RD: begin
                wb_state <= WB_SP_CAP;
            end
            WB_SP_CAP: begin
                wb_d1    <= (sp_row == SP_ROW_W'(SP_FLAGS_ROW)) ? flags_row : wr_data;
                wb_state <= WB_SP_WR;
            end
            WB_SP_WR: begin
                if (sp_wr_fire) begin
                    if (32'(sp_part) != (SP_PARTS - 1)) begin
                        sp_part <= sp_part + PART_W'(1);
                    end else if (sp_row == SP_ROW_W'(SP_ROWS - 1)) begin
                        sp_part  <= '0;
                        win_lock <= 1'b0;
                        ev_state <= EV_ACK;
                        wb_state <= WB_IDLE;
                    end else begin
                        sp_part  <= '0;
                        sp_row   <= sp_row + SP_ROW_W'(1);
                        wb_state <= WB_SP_RD;
                    end
                end
            end
            WB_CX_RD: begin
                wb_state <= WB_CX_CAP;
            end
            WB_CX_CAP: begin
                case (sp_row)
                SP_ROW_W'(0): wb_d1 <= wr_data;
                SP_ROW_W'(1):;   // wb_d2 loads by wb_d2_ld
                default:      wb_ds <= wr_data;
                endcase
                if (sp_row == SP_ROW_W'(2)) begin
                    cx_lane  <= '0;
                    wb_state <= WB_CX_LD;
                end else begin
                    sp_row   <= sp_row + SP_ROW_W'(1);
                    wb_state <= WB_CX_RD;
                end
            end
            WB_CX_LD: begin
                if (cx_step) begin
                    if (cx_lane == LANE_W'(NUM_LANES - 1)) begin
                        rst_cx_done <= 1'b1;
                        win_lock    <= 1'b0;
                        wb_state    <= WB_IDLE;
                    end else begin
                        cx_lane <= cx_lane + LANE_W'(1);
                    end
                end
            end
            default: begin
                wb_state <= WB_IDLE;
            end
            endcase

            // ── the eviction ──────────────────────────────────────────
            if (ev_state != EV_IDLE) begin
                if (tstate[ev_slot] != ev_st) begin
                    ev_dirty <= 1'b1;
                end
                if (rsto_ack) begin
                    ev_acked <= 1'b1;
                end
                if (rsto_ev) begin
                    ev_rwant <= 1'b1;
                end
            end
            if (ev_end) begin
                ev_state <= EV_IDLE;
                if (ev_commit) begin
                    tstate[ev_slot]           <= T_IDLE;
                    stg_spl[ev_stg]           <= 1'b1;
                    if (ev_rwant || rsto_ev) begin
                        stg_rst[ev_stg]       <= 1'b1;
                    end
                    stg_spl_cand[ev_stg]      <= is_cand[ev_slot];
                    stg_spl_st[ev_stg]        <= (ev_st == T_HELD)   ? SP_HELD
                                               : (ev_st == T_CBWAIT) ? SP_CBWAIT : SP_DELIV;
                end
            end

            // ── leaked traces ─────────────────────────────────────────
            if (is_flush) begin
                if (~stg_armed[req_stg_idx]) begin
                    stg_fntc[req_stg_idx] <= 1'b1;
                end else if (| req_slot_hit) begin
                    stg_orph[req_stg_idx] <= 1'b1;
                end else begin
                    stg_full[req_stg_idx]   <= 1'b0;
                    stg_spl[req_stg_idx]    <= 1'b0;
                    stg_rst[req_stg_idx]    <= 1'b0;
                    stg_fntc[req_stg_idx]   <= 1'b1;
                end
            end
            if (orph_rel) begin
                tstate[orph_slot]             <= T_IDLE;
                stg_orph[req_stg[orph_slot]]  <= 1'b0;
                stg_fntc[req_stg[orph_slot]]  <= 1'b1;
            end

            // ── the restore ───────────────────────────────────────────
            if (fill_launch && fill_pick_rst) begin
                rst_active  <= 1'b1;
                rst_slot    <= fill_slot_pick;
                rst_stg     <= fill_stg_pick;
                rst_rd_go   <= 1'b1;
                rst_rd_row  <= '0;
                rst_rd_part <= '0;
                rst_rsp_cnt <= '0;
                rst_cx_req  <= 1'b0;
                rst_cx_done <= 1'b0;
            end
            if (rst_rd_fire) begin
                if (32'(rst_rd_part) != (SP_PARTS - 1)) begin
                    rst_rd_part <= rst_rd_part + PART_W'(1);
                end else begin
                    rst_rd_part <= '0;
                    rst_rd_row  <= rst_rd_row + SP_ROW_W'(1);
                    if (rst_rd_row == SP_ROW_W'(SP_ROWS - 1)) begin
                        rst_rd_go <= 1'b0;
                    end
                end
            end
            if (rst_rsp_fire) begin
                rst_rsp_cnt <= rst_rsp_cnt + $bits(rst_rsp_cnt)'(1);
                if (rst_rsp_flags) begin
                    for (integer i = 0; i < NUM_LANES; ++i) begin
                        if (rst_part_mask[i]) begin
                            rst_flags[i] <= rst_row_data[i*32 +: FLAG_BITS];
                        end
                    end
                end
            end
            if (rst_rows_in && (| rst_yld) && ~rst_cx_done && ~rst_cx_req
             && ~((wb_state == WB_CX_RD) || (wb_state == WB_CX_CAP) || (wb_state == WB_CX_LD))) begin
                rst_cx_req <= 1'b1;
            end
            if (rst_fin) begin
                // it parks as it was, and serves the WAIT that asked for it
                rst_active           <= 1'b0;
                rst_cx_done          <= 1'b0;
                stg_spl[rst_stg]     <= 1'b0;
                stg_rst[rst_stg]     <= 1'b0;
                pinned[rst_slot]     <= 1'b1;
                is_cand[rst_slot]    <= rq_cand;
                if (rq_waited && ~rq_orph && ((rq_spl_st == SP_HELD) || rq_wref)) begin
                    wb_waited[rst_slot] <= 1'b1;
                    wb_last[rst_slot]   <= rq_wlast;
                    tstate[rst_slot]    <= T_WRITE;
                end else begin
                    tstate[rst_slot] <= (rq_spl_st == SP_HELD)   ? T_HELD
                                      : (rq_spl_st == SP_CBWAIT) ? T_CBWAIT : T_DELIV;
                end
            end

            // ── an arm claims its staging entry ───────────────────────
            // Last: it may land on an entry whose delivered trace it consumes.
            for (integer s = 0; s < NUM_SLOTS; s = s + 1) begin
                if (arm_dlv_hit[s]) begin
                    tstate[s] <= T_IDLE;
                end
            end
            // The CONTINUE beats' state writes, after every other one: no other
            // write lands on a slot parked for its CONTINUE (asserted at ev_commit
            // and orph_rel), so the order changes nothing, and the beat, decoded
            // off the bus, no longer runs through the whole chain of later writes
            // to tstate.
            if (cont_beat0) begin
                tstate[cont_slot] <= T_CBATTR;
            end else if (cont_beat1) begin
                tstate[cont_slot] <= T_RESUME;
            end
            if (arm_fire) begin
                // NOT a beat reset: beats may have overtaken this arm.
                stg_spl[arm_stg_idx]    <= 1'b0;
                stg_gen[arm_stg_idx]    <= rtu_bus_w.arm_data.gen;
                stg_pl[arm_stg_idx]     <= rtu_bus_w.arm_data.pl;
            end
        end
    end

    // ── staging-entry flags ───────────────────────────────────────────
    // The control block's writes to these flags as masks, one per run of
    // writes of the same value in its program order: the next state is a few
    // mask levels deep, not one mux level per write.
    function automatic [NUM_STG-1:0] stg_bit(input logic en, input [STG_IDX_W-1:0] idx);
        stg_bit = NUM_STG'(en) << idx;
    endfunction

    wire wait_free   = wait_ok && ~(| wait_hit);
    wire wb_rec_rel  = (wb_state == WB_SEND) && win_fire && wr_status && ~is_cand[ws]
                    && ((wb_waited[ws] && wb_last[ws]) || (wait_hit[ws] && hit_asks && wait_last));
    wire ntc_sent    = (wb_state == WB_IDLE) && ~ev_go && ~rst_cx_req && ntc_valid && ntc_go && ~ntc_fl_r;
    wire flush_rel   = is_flush && stg_armed[req_stg_idx] && ~(| req_slot_hit);

    reg [NUM_STG-1:0] slot_waited_set, slot_waited_clr, slot_dlv_rel;
    always @(*) begin
        slot_waited_set = '0;
        slot_waited_clr = '0;
        slot_dlv_rel    = '0;
        for (integer s = 0; s < NUM_SLOTS; ++s) begin
            // a WAIT for a record not ready yet
            slot_waited_set |= stg_bit(wait_hit[s] && hit_asks
                && ((tstate[s] == T_FILL) || (tstate[s] == T_BUSY) || (tstate[s] == T_RESUME)
                 || (tstate[s] == T_RWAIT) || (tstate[s] == T_RSTR)), req_stg[s]);
            // the last WAIT for a delivered terminal
            slot_dlv_rel    |= stg_bit(wait_hit[s] && (tstate[s] == T_DELIV) && ~hit_refetch && wait_last,
                                       req_stg[s]);
            // the record it asked for goes out
            slot_waited_clr |= stg_bit(((tstate[s] == T_BUSY) || (tstate[s] == T_RWAIT))
                && (sch_yield[s] || sch_done[s]) && (rec_asked[s] || single_r[s]) && ~stg_orph[req_stg[s]],
                req_stg[s]);
        end
    end

    // the entry's trace is let go
    wire [NUM_STG-1:0] stg_rel = stg_bit(flush_rel, req_stg_idx) | stg_bit(orph_rel, orph_rel_stg);

    wire [NUM_STG-1:0] waited_set = stg_bit(wait_free && wait_asks, req_stg_idx) | slot_waited_set;
    wire [NUM_STG-1:0] waited_clr = slot_waited_clr | stg_bit(ev_commit, ev_stg) | stg_rel
                                  | stg_bit(rst_fin, rst_stg);
    wire [NUM_STG-1:0] waited_n   = (stg_waited | waited_set) & ~waited_clr;

    wire [NUM_STG-1:0] wref_wait  = stg_bit(wait_free && stg_spl[req_stg_idx] && wait_asks, req_stg_idx);
    wire [NUM_STG-1:0] wref_n     = (stg_wref & ~wref_wait & ~slot_waited_set)
                                  | (wref_wait & ~slot_waited_set & {NUM_STG{wait_refetch}})
                                  | (slot_waited_set & {NUM_STG{hit_refetch}});
    wire [NUM_STG-1:0] armed_clr  = stg_bit(unsl_release, req_stg_idx) | slot_dlv_rel
                                  | stg_bit(wb_rec_rel, req_stg[ws]) | stg_rel;
    wire [NUM_STG-1:0] armed_set  = stg_bit(arm_fire, arm_stg_idx);
    wire [NUM_STG-1:0] armed_n    = (stg_armed & ~armed_clr) | armed_set;

    // A RESTORED notice: owed when the unit holds a CONTINUE for a trace that
    // was not spilled, when an eviction is called off (the unit's mark is
    // stale) and when a restore parks; paid when sent, and dropped when the
    // trace is let go or its entry is armed again.
    wire [NUM_STG-1:0] ntc_clr1 = stg_bit(unsl_release, req_stg_idx);
    wire [NUM_STG-1:0] ntc_set2 = stg_bit(rsto_want && ~rsto_ev && ~stg_spl[req_stg_idx], req_stg_idx);
    wire [NUM_STG-1:0] ntc_clr3 = slot_dlv_rel | stg_bit(ntc_sent, ntc_pick_r) | stg_bit(wb_rec_rel, req_stg[ws]);
    wire [NUM_STG-1:0] ntc_set4 = stg_bit(ev_end && ~ev_commit, ev_stg);
    wire [NUM_STG-1:0] ntc_set6 = stg_bit(rst_fin, rst_stg);
    wire [NUM_STG-1:0] ntc_n    = ((((((stg_ntc & ~ntc_clr1) | ntc_set2) & ~ntc_clr3) | ntc_set4)
                                  & ~stg_rel) | ntc_set6) & ~armed_set;

    always_ff @(posedge clk) begin
        if (reset) begin
            stg_armed  <= '0;
            stg_waited <= '0;
            stg_ntc    <= '0;
        end else begin
            stg_armed  <= armed_n;
            stg_waited <= waited_n;
            stg_ntc    <= ntc_n;
            stg_wref   <= wref_n;
        end
    end

    // The record addresses load outside the control block. The eviction's is
    // read only by its row writes (WB_SP_WR), which only an eviction started
    // from WB_IDLE reaches, and the walk does not pass WB_IDLE again before its
    // last row: so it may load on every WB_IDLE cycle, its value then that of
    // the cycle the eviction starts, without waiting on the start decision.
    wire [AW-1:0] ev_rec_addr  = rec_addr(req_stg[ev_pick]);
    wire [AW-1:0] rst_rec_addr = rec_addr(fill_stg_pick);
    always_ff @(posedge clk) begin
        if (~reset && (wb_state == WB_IDLE)) begin
            ev_addr <= ev_rec_addr;
        end
        if (~reset && fill_launch && fill_pick_rst) begin
            rst_addr <= rst_rec_addr;
        end
    end
    `RUNTIME_ASSERT(~sp_wr || (ev_addr == rec_addr(ev_stg)),
        ("%t: *** %s: eviction row write at %0h, not stage %0d's record", $time, INSTANCE_ID, ev_addr, ev_stg))

`ifdef PERF_ENABLE
    localparam LANE_CNT_W = `CLOG2(NUM_LANES + 1);

    // A record's lanes are counted once, when its status word (the last) goes
    // out the first time: a record written again for a later WAIT, from its
    // slot or after its spill, is not a new result.
    reg [NUM_SLOTS-1:0] rec_fresh;
    wire perf_rec_done = win_fire && (wb_state == WB_SEND) && wr_status && rec_fresh[ws];
    wire perf_term     = perf_rec_done && !is_cand[ws];
    wire perf_cand     = perf_rec_done && is_cand[ws];

    always @(posedge clk) begin
        if (reset) begin
            rec_fresh <= '0;
        end else begin
            for (integer s = 0; s < NUM_SLOTS; s = s + 1) begin
                if (((tstate[s] == T_BUSY) || (tstate[s] == T_RWAIT))
                 && (sch_yield[s] || sch_done[s])) begin
                    rec_fresh[s] <= 1'b1;
                end
            end
            if (win_fire && (wb_state == WB_SEND) && wr_status) begin
                rec_fresh[ws] <= 1'b0;
            end
            // a trace brought back has a fresh record only if it never went out
            if (rst_fin) begin
                rec_fresh[rst_slot] <= (rq_spl_st == SP_HELD);
            end
        end
    end

    wire [NUM_LANES-1:0] ws_hit = sch_hit_s[ws];

    // Shader callbacks: any-hit and intersection candidates returned to the warp.
    wire [NUM_LANES-1:0] ws_cb;
    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_perf_cb
        assign ws_cb[l] = wr_cb_mask[l]
                       && ((ws_cbtype_v[l] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_ANYHIT))
                        || (ws_cbtype_v[l] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC)));
    end

    wire [NUM_LANES-1:0] perf_ray_lanes = ss_valid  ? ss_mask : '0;
    wire [NUM_LANES-1:0] perf_hit_lanes = perf_term ? (req_mask[ws] & ws_hit) : '0;
    wire [NUM_LANES-1:0] perf_cb_lanes  = perf_cand ? ws_cb : '0;

    wire [LANE_CNT_W-1:0] perf_rays_cnt, perf_hits_cnt, perf_cb_cnt;
    `POP_COUNT(perf_rays_cnt, perf_ray_lanes);
    `POP_COUNT(perf_hits_cnt, perf_hit_lanes);
    `POP_COUNT(perf_cb_cnt,   perf_cb_lanes);

    // a record written again, from its slot or after its spill
    wire [NUM_SLOTS-1:0] refetch_hit;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_refetch_hit
        assign refetch_hit[s] = wait_hit[s] && ((tstate[s] == T_CBWAIT) || (tstate[s] == T_DELIV));
    end
    wire perf_refetch = wait_refetch
        && ((| refetch_hit) || (stg_spl[req_stg_idx] && (stg_spl_st[req_stg_idx] != SP_HELD)));
    wire perf_leak    = is_flush && stg_armed[req_stg_idx];

    // a slot holds a trace from its fill until it is let go
    wire [NUM_SLOTS-1:0] slot_held;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_slot_held
        assign slot_held[s] = (tstate[s] != T_IDLE);
    end

    // The per-cycle increments are registered so the counter adders stay off
    // the scheduler's and the record walk's timing paths.
    rtu_sched_events_t    sch_events_r;
    reg                   busy_r;
    reg [LANE_CNT_W-1:0]  rays_r, hits_r, cb_r;
    reg                   evict_r, restore_r, refetch_r, leak_r;
    rtu_perf_t            perf_rtu_r;

    always @(posedge clk) begin
        if (reset) begin
            sch_events_r <= '0;
            busy_r       <= 1'b0;
            rays_r       <= '0;
            hits_r       <= '0;
            cb_r         <= '0;
            evict_r      <= 1'b0;
            restore_r    <= 1'b0;
            refetch_r    <= 1'b0;
            leak_r       <= 1'b0;
            perf_rtu_r   <= '0;
        end else begin
            sch_events_r <= sch_events;
            busy_r       <= (| slot_held);
            rays_r       <= perf_rays_cnt;
            hits_r       <= perf_hits_cnt;
            cb_r         <= perf_cb_cnt;
            evict_r      <= ev_commit;
            restore_r    <= rst_fin;
            refetch_r    <= perf_refetch;
            leak_r       <= perf_leak;

            perf_rtu_r.rays      <= perf_rtu_r.rays      + PERF_CTR_BITS'(rays_r);
            perf_rtu_r.hits      <= perf_rtu_r.hits      + PERF_CTR_BITS'(hits_r);
            perf_rtu_r.box_tests <= perf_rtu_r.box_tests + PERF_CTR_BITS'(sch_events_r.box_test);
            perf_rtu_r.tri_tests <= perf_rtu_r.tri_tests + PERF_CTR_BITS'(sch_events_r.tri_test);
            perf_rtu_r.callbacks <= perf_rtu_r.callbacks + PERF_CTR_BITS'(cb_r);
            perf_rtu_r.busy      <= perf_rtu_r.busy      + PERF_CTR_BITS'(busy_r);
            perf_rtu_r.evictions <= perf_rtu_r.evictions + PERF_CTR_BITS'(evict_r);
            perf_rtu_r.restores  <= perf_rtu_r.restores  + PERF_CTR_BITS'(restore_r);
            perf_rtu_r.refetches <= perf_rtu_r.refetches + PERF_CTR_BITS'(refetch_r);
            perf_rtu_r.leaks     <= perf_rtu_r.leaks     + PERF_CTR_BITS'(leak_r);
        end
    end

    assign perf_rtu = perf_rtu_r;
`endif

`ifdef DBG_TRACE_RTU
    always_ff @(posedge clk) begin
        if (arm_fire) begin
            `TRACE(1, ("%t: %s rtu-arm: entry=%0d, hnd=%0d\n", $time, INSTANCE_ID, arm_stg_idx, rtu_bus_w.arm_data.hnd))
        end
        if (fill_launch) begin
            `TRACE(1, ("%t: %s rtu-launch: entry=%0d, slot=%0d\n", $time, INSTANCE_ID, fill_stg_pick, fill_slot_pick))
        end
        if (is_wait) begin
            `TRACE(1, ("%t: %s rtu-wait: entry=%0d, kind=%0d\n", $time, INSTANCE_ID, req_stg_idx, rtu_bus_w.req_data.aux[3:2]))
        end
        if ((wb_state == WB_IDLE) && ev_go) begin
            `TRACE(1, ("%t: %s rtu-evict: entry=%0d, slot=%0d\n", $time, INSTANCE_ID, req_stg[ev_pick], ev_pick))
        end
        if (ev_end) begin
            `TRACE(1, ("%t: %s rtu-evict-end: entry=%0d, done=%0d, st=%0d/%0d, dirty=%0d, wait=%0d, arm=%0d, orph=%0d, flush=%0d\n",
                $time, INSTANCE_ID, ev_stg, ev_commit, ev_st, tstate[ev_slot], ev_dirty, wait_hit[ev_slot],
                arm_dlv_hit[ev_slot], stg_orph[ev_stg], is_flush))
        end
        if (fill_launch && fill_pick_rst) begin
            `TRACE(1, ("%t: %s rtu-restore: entry=%0d, slot=%0d\n", $time, INSTANCE_ID, fill_stg_pick, fill_slot_pick))
        end
        if (rst_fin) begin
            `TRACE(1, ("%t: %s rtu-restored: entry=%0d\n", $time, INSTANCE_ID, rst_stg))
        end
        if ((wb_state == WB_IDLE) && !win_lock && win_grant_valid) begin
            `TRACE(1, ("%t: %s rtu-record: slot=%0d\n", $time, INSTANCE_ID, win_grant))
        end
    end
`endif

endmodule
