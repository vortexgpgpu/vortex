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

// VX_rtu_scheduler — context-pool ray-traversal control, one walker for both
// scene formats: the CW-BVH walk (RTU_BVH_WIDTH > 0) and the flat walk
// (RTU_BVH_WIDTH == 0) over a TLAS of triangle-list BLASes, which runs through
// the same triangle loop and instance loop.
//
// Per-context state lives in a context-indexed RAM (the context store), not in
// flip-flops: selecting a context is an ADDRESS, not a NUM_CTX:1 mux. The
// walker is a three-stage pipeline over the store —
//
//   SELECT  pick a ready context (an arbiter over event-set wake bits) and
//           issue every context-indexed RAM read for it.
//   ALIGN   capture the RAM outputs into the stage snapshot; precompute the
//           absolute structure address.
//   EXEC    byte-align + decode the fetched image, advance the context FSM,
//           drive the PEs and the memory port, and write the whole context
//           word back.
//
// The stages overlap across DIFFERENT contexts, so the walker retires one
// micro-step per cycle. A context never occupies two stages at once: its wake
// bit is cleared at SELECT and can only be set again by its own EXEC or, once
// parked, by the one event it waits for — so a context-store read can never
// race its own write, and every RAM here is a plain write-first BRAM with no
// fabric bypass.
//
// Contexts talk to the shared units through EVENTS, each carrying the context
// id as a tag: a memory response, a tri/box/xform/reciprocal result, a ray
// landing at launch. The event sets the context's wake bit and, where there is
// data, writes it into a context-indexed result RAM that the next SELECT reads
// back. A structural conflict (memory port busy, a full queue) re-arms the
// wake bit and retries — there is no stall network.
//
// Results leave through the window store: a {slot, word} row RAM holding the
// committed-hit and candidate records one field-row (all lanes) per word, so
// the core's record write-back is a row-address counter. A commit engine
// serializes hit commits and candidate stagings into it; a barrier walker runs
// the per-slot finalise (CHS/MISS staging) and resume (candidate accept)
// copies one row at a time.

`include "VX_define.vh"

module VX_rtu_scheduler import VX_gpu_pkg::*, VX_fpu_pkg::*, VX_rtu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_SLOTS = 1,
    parameter NUM_CTX   = 4,
    parameter NUM_LANES = NUM_CTX / NUM_SLOTS,
    // 0: a slot owns its NUM_LANES contexts (context = {slot, lane}); 1: the
    // NUM_CTX contexts are a pool any slot's lane takes when its ray lands
    parameter CTX_POOL  = 0,
    parameter LINE_BITS = `VX_CFG_MEM_BLOCK_SIZE * 8,
    parameter CTX_TAG_W = `LOG2UP(NUM_CTX),
    parameter TL_W      = `LOG2UP(NUM_SLOTS * NUM_LANES)
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output rtu_sched_events_t perf_events,
`endif

    // ── slot launch (from the core's fill engine) ─────────────────────
    // slot_start arms the slot (its lane mask) before any of its rays land; each
    // lane's ray and config then arrive on ray_wr, which is also that context's
    // launch: it starts traversing while later lanes still stream in.
    input  wire                              slot_start_valid,
    input  wire [`LOG2UP(NUM_SLOTS)-1:0]     slot_start_slot,
    input  wire [NUM_LANES-1:0]              slot_start_mask,

    // the lane's {slot, lane}: with CTX_POOL the scheduler takes a free context
    // for it, else that is its context
    input  wire                              ray_wr_valid,
    input  wire [TL_W-1:0]                   ray_wr_tl,
    input  wire [RTU_RAY_BEATS*32-1:0]       ray_wr_data,
    input  wire [15:0]                       ray_wr_flags,
    input  wire [7:0]                        ray_wr_cull,
    input  wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] ray_wr_scene,
    // a trace brought back from its spill record: its rays land without
    // starting a walk
    input  wire                              ray_wr_restore,

    // ── a trace leaving its slot for its spill record, and coming back ──
    input  wire                              slot_clear_valid,
    input  wire [`LOG2UP(NUM_SLOTS)-1:0]     slot_clear_slot,
    input  wire                              slot_load_valid,
    input  wire [`LOG2UP(NUM_SLOTS)-1:0]     slot_load_slot,
    input  wire                              slot_load_running,   // parked on a candidate
    input  wire [NUM_LANES-1:0]    slot_load_mask,
    input  wire [NUM_LANES-1:0]    slot_load_hit,
    input  wire [NUM_LANES-1:0]    slot_load_attr,
    input  wire [NUM_LANES-1:0]    slot_load_yld,
    input  wire [NUM_LANES-1:0]    slot_load_objv,
    input  wire [NUM_LANES-1:0][RTU_CB_TYPE_BITS-1:0] slot_load_cbtype,
    input  wire [NUM_LANES-1:0]    slot_load_prs,       // its walks reached a procedural AABB
    // a restored slot's committed t, one row of its lanes: it seeds their
    // re-walks
    input  wire                              seed_load_valid,
    input  wire [`LOG2UP(NUM_SLOTS)-1:0]     seed_load_slot,
    input  wire [NUM_LANES*32-1:0] seed_load_data,
    input  wire [NUM_LANES-1:0]    seed_load_mask,
    // a restored lane's walk state: what a re-walk above its candidate
    // reads (candidate t and key)
    input  wire                              ctx_load_valid,
    input  wire [TL_W-1:0]                   ctx_load_tl,
    input  wire [31:0]                       ctx_load_yld_t,
    input  wire [31:0]                       ctx_load_yld_ki,
    input  wire [31:0]                       ctx_load_yld_ko,
    output wire                              ctx_load_ready,

    // CTX_POOL: a launch reserves its lanes' contexts; the contexts neither
    // held nor reserved (registered)
    input  wire                              ctx_resv_valid,
    input  wire [`CLOG2(NUM_LANES+1)-1:0]    ctx_resv_cnt,
    output wire [`CLOG2(NUM_CTX+1)-1:0]      ctx_avail,

    // ── traversal status ──────────────────────────────────────────────
    output wire [NUM_SLOTS-1:0]              busy,
    output wire [NUM_SLOTS-1:0]              done,
    output wire [NUM_SLOTS-1:0]              yield,

    // per-lane result flags, indexed {slot, lane} (the record walk's
    // status/mask inputs)
    output wire [NUM_SLOTS*NUM_LANES-1:0]                       hit_bits,
    output wire [NUM_SLOTS*NUM_LANES-1:0]                       yld_bits,
    output wire [NUM_SLOTS*NUM_LANES-1:0][RTU_CB_TYPE_BITS-1:0] cb_types,
    output wire [NUM_SLOTS*NUM_LANES-1:0]                       obj_vld,   // candidate staged an object ray
    output wire [NUM_SLOTS*NUM_LANES-1:0]                       attr_vld,
    output wire [NUM_SLOTS*NUM_LANES-1:0]                       prs_bits,  // a walk reached a procedural AABB

    // callback resume: the warp's per-lane actions and the lanes that answered,
    // held stable by the core
    input  wire [NUM_SLOTS-1:0]                       resume,
    input  wire [NUM_SLOTS*NUM_LANES-1:0][RTU_CB_ACTION_BITS-1:0] action,
    input  wire [NUM_SLOTS*NUM_LANES-1:0]                         answered,

    // ── window store access (core side; always accepted) ──────────────
    input  wire                                           win_wr_valid,
    input  wire [`LOG2UP(NUM_SLOTS)+RTU_WS_WORD_BITS-1:0] win_wr_addr,
    input  wire [NUM_LANES-1:0]                 win_wr_wren,
    input  wire [NUM_LANES*32-1:0]              win_wr_data,
    input  wire                                           win_rd_valid,
    input  wire [`LOG2UP(NUM_SLOTS)+RTU_WS_WORD_BITS-1:0] win_rd_addr,
    output wire [NUM_LANES*32-1:0]              win_rd_data,

    // ── node/leaf fetch (context-id tagged) ───────────────────────────
    output wire                              mem_req_valid,
    output wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] mem_req_addr,
    output wire [CTX_TAG_W-1:0]              mem_req_tag,
    input  wire                              mem_req_ready,
    input  wire                              mem_rsp_valid,
    input  wire [LINE_BITS-1:0]              mem_rsp_data,
    input  wire [CTX_TAG_W-1:0]              mem_rsp_tag,
    output wire                              mem_rsp_ready
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam FLAT      = (RTU_BVH_WIDTH == 0);
    localparam SLOT_W    = `LOG2UP(NUM_SLOTS);
    // the trace lanes {slot, lane}: the per-lane record flags live here
    localparam NUM_TL    = NUM_SLOTS * NUM_LANES;
    // the contexts SELECT picks among, NUM_LANES at a time
    localparam NUM_GRPS  = NUM_CTX / NUM_LANES;
    localparam GRP_W     = `LOG2UP(NUM_GRPS);
    localparam LANE_IDX_W = `LOG2UP(NUM_LANES);
    localparam CFGW      = 16 + 8 + `VX_CFG_MEM_ADDR_WIDTH;
    localparam LINES     = FLAT ? RTU_FLAT_LINES : RTU_NODE_LINES;
    localparam LB        = `CLOG2(LINES + 1);
    localparam BUF_BITS  = LINES * LINE_BITS;
    localparam NODE_W    = `UP(RTU_BVH_WIDTH);
    localparam IDXW      = `LOG2UP(NODE_W);
    localparam ADDRW     = `VX_CFG_MEM_ADDR_WIDTH;
    // The per-context RAMs are NUM_CTX words deep: below block-RAM depth,
    // distributed RAM holds them at their width's cost, where a block RAM
    // would leave most of its words unused. A bank per front-end lane keeps
    // the placement of the whole store.
    localparam CTX_LUTRAM = (NUM_CTX < 64);

    `STATIC_ASSERT((CTX_POOL != 0) || (NUM_TL == NUM_CTX),
        ("without the context pool a slot owns its lanes' contexts: RTU_NUM_CTX = RTU_NUM_SLOTS * NUM_THREADS"))
    `STATIC_ASSERT(((NUM_CTX % NUM_LANES) == 0) && (NUM_CTX >= NUM_LANES),
        ("the context pool must take a whole warp, in whole warps"))
    `STATIC_ASSERT(((1 << LANE_IDX_W) == NUM_LANES),
        ("a lane index is {slot, lane}: the lane count must be a power of two"))
    `STATIC_ASSERT((TL_W == `LOG2UP(NUM_TL)), ("invalid parameter"))

    localparam STK_IDXW        = `CLOG2(RTU_STACK_DEPTH);

    // Short-stack overflow restart. A walk visits the tree depth first, nearer
    // child first, so every node has a rank path (its child rank at each level,
    // an instance's index within its leaf) and the walk proceeds in ascending
    // rank-path order. A child that does not fit on the stack is dropped; the
    // walk then only descends (the stack stays full), so when it would next pop
    // (a node past the drop) it restarts from the root instead, following the
    // smallest dropped rank path: every node before it has been visited. That
    // path is the per-level ranks the walk recorded on its way down (unchanged,
    // as nothing was popped) plus the dropped child's own rank. A tightened
    // best_t only culls a suffix of a node's ordered children, so the ranks stay
    // valid across restarts, and each restart starts strictly further along.
    localparam LVLW     = 6;                // tree levels a walk can record
    localparam PATHW    = 8;                // rank at a level (instance index <= 255)
    localparam STK_ENTW = 32 + LVLW + RTU_CHILD_BITS;

    // box collections in flight; sized so the collector never caps the node
    // rate the pipelined front end can sustain over the box-PE latency.
    localparam COLL_SIZE = `VX_CFG_RTU_COLL_SIZE;
    localparam COLL_IDW  = `CLOG2(COLL_SIZE);

    // Fused passes, the walk of the context pool over a BVH scene: the pass
    // that takes a fetched line runs the step that uses it, a pass that leaves
    // for a fetch issues it, a node's dispatch hands its children to a box feed
    // lane, and the pass its collection wakes pushes the siblings as one stack
    // row and descends. Without the pool, or over a flat scene, the walk takes
    // a pass per state.
    localparam FUSE      = (CTX_POOL != 0) && !FLAT;
    // The fused walk's pass diet (VX_CFG_RTU_PASS_DIET_ENABLE): the pass that
    // ends a leaf, or finds no child to descend into, also pops the stack and
    // issues the popped node's fetch, instead of leaving that to a pass of its
    // own (CS_POP).
`ifdef VX_CFG_RTU_PASS_DIET_ENABLE
    localparam DIET      = FUSE;
`else
    localparam DIET      = 0;
`endif
    // front-end lanes (VX_CFG_RTU_FE_WIDTH, below)
    localparam FE_W      = `VX_CFG_RTU_FE_WIDTH;
    // box PEs: one per front-end lane, each fed by its own feed lane and
    // writing its own bank of the collector, so a collection's results all
    // come from one PE
    localparam NPE       = FUSE ? FE_W : 1;
    localparam BANK      = COLL_SIZE / NPE;
    localparam BANK_W    = `LOG2UP(BANK);
    // a stack row: a node's siblings past the child descended into, as
    // {level, first rank left, last rank, the offsets of ranks 1..NODE_W-1}
    localparam ROW_OFFS  = (NODE_W > 1) ? (NODE_W - 1) : 1;
    localparam STK_ROWW  = LVLW + 2 * RTU_CHILD_BITS + ROW_OFFS * 31;
    localparam STK_W     = FUSE ? STK_ROWW : STK_ENTW;
    `STATIC_ASSERT((FUSE == 0) || ((1 << COLL_IDW) == COLL_SIZE),
        ("with the context pool the collector size must be a power of two (a bank per box PE)"))

    // Front-end lanes (VX_CFG_RTU_FE_WIDTH): each is a SELECT/ALIGN/EXEC
    // pipeline of its own over the contexts whose index is its own mod FE_W,
    // with its own bank of every context-indexed RAM, its own reciprocal unit
    // and commit queue, and its own feed lane, box PE and collector half. The
    // memory port and the triangle and transform PEs are shared: a pass that
    // loses one of them runs again.
    localparam BKW    = (FE_W > 1) ? 1 : 0;          // context index bits naming the bank
    localparam LCTX   = NUM_CTX / FE_W;              // contexts per bank
    localparam LCTX_W = `LOG2UP(LCTX);
    localparam LNL    = NUM_LANES / FE_W;            // a group's contexts per bank
    localparam LNL_W  = `LOG2UP(LNL);
    localparam CB     = COLL_SIZE / FE_W;            // a lane's collector entries
    localparam CB_W   = `LOG2UP(CB);
    `STATIC_ASSERT((FE_W == 1) || (FE_W == 2), ("VX_CFG_RTU_FE_WIDTH must be 1 or 2"))
    `STATIC_ASSERT((FE_W == 1) || (FUSE != 0),
        ("VX_CFG_RTU_FE_WIDTH 2 needs VX_CFG_RTU_CTX_POOL_ENABLE and a BVH scene: a lane per box PE and collector half"))
    `STATIC_ASSERT((FE_W == 1) || (NUM_LANES >= 2 * FE_W), ("invalid parameter"))
    // a context's bank (its front-end lane) and its index there
    function automatic logic ctx_in_bank(input logic [CTX_TAG_W-1:0] c, input integer k);
        ctx_in_bank = ((32'(c) % FE_W) == k);
    endfunction
    function automatic logic [LCTX_W-1:0] ctx_local(input logic [CTX_TAG_W-1:0] c);
        ctx_local = LCTX_W'(c >> BKW);
    endfunction
    function automatic logic [CTX_TAG_W-1:0] ctx_global(input logic [LCTX_W-1:0] l, input integer k);
        ctx_global = CTX_TAG_W'((32'(l) << BKW) | k);
    endfunction
    // a collector entry a lane reads: with a lane per box PE, one of its half
    function automatic logic [COLL_IDW-1:0] coll_of_lane(input logic [COLL_IDW-1:0] c, input integer k);
        coll_of_lane = (FE_W > 1) ? COLL_IDW'((k * CB) | (32'(c) % CB)) : c;
    endfunction

    // ── per-context FSM states ────────────────────────────────────────
    localparam [4:0] CS_DONE         = 5'd0,
                     CS_SETUP        = 5'd1,   // issue one 1/dir axis per pass
                     CS_SETUP_WT     = 5'd2,   // park: last reciprocal result
                     CS_HDR_REQ      = 5'd3,
                     CS_HDR_WAIT     = 5'd4,
                     CS_REQ0         = 5'd5,
                     CS_RSP0         = 5'd6,
                     CS_REQN         = 5'd7,
                     CS_RSPN         = 5'd8,
                     CS_DISPATCH     = 5'd9,
                     CS_FEED         = 5'd10,  // one box child per pass
                     CS_WAIT         = 5'd11,  // park: box collection
                     CS_PUSH         = 5'd12,  // one sibling push per pass
                     CS_POP          = 5'd13,
                     CS_PROC_WAIT    = 5'd14,  // park: procedural AABB result
                     CS_LTRI_REQ0    = 5'd15,  // triangle-record fetch loop
                     CS_LTRI_RSP0    = 5'd16,
                     CS_LTRI_REQN    = 5'd17,
                     CS_LTRI_RSPN    = 5'd18,
                     CS_TRI_WAIT     = 5'd19,  // park: tri PE result
                     CS_INST_REQ     = 5'd20,  // instance-record fetch loop
                     CS_INST_RSP0    = 5'd21,
                     CS_INST_REQN    = 5'd22,
                     CS_INST_RSPN    = 5'd23,
                     CS_XFORM_WT     = 5'd24,  // park: object ray
                     CS_OBJ_SETUP    = 5'd25,
                     CS_OBJ_SETUP_WT = 5'd26,
                     CS_INST_NEXT    = 5'd27,
                     CS_BHDR_REQ     = 5'd28,  // flat TLAS: BLAS header fetch
                     CS_BHDR_WAIT    = 5'd29;

    // ── the context word: everything only the walker's EXEC touches ───
    // One row of the context store. State an async producer writes (fetched
    // lines, PE results) lives in its own result RAM; state a parallel
    // observer needs (sp, f_slot, the hit/yield flags) stays in flip-flops.
    typedef struct packed {
        logic [4:0]                 cstate;
        logic [1:0]                 setup_axis;
        logic [2:0][31:0]           inv_d;
        logic [31:0]                best_t;
        logic [31:0]                yld_t;       // staged candidate's t (compare copy)
        // the current node's box-test rounding scale (see prune_bound)
        logic [8:0]                 box_s;
        logic [31:0]                yld_ki;      // staged candidate's key: instance id
        logic [31:0]                yld_ko;      // ... and record offset
        // resume floor: a re-walk offers only candidates above the last
        // decided one in (t, key) order
        logic                       has_floor;
        logic [31:0]                floor_t;
        logic [31:0]                floor_ki;
        logic [31:0]                floor_ko;
        logic [31:0]                cur_off;
        logic [LB-1:0]              f_idx;
        logic [LB-1:0]              f_total;
        logic [RTU_CHILD_BITS-1:0]  feed_idx;
        logic [RTU_CHILD_BITS-1:0]  push_ptr;
        logic [COLL_IDW-1:0]        coll_id;
        logic [31:0]                tri_i;       // triangle loop (fat leaf / flat scan)
        logic [31:0]                tri_n;
        logic [31:0]                prim_base;
        logic [31:0]                geom_r;
        logic [31:0]                tri_flags;   // current record's flag word
        logic [RTU_CB_SBT_BITS-1:0] proc_sbt;
        logic [31:0]                inst_idx;    // TLAS instance loop
        logic [31:0]                inst_cnt;
        logic [31:0]                inst_base;
        logic [ADDRW-1:0]           blas_base;   // flat: BLAS offset; BVH: BLAS address
        logic [31:0]                inst_id;
        logic [31:0]                inst_cust;
        logic [7:0]                 inst_flags;
        logic [31:0]                root_off;
        // overflow restart: the current node's level, the instance level of
        // the current TLAS leaf, the smallest dropped child (level, rank), and
        // the rank path a restarted walk follows down to it
        logic [LVLW-1:0]            lvl;
        logic [LVLW-1:0]            ilvl;
        logic                       ovf;
        logic [LVLW-1:0]            nd_lvl;
        logic [RTU_CHILD_BITS-1:0]  nd_rank;
        logic                       follow;
        logic [LVLW-1:0]            trl_lvl;
        logic [RTU_CHILD_BITS-1:0]  trl_rank;
        logic [RTU_CHILD_BITS-1:0]  dsc;         // the child CS_PUSH descends into
        logic [2:0][31:0]           obj_o;
        logic [2:0][31:0]           obj_d;
        logic [2:0][31:0]           obj_inv_d;
        logic [RTU_STACK_BITS-1:0]  blas_floor;
        logic                       in_blas;
    } ctx_state_t;
    localparam CTXW = $bits(ctx_state_t);

    // per-lane ray row (matches the fill engine's beat order)
    typedef struct packed {
        logic [31:0]      t_max;
        logic [31:0]      t_min;
        logic [2:0][31:0] dir;
        logic [2:0][31:0] origin;
    } lane_ray_t;

    // ── hot per-context flip-flops ────────────────────────────────────
    reg [NUM_CTX-1:0]                       rdy_set;   // wake bits (event-driven)
    wire [NUM_CTX-1:0]                      rdy_next;  // next-cycle wake vector (see SELECT)
    reg [NUM_CTX-1:0]                       fresh_set; // first pass runs the launch init
    reg [NUM_CTX-1:0]                       rewalk_set;// first pass runs the re-walk init
    reg [NUM_TL-1:0]                       live_q;    // lane walks in the current round
    reg [NUM_TL-1:0]                       restored_q; // ray reloaded, word not: no reciprocals, no committed t
    reg [NUM_TL-1:0]                       seed_v_q;  // a resume committed seed_t_q
    reg [NUM_TL-1:0][31:0]                 seed_t_q;
    reg [NUM_TL-1:0]                       done_q;
    reg [NUM_TL-1:0]                       mask_q;
    reg [NUM_TL-1:0]                       hit_q;
    reg [NUM_TL-1:0]                       yld_q;
    reg [NUM_TL-1:0][RTU_CB_TYPE_BITS-1:0] cbtype_q;
    reg [NUM_TL-1:0]                       objv_q;    // candidate came from inside a BLAS
    reg [NUM_TL-1:0]                       attr_q;
    reg [NUM_CTX-1:0][LB-1:0]               f_slot_q;
    reg [NUM_TL-1:0][RTU_CB_ACTION_BITS-1:0] act_q;
    reg [NUM_TL-1:0]                       ans_q;     // the lane answered the last CONTINUE
    // the lane's record flags, beside its config in the context config RAM: the
    // finalise and resume walks need every lane of a slot at once
    reg [NUM_TL-1:0]                       chs_en_q;   // ENABLE_CHS && !SKIP_CLOSEST_HIT
    reg [NUM_TL-1:0]                       miss_en_q;  // ENABLE_MISS
    reg [NUM_TL-1:0]                       tfirst_q;   // TERMINATE_ON_FIRST_HIT
    // the trace's walks have reached a procedural AABB (kept in its spill
    // record across an eviction): only then can a re-walk after an accepted
    // any-hit candidate find anything (see res_rewalk)
    reg [NUM_TL-1:0]                       prs_q;

    // the context a landing ray takes and a restored lane's walk state goes
    // to (g_ctx_map)
    wire [CTX_TAG_W-1:0]                    ray_wr_ctx;
    wire [CTX_TAG_W-1:0]                    ctx_load_ctx;

    // ── per-slot state ────────────────────────────────────────────────
    reg [NUM_SLOTS-1:0]            running;
    reg [NUM_SLOTS-1:0]            finalised;
    reg [NUM_SLOTS-1:0]            done_r;
    reg [NUM_SLOTS-1:0]            pend_resume;

    // ── the front-end lanes' ports (g_fe) ─────────────────────────────
    // each lane's stages and the context its EXEC walks
    wire [FE_W-1:0][NUM_CTX-1:0]          fe_g1_onehot;
    wire [FE_W-1:0][CTX_TAG_W-1:0]        fe_g1_idx;
    wire [FE_W-1:0]                       fe_s1_valid;
    wire [FE_W-1:0]                       fe_x_valid;
    wire [FE_W-1:0][CTX_TAG_W-1:0]        fe_sel_q;
    wire [FE_W-1:0][NUM_TL-1:0]           fe_sel_tl_1h;
    wire [FE_W-1:0]                       fe_x_proc;    // EXEC takes a procedural AABB's result
    wire [FE_W-1:0]                       fe_rewalk;
    // with the pool, the {slot, lane} its ALIGN and EXEC contexts serve (g_ctx_map)
    wire [FE_W-1:0][TL_W-1:0]             fe_s1_tl, fe_sel_tl;
    // its EXEC outcome
    wire [FE_W-1:0]                       fe_exec_done, fe_hit_set, fe_yld_set, fe_yld_clr;
    wire [FE_W-1:0]                       fe_objv, fe_exec_rel;
    wire [FE_W-1:0][RTU_CB_TYPE_BITS-1:0] fe_cbtype;
    // its wakes: its own pass's, its collector waiters', its reciprocal's last axis
    wire [FE_W-1:0]                       fe_wake_self, fe_coll_wake, fe_recip_wake;
    wire [FE_W-1:0][CTX_TAG_W-1:0]        fe_wake_self_ctx, fe_coll_wake_ctx, fe_recip_wake_ctx;
    // its collector allocation and release
    wire [FE_W-1:0]                       fe_coll_alloc, fe_coll_raw, fe_coll_free;
    wire [FE_W-1:0][RTU_CHILD_BITS-1:0]   fe_coll_last;
    wire [FE_W-1:0][COLL_IDW-1:0]         fe_coll_id;
    // its fetch, and the memory port's grant (g_ports)
    wire [FE_W-1:0]                       fe_mem_req, fe_mem_grant;
    wire [FE_W-1:0][ADDRW-1:0]            fe_mem_addr;
    wire [FE_W-1:0][LB-1:0]               fe_mem_fslot;
    // its triangle and transform PE feeds, and their grants (g_ports)
    localparam TRI_INW = CTX_TAG_W + 5 * 96 + 64;
    localparam XF_INW  = CTX_TAG_W + 12 * 32 + 2 * 96;
    wire [FE_W-1:0]                       fe_tri_want, fe_tri_gnt, fe_xf_want, fe_xf_gnt;
    wire [FE_W-1:0]                       fe_tri_cand, fe_xf_cand;   // the pass may feed it
    wire [FE_W-1:0][TRI_INW-1:0]          fe_tri_in;
    wire [FE_W-1:0][XF_INW-1:0]           fe_xf_in;
    // contexts given back this cycle (g_ctx_map, pool)
    wire [NUM_CTX-1:0]                    ctx_rel;

    // the shared PEs' results, tagged with their context
    wire                 tri_valid_out, tri_hit, tri_back;
    wire [CTX_TAG_W-1:0] tri_tag_out;
    wire [31:0]          tri_t, tri_u, tri_v;
    wire                 xform_valid_out;
    wire [CTX_TAG_W-1:0] xform_tag_out;
    wire [2:0][31:0]     xform_obj_o, xform_obj_d;
    // the box PEs, each a lane's (g_fe)
    wire [NPE-1:0]                  box_valid_in;
    wire [NPE-1:0]                  box_valid_out, box_hit;
    wire [NPE-1:0][31:0]            box_t_near;
    wire [NPE-1:0][31:0]            box_t_near_pre;
    wire [NPE-1:0][COLL_IDW+32-1:0] box_tag_out;
    wire [NPE-1:0][COLL_IDW+32-1:0] box_tag_pre;

    // ═══════════════════════ SELECT ═══════════════════════════════════
    // One-cycle-ahead selection: the arbiter runs on the next-cycle wake
    // vector and its grant is registered. rdy_next is exactly the vector
    // rdy_set holds one cycle later, so round-robin order and pipeline
    // latency are preserved with the BRAM address pins driven off registers.
    //
    // Selection is group-major: a registered group pick, made the cycle
    // before round-robin among the groups of NUM_LANES contexts that will
    // still have a ready context once that cycle's grant is taken, chooses
    // which group the arbiter sees. Its select is a register, so the arbiter
    // is as deep as one group's and its input mux folds into the wake decode.
    // A context woken in a group not picked is seen one cycle later; with a
    // single busy group the pick never moves. Without the pool a group is a
    // slot's contexts (hence the pick's names: sel_slot, slot_arbiter).
    reg  [GRP_W-1:0]     sel_slot;
    wire [NUM_LANES-1:0] rdy_next_sel;
    wire [NUM_GRPS-1:0]  grp_has_rdy;
    // The grant this cycle takes one ready context of the picked group per
    // front-end lane, so that group still has one next cycle only if one of
    // its banks has two now. Both lanes select in the one picked group.
    for (genvar s = 0; s < NUM_GRPS; ++s) begin : g_grp_has_rdy
        wire [NUM_LANES-1:0] r = rdy_next[s * NUM_LANES +: NUM_LANES];
        wire [FE_W-1:0] two;
        for (genvar k = 0; k < FE_W; ++k) begin : g_bank
            wire [LNL-1:0] rb;
            for (genvar j = 0; j < LNL; ++j) begin : g_bit
                assign rb[j] = r[j * FE_W + k];
            end
            assign two[k] = | (rb & (rb - LNL'(1)));
        end
        assign grp_has_rdy[s] = (sel_slot == GRP_W'(s)) ? (| two) : (| r);
    end

    if (NUM_GRPS > 1) begin : g_slot_pick
        wire [GRP_W-1:0] grp_pick;
        wire             grp_pick_valid;
        VX_rr_arbiter #(
            .NUM_REQS (NUM_GRPS)
        ) slot_arbiter (
            .clk          (clk),
            .reset        (reset),
            .requests     (grp_has_rdy),
            .grant_index  (grp_pick),
            `UNUSED_PIN   (grant_onehot),
            .grant_valid  (grp_pick_valid),
            .grant_ready  (1'b1)
        );
        always @(posedge clk) begin
            if (reset) begin
                sel_slot <= '0;
            end else if (grp_pick_valid) begin
                sel_slot <= grp_pick;
            end
        end
    end else begin : g_one_slot
        always @(posedge clk) begin
            sel_slot <= '0;
        end
        `UNUSED_VAR (grp_has_rdy)
    end

    // Effective word: a fresh (just-launched) context ignores the stale store
    // row and starts from the init template. A re-walk (resumed after a
    // callback verdict that did not end the ray) restarts from the root with
    // the committed hit as its t_max and the decided candidate as its floor;
    // the world-ray reciprocals are unchanged, so it skips the setup.
    function automatic ctx_state_t word_eff(input logic       fresh,
                                            input logic       rewalk,
                                            input ctx_state_t w,
                                            input logic [31:0] t_max,
                                            input logic       restored,
                                            input logic       seed_v,
                                            input logic [31:0] seed_t);
        ctx_state_t x = w;
        if (fresh) begin
            x            = '0;
            x.cstate     = FLAT ? CS_HDR_REQ : CS_SETUP;
            x.best_t     = t_max;
            x.yld_t      = t_max;
        end else if (rewalk) begin
            x            = '0;
            // a reloaded word has no reciprocals: set them up again; with no
            // committed hit its t is the ray's own
            x.cstate     = (restored && !FLAT) ? CS_SETUP : CS_HDR_REQ;
            x.inv_d      = w.inv_d;
            x.best_t     = seed_v ? seed_t : (restored ? t_max : w.best_t);
        `ifdef VX_DBG_RTU_NAIVE_PRUNE
            x.yld_t      = w.yld_t;   // the known-bad control: see prune_bound
        `else
            x.yld_t      = t_max;
        `endif
            x.has_floor  = 1'b1;
            x.floor_t    = w.yld_t;
            x.floor_ki   = w.yld_ki;
            x.floor_ko   = w.yld_ko;
        end
        return x;
    endfunction

    // a candidate at t is above the resume floor, or ahead of the staged one,
    // in (t, key) order (the key compares are taken beside)
    function automatic logic above_floor(input logic        has_floor,
                                         input logic [31:0] floor_t,
                                         input logic        key_gt_floor,
                                         input logic [31:0] t);
        above_floor = !has_floor
                   || (t > floor_t)
                   || ((t == floor_t) && key_gt_floor);
    endfunction
    function automatic logic before_yld(input logic [31:0] yld_t,
                                        input logic        key_lt_yld,
                                        input logic [31:0] t);
        before_yld = (t < yld_t)
                  || ((t == yld_t) && key_lt_yld);
    endfunction

    wire [COLL_SIZE-1:0]                     coll_busy;
    wire [COLL_SIZE-1:0]                     coll_proc;
    wire [COLL_SIZE-1:0][CTX_TAG_W-1:0]      coll_ctx;
    wire [COLL_SIZE-1:0][RTU_CHILD_BITS-1:0] coll_cnt;
    wire [COLL_SIZE-1:0][RTU_CHILD_BITS-1:0] coll_last;
    wire [COLL_SIZE-1:0][RTU_CHILD_BITS-1:0] coll_ordcnt;
    wire [COLL_SIZE-1:0][NODE_W-1:0][31:0]   coll_ordoff;
    wire [COLL_SIZE-1:0][NODE_W-1:0][31:0]   coll_ordt;
    wire [COLL_SIZE-1:0]                     coll_prochit;

    // ═══════════════════════ commit engine ════════════════════════════
    // Serializes hit commits and candidate stagings into the window store:
    // one field-row per cycle, per-lane write enable.
    localparam [1:0] CK_HIT  = 2'd0,  // committed opaque hit: the 7 hit rows
                     CK_YLDA = 2'd1,  // any-hit candidate: 7 yld rows + sbt
                     CK_YLDP = 2'd2;  // IS candidate: t/u/v/prim/inst/geom/cust + sbt (+ obj ray)

    typedef struct packed {
        logic [1:0]                 kind;
        logic [TL_W-1:0]            tl;
        logic [RTU_CB_SBT_BITS-1:0] sbt;
        logic [31:0]                t, u, v, prim, inst, geom, cust;
        logic                       objv;   // candidate inside a BLAS: stage obj
        logic [5:0][31:0]           obj;    // its object ray: o.xyz, d.xyz
        logic [31:0]                ko;     // candidate key: its record offset
    } commit_t;
    // the lanes' commit queues
    wire [FE_W-1:0]                       fe_cf_pop, fe_cf_empty;
    wire [FE_W-1:0][$bits(commit_t)-1:0]  fe_cf_dout;

    // ═══════════════════════ box collector ════════════════════════════
    // The one read-modify-write an async producer performs: box results stream
    // back one child per cycle and are insertion-sorted (t-ascending) into a
    // small tagged entry pool instead of a per-context array. The entries
    // split into a bank per box PE: an entry takes its results from its own
    // bank's PE only, so each takes one result a cycle.

    wire [NPE-1:0][BANK_W-1:0] bank_idx;
    wire [NPE-1:0]             bank_ok;
    for (genvar b = 0; b < NPE; ++b) begin : g_coll_alloc
        VX_priority_encoder #(
            .N (BANK)
        ) coll_alloc_enc (
            .data_in    (~coll_busy[b * BANK +: BANK]),
            `UNUSED_PIN (onehot_out),
            .index_out  (bank_idx[b]),
            .valid_out  (bank_ok[b])
        );
    end

    // per front-end lane, an entry to allocate; under FUSE also one whose feed
    // lane takes the job
    wire [FE_W-1:0][COLL_IDW-1:0] fe_coll_alloc_idx;
    wire [FE_W-1:0]               fe_coll_alloc_ok;
    wire [FE_W-1:0]               fe_coll_any_free;
    wire [NPE-1:0]                feed_full;
    if (FUSE) begin : g_coll_pick
        // a lane allocates in its own bank, for its own feed lane and box PE
        for (genvar b = 0; b < FE_W; ++b) begin : g_lane
            assign fe_coll_alloc_idx[b] = COLL_IDW'(b * BANK) | COLL_IDW'(bank_idx[b]);
            assign fe_coll_alloc_ok[b]  = bank_ok[b] && ~feed_full[b];
            assign fe_coll_any_free[b]  = bank_ok[b];
        end
    end else begin : g_coll_pick
        assign fe_coll_alloc_idx[0] = COLL_IDW'(bank_idx[0]);
        assign fe_coll_alloc_ok[0]  = bank_ok[0];
        assign fe_coll_any_free[0]  = bank_ok[0];
        `UNUSED_VAR (feed_full)
    end

    // ═══════════════════════ front-end lanes ══════════════════════════
    // Each lane is the walker's SELECT/ALIGN/EXEC pipeline over its bank's
    // contexts (VX_CFG_RTU_FE_WIDTH): it reads and writes only its own bank of
    // every context-indexed RAM. The context-indexed flip-flops (wake bits,
    // walk flags, f_slot_q) and the collector stay shared, each lane writing
    // its own contexts' and its own entries'.
    for (genvar b = 0; b < FE_W; ++b) begin : g_fe
        // the lane's pick for the next cycle: a ready context of its bank in
        // the picked group
        wire [CTX_TAG_W-1:0]  grant_n_idx;
        wire [NUM_CTX-1:0]    grant_n_onehot;
        wire                  grant_n_valid;
        wire [LANE_IDX_W-1:0] grant_n_lane;
        if ((FE_W == 1) && ((CTX_POOL == 0) || (NUM_GRPS == 1))) begin : g_ctx_arb
            // One round-robin datapath on the picked group's lanes (the
            // VX_rr_arbiter OR-tree model) with a rotation mask per group, as
            // the per-group arbiters below and for the same reason; the
            // registered pick reads the mask beside the wake decode, so the
            // arbiter is no deeper than one group's.
            wire [NUM_LANES-1:0] grant_n_lane_1h;
            reg  [NUM_GRPS-1:0][NUM_LANES-1:0] rr_mask_q;
            wire [NUM_LANES-1:0] m_reqs = rdy_next_sel & rr_mask_q[sel_slot];
            wire [NUM_LANES-1:0] m_pri, u_pri;
            for (genvar i = 0; i < NUM_LANES; ++i) begin : g_pri
                if (i == 0) begin : g_lsb
                    assign m_pri[i] = 1'b0;
                    assign u_pri[i] = 1'b0;
                end else begin : g_upper
                    assign m_pri[i] = | m_reqs[i-1:0];
                    assign u_pri[i] = | rdy_next_sel[i-1:0];
                end
            end
            wire has_m = (| m_reqs);
            assign grant_n_lane_1h = has_m ? (m_reqs & ~m_pri) : (rdy_next_sel & ~u_pri);
            assign grant_n_valid   = (| rdy_next_sel);
            always @(posedge clk) begin
                if (reset) begin
                    rr_mask_q <= '1;
                end else if (grant_n_valid) begin
                    rr_mask_q[sel_slot] <= has_m ? m_pri : u_pri;
                end
            end
            VX_onehot_encoder #(
                .N (NUM_LANES)
            ) ctx_grant_enc (
                .data_in  (grant_n_lane_1h),
                .data_out (grant_n_lane),
                `UNUSED_PIN (valid_out)
            );
            for (genvar s = 0; s < NUM_GRPS; ++s) begin : g_grant_n_onehot
                assign grant_n_onehot[s * NUM_LANES +: NUM_LANES] = (sel_slot == GRP_W'(s)) ? grant_n_lane_1h : '0;
            end
        end else begin : g_ctx_arb
            // A round-robin per group (and per bank). One rotation shared by
            // the groups can fall into step with the group rotation, and then
            // the same few contexts of each group win forever: with every
            // collector entry held by a context that is never picked, the walks
            // retrying DISPATCH livelock. Each group's rotation moves only when
            // that group is granted, so every ready context is picked within
            // NUM_CTX grants.
            wire [NUM_GRPS-1:0][LNL_W-1:0] arb_idx;
            wire [NUM_GRPS-1:0]            arb_vld;
            for (genvar s = 0; s < NUM_GRPS; ++s) begin : g_arb
                wire on = (sel_slot == GRP_W'(s));
                wire [LNL-1:0] req, arb_1h;
                for (genvar j = 0; j < NUM_LANES; ++j) begin : g_req
                    if ((j % FE_W) == b) begin : g_mine
                        assign req[j / FE_W] = rdy_next[s * NUM_LANES + j] && on;
                        assign grant_n_onehot[s * NUM_LANES + j] = arb_1h[j / FE_W];
                    end else begin : g_other
                        assign grant_n_onehot[s * NUM_LANES + j] = 1'b0;
                    end
                end
                VX_rr_arbiter #(
                    .NUM_REQS (LNL),
                    .OR_TREE  (1)
                ) ctx_arbiter (
                    .clk          (clk),
                    .reset        (reset),
                    .requests     (req),
                    .grant_index  (arb_idx[s]),
                    .grant_onehot (arb_1h),
                    .grant_valid  (arb_vld[s]),
                    .grant_ready  (1'b1)
                );
            end
            assign grant_n_lane  = LANE_IDX_W'((32'(arb_idx[sel_slot]) << BKW) | b);
            assign grant_n_valid = | arb_vld;
            `UNUSED_VAR (rdy_next_sel)
        end
        assign grant_n_idx = CTX_TAG_W'({sel_slot, grant_n_lane});

        reg                 g1_valid;
        reg [CTX_TAG_W-1:0] g1_idx;
        reg [NUM_CTX-1:0]   g1_onehot;

        reg                 s1_valid;
        reg [CTX_TAG_W-1:0] s1_sel;
        reg                 s1_fresh;
        reg                 s1_rewalk;
        // the context at EXEC
        reg [CTX_TAG_W-1:0] sel_q;
        // the {slot, lane} the walked context serves, and its decode at ALIGN:
        // each lane's flag writes test one bit
        wire [TL_W-1:0]     s1_tl;
        wire [TL_W-1:0]     sel_tl_q;
        reg  [NUM_TL-1:0]   sel_tl_1h_q;
        if (CTX_POOL == 0) begin : g_tl
            assign s1_tl    = s1_sel;
            assign sel_tl_q = sel_q;
        end else begin : g_tl
            assign s1_tl    = fe_s1_tl[b];
            assign sel_tl_q = fe_sel_tl[b];
        end
        // the stack pointer and the path level (written on each EXEC outcome)
        wire                      sp_wr;
        wire [RTU_STACK_BITS-1:0] sp_wdata;
        wire [RTU_STACK_BITS-1:0] sp_s1_rdata;
        wire                      lvl_wr;
        wire [LVLW-1:0]           lvl_wdata;
        // their contexts' indices in the lane's bank
        wire [LCTX_W-1:0]   g1_lidx = ctx_local(g1_idx);
        wire [LCTX_W-1:0]   s1_lsel = ctx_local(s1_sel);
        // the launch and memory-response writes that name this bank's contexts
        wire                ray_wr_bank  = ray_wr_valid && ctx_in_bank(ray_wr_ctx, b);
        wire [LCTX_W-1:0]   ray_wr_lctx  = ctx_local(ray_wr_ctx);
        wire                mem_rsp_bank = mem_rsp_valid && ctx_in_bank(mem_rsp_tag, b);
        // the collector entry the lane would allocate
        wire [COLL_IDW-1:0] coll_alloc_idx = fe_coll_alloc_idx[b];
        wire                coll_alloc_ok  = fe_coll_alloc_ok[b];
        wire                coll_any_free  = fe_coll_any_free[b];

        // ═══════════════════════ ALIGN snapshot ═══════════════════════════
        reg                      x_valid;
        wire [LCTX_W-1:0]        sel_lq = ctx_local(sel_q);
        reg                      fresh_q;
        reg                      rewalk_q;
        // EXEC's compares, precomputed at ALIGN off the sources its operands are
        // captured from. Only states a fresh or re-walk pass never enters read
        // them, so word_x is word_q there. *_before_q leaves out yld_q, which
        // EXEC reads live.
        reg                      t0_le_best_q;   // procedural t not past the committed hit
        reg                      t0_above_q;     // ... above the resume floor
        reg                      t0_before_q;    // ... ahead of the staged candidate
        reg                      tri_above_q;
        reg                      tri_before_q;
        reg                      tri_occl_q;     // a hit at trit occludes the staged candidate
        reg                      tri_more_q;     // a further triangle in the loop
        // the pass may feed the tri or xform PE (a triangle- or instance-record
        // step): the shared PEs' input muxes select on these (g_ports)
        reg                      tri_cand_q;
        reg                      xf_cand_q;
        // word_x's 32-bit sums that EXEC's state mux selects, registered at s1
        reg [31:0]               tri_i_inc_q;    // tri_i + 1
        reg [31:0]               tri_off_inc_q;  // cur_off + RTU_TRI_STRIDE
        reg [31:0]               leaf_off_q;     // cur_off + RTU_LEAF_HDR_BYTES
        reg [31:0]               inst_off_q;     // leaf_off_q + inst_start * RTU_INST_STRIDE
        reg [31:0]               scene_off_q;    // cur_off + RTU_SCENE_HDR_BYTES
        reg [31:0]               inst_idx_inc_q; // inst_idx + 1
        reg                      at_trl_q;       // lvl + 1 == trl_lvl
        reg [RTU_CHILD_BITS-1:0] follow_rank_q;  // see follow_rank
        reg                      inst_last_q;    // the last instance of the leaf
        reg [31:0]               inst_next_off_q; // the next instance's record offset
        ctx_state_t              word_q;
        ctx_state_t              wordx_q;   // word_eff of word_q, formed at ALIGN
        lane_ray_t               ray_q;
        reg [BUF_BITS-1:0]       f_aligned_q;   // fetched lines, byte-aligned to the structure
        reg [STK_W-1:0]          stacktop_q;
        reg [PATHW-1:0]          pathv_q;   // rank path entry below the current node
        reg [ADDRW-1:0]          structaddr_q;
        reg [RTU_STACK_BITS-1:0] sp_q;
        reg [15:0]               flags_q;
        reg [7:0]                cull_q;
        reg                      trihit_q, triback_q;
        reg [31:0]               trit_q, triu_q, triv_q;
        reg [2:0][31:0]          xfo_q, xfd_q;
        reg [2:0][31:0]          recip_q;
        // the far end of the box interval: the committed hit, or for a node's
        // children the held candidate's t plus its slack, if nearer (prune_bound)
        // the box test's t_max: prune_bound in two halves (pb_a at SELECT, off the
        // context store's read register; pb_b from those registers into the box
        // PE's t_max delay line) -- ASAP7 48 Beacon levels in one cycle before
        wire [31:0]              box_tmax_q;
        rtu_pb_a_t               pb_a_q;
        assign box_tmax_q = rtu_prune_b(pb_a_q);
        // collector head sampled at ALIGN: EXEC reads these registers instead of
        // re-muxing the 16-entry collector file through word_q.coll_id (the 300 MHz
        // critical path). The entry is frozen before its context is woken, so the
        // one-cycle-earlier sample is the same value the live read would see.
        // coll_t0_q takes the head ALIGN already holds (s1_coll_t0), so the file
        // has one 32-bit head selector, not two; EXEC reads it only in
        // CS_PROC_WAIT, where the assert at ALIGN checks the two agree.
        reg                      coll_hit_q;
        reg [31:0]               coll_t0_q;
        reg [RTU_CHILD_BITS-1:0] coll_cnt_q;
        // FUSE: the collection's child offsets, and the address a fused fetch
        // goes to (g_fz)
        wire [NODE_W-1:0][30:0]  coll_off_q;
        wire [ADDRW-1:0]         fz_addr_q;
        wire [ADDRW-1:0]         fzp_addr_q;   // DIET: the popped row's (g_fzp)

        // ── the context store ─────────────────────────────────────────────
        // Read at SELECT, written whole by EXEC; reader and writer always name
        // different contexts (a context's wake bit cannot re-arm while it is in
        // the pipeline), so read-during-write data is never consumed.
        wire            cs_wr;
        ctx_state_t     cs_wdata;
        wire [LCTX_W-1:0]    cs_waddr;
        wire [CTXW-1:0] cs_rdata;
        VX_dp_ram #(
            .DATAW    (CTXW),
            .SIZE     (LCTX),
            .LUTRAM   (CTX_LUTRAM),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) ctx_store (
            .clk   (clk),
            .reset (reset),
            .read  (g1_valid),
            .write (cs_wr),
            .wren  (1'b1),
            .waddr (cs_waddr),
            .wdata (CTXW'(cs_wdata)),
            .raddr (g1_lidx),
            .rdata (cs_rdata)
        );
        ctx_state_t cs_word;
        assign cs_word = ctx_state_t'(cs_rdata);

        // ── the ray store: one row per context, written at launch ─────────
        wire [RTU_RAY_BEATS*32-1:0] ray_rdata;
        VX_dp_ram #(
            .DATAW    (RTU_RAY_BEATS * 32),
            .SIZE     (LCTX),
            .LUTRAM   (CTX_LUTRAM),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) ray_store (
            .clk   (clk),
            .reset (reset),
            .read  (g1_valid),
            .write (ray_wr_bank),
            .wren  (1'b1),
            .waddr (ray_wr_lctx),
            .wdata (ray_wr_data),
            .raddr (g1_lidx),
            .rdata (ray_rdata)
        );
        lane_ray_t  ray_s1;
        assign ray_s1 = lane_ray_t'(ray_rdata);
        wire [31:0] ray_s1_tmax = ray_s1.t_max;
        `UNUSED_VAR (ray_s1)   // only its t_max is read here

        // ── the context config RAM: each lane's flags, cull mask and scene ──
        // Written with its ray at launch, read at SELECT beside the ray store.
        wire [CFGW-1:0] cfg_rdata;
        VX_dp_ram #(
            .DATAW    (CFGW),
            .SIZE     (LCTX),
            .LUTRAM   (1),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) ctx_cfg (
            .clk   (clk),
            .reset (reset),
            .read  (g1_valid),
            .write (ray_wr_bank),
            .wren  (1'b1),
            .waddr (ray_wr_lctx),
            .wdata ({ray_wr_flags, ray_wr_cull, ray_wr_scene}),
            .raddr (g1_lidx),
            .rdata (cfg_rdata)
        );
        wire [15:0]      cfg_flags;
        wire [7:0]       cfg_cull;
        wire [ADDRW-1:0] cfg_scene;
        assign {cfg_flags, cfg_cull, cfg_scene} = cfg_rdata;

        // ── the line offset's addends, copied beside the two stores above ──
        // Read at SELECT, so the structure's byte offset in its line is a register
        // at ALIGN and the fetched-line shift does not wait on the context store's
        // block-RAM output. The stores' writes never name the context at SELECT
        // (see the context store), so the copies read what the stores'
        // registered-address reads return one cycle later. The context store's
        // copy takes its write a cycle late, off EXEC's word mux. It reads with
        // registered data at the grant, so SELECT forwards the two writes that read
        // misses: the one landing with it and the one still in flight. Both
        // compares start from registers; a write-first read would compare against
        // the grant itself. The copy also holds the context's collector id, so
        // ALIGN's collector-head compares start from a register (see s1_coll_t0).
        localparam OFFCW = COLL_IDW + 1 + 2 * RTU_LINE_SEL_BITS;
        reg                  offc_wr_q,    offc_wr_qq;
        reg [LCTX_W-1:0]     offc_waddr_q, offc_waddr_qq;
        reg [OFFCW-1:0]      offc_wdata_q, offc_wdata_qq;
        always_ff @(posedge clk) begin
            if (reset) begin
                offc_wr_q  <= 1'b0;
                offc_wr_qq <= 1'b0;
            end else begin
                offc_wr_q  <= cs_wr;
                offc_wr_qq <= offc_wr_q;
            end
            offc_waddr_q  <= cs_waddr;
            offc_wdata_q  <= {cs_wdata.coll_id,
                              cs_wdata.in_blas,
                              cs_wdata.blas_base[RTU_LINE_SEL_BITS-1:0],
                              cs_wdata.cur_off[RTU_LINE_SEL_BITS-1:0]};
            offc_waddr_qq <= offc_waddr_q;
            offc_wdata_qq <= offc_wdata_q;
        end
        wire [OFFCW-1:0] offc_rdata;
        VX_dp_ram #(
            .DATAW    (OFFCW),
            .SIZE     (LCTX),
            .LUTRAM   (1),
            .OUT_REG  (1),
            .RDW_MODE ("R")
        ) ctx_off_copy (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (offc_wr_q),
            .wren  (1'b1),
            .waddr (offc_waddr_q),
            .wdata (offc_wdata_q),
            .raddr (ctx_local(grant_n_idx)),
            .rdata (offc_rdata)
        );
        wire [COLL_IDW-1:0]          offc_coll_id;
        wire                         offc_in_blas;
        wire [RTU_LINE_SEL_BITS-1:0] offc_blas_lo, offc_cur_lo, offc_scene_lo;
        assign {offc_coll_id, offc_in_blas, offc_blas_lo, offc_cur_lo} =
            (offc_wr_q  && (offc_waddr_q  == g1_lidx)) ? offc_wdata_q  :
            (offc_wr_qq && (offc_waddr_qq == g1_lidx)) ? offc_wdata_qq : offc_rdata;
        VX_dp_ram #(
            .DATAW    (RTU_LINE_SEL_BITS),
            .SIZE     (LCTX),
            .LUTRAM   (1)
        ) ctx_scene_copy (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (ray_wr_bank),
            .wren  (1'b1),
            .waddr (ray_wr_lctx),
            .wdata (ray_wr_scene[RTU_LINE_SEL_BITS-1:0]),
            .raddr (g1_lidx),
            .rdata (offc_scene_lo)
        );
        wire g1_init = fresh_set[ctx_global(g1_lidx, b)] || rewalk_set[ctx_global(g1_lidx, b)];
        wire [RTU_LINE_SEL_BITS-1:0] g1_f_off =
              ((!FLAT && !g1_init && offc_in_blas) ? offc_blas_lo : offc_scene_lo)
            + (g1_init ? RTU_LINE_SEL_BITS'(0) : offc_cur_lo);
        reg [RTU_LINE_SEL_BITS-1:0] s1_f_off;
        // The context's collector head, sampled at SELECT through the copy's
        // collector id. A woken context's collector entry is frozen (see
        // coll_t0_q), so it is the value ALIGN's read through the store gives.
        reg [31:0]                  s1_coll_t0;

        // ── the fetched-line buffer: LINES line-RAMs per context ──────────
        wire [BUF_BITS-1:0] fbuf;
        for (genvar s = 0; s < LINES; ++s) begin : g_fbuf_ram
            wire [LINE_BITS-1:0] line_rd;
            VX_dp_ram #(
                .DATAW    (LINE_BITS),
                .SIZE     (LCTX),
                .LUTRAM   (CTX_LUTRAM),
                .OUT_REG  (1),
                .RDW_MODE ("W")
            ) fbuf_ram (
                .clk   (clk),
                .reset (reset),
                .read  (g1_valid),
                .write (mem_rsp_bank && (f_slot_q[mem_rsp_tag] == LB'(s))),
                .wren  (1'b1),
                .waddr (ctx_local(mem_rsp_tag)),
                .wdata (mem_rsp_data),
                .raddr (g1_lidx),
                .rdata (line_rd)
            );
            assign fbuf[s*LINE_BITS +: LINE_BITS] = line_rd;
        end

        // ── PE result RAMs (context-indexed, written by the tagged results) ──
        wire [97:0]          trires_rdata;
        VX_dp_ram #(
            .DATAW    (98),
            .SIZE     (LCTX),
            .LUTRAM   (CTX_LUTRAM),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) trires_ram (
            .clk   (clk),
            .reset (reset),
            .read  (g1_valid),
            .write (tri_valid_out && ctx_in_bank(tri_tag_out, b)),
            .wren  (1'b1),
            .waddr (ctx_local(tri_tag_out)),
            .wdata ({tri_hit, tri_back, tri_t, tri_u, tri_v}),
            .raddr (g1_lidx),
            .rdata (trires_rdata)
        );

        wire [191:0]         xfres_rdata;
        VX_dp_ram #(
            .DATAW    (192),
            .SIZE     (LCTX),
            .LUTRAM   (CTX_LUTRAM),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) xfres_ram (
            .clk   (clk),
            .reset (reset),
            .read  (g1_valid),
            .write (xform_valid_out && ctx_in_bank(xform_tag_out, b)),
            .wren  (1'b1),
            .waddr (ctx_local(xform_tag_out)),
            .wdata ({xform_obj_o, xform_obj_d}),
            .raddr (g1_lidx),
            .rdata (xfres_rdata)
        );

        // ── reciprocal (BVH only: the flat walk runs no box tests) ────────
        // A unit per front-end lane, writing its own bank's result RAM.
        wire                 recip_issue;
        wire                 recip_obj;
        wire                 recip_xf;     // DIET: the object ray straight off the xform result
        wire                 recip_busy;   // DIET: a pass's trailing axes hold the reciprocal
        wire                 recip_valid_out, recip_last_out;
        wire [LCTX_W-1:0]    recip_tag_out;
        wire [95:0]          recip_rdata;

        // ── short stack (BVH only) ────────────────────────────────────────
        wire                stk_wr;
        wire [STK_W-1:0]    stk_wdata;
        wire [STK_W-1:0]    stk_rdata;
        wire                stk_wtop;   // the write updates the top row in place (FUSE)
        wire                path_wr;
        wire [LVLW-1:0]     path_wlvl;
        wire [PATHW-1:0]    path_wdata;
        wire [PATHW-1:0]    path_rdata;
        if (!FLAT) begin : g_stack
            wire [RTU_STACK_BITS-1:0] sp_g1_rdata;
            wire [LVLW-1:0]           lvl_g1_rdata;

            VX_dp_ram #(
                .DATAW  (RTU_STACK_BITS),
                .SIZE   (LCTX),
                .LUTRAM (1)
            ) sp_g1_ram (
                .clk   (clk),
                .reset (reset),
                .read  (1'b1),
                .write (sp_wr),
                .wren  (1'b1),
                .waddr (sel_lq),
                .wdata (sp_wdata),
                .raddr (g1_lidx),
                .rdata (sp_g1_rdata)
            );

            VX_dp_ram #(
                .DATAW  (LVLW),
                .SIZE   (LCTX),
                .LUTRAM (1)
            ) lvl_g1_ram (
                .clk   (clk),
                .reset (reset),
                .read  (1'b1),
                .write (lvl_wr),
                .wren  (1'b1),
                .waddr (sel_lq),
                .wdata (lvl_wdata),
                .raddr (g1_lidx),
                .rdata (lvl_g1_rdata)
            );

            VX_dp_ram #(
                .DATAW    (STK_W),
                .SIZE     (LCTX << STK_IDXW),
                .OUT_REG  (1),
                .RDW_MODE ("W")
            ) node_stack_ram (
                .clk   (clk),
                .reset (reset),
                .read  (g1_valid),
                .write (stk_wr),
                .wren  (1'b1),
                .waddr ({sel_lq, (FUSE && stk_wtop) ? STK_IDXW'(sp_q - RTU_STACK_BITS'(1)) : sp_q[STK_IDXW-1:0]}),
                .wdata (stk_wdata),
                .raddr ({g1_lidx, STK_IDXW'(sp_g1_rdata - RTU_STACK_BITS'(1))}),
                .rdata (stk_rdata)
            );
            // the rank recorded at each level of the current path
            VX_dp_ram #(
                .DATAW    (PATHW),
                .SIZE     (LCTX << LVLW),
                .OUT_REG  (1),
                .RDW_MODE ("W")
            ) path_ram (
                .clk   (clk),
                .reset (reset),
                .read  (g1_valid),
                .write (path_wr),
                .wren  (1'b1),
                .waddr ({sel_lq, path_wlvl}),
                .wdata (path_wdata),
                .raddr ({g1_lidx, LVLW'(lvl_g1_rdata + LVLW'(1))}),
                .rdata (path_rdata)
            );
        end else begin : g_no_stack
            assign stk_rdata  = '0;
            assign path_rdata = '0;
            `UNUSED_VAR ({stk_wr, stk_wdata, stk_wtop, path_wr, path_wlvl, path_wdata, lvl_wr, lvl_wdata})
        end

        wire [31:0] cand_ki_al = cs_word.in_blas ? cs_word.inst_id : 32'd0;
        wire        key_gt_floor_al = {cand_ki_al, cs_word.cur_off} > {cs_word.floor_ki, cs_word.floor_ko};
        wire        key_lt_yld_al   = {cand_ki_al, cs_word.cur_off} < {cs_word.yld_ki, cs_word.yld_ko};
        wire [31:0] coll_t0_al      = s1_coll_t0;
        `RUNTIME_ASSERT(~s1_valid || s1_fresh || s1_rewalk || (cs_word.cstate != CS_PROC_WAIT)
                     || (s1_coll_t0 == coll_ordt[cs_word.coll_id][0]),
            ("%t: rtu collector head sampled at select out of step with the context store", $time))
        `RUNTIME_ASSERT(~s1_valid || s1_fresh || s1_rewalk
                     || ((cs_word.cstate != CS_PROC_WAIT) && (cs_word.cstate != CS_WAIT))
                     || (coll_of_lane(cs_word.coll_id, b) == cs_word.coll_id),
            ("%t: rtu front-end lane %0d woken on another lane's collector entry", $time, b))
        wire [31:0] trit_al         = trires_rdata[95:64];
        wire [31:0] inst_next_al    = cs_word.inst_idx + 32'd1;

        // A walk offers the first candidate above its floor in (t, key) order, so
        // a child box entered past the held candidate holds nothing that comes
        // first -- unless rounding put its computed entry there; a nearer candidate
        // pruned that way would fall below the floor once the held one is decided.
        // The bound is the candidate's t raised by a slack S, the larger of 2^-12 of
        // it and 16x the box test's absolute rounding, 2^(box_s - 271), formed on
        // the bit pattern: exact, a normal number, and >= yld_t + S. An unheld or
        // stale yld_t is never nearer than best_t, so the bound is best_t then.

        // the walk's base: the context's scene, or inside a BVH BLAS (a scene of its
        // own) the BLAS address; a fresh context or a re-walk starts at the scene
        wire [ADDRW-1:0] s1_scene = (!FLAT && !(s1_fresh || s1_rewalk) && cs_word.in_blas)
                                  ? cs_word.blas_base : cfg_scene;
        // the structure's byte offset in its line: the low bits of structaddr_q,
        // which only the low bits of its two addends reach
        wire [RTU_LINE_SEL_BITS-1:0] f_off_al = s1_scene[RTU_LINE_SEL_BITS-1:0]
            + ((s1_fresh || s1_rewalk) ? RTU_LINE_SEL_BITS'(0) : cs_word.cur_off[RTU_LINE_SEL_BITS-1:0]);
        `RUNTIME_ASSERT(~s1_valid || (s1_f_off == f_off_al),
            ("%t: rtu line offset copy out of step with the context store", $time))

        wire [31:0] s1_off    = (s1_fresh || s1_rewalk) ? 32'd0 : cs_word.cur_off;
        wire        s1_follow = ~(s1_fresh || s1_rewalk) && cs_word.follow;
        wire        s1_at_trl = (s1_fresh || s1_rewalk) ? 1'b0   // lvl = trl_lvl = 0
                              : ((cs_word.lvl + LVLW'(1)) == cs_word.trl_lvl);

        // ═══════════════════════ stage advance ════════════════════════════
        // g1_idx follows the grant in reset too: ctx_off_copy reads at the grant
        always_ff @(posedge clk) begin
            g1_idx <= grant_n_idx;
        end

        always_ff @(posedge clk) begin
            if (reset) begin
                g1_valid  <= 1'b0;
                g1_onehot <= '0;
                s1_valid  <= 1'b0;
                x_valid   <= 1'b0;
            end else begin
                // a restored context's word waits for a pipeline the select
                // stops feeding
                g1_valid  <= grant_n_valid && ~ctx_load_valid;
                g1_onehot <= (grant_n_valid && ~ctx_load_valid) ? grant_n_onehot : '0;
                s1_valid  <= g1_valid;
                s1_sel    <= g1_idx;
                s1_f_off  <= g1_f_off;
                s1_coll_t0 <= coll_ordt[coll_of_lane(offc_coll_id, b)][0];
                s1_fresh  <= g1_valid && fresh_set[ctx_global(g1_lidx, b)];
                s1_rewalk <= g1_valid && rewalk_set[ctx_global(g1_lidx, b)];
                x_valid   <= s1_valid;
                if (s1_valid) begin
                    sel_q        <= s1_sel;
                    sel_tl_1h_q  <= NUM_TL'(1) << s1_tl;
                    fresh_q      <= s1_fresh;
                    rewalk_q     <= s1_rewalk;
                    t0_le_best_q <= (coll_t0_al <= cs_word.best_t);
                    t0_above_q   <= above_floor(cs_word.has_floor, cs_word.floor_t, key_gt_floor_al, coll_t0_al);
                    t0_before_q  <= before_yld(cs_word.yld_t, key_lt_yld_al, coll_t0_al);
                    tri_above_q  <= above_floor(cs_word.has_floor, cs_word.floor_t, key_gt_floor_al, trit_al);
                    tri_before_q <= before_yld(cs_word.yld_t, key_lt_yld_al, trit_al);
                    tri_occl_q   <= (cs_word.yld_t >= trit_al);
                    tri_more_q   <= ((cs_word.tri_i + 32'd1) < cs_word.tri_n);
                    tri_cand_q   <= ~(s1_fresh || s1_rewalk)
                                 && ((cs_word.cstate == CS_LTRI_RSP0) || (cs_word.cstate == CS_LTRI_RSPN));
                    xf_cand_q    <= ~(s1_fresh || s1_rewalk)
                                 && ((cs_word.cstate == CS_INST_RSP0) || (cs_word.cstate == CS_INST_RSPN));
                    // the sums ahead of EXEC's state mux; a fresh or re-walk word
                    // starts with these fields at 0 (see word_x)
                    tri_i_inc_q    <= ((s1_fresh || s1_rewalk) ? 32'd0 : cs_word.tri_i) + 32'd1;
                    tri_off_inc_q  <= s1_off + 32'(RTU_TRI_STRIDE);
                    leaf_off_q     <= s1_off + 32'(RTU_LEAF_HDR_BYTES);
                    inst_off_q     <= s1_off + 32'(RTU_LEAF_HDR_BYTES)
                                    + ((s1_follow ? 32'(path_rdata) : 32'd0) * 32'(RTU_INST_STRIDE));
                    scene_off_q    <= s1_off + 32'(RTU_SCENE_HDR_BYTES);
                    inst_idx_inc_q <= ((s1_fresh || s1_rewalk) ? 32'd0 : cs_word.inst_idx) + 32'd1;
                    at_trl_q       <= s1_at_trl;
                    follow_rank_q  <= s1_at_trl ? ((s1_fresh || s1_rewalk) ? RTU_CHILD_BITS'(0) : cs_word.trl_rank)
                                                : RTU_CHILD_BITS'(path_rdata);
                    inst_last_q  <= (inst_next_al == cs_word.inst_cnt);
                    inst_next_off_q <= cs_word.inst_base + (inst_next_al * 32'(RTU_INST_STRIDE));
                    word_q       <= cs_word;
                    wordx_q      <= word_eff(s1_fresh, s1_rewalk, cs_word, ray_s1_tmax,
                                             restored_q[s1_tl], seed_v_q[s1_tl], seed_t_q[s1_tl]);
                    ray_q        <= lane_ray_t'(ray_rdata);
                    f_aligned_q  <= fbuf >> {s1_f_off, 3'b000};
                    stacktop_q   <= stk_rdata;
                    pathv_q      <= path_rdata;
                    // a fresh context's store row is stale and a re-walk restarts:
                    // either walk starts at the scene base (the template's cur_off is 0)
                    structaddr_q <= s1_scene
                                  + ((s1_fresh || s1_rewalk) ? ADDRW'(0) : ADDRW'(cs_word.cur_off));
                    sp_q         <= sp_s1_rdata;
                    flags_q      <= cfg_flags;
                    cull_q       <= cfg_cull;
                    {trihit_q, triback_q, trit_q, triu_q, triv_q} <= trires_rdata;
                    {xfo_q, xfd_q} <= xfres_rdata;
                    recip_q      <= recip_rdata;
                    coll_hit_q   <= coll_prochit[coll_of_lane(cs_word.coll_id, b)];
                    // only CS_FEED feeds a node's children; a procedural AABB
                    // (CS_DISPATCH) past the candidate is not staged anyway
                `ifdef VX_DBG_RTU_NO_PRUNE
                    pb_a_q       <= rtu_prune_a(1'b1, cs_word.yld_t, cs_word.best_t, cs_word.box_s);
                `elsif VX_DBG_RTU_NO_PRUNE_RTL
                    pb_a_q       <= rtu_prune_a(1'b1, cs_word.yld_t, cs_word.best_t, cs_word.box_s);
                `else
                    pb_a_q       <= rtu_prune_a(cs_word.cstate != CS_FEED, cs_word.yld_t, cs_word.best_t, cs_word.box_s);
                `endif
                    coll_t0_q    <= s1_coll_t0;
                    coll_cnt_q   <= coll_ordcnt [coll_of_lane(cs_word.coll_id, b)];
                end
            end
        end

        // ── the fused fetch's address (FUSE) ─────────────────────────────
        // A pass that leaves for a fetch issues it at the address its next word
        // names: the word's base (the scene, or the BLAS inside one) plus its new
        // offset. Which offset is fixed by the state the pass runs, so ALIGN
        // forms it off the stored word and EXEC only selects it (mem_fz). The
        // collection's offsets are sampled at SELECT, as its head is (s1_coll_t0).
        if (FUSE) begin : g_fz
            reg [NODE_W-1:0][30:0] s1_coll_off;
            reg [NODE_W-1:0][30:0] coll_off_r;
            reg [ADDRW-1:0]        fz_r;
            always_ff @(posedge clk) begin
                for (int k = 0; k < NODE_W; ++k) begin
                    s1_coll_off[k] <= coll_ordoff[coll_of_lane(offc_coll_id, b)][k][30:0];
                end
                if (s1_valid) begin
                    coll_off_r <= s1_coll_off;
                end
            end
            // the child a collection's pass descends into (see fz_dsc)
            wire [IDXW-1:0] dsc_al = s1_follow
                ? IDXW'(s1_at_trl ? cs_word.trl_rank : RTU_CHILD_BITS'(path_rdata)) : IDXW'(0);
            // the top stack row's nearest child (see row_first)
            wire [RTU_CHILD_BITS-1:0] top_first;
            wire [ROW_OFFS-1:0][30:0] top_offs;
            assign {top_first, top_offs} = {stk_rdata[STK_W-LVLW-1 -: RTU_CHILD_BITS], stk_rdata[ROW_OFFS*31-1:0]};
            reg [ADDRW-1:0] fz_base;
            reg [31:0]      fz_off, fz_cst;
            always @(*) begin
                // a fetched node's leaf: its first record (an instance leaf's at
                // the restart's recorded instance)
                fz_base = s1_scene;
                fz_off  = cs_word.cur_off;
                fz_cst  = 32'(RTU_LEAF_HDR_BYTES)
                        + ((s1_follow ? 32'(path_rdata) : 32'd0) * 32'(RTU_INST_STRIDE));
                case (cs_word.cstate)
                CS_WAIT: begin
                    fz_off = 32'(s1_coll_off[dsc_al]);
                    fz_cst = 32'd0;
                end
                CS_POP: begin
                    if (cs_word.ovf) begin
                        fz_base = cfg_scene;
                        fz_off  = cs_word.root_off;
                    end else begin
                        fz_off  = 32'(top_offs[IDXW'(top_first - RTU_CHILD_BITS'(1))]);
                    end
                    fz_cst = 32'd0;
                end
                CS_TRI_WAIT: begin
                    fz_cst = 32'(RTU_TRI_STRIDE);
                end
                CS_OBJ_SETUP_WT: begin
                    fz_base = cs_word.blas_base;
                    fz_off  = 32'(RTU_BLAS_ROOT_OFF);
                    fz_cst  = 32'd0;
                end
                CS_INST_NEXT: begin
                    fz_base = cfg_scene;
                    fz_off  = cs_word.inst_base;
                    fz_cst  = inst_next_al * 32'(RTU_INST_STRIDE);
                end
                default:;
                endcase
            end
            always_ff @(posedge clk) begin
                if (s1_valid) begin
                    fz_r <= fz_base + ADDRW'(fz_off) + ADDRW'(fz_cst);
                end
            end
            assign coll_off_q = coll_off_r;
            assign fz_addr_q  = fz_r;
            // DIET: the address a folded pop fetches, whatever state the pass
            // runs: the popped row's nearest child, or the root on an overflow
            if (DIET) begin : g_fzp
                reg [ADDRW-1:0] fzp_r;
                always_ff @(posedge clk) begin
                    if (s1_valid) begin
                        fzp_r <= cs_word.ovf
                               ? (cfg_scene + ADDRW'(cs_word.root_off))
                               : (s1_scene + ADDRW'(32'(top_offs[IDXW'(top_first - RTU_CHILD_BITS'(1))])));
                    end
                end
                assign fzp_addr_q = fzp_r;
            end else begin : g_no_fzp
                assign fzp_addr_q = '0;
            end
        end else begin : g_no_fz
            assign coll_off_q = '0;
            assign fz_addr_q  = '0;
            assign fzp_addr_q = '0;
        end

        // ═══════════════════════ EXEC decode ══════════════════════════════
        wire [RTU_LINE_SEL_BITS-1:0] f_off = structaddr_q[RTU_LINE_SEL_BITS-1:0];
        wire [BUF_BITS-1:0] f_aligned = f_aligned_q;

        wire [31:0] f_off32 = 32'(f_off);
        wire [LB-1:0] tri_rec_lines =
            LB'(((f_off32 + RTU_TRI_STRIDE - 1) >> RTU_LINE_SEL_BITS) + 1);
        wire [LB-1:0] inst_lines =
            LB'(((f_off32 + RTU_INST_DEC_BYTES - 1) >> RTU_LINE_SEL_BITS) + 1);
        wire [LB-1:0] node_lines =
            LB'(((f_off32 + RTU_NODE_DEC_BYTES - 1) >> RTU_LINE_SEL_BITS) + 1);
        wire [LB-1:0] leaf_lines =
            LB'(((f_off32 + RTU_LEAF_DEC_BYTES - 1) >> RTU_LINE_SEL_BITS) + 1);

        // node decode (BVH only)
        wire [7:0] node_kind;
        rtu_node_t node;
        if (!FLAT) begin : g_node_decode
            wire [RTU_NODE_IMG_BITS-1:0] node_img = f_aligned[RTU_NODE_IMG_BITS-1:0];
            VX_rtu_node_decode #(
                .IMG_BITS (RTU_NODE_IMG_BITS)
            ) decode (
                .line (node_img),
                .kind (node_kind),
                .node (node)
            );
        end else begin : g_no_node_decode
            assign node_kind = '0;
            assign node = '0;
        end

        // leaf header + procedural AABB corners
        wire [2:0][31:0] leaf_v0, leaf_v1;
        for (genvar a = 0; a < 3; ++a) begin : g_leaf_v
            assign leaf_v0[a] = f_aligned[(RTU_TRI_OFF_V0 + 4*a)*8 +: 32];
            assign leaf_v1[a] = f_aligned[(RTU_TRI_OFF_V1 + 4*a)*8 +: 32];
        end
        wire [31:0] leaf_geom  = f_aligned[RTU_LEAF_OFF_GEOM*8 +: 32];
        wire [31:0] leaf_prim  = f_aligned[RTU_LEAF_OFF_PRIM*8 +: 32];
        wire [31:0] leaf_flags = f_aligned[RTU_LEAF_OFF_FLAGS*8 +: 32];
        wire [7:0]  leaf_count = f_aligned[15:8];
        wire [31:0] hdr_count  = f_aligned[31:0];

        // triangle record (fat-leaf and flat records share one layout)
        wire [2:0][31:0] ltri_v0, ltri_v1, ltri_v2;
        for (genvar a2 = 0; a2 < 3; ++a2) begin : g_ltri_v
            assign ltri_v0[a2] = f_aligned[(RTU_FLAT_OFF_V0 + 4*a2)*8 +: 32];
            assign ltri_v1[a2] = f_aligned[(RTU_FLAT_OFF_V1 + 4*a2)*8 +: 32];
            assign ltri_v2[a2] = f_aligned[(RTU_FLAT_OFF_V2 + 4*a2)*8 +: 32];
        end
        wire [31:0] ltri_flags = f_aligned[RTU_FLAT_OFF_FLAGS*8 +: 32];

        // instance record (the BVH and flat TLAS variants differ in two fields)
        wire [31:0] inst_blas   = f_aligned[RTU_INST_OFF_BLAS*8   +: 32];
        wire [ADDRW-1:0] inst_blas_base;
        wire [31:0] inst_custom = f_aligned[RTU_INST_OFF_CUSTOM*8 +: 32];
        wire [31:0] inst_cull_w = FLAT ? f_aligned[RTU_INST_OFF_CULL_FLAT*8 +: 32]
                                       : f_aligned[RTU_INST_OFF_CULL_BVH*8  +: 32];
        wire [31:0] inst_id_w   = f_aligned[RTU_INST_OFF_ID_BVH*8 +: 32];
        wire [7:0]  inst_fl_w   = inst_cull_w[RTU_INST_FLAGS_SHIFT +: 8];
        if (FLAT) begin : g_blas_off
            assign inst_blas_base = ADDRW'(inst_blas);
        end else begin : g_blas_addr
            wire [47:0] blas_addr = {inst_cull_w[RTU_INST_BLAS_HI_SHIFT +: 16], inst_blas};
            assign inst_blas_base = ADDRW'(blas_addr);
            if (ADDRW < 48) begin : g_blas_hi
                `UNUSED_VAR (blas_addr[47:ADDRW])
            end
        end
        wire [11:0][31:0] inst_xform_w;
        for (genvar xk = 0; xk < 12; ++xk) begin : g_inst_xform
            assign inst_xform_w[xk] = f_aligned[(RTU_INST_OFF_XFORM + 4*xk)*8 +: 32];
        end
        wire inst_culled = ((inst_cull_w & 32'(cull_q)) == 32'd0);

        // ── triangle classification (opacity / face culling / SBT) ────────
        wire [31:0] rflags = 32'(flags_q);
        wire cull_back    = (rflags & 32'(`VX_RT_FLAG_CULL_BACK_FACING))       != 0;
        wire cull_front   = (rflags & 32'(`VX_RT_FLAG_CULL_FRONT_FACING))      != 0;
        wire skip_tris    = (rflags & 32'(`VX_RT_FLAG_SKIP_TRIANGLES))         != 0;
        wire ray_opaque   = (rflags & 32'(`VX_RT_FLAG_OPAQUE))                 != 0;
        wire ray_noopaque = (rflags & 32'(`VX_RT_FLAG_NO_OPAQUE))              != 0;
        wire cull_opaque  = (rflags & 32'(`VX_RT_FLAG_CULL_OPAQUE))            != 0;
        wire cull_noopq   = (rflags & 32'(`VX_RT_FLAG_CULL_NO_OPAQUE))         != 0;
        wire term_first   = (rflags & 32'(`VX_RT_FLAG_TERMINATE_ON_FIRST_HIT)) != 0;

        wire [7:0] cur_iflags = word_q.in_blas ? word_q.inst_flags : 8'd0;
        wire inst_flip    = (cur_iflags & RTU_INST_FLAG_TRI_FLIP)     != 0;
        wire inst_culldis = (cur_iflags & RTU_INST_FLAG_TRI_CULL_DIS) != 0;
        wire inst_fopq    = (cur_iflags & RTU_INST_FLAG_FORCE_OPAQUE) != 0;
        wire inst_fnopq   = (cur_iflags & RTU_INST_FLAG_FORCE_NO_OPQ) != 0;
        wire eff_back     = triback_q ^ inst_flip;
        wire tri_opaque = ray_opaque   ? 1'b1
                        : ray_noopaque ? 1'b0
                        : inst_fopq    ? 1'b1
                        : inst_fnopq   ? 1'b0
                        : ((word_q.tri_flags & RTU_TRI_FLAG_OPAQUE) != 0);
        wire cls_cull = (tri_opaque && cull_opaque) || (!tri_opaque && cull_noopq);
        wire [RTU_CB_SBT_BITS-1:0] cls_sbt =
            RTU_CB_SBT_BITS'((word_q.tri_flags >> RTU_TRI_SBT_IDX_SHIFT) & RTU_TRI_SBT_IDX_MASK);
        // the flat walk classifies a procedural record by its flag word; the BVH
        // walk yields IS candidates from procedural leaves instead
        wire [RTU_CB_TYPE_BITS-1:0] cls_cbtype =
            (FLAT && ((word_q.tri_flags & RTU_TRI_FLAG_PROC) != 0))
                ? RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC)
                : RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_ANYHIT);
        wire tri_pass = trihit_q
                      && !skip_tris
                      && (inst_culldis || !(eff_back  && cull_back))
                      && (inst_culldis || !(!eff_back && cull_front))
                      && !cls_cull;
        // the reported geometry word: the leaf's index plus the hit's facing
        wire [31:0] tri_geom = (word_q.geom_r & `VX_RT_HIT_GEOMETRY_MASK)
                             | (eff_back ? `VX_RT_HIT_BACK_FACING : 32'd0);

        // A procedural leaf resolves its opacity the way a triangle does, from the
        // leaf's flag word. Its box still comes back as an intersection candidate
        // (the shader decides the hit), carrying the opacity that decides whether
        // any-hit runs; SKIP_AABBS and the opacity culls drop the whole leaf.
        wire skip_aabbs  = (rflags & 32'(`VX_RT_FLAG_SKIP_AABBS)) != 0;
        wire proc_opaque = ray_opaque   ? 1'b1
                         : ray_noopaque ? 1'b0
                         : inst_fopq    ? 1'b1
                         : inst_fnopq   ? 1'b0
                         : ((leaf_flags & RTU_TRI_FLAG_OPAQUE) != 0);
        wire proc_cull   = skip_aabbs
                        || (proc_opaque && cull_opaque) || (!proc_opaque && cull_noopq);

        // BLAS traversal runs the object-space ray
        wire [2:0][31:0] walk_ro    = word_q.in_blas ? word_q.obj_o     : ray_q.origin;
        wire [2:0][31:0] walk_rd    = word_q.in_blas ? word_q.obj_d     : ray_q.dir;
        wire [2:0][31:0] walk_inv_d = word_q.in_blas ? word_q.obj_inv_d : word_q.inv_d;

        // A node's box-test rounding scale (prune_bound): over the axes with a real
        // reciprocal (not the zero-direction FLT_MAX), the largest
        // max(E(origin), E(ro)) + E(inv), E the biased exponent. Its children are
        // quantized against this origin, and origin - ro rounds by under
        // 2^(box_s - 275) of t once scaled by inv.
        wire [8:0] node_box_s;
        if (!FLAT) begin : g_node_box_s
            // max(E(origin), E(ro)) + E(inv) = max(E(origin) + E(inv), E(ro) + E(inv)),
            // so the ray side's three sums are taken at s1 from the word and ray
            // rows (walk_* of the next EXEC), and EXEC only adds the node's origin
            // exponents and takes the largest of six in one compare level.
            lane_ray_t       s1_ray;
            assign s1_ray = lane_ray_t'(ray_rdata);
            `UNUSED_VAR (s1_ray)   // only its origin is read here
            wire [2:0][31:0] s1_ro    = cs_word.in_blas ? cs_word.obj_o     : s1_ray.origin;
            wire [2:0][31:0] s1_inv_d = cs_word.in_blas ? cs_word.obj_inv_d : cs_word.inv_d;
            wire [2:0]       s1_real;
            wire [2:0][8:0]  s1_sr;
            for (genvar a = 0; a < 3; ++a) begin : g_s1_ax
                // over the axes with a real reciprocal (not the zero-direction FLT_MAX)
                assign s1_real[a] = (s1_inv_d[a][30:0] != 31'h7f7fffff);
                assign s1_sr[a]   = s1_real[a] ? (9'(s1_ro[a][30:23]) + 9'(s1_inv_d[a][30:23])) : 9'd0;
            end
            reg  [2:0][8:0] sr_q;
            reg  [2:0]      real_q;
            reg  [2:0][7:0] einv_q;
            always_ff @(posedge clk) begin
                if (s1_valid) begin
                    sr_q     <= s1_sr;
                    real_q   <= s1_real;
                    for (int a = 0; a < 3; ++a) begin
                        einv_q[a] <= s1_inv_d[a][30:23];
                    end
                end
            end
            // the largest of six: v[k] is picked when it is above every earlier one
            // and at least every later one (exactly one pick)
            wire [5:0][8:0] v;
            for (genvar a = 0; a < 3; ++a) begin : g_ax
                assign v[a]   = sr_q[a];
                assign v[a+3] = real_q[a] ? (9'(node.origin[a][30:23]) + 9'(einv_q[a])) : 9'd0;
            end
            wire [5:0] pick;
            for (genvar k = 0; k < 6; ++k) begin : g_pick
                wire [5:0] wins;
                for (genvar j = 0; j < 6; ++j) begin : g_cmp
                    if (j < k) begin : g_lt
                        assign wins[j] = (v[k] > v[j]);
                    end else if (j > k) begin : g_gt
                        assign wins[j] = (v[k] >= v[j]);
                    end else begin : g_eq
                        assign wins[j] = 1'b1;
                    end
                end
                assign pick[k] = & wins;
            end
            reg [8:0] box_s_mx;
            always @(*) begin
                box_s_mx = '0;
                for (int k = 0; k < 6; ++k) begin
                    box_s_mx = box_s_mx | ({9{pick[k]}} & v[k]);
                end
            end
            assign node_box_s = box_s_mx;
        `ifdef SIMULATION
            // the direct form, on EXEC's walk_*
            wire [2:0][8:0] ref_s;
            for (genvar a = 0; a < 3; ++a) begin : g_ref
                wire [7:0] eo = node.origin[a][30:23];
                wire [7:0] er = walk_ro[a][30:23];
                wire [8:0] so = 9'(eo) + 9'(walk_inv_d[a][30:23]);
                wire [8:0] sr = 9'(er) + 9'(walk_inv_d[a][30:23]);
                assign ref_s[a] = (walk_inv_d[a][30:0] != 31'h7f7fffff) ? ((eo > er) ? so : sr) : 9'd0;
            end
            wire [8:0] ref01 = (ref_s[0] > ref_s[1]) ? ref_s[0] : ref_s[1];
            wire [8:0] ref_box_s = (ref01 > ref_s[2]) ? ref01 : ref_s[2];
            `RUNTIME_ASSERT(~x_valid || (node_box_s == ref_box_s),
                ("%t: rtu node_box_s %0d != %0d", $time, node_box_s, ref_box_s))
        `endif
        end else begin : g_no_node_box_s
            assign node_box_s = '0;
        end

        // ── reciprocal datapath: pipelined, one axis per issue ────────────
        wire [1:0]  recip_axis;
        wire [31:0] recip_din = recip_obj ? (recip_xf ? xfd_q[recip_axis] : word_q.obj_d[recip_axis])
                                          : ray_q.dir[recip_axis];
        if (!FLAT) begin : g_recip_pe
            wire [1:0]  recip_axis_out;
            wire [31:0] recip_result;
            // DIET: a pass issues axis 0 and the trail the other two on the next
            // two cycles; a pass that needs the reciprocal meanwhile runs again
            wire               trail_v;
            wire [1:0]         trail_axis;
            wire [LCTX_W-1:0]  trail_tag;
            wire [31:0]        trail_din;
            if (DIET) begin : g_trail
                reg [1:0]          trail_n;   // axes left: 2 = axis 1 next
                reg [LCTX_W-1:0]   trail_tag_r;
                reg [1:0][31:0]    trail_d;   // axes 1 and 2
                always_ff @(posedge clk) begin
                    if (reset) begin
                        trail_n <= '0;
                    end else if (recip_issue) begin
                        trail_n <= 2'd2;
                    end else if (trail_n != 2'd0) begin
                        trail_n <= trail_n - 2'd1;
                    end
                    if (recip_issue) begin
                        trail_tag_r <= sel_lq;
                        trail_d     <= recip_obj ? (recip_xf ? xfd_q[2:1] : word_q.obj_d[2:1]) : ray_q.dir[2:1];
                    end
                end
                assign trail_v    = (trail_n != 2'd0);
                assign trail_axis = (trail_n == 2'd2) ? 2'd1 : 2'd2;
                assign trail_tag  = trail_tag_r;
                assign trail_din  = trail_d[trail_n == 2'd1];
                `RUNTIME_ASSERT(~(recip_issue && trail_v), ("%t: rtu reciprocal issued over a trailing axis", $time))
                `RUNTIME_ASSERT(~recip_issue || (recip_axis == 2'd0), ("%t: rtu diet reciprocal issue not at axis 0", $time))
            end else begin : g_no_trail
                assign trail_v    = 1'b0;
                assign trail_axis = '0;
                assign trail_tag  = '0;
                assign trail_din  = '0;
            end
            assign recip_busy = trail_v;
            VX_rtu_recip recip (
                .clk    (clk),
                .reset  (reset),
                .enable (1'b1),
                .x      (trail_v ? trail_din : recip_din),
                .result (recip_result)
            );
            VX_shift_register #(
                .DATAW  (1 + LCTX_W + 2 + 1),
                .RESETW (1),
                .DEPTH  (`VX_FP_RCP_LATENCY)
            ) recip_tags (
                .clk      (clk),
                .reset    (reset),
                .enable   (1'b1),
                .data_in  (trail_v ? {1'b1, trail_tag, trail_axis, trail_axis == 2'd2}
                                   : {recip_issue, sel_lq, recip_axis, (recip_axis == 2'd2) && !DIET}),
                .data_out ({recip_valid_out, recip_tag_out, recip_axis_out, recip_last_out})
            );
            VX_dp_ram #(
                .DATAW    (96),
                .SIZE     (LCTX),
                .WRENW    (3),
                .LUTRAM   (CTX_LUTRAM),
                .OUT_REG  (1),
                .RDW_MODE ("W")
            ) recipres_ram (
                .clk   (clk),
                .reset (reset),
                .read  (g1_valid),
                .write (recip_valid_out),
                .wren  (3'(1) << recip_axis_out),
                .waddr (recip_tag_out),
                .wdata ({3{recip_result}}),
                .raddr (g1_lidx),
                .rdata (recip_rdata)
            );
        end else begin : g_no_recip_pe
            assign recip_valid_out = 1'b0;
            assign recip_last_out  = 1'b0;
            assign recip_tag_out   = '0;
            assign recip_busy      = 1'b0;
            assign recip_rdata     = '0;
            `UNUSED_VAR ({recip_issue, recip_obj, recip_xf, recip_din, recip_q})
        end

        // The lane's commit queue: the commit engine takes whole records from
        // the lanes' queues in turn.
        wire     cf_push, cf_pop, cf_empty, cf_full;
        commit_t cf_din;
        wire [$bits(commit_t)-1:0] cf_dout_w;
        assign cf_pop  = fe_cf_pop[b];
        VX_fifo_queue #(
            .DATAW  ($bits(commit_t)),
            .DEPTH  (`VX_RT_COMMIT_QUEUE_DEPTH),
            .LUTRAM (1)
        ) commit_fifo (
            .clk      (clk),
            .reset    (reset),
            .push     (cf_push),
            .pop      (cf_pop),
            .data_in  ($bits(commit_t)'(cf_din)),
            .data_out (cf_dout_w),
            .empty    (cf_empty),
            `UNUSED_PIN (alm_empty),
            .full     (cf_full),
            `UNUSED_PIN (alm_full),
            `UNUSED_PIN (size)
        );

        // ═══════════════════════ EXEC: the context FSM ════════════════════
        // Effective word (word_eff), formed at ALIGN: a context's ray row, restore
        // and resume seed do not change while it is in the pipeline.
        ctx_state_t word_x;
        assign word_x = wordx_q;
        `RUNTIME_ASSERT(~x_valid || (wordx_q == word_eff(fresh_q, rewalk_q, word_q, ray_q.t_max,
                                                           restored_q[sel_tl_q], seed_v_q[sel_tl_q], seed_t_q[sel_tl_q])),
            ("%t: rtu effective word formed at align out of step with exec", $time))

        // Candidate order: ascending (t, key), key = {instance id, record offset}.
        // A candidate is staged only above the floor and ahead of the staged one.
        wire [31:0] cand_ki = word_q.in_blas ? word_q.inst_id : 32'd0;
        wire yld_sel = yld_q[sel_tl_q];
        `RUNTIME_ASSERT(~x_valid || (sel_tl_1h_q == (NUM_TL'(1) << sel_tl_q)),
            ("%t: rtu lane decode out of step with the selected lane", $time))

        // EXEC outcome (combinational): word_a and wake_a before the shared
        // ports' grants, word_n and wake_self after
        ctx_state_t word_a, word_n;
        reg         wake_a, wake_self;
        reg         exec_done;
        reg         exec_hit_set;
        reg         exec_yld_set;
        reg         exec_yld_clr;
        reg [RTU_CB_TYPE_BITS-1:0] exec_cbtype;
        reg         exec_objv;
        reg         box_feed_r, box_raw_r, tri_feed_r, xform_feed_r;
        reg         recip_issue_r, recip_obj_r, recip_xf_r;
        reg         coll_alloc_r;
        reg         coll_free_r;
        reg         coll_park_r;   // no collector entry: wait for one (pool)
        reg         cf_push_r;
        commit_t    cf_din_r;
        reg         sp_inc, sp_dec;
        reg         sp_clr;
        reg         stk_wr_r;
        reg [STK_W-1:0]    stk_wdata_r;
        reg                stk_wtop_r;
        reg         path_wr_r;
        reg [LVLW-1:0]  path_wlvl_r;
        reg [PATHW-1:0] path_wdata_r;
        // FUSE: the pass hands its node (or raw box) to a feed lane; it runs the
        // dispatch or instance step of the line it takes. Every pass that
        // fetches issues its request (rq: at fz_addr_q under FUSE, else rq_slot
        // lines past the structure), parking on it once granted (rq_wait) or
        // retrying its fetch state
        reg         feed_push_r;
        reg         disp, inst_step;
        reg         pop_now;   // the pass pops the stack (CS_POP, or DIET folds it in)
        reg         rq_fzp;    // its fetch goes to the popped row's address (g_fz)
        wire        pop_fz = !DIET || (word_x.cstate == CS_POP);
        reg         rq, rq_fz;
        reg [4:0]   rq_wait;
        reg [LB-1:0] rq_slot;
        wire          mem_issue = rq;
        wire [LB-1:0] mem_fslot = rq_slot;
        wire          mem_fz    = rq_fz;

        // The fetch is taken if the port is ready (one lane), or if the lane's
        // request buffer is free (two lanes, g_ports). The grant block after
        // the FSM reads it, so no FSM output feeds back into it.
        wire mem_grant = fe_mem_grant[b];

        wire [RTU_CHILD_BITS-1:0] last_child = node.n_children - RTU_CHILD_BITS'(1);

        // overflow restart: the rank a restarted walk takes at the level below
        // the current node (the dropped child's own at its level), the instance a
        // TLAS leaf resumes at, and the popped stack entry's level and rank
        wire [RTU_CHILD_BITS-1:0] follow_rank = follow_rank_q;
    `ifdef SIMULATION
        wire [RTU_CHILD_BITS-1:0] follow_rank_x =
            ((word_x.lvl + LVLW'(1)) == word_x.trl_lvl) ? word_x.trl_rank
                                                        : RTU_CHILD_BITS'(pathv_q);
    `endif
        wire [31:0] inst_start = word_x.follow ? 32'(pathv_q) : 32'd0;
        wire [LVLW-1:0]           stk_top_lvl  = stacktop_q[STK_W-1 -: LVLW];
        wire [RTU_CHILD_BITS-1:0] stk_top_rank = stacktop_q[32 +: RTU_CHILD_BITS];
        // FUSE: the top stack row, and the child a collection's pass descends into
        wire [RTU_CHILD_BITS-1:0]  row_first, row_last;
        wire [ROW_OFFS-1:0][30:0]  row_offs;
        wire [ROW_OFFS-1:0][30:0]  coll_sibs;
        wire [30:0]                row_pop_off;   // the row's nearest child left
        wire [RTU_CHILD_BITS-1:0]  fz_dsc = word_x.follow ? follow_rank : RTU_CHILD_BITS'(0);
        if (FUSE) begin : g_row
            assign {row_first, row_last, row_offs} = stacktop_q[STK_W-LVLW-1:0];
            assign row_pop_off = row_offs[IDXW'(row_first - RTU_CHILD_BITS'(1))];
            assign coll_sibs = coll_off_q[NODE_W-1:1];
        end else begin : g_no_row
            assign row_first = '0;
            assign row_last  = '0;
            assign row_offs  = '0;
            assign coll_sibs = '0;
            assign row_pop_off = '0;
            `UNUSED_VAR (fz_dsc)
        end

        always @(*) begin
            word_a        = word_x;
            wake_a     = 1'b0;
            exec_done     = 1'b0;
            exec_hit_set  = 1'b0;
            exec_yld_set  = 1'b0;
            exec_yld_clr  = 1'b0;
            exec_cbtype   = '0;
            exec_objv     = 1'b0;
            box_feed_r    = 1'b0;
            box_raw_r     = 1'b0;
            tri_feed_r    = 1'b0;
            xform_feed_r  = 1'b0;
            recip_issue_r = 1'b0;
            recip_obj_r   = 1'b0;
            recip_xf_r    = 1'b0;
            coll_alloc_r  = 1'b0;
            coll_free_r   = 1'b0;
            coll_park_r   = 1'b0;
            cf_push_r     = 1'b0;
            cf_din_r      = '0;
            sp_inc        = 1'b0;
            sp_dec        = 1'b0;
            sp_clr        = 1'b0;
            stk_wr_r      = 1'b0;
            stk_wdata_r   = '0;
            stk_wtop_r    = 1'b0;
            feed_push_r   = 1'b0;
            disp          = (word_x.cstate == CS_DISPATCH);
            inst_step     = 1'b0;
            pop_now       = 1'b0;
            rq            = 1'b0;
            rq_fz         = 1'b0;
            rq_fzp        = 1'b0;
            rq_wait       = CS_RSP0;
            rq_slot       = '0;
            path_wr_r     = 1'b0;
            path_wlvl_r   = '0;
            path_wdata_r  = '0;

            cf_din_r.tl = sel_tl_q;

            case (word_x.cstate)
            CS_SETUP: begin
                if (DIET) begin
                    // all three axes: this pass's and the trail's next two
                    if (recip_busy) begin
                        wake_a = 1'b1;
                    end else begin
                        recip_issue_r = 1'b1;
                        word_a.cstate = CS_SETUP_WT;
                    end
                end else begin
                    recip_issue_r = 1'b1;
                    if (word_x.setup_axis == 2'd2) begin
                        word_a.cstate = CS_SETUP_WT;
                    end else begin
                        word_a.setup_axis = word_x.setup_axis + 2'd1;
                        wake_a = 1'b1;
                    end
                end
            end
            CS_SETUP_WT: begin
                word_a.inv_d  = recip_q;
                word_a.cstate = CS_HDR_REQ;
                wake_a     = 1'b1;
                // FUSE: the scene header's request leaves with this pass (the
                // word still points at the scene base); refused, it retries
                // from CS_HDR_REQ
                rq      = FUSE;
                rq_wait = CS_HDR_WAIT;
            end
            CS_HDR_REQ: begin
                rq      = 1'b1;
                rq_wait = CS_HDR_WAIT;
            end
            CS_HDR_WAIT: begin
                if (FLAT) begin
                    // flat (TLAS) scene: header word0 = instance count
                    if (hdr_count == 32'd0) begin
                        word_a.cstate = CS_DONE;
                        exec_done     = 1'b1;
                    end else begin
                        word_a.inst_cnt  = hdr_count;
                        word_a.inst_idx  = '0;
                        word_a.inst_base = 32'(RTU_SCENE_HDR_BYTES);
                        word_a.cur_off   = 32'(RTU_SCENE_HDR_BYTES);
                        word_a.cstate    = CS_INST_REQ;
                        wake_a        = 1'b1;
                    end
                end else begin
                    word_a.cur_off  = f_aligned[RTU_SCENE_OFF_ROOT*8 +: 32];
                    word_a.root_off = f_aligned[RTU_SCENE_OFF_ROOT*8 +: 32];
                    word_a.cstate   = CS_REQ0;
                    wake_a       = 1'b1;
                end
            end
            CS_REQ0: begin
                rq      = 1'b1;
                rq_wait = CS_RSP0;
            end
            CS_RSP0: begin
                if (node_kind == RTU_KIND_INTERNAL) begin
                    word_a.f_total = node_lines;
                    if (node_lines == LB'(1)) begin
                        word_a.cstate = CS_DISPATCH;
                        disp          = FUSE;
                    end else begin
                        word_a.f_idx  = LB'(1);
                        word_a.cstate = CS_REQN;
                        rq            = FUSE;
                        rq_wait       = CS_RSPN;
                        rq_slot       = LB'(1);
                    end
                    wake_a = 1'b1;
                end else if ((node_kind == RTU_KIND_LEAF_TRI)
                          || (node_kind == RTU_KIND_LEAF_PROC)
                          || (node_kind == RTU_KIND_LEAF_INST)) begin
                    word_a.f_total = leaf_lines;
                    if (leaf_lines == LB'(1)) begin
                        word_a.cstate = CS_DISPATCH;
                        disp          = FUSE;
                    end else begin
                        word_a.f_idx  = LB'(1);
                        word_a.cstate = CS_REQN;
                        rq            = FUSE;
                        rq_wait       = CS_RSPN;
                        rq_slot       = LB'(1);
                    end
                    wake_a = 1'b1;
                end else begin
                    word_a.cstate = CS_POP;
                    pop_now       = DIET;
                    wake_a     = 1'b1;
                end
            end
            CS_REQN: begin
                rq      = 1'b1;
                rq_wait = CS_RSPN;
                rq_slot = word_x.f_idx;
            end
            CS_RSPN: begin
                if ((word_x.f_idx + LB'(1)) == word_x.f_total) begin
                    word_a.cstate = CS_DISPATCH;
                    disp          = FUSE;
                end else begin
                    word_a.f_idx  = word_x.f_idx + LB'(1);
                    word_a.cstate = CS_REQN;
                    rq            = FUSE;
                    rq_wait       = CS_RSPN;
                    rq_slot       = word_x.f_idx + LB'(1);
                end
                wake_a = 1'b1;
            end
            CS_FEED: begin
                box_feed_r = 1'b1;
                if (word_x.feed_idx == last_child) begin
                    word_a.cstate = CS_WAIT;
                end else begin
                    word_a.feed_idx = word_x.feed_idx + RTU_CHILD_BITS'(1);
                    wake_a = 1'b1;
                end
            end
            CS_WAIT: begin
                // woken by the collector: this node's ordering is complete. The
                // walk descends into the nearest child, or, restarting, into the
                // child its path names; nearer children were visited before.
                if (word_x.follow && (coll_cnt_q <= follow_rank)) begin
                    // that child (and every farther one) is culled by now
                    word_a.follow = 1'b0;
                    coll_free_r   = 1'b1;
                    word_a.cstate = CS_POP;
                    pop_now       = DIET;
                end else if (FUSE && (coll_cnt_q == RTU_CHILD_BITS'(0))) begin
                    coll_free_r   = 1'b1;
                    word_a.cstate = CS_POP;
                    pop_now       = DIET;
                end else if (FUSE) begin
                    // the farther hit children go on the stack as one row; a row
                    // that does not fit is dropped, its nearest child first in
                    // rank order
                    if (coll_cnt_q > (fz_dsc + RTU_CHILD_BITS'(1))) begin
                        if (sp_q != RTU_STACK_BITS'(RTU_STACK_DEPTH)) begin
                            stk_wr_r    = 1'b1;
                            stk_wdata_r = STK_W'({word_x.lvl + LVLW'(1), fz_dsc + RTU_CHILD_BITS'(1),
                                                  coll_cnt_q - RTU_CHILD_BITS'(1), coll_sibs});
                            sp_inc      = 1'b1;
                        end else begin
                            word_a.ovf     = 1'b1;
                            word_a.nd_lvl  = word_x.lvl + LVLW'(1);
                            word_a.nd_rank = fz_dsc + RTU_CHILD_BITS'(1);
                        end
                    end
                    word_a.cur_off = 32'(coll_off_q[fz_dsc[IDXW-1:0]]);
                    word_a.lvl     = word_x.lvl + LVLW'(1);
                    path_wr_r      = 1'b1;
                    path_wlvl_r    = word_x.lvl + LVLW'(1);
                    path_wdata_r   = PATHW'(fz_dsc);
                    if (word_x.follow && at_trl_q) begin
                        word_a.follow = 1'b0;   // at the dropped child: walk on normally
                    end
                    coll_free_r    = 1'b1;
                    word_a.cstate  = CS_REQ0;
                    rq             = 1'b1;
                    rq_fz          = 1'b1;
                end else begin
                    word_a.dsc      = word_x.follow ? follow_rank : RTU_CHILD_BITS'(0);
                    word_a.push_ptr = (coll_cnt_q == RTU_CHILD_BITS'(0))
                                    ? RTU_CHILD_BITS'(0)
                                    : (coll_cnt_q - RTU_CHILD_BITS'(1));
                    word_a.cstate   = CS_PUSH;
                end
                wake_a = 1'b1;
            end
            CS_PUSH: begin
                if (word_x.push_ptr != word_x.dsc) begin
                    if (sp_q != RTU_STACK_BITS'(RTU_STACK_DEPTH)) begin
                        stk_wr_r    = 1'b1;
                        stk_wdata_r = STK_W'({word_x.lvl + LVLW'(1), word_x.push_ptr,
                                              coll_ordoff[word_x.coll_id][word_x.push_ptr[IDXW-1:0]]
                                              & RTU_CHILD_OFF_MASK});
                        sp_inc      = 1'b1;
                    end else begin
                        // dropped: pushes run farthest first, so the last one
                        // dropped is the nearest
                        word_a.ovf     = 1'b1;
                        word_a.nd_lvl  = word_x.lvl + LVLW'(1);
                        word_a.nd_rank = word_x.push_ptr;
                    end
                    word_a.push_ptr = word_x.push_ptr - RTU_CHILD_BITS'(1);
                    wake_a = 1'b1;
                end else if (coll_cnt_q != RTU_CHILD_BITS'(0)) begin
                    word_a.cur_off = coll_ordoff[word_x.coll_id][word_x.dsc[IDXW-1:0]]
                                   & RTU_CHILD_OFF_MASK;
                    word_a.lvl     = word_x.lvl + LVLW'(1);
                    path_wr_r      = 1'b1;
                    path_wlvl_r    = word_x.lvl + LVLW'(1);
                    path_wdata_r   = PATHW'(word_x.dsc);
                    if (word_x.follow && at_trl_q) begin
                        word_a.follow = 1'b0;   // at the dropped child: walk on normally
                    end
                    coll_free_r    = 1'b1;
                    word_a.cstate  = CS_REQ0;
                    wake_a      = 1'b1;
                end else begin
                    coll_free_r   = 1'b1;
                    word_a.cstate = CS_POP;
                    wake_a     = 1'b1;
                end
            end
            CS_PROC_WAIT: begin
                // woken by the collector: the raw AABB result landed
                // a box entered at the committed distance (or a zero-length
                // interval inside it) is still a candidate: its shader may report
                // a hit there. A parked context is never fresh or re-walking, so
                // its committed t is the stored one, as the PEs see it.
                if (coll_hit_q
                 && t0_le_best_q
                 && t0_above_q
                 && (!yld_sel || t0_before_q)) begin
                    cf_din_r.kind = CK_YLDP;
                    cf_din_r.t    = coll_t0_q;
                    cf_din_r.prim = word_x.prim_base;
                    cf_din_r.inst = word_x.in_blas ? word_x.inst_id   : 32'd0;
                    cf_din_r.cust = word_x.in_blas ? word_x.inst_cust : 32'd0;
                    cf_din_r.geom = word_x.geom_r;
                    cf_din_r.sbt  = word_x.proc_sbt;
                    cf_din_r.objv = word_x.in_blas;
                    cf_din_r.obj  = {word_x.obj_d, word_x.obj_o};
                    cf_din_r.ko   = word_x.cur_off;
                    if (!cf_full) begin
                        cf_push_r     = 1'b1;
                        exec_yld_set  = 1'b1;
                        exec_cbtype   = RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC);
                        exec_objv     = word_x.in_blas;
                        word_a.yld_t  = coll_t0_q;
                        word_a.yld_ki = cand_ki;
                        word_a.yld_ko = word_x.cur_off;
                        coll_free_r   = 1'b1;
                        word_a.cstate = CS_POP;
                        pop_now       = DIET;
                    end
                    wake_a = 1'b1;   // retries while the commit queue is full
                end else begin
                    coll_free_r   = 1'b1;
                    word_a.cstate = CS_POP;
                    pop_now       = DIET;
                    wake_a     = 1'b1;
                end
            end
            CS_LTRI_REQ0: begin
                // a retry sizes the record again
                word_a.f_total = tri_rec_lines;
                rq             = 1'b1;
                rq_wait        = CS_LTRI_RSP0;
            end
            CS_LTRI_RSP0: begin
                // a fused fetch skipped CS_LTRI_REQ0, which sizes the record
                if ((FUSE ? tri_rec_lines : word_x.f_total) == LB'(1)) begin
                    tri_feed_r       = 1'b1;   // vertices fed straight off the image
                    word_a.tri_flags = ltri_flags;
                    word_a.cstate    = CS_TRI_WAIT;
                end else begin
                    if (FUSE) begin
                        word_a.f_total = tri_rec_lines;
                    end
                    word_a.f_idx  = LB'(1);
                    word_a.cstate = CS_LTRI_REQN;
                    wake_a     = 1'b1;
                    rq            = FUSE;
                    rq_wait       = CS_LTRI_RSPN;
                    rq_slot       = LB'(1);
                end
            end
            CS_LTRI_REQN: begin
                rq      = 1'b1;
                rq_wait = CS_LTRI_RSPN;
                rq_slot = word_x.f_idx;
            end
            CS_LTRI_RSPN: begin
                if ((word_x.f_idx + LB'(1)) == word_x.f_total) begin
                    tri_feed_r       = 1'b1;
                    word_a.tri_flags = ltri_flags;
                    word_a.cstate    = CS_TRI_WAIT;
                end else begin
                    word_a.f_idx  = word_x.f_idx + LB'(1);
                    word_a.cstate = CS_LTRI_REQN;
                    wake_a     = 1'b1;
                    rq            = FUSE;
                    rq_wait       = CS_LTRI_RSPN;
                    rq_slot       = word_x.f_idx + LB'(1);
                end
            end
            CS_TRI_WAIT: begin
                // woken by the tri PE result (held in its result RAM, so a retry
                // on a full commit queue re-reads the same result)
                if (tri_pass && tri_opaque) begin
                    cf_din_r.kind = CK_HIT;
                    cf_din_r.t    = trit_q;
                    cf_din_r.u    = triu_q;
                    cf_din_r.v    = triv_q;
                    cf_din_r.prim = word_x.prim_base + word_x.tri_i;
                    cf_din_r.inst = word_x.in_blas ? word_x.inst_id   : 32'd0;
                    cf_din_r.cust = word_x.in_blas ? word_x.inst_cust : 32'd0;
                    cf_din_r.geom = tri_geom;
                    if (cf_full) begin
                        wake_a = 1'b1;
                    end else begin
                        cf_push_r     = 1'b1;
                        exec_hit_set  = 1'b1;
                        word_a.best_t  = trit_q;
                        // a closer opaque hit occludes a farther candidate
                        if (yld_sel && tri_occl_q) begin
                            exec_yld_clr = 1'b1;
                        end
                        if (term_first) begin
                            word_a.cstate = CS_DONE;
                            exec_done     = 1'b1;
                        end else if (tri_more_q) begin
                            word_a.tri_i   = tri_i_inc_q;
                            word_a.cur_off = tri_off_inc_q;
                            word_a.cstate  = CS_LTRI_REQ0;
                            wake_a      = 1'b1;
                            rq             = FUSE;
                            rq_wait        = CS_LTRI_RSP0;
                            rq_fz          = 1'b1;
                        end else begin
                            word_a.cstate = CS_POP;
                            pop_now       = DIET;
                            wake_a     = 1'b1;
                        end
                    end
                end else if (tri_pass
                          && tri_above_q
                          && (!yld_sel || tri_before_q)) begin
                    cf_din_r.kind = CK_YLDA;
                    cf_din_r.t    = trit_q;
                    cf_din_r.u    = triu_q;
                    cf_din_r.v    = triv_q;
                    cf_din_r.prim = word_x.prim_base + word_x.tri_i;
                    cf_din_r.inst = word_x.in_blas ? word_x.inst_id   : 32'd0;
                    cf_din_r.cust = word_x.in_blas ? word_x.inst_cust : 32'd0;
                    cf_din_r.geom = tri_geom;
                    cf_din_r.sbt  = cls_sbt;
                    cf_din_r.objv = word_x.in_blas;
                    cf_din_r.obj  = {word_x.obj_d, word_x.obj_o};
                    cf_din_r.ko   = word_x.cur_off;
                    if (cf_full) begin
                        wake_a = 1'b1;
                    end else begin
                        cf_push_r    = 1'b1;
                        exec_yld_set = 1'b1;
                        exec_cbtype  = cls_cbtype;
                        exec_objv    = word_x.in_blas;
                        word_a.yld_t  = trit_q;
                        word_a.yld_ki = cand_ki;
                        word_a.yld_ko = word_x.cur_off;
                        if (tri_more_q) begin
                            word_a.tri_i   = tri_i_inc_q;
                            word_a.cur_off = tri_off_inc_q;
                            word_a.cstate  = CS_LTRI_REQ0;
                            rq             = FUSE;
                            rq_wait        = CS_LTRI_RSP0;
                            rq_fz          = 1'b1;
                        end else begin
                            word_a.cstate = CS_POP;
                            pop_now       = DIET;
                        end
                        wake_a = 1'b1;
                    end
                end else begin
                    if (tri_more_q) begin
                        word_a.tri_i   = tri_i_inc_q;
                        word_a.cur_off = tri_off_inc_q;
                        word_a.cstate  = CS_LTRI_REQ0;
                        rq             = FUSE;
                        rq_wait        = CS_LTRI_RSP0;
                        rq_fz          = 1'b1;
                    end else begin
                        word_a.cstate = CS_POP;
                        pop_now       = DIET;
                    end
                    wake_a = 1'b1;
                end
            end
            CS_POP: begin
                if (DIET) begin
                    pop_now = 1'b1;   // the pop runs after the case (see pop_now)
                end else begin
                    if (FLAT) begin
                        if (word_x.in_blas) begin
                            word_a.cstate = CS_INST_NEXT;
                            wake_a     = 1'b1;
                        end else begin
                            word_a.cstate = CS_DONE;
                            exec_done     = 1'b1;
                        end
                    end else if (word_x.ovf) begin
                        // every node before the dropped child has been visited: start
                        // over from the root along its rank path
                        word_a.ovf      = 1'b0;
                        word_a.follow   = 1'b1;
                        word_a.trl_lvl  = word_x.nd_lvl;
                        word_a.trl_rank = word_x.nd_rank;
                        word_a.in_blas  = 1'b0;
                        word_a.lvl      = '0;
                        word_a.cur_off  = word_x.root_off;
                        sp_clr          = 1'b1;
                        word_a.cstate   = CS_REQ0;
                        wake_a       = 1'b1;
                        rq              = FUSE;
                        rq_fz           = 1'b1;
                    end else if (word_x.in_blas && (sp_q == word_x.blas_floor)) begin
                        word_a.follow = 1'b0;
                        word_a.cstate = CS_INST_NEXT;
                        wake_a     = 1'b1;
                    end else if (sp_q == '0) begin
                        word_a.cstate = CS_DONE;
                        exec_done     = 1'b1;
                    end else begin
                        word_a.follow  = 1'b0;   // popped off a restart's path
                        word_a.lvl     = stk_top_lvl;
                        path_wr_r      = 1'b1;
                        path_wlvl_r    = stk_top_lvl;
                        if (FUSE) begin
                            // the row's nearest child left; the row goes with its last
                            word_a.cur_off = 32'(row_pop_off);
                            path_wdata_r   = PATHW'(row_first);
                            if (row_first == row_last) begin
                                sp_dec = 1'b1;
                            end else begin
                                stk_wr_r    = 1'b1;
                                stk_wtop_r  = 1'b1;
                                stk_wdata_r = STK_W'({stk_top_lvl, row_first + RTU_CHILD_BITS'(1), row_last, row_offs});
                            end
                        end else begin
                            word_a.cur_off = stacktop_q[31:0];
                            path_wdata_r   = PATHW'(stk_top_rank);
                            sp_dec         = 1'b1;
                        end
                        word_a.cstate  = CS_REQ0;
                        wake_a      = 1'b1;
                        rq             = FUSE;
                        rq_fz          = 1'b1;
                    end
                end
            end
            CS_INST_REQ: begin
                // a retry sizes the record again
                word_a.f_total = inst_lines;
                rq             = 1'b1;
                rq_wait        = CS_INST_RSP0;
            end
            CS_INST_RSP0: begin
                // a fused fetch skipped CS_INST_REQ, which sizes the record
                if ((FUSE ? inst_lines : word_x.f_total) == LB'(1)) begin
                    word_a.cstate = CS_INST_RSPN;
                    inst_step     = FUSE;
                end else begin
                    if (FUSE) begin
                        word_a.f_total = inst_lines;
                    end
                    word_a.f_idx  = LB'(1);
                    word_a.cstate = CS_INST_REQN;
                    rq            = FUSE;
                    rq_wait       = CS_INST_RSPN;
                    rq_slot       = LB'(1);
                end
                wake_a = 1'b1;
            end
            CS_INST_REQN: begin
                rq      = 1'b1;
                rq_wait = CS_INST_RSPN;
                rq_slot = word_x.f_idx;
            end
            CS_INST_RSPN: begin
                if ((word_x.f_total != LB'(1))
                 && ((word_x.f_idx + LB'(1)) != word_x.f_total)) begin
                    word_a.f_idx  = word_x.f_idx + LB'(1);
                    word_a.cstate = CS_INST_REQN;
                    wake_a     = 1'b1;
                    rq            = FUSE;
                    rq_wait       = CS_INST_RSPN;
                    rq_slot       = word_x.f_idx + LB'(1);
                end else begin
                    inst_step = 1'b1;
                end
            end
            CS_XFORM_WT: begin
                // woken by the xform result: the object ray landed
                word_a.obj_o = xfo_q;
                word_a.obj_d = xfd_q;
                if (FLAT) begin
                    // the flat scan runs no box tests: no object reciprocal
                    word_a.in_blas = 1'b1;
                    word_a.cur_off = 32'(word_x.blas_base);
                    word_a.cstate  = CS_BHDR_REQ;
                end else if (DIET && !recip_busy) begin
                    // the object ray's reciprocal leaves with the pass that takes it
                    word_a.setup_axis = 2'd0;
                    recip_issue_r     = 1'b1;
                    recip_obj_r       = 1'b1;
                    recip_xf_r        = 1'b1;
                    word_a.cstate     = CS_OBJ_SETUP_WT;
                end else begin
                    word_a.setup_axis = 2'd0;
                    word_a.cstate     = CS_OBJ_SETUP;
                end
                wake_a = !(DIET && !FLAT && !recip_busy);
            end
            CS_OBJ_SETUP: begin
                if (DIET) begin
                    if (recip_busy) begin
                        wake_a = 1'b1;
                    end else begin
                        recip_issue_r = 1'b1;
                        recip_obj_r   = 1'b1;
                        word_a.cstate = CS_OBJ_SETUP_WT;
                    end
                end else begin
                    recip_issue_r = 1'b1;
                    recip_obj_r   = 1'b1;
                    if (word_x.setup_axis == 2'd2) begin
                        word_a.cstate = CS_OBJ_SETUP_WT;
                    end else begin
                        word_a.setup_axis = word_x.setup_axis + 2'd1;
                        wake_a = 1'b1;
                    end
                end
            end
            CS_OBJ_SETUP_WT: begin
                word_a.obj_inv_d = recip_q;
                word_a.in_blas   = 1'b1;
                word_a.cur_off   = 32'(RTU_BLAS_ROOT_OFF);
                // the BLAS root sits at the instance level, ranked by its index
                word_a.lvl       = word_x.ilvl;
                path_wr_r        = 1'b1;
                path_wlvl_r      = word_x.ilvl;
                path_wdata_r     = PATHW'(word_x.inst_idx);
                word_a.cstate    = CS_REQ0;
                wake_a        = 1'b1;
                rq               = FUSE;
                rq_fz            = 1'b1;
            end
            CS_INST_NEXT: begin
                // every instance is scanned: a candidate staged in one instance
                // does not hide a nearer one in a later instance. A restart's
                // path ends at the instance it resumed.
                word_a.in_blas = 1'b0;
                word_a.follow  = 1'b0;
                if (inst_last_q) begin
                    if (FLAT) begin
                        word_a.cstate = CS_DONE;
                        exec_done     = 1'b1;
                    end else begin
                        word_a.cstate = CS_POP;
                        pop_now       = DIET;
                        wake_a     = 1'b1;
                    end
                end else begin
                    word_a.inst_idx = inst_idx_inc_q;
                    word_a.cur_off  = inst_next_off_q;
                    word_a.cstate   = CS_INST_REQ;
                    wake_a       = 1'b1;
                    rq              = FUSE;
                    rq_wait         = CS_INST_RSP0;
                    rq_fz           = 1'b1;
                end
            end
            CS_BHDR_REQ: begin
                rq      = 1'b1;
                rq_wait = CS_BHDR_WAIT;
            end
            CS_BHDR_WAIT: begin
                // flat TLAS: BLAS header word0 = triangle count (object space)
                if (hdr_count == 32'd0 || skip_tris) begin
                    word_a.cstate = CS_INST_NEXT;
                end else begin
                    word_a.tri_n     = hdr_count;
                    word_a.tri_i     = '0;
                    word_a.prim_base = '0;
                    word_a.geom_r    = '0;
                    word_a.cur_off   = scene_off_q;
                    word_a.cstate    = CS_LTRI_REQ0;
                end
                wake_a = 1'b1;
            end
            default:;   // CS_DONE
            endcase

            // the dispatch of a fetched node or leaf: CS_DISPATCH, or under FUSE
            // the pass that takes its last line
            if (disp) begin
                wake_a = 1'b0;
                if (node_kind == RTU_KIND_INTERNAL && node.n_children != '0) begin
                    word_a.box_s = node_box_s;
                    if (FUSE) begin
                        // the node goes to a feed lane with its collector entry;
                        // a full lane retries, and with no entry free the pool
                        // waits for one (g_coll_park)
                        word_a.cstate = CS_DISPATCH;
                        if (coll_alloc_ok) begin
                            coll_alloc_r   = 1'b1;
                            feed_push_r    = 1'b1;
                            word_a.coll_id = coll_alloc_idx;
                            word_a.cstate  = CS_WAIT;
                        end
                        wake_a   = ~coll_alloc_ok && coll_any_free;
                        coll_park_r = ~coll_any_free;
                    end else begin
                        if (coll_alloc_ok) begin
                            coll_alloc_r    = 1'b1;
                            word_a.coll_id  = coll_alloc_idx;
                            word_a.feed_idx = '0;
                            word_a.cstate   = CS_FEED;
                        end
                        // retries while no collector entry is free
                        wake_a   = 1'b1;
                    end
                end else if (node_kind == RTU_KIND_LEAF_TRI) begin
                    word_a.prim_base = leaf_prim;
                    word_a.geom_r    = leaf_geom;
                    word_a.tri_n     = 32'(leaf_count);
                    word_a.tri_i     = '0;
                    if (leaf_count == 8'd0) begin
                        word_a.cstate = CS_POP;
                        pop_now       = DIET;
                    end else begin
                        word_a.cur_off = leaf_off_q;
                        word_a.cstate  = CS_LTRI_REQ0;
                        rq             = FUSE;
                        rq_wait        = CS_LTRI_RSP0;
                        rq_fz          = 1'b1;
                    end
                    wake_a = 1'b1;
                end else if (node_kind == RTU_KIND_LEAF_PROC && proc_cull) begin
                    word_a.cstate = CS_POP;
                    pop_now       = DIET;
                    wake_a     = 1'b1;
                end else if (node_kind == RTU_KIND_LEAF_PROC) begin
                    word_a.cstate = CS_DISPATCH;
                    if (coll_alloc_ok) begin
                        coll_alloc_r     = 1'b1;
                        box_raw_r        = 1'b1;   // the raw AABB is fed this pass
                        feed_push_r      = FUSE;   // ... or handed to a feed lane
                        word_a.coll_id   = coll_alloc_idx;
                        word_a.prim_base = leaf_prim;
                        word_a.geom_r    = (leaf_geom & `VX_RT_HIT_GEOMETRY_MASK)
                                         | (proc_opaque ? `VX_RT_HIT_OPAQUE : 32'd0);
                        word_a.proc_sbt  = RTU_CB_SBT_BITS'((leaf_flags >> RTU_TRI_SBT_IDX_SHIFT)
                                                            & RTU_TRI_SBT_IDX_MASK);
                        word_a.cstate    = CS_PROC_WAIT;
                    end else begin
                        wake_a   = coll_any_free || (FUSE == 0);
                        coll_park_r = ~coll_any_free && (FUSE != 0);
                    end
                end else if (node_kind == RTU_KIND_LEAF_INST && leaf_count != 8'd0) begin
                    // a restart following its path resumes at the recorded instance
                    word_a.inst_cnt   = {24'd0, leaf_count};
                    word_a.inst_idx   = inst_start;
                    word_a.inst_base  = leaf_off_q;
                    word_a.blas_floor = sp_q;
                    word_a.ilvl       = word_x.lvl + LVLW'(1);
                    word_a.cur_off    = inst_off_q;
                    word_a.cstate     = CS_INST_REQ;
                    wake_a         = 1'b1;
                    rq                = FUSE;
                    rq_wait           = CS_INST_RSP0;
                    rq_fz             = 1'b1;
                end else begin
                    word_a.cstate = CS_POP;
                    pop_now       = DIET;
                    wake_a     = 1'b1;
                end
            end

            // an instance record in full: cull it or transform the ray into it
            if (inst_step) begin
                if (inst_culled) begin
                    word_a.cstate = CS_INST_NEXT;
                    wake_a     = 1'b1;
                end else begin
                    xform_feed_r      = 1'b1;   // record fields fed straight off the image
                    word_a.blas_base  = inst_blas_base;
                    word_a.inst_id    = FLAT ? word_x.inst_idx : inst_id_w;
                    word_a.inst_cust  = inst_custom;
                    word_a.inst_flags = inst_fl_w;
                    word_a.cstate     = CS_XFORM_WT;
                    wake_a         = 1'b0;
                end
            end

            // DIET's pop: a CS_POP pass, or the pass that ends a leaf or finds
            // no child to descend into (DIET implies FUSE and a BVH scene). A
            // CS_POP pass fetches at the address ALIGN formed for it
            // (fz_addr_q), a folded pop at the popped row's (fzp_addr_q).
            // Without DIET the CS_POP arm keeps the pop, as before the knob.
            if (DIET && pop_now) begin
                if (word_x.ovf) begin
                    // every node before the dropped child has been visited: start
                    // over from the root along its rank path
                    word_a.ovf      = 1'b0;
                    word_a.follow   = 1'b1;
                    word_a.trl_lvl  = word_x.nd_lvl;
                    word_a.trl_rank = word_x.nd_rank;
                    word_a.in_blas  = 1'b0;
                    word_a.lvl      = '0;
                    word_a.cur_off  = word_x.root_off;
                    sp_clr          = 1'b1;
                    word_a.cstate   = CS_REQ0;
                    wake_a          = 1'b1;
                    rq              = 1'b1;
                    rq_fz           = pop_fz;
                    rq_fzp          = ~pop_fz;
                end else if (word_x.in_blas && (word_x.cstate != CS_INST_NEXT)
                          && (sp_q == word_x.blas_floor)) begin
                    // not on the CS_INST_NEXT pass that leaves the last
                    // instance: it has cleared in_blas, and its pop takes the
                    // TLAS row in this same pass (tested on the incoming word,
                    // off the registered state rather than the case's output)
                    word_a.follow = 1'b0;
                    word_a.cstate = CS_INST_NEXT;
                    wake_a        = 1'b1;
                end else if (sp_q == '0) begin
                    word_a.cstate = CS_DONE;
                    exec_done     = 1'b1;
                    wake_a        = 1'b0;
                end else begin
                    // the row's nearest child left; the row goes with its last
                    word_a.follow  = 1'b0;   // popped off a restart's path
                    word_a.lvl     = stk_top_lvl;
                    word_a.cur_off = 32'(row_pop_off);
                    path_wr_r      = 1'b1;
                    path_wlvl_r    = stk_top_lvl;
                    path_wdata_r   = PATHW'(row_first);
                    if (row_first == row_last) begin
                        sp_dec = 1'b1;
                    end else begin
                        stk_wr_r    = 1'b1;
                        stk_wtop_r  = 1'b1;
                        stk_wdata_r = STK_W'({stk_top_lvl, row_first + RTU_CHILD_BITS'(1), row_last, row_offs});
                    end
                    word_a.cstate  = CS_REQ0;
                    wake_a         = 1'b1;
                    rq             = 1'b1;
                    rq_fz          = pop_fz;
                    rq_fzp         = ~pop_fz;
                end
            end
        end

        // The shared ports' grants. A pass that loses the triangle or transform
        // PE to the other lane runs again: it has done nothing else. A pass that
        // fetches issues its request now and parks on the response once it is
        // taken; refused (the port busy, or the lane's request buffer full) it
        // takes its request state and retries from there.
        wire tri_lost = tri_feed_r && ~fe_tri_gnt[b];
        wire xf_lost  = xform_feed_r && ~fe_xf_gnt[b];
        always @(*) begin
            word_n    = word_a;
            wake_self = wake_a;
            if (tri_lost || xf_lost) begin
                word_n.cstate = word_x.cstate;
                wake_self     = 1'b1;
            end
            if (rq) begin
                if (mem_grant) begin
                    word_n.cstate = rq_wait;
                end
                wake_self = ~mem_grant;
            end
        end
        `RUNTIME_ASSERT(~(x_valid && rq && (tri_feed_r || xform_feed_r)),
            ("%t: rtu pass both feeds a shared PE and leaves for a fetch", $time))
        `RUNTIME_ASSERT(~x_valid || ((tri_i_inc_q    == word_x.tri_i + 32'd1)
                                  && (tri_off_inc_q  == word_x.cur_off + 32'(RTU_TRI_STRIDE))
                                  && (leaf_off_q     == word_x.cur_off + 32'(RTU_LEAF_HDR_BYTES))
                                  && (inst_off_q     == word_x.cur_off + 32'(RTU_LEAF_HDR_BYTES)
                                                        + (inst_start * 32'(RTU_INST_STRIDE)))
                                  && (scene_off_q    == word_x.cur_off + 32'(RTU_SCENE_HDR_BYTES))
                                  && (inst_idx_inc_q == word_x.inst_idx + 32'd1)
                                  && (at_trl_q       == ((word_x.lvl + LVLW'(1)) == word_x.trl_lvl))
                                  && (follow_rank    == follow_rank_x)),
            ("%t: rtu s1 sums out of step with the word", $time))

        // EXEC-driven strobes (qualified by stage validity)
        wire box_feed, box_feed_raw;
        wire feed_push;   // FUSE: EXEC hands a job to the lane's feed lanes
        wire tri_feed, xform_feed;
        assign box_feed      = x_valid && box_feed_r;
        assign box_feed_raw  = x_valid && box_raw_r;
        assign feed_push     = x_valid && feed_push_r;
        assign tri_feed      = x_valid && tri_feed_r;
        assign xform_feed    = x_valid && xform_feed_r;
        assign recip_issue   = x_valid && recip_issue_r;
        assign recip_obj     = recip_obj_r;
        assign recip_xf      = recip_xf_r;
        assign recip_axis    = word_x.setup_axis;
        assign cf_push       = x_valid && cf_push_r;
        assign cf_din        = cf_din_r;
        // EXEC writes its context's word; a restored context's word goes in when
        // its lane's EXEC has nothing to write (ctx_load_ready)
        ctx_state_t ctx_load_word;
        always @(*) begin
            ctx_load_word        = '0;
            ctx_load_word.yld_t  = ctx_load_yld_t;
            ctx_load_word.yld_ki = ctx_load_yld_ki;
            ctx_load_word.yld_ko = ctx_load_yld_ko;
        end
        wire ctx_load_bank   = ctx_load_valid && ctx_in_bank(ctx_load_ctx, b);
        assign cs_wr         = x_valid || ctx_load_bank;
        assign cs_wdata      = x_valid ? word_n : ctx_load_word;
        assign cs_waddr      = x_valid ? sel_lq : ctx_local(ctx_load_ctx);
        assign stk_wr        = x_valid && stk_wr_r;
        assign stk_wdata     = stk_wdata_r;
        assign stk_wtop      = stk_wtop_r;
        assign path_wr       = x_valid && path_wr_r;
        `RUNTIME_ASSERT(~(x_valid && path_wr_r && (path_wlvl_r == '0)
                       && ((word_x.cstate == CS_PUSH) || (word_x.cstate == CS_WAIT))),
            ("%t: rtu walk deeper than %0d levels", $time, (1 << LVLW) - 1))
        // box_tmax_q is sampled off the stored word, which a fresh or re-walk pass
        // replaces with its template
        `RUNTIME_ASSERT(~(x_valid && (box_feed_r || box_raw_r) && (fresh_q || rewalk_q)),
            ("%t: rtu box fed on a walk's first pass", $time))
        assign path_wlvl     = path_wlvl_r;
        assign path_wdata    = path_wdata_r;

        // the lane's fetch; the memory port takes one lane's a cycle (g_ports)
        wire mem_req_v = x_valid && mem_issue;
        // structaddr_q + (mem_fslot << RTU_LINE_SEL_BITS), with the slot (decided
        // late by the state) added into its own few bits only; the bits above take
        // that carry by a select of themselves or their increment, both ready early.
        localparam FS_LO = RTU_LINE_SEL_BITS + LB;
        wire [LB:0]          fs_sum = {1'b0, structaddr_q[RTU_LINE_SEL_BITS +: LB]} + (LB+1)'(mem_fslot);
        wire [ADDRW-FS_LO-1:0] fs_hi  = structaddr_q[ADDRW-1:FS_LO];
        wire [ADDRW-FS_LO-1:0] fs_hi1 = fs_hi + (ADDRW-FS_LO)'(1);
        wire [ADDRW-1:0] fs_addr = {(fs_sum[LB] ? fs_hi1 : fs_hi), fs_sum[LB-1:0], structaddr_q[RTU_LINE_SEL_BITS-1:0]};
        // a fused fetch goes to the address ALIGN formed for it (g_fz)
        wire [ADDRW-1:0] mem_addr_l = (DIET && rq_fzp) ? fzp_addr_q
                                    : (FUSE && mem_fz) ? fz_addr_q : fs_addr;
    `ifdef SIMULATION
        // ... which is where the next word points: its base and its offset
        reg [ADDRW-1:0] scene_dbg_q;
        always_ff @(posedge clk) begin
            if (s1_valid) begin
                scene_dbg_q <= cfg_scene;
            end
        end
        `RUNTIME_ASSERT(~(FUSE && x_valid && mem_issue && mem_fz)
                     || (fz_addr_q == ((word_n.in_blas ? word_n.blas_base : scene_dbg_q) + ADDRW'(word_n.cur_off))),
            ("%t: rtu fused fetch address out of step with the word (state %0d)", $time, word_x.cstate))
        `RUNTIME_ASSERT(~(DIET && x_valid && mem_issue && rq_fzp)
                     || (fzp_addr_q == ((word_n.in_blas ? word_n.blas_base : scene_dbg_q) + ADDRW'(word_n.cur_off))),
            ("%t: rtu folded pop's fetch address out of step with the word (state %0d)", $time, word_x.cstate))
        // a triangle leaf is never on a restart's path (see fz_cst)
        `RUNTIME_ASSERT(~(FUSE && x_valid && disp && (node_kind == RTU_KIND_LEAF_TRI) && word_x.follow),
            ("%t: rtu triangle leaf dispatched while following a restart path", $time))
    `endif
        `RUNTIME_ASSERT((FUSE && mem_fz) || (DIET && rq_fzp) || (mem_addr_l == (structaddr_q + (ADDRW'(mem_fslot) << RTU_LINE_SEL_BITS))),
            ("%t: *** %s: split request address disagrees with the sum", $time, INSTANCE_ID))

        reg                 wake_self_r;
        reg [CTX_TAG_W-1:0] wake_self_ctx_r;
        always_ff @(posedge clk) begin
            if (reset) begin
                wake_self_r <= 1'b0;
            end else begin
                wake_self_r     <= x_valid && wake_self;
                wake_self_ctx_r <= sel_q;
            end
        end

        // Collector waiters, with the pool. A DISPATCH that finds every collector
        // entry taken parks its context instead of re-arming its wake: with many
        // walks resident the retries would take most SELECT turns, and the owners
        // of the entries, which need turns to feed and free them, would starve.
        // While an entry is free, one parked context a cycle is woken, round-robin,
        // to retry; one that loses the entry again parks again. A lane's contexts
        // wait for an entry of its own collector half.
        // Hold (V-FP-1): a parked context waits for a collector entry. Its
        // releaser is an entry owner's collection pass (WAIT, PUSH, PROC_WAIT),
        // which already holds its entry and never waits on a parked context.
        // Stressed by rtbench incoherent 1K at 128 contexts over 16 entries.
        wire                 cw_wake;
        wire [CTX_TAG_W-1:0] cw_wake_ctx;
        if (FUSE) begin : g_coll_park
            reg [LCTX-1:0]      cw_q;
            reg                 cw_free_r;
            reg                 cw_wake_r;
            reg [LCTX_W-1:0]    cw_wake_ctx_r;
            wire [LCTX_W-1:0]   cw_pick;
            wire [LCTX-1:0]     cw_pick_1h;
            wire                cw_pick_vld;
            // the bank's contexts given back this cycle
            wire [LCTX-1:0]     rel_l;
            for (genvar j = 0; j < LCTX; ++j) begin : g_rel_l
                assign rel_l[j] = ctx_rel[j * FE_W + b];
            end
            VX_rr_arbiter #(
                .NUM_REQS (LCTX),
                .OR_TREE  (1)
            ) cw_arbiter (
                .clk          (clk),
                .reset        (reset),
                .requests     (cw_q & {LCTX{cw_free_r}}),
                .grant_index  (cw_pick),
                .grant_onehot (cw_pick_1h),
                .grant_valid  (cw_pick_vld),
                .grant_ready  (1'b1)
            );
            wire [LCTX-1:0] park_1h = (x_valid && coll_park_r) ? (LCTX'(1) << sel_lq) : LCTX'(0);
            always_ff @(posedge clk) begin
                if (reset) begin
                    cw_q      <= '0;
                    cw_free_r <= 1'b0;
                    cw_wake_r <= 1'b0;
                end else begin
                    cw_q      <= (cw_q & ~cw_pick_1h & ~rel_l) | park_1h;
                    cw_free_r <= ~(& coll_busy[b * CB +: CB]);
                    cw_wake_r <= cw_pick_vld;
                end
                cw_wake_ctx_r <= cw_pick;
            end
            assign cw_wake     = cw_wake_r;
            assign cw_wake_ctx = ctx_global(cw_wake_ctx_r, b);
            `RUNTIME_ASSERT((park_1h & cw_q) == '0,
                ("%t: *** %s: context %0d parked twice on the collector", $time, INSTANCE_ID, sel_q))
        end else begin : g_coll_park
            // no parks: a flat scene has no collections, and without the pool
            // a context waits for an entry by retrying
            assign cw_wake     = 1'b0;
            assign cw_wake_ctx = '0;
            `UNUSED_VAR ({coll_park_r, ctx_rel})
        end

        // per-context stack pointer and path level, written on each EXEC outcome
        wire sp_rst = fresh_q || rewalk_q || sp_clr;
        assign sp_wr     = ~reset && x_valid && (sp_rst || sp_inc || sp_dec);
        assign sp_wdata  = sp_rst ? '0 : (sp_inc ? (sp_q + RTU_STACK_BITS'(1)) : (sp_q - RTU_STACK_BITS'(1)));
        assign lvl_wr    = ~reset && x_valid;
        assign lvl_wdata = word_n.lvl;

        VX_dp_ram #(
            .DATAW  (RTU_STACK_BITS),
            .SIZE   (LCTX),
            .LUTRAM (1)
        ) sp_s1_ram (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (sp_wr),
            .wren  (1'b1),
            .waddr (sel_lq),
            .wdata (sp_wdata),
            .raddr (s1_lsel),
            .rdata (sp_s1_rdata)
        );

        // ── box PEs (BVH only): the lane's own ────────────────────────────
        // Under FUSE each front-end lane has a feed lane and a box PE of its
        // own, which writes the lane's bank of the collector.
        wire [IDXW-1:0] feed_ci = word_q.feed_idx[IDXW-1:0];
        if (FUSE) begin : g_box_fuse
            wire [COLL_IDW-1:0]  f_coll;
            wire [31:0]          f_child_off;
            wire                 f_raw;
            wire [2:0][31:0]     f_origin, f_raw_min, f_raw_max, f_ro, f_inv_d;
            wire [2:0][7:0]      f_exp, f_qmin, f_qmax;
            wire [31:0]          f_t_min, f_t_max;
            VX_rtu_box_feed #(
                .DEPTH    (4),
                .COLL_IDW (COLL_IDW),
                .NODE_W   (NODE_W)
            ) box_feed_lane (
                .clk            (clk),
                .reset          (reset),
                .push           (feed_push),
                .push_coll      (coll_alloc_idx),
                .push_last      (box_feed_raw ? RTU_CHILD_BITS'(0) : (node.n_children - RTU_CHILD_BITS'(1))),
                .push_raw       (box_feed_raw),
                .push_node      (node),
                .push_raw_min   (leaf_v0),
                .push_raw_max   (leaf_v1),
                .push_ro        (walk_ro),
                .push_inv_d     (walk_inv_d),
                .push_t_min     (ray_q.t_min),
            `ifdef VX_DBG_RTU_NO_PRUNE
                .push_pb_raw    (1'b1),
            `elsif VX_DBG_RTU_NO_PRUNE_RTL
                .push_pb_raw    (1'b1),
            `else
                .push_pb_raw    (box_feed_raw),
            `endif
                .push_yld_t     (wordx_q.yld_t),
                .push_best_t    (wordx_q.best_t),
                .push_box_s     (node_box_s),
                .full           (feed_full[b]),
                .feed_valid     (box_valid_in[b]),
                .feed_coll      (f_coll),
                .feed_child_off (f_child_off),
                .feed_raw       (f_raw),
                .feed_origin    (f_origin),
                .feed_exp       (f_exp),
                .feed_qmin      (f_qmin),
                .feed_qmax      (f_qmax),
                .feed_raw_min   (f_raw_min),
                .feed_raw_max   (f_raw_max),
                .feed_ro        (f_ro),
                .feed_inv_d     (f_inv_d),
                .feed_t_min     (f_t_min),
                .feed_t_max     (f_t_max)
            );
            VX_rtu_box_pe #(
                .TAG_WIDTH (COLL_IDW + 32)
            ) box_pe (
                .clk         (clk),
                .reset       (reset),
                .enable      (1'b1),
                .valid_in    (box_valid_in[b]),
                .tag_in      ({f_coll, f_child_off}),
                .origin      (f_origin),
                .exp         (f_exp),
                .qmin        (f_qmin),
                .qmax        (f_qmax),
                .raw         (f_raw),
                .raw_min     (f_raw_min),
                .raw_max     (f_raw_max),
                .ro          (f_ro),
                .inv_d       (f_inv_d),
                .t_min       (f_t_min),
                .t_max       (f_t_max),
                .valid_out   (box_valid_out[b]),
                .tag_out     (box_tag_out[b]),
                .tag_out_pre (box_tag_pre[b]),
                .hit         (box_hit[b]),
                .t_near      (box_t_near[b]),
                .t_near_pre  (box_t_near_pre[b])
            );
            `RUNTIME_ASSERT(~box_valid_in[b] || (32'(f_coll) / BANK == b),
                ("%t: rtu box feed lane %0d serves another lane's collector bank", $time, b))
            `UNUSED_VAR ({box_feed, feed_ci, box_tmax_q})
        end else if (!FLAT) begin : g_box_pe
            assign box_valid_in[0] = box_feed || box_feed_raw;
            VX_rtu_box_pe #(
                .TAG_WIDTH (COLL_IDW + 32)
            ) box_pe (
                .clk       (clk),
                .reset     (reset),
                .enable    (1'b1),
                .valid_in  (box_feed || box_feed_raw),
                .tag_in    ({box_feed_raw ? coll_alloc_idx : word_q.coll_id,
                             box_feed_raw ? 32'd0 : node.child_off[feed_ci]}),
                .origin    (node.origin),
                .exp       (node.exp),
                .qmin      (node.qmin[feed_ci]),
                .qmax      (node.qmax[feed_ci]),
                .raw       (box_feed_raw),
                .raw_min   (leaf_v0),
                .raw_max   (leaf_v1),
                .ro        (walk_ro),
                .inv_d     (walk_inv_d),
                .t_min     (ray_q.t_min),
                .t_max     (box_tmax_q),
                .valid_out (box_valid_out[0]),
                .tag_out   (box_tag_out[0]),
                .tag_out_pre (box_tag_pre[0]),
                .hit       (box_hit[0]),
                .t_near    (box_t_near[0]),
                .t_near_pre (box_t_near_pre[0])
            );
            assign feed_full[0] = 1'b0;
            `UNUSED_VAR ({feed_push, box_valid_in})
        end else begin : g_no_box_pe
            assign box_valid_in[0]   = '0;
            assign box_valid_out[0]  = '0;
            assign box_hit[0]        = '0;
            assign box_t_near[0]     = '0;
            assign box_t_near_pre[0] = '0;
            assign box_tag_out[0]    = '0;
            assign box_tag_pre[0]    = '0;
            assign feed_full[0]      = '0;
            `UNUSED_VAR ({box_feed, box_feed_raw, feed_push, feed_ci, walk_inv_d, box_tmax_q, box_valid_in})
            `UNUSED_VAR ({leaf_v0, leaf_v1, leaf_geom, leaf_prim, leaf_flags, leaf_count})
            `UNUSED_VAR ({node, node_kind, node_lines, leaf_lines, stacktop_q, pathv_q})
        end

        // ── the lane's ports ──────────────────────────────────────────────
        assign fe_g1_onehot[b]      = g1_onehot;
        assign fe_g1_idx[b]         = g1_idx;
        assign fe_s1_valid[b]       = s1_valid;
        assign fe_x_valid[b]        = x_valid;
        assign fe_sel_q[b]          = sel_q;
        assign fe_sel_tl_1h[b]      = sel_tl_1h_q;
        assign fe_x_proc[b]         = x_valid && (wordx_q.cstate == CS_PROC_WAIT);
        assign fe_rewalk[b]         = rewalk_q;
        assign fe_exec_done[b]      = exec_done;
        assign fe_hit_set[b]        = exec_hit_set;
        assign fe_yld_set[b]        = exec_yld_set;
        assign fe_yld_clr[b]        = exec_yld_clr;
        assign fe_cbtype[b]         = exec_cbtype;
        assign fe_objv[b]           = exec_objv;
        // the walk ends without a candidate left to answer for (g_ctx_map)
        assign fe_exec_rel[b]       = x_valid && exec_done && ~(exec_yld_set || (yld_sel && ~exec_yld_clr));
        assign fe_wake_self[b]      = wake_self_r;
        assign fe_wake_self_ctx[b]  = wake_self_ctx_r;
        assign fe_coll_wake[b]      = cw_wake;
        assign fe_coll_wake_ctx[b]  = cw_wake_ctx;
        assign fe_recip_wake[b]     = recip_valid_out && recip_last_out;
        assign fe_recip_wake_ctx[b] = ctx_global(recip_tag_out, b);
        assign fe_coll_alloc[b]     = x_valid && coll_alloc_r;
        assign fe_coll_raw[b]       = box_raw_r;
        assign fe_coll_last[b]      = box_raw_r ? RTU_CHILD_BITS'(0) : last_child;
        assign fe_coll_free[b]      = x_valid && coll_free_r;
        assign fe_coll_id[b]        = word_x.coll_id;
        assign fe_mem_req[b]        = mem_req_v;
        assign fe_mem_addr[b]       = mem_addr_l;
        assign fe_mem_fslot[b]      = mem_fslot;
        assign fe_tri_want[b]       = tri_feed;
        assign fe_tri_cand[b]       = x_valid && tri_cand_q;
        `RUNTIME_ASSERT(~(x_valid && tri_feed_r && ~tri_cand_q),
            ("%t: rtu tri PE fed by a pass not marked at align", $time))
        // the interval shrinks to the committed hit: only a strictly nearer
        // hit is reported, so on equal t the first one found stays
        assign fe_tri_in[b]         = {sel_q, walk_ro, walk_rd, ltri_v0, ltri_v1, ltri_v2,
                                       ray_q.t_min, word_q.best_t};
        assign fe_xf_want[b]        = xform_feed;
        assign fe_xf_cand[b]        = x_valid && xf_cand_q;
        `RUNTIME_ASSERT(~(x_valid && xform_feed_r && ~xf_cand_q),
            ("%t: rtu xform PE fed by a pass not marked at align", $time))
        assign fe_xf_in[b]          = {sel_q, inst_xform_w, ray_q.origin, ray_q.dir};
        assign fe_cf_empty[b]       = cf_empty;
        assign fe_cf_dout[b]        = cf_dout_w;
        `UNUSED_VAR ({f_aligned, s1_fresh, ray_q})

    `ifdef DBG_TRACE_RTU
        always_ff @(posedge clk) begin
            if (x_valid && (word_x.cstate == CS_DISPATCH)) begin
                `TRACE(2, ("%t: %s rtu-node: ctx=%0d, addr=0x%0h, kind=%0d\n",
                    $time, INSTANCE_ID, sel_q, structaddr_q, node_kind))
            end
            if (mem_req_v && mem_grant) begin
                `TRACE(2, ("%t: %s rtu-mem req: ctx=%0d, addr=0x%0h\n",
                    $time, INSTANCE_ID, sel_q, mem_addr_l))
            end
        end
    `endif
    end

    // Per PE, its results' collector rows (in its bank) and their updates.
    wire [NPE-1:0][COLL_IDW-1:0] box_coll;
    wire [NPE-1:0][31:0]         box_childoff;
    reg  [NPE-1:0][BANK-1:0]     box_coll_hot;
    wire [NPE-1:0]               coll_pushable;
    wire [NPE-1:0][NODE_W-1:0]   ins_t_le;
    for (genvar p = 0; p < NPE; ++p) begin : g_coll_port
        localparam [COLL_IDW-1:0] BASE = COLL_IDW'(p * BANK);
        assign box_coll[p]     = box_tag_out[p][COLL_IDW+32-1 : 32];
        assign box_childoff[p] = box_tag_out[p][31:0];

        // Row decode for the collector write, registered off the early tag.
        wire [COLL_IDW-1:0] box_coll_pre = box_tag_pre[p][COLL_IDW+32-1 : 32];
        always @(posedge clk) begin
            if (reset) begin
                box_coll_hot[p] <= '0;
            end else begin
                box_coll_hot[p] <= BANK'(1) << box_coll_pre[BANK_W-1:0];
            end
        end

        // The child offset's zero test is taken a cycle ahead off the early tag
        // (box_tag_out is box_tag_pre one stage later), so the result's hit alone
        // gates the collector write enables.
        reg box_off_nz;
        always @(posedge clk) begin
            box_off_nz <= (box_tag_pre[p][31:0] != 32'd0);
        end
        assign coll_pushable[p] = box_hit[p] && box_off_nz;

        // Insertion t-compares, taken a cycle ahead off the PE's early row and
        // t_near: each entry of that row, and the result landing now, against the
        // next result's t. If the result landing now inserts into the same row, the
        // registered select picks the compare of the entry each slot shifts to.
        if (RTU_BVH_WIDTH != 0) begin : g_ins_pre
            reg [NODE_W-1:0] pre_le_q;
            reg              new_le_q;
            reg [NODE_W-1:0] take_new_q;
            reg [NODE_W-1:0] take_prev_q;

            for (genvar oc = 0; oc < NODE_W; ++oc) begin : g_le_sel
                localparam PREV = (oc != 0) ? (oc - 1) : 0;
                assign ins_t_le[p][oc] = take_new_q[oc]  ? new_le_q
                                       : take_prev_q[oc] ? pre_le_q[PREV]
                                                         : pre_le_q[oc];
            end

            // the PE's results all land in its own bank
            wire [COLL_IDW-1:0]       pre_c      = BASE | COLL_IDW'(box_coll_pre[BANK_W-1:0]);
            wire [NODE_W-1:0][31:0]   pre_ordt   = coll_ordt[pre_c];
            wire [RTU_CHILD_BITS-1:0] pre_ordcnt = coll_ordcnt[pre_c];
            wire pre_fwd  = box_valid_out[p] && (box_coll[p] == box_coll_pre);
            wire pre_proc = coll_proc[pre_c];
            wire fwd_proc = pre_fwd && pre_proc;
            wire fwd_ins  = pre_fwd && ~pre_proc && coll_pushable[p];

            // this cycle's insertion into the forwarded row
            wire [NODE_W-1:0] cur_le;
            for (genvar oc = 0; oc < NODE_W; ++oc) begin : g_cur_le
                assign cur_le[oc] = (RTU_CHILD_BITS'(oc) < pre_ordcnt) && ins_t_le[p][oc];
            end

            wire [NODE_W-1:0] pre_le, take_new, take_prev;
            for (genvar oc = 0; oc < NODE_W; ++oc) begin : g_pre_le
                localparam PREV = (oc != 0) ? (oc - 1) : 0;
                wire cur_here  = ~cur_le[oc] && ((oc == 0) || cur_le[PREV]);
                wire cur_shift = (oc != 0) && ~cur_le[PREV];
                assign take_new[oc]  = ((oc == 0) && fwd_proc) || (fwd_ins && cur_here);
                assign take_prev[oc] = fwd_ins && cur_shift;
                assign pre_le[oc]    = (pre_ordt[oc] <= box_t_near_pre[p]);
            end

            always @(posedge clk) begin
                pre_le_q    <= pre_le;
                new_le_q    <= (box_t_near[p] <= box_t_near_pre[p]);
                take_new_q  <= take_new;
                take_prev_q <= take_prev;
            end
        end else begin : g_no_ins_pre
            assign ins_t_le[p] = '0;
            `UNUSED_VAR ({box_t_near_pre[p], box_coll_pre, BASE})
        end
    end

    // ── the shared ports: memory, tri PE, xform PE ────────────────────
    // A port both front-end lanes want in a cycle goes to the lane whose turn
    // it is, and the turn passes to the other.
    // - Memory: each lane has a two-entry request buffer, sent in order ahead
    //   of the passes' fetches. A lane's fetch is taken while the buffer has an
    //   entry free after this cycle's send: sent at once if the buffer is empty
    //   and it wins the port, else queued. A fetch that finds both entries held
    //   is refused and retries from its request state.
    // - PEs: the loser's pass is refused and runs again. A PE's turn goes by
    //   the passes that may feed it, marked at ALIGN, so its input mux selects
    //   on registers, not on EXEC's decode.
    // Hold (V-FP-1): a refused pass re-arms its context's wake; its releaser
    // is the buffered fetch or the winner's pass, neither of which waits on
    // the loser, and the turn passing gives the loser the port's next
    // contested cycle.
    wire                 tri_valid_in, xf_valid_in;
    wire [TRI_INW-1:0]   tri_in;
    wire [XF_INW-1:0]    xf_in;
    if (FE_W > 1) begin : g_ports
        reg mem_pri_q, tri_pri_q, xf_pri_q;   // the lane whose turn it is
        // the request buffers (rb the head, sent first; rb2 behind it), and
        // each lane's request at the port: its head, else its pass's fetch
        reg  [FE_W-1:0]                rb_valid, rb2_valid;
        reg  [FE_W-1:0][ADDRW-1:0]     rb_addr, rb2_addr;
        reg  [FE_W-1:0][CTX_TAG_W-1:0] rb_tag, rb2_tag;
        wire [FE_W-1:0]                rb_in;    // a pass's fetch taken
        wire [FE_W-1:0]                pt_req;
        wire [FE_W-1:0][ADDRW-1:0]     pt_addr;
        wire [FE_W-1:0][CTX_TAG_W-1:0] pt_tag;
        // a buffered fetch goes ahead of a pass's; between two of a kind the
        // turn decides. A lane's buffer that is sent takes the lane's new fetch.
        wire mem_win = (rb_valid[0] != rb_valid[1]) ? rb_valid[1]
                                                    : (pt_req[1] && (~pt_req[0] || mem_pri_q));
        wire [FE_W-1:0] pt_sent;
        for (genvar b = 0; b < FE_W; ++b) begin : g_gnt
            assign pt_req[b]       = rb_valid[b] || fe_mem_req[b];
            assign pt_addr[b]      = rb_valid[b] ? rb_addr[b] : fe_mem_addr[b];
            assign pt_tag[b]       = rb_valid[b] ? rb_tag[b] : fe_sel_q[b];
            assign pt_sent[b]      = mem_req_ready && pt_req[b] && (mem_win == 1'(b));
            assign fe_mem_grant[b] = fe_x_valid[b] && (~rb2_valid[b] || pt_sent[b]);
            assign rb_in[b]        = fe_mem_req[b] && fe_mem_grant[b];
            assign fe_tri_gnt[b]   = ~(fe_tri_cand[1-b] && (tri_pri_q != 1'(b)));
            assign fe_xf_gnt[b]    = ~(fe_xf_cand[1-b] && (xf_pri_q != 1'(b)));
        end
        wire tri_win = fe_tri_cand[1] && (~fe_tri_cand[0] || tri_pri_q);
        wire xf_win  = fe_xf_cand[1] && (~fe_xf_cand[0] || xf_pri_q);
        always_ff @(posedge clk) begin
            if (reset) begin
                rb_valid  <= '0;
                rb2_valid <= '0;
                mem_pri_q <= 1'b0;
                tri_pri_q <= 1'b0;
                xf_pri_q  <= 1'b0;
            end else begin
                for (int b = 0; b < FE_W; ++b) begin
                    // held while not sent, refilled from behind as it is sent;
                    // a taken fetch not sent at once queues behind the held ones
                    if (rb_valid[b]) begin
                        rb_valid[b]  <= ~pt_sent[b] || rb2_valid[b] || rb_in[b];
                        rb2_valid[b] <= rb2_valid[b] ? (~pt_sent[b] || rb_in[b])
                                                     : (~pt_sent[b] && rb_in[b]);
                    end else begin
                        rb_valid[b] <= fe_mem_req[b] && ~pt_sent[b];
                    end
                end
                if ((& pt_req) && (rb_valid[0] == rb_valid[1]) && mem_req_ready) begin
                    mem_pri_q <= ~mem_pri_q;
                end
                if (& fe_tri_cand) begin
                    tri_pri_q <= ~tri_pri_q;
                end
                if (& fe_xf_cand) begin
                    xf_pri_q <= ~xf_pri_q;
                end
            end
        end
        always_ff @(posedge clk) begin
            for (int b = 0; b < FE_W; ++b) begin
                if (~rb_valid[b] || (pt_sent[b] && ~rb2_valid[b])) begin
                    rb_addr[b] <= fe_mem_addr[b];
                    rb_tag[b]  <= fe_sel_q[b];
                end else if (pt_sent[b]) begin
                    rb_addr[b] <= rb2_addr[b];
                    rb_tag[b]  <= rb2_tag[b];
                end
                if (~rb2_valid[b] || pt_sent[b]) begin
                    rb2_addr[b] <= fe_mem_addr[b];
                    rb2_tag[b]  <= fe_sel_q[b];
                end
            end
        end
        `RUNTIME_ASSERT(~(| (rb2_valid & ~rb_valid)), ("%t: rtu request buffer holds a second entry with no head", $time))
        assign mem_req_valid = | pt_req;
        assign mem_req_addr  = pt_addr[mem_win];
        assign mem_req_tag   = pt_tag[mem_win];
        assign tri_valid_in  = | (fe_tri_want & fe_tri_gnt);
        assign tri_in        = fe_tri_in[tri_win];
        assign xf_valid_in   = | (fe_xf_want & fe_xf_gnt);
        assign xf_in         = fe_xf_in[xf_win];
    end else begin : g_ports
        assign fe_mem_grant  = fe_x_valid && mem_req_ready;
        assign fe_tri_gnt    = 1'b1;
        assign fe_xf_gnt     = 1'b1;
        assign mem_req_valid = fe_mem_req[0];
        assign mem_req_addr  = fe_mem_addr[0];
        assign mem_req_tag   = fe_sel_q[0];
        assign tri_valid_in  = fe_tri_want[0];
        assign tri_in        = fe_tri_in[0];
        assign xf_valid_in   = fe_xf_want[0];
        assign xf_in         = fe_xf_in[0];
        `UNUSED_VAR ({fe_tri_cand, fe_xf_cand})
    end
    assign mem_rsp_ready = 1'b1;

`ifdef PERF_ENABLE
    // a box test is counted as it enters its PE
    assign perf_events.box_test = (NPE > 1) ? 2'(box_valid_in[0]) + 2'(box_valid_in[NPE-1]) : 2'(box_valid_in[0]);
    assign perf_events.tri_test = tri_valid_in;
`endif

    // ── tri PE ────────────────────────────────────────────────────────
    wire [CTX_TAG_W-1:0] tri_tag_in;
    wire [2:0][31:0]     tri_ro, tri_rd, tri_v0, tri_v1, tri_v2;
    wire [31:0]          tri_tmin, tri_tmax;
    assign {tri_tag_in, tri_ro, tri_rd, tri_v0, tri_v1, tri_v2, tri_tmin, tri_tmax} = tri_in;
    VX_rtu_tri_pe #(
        .TAG_WIDTH (CTX_TAG_W)
    ) tri_pe (
        .clk         (clk),
        .reset       (reset),
        .enable      (1'b1),
        .valid_in    (tri_valid_in),
        .tag_in      (tri_tag_in),
        .origin      (tri_ro),
        .dir         (tri_rd),
        .v0          (tri_v0),
        .v1          (tri_v1),
        .v2          (tri_v2),
        .t_min       (tri_tmin),
        .t_max       (tri_tmax),
        .valid_out   (tri_valid_out),
        .tag_out     (tri_tag_out),
        .hit         (tri_hit),
        .t           (tri_t),
        .u           (tri_u),
        .v           (tri_v),
        .back_facing (tri_back)
    );

    // ── xform PE: world -> object ray, fed straight off the record ────
    wire [CTX_TAG_W-1:0] xf_tag_in;
    wire [11:0][31:0]    xf_xform;
    wire [2:0][31:0]     xf_ro, xf_rd;
    assign {xf_tag_in, xf_xform, xf_ro, xf_rd} = xf_in;
    VX_rtu_xform #(
        .TAG_WIDTH (CTX_TAG_W)
    ) xform_pe (
        .clk       (clk),
        .reset     (reset),
        .enable    (1'b1),
        .valid_in  (xf_valid_in),
        .tag_in    (xf_tag_in),
        .xform     (xf_xform),
        .ro        (xf_ro),
        .rd        (xf_rd),
        .valid_out (xform_valid_out),
        .tag_out   (xform_tag_out),
        .obj_ro    (xform_obj_o),
        .obj_rd    (xform_obj_d)
    );

    // ═══════════════════════ window store ═════════════════════════════
    localparam WS_ADDRW = SLOT_W + RTU_WS_WORD_BITS;
    localparam ROW_BITS = NUM_LANES * 32;

    wire                 ws_wr, ws_rd;
    wire [WS_ADDRW-1:0]  ws_waddr, ws_raddr;
    wire [NUM_LANES-1:0] ws_wren;
    wire [ROW_BITS-1:0]  ws_wdata, ws_rdata;
    VX_dp_ram #(
        .DATAW    (ROW_BITS),
        .SIZE     (1 << WS_ADDRW),
        .WRENW    (NUM_LANES),
        .OUT_REG  (1),
        .RDW_MODE ("W")
    ) window_store (
        .clk   (clk),
        .reset (reset),
        .read  (ws_rd),
        .write (ws_wr),
        .wren  (ws_wren),
        .waddr (ws_waddr),
        .wdata (ws_wdata),
        .raddr (ws_raddr),
        .rdata (ws_rdata)
    );
    assign win_rd_data = ws_rdata;

    // commit engine sequencing (one row per granted cycle). It takes a whole
    // record from one lane's queue, the lanes taking turns record by record:
    // a lane's records are its own contexts', whose order it keeps.
    reg  [3:0] ce_step;
    wire       ce_src;   // the queue the record comes from (g_ce_src)
    wire       ce_active = ~(& fe_cf_empty);
    commit_t   ce_rec;
    assign ce_rec = commit_t'(fe_cf_dout[ce_src]);
    wire [SLOT_W-1:0]    ce_slot = SLOT_W'(32'(ce_rec.tl) / NUM_LANES);
    wire [NUM_LANES-1:0] ce_lane = NUM_LANES'(1) << (32'(ce_rec.tl) % NUM_LANES);

    reg [RTU_WS_WORD_BITS-1:0] ce_word;
    reg [31:0]                 ce_data;
    reg                        ce_last;
    always @(*) begin
        // per-kind (row, field) walk. Both candidate kinds stage the full
        // attribute record (an IS shader reads gl_InstanceID and
        // gl_InstanceCustomIndexEXT too) plus the SBT row; a committed hit
        // stops after custom. A candidate from inside a BLAS then stages its
        // object-space ray (gl_ObjectRay*): outside one it IS the world ray,
        // which the core already holds, so those candidates skip the rows.
        logic [RTU_WS_WORD_BITS-1:0] base;
        base    = (ce_rec.kind == CK_HIT) ? RTU_WS_WORD_BITS'(RTU_WS_HIT_BASE)
                                           : RTU_WS_WORD_BITS'(RTU_WS_YLD_BASE);
        ce_word = base + RTU_WS_WORD_BITS'(32'(ce_step));
        ce_data = 32'd0;
        ce_last = 1'b0;
        case (ce_step)
            4'd0: ce_data = ce_rec.t;
            4'd1: ce_data = ce_rec.u;
            4'd2: ce_data = ce_rec.v;
            4'd3: ce_data = ce_rec.prim;
            4'd4: ce_data = ce_rec.inst;
            4'd5: ce_data = ce_rec.geom;
            4'd6: begin
                ce_data = ce_rec.cust;
                ce_last = (ce_rec.kind == CK_HIT);
            end
            4'd7: begin
                ce_word = RTU_WS_WORD_BITS'(RTU_WS_YLD_SBT);
                ce_data = 32'(ce_rec.sbt);
            end
            4'd8: begin
                ce_word = RTU_WS_WORD_BITS'(RTU_WS_YLD_KO);
                ce_data = ce_rec.ko;
                ce_last = ~ce_rec.objv;
            end
            default: begin // 9..14: object ray
                ce_word = RTU_WS_WORD_BITS'(RTU_WS_YLD_OBJ) + RTU_WS_WORD_BITS'(32'(ce_step) - 9);
                ce_data = ce_rec.obj[3'(32'(ce_step) - 9)];
                ce_last = (ce_step == 4'd14);
            end
        endcase
    end

    // ═══════════════════════ barrier walker ═══════════════════════════
    // Runs the two whole-slot record operations one row at a time:
    //   FIN — stage CHS (hit->yld row copy) and MISS (zeroed attributes)
    //   RES — commit accepted candidates (yld->hit row copy, attr merge), then
    //         re-walk every lane whose verdict did not end its ray
    localparam [3:0] BW_IDLE  = 4'd0,
                     BW_RD3   = 4'd10, // RES: request the committed-t row
                     BW_CAP3  = 4'd11, // ... compare it with the CONT t
                     BW_KEEP  = 4'd12, // ... and drop out-of-range IS accepts
                     BW_RD    = 4'd1,  // request the source row
                     BW_CAP   = 4'd2,  // capture it
                     BW_RD2   = 4'd3,  // request the CONT-t row (RES field 0)
                     BW_CAP2  = 4'd4,  // capture it
                     BW_WR    = 4'd5,  // write the destination row
                     BW_ZMISS = 4'd6,  // FIN: zero inst/geom/cust for MISS lanes
                     BW_ATTRR = 4'd7,  // RES: request the CONT hitAttribute
                     BW_ATTRC = 4'd8,  // capture it
                     BW_ATTRW = 4'd9;  // merge it into the bound attribute

    reg [3:0]           bw_state;
    reg                 bw_is_res;
    reg                 bw_job_done;
    reg [SLOT_W-1:0]    bw_slot;
    reg [2:0]           bw_field;
    reg [1:0]           bw_zidx;
    reg [NUM_LANES-1:0] bw_copy_mask;   // CHS lanes (FIN) / accepted lanes (RES)
    reg [NUM_LANES-1:0] bw_miss_mask;
    reg [ROW_BITS-1:0]  bw_data;
    reg [ROW_BITS-1:0]  bw_data2;
    reg [NUM_LANES-1:0] bw_farther;     // the CONT t lies beyond the committed hit

    wire bw_idle = (bw_state == BW_IDLE);
    wire ce_idle = & fe_cf_empty;

    // the per-lane flags slot by slot: a slot's lanes are one slot-indexed select
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] chs_en_s = chs_en_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] miss_en_s = miss_en_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] live_s = live_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] yld_s = yld_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] hit_s = hit_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] ans_s = ans_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] tfirst_s = tfirst_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] prs_s = prs_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0][RTU_CB_ACTION_BITS-1:0] act_s = act_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0][RTU_CB_TYPE_BITS-1:0] cbtype_s = cbtype_q;

    // per-slot completion / finalise conditions (combinational on hot bits)
    wire [NUM_TL-1:0] ctx_active = mask_q & ~done_q;
    wire [NUM_SLOTS-1:0] all_done;
    wire [NUM_SLOTS-1:0] yld_any;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_slot_status
        assign all_done[s] = ~(| ctx_active[s*NUM_LANES +: NUM_LANES]);
        assign yld_any[s]  = | yld_q[s*NUM_LANES +: NUM_LANES];
    end

    // CHS / MISS staging masks for the first slot awaiting finalise. The
    // commit queue must have drained: the staged rows it still holds belong
    // to this slot's own candidates. Every slot's masks are formed beside the
    // pick, which selects them one-hot: the pick is not in series with the
    // lane mux and the masks' reduction.
    wire [NUM_SLOTS-1:0] fin_cand = running & all_done & ~finalised & {NUM_SLOTS{ce_idle}};
    wire [NUM_SLOTS-1:0] fin_1h;
    wire [SLOT_W-1:0]    fin_pick;
    wire                 fin_req;
    VX_priority_encoder #(
        .N (NUM_SLOTS)
    ) fin_slot_pe (
        .data_in    (fin_cand),
        .onehot_out (fin_1h),
        .index_out  (fin_pick),
        .valid_out  (fin_req)
    );
    wire [SLOT_W-1:0] fin_slot = fin_pick & {SLOT_W{fin_req}};

    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] slot_chs_mask, slot_miss_mask;
    wire [NUM_SLOTS-1:0] slot_fin_work;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_slot_fin
        assign slot_chs_mask[s]  = chs_en_s[s] & live_s[s] & ~yld_s[s] & hit_s[s];
        assign slot_miss_mask[s] = miss_en_s[s] & live_s[s] & ~yld_s[s] & ~hit_s[s];
        assign slot_fin_work[s]  = | (slot_chs_mask[s] | slot_miss_mask[s]);
    end
    reg [NUM_LANES-1:0] fin_chs_mask, fin_miss_mask;
    always @(*) begin
        fin_chs_mask  = '0;
        fin_miss_mask = '0;
        for (integer s = 0; s < NUM_SLOTS; ++s) begin
            fin_chs_mask  |= slot_chs_mask[s] & {NUM_LANES{fin_1h[s]}};
            fin_miss_mask |= slot_miss_mask[s] & {NUM_LANES{fin_1h[s]}};
        end
    end
    wire fin_work    = | (fin_1h & slot_fin_work);
    wire fin_trivial = fin_req && ~fin_work;
    wire fin_start   = fin_work && bw_idle;

    wire [SLOT_W-1:0] res_slot_enc;
    wire              res_req;
    VX_priority_encoder #(
        .N (NUM_SLOTS)
    ) res_slot_pe (
        .data_in    (pend_resume),
        `UNUSED_PIN (onehot_out),
        .index_out  (res_slot_enc),
        .valid_out  (res_req)
    );
    wire res_start = res_req && !fin_start && bw_idle;

    reg [NUM_LANES-1:0] res_acc_mask;
    always @(*) begin
        for (integer j = 0; j < NUM_LANES; j = j + 1) begin
            res_acc_mask[j] = yld_s[res_slot_enc][j]
                && ans_s[res_slot_enc][j]
                && ((act_s[res_slot_enc][j] == RTU_CB_ACTION_BITS'(`VX_RT_CB_ACCEPT))
                 || (act_s[res_slot_enc][j] == RTU_CB_ACTION_BITS'(`VX_RT_CB_TERMINATE)));
        end
    end

    // An intersection shader reports its own t: it commits only if no farther
    // than the committed hit (the row read at BW_CAP3, compared there and
    // decided at BW_KEEP). The shader already held it to the ray interval it
    // knows of (closed, as reportIntersectionEXT's is), which cannot include
    // the opaque hits the walk committed on its own.
    reg [NUM_LANES-1:0] bw_keep_mask;
    reg [NUM_LANES-1:0] bw_farther_n;
    // the lanes whose verdict did not end the ray: they re-walk above it
    reg [NUM_LANES-1:0] res_rewalk;
    reg [NUM_LANES-1:0] res_rewalk_ref;   // the same, from the live state (checked)
    // Per context, the part of the re-walk decision a resume does not change:
    // the context yields, its CONTINUE answered and decides, and its action
    // does not end the ray. Its inputs hold from the resume pulse to the
    // walk's end, so the walk reads it one cycle old.
    reg [NUM_TL-1:0]    rw_ok_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] rw_ok_s = rw_ok_q;
    // Hit distances are non-negative floats, ordered as unsigned words once
    // -0.0 is taken as the +0.0 it equals.
    function automatic logic [31:0] t_order(input logic [31:0] t);
        t_order = (t == 32'h80000000) ? 32'd0 : t;
    endfunction
    // An accepted any-hit candidate also ends the ray when its re-walk is known
    // to be empty: the walk that offered it saw every candidate up to its t,
    // and with the committed t equal to the floor's no triangle (t < t_max) can
    // be above the floor; only a procedural box entered exactly at that t could
    // (a box is a candidate at t <= t_max), so the trace must not have reached
    // one. A lane that owes a closest-hit callback keeps its re-walk, which
    // stages it.
    wire [NUM_LANES-1:0] acc_done;
    for (genvar j = 0; j < NUM_LANES; ++j) begin : g_acc_done
        assign acc_done[j] = bw_copy_mask[j]
                          && (tfirst_s[bw_slot][j]
                           || ((cbtype_s[bw_slot][j] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_ANYHIT))
                            && !prs_s[bw_slot][j] && !chs_en_s[bw_slot][j]));
    end
    always @(*) begin
        for (integer j = 0; j < NUM_LANES; j = j + 1) begin
            logic is_proc, decides, ends;
            is_proc = (cbtype_s[bw_slot][j] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC));
            decides = is_proc || (cbtype_s[bw_slot][j] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_ANYHIT));
            bw_farther_n[j] = (t_order(bw_data2[j*32 +: 32]) > t_order(ws_rdata[j*32 +: 32]));
            bw_keep_mask[j] = bw_copy_mask[j] && !(is_proc && hit_s[bw_slot][j] && bw_farther[j]);
            ends = (act_s[bw_slot][j] == RTU_CB_ACTION_BITS'(`VX_RT_CB_TERMINATE))
                || (decides && (act_s[bw_slot][j] == RTU_CB_ACTION_BITS'(`VX_RT_CB_ABORT)))
                || acc_done[j];
            res_rewalk[j] = bw_is_res && rw_ok_s[bw_slot][j] && !acc_done[j];
            res_rewalk_ref[j] = bw_is_res && yld_s[bw_slot][j] && ans_s[bw_slot][j] && decides && !ends;
        end
    end
    `RUNTIME_ASSERT(~bw_job_done || (res_rewalk == res_rewalk_ref),
        ("%t: rtu re-walk flags out of step with the resumed lanes' state", $time))
    `UNUSED_VAR (res_rewalk_ref)
    for (genvar i = 0; i < NUM_TL; ++i) begin : g_rw_ok
        wire dec_i = (cbtype_q[i] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC))
                  || (cbtype_q[i] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_ANYHIT));
        wire end_i = (act_q[i] == RTU_CB_ACTION_BITS'(`VX_RT_CB_TERMINATE))
                  || (dec_i && (act_q[i] == RTU_CB_ACTION_BITS'(`VX_RT_CB_ABORT)));
        always_ff @(posedge clk) begin
            rw_ok_q[i] <= yld_q[i] && ans_q[i] && dec_i && !end_i;
        end
    end

    // walker window-port requests
    reg                 bw_rd_req, bw_wr_req;
    reg [WS_ADDRW-1:0]  bw_rd_addr, bw_wr_addr;
    reg [NUM_LANES-1:0] bw_wr_mask;
    reg [ROW_BITS-1:0]  bw_wr_data;

    wire [RTU_WS_WORD_BITS-1:0] bw_src_base = bw_is_res
        ? RTU_WS_WORD_BITS'(RTU_WS_YLD_BASE) : RTU_WS_WORD_BITS'(RTU_WS_HIT_BASE);
    wire [RTU_WS_WORD_BITS-1:0] bw_dst_base = bw_is_res
        ? RTU_WS_WORD_BITS'(RTU_WS_HIT_BASE) : RTU_WS_WORD_BITS'(RTU_WS_YLD_BASE);

    // The walked slot's lanes' callback kinds, registered: BW_WR comes two cycles
    // or more after the walk takes its slot, and a walked slot's lanes neither
    // traverse nor load until the walk ends, so the row data's slot mux stays
    // off the window store's write port.
    wire [NUM_LANES-1:0] bw_res_proc, bw_res_decides;
    for (genvar j = 0; j < NUM_LANES; ++j) begin : g_bw_res
        wire [RTU_CB_TYPE_BITS-1:0] cbt = cbtype_s[bw_slot][j];
        wire proc_n    = (cbt == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC));
        wire decides_n = proc_n || (cbt == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_ANYHIT));
        reg  proc_q, decides_q;
        always_ff @(posedge clk) begin
            proc_q    <= proc_n;
            decides_q <= decides_n;
        end
        assign bw_res_proc[j]    = proc_q;
        assign bw_res_decides[j] = decides_q;
        `RUNTIME_ASSERT((bw_state != BW_WR) || ({proc_q, decides_q} == {proc_n, decides_n}),
            ("%t: *** %s: slot %0d lane %0d's callback kind changed under its walk", $time, INSTANCE_ID, bw_slot, j))
    end

    always @(*) begin
        bw_rd_req  = 1'b0;
        bw_wr_req  = 1'b0;
        bw_rd_addr = '0;
        bw_wr_addr = '0;
        bw_wr_mask = '0;
        bw_wr_data = '0;
        case (bw_state)
        BW_RD: begin
            bw_rd_req  = 1'b1;
            bw_rd_addr = {bw_slot, bw_src_base + RTU_WS_WORD_BITS'(32'(bw_field))};
        end
        BW_RD2: begin
            bw_rd_req  = 1'b1;
            bw_rd_addr = {bw_slot, RTU_WS_WORD_BITS'(RTU_WS_CONT_T)};
        end
        BW_RD3: begin
            bw_rd_req  = 1'b1;
            bw_rd_addr = {bw_slot, RTU_WS_WORD_BITS'(RTU_WS_HIT_BASE)};
        end
        BW_WR: begin
            bw_wr_req  = 1'b1;
            bw_wr_addr = {bw_slot, bw_dst_base + RTU_WS_WORD_BITS'(32'(bw_field))};
            bw_wr_mask = bw_copy_mask;
            for (integer j = 0; j < NUM_LANES; j = j + 1) begin
                if (bw_is_res && (bw_field == 3'd0) && bw_res_proc[j]) begin
                    // a PROC accept commits the intersection shader's own t
                    bw_wr_data[j*32 +: 32] = bw_data2[j*32 +: 32];
                end else if (bw_is_res && (bw_field == 3'(RTU_WS_F_GEOM))) begin
                    // the committed record names an any-hit or intersection
                    // verdict as its source
                    bw_wr_data[j*32 +: 32] = (bw_data[j*32 +: 32] & ~32'(`VX_RT_HIT_OPAQUE))
                                           | (bw_res_decides[j] ? 32'(`VX_RT_HIT_COMMITTED_CB) : 32'd0)
                                           | (bw_res_proc[j] ? 32'(`VX_RT_HIT_COMMITTED_PROC) : 32'd0);
                end else begin
                    bw_wr_data[j*32 +: 32] = bw_data[j*32 +: 32];
                end
            end
        end
        BW_ZMISS: begin
            bw_wr_req  = 1'b1;
            bw_wr_addr = {bw_slot, RTU_WS_WORD_BITS'(RTU_WS_YLD_BASE)
                          + ((bw_zidx == 2'd0) ? RTU_WS_WORD_BITS'(RTU_WS_F_INST)
                           : (bw_zidx == 2'd1) ? RTU_WS_WORD_BITS'(RTU_WS_F_GEOM)
                                               : RTU_WS_WORD_BITS'(RTU_WS_F_CUST))};
            bw_wr_mask = bw_miss_mask;
            bw_wr_data = '0;
        end
        BW_ATTRR: begin
            bw_rd_req  = 1'b1;
            bw_rd_addr = {bw_slot, RTU_WS_WORD_BITS'(RTU_WS_CONT_ATTR)};
        end
        BW_ATTRW: begin
            bw_wr_req  = 1'b1;
            bw_wr_addr = {bw_slot, RTU_WS_WORD_BITS'(RTU_WS_RES_ATTR)};
            bw_wr_mask = bw_copy_mask;
            bw_wr_data = bw_data;
        end
        default:;
        endcase
    end

    // ── window-store port arbitration ─────────────────────────────────
    // The core's accesses are always accepted (the CONTINUE beats ride the
    // never-stalling req channel); the engines yield and retry.
    wire ce_wr_gnt = !win_wr_valid && ce_active;
    wire bw_wr_gnt = !win_wr_valid && !ce_active && bw_wr_req;
    wire bw_rd_gnt = !win_rd_valid && bw_rd_req;

    assign ws_wr    = win_wr_valid || ce_wr_gnt || bw_wr_gnt;
    assign ws_waddr = win_wr_valid ? win_wr_addr
                    : ce_wr_gnt    ? {ce_slot, ce_word}
                                   : bw_wr_addr;
    assign ws_wren  = win_wr_valid ? win_wr_wren
                    : ce_wr_gnt    ? ce_lane
                                   : bw_wr_mask;
    assign ws_wdata = win_wr_valid ? win_wr_data
                    : ce_wr_gnt    ? {NUM_LANES{ce_data}}
                                   : bw_wr_data;
    assign ws_rd    = win_rd_valid || bw_rd_gnt;
    assign ws_raddr = win_rd_valid ? win_rd_addr : bw_rd_addr;

    for (genvar b = 0; b < FE_W; ++b) begin : g_cf_pop
        assign fe_cf_pop[b] = ce_wr_gnt && ce_last && (ce_src == 1'(b));
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            ce_step <= '0;
        end else if (ce_wr_gnt) begin
            ce_step <= ce_last ? 4'd0 : (ce_step + 4'd1);
        end
    end

    // A record's first row picks its queue: the one whose turn it is, else
    // the other; the turn passes with the record's last row.
    if (FE_W > 1) begin : g_ce_src
        reg  src_q, pref_q;
        wire pick = ~fe_cf_empty[pref_q] ? pref_q : ~pref_q;
        assign ce_src = (ce_step == 4'd0) ? pick : src_q;
        always_ff @(posedge clk) begin
            if (reset) begin
                src_q  <= 1'b0;
                pref_q <= 1'b0;
            end else if (ce_wr_gnt) begin
                src_q <= ce_src;
                if (ce_last) begin
                    pref_q <= ~ce_src;
                end
            end
        end
    end else begin : g_ce_src
        assign ce_src = 1'b0;
    end

    // ═══════════════════════ hot-state update ═════════════════════════
    // The wake vector's next state, fed to the SELECT arbiter. Wake events
    // take priority over the in-flight grant's clear. The two deep sources
    // (EXEC self-wake, box-collection wake) are registered before joining
    // the vector; the long-latency event wakes enter combinationally.
    // a collection is complete with its last result (one PE's, its bank's)
    reg [NPE-1:0]                 box_wake_r;
    reg [NPE-1:0][CTX_TAG_W-1:0]  box_wake_ctx_r;
    for (genvar p = 0; p < NPE; ++p) begin : g_box_wake
        wire [COLL_IDW-1:0] bc = COLL_IDW'(p * BANK) | COLL_IDW'(box_coll[p][BANK_W-1:0]);
        always_ff @(posedge clk) begin
            if (reset) begin
                box_wake_r[p] <= 1'b0;
            end else begin
                box_wake_r[p] <= box_valid_out[p]
                              && (coll_proc[bc] || (coll_cnt[bc] == coll_last[bc]));
            end
            box_wake_ctx_r[p] <= coll_ctx[bc];
        end
    end
    wire [NUM_CTX-1:0] box_wake_mask;
    if (NPE > 1) begin : g_box_wake2
        assign box_wake_mask = (box_wake_r[0] ? NUM_CTX'(1) << box_wake_ctx_r[0] : NUM_CTX'(0))
                             | (box_wake_r[NPE-1] ? NUM_CTX'(1) << box_wake_ctx_r[NPE-1] : NUM_CTX'(0));
    end else begin : g_box_wake1
        assign box_wake_mask = box_wake_r[0] ? NUM_CTX'(1) << box_wake_ctx_r[0] : NUM_CTX'(0);
    end

    // the contexts a resume re-walks (bw_job_done's RES commit)
    wire [NUM_CTX-1:0] rewalk_wake;

    // ── context map ───────────────────────────────────────────────────
    if (CTX_POOL == 0) begin : g_ctx_map
        // a slot owns its lanes' contexts: a context index is its {slot, lane}
        // (and the lanes take their {slot, lane} from it: g_tl)
        assign ray_wr_ctx   = ray_wr_tl;
        assign ctx_load_ctx = ctx_load_tl;
        assign fe_s1_tl     = '0;
        assign fe_sel_tl    = '0;
        assign rewalk_wake  = (bw_job_done && bw_is_res)
            ? (NUM_CTX'(res_rewalk) << (32'(bw_slot) * NUM_LANES)) : NUM_CTX'(0);
        assign ctx_avail    = `CLOG2(NUM_CTX+1)'(NUM_CTX);
        assign ctx_rel      = '0;
        `UNUSED_VAR (ctx_resv_valid)
        `UNUSED_VAR (ctx_resv_cnt)
        `UNUSED_VAR ({ctx_rel, fe_exec_rel, fe_g1_idx, fe_s1_valid, fe_s1_tl, fe_sel_tl})
    end else begin : g_ctx_map
        // A landing ray takes the lowest free context; the context goes back
        // when its lane holds nothing more for a later pass:
        //   - its walk ends without a candidate left to answer for (EXEC),
        //   - the resume answers its candidate and does not re-walk it,
        //   - its slot leaves for a spill record (the eviction's clear),
        //   - its restored slot comes back with no candidate in the lane.
        // A yielded lane keeps its context across the CONTINUE, so its
        // re-walk takes no new one. Releases land a cycle late (rel_q) and
        // return to ctx_avail a cycle after that.
        // Reservation (V-FP-1): the core takes ctx_avail down by a launch's
        // lanes before its rays land, so a landing ray always finds a free
        // context. A held context's releaser is its walk's end, its lane's
        // CONTINUE or its slot's eviction: none waits on a context, and the
        // eviction rule counts a launch short of contexts as held back, so a
        // core whose slots are all parked frees what they hold (stressed by
        // rtqinterleave/rqmulti at a pool below a warp's worth per slot).
        localparam AVW = `CLOG2(NUM_CTX+1);
        reg [NUM_CTX-1:0]           free_q;
        reg [NUM_CTX-1:0]           rel_q;
        reg [NUM_CTX-1:0][TL_W-1:0] ctx_tl_q;    // the {slot, lane} a bound context serves
        reg [NUM_CTX-1:0]           rwk_q;       // re-walked by the RES that just committed
        reg [CTX_TAG_W-1:0]         alloc_r;
        reg [AVW-1:0]               avail_q;
        reg [AVW-1:0]               rel_cnt_r;
        reg [FE_W-1:0][TL_W-1:0]    s1_tl_r, sel_tl_r;

        // the lowest free context, registered: rays land a lane's beats apart
        wire [CTX_TAG_W-1:0] alloc_n;
        VX_priority_encoder #(
            .N (NUM_CTX)
        ) alloc_pe (
            .data_in    (free_q),
            `UNUSED_PIN (onehot_out),
            .index_out  (alloc_n),
            `UNUSED_PIN (valid_out)
        );
        assign ray_wr_ctx = alloc_r;
        `RUNTIME_ASSERT(~ray_wr_valid || free_q[alloc_r],
            ("%t: *** %s: ray for slot %0d lane %0d landed with no free context", $time, INSTANCE_ID,
             32'(ray_wr_tl) / NUM_LANES, 32'(ray_wr_tl) % NUM_LANES))

        // {slot, lane} -> context, for a restored lane's walk state
        VX_dp_ram #(
            .DATAW  (CTX_TAG_W),
            .SIZE   (NUM_TL),
            .LUTRAM (1)
        ) tl_ctx_ram (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (ray_wr_valid),
            .wren  (1'b1),
            .waddr (ray_wr_tl),
            .wdata (alloc_r),
            .raddr (ctx_load_tl),
            .rdata (ctx_load_ctx)
        );
        `RUNTIME_ASSERT(~ctx_load_valid || (~free_q[ctx_load_ctx] && (ctx_tl_q[ctx_load_ctx] == ctx_load_tl)),
            ("%t: *** %s: restored walk state for a lane with no context", $time, INSTANCE_ID))

        // the walked context's lane, beside each front-end lane's context
        assign fe_s1_tl  = s1_tl_r;
        assign fe_sel_tl = sel_tl_r;

        // release decode, per context, off its lane's slot and index
        wire [NUM_LANES-1:0] bw_yld = yld_q[32'(bw_slot) * NUM_LANES +: NUM_LANES];
        wire [NUM_LANES-1:0] bw_ans = ans_q[32'(bw_slot) * NUM_LANES +: NUM_LANES];
        wire [NUM_LANES-1:0] res_rel = bw_yld & bw_ans & ~res_rewalk;
        // a restored slot keeps a context only for its candidate lanes (any-hit
        // and procedural): its closest-hit and miss lanes held none before the
        // spill, as their walks had ended
        wire [NUM_LANES-1:0] load_keep;
        for (genvar l = 0; l < NUM_LANES; ++l) begin : g_load_keep
            assign load_keep[l] = slot_load_yld[l]
                && ((slot_load_cbtype[l] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_ANYHIT))
                 || (slot_load_cbtype[l] == RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_PROC)));
        end
        wire [NUM_CTX-1:0] rel_n, rwk_n;
        for (genvar c = 0; c < NUM_CTX; ++c) begin : g_rel
            wire [SLOT_W-1:0]     os = SLOT_W'(32'(ctx_tl_q[c]) / NUM_LANES);
            wire [LANE_IDX_W-1:0] ol = LANE_IDX_W'(ctx_tl_q[c]);
            localparam L = c % FE_W;   // the context's front-end lane
            wire bound = ~free_q[c] && ~rel_q[c];
            assign rel_n[c] = bound
                && ((fe_exec_rel[L] && (fe_sel_q[L] == CTX_TAG_W'(c)))
                 || (bw_job_done && bw_is_res && (os == bw_slot) && res_rel[ol])
                 || (slot_clear_valid && (os == slot_clear_slot))
                 || (slot_load_valid && (os == slot_load_slot) && ~load_keep[ol]));
            assign rwk_n[c] = bound && (os == bw_slot) && res_rewalk[ol];
        end
        // the re-walked contexts wake a cycle after the RES commit, so the
        // per-context decode stays off the wake vector
        assign rewalk_wake = rwk_q;
        `RUNTIME_ASSERT((rel_n & rdy_set) == '0,
            ("%t: *** %s: a context released with a wake pending", $time, INSTANCE_ID))

        wire [AVW-1:0] rel_cnt_n;
        `POP_COUNT(rel_cnt_n, rel_q);
        wire [AVW-1:0] resv_n = ctx_resv_valid ? AVW'(ctx_resv_cnt) : AVW'(0);
        always_ff @(posedge clk) begin
            if (reset) begin
                free_q    <= '1;
                rel_q     <= '0;
                rwk_q     <= '0;
                rel_cnt_r <= '0;
                avail_q   <= AVW'(NUM_CTX);
            end else begin
                rel_q     <= rel_n;
                rwk_q     <= (bw_job_done && bw_is_res) ? rwk_n : NUM_CTX'(0);
                free_q    <= (free_q | rel_q) & ~(ray_wr_valid ? (NUM_CTX'(1) << alloc_r) : NUM_CTX'(0));
                rel_cnt_r <= rel_cnt_n;
                avail_q   <= avail_q - resv_n + rel_cnt_r;
            end
            alloc_r <= alloc_n;
            if (ray_wr_valid) begin
                ctx_tl_q[alloc_r] <= ray_wr_tl;
            end
            for (int b = 0; b < FE_W; ++b) begin
                s1_tl_r[b] <= ctx_tl_q[fe_g1_idx[b]];
                if (fe_s1_valid[b]) begin
                    sel_tl_r[b] <= s1_tl_r[b];
                end
            end
        end
        `RUNTIME_ASSERT(avail_q >= resv_n,
            ("%t: *** %s: a launch reserved more contexts than are free", $time, INSTANCE_ID))
        assign ctx_avail = avail_q;
        assign ctx_rel   = rel_n;
    end

    // the front-end lanes' own wakes (their reciprocal's last axis, their
    // own pass's, their collector waiters'), and the contexts they select
    reg [NUM_CTX-1:0] lane_wake_mask;
    reg [NUM_CTX-1:0] g1_onehot_all;
    always @(*) begin
        lane_wake_mask = '0;
        g1_onehot_all  = '0;
        for (int b = 0; b < FE_W; ++b) begin
            lane_wake_mask = lane_wake_mask
                | (fe_recip_wake[b] ? NUM_CTX'(1) << fe_recip_wake_ctx[b] : NUM_CTX'(0))
                | (fe_wake_self[b]  ? NUM_CTX'(1) << fe_wake_self_ctx[b]  : NUM_CTX'(0))
                | (fe_coll_wake[b]  ? NUM_CTX'(1) << fe_coll_wake_ctx[b]  : NUM_CTX'(0));
            g1_onehot_all  = g1_onehot_all | fe_g1_onehot[b];
        end
    end

    wire [NUM_CTX-1:0] rdy_wake_mask =
        ((ray_wr_valid && ~ray_wr_restore)  ? NUM_CTX'(1) << ray_wr_ctx     : NUM_CTX'(0))
      | (mem_rsp_valid                      ? NUM_CTX'(1) << mem_rsp_tag    : NUM_CTX'(0))
      | (tri_valid_out                      ? NUM_CTX'(1) << tri_tag_out    : NUM_CTX'(0))
      | (xform_valid_out                    ? NUM_CTX'(1) << xform_tag_out  : NUM_CTX'(0))
      | box_wake_mask
      | lane_wake_mask
      | rewalk_wake;

    assign rdy_next = (rdy_set & ~g1_onehot_all) | rdy_wake_mask;

    // The picked group's lanes of rdy_next, decoded against the registered
    // pick directly so the group select adds no level ahead of the arbiter
    // (the one-lane arbiter's input: g_ctx_arb).
    if (FE_W == 1) begin : g_rdy_next_sel
        for (genvar l = 0; l < NUM_LANES; ++l) begin : g_lane
            wire [CTX_TAG_W-1:0] me = CTX_TAG_W'({sel_slot, LANE_IDX_W'(l)});
            assign rdy_next_sel[l] = (rdy_set[me] && ~fe_g1_onehot[0][me])
                || (ray_wr_valid && ~ray_wr_restore && (ray_wr_ctx == me))
                || (mem_rsp_valid && (mem_rsp_tag == me))
                || (tri_valid_out && (tri_tag_out == me))
                || (xform_valid_out && (xform_tag_out == me))
                || (fe_recip_wake[0] && (fe_recip_wake_ctx[0] == me))
                || (box_wake_r[0] && (box_wake_ctx_r[0] == me))
                || ((NPE > 1) && box_wake_r[NPE-1] && (box_wake_ctx_r[NPE-1] == me))
                || (fe_wake_self[0] && (fe_wake_self_ctx[0] == me))
                || rewalk_wake[me];
        end
    end else begin : g_rdy_next_sel
        assign rdy_next_sel = '0;
    end

    // a restored context's word goes in when its lane's EXEC writes nothing
    if (FE_W > 1) begin : g_ctx_load_rdy
        assign ctx_load_ready = ~fe_x_valid[ctx_load_ctx[0]];
    end else begin : g_ctx_load_rdy
        assign ctx_load_ready = ~fe_x_valid[0];
    end

    integer k, ss;
    always_ff @(posedge clk) begin
        if (reset) begin
            rdy_set     <= '0;
            fresh_set   <= '0;
            rewalk_set  <= '0;
            live_q      <= '0;
            mask_q      <= '0;
            attr_q      <= '0;
            running     <= '0;
            finalised   <= '0;
            done_r      <= '0;
            pend_resume <= '0;
        end else begin
            done_r <= '0;

            // SELECT's clear and the event wakes are folded into rdy_next
            rdy_set <= rdy_next;

            // a parked trace leaves its slot for its spill record
            // (Each slot-indexed write below is a static index under a decoded
            // compare, not a dynamic index: the same last-write-wins order, but
            // synthesis builds one priority mux per bit, with the late slot
            // clear (the core's eviction commit) next to the register, instead
            // of five chained whole-vector demuxes -- ASAP7 55 Beacon levels to
            // live_q before.)
            for (ss = 0; ss < NUM_SLOTS; ss = ss + 1) begin
                if (slot_clear_valid && (slot_clear_slot == SLOT_W'(ss))) begin
                    running[ss]     <= 1'b0;
                    finalised[ss]   <= 1'b0;
                    pend_resume[ss] <= 1'b0;
                    for (k = 0; k < NUM_LANES; k = k + 1) begin
                        mask_q[ss*NUM_LANES + k] <= 1'b0;
                        live_q[ss*NUM_LANES + k] <= 1'b0;
                    end
                end
            end
            // ... and comes back: every lane's walk is over, as it was
            for (ss = 0; ss < NUM_SLOTS; ss = ss + 1) begin
                if (slot_load_valid && (slot_load_slot == SLOT_W'(ss))) begin
                    running[ss]     <= slot_load_running;
                    finalised[ss]   <= 1'b1;
                    pend_resume[ss] <= 1'b0;
                    for (k = 0; k < NUM_LANES; k = k + 1) begin
                        mask_q[ss*NUM_LANES + k]   <= slot_load_mask[k];
                        live_q[ss*NUM_LANES + k]   <= 1'b0;
                        attr_q[ss*NUM_LANES + k]   <= slot_load_attr[k];
                    end
                end
            end

            // slot launch: arm the slot before its rays land
            for (ss = 0; ss < NUM_SLOTS; ss = ss + 1) begin
                if (slot_start_valid && (slot_start_slot == SLOT_W'(ss))) begin
                    running[ss]    <= 1'b1;
                    finalised[ss]  <= 1'b0;
                    for (k = 0; k < NUM_LANES; k = k + 1) begin
                        mask_q[ss*NUM_LANES + k]   <= slot_start_mask[k];
                        attr_q[ss*NUM_LANES + k]   <= 1'b0;
                        live_q[ss*NUM_LANES + k]   <= slot_start_mask[k];
                    end
                end
            end

            // a lane's ray landed: that context launches fresh -- unless it
            // is a restored trace's, which waits for its CONTINUE
            if (ray_wr_valid) begin
                fresh_set[ray_wr_ctx]  <= ~ray_wr_restore;
                chs_en_q[ray_wr_tl]  <= ((ray_wr_flags & 16'(`VX_RT_FLAG_ENABLE_CHS)) != 0)
                                      && ((ray_wr_flags & 16'(`VX_RT_FLAG_SKIP_CLOSEST_HIT)) == 0);
                miss_en_q[ray_wr_tl] <= ((ray_wr_flags & 16'(`VX_RT_FLAG_ENABLE_MISS)) != 0);
                tfirst_q[ray_wr_tl]  <= ((ray_wr_flags & 16'(`VX_RT_FLAG_TERMINATE_ON_FIRST_HIT)) != 0);
                prs_q[ray_wr_tl]     <= ray_wr_restore;
            end
            // ... and a restored trace's comes back with its walk state
            for (ss = 0; ss < NUM_SLOTS; ss = ss + 1) begin
                if (slot_load_valid && (slot_load_slot == SLOT_W'(ss))) begin
                    for (k = 0; k < NUM_LANES; k = k + 1) begin
                        prs_q[ss*NUM_LANES + k] <= slot_load_prs[k];
                    end
                end
            end
            // a walk reached a procedural AABB (its result is in)
            for (k = 0; k < FE_W; k = k + 1) begin
                for (ss = 0; ss < NUM_TL; ss = ss + 1) begin
                    if (fe_x_proc[k] && fe_sel_tl_1h[k][ss]) begin
                        prs_q[ss] <= 1'b1;
                    end
                end
            end

            // EXEC outcomes (the lanes' contexts are never the same)
            for (k = 0; k < FE_W; k = k + 1) begin
                if (fe_x_valid[k]) begin
                    fresh_set[fe_sel_q[k]]  <= 1'b0;
                    rewalk_set[fe_sel_q[k]] <= 1'b0;
                    if (fe_mem_grant[k] && fe_mem_req[k]) begin
                        f_slot_q[fe_sel_q[k]] <= fe_mem_fslot[k];
                    end
                end
            end

            // resume: capture the actions, queue the walker job
            for (k = 0; k < NUM_SLOTS; k = k + 1) begin
                if (resume[k]) begin
                    pend_resume[k] <= 1'b1;
                end
            end

            // trivial finalise (no CHS/MISS staging)
            if (fin_trivial) begin
                finalised[fin_slot] <= 1'b1;
            end
            if (res_start) begin
                pend_resume[res_slot_enc] <= 1'b0;
            end

            // barrier-walker completion commits the whole job's flag updates
            for (ss = 0; ss < NUM_SLOTS; ss = ss + 1) begin
                if (bw_job_done && (bw_slot == SLOT_W'(ss))) begin
                    if (bw_is_res) begin
                        for (k = 0; k < NUM_LANES; k = k + 1) begin
                            if (bw_copy_mask[k]) begin
                                attr_q[ss*NUM_LANES + k]   <= 1'b1;
                            end
                            // a candidate the CONTINUE did not answer for stays, and
                            // comes back with the next record (its yield flag: g_yld_upd)
                            if (ans_q[ss*NUM_LANES + k]
                             || !yld_q[ss*NUM_LANES + k]) begin
                                live_q[ss*NUM_LANES + k] <= res_rewalk[k];
                            end
                            if ((CTX_POOL == 0) && res_rewalk[k]) begin
                                rewalk_set[ss*NUM_LANES + k] <= 1'b1;
                            end
                        end
                        // another round: its lanes finalise again when they finish
                        if (res_rewalk != '0) begin
                            finalised[ss] <= 1'b0;
                        end
                    end else begin
                        finalised[ss] <= 1'b1;
                    end
                end
            end

            // with the pool, the resume's re-walking lanes' contexts
            if (CTX_POOL != 0) begin
                for (k = 0; k < NUM_CTX; k = k + 1) begin
                    if (rewalk_wake[k]) begin
                        rewalk_set[k] <= 1'b1;
                    end
                end
            end

            // slot completion: all contexts retired, nothing left to yield
            for (k = 0; k < NUM_SLOTS; k = k + 1) begin
                if (running[k] && all_done[k] && finalised[k] && !yld_any[k]
                 && ce_idle && bw_idle && !pend_resume[k]) begin
                    running[k] <= 1'b0;
                    done_r[k]  <= 1'b1;
                end
            end
        end
    end

    // Walk flags, per context: each bit is one priority mux of its own decoded
    // writes (the slot's clear, load and start, the EXEC outcome, the resume's
    // barrier-walker commit, last wins), so the slot writes do not ripple
    // through a whole-vector update per context of the EXEC write.
    for (genvar i = 0; i < NUM_TL; ++i) begin : g_ctx_upd
        localparam SLOT = i / NUM_LANES;
        localparam LANE = i % NUM_LANES;
        wire clear_i = slot_clear_valid && (slot_clear_slot == SLOT_W'(SLOT));
        wire load_i  = slot_load_valid && (slot_load_slot == SLOT_W'(SLOT));
        wire start_i = slot_start_valid && (slot_start_slot == SLOT_W'(SLOT));
        wire ray_i   = ray_wr_valid && (ray_wr_tl == TL_W'(i));
        wire res_i   = bw_job_done && (bw_slot == SLOT_W'(SLOT)) && bw_is_res;
        wire [FE_W-1:0] ex_i;   // the front-end lane whose EXEC walks it
        for (genvar b = 0; b < FE_W; ++b) begin : g_ex
            assign ex_i[b] = fe_x_valid[b] && fe_sel_tl_1h[b][i];
        end
        `RUNTIME_ASSERT($onehot0(ex_i), ("%t: rtu two front-end lanes walk one trace lane", $time))
        wire ex_done = | (ex_i & fe_exec_done);
        wire ex_hit  = | (ex_i & fe_hit_set);
        wire ex_rw   = | (ex_i & fe_rewalk);
        always_ff @(posedge clk) begin
            if (reset) begin
                done_q[i]     <= 1'b0;
                hit_q[i]      <= 1'b0;
                seed_v_q[i]   <= 1'b0;
                restored_q[i] <= 1'b0;
            end else begin
                if (res_i && res_rewalk[LANE]) begin
                    done_q[i] <= 1'b0;
                end else if (ex_done) begin
                    done_q[i] <= 1'b1;
                end else if (start_i) begin
                    done_q[i] <= ~slot_start_mask[LANE];
                end else if (load_i || clear_i) begin
                    done_q[i] <= 1'b1;
                end
                if (res_i && bw_copy_mask[LANE]) begin
                    hit_q[i] <= 1'b1;
                end else if (ex_hit) begin
                    hit_q[i] <= 1'b1;
                end else if (start_i) begin
                    hit_q[i] <= 1'b0;
                end else if (load_i) begin
                    hit_q[i] <= slot_load_hit[LANE];
                end
                if (res_i && bw_copy_mask[LANE]) begin
                    seed_v_q[i] <= 1'b1;
                end else if (ex_rw) begin
                    seed_v_q[i] <= 1'b0;
                end else if (start_i) begin
                    seed_v_q[i] <= 1'b0;
                end else if (load_i) begin
                    seed_v_q[i] <= slot_load_hit[LANE];
                end
                if (ex_rw) begin
                    restored_q[i] <= 1'b0;
                end else if (ray_i) begin
                    restored_q[i] <= ray_wr_restore;
                end
            end
        end
    end

    // Yield flags, per context: the barrier walker's per-lane writes decode to
    // each context instead of chaining behind the EXEC write. A resume leaves a
    // candidate its CONTINUE did not answer for; an evicted slot's flags clear
    // and a restored slot's come back from its spill record.
    for (genvar i = 0; i < NUM_TL; ++i) begin : g_yld_upd
        localparam SLOT = i / NUM_LANES;
        localparam LANE = i % NUM_LANES;
        wire clear_i = slot_clear_valid && (slot_clear_slot == SLOT_W'(SLOT));
        wire load_i  = slot_load_valid && (slot_load_slot == SLOT_W'(SLOT));
        wire start_i = slot_start_valid && (slot_start_slot == SLOT_W'(SLOT));
        wire bw_i    = bw_job_done && (bw_slot == SLOT_W'(SLOT));
        wire [FE_W-1:0] ex_i;   // the front-end lane whose EXEC walks it
        for (genvar b = 0; b < FE_W; ++b) begin : g_ex
            assign ex_i[b] = fe_x_valid[b] && fe_sel_tl_1h[b][i];
        end
        wire ex_yclr = | (ex_i & fe_yld_clr);
        wire ex_yset = | (ex_i & fe_yld_set);
        wire ex_l    = (FE_W > 1) && ex_i[FE_W-1];
        wire [RTU_CB_TYPE_BITS-1:0] ex_cbtype = fe_cbtype[ex_l];
        wire ex_objv = fe_objv[ex_l];
        wire res_i   = bw_i && bw_is_res;
        wire chs_i   = bw_i && ~bw_is_res && bw_copy_mask[LANE];
        wire miss_i  = bw_i && ~bw_is_res && bw_miss_mask[LANE];
        always_ff @(posedge clk) begin
            if (reset) begin
                yld_q[i]  <= 1'b0;
                objv_q[i] <= 1'b0;
            end else begin
                if (res_i && (ans_q[i] || !yld_q[i])) begin
                    yld_q[i] <= 1'b0;
                end else if (chs_i || miss_i) begin
                    yld_q[i] <= 1'b1;
                end else if (ex_yclr) begin
                    yld_q[i] <= 1'b0;
                end else if (ex_yset) begin
                    yld_q[i] <= 1'b1;
                end else if (start_i) begin
                    yld_q[i] <= 1'b0;
                end else if (load_i) begin
                    yld_q[i] <= slot_load_yld[LANE];
                end else if (clear_i) begin
                    yld_q[i] <= 1'b0;
                end
                if (miss_i) begin
                    cbtype_q[i] <= RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_MISS);
                end else if (chs_i) begin
                    cbtype_q[i] <= RTU_CB_TYPE_BITS'(`VX_RT_CB_TYPE_CHS);
                end else if (ex_yset) begin
                    cbtype_q[i] <= ex_cbtype;
                end else if (load_i) begin
                    cbtype_q[i] <= slot_load_cbtype[LANE];
                end
                if (chs_i || miss_i) begin
                    objv_q[i] <= 1'b0;
                end else if (ex_yset) begin
                    objv_q[i] <= ex_objv;
                end else if (load_i) begin
                    objv_q[i] <= slot_load_objv[LANE];
                end
            end
        end
    end

    // A resume's committed t seeds the lane's re-walk. Each word decodes its
    // own two writes (the walker's commit wins): a slot-indexed write inside
    // the lane loop would put every lane's write in front of every word.
    wire seed_bw_wr = bw_wr_gnt && (bw_state == BW_WR) && bw_is_res && (bw_field == 3'd0);
    for (genvar i = 0; i < NUM_TL; ++i) begin : g_seed_upd
        localparam SLOT = i / NUM_LANES;
        localparam LANE = i % NUM_LANES;
        wire load_i = seed_load_valid && (seed_load_slot == SLOT_W'(SLOT)) && seed_load_mask[LANE];
        wire bw_i   = seed_bw_wr && (bw_slot == SLOT_W'(SLOT)) && bw_copy_mask[LANE];
        always_ff @(posedge clk) begin
            if (bw_i) begin
                seed_t_q[i] <= bw_wr_data[LANE*32 +: 32];
            end else if (load_i) begin
                seed_t_q[i] <= seed_load_data[LANE*32 +: 32];
            end
        end
    end

    // actions are captured at the resume pulse
    always_ff @(posedge clk) begin
        for (integer s2 = 0; s2 < NUM_SLOTS; s2 = s2 + 1) begin
            if (resume[s2]) begin
                for (integer j = 0; j < NUM_LANES; j = j + 1) begin
                    act_q[s2*NUM_LANES + j] <= action[s2*NUM_LANES + j];
                    ans_q[s2*NUM_LANES + j] <= answered[s2*NUM_LANES + j];
                end
            end
        end
    end

    // ── collector update ──────────────────────────────────────────────
    // An entry's owner and last child, written at its allocation: one write
    // a cycle into each front-end lane's half (a distributed RAM each).
    for (genvar h = 0; h < FE_W; ++h) begin : g_coll_own
        reg [CB-1:0][CTX_TAG_W-1:0]      ctx_h;
        reg [CB-1:0][RTU_CHILD_BITS-1:0] last_h;
        always_ff @(posedge clk) begin
            if (~reset && fe_coll_alloc[h]) begin
                ctx_h[fe_coll_alloc_idx[h][CB_W-1:0]]  <= fe_sel_q[h];
                last_h[fe_coll_alloc_idx[h][CB_W-1:0]] <= fe_coll_last[h];
            end
        end
        assign coll_ctx[h * CB +: CB]  = ctx_h;
        assign coll_last[h * CB +: CB] = last_h;
    end

    // Allocation and release name one row by index; each row owns its update,
    // made by the one front-end lane whose bank it is in.
    for (genvar c = 0; c < COLL_SIZE; ++c) begin : g_coll_upd
        localparam L = (FE_W > 1) ? (c / CB) : 0;
        wire alloc_c = fe_coll_alloc[L] && (fe_coll_alloc_idx[L] == COLL_IDW'(c));
        VX_rtu_coll_entry #(
            .NODE_W (NODE_W)
        ) coll_entry (
            .clk          (clk),
            .reset        (reset),
            .alloc        (alloc_c),
            .alloc_proc   (fe_coll_raw[L]),
            .free         (fe_coll_free[L] && (fe_coll_id[L] == COLL_IDW'(c))),
            .box_valid    (box_valid_out[c / BANK]),
            .box_sel      (box_coll_hot[c / BANK][c % BANK]),
            .box_hit      (box_hit[c / BANK]),
            .box_pushable (coll_pushable[c / BANK]),
            .box_t_near   (box_t_near[c / BANK]),
            .box_childoff (box_childoff[c / BANK]),
            .ins_t_le     (ins_t_le[c / BANK]),
            .busy         (coll_busy[c]),
            .proc         (coll_proc[c]),
            .cnt          (coll_cnt[c]),
            .ordcnt       (coll_ordcnt[c]),
            .prochit      (coll_prochit[c]),
            .ordt         (coll_ordt[c]),
            .ordoff       (coll_ordoff[c])
        );
    end

    // ── barrier walker FSM ────────────────────────────────────────────
    always_ff @(posedge clk) begin
        bw_job_done <= 1'b0;
        if (reset) begin
            bw_state <= BW_IDLE;
        end else begin
            case (bw_state)
            BW_IDLE: begin
                if (fin_start) begin
                    bw_is_res    <= 1'b0;
                    bw_slot      <= fin_slot;
                    bw_copy_mask <= fin_chs_mask;
                    bw_miss_mask <= fin_miss_mask;
                    bw_field     <= '0;
                    bw_zidx      <= '0;
                    bw_state     <= (fin_chs_mask != '0) ? BW_RD : BW_ZMISS;
                end else if (res_start) begin
                    bw_is_res    <= 1'b1;
                    bw_slot      <= res_slot_enc;
                    bw_copy_mask <= res_acc_mask;
                    bw_miss_mask <= '0;
                    bw_field     <= '0;
                    if (res_acc_mask == '0) begin
                        bw_job_done <= 1'b1;   // nothing accepted: just clear
                    end else begin
                        bw_state <= BW_RD;
                    end
                end
            end
            BW_RD: begin
                if (bw_rd_gnt) begin
                    bw_state <= BW_CAP;
                end
            end
            BW_CAP: begin
                bw_data  <= ws_rdata;
                bw_state <= (bw_is_res && (bw_field == 3'd0)) ? BW_RD2 : BW_WR;
            end
            BW_RD2: begin
                if (bw_rd_gnt) begin
                    bw_state <= BW_CAP2;
                end
            end
            BW_CAP2: begin
                bw_data2 <= ws_rdata;
                bw_state <= BW_RD3;
            end
            BW_RD3: begin
                if (bw_rd_gnt) begin
                    bw_state <= BW_CAP3;
                end
            end
            BW_CAP3: begin
                bw_farther <= bw_farther_n;
                bw_state   <= BW_KEEP;
            end
            BW_KEEP: begin
                bw_copy_mask <= bw_keep_mask;
                if (bw_keep_mask == '0) begin
                    bw_job_done <= 1'b1;   // every accept was out of range
                    bw_state    <= BW_IDLE;
                end else begin
                    bw_state <= BW_WR;
                end
            end
            BW_WR: begin
                if (bw_wr_gnt) begin
                    if (bw_field == 3'd6) begin
                        if (bw_is_res) begin
                            bw_state <= BW_ATTRR;
                        end else if (bw_miss_mask != '0) begin
                            bw_zidx  <= '0;
                            bw_state <= BW_ZMISS;
                        end else begin
                            bw_job_done <= 1'b1;
                            bw_state    <= BW_IDLE;
                        end
                    end else begin
                        bw_field <= bw_field + 3'd1;
                        bw_state <= BW_RD;
                    end
                end
            end
            BW_ZMISS: begin
                if (bw_wr_gnt) begin
                    if (bw_zidx == 2'd2) begin
                        bw_job_done <= 1'b1;
                        bw_state    <= BW_IDLE;
                    end else begin
                        bw_zidx <= bw_zidx + 2'd1;
                    end
                end
            end
            BW_ATTRR: begin
                if (bw_rd_gnt) begin
                    bw_state <= BW_ATTRC;
                end
            end
            BW_ATTRC: begin
                bw_data  <= ws_rdata;
                bw_state <= BW_ATTRW;
            end
            BW_ATTRW: begin
                if (bw_wr_gnt) begin
                    bw_job_done <= 1'b1;
                    bw_state    <= BW_IDLE;
                end
            end
            default: begin
                bw_state <= BW_IDLE;
            end
            endcase
        end
    end

    // ── outputs ───────────────────────────────────────────────────────
    assign busy = running;
    assign done = done_r;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_yield
        // bw_job_done: the flags a resume clears (yld/done) update on this
        // edge, so the old values must not read as a fresh yield
        assign yield[s] = running[s] && all_done[s] && finalised[s] && yld_any[s]
                       && ce_idle && bw_idle && !pend_resume[s] && !bw_job_done;
    end
    assign hit_bits = hit_q;
    assign yld_bits = yld_q;
    assign cb_types = cbtype_q;
    assign obj_vld  = objv_q;
    assign attr_vld = attr_q;
    assign prs_bits = prs_q;

`ifdef DBG_TRACE_RTU
    always_ff @(posedge clk) begin
        if (mem_rsp_valid) begin
            `TRACE(2, ("%t: %s rtu-mem rsp: ctx=%0d\n", $time, INSTANCE_ID, mem_rsp_tag))
        end
        if (xform_valid_out) begin
            `TRACE(2, ("%t: %s rtu-xform: ctx=%0d\n", $time, INSTANCE_ID, xform_tag_out))
        end
        if (tri_valid_out) begin
            `TRACE(2, ("%t: %s rtu-tri: ctx=%0d, hit=%0d, t=0x%0h\n",
                $time, INSTANCE_ID, tri_tag_out, tri_hit, tri_t))
        end
        if (| done_r) begin
            `TRACE(1, ("%t: %s rtu-done: slots=%b\n", $time, INSTANCE_ID, done_r))
        end
    end
`endif


endmodule
