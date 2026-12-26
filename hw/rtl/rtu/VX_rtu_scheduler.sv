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
    parameter LINE_BITS = `VX_CFG_MEM_BLOCK_SIZE * 8,
    parameter CTX_TAG_W = `LOG2UP(NUM_CTX)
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
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]    slot_start_mask,

    input  wire                              ray_wr_valid,
    input  wire [CTX_TAG_W-1:0]              ray_wr_ctx,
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
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]    slot_load_mask,
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]    slot_load_hit,
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]    slot_load_attr,
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]    slot_load_yld,
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]    slot_load_objv,
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0][RTU_CB_TYPE_BITS-1:0] slot_load_cbtype,
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]    slot_load_prs,       // its walks reached a procedural AABB
    // a restored slot's committed t, one row of its lanes: it seeds their
    // re-walks
    input  wire                              seed_load_valid,
    input  wire [`LOG2UP(NUM_SLOTS)-1:0]     seed_load_slot,
    input  wire [(NUM_CTX/NUM_SLOTS)*32-1:0] seed_load_data,
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]    seed_load_mask,
    // a restored context's walk state: what a re-walk above its candidate
    // reads (candidate t and key)
    input  wire                              ctx_load_valid,
    input  wire [CTX_TAG_W-1:0]              ctx_load_ctx,
    input  wire [31:0]                       ctx_load_yld_t,
    input  wire [31:0]                       ctx_load_yld_ki,
    input  wire [31:0]                       ctx_load_yld_ko,
    output wire                              ctx_load_ready,

    // ── traversal status ──────────────────────────────────────────────
    output wire [NUM_SLOTS-1:0]              busy,
    output wire [NUM_SLOTS-1:0]              done,
    output wire [NUM_SLOTS-1:0]              yield,

    // per-context result flags (the record walk's status/mask inputs)
    output wire [NUM_CTX-1:0]                       hit_bits,
    output wire [NUM_CTX-1:0]                       yld_bits,
    output wire [NUM_CTX-1:0][RTU_CB_TYPE_BITS-1:0] cb_types,
    output wire [NUM_CTX-1:0]                       obj_vld,   // candidate staged an object ray
    output wire [NUM_CTX-1:0]                       attr_vld,
    output wire [NUM_CTX-1:0]                       prs_bits,  // a walk reached a procedural AABB

    // callback resume: the warp's per-lane actions and the lanes that answered,
    // held stable by the core
    input  wire [NUM_SLOTS-1:0]                       resume,
    input  wire [NUM_CTX-1:0][RTU_CB_ACTION_BITS-1:0] action,
    input  wire [NUM_CTX-1:0]                         answered,

    // ── window store access (core side; always accepted) ──────────────
    input  wire                                           win_wr_valid,
    input  wire [`LOG2UP(NUM_SLOTS)+RTU_WS_WORD_BITS-1:0] win_wr_addr,
    input  wire [(NUM_CTX/NUM_SLOTS)-1:0]                 win_wr_wren,
    input  wire [(NUM_CTX/NUM_SLOTS)*32-1:0]              win_wr_data,
    input  wire                                           win_rd_valid,
    input  wire [`LOG2UP(NUM_SLOTS)+RTU_WS_WORD_BITS-1:0] win_rd_addr,
    output wire [(NUM_CTX/NUM_SLOTS)*32-1:0]              win_rd_data,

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
    localparam NUM_LANES = NUM_CTX / NUM_SLOTS;
    localparam SLOT_W    = `LOG2UP(NUM_SLOTS);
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
    // would leave most of its words unused.
    localparam CTX_LUTRAM = (NUM_CTX < 64);

    `STATIC_ASSERT(((NUM_LANES * NUM_SLOTS) == NUM_CTX),
        ("RTU_NUM_CTX must be a whole multiple of RTU_NUM_SLOTS"))
    `STATIC_ASSERT(((1 << LANE_IDX_W) == NUM_LANES),
        ("a context index is {slot, lane}: the lane count must be a power of two"))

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
    localparam COLL_SIZE = `VX_RT_BOX_COLLECTORS;
    localparam COLL_IDW  = `CLOG2(COLL_SIZE);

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
    reg [NUM_CTX-1:0]                       live_q;    // lane walks in the current round
    reg [NUM_CTX-1:0]                       restored_q; // ray reloaded, word not: no reciprocals, no committed t
    reg [NUM_CTX-1:0]                       seed_v_q;  // a resume committed seed_t_q
    reg [NUM_CTX-1:0][31:0]                 seed_t_q;
    reg [NUM_CTX-1:0]                       done_q;
    reg [NUM_CTX-1:0]                       mask_q;
    reg [NUM_CTX-1:0]                       hit_q;
    reg [NUM_CTX-1:0]                       yld_q;
    reg [NUM_CTX-1:0][RTU_CB_TYPE_BITS-1:0] cbtype_q;
    reg [NUM_CTX-1:0]                       objv_q;    // candidate came from inside a BLAS
    reg [NUM_CTX-1:0]                       attr_q;
    wire                                    sp_wr;
    wire [RTU_STACK_BITS-1:0]               sp_wdata;
    wire [RTU_STACK_BITS-1:0]               sp_s1_rdata;
    wire                                    lvl_wr;
    wire [LVLW-1:0]                         lvl_wdata;
    reg [NUM_CTX-1:0][LB-1:0]               f_slot_q;
    reg [NUM_CTX-1:0][RTU_CB_ACTION_BITS-1:0] act_q;
    reg [NUM_CTX-1:0]                       ans_q;     // the lane answered the last CONTINUE
    // the lane's record flags, beside its config in the context config RAM: the
    // finalise and resume walks need every lane of a slot at once
    reg [NUM_CTX-1:0]                       chs_en_q;   // ENABLE_CHS && !SKIP_CLOSEST_HIT
    reg [NUM_CTX-1:0]                       miss_en_q;  // ENABLE_MISS
    reg [NUM_CTX-1:0]                       tfirst_q;   // TERMINATE_ON_FIRST_HIT
    // the trace's walks have reached a procedural AABB (kept in its spill
    // record across an eviction): only then can a re-walk after an accepted
    // any-hit candidate find anything (see res_rewalk)
    reg [NUM_CTX-1:0]                       prs_q;

    // sel_q decoded at ALIGN: each lane's flag writes test one bit
    reg [NUM_CTX-1:0]                       sel_1h_q;

    // ── per-slot state ────────────────────────────────────────────────
    reg [NUM_SLOTS-1:0]            running;
    reg [NUM_SLOTS-1:0]            finalised;
    reg [NUM_SLOTS-1:0]            done_r;
    reg [NUM_SLOTS-1:0]            pend_resume;

    // ═══════════════════════ SELECT ═══════════════════════════════════
    // One-cycle-ahead selection: the arbiter runs on the next-cycle wake
    // vector and its grant is registered. rdy_next is exactly the vector
    // rdy_set holds one cycle later, so round-robin order and pipeline
    // latency are preserved with the BRAM address pins driven off registers.
    //
    // Selection is slot-major: a registered slot pick, made the cycle before
    // round-robin among the slots that will still have a ready context once
    // that cycle's grant is taken, chooses which slot's NUM_LANES contexts the
    // arbiter sees. Its select is a register, so the arbiter is as deep as one
    // slot's and its input mux folds into the wake decode. A context woken in
    // a slot not picked is seen one cycle later; with a single busy slot the
    // pick never moves.
    wire [CTX_TAG_W-1:0] grant_n_idx;
    wire [NUM_CTX-1:0]   grant_n_onehot;
    wire                 grant_n_valid;
    reg  [SLOT_W-1:0]    sel_slot;
    wire [NUM_LANES-1:0] rdy_next_sel;
    wire [NUM_SLOTS-1:0] slot_has_rdy;
    // The grant this cycle takes one ready context of the picked slot, so that
    // slot still has one next cycle only if it has two now.
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_slot_has_rdy
        wire [NUM_LANES-1:0] r = rdy_next[s * NUM_LANES +: NUM_LANES];
        wire two = | (r & (r - NUM_LANES'(1)));
        assign slot_has_rdy[s] = (sel_slot == SLOT_W'(s)) ? two : (| r);
    end

    wire [LANE_IDX_W-1:0] grant_n_lane;
    wire [NUM_LANES-1:0]  grant_n_lane_1h;
    VX_rr_arbiter #(
        .NUM_REQS (NUM_LANES),
        .OR_TREE  (1)
    ) ctx_arbiter (
        .clk          (clk),
        .reset        (reset),
        .requests     (rdy_next_sel),
        .grant_index  (grant_n_lane),
        .grant_onehot (grant_n_lane_1h),
        .grant_valid  (grant_n_valid),
        .grant_ready  (1'b1)
    );
    assign grant_n_idx = CTX_TAG_W'({sel_slot, grant_n_lane});
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_grant_n_onehot
        assign grant_n_onehot[s * NUM_LANES +: NUM_LANES] = (sel_slot == SLOT_W'(s)) ? grant_n_lane_1h : '0;
    end

    if (NUM_SLOTS > 1) begin : g_slot_pick
        wire [SLOT_W-1:0] slot_pick;
        wire              slot_pick_valid;
        VX_rr_arbiter #(
            .NUM_REQS (NUM_SLOTS)
        ) slot_arbiter (
            .clk          (clk),
            .reset        (reset),
            .requests     (slot_has_rdy),
            .grant_index  (slot_pick),
            `UNUSED_PIN   (grant_onehot),
            .grant_valid  (slot_pick_valid),
            .grant_ready  (1'b1)
        );
        always @(posedge clk) begin
            if (reset) begin
                sel_slot <= '0;
            end else if (slot_pick_valid) begin
                sel_slot <= slot_pick;
            end
        end
    end else begin : g_one_slot
        always @(posedge clk) begin
            sel_slot <= '0;
        end
        `UNUSED_VAR (slot_has_rdy)
    end

    reg                 g1_valid;
    reg [CTX_TAG_W-1:0] g1_idx;
    reg [NUM_CTX-1:0]   g1_onehot;

    reg                 s1_valid;
    reg [CTX_TAG_W-1:0] s1_sel;
    reg                 s1_fresh;
    reg                 s1_rewalk;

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

    // ═══════════════════════ ALIGN snapshot ═══════════════════════════
    reg                      x_valid;
    reg [CTX_TAG_W-1:0]      sel_q;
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
    reg [STK_ENTW-1:0]       stacktop_q;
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
    typedef struct packed {
        logic        raw;       // t_max is best_t as stored (not CS_FEED, or a debug no-prune)
        logic        keep;      // y negative or not finite: best_t
        logic        best_nan;
        logic        lo;        // y's exponent below e: yb = (e + 1) << 23
        logic [4:0]  sh;        // else yb = y + 2^sh
        logic [10:0] e1;        // e + 1
        logic [31:0] y;
        logic [31:0] best;
    } pb_a_t;
    pb_a_t                   pb_a_q;
    assign box_tmax_q = prune_b(pb_a_q);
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

    // ── the context store ─────────────────────────────────────────────
    // Read at SELECT, written whole by EXEC; reader and writer always name
    // different contexts (a context's wake bit cannot re-arm while it is in
    // the pipeline), so read-during-write data is never consumed.
    wire            cs_wr;
    ctx_state_t     cs_wdata;
    wire [CTX_TAG_W-1:0] cs_waddr;
    wire [CTXW-1:0] cs_rdata;
    VX_dp_ram #(
        .DATAW    (CTXW),
        .SIZE     (NUM_CTX),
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
        .raddr (g1_idx),
        .rdata (cs_rdata)
    );
    ctx_state_t cs_word;
    assign cs_word = ctx_state_t'(cs_rdata);

    // ── the ray store: one row per context, written at launch ─────────
    wire [RTU_RAY_BEATS*32-1:0] ray_rdata;
    VX_dp_ram #(
        .DATAW    (RTU_RAY_BEATS * 32),
        .SIZE     (NUM_CTX),
        .LUTRAM   (CTX_LUTRAM),
        .OUT_REG  (1),
        .RDW_MODE ("W")
    ) ray_store (
        .clk   (clk),
        .reset (reset),
        .read  (g1_valid),
        .write (ray_wr_valid),
        .wren  (1'b1),
        .waddr (ray_wr_ctx),
        .wdata (ray_wr_data),
        .raddr (g1_idx),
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
        .SIZE     (NUM_CTX),
        .LUTRAM   (1),
        .OUT_REG  (1),
        .RDW_MODE ("W")
    ) ctx_cfg (
        .clk   (clk),
        .reset (reset),
        .read  (g1_valid),
        .write (ray_wr_valid),
        .wren  (1'b1),
        .waddr (ray_wr_ctx),
        .wdata ({ray_wr_flags, ray_wr_cull, ray_wr_scene}),
        .raddr (g1_idx),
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
    reg [CTX_TAG_W-1:0]  offc_waddr_q, offc_waddr_qq;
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
        .SIZE     (NUM_CTX),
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
        .raddr (grant_n_idx),
        .rdata (offc_rdata)
    );
    wire [COLL_IDW-1:0]          offc_coll_id;
    wire                         offc_in_blas;
    wire [RTU_LINE_SEL_BITS-1:0] offc_blas_lo, offc_cur_lo, offc_scene_lo;
    assign {offc_coll_id, offc_in_blas, offc_blas_lo, offc_cur_lo} =
        (offc_wr_q  && (offc_waddr_q  == g1_idx)) ? offc_wdata_q  :
        (offc_wr_qq && (offc_waddr_qq == g1_idx)) ? offc_wdata_qq : offc_rdata;
    VX_dp_ram #(
        .DATAW    (RTU_LINE_SEL_BITS),
        .SIZE     (NUM_CTX),
        .LUTRAM   (1)
    ) ctx_scene_copy (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (ray_wr_valid),
        .wren  (1'b1),
        .waddr (ray_wr_ctx),
        .wdata (ray_wr_scene[RTU_LINE_SEL_BITS-1:0]),
        .raddr (g1_idx),
        .rdata (offc_scene_lo)
    );
    wire g1_init = fresh_set[g1_idx] || rewalk_set[g1_idx];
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
            .SIZE     (NUM_CTX),
            .LUTRAM   (CTX_LUTRAM),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) fbuf_ram (
            .clk   (clk),
            .reset (reset),
            .read  (g1_valid),
            .write (mem_rsp_valid && (f_slot_q[mem_rsp_tag] == LB'(s))),
            .wren  (1'b1),
            .waddr (mem_rsp_tag),
            .wdata (mem_rsp_data),
            .raddr (g1_idx),
            .rdata (line_rd)
        );
        assign fbuf[s*LINE_BITS +: LINE_BITS] = line_rd;
    end
    assign mem_rsp_ready = 1'b1;

    // ── PE result RAMs (context-indexed, written by the tagged results) ──
    wire                 tri_valid_out, tri_hit, tri_back;
    wire [CTX_TAG_W-1:0] tri_tag_out;
    wire [31:0]          tri_t, tri_u, tri_v;
    wire [97:0]          trires_rdata;
    VX_dp_ram #(
        .DATAW    (98),
        .SIZE     (NUM_CTX),
        .LUTRAM   (CTX_LUTRAM),
        .OUT_REG  (1),
        .RDW_MODE ("W")
    ) trires_ram (
        .clk   (clk),
        .reset (reset),
        .read  (g1_valid),
        .write (tri_valid_out),
        .wren  (1'b1),
        .waddr (tri_tag_out),
        .wdata ({tri_hit, tri_back, tri_t, tri_u, tri_v}),
        .raddr (g1_idx),
        .rdata (trires_rdata)
    );

    wire                 xform_valid_out;
    wire [CTX_TAG_W-1:0] xform_tag_out;
    wire [2:0][31:0]     xform_obj_o, xform_obj_d;
    wire [191:0]         xfres_rdata;
    VX_dp_ram #(
        .DATAW    (192),
        .SIZE     (NUM_CTX),
        .LUTRAM   (CTX_LUTRAM),
        .OUT_REG  (1),
        .RDW_MODE ("W")
    ) xfres_ram (
        .clk   (clk),
        .reset (reset),
        .read  (g1_valid),
        .write (xform_valid_out),
        .wren  (1'b1),
        .waddr (xform_tag_out),
        .wdata ({xform_obj_o, xform_obj_d}),
        .raddr (g1_idx),
        .rdata (xfres_rdata)
    );

    // ── reciprocal (BVH only: the flat walk runs no box tests) ────────
    wire                 recip_issue;
    wire                 recip_obj;
    wire                 recip_valid_out, recip_last_out;
    wire [CTX_TAG_W-1:0] recip_tag_out;
    wire [95:0]          recip_rdata;

    // ── short stack (BVH only) ────────────────────────────────────────
    wire                stk_wr;
    wire [STK_ENTW-1:0] stk_wdata;
    wire [STK_ENTW-1:0] stk_rdata;
    wire                path_wr;
    wire [LVLW-1:0]     path_wlvl;
    wire [PATHW-1:0]    path_wdata;
    wire [PATHW-1:0]    path_rdata;
    if (!FLAT) begin : g_stack
        wire [RTU_STACK_BITS-1:0] sp_g1_rdata;
        wire [LVLW-1:0]           lvl_g1_rdata;

        VX_dp_ram #(
            .DATAW  (RTU_STACK_BITS),
            .SIZE   (NUM_CTX),
            .LUTRAM (1)
        ) sp_g1_ram (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (sp_wr),
            .wren  (1'b1),
            .waddr (sel_q),
            .wdata (sp_wdata),
            .raddr (g1_idx),
            .rdata (sp_g1_rdata)
        );

        VX_dp_ram #(
            .DATAW  (LVLW),
            .SIZE   (NUM_CTX),
            .LUTRAM (1)
        ) lvl_g1_ram (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (lvl_wr),
            .wren  (1'b1),
            .waddr (sel_q),
            .wdata (lvl_wdata),
            .raddr (g1_idx),
            .rdata (lvl_g1_rdata)
        );

        VX_dp_ram #(
            .DATAW    (STK_ENTW),
            .SIZE     (NUM_CTX << STK_IDXW),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) node_stack_ram (
            .clk   (clk),
            .reset (reset),
            .read  (g1_valid),
            .write (stk_wr),
            .wren  (1'b1),
            .waddr ({sel_q, sp_q[STK_IDXW-1:0]}),
            .wdata (stk_wdata),
            .raddr ({g1_idx, STK_IDXW'(sp_g1_rdata - RTU_STACK_BITS'(1))}),
            .rdata (stk_rdata)
        );
        // the rank recorded at each level of the current path
        VX_dp_ram #(
            .DATAW    (PATHW),
            .SIZE     (NUM_CTX << LVLW),
            .OUT_REG  (1),
            .RDW_MODE ("W")
        ) path_ram (
            .clk   (clk),
            .reset (reset),
            .read  (g1_valid),
            .write (path_wr),
            .wren  (1'b1),
            .waddr ({sel_q, path_wlvl}),
            .wdata (path_wdata),
            .raddr ({g1_idx, LVLW'(lvl_g1_rdata + LVLW'(1))}),
            .rdata (path_rdata)
        );
    end else begin : g_no_stack
        assign stk_rdata  = '0;
        assign path_rdata = '0;
        `UNUSED_VAR ({stk_wr, stk_wdata, path_wr, path_wlvl, path_wdata, lvl_wr, lvl_wdata})
    end

    wire [COLL_SIZE-1:0]                     coll_busy;
    wire [COLL_SIZE-1:0]                     coll_proc;
    reg  [COLL_SIZE-1:0][CTX_TAG_W-1:0]      coll_ctx;
    wire [COLL_SIZE-1:0][RTU_CHILD_BITS-1:0] coll_cnt;
    reg  [COLL_SIZE-1:0][RTU_CHILD_BITS-1:0] coll_last;
    wire [COLL_SIZE-1:0][RTU_CHILD_BITS-1:0] coll_ordcnt;
    wire [COLL_SIZE-1:0][NODE_W-1:0][31:0]   coll_ordoff;
    wire [COLL_SIZE-1:0][NODE_W-1:0][31:0]   coll_ordt;
    wire [COLL_SIZE-1:0]                     coll_prochit;

    wire [31:0] cand_ki_al = cs_word.in_blas ? cs_word.inst_id : 32'd0;
    wire        key_gt_floor_al = {cand_ki_al, cs_word.cur_off} > {cs_word.floor_ki, cs_word.floor_ko};
    wire        key_lt_yld_al   = {cand_ki_al, cs_word.cur_off} < {cs_word.yld_ki, cs_word.yld_ko};
    wire [31:0] coll_t0_al      = s1_coll_t0;
    `RUNTIME_ASSERT(~s1_valid || s1_fresh || s1_rewalk || (cs_word.cstate != CS_PROC_WAIT)
                 || (s1_coll_t0 == coll_ordt[cs_word.coll_id][0]),
        ("%t: rtu collector head sampled at select out of step with the context store", $time))
    wire [31:0] trit_al         = trires_rdata[95:64];
    wire [31:0] inst_next_al    = cs_word.inst_idx + 32'd1;
    function automatic logic above_floor_al(input logic [31:0] t);
        above_floor_al = !cs_word.has_floor
                      || (t > cs_word.floor_t)
                      || ((t == cs_word.floor_t) && key_gt_floor_al);
    endfunction
    function automatic logic before_yld_al(input logic [31:0] t);
        before_yld_al = (t < cs_word.yld_t)
                     || ((t == cs_word.yld_t) && key_lt_yld_al);
    endfunction

    // A walk offers the first candidate above its floor in (t, key) order, so
    // a child box entered past the held candidate holds nothing that comes
    // first -- unless rounding put its computed entry there; a nearer candidate
    // pruned that way would fall below the floor once the held one is decided.
    // The bound is the candidate's t raised by a slack S, the larger of 2^-12 of
    // it and 16x the box test's absolute rounding, 2^(box_s - 271), formed on
    // the bit pattern: exact, a normal number, and >= yld_t + S. An unheld or
    // stale yld_t is never nearer than best_t, so the bound is best_t then.

    // The prune bound in two cycles: prune_a the exponent arithmetic (the
    // slack's position), prune_b the slack add, the compare and the select.
    // prune_b(prune_a(raw, y, best, s)) is the former one-cycle
    // prune_bound(y, best, s), or best when raw (checked equal by a Verilator
    // harness: every y/best exponent pair x every box_s, random
    // signs/mantissas, 33.5M cases, 0 mismatches)
    function automatic pb_a_t prune_a(input logic        raw,
                                      input logic [31:0] y,
                                      input logic [31:0] best,
                                      input logic [8:0]  s);
        logic [7:0]         ey;
        logic signed [10:0] e_rel, e_abs, e;
        pb_a_t o = '0;      // initialised: CIRCT keeps an unset struct local as a signal
        ey       = y[30:23];
        e_rel    = 11'(ey) - 11'sd12;
        e_abs    = 11'(s) - 11'sd144;
        e        = (e_rel > e_abs) ? e_rel : e_abs;
        if (e < 11'sd1) begin
            e = 11'sd1;
        end
        o.raw      = raw;
        o.keep     = y[31] || (ey == 8'hff);
        o.best_nan = (best[30:23] == 8'hff) && (best[22:0] != 23'd0);
        o.lo       = ($signed(11'(ey)) < e);
        o.sh       = 5'd23 - 5'(11'(ey) - e);
        o.e1       = e + 11'sd1;
        o.y        = y;
        o.best     = best;
        return o;
    endfunction

    function automatic logic [31:0] prune_b(input pb_a_t i);
        logic        take;
        logic [32:0] yb;
        if (i.lo) begin
            yb = 33'($unsigned(i.e1)) << 23;
        end else begin
            yb = {1'b0, i.y} + (33'd1 << i.sh);
        end
        take = i.best_nan || (!i.best[31] && (yb[31:0] < i.best));
        if (i.raw || i.keep || (yb >= 33'h07f800000) || !take) begin
            prune_b = i.best;
        end else begin
            prune_b = yb[31:0];
        end
    endfunction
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
            s1_coll_t0 <= coll_ordt[offc_coll_id][0];
            s1_fresh  <= g1_valid && fresh_set[g1_idx];
            s1_rewalk <= g1_valid && rewalk_set[g1_idx];
            x_valid   <= s1_valid;
            if (s1_valid) begin
                sel_q        <= s1_sel;
                sel_1h_q     <= NUM_CTX'(1) << s1_sel;
                fresh_q      <= s1_fresh;
                rewalk_q     <= s1_rewalk;
                t0_le_best_q <= (coll_t0_al <= cs_word.best_t);
                t0_above_q   <= above_floor_al(coll_t0_al);
                t0_before_q  <= before_yld_al(coll_t0_al);
                tri_above_q  <= above_floor_al(trit_al);
                tri_before_q <= before_yld_al(trit_al);
                tri_occl_q   <= (cs_word.yld_t >= trit_al);
                tri_more_q   <= ((cs_word.tri_i + 32'd1) < cs_word.tri_n);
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
                                         restored_q[s1_sel], seed_v_q[s1_sel], seed_t_q[s1_sel]);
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
                coll_hit_q   <= coll_prochit[cs_word.coll_id];
                // only CS_FEED feeds a node's children; a procedural AABB
                // (CS_DISPATCH) past the candidate is not staged anyway
            `ifdef VX_DBG_RTU_NO_PRUNE
                pb_a_q       <= prune_a(1'b1, cs_word.yld_t, cs_word.best_t, cs_word.box_s);
            `elsif VX_DBG_RTU_NO_PRUNE_RTL
                pb_a_q       <= prune_a(1'b1, cs_word.yld_t, cs_word.best_t, cs_word.box_s);
            `else
                pb_a_q       <= prune_a(cs_word.cstate != CS_FEED, cs_word.yld_t, cs_word.best_t, cs_word.box_s);
            `endif
                coll_t0_q    <= s1_coll_t0;
                coll_cnt_q   <= coll_ordcnt [cs_word.coll_id];
            end
        end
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

    // ═══════════════════════ box collector ════════════════════════════
    // The one read-modify-write an async producer performs: box results stream
    // back one child per cycle and are insertion-sorted (t-ascending) into a
    // small tagged entry pool instead of a per-context array.

    wire [COLL_IDW-1:0] coll_alloc_idx;
    wire                coll_alloc_ok;
    VX_priority_encoder #(
        .N (COLL_SIZE)
    ) coll_alloc_enc (
        .data_in    (~coll_busy),
        `UNUSED_PIN (onehot_out),
        .index_out  (coll_alloc_idx),
        .valid_out  (coll_alloc_ok)
    );

    // ── box PE (BVH only) ─────────────────────────────────────────────
    wire        box_feed, box_feed_raw;
    wire        box_valid_out, box_hit;
    wire [31:0] box_t_near;
    wire [31:0] box_t_near_pre;
    wire [COLL_IDW+32-1:0] box_tag_out;
    wire [COLL_IDW+32-1:0] box_tag_pre;
    wire [COLL_IDW-1:0]    box_coll     = box_tag_out[COLL_IDW+32-1 : 32];
    wire [31:0]            box_childoff = box_tag_out[31:0];
    wire [IDXW-1:0]        feed_ci      = word_q.feed_idx[IDXW-1:0];

    if (!FLAT) begin : g_box_pe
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
            .valid_out (box_valid_out),
            .tag_out   (box_tag_out),
            .tag_out_pre (box_tag_pre),
            .hit       (box_hit),
            .t_near    (box_t_near),
            .t_near_pre (box_t_near_pre)
        );
    end else begin : g_no_box_pe
        assign box_valid_out = 1'b0;
        assign box_hit       = 1'b0;
        assign box_t_near    = '0;
        assign box_t_near_pre = '0;
        assign box_tag_out   = '0;
        assign box_tag_pre   = '0;
        `UNUSED_VAR ({box_feed, box_feed_raw, feed_ci, walk_inv_d, box_tmax_q})
        `UNUSED_VAR ({leaf_v0, leaf_v1, leaf_geom, leaf_prim, leaf_flags, leaf_count})
        `UNUSED_VAR ({node, node_kind, node_lines, leaf_lines, stacktop_q, pathv_q})
    end

    // Row decode for the collector write, registered off the early tag.
    wire [COLL_IDW-1:0] box_coll_pre = box_tag_pre[COLL_IDW+32-1 : 32];
    reg [COLL_SIZE-1:0] box_coll_hot;
    always @(posedge clk) begin
        if (reset) begin
            box_coll_hot <= '0;
        end else begin
            box_coll_hot <= COLL_SIZE'(1) << box_coll_pre;
        end
    end

    // The child offset's zero test is taken a cycle ahead off the early tag
    // (box_tag_out is box_tag_pre one stage later), so the result's hit alone
    // gates the collector write enables.
    reg box_off_nz;
    always @(posedge clk) begin
        box_off_nz <= (box_tag_pre[31:0] != 32'd0);
    end
    wire coll_pushable = box_hit && box_off_nz;

    // Insertion t-compares, taken a cycle ahead off the PE's early row and
    // t_near: each entry of that row, and the result landing now, against the
    // next result's t. If the result landing now inserts into the same row, the
    // registered select picks the compare of the entry each slot shifts to.
    wire [NODE_W-1:0] ins_t_le;
    if (RTU_BVH_WIDTH != 0) begin : g_ins_pre
        reg [NODE_W-1:0] pre_le_q;
        reg              new_le_q;
        reg [NODE_W-1:0] take_new_q;
        reg [NODE_W-1:0] take_prev_q;

        for (genvar oc = 0; oc < NODE_W; ++oc) begin : g_le_sel
            localparam PREV = (oc != 0) ? (oc - 1) : 0;
            assign ins_t_le[oc] = take_new_q[oc]  ? new_le_q
                                : take_prev_q[oc] ? pre_le_q[PREV]
                                                  : pre_le_q[oc];
        end

        wire [NODE_W-1:0][31:0]   pre_ordt   = coll_ordt[box_coll_pre];
        wire [RTU_CHILD_BITS-1:0] pre_ordcnt = coll_ordcnt[box_coll_pre];
        wire pre_fwd  = box_valid_out && (box_coll == box_coll_pre);
        wire pre_proc = coll_proc[box_coll_pre];
        wire fwd_proc = pre_fwd && pre_proc;
        wire fwd_ins  = pre_fwd && ~pre_proc && coll_pushable;

        // this cycle's insertion into the forwarded row
        wire [NODE_W-1:0] cur_le;
        for (genvar oc = 0; oc < NODE_W; ++oc) begin : g_cur_le
            assign cur_le[oc] = (RTU_CHILD_BITS'(oc) < pre_ordcnt) && ins_t_le[oc];
        end

        wire [NODE_W-1:0] pre_le, take_new, take_prev;
        for (genvar oc = 0; oc < NODE_W; ++oc) begin : g_pre_le
            localparam PREV = (oc != 0) ? (oc - 1) : 0;
            wire cur_here  = ~cur_le[oc] && ((oc == 0) || cur_le[PREV]);
            wire cur_shift = (oc != 0) && ~cur_le[PREV];
            assign take_new[oc]  = ((oc == 0) && fwd_proc) || (fwd_ins && cur_here);
            assign take_prev[oc] = fwd_ins && cur_shift;
            assign pre_le[oc]    = (pre_ordt[oc] <= box_t_near_pre);
        end

        always @(posedge clk) begin
            pre_le_q    <= pre_le;
            new_le_q    <= (box_t_near <= box_t_near_pre);
            take_new_q  <= take_new;
            take_prev_q <= take_prev;
        end
    end else begin : g_no_ins_pre
        assign ins_t_le = '0;
        `UNUSED_VAR ({box_t_near_pre, box_coll_pre})
    end

    // ── tri PE ────────────────────────────────────────────────────────
    wire tri_feed;
    VX_rtu_tri_pe #(
        .TAG_WIDTH (CTX_TAG_W)
    ) tri_pe (
        .clk         (clk),
        .reset       (reset),
        .enable      (1'b1),
        .valid_in    (tri_feed),
        .tag_in      (sel_q),
        .origin      (walk_ro),
        .dir         (walk_rd),
        .v0          (ltri_v0),
        .v1          (ltri_v1),
        .v2          (ltri_v2),
        .t_min       (ray_q.t_min),
        // the interval shrinks to the committed hit: only a strictly nearer
        // hit is reported, so on equal t the first one found stays
        .t_max       (word_q.best_t),
        .valid_out   (tri_valid_out),
        .tag_out     (tri_tag_out),
        .hit         (tri_hit),
        .t           (tri_t),
        .u           (tri_u),
        .v           (tri_v),
        .back_facing (tri_back)
    );

    // ── xform PE: world -> object ray, fed straight off the record ────
    wire xform_feed;
    VX_rtu_xform #(
        .TAG_WIDTH (CTX_TAG_W)
    ) xform_pe (
        .clk       (clk),
        .reset     (reset),
        .enable    (1'b1),
        .valid_in  (xform_feed),
        .tag_in    (sel_q),
        .xform     (inst_xform_w),
        .ro        (ray_q.origin),
        .rd        (ray_q.dir),
        .valid_out (xform_valid_out),
        .tag_out   (xform_tag_out),
        .obj_ro    (xform_obj_o),
        .obj_rd    (xform_obj_d)
    );

    // ── reciprocal datapath: pipelined, one axis per issue ────────────
    wire [1:0]  recip_axis;
    wire [31:0] recip_din = recip_obj ? word_q.obj_d[recip_axis] : ray_q.dir[recip_axis];
    if (!FLAT) begin : g_recip_pe
        wire [1:0]  recip_axis_out;
        wire [31:0] recip_result;
        VX_rtu_recip recip (
            .clk    (clk),
            .reset  (reset),
            .enable (1'b1),
            .x      (recip_din),
            .result (recip_result)
        );
        VX_shift_register #(
            .DATAW  (1 + CTX_TAG_W + 2 + 1),
            .RESETW (1),
            .DEPTH  (`VX_FP_RCP_LATENCY)
        ) recip_tags (
            .clk      (clk),
            .reset    (reset),
            .enable   (1'b1),
            .data_in  ({recip_issue, sel_q, recip_axis, recip_axis == 2'd2}),
            .data_out ({recip_valid_out, recip_tag_out, recip_axis_out, recip_last_out})
        );
        VX_dp_ram #(
            .DATAW    (96),
            .SIZE     (NUM_CTX),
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
            .raddr (g1_idx),
            .rdata (recip_rdata)
        );
    end else begin : g_no_recip_pe
        assign recip_valid_out = 1'b0;
        assign recip_last_out  = 1'b0;
        assign recip_tag_out   = '0;
        assign recip_rdata     = '0;
        `UNUSED_VAR ({recip_issue, recip_obj, recip_din, recip_q})
    end

    // ═══════════════════════ commit engine ════════════════════════════
    // Serializes hit commits and candidate stagings into the window store:
    // one field-row per cycle, per-lane write enable.
    localparam [1:0] CK_HIT  = 2'd0,  // committed opaque hit: the 7 hit rows
                     CK_YLDA = 2'd1,  // any-hit candidate: 7 yld rows + sbt
                     CK_YLDP = 2'd2;  // IS candidate: t/u/v/prim/inst/geom/cust + sbt (+ obj ray)

    typedef struct packed {
        logic [1:0]                 kind;
        logic [CTX_TAG_W-1:0]       ctx;
        logic [RTU_CB_SBT_BITS-1:0] sbt;
        logic [31:0]                t, u, v, prim, inst, geom, cust;
        logic                       objv;   // candidate inside a BLAS: stage obj
        logic [5:0][31:0]           obj;    // its object ray: o.xyz, d.xyz
        logic [31:0]                ko;     // candidate key: its record offset
    } commit_t;

    wire     cf_push, cf_pop, cf_empty, cf_full;
    commit_t cf_din;
    wire [$bits(commit_t)-1:0] cf_dout_w;
    commit_t cf_dout;
    assign cf_dout = commit_t'(cf_dout_w);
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

    // commit engine sequencing (one row per granted cycle)
    reg  [3:0] ce_step;
    wire       ce_active = ~cf_empty;
    wire [SLOT_W-1:0]    ce_slot = SLOT_W'(32'(cf_dout.ctx) / NUM_LANES);
    wire [NUM_LANES-1:0] ce_lane = NUM_LANES'(1) << (32'(cf_dout.ctx) % NUM_LANES);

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
        base    = (cf_dout.kind == CK_HIT) ? RTU_WS_WORD_BITS'(RTU_WS_HIT_BASE)
                                           : RTU_WS_WORD_BITS'(RTU_WS_YLD_BASE);
        ce_word = base + RTU_WS_WORD_BITS'(32'(ce_step));
        ce_data = 32'd0;
        ce_last = 1'b0;
        case (ce_step)
            4'd0: ce_data = cf_dout.t;
            4'd1: ce_data = cf_dout.u;
            4'd2: ce_data = cf_dout.v;
            4'd3: ce_data = cf_dout.prim;
            4'd4: ce_data = cf_dout.inst;
            4'd5: ce_data = cf_dout.geom;
            4'd6: begin
                ce_data = cf_dout.cust;
                ce_last = (cf_dout.kind == CK_HIT);
            end
            4'd7: begin
                ce_word = RTU_WS_WORD_BITS'(RTU_WS_YLD_SBT);
                ce_data = 32'(cf_dout.sbt);
            end
            4'd8: begin
                ce_word = RTU_WS_WORD_BITS'(RTU_WS_YLD_KO);
                ce_data = cf_dout.ko;
                ce_last = ~cf_dout.objv;
            end
            default: begin // 9..14: object ray
                ce_word = RTU_WS_WORD_BITS'(RTU_WS_YLD_OBJ) + RTU_WS_WORD_BITS'(32'(ce_step) - 9);
                ce_data = cf_dout.obj[3'(32'(ce_step) - 9)];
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
    wire ce_idle = cf_empty;

    // the per-lane flags slot by slot: a slot's lanes are one slot-indexed select
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] yld_s = yld_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] hit_s = hit_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] ans_s = ans_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] tfirst_s = tfirst_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] chs_en_s = chs_en_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0] prs_s = prs_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0][RTU_CB_ACTION_BITS-1:0] act_s = act_q;
    wire [NUM_SLOTS-1:0][NUM_LANES-1:0][RTU_CB_TYPE_BITS-1:0] cbtype_s = cbtype_q;

    // per-slot completion / finalise conditions (combinational on hot bits)
    wire [NUM_CTX-1:0] ctx_active = mask_q & ~done_q;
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
        for (genvar j = 0; j < NUM_LANES; ++j) begin : g_lanes
            localparam [CTX_TAG_W-1:0] CTX = CTX_TAG_W'({SLOT_W'(s), LANE_IDX_W'(j)});
            assign slot_chs_mask[s][j]  = chs_en_q[CTX] && live_q[CTX] && !yld_q[CTX] && hit_q[CTX];
            assign slot_miss_mask[s][j] = miss_en_q[CTX] && live_q[CTX] && !yld_q[CTX] && !hit_q[CTX];
        end
        assign slot_fin_work[s] = | (slot_chs_mask[s] | slot_miss_mask[s]);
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
    reg [NUM_CTX-1:0]   rw_ok_q;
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
    for (genvar i = 0; i < NUM_CTX; ++i) begin : g_rw_ok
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

    assign cf_pop = ce_wr_gnt && ce_last;

    always_ff @(posedge clk) begin
        if (reset) begin
            ce_step <= '0;
        end else if (ce_wr_gnt) begin
            ce_step <= ce_last ? 4'd0 : (ce_step + 4'd1);
        end
    end

    // ═══════════════════════ EXEC: the context FSM ════════════════════
    // Effective word (word_eff), formed at ALIGN: a context's ray row, restore
    // and resume seed do not change while it is in the pipeline.
    ctx_state_t word_x;
    assign word_x = wordx_q;
    `RUNTIME_ASSERT(~x_valid || (wordx_q == word_eff(fresh_q, rewalk_q, word_q, ray_q.t_max,
                                                       restored_q[sel_q], seed_v_q[sel_q], seed_t_q[sel_q])),
        ("%t: rtu effective word formed at align out of step with exec", $time))

    // Candidate order: ascending (t, key), key = {instance id, record offset}.
    // A candidate is staged only above the floor and ahead of the staged one.
    wire [31:0] cand_ki = word_q.in_blas ? word_q.inst_id : 32'd0;
    wire yld_sel = yld_q[sel_q];
    `RUNTIME_ASSERT(~x_valid || (sel_1h_q == (NUM_CTX'(1) << sel_q)),
        ("%t: rtu lane decode out of step with the selected lane", $time))

    // EXEC outcome (combinational)
    ctx_state_t word_n;
    reg         wake_self;
    reg         exec_done;
    reg         exec_hit_set;
    reg         exec_yld_set;
    reg         exec_yld_clr;
    reg [RTU_CB_TYPE_BITS-1:0] exec_cbtype;
    reg         exec_objv;
    reg         mem_issue;
    reg [LB-1:0] mem_fslot;
    reg         box_feed_r, box_raw_r, tri_feed_r, xform_feed_r;
    reg         recip_issue_r, recip_obj_r;
    reg         coll_alloc_r;
    reg         coll_free_r;
    reg         cf_push_r;
    commit_t    cf_din_r;
    reg         sp_inc, sp_dec;
    reg         sp_clr;
    reg         stk_wr_r;
    reg [STK_ENTW-1:0] stk_wdata_r;
    reg         path_wr_r;
    reg [LVLW-1:0]  path_wlvl_r;
    reg [PATHW-1:0] path_wdata_r;

    // The issue block below reads the grant only where it has just set
    // mem_issue, so it uses mem_grant: reading mem_fire would feed its own
    // output back into itself (a combinational loop to Verilator).
    wire mem_grant = x_valid && mem_req_ready;
    wire mem_fire  = mem_grant && mem_issue;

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
    wire [LVLW-1:0]           stk_top_lvl  = stacktop_q[STK_ENTW-1 -: LVLW];
    wire [RTU_CHILD_BITS-1:0] stk_top_rank = stacktop_q[32 +: RTU_CHILD_BITS];

    always @(*) begin
        word_n        = word_x;
        wake_self     = 1'b0;
        exec_done     = 1'b0;
        exec_hit_set  = 1'b0;
        exec_yld_set  = 1'b0;
        exec_yld_clr  = 1'b0;
        exec_cbtype   = '0;
        exec_objv     = 1'b0;
        mem_issue     = 1'b0;
        mem_fslot     = '0;
        box_feed_r    = 1'b0;
        box_raw_r     = 1'b0;
        tri_feed_r    = 1'b0;
        xform_feed_r  = 1'b0;
        recip_issue_r = 1'b0;
        recip_obj_r   = 1'b0;
        coll_alloc_r  = 1'b0;
        coll_free_r   = 1'b0;
        cf_push_r     = 1'b0;
        cf_din_r      = '0;
        sp_inc        = 1'b0;
        sp_dec        = 1'b0;
        sp_clr        = 1'b0;
        stk_wr_r      = 1'b0;
        stk_wdata_r   = '0;
        path_wr_r     = 1'b0;
        path_wlvl_r   = '0;
        path_wdata_r  = '0;

        cf_din_r.ctx = sel_q;

        case (word_x.cstate)
        CS_SETUP: begin
            recip_issue_r = 1'b1;
            if (word_x.setup_axis == 2'd2) begin
                word_n.cstate = CS_SETUP_WT;
            end else begin
                word_n.setup_axis = word_x.setup_axis + 2'd1;
                wake_self = 1'b1;
            end
        end
        CS_SETUP_WT: begin
            word_n.inv_d  = recip_q;
            word_n.cstate = CS_HDR_REQ;
            wake_self     = 1'b1;
        end
        CS_HDR_REQ: begin
            mem_issue = 1'b1;
            if (mem_grant) begin
                word_n.cstate = CS_HDR_WAIT;
            end else begin
                wake_self = 1'b1;
            end
        end
        CS_HDR_WAIT: begin
            if (FLAT) begin
                // flat (TLAS) scene: header word0 = instance count
                if (hdr_count == 32'd0) begin
                    word_n.cstate = CS_DONE;
                    exec_done     = 1'b1;
                end else begin
                    word_n.inst_cnt  = hdr_count;
                    word_n.inst_idx  = '0;
                    word_n.inst_base = 32'(RTU_SCENE_HDR_BYTES);
                    word_n.cur_off   = 32'(RTU_SCENE_HDR_BYTES);
                    word_n.cstate    = CS_INST_REQ;
                    wake_self        = 1'b1;
                end
            end else begin
                word_n.cur_off  = f_aligned[RTU_SCENE_OFF_ROOT*8 +: 32];
                word_n.root_off = f_aligned[RTU_SCENE_OFF_ROOT*8 +: 32];
                word_n.cstate   = CS_REQ0;
                wake_self       = 1'b1;
            end
        end
        CS_REQ0: begin
            mem_issue = 1'b1;
            if (mem_grant) begin
                word_n.cstate = CS_RSP0;
            end else begin
                wake_self = 1'b1;
            end
        end
        CS_RSP0: begin
            if (node_kind == RTU_KIND_INTERNAL) begin
                word_n.f_total = node_lines;
                if (node_lines == LB'(1)) begin
                    word_n.cstate = CS_DISPATCH;
                end else begin
                    word_n.f_idx  = LB'(1);
                    word_n.cstate = CS_REQN;
                end
                wake_self = 1'b1;
            end else if ((node_kind == RTU_KIND_LEAF_TRI)
                      || (node_kind == RTU_KIND_LEAF_PROC)
                      || (node_kind == RTU_KIND_LEAF_INST)) begin
                word_n.f_total = leaf_lines;
                if (leaf_lines == LB'(1)) begin
                    word_n.cstate = CS_DISPATCH;
                end else begin
                    word_n.f_idx  = LB'(1);
                    word_n.cstate = CS_REQN;
                end
                wake_self = 1'b1;
            end else begin
                word_n.cstate = CS_POP;
                wake_self     = 1'b1;
            end
        end
        CS_REQN: begin
            mem_issue = 1'b1;
            mem_fslot = word_x.f_idx;
            if (mem_grant) begin
                word_n.cstate = CS_RSPN;
            end else begin
                wake_self = 1'b1;
            end
        end
        CS_RSPN: begin
            if ((word_x.f_idx + LB'(1)) == word_x.f_total) begin
                word_n.cstate = CS_DISPATCH;
            end else begin
                word_n.f_idx  = word_x.f_idx + LB'(1);
                word_n.cstate = CS_REQN;
            end
            wake_self = 1'b1;
        end
        CS_DISPATCH: begin
            if (node_kind == RTU_KIND_INTERNAL && node.n_children != '0) begin
                word_n.box_s = node_box_s;
                if (coll_alloc_ok) begin
                    coll_alloc_r    = 1'b1;
                    word_n.coll_id  = coll_alloc_idx;
                    word_n.feed_idx = '0;
                    word_n.cstate   = CS_FEED;
                end
                wake_self = 1'b1;   // retries while no collector entry is free
            end else if (node_kind == RTU_KIND_LEAF_TRI) begin
                word_n.prim_base = leaf_prim;
                word_n.geom_r    = leaf_geom;
                word_n.tri_n     = 32'(leaf_count);
                word_n.tri_i     = '0;
                if (leaf_count == 8'd0) begin
                    word_n.cstate = CS_POP;
                end else begin
                    word_n.cur_off = leaf_off_q;
                    word_n.cstate  = CS_LTRI_REQ0;
                end
                wake_self = 1'b1;
            end else if (node_kind == RTU_KIND_LEAF_PROC && proc_cull) begin
                word_n.cstate = CS_POP;
                wake_self     = 1'b1;
            end else if (node_kind == RTU_KIND_LEAF_PROC) begin
                if (coll_alloc_ok) begin
                    coll_alloc_r     = 1'b1;
                    box_raw_r        = 1'b1;   // the raw AABB is fed this pass
                    word_n.coll_id   = coll_alloc_idx;
                    word_n.prim_base = leaf_prim;
                    word_n.geom_r    = (leaf_geom & `VX_RT_HIT_GEOMETRY_MASK)
                                     | (proc_opaque ? `VX_RT_HIT_OPAQUE : 32'd0);
                    word_n.proc_sbt  = RTU_CB_SBT_BITS'((leaf_flags >> RTU_TRI_SBT_IDX_SHIFT)
                                                        & RTU_TRI_SBT_IDX_MASK);
                    word_n.cstate    = CS_PROC_WAIT;
                end else begin
                    wake_self = 1'b1;
                end
            end else if (node_kind == RTU_KIND_LEAF_INST && leaf_count != 8'd0) begin
                // a restart following its path resumes at the recorded instance
                word_n.inst_cnt   = {24'd0, leaf_count};
                word_n.inst_idx   = inst_start;
                word_n.inst_base  = leaf_off_q;
                word_n.blas_floor = sp_q;
                word_n.ilvl       = word_x.lvl + LVLW'(1);
                word_n.cur_off    = inst_off_q;
                word_n.cstate     = CS_INST_REQ;
                wake_self         = 1'b1;
            end else begin
                word_n.cstate = CS_POP;
                wake_self     = 1'b1;
            end
        end
        CS_FEED: begin
            box_feed_r = 1'b1;
            if (word_x.feed_idx == last_child) begin
                word_n.cstate = CS_WAIT;
            end else begin
                word_n.feed_idx = word_x.feed_idx + RTU_CHILD_BITS'(1);
                wake_self = 1'b1;
            end
        end
        CS_WAIT: begin
            // woken by the collector: this node's ordering is complete. The
            // walk descends into the nearest child, or, restarting, into the
            // child its path names; nearer children were visited before.
            if (word_x.follow && (coll_cnt_q <= follow_rank)) begin
                // that child (and every farther one) is culled by now
                word_n.follow = 1'b0;
                coll_free_r   = 1'b1;
                word_n.cstate = CS_POP;
            end else begin
                word_n.dsc      = word_x.follow ? follow_rank : RTU_CHILD_BITS'(0);
                word_n.push_ptr = (coll_cnt_q == RTU_CHILD_BITS'(0))
                                ? RTU_CHILD_BITS'(0)
                                : (coll_cnt_q - RTU_CHILD_BITS'(1));
                word_n.cstate   = CS_PUSH;
            end
            wake_self = 1'b1;
        end
        CS_PUSH: begin
            if (word_x.push_ptr != word_x.dsc) begin
                if (sp_q != RTU_STACK_BITS'(RTU_STACK_DEPTH)) begin
                    stk_wr_r    = 1'b1;
                    stk_wdata_r = {word_x.lvl + LVLW'(1), word_x.push_ptr,
                                   coll_ordoff[word_x.coll_id][word_x.push_ptr[IDXW-1:0]]
                                   & RTU_CHILD_OFF_MASK};
                    sp_inc      = 1'b1;
                end else begin
                    // dropped: pushes run farthest first, so the last one
                    // dropped is the nearest
                    word_n.ovf     = 1'b1;
                    word_n.nd_lvl  = word_x.lvl + LVLW'(1);
                    word_n.nd_rank = word_x.push_ptr;
                end
                word_n.push_ptr = word_x.push_ptr - RTU_CHILD_BITS'(1);
                wake_self = 1'b1;
            end else if (coll_cnt_q != RTU_CHILD_BITS'(0)) begin
                word_n.cur_off = coll_ordoff[word_x.coll_id][word_x.dsc[IDXW-1:0]]
                               & RTU_CHILD_OFF_MASK;
                word_n.lvl     = word_x.lvl + LVLW'(1);
                path_wr_r      = 1'b1;
                path_wlvl_r    = word_x.lvl + LVLW'(1);
                path_wdata_r   = PATHW'(word_x.dsc);
                if (word_x.follow && at_trl_q) begin
                    word_n.follow = 1'b0;   // at the dropped child: walk on normally
                end
                coll_free_r    = 1'b1;
                word_n.cstate  = CS_REQ0;
                wake_self      = 1'b1;
            end else begin
                coll_free_r   = 1'b1;
                word_n.cstate = CS_POP;
                wake_self     = 1'b1;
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
                    word_n.yld_t  = coll_t0_q;
                    word_n.yld_ki = cand_ki;
                    word_n.yld_ko = word_x.cur_off;
                    coll_free_r   = 1'b1;
                    word_n.cstate = CS_POP;
                end
                wake_self = 1'b1;   // retries while the commit queue is full
            end else begin
                coll_free_r   = 1'b1;
                word_n.cstate = CS_POP;
                wake_self     = 1'b1;
            end
        end
        CS_LTRI_REQ0: begin
            mem_issue = 1'b1;
            if (mem_grant) begin
                word_n.f_total = tri_rec_lines;
                word_n.cstate  = CS_LTRI_RSP0;
            end else begin
                wake_self = 1'b1;
            end
        end
        CS_LTRI_RSP0: begin
            if (word_x.f_total == LB'(1)) begin
                tri_feed_r       = 1'b1;   // vertices fed straight off the image
                word_n.tri_flags = ltri_flags;
                word_n.cstate    = CS_TRI_WAIT;
            end else begin
                word_n.f_idx  = LB'(1);
                word_n.cstate = CS_LTRI_REQN;
                wake_self     = 1'b1;
            end
        end
        CS_LTRI_REQN: begin
            mem_issue = 1'b1;
            mem_fslot = word_x.f_idx;
            if (mem_grant) begin
                word_n.cstate = CS_LTRI_RSPN;
            end else begin
                wake_self = 1'b1;
            end
        end
        CS_LTRI_RSPN: begin
            if ((word_x.f_idx + LB'(1)) == word_x.f_total) begin
                tri_feed_r       = 1'b1;
                word_n.tri_flags = ltri_flags;
                word_n.cstate    = CS_TRI_WAIT;
            end else begin
                word_n.f_idx  = word_x.f_idx + LB'(1);
                word_n.cstate = CS_LTRI_REQN;
                wake_self     = 1'b1;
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
                    wake_self = 1'b1;
                end else begin
                    cf_push_r     = 1'b1;
                    exec_hit_set  = 1'b1;
                    word_n.best_t  = trit_q;
                    // a closer opaque hit occludes a farther candidate
                    if (yld_sel && tri_occl_q) begin
                        exec_yld_clr = 1'b1;
                    end
                    if (term_first) begin
                        word_n.cstate = CS_DONE;
                        exec_done     = 1'b1;
                    end else if (tri_more_q) begin
                        word_n.tri_i   = tri_i_inc_q;
                        word_n.cur_off = tri_off_inc_q;
                        word_n.cstate  = CS_LTRI_REQ0;
                        wake_self      = 1'b1;
                    end else begin
                        word_n.cstate = CS_POP;
                        wake_self     = 1'b1;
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
                    wake_self = 1'b1;
                end else begin
                    cf_push_r    = 1'b1;
                    exec_yld_set = 1'b1;
                    exec_cbtype  = cls_cbtype;
                    exec_objv    = word_x.in_blas;
                    word_n.yld_t  = trit_q;
                    word_n.yld_ki = cand_ki;
                    word_n.yld_ko = word_x.cur_off;
                    if (tri_more_q) begin
                        word_n.tri_i   = tri_i_inc_q;
                        word_n.cur_off = tri_off_inc_q;
                        word_n.cstate  = CS_LTRI_REQ0;
                    end else begin
                        word_n.cstate = CS_POP;
                    end
                    wake_self = 1'b1;
                end
            end else begin
                if (tri_more_q) begin
                    word_n.tri_i   = tri_i_inc_q;
                    word_n.cur_off = tri_off_inc_q;
                    word_n.cstate  = CS_LTRI_REQ0;
                end else begin
                    word_n.cstate = CS_POP;
                end
                wake_self = 1'b1;
            end
        end
        CS_POP: begin
            if (FLAT) begin
                if (word_x.in_blas) begin
                    word_n.cstate = CS_INST_NEXT;
                    wake_self     = 1'b1;
                end else begin
                    word_n.cstate = CS_DONE;
                    exec_done     = 1'b1;
                end
            end else if (word_x.ovf) begin
                // every node before the dropped child has been visited: start
                // over from the root along its rank path
                word_n.ovf      = 1'b0;
                word_n.follow   = 1'b1;
                word_n.trl_lvl  = word_x.nd_lvl;
                word_n.trl_rank = word_x.nd_rank;
                word_n.in_blas  = 1'b0;
                word_n.lvl      = '0;
                word_n.cur_off  = word_x.root_off;
                sp_clr          = 1'b1;
                word_n.cstate   = CS_REQ0;
                wake_self       = 1'b1;
            end else if (word_x.in_blas && (sp_q == word_x.blas_floor)) begin
                word_n.follow = 1'b0;
                word_n.cstate = CS_INST_NEXT;
                wake_self     = 1'b1;
            end else if (sp_q == '0) begin
                word_n.cstate = CS_DONE;
                exec_done     = 1'b1;
            end else begin
                word_n.follow  = 1'b0;   // popped off a restart's path
                word_n.cur_off = stacktop_q[31:0];
                word_n.lvl     = stk_top_lvl;
                path_wr_r      = 1'b1;
                path_wlvl_r    = stk_top_lvl;
                path_wdata_r   = PATHW'(stk_top_rank);
                sp_dec         = 1'b1;
                word_n.cstate  = CS_REQ0;
                wake_self      = 1'b1;
            end
        end
        CS_INST_REQ: begin
            mem_issue = 1'b1;
            if (mem_grant) begin
                word_n.f_total = inst_lines;
                word_n.cstate  = CS_INST_RSP0;
            end else begin
                wake_self = 1'b1;
            end
        end
        CS_INST_RSP0: begin
            if (word_x.f_total == LB'(1)) begin
                word_n.cstate = CS_INST_RSPN;
            end else begin
                word_n.f_idx  = LB'(1);
                word_n.cstate = CS_INST_REQN;
            end
            wake_self = 1'b1;
        end
        CS_INST_REQN: begin
            mem_issue = 1'b1;
            mem_fslot = word_x.f_idx;
            if (mem_grant) begin
                word_n.cstate = CS_INST_RSPN;
            end else begin
                wake_self = 1'b1;
            end
        end
        CS_INST_RSPN: begin
            if ((word_x.f_total != LB'(1))
             && ((word_x.f_idx + LB'(1)) != word_x.f_total)) begin
                word_n.f_idx  = word_x.f_idx + LB'(1);
                word_n.cstate = CS_INST_REQN;
                wake_self     = 1'b1;
            end else if (inst_culled) begin
                word_n.cstate = CS_INST_NEXT;
                wake_self     = 1'b1;
            end else begin
                xform_feed_r      = 1'b1;   // record fields fed straight off the image
                word_n.blas_base  = inst_blas_base;
                word_n.inst_id    = FLAT ? word_x.inst_idx : inst_id_w;
                word_n.inst_cust  = inst_custom;
                word_n.inst_flags = inst_fl_w;
                word_n.cstate     = CS_XFORM_WT;
            end
        end
        CS_XFORM_WT: begin
            // woken by the xform result: the object ray landed
            word_n.obj_o = xfo_q;
            word_n.obj_d = xfd_q;
            if (FLAT) begin
                // the flat scan runs no box tests: no object reciprocal
                word_n.in_blas = 1'b1;
                word_n.cur_off = 32'(word_x.blas_base);
                word_n.cstate  = CS_BHDR_REQ;
            end else begin
                word_n.setup_axis = 2'd0;
                word_n.cstate     = CS_OBJ_SETUP;
            end
            wake_self = 1'b1;
        end
        CS_OBJ_SETUP: begin
            recip_issue_r = 1'b1;
            recip_obj_r   = 1'b1;
            if (word_x.setup_axis == 2'd2) begin
                word_n.cstate = CS_OBJ_SETUP_WT;
            end else begin
                word_n.setup_axis = word_x.setup_axis + 2'd1;
                wake_self = 1'b1;
            end
        end
        CS_OBJ_SETUP_WT: begin
            word_n.obj_inv_d = recip_q;
            word_n.in_blas   = 1'b1;
            word_n.cur_off   = 32'(RTU_BLAS_ROOT_OFF);
            // the BLAS root sits at the instance level, ranked by its index
            word_n.lvl       = word_x.ilvl;
            path_wr_r        = 1'b1;
            path_wlvl_r      = word_x.ilvl;
            path_wdata_r     = PATHW'(word_x.inst_idx);
            word_n.cstate    = CS_REQ0;
            wake_self        = 1'b1;
        end
        CS_INST_NEXT: begin
            // every instance is scanned: a candidate staged in one instance
            // does not hide a nearer one in a later instance. A restart's
            // path ends at the instance it resumed.
            word_n.in_blas = 1'b0;
            word_n.follow  = 1'b0;
            if (inst_last_q) begin
                if (FLAT) begin
                    word_n.cstate = CS_DONE;
                    exec_done     = 1'b1;
                end else begin
                    word_n.cstate = CS_POP;
                    wake_self     = 1'b1;
                end
            end else begin
                word_n.inst_idx = inst_idx_inc_q;
                word_n.cur_off  = inst_next_off_q;
                word_n.cstate   = CS_INST_REQ;
                wake_self       = 1'b1;
            end
        end
        CS_BHDR_REQ: begin
            mem_issue = 1'b1;
            if (mem_grant) begin
                word_n.cstate = CS_BHDR_WAIT;
            end else begin
                wake_self = 1'b1;
            end
        end
        CS_BHDR_WAIT: begin
            // flat TLAS: BLAS header word0 = triangle count (object space)
            if (hdr_count == 32'd0 || skip_tris) begin
                word_n.cstate = CS_INST_NEXT;
            end else begin
                word_n.tri_n     = hdr_count;
                word_n.tri_i     = '0;
                word_n.prim_base = '0;
                word_n.geom_r    = '0;
                word_n.cur_off   = scene_off_q;
                word_n.cstate    = CS_LTRI_REQ0;
            end
            wake_self = 1'b1;
        end
        default:;   // CS_DONE
        endcase
    end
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
    assign box_feed      = x_valid && box_feed_r;
    assign box_feed_raw  = x_valid && box_raw_r;
    assign tri_feed      = x_valid && tri_feed_r;
    assign xform_feed    = x_valid && xform_feed_r;
    assign recip_issue   = x_valid && recip_issue_r;
    assign recip_obj     = recip_obj_r;
    assign recip_axis    = word_x.setup_axis;
    assign cf_push       = x_valid && cf_push_r;
    assign cf_din        = cf_din_r;
    // EXEC writes its context's word; a restored context's word goes in when
    // EXEC has nothing to write
    assign ctx_load_ready = ~x_valid;
    ctx_state_t ctx_load_word;
    always @(*) begin
        ctx_load_word        = '0;
        ctx_load_word.yld_t  = ctx_load_yld_t;
        ctx_load_word.yld_ki = ctx_load_yld_ki;
        ctx_load_word.yld_ko = ctx_load_yld_ko;
    end
    assign cs_wr         = x_valid || ctx_load_valid;
    assign cs_wdata      = x_valid ? word_n : ctx_load_word;
    assign cs_waddr      = x_valid ? sel_q : ctx_load_ctx;
    assign stk_wr        = x_valid && stk_wr_r;
    assign stk_wdata     = stk_wdata_r;
    assign path_wr       = x_valid && path_wr_r;
    `RUNTIME_ASSERT(~(x_valid && path_wr_r && (path_wlvl_r == '0) && (word_x.cstate == CS_PUSH)),
        ("%t: rtu walk deeper than %0d levels", $time, (1 << LVLW) - 1))
    // box_tmax_q is sampled off the stored word, which a fresh or re-walk pass
    // replaces with its template
    `RUNTIME_ASSERT(~(x_valid && (box_feed_r || box_raw_r) && (fresh_q || rewalk_q)),
        ("%t: rtu box fed on a walk's first pass", $time))
    assign path_wlvl     = path_wlvl_r;
    assign path_wdata    = path_wdata_r;

`ifdef PERF_ENABLE
    assign perf_events.box_test = box_feed || box_feed_raw;
    assign perf_events.tri_test = tri_feed;
`endif
    assign mem_req_valid = x_valid && mem_issue;
    // structaddr_q + (mem_fslot << RTU_LINE_SEL_BITS), with the slot (decided
    // late by the state) added into its own few bits only; the bits above take
    // that carry by a select of themselves or their increment, both ready early.
    localparam FS_LO = RTU_LINE_SEL_BITS + LB;
    wire [LB:0]          fs_sum = {1'b0, structaddr_q[RTU_LINE_SEL_BITS +: LB]} + (LB+1)'(mem_fslot);
    wire [ADDRW-FS_LO-1:0] fs_hi  = structaddr_q[ADDRW-1:FS_LO];
    wire [ADDRW-FS_LO-1:0] fs_hi1 = fs_hi + (ADDRW-FS_LO)'(1);
    assign mem_req_addr  = {(fs_sum[LB] ? fs_hi1 : fs_hi), fs_sum[LB-1:0], structaddr_q[RTU_LINE_SEL_BITS-1:0]};
    `RUNTIME_ASSERT(mem_req_addr == (structaddr_q + (ADDRW'(mem_fslot) << RTU_LINE_SEL_BITS)),
        ("%t: *** %s: split request address disagrees with the sum", $time, INSTANCE_ID))
    assign mem_req_tag   = sel_q;

    // ═══════════════════════ hot-state update ═════════════════════════
    // The wake vector's next state, fed to the SELECT arbiter. Wake events
    // take priority over the in-flight grant's clear. The two deep sources
    // (EXEC self-wake, box-collection wake) are registered before joining
    // the vector; the long-latency event wakes enter combinationally.
    reg                 wake_self_r;
    reg [CTX_TAG_W-1:0] wake_self_ctx_r;
    reg                 box_wake_r;
    reg [CTX_TAG_W-1:0] box_wake_ctx_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            wake_self_r <= 1'b0;
            box_wake_r  <= 1'b0;
        end else begin
            wake_self_r     <= x_valid && wake_self;
            wake_self_ctx_r <= sel_q;
            box_wake_r      <= box_valid_out
                            && (coll_proc[box_coll] || (coll_cnt[box_coll] == coll_last[box_coll]));
            box_wake_ctx_r  <= coll_ctx[box_coll];
        end
    end

    // the contexts a resume re-walks (bw_job_done's RES commit)
    wire [NUM_CTX-1:0] rewalk_wake = (bw_job_done && bw_is_res)
        ? (NUM_CTX'(res_rewalk) << (32'(bw_slot) * NUM_LANES)) : NUM_CTX'(0);

    wire [NUM_CTX-1:0] rdy_wake_mask =
        ((ray_wr_valid && ~ray_wr_restore)  ? NUM_CTX'(1) << ray_wr_ctx     : NUM_CTX'(0))
      | (mem_rsp_valid                      ? NUM_CTX'(1) << mem_rsp_tag    : NUM_CTX'(0))
      | (tri_valid_out                      ? NUM_CTX'(1) << tri_tag_out    : NUM_CTX'(0))
      | (xform_valid_out                    ? NUM_CTX'(1) << xform_tag_out  : NUM_CTX'(0))
      | ((recip_valid_out && recip_last_out) ? NUM_CTX'(1) << recip_tag_out : NUM_CTX'(0))
      | (box_wake_r                         ? NUM_CTX'(1) << box_wake_ctx_r : NUM_CTX'(0))
      | (wake_self_r                        ? NUM_CTX'(1) << wake_self_ctx_r : NUM_CTX'(0))
      | rewalk_wake;

    assign rdy_next = (rdy_set & ~g1_onehot) | rdy_wake_mask;

    // per-context stack pointer and path level, written on each EXEC outcome
    wire sp_rst = fresh_q || rewalk_q || sp_clr;
    assign sp_wr     = ~reset && x_valid && (sp_rst || sp_inc || sp_dec);
    assign sp_wdata  = sp_rst ? '0 : (sp_inc ? (sp_q + RTU_STACK_BITS'(1)) : (sp_q - RTU_STACK_BITS'(1)));
    assign lvl_wr    = ~reset && x_valid;
    assign lvl_wdata = word_n.lvl;

    VX_dp_ram #(
        .DATAW  (RTU_STACK_BITS),
        .SIZE   (NUM_CTX),
        .LUTRAM (1)
    ) sp_s1_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (sp_wr),
        .wren  (1'b1),
        .waddr (sel_q),
        .wdata (sp_wdata),
        .raddr (s1_sel),
        .rdata (sp_s1_rdata)
    );

    // The picked slot's lanes of rdy_next, decoded against the registered pick
    // directly so the slot select adds no level ahead of the arbiter.
    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_rdy_next_sel
        wire [CTX_TAG_W-1:0] me = CTX_TAG_W'({sel_slot, LANE_IDX_W'(l)});
        assign rdy_next_sel[l] = (rdy_set[me] && ~g1_onehot[me])
            || (ray_wr_valid && ~ray_wr_restore && (ray_wr_ctx == me))
            || (mem_rsp_valid && (mem_rsp_tag == me))
            || (tri_valid_out && (tri_tag_out == me))
            || (xform_valid_out && (xform_tag_out == me))
            || (recip_valid_out && recip_last_out && (recip_tag_out == me))
            || (box_wake_r && (box_wake_ctx_r == me))
            || (wake_self_r && (wake_self_ctx_r == me))
            || rewalk_wake[me];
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
                chs_en_q[ray_wr_ctx]  <= ((ray_wr_flags & 16'(`VX_RT_FLAG_ENABLE_CHS)) != 0)
                                      && ((ray_wr_flags & 16'(`VX_RT_FLAG_SKIP_CLOSEST_HIT)) == 0);
                miss_en_q[ray_wr_ctx] <= ((ray_wr_flags & 16'(`VX_RT_FLAG_ENABLE_MISS)) != 0);
                tfirst_q[ray_wr_ctx]  <= ((ray_wr_flags & 16'(`VX_RT_FLAG_TERMINATE_ON_FIRST_HIT)) != 0);
                prs_q[ray_wr_ctx]     <= ray_wr_restore;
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
            if (x_valid && (wordx_q.cstate == CS_PROC_WAIT)) begin
                prs_q[sel_q] <= 1'b1;
            end

            // EXEC outcomes
            if (x_valid) begin
                fresh_set[sel_q]  <= 1'b0;
                rewalk_set[sel_q] <= 1'b0;
                if (mem_fire) begin
                    f_slot_q[sel_q] <= mem_fslot;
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
                            if (res_rewalk[k]) begin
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
    for (genvar i = 0; i < NUM_CTX; ++i) begin : g_ctx_upd
        localparam SLOT = i / NUM_LANES;
        localparam LANE = i % NUM_LANES;
        wire clear_i = slot_clear_valid && (slot_clear_slot == SLOT_W'(SLOT));
        wire load_i  = slot_load_valid && (slot_load_slot == SLOT_W'(SLOT));
        wire start_i = slot_start_valid && (slot_start_slot == SLOT_W'(SLOT));
        wire ray_i   = ray_wr_valid && (ray_wr_ctx == CTX_TAG_W'(i));
        wire exec_i  = x_valid && sel_1h_q[i];
        wire res_i   = bw_job_done && (bw_slot == SLOT_W'(SLOT)) && bw_is_res;
        always_ff @(posedge clk) begin
            if (reset) begin
                done_q[i]     <= 1'b0;
                hit_q[i]      <= 1'b0;
                seed_v_q[i]   <= 1'b0;
                restored_q[i] <= 1'b0;
            end else begin
                if (res_i && res_rewalk[LANE]) begin
                    done_q[i] <= 1'b0;
                end else if (exec_i && exec_done) begin
                    done_q[i] <= 1'b1;
                end else if (start_i) begin
                    done_q[i] <= ~slot_start_mask[LANE];
                end else if (load_i || clear_i) begin
                    done_q[i] <= 1'b1;
                end
                if (res_i && bw_copy_mask[LANE]) begin
                    hit_q[i] <= 1'b1;
                end else if (exec_i && exec_hit_set) begin
                    hit_q[i] <= 1'b1;
                end else if (start_i) begin
                    hit_q[i] <= 1'b0;
                end else if (load_i) begin
                    hit_q[i] <= slot_load_hit[LANE];
                end
                if (res_i && bw_copy_mask[LANE]) begin
                    seed_v_q[i] <= 1'b1;
                end else if (exec_i && rewalk_q) begin
                    seed_v_q[i] <= 1'b0;
                end else if (start_i) begin
                    seed_v_q[i] <= 1'b0;
                end else if (load_i) begin
                    seed_v_q[i] <= slot_load_hit[LANE];
                end
                if (exec_i && rewalk_q) begin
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
    for (genvar i = 0; i < NUM_CTX; ++i) begin : g_yld_upd
        localparam SLOT = i / NUM_LANES;
        localparam LANE = i % NUM_LANES;
        wire clear_i = slot_clear_valid && (slot_clear_slot == SLOT_W'(SLOT));
        wire load_i  = slot_load_valid && (slot_load_slot == SLOT_W'(SLOT));
        wire start_i = slot_start_valid && (slot_start_slot == SLOT_W'(SLOT));
        wire exec_i  = x_valid && sel_1h_q[i];
        wire bw_i    = bw_job_done && (bw_slot == SLOT_W'(SLOT));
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
                end else if (exec_i && exec_yld_clr) begin
                    yld_q[i] <= 1'b0;
                end else if (exec_i && exec_yld_set) begin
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
                end else if (exec_i && exec_yld_set) begin
                    cbtype_q[i] <= exec_cbtype;
                end else if (load_i) begin
                    cbtype_q[i] <= slot_load_cbtype[LANE];
                end
                if (chs_i || miss_i) begin
                    objv_q[i] <= 1'b0;
                end else if (exec_i && exec_yld_set) begin
                    objv_q[i] <= exec_objv;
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
    for (genvar i = 0; i < NUM_CTX; ++i) begin : g_seed_upd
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
    always_ff @(posedge clk) begin
        if (~reset && x_valid && coll_alloc_r) begin
            coll_ctx[coll_alloc_idx]  <= sel_q;
            coll_last[coll_alloc_idx] <= box_raw_r ? RTU_CHILD_BITS'(0) : last_child;
        end
    end

    // Allocation and release name one row by index; each row owns its update.
    for (genvar c = 0; c < COLL_SIZE; ++c) begin : g_coll_upd
        VX_rtu_coll_entry #(
            .NODE_W (NODE_W)
        ) coll_entry (
            .clk          (clk),
            .reset        (reset),
            .alloc        (x_valid && coll_alloc_r && (coll_alloc_idx == COLL_IDW'(c))),
            .alloc_proc   (box_raw_r),
            .free         (x_valid && coll_free_r && (word_x.coll_id == COLL_IDW'(c))),
            .box_valid    (box_valid_out),
            .box_sel      (box_coll_hot[c]),
            .box_hit      (box_hit),
            .box_pushable (coll_pushable),
            .box_t_near   (box_t_near),
            .box_childoff (box_childoff),
            .ins_t_le     (ins_t_le),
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

    `UNUSED_VAR ({f_aligned, s1_fresh, ray_q})

`ifdef DBG_TRACE_RTU
    always_ff @(posedge clk) begin
        if (x_valid && (word_x.cstate == CS_DISPATCH)) begin
            `TRACE(2, ("%t: %s rtu-node: ctx=%0d, addr=0x%0h, kind=%0d\n",
                $time, INSTANCE_ID, sel_q, structaddr_q, node_kind))
        end
        if (mem_fire) begin
            `TRACE(2, ("%t: %s rtu-mem req: ctx=%0d, addr=0x%0h\n",
                $time, INSTANCE_ID, mem_req_tag, mem_req_addr))
        end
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
