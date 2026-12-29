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

package VX_rtu_pkg;

`IGNORE_UNUSED_BEGIN

    // ── the hit window ─────────────────────────────────────────────────────
    // The per-(warp, lane) slot register file the RTU stages a candidate's hit
    // state in. It holds RESULTS ONLY: the RTU is its sole writer and the shader
    // its sole reader. No instruction writes it, and the RTU never reads it. A
    // ray is not staged here — it streams from the TRACE macro-op's own operands
    // straight into the traversal datapath (see VX_rtu_bus_if).

    // Window op selector, stored in op_args.rtuw.op. The (funct3, funct2) -> op
    // mapping is done in decode. One disjoint 4-bit namespace.
    localparam RTUW_OP_BITS   = 4;
    localparam RTUW_OP_TRACE  = 4'd4;  // funct3=7 sub0 — trace macro-op
    localparam RTUW_OP_WAIT   = 4'd5;  // funct3=7 sub1 — terminal block
    localparam RTUW_OP_GETWF  = 4'd6;  // funct3=6 sub2 — FP windowed read macro-op
    localparam RTUW_OP_GETW   = 4'd7;  // funct3=6 sub3 — GP windowed read macro-op
    // the trace macro-op reads its ray from a0..a7 (x10..x17), which the kernel pins
    localparam RTU_RAY_REG    = 10;
    localparam RTUW_OP_CB_RET = 4'd8;  // funct3=6 sub0 — callback return / continue

    // Per-lane window register file, one 32-bit word per slot.
    localparam RTUW_SLOT_COUNT = `VX_RT_SLOT_COUNT;
    localparam RTUW_SLOT_BITS  = `CLOG2(`VX_RT_SLOT_COUNT);

    // Macro-op uop roles (op_args.rtuw.uop), assigned by VX_gfx_uops. These are the
    // TRACE roles; for GETWF/GETW the uop field carries the window element index.
    // The four are one issue burst (fu_lock), so one warp's beats stay together.
    localparam RTUW_UOP_CFG    = 3'd0;  // uop0: unpack rs1 config, arm; rd<-handle
    localparam RTUW_UOP_ORIGIN = 3'd1;  // uop1: f0..f2 -> ray beats 0..2
    localparam RTUW_UOP_DIR    = 3'd2;  // uop2: f3..f5 -> ray beats 3..5
    localparam RTUW_UOP_ARM    = 3'd3;  // uop3: f6,f7  -> ray beats 6..7

    // Kind tag on the window->RTU `req` channel (see VX_rtu_bus_if): a ray word
    // on its way into the traversal datapath, the warp's CONTINUE, a WAIT
    // naming the trace it blocks on, or a RESTORE: the acknowledgement of a
    // SPILLED notice (aux[0]), or a request to bring a spilled trace back for
    // the CONTINUE the unit holds.
    localparam RTU_REQ_KIND_BITS = 2;
    localparam RTU_REQ_CONT    = 2'd0;
    localparam RTU_REQ_RAY     = 2'd1;
    localparam RTU_REQ_WAIT    = 2'd2;
    localparam RTU_REQ_RESTORE = 2'd3;

    // What a WAIT tells the RTU about the record it wants. The hit window holds
    // one record per warp: a record whose warp holds a single open trace is
    // written as soon as it is ready, any other is held until a WAIT asks.
    //   FETCH   — the record has not reached the window; write it when ready
    //   REFETCH — it reached the window and a later record overwrote it
    //   CONSUME — it is in the window and this WAIT takes it
    //   FLUSH   — not a WAIT: the handle's warp started over with its trace
    //             open; the RTU lets the trace go once nothing of it is in
    //             flight, and says so (RTU_WIN_FLUSHED)
    localparam RTU_WAIT_FETCH   = 2'd0;
    localparam RTU_WAIT_REFETCH = 2'd1;
    localparam RTU_WAIT_CONSUME = 2'd2;
    localparam RTU_WAIT_FLUSH   = 2'd3;

    // Per-beat side field of a req: a RAY beat's index; a WAIT's {kind, gen,
    // last}; a RESTORE's {gen, ack}.
    localparam RTU_REQ_AUX_BITS = 4;

    // A window-channel beat that is not a window write: a notice that a trace
    // left its slot for its spill record, came back to a slot, or was flushed.
    localparam RTU_WIN_NOTICE_BITS = 2;
    localparam RTU_WIN_WRITE       = 2'd0;
    localparam RTU_WIN_SPILLED     = 2'd1;
    localparam RTU_WIN_RESTORED    = 2'd2;
    localparam RTU_WIN_FLUSHED     = 2'd3;

    // Trace handles. Each warp has TRACE_DEPTH staging entries of its own:
    // handle = j * NUM_WARPS + wid.
    localparam RTU_TRACE_DEPTH   = `VX_CFG_RTU_TRACE_DEPTH;
    localparam RTU_HANDLES       = `VX_CFG_NUM_WARPS * RTU_TRACE_DEPTH;
    localparam RTU_HND_BITS      = `LOG2UP(RTU_HANDLES);

    // Window addressing carried on every RTU bus beat. A beat names {wid, slot}:
    // the RTU traces a whole warp, so there is no simd group to address.
    localparam RTU_SLOT_BITS = `CLOG2(`VX_RT_SLOT_COUNT);

    // Callback metadata field widths carried on the RTU bus.
    //   action : VX_RT_CB_{IGNORE,ACCEPT,TERMINATE,DONE}  (0..3)
    //   type   : VX_RT_CB_TYPE_{ANYHIT,PROC,CHS,MISS}     (1..4)
    //   sbt    : SBT index (1 byte)
    localparam RTU_CB_ACTION_BITS = 2;
    localparam RTU_CB_TYPE_BITS   = 3;
    localparam RTU_CB_SBT_BITS    = 8;

    // ─────────────────────────────────────────────────────────────────
    // Traversal / PE configuration (from VX_CFG_RTU_*)
    // ─────────────────────────────────────────────────────────────────
    // node fan-out: 0 = flat walker (instances over triangle lists), 4 = CW-BVH4,
    // 6 = CW-BVH6. The BVH walker/box-PE/node-decode are only instantiated when
    // RTU_BVH_WIDTH > 0; RTU_NODE_W clamps the BVH-node array dimensions to >=1
    // so the (unused) BVH node type still elaborates in a flat (WIDTH=0) build.
    localparam RTU_BVH_WIDTH   = `VX_CFG_RTU_BVH_WIDTH;
    localparam RTU_NODE_W      = (RTU_BVH_WIDTH == 0) ? 1 : RTU_BVH_WIDTH;
    // F32 FMA latency for the geometry PEs — the ISA FPU's FP32 datapath depth,
    // VX_CFG_FMA_F32_LATENCY (16 for the Vivado vendor xil_fma, 8 for the soft core
    // in sim/ASIC). The PEs hold no FP64, so the D extension's deeper
    // VX_CFG_FMA_LATENCY (26 / 12) does not apply. At least 6 + LATENCY_IMUL (9):
    // below it the soft core's multiply has fewer than LATENCY_IMUL stages and
    // VX_fma_unit_rtl builds it as a hand Wallace tree, +6% ASIC cells over the
    // inferred multiply for one cycle per FMA. The PE FMAs pass USE_DSP=VX_CFG_FPU_USE_DSP + SUBNORM=0, so
    // on Vivado they select the SAME hardened xil_fma the FPU uses; that core's one-
    // cycle add+LZC accumulate was the 300 MHz limiter. The barrel scheduler hides
    // the added latency and the hardened IP costs less LUT. PE delay lines scale
    // with this value.
    localparam RTU_LATENCY_FMA = (`VX_CFG_FMA_F32_LATENCY > 6 + `LATENCY_IMUL)
                               ? `VX_CFG_FMA_F32_LATENCY : (6 + `LATENCY_IMUL);
    localparam RTU_STACK_DEPTH = `VX_CFG_RTU_STACK_DEPTH; // short-stack depth

    // TLAS (top-level acceleration structure / instancing): the CW-BVH walker
    // descends LEAF_INST nodes natively; the flat walker (WIDTH=0) iterates
    // instances over inline BLAS triangle lists.
    // Both transform the world ray into each instance's object space through
    // VX_rtu_xform.
    localparam RTU_CHILD_BITS  = `CLOG2(RTU_NODE_W + 1);
    localparam RTU_STACK_BITS  = `CLOG2(RTU_STACK_DEPTH + 1);

    // ─────────────────────────────────────────────────────────────────
    // CW-BVH node-kind tag (low byte of word0) and count field (bits 8..15)
    // ─────────────────────────────────────────────────────────────────
    localparam RTU_KIND_INTERNAL = 8'd0;
    localparam RTU_KIND_LEAF_TRI = 8'd1;
    localparam RTU_KIND_LEAF_INST= 8'd2;
    localparam RTU_KIND_LEAF_PROC= 8'd3;

    // Child-offset word: bit 31 = leaf flag, bits 0..30 = byte offset from
    // BVH root, value 0 = empty (no child).
    localparam RTU_CHILD_OFF_MASK  = 32'h7fffffff;

    // ─────────────────────────────────────────────────────────────────
    // Byte offsets within a CW-BVH4 internal node (64 B = one cache line).
    // A node arrives as one aligned line; fields are sliced out by these offsets.
    //   word0 kind        @ 0   (bits 0..7 kind, 8..15 num_children)
    //   float origin[3]   @ 4
    //   int8  exp[3]      @ 16
    //   u32   child_off[] @ 20  (RTU_BVH_WIDTH entries)
    //   u8    qaabb_min[] @ 20 + 4*WIDTH        (WIDTH*3 bytes)
    //   u8    qaabb_max[] @ 20 + 4*WIDTH + 3*WIDTH
    // ─────────────────────────────────────────────────────────────────
    localparam RTU_NODE_OFF_KIND   = 0;
    localparam RTU_NODE_OFF_ORIGIN = 4;
    localparam RTU_NODE_OFF_EXP    = 16;
    localparam RTU_NODE_OFF_CHILD  = 20;
    localparam RTU_NODE_OFF_QMIN   = RTU_NODE_OFF_CHILD + 4 * RTU_BVH_WIDTH;
    localparam RTU_NODE_OFF_QMAX   = RTU_NODE_OFF_QMIN  + 3 * RTU_BVH_WIDTH;

    // Decoded-field span of a node/leaf: the highest byte the decoders read
    // (qaabb_max for a node, the third vertex for a leaf triangle). Nodes and
    // leaves are packed contiguously in the scene at arbitrary byte offsets, so
    // a structure may straddle several aligned cache lines; the scheduler
    // fetches LINES lines and byte-aligns the assembled image before decode.
    localparam RTU_NODE_DEC_BYTES  = RTU_NODE_OFF_QMAX + 3 * RTU_BVH_WIDTH;
    localparam RTU_NODE_IMG_BITS   = RTU_NODE_DEC_BYTES * 8;
    localparam RTU_LINE_BYTES      = `VX_CFG_MEM_BLOCK_SIZE;
    // worst-case lines a span of N bytes can touch = ((63 + N - 1) / 64) + 1
    localparam RTU_NODE_LINES      = ((RTU_LINE_BYTES - 1 + RTU_NODE_DEC_BYTES - 1) / RTU_LINE_BYTES) + 1;
    localparam RTU_LINE_SEL_BITS   = `CLOG2(RTU_LINE_BYTES);   // byte-in-line index width
    localparam RTU_LINES_BITS      = `CLOG2(RTU_NODE_LINES + 1);

    // 16 B scene header: root_node_offset @0, scene_kind @4.
    localparam RTU_SCENE_OFF_ROOT  = 0;
    localparam RTU_SCENE_OFF_KIND  = 4;

    // 16 B leaf header: kind @0 (+count bits 8..15), geometry_index @4,
    // flags @8, prim_base @12. 40 B triangle: v0 @0, v1 @12, v2 @24, flags @36.
    localparam RTU_LEAF_HDR_BYTES  = 16;
    localparam RTU_LEAF_OFF_GEOM   = 4;
    localparam RTU_LEAF_OFF_FLAGS  = 8;
    localparam RTU_LEAF_OFF_PRIM   = 12;
    localparam RTU_TRI_STRIDE      = 40;

    // Per-tri / per-leaf flag-word bit layout:
    //   bit  0     OPAQUE      — clear => non-opaque => AHS/IS yield
    //   bit  1     PROCEDURAL  — yield IS instead of AHS
    //   bits 8..15 SBT_IDX     — keys the kernel's switch(sbt_idx)
    localparam RTU_TRI_FLAG_OPAQUE   = 32'h1;
    localparam RTU_TRI_FLAG_PROC     = 32'h2;
    localparam RTU_TRI_SBT_IDX_SHIFT = 8;
    localparam RTU_TRI_SBT_IDX_MASK  = 32'hff;

    // Triangle vertex byte offsets within a leaf (header + triangle record).
    localparam RTU_TRI_OFF_V0      = RTU_LEAF_HDR_BYTES;       // 16
    localparam RTU_TRI_OFF_V1      = RTU_TRI_OFF_V0 + 12;      // 28
    localparam RTU_TRI_OFF_V2      = RTU_TRI_OFF_V1 + 12;      // 40
    localparam RTU_TRI_OFF_FLAGS   = RTU_TRI_OFF_V2 + 12;      // 52 (per-triangle opacity/SBT flags)
    localparam RTU_LEAF_DEC_BYTES  = RTU_TRI_OFF_FLAGS + 4;    // 56 (through flags)

    // ─────────────────────────────────────────────────────────────────
    // Flat scene (RTU_BVH_WIDTH=0): a TLAS whose 16 B header's word0 is the
    // instance count; each instance's BLAS is a triangle list, its 16 B header's
    // word0 the triangle count. Triangles packed contiguously at stride 40 B
    // with NO per-triangle leaf header: v0 @0, v1 @12, v2 @24, flags @36 within
    // the record.
    // ─────────────────────────────────────────────────────────────────
    localparam RTU_SCENE_HDR_BYTES = 16;
    localparam RTU_FLAT_OFF_V0     = 0;
    localparam RTU_FLAT_OFF_V1     = 12;
    localparam RTU_FLAT_OFF_V2     = 24;
    localparam RTU_FLAT_OFF_FLAGS  = 36;
    // Decode span must cover the flag word (byte 36..39) so the AHS/IS
    // classifier sees per-tri opacity even for records straddling a line.
    localparam RTU_FLAT_DEC_BYTES  = RTU_FLAT_OFF_FLAGS + 4;   // 40 (through flags)
    localparam RTU_FLAT_LINES      = ((`VX_CFG_MEM_BLOCK_SIZE - 1 + RTU_FLAT_DEC_BYTES - 1) / `VX_CFG_MEM_BLOCK_SIZE) + 1;
    localparam RTU_FLAT_LINES_BITS = `CLOG2(RTU_FLAT_LINES + 1);

    // ─────────────────────────────────────────────────────────────────
    // TLAS instance record (64 B). The 3x4 row-major world→object affine
    // occupies floats 0..11; the walker applies it (VX_rtu_xform) to bring the
    // world ray into object space. The two TLAS variants share xform/blas/custom but differ in
    // where instance_id and cull_mask sit:
    //   flat TLAS : blas_off@48, custom_id@52, cull_mask@56; instance_id = loop idx
    //   BVH inst  : blas_addr@48, custom_id@52, instance_id@56, cull_mask@60
    // A BVH instance names its BLAS by address (bits 31..0 @48, bits 47..32 in
    // cull_mask[31:16]): a scene of its own, root at RTU_BLAS_ROOT_OFF, every
    // child offset in it taken from that address. A flat-TLAS BLAS offset is
    // from the TLAS base.
    // ─────────────────────────────────────────────────────────────────
    localparam RTU_INST_STRIDE       = 64;
    localparam RTU_INST_OFF_XFORM    = 0;    // 12 fp32 (3x4 row-major)
    localparam RTU_INST_OFF_BLAS     = 48;   // flat: blas offset; BVH: blas address
    localparam RTU_INST_BLAS_HI_SHIFT= 16;   // BVH: blas address bits 47..32 in cull_mask
    localparam RTU_BLAS_ROOT_OFF     = 64;   // BVH: root node offset in a BLAS
    localparam RTU_INST_OFF_CUSTOM   = 52;   // custom_id (VK_INSTANCE_CUSTOM_INDEX)
    localparam RTU_INST_OFF_CULL_FLAT= 56;   // flat-TLAS cull_mask
    localparam RTU_INST_OFF_ID_BVH   = 56;   // BVH instance_id (HW-assigned)
    localparam RTU_INST_OFF_CULL_BVH = 60;   // BVH instance cull_mask
    // Instance flags (VkGeometryInstanceFlagBits, low byte) pack into the
    // reserved second byte (bits 15..8) of the cull_mask word — cull_mask uses
    // only its low byte — so both TLAS variants carry them without growing the
    // 64 B record. The walker composes them with the ray-flag / per-tri opacity
    // classifier (FORCE_{,NO_}OPAQUE override opacity; TRIANGLE_FACING_CULL_
    // DISABLE / FLIP_FACING alter face culling).
    localparam RTU_INST_FLAGS_SHIFT       = 8;    // bit offset within cull word
    localparam RTU_INST_FLAG_TRI_CULL_DIS = 8'h1; // TRIANGLE_FACING_CULL_DISABLE
    localparam RTU_INST_FLAG_TRI_FLIP     = 8'h2; // TRIANGLE_FLIP_FACING
    localparam RTU_INST_FLAG_FORCE_OPAQUE = 8'h4; // FORCE_OPAQUE
    localparam RTU_INST_FLAG_FORCE_NO_OPQ = 8'h8; // FORCE_NO_OPAQUE
    // The decoders read all 64 bytes; an instance record may straddle two lines.
    localparam RTU_INST_DEC_BYTES    = RTU_INST_STRIDE;
    localparam RTU_INST_LINES        = ((RTU_LINE_BYTES - 1 + RTU_INST_DEC_BYTES - 1) / RTU_LINE_BYTES) + 1;

    // ─────────────────────────────────────────────────────────────────
    // Decoded internal node — width-generic view the box-PE array consumes.
    // origin is fp32, exp is int8, the
    // per-child quantized AABB corners are int8 (one per axis).
    // ─────────────────────────────────────────────────────────────────
    typedef struct packed {
        logic [2:0][31:0]                   origin;     // common origin (fp32)
        logic [2:0][7:0]                    exp;        // per-axis exponent (int8)
        logic [RTU_CHILD_BITS-1:0]          n_children;
        logic [RTU_NODE_W-1:0][31:0]        child_off;  // raw child-offset words
        logic [RTU_NODE_W-1:0][2:0][7:0]    qmin;       // quantized child mins
        logic [RTU_NODE_W-1:0][2:0][7:0]    qmax;       // quantized child maxs
    } rtu_node_t;

    // ─────────────────────────────────────────────────────────────────
    // Per-lane ray descriptor (snapshot of the ray-state slots at trace).
    // ─────────────────────────────────────────────────────────────────
    typedef struct packed {
        logic [2:0][31:0]                  origin;     // fp32 ray origin
        logic [2:0][31:0]                  dir;        // fp32 ray direction
        logic [31:0]                       t_min;
        logic [31:0]                       t_max;
        logic [31:0]                       flags;      // VX_RT_FLAG_*
        logic [31:0]                       cull_mask;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] scene_base; // device byte address of the scene buffer
    } rtu_ray_t;

    // ─────────────────────────────────────────────────────────────────
    // The ray stream, and the window slots the RTU writes.
    //
    // A ray is never a window slot. The TRACE burst pushes it as RAY beats on the
    // `req` channel, straight into the traversal datapath's per-context ray state.
    // Beat order is the order the burst's operands arrive in, so the RTU names a
    // field by its arrival index and no beat carries an address:
    //
    //   0..2  origin.{x,y,z}    (uop ORIGIN: f0..f2)
    //   3..5  direction.{x,y,z} (uop DIR:    f3..f5)
    //   6..7  t_min, t_max      (uop ARM:    f6,f7)
    //   8..9  flags|cull, scene[31:0] (uop CFG of a TRACE.PL only)
    //   10    scene[63:32]       (uop CFG of a TRACE.PL, RV64 only)
    //
    // The rest of a uniform trace's ray — scene_base, flags, cull_mask — and
    // every trace's payload_ptr ride the arm doorbell as a sideband instead of
    // costing a per-lane beat each. Each beat carries its index, so the staging
    // entry needs no beat counter and a TRACE.PL's config beats, which arrive
    // first, still land in their own rows.
    //
    // What the RTU WRITES back is a window slot, and those spans are contiguous
    // (see VX_types.toml [rtu_slots]) so a write adds an index to a base:
    //
    //   hit attrs  [RES_BASE, +RES_HIT)   written by every response
    //   candidate  [RES_BASE, +RES_CAND)  + object ray, cb_type, sbt, handle
    //   payload     PAYLOAD_SLOT(+1)      XLEN/32 words, written per record (warp-uniform)
    //   hit attr    ATTR_SLOT             the IS shader's hitAttribute, on commit
    //   status      STATUS_SLOT           written LAST
    //
    // Status is last by design: writing it is what completes the warp's parked
    // WAIT, so every slot the warp may then read must already be in place.
    // ─────────────────────────────────────────────────────────────────
    localparam RTU_RAY_BEATS    = 8;   // origin[3], dir[3], t_min, t_max
    localparam RTU_BEAT_PL_CFG  = RTU_RAY_BEATS;       // TRACE.PL: flags|cull, then scene
    localparam RTU_BEAT_PL_SCN  = RTU_RAY_BEATS + 1;   // the scene's low word
    localparam RTU_BEAT_PL_SCH  = RTU_RAY_BEATS + 2;   // RV64: the scene's high word
    // TRACE.PL config beats per lane: flags|cull plus the scene, XLEN/32 words
    localparam RTU_PL_CFG_BEATS = 1 + `VX_CFG_XLEN / 32;
    localparam RTU_BEAT_PL_LAST = RTU_BEAT_PL_CFG + RTU_PL_CFG_BEATS - 1;
    localparam RTU_STG_ROWS     = 16;  // staging rows per entry (power of two)
    localparam RTU_BEAT_BITS    = `CLOG2(RTU_STG_ROWS);
    localparam RTU_RES_BASE     = `VX_RT_HIT_T;
    localparam RTU_RES_HIT      = 7;   // hit_t, hit_u, hit_v, prim, instance, geometry, custom
    localparam RTU_RES_CAND     = 16;  // + object ray (6), cb_type, cb_sbt_idx, cb_handle
    localparam RTU_STATUS_SLOT  = `VX_RT_STATUS;
    localparam RTU_PAYLOAD_SLOT = `VX_RT_PAYLOAD_PTR_LO;
    localparam RTU_PAYLOAD_WORDS = `VX_CFG_XLEN / 32;
    localparam RTU_ATTR_SLOT    = `VX_RT_HIT_ATTR_0;
    localparam RTU_IDX_BITS     = `CLOG2(RTU_RES_CAND + 1);

    // ─────────────────────────────────────────────────────────────────
    // Window store — the per-slot result record, one NUM_LANES*32 row per word,
    // addressed {slot, word}. The scheduler's commit engine writes it, the core's
    // record walk reads it one row per cycle. Word order of the hit/candidate
    // spans matches the record's window-slot order, so the walk is a counter.
    // ─────────────────────────────────────────────────────────────────
    localparam RTU_WS_HIT_BASE  = 0;   // committed hit: t,u,v,prim,inst,geom,custom
    localparam RTU_WS_YLD_BASE  = 8;   // candidate:     t,u,v,prim,inst,geom,custom
    localparam RTU_WS_F_T       = 0;   // field offsets within either span
    localparam RTU_WS_F_U       = 1;
    localparam RTU_WS_F_V       = 2;
    localparam RTU_WS_F_PRIM    = 3;
    localparam RTU_WS_F_INST    = 4;
    localparam RTU_WS_F_GEOM    = 5;
    localparam RTU_WS_F_CUST    = 6;
    localparam RTU_WS_YLD_SBT   = 15;  // candidate SBT index (low byte per lane)
    localparam RTU_WS_CONT_T    = 16;  // CONTINUE beat 0: the shader's own t
    localparam RTU_WS_CONT_ATTR = 17;  // CONTINUE beat 1: the shader's hitAttribute
    localparam RTU_WS_RES_ATTR  = 18;  // accepted candidate's bound hitAttribute
    localparam RTU_WS_YLD_OBJ   = 19;  // instanced candidate's object ray: o.xyz, d.xyz (19..24)
    localparam RTU_WS_YLD_KO    = 25;  // candidate key: its record offset
    localparam RTU_WS_WORDS     = 32;  // rows per slot (power of two for addressing)
    localparam RTU_WS_WORD_BITS = `CLOG2(RTU_WS_WORDS);

    // The box test's far bound for a node's children, in two cycles (see the
    // scheduler's prune comment): the first half, carried between them.
    typedef struct packed {
        logic        raw;       // t_max is best_t as stored (not CS_FEED, or a debug no-prune)
        logic        keep;      // y negative or not finite: best_t
        logic        best_nan;
        logic        lo;        // y's exponent below e: yb = (e + 1) << 23
        logic [4:0]  sh;        // else yb = y + 2^sh
        logic [10:0] e1;        // e + 1
        logic [31:0] y;
        logic [31:0] best;
    } rtu_pb_a_t;

    // The prune bound in two cycles: rtu_prune_a the exponent arithmetic (the
    // slack's position), rtu_prune_b the slack add, the compare and the select.
    // rtu_prune_b(rtu_prune_a(raw, y, best, s)) is prune_bound(y, best, s)
    // taken in one step, or best when raw (checked equal by a Verilator
    // harness: every y/best exponent pair x every box_s, random
    // signs/mantissas, 33.5M cases, 0 mismatches)
    function automatic rtu_pb_a_t rtu_prune_a(input logic        raw,
                                              input logic [31:0] y,
                                              input logic [31:0] best,
                                              input logic [8:0]  s);
        logic [7:0]         ey;
        logic signed [10:0] e_rel, e_abs, e;
        rtu_pb_a_t o = '0;      // initialised: CIRCT keeps an unset struct local as a signal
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

    function automatic logic [31:0] rtu_prune_b(input rtu_pb_a_t i);
        logic        take;
        logic [32:0] yb;
        if (i.lo) begin
            yb = 33'($unsigned(i.e1)) << 23;
        end else begin
            yb = {1'b0, i.y} + (33'd1 << i.sh);
        end
        take = i.best_nan || (!i.best[31] && (yb[31:0] < i.best));
        if (i.raw || i.keep || (yb >= 33'h07f800000) || !take) begin
            rtu_prune_b = i.best;
        end else begin
            rtu_prune_b = yb[31:0];
        end
    endfunction

    // Per-cycle traversal events the scheduler reports for the performance
    // counters: strobes only, the counting lives in the core.
    typedef struct packed {
        logic [1:0] box_test;   // ray/AABB tests issued (one per box PE)
        logic       tri_test;   // a ray/triangle test issued
    } rtu_sched_events_t;

`IGNORE_UNUSED_END

endpackage
