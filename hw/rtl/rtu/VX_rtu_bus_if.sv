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

// VX_rtu_bus_if — per-core RTU unit <-> socket-shared RTU core channel.
//
// The window is RESULT STORAGE, nothing else. The RTU is its only writer, the
// shader its only reader, and the RTU never reads it back: a ray reaches the
// traversal datapath by streaming over this bus from the TRACE burst's own
// register operands, so the window holds no ray, no traversal state, and needs
// no read port facing the RTU.
//
// Three channels, sized so that no channel can head-of-line block another:
//
//   arm  (unit -> RTU)  A warp armed a TRACE, and the ray is about to follow.
//                       Carries the trace's handle, its warp, and the warp-uniform
//                       part of the ray (payload_ptr and, unless it is a TRACE.PL,
//                       scene_base, flags and cull_mask), which would otherwise
//                       cost a per-lane beat each.
//                       NEVER BLOCKS: the RTU stages a ray per {src, handle}, and
//                       the unit hands out a handle only when its entry is free,
//                       so an arm always has somewhere to land. That keeps a TRACE
//                       burst from wedging the in-order SFU while it holds the
//                       issue lock.
//
//   req  (unit -> RTU)  Everything the RTU is waiting FOR, so the RTU is ALWAYS
//                       ready here and this channel can never stall:
//                         RAY   — one ray word per lane, tagged with its index
//                                 (see RTU_RAY_BEATS)
//                         CONT  — a CONTINUE: per-lane action + the intersection
//                                 shader's t and hitAttribute, resuming the
//                                 trace's open candidate
//                         WAIT  — a WAIT names the trace it blocks on, so a
//                                 record held for it can be written (or flushes
//                                 a trace its warp left open)
//                         RESTORE — acknowledges a SPILLED notice, or asks for a
//                                 spilled trace back for its held CONTINUE
//                       One unit's beats stay in order on this channel, so a WAIT
//                       or CONTINUE never overtakes the beats before it.
//
//   win  (RTU -> unit)  One masked slot WRITE per beat, each carrying its own
//                       {wid, slot} address and the trace's handle. Writes of one
//                       record are an ordered stream, so the status slot —
//                       written LAST — completes the parked WAIT only once the
//                       record is whole. A beat may instead be a notice
//                       (RTU_WIN_*): a trace spilled, restored or flushed.
//
// The arm and the req beats of a trace travel separately, so either may arrive
// first; the staging entry waits for both.

interface VX_rtu_bus_if import VX_gpu_pkg::*, VX_rtu_pkg::*; #(
    parameter NUM_LANES = 1,
    parameter TAG_WIDTH = 1,
    parameter SRC_WIDTH = 1   // core-side: names WHICH core a beat came from
) ();
    // ── arm: a warp armed a TRACE; its ray follows on `req` ───────────
    // The warp-uniform half of the ray rides here: one copy, not NUM_LANES.
    typedef struct packed {
        logic [SRC_WIDTH-1:0]               src;         // see req_data_t.src
        logic [RTU_HND_BITS-1:0]            hnd;         // the trace's handle (names its warp too)
        logic                               gen;         // the handle's generation
        logic                               pl;          // TRACE.PL: config per lane
        logic [NUM_LANES-1:0]               mask;        // active lanes of the trace
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0]  scene_base;  // device address of the scene
        logic [15:0]                        flags;       // VX_RT_FLAG_*
        logic [15:0]                        cull_mask;
        logic [`VX_CFG_XLEN-1:0]            payload_ptr; // the RTU stages it for the callbacks
        logic [TAG_WIDTH-1:0]               tag;
    } arm_data_t;

    // ── req: RAY beats | CONTINUE | WAIT ──────────────────────────────
    // `data` is the one per-lane word field, reused by the kinds: a ray word for
    // RAY, and for CONT the shader's t (beat 0) then its hitAttribute (beat 1).
    // A two-beat CONT costs a cycle and no wires; a second per-lane field would
    // cost 32*NUM_LANES of them. A CONT answers only for the lanes executing it:
    // a candidate lane that is not answers in a later CONT.
    // {src, hnd} names the beat's trace: the RTU stages each beat into that
    // trace's entry, so two warps' bursts may interleave on this channel, and two
    // cores' bursts may interleave on it after the arbiter merges them, without
    // any of them corrupting another.
    //
    // `src` is the core index the arbiter picked, and it is meaningful only on the
    // RTU-core side of that arbiter (a unit drives '0 and is instanced SRC_WIDTH=1).
    // Without it, one RTU serving several cores would alias their identically
    // numbered warps onto one staging entry — silent ray corruption, not a hang.
    typedef struct packed {
        logic [RTU_REQ_KIND_BITS-1:0]                 kind;      // RTU_REQ_*
        logic [SRC_WIDTH-1:0]                         src;       // the beat's core
        logic [RTU_HND_BITS-1:0]                      hnd;       // the beat's trace
        logic [RTU_REQ_AUX_BITS-1:0]                  aux;       // see RTU_REQ_AUX_BITS
        logic [NUM_LANES-1:0]                         lanes;     // CONT: the lanes it answers for
        logic [NUM_LANES-1:0][31:0]                   data;
        logic [NUM_LANES-1:0][RTU_CB_ACTION_BITS-1:0] cb_action; // CONT beat 0
    } req_data_t;

    // ── win: one masked window slot WRITE ─────────────────────────────
    typedef struct packed {
        logic [RTU_WIN_NOTICE_BITS-1:0] notice; // a write, or a spill / restore notice
        logic                        is_cand; // status write: candidate vs terminal
        logic [RTU_HND_BITS-1:0]     hnd;     // the trace the record belongs to
        logic [NW_WIDTH-1:0]         wid;
        logic [RTU_SLOT_BITS-1:0]    slot;
        logic [NUM_LANES-1:0]        mask;    // write lane mask
        logic [NUM_LANES-1:0][31:0]  data;
        logic [TAG_WIDTH-1:0]        tag;     // routes the beat back to its core
    } win_data_t;

    logic       arm_valid;
    arm_data_t  arm_data;
    logic       arm_ready;

    logic       req_valid;
    req_data_t  req_data;
    logic       req_ready;

    logic       win_valid;
    win_data_t  win_data;
    logic       win_ready;

    // the window: sources arm/req, sinks win
    modport master (
        output arm_valid,
        output arm_data,
        input  arm_ready,

        output req_valid,
        output req_data,
        input  req_ready,

        input  win_valid,
        input  win_data,
        output win_ready
    );

    // the RTU core: sinks arm/req, sources win
    modport slave (
        input  arm_valid,
        input  arm_data,
        output arm_ready,

        input  req_valid,
        input  req_data,
        output req_ready,

        output win_valid,
        output win_data,
        input  win_ready
    );

endinterface
