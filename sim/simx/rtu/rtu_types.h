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
//
// PRISM RTU — common types (header-only).
//
// This file holds every POD type and constant that's needed across
// the RTU subsystem (bus packets, scene-format constants, per-lane /
// per-slot state structs, math primitives, perf counters). Higher
// layers (rtu_isect, rtu_classifier, rtu_walker, rtu_memory, rtu_unit,
// rtu_core) include this file but no other rtu_*.h cross-references.
//
// All names live in `vortex::rtu` for cross-namespace clarity. The
// top-level names (RtuReq, RtuRsp, RtuRspKind, ...) are re-exported
// via using-declarations into `vortex::` for code outside the RTU
// subsystem (cluster.cpp, sfu_unit.cpp).

#ifndef _VX_RTU_TYPES_H_
#define _VX_RTU_TYPES_H_

#include "constants.h"
#include "instr_trace.h"
#include "rtu_bvh.h" // VxBvhInstance — bound to the flat offsets below
#include "types.h"
#include <array>
#include <cstddef> // offsetof (flat<->BVH layout cross-check)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ostream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// RTU protocol checks. Unlike assert() they stay on in NDEBUG builds (the
// SimX that CI runs), so a violation the RTL catches with a RUNTIME_ASSERT
// fails the SimX leg of the same case too instead of running on silently.
#define RTU_CHECK(cond)                                                                      \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::fprintf(stderr, "*** RTU check failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
      std::abort();                                                                          \
    }                                                                                        \
  } while (0)

namespace vortex { namespace rtu {

// ════════════════════════════════════════════════════════════════════
// 1. Bus packet types (Req / Rsp)
// ════════════════════════════════════════════════════════════════════
//
// Four request kinds share the RtuReq channel:
//   TRACE_NEW — vx_rt_wtrace fires a fresh ray.
//   CB_ACTION — vx_rt_continue answers a returned candidate with per-lane
//               action codes (ACCEPT/IGNORE/TERMINATE/DONE).
//   WAIT      — a WAIT names the trace it blocks on (see RtuWaitKind).
//   RESTORE   — acknowledges a SPILLED notice, or asks for a spilled trace
//               back for the CONTINUE the unit holds.

enum class RtuReqKind : uint8_t {
  TRACE_NEW = 0,
  CB_ACTION = 1,
  WAIT = 2,
  RESTORE = 3,
};

// What a WAIT tells the RTU about the record it wants. The hit window holds
// one record per warp, so a record whose warp holds a single open trace is
// written as soon as it is ready, and any other is held until a WAIT asks:
//   FETCH   — the record has not reached the window; write it when ready
//   REFETCH — it reached the window and a later record overwrote it; write
//             it again
//   CONSUME — it is in the window and this WAIT takes it
//   FLUSH   — not a WAIT: the handle's warp started over with its trace still
//             open, so the trace is let go as soon as nothing of it is in flight
enum class RtuWaitKind : uint8_t {
  FETCH = 0,
  REFETCH = 1,
  CONSUME = 2,
  FLUSH = 3,
};

// Per-warp request packet. Carries either the per-lane ray descriptor
// snapshot (TRACE_NEW) or the per-lane cb_ret action codes (CB_ACTION).
// Simulator-only fields ride alongside for writeback routing.
struct RtuReq {
  RtuReqKind kind = RtuReqKind::TRACE_NEW;
  uint64_t uuid = 0;
  uint32_t tag  = 0;
  uint64_t tmask_bits = 0;

  // The trace handle: the core-local staging entry the unit allocated at
  // issue. Every request names it, and so does every record.
  uint32_t slot_idx = 0;
  // Trace generation of that entry, so a request that crosses the entry's
  // reuse is recognised as stale.
  uint32_t gen = 0;
  RtuWaitKind wait_kind = RtuWaitKind::FETCH; // WAIT only
  // WAIT only: its lanes are the last of the trace still to read their
  // terminal status, so a terminal record it reads is the trace's last.
  bool last = true;
  // RESTORE only: the unit has seen the SPILLED notice, so no CONTINUE for the
  // trace is still on its way to the RTU.
  bool ack = false;
  uint64_t payload = 0;  // TRACE_NEW: payload pointer (XLEN)
  bool per_lane = false; // TRACE_NEW: a TRACE.PL

  // Per-lane ray descriptor snapshot (TRACE_NEW only).
  std::array<uint64_t, VX_CFG_NUM_THREADS> scene_root = {};
  std::array<float,    VX_CFG_NUM_THREADS> origin_x   = {};
  std::array<float,    VX_CFG_NUM_THREADS> origin_y   = {};
  std::array<float,    VX_CFG_NUM_THREADS> origin_z   = {};
  std::array<float,    VX_CFG_NUM_THREADS> dir_x      = {};
  std::array<float,    VX_CFG_NUM_THREADS> dir_y      = {};
  std::array<float,    VX_CFG_NUM_THREADS> dir_z      = {};
  std::array<float,    VX_CFG_NUM_THREADS> tmin       = {};
  std::array<float,    VX_CFG_NUM_THREADS> tmax       = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS> flags      = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS> cull_mask  = {};

  // Per-lane cb_ret action codes (CB_ACTION only). One of VX_RT_CB_*.
  std::array<uint32_t, VX_CFG_NUM_THREADS> cb_action  = {};

  // CB_ACTION only: the IS-computed hit distance, the t operand of the
  // shader's vx_rt_continue verdict. On ACCEPT of a
  // procedural (IS) candidate the RtuCore commits this t instead of the
  // pre-IS AABB-entry candidate t.
  std::array<float,    VX_CFG_NUM_THREADS> cb_hit_t   = {};
  // The intersection shader's hitAttribute, carried by the same verdict. Like
  // cb_hit_t it is committed only when the shader ACCEPTs.
  std::array<uint32_t, VX_CFG_NUM_THREADS> cb_attr    = {};

  // SimX-only: routing back to per-core SfuUnit writeback.
  instr_trace_t* trace    = nullptr;
  uint32_t       block_id = 0;
  uint32_t       warp_id  = 0;

  RtuReq() = default;

  friend std::ostream& operator<<(std::ostream& os, const RtuReq& req) {
    os << (req.kind == RtuReqKind::TRACE_NEW   ? "TRACE"
           : req.kind == RtuReqKind::CB_ACTION ? "CB_RET"
                                               : "WAIT")
       << " tag=0x" << std::hex << req.tag << std::dec
       << ", tmask=0x" << std::hex << req.tmask_bits << std::dec
       << " (#" << req.uuid << ")";
    return os;
  }
};

// Two record kinds share the RtuRsp channel with the RTU's notices:
//   TERMINAL — slot finished (HIT or MISS). Per-lane status + hit attrs.
//   CB_YIELD — slot yielded mid-walk (AHS / IS / CHS / MISS). cb_active_mask
//              marks which lanes need a callback; cb_type / candidate-hit
//              attrs are populated for those lanes.
enum class RtuRspKind : uint8_t {
  TERMINAL = 0,
  CB_YIELD = 1,
  SPILLED = 2,  // a notice, not a record: the trace was evicted
  RESTORED = 3, // ... and brought back
  FLUSHED = 4,  // a notice: a flushed trace is let go
};

struct RtuRsp {
  RtuRspKind kind = RtuRspKind::TERMINAL;
  uint64_t uuid = 0;
  uint32_t tag  = 0;

  // Per-lane terminal status + hit attributes.
  std::array<uint32_t, VX_CFG_NUM_THREADS> status            = {};
  std::array<float,    VX_CFG_NUM_THREADS> hit_t             = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS> hit_attr          = {};
  std::array<float,    VX_CFG_NUM_THREADS> hit_bary_u        = {};
  std::array<float,    VX_CFG_NUM_THREADS> hit_bary_v        = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS> hit_primitive_id  = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS> hit_instance_id   = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS> hit_instance_custom = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS> hit_geometry_index = {};

  // Object-space ray for the hit/candidate.
  // Written to VX_RT_OBJECT_RAY_* by apply_response (TERMINAL) and
  // apply_callback_payload (CB_YIELD).
  std::array<float,    VX_CFG_NUM_THREADS> obj_o_x = {};
  std::array<float,    VX_CFG_NUM_THREADS> obj_o_y = {};
  std::array<float,    VX_CFG_NUM_THREADS> obj_o_z = {};
  std::array<float,    VX_CFG_NUM_THREADS> obj_d_x = {};
  std::array<float,    VX_CFG_NUM_THREADS> obj_d_y = {};
  std::array<float,    VX_CFG_NUM_THREADS> obj_d_z = {};

  // CB_YIELD only — yielding-lane mask + per-lane callback metadata.
  uint64_t cb_active_mask = 0;
  // CB_YIELD only — lanes of the trace whose walk has ended with no candidate
  // left. Their status and hit fields carry their terminal record, so they
  // leave the warp's proceed loop now instead of riding along until the last
  // candidate is decided.
  uint64_t done_mask = 0;
  // The lanes of the trace the record belongs to: the window words a record
  // writes (its status among them) are written for these lanes only.
  uint64_t lane_mask = 0;
  std::array<uint32_t, VX_CFG_NUM_THREADS> cb_type = {};
  std::array<uint32_t, VX_CFG_NUM_THREADS> cb_sbt_idx = {};

  instr_trace_t* trace    = nullptr;
  uint32_t       block_id = 0;
  uint32_t warp_id = 0;
  // The trace handle the record belongs to: a warp may hold several.
  uint32_t slot_idx = 0;
  uint64_t payload = 0;

  RtuRsp() = default;
  // A lane without a hit reads back its own ray: t = t_max (the committed t a
  // ray query reports with no hit, as the Vulkan reference does) and the world
  // ray as its object ray.
  RtuRsp(const RtuReq &req)
      : uuid(req.uuid)
      , tag(req.tag)
      , hit_t(req.tmax)
      , obj_o_x(req.origin_x)
      , obj_o_y(req.origin_y)
      , obj_o_z(req.origin_z)
      , obj_d_x(req.dir_x)
      , obj_d_y(req.dir_y)
      , obj_d_z(req.dir_z)
      , trace(req.trace)
      , block_id(req.block_id)
      , warp_id(req.warp_id)
      , slot_idx(req.slot_idx)
      , payload(req.payload) {
    lane_mask = req.tmask_bits;
  }

  friend std::ostream& operator<<(std::ostream& os, const RtuRsp& rsp) {
    os << (rsp.kind == RtuRspKind::TERMINAL ? "DONE" : "CB_YIELD")
       << " tag=0x" << std::hex << rsp.tag << std::dec
       << " (#" << rsp.uuid << ")";
    return os;
  }
};

using RtuBusArbiter = TxRxArbiter<RtuReq, RtuRsp>;

// ════════════════════════════════════════════════════════════════════
// 2. Scene-format constants (flat-list and TLAS paths; BVH4 layout is
//    in rtu_bvh.h)
// ════════════════════════════════════════════════════════════════════

constexpr uint64_t kRtuLineMask = ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);

// One fetched cache line.
using LineBuf = std::array<uint8_t, VX_CFG_MEM_BLOCK_SIZE>;

// Max triangles per scene (flat-list walker cap).
constexpr uint32_t kRtuMaxTrisPerScene  = 8;

// Per-triangle stride 40 B = 9 floats (v0/v1/v2 xyz) + uint32 flags.
//   bit  0     = OPAQUE (clear → AHS yield)
//   bit  1     = PROCEDURAL (yield IS instead of AHS)
//   bits 8..15 = SBT_IDX (keys the kernel's switch(sbt_idx))
constexpr uint32_t kPhase2TriStride       = 40;
constexpr uint32_t kPhase2TriFlagsOff     = 36;
constexpr uint32_t kPhase2TriFlagOpaque   = 0x1u;
constexpr uint32_t kPhase2TriFlagProc     = 0x2u;
constexpr uint32_t kPhase2TriSbtIdxShift  = 8;
constexpr uint32_t kPhase2TriSbtIdxMask   = 0xffu;
constexpr uint32_t kRtuSceneHeaderBytes   = 16;

// Scene-kind tag (second uint32 of every scene header):
//   0 = TRI_LIST  — flat triangle scan
//   1 = TLAS      — flat 1-level TLAS over inline BLAS
//   2 = BVH4      — CW-BVH4 walker (see rtu_bvh.h)
//   3 = BVH6      — CW-BVH6 walker (Intel Xe-HPG fan-out; shares the
//                   width-generic walker with BVH4, see rtu_bvh.h)
constexpr uint32_t kRtuSceneKindTriList = 0;
constexpr uint32_t kRtuSceneKindTlas    = 1;
constexpr uint32_t kRtuSceneKindBvh4    = 2;
constexpr uint32_t kRtuSceneKindBvh6    = 3;

// True-hardware model: the RTU is built for ONE scene format, selected at
// COMPILE time by VX_CFG_RTU_BVH_WIDTH (0 = flat: a TLAS of triangle-list
// BLASes, 4 = CW-BVH4, 6 = CW-BVH6). There is no runtime scene_kind dispatch —
// the configured kind below replaces it.
#if VX_CFG_RTU_BVH_WIDTH == 0
constexpr uint32_t kRtuConfiguredKind = kRtuSceneKindTlas;
#elif VX_CFG_RTU_BVH_WIDTH == 6
  constexpr uint32_t kRtuConfiguredKind = kRtuSceneKindBvh6;
#else
  constexpr uint32_t kRtuConfiguredKind = kRtuSceneKindBvh4;
#endif

// The context array: concurrent ray traversals. One context is one ray's live
// BVH walk — its stack, its fetch buffer, its hit record. Without the pool a
// slot owns one context per thread, so the array is NUM_SLOTS ranges of
// NUM_THREADS.
#ifndef VX_CFG_RTU_CTX_POOL_ENABLE
static_assert(VX_CFG_RTU_NUM_CTX == VX_CFG_RTU_NUM_SLOTS * VX_CFG_NUM_THREADS,
              "a slot owns one context per thread of the warp it traces");
#endif

// The MSHR file that would merge duplicate in-flight node fetches onto one
// entry. It is not implemented: a fetch is one request per context, with
// per-context tags. Refuse a non-zero depth rather than model a table no
// configuration can select, which is how the two descriptions drift apart.
static_assert(VX_CFG_RTU_MERGE_DEPTH == 0,
              "node-fetch merging is not implemented");

// Cores served by one RTU, and the open traces a warp may hold (D). Each warp
// has D staging entries of its own; a trace handle is the core-local entry
// index j * NUM_WARPS + wid, j < D.
constexpr uint32_t kRtuCoresPerRtu = VX_CFG_SOCKET_SIZE / VX_CFG_NUM_RTU_CORES;
static_assert(!VX_CFG_EXT_RTU_ENABLED || (kRtuCoresPerRtu * VX_CFG_NUM_RTU_CORES == VX_CFG_SOCKET_SIZE),
              "SOCKET_SIZE must be a multiple of NUM_RTU_CORES");
// The socket builds one RtuCore behind one RtuBus arbiter (socket.cpp); the
// device builds NUM_RTU_CORES of them. Until this model does too, a
// socket of more than four cores would alias core c and c + 4 in one staging
// array and one spill record, so refuse it rather than model another machine.
static_assert(!VX_CFG_EXT_RTU_ENABLED || VX_CFG_NUM_RTU_CORES == 1,
              "SimX models one RTU core per socket (SOCKET_SIZE <= 4)");
constexpr uint32_t kRtuTraceDepth = VX_CFG_RTU_TRACE_DEPTH;
constexpr uint32_t kRtuHandles = VX_CFG_NUM_WARPS * kRtuTraceDepth;
static_assert(kRtuTraceDepth >= 1, "a warp must be able to hold a trace");
// Slots per core served, and how many of them one warp's traces can claim: a
// warp may hold more open traces than its core has slots, its nested trace
// then having a parked one evicted.
constexpr uint32_t kRtuSlotsPerCore = VX_CFG_RTU_NUM_SLOTS / kRtuCoresPerRtu;
constexpr uint32_t kRtuSlotKeep = (kRtuTraceDepth < kRtuSlotsPerCore) ? kRtuTraceDepth
                                                                      : kRtuSlotsPerCore;
// The context pool (VX_CFG_RTU_CTX_POOL_ENABLE): the VX_CFG_RTU_NUM_CTX contexts are
// shared by the slots, which then count trace descriptors only. A lane takes
// the lowest free context when its ray is filled and gives it back when its
// walk ends, unless the walk left a candidate (any-hit or procedural) for its
// CONTINUE: the lane holds the context until the CONTINUE answers without a
// re-walk, and a re-walk walks in it again. A launch is admitted only when
// the pool holds all its lanes at once (warp-atomic admission); a spilled
// trace coming back takes a context for every lane and keeps those of its
// candidate lanes.
#ifdef VX_CFG_RTU_CTX_POOL_ENABLE
constexpr bool kRtuPooled = true;
constexpr uint32_t kRtuCtxPool = VX_CFG_RTU_NUM_CTX;
static_assert(kRtuCtxPool >= VX_CFG_NUM_THREADS && (kRtuCtxPool % VX_CFG_NUM_THREADS) == 0,
              "the context pool must take a whole warp, in whole warps");
#else
  constexpr bool kRtuPooled = false;
  constexpr uint32_t kRtuCtxPool = VX_CFG_RTU_NUM_CTX;
#endif
// Under the pool one reserve of kRtuSlotReserve slots serves the whole core in
// place of the per-warp claim: a trace whose warp holds none of its core's
// slots launches while more than kRtuSlotReserve are free, one whose warp holds
// one into any free slot. The reserve is one slot (none when the core has one).
constexpr bool kRtuSharedReserve = kRtuPooled;
constexpr uint32_t kRtuSlotReserve = (1 < kRtuSlotsPerCore) ? 1 : (kRtuSlotsPerCore - 1);
static_assert(kRtuSlotsPerCore >= 1 && kRtuSlotsPerCore * kRtuCoresPerRtu == VX_CFG_RTU_NUM_SLOTS,
              "RTU slots must be a whole number per core served");
static_assert(kRtuHandles <= (1u << VX_RT_CB_HANDLE_BITS),
              "a trace handle must fit the CONTINUE's handle field");

// The traversal front end is one machine shared by the WHOLE context array: a
// three-stage pipeline over the context store (SELECT a ready context, ALIGN its
// RAM reads, EXEC one FSM state), as the device's. The stages overlap across
// different contexts, so the front end takes one context per cycle. One context
// is never in two stages at once, and the self-wake its EXEC raises for its next
// state is registered before it joins the select arbiter, whose grant is a
// register too: a context advances one state every kRtuStateTurnCycles cycles
// (SELECT, ALIGN, EXEC, the registered wake). A lone context walks at that pace;
// four or more interleave and the front end retires a state every cycle.
constexpr uint32_t kRtuStateTurnCycles = 4;

// Fused walk steps, under the pool with a BVH scene (VX_CFG_RTU_BVH_WIDTH > 0):
// the walker folds the take of a fetched line into the pass that uses it,
// the next request into the step's last pass, a node's box FEED into its
// dispatch, and its pushes into the pass the collection wakes: two passes per
// internal node instead of about nine. As in the scheduler, a triangle keeps
// the pass that feeds its PE, the scene header's pass does not issue the root's
// fetch, and the stack holds a row of siblings per node (VX_CFG_RTU_STACK_DEPTH
// rows). A node's children reach the box PE through a feed lane: the lane takes
// the node the cycle after its dispatch and feeds one child a cycle.
constexpr bool kRtuFuse = kRtuPooled && (VX_CFG_RTU_BVH_WIDTH != 0);
// VX_CFG_RTU_PASS_DIET_ENABLE (fused walks only), as in the scheduler: the pass
// that ends a leaf or finds no child to descend into also pops the stack and
// issues the popped node's fetch, so a pop takes no pass of its own.
#ifdef VX_CFG_RTU_PASS_DIET_ENABLE
constexpr bool kRtuDiet = kRtuFuse;
#else
  constexpr bool kRtuDiet = false;
#endif
// Cycles a fused dispatch's feed lane adds to the box park ahead of a child's
// PE entry: the queue write, the lane's take, then one per earlier child.
constexpr uint32_t kRtuFeedLatency = 2;
// Jobs a feed lane's queue holds (VX_rtu_box_feed DEPTH): a dispatch that finds
// it full runs again a turn later, as one that finds no collector entry free.
constexpr uint32_t kRtuFeedQueueDepth = 4;
// VX_CFG_RTU_FE_WIDTH front-end lanes, as in the scheduler: lane b selects
// among the contexts whose index is b modulo the lane count, one a cycle, with
// a round-robin per group of its own.
constexpr uint32_t kRtuFeWidth = VX_CFG_RTU_FE_WIDTH;
static_assert(kRtuFeWidth == 1 || kRtuFeWidth == 2, "VX_CFG_RTU_FE_WIDTH must be 1 or 2");
static_assert(kRtuFeWidth == 1 || kRtuFuse,
              "VX_CFG_RTU_FE_WIDTH 2 needs VX_CFG_RTU_CTX_POOL_ENABLE and a BVH scene");
// Box PEs: one per front-end lane under fused steps, each fed by its own feed
// lane at one box a cycle.
constexpr uint32_t kRtuBoxPes = kRtuFuse ? kRtuFeWidth : 1;

// Every FSM state a context runs is one pass through the front end, so a step
// costs the front end exactly the states the scheduler's own state list takes
// for it; the walker counts them (PerfStats::walk_passes) beside the pass that
// takes each fetched line and the one that requests the next. A fresh CW-BVH
// ray, or one reloaded from its spill record, opens on one reciprocal issue
// per axis and the pass that takes the last result (DIET: one issue pass for
// all three axes, then the take).
constexpr uint32_t kRtuSetupPasses = kRtuDiet ? 2 : 4;

// The PE pipes are sized from the same config knobs as the device's FMA and
// reciprocal latencies. The PEs are FP32 only, so their FMA depth is the FP32
// datapath's, VX_CFG_FMA_F32_LATENCY, which the D extension does not deepen
// (VX_CFG_FMA_LATENCY, 12 with D against 8, is the FP64-capable core's), and at
// least 6 + LATENCY_IMUL, where the RTL's soft FMA keeps an inferred multiply
// (VX_rtu_pkg RTU_LATENCY_FMA).
constexpr uint32_t kRtuImulLatency = 3;            // LATENCY_IMUL, VX_platform.vh, every target
constexpr uint32_t kRtuRcpLat = VX_FP_RCP_LATENCY; // table reciprocal pipe depth
// the per-ray reciprocal, one axis per issue
constexpr uint32_t kRtuSetupLatency = kRtuRcpLat;
// DIET: one pass issues axis 0 and the reciprocal's trail the other two on the
// next two cycles, so the park on the last axis is two cycles longer and setup
// takes the issue and the take: two passes.
constexpr uint32_t kRtuRecipParkLatency = kRtuSetupLatency - 1 + (kRtuDiet ? 2 : 0);
constexpr uint32_t kRtuLatencyFma = (VX_CFG_FMA_F32_LATENCY > 6 + kRtuImulLatency)
                                        ? VX_CFG_FMA_F32_LATENCY
                                        : (6 + kRtuImulLatency);
// Per-instance transform latency: three dependent FMAs.
constexpr uint32_t kRtuXformLatency = 3 * kRtuLatencyFma;

// The fill engine launches a trace's lanes one at a time: an
// active lane reads its ray beats out of staging one per cycle and lands a
// cycle after the last, a masked lane costs one cycle. A TRACE.PL lane reads its
// config beats as well: flags|cull and the scene's XLEN/32 words. One trace
// fills at a time.
constexpr uint32_t kRtuFillRayBeats = 8;
constexpr uint32_t kRtuPlCfgBeats = 1 + VX_CFG_XLEN / 32;
constexpr uint32_t kRtuFillLaneCycles = kRtuFillRayBeats + 1;
constexpr uint32_t kRtuFillPlLaneCycles = kRtuFillRayBeats + kRtuPlCfgBeats + 1;
constexpr uint32_t kRtuFillSkipCycles = 1;

// The record write-back walk: the RTU owns one write port into the
// hit windows and walks a record through it one word at a time. A word costs a
// read-issue cycle, a capture cycle per row it reads (a candidate's hit word
// reads the candidate row and the committed-hit row), and a send; the walk takes
// one cycle to claim the port.
//   terminal:  7 hit words (read, capture, send), the payload (issue, send;
//              XLEN/32 words), the hitAttribute (read, capture, send), the
//              status (issue, send)
//   candidate: 7 hit words (two reads), 6 object-ray words (one read), the
//              callback type, SBT index and handle, then payload, attribute and
//              status as above
constexpr uint32_t kRtuWbClaim = 1;
constexpr uint32_t kRtuWbPayloadCycles = 2 * (VX_CFG_XLEN / 32);
constexpr uint32_t kRtuWbTerminalCycles = kRtuWbClaim + 7 * 3 + kRtuWbPayloadCycles + 3 + 2;
constexpr uint32_t kRtuWbCandidateCycles = kRtuWbClaim + 7 * 5 + 6 * 3 + 2 + 3 + 2 + kRtuWbPayloadCycles + 3 + 2;
// The walk reads t_max back from the staging RAM, and a candidate's six
// object-ray words too; each read takes the staging read port from the fill.
constexpr uint32_t kRtuWbTerminalStgReads = 1;
constexpr uint32_t kRtuWbCandidateStgReads = 1 + 6;
// A spill record: VX_RT_SPILL_ROWS rows of one word per lane. A row wider
// than a line goes to memory as line-sized parts, a lane group each. The
// eviction holds the record port while it claims it and then reads and
// captures each row in turn and sends its parts; the SPILLED notice goes
// ahead of the rows.
constexpr uint32_t kRtuSpillRowBytes = VX_CFG_NUM_THREADS * 4;
constexpr uint32_t kRtuSpillParts = (kRtuSpillRowBytes > VX_CFG_MEM_BLOCK_SIZE)
                                        ? kRtuSpillRowBytes / VX_CFG_MEM_BLOCK_SIZE
                                        : 1;
constexpr uint32_t kRtuSpillPartBytes = kRtuSpillRowBytes / kRtuSpillParts;
static_assert((kRtuSpillRowBytes <= VX_CFG_MEM_BLOCK_SIZE && VX_CFG_MEM_BLOCK_SIZE % kRtuSpillRowBytes == 0) || kRtuSpillRowBytes % VX_CFG_MEM_BLOCK_SIZE == 0,
              "a spill row must divide a line, or be a whole number of lines");
static_assert((kRtuSpillParts & (kRtuSpillParts - 1)) == 0,
              "a spill row must split into a power-of-two number of parts");
// a row is read out of the window store and captured before its parts go out
constexpr uint32_t kRtuSpillRowReadCycles = 2;
constexpr uint32_t kRtuSpillWalkCycles = 1 + (kRtuSpillRowReadCycles + kRtuSpillParts) * VX_RT_SPILL_ROWS;
constexpr uint32_t kRtuSpillWalkParts = VX_RT_SPILL_ROWS * kRtuSpillParts;
// A trace brought back with candidates parked reloads their walk state once its
// rows are in: a cycle to ask for the record port and one to claim it, a read
// and a capture for each of three rows, then a cycle per lane to load it.
constexpr uint32_t kRtuRestoreCxCycles = 2 + 2 * 3 + VX_CFG_NUM_THREADS;
// A freed slot is seen by the launch rule through a register, and the launch
// it admits is taken the cycle after.
constexpr uint32_t kRtuSlotReuseCycles = 2;
// A CONTINUE's two beats, then the resume walk: a cycle to start it, every
// accepted candidate copied into its lane's committed hit field by field (read,
// capture, write; the distance first also reads the shader's t and the committed
// t, and compares them a cycle before deciding), then its hitAttribute (read,
// capture, merge). With nothing accepted the walk only clears the batch.
constexpr uint32_t kRtuContinueBeats = 2;
constexpr uint32_t kRtuResumeAcceptCycles = kRtuContinueBeats + 1 + 7 * 3 + 5 + 3;
constexpr uint32_t kRtuResumeIgnoreCycles = kRtuContinueBeats + 1;
// The commit engine stages what a walk step decides into the hit windows, one
// row per cycle behind a queue of the steps' results: a committed opaque hit
// writes its 7 hit rows, a staged candidate its 7 attribute rows, its SBT index
// and its key, and a candidate inside a BLAS its object ray as well. A trace's
// record waits for the engine to go idle. The queue holds four results, the one
// being staged among them; a pass that decides a fifth runs again later.
constexpr uint32_t kRtuCommitQueueDepth = VX_RT_COMMIT_QUEUE_DEPTH;
// The box collector holds this many nodes' box tests in flight, across every
// context (VX_CFG_RTU_COLL_SIZE, as the scheduler's); a dispatch that finds
// none free runs again a turn later.
constexpr uint32_t kRtuBoxCollectors = VX_CFG_RTU_COLL_SIZE;
constexpr uint32_t kRtuCommitHitRows = 7;
constexpr uint32_t kRtuCommitCandRows = 7 + 2;
constexpr uint32_t kRtuCommitObjRows = 6;
// Once a round's walks are over and the commit engine is idle, the barrier
// walker finalises it: the lanes that ended this round on a hit with a
// closest-hit shader have their 7 hit rows copied to the callback rows (read,
// capture, write), and those that missed with a miss shader have 3 attribute
// rows zeroed. Its last write ends the job a cycle later. The walker runs the
// job twice: the round reads as finalised only the cycle after the job ends,
// and the walker, idle by then, takes it again.
constexpr uint32_t kRtuFinChsCycles = 7 * 3;
constexpr uint32_t kRtuFinMissCycles = 3;
constexpr uint32_t kRtuFinRuns = 2;

// TLAS instance record (64 B). Lives inline after the scene header for
// "TLAS + inline BLAS" layout.
//   floats 0..11   = 3x4 affine transform (rows r0|r1|r2), world→object
//   uint32 [48..52) = blas_byte_offset
//   uint32 [52..56) = custom_id (Vulkan VK_INSTANCE_CUSTOM_INDEX_KHR)
//   uint32 [56..60) = cull_mask (low byte = Vulkan instance mask;
//                     walker skips the instance if
//                     (instance_mask & ray.cull_mask) == 0). A 0 here
//                     means "no ray hits this instance" per Vulkan,
//                     so scene generators must set 0xff for the
//                     no-culling default. Bits 15..8 carry the instance
//                     flags byte (VkGeometryInstanceFlagBits); the low byte
//                     alone gates culling.
//   uint32 [60..64) = reserved
constexpr uint32_t kRtuInstanceStride = 64;
constexpr uint32_t kRtuInstanceBlasOffOff = 48;
constexpr uint32_t kRtuInstanceCustomIdOff = 52;
constexpr uint32_t kRtuInstanceCullMaskOff = 56;

// Layout guard: bind the flat-list TLAS byte offsets above to the CW-BVH
// `VxBvhInstance` struct (rtu_bvh.h) so the two 64 B instance-record layouts —
// selected at runtime by scene_kind (flat-list vs BVH4/6) — cannot silently
// diverge (a change to one layout would compile clean and only surface as a
// wrong-cull/instance-id bug on the other scene path).
//   Shared prefix [0..56): MUST match (same stride, blas-offset, custom-id).
static_assert(kRtuInstanceStride == kVxBvhInstanceStride, "flat/BVH instance stride diverged");
static_assert(kRtuInstanceBlasOffOff == kVxBvhInstanceBlasOff, "flat/BVH BLAS-offset diverged");
static_assert(kRtuInstanceCustomIdOff == kVxBvhInstanceCustomOff, "flat/BVH custom-id diverged");
//   Tail [56..64): INTENTIONALLY divergent — flat cull_mask@56 (no instance_id);
//   BVH instance_id@56 + cull_mask@60. Pin both ends so neither drifts unnoticed.
static_assert(kRtuInstanceCullMaskOff == 56, "flat TLAS cull_mask offset drifted");
static_assert(kVxBvhInstanceIdOff == 56, "BVH instance_id offset drifted");
static_assert(kVxBvhInstanceCullOff == 60, "BVH cull_mask offset drifted");

// VkGeometryInstanceFlagBits (low byte) packed into the reserved second byte
// (bits 15..8) of the cull_mask word — cull_mask uses only its low byte. Kept
// out of the cull-overlap test (which masks 0xff) and composed with the ray /
// per-tri classifier by classify_tri_hit.
constexpr uint32_t kRtuInstanceFlagsShift = 8; // within cull_mask word
constexpr uint32_t kRtuInstanceFlagsMask = 0xffu;
constexpr uint32_t kRtuInstanceFlagTriCullDis = 0x1u;  // TRIANGLE_FACING_CULL_DISABLE
constexpr uint32_t kRtuInstanceFlagTriFlip = 0x2u;     // TRIANGLE_FLIP_FACING
constexpr uint32_t kRtuInstanceFlagForceOpaque = 0x4u; // FORCE_OPAQUE
constexpr uint32_t kRtuInstanceFlagForceNoOpq = 0x8u;  // FORCE_NO_OPAQUE

// Per-TLAS instance-count cap.
constexpr uint32_t kRtuMaxInstancesPerTlas = 4;

// The scene is fetched on demand — one line at a time, as the walk discovers
// it — so there is no whole-structure line budget to size. A malformed
// acceleration structure is bounded by the walker's node-visit ceiling instead.

// ════════════════════════════════════════════════════════════════════
// 3. Math primitives (intersection helpers in rtu_isect.{h,cpp} use these)
// ════════════════════════════════════════════════════════════════════

struct Vec3 {
  float x, y, z;
  Vec3 operator-(const Vec3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
};

inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return { a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x };
}

inline float dot(const Vec3& a, const Vec3& b) {
  return a.x*b.x + a.y*b.y + a.z*b.z;
}

// ════════════════════════════════════════════════════════════════════
// 4. Trace and context state (consumed by RtuCore::Impl, walkers, MemoryEngine)
// ════════════════════════════════════════════════════════════════════

// The life of a staged trace, from the arm that fills its staging entry to the
// consumption of its terminal record. The hit window holds one record per warp,
// which fixes when a record may be written to it: at once when its warp holds a
// single open trace, otherwise only once a WAIT names it.
enum class TraceState : uint8_t {
  READY,     // rays complete; waiting for a slot (or, mid-trace, to re-walk)
  WALKING,   // contexts bound; the rays are traversing
  HELD,      // record ready, not yet asked for
  WRITING,   // the record is being written to the window
  CBWAIT,    // a candidate record is in the window; awaits the CONTINUE
  DELIVERED, // the terminal record is in the window; awaits its WAIT
};

// One traversal context: the live BVH walk of a single ray. Context
// slot * NUM_THREADS + lane belongs to that lane of the trace the slot walks;
// it is bound when the lane's ray launches and released when its walk ends.
enum class CtxState : uint8_t {
  IDLE,             // unbound
  PROBE,            // has every byte it needs; step the walk
  PE,               // box / tri tests draining through the shared PEs
  REQ,              // wants a line; contends for the memory front end
  WAIT,             // its line is in flight
  DONE              // walk complete; its result is written back to the slot
};

struct LaneState {
  bool   active = false;
  bool   hit    = false;            // a *committed* hit (best so far)
  float  hit_t  = 0.f;
  uint32_t hit_attr = 0;   // the accepted candidate's hitAttribute
  float  hit_u  = 0.f;
  float  hit_v  = 0.f;
  uint32_t hit_prim = 0;
  // Vulkan gl_GeometryIndexEXT (slot 23). BVH4/6 leaves carry it in the
  // leaf header; the walker stashes the committed/candidate leaf's value
  // here so emit_completions / CB_YIELD can report it. Flat-list scenes
  // have no per-geometry split, so it stays 0 there.
  uint32_t hit_geometry  = 0;
  uint32_t cand_geometry = 0;
  uint32_t cand_instance = 0;
  uint32_t cand_custom   = 0;
  // Candidate hit + yield state. When a non-opaque triangle intersects, its
  // attrs are stashed here until the lane's batch is returned and decided.
  bool   cb_pending      = false;
  uint32_t cb_type       = 0;
  uint32_t sbt_idx       = 0;
  float  cand_t          = 0.f;
  float  cand_u          = 0.f;
  float  cand_v          = 0.f;
  uint32_t cand_prim     = 0;
  // Object-space ray captured at BLAS entry. hit_obj_* is the
  // committed hit's object ray (read by a CHS via
  // VX_RT_OBJECT_RAY_*); cand_obj_* is the yield candidate's object ray
  // (read by an AHS/IS). For top-level / TriList (no-instance) hits this
  // equals the world ray.
  float  hit_obj_o[3]    = {0.f, 0.f, 0.f};
  float  hit_obj_d[3]    = {0.f, 0.f, 0.f};
  float  cand_obj_o[3]   = {0.f, 0.f, 0.f};
  float  cand_obj_d[3]   = {0.f, 0.f, 0.f};
  uint32_t hit_instance_id = 0;
  uint32_t hit_instance_custom = 0;
  // Multi-candidate traversal. A verdict that does not end the ray resumes its
  // walk above the decided candidate's (t, key); `walk_needed` marks the lanes
  // the next promote binds contexts to.
  uint64_t cand_key   = 0;
  bool     has_floor  = false;
  float    floor_t    = 0.f;
  uint64_t floor_key  = 0;
  bool     walk_needed = false;
  // The trace's walks have reached a procedural AABB (a lane flag of the spill
  // record, so it survives an eviction). Without one, the re-walk after an
  // accepted any-hit candidate can find nothing, so the lane ends instead.
  bool     proc_seen  = false;
};

struct TraceEntry {
  bool      in_use = false;
  TraceState state = TraceState::READY;
  RtuReq    req;
  std::array<LaneState, VX_CFG_NUM_THREADS> lanes = {};
  uint32_t src = 0;   // the core of the RTU's group that armed it
  uint32_t gen = 0;   // the unit's generation of this handle
  int32_t tslot = -1; // traversal slot it holds, from launch to release
  // A WAIT asked for the record before it was ready; write it when it is.
  bool waited = false;
  bool wait_last = false; // ... and its lanes were the last to read it
  // The record being written was asked for: a terminal is consumed on landing
  // when the WAIT that asked was the trace's last.
  bool wb_waited = false;
  bool wb_last = false;
  uint64_t write_done_at = 0;
  RtuRsp record; // the record last written, for a REFETCH
  // Rays of this trace still walking. The record is ready when the count
  // reaches zero, and each context releases itself the moment its own ray
  // retires rather than waiting for the slowest sibling.
  uint32_t  ctx_pending = 0;
  // The lanes walking this round, and when the round's finalise walk is over.
  uint64_t round_lanes = 0;
  bool fin_started = false;
  uint64_t fin_done_at = 0;
  // Coherency gather: 3-bit octant signature.
  uint8_t   coh_signature = 0;
  // The RTU tick at which the trace's resume walk has finished; until then a
  // decided batch neither re-walks nor writes its record.
  uint64_t ready_at = 0;
  // A verdict of the batch being answered committed a candidate.
  bool batch_accepted = false;
  // When it last parked on its warp (record held, candidate awaiting its
  // CONTINUE, terminal delivered): an eviction started then is called off if
  // it has moved on since.
  uint64_t parked_at = 0;
  // Evicted to its spill record: its slot went to another trace.
  bool spilled = false;
  // Waiting to be brought back (for a WAIT kept in `restore_wait`, or for a
  // CONTINUE the unit holds), then its rows reloading.
  bool restoring = false;
  bool restore_has_wait = false;
  RtuReq restore_wait;
  uint64_t restore_fill_done = 0;
  uint64_t restore_cx_done = 0; // ... then its candidates' walk state loading
  // Brought back and not yet served: not evictable until it is.
  bool pinned = false;
  // Its contexts were reloaded from the spill record without their
  // reciprocals: a re-walk sets them up again.
  bool reloaded = false;
  // Its warp started over: let go once parked, with no record written.
  bool orphan = false;
  // the context pool: the context each lane walks in, and the lanes that hold
  // theirs across a CONTINUE
  std::array<int32_t, VX_CFG_NUM_THREADS> lane_ctx = {};
  uint64_t held_lanes = 0;
};

// A point of a walk where a pass does more than advance its context: the
// context parks on a PE behind the pass that fed it, the pass that decided a
// hit or a candidate hands its rows to the commit engine, or a pass takes or
// gives back a box collector entry (a node's box tests from its dispatch to its
// last push, a procedural box from its dispatch to its result). `pass` is the
// walk's pass count there (PerfStats::walk_passes).
enum class WalkEventKind : uint8_t {
  BOX_PARK,
  TRI_PARK,
  XFORM_PARK,
  RECIP_PARK,
  COMMIT,
  COLL_TAKE,
  COLL_FREE
};

struct WalkEvent {
  uint64_t pass = 0;
  WalkEventKind kind = WalkEventKind::COMMIT;
  uint32_t rows = 0; // a commit's rows
  uint32_t feed = 0; // a fused box park's feed-lane cycles
};

// The functional scene image a context walks through: the lines it has already
// pulled, keyed by address. A read of a line it does not hold is a miss — the
// walker reports it and stops, and the context fetches it. That is the whole
// demand-fetch model: the walk itself discovers the fetch stream.
//
// A triangle or instance record is read by its own fetch, whether or not its
// lines arrived with the leaf: the walker's fetch buffer holds one image, so
// the hardware requests each record of a leaf in turn. `records` holds the
// (record, line) fetches the walk has completed; a record line missing from it
// is a miss on that line even when the line itself is held.
struct SceneView {
  const std::unordered_map<uint64_t, LineBuf>* lines = nullptr;
  const std::unordered_set<uint64_t> *records = nullptr;
  uint64_t base_line = 0;   // line holding the scene's first byte
  uint32_t byte_off  = 0;   // scene base within that line
  bool     miss      = false;
  uint64_t miss_line = 0;
  bool miss_record = false; // the miss is a record fetch
  uint64_t miss_key = 0;    // its (record, line) key
  std::vector<WalkEvent> *events = nullptr; // where the walk records its events, in order
};

struct Context {
  bool     valid = false;
  CtxState state = CtxState::IDLE;
  // Where the context goes once its PE work has drained: back to fetch the node
  // the walk stopped on, or out, its ray retired.
  CtxState next_state = CtxState::PROBE;
  uint32_t trace = 0; // the trace entry whose lane it walks
  uint32_t lane  = 0;
  // Lines this context has pulled. The hardware keeps one fetch buffer and re-reads
  // a node it revisits; the model keeps the bytes so the walk can be replayed
  // deterministically, and charges a fetch for every line the walk first
  // touches.
  std::unordered_map<uint64_t, LineBuf> lines;
  std::unordered_set<uint64_t> records; // record fetches completed
  uint64_t base_line = 0;
  uint32_t byte_off  = 0;
  uint64_t req_addr  = 0;    // the line it wants (REQ / WAIT)
  bool req_record = false;   // the request fetches a record (req_key)
  uint64_t req_key = 0;
  // The step's runs, in order: the FSM states each owes the shared front end,
  // what its last state does beside (the rows it hands the commit engine, the
  // box collector entry it gives back or takes), then the cycles the context
  // parks on a PE. fe_ready_at is the first tick the front end can select the
  // context again: its previous state is still in the pipeline, or it is
  // parked, until then.
  struct StepRun {
    uint32_t passes = 0;
    uint32_t rows = 0;
    bool coll_free = false;
    bool coll_take = false;
    uint32_t lat = 0;
    uint32_t feed_boxes = 0; // fused: the boxes its last pass hands a feed lane
  };
  std::vector<StepRun> runs;
  uint32_t run = 0;      // the run the front end is on
  uint64_t start_at = 0; // the tick its ray lands (the fill engine's pace)
  uint64_t fe_ready_at = 0;
  // Cumulative test counts already charged. A probe re-runs the walk from the
  // root, so the work of the newest step is the difference against these.
  uint64_t chg_box = 0, chg_tri = 0, chg_inst = 0, chg_restart = 0;
  uint64_t chg_nodes = 0, chg_leaves = 0;
  uint64_t chg_passes = 0, chg_box_parks = 0, chg_events = 0;
  // The ray has not fetched yet: its first step is the ray setup and the
  // scene-header request, not a fetched line.
  bool launch = false;
  bool hdr = false;   // ... and its next step takes the scene header
  bool setup = false; // ... and it opens on the reciprocals
};

// ════════════════════════════════════════════════════════════════════
// 5. Performance counters (surfaced via RtuCore::perf_stats())
// ════════════════════════════════════════════════════════════════════

struct PerfStats {
  uint64_t traces      = 0;   // warp-level traces accepted
  uint64_t rays        = 0;   // active lanes of those traces
  uint64_t rays_hit    = 0;
  uint64_t rays_miss   = 0;
  uint64_t mem_reads   = 0;
  // BVH4 walker observability.
  uint64_t bvh_nodes_fetched     = 0;
  uint64_t bvh_leaves_fetched    = 0;
  uint64_t bvh_instance_descents = 0;
  uint64_t bvh_box_tests         = 0;
  uint64_t bvh_tri_tests         = 0;
  // Short-stack overflow events: pushes past the VX_CFG_RTU_STACK_DEPTH HW
  // stack. SimX keeps an unbounded stack (never misses a hit); each overflow
  // entry is one the HW must re-descend for via trail-based restart, charged
  // in the cost model.
  uint64_t bvh_stack_restarts    = 0;
  // Front-end passes the walk's steps take, past the one that takes each
  // fetched line and short of the one that requests the next, and the box
  // collections it parks on.
  uint64_t walk_passes = 0;
  uint64_t walk_box_parks = 0;
  // Rows the walk queued for the commit engine.
  uint64_t walk_commit_rows = 0;
  // Callback-pipeline counters.
  uint64_t ahs_callbacks       = 0;
  uint64_t chs_callbacks       = 0;
  uint64_t miss_callbacks      = 0;
  uint64_t is_callbacks        = 0;
  uint64_t reformation_yields  = 0;
  // Coherency gather.
  uint64_t coherency_hits      = 0;
  uint64_t coherency_misses    = 0;
  // Ticks in which the RTU sent a memory request, and states the shared
  // select-align-execute front end retired. Three times the latter is the front
  // end's occupancy — the RTU's real throughput ceiling — and read against
  // bvh_box_tests it answers the question the merge stage hangs on: if the front
  // end is the bottleneck, collapsing duplicate fetches saves bandwidth, not
  // time.
  uint64_t mem_issue_ticks      = 0;
  uint64_t front_end_busy_ticks = 0;
  // Fetches the front end folded onto an already-in-flight line: the leader
  // compare catches contexts that go runnable together, the MSHR CAM catches
  // one that has drifted a cycle behind. mem_reads counts what actually went
  // out, so merged / (merged + mem_reads) is the duplicate rate.
  uint64_t fetches_merged      = 0;
  uint64_t mshr_full_stalls    = 0;
  // Parked traces spilled to make room, spilled traces brought back, records
  // written again for a later WAIT, and traces flushed because their warp
  // started over with them open.
  uint64_t evictions = 0;
  uint64_t restores = 0;
  uint64_t refetches = 0;
  uint64_t leaks = 0;
  // Context occupancy, summed per tick: bound counts contexts allocated to a
  // slot, active counts those still walking. bound - active is the tail — the
  // contexts sitting finished while their slot waits for its slowest ray.
  uint64_t ctx_bound_ticks     = 0;
  uint64_t ctx_active_ticks    = 0;
  uint64_t slot_busy_ticks     = 0;
  uint64_t rtu_busy_ticks = 0; // ticks with any slot in use
  // SIMD-PE cycle accounting: pipeline cycles charged across every context's
  // traversal, and ticks where at least one context was draining them.
  uint64_t walker_cycles_total = 0;
  uint64_t walker_busy_ticks   = 0;

  PerfStats& operator+=(const PerfStats& rhs) {
    traces                 += rhs.traces;
    rays                   += rhs.rays;
    rays_hit               += rhs.rays_hit;
    rays_miss              += rhs.rays_miss;
    mem_reads              += rhs.mem_reads;
    bvh_nodes_fetched      += rhs.bvh_nodes_fetched;
    bvh_leaves_fetched     += rhs.bvh_leaves_fetched;
    bvh_instance_descents  += rhs.bvh_instance_descents;
    bvh_box_tests          += rhs.bvh_box_tests;
    bvh_stack_restarts     += rhs.bvh_stack_restarts;
    bvh_tri_tests          += rhs.bvh_tri_tests;
    walk_passes += rhs.walk_passes;
    walk_box_parks += rhs.walk_box_parks;
    walk_commit_rows += rhs.walk_commit_rows;
    ahs_callbacks          += rhs.ahs_callbacks;
    chs_callbacks          += rhs.chs_callbacks;
    miss_callbacks         += rhs.miss_callbacks;
    is_callbacks           += rhs.is_callbacks;
    reformation_yields     += rhs.reformation_yields;
    coherency_hits         += rhs.coherency_hits;
    coherency_misses       += rhs.coherency_misses;
    front_end_busy_ticks   += rhs.front_end_busy_ticks;
    mem_issue_ticks        += rhs.mem_issue_ticks;
    fetches_merged         += rhs.fetches_merged;
    mshr_full_stalls       += rhs.mshr_full_stalls;
    evictions += rhs.evictions;
    restores += rhs.restores;
    refetches += rhs.refetches;
    leaks += rhs.leaks;
    ctx_bound_ticks        += rhs.ctx_bound_ticks;
    ctx_active_ticks       += rhs.ctx_active_ticks;
    slot_busy_ticks        += rhs.slot_busy_ticks;
    rtu_busy_ticks         += rhs.rtu_busy_ticks;
    walker_cycles_total    += rhs.walker_cycles_total;
    walker_busy_ticks      += rhs.walker_busy_ticks;
    return *this;
  }
};

}}  // namespace vortex::rtu

// ════════════════════════════════════════════════════════════════════
// Re-exports — code outside vortex::rtu (cluster.cpp, sfu_unit.cpp,
// scheduler.cpp) uses vortex::RtuReq etc. Keep those names alive in
// the parent vortex:: namespace.
// ════════════════════════════════════════════════════════════════════

namespace vortex {
  using RtuReqKind    = ::vortex::rtu::RtuReqKind;
  using RtuRspKind    = ::vortex::rtu::RtuRspKind;
  using RtuReq        = ::vortex::rtu::RtuReq;
  using RtuRsp        = ::vortex::rtu::RtuRsp;
  using RtuBusArbiter = ::vortex::rtu::RtuBusArbiter;
}

#endif  // _VX_RTU_TYPES_H_
