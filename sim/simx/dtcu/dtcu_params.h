// Copyright © 2019-2026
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

#pragma once

// Native-tile geometry + descriptor ABI, shared with the host and the device kernel.
#include "dtcu_cfg.h"

// v3.0 note: HW config arrives as -DVX_CFG_* flags (TOML -> ci/gen_config.py);
// there is no legacy "constants.h". The pre-v3 names used here were remapped:
//   DCACHE_NUM_BANKS -> VX_CFG_DCACHE_NUM_BANKS
//   DCACHE_WORD_SIZE -> (VX_CFG_XLEN / 8)   (dcache delivers one XLEN word/bank/cycle)
//   L2_MSHR_SIZE     -> VX_CFG_L2_MSHR_SIZE

// ---------------------------------------------------------------------------
// DTCU latency model parameters (see claude_doc "DTCU Latency Modeling").
// Shared by the compute datapath (dtcu.cpp) and the TMA engine (dtcu_tma.cpp).
// All are #ifndef-guarded so they can be overridden at build time via -D... .
//
// DTCU_{SOCKET,CLUSTER}_NUM_PE: how many in-core-TCU processing elements this engine's
//   matrix array is built from. NOT a MAC rate -- the rate is DERIVED from it, because
//   "the DTCU is the same PE in a different place" should be a structural fact and not a
//   number somebody matched by hand.
//
//   A PE is exactly what tcu/tcu_fedp.h's FEDP<>::eval is: one cfg::tcK-word chunk per
//   cycle, accumulator in and out. Its MAC rate therefore falls out of the format --
//   cfg::tcK * i_ratio, so 4*2 = 8 MACs/cycle at fp16 and 4*4 = 16 at fp8, through the
//   same wires. execute_mma() already calls that function and chains only the value
//   between calls, so the timing model now counts the same thing the functional model
//   does instead of dividing by a constant.
//
//   For scale: one in-core TCU is NUM_TCU_BLOCKS * NUM_TCU_LANES = 4 * 32 = 128 PEs, or
//   1,024 MACs/cycle at fp16 (measured: 256 TCU uops per core for a 128x64x32 GEMM, i.e.
//   256 MACs/uop, x4 blocks). So the socket engine at 2 PEs is 1/64 of one core's array
//   and the cluster engine at 4 PEs is 1/32 -- which is the opposite of flattering, and
//   is the honest starting point for widening it deliberately. These values reproduce the
//   previous hand-set 16 and 32 MACs/cycle exactly.
#ifndef DTCU_SOCKET_NUM_PE
#define DTCU_SOCKET_NUM_PE 2
#endif
// FOUR times the socket engine's, because one cluster engine stands in for the four
// socket engines a cluster would otherwise have. That is what makes the 7-vs-8 comparison
// a comparison of PLACEMENT: same total array, same total accumulator bandwidth, different
// position and different native tile.
//
// It was 2x, and at 2x the measurement was not about placement at all. Four socket engines
// sustain 4 x 15.81 = 63.26 MAC/cyc; one cluster engine at 2x sustained 31.81, and mode 8
// came in 1.99x-2.05x behind mode 7 at every shape measured -- the array ratio exactly,
// with nothing left over. Halving the silicon and then reporting the placement lost is not
// a result about placement.
#ifndef DTCU_CLUSTER_NUM_PE
#define DTCU_CLUSTER_NUM_PE (4 * DTCU_SOCKET_NUM_PE)
#endif

// VX_CFG_DTCU_D_PRETOUCH: read every D line of a tile once before its first store
// (dtcu_tma.cpp, build_op_req_lines_). 1 = reference behaviour: the read allocates the
// line in the write-through/no-write-allocate D-port cache and costs one DRAM read per
// D line. 0 = skip it; with the L2's full-sector no-fetch policy
// (VX_CFG_L2_WRITE_NOFETCH) the store allocates without a fill, so the touch's DRAM
// read is pure cost -- except that the consumer cores' L1 then misses on D
// (tests/regression/cgo27_motivation/docs/260916_DTCU_pretouch_RFC.md).
#ifndef VX_CFG_DTCU_D_PRETOUCH
#define VX_CFG_DTCU_D_PRETOUCH 1
#endif

// DTCU_COMPUTE_LATENCY: pipeline fill latency per native tile (cycles).
//   DERIVED, not chosen: it follows the in-core TCU's kMmaLatency, which upstream made a
//   function of VX_CFG_TCU_TYPE (5 for TFR, 17 BHF, 36 FPNEW, 54 DSP). It used to be a
//   hardcoded 6, picked by hand against a TCU that then changed under it in the merge and
//   left the two units' pipeline depths unrelated. The DTCU is the same arithmetic in a
//   different place, so it gets the same depth. -DDTCU_COMPUTE_LATENCY=... still overrides.

// Operand-buffer fill (TMA write into the operand SRAM) latency model. A scratchpad
// never misses, so we borrow the L1 dcache pipeline latency (1 cycle) rather than
// routing through the full cache model. (Fill BANDWIDTH is not a separate parameter:
// fill and operand-read share the same banked scratchpad, so the fill rate is just
// DTCU_SMEM_BANKS words/cycle -- see buffer_fill_cycles_() in dtcu_tma.cpp.)
#ifndef DTCU_BUF_LATENCY
#define DTCU_BUF_LATENCY 1
#endif

// Accumulator SRAM model -- a SEPARATE physical SRAM from the operand scratchpad
// (mirrors Gemmini's distinct sp_* vs acc_* params and Virgo's spad-in-SHM vs private
// accumulator; Hopper keeps the accumulator in registers). It is matrix-unit-private
// and accessed as a sequential read-modify-write (accum[m*tile_n + n]), so -- unlike
// the operand B-column read -- it has NO bank-stride conflict: a plain BW model, no
// swizzle. DTCU_ACC_BANKS = fp32 words/cycle (conflict-free, so banks == delivered BW).
// Lab decision: fixed 2-bank physical SRAM (matches the DTCU_SMEM_BANKS=2 scratchpad),
// not array-width-scaled. Override -DDTCU_ACC_BANKS=... to model a wider accumulator.
// PER ENGINE, and scaled with the tile the engine actually has. This was one global 2
// while the cluster engine's native tile is 64x32 = 2,048 output elements against the
// socket engine's 32x16 = 512 -- four times the area through the same two words per
// cycle. estimate_execute_cycles_() takes a max() of three stages, and at that ratio the
// accumulator wins it outright for the cluster engine: 2,049 cycles against the MAC
// array's 1,024 and the operand read's 513. The array could be made arbitrarily wide and
// nothing would move (measured: doubling NUM_PE changed the cluster by 0.00 %).
//
// Same accidental under-provisioning MACS_PER_CYCLE had before it was split per engine.
// Scaling banks with tile area keeps the accumulator off the critical path for both:
// socket 2*512/2 = 513, cluster 2*2048/8 = 513.
#ifndef DTCU_SOCKET_ACC_BANKS
#define DTCU_SOCKET_ACC_BANKS 2
#endif
// 4x the socket engine's, matching DTCU_CLUSTER_NUM_PE, so the cluster engine carries the
// array of the four socket engines it stands in for and the pair isolates PLACEMENT rather
// than silicon. Per unit of tile that is parity, not generosity: the socket engine holds
// 512 output elements across 2 banks, 256 per bank; the cluster holds 2,048 across 8, also
// 256 per bank. Both then sustain 63.26 MAC/cyc.
//
// This was 4 for a while, on the argument that the accumulator only has to stop binding
// (at 4 banks accum is 1,025 against a 1,024-cycle MAC term, so it is no longer the max).
// That argument is right about the bottleneck and wrong about the experiment: it left the
// cluster's MAC array at half, and the measured 8-vs-7 ratio came out 1.99-2.05x across
// five shapes -- the array ratio to three digits, with no placement signal in it at all.
#ifndef DTCU_CLUSTER_ACC_BANKS
#define DTCU_CLUSTER_ACC_BANKS (4 * DTCU_SOCKET_ACC_BANKS)
#endif
// Kept so -DDTCU_ACC_BANKS=N still overrides both at once, as the width sweep does.
#ifdef DTCU_ACC_BANKS
#undef DTCU_SOCKET_ACC_BANKS
#undef DTCU_CLUSTER_ACC_BANKS
#define DTCU_SOCKET_ACC_BANKS  DTCU_ACC_BANKS
#define DTCU_CLUSTER_ACC_BANKS DTCU_ACC_BANKS
#endif
#ifndef DTCU_ACC_LATENCY
#define DTCU_ACC_LATENCY DTCU_BUF_LATENCY
#endif

// Address-generation (AGU) setup latency per cache-line-list build. Software (the
// descriptor) supplies the GMEM base pointers / dims; the DTCU's AGU only does the
// per-tile stride arithmetic (base + tile_idx*stride) and coalesces into cache
// lines -- modeled as a small per-tile setup. Per-element generation overlaps the
// memory requests (not a separate stall). Mirrors Virgo/Gemmini's controller (the
// SIMT core issues high-level commands; the matrix-unit HW computes tile addresses).
#ifndef DTCU_ADDRGEN_CYCLES
#define DTCU_ADDRGEN_CYCLES 3
#endif

// Max in-flight operand-prefetch requests (multiple-outstanding). Grounded in the
// L2 the DTCU connects to: L2_MSHR_SIZE outstanding misses. Bank-level concurrency
// and contention are modeled by the L2 cache automatically.
#ifndef DTCU_MAX_OUTSTANDING
#define DTCU_MAX_OUTSTANDING VX_CFG_L2_MSHR_SIZE
#endif

// Native-tile geometry (DTCU_TILE_M / DTCU_TILE_N_MAX / DTCU_TILE_N_GRAN /
// DTCU_TILE_K_WORDS) is NOT defined here: it is part of the host/device/simulator
// contract and lives in sw/common/dtcu_cfg.h, included above. Only timing and
// microarchitecture parameters -- things the software side cannot observe -- belong
// in this file.

// Descriptor queue depth. The engine is asynchronous: dtensor_start hands over a
// descriptor and retires, so software must be able to keep more than one GEMM in
// flight or the issuing warp is forced to wait on the previous one. A pending entry is
// just a descriptor address, so depth is nearly free; it only has to be large enough
// that no core sharing the engine can be starved.
// The sharer set of each engine, which is what the depth has to cover:
//   cluster engine: every core in the cluster  -> VX_CFG_NUM_CORES (a per-CLUSTER count;
//                   constants.h derives NUM_SOCKETS from it as NUM_CORES / SOCKET_SIZE)
//   socket engine : the cores of one socket    -> VX_CFG_SOCKET_SIZE
//
// These two were previously swapped: the cluster engine, shared by NUM_CORES cores, was
// given NUM_SOCKETS*2 entries while the socket engine, shared by SOCKET_SIZE cores, was
// given NUM_CORES*2. At SOCKET_SIZE > 2 that made the cluster queue SMALLER than its own
// sharer set, which is exactly the starvation the comment above says depth exists to
// prevent -- and acceptance is not fair when it overflows: SimObjects tick in creation
// order, so the lowest-index core wins the last slot every time.
//
// Times two so a core can have one GEMM running and one queued behind it; +1 more is
// live in the engine itself (start() takes the non-busy path), giving 2N+1 in flight.
#ifndef DTCU_CLUSTER_QUEUE_DEPTH
#define DTCU_CLUSTER_QUEUE_DEPTH (VX_CFG_NUM_CORES * 2)
#endif
#ifndef DTCU_SOCKET_QUEUE_DEPTH
#define DTCU_SOCKET_QUEUE_DEPTH (VX_CFG_SOCKET_SIZE * 2)
#endif
// Single-engine builds (before the socket/cluster split) use the cluster depth.
#ifndef DTCU_QUEUE_DEPTH
#define DTCU_QUEUE_DEPTH DTCU_CLUSTER_QUEUE_DEPTH
#endif

// Operand SRAM bank count. The A/B operands share one banked SRAM; a bank delivers
// 1 word/cycle (the Vortex MemCrossBar rule), so a K-word operand vector takes
// (max words landing on one bank) cycles -- conflict-free = 1. Must be a power of two.
// Sweep parameter (RTL/FPGA pins the real value); banking matters only when the
// operand read becomes the bound (wider array / fewer banks).
// Cross-descriptor lookahead: while the LAST tile of a descriptor computes, fetch the next
// queued descriptor and its K0 (operands + C preload) into the free operand/accumulator
// buffers, and hand the finished descriptor's D store off to the background so the next
// GEMM starts as soon as its K0 lands. Without it every descriptor boundary exposes the
// descriptor read, the whole K0 fetch and the final store drain (mode 16 at s2048: 29 % of
// the engine timeline, result/260922_final.md §10).
#ifndef DTCU_DESC_LOOKAHEAD
#define DTCU_DESC_LOOKAHEAD 0
#endif
#ifndef DTCU_SMEM_BANKS
#define DTCU_SMEM_BANKS 2
#endif

// Operand-SRAM swizzle toggle. 0 = naive interleave (a B column, stride DTCU_TILE_N_MAX,
// aliases to one bank -> conflict). 1 = XOR-permute the bank select (fold the high
// row/K bits in) so the column spreads across banks -- the Hopper-TMA swizzle idea.
// Applied identically at fill+read in HW (functional values unchanged); in this timing
// model it only changes the bank distribution. Rebuild with -DDTCU_SWIZZLE=1 to compare.
#ifndef DTCU_SWIZZLE
#define DTCU_SWIZZLE 0
#endif

// ---- Operand-supply knobs, 2026-10-22 (To-Do 4.11 (b)-(e); vortex_dse/docs/261022_dtcu_supply_RFC.md) ----
// Every default below reproduces the simulator as it was before them, cycle for cycle and counter for
// counter; the cgo27 harness turns one on (through MOTI_EXTRA_CONFIGS until it is adopted) only under
// its own machine tag.

// (b) Fill as lines arrive. 0 = every line of a K tile is fetched and stashed first, then a FILL
// countdown of ceil(operand words / DTCU_SMEM_BANKS) + DTCU_BUF_LATENCY runs (plus, on K0, the
// accumulator init, added serially). 1 = the RTL plan's fill (DTCU_RTL_Conversion_Plan.md §5.2 FILL
// row, §5.3 retire): an arriving line is written into its SRAM as soon as a writer is free -- A/B lines
// by the operand writer (the line's words on its busiest bank_of_ bank, so the swizzle applies), C lines
// by the accumulator writer (16 words at the accumulator bank width), the two in parallel (separate
// SRAMs). A window entry stays held until its line is written: an arrived, unwritten line waits in a
// 64 B buffer of its entry (the DXA's per-slot structure). Zero fill of padding and of a ZERO_ACC tile
// is charged as writer jobs, as the countdown charges it, one cycle at a time in cycles when the writer
// has no arrived line (it needs no data and no entry). On K0 the issue interleaves operand and C lines:
// an operand line only while fewer than DTCU_FILL_STREAM_OP_CAP operand lines are unwritten.
#ifndef DTCU_FILL_STREAM
#define DTCU_FILL_STREAM 0
#endif
#ifndef DTCU_FILL_STREAM_OP_CAP
#define DTCU_FILL_STREAM_OP_CAP 6
#endif

// (c) L2 warm-up. 0 = off. 1 = while an output tile computes, the engine reads its successor tile's K0
// lines (C first, then B, then A; A skipped when the successor keeps the row band, B when it keeps
// the column band) with a data-less read whose response is dropped, so the demand K0 later hits.
// Issued only on a port the load and store channels left idle, into an empty request channel, under
// its own credit budget (not the demand window); a demand K0 kick cancels whatever is unissued. A
// design extension: the RTL plan has no L2 prefetch (RFC 261022 §2.0, §2.2).
#ifndef DTCU_L2_WARMUP
#define DTCU_L2_WARMUP 0
#endif
#ifndef DTCU_CLUSTER_L2_WARMUP_ENTRIES
#define DTCU_CLUSTER_L2_WARMUP_ENTRIES 8
#endif
#ifndef DTCU_SOCKET_L2_WARMUP_ENTRIES
#define DTCU_SOCKET_L2_WARMUP_ENTRIES 4
#endif

// (d) Demand window per engine. Both default to DTCU_MAX_OUTSTANDING (the single value used so far).
#ifndef DTCU_CLUSTER_MAX_OUTSTANDING
#define DTCU_CLUSTER_MAX_OUTSTANDING DTCU_MAX_OUTSTANDING
#endif
#ifndef DTCU_SOCKET_MAX_OUTSTANDING
#define DTCU_SOCKET_MAX_OUTSTANDING DTCU_MAX_OUTSTANDING
#endif

// (e) Descriptor-boundary arbitration. 1 = while a finished descriptor's done flag waits for its final
// D store to drain, the load channel issues nothing (the gate added with DTCU_DESC_LOOKAHEAD). 0 = no
// gate: loads keep their port priority (the RTL plan's §5.4 arbiter) and the store takes the cycles they
// leave; no new tile store is handed off while a flag is pending. Queued descriptors are taken to be
// independent: one that reads another's D must not be started before that one's flag is seen.
#ifndef DTCU_DONE_LOAD_GATE
#define DTCU_DONE_LOAD_GATE 1
#endif
static_assert(DTCU_DONE_LOAD_GATE == 0 || DTCU_DONE_LOAD_GATE == 1, "DTCU_DONE_LOAD_GATE is 0 or 1");
static_assert(DTCU_FILL_STREAM == 0 || DTCU_FILL_STREAM == 1, "DTCU_FILL_STREAM is 0 or 1");
static_assert(DTCU_L2_WARMUP == 0 || DTCU_L2_WARMUP == 1, "DTCU_L2_WARMUP is 0 or 1");
static_assert(DTCU_CLUSTER_MAX_OUTSTANDING >= 1 && DTCU_SOCKET_MAX_OUTSTANDING >= 1, "a window needs an entry");
