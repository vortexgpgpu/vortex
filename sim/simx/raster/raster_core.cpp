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

#include "raster_core.h"
#include "cluster.h"
#include "constants.h"
#include "debug.h"
#include "gfx_ff_model.h"
#include <array>
#include <cstring>
#include <deque>
#include <queue>
#include <unordered_map>
#include <vector>

using namespace vortex;

namespace {

// rcache config
constexpr uint32_t kRcacheNumReqs  = VX_CFG_RCACHE_NUM_BANKS;
constexpr uint32_t kRcacheMemPorts = 1;
constexpr uint32_t kRcacheLineSize = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint64_t kRcacheLineMask = ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);

// A packed fragment warp holds one quad per four lanes.
static_assert(VX_CFG_NUM_THREADS >= VX_FRAG_QUAD_LANES && (VX_CFG_NUM_THREADS % VX_FRAG_QUAD_LANES) == 0,
              "a pixel quad occupies four adjacent lanes, so a warp must hold whole quads");
constexpr uint32_t kPackQuads = VX_CFG_NUM_THREADS / VX_FRAG_QUAD_LANES;

// A partial pack flushes after this many cycles without input.
constexpr uint32_t kIdleFlushCycles = 32;

// Coarse-bin header in RAM: { uint16 bin_x, uint16 bin_y,
// uint32 pids_offset, uint32 pids_count } = 12 bytes. pids_offset is an
// absolute index into the sorted_pids array following the dense header block.
constexpr uint32_t kTileHeaderBytes = sizeof(graphics::rast_bin_header_t);

// RasterStamp::pos_mask: bits[3:0] = mask, then pos_x and pos_y
// (VX_RASTER_DIM_BITS-1 bits each).
constexpr uint32_t kPosBits = frag_stamp::kPosBits;
inline uint32_t encode_pos_mask(uint32_t pos_x, uint32_t pos_y, uint32_t mask) {
  return (mask & 0xfu)
       | ((pos_x & ((1u << kPosBits) - 1u)) << 4)
       | ((pos_y & ((1u << kPosBits) - 1u)) << (4 + kPosBits));
}

#if VX_CFG_RASTER_EARLYZ_ENABLED

// Early-Z depth reads go through the ocache, one request per port per batch.
constexpr uint32_t kOcacheNumReqs = VX_CFG_OCACHE_NUM_BANKS;
constexpr uint64_t kOcacheLineMask = ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);

// Waves the early-Z stage's output holds before the packer: the raster bus
// arbiter's two-entry output buffer and the packer's wave register.
constexpr uint32_t kEarlyzOutWaves = 3;

// Early-Z: evaluate the screen-space depth plane at pixel center (X,Y) and
// quantize to the 24-bit zbuf value. Bit-identical to the FS late-Z path (kernel
// PLANE_Z Q7.24 plane MAC written SATURATED to [0, OM_DEPTH_MASK]), so early-Z
// culls exactly the fragments late-Z would reject.
inline uint32_t earlyz_plane_depth(const graphics::rast_attrib_t& zp, int X, int Y) {
  int32_t zbits = (int32_t)( (int64_t)zp.x.data() * X
                           + (int64_t)zp.y.data() * Y
                           + (int64_t)zp.z.data() );
  if (zbits < 0) return 0;
  uint32_t d = (uint32_t)zbits;
  return d > OM_DEPTH_MASK ? (uint32_t)OM_DEPTH_MASK : d;
}

// Early-Z cull decision on 24-bit depth (cand = incoming candidate, stored =
// committed depth read from the buffer). Returns true iff the fragment is
// PROVABLY occluded and safe to drop.
//
// Read-only early-Z never writes depth; the ROP remains the authoritative late-Z.
// The committed depth we read is not causally pinned to this fragment: it may
// already contain this fragment's own eventual write, a co-planar (equal-depth)
// fragment's write, or a causally-later nearer write (fragment processing is not
// globally in submission order). So early-Z must use the REFLEXIVE RELAXATION of
// the depth func — it may cull only a fragment that is STRICTLY behind stored.
// A visible fragment has cand == final-buffer depth <= stored (the buffer only
// moves toward the winner), so a strict-behind test can never cull it: image
// identity holds regardless of read freshness or pipeline ordering. Culling on
// equality (the exact func) is what wrongly drops own/co-planar/final writes.
// Non-monotonic funcs (EQUAL/NOTEQUAL/NEVER/ALWAYS) are never early-culled; the
// driver only arms earlyz_safe for the monotone LESS/LEQUAL/GREATER/GEQUAL case.
inline bool earlyz_occluded(uint32_t func, uint32_t cand, uint32_t stored) {
  switch (func) {
  case VX_OM_DEPTH_FUNC_LESS:
  case VX_OM_DEPTH_FUNC_LEQUAL:  return cand >  stored;   // keep on cand <= stored
  case VX_OM_DEPTH_FUNC_GREATER:
  case VX_OM_DEPTH_FUNC_GEQUAL:  return cand <  stored;   // keep on cand >= stored
  default:                       return false;            // never early-cull
  }
}

#endif

} // namespace

// ════════════════════════════════════════════════════════════════════
// RasterCore::Impl
// ════════════════════════════════════════════════════════════════════
//
// Producer FSM: LOAD_TILES → LOAD_PIDS → LOAD_PRIMS → RASTERIZE → READY.
// Memory traffic flows as MemReq/MemRsp through the rcache.
// Once READY, the packer scans the emitted quads one per cycle and compacts the
// covered ones into fragment warps, and the launch builder sends each warp to
// its owner core as a launch with its stamps as lane words.

class RasterCore::Impl {
public:
  enum class State : uint8_t {
    IDLE, // pre-DCR / tile_count==0
    LOAD_TILES,
    LOAD_PIDS,
    LOAD_PRIMS,
    RASTERIZE,
    RASTER_DRAIN, // modeling the TE/BE walker's quad-emission latency
    READY,        // packing and launching the emitted quads
  };

  // One pending cache-line read with metadata to deposit bytes on response.
  struct PendingRead {
    uint8_t* dst_ptr;       // destination buffer pointer
    uint32_t cl_offset;     // start byte within the cache line
    uint32_t length;        // bytes to copy
  };

  // Pre-built (cache-line, dst, span) tuple. Streamed through
  // issue_pending_loads() to drive MemReq emission.
  struct LineFetch {
    uint64_t cl_addr;
    uint8_t* dst_ptr;
    uint32_t cl_offset;
    uint32_t length;
  };

  Impl(RasterCore *simobject, uint32_t cluster_id)
      : simobject_(simobject)
      , state_(State::IDLE)
      , cores_per_cluster_(NUM_SOCKETS * VX_CFG_SOCKET_SIZE)
      , base_core_(cluster_id * (NUM_SOCKETS * VX_CFG_SOCKET_SIZE))
      , total_cores_(VX_CFG_NUM_CLUSTERS * NUM_SOCKETS * VX_CFG_SOCKET_SIZE)
      , cycle_(0) {}

  void reset() {
    cycle_ = 0;
    // perf_stats_ survives: the MPM counters run from device reset.
    reset_load_state();
    state_ = State::IDLE;
    // The per-launch reset precedes the delegated launch's frame kick, so both
    // arm states start clean; the frag descriptor persists (DCR state, re-
    // supplied by each draw's config sequence).
    frag_armed_  = false;
    arm_pending_ = false;
    reset_pack_state();
  }

  void set_frag_descriptor(uint64_t frag_entry, uint64_t frag_param) {
    frag_entry_ = frag_entry;
    frag_param_ = frag_param;
  }

  void frame_kick(uint8_t ctx_id, uint64_t startup_pc) {
    // Delegated draw launch from the device KMU: the launch follows the draw's
    // whole DCR sequence, so the producer config and FS descriptor are
    // complete. Prime the one-shot arm request; tick() arms the draw exactly
    // once per kick (see tick step 0). Kicks come only
    // from the draw's own grid-less launch, so a stale request can never
    // re-arm a later draw's compute front end.
    arm_pending_ = true;
    kick_ctx_id_ = ctx_id;
    startup_pc_ = startup_pc;
  }

  // The draw's fragment launches are still being produced, packed or sent.
  bool running() const {
    return frag_armed_ || arm_pending_;
  }

  int dcr_write(uint32_t addr, uint32_t value) {
    dcrs_.write(addr, value);
    // DCR reconfigure invalidates the cached queue + load state and re-arms the
    // producer for the new frame (returns to IDLE); the draw's kick starts the
    // tile/prim load.
    reset_load_state();
    state_ = State::IDLE;
    return 0;
  }

  // Snoop the OM depth DCRs (shared depth-buffer config) so the early-Z stage
  // can test against committed depth. Called by Cluster::dcr_write for OM-range
  // writes; does NOT re-arm the producer (unlike a raster DCR write).
  void om_dcr_snoop(uint32_t addr, uint32_t value) {
  #if VX_CFG_RASTER_EARLYZ_ENABLED
    switch (addr) {
    case VX_DCR_OM_ZBUF_ADDR:    zbuf_base_  = uint64_t(value) << 6; break;
    case VX_DCR_OM_ZBUF_PITCH:   zbuf_pitch_ = value; break;
    case VX_DCR_OM_DEPTH_FUNC:   depth_func_ = value; break;
    case VX_DCR_OM_EARLYZ_SAFE:  earlyz_safe_ = value; break;
    default: break;
    }
  #else
    __unused(addr, value);
  #endif
  }

  const RasterCore::PerfStats& perf_stats() const { return perf_stats_; }

  void tick() {
    ++cycle_;

    // 0) Arm the draw once, on the delegated launch's frame kick (arm_pending_,
    //    primed in frame_kick): the producer starts its tile/prim load. A
    //    zero-tile or fully culled draw arms too and drains to zero quads, so
    //    the request cannot persist into the next draw's compute front end.
    //    frag_entry_ == 0 (no FS bound) consumes the kick without arming.
    if (arm_pending_ && !frag_armed_) {
      arm_pending_ = false;
      frag_armed_ = (frag_entry_ != 0);
    }

    // 1) Drain rcache responses → deposit bytes per pending_reads_ map.
    drain_mem_rsp();
#if VX_CFG_RASTER_EARLYZ_ENABLED
    drain_earlyz_rsp();
#endif

    // 2) Advance producer FSM.
    advance_producer();

    // 3) Launch, then pack: the launch builder takes a packed warp only when it
    //    held none at the start of the cycle, so with the two beats of a launch
    //    it launches at most every third cycle.
    bool launch_free = !launch_valid_;
    send_launch();
    if (state_ == State::READY) {
      pack_quads(launch_free);
#if VX_CFG_RASTER_EARLYZ_ENABLED
      // after the packer: a wave early-Z forwards reaches it through a register
      earlyz_step();
#endif
    }

    // The draw's fragment phase ends once its last warp has launched; the warps
    // then run on their cores like any CTA.
    if (frag_armed_ && state_ == State::READY && quads_.empty() && earlyz_idle() && pack_count_ == 0 && !flush_pending_ && !launch_valid_) {
      frag_armed_ = false;
    }

    // perf
    if (state_ == State::LOAD_TILES || state_ == State::LOAD_PIDS ||
        state_ == State::LOAD_PRIMS) {
      ++perf_stats_.stall_cycles;
    }
    perf_stats_.mem_latency += pending_reads_.size();
  }

private:
  // ── Reset producer-side state (preserves DCRS) ─────────────────────
  void reset_load_state() {
    tile_headers_.clear();
    pid_table_buf_.clear();
    pid_table_offset_.clear();
    prim_data_.clear();
    primary_pids_.clear();
    pending_reads_.clear();
    next_mem_tag_ = 0;
    issue_idx_ = 0;
    issue_total_ = 0;
    line_fetches_.clear();
    std::queue<QueuedQuad> empty;
    std::swap(quads_, empty);
#if VX_CFG_RASTER_EARLYZ_ENABLED
    reset_earlyz();
#endif
    walk_cycles_  = 0;
    rast_latency_ = 0;
  }

  // ── Generic helper: enqueue cache-line fetches to fill `length` bytes
  //    starting at byte_addr into dst_ptr. Coalesces within a line if
  //    the destination is contiguous.
  void enqueue_byte_range(uint64_t byte_addr, uint32_t length, uint8_t* dst_ptr) {
    while (length > 0) {
      uint64_t cl_addr  = byte_addr & kRcacheLineMask;
      uint32_t cl_off   = uint32_t(byte_addr - cl_addr);
      uint32_t cl_room  = kRcacheLineSize - cl_off;
      uint32_t span     = std::min(cl_room, length);
      LineFetch lf;
      lf.cl_addr   = cl_addr;
      lf.dst_ptr   = dst_ptr;
      lf.cl_offset = cl_off;
      lf.length    = span;
      line_fetches_.push_back(lf);
      byte_addr += span;
      dst_ptr   += span;
      length    -= span;
    }
  }

  // ── Issue MemReqs from line_fetches_ until budget exhausted or backpressure
  //    Returns true when issue is complete (issue_idx_ == issue_total_).
  bool issue_pending_loads() {
    // One request per port per cycle: issue at most one rcache load, then
    // return. A while-loop here issues N loads to a single port in one cycle.
    if (issue_idx_ >= issue_total_)
      return true;

    auto& req_ch = simobject_->rcache_req_out.at(0);
    if (req_ch.full()) return false;

    const LineFetch& lf = line_fetches_[issue_idx_];

    MemReq mreq;
    mreq.addr  = lf.cl_addr;
    mreq.op    = MemOp::LD;
    mreq.tag   = next_mem_tag_++;
    mreq.hart_id   = 0;
    mreq.uuid  = 0;

    PendingRead pr;
    pr.dst_ptr   = lf.dst_ptr;
    pr.cl_offset = lf.cl_offset;
    pr.length    = lf.length;
    pending_reads_[mreq.tag] = pr;

    req_ch.send(mreq);
    ++perf_stats_.mem_reads;
    ++issue_idx_;
    return (issue_idx_ >= issue_total_);
  }

  // ── Drain rcache responses ─────────────────────────────────────────
  void drain_mem_rsp() {
    // One response per port per cycle (each channel in rcache_rsp_in is a port).
    for (auto& ch : simobject_->rcache_rsp_in) {
      if (ch.empty()) continue;
      auto& rsp = ch.peek();
      auto it = pending_reads_.find(uint32_t(rsp.tag));
      if (it == pending_reads_.end()) {
        ch.pop();
        continue;
      }
      const PendingRead pr = it->second;
      pending_reads_.erase(it);

      if (rsp.data) {
        std::memcpy(pr.dst_ptr, rsp.data->data() + pr.cl_offset, pr.length);
      }
      ch.pop();
    }
  }

  // ── Producer FSM advancement ───────────────────────────────────────
  void advance_producer() {
    switch (state_) {
    case State::IDLE: {
      // The draw's kick, after the host wrote the RASTER config, starts the
      // tile/prim load. The FSM leaves IDLE for the rest of the frame; a DCR
      // reconfigure re-arms it.
      if (frag_armed_) {
        kick_off_load();
      }
      break;
    }
    case State::LOAD_TILES: {
      if (!issue_pending_loads()) return;
      if (pending_reads_.empty()) start_load_pids();
      break;
    }
    case State::LOAD_PIDS: {
      if (!issue_pending_loads()) return;
      if (pending_reads_.empty()) start_load_prims();
      break;
    }
    case State::LOAD_PRIMS: {
      if (!issue_pending_loads()) return;
      if (pending_reads_.empty()) start_rasterize();
      break;
    }
    case State::RASTERIZE: {
      // Run the TE/BE walker to completion (quad order/content unchanged) and
      // capture its pipeline-cycle count. The walker emits ~one block's quads
      // per cycle (2-stage FIFO pipeline, te_walk_tile), so it has a real
      // quad-emission rate the producer must pay before the kernel sees the
      // first quad. Because the packer runs only in READY, charging
      // that latency as a drain countdown here is observationally identical to
      // stepping the walker one stage per tick, without restructuring the walk.
      run_rasterizer();
      rast_latency_ = walk_cycles_;
      state_ = (walk_cycles_ == 0) ? State::READY : State::RASTER_DRAIN;
      DT(3, simobject_->name() << " rasterize done: walker_cycles="
         << walk_cycles_);
      break;
    }
    case State::RASTER_DRAIN: {
      if (rast_latency_ == 0) {
        state_ = State::READY;
      } else {
        --rast_latency_;
        ++perf_stats_.raster_cycles;
      }
      break;
    }
    case State::READY:
      break;
    }
  }

  // ── Kick off LOAD_TILES (on the draw's kick) ───────────────────────
  void kick_off_load() {
    uint32_t tile_count = dcrs_.read(VX_DCR_RASTER_TILE_COUNT);
    if (tile_count == 0) {
      // No work: go straight to READY with nothing to launch.
      state_ = State::READY;
      return;
    }
    tile_headers_.resize(tile_count);

    uint64_t tbuf_addr = uint64_t(dcrs_.read(VX_DCR_RASTER_TBUF_ADDR)) << 6;
    line_fetches_.clear();
    for (uint32_t i = 0; i < tile_count; ++i) {
      enqueue_byte_range(tbuf_addr + uint64_t(i) * kTileHeaderBytes,
                         kTileHeaderBytes,
                         reinterpret_cast<uint8_t*>(&tile_headers_[i]));
    }
    issue_idx_   = 0;
    issue_total_ = uint32_t(line_fetches_.size());
    state_       = State::LOAD_TILES;
  }

  // ── After tile headers loaded → load all pid tables ────────────────
  void start_load_pids() {
    uint64_t tbuf_addr = uint64_t(dcrs_.read(VX_DCR_RASTER_TBUF_ADDR)) << 6;
    line_fetches_.clear();

    // PIDs are stored as uint32_t (4 bytes); VX_RASTER_PID_BITS=16 is the
    // consumer-side width.
    constexpr uint32_t kPidStride = sizeof(uint32_t);

    // Total PID bytes = sum across tiles of pids_count * kPidStride.
    uint32_t total_bytes = 0;
    pid_table_offset_.assign(tile_headers_.size(), 0);
    for (uint32_t i = 0; i < tile_headers_.size(); ++i) {
      pid_table_offset_[i] = total_bytes;
      total_bytes += uint32_t(tile_headers_[i].pids_count) * kPidStride;
    }
    pid_table_buf_.assign(total_bytes, 0);

    if (total_bytes == 0) {
      // No PIDs anywhere — skip to RASTERIZE (will produce no quads).
      issue_idx_   = 0;
      issue_total_ = 0;
      state_       = State::RASTERIZE;
      return;
    }

    // sorted_pids follows the dense bin-header block; pids_offset is an
    // absolute index into it, so every bin's pid run is one base + off.
    uint64_t pids_base = tbuf_addr
                       + uint64_t(tile_headers_.size()) * sizeof(graphics::rast_bin_header_t);
    for (uint32_t i = 0; i < tile_headers_.size(); ++i) {
      const auto& hdr = tile_headers_[i];
      if (hdr.pids_count == 0) continue;
      uint64_t pid_table_addr = pids_base + uint64_t(hdr.pids_offset) * kPidStride;
      enqueue_byte_range(pid_table_addr,
                         uint32_t(hdr.pids_count) * kPidStride,
                         &pid_table_buf_[pid_table_offset_[i]]);
    }
    issue_idx_   = 0;
    issue_total_ = uint32_t(line_fetches_.size());
    state_       = State::LOAD_PIDS;
  }

  // ── After PIDs loaded → load prim data for each unique pid ─────────
  void start_load_prims() {
    uint64_t pbuf_addr   = uint64_t(dcrs_.read(VX_DCR_RASTER_PBUF_ADDR)) << 6;
    uint32_t pbuf_stride = dcrs_.read(VX_DCR_RASTER_PBUF_STRIDE);
    if (pbuf_stride == 0) pbuf_stride = sizeof(graphics::rast_prim_t);

    // Collect unique pids referenced by any tile; truncate 32-bit storage
    // to the 16-bit PID width.
    constexpr uint32_t kPidStride = sizeof(uint32_t);
    primary_pids_.clear();
    {
      std::unordered_map<uint16_t, bool> seen;
      for (uint32_t i = 0; i < tile_headers_.size(); ++i) {
        const auto& hdr = tile_headers_[i];
        for (uint32_t j = 0; j < hdr.pids_count; ++j) {
          uint32_t pid_word;
          std::memcpy(&pid_word, &pid_table_buf_[pid_table_offset_[i] + j * kPidStride], kPidStride);
          uint16_t pid = uint16_t(pid_word);
          if (!seen[pid]) {
            seen[pid] = true;
            primary_pids_.push_back(pid);
          }
        }
      }
    }

    line_fetches_.clear();
    if (primary_pids_.empty()) {
      issue_idx_   = 0;
      issue_total_ = 0;
      state_       = State::RASTERIZE;
      return;
    }

    // Allocate one rast_prim_t per unique pid; enqueue line fetches to fill.
    prim_data_.clear();
    prim_data_.reserve(primary_pids_.size());
    for (uint16_t pid : primary_pids_) {
      auto [it, _ins] = prim_data_.emplace(pid, graphics::rast_prim_t{});
      uint64_t prim_addr = pbuf_addr + uint64_t(pid) * pbuf_stride;
      enqueue_byte_range(prim_addr,
                         sizeof(graphics::rast_prim_t),
                         reinterpret_cast<uint8_t*>(&it->second));
    }
    issue_idx_   = 0;
    issue_total_ = uint32_t(line_fetches_.size());
    state_       = State::LOAD_PRIMS;
  }

  // ── Run the rasterizer synchronously over loaded buffers. ──────────
  void start_rasterize() {
    state_ = State::RASTERIZE;
  }

  // TE/BE walker — produces quads in the same order as the TE/BE pipeline.
  // The recursive Morton-DFS walker in Rasterizer produces a different order
  // and is not used here.
  //
  // TE: per (tile,prim), 4 priority FIFOs (one per subtile index 2*i+j with
  // i=X-bit, j=Y-bit → TL, BL, TR, BR column-major), priority 0>1>2>3, plus a
  // "bypass" path that lets TL of the current subdivision be processed next
  // when all FIFOs are empty (is_fifo_bypass).
  //
  // BE: per emitted block, 4 quads in row-major order
  // (i=jj*NUM_QUADS_DIM+ii, ii=X-bit, jj=Y-bit → TL, TR, BL, BR), grouped
  // into OUTPUT_QUADS-wide batches arbitrated by priority (batch 0 > 1...).
  // For BLOCK_LOGSIZE=2 and OUTPUT_QUADS=2, batch 0 = {TL,TR}, batch 1 =
  // {BL,BR}; a batch fires only if any quad overlaps, emitting all stamps
  // (non-overlapping ones carry mask=0 but valid pos_x/pos_y).

  // Per-primitive walk context: tiles of different primitives coexist in
  // the traversal pipeline, so each tile carries its owner's context.
  struct PrimCtx {
    uint16_t          pid;
    graphics::vec3e_t edges[3];
    graphics::vec3e_t extents;
    uint32_t owner; // local index of the bin's owner core
  };

  struct TileWork {
    uint32_t x;
    uint32_t y;
    uint32_t level;
    graphics::vec3e_t edge_eval;  // (e0, e1, e2) values at (x, y)
    const PrimCtx*    prim = nullptr;
  };

  // Edge-equation extents per edge, used for early-reject overlap checks at
  // each subdivision level.
  static graphics::vec3e_t compute_extents(const graphics::vec3e_t edges[3]) {
    auto extent = [](const graphics::vec3e_t& e) -> graphics::FloatE {
      graphics::FloatE z(0);
      graphics::FloatE x_part = (e.x >= z) ? e.x : z;
      graphics::FloatE y_part = (e.y >= z) ? e.y : z;
      return x_part + y_part;
    };
    return graphics::vec3e_t{ extent(edges[0]), extent(edges[1]), extent(edges[2]) };
  }

  // Overlap test: tile of size 2^(tile_logsize+1) at (x,y) with edge values
  // `edge_eval` at corner. Non-overlapping iff any edge's max value
  // (corner + extents·tile_size) is negative.
  static bool tile_overlaps(const graphics::vec3e_t& edge_eval,
                            const graphics::vec3e_t& extents,
                            uint32_t tile_logsize) {
    graphics::FloatE z(0);
    uint32_t shift = tile_logsize + 1;  // tile size in log2 pixels
    return  (edge_eval.x + (extents.x << shift)) >= z
         && (edge_eval.y + (extents.y << shift)) >= z
         && (edge_eval.z + (extents.z << shift)) >= z;
  }

  // Per-pixel coverage + scissor test for a quad.
  void compute_quad(uint32_t qx, uint32_t qy,
                    const graphics::vec3e_t& edge_eval_corner,
                    const graphics::vec3e_t edges[3],
                    uint32_t& out_mask) {
    graphics::FloatE z(0);
    out_mask = 0;
    // Vulkan top-left fill rule: a sample exactly on an edge (value == 0) is
    // covered only if that edge is a top or left edge (gradient a > 0, or
    // a == 0 && b > 0); otherwise the boundary sample belongs to the abutting
    // triangle. Gradients (a, b) = (edges[k].x, edges[k].y) are constant across
    // the quad, so classify once. Keeps shared edges covered exactly once.
    bool tl0 = (edges[0].x > z) || (edges[0].x == z && edges[0].y > z);
    bool tl1 = (edges[1].x > z) || (edges[1].x == z && edges[1].y > z);
    bool tl2 = (edges[2].x > z) || (edges[2].x == z && edges[2].y > z);
    for (uint32_t pj = 0; pj < 2; ++pj) {
      for (uint32_t pi = 0; pi < 2; ++pi) {
        auto ee0 = edge_eval_corner.x + edges[0].x * int(pi) + edges[0].y * int(pj);
        auto ee1 = edge_eval_corner.y + edges[1].x * int(pi) + edges[1].y * int(pj);
        auto ee2 = edge_eval_corner.z + edges[2].x * int(pi) + edges[2].y * int(pj);
        uint32_t px = qx + pi;
        uint32_t py = qy + pj;
        bool in0 = tl0 ? (ee0 >= z) : (ee0 > z);
        bool in1 = tl1 ? (ee1 >= z) : (ee1 > z);
        bool in2 = tl2 ? (ee2 >= z) : (ee2 > z);
        bool covered = in0 && in1 && in2
                    && (px >= scissor_left_)  && (px <  scissor_right_)
                    && (py >= scissor_top_)   && (py <  scissor_bottom_);
        uint32_t p = pj * 2 + pi;
        if (covered) {
          out_mask |= (1u << p);
        }
      }
    }
  }

  // Emit covered quads for a single block in row-major / OUTPUT_QUADS-batched order.
  void emit_block_quads(const TileWork& block) {
    uint16_t pid = block.prim->pid;
    const graphics::vec3e_t* edges = block.prim->edges;
    constexpr uint32_t kNumQuadsDim   = 1u << (VX_CFG_RASTER_BLOCK_LOG_SIZE - 1);
    constexpr uint32_t kPerBlockQuads = kNumQuadsDim * kNumQuadsDim;
    constexpr uint32_t kOutputQuads   = VX_CFG_NUM_THREADS;
    constexpr uint32_t kOutputBatches =
        (kPerBlockQuads + kOutputQuads - 1) / kOutputQuads;

    // Per-quad evaluation in row-major: i=0:(0,0)=TL, 1:(1,0)=TR,
    // 2:(0,1)=BL, 3:(1,1)=BR. pos_x/pos_y in the stamp are pixel/2.
    struct QuadResult {
      uint32_t qx_pix;
      uint32_t qy_pix;
      uint32_t mask;
    };
    QuadResult quads[kPerBlockQuads];
    for (uint32_t i = 0; i < kPerBlockQuads; ++i) {
      uint32_t ii = i % kNumQuadsDim;
      uint32_t jj = i / kNumQuadsDim;
      QuadResult& q = quads[i];
      q.qx_pix = block.x + 2 * ii;
      q.qy_pix = block.y + 2 * jj;
      // Edge values at quad corner = block_corner + 2*ii*ex + 2*jj*ey
      graphics::vec3e_t quad_corner_eval;
      quad_corner_eval.x = block.edge_eval.x
                         + edges[0].x * int(2 * ii) + edges[0].y * int(2 * jj);
      quad_corner_eval.y = block.edge_eval.y
                         + edges[1].x * int(2 * ii) + edges[1].y * int(2 * jj);
      quad_corner_eval.z = block.edge_eval.z
                         + edges[2].x * int(2 * ii) + edges[2].y * int(2 * jj);
      compute_quad(q.qx_pix, q.qy_pix, quad_corner_eval, edges, q.mask);
    }

    // Walk batches in priority order. A batch fires iff any quad has
    // mask != 0; when fired, all OUTPUT_QUADS stamps are emitted,
    // including those with mask=0.
    for (uint32_t b = 0; b < kOutputBatches; ++b) {
      uint32_t base = b * kOutputQuads;
      bool any_overlap = false;
      for (uint32_t q = 0; q < kOutputQuads; ++q) {
        uint32_t idx = base + q;
        if (idx < kPerBlockQuads && quads[idx].mask != 0) {
          any_overlap = true;
          break;
        }
      }
      if (!any_overlap) continue;
      for (uint32_t q = 0; q < kOutputQuads; ++q) {
        uint32_t idx = base + q;
        if (idx >= kPerBlockQuads) break;
        const QuadResult& qr = quads[idx];
        RasterStamp stamp;
        stamp.pos_mask = encode_pos_mask(qr.qx_pix >> 1, qr.qy_pix >> 1, qr.mask);
        stamp.pid      = pid;
        bool wave_end = (q + 1 == kOutputQuads) || (idx + 1 == kPerBlockQuads);
        quads_.push({stamp, block.prim->owner, wave_end});
      }
    }
  }

  // PipeEntry: stage-2 contents (tile + precomputed stage-1 outputs).
  struct PipeEntry {
    TileWork tile;
    TileWork subs[4];
    bool     is_block;
    bool     overlap;
  };

  static PipeEntry make_pipe_entry(const TileWork& tile) {
    constexpr uint32_t kTopLog   = VX_CFG_RASTER_BIN_LOG_SIZE - 1;
    constexpr uint32_t kBlockLog = VX_CFG_RASTER_BLOCK_LOG_SIZE;
    const graphics::vec3e_t* edges = tile.prim->edges;
    PipeEntry pe;
    pe.tile = tile;
    uint32_t tile_logsize = kTopLog - tile.level;
    pe.is_block = (tile_logsize < kBlockLog);
    pe.overlap  = tile_overlaps(tile.edge_eval, tile.prim->extents, tile_logsize);
    if (pe.overlap && !pe.is_block) {
      uint32_t sub_size = 1u << tile_logsize;
      for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
          TileWork& s = pe.subs[2*i + j];
          s.x = tile.x + i * sub_size;
          s.y = tile.y + j * sub_size;
          s.level = tile.level + 1;
          s.prim = tile.prim;
          s.edge_eval.x = tile.edge_eval.x
                        + (edges[0].x << tile_logsize) * int(i)
                        + (edges[0].y << tile_logsize) * int(j);
          s.edge_eval.y = tile.edge_eval.y
                        + (edges[1].x << tile_logsize) * int(i)
                        + (edges[1].y << tile_logsize) * int(j);
          s.edge_eval.z = tile.edge_eval.z
                        + (edges[2].x << tile_logsize) * int(i)
                        + (edges[2].y << tile_logsize) * int(j);
        }
      }
    }
    return pe;
  }

  // 2-stage tile-traversal pipeline with 4 priority FIFOs (one per subtile
  // position 2*i+j, i=X-bit, j=Y-bit → column-major TL,BL,TR,BR) and a
  // bypass path.
  //
  // Per cycle: stage2 emits (if block) or pushes its subs to FIFOs (skipping
  // F[0] on bypass); arb sees FIFO state BEFORE push and picks the next
  // stage1 (priority 0 > 1 > 2 > 3); pipeline advances (s2 <= s1, s1 <= arb
  // pick / bypass). The one-cycle delay between subdivision and FIFO push is
  // load-bearing — it lets older non-TL subtiles get selected before TL-side
  // descendants push their own F[0] entries.
  // Returns the number of pipeline cycles the walker spent (one per loop
  // iteration → one block emit or one subdivision push), used to model the
  // RASTER producer's quad-emission latency.
  // Tile FIFO with a registered head: a push becomes grantable two cycles
  // later (registered occupancy flag + output stage), while sustained pops
  // stream one per cycle. The arb only sees `out`.
  struct TeFifo {
    std::queue<std::pair<TileWork, uint32_t>> ram; // (tile, push_cycle)
    bool     out_valid = false;
    TileWork out{};

    bool empty() const { return !out_valid && ram.empty(); }
    void push(const TileWork& t, uint32_t cycle) { ram.push({t, cycle}); }
    void refill(uint32_t cycle) {
      if (!out_valid && !ram.empty() && cycle > ram.front().second) {
        out = ram.front().first;
        ram.pop();
        out_valid = true;
      }
    }
  };

  // One continuous pipeline run over every (bin, primitive) top tile: a new
  // input enters only on a cycle where stage 1 is empty and neither the arb
  // nor the bypass supplies it, so consecutive primitives' tiles interleave
  // through the traversal exactly as they drain.
  uint32_t te_walk_all(std::queue<TileWork>& inputs) {
    std::array<TeFifo, 4> fifos;
    auto fifos_all_empty = [&]() {
      for (const auto& f : fifos) if (!f.empty()) return false;
      return true;
    };

    bool      s1_has = false;
    TileWork  s1{};
    bool      s2_has = false;
    PipeEntry s2{};

    uint32_t cycles = 0;
    while (s1_has || s2_has || !fifos_all_empty() || !inputs.empty()) {
      ++cycles;
      // ── Stage 2 work: emit block, or note that subs are pending push ───
      bool emit_active = s2_has && s2.overlap && s2.is_block;
      bool push_active = s2_has && s2.overlap && !s2.is_block;

      if (emit_active) {
        emit_block_quads(s2.tile);
      }

      // ── Arb decision (sees registered FIFO heads only) ──────────────────
      int arb_idx = -1;
      for (uint32_t i = 0; i < 4; ++i) {
        if (fifos[i].out_valid) { arb_idx = i; break; }
      }
      bool arb_valid = (arb_idx >= 0);
      // is_fifo_bypass: stage2 has subs to push AND no FIFO has anything to grant.
      bool bypass = push_active && !arb_valid;

      // ── Pick next stage 1 ──────────────────────────────────────────────
      bool     next_s1_has = false;
      TileWork next_s1{};
      if (arb_valid) {
        next_s1 = fifos[arb_idx].out;
        fifos[arb_idx].out_valid = false;
        next_s1_has = true;
      } else if (bypass) {
        next_s1 = s2.subs[0];  // TL bypasses F[0]
        next_s1_has = true;
      } else if (!s1_has && !inputs.empty()) {
        next_s1 = inputs.front();
        inputs.pop();
        next_s1_has = true;
      }

      // ── Push stage 2's subs (F[0] skipped on bypass) ───────────────────
      if (push_active) {
        for (uint32_t i = (bypass ? 1u : 0u); i < 4; ++i) {
          fifos[i].push(s2.subs[i], cycles);
        }
      }

      // ── FIFO head refill (grantable from the next cycle on) ────────────
      for (auto& f : fifos) {
        f.refill(cycles);
      }

      // ── Pipeline advance ───────────────────────────────────────────────
      if (s1_has) {
        s2 = make_pipe_entry(s1);
        s2_has = true;
      } else {
        s2_has = false;
      }
      s1 = next_s1;
      s1_has = next_s1_has;
    }
    return cycles;
  }

  // Cached scissor config (refreshed in run_rasterizer from dcrs_).
  uint32_t scissor_left_   = 0;
  uint32_t scissor_top_    = 0;
  uint32_t scissor_right_  = 0;
  uint32_t scissor_bottom_ = 0;

  void run_rasterizer() {
    walk_cycles_ = 0;
    if (tile_headers_.empty() || primary_pids_.empty()) {
      return;
    }

    // Refresh scissor config from DCRs (matches Rasterizer::configure).
    scissor_left_   = dcrs_.read(VX_DCR_RASTER_SCISSOR_X) & 0xffff;
    scissor_right_  = dcrs_.read(VX_DCR_RASTER_SCISSOR_X) >> 16;
    scissor_top_    = dcrs_.read(VX_DCR_RASTER_SCISSOR_Y) & 0xffff;
    scissor_bottom_ = dcrs_.read(VX_DCR_RASTER_SCISSOR_Y) >> 16;

    uint32_t bin_size = 1u << VX_CFG_RASTER_BIN_LOG_SIZE;
    std::deque<PrimCtx>  prim_ctxs;
    std::queue<TileWork> inputs;
    for (uint32_t t = 0; t < tile_headers_.size(); ++t) {
      const auto& hdr = tile_headers_[t];
      // Static tile→core ownership. tile_headers_ is the identical global bin
      // list on every cluster (same DCR config), so `t` is a device-consistent
      // bin index → deterministic, disjoint ownership across clusters.
      uint32_t owner = t % total_cores_;
      if (owner < base_core_ || owner >= base_core_ + cores_per_cluster_)
        continue;  // owned by another cluster — skip (no duplicate emission)
      uint32_t tile_x = uint32_t(hdr.bin_x) * bin_size;
      uint32_t tile_y = uint32_t(hdr.bin_y) * bin_size;
      for (uint32_t j = 0; j < hdr.pids_count; ++j) {
        uint32_t pid_word;
        std::memcpy(&pid_word,
                    &pid_table_buf_[pid_table_offset_[t] + j * sizeof(uint32_t)],
                    sizeof(uint32_t));
        uint16_t pid = uint16_t(pid_word);
        auto pit = prim_data_.find(pid);
        if (pit == prim_data_.end()) continue;
        const auto& prim = pit->second;
        PrimCtx ctx;
        ctx.pid = pid;
        for (uint32_t k = 0; k < 3; ++k) {
          ctx.edges[k] = prim.edges[k];
        }
        ctx.extents = compute_extents(ctx.edges);
        ctx.owner = owner - base_core_;
        prim_ctxs.push_back(ctx);

        TileWork init;
        init.x = tile_x;
        init.y = tile_y;
        init.level = 0;
        init.edge_eval.x = ctx.edges[0].x * int(tile_x) + ctx.edges[0].y * int(tile_y) + ctx.edges[0].z;
        init.edge_eval.y = ctx.edges[1].x * int(tile_x) + ctx.edges[1].y * int(tile_y) + ctx.edges[1].z;
        init.edge_eval.z = ctx.edges[2].x * int(tile_x) + ctx.edges[2].y * int(tile_y) + ctx.edges[2].z;
        init.prim = &prim_ctxs.back();
        inputs.push(init);
      }
    }
    walk_cycles_ = te_walk_all(inputs);
  }

  // The emitted quads in emission order, each tagged with its bin's owner core
  // (local index); wave_end marks the last quad of a wave (one output batch).
  struct QueuedQuad {
    RasterStamp stamp;
    uint32_t owner;
    bool wave_end;
  };

#if VX_CFG_RASTER_EARLYZ_ENABLED

  // ── Early-Z ──────────────────────────────────────────────────────────
  // One wave at a time between the walker and the packer: accept the wave,
  // evaluate the plane depths and addresses for two cycles, hand the covered
  // pixels' committed-depth reads to the read scheduler, which from the next cycle issues one batch (a pixel per ocache
  // port) per cycle through the last batch with a read, wait for every
  // response, then forward the wave with the coverage the depth test leaves it,
  // or drop it when none is left. The reads go through the ocache, coherent
  // with the OM's write-through depth stores; whatever their freshness, the
  // strict-behind test (earlyz_occluded) never culls a visible fragment.
  enum class EzState : uint8_t { IDLE,
                                 EVAL,
                                 READ,
                                 ISSUE,
                                 WAIT,
                                 SEND };

  struct EzPixel {
    uint64_t addr; // byte address of its committed depth
    uint32_t cand; // candidate depth
    bool read;     // covered, so its depth is read and tested
  };

  bool earlyz_idle() const {
    return ez_state_ == EzState::IDLE && ez_out_.empty();
  }

  void reset_earlyz() {
    ez_state_ = EzState::IDLE;
    ez_count_ = 0;
    ez_batch_ = 0;
    ez_last_batch_ = 0;
    ez_pending_ = 0;
    ez_outstanding_ = 0;
    ez_wave_.clear();
    ez_pix_.clear();
    std::queue<QueuedQuad> empty;
    std::swap(ez_out_, empty);
    ez_out_waves_ = 0;
  }

  void earlyz_step() {
    switch (ez_state_) {
    case EzState::IDLE:
      if (earlyz_safe_ && !quads_.empty()) {
        earlyz_accept();
        ez_state_ = EzState::EVAL;
        ez_count_ = 2;
      }
      break;
    case EzState::EVAL:
      if (--ez_count_ == 0) {
        ez_state_ = (ez_pending_ != 0) ? EzState::READ : EzState::SEND;
      }
      break;
    case EzState::READ:
      // the scheduler queues the request; its first batch leaves next cycle
      ez_batch_ = 0;
      ez_state_ = EzState::ISSUE;
      break;
    case EzState::ISSUE:
      earlyz_issue();
      break;
    case EzState::WAIT:
      // the last response crosses the early-Z merge's response buffer and the
      // scheduler's output buffer before the wave moves on
      if (ez_outstanding_ == 0 && --ez_count_ == 0) {
        ez_state_ = EzState::SEND;
      }
      break;
    case EzState::SEND:
      earlyz_send();
      break;
    }
  }

  void earlyz_accept() {
    ez_wave_.clear();
    ez_pix_.clear();
    ez_pending_ = 0;
    ez_last_batch_ = 0;
    bool last = false;
    while (!last) {
      assert(!quads_.empty()); // the walker emits whole waves
      ez_wave_.push_back(quads_.front());
      last = quads_.front().wave_end;
      quads_.pop();
    }
    for (const auto &qq : ez_wave_) {
      const RasterStamp &s = qq.stamp;
      uint32_t cov = s.pos_mask & 0xfu;
      uint32_t qx = (s.pos_mask >> 4) & ((1u << kPosBits) - 1u);
      uint32_t qy = (s.pos_mask >> (4 + kPosBits)) & ((1u << kPosBits) - 1u);
      auto pit = prim_data_.find((uint16_t)s.pid);
      for (uint32_t i = 0; i < 4; ++i) {
        int X = int(qx) * 2 + int(i & 1u);
        int Y = int(qy) * 2 + int(i >> 1);
        EzPixel px;
        px.read = ((cov >> i) & 1u) && (pit != prim_data_.end());
        px.cand = px.read ? earlyz_plane_depth(pit->second.attribs.z, X, Y) : 0;
        px.addr = zbuf_base_ + uint64_t(Y) * zbuf_pitch_ + uint64_t(X) * 4;
        if (px.read) {
          ++ez_pending_;
          ez_last_batch_ = uint32_t(ez_pix_.size()) / kOcacheNumReqs;
        }
        ez_pix_.push_back(px);
      }
    }
    ez_outstanding_ = 0;
  }

  // One batch per cycle, whole or not at all; a batch without a read still
  // takes its cycle.
  void earlyz_issue() {
    uint32_t base = ez_batch_ * kOcacheNumReqs;
    uint32_t end = std::min<uint32_t>(base + kOcacheNumReqs, uint32_t(ez_pix_.size()));
    for (uint32_t p = base; p < end; ++p) {
      if (ez_pix_[p].read && simobject_->earlyz_req_out.at(p - base).full()) {
        return;
      }
    }
    for (uint32_t p = base; p < end; ++p) {
      if (!ez_pix_[p].read) {
        continue;
      }
      MemReq mreq;
      mreq.addr = ez_pix_[p].addr & kOcacheLineMask;
      mreq.op = MemOp::LD;
      mreq.tag = p;
      mreq.hart_id = 0;
      mreq.uuid = 0;
      simobject_->earlyz_req_out.at(p - base).send(mreq);
      --ez_pending_;
      ++ez_outstanding_;
    }
    if (++ez_batch_ > ez_last_batch_) {
      ez_state_ = EzState::WAIT;
    }
  }

  void drain_earlyz_rsp() {
    for (auto &ch : simobject_->earlyz_rsp_in) {
      if (ch.empty()) {
        continue;
      }
      auto &rsp = ch.peek();
      uint32_t p = uint32_t(rsp.tag);
      VX_ASSERT((ez_state_ == EzState::ISSUE || ez_state_ == EzState::WAIT) && p < ez_pix_.size() && ez_outstanding_ != 0,
               "early-Z depth response for pixel " << p << " with no read outstanding");
      VX_ASSERT(rsp.data != nullptr, "early-Z depth response for pixel " << p << " carries no data");
      const EzPixel &px = ez_pix_[p];
      uint32_t stored;
      std::memcpy(&stored, rsp.data->data() + (px.addr & ~kOcacheLineMask), 4);
      stored &= OM_DEPTH_MASK;
      ++perf_stats_.earlyz_tested;
      if (earlyz_occluded(depth_func_, px.cand, stored)) {
        ez_wave_[p / 4].stamp.pos_mask &= ~(1u << (p % 4));
        ++perf_stats_.earlyz_culled;
      }
      if (--ez_outstanding_ == 0 && ez_pending_ == 0) {
        ez_count_ = 3;
      }
      ch.pop();
    }
  }

  void earlyz_send() {
    bool any = false;
    for (const auto &qq : ez_wave_) {
      any |= (qq.stamp.pos_mask & 0xfu) != 0;
    }
    if (any) {
      if (ez_out_waves_ >= kEarlyzOutWaves) {
        return;
      }
      for (const auto &qq : ez_wave_) {
        ez_out_.push(qq);
      }
      ++ez_out_waves_;
    }
    ez_state_ = EzState::IDLE;
  }

#else

  bool earlyz_idle() const {
    return true;
  }

#endif

  // The packer's input: the early-Z stage's output, or the walker's when
  // early-Z is off for the draw.
  std::queue<QueuedQuad> &pack_in() {
#if VX_CFG_RASTER_EARLYZ_ENABLED
    if (earlyz_safe_) {
      return ez_out_;
    }
#endif
    return quads_;
  }

  void pack_pop() {
    auto &in = pack_in();
#if VX_CFG_RASTER_EARLYZ_ENABLED
    if (earlyz_safe_ && in.front().wave_end) {
      --ez_out_waves_;
    }
#endif
    in.pop();
  }

  // ── Fragment warp packing ──────────────────────────────────────────
  // The scan takes one emitted quad per cycle, in emission order, and appends
  // each covered one to the pack. A pack flushes when it is full, before a quad
  // whose pixel it already holds (same-pixel fragments stay in ordered warps),
  // before a quad of another owner core (bin -> core affinity), and after
  // kIdleFlushCycles without input. A flush stops the scan until the launch
  // builder takes the pack.
  void pack_quads(bool launch_free) {
    if (flush_pending_) {
      if (launch_free) {
        build_launch();
        flush_pending_ = false;
        pack_count_ = 0;
      }
      return;
    }
    auto &in = pack_in();
    if (in.empty()) {
      if (pack_count_ != 0 && ++idle_cnt_ >= kIdleFlushCycles) {
        flush_pending_ = true;
      }
      return;
    }
    idle_cnt_ = 0;
    auto &head = in.front();
    RasterStamp &s = head.stamp;
    if (pack_count_ != 0 && head.owner != pack_owner_) {
      flush_pending_ = true;
      return;
    }
    if ((s.pos_mask & 0xfu) == 0) {
      pack_pop();
      return;
    }
    bool collide = false;
    for (uint32_t j = 0; j < pack_count_; ++j) {
      collide |= ((pack_buf_[j].pos_mask >> 4) == (s.pos_mask >> 4));
    }
    if (pack_count_ != 0 && collide) {
      flush_pending_ = true;
      return;
    }
    if (pack_count_ == 0) {
      pack_owner_ = head.owner;
    }
    pack_buf_[pack_count_++] = s;
    pack_pop();
    if (pack_count_ == kPackQuads) {
      flush_pending_ = true;
    }
  }

  // ── Fragment launch ────────────────────────────────────────────────
  // A fragment warp is a degenerate CTA: grid 1, block 0, block_dim {n, 1, 1}
  // with n = 4 lanes per packed quad, alone in its cluster, no LMEM. Its lanes
  // start with their quad's stamp slice in place of a thread index.
  void build_launch() {
    uint32_t lanes = pack_count_ * VX_FRAG_QUAD_LANES;
    kmu_req_t req{};
    req.PC = startup_pc_;
    req.entry = frag_entry_;
    req.param = frag_param_;
    req.cta_id = 0;
    for (uint32_t d = 0; d < 3; ++d) {
      req.block_idx[d] = 0;
      req.grid_dim[d] = 1;
      req.block_dim[d] = (d == 0) ? lanes : 1;
      req.warp_step[d] = (d == 0) ? VX_CFG_NUM_THREADS : 0;
      req.cluster_dim[d] = 1;
    }
    req.lmem_size = 0;
    req.block_size = lanes;
    req.is_first_of_cluster = true;
    req.ctx_id = kick_ctx_id_;
    req.has_lane_payload = true;
    for (uint32_t q = 0; q < pack_count_; ++q) {
      uint64_t stamp = frag_stamp::pack(pack_buf_[q]);
      for (uint32_t sub = 0; sub < VX_FRAG_QUAD_LANES; ++sub) {
        req.lane_payload[q * VX_FRAG_QUAD_LANES + sub] = frag_stamp::lane_slice(stamp, sub);
      }
    }
    launch_req_ = req;
    launch_owner_ = pack_owner_;
    launch_valid_ = true;
  }

  // A launch is two beats on the lane: the header, then the payload beat with
  // the lane words. Each leaves when the lane takes it, so a payload beat the
  // dispatcher holds off holds the builder too.
  void send_launch() {
    if (!launch_valid_) {
      return;
    }
    auto &out = simobject_->launch_out.at(launch_owner_);
    if (out.full()) {
      return;
    }
    if (!payload_beat_) {
      kmu_req_t header = launch_req_;
      header.lane_payload.fill(0);
      out.send(header, 1);
      payload_beat_ = true;
      return;
    }
    kmu_req_t payload{};
    payload.payload_beat = true;
    payload.lane_payload = launch_req_.lane_payload;
    out.send(payload, 1);
    payload_beat_ = false;
    launch_valid_ = false;
  }

  void reset_pack_state() {
    pack_count_ = 0;
    pack_owner_ = 0;
    flush_pending_ = false;
    idle_cnt_ = 0;
    launch_valid_ = false;
    payload_beat_ = false;
  }

  // ── Members ─────────────────────────────────────────────────────────
  RasterCore *simobject_;
  RasterDCRS       dcrs_;

#if VX_CFG_RASTER_EARLYZ_ENABLED
  // Early-Z config snooped from the OM depth DCRs (the depth buffer is
  // shared with the ROP). Gated by VX_DCR_OM_EARLYZ_SAFE, which the driver sets
  // only when the FS has no depth-export and the func is monotonic (LESS/LEQUAL).
  // The whole stage follows the same knob the datapath does, so a configuration
  // without it does not model a cull it would never perform.
  uint32_t                   earlyz_safe_ = 0;
  uint64_t                   zbuf_base_   = 0;   // byte address (ZBUF_ADDR << 6)
  uint32_t                   zbuf_pitch_  = 0;
  uint32_t                   depth_func_  = VX_OM_DEPTH_FUNC_ALWAYS;
#endif

  // Fragment-shader dispatch descriptor (RASTER_FRAG_* DCRs). Persists across
  // the per-launch reset (re-supplied by each draw's DCR sequence); every
  // fragment launch of the draw carries it.
  uint64_t                   frag_entry_ = 0;
  uint64_t                   frag_param_ = 0;
  // Per-draw fragment-phase arm, triggered by the KMU's delegated launch:
  //   arm_pending_ : one-shot request set by frame_kick (the draw's grid-less
  //                  launch, delivered after the per-launch reset and the whole
  //                  DCR sequence); consumed on the next tick.
  //   frag_armed_  : the draw is producing, packing or sending its fragment
  //                  launches; cleared once its last warp has launched,
  //                  releasing the next draw's kick.
  // Triggered by the real per-draw launch — NOT level-triggered on persistent
  // DCR state and NOT gated on the TILE_COUNT poll — so a fully-culled draw arms,
  // drains to zero quads, and cannot leave a stale arm that re-fires during a
  // later draw's compute front end (which would rasterize the reused pool's stale
  // tiles). The arm cannot fire during the next draw's binning launches either,
  // because those launches carry non-empty grids and produce no kick.
  bool                       arm_pending_ = false;
  bool                       frag_armed_  = false;
  // The draw's launch context and the program image base, from its kick;
  // every fragment launch of the draw belongs to it and starts there.
  uint8_t                    kick_ctx_id_ = 0;
  uint64_t startup_pc_ = 0;

  State                      state_;

  // Static screen-space tile→core ownership. Each global bin index is owned
  // by exactly one core (bin % total_cores_); this cluster's RasterCore walks
  // only bins whose owner lies in [base_core_, base_core_ + cores_per_cluster_),
  // tagging their quads with that owner. This makes every
  // covered pixel rasterized once across the whole device, with no multi-cluster
  // double-blend and no within-cluster shared-queue work-stealing.
  uint32_t                   cores_per_cluster_;
  uint32_t                   base_core_;
  uint32_t                   total_cores_;

  // Loaded buffers. tile_headers_ holds the coarse-bin headers.
  std::vector<graphics::rast_bin_header_t>              tile_headers_;
  std::vector<uint8_t>                                  pid_table_buf_;
  std::vector<uint32_t>                                 pid_table_offset_;  // per-bin offset into pid_table_buf_
  std::unordered_map<uint16_t, graphics::rast_prim_t>   prim_data_;
  std::vector<uint16_t>                                 primary_pids_;

  // Active-phase load issuance.
  std::vector<LineFetch>                                line_fetches_;
  uint32_t                                              issue_idx_   = 0;
  uint32_t                                              issue_total_ = 0;
  std::unordered_map<uint32_t, PendingRead>             pending_reads_;
  uint32_t                                              next_mem_tag_ = 0;

  std::queue<QueuedQuad> quads_;

#if VX_CFG_RASTER_EARLYZ_ENABLED
  // Early-Z stage: the wave under test, its pixels, the reads not yet issued
  // and not yet answered, and the tested waves waiting for the packer.
  EzState ez_state_ = EzState::IDLE;
  uint32_t ez_count_ = 0;
  uint32_t ez_batch_ = 0;
  uint32_t ez_last_batch_ = 0;
  uint32_t ez_pending_ = 0;
  uint32_t ez_outstanding_ = 0;
  std::vector<QueuedQuad> ez_wave_;
  std::vector<EzPixel> ez_pix_;
  std::queue<QueuedQuad> ez_out_;
  uint32_t ez_out_waves_ = 0;
#endif

  // Packer and launch builder state.
  std::array<RasterStamp, kPackQuads> pack_buf_{};
  uint32_t pack_count_ = 0;
  uint32_t pack_owner_ = 0;
  bool flush_pending_ = false;
  uint32_t idle_cnt_ = 0;
  bool launch_valid_ = false;
  bool payload_beat_ = false;
  uint32_t launch_owner_ = 0;
  kmu_req_t launch_req_{};

  // TE/BE walker latency model: walk_cycles_ is the pipeline-cycle count of the
  // last run_rasterizer(); rast_latency_ counts it down in RASTER_DRAIN before
  // the producer reaches READY (see advance_producer).
  uint32_t                                              walk_cycles_  = 0;
  uint32_t                                              rast_latency_ = 0;


  uint64_t                                              cycle_;
  RasterCore::PerfStats                                 perf_stats_;
};

// ════════════════════════════════════════════════════════════════════
// RasterCore — wrappers
// ════════════════════════════════════════════════════════════════════

RasterCore::RasterCore(const SimContext &ctx, const char *name, Cluster *cluster)
    : SimObject<RasterCore>(ctx, name)
    , launch_out(this, NUM_SOCKETS * VX_CFG_SOCKET_SIZE)
    , rcache_req_out(this, kRcacheNumReqs)
    , rcache_rsp_in(this, kRcacheNumReqs, 2)
#if VX_CFG_RASTER_EARLYZ_ENABLED
    , earlyz_req_out(this, kOcacheNumReqs)
    , earlyz_rsp_in(this, kOcacheNumReqs, 2)
#endif
    , kick_in(this) {
  impl_ = new Impl(this, cluster->id());
  kick_in.bind(this, &RasterCore::on_frame_kick);
}

RasterCore::~RasterCore() {
  delete impl_;
}

void RasterCore::on_reset() { impl_->reset(); }
void RasterCore::on_tick()  { impl_->tick(); }
void RasterCore::on_frame_kick(const FrameKick &msg) { impl_->frame_kick(msg.ctx_id, msg.startup_pc); }

bool RasterCore::running() const {
  return impl_->running();
}

int RasterCore::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

void RasterCore::om_dcr_snoop(uint32_t addr, uint32_t value) {
  impl_->om_dcr_snoop(addr, value);
}

void RasterCore::set_frag_descriptor(uint64_t frag_entry, uint64_t frag_param) {
  impl_->set_frag_descriptor(frag_entry, frag_param);
}

const RasterCore::PerfStats& RasterCore::perf_stats() const {
  return impl_->perf_stats();
}
