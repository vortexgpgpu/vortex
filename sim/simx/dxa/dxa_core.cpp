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

#include "dxa_core.h"
#include "dxa_meta.h"
#include "lmem_slot.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <vector>
#include "core.h"
#include "socket.h"
#include "socket.h"
#include "mem_block_pool.h"
#include "debug.h"
#include "constants.h"

using namespace vortex;

static_assert(VX_CFG_DXA_CONTEXTS >= 1, "a DXA worker needs at least one transfer context");

namespace {

constexpr uint32_t kDxaMemPorts = VX_CFG_DXA_MEM_PORTS;
static_assert(kDxaMemPorts > 0 && kDxaMemPorts <= VX_CFG_NUM_DXA_CORES && kDxaMemPorts <= VX_CFG_L1_MEM_PORTS);
static_assert(VX_CFG_NUM_DXA_CORES <= 32, "the dispatcher keeps one candidate bit per worker");

// LMEM "word" granularity for splitting DXA writes. The LocalMem bank
// model applies byteen relative to a VX_CFG_MEM_BLOCK_SIZE-aligned address,
// so each LineWork's destination must lie within one VX_CFG_MEM_BLOCK_SIZE-aligned
// region. mem_block granularity is the byteen-mask scope.
constexpr uint32_t kLmemWordSize = VX_CFG_MEM_BLOCK_SIZE;

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
// The WGMMA swizzled layout a row-major destination may take (dxa.h Swizzle).
constexpr uint32_t kSwizzleSlice = lmem_swizzle_slice_bytes();
constexpr uint32_t kSwizzleCols = lmem_swizzle_columns();
static_assert(DxaCore::LMEM_ROW_SIZE == lmem_bank_row_bytes(), "a DXA row beat is one LMEM bank row");

// Where the swizzled layout stores the byte at LMEM address `addr`.
inline uint64_t swizzled_byte(uint64_t addr) {
  return tensor::smem_swizzle(addr, kSwizzleSlice, kSwizzleCols);
}
#endif

// GMEM line size + mask.
constexpr uint32_t kGmemLineSize = VX_CFG_L2_WORD_SIZE;
constexpr uint64_t kGmemLineMask = ~uint64_t(VX_CFG_L2_WORD_SIZE - 1);

// Cores served by one (socket-resident) DXA engine.
constexpr uint32_t kCoresPerSocket = VX_CFG_SOCKET_SIZE;
// A delivered line reaches its SMEM write through two pipeline registers.
constexpr uint32_t kSmemWrLatency = 2;
// The address generator takes a transfer that starts beside running ones two
// cycles after its last line of the previous one.
constexpr uint32_t kAguHandover = 2;
// Out-of-bounds lines read nothing: they wait in a queue for a cycle with no
// response, from the cycle after their issue.
constexpr uint32_t kOobQueueDepth = 2;
// With row packing, each worker's beats wait in its own two-entry output
// buffer for the row arbiter, where beats to the same row merge; the worker
// sees whether it had room at the start of the cycle, and a beat it adds
// reaches the arbiter the next cycle.
// Two entries, as the RTL's, whose completions hold only at that depth: a
// beat merges only into a lone head, which goes at once with a completion.
constexpr uint32_t kRowOutDepth = 2;
static_assert(kRowOutDepth == 2, "the row buffer keeps completions with two entries only");
// A worker's lone, partly filled row waits up to this many cycles for the
// worker's next beats to fill it (VX_dxa_row_buf, DXA_ROW_HOLD).
constexpr uint32_t kRowHold = 64;

constexpr uint32_t port_workers(uint32_t i) {
  return (VX_CFG_NUM_DXA_CORES - i + kDxaMemPorts - 1) / kDxaMemPorts;
}

// On a shared return path the next worker cannot consume a response
// while the head worker's fill registers are full. Arbitrate requests
// alone and leave response ownership with DxaCore.
class DxaReadArb : public SimObject<DxaReadArb> {
public:
  SimPortInArray<MemReq> inputs;
  SimPortOut<MemReq> output;

  DxaReadArb(const SimContext &ctx, const char *name, uint32_t count)
      : SimObject<DxaReadArb>(ctx, name)
      , inputs(this, count)
      , output(this)
      , arb_(ArbiterType::RoundRobin, count)
      , bits_(log2ceil(count)) {
    if (count == 1) {
      inputs[0].bypass_to(output);
    }
  }

protected:
  void on_reset() { arb_.reset(); }
  bool busy() const { return false; }

  void on_tick() {
    if (inputs[0].bypassed()) {
      return;
    }
    auto mask = inputs.ready_mask();
    if (!mask || output.full()) {
      return;
    }
    auto winner = arb_.select(mask);
    auto req = inputs[winner].pop();
    req.tag = (req.tag << bits_) | winner;
    // Every shared port registers its winner, including a two-worker port.
    output.send(std::move(req), 1);
    arb_.commit(winner);
  }

private:
  Arbiter arb_;
  uint32_t bits_;
  friend class SimObject<DxaReadArb>;
};

} // namespace

// ════════════════════════════════════════════════════════════════════
// DxaCore::Impl
// ════════════════════════════════════════════════════════════════════

class DxaCore::Impl {
public:
  // ── Descriptor ──────────────────────────────────────────────────────
  struct Descriptor {
    uint64_t base_addr = 0;
    std::array<uint32_t, 5> sizes = {};
    std::array<uint32_t, 4> strides = {};
    uint32_t meta = 0;
    std::array<uint32_t, 5> element_strides = {};
    std::array<uint16_t, 5> tile_sizes = {};
    uint32_t cfill = 0;
    uint32_t smem_stride = 0;
  };

  // ── Per-line work item produced by addr_gen, consumed by gmem_req ───
  // Each entry = ONE GMEM cache-line read. Row-major writes contribute it to a
  // single contiguous LMEM word write; a K-major or tiled load fans it out to
  // `km_num_elems` per-element destinations, which smem_wr writes one element
  // per beat (one read per cache line, never re-read per element).
  struct LineWork {
    uint64_t gmem_cl_addr;     // CL-aligned global address
    uint64_t smem_word_addr;   // word-aligned SMEM byte address (element 0)
    uint32_t cl_byte_offset;   // start of valid bytes within the CL (element 0)
    uint32_t smem_byte_offset; // destination offset within the SMEM word (element 0)
    uint32_t valid_length;     // valid bytes per write
    uint32_t cfill;            // OOB fill value (lane-replicated)
    bool     oob;              // skip GMEM read; use cfill
    bool     last;             // last work item of the transfer
    bool     scatter;          // K-major/tiled: one element written per beat
    uint32_t km_num_elems;     // K-major scatter fan-out (1 = contiguous write)
    uint32_t km_lane_stride;   // SMEM byte stride between scattered elements
    uint8_t  dest_layout;      // DestLayout (Flat/BlockMajor use tiled_dest_elem)
    uint32_t tile_k_row;       // tiled scatter: K-row (dim1 index) for this span
    uint32_t tile_n_base;      // tiled scatter: N (dim0) index where the span starts
    uint32_t ctx;              // transfer context the line belongs to
  };

  // ── A line between its issue and its last write ─────────────────────
  // The hardware keeps nothing of it: its read's tag says where it lands.
  // The model's entry stands for that tag.
  struct InflightSlot {
    bool      allocated = false;
    bool rsp_arrived = false;
    bool deferred = false;          // in the second line register (see capture_line)
    uint64_t capture_cycle = 0;     // cycle the line entered its line register
    uint64_t  ready_cycle = 0;  // first cycle the line can be written to SMEM
    LineWork work;              // what its tag says
    std::shared_ptr<mem_block_t> rsp_data;
  };

  // ── A row beat waiting for the row arbiter (row packing) ─────────────
  static constexpr bool pack_rows = VX_CFG_DXA_LMEM_ROW && DxaCore::LMEM_PORTS_PER_CORE > 1;
  struct RowBeat {
    std::array<MemReq, DxaCore::LMEM_PORTS_PER_CORE> parts; // one per row part
    uint32_t mask = 0;                                      // the parts it writes
    uint32_t core = 0;                                      // socket-local destination core
    bool last = false;                                      // completes a transfer
    bool row_last = true;                                   // no more of the row follows
  };

  // ── Worker (one per slice) ───────────────────────────────────────────
  enum class WState { IDLE, RUNNING };

  // One transfer context: the request, and what its lines' writes and its
  // completion read.
  struct Xfer {
    bool active = false;
    DxaReq                  req;
    Descriptor              desc;
    bool                    is_multicast = false;
    std::vector<uint32_t>   cta_indices;
    uint32_t                smem_stride = 0;
    uint64_t                issue_cycle = 0;
    bool issue_done = false;     // every line issued
    uint32_t outstanding = 0;    // lines issued and not yet written
    uint32_t writes_emitted = 0; // count for perf
    bool swizzled = false;       // row-major, written in the WGMMA swizzled layout
    bool row_wait = false;       // tile rows narrower than a bank row share it
  };

  struct Worker {
    WState state = WState::IDLE; // RUNNING while a transfer is active
    uint32_t worker_id = 0;
    std::array<Xfer, VX_CFG_DXA_CONTEXTS> xfers;
    uint32_t agu_ctx = 0; // the transfer the address generator serves
    uint32_t reads_out = 0; // GMEM reads issued and not yet returned

    // setup engine: the next transfer is set up while this one drains
    bool                    staged = false;
    bool                    dispatch_ready = true;
    DxaReq                  staged_req;
    uint64_t                staged_ready = 0;

    // addr_gen: pre-enumerated work list (one entry per GMEM CL +
    // multicast replays handled at smem_wr stage).
    std::vector<LineWork>   work_list;
    uint32_t                ag_idx = 0;          // next entry to issue (gmem_req)
    uint64_t ag_done_cycle = 0;                  // cycle the last entry was issued

    // gmem_req → smem_wr: the lines between issue and their last write.
    std::vector<InflightSlot> inflight;
    std::deque<uint32_t> issued_order;               // lines not yet written, in issue order
    uint32_t                drain_slot = UINT32_MAX; // slot currently draining
    std::deque<std::pair<uint32_t, uint64_t>> oob_queue; // out-of-bounds lines and their ready cycle

    // smem_wr multicast replay state.
    uint32_t                mc_cta_idx = 0;      // 0..cta_indices.size()
    uint32_t km_elem_idx = 0;                    // 0..km_num_elems (K-major scatter)

    // Row packing: the beats waiting in the worker's output buffer, and
    // whether the buffer had room at the start of the cycle.
    std::deque<RowBeat> row_out; // at most kRowOutDepth
    bool row_room = true;
    uint64_t row_head_cycle = 0;         // cycle the head entry became the head
    uint64_t row_full_cycle = UINT64_MAX; // cycle the head filled its row
  };

  // ── Constructor ──────────────────────────────────────────────────────
  explicit Impl(DxaCore* simobject)
    : simobject_(simobject)
    , workers_(VX_CFG_NUM_DXA_CORES)
    , cycle_(0)
  {
    for (uint32_t i = 0; i < VX_CFG_NUM_DXA_CORES; ++i)
      workers_[i].worker_id = i;
  }

  void reset() {
    cycle_ = 0;
    rr_write_ = 0;
    dispatch_rr_ = workers_.size() - 1; // as if the last worker took the last request
    dispatch_pick_ = -1;
    dispatch_idle_ = ~0u;
    queue_.clear();
    desc_present_ = false;
    // perf_stats_ survives: the MPM counters run from device reset.
    for (auto& w : workers_) {
      w.state = WState::IDLE;
      w.work_list.clear();
      for (auto &x : w.xfers) {
        x = Xfer();
      }
      w.issued_order.clear();
      w.drain_slot = UINT32_MAX;
      w.inflight.clear();
      w.oob_queue.clear();
      w.staged = false;
      w.dispatch_ready = true;
      w.ag_idx = 0;
      w.mc_cta_idx = 0;
      w.km_elem_idx = 0;
      w.reads_out = 0;
      w.row_out.clear();
      w.row_room = true;
      w.row_head_cycle = 0;
      w.row_full_cycle = UINT64_MAX;
    }
    group_rr_ = kRowGroups - 1;
    for (uint32_t g = 0; g < kRowGroups; ++g) {
      lead_rr_[g] = std::min(kRowGroup, uint32_t(VX_CFG_NUM_DXA_CORES) - g * kRowGroup) - 1;
    }
  }

  int dcr_write(uint32_t addr, uint32_t value) {
    uint32_t slot = VX_DCR_DXA_DESC_SLOT(addr);
    uint32_t word = VX_DCR_DXA_DESC_WORD(addr);
    auto& d = descriptors_.at(slot);
    switch (word) {
    case VX_DCR_DXA_DESC_BASE_LO_OFF:   d.base_addr = (d.base_addr & 0xffffffff00000000ull) | value; break;
    case VX_DCR_DXA_DESC_BASE_HI_OFF:   d.base_addr = (d.base_addr & 0x00000000ffffffffull) | (uint64_t(value) << 32); break;
    case VX_DCR_DXA_DESC_SIZE0_OFF:     d.sizes[0] = value; break;
    case VX_DCR_DXA_DESC_SIZE1_OFF:     d.sizes[1] = value; break;
    case VX_DCR_DXA_DESC_SIZE2_OFF:     d.sizes[2] = value; break;
    case VX_DCR_DXA_DESC_SIZE3_OFF:     d.sizes[3] = value; break;
    case VX_DCR_DXA_DESC_SIZE4_OFF:     d.sizes[4] = value; break;
    case VX_DCR_DXA_DESC_STRIDE0_OFF:   d.strides[0] = value; break;
    case VX_DCR_DXA_DESC_STRIDE1_OFF:   d.strides[1] = value; break;
    case VX_DCR_DXA_DESC_STRIDE2_OFF:   d.strides[2] = value; break;
    case VX_DCR_DXA_DESC_STRIDE3_OFF:   d.strides[3] = value; break;
    case VX_DCR_DXA_DESC_META_OFF:      d.meta = value; break;
    case VX_DCR_DXA_DESC_ESTRIDE0_OFF:  d.element_strides[0] = value; break;
    case VX_DCR_DXA_DESC_ESTRIDE1_OFF:  d.element_strides[1] = value; break;
    case VX_DCR_DXA_DESC_ESTRIDE2_OFF:  d.element_strides[2] = value; break;
    case VX_DCR_DXA_DESC_ESTRIDE3_OFF:  d.element_strides[3] = value; break;
    case VX_DCR_DXA_DESC_ESTRIDE4_OFF:  d.element_strides[4] = value; break;
    case VX_DCR_DXA_DESC_TILESIZE01_OFF:
      d.tile_sizes[0] = uint16_t(value & 0xffff);
      d.tile_sizes[1] = uint16_t(value >> 16);
      break;
    case VX_DCR_DXA_DESC_TILESIZE23_OFF:
      d.tile_sizes[2] = uint16_t(value & 0xffff);
      d.tile_sizes[3] = uint16_t(value >> 16);
      break;
    case VX_DCR_DXA_DESC_TILESIZE4_OFF: d.tile_sizes[4] = uint16_t(value & 0xffff); break;
    case VX_DCR_DXA_DESC_CFILL_OFF:     d.cfill = value; break;
    case VX_DCR_DXA_DESC_SMEM_STRIDE_OFF:
      // Round up to the CTA slot pitch so multicast destination addresses
      // `issuer_addr + r * smem_stride` stay block-aligned. The LMEM model
      // treats requests as block-aligned with a byteen mask; a non-aligned
      // stride would truncate the address and land writes in the wrong
      // block. The dispatcher applies the same rounding to per-CTA LMEM
      // allocations so the host-visible "same offset in receiver LMEM"
      // contract holds end-to-end.
      d.smem_stride = lmem_slot_pitch(value);
      break;
    default: break;
    }
    return 0;
  }

  void tick() {
    ++cycle_;

    // Drain in reverse-pipeline order (smem_wr → gmem_req → addr_gen →
    // setup → req-arb) so each stage's tick reads what its upstream produced
    // earlier this cycle, mimicking forward stage flow.

    // 1) smem_wr drain, then 2) hand it one line per worker, then 3) issue
    // the next GMEM read. A line leaving pend for the fill buffer frees pend
    // for a capture in the same cycle. The single-port arbiter returns each
    // worker its slot tag directly. With multiple ports the port and low tag
    // bits identify the worker, and the remaining tag identifies its slot.
    std::array<bool, kDxaMemPorts> served{};
    if constexpr (pack_rows) {
      // The row arbiter sees the beats buffered in earlier cycles; a buffer
      // it empties takes a new beat from the next cycle.
      tick_row_arb();
    }
    const auto first = rr_write_;
    lead_core_ = UINT32_MAX;
    for (uint32_t j = 0; j < workers_.size(); ++j) {
      uint32_t worker_id = (first + j) % workers_.size();
      auto& w = workers_[worker_id];
      perf_stats_.active += (w.state == WState::RUNNING);
      perf_stats_.outstanding += w.reads_out;
      if (w.state == WState::RUNNING) {
        tick_worker_smem_wr(w);
      }
      const uint32_t port = worker_id % kDxaMemPorts;
      auto &rsp = simobject_->worker_rsp_in.at(kDxaMemPorts == 1 ? worker_id : port);
      const auto bits = kDxaMemPorts == 1 ? 0u : log2ceil(port_workers(port));
      const bool routed = !rsp.empty() && !served[port] &&
                          (bits == 0 || (rsp.peek().tag & ((1u << bits) - 1)) == worker_id / kDxaMemPorts);
      capture_line(w, routed ? &rsp : nullptr, bits);
      if (kDxaMemPorts > 1 && routed) {
        served[port] = true;
      }
      if (w.state == WState::RUNNING) {
        tick_worker_gmem_req(w);
      }
    }

    // 3) Start a set-up transfer once the worker can take it; otherwise let
    //    the worker's setup engine take the next request.
    // One request is presented at a time, with its descriptor, and taken by
    // one setup slot.
    const uint32_t num_workers = workers_.size();
    uint32_t available = 0; // the registered free-slot snapshot (bit per worker)
    uint32_t idle_now = 0;  // workers with no active transfer
    for (uint32_t i = 0; i < num_workers; ++i) {
      auto &w = workers_[i];
      // Preferring idle workers, a setup slot becomes selectable one cycle
      // after it becomes idle; otherwise the first idle one takes the request,
      // even in the cycle its staged transfer starts and frees it.
      const bool selectable = !VX_CFG_DXA_PREFER_IDLE || w.dispatch_ready;
      w.dispatch_ready = !w.staged;
      if (w.staged && can_start(w) && cycle_ >= w.staged_ready) {
        w.staged = false;
        start_worker(w, w.staged_req);
      }
      if (selectable && !w.staged) {
        available |= 1u << i;
      }
      if (w.state == WState::IDLE) {
        idle_now |= 1u << i;
      }
    }
    int target = -1;
    if constexpr (VX_CFG_DXA_PREFER_IDLE != 0) {
      // The worker picked last cycle, always free. Mirrors: VX_dxa_dispatch.
      target = dispatch_pick_;
    } else {
      // The first ready worker.
      for (uint32_t i = 0; i < num_workers && target < 0; ++i) {
        if (available & (1u << i)) {
          target = int(i);
        }
      }
    }
    bool dispatched = false;
    if (desc_present_ && !queue_.empty() && target >= 0) {
      auto &w = workers_[target];
      VX_ASSERT(!w.staged, "the dispatcher offered a request to a busy setup slot");
      dispatched = true;
      w.dispatch_ready = false;
      w.staged_req = queue_.front();
      w.staged_ready = cycle_ + this->setup_latency(w.staged_req);
      w.staged = true;
      queue_.pop_front();
    }
    if constexpr (VX_CFG_DXA_PREFER_IDLE != 0) {
      // Pick next cycle's worker from registered levels: the least loaded
      // (idle as of last cycle, else any free slot), taking turns from the
      // last worker that took a request. A pick that is the worker offered a
      // request now is dropped for a cycle.
      const uint32_t preferred = available & dispatch_idle_;
      const uint32_t pool = preferred ? preferred : available;
      int pick = -1;
      for (uint32_t i = dispatch_rr_ + 1; i < num_workers && pick < 0; ++i) {
        if (pool & (1u << i)) {
          pick = int(i);
        }
      }
      for (uint32_t i = 0; i < num_workers && pick < 0; ++i) {
        if (pool & (1u << i)) {
          pick = int(i);
        }
      }
      dispatch_pick_ = (dispatched && pick == target) ? -1 : pick;
      if (dispatched) {
        dispatch_rr_ = uint32_t(target);
      }
      dispatch_idle_ = idle_now;
    }
    __unused(idle_now);

    // The shared registered descriptor read holds the head until accepted.
    // A pop returns the port to idle even if another request is queued.
    desc_present_ = !dispatched && !queue_.empty();

    // 4) Drain DxaUnit channels → req queue (round-robin).
    drain_req_in();
  }

  const DxaCore::PerfStats& perf_stats() const { return perf_stats_; }

private:
  // ── Descriptor helpers ───────────────────────────────────────────────
  static uint32_t desc_rank(uint32_t meta) {
    uint32_t r = (meta >> DXA_DESC_META_DIM_LSB)
                  & ((1u << DXA_DESC_META_DIM_BITS) - 1u);
    return (r == 0) ? 1u : std::min(r, 5u);
  }

  static uint32_t desc_elem_bytes(uint32_t meta) {
    uint32_t enc = (meta >> DXA_DESC_META_ELEMSZ_LSB)
                    & ((1u << DXA_DESC_META_ELEMSZ_BITS) - 1u);
    return 1u << enc;
  }

  // Destination SMEM layout (2-bit LAYOUT meta field). Mirrors dxa.h::Layout.
  enum class DestLayout : uint32_t { RowMajor = 0, KMajor = 1, Flat = 2, BlockMajor = 3 };

  static DestLayout desc_layout(uint32_t meta) {
    uint32_t v = (meta >> DXA_DESC_META_LAYOUT_LSB)
                 & ((1u << DXA_DESC_META_LAYOUT_BITS) - 1u);
    return DestLayout(v);
  }

  // K-major destination layout (TMA style): SMEM addr per element is
  // base + i1 * elem_bytes + e0 * tile1 * elem_bytes (instead of the default
  // row-major base + i1 * tile0 * elem_bytes + e0 * elem_bytes).
  static bool desc_dest_kmajor(uint32_t meta) { return desc_layout(meta) == DestLayout::KMajor; }

  // Flat (sparse) / BlockMajor (dense) reuse the K-major SCATTER datapath
  // (contiguous GMEM read → permuted SMEM write) with a richer per-element
  // destination index. The tile geometry rides ESTRIDE2 (set_tile_geometry).
  static bool desc_dest_tiled(uint32_t meta) {
    DestLayout l = desc_layout(meta);
    return l == DestLayout::Flat || l == DestLayout::BlockMajor;
  }

  // Swizzle of the destination (2-bit SWIZZLE meta field). Mirrors dxa.h::Swizzle.
  enum class DestSwizzle : uint32_t { None = 0,
                                      Wgmma = 1 };

  static DestSwizzle desc_swizzle(uint32_t meta) {
    uint32_t v = (meta >> DXA_DESC_META_SWIZZLE_LSB) & ((1u << DXA_DESC_META_SWIZZLE_BITS) - 1u);
    return DestSwizzle(v);
  }

  // WGMMA tile geometry conveyed by set_tile_geometry() via ESTRIDE2:
  // tcN in [15:0], the dense B block K extent (elements) in [31:16].
  static uint32_t desc_geo_tcn(const Descriptor& d) {
    return std::max<uint32_t>(1u, d.element_strides[2] & 0xffffu);
  }
  static uint32_t desc_geo_bkk(const Descriptor& d) {
    return std::max<uint32_t>(1u, d.element_strides[2] >> 16);
  }

  // SMEM element-index for B element (k = K-row, n = N-col) under the bbuf's
  // native layouts. Mirrors vx_tensor.h::b_sp_flat_idx / b_blockmajor_idx
  // (tcK == tcN for canonical WGMMA configs; ratio = 32-bit-word / elem).
  static uint32_t tiled_dest_elem(DestLayout lay, uint32_t k, uint32_t n,
                                  uint32_t ratio, uint32_t tcN, uint32_t n_steps,
                                  uint32_t bkK) {
    if (lay == DestLayout::Flat) {
      uint32_t b_tcK_words = tcN * 2;
      uint32_t blk_words   = tcN * b_tcK_words;
      uint32_t k_word = k / ratio;
      uint32_t elem   = k % ratio;
      uint32_t k_blk  = k_word / b_tcK_words;
      uint32_t kw_in  = k_word % b_tcK_words;
      uint32_t n_blk  = n / tcN;
      uint32_t n_in   = n % tcN;
      uint32_t word_off = (k_blk * n_steps + n_blk) * blk_words + (kw_in * tcN + n_in);
      return word_off * ratio + elem;
    }
    // BlockMajor (dense): within-block N-outer, K-inner; the block K extent
    // follows the consumer's FEDP depth and is conveyed by the descriptor.
    uint32_t kw          = bkK;
    uint32_t b_blk_elems = kw * tcN;
    uint32_t k_blk = k / kw;
    uint32_t r_in  = k % kw;
    uint32_t n_blk = n / tcN;
    uint32_t n_in  = n % tcN;
    return (k_blk * n_steps + n_blk) * b_blk_elems + n_in * kw + r_in;
  }

  // Parameter setup takes longer for higher-rank descriptors: each extra
  // dimension adds a multiply phase.
  uint32_t setup_latency(const DxaReq& req) const {
    uint32_t rank = (req.desc_slot < VX_DCR_DXA_DESC_COUNT)
                  ? desc_rank(descriptors_.at(req.desc_slot).meta) : 1;
    return 2 * std::max<uint32_t>(rank, 2) + 2;
  }

  // A row-major unicast transfer: its writes read only what each transfer
  // context holds, so several can run at once.
  static bool is_plain(const Descriptor &desc, uint32_t cta_mask) {
    return desc_layout(desc.meta) == DestLayout::RowMajor && __builtin_popcount(cta_mask) <= 1;
  }

  // The staged transfer starts on an idle worker, or beside running ones once
  // the address generator is done with the newest, if all are plain. The
  // generator's handover to the next transfer takes kAguHandover cycles.
  bool can_start(const Worker &w) const {
    if (w.state == WState::IDLE) {
      return true;
    }
    bool any_idle = std::any_of(w.xfers.begin(), w.xfers.end(), [](const Xfer &x) { return !x.active; });
    if (!any_idle || !w.xfers.at(w.agu_ctx).issue_done || cycle_ < w.ag_done_cycle + kAguHandover) {
      return false;
    }
    // Every older transfer still active was plain when the newest started.
    const auto &newest = w.xfers.at(w.agu_ctx);
    return is_plain(newest.desc, newest.req.cta_mask) && is_plain(descriptors_.at(w.staged_req.desc_slot), w.staged_req.cta_mask);
  }

  // The line completes its transfer when it is written: with one context the
  // transfer's last line, which waits for the others; with several the one
  // left outstanding once every line is issued.
  static bool completes_xfer(const Worker &w, const LineWork &lw) {
    if (VX_CFG_DXA_CONTEXTS == 1) {
      return lw.last;
    }
    const auto &x = w.xfers.at(lw.ctx);
    return x.issue_done && (x.outstanding == 1);
  }

  // ── Pull from per-core dxa_req_in[] into queue_ (round-robin) ────────
  void drain_req_in() {
    auto& chs = simobject_->dxa_req_in;
    for (uint32_t i = 0; i < chs.size(); ++i) {
      uint32_t cid = (rr_req_ + i) % chs.size();
      auto& ch = chs.at(cid);
      if (ch.empty()) continue;
      if (queue_.size() >= VX_CFG_DXA_QUEUE_SIZE) break;
      queue_.push_back(ch.peek());
      ch.pop();
      rr_req_ = (cid + 1) % chs.size();
      break;
    }
  }

  // ── Setup: pre-enumerate the work list for this transfer ─────────────
  void start_worker(Worker& w, const DxaReq& req) {
    // Take the lowest idle context. The line state carries over: lines of the
    // transfers still running are in flight.
    auto it = std::find_if(w.xfers.begin(), w.xfers.end(), [](const Xfer &x) { return !x.active; });
    assert(it != w.xfers.end());
    auto &x = *it;
    x = Xfer();
    x.active = true;
    x.req = req;
    x.issue_cycle = cycle_;
    w.agu_ctx = uint32_t(it - w.xfers.begin());
    w.work_list.clear();
    w.ag_idx = 0;

    // Multicast setup.
    x.is_multicast = (__builtin_popcount(req.cta_mask) > 1);
    if (x.is_multicast) {
      for (uint32_t i = 0; i < 32; ++i) {
        if (req.cta_mask & (1u << i)) {
          x.cta_indices.push_back(i);
        }
      }
    }

    // Every transfer writes: the slot field addresses only valid slots, a
    // tile dimension is at least one element, and a rank outside 1..5 is an
    // invalid descriptor.
    x.desc = descriptors_.at(req.desc_slot);
    x.smem_stride = x.desc.smem_stride;
    // A tile row narrower than a bank row shares its bank row with the next
    // tile rows, which follow it in the local memory; the row buffer waits
    // for them. A row as wide as a bank row or wider fills it alone.
    x.row_wait = uint32_t(x.desc.tile_sizes[0]) * desc_elem_bytes(x.desc.meta) < DxaCore::LMEM_ROW_SIZE;
    uint32_t rank = desc_rank(x.desc.meta);
    VX_ASSERT(rank >= 1 && rank <= 5, "invalid DXA rank " << rank << " in descriptor slot " << req.desc_slot);
    DestSwizzle swizzle = desc_swizzle(x.desc.meta);
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    VX_ASSERT(swizzle == DestSwizzle::None || (swizzle == DestSwizzle::Wgmma && desc_layout(x.desc.meta) == DestLayout::RowMajor),
              "DXA descriptor slot " << req.desc_slot << ": the WGMMA swizzle takes a row-major destination");
    x.swizzled = (swizzle == DestSwizzle::Wgmma);
#else
    VX_ASSERT(swizzle == DestSwizzle::None,
              "DXA descriptor slot " << req.desc_slot << ": a swizzled destination needs VX_CFG_TCU_SWIZZLE_ENABLE");
#endif

    enumerate_work_list(w);
    assert(!w.work_list.empty());

    // Mark the *last* work item — its multicast replay's last write carries
    // notify_done.
    w.work_list.back().last = true;

    w.state = WState::RUNNING;
    perf_stats_.gmem_reads += w.work_list.size();

    DT(3, simobject_->name() << "[" << w.worker_id << "." << w.agu_ctx << "] start: core="
                             << req.core->id() << ", wid=" << req.wid
                             << ", slot=" << req.desc_slot
                             << ", lines=" << w.work_list.size()
                             << ", multicast=" << x.is_multicast
                             << ", num_ctas=" << x.cta_indices.size());
  }

  // Enumerate (CL, smem-word, byte-offset, length, oob) tuples — one per
  // GMEM CL the transfer needs to read. Row-major iteration over outer
  // dims, contiguous span over dim-0, dedup of consecutive same-CL.
  void enumerate_work_list(Worker& w) {
    const auto &req = w.xfers.at(w.agu_ctx).req;
    const auto &desc = w.xfers.at(w.agu_ctx).desc;
    uint32_t rank = desc_rank(desc.meta);
    if (rank < 1 || rank > 5) return;

    uint32_t   elem_bytes  = desc_elem_bytes(desc.meta);
    DestLayout layout      = desc_layout(desc.meta);
    bool       dest_kmajor = (layout == DestLayout::KMajor);
    bool       dest_tiled  = desc_dest_tiled(desc.meta);
    std::array<uint32_t, 5> tiles = {};
    for (uint32_t d = 0; d < 5; ++d)
      tiles[d] = (d < rank) ? std::max<uint32_t>(1u, desc.tile_sizes[d]) : 1u;

    // K-major / tiled (Flat, BlockMajor) scatter require rank ≤ 2.
    if ((dest_kmajor || dest_tiled) && rank > 2) {
      dest_kmajor = false;
      dest_tiled  = false;
      layout      = DestLayout::RowMajor;
    }
    // Both share the single-element scatter datapath (one read → per-element
    // strided/permuted writes); row-major writes the span contiguously.
    bool scatter = dest_kmajor || dest_tiled;

    uint32_t total_rows = 1;
    for (uint32_t d = 1; d < rank; ++d) total_rows *= tiles[d];
    uint32_t row_elems = tiles[0];
    uint32_t available = req.coords[0] < desc.sizes[0] ? desc.sizes[0] - req.coords[0] : 0;
    uint32_t read_elems = std::min(row_elems, available);

    // K-major SMEM per-lane stride = tile1 * elem_bytes.
    uint32_t per_lane_stride_bytes = tiles[1] * elem_bytes;

    // Tiled (Flat/BlockMajor) geometry: ratio = 32-bit-word / elem, tcN from
    // ESTRIDE2, n_steps = row_elems(=xtileN) / tcN.
    uint32_t geo_ratio  = dest_tiled ? std::max<uint32_t>(1u, 4u / elem_bytes) : 1u;
    uint32_t geo_tcN    = dest_tiled ? desc_geo_tcn(desc) : 1u;
    uint32_t geo_bkK    = dest_tiled ? desc_geo_bkk(desc) : 1u;
    uint32_t geo_nsteps = dest_tiled ? std::max<uint32_t>(1u, row_elems / geo_tcN) : 1u;

    uint32_t cfill = desc.cfill;
    uint64_t global_prev_cl = ~uint64_t(0);

    for (uint32_t row = 0; row < total_rows; ++row) {
      // Decompose row into outer-dim local offsets (dim1 varies fastest).
      uint32_t outer[4] = {};
      uint32_t rem = row;
      for (uint32_t d = 1; d < rank; ++d) {
        outer[d - 1] = rem % tiles[d];
        rem /= tiles[d];
      }

      // OOB check on outer dims.
      bool row_in_bounds = true;
      for (uint32_t d = 1; d < rank; ++d) {
        if (req.coords[d] + outer[d - 1] >= desc.sizes[d]) {
          row_in_bounds = false;
          break;
        }
      }

      // First element GMEM addr in this row.
      uint64_t row_gbase = desc.base_addr + uint64_t(req.coords[0]) * elem_bytes;
      for (uint32_t d = 1; d < rank; ++d)
        row_gbase += uint64_t(req.coords[d] + outer[d - 1]) * uint64_t(desc.strides[d - 1]);

      // SMEM destination base for this row:
      //   Row-major:  base + row_idx * row_elems * elem_bytes  (i1 outer × i0 inner).
      //   K-major:    base + outer[0] * elem_bytes              (lane stride applies per e0 below).
      //   Tiled:      computed per-element below (smem_wr recomputes the permuted dest).
      uint64_t row_smem_base = dest_kmajor
                                   ? (req.smem_addr + uint64_t(outer[0]) * elem_bytes)
                                   : (req.smem_addr + uint64_t(row * row_elems) * elem_bytes);

      // Walk dim-0 elements; each LineWork is one GMEM read of at most one
      // cache line of one tile row, as the RTL's read tag. The drain splits
      // it into LMEM row writes. K-major scatters each element to its own
      // SMEM destination (lane stride = tile1 * elem_bytes).
      for (uint32_t e0 = 0; e0 < row_elems; ) {
        uint64_t gaddr_e = row_gbase + uint64_t(e0) * elem_bytes;
        uint64_t saddr_e;
        if (dest_tiled) {
          uint32_t de = tiled_dest_elem(layout, outer[0], e0, geo_ratio, geo_tcN, geo_nsteps, geo_bkK);
          saddr_e = req.smem_addr + uint64_t(de) * elem_bytes;
        } else if (dest_kmajor) {
          saddr_e = row_smem_base + uint64_t(e0) * uint64_t(per_lane_stride_bytes);
        } else {
          saddr_e = row_smem_base + uint64_t(e0) * elem_bytes;
        }
        uint64_t cl_addr = gaddr_e & kGmemLineMask;
        uint64_t sword   = saddr_e & ~uint64_t(kLmemWordSize - 1);
        uint32_t cl_off  = uint32_t(gaddr_e - cl_addr);
        uint32_t s_off   = uint32_t(saddr_e - sword);
        uint32_t cl_room = kGmemLineSize - cl_off;
        uint32_t row_room = (row_elems - e0) * elem_bytes;
        // The GMEM read span is ALWAYS coalesced to the cache line: dim-0
        // elements are contiguous in global memory, so one cache-line read
        // covers as many as fit. K-major then SCATTERS those elements to
        // strided SMEM destinations (one read → km_num_elems writes); row-major
        // writes them contiguously, one LMEM row per drain beat. This mirrors
        // the hardware address generator, which reads per cache line and never
        // re-reads per element.
        uint32_t gspan = std::min({cl_room, row_room, uint32_t(VX_CFG_MEM_BLOCK_SIZE)});
        // A line crossing size0 produces a read followed by a fill.
        bool elem_oob = !row_in_bounds || e0 >= read_elems;
        if (!elem_oob) {
          gspan = std::min(gspan, (read_elems - e0) * elem_bytes);
        }
        // Round to a whole-element multiple — ensures e0 advances by an
        // integer count and avoids off-by-one element splits.
        gspan -= gspan % elem_bytes;
        if (gspan == 0) break;
        uint32_t num_elems = gspan / elem_bytes;

        LineWork lw{};
        lw.gmem_cl_addr     = cl_addr;
        lw.smem_word_addr   = sword;
        lw.cl_byte_offset   = cl_off;
        lw.smem_byte_offset = s_off;
        // Row-major: one contiguous write of the whole span. Scatter (K-major
        // or tiled Flat/BlockMajor): each element is its own write (elem_bytes).
        lw.valid_length     = scatter ? elem_bytes : gspan;
        lw.cfill            = cfill;
        lw.oob              = elem_oob;
        lw.last             = false;
        lw.scatter          = scatter;
        lw.km_num_elems     = scatter ? num_elems : 1;
        lw.km_lane_stride   = dest_kmajor ? per_lane_stride_bytes : 0;
        lw.dest_layout      = uint8_t(layout);
        lw.tile_k_row       = outer[0];   // tiled scatter: K-row (dim1)
        lw.tile_n_base      = e0;          // tiled scatter: N (dim0) span start
        lw.ctx = w.agu_ctx;

        // Dedup consecutive same-CL (non-OOB only).
        if (!elem_oob && cl_addr == global_prev_cl) {
          ++perf_stats_.gmem_dedup;
        } else if (!elem_oob) {
          global_prev_cl = cl_addr;
        }
        w.work_list.push_back(lw);

        e0 += num_elems;
      }
    }
  }

  // ── smem_wr capture: one line per cycle into its line registers ───────
  // A GMEM response has priority over a queued OOB line. smem_wr holds one
  // line being written and one captured behind it. A second register holds the
  // transfer's last line while others are outstanding, or, with several
  // transfer contexts, any line that finds the first register taken. A
  // response it cannot take stays on the memory response path and holds the
  // responses queued behind it.
  void capture_line(Worker &w, SimPortIn<MemRsp> *ch, uint32_t bits) {
    bool pend_busy  = false;
    bool defer_busy = false;
    for (uint32_t i = 0; i < w.inflight.size(); ++i) {
      const auto& s = w.inflight[i];
      if (s.rsp_arrived && i != w.drain_slot) {
        if (s.deferred) {
          defer_busy = true;
        } else {
          pend_busy = true;
        }
      }
    }

    uint32_t slot = UINT32_MAX;
    bool from_oob = false;
    if (ch != nullptr) {
      slot = uint32_t(ch->peek().tag >> bits);
      assert(slot < w.inflight.size() && w.inflight[slot].allocated);
    } else if (!w.oob_queue.empty() && cycle_ >= w.oob_queue.front().second) {
      slot = w.oob_queue.front().first;
      from_oob = true;
    } else {
      return;
    }

    auto& s = w.inflight[slot];
    bool defer = (VX_CFG_DXA_CONTEXTS == 1) ? (s.work.last && (w.issued_order.size() > 1))
                                            : pend_busy;
    if (defer ? defer_busy : pend_busy) {
      ++perf_stats_.drain_stalls;
      return;
    }
    if (from_oob) {
      w.oob_queue.pop_front();
    } else {
      s.rsp_data = ch->peek().data;
      ch->pop();
      --w.reads_out;
    }
    s.rsp_arrived = true;
    s.deferred    = defer;
    s.capture_cycle = cycle_;
    s.ready_cycle = cycle_ + kSmemWrLatency;
  }

  // ── gmem_req: issue one line per cycle ──────────────────────────────
  void tick_worker_gmem_req(Worker& w) {
    // One AGU step per cycle: advance ag_idx by at most one, issuing at most
    // one GMEM read to this worker's ReqIn port (or one OOB skip). A while-loop
    // here would issue many reads to a single port in one cycle. Only the
    // memory's backpressure bounds the reads in flight.
    if (w.ag_idx >= w.work_list.size())
      return;

    const LineWork& lw = w.work_list[w.ag_idx];
    uint32_t slot = free_slot(w);

    // OOB lines skip the GMEM request; they wait in the OOB queue for a cycle
    // with no GMEM response (rsp data left null — smem_wr will use cfill).
    if (lw.oob) {
      if (w.oob_queue.size() < kOobQueueDepth) {
        allocate_slot(w, slot, lw);
        w.oob_queue.emplace_back(slot, cycle_ + 1);
      } else {
        ++perf_stats_.noslot_stalls;
      }
      return;
    }

    // Issue a GMEM read. Its tag stands for where the line lands (gmem_arb_
    // prepends its own input-index bits for response routing).
    MemReq mreq;
    mreq.addr  = lw.gmem_cl_addr;
    mreq.tag   = slot;
    mreq.hart_id = w.xfers.at(w.agu_ctx).req.core->id();
    mreq.uuid = w.xfers.at(w.agu_ctx).req.uuid;

    auto& ch = simobject_->worker_req_out.at(w.worker_id);
    if (!ch.try_send(mreq)) { // arb backpressure
      ++perf_stats_.port_stalls;
      return;
    }
    ++w.reads_out;
    allocate_slot(w, slot, lw);
  }

  uint32_t free_slot(Worker &w) {
    for (uint32_t s = 0; s < w.inflight.size(); ++s) {
      if (!w.inflight[s].allocated) {
        return s;
      }
    }
    w.inflight.emplace_back();
    return uint32_t(w.inflight.size() - 1);
  }

  // The line enters the pipeline; the address generator steps on.
  void allocate_slot(Worker &w, uint32_t slot, const LineWork &lw) {
    auto &s = w.inflight[slot];
    s.allocated = true;
    s.rsp_arrived = false;
    s.deferred = false;
    s.rsp_data.reset();
    s.work = lw;
    w.issued_order.push_back(slot);
    ++w.ag_idx;
    auto &x = w.xfers.at(lw.ctx);
    ++x.outstanding;
    if (w.ag_idx == w.work_list.size()) {
      x.issue_done = true;
      w.ag_done_cycle = cycle_;
    }
  }

  // ── smem_wr: drain ready slots, build LMEM MemReqs ───────────────────
  void tick_worker_smem_wr(Worker& w) {
    // A transfer is finished once its lines are all issued and written.
    for (auto &x : w.xfers) {
      if (x.active && x.issue_done && x.outstanding == 0) {
        finish_xfer(w, x);
      }
    }
    if (w.issued_order.empty()) {
      return;
    }

    // Match the RTL's OoO direct-drain behavior: select any ready non-last
    // slot without waiting for older requests. Once selected, keep draining
    // the same slot because the multicast/scatter cursors are worker-local.
    // With one context the last work item carries notify_done and must remain
    // deferred until it is the only outstanding slot; with several, the line
    // captured first drains first and no line waits.
    uint32_t slot = w.drain_slot;
    if (slot == UINT32_MAX) {
      for (uint32_t i = 0; i < w.inflight.size(); ++i) {
        const auto& candidate = w.inflight[i];
        if (!candidate.allocated || !candidate.rsp_arrived || cycle_ < candidate.ready_cycle) {
          continue;
        }
        if (VX_CFG_DXA_CONTEXTS == 1) {
          if (!candidate.work.last) {
            slot = i;
            break;
          }
        } else if (slot == UINT32_MAX || candidate.capture_cycle < w.inflight[slot].capture_cycle) {
          slot = i;
        }
      }

      if (slot == UINT32_MAX && w.issued_order.size() == 1) {
        uint32_t last_slot = w.issued_order.front();
        const auto& candidate = w.inflight[last_slot];
        if (candidate.allocated && candidate.rsp_arrived && cycle_ >= candidate.ready_cycle)
          slot = last_slot;
      }

      if (slot == UINT32_MAX) return;
      w.drain_slot = slot;
    }

    auto &x = w.xfers.at(w.inflight[slot].work.ctx);

    // Determine destination core's LMEM port group.
    uint32_t socket_local_cid = x.req.core->id() % kCoresPerSocket;

    // Row packing: the worker writes into its own output buffer, whose ready
    // is registered. Otherwise one worker per cycle writes the LMEM ports.
    if constexpr (pack_rows) {
      if (!w.row_room) {
        return;
      }
    } else if (lead_core_ != UINT32_MAX) {
      return;
    }

    // One drain beat per cycle writes one aligned LMEM row
    // (DxaCore::LMEM_ROW_SIZE bytes, the bank row the RTL's SMEM writer drains
    // per beat) per worker: a row-major line takes a beat per row it
    // touches, a scatter line a beat per element. The LocalMem model's byteen
    // scope is one VX_CFG_MEM_BLOCK_SIZE block, so a row wider than a block is
    // written as LMEM_PORTS_PER_CORE same-cycle block writes, one per DMA
    // channel. Every beat writes every channel of the row, those it does not
    // touch with no byte enabled, so the channels stay in step and LocalMem
    // never takes two beats in one cycle.
    for (uint32_t p = 0; !pack_rows && p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
      if (simobject_->lmem_req_out.at(socket_local_cid * DxaCore::LMEM_PORTS_PER_CORE + p).full()) {
        return;
      }
    }

    constexpr uint64_t kRowMask = ~uint64_t(DxaCore::LMEM_ROW_SIZE - 1);
    auto &s = w.inflight[slot];
    const LineWork &lw = s.work;

    // Cursor into the line: its next element (scatter) or byte (row-major).
    // Multicast writes each drained word to every receiver, in receiver
    // order, before the next word; receivers are whole rows apart, so the
    // cursor rewinds to the beat start until the last receiver.
    const uint32_t beat_e0 = w.km_elem_idx;
    const uint32_t num_elems = lw.km_num_elems ? lw.km_num_elems : 1;
    const uint32_t wlen = lw.valid_length;

    uint32_t cta_warp_idx = 0;
    uint64_t cta_off = 0;
    if (x.is_multicast) {
      cta_warp_idx = x.cta_indices.at(w.mc_cta_idx);
      cta_off = uint64_t(cta_warp_idx) * x.smem_stride;
    }

    // Per-element SMEM byte destination. K-major: uniform lane stride from a
    // span base. Tiled (Flat/BlockMajor): permuted index from the WGMMA
    // B-buffer layout formula (idx = within-span dim-0 offset → N = base+idx).
    const bool tiled = desc_dest_tiled(x.desc.meta);
    const uint32_t t_eb = desc_elem_bytes(x.desc.meta);
    const uint32_t t_ratio = tiled ? std::max<uint32_t>(1u, 4u / t_eb) : 1u;
    const uint32_t t_tcN = tiled ? desc_geo_tcn(x.desc) : 1u;
    const uint32_t t_bkK = tiled ? desc_geo_bkk(x.desc) : 1u;
    const uint32_t t_nsteps = tiled ? std::max<uint32_t>(1u, uint32_t(x.desc.tile_sizes[0]) / t_tcN) : 1u;
    auto dest_byte_of = [&](uint32_t idx) -> uint64_t {
      if (tiled) {
        uint32_t de = tiled_dest_elem(DestLayout(lw.dest_layout), lw.tile_k_row,
                                      lw.tile_n_base + idx, t_ratio, t_tcN, t_nsteps, t_bkK);
        return x.req.smem_addr + uint64_t(de) * t_eb + cta_off;
      }
      return lw.smem_word_addr + lw.smem_byte_offset + uint64_t(idx) * lw.km_lane_stride + cta_off;
    };

    // This beat's LMEM byte range [beg, end) and its source offset in the line.
    uint64_t beg, end;
    uint32_t src, next;
    if (lw.scatter) {
      beg = dest_byte_of(beat_e0);
      end = beg + wlen;
      src = lw.cl_byte_offset + beat_e0 * wlen;
      next = beat_e0 + 1;
    } else {
      const uint64_t line0 = dest_byte_of(0);
      beg = line0 + beat_e0;
      end = std::min(line0 + wlen, (beg & kRowMask) + DxaCore::LMEM_ROW_SIZE);
      src = lw.cl_byte_offset + beat_e0;
      next = beat_e0 + uint32_t(end - beg);
    }
    const bool line_done = lw.scatter ? (next == num_elems) : (next == wlen);
    assert((beg & kRowMask) == ((end - 1) & kRowMask));

    // notify_done on the transfer's last beat, per receiver.
    const bool is_last_replay = !x.is_multicast || (w.mc_cta_idx + 1 == x.cta_indices.size());
    const bool notify = line_done && completes_xfer(w, lw) && (x.is_multicast || is_last_replay);

    const uint64_t row = beg & kRowMask;
    RowBeat beat;
    if constexpr (pack_rows) {
      beat.core = socket_local_cid;
      beat.last = notify;
      // A row-major line continues where the last one ended, so a beat that
      // stops short of the row's end has more of the row coming. Tile rows as
      // wide as a bank row fill it alone, from lines that return in any
      // order, so their beats do not wait for each other. A scatter writes an
      // element per beat and a multicast replays each beat to rows apart:
      // theirs do not wait either.
      beat.row_last = lw.scatter || x.is_multicast || !x.row_wait || ((end & ~kRowMask) == 0);
    } else {
      lead_core_ = socket_local_cid;
      rr_write_ = (w.worker_id + 1) % workers_.size();
    }
    for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
      // A row narrower than a block lies in one block; a wider row is
      // block-aligned, its p-th block on channel p.
      const uint64_t dword = (DxaCore::LMEM_PORTS_PER_CORE > 1)
                                 ? (row + uint64_t(p) * kLmemWordSize)
                                 : (beg & ~uint64_t(kLmemWordSize - 1));

      MemReq req;
      req.addr = dword;
      req.op = MemOp::ST;
      req.tag = x.req.core->id(); // routing tag
      req.hart_id = x.req.core->id();
      req.uuid = x.req.uuid;
      uint64_t byteen = 0;
      auto blk = make_mem_block();
      // The beat's bytes, one piece at a time: a swizzled span moves each
      // K-slice to its swizzled place in the same bank row, so a piece is
      // at most one slice; any other span is one piece.
      for (uint64_t a = beg; a < end;) {
        uint32_t len = uint32_t(end - a);
        uint64_t place = a;
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        if (x.swizzled) {
          len = std::min<uint32_t>(len, kSwizzleSlice - uint32_t(a % kSwizzleSlice));
          place = swizzled_byte(a);
        }
#endif
        const uint64_t lo = std::max(place, dword);
        const uint64_t hi = std::min(place + len, dword + kLmemWordSize);
        if (lo < hi) {
          const uint32_t doff = uint32_t(lo - dword);
          const uint32_t plen = uint32_t(hi - lo);
          const uint32_t soff = src + uint32_t(a - beg) + uint32_t(lo - place);
          if (s.rsp_data) {
            std::memcpy(blk->data() + doff, s.rsp_data->data() + soff, plen);
          } else {
            // An out-of-bounds line reads as cfill repeated over the cache line.
            for (uint32_t b = 0; b < plen; ++b)
              (*blk)[doff + b] = uint8_t((lw.cfill >> (((soff + b) & 3) * 8)) & 0xff);
          }
          byteen |= ((plen >= 64) ? ~uint64_t(0) : ((uint64_t(1) << plen) - 1ull)) << doff;
        }
        a += len;
      }
      if (byteen != 0) {
        req.byteen = byteen;
        req.data = blk;
        if (notify) {
          req.flags.dxa_notify_done = 1;
          req.flags.dxa_notify_bar_id = x.req.bar_id + (x.is_multicast ? cta_warp_idx : 0u);
        }
      }
      if constexpr (pack_rows) {
        beat.mask |= (byteen != 0) ? (1u << p) : 0u;
        beat.parts[p] = std::move(req);
      } else {
        simobject_->lmem_req_out.at(socket_local_cid * DxaCore::LMEM_PORTS_PER_CORE + p).send(req);
      }
    }
    if constexpr (pack_rows) {
      // The newest entry takes a beat to the same row and core, the beat's
      // bytes replacing its own, unless it is a lone head that may leave
      // this cycle (VX_dxa_row_buf); any other beat queues behind it. A
      // beat comes only with a free entry, so the newest entry it can merge
      // into is a lone head.
      assert(w.row_out.size() < kRowOutDepth);
      bool merged = false;
      if (w.row_out.size() == 1 && !row_go(w)) {
        auto &h = w.row_out.back();
        if ((h.core == beat.core) && (h.parts[0].addr == beat.parts[0].addr)) {
          for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
            auto &bp = beat.parts[p];
            if (!bp.byteen) {
              continue;
            }
            auto &hp = h.parts[p];
            if (!hp.byteen) {
              hp.data = make_mem_block();
            }
            for (uint32_t b = 0; b < 64; ++b) {
              if (bp.byteen & (1ull << b)) {
                (*hp.data)[b] = (*bp.data)[b];
              }
            }
            hp.byteen |= bp.byteen;
          }
          if (beat.last) {
            // the completion rides on every part the row writes
            for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
              if (h.parts[p].byteen) {
                h.parts[p].flags.dxa_notify_done = 1;
                h.parts[p].flags.dxa_notify_bar_id = x.req.bar_id + (x.is_multicast ? cta_warp_idx : 0u);
              }
            }
            h.last = true;
          }
          h.mask |= beat.mask;
          h.row_last = beat.row_last;
          merged = true;
          if (&h == &w.row_out.front() && row_full(h)) {
            w.row_full_cycle = std::min(w.row_full_cycle, cycle_);
          }
        }
      }
      if (!merged) {
        if (w.row_out.empty()) {
          w.row_head_cycle = cycle_;
          w.row_full_cycle = row_full(beat) ? cycle_ : UINT64_MAX;
        }
        w.row_out.push_back(std::move(beat));
      }
    }
    ++x.writes_emitted;
    // Each worker counts its beat before the row arbiter packs partners.
    ++perf_stats_.lmem_writes;
    w.km_elem_idx = next;

    // Next multicast receiver: replay the same beat. After the last receiver
    // (or for a unicast), move on; at the line's end release the slot.
    if (x.is_multicast && (w.mc_cta_idx + 1) < x.cta_indices.size()) {
      ++w.mc_cta_idx;
      w.km_elem_idx = beat_e0;
      return;
    }
    w.mc_cta_idx = 0;
    if (line_done) {
      auto &s = w.inflight[w.drain_slot];
      w.km_elem_idx = 0;
      s.allocated = false;
      s.rsp_arrived = false;
      s.deferred = false;
      s.rsp_data.reset();
      auto it = std::find(w.issued_order.begin(), w.issued_order.end(), w.drain_slot);
      if (it != w.issued_order.end())
        w.issued_order.erase(it);
      --x.outstanding;
      w.drain_slot = UINT32_MAX;
    }
  }

  // ── Row arbiter: one shared-memory row write per cycle ───────────────
  // Workers form groups of kRowGroup. A round-robin picks a group with a
  // buffered beat; in it a round-robin lead goes with the first beat after
  // it that writes other parts of rows of the same core, when neither
  // completes a transfer. The partner may be a head still held for its
  // row: it leaves with the lead, and a beat that would have merged into
  // it starts a new entry (VX_dxa_lmem_arb, VX_dxa_row_buf).
  // A worker's head entry goes to the arbiter when a newer beat queues
  // behind it, when it fills every part, when it completes a transfer, when
  // no more of its row follows from the worker, or when it has been the head
  // for kRowHold cycles (VX_dxa_row_buf).
  bool row_go(const Worker &w) const {
    if (w.row_out.empty()) {
      return false;
    }
    // a filled row is seen a cycle after it fills, as the RTL registers it
    return w.row_out.size() > 1 || w.row_out.front().last || w.row_out.front().row_last
        || (cycle_ - w.row_head_cycle) > kRowHold
        || (w.row_full_cycle != UINT64_MAX && cycle_ >= w.row_full_cycle + 2);
  }

  static bool row_full(const RowBeat &b) {
    constexpr uint64_t kFull = (kLmemWordSize >= 64) ? ~uint64_t(0) : ((uint64_t(1) << kLmemWordSize) - 1);
    for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
      if (b.parts[p].byteen != kFull) {
        return false;
      }
    }
    return true;
  }

  static bool row_share(const RowBeat &x, const RowBeat &y) {
    return (x.mask & y.mask) == 0 && x.core == y.core && !x.last && !y.last;
  }

  void tick_row_arb() {
    for (auto &w : workers_) {
      w.row_room = w.row_out.size() < kRowOutDepth;
    }
    const uint32_t n = workers_.size();
    for (uint32_t j = 1; j <= kRowGroups; ++j) {
      const uint32_t g = (group_rr_ + j) % kRowGroups;
      const uint32_t base = g * kRowGroup;
      const uint32_t size = std::min(kRowGroup, n - base);
      uint32_t lead = UINT32_MAX;
      for (uint32_t k = 1; k <= size; ++k) {
        const uint32_t a = (lead_rr_[g] + k) % size;
        if (row_go(workers_[base + a])) {
          lead = a;
          break;
        }
      }
      if (lead == UINT32_MAX) {
        continue;
      }
      auto &lq = workers_[base + lead].row_out;
      std::deque<RowBeat> *pq = nullptr;
      Worker *pwk = nullptr;
      for (uint32_t d = 1; d < size; ++d) {
        auto &pw = workers_[base + (lead + d) % size];
        auto &q = pw.row_out;
        if (!q.empty() && row_share(lq.front(), q.front())) {
          pq = &q;
          pwk = &pw;
          break;
        }
      }
      // Every write leaves through one output: when it is full, no group goes.
      const uint32_t core = lq.front().core;
      for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
        if (simobject_->lmem_req_out.at(core * DxaCore::LMEM_PORTS_PER_CORE + p).full()) {
          return;
        }
      }
      for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
        const bool from_partner = pq && ((pq->front().mask >> p) & 1);
        auto &src = from_partner ? pq->front() : lq.front();
        simobject_->lmem_req_out.at(core * DxaCore::LMEM_PORTS_PER_CORE + p).send(src.parts[p]);
      }
      // an entry left behind becomes the head
      lq.pop_front();
      if (!lq.empty()) {
        workers_[base + lead].row_head_cycle = cycle_;
        workers_[base + lead].row_full_cycle = row_full(lq.front()) ? cycle_ : UINT64_MAX;
      }
      if (pq) {
        pq->pop_front();
        if (!pq->empty()) {
          pwk->row_head_cycle = cycle_;
          pwk->row_full_cycle = row_full(pq->front()) ? cycle_ : UINT64_MAX;
        }
      }
      lead_rr_[g] = lead;
      group_rr_ = g;
      return;
    }
  }

  void finish_xfer(Worker &w, Xfer &x) {
    uint64_t latency = cycle_ - x.issue_cycle;
    ++perf_stats_.transfers;
    perf_stats_.total_latency += latency;
    DT(3, simobject_->name() << "[" << w.worker_id << "." << (&x - w.xfers.data()) << "] complete: core="
                             << x.req.core->id() << ", bar=" << x.req.bar_id
                             << ", writes=" << x.writes_emitted << ", latency=" << latency);
    x.active = false;
    if (std::none_of(w.xfers.begin(), w.xfers.end(), [](const Xfer &o) { return o.active; })) {
      w.state = WState::IDLE;
    }
  }

  // ── Members ──────────────────────────────────────────────────────────
  DxaCore*    simobject_;
  std::array<Descriptor, VX_DCR_DXA_DESC_COUNT> descriptors_;
  std::deque<DxaReq>     queue_;
  bool                   desc_present_ = false;
  std::vector<Worker> workers_;
  uint32_t rr_write_ = 0;
  // Least-loaded dispatch (VX_CFG_DXA_PREFER_IDLE): the worker that took the
  // last request, the worker picked for the next one (-1: none), and the
  // workers idle last cycle.
  uint32_t dispatch_rr_ = 0;
  int dispatch_pick_ = -1;
  uint32_t dispatch_idle_ = 0;
  uint32_t lead_core_ = UINT32_MAX;
  // Row packing: the arbiter's groups and their round-robin states, each the
  // last one granted.
  static constexpr uint32_t kRowGroup = 4;
  static constexpr uint32_t kRowGroups = (VX_CFG_NUM_DXA_CORES + kRowGroup - 1) / kRowGroup;
  uint32_t group_rr_ = kRowGroups - 1;
  std::array<uint32_t, kRowGroups> lead_rr_{};
  uint32_t               rr_req_ = 0;
  uint64_t               cycle_;
  DxaCore::PerfStats     perf_stats_;
};

// ════════════════════════════════════════════════════════════════════
// DxaCore — wrappers
// ════════════════════════════════════════════════════════════════════

DxaCore::DxaCore(const SimContext &ctx, const char *name, Socket *socket)
    : SimObject<DxaCore>(ctx, name)
    , dxa_req_in(this, kCoresPerSocket, 2)
    , gmem_req_out(kDxaMemPorts)
    , gmem_rsp_in(kDxaMemPorts)
    , worker_req_out(this, VX_CFG_NUM_DXA_CORES)
    , worker_rsp_in(this, kDxaMemPorts == 1 ? VX_CFG_NUM_DXA_CORES : kDxaMemPorts, 2)
    , lmem_req_out(this, kCoresPerSocket * LMEM_PORTS_PER_CORE)
  {
  __unused(socket);

  char sname[100];
  for (uint32_t i = 0; i < kDxaMemPorts; ++i) {
    // Stripe consecutive workers across independently arbitrated ports.
    if (kDxaMemPorts == 1) {
      snprintf(sname, 100, "%s-gmem-arb", name);
      // The winner of two or more workers is registered. Under the
      // unit MMU that register is the TLB input register added below.
#ifdef SIMX_SOCKET_UNIT_MMU
      const uint32_t arb_delay = 0;
#else
      const uint32_t arb_delay = (VX_CFG_NUM_DXA_CORES > 1) ? 1 : 0;
#endif
      gmem_arb_ = MemArbiter::Create(sname, ArbiterType::RoundRobin, VX_CFG_NUM_DXA_CORES, 1, arb_delay, 0);
      for (uint32_t w = 0; w < VX_CFG_NUM_DXA_CORES; ++w) {
        // The input is the worker's two-entry request buffer, whose ready is
        // registered (VX_dxa_gmem_req): a slot the arbiter frees takes a
        // read the next cycle.
        gmem_arb_->ReqIn.at(w).set_registered_ready(true);
        worker_req_out.at(w).bind(&gmem_arb_->ReqIn.at(w));
        gmem_arb_->RspOut.at(w).bind(&worker_rsp_in.at(w));
      }
      gmem_req_out.at(i) = &gmem_arb_->ReqOut.at(0);
      gmem_rsp_in.at(i) = &gmem_arb_->RspIn.at(0);
    } else {
      snprintf(sname, 100, "%s-gmem-arb%d", name, i);
      auto arb = DxaReadArb::Create(sname, port_workers(i));
      for (uint32_t j = 0; j < port_workers(i); ++j) {
        arb->inputs.at(j).set_registered_ready(true); // as gmem_arb_'s inputs
        worker_req_out.at(i + j * kDxaMemPorts).bind(&arb->inputs.at(j));
      }
      gmem_req_out.at(i) = &arb->output;
      gmem_rsp_in.at(i) = &worker_rsp_in.at(i);
    }
#ifdef SIMX_SOCKET_UNIT_MMU
    // A shared multiport arbiter already provides the MMU input register.
    if (kDxaMemPorts > 1 && port_workers(i) > 1)
      continue;
    snprintf(sname, 100, "%s-gmem-out%d", name, i);
    auto out_reg = MemReqSlice::Create(sname, 1);
    gmem_req_out.at(i)->bind(&out_reg->In);
    gmem_req_out.at(i) = &out_reg->Out;
    gmem_out_regs_.push_back(out_reg);
#endif
  }

  impl_ = new Impl(this);
}

DxaCore::~DxaCore() {
  delete impl_;
}

void DxaCore::on_reset() { impl_->reset(); }
void DxaCore::on_tick()  { impl_->tick(); }

int DxaCore::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

const DxaCore::PerfStats& DxaCore::perf_stats() const {
  return impl_->perf_stats();
}
