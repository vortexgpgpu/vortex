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

// Mirrors: VX_dxa_gmem_req, VX_dxa_half_wr

#include "dxa_core.h"
#include "dxa_meta.h"
#include "lmem_slot.h"
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
#include "tensor_cfg.h"
#endif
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

// response tags index the in-flight slots by masking
static_assert(VX_CFG_DXA_MAX_INFLIGHT >= 2 && (VX_CFG_DXA_MAX_INFLIGHT & (VX_CFG_DXA_MAX_INFLIGHT - 1)) == 0,
              "DXA_MAX_INFLIGHT must be a power of two of at least 2");

namespace {

// DXA_ISSUE_WIDTH: a worker's 64-byte channels. Each channel is its own GMEM
// port; channel 0 joins the socket's port-0 arbiter, channel l > 0 the
// arbiter of socket memory port l (behind that port's dcache bank).
constexpr uint32_t kLanes = VX_CFG_DXA_ISSUE_WIDTH;
static_assert(kLanes == 1 || kLanes == 2, "DXA_ISSUE_WIDTH is 1 or 2");
static_assert(kLanes == 1 || (VX_CFG_NUM_DXA_CORES & (VX_CFG_NUM_DXA_CORES - 1)) == 0,
              "DXA_ISSUE_WIDTH 2 needs a power-of-two worker count");
// One GMEM port per lane: the DXA joins its socket's L2-facing arbs as a peer.
#ifdef SIMX_SOCKET_UNIT_MMU
// Under VM the lanes merge into one unit-MMU port; the arbiter's input
// l * NUM_DXA_CORES + w goes in the tag's low bits.
constexpr uint32_t kDxaMemPorts = 1;
#else
constexpr uint32_t kDxaMemPorts = kLanes;
#endif
// worker w's lane l is gmem_arb_ input l * NUM_DXA_CORES + w
inline uint32_t lane_port(uint32_t w, uint32_t l) {
  return l * VX_CFG_NUM_DXA_CORES + w;
}

// LMEM "word" granularity for splitting DXA writes. The LocalMem bank
// model applies byteen relative to a VX_CFG_MEM_BLOCK_SIZE-aligned address,
// so each LineWork's destination must lie within one VX_CFG_MEM_BLOCK_SIZE-aligned
// region. mem_block granularity is the byteen-mask scope.
constexpr uint32_t kLmemWordSize = VX_CFG_MEM_BLOCK_SIZE;

// GMEM line size + mask.
constexpr uint32_t kGmemLineSize = VX_CFG_L2_WORD_SIZE;
constexpr uint64_t kGmemLineMask = ~uint64_t(VX_CFG_L2_WORD_SIZE - 1);

// A queue of at most N entries held in place: no allocation per push or pop.
template <typename T, uint32_t N>
class FixedQueue {
public:
  bool empty() const { return n_ == 0; }
  uint32_t size() const { return n_; }
  T &front() { return buf_[head_]; }
  const T &front() const { return buf_[head_]; }
  void push_back(const T &v) {
    VX_ASSERT(n_ < N, "DXA queue over its " << N << " entries");
    buf_[(head_ + n_) % N] = v;
    ++n_;
  }
  void pop_front() {
    head_ = (head_ + 1) % N;
    --n_;
  }
  void clear() { head_ = n_ = 0; }

private:
  std::array<T, N> buf_{};
  uint32_t head_ = 0;
  uint32_t n_ = 0;
};

// Cores served by one (socket-resident) DXA engine.
constexpr uint32_t kCoresPerSocket = VX_CFG_SOCKET_SIZE;
// A delivered line reaches its SMEM write through two pipeline registers.
constexpr uint32_t kSmemWrLatency = 2;

// Transfers a worker keeps in flight: with two, the next transfer issues its
// reads while the previous one waits for its last lines.
constexpr uint32_t kXferCtxs = VX_CFG_DXA_CONTEXTS;
static_assert(kXferCtxs == 1 || kXferCtxs == 2 || kXferCtxs == 4, "DXA_CONTEXTS is 1, 2 or 4");

// TAGLESS: a dense row-major copy's line read takes no table entry; it is
// tagged {context, line index} and its metadata is rebuilt from the context's
// LMEM base when it returns, so MAX_INFLIGHT counts the lines in flight. Other
// copies' lines take one of kTlTable entries, tagged {context, entry}.
constexpr bool kTagless = (VX_CFG_DXA_TAGLESS != 0);
constexpr uint32_t kTlIdxBits = 8;                 // an 8-bit line index: a dense copy wraps it every 256 lines
constexpr uint32_t kTlTable = VX_CFG_DXA_TL_TABLE; // table entries for the lines of copies that are not dense
constexpr uint32_t kTlOobQ = 2;                    // queued out-of-bounds dense lines
constexpr uint32_t kTlLineBits = VX_CFG_LMEM_LOG_SIZE - __builtin_ctz(VX_CFG_L2_WORD_SIZE);
static_assert(VX_CFG_DXA_TAGLESS == 0 || VX_CFG_DXA_TAGLESS == 1, "DXA_TAGLESS is 0 or 1");
static_assert(kTlTable >= 2 && kTlTable <= (1u << kTlIdxBits) && (kTlTable & (kTlTable - 1)) == 0,
              "DXA_TL_TABLE must be a power of two from 2 to 256");
// the lines in flight (a slot each); without TAGLESS the read table's entries
constexpr uint32_t kSlots = VX_CFG_DXA_MAX_INFLIGHT;

// Two channels: a dense line and its LMEM row's other half go to the next
// channel's request buffer of two rows together; a channel sends one line a
// cycle, a row's two lines back to back. A channel holds two captured lines
// (a capture and a write register).
// Each aligned full row-major unicast line is written as its own half-row
// write, the older channel's first, two a cycle on disjoint bank halves; any
// other line takes the generic beat path, whose beats hold the LMEM port.
constexpr bool kDirect = (kLanes == 2);
// a channel's line registers
constexpr uint32_t kChRegs = kSmemWrLatency;
// a channel's request buffer, in rows
constexpr uint32_t kChRows = 2;
// A captured line that is not written as a half row (not an aligned full
// row-major unicast line) takes the pend path, a cycle more.
constexpr uint32_t kSmemWrLatencySlow = 3;
static_assert(kLanes == 1 || (kTagless && kXferCtxs > 1), "DXA_ISSUE_WIDTH 2 needs DXA_TAGLESS and DXA_CONTEXTS > 1");
static_assert(!kDirect || kGmemLineSize == 64, "DXA_ISSUE_WIDTH 2 writes 64-byte lines as row halves");

#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
// Tensor store: LMEM rows a worker holds read or in flight, and lines it
// holds accepted from the address generator and not yet written.
constexpr uint32_t kS2gRows = 2;
constexpr uint32_t kS2gLines = 4;
#endif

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
    uint32_t ctx;              // the worker's transfer context the line belongs to
    // two channels: the next line is this line's LMEM row's other half (both
    // full aligned row-major lines of one tensor row), as the address
    // generator flags it
    bool mate_next;
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    uint32_t s2g_len; // tensor store: bytes inside the tensor (0: none)
#endif
  };

  // ── Inflight slot for a GMEM read ──────────────────────────────────
  struct InflightSlot {
    bool      allocated = false;
    bool      rsp_arrived = false;
    bool      oob_pending = false;  // OOB line waiting for its turn into smem_wr
    bool deferred = false;          // in the deferred register (see capture_line)
    uint64_t capture_cycle = 0;     // cycle the line entered its line register
    uint64_t  ready_cycle = 0;  // first cycle the line can be written to SMEM
    uint64_t  free_cycle = 0;   // first cycle the slot can carry a new read
    uint32_t lane = 0;          // two channels: the channel the line came back on
#if VX_CFG_DXA_TAGLESS
    uint32_t tl_tag = 0;            // the read's tag {context, index or entry}
    uint32_t tl_entry = UINT32_MAX; // the table entry of a line that is not dense
#endif
    LineWork  work;            // captured at allocation
    std::shared_ptr<mem_block_t> rsp_data;
  };

  // ── Worker (one per slice) ───────────────────────────────────────────
  enum class WState { IDLE, RUNNING };

  // One transfer of a worker: its request, and the state its lines' writes
  // and its completion read.
  struct Xfer {
    bool active = false;
    DxaReq                  req;
    Descriptor              desc;
    bool                    is_multicast = false;
    std::vector<uint32_t>   cta_indices;
    uint32_t                smem_stride = 0;
    uint64_t                issue_cycle = 0;
    bool plain = false; // row-major and unicast
#if VX_CFG_DXA_TAGLESS
    bool dense = false;       // whole lines, line n at the LMEM base + 64 n
    uint64_t tl_base = 0;     // the LMEM line of the current index wrap's index 0
    uint64_t tl_last_rel = 0; // the cycle of the context's last line release
#endif
    bool issue_done = false;     // every line issued
    uint32_t outstanding = 0;    // lines issued and not yet written
    uint32_t writes_emitted = 0; // count for perf
  };

  struct Worker {
    WState state = WState::IDLE; // RUNNING while a transfer is active
    uint32_t worker_id = 0;
    std::array<Xfer, kXferCtxs> xfer;
    uint32_t agu_ctx = 0; // the transfer the address generator serves

    // setup engine: the next transfer is set up while this one drains
    bool                    staged = false;
    DxaReq                  staged_req;
    uint64_t                staged_ready = 0;

    // addr_gen: pre-enumerated work list (one entry per GMEM CL +
    // multicast replays handled at smem_wr stage).
    std::vector<LineWork>   work_list;
    uint32_t                ag_idx = 0;          // next entry to issue (gmem_req)

    // gmem_req → smem_wr inflight bookkeeping.
    std::array<InflightSlot, kSlots> inflight;
#if VX_CFG_DXA_TAGLESS
    // the queued out-of-bounds dense lines (slots, oldest first) and the
    // cycle of the last pop; the table entries' state; an index wrap pending
    FixedQueue<uint32_t, kTlOobQ> tl_oobq;
    uint64_t tl_oobq_pop = 0;
    std::array<bool, kTlTable> tl_busy{};
    std::array<uint64_t, kTlTable> tl_free{};
    bool tl_wrap = false;
#endif
    // two channels: each channel's request buffer of rows
    struct ChRow {
      std::array<uint32_t, 2> slot{};
      uint32_t n = 0;    // reads of the row
      uint32_t sent = 0; // reads sent
    };
    std::array<FixedQueue<ChRow, kChRows>, kLanes> chq;
    uint32_t next_ch = 0;                        // the channel the next row goes to
    std::deque<uint32_t>    issued_order;        // outstanding tags in issue order
    uint32_t                drain_slot = UINT32_MAX; // slot currently draining

    // smem_wr multicast replay state.
    uint32_t                mc_cta_idx = 0;      // 0..cta_indices.size()
    uint32_t                km_elem_idx = 0;     // 0..km_num_elems (K-major scatter)

#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    // tensor store: the worker reads the source rows and writes the lines
    bool s2g = false;
    uint32_t s2g_acc_idx = 0; // next line the line queue accepts
    uint32_t s2g_reads = 0;   // row reads in flight
    struct Row {
      std::array<std::shared_ptr<mem_block_t>, DxaCore::LMEM_PORTS_PER_CORE> blk;
      uint32_t got = 0;
    };
    std::deque<Row> s2g_rows; // rows returned, oldest first
#endif
  };

  // ── Constructor ──────────────────────────────────────────────────────
  explicit Impl(DxaCore* simobject)
    : simobject_(simobject)
    , workers_(VX_CFG_NUM_DXA_CORES)
    , cycle_(0)
  {
    static_assert(VX_CFG_NUM_DXA_CORES <= 64, "one bit per worker in a 64-bit mask");
    for (uint32_t i = 0; i < VX_CFG_NUM_DXA_CORES; ++i)
      workers_[i].worker_id = i;
  }

  void reset() {
    cycle_ = 0;
    queue_.clear();
    // perf_stats_ survives: the MPM counters run from device reset.
    for (auto& w : workers_) {
      w.state = WState::IDLE;
      w.work_list.clear();
      for (auto &x : w.xfer) {
        x = Xfer();
      }
      w.agu_ctx = 0;
      w.issued_order.clear();
      w.drain_slot = UINT32_MAX;
#if VX_CFG_DXA_TAGLESS
      w.tl_oobq.clear();
      w.tl_busy.fill(false);
      w.tl_free.fill(0);
      w.tl_wrap = false;
#endif
      for (auto &q : w.chq) {
        q.clear();
      }
      w.next_ch = 0;
      for (auto& s : w.inflight) { s = InflightSlot(); }
      w.staged = false;
      w.ag_idx = 0;
      w.mc_cta_idx = 0;
      w.km_elem_idx = 0;
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
      w.s2g = false;
      w.s2g_acc_idx = 0;
      w.s2g_reads = 0;
      w.s2g_rows.clear();
#endif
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
    // for a capture in the same cycle. gmem_arb_ already routes responses
    // back to RspOut[worker_id] (its input index) and restores the user's tag
    // (the per-worker slot id).
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    this->s2g_take_rows();
#endif
    for (uint32_t worker_id = 0; worker_id < workers_.size(); ++worker_id) {
      auto& w = workers_[worker_id];
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
      if (w.s2g) {
        this->tick_s2g(w);
        continue;
      }
#endif
      if (w.state == WState::RUNNING) {
        tick_worker_smem_wr(w);
      }
#if VX_CFG_DXA_TAGLESS
      if (kDirect) {
        this->capture_lines_wide(w);
        if (w.state == WState::RUNNING) {
          this->issue_direct(w);
        }
        continue;
      }
#endif
      capture_line(w, simobject_->worker_rsp_in.at(worker_id));
      if (w.state == WState::RUNNING) {
#if VX_CFG_DXA_TAGLESS
        this->tl_issue(w);
#else
        this->tick_worker_gmem_req(w);
#endif
      }
    }

    // 3) Start a set-up transfer on an idle worker; otherwise let the
    //    worker's setup engine take the next request. With IDLE_FIRST, a
    //    worker with no transfer running takes it ahead of one with a
    //    transfer running.
    uint64_t started = 0; // one bit per worker
    for (uint32_t i = 0; i < workers_.size(); ++i) {
      auto &w = workers_[i];
      if (w.staged && this->can_start(w) && cycle_ >= w.staged_ready) {
        w.staged = false;
        start_worker(w, w.staged_req);
        started |= (uint64_t(1) << i);
      } else if (!VX_CFG_DXA_IDLE_FIRST && !w.staged && !queue_.empty()) {
        this->stage(w);
      }
    }
    if (VX_CFG_DXA_IDLE_FIRST) {
      for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t i = 0; i < workers_.size() && !queue_.empty(); ++i) {
          auto &w = workers_[i];
          if (!((started >> i) & 1) && !w.staged && (pass != 0 || w.state == WState::IDLE)) {
            this->stage(w);
          }
        }
      }
    }

    // 4) Drain DxaUnit channels → req queue (round-robin).
    drain_req_in();
  }

  const DxaCore::PerfStats& perf_stats() const { return perf_stats_; }

#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
  // A copy queued, being set up or running: a tensor store's lines may
  // still be owed to memory.
  bool busy() const {
    if (!queue_.empty()) {
      return true;
    }
    for (const auto &w : workers_) {
      if (w.state != WState::IDLE || w.staged) {
        return true;
      }
    }
    return false;
  }
#endif

private:
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
  // ── Tensor store (shared -> global) ─────────────────────────────────
  // The address generator's lines walk the source tile in row-major order.
  // Source and destination agree modulo the cache line, so a line's source
  // bytes lie in one LMEM row. The worker queues up to kS2gLines lines and
  // reads each row once, when the row's last line is queued, holding at most
  // kS2gRows rows read or in flight. Each cycle the oldest line takes its
  // bytes from the head row and leaves as one masked GMEM write; the row is
  // dropped after its last line. The last row read carries the completion:
  // the source may be overwritten once it is served
  // (cp.async.bulk.wait_group.read).
  static uint64_t s2g_src(const LineWork &lw) {
    return lw.smem_word_addr + lw.smem_byte_offset;
  }
  static uint64_t s2g_row(const LineWork &lw) {
    return s2g_src(lw) & ~uint64_t(DxaCore::LMEM_ROW_SIZE - 1);
  }
  bool s2g_row_last(const Worker &w, uint32_t i) const {
    return i + 1 == w.work_list.size() || s2g_row(w.work_list[i]) != s2g_row(w.work_list[i + 1]);
  }

  // Row read responses, routed to their worker by tag.
  void s2g_take_rows() {
    for (uint32_t c = 0; c < kCoresPerSocket; ++c) {
      for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
        auto &ch = simobject_->lmem_rsp_in.at(c * DxaCore::LMEM_PORTS_PER_CORE + p);
        if (ch.empty()) {
          continue;
        }
        auto &w = workers_.at(ch.peek().tag);
        assert(w.s2g && w.s2g_reads != 0);
        if (w.s2g_rows.empty() || w.s2g_rows.back().got == DxaCore::LMEM_PORTS_PER_CORE) {
          w.s2g_rows.emplace_back();
        }
        auto &row = w.s2g_rows.back();
        row.blk.at(p) = ch.peek().data;
        if (++row.got == DxaCore::LMEM_PORTS_PER_CORE) {
          --w.s2g_reads;
        }
        ch.pop();
      }
    }
  }

  // A row read goes out on every port of the row, behind no earlier beat:
  // a port's queue never holds a read and a write of different beats at
  // its head together.
  bool s2g_ports_empty(uint32_t cid) const {
    for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
      if (simobject_->lmem_req_out.at(cid * DxaCore::LMEM_PORTS_PER_CORE + p).size() != 0) {
        return false;
      }
    }
    return true;
  }

  void tick_s2g(Worker &w) {
    auto &x = w.xfer[0];
    const uint32_t cid = x.req.core->id() % kCoresPerSocket;

    // write: the oldest line, once its row is back
    if (w.ag_idx < w.s2g_acc_idx && !w.s2g_rows.empty() && w.s2g_rows.front().got == DxaCore::LMEM_PORTS_PER_CORE) {
      const LineWork &lw = w.work_list[w.ag_idx];
      bool sent = true;
      if (lw.s2g_len != 0) {
        const auto &row = w.s2g_rows.front();
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        const uint32_t swz = desc_swizzle(x.desc.meta);
#endif
        MemReq wr;
        wr.addr = lw.gmem_cl_addr;
        wr.op = MemOp::ST;
        wr.data = make_mem_block();
        wr.tag = 0;
        wr.hart_id = x.req.core->id();
        wr.uuid = x.req.uuid;
        for (uint32_t b = 0; b < lw.s2g_len; ++b) {
          uint64_t a = s2g_src(lw) + b;
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
          if (swz != 0) {
            a = vortex::tensor::smem_swizzle(a, swz);
          }
#endif
          const uint32_t ra = uint32_t(a & (DxaCore::LMEM_ROW_SIZE - 1));
          const uint32_t off = lw.cl_byte_offset + b;
          (*wr.data)[off] = (*row.blk.at(ra / VX_CFG_MEM_BLOCK_SIZE))[ra % VX_CFG_MEM_BLOCK_SIZE];
          wr.byteen |= uint64_t(1) << off;
        }
        sent = simobject_->worker_req_out.at(w.worker_id).try_send(wr);
        if (sent) {
          ++x.writes_emitted;
        }
      }
      if (sent) {
        if (this->s2g_row_last(w, w.ag_idx)) {
          w.s2g_rows.pop_front();
        }
        if (++w.ag_idx == w.work_list.size()) {
          w.s2g = false;
          this->finish_xfer(w, 0);
          return;
        }
      }
    }

    // accept: the address generator's next line into the line queue; a
    // row's last line sends the row's read, with a row buffer free for it
    if (w.s2g_acc_idx < w.work_list.size() && w.s2g_acc_idx - w.ag_idx < kS2gLines) {
      const uint32_t i = w.s2g_acc_idx;
      bool take = true;
      if (this->s2g_row_last(w, i)) {
        take = (w.s2g_reads + w.s2g_rows.size() < kS2gRows) && this->s2g_ports_empty(cid);
        if (take) {
          const uint64_t row = s2g_row(w.work_list[i]);
          for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
            MemReq rd;
            rd.addr = row + uint64_t(p) * VX_CFG_MEM_BLOCK_SIZE;
            rd.op = MemOp::LD;
            rd.tag = w.worker_id;
            rd.hart_id = x.req.core->id();
            rd.uuid = x.req.uuid;
            simobject_->lmem_req_out.at(cid * DxaCore::LMEM_PORTS_PER_CORE + p).send(rd);
          }
          // the transfer's last row read completes it
          if (i + 1 == w.work_list.size()) {
            simobject_->bar_release_out.at(cid).send(x.req.bar_id, DxaCore::LMEM_WRITE_DELAY);
          }
          ++w.s2g_reads;
          ++perf_stats_.lmem_writes;
        }
      }
      if (take) {
        ++w.s2g_acc_idx;
      }
    }
  }
#endif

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

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  // Shared-memory swizzle of a row-major destination (2-bit SWIZZLE meta
  // field, tensor_cfg.h smem_swizzle).
  static uint32_t desc_swizzle(uint32_t meta) {
    return (meta >> DXA_DESC_META_SWIZZLE_LSB) & ((1u << DXA_DESC_META_SWIZZLE_BITS) - 1u);
  }
#endif

  // Flat (sparse) / BlockMajor (dense) reuse the K-major SCATTER datapath
  // (contiguous GMEM read → permuted SMEM write) with a richer per-element
  // destination index. The tile geometry rides ESTRIDE2 (set_tile_geometry).
  static bool desc_dest_tiled(uint32_t meta) {
    DestLayout l = desc_layout(meta);
    return l == DestLayout::Flat || l == DestLayout::BlockMajor;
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

  // The worker's setup engine takes the queue head.
  void stage(Worker &w) {
    w.staged_req = queue_.front();
    w.staged_ready = cycle_ + this->setup_latency(w.staged_req);
    w.staged = true;
    queue_.pop_front();
  }

  // A row-major, unicast transfer: its lines' writes read only state each
  // transfer context keeps, so two of them can be in flight.
  bool req_plain(const DxaReq &req) const {
    return desc_layout(descriptors_.at(req.desc_slot).meta) == DestLayout::RowMajor && __builtin_popcount(req.cta_mask) <= 1;
  }

  // The staged transfer starts on an idle worker; with two contexts also
  // beside a running transfer whose reads are all issued, when both are plain.
  bool can_start(const Worker &w) const {
    if (w.state == WState::IDLE) {
      return true;
    }
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    if (w.s2g || w.staged_req.is_s2g) {
      return false;
    }
#endif
    if (kXferCtxs == 1 || w.ag_idx < w.work_list.size()) {
      return false;
    }
    bool free_ctx = false;
    for (const auto &x : w.xfer) {
      if (!x.active) {
        free_ctx = true;
      } else if (!x.plain) {
        return false;
      }
    }
    return free_ctx && this->req_plain(w.staged_req);
  }

  // The line's write completes its transfer: the transfer's last line, or,
  // with two contexts, the one left outstanding once every line is issued.
  bool line_last(const Worker &w, const LineWork &lw) const {
    if (kXferCtxs == 1) {
      return lw.last;
    }
    const auto &x = w.xfer.at(lw.ctx);
    return x.issue_done && (x.outstanding == 1);
  }

  // The drain is done with the slot's line: free the slot for a new read.
  void release_slot(Worker &w, uint32_t slot) {
    auto &s = w.inflight[slot];
    --w.xfer.at(s.work.ctx).outstanding;
#if VX_CFG_DXA_TAGLESS
    w.xfer.at(s.work.ctx).tl_last_rel = cycle_;
    if (s.tl_entry != UINT32_MAX) {
      w.tl_busy[s.tl_entry] = false;
      w.tl_free[s.tl_entry] = cycle_ + 1;
      s.tl_entry = UINT32_MAX;
    }
#endif
    s.allocated = false;
    s.rsp_arrived = false;
    s.deferred = false;
    s.free_cycle = cycle_ + 1;
    s.rsp_data.reset();
    auto it = std::find(w.issued_order.begin(), w.issued_order.end(), slot);
    if (it != w.issued_order.end())
      w.issued_order.erase(it);
    if (w.drain_slot == slot) {
      w.drain_slot = UINT32_MAX;
    }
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
    // the lowest free context; an idle worker's line state starts afresh
    uint32_t c = 0;
    while (w.xfer.at(c).active) {
      ++c;
    }
    if (w.state == WState::IDLE) {
      w.issued_order.clear();
      w.drain_slot = UINT32_MAX;
      for (auto &s : w.inflight) {
        s.allocated = false;
        s.rsp_arrived = false;
        s.rsp_data.reset();
      }
      w.mc_cta_idx = 0;
      w.km_elem_idx = 0;
      for (auto &q : w.chq) {
        q.clear();
      }
    }
    w.agu_ctx = c;
    w.work_list.clear();
    w.ag_idx = 0;

    auto &x = w.xfer[c];
    x.active = true;
    x.req = req;
    x.issue_cycle = cycle_;
    x.issue_done = false;
    x.outstanding = 0;
    x.writes_emitted = 0;
    x.plain = this->req_plain(req);

    // Multicast setup: the mask names absolute cluster ranks; any receiver
    // other than the issuer (rank mc_rank) takes the replay path.
    x.is_multicast = (req.cta_mask & ~(1u << req.mc_rank)) != 0;
    x.cta_indices.clear();
    if (x.is_multicast) {
      for (uint32_t i = 0; i < 32; ++i) {
        if (req.cta_mask & (1u << i))
          x.cta_indices.push_back(i);
      }
    }

    // Every transfer writes: the slot field addresses only valid slots, a
    // tile dimension is at least one element, and a rank outside 1..5 is an
    // invalid descriptor.
    x.desc = descriptors_.at(req.desc_slot);
    x.smem_stride = x.desc.smem_stride;
    uint32_t rank = desc_rank(x.desc.meta);
    VX_ASSERT(rank >= 1 && rank <= 5, "invalid DXA rank " << rank << " in descriptor slot " << req.desc_slot);

    enumerate_work_list(w);
    assert(!w.work_list.empty());
#if VX_CFG_DXA_TAGLESS
    {
      x.dense = this->tl_dense_copy(x);
      x.tl_base = (uint64_t(req.smem_addr) >> kTlLineShift) & kTlLineMask;
      w.tl_wrap = false;
      // the rebuilt metadata stands for the enumerated lines
      for (uint32_t k = 0; x.dense && k < w.work_list.size(); ++k) {
        const auto &lw = w.work_list[k];
        VX_ASSERT(!lw.scatter && full_line(lw) && (((x.tl_base + k) & kTlLineMask) << kTlLineShift) == (line_dest(lw) & kTlLmemMask),
                  "DXA tagless: line " << k << " of a dense copy is not at the LMEM base + 64 x index");
      }
    }
#endif
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    if (req.is_s2g) {
      VX_ASSERT(desc_layout(x.desc.meta) == DestLayout::RowMajor && !x.is_multicast,
                "a DXA tensor store reads a row-major tile of the issuing CTA");
      w.s2g = true;
      w.s2g_acc_idx = 0;
      w.s2g_reads = 0;
      w.s2g_rows.clear();
      x.plain = false;
      w.work_list.back().last = true;
      w.state = WState::RUNNING;
      DT(3, simobject_->name() << "[" << w.worker_id << "] store: core="
                               << req.core->id() << ", wid=" << req.wid << ", slot=" << req.desc_slot
                               << ", lines=" << w.work_list.size());
      return;
    }
#endif

    // Mark the *last* work item — its multicast replay's last write carries
    // notify_done.
    w.work_list.back().last = true;

    w.state = WState::RUNNING;
    perf_stats_.gmem_reads += w.work_list.size();

    DT(3, simobject_->name() << "[" << w.worker_id << "." << c << "] start: core="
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
    const auto &xf = w.xfer[w.agu_ctx];
    const auto &desc = xf.desc;
    const auto &req = xf.req;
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
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    uint32_t swz = desc_swizzle(desc.meta);
    if (swz != 0 && (scatter || swz != vortex::tensor::smem_swizzle_128B)) {
      std::cerr << "*** DXA: only the 128-byte swizzle of a row-major destination is implemented" << std::endl;
      std::abort();
    }
#endif

    uint32_t total_rows = 1;
    for (uint32_t d = 1; d < rank; ++d) total_rows *= tiles[d];
    uint32_t row_elems = tiles[0];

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

      // Walk dim-0 elements; each LineWork carries one MemReq write of at
      // most one LMEM word AND at most one GMEM CL (so byteen fits in the
      // 64-byte mem_block payload). K-major scatters each element to its
      // own SMEM destination (lane stride = tile1 * elem_bytes).
      const size_t row_first_item = w.work_list.size();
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
        uint32_t cl_room  = kGmemLineSize - cl_off;
        uint32_t sw_room  = kLmemWordSize - s_off;
        uint32_t row_room = (row_elems - e0) * elem_bytes;
        // The GMEM read span is ALWAYS coalesced to the cache line: dim-0
        // elements are contiguous in global memory, so one cache-line read
        // covers as many as fit. K-major then SCATTERS those elements to
        // strided SMEM destinations (one read → km_num_elems writes); row-major
        // writes them contiguously (bounded by the SMEM word). This mirrors the
        // hardware address generator, which reads per cache line and never
        // re-reads per element.
        uint32_t gspan = scatter
            ? std::min({cl_room, row_room, uint32_t(VX_CFG_MEM_BLOCK_SIZE)})
            : std::min({cl_room, sw_room, row_room, uint32_t(VX_CFG_MEM_BLOCK_SIZE)});
        // Round to a whole-element multiple — ensures e0 advances by an
        // integer count and avoids off-by-one element splits.
        gspan -= gspan % elem_bytes;
        if (gspan == 0) break;
        uint32_t num_elems = gspan / elem_bytes;

        bool elem_oob = !row_in_bounds || (req.coords[0] + e0 >= desc.sizes[0]);
        // OOB is determined per-element at the start of the span; tile widths
        // are typically aligned to dim-0 size, so this is exact for the common case.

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
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
        // a store writes only the elements inside the tensor
        lw.s2g_len = 0;
        if (req.is_s2g && row_in_bounds && req.coords[0] + e0 < desc.sizes[0]) {
          lw.s2g_len = std::min(num_elems, desc.sizes[0] - (req.coords[0] + e0)) * elem_bytes;
          VX_ASSERT(((saddr_e ^ gaddr_e) & (kGmemLineSize - 1)) == 0,
                    "a DXA tensor store needs source and destination congruent modulo the cache line");
        }
#endif

        // Dedup consecutive same-CL (non-OOB only).
        if (!elem_oob && cl_addr == global_prev_cl) {
          ++perf_stats_.gmem_dedup;
        } else if (!elem_oob) {
          global_prev_cl = cl_addr;
        }
        w.work_list.push_back(lw);

        e0 += num_elems;
      }
      // row mates: a full line at the start of an LMEM row followed, in the
      // same tensor row, by a full line
      for (size_t k = row_first_item; k + 1 < w.work_list.size(); ++k) {
        auto &a = w.work_list[k];
        a.mate_next = !a.scatter && full_line(a) && full_line(w.work_list[k + 1]) && (line_dest(a) % DxaCore::LMEM_ROW_SIZE) == 0;
      }
    }
  }

  // ── smem_wr capture: one line per cycle into its line registers ───────
  // A GMEM response has priority over a pending OOB line. smem_wr holds one
  // line being written, one captured behind it, and the transfer's last line
  // while others are outstanding. With two contexts no line waits for being
  // last, and the deferred register takes a second line behind the first.
  // A response it cannot take stays on the memory response path and holds
  // the responses queued behind it.
  void capture_line(Worker& w, SimPortIn<MemRsp>& ch) {
    bool pend_busy  = false;
    bool defer_busy = false;
    uint32_t oob_slot = UINT32_MAX;
    for (uint32_t i = 0; i < w.inflight.size(); ++i) {
      const auto& s = w.inflight[i];
      if (s.rsp_arrived && i != w.drain_slot) {
        (s.deferred ? defer_busy : pend_busy) = true;
      }
      if (s.oob_pending && oob_slot == UINT32_MAX) {
        oob_slot = i;
      }
    }

#if VX_CFG_DXA_TAGLESS
    uint32_t slot = this->tl_oob_slot(w);
    __unused(oob_slot);
#else
    uint32_t slot = oob_slot;
#endif
    if (!ch.empty()) {
      slot = this->rsp_slot(w, uint32_t(ch.peek().tag));
      if (slot == UINT32_MAX) {
        ch.pop();
        return;
      }
    }
    if (slot == UINT32_MAX) {
      return;
    }

    auto& s = w.inflight[slot];
    bool defer = (kXferCtxs == 1) && s.work.last && (w.issued_order.size() > 1);
    if (defer ? defer_busy : pend_busy) {
      if (kXferCtxs > 1 && !defer_busy) {
        defer = true;
      } else {
        return;
      }
    }
#if VX_CFG_DXA_TAGLESS
    this->tl_check(w, slot, !ch.empty());
#endif
    if (!ch.empty()) {
      s.rsp_data = ch.peek().data;
      ch.pop();
    }
    s.oob_pending = false;
    s.rsp_arrived = true;
    s.deferred    = defer;
    s.capture_cycle = cycle_;
    s.ready_cycle = cycle_ + kSmemWrLatency;
  }

#if VX_CFG_DXA_TAGLESS
  // Two channels: each channel's response port delivers one line a cycle
  // into its two line registers. A channel with no response takes an
  // out-of-bounds line: channel 0 a queued dense line first, else the lowest
  // table entry's, which channel 1 takes when channel 0 does not. A response
  // that finds the registers full stays on its port.
  void capture_lines_wide(Worker &w) {
    std::array<uint32_t, kLanes> lregs{};
    uint32_t t_slot = UINT32_MAX;
    for (uint32_t i = 0; i < w.inflight.size(); ++i) {
      const auto &s = w.inflight[i];
      if (s.rsp_arrived && i != w.drain_slot) {
        ++lregs[s.lane];
      }
      if (s.oob_pending && s.tl_entry != UINT32_MAX && (t_slot == UINT32_MAX || s.tl_entry < w.inflight[t_slot].tl_entry)) {
        t_slot = i;
      }
    }
    bool t_taken = false;
    for (uint32_t l = 0; l < kLanes; ++l) {
      auto &ch = simobject_->worker_rsp_in.at(lane_port(w.worker_id, l));
      const bool rsp = !ch.empty();
      uint32_t slot = UINT32_MAX;
      if (rsp) {
        slot = this->rsp_slot(w, uint32_t(ch.peek().tag));
        if (slot == UINT32_MAX) {
          ch.pop();
          continue;
        }
      } else if (l == 0) {
        slot = w.tl_oobq.empty() ? t_slot : w.tl_oobq.front();
        t_taken = (slot != UINT32_MAX) && (slot == t_slot);
      } else if (!t_taken) {
        slot = t_slot;
      }
      if (slot == UINT32_MAX || lregs[l] >= kChRegs) {
        continue;
      }
      auto &s = w.inflight[slot];
      this->tl_check(w, slot, rsp);
      s.lane = l;
      ++lregs[l];
      if (rsp) {
        s.rsp_data = ch.peek().data;
        ch.pop();
      }
      s.oob_pending = false;
      s.rsp_arrived = true;
      s.deferred = false;
      s.capture_cycle = cycle_;
      s.ready_cycle = cycle_ + (this->fast_line(w.xfer.at(s.work.ctx), s.work) ? kSmemWrLatency : kSmemWrLatencySlow);
    }
  }

#endif

  // ── gmem_req: issue MemReqs with available inflight slots ────────────
  // Returns whether the step issued a line (or an OOB skip).
  bool tick_worker_gmem_req(Worker &w) {
    // One AGU step per lane per cycle: advance ag_idx by at most one, issuing
    // at most one GMEM read to the lane's ReqIn port (or one OOB skip). A
    // while-loop here would issue many reads to a single port in one cycle.
    if (w.ag_idx >= w.work_list.size())
      return false;

    const LineWork &lw = w.work_list[w.ag_idx];

    // Find a free slot.
    uint32_t slot = UINT32_MAX;
    for (uint32_t s = 0; s < w.inflight.size(); ++s) {
      if (!w.inflight[s].allocated && cycle_ >= w.inflight[s].free_cycle) {
        slot = s;
        break;
      }
    }

    if (slot == UINT32_MAX) {
      // All slots in flight. Out-of-bounds lines issue no read, so they are
      // excluded: this counts only reads the slot pool actually held back.
      if (!lw.oob) {
        ++perf_stats_.noslot_stalls;
      }
      return false;
    }

    // OOB lines skip the GMEM request entirely; smem_wr takes them in a cycle
    // with no GMEM response (rsp data left null — smem_wr will use cfill).
    if (lw.oob) {
      this->alloc_slot(w, slot, lw, true);
      return true;
    }

    // Issue real GMEM read. Tag = per-worker slot id (gmem_arb_ prepends
    // its own input-index bits for response routing — we only see slot
    // bits coming back).
    MemReq mreq;
    mreq.addr  = lw.gmem_cl_addr;
    mreq.tag   = slot;
    mreq.hart_id = w.xfer[w.agu_ctx].req.core->id();
    mreq.uuid = w.xfer[w.agu_ctx].req.uuid;

    auto &ch = simobject_->worker_req_out.at(lane_port(w.worker_id, 0));
    if (!ch.try_send(mreq)) { // arb backpressure
      return false;
    }

    this->alloc_slot(w, slot, lw, false);
    return true;
  }

  // The slot a response's tag names (UINT32_MAX: none).
  uint32_t rsp_slot(const Worker &w, uint32_t tag) const {
#if VX_CFG_DXA_TAGLESS
    for (uint32_t i = 0; i < w.inflight.size(); ++i) {
      const auto &s = w.inflight[i];
      if (s.allocated && !s.rsp_arrived && !s.oob_pending && s.tl_tag == tag) {
        return i;
      }
    }
    return UINT32_MAX;
#else
    const uint32_t slot = tag & (kSlots - 1);
    return w.inflight[slot].allocated ? slot : UINT32_MAX;
#endif
  }

#if VX_CFG_DXA_TAGLESS
  // ── TAGLESS ──────────────────────────────────────────────────────────
  static constexpr uint32_t kTlLineShift = __builtin_ctz(kGmemLineSize);
  static constexpr uint64_t kTlLineMask = (uint64_t(1) << kTlLineBits) - 1;
  static constexpr uint64_t kTlLmemMask = (uint64_t(1) << VX_CFG_LMEM_LOG_SIZE) - 1;
  static constexpr uint32_t kTlIdxMask = (1u << kTlIdxBits) - 1;

  // A dense copy, as the address generator decides it from the set-up
  // parameters: row-major, and the global base, the row length, each
  // outer-dim step and the LMEM base are whole lines.
  bool tl_dense_copy(const Xfer &x) const {
    const auto &d = x.desc;
    const auto &req = x.req;
    if (desc_layout(d.meta) != DestLayout::RowMajor) {
      return false;
    }
    const uint32_t rank = desc_rank(d.meta);
    const uint32_t esz = __builtin_ctz(desc_elem_bytes(d.meta));
    auto tile = [&](uint32_t k) -> uint64_t { return (k == 0 || k < rank) ? d.tile_sizes[k] : 1; };
    auto stride = [&](uint32_t k) -> uint64_t { return (k + 1 < rank) ? d.strides[k] : 0; };
    uint64_t base = d.base_addr + (uint64_t(req.coords[0]) << esz);
    for (uint32_t k = 1; k < rank; ++k) {
      base += uint64_t(req.coords[k]) * stride(k - 1);
    }
    std::array<uint64_t, 4> delta = {stride(0), 0, 0, 0};
    for (uint32_t k = 1; k < 4; ++k) {
      if (rank >= k + 2) {
        delta[k] = stride(k) - (tile(k) - 1) * stride(k - 1);
      }
    }
    constexpr uint64_t m = kGmemLineSize - 1;
    bool al = ((base | (tile(0) << esz) | uint64_t(req.smem_addr)) & m) == 0;
    for (auto v : delta) {
      al = al && ((v & m) == 0);
    }
    return al;
  }

  // A dense line's LMEM byte address, rebuilt from its index as the
  // response path does: the context's base + the index (current wrap).
  uint64_t tl_line_dest(const Xfer &x, uint32_t idx) const {
    return (((x.tl_base + (idx & kTlIdxMask)) & kTlLineMask) << kTlLineShift);
  }

  // The tag a response carries: {context, line index or table entry}.
  static uint32_t tl_tag(uint32_t ctx, uint32_t pay) {
    return (ctx << kTlIdxBits) | pay;
  }

  // The out-of-bounds line one channel takes in a cycle with no response:
  // the oldest queued dense line, else the lowest table entry's.
  uint32_t tl_oob_slot(const Worker &w) const {
    if (!w.tl_oobq.empty()) {
      return w.tl_oobq.front();
    }
    uint32_t slot = UINT32_MAX;
    for (uint32_t i = 0; i < w.inflight.size(); ++i) {
      const auto &s = w.inflight[i];
      if (s.oob_pending && (slot == UINT32_MAX || s.tl_entry < w.inflight[slot].tl_entry)) {
        slot = i;
      }
    }
    return slot;
  }

  // A captured line: a queued dense line leaves the queue, and a dense
  // line's tag rebuilds its LMEM address.
  void tl_check(Worker &w, uint32_t slot, bool rsp) {
    const auto &s = w.inflight[slot];
    if (!rsp && !w.tl_oobq.empty() && w.tl_oobq.front() == slot) {
      w.tl_oobq.pop_front();
      w.tl_oobq_pop = cycle_;
    }
    const auto &cx = w.xfer.at(s.work.ctx);
    if (cx.dense) {
      VX_ASSERT((s.tl_tag >> kTlIdxBits) == s.work.ctx && this->tl_line_dest(cx, s.tl_tag) == (line_dest(s.work) & kTlLmemMask),
                "DXA tagless: a dense line's tag does not rebuild its LMEM address");
    }
  }

  // The first two free slots (UINT32_MAX: none).
  std::pair<uint32_t, uint32_t> free_slots(const Worker &w) const {
    uint32_t s0 = UINT32_MAX;
    for (uint32_t i = 0; i < w.inflight.size(); ++i) {
      if (!w.inflight[i].allocated && cycle_ >= w.inflight[i].free_cycle) {
        if (s0 != UINT32_MAX) {
          return {s0, i};
        }
        s0 = i;
      }
    }
    return {s0, UINT32_MAX};
  }

  // gmem_req, TAGLESS: whether the address generator's next line can take a
  // count (a dense line: the index wrap and the out-of-bounds queue allow it)
  // or a count and a table entry (any other line, *entry).
  bool tl_can_take(Worker &w, const LineWork &lw, uint32_t slot, uint32_t *entry) {
    const auto &x = w.xfer[w.agu_ctx];
    bool ok = (slot != UINT32_MAX);
    *entry = UINT32_MAX;
    if (x.dense) {
      // after an index wrap the context's lines drain (the count, a cycle after the release)
      if (w.tl_wrap && !(x.outstanding == 0 && cycle_ > x.tl_last_rel)) {
        ok = false;
      }
      const uint32_t occ = uint32_t(w.tl_oobq.size()) + ((w.tl_oobq_pop == cycle_) ? 1u : 0u);
      ok = ok && !(lw.oob && (occ >= kTlOobQ));
    } else {
      for (uint32_t e = 0; e < kTlTable; ++e) {
        if (!w.tl_busy[e] && cycle_ >= w.tl_free[e]) {
          *entry = e;
          break;
        }
      }
      ok = ok && (*entry != UINT32_MAX);
    }
    if (!ok && !lw.oob) {
      ++perf_stats_.noslot_stalls;
    }
    return ok;
  }

  // The address generator's next line takes slot (and entry); its tag.
  uint32_t tl_take(Worker &w, uint32_t slot, uint32_t entry) {
    const LineWork &lw = w.work_list[w.ag_idx];
    auto &x = w.xfer[w.agu_ctx];
    const uint32_t idx = w.ag_idx & kTlIdxMask;
    const uint32_t tag = tl_tag(w.agu_ctx, x.dense ? idx : entry);
    if (x.dense && w.tl_wrap) {
      x.tl_base = (x.tl_base + (uint64_t(1) << kTlIdxBits)) & kTlLineMask;
    }
    w.tl_wrap = x.dense && (idx == kTlIdxMask);
    this->alloc_slot(w, slot, lw, lw.oob);
    auto &s = w.inflight[slot];
    s.tl_tag = tag;
    s.tl_entry = entry;
    if (!x.dense) {
      w.tl_busy[entry] = true;
    } else if (lw.oob) {
      w.tl_oobq.push_back(slot); // asserts the queue's depth
    }
    return tag;
  }

  // gmem_req, TAGLESS, one channel: one line a cycle.
  bool tl_issue(Worker &w) {
    if (w.ag_idx >= w.work_list.size()) {
      return false;
    }
    const LineWork &lw = w.work_list[w.ag_idx];
    const uint32_t slot = this->free_slots(w).first;
    uint32_t entry;
    if (!this->tl_can_take(w, lw, slot, &entry)) {
      return false;
    }
    if (!lw.oob) {
      const auto &x = w.xfer[w.agu_ctx];
      MemReq mreq;
      mreq.addr = lw.gmem_cl_addr;
      mreq.tag = tl_tag(w.agu_ctx, x.dense ? (w.ag_idx & kTlIdxMask) : entry);
      mreq.hart_id = x.req.core->id();
      mreq.uuid = x.req.uuid;
      if (!simobject_->worker_req_out.at(lane_port(w.worker_id, 0)).try_send(mreq)) {
        return false;
      }
    }
    this->tl_take(w, slot, entry);
    return true;
  }
#endif

  // Two row-major lines of one unicast transfer write the two halves of one
  // LMEM row.
  static uint64_t line_dest(const LineWork &lw) {
    return lw.smem_word_addr + lw.smem_byte_offset;
  }
  // An aligned full 64-byte line (one LMEM row half).
  static bool full_line(const LineWork &lw) {
    return lw.valid_length == kGmemLineSize && lw.cl_byte_offset == 0 && (line_dest(lw) % kGmemLineSize) == 0;
  }
  // A line the wide drain writes straight from its line register.
  static bool fast_line(const Xfer &x, const LineWork &lw) {
    return !lw.scatter && !x.is_multicast && full_line(lw);
  }

  // The slot carries the line's read; the address generator steps on.
  void alloc_slot(Worker &w, uint32_t slot, const LineWork &lw, bool oob) {
    auto &s = w.inflight[slot];
    s.allocated = true;
    s.rsp_arrived = false;
    s.oob_pending = oob;
    s.deferred = false;
    s.rsp_data.reset();
    s.work = lw;
    w.issued_order.push_back(slot);
    ++w.ag_idx;
    auto &x = w.xfer[w.agu_ctx];
    ++x.outstanding;
    x.issue_done = (w.ag_idx == w.work_list.size());
  }

  // ── smem_wr: drain ready slots, build LMEM MemReqs ───────────────────
  void tick_worker_smem_wr(Worker& w) {
    if (kDirect) {
      this->drain_direct(w);
      return;
    }
    if (kXferCtxs > 1) {
      // A context whose lines are all issued and written is complete.
      for (uint32_t c = 0; c < kXferCtxs; ++c) {
        const auto &x = w.xfer[c];
        if (x.active && x.issue_done && x.outstanding == 0) {
          this->finish_xfer(w, c);
        }
      }
      if (w.state == WState::IDLE || w.issued_order.empty()) {
        return;
      }
    } else if (w.issued_order.empty()) {
      // Nothing in flight — if all addr_gen done, transfer is finished.
      if (w.ag_idx == w.work_list.size())
        this->finish_xfer(w, 0);
      return;
    }

    // Match the RTL's OoO direct-drain behavior: select any ready non-last
    // slot without waiting for older requests. Once selected, keep draining
    // the same slot because the multicast/scatter cursors are worker-local.
    // The last work item carries notify_done and must remain deferred until
    // it is the only outstanding slot. With two contexts the transfer's last
    // write is the one that leaves it with nothing outstanding, so any ready
    // line drains.
    uint32_t slot = w.drain_slot;
    if (slot == UINT32_MAX) {
      for (uint32_t i = 0; i < w.inflight.size(); ++i) {
        const auto& candidate = w.inflight[i];
        if (candidate.allocated && candidate.rsp_arrived && (kXferCtxs > 1 || !candidate.work.last) && cycle_ >= candidate.ready_cycle) {
          // with two line registers ready, the older one drains first
          if (kXferCtxs == 1) {
            slot = i;
            break;
          }
          if (slot == UINT32_MAX || candidate.capture_cycle < w.inflight[slot].capture_cycle) {
            slot = i;
          }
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
    this->emit_beat(w, slot);
  }

  // One drain beat of the slot's line (w.drain_slot = slot).
  void emit_beat(Worker &w, uint32_t slot) {
    auto &x = w.xfer.at(w.inflight[slot].work.ctx);

    // Determine destination core's LMEM port group: the issuer's, or with
    // XSM the current multicast receiver's (one beat writes one core).
    const uint32_t socket_local_cid = x.req.core->id() % kCoresPerSocket;
    const uint32_t dst_cid = this->mc_dst_cid(x, w.mc_cta_idx, socket_local_cid);
    const uint32_t dst_core_id = x.req.core->id() - socket_local_cid + dst_cid;

    // One drain beat per cycle covers one aligned LMEM row
    // (DxaCore::LMEM_ROW_SIZE bytes — the full banked row the RTL writes in
    // a single cycle). A row wider than the 64B mem_block byteen scope is
    // emitted as LMEM_PORTS_PER_CORE same-cycle block writes, one per row
    // half on its own LMEM DMA channel. A row narrower than a block
    // (small NT) bounds the per-beat gather instead.

    // A banked-row write is committed atomically, byte enables aside, so a row is
    // never half-written. The row spans LMEM_PORTS_PER_CORE channels that fill
    // independently, so gate the beat on the whole group being ready instead of
    // stranding the half already sent.
    for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
      if (simobject_->lmem_req_out.at(dst_cid * DxaCore::LMEM_PORTS_PER_CORE + p).full())
        return;
    }

    constexpr uint64_t kRowMask = ~uint64_t(DxaCore::LMEM_ROW_SIZE - 1);
    uint64_t beat_row = UINT64_MAX;
    // Multicast replays each beat to every receiver before the next beat, as
    // the RTL replays each drained word (VX_dxa_smem_wr replay_vec). Receivers
    // are whole rows apart, so every receiver's beat covers the same elements:
    // the element cursor rewinds to the beat start until the last receiver.
    const uint32_t beat_e0 = w.km_elem_idx;
    bool beat_sent = false;
    bool line_done = false;

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    // A swizzled row-major beat permutes the 16-byte chunks of its LMEM row,
    // so a span may land in either row half: the beat's spans are merged into
    // one byte-masked write per half, sent when the beat ends.
    constexpr uint32_t kHalves = DxaCore::LMEM_PORTS_PER_CORE;
    const uint32_t swz = desc_swizzle(x.desc.meta);
    std::array<std::shared_ptr<mem_block_t>, kHalves> swz_blk{};
    std::array<uint64_t, kHalves> swz_ben{};
    bool swz_notify = false;
    uint32_t swz_bar = 0;
    bool swz_beat = false;
#endif

    for (uint32_t emitted = 0; emitted < DxaCore::LMEM_PORTS_PER_CORE; ++emitted) {
      auto& s = w.inflight[slot];

      const LineWork& lw = s.work;
      const bool lw_last = this->line_last(w, lw);

      // One cache-line read fans out to its scattered writes, one element per
      // beat: the scatter destinations are not contiguous, so each element is
      // its own byte-masked write. Cursors: km_elem_idx advances one element
      // per beat; mc_cta_idx replays each beat to each multicast receiver.
      const uint32_t num_elems = lw.km_num_elems ? lw.km_num_elems : 1;
      const uint32_t e0        = w.km_elem_idx;
      const uint32_t wlen      = lw.valid_length;

      uint32_t cta_warp_idx = 0;
      uint64_t cta_off = 0;
      if (x.is_multicast) {
        cta_warp_idx = x.cta_indices.at(w.mc_cta_idx);
#if VX_CFG_DXA_MCAST_XSM
        // Receiver rank r is socket core (issuer core + r - q), at the
        // issuer's offset; the next receiver starts the next beat.
        if (this->mc_dst_cid(x, w.mc_cta_idx, socket_local_cid) != dst_cid) {
          break;
        }
#else
        // Receiver rank r lives in CTA slot (issuer slot + r - q).
        cta_off = uint64_t(int64_t(cta_warp_idx) - int64_t(x.req.mc_rank)) * x.smem_stride;
#endif
      }

      // Per-element SMEM byte destination. K-major: uniform lane stride from a
      // span base. Tiled (Flat/BlockMajor): permuted index from the WGMMA
      // B-buffer layout formula (idx = within-span dim-0 offset → N = base+idx).
      const bool tiled = desc_dest_tiled(x.desc.meta);
      const uint32_t t_eb = desc_elem_bytes(x.desc.meta);
      const uint32_t t_ratio  = tiled ? std::max<uint32_t>(1u, 4u / t_eb) : 1u;
      const uint32_t t_tcN = tiled ? desc_geo_tcn(x.desc) : 1u;
      const uint32_t t_bkK = tiled ? desc_geo_bkk(x.desc) : 1u;
      const uint32_t t_nsteps = tiled ? std::max<uint32_t>(1u, uint32_t(x.desc.tile_sizes[0]) / t_tcN) : 1u;
      auto dest_byte_of = [&](uint32_t idx) -> uint64_t {
        if (tiled) {
          uint32_t de = tiled_dest_elem(DestLayout(lw.dest_layout), lw.tile_k_row,
                                        lw.tile_n_base + idx, t_ratio, t_tcN, t_nsteps, t_bkK);
          return x.req.smem_addr + uint64_t(de) * t_eb + cta_off;
        }
        return lw.smem_word_addr + lw.smem_byte_offset
             + uint64_t(idx) * lw.km_lane_stride + cta_off;
      };

      // The block targeted this write = the block of scatter element e0.
      uint64_t base_byte0 = dest_byte_of(e0);
      uint64_t dword = base_byte0 & ~uint64_t(kLmemWordSize - 1);

      // Row constraint: every write of this beat stays in one aligned LMEM row.
      uint64_t row = base_byte0 & kRowMask;
      if (beat_row == UINT64_MAX) {
        beat_row = row;
      } else if (row != beat_row) {
        break; // next block lands in a different row — next cycle's beat
      }

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
      if (swz != 0 && !lw.scatter) {
        for (uint32_t b = 0; b < wlen; ++b) {
          uint64_t d = vortex::tensor::smem_swizzle(base_byte0 + b, swz);
          uint32_t h = (kHalves > 1) ? uint32_t((d / kLmemWordSize) & (kHalves - 1)) : 0u;
          uint32_t off = uint32_t(d & (kLmemWordSize - 1));
          if (!swz_blk[h]) {
            swz_blk[h] = make_mem_block();
          }
          swz_ben[h] |= uint64_t(1) << off;
          (*swz_blk[h])[off] = s.rsp_data ? (*s.rsp_data)[lw.cl_byte_offset + b]
                                          : uint8_t((lw.cfill >> ((b & 3) * 8)) & 0xff);
        }
        swz_beat = true;
        bool is_last_replay = !x.is_multicast || (w.mc_cta_idx + 1 == x.cta_indices.size());
        if (lw_last && (x.is_multicast || is_last_replay)) {
          swz_notify = true;
          swz_bar = x.req.bar_id + this->mc_bar_off(x, cta_warp_idx);
        }
        ++x.writes_emitted;
        // the span is the line's write; the replay or release follows the beat
        beat_sent = true;
        line_done = true;
        break;
      }
#endif

      // Route this row half to its own LMEM DMA channel.
      uint32_t half = (DxaCore::LMEM_PORTS_PER_CORE > 1)
          ? uint32_t((dword / kLmemWordSize) & (DxaCore::LMEM_PORTS_PER_CORE - 1))
          : 0u;
      auto &lmem_ch = simobject_->lmem_req_out.at(
          dst_cid * DxaCore::LMEM_PORTS_PER_CORE + half);
      if (lmem_ch.full()) {
        break; // backpressure
      }

      // Build LMEM MemReq with TLM payload.
      MemReq req;
      req.addr   = dword;
      req.op = MemOp::ST;
      req.tag = dst_core_id; // routing tag
      req.hart_id = dst_core_id;
      req.uuid = x.req.uuid;
      uint64_t byteen = 0;
      auto blk = make_mem_block();
      const uint32_t pat = lw.cfill;

      // A contiguous span is one write; a scatter span writes element e0.
      const bool     beat_scatter = lw.scatter;
      const uint32_t e_end = beat_scatter ? (e0 + 1) : num_elems;
      uint32_t ee = e0;
      for (; ee < e_end; ++ee) {
        uint64_t dest_byte = dest_byte_of(ee);
        if ((dest_byte & ~uint64_t(kLmemWordSize - 1)) != dword) break;
        if ((dest_byte & kRowMask) != row) {
          break;
        }
        uint32_t doff  = uint32_t(dest_byte - dword);
        uint64_t emask = (wlen >= 64) ? ~uint64_t(0) : ((uint64_t(1) << wlen) - 1ull);
        byteen |= emask << doff;
        if (s.rsp_data) {
          std::memcpy(blk->data() + doff,
                      s.rsp_data->data() + lw.cl_byte_offset + ee * wlen,
                      wlen);
        } else {
          for (uint32_t b = 0; b < wlen; ++b)
            (*blk)[doff + b] = uint8_t((pat >> ((b & 3) * 8)) & 0xff);
        }
      }
      req.byteen = byteen;
      req.data = blk;

      // notify_done on the LAST block write of the transfer — when the write
      // reached the last scatter element of the last work item, per receiver.
      bool is_last_elem   = (ee == num_elems);
      bool is_last_replay = !x.is_multicast || (w.mc_cta_idx + 1 == x.cta_indices.size());
      if (lw_last && is_last_elem && (x.is_multicast || is_last_replay)) {
        req.flags.dxa_notify_done   = 1;
        req.flags.dxa_notify_bar_id = x.req.bar_id + this->mc_bar_off(x, cta_warp_idx);
      }

      lmem_ch.send(req);
      beat_sent = true;
      if (req.flags.dxa_notify_done) {
        simobject_->bar_release_out.at(dst_cid).send(req.flags.dxa_notify_bar_id,
                                                     DxaCore::LMEM_WRITE_DELAY);
      }
      ++x.writes_emitted;
      // Count write transactions, not port requests: one per banked-row beat.
      // A beat spans LMEM_PORTS_PER_CORE ports of the same row, so only its
      // first emission is counted.
      if (0 == emitted) {
        ++perf_stats_.lmem_writes;
      }

      // Advance the scatter cursor to the next unwritten element; the beat
      // ends at the line's last element.
      if (!is_last_elem) {
        w.km_elem_idx = ee;
      } else {
        line_done = true;
        break;
      }
      if (beat_scatter) {
        break; // a scatter beat writes one element
      }
    } // per-tick row-beat emission loop

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    if (swz_beat) {
      int last_h = -1;
      for (uint32_t h = 0; h < kHalves; ++h) {
        if (swz_ben[h]) {
          last_h = int(h);
        }
      }
      for (uint32_t h = 0; h < kHalves; ++h) {
        if (!swz_ben[h]) {
          continue;
        }
        MemReq req;
        req.addr = beat_row + uint64_t(h) * kLmemWordSize;
        req.op = MemOp::ST;
        req.tag = dst_core_id;
        req.hart_id = dst_core_id;
        req.uuid = x.req.uuid;
        req.byteen = swz_ben[h];
        req.data = swz_blk[h];
        if (swz_notify && int(h) == last_h) {
          req.flags.dxa_notify_done = 1;
          req.flags.dxa_notify_bar_id = swz_bar;
        }
        simobject_->lmem_req_out.at(dst_cid * kHalves + h).send(req);
      }
      if (swz_notify) {
        simobject_->bar_release_out.at(dst_cid).send(swz_bar, DxaCore::LMEM_WRITE_DELAY);
      }
      ++perf_stats_.lmem_writes;
    }
#endif

    if (!beat_sent)
      return;

    // Next multicast receiver: replay the same beat. After the last receiver
    // (or for a unicast), move on; at the line's end release the slot.
    if (x.is_multicast && (w.mc_cta_idx + 1) < x.cta_indices.size()) {
      ++w.mc_cta_idx;
      w.km_elem_idx = beat_e0;
      return;
    }
    w.mc_cta_idx = 0;
    if (line_done) {
      w.km_elem_idx = 0;
      this->release_slot(w, w.drain_slot);
    }
  }

#if VX_CFG_DXA_TAGLESS
  // ── Two channels: row-per-channel issue, direct half-row writes ───────
  // The address generator hands the next row (a line and, when flagged, its
  // dense row mate) to the next channel's request buffer; each channel then
  // sends one line a cycle, a row's two lines back to back.
  void issue_direct(Worker &w) {
    if (w.ag_idx < w.work_list.size()) {
      const LineWork &lw = w.work_list[w.ag_idx];
      const auto &x = w.xfer[w.agu_ctx];
      const auto fs = this->free_slots(w);
      uint32_t entry;
      if (this->tl_can_take(w, lw, fs.first, &entry)) {
        // a pair needs two counts, its second index below the wrap and both
        // lines in bounds (an out-of-bounds line takes the queue's room check)
        const bool pair = x.dense && lw.mate_next && !lw.oob && (fs.second != UINT32_MAX) && ((w.ag_idx & kTlIdxMask) != kTlIdxMask) && (w.ag_idx + 1 < w.work_list.size()) && !w.work_list[w.ag_idx + 1].oob;
        auto &q = w.chq[w.next_ch];
        if (lw.oob || q.size() < kChRows) {
          Worker::ChRow row;
          const uint32_t n = pair ? 2 : 1;
          for (uint32_t k = 0; k < n; ++k) {
            const uint32_t slot = (k == 0) ? fs.first : fs.second;
            const bool oob = w.work_list[w.ag_idx].oob;
            this->tl_take(w, slot, entry);
            if (!oob) {
              row.slot[row.n++] = slot;
            }
          }
          if (row.n != 0) {
            q.push_back(row);
          }
          w.next_ch = (w.next_ch + 1) % kLanes;
        }
      }
    }
    for (uint32_t c = 0; c < kLanes; ++c) {
      auto &q = w.chq[c];
      if (q.empty()) {
        continue;
      }
      auto &row = q.front();
      const uint32_t slot = row.slot[row.sent];
      const auto &s = w.inflight[slot];
      MemReq mreq;
      mreq.addr = s.work.gmem_cl_addr;
      mreq.tag = s.tl_tag;
      mreq.hart_id = w.xfer.at(s.work.ctx).req.core->id();
      mreq.uuid = w.xfer.at(s.work.ctx).req.uuid;
      if (!simobject_->worker_req_out.at(lane_port(w.worker_id, c)).try_send(mreq)) {
        continue;
      }
      if (++row.sent == row.n) {
        q.pop_front();
      }
    }
  }

#endif

  // The LMEM bank half (banks 0-7 or 8-15 of the 16 x 8-byte row) a full
  // aligned line lands in. The 128-byte swizzle XORs the row's 16-byte chunk
  // index (address bits 6:4) with address bits 9:7, so the line's four chunks
  // (bit 6 fixed) stay in one half: bit 6 flips with bit 9, for all of them.
  uint32_t line_half(const Xfer &x, const LineWork &lw) const {
    uint64_t d = line_dest(lw);
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    const uint32_t swz = desc_swizzle(x.desc.meta);
    if (swz != 0) {
      d = vortex::tensor::smem_swizzle(d, swz);
    }
#else
    (void)x;
#endif
    return uint32_t((d / kLmemWordSize) & (DxaCore::LMEM_PORTS_PER_CORE - 1));
  }

  // Write a full aligned unicast line as one half-row write (bank half h).
  void write_half(Worker &w, uint32_t slot, uint32_t h) {
    auto &s = w.inflight[slot];
    const LineWork &lw = s.work;
    auto &x = w.xfer.at(lw.ctx);
    const uint32_t cid = x.req.core->id() % kCoresPerSocket;
    const uint32_t core_id = x.req.core->id();
    const bool last = this->line_last(w, lw);
    const uint64_t dest = line_dest(lw);
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    const uint32_t swz = desc_swizzle(x.desc.meta);
#endif
    auto blk = make_mem_block();
    uint64_t ben = 0;
    for (uint32_t b = 0; b < kGmemLineSize; ++b) {
      uint64_t d = dest + b;
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
      if (swz != 0) {
        d = vortex::tensor::smem_swizzle(d, swz);
      }
#endif
      VX_ASSERT(((d / kLmemWordSize) & (DxaCore::LMEM_PORTS_PER_CORE - 1)) == h && (d & ~uint64_t(DxaCore::LMEM_ROW_SIZE - 1)) == (dest & ~uint64_t(DxaCore::LMEM_ROW_SIZE - 1)),
                "DXA half-row write: a line's bytes leave its row half");
      const uint32_t off = uint32_t(d & (kLmemWordSize - 1));
      ben |= uint64_t(1) << off;
      (*blk)[off] = s.rsp_data ? (*s.rsp_data)[lw.cl_byte_offset + b] : uint8_t((lw.cfill >> ((b & 3) * 8)) & 0xff);
    }
    MemReq req;
    req.addr = (dest & ~uint64_t(DxaCore::LMEM_ROW_SIZE - 1)) + uint64_t(h) * kLmemWordSize;
    req.op = MemOp::ST;
    req.tag = core_id;
    req.hart_id = core_id;
    req.uuid = x.req.uuid;
    req.byteen = ben;
    req.data = blk;
    if (last) {
      req.flags.dxa_notify_done = 1;
      req.flags.dxa_notify_bar_id = x.req.bar_id;
    }
    simobject_->lmem_req_out.at(cid * DxaCore::LMEM_PORTS_PER_CORE + h).send(req);
    if (last) {
      simobject_->bar_release_out.at(cid).send(x.req.bar_id, DxaCore::LMEM_WRITE_DELAY);
    }
    ++x.writes_emitted;
    ++perf_stats_.lmem_writes;
    this->release_slot(w, slot);
  }

  // A ready line that is not a full aligned unicast line takes the generic
  // beat path, which holds the LMEM port while it drains. Else each channel's
  // oldest ready line is written straight to its bank half, the older line
  // first (channel 0 on a tie). The other waits a cycle when it needs the same
  // half (a half conflict), writes another core, or is the last line of
  // another context as the first is (one completion a cycle).
  void drain_direct(Worker &w) {
    for (uint32_t c = 0; c < kXferCtxs; ++c) {
      const auto &x = w.xfer[c];
      if (x.active && x.issue_done && x.outstanding == 0) {
        this->finish_xfer(w, c);
      }
    }
    if (w.state == WState::IDLE || w.issued_order.empty()) {
      return;
    }
    if (w.drain_slot != UINT32_MAX) {
      this->emit_beat(w, w.drain_slot);
      return;
    }
    std::array<uint32_t, kLanes> head;
    head.fill(UINT32_MAX);
    uint32_t gen = UINT32_MAX;
    for (uint32_t i = 0; i < w.inflight.size(); ++i) {
      const auto &c = w.inflight[i];
      if (!(c.allocated && c.rsp_arrived && cycle_ >= c.ready_cycle)) {
        continue;
      }
      uint32_t &hd = this->fast_line(w.xfer.at(c.work.ctx), c.work) ? head[c.lane] : gen;
      if (hd == UINT32_MAX || c.capture_cycle < w.inflight[hd].capture_cycle) {
        hd = i;
      }
    }
    if (gen != UINT32_MAX) {
      w.drain_slot = gen;
      this->emit_beat(w, gen);
      return;
    }
    if (head[1] != UINT32_MAX && (head[0] == UINT32_MAX || w.inflight[head[1]].capture_cycle < w.inflight[head[0]].capture_cycle)) {
      std::swap(head[0], head[1]);
    }
    if (head[0] == UINT32_MAX) {
      return;
    }
    // one row write a cycle: both halves of the first line's core
    const auto &s0 = w.inflight[head[0]];
    const auto &x0 = w.xfer.at(s0.work.ctx);
    const uint32_t cid = x0.req.core->id() % kCoresPerSocket;
    for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
      if (simobject_->lmem_req_out.at(cid * DxaCore::LMEM_PORTS_PER_CORE + p).full()) {
        return;
      }
    }
    const uint32_t h0 = this->line_half(x0, s0.work);
    bool pair = false;
    uint32_t h1 = 0;
    if (head[1] != UINT32_MAX) {
      const auto &s1 = w.inflight[head[1]];
      const auto &x1 = w.xfer.at(s1.work.ctx);
      h1 = this->line_half(x1, s1.work);
      if (h1 == h0) {
        ++perf_stats_.half_conflicts;
      } else if (x1.req.core->id() != x0.req.core->id()) {
      } else if (s1.work.ctx != s0.work.ctx && this->line_last(w, s0.work) && this->line_last(w, s1.work)) {
      } else {
        pair = true;
      }
    }
    const uint32_t second = head[1];
    this->write_half(w, head[0], h0);
    if (pair) {
      this->write_half(w, second, h1);
    }
  }

  // The socket core a multicast beat writes: the issuer's, or with XSM
  // receiver rank r's, the core (issuer core + r - q) of the issuer's socket.
  uint32_t mc_dst_cid(const Xfer &x, uint32_t mc_cta_idx, uint32_t issuer_cid) const {
#if VX_CFG_DXA_MCAST_XSM
    if (x.is_multicast) {
      int32_t cid = int32_t(issuer_cid) + int32_t(x.cta_indices.at(mc_cta_idx)) - int32_t(x.req.mc_rank);
      VX_ASSERT(cid >= 0 && cid < int32_t(kCoresPerSocket),
                "multicast rank " << x.cta_indices.at(mc_cta_idx) << " of issuer rank " << x.req.mc_rank
                                  << " on socket core " << issuer_cid << " is outside the socket");
      return uint32_t(cid);
    }
#else
    (void)x;
    (void)mc_cta_idx;
#endif
    return issuer_cid;
  }

  // The offset of a multicast receiver's barrier id from the issuer's: the
  // CTA slot of rank r, or with XSM the issuer's own id.
  uint32_t mc_bar_off(const Xfer &x, uint32_t cta_idx) const {
#if VX_CFG_DXA_MCAST_XSM
    (void)x;
    (void)cta_idx;
    return 0;
#else
    return x.is_multicast ? (cta_idx - x.req.mc_rank) : 0u;
#endif
  }

  // The context's transfer is complete: its last write is done.
  void finish_xfer(Worker &w, uint32_t c) {
    auto &x = w.xfer[c];
    uint64_t latency = cycle_ - x.issue_cycle;
    ++perf_stats_.transfers;
    perf_stats_.total_latency += latency;
    DT(3, simobject_->name() << "[" << w.worker_id << "." << c << "] complete: core="
                             << x.req.core->id() << ", bar=" << x.req.bar_id
                             << ", writes=" << x.writes_emitted << ", latency=" << latency);
    x.active = false;
    x.cta_indices.clear();
    x.writes_emitted = 0;
    for (const auto &o : w.xfer) {
      if (o.active) {
        return;
      }
    }
    w.state = WState::IDLE;
    w.work_list.clear();
    w.issued_order.clear();
    w.drain_slot = UINT32_MAX;
    w.ag_idx = 0;
    w.mc_cta_idx = 0;
    w.km_elem_idx = 0;
  }

  // ── Members ──────────────────────────────────────────────────────────
  DxaCore*    simobject_;
  std::array<Descriptor, VX_DCR_DXA_DESC_COUNT> descriptors_;
  std::deque<DxaReq>     queue_;
  std::vector<Worker>    workers_;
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
    , worker_req_out(this, VX_CFG_NUM_DXA_CORES * kLanes)
    , worker_rsp_in(this, VX_CFG_NUM_DXA_CORES * kLanes, 2)
    , lmem_req_out(this, kCoresPerSocket * LMEM_PORTS_PER_CORE)
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    , lmem_rsp_in(this, kCoresPerSocket * LMEM_PORTS_PER_CORE, 2)
#endif
    , bar_release_out(kCoresPerSocket, this) {
  __unused(socket);

  // Build the GMEM arbiter (VX_CFG_NUM_DXA_CORES workers → kDxaMemPorts L2-facing).
  // Tag layout used by workers: high bit packs worker_id, low bits the
  // per-worker inflight slot. We pass TAG_SEL_IDX so the arb can route
  // responses back to the right input.
  char sname[100];
  snprintf(sname, 100, "%s-gmem-arb", name);
  gmem_arb_ = MemArbiter::Create(sname, ArbiterType::RoundRobin, VX_CFG_NUM_DXA_CORES * kLanes, kDxaMemPorts);
  for (uint32_t i = 0; i < kDxaMemPorts; ++i) {
  #ifdef SIMX_SOCKET_UNIT_MMU
    // The unit MMU's lookup starts from a registered request: the DXA owns it.
    snprintf(sname, 100, "%s-gmem-out%d", name, i);
    auto out_reg = MemReqSlice::Create(sname, 1);
    gmem_arb_->ReqOut.at(i).bind(&out_reg->In);
    gmem_req_out.at(i) = &out_reg->Out;
    gmem_out_regs_.push_back(out_reg);
  #else
    gmem_req_out.at(i) = &gmem_arb_->ReqOut.at(i);
  #endif
    gmem_rsp_in.at(i) = &gmem_arb_->RspIn.at(i);
  }
  for (uint32_t w = 0; w < VX_CFG_NUM_DXA_CORES * kLanes; ++w) {
    worker_req_out.at(w).bind(&gmem_arb_->ReqIn.at(w));
    gmem_arb_->RspOut.at(w).bind(&worker_rsp_in.at(w));
  }

  impl_ = new Impl(this);
}

DxaCore::~DxaCore() {
  delete impl_;
}

void DxaCore::on_reset() { impl_->reset(); }
void DxaCore::on_tick()  { impl_->tick(); }
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
bool DxaCore::busy() const { return impl_->busy(); }
#endif

int DxaCore::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

const DxaCore::PerfStats& DxaCore::perf_stats() const {
  return impl_->perf_stats();
}
