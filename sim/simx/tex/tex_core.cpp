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

#include "tex_core.h"
#include "constants.h"
#include "debug.h"
#include "gfx_ff_model.h"
#include "socket.h"
#include "tex_desc.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

using namespace vortex;

namespace {

// TEX-core fan-in: the socket TexBus arb collapses its cores → 1.
constexpr uint32_t kNumTexCores = 1;

// tcache request ports, one per tcache bank: socket.cpp binds
// VX_CFG_TCACHE_NUM_BANKS of them (the tcache's core_req_in), so the TEX core
// must expose as many. A tap goes to the port of the bank its line maps to.
constexpr uint32_t kTcacheNumReqs = VX_CFG_TCACHE_NUM_BANKS;

// tcache cache-line size.
constexpr uint32_t kTcacheLineSize = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint64_t kTcacheLineMask = ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);

// The memory scheduler's entries: one per pass. A sample runs as
// one pass per level it reads (the pass replay: a mip-linear sample
// takes two), and a pair-buffer first op as many again for its B,A.
constexpr uint32_t kInflight = VX_CFG_TEX_MEM_QUEUE_SIZE;

// Descriptor-mode TEX: requests that name a descriptor resolve it through the
// descriptor cache (tex_desc.h) before they enter the core.
#ifdef VX_SIMX_TEX_DESC
constexpr bool kDescMode = true;
#else
constexpr bool kDescMode = false;
#endif
// The bytes a fill reads: the LAYOUT form's, as the RTL's.
constexpr uint32_t kDescFillBytes = GFX_TEX_DESC_LAYOUT_BYTES;
// Mip-linear pairs in flight (the pair ids), the compare references
// in flight (one slot per request the unit can hold), and the sampler's width:
// a pass holds its input for NUM_THREADS / kFilterLanes cycles.
constexpr uint32_t kTriPairs = VX_CFG_TEX_TRI_PAIRS;
constexpr uint32_t kRefSlots = VX_CFG_TEX_REQ_QUEUE_SIZE;
constexpr uint32_t kFilterLanes = (VX_CFG_TEX_FILTER_LANES < VX_CFG_NUM_THREADS)
                                      ? VX_CFG_TEX_FILTER_LANES
                                      : VX_CFG_NUM_THREADS;
constexpr uint32_t kFilterGroups = VX_CFG_NUM_THREADS / kFilterLanes;
static_assert((VX_CFG_NUM_THREADS % kFilterLanes) == 0, "invalid filter lanes");

// TEX format extension: a tap carries up to a 16-byte block (or 8-byte half
// texel) from the tcache, which the decoder at the tcache response turns into
// one 32-bit tap word. The decoder and the wide normalizer add pipeline stages
// on the samples that use them.
#ifdef VX_CFG_EXT_TEX_FMT_ENABLE
constexpr bool kExtFormats = true;
#else
constexpr bool kExtFormats = false;
#endif
constexpr uint32_t kTapWords = 4;
// The decode latency: with the extension every tap's response passes the
// decoder slot at the tcache port -- an input register and
// VX_CFG_TEX_DEC_STAGES decode registers -- whatever its format (a block
// decode and a plain texel decode alike); pipelined, it adds its latency once
// to a request.
#if defined(VX_CFG_TEX_DEC_STAGES)
constexpr uint32_t kDecodeLatency = 1 + VX_CFG_TEX_DEC_STAGES;
#else
constexpr uint32_t kDecodeLatency = 4;
#endif
// RTL: a wide request holds the sampler's input from the cycle
// its taps arrive until it leaves: one cycle to start, one per lane group
// through the wide filter's input register, its kWideLanes slots, its
// VX_CFG_TEX_WIDE_STAGES registers and the result register; the 8-bit path
// takes kNarrowSamplerLatency (its stage-A register, the compare stage, the
// lerps and the level stage). VX_DBG_TEX_FMT_WIDE_STAGES: SimX alone times the
// wide filter at that many registers instead (a model_parity known-bad control).
#if defined(VX_DBG_TEX_FMT_WIDE_STAGES)
constexpr uint32_t kWideFixedLatency = 3 + VX_DBG_TEX_FMT_WIDE_STAGES;
#elif defined(VX_CFG_TEX_WIDE_STAGES)
constexpr uint32_t kWideFixedLatency = 3 + VX_CFG_TEX_WIDE_STAGES;
#else
constexpr uint32_t kWideFixedLatency = 9;
#endif
constexpr uint32_t kNarrowSamplerLatency = 14;
// The FPGA cuts (VX_CFG_TEX_XCUTS, VX_tex_define.vh) and their cycles: 1 adds
// the BC6H product register to the decoder slot, the tcache request register
// (a cycle on each fill) and the tex_addr hold (a cycle after the last
// pass of a request whose group needs more than one); 2 the 8-bit path's
// stage after the compare; 8 the request register ahead of the layer multiply (a
// cycle on every request, same throughput; 32 makes it one entry deep, which
// the full-rate pipe buffer leaves as fast). 4 and 16 move no cycle.
constexpr bool kXcutAddrMem = (VX_CFG_TEX_XCUTS & 1) != 0;
constexpr bool kXcutSb = (VX_CFG_TEX_XCUTS & 2) != 0;
constexpr bool kXcutIn = (VX_CFG_TEX_XCUTS & 8) != 0;
// The wide filter's registers to the one after its step 3b, where a pair's
// second pass takes the held level words; the second pass
// starts at least kWideMinSep cycles after its pair's first.
#if defined(VX_DBG_TEX_FMT_WIDE_STAGES)
constexpr uint32_t kWideStages = VX_DBG_TEX_FMT_WIDE_STAGES;
#elif defined(VX_CFG_TEX_WIDE_STAGES)
constexpr uint32_t kWideStages = VX_CFG_TEX_WIDE_STAGES;
#else
constexpr uint32_t kWideStages = 7;
#endif
constexpr uint32_t kWideCuts = (kWideStages == 5) ? 0x055 : (kWideStages == 6) ? 0x057
                                                        : (kWideStages == 7)   ? 0x077
                                                        : (kWideStages == 8)   ? 0x0f7
                                                        : (kWideStages == 9)   ? 0x0ff
                                                                               : 0x1ff;
constexpr uint32_t kWideL3 = ((kWideCuts >> 0) & 1) + ((kWideCuts >> 8) & 1) + ((kWideCuts >> 1) & 1) + ((kWideCuts >> 2) & 1) + ((kWideCuts >> 3) & 1) + ((kWideCuts >> 4) & 1);
constexpr uint32_t kWideMinSep = kWideStages - kWideL3 + 2;
// The wide (half-float) filter is not replicated per lane: one shared unit of
// kWideLanes lane slots serves every request in turn, one lane per slot per
// cycle (both channels of the op).
constexpr uint32_t kWideLanes = (VX_CFG_NUM_SFU_LANES / 8) ? (VX_CFG_NUM_SFU_LANES / 8) : 1;
// The pair buffer (default off;
// VX_DBG_TEX_FMT_PAIRBUF=0/1 forces it): the filtered-B,A form. A four-channel
// wide sample's first op (no lane's PAIR bit set) runs its passes once more
// with every lane's PAIR bit set (the B,A passes: the same taps again, the
// decoder returning the other channel pair), and the op takes one of
// kPairEntries entries (round robin) for its stage, lane mask and operands,
// which gets its lanes' B,A once its B,A passes leave the sampler. A PAIR op
// (every active lane's PAIR bit set) whose operands match a finished entry is answered from it with no fetch, decode or filter; one that
// matches an entry still in flight holds the unit's input until it finishes;
// otherwise it runs as usual. Any DCR write empties the entries. The model
// computes the kept value when the B,A passes finish.
#if defined(VX_DBG_TEX_FMT_PAIRBUF)
constexpr bool kPairBuffer = (VX_DBG_TEX_FMT_PAIRBUF != 0);
#elif defined(VX_CFG_TEX_PAIR_BUF)
constexpr bool kPairBuffer = (VX_CFG_TEX_PAIR_BUF != 0);
#else
constexpr bool kPairBuffer = false;
#endif
// VX_DBG_TEX_PAIR_ENTRIES: SimX alone keeps this many entries, not the RTL's
// TEX_PAIR_ENTRIES -- the model_parity known-bad control of the pair buffer at
// 64 threads, where turning the buffer off moves nothing (its B,A passes only
// move from the PAIR op to the first op while every PAIR op hits).
#if defined(VX_DBG_TEX_PAIR_ENTRIES)
constexpr uint32_t kPairEntries = VX_DBG_TEX_PAIR_ENTRIES;
#elif defined(VX_CFG_TEX_PAIR_ENTRIES)
constexpr uint32_t kPairEntries = VX_CFG_TEX_PAIR_ENTRIES;
#else
constexpr uint32_t kPairEntries = 4;
#endif
// TEX_LOFF_GROUP (tex_share): lanes sharing one canonical
// layer-offset product. A group whose active lanes span several (layer, level)
// pairs -- lanes of layer 0 all count as one, their offset is 0 at any level --
// holds the address stage one extra cycle per further pair (the groups iterate
// in parallel), and nothing enters the stage behind it meanwhile. The level is
// the pass's.
#if defined(VX_CFG_EXT_TEX_FMT_ENABLE)
constexpr uint32_t kLoffGroup = (VX_CFG_TEX_LOFF_GROUP > VX_CFG_NUM_THREADS) ? VX_CFG_NUM_THREADS
                                                                             : VX_CFG_TEX_LOFF_GROUP;
#else
constexpr uint32_t kLoffGroup = 1;
#endif
// Model-level known-bad controls (VX_DBG_TEX_FMT_BAD=<n>), each a decoder or
// filter defect tests/vulkan/tex_fmt must catch: 1 filters sRGB before
// linearising it (this file); 2 drops the BC7 p-bit and 3 corrupts one
// two-subset partition-table entry (gfx_tex_bc.h); 4 truncates the wide level
// blend instead of rounding it (gfx_frag_tex.h); 5 ignores ALIGN_Y in the
// canonical layer offset (gfx_ff_model.cpp); 6 decodes a block tap's
// neighbour texel (sub ^ 1, here and in the device); 7 decodes a narrow
// uncompressed texel with red and blue swapped (here and in the device).
#ifndef VX_DBG_TEX_FMT_BAD
#define VX_DBG_TEX_FMT_BAD 0
#endif

} // namespace

// ════════════════════════════════════════════════════════════════════
// TexCore::Impl
// ════════════════════════════════════════════════════════════════════
//
// Reverse-pipeline tick order. An accepted TexReq is a sample; the front (the
// pipe register's pass replay) issues its passes one a cycle, each into a
// memory-scheduler entry (a slot), where it flows through:
//
//   tex_addr  (the pass's level: per-lane texel addresses + filter params)
//      └→ tex_mem   (the scheduler's word walk, gather rsps)
//           └→ sampler (in order, kFilterGroups cycles a pass; a pair's
//                       second pass blends with the first)
//
// The sample's response leaves when its last colour pass leaves the sampler;
// its values are computed then, from the taps all its passes fetched.

class TexCore::Impl {
public:
  enum class State : uint8_t { ADDR,
                               MEM,
                               SAMP };

  // Taps a lane can hold: two mip levels of a bilinear sample (one per pass).
  static constexpr uint32_t kMaxTaps = 8;

  // Per-lane sample state.
  struct LaneState {
    bool                       active   = false;
    std::array<TexelRequest, 2> trq;            // one per sampled level
    std::array<uint32_t, kMaxTaps> texels = {}; // raw 32b words from cache (the tap word)
    // The tap's fetched bytes, up to a 16-byte block (TEX format extension):
    // the decoder at the tcache response reads them into `texels`.
    std::array<std::array<uint32_t, kTapWords>, kMaxTaps> raw = {};
    uint32_t                   levels   = 1;    // 1, or 2 when mip-linear
    // Corners (level * 4 + tap) the sample reads. A point sample reads tap 0;
    // a tap whose blend weight is zero, or the upper level when the level weight
    // is, is not fetched: it cannot change the result.
    uint32_t need_mask = 0;
    uint32_t                   lod_frac = 0;    // weight between the two levels
    // The reduction mode the request was issued under, as the unit carries it
    // with the request rather than reading the DCR when the texels return.
    uint32_t reduction = 0;
    // vx_tex_cmp: compare each tap against `ref` with `compare_func`.
    bool cmp = false;
    uint32_t ref = 0;
    uint32_t compare_func = 0;
    bool gather = false; // textureGather: four taps' channel
    uint32_t gather_comp = 0;
    uint32_t pair = 0;                          // wide format: channel pair (VX_TEX_ARG_PAIR)
    uint32_t                   filtered = 0;    // result after apply_filter
  };

  // One accepted request.
  struct Sample {
    bool in_use = false;
    TexReq                                     req;
    std::array<LaneState, VX_CFG_NUM_THREADS> lanes = {};
    std::array<bool, kMaxTaps>                 dups   = {}; // per-tap warp-uniform address
    uint32_t fmt_class = 0;                                 // gfx_tex::TEX_FMT_CLASS_*
    // stage state the address stage reads after the request entered (it rides
    // with the request: a descriptor slot may be refilled meanwhile)
    bool canonical = false;
    bool stage_mip_linear = false;
    uint64_t issue_cycle = 0;
    bool tri = false;     // an active lane blends levels
    bool ba = false;      // a pair-buffer first op
    uint32_t rg_left = 0; // colour passes not yet filtered
    uint32_t ba_left = 0; // B,A passes not yet filtered
    uint64_t rsp_at = 0;  // its response's cycle, once known
    bool rsp_ready = false;
    bool rsp_sent = false;
    // the pairs' first passes to reach the sampler (colour, B,A)
    std::array<bool, 2> pair_first = {};
    std::array<uint64_t, 2> wide_first_start = {}; // a pair's first wide pass
    // Pair buffer: the entry this first op fills and its generation, or -1.
    int32_t pb_entry = -1;
    uint32_t pb_gen = 0;
  };

  // One pass in the memory scheduler (its queue entry).
  struct Slot {
    bool in_use = false;
    State state = State::ADDR;
    uint32_t sample = 0;
    uint32_t lv = 0; // the pass's level
    bool ba = false; // a B,A pass
    uint64_t                                   issue_cycle  = 0;
    uint32_t pending_lines = 0;                          // outstanding MemReqs
    std::array<uint8_t, VX_CFG_NUM_THREADS> filled = {}; // per lane, its 4 corners
    uint64_t free_at = 0;                                // leaves the scheduler (SAMP)
    // TEX_LOFF_GROUP: the address stage's extra passes left, once computed
    bool addr_started = false;
    uint32_t addr_wait = 0;
  };

  explicit Impl(TexCore *simobject)
      : simobject_(simobject)
      , slots_(kInflight)
      , samples_(2 * kInflight + 4)
      , cycle_(0) {
    sampler_dcrs_.set_ext_formats(kExtFormats);
#ifdef VX_CFG_TEX_FMT_BPTC_ENABLE
    sampler_dcrs_.set_bptc(true);
#else
    sampler_dcrs_.set_bptc(false);
#endif
  }

  void reset() {
    cycle_ = 0;
    // perf_stats_ survives: the MPM counters run from device reset.
    for (auto& s : slots_) {
      s.in_use = false;
      s.pending_lines = 0;
    }
    for (auto &m : samples_) {
      m.in_use = false;
    }
    pending_mem_.clear();
    next_mem_tag_ = 0;
    issue_q_.clear();
    issue_cur_ = -1;
    sampler_free_ = 0;
    wide_slot_free_ = {};
    wide_alloc_ = 0;
    addr_free_ = 0;
    front_.clear();
    pairs_used_ = 0;
    refs_used_ = 0;
    pair_release_.clear();
    rsp_order_.clear();
    for (auto &e : pb_) {
      e.valid = false;
    }
    pb_ptr_ = 0;
    pb_bypass_.clear();
    if (kDescMode) {
      // SIMX_TEXDESC_STATS: the cumulative descriptor-cache counters at every
      // launch boundary that saw descriptor requests (a run killed mid-way
      // never reaches the teardown print).
      static const bool stats = std::getenv("SIMX_TEXDESC_STATS") != nullptr;
      const auto &d = desc_.stats();
      if (stats && d.lookups != stats_printed_) {
        stats_printed_ = d.lookups;
        std::fprintf(stderr, "texdesc-stats: %s %s\n", simobject_->name().c_str(),
                     this->desc_stats_str().c_str());
      }
    }
    // Descriptor slots: a device reset and the tcache flush (desc_flush) empty
    // them, the RTL's rule; a launch reset keeps them, as it keeps the tcache's
    // lines.
    if (SimPlatform::instance().launch_resetting()) {
      desc_.launch_reset();
    } else {
      desc_.reset();
    }
    d_state_ = DState::IDLE;
    d_fin_at_ = 0;
    d_slot_ = -1;
    d_refilled_ = false;
    fill_port_cycle_ = ~uint64_t(0);
  }

  int dcr_write(uint32_t addr, uint32_t value) {
    for (auto &e : pb_) {
      e.valid = false; // the texture state changed
    }
    sampler_dcrs_.write(addr, value);
    sampler_.configure(sampler_dcrs_);
    return 0;
  }

  const TexCore::PerfStats& perf_stats() const { return perf_stats_; }

  void tick() {
    ++cycle_;
    sent_this_cycle_ = false;

    // pair ids freed by second passes that have passed the level stage
    while (!pair_release_.empty() && pair_release_.front() <= cycle_) {
      pair_release_.pop_front();
      --pairs_used_;
    }

    // 1) Drain memory responses → fill per-lane corner buffers.
    drain_mem_rsp();

    // 2) Per-slot state advance, oldest pass first, as the in-order memory
    //    scheduler drains them. A fixed slot-index priority lets the low slots
    //    take the tcache port every cycle under a sustained request stream and
    //    starves the high ones.
    //    VX_DBG_TEX_FIXED_SLOT_ORDER restores the index order (a known-bad
    //    timing control, and the before/after parity comparison).
    std::array<uint32_t, kInflight> order;
    for (uint32_t i = 0; i < kInflight; ++i) {
      order[i] = i;
    }
#ifndef VX_DBG_TEX_FIXED_SLOT_ORDER
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      return slots_[a].issue_cycle < slots_[b].issue_cycle;
    });
#endif
    for (uint32_t i : order) {
      auto &s = slots_[i];
      if (!s.in_use) continue;
      switch (s.state) {
      case State::ADDR: advance_addr(s); break;
      case State::MEM:  advance_mem(s);  break;
      case State::SAMP:
        advance_samp(s);
        break;
      }
    }

    // 3) Responses, in the order the sampler finished them, then the pair
    //    buffer's bypass behind the sampler's.
    this->send_responses();
    if (kPairBuffer) {
      this->send_bypass();
    }

    // 4) The front: a pass of the held request, or the next request.
    this->front_tick();

    // a descriptor fill's word read, then the memory scheduler's word walk
    // (one word position a cycle)
    this->desc_issue_tick();
    this->issue_tick();

    // perf: stall when any pass is waiting on cache rsp this cycle
    bool stalled = false;
    for (auto& s : slots_) {
      if (s.in_use && s.state == State::MEM && s.pending_lines > 0) {
        stalled = true;
        break;
      }
    }
    if (stalled) ++perf_stats_.stall_cycles;

    // perf: outstanding-read latency accumulates per inflight cache req
    perf_stats_.mem_latency += pending_mem_.size();
  }

private:
  struct PassSpec {
    uint32_t lv;
    bool ba;
  };

  // ── The front: the pipe register and pass replay ─────────────
  // One pass a cycle into a free scheduler entry: the held request's next
  // pass, or else a new request's first. A request's passes: level 0, then
  // under mip-linear level 1, then for a pair-buffer first op the same as B,A
  // passes. A level-0 pass of a mip-linear sample takes a pair id.
  void front_tick() {
    if (!front_.empty()) {
      this->emit_pass();
      // the D stage compares and fills behind a busy front; nothing enters
      if (kDescMode) {
        for (auto &ch : simobject_->tex_req_in) {
          this->desc_stage(ch, false);
        }
      }
      return;
    }
    this->drain_req_in();
  }

  bool emit_pass() {
    const PassSpec ps = front_passes_.front();
    Sample &m = samples_[front_.front()];
    const bool alloc = m.tri && ps.lv == 0;
    if (alloc && pairs_used_ >= kTriPairs) {
      return false;
    }
    uint32_t free_slot = UINT32_MAX;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
      if (!slots_[i].in_use) {
        free_slot = i;
        break;
      }
    }
    if (free_slot == UINT32_MAX) {
      return false; // no scheduler entry
    }
    if (alloc) {
      ++pairs_used_;
    }
    auto &s = slots_[free_slot];
    s.in_use = true;
    s.state = State::ADDR;
    s.sample = front_.front();
    s.lv = ps.lv;
    s.ba = ps.ba;
    s.issue_cycle = cycle_;
    s.pending_lines = 0;
    s.filled = {};
    s.addr_started = false;
    s.addr_wait = 0;
    front_passes_.pop_front();
    if (front_passes_.empty()) {
      front_.pop_front();
    }
    return true;
  }

  // ── Stage: tex_arb — a request into the front ──────────────────────────
  void drain_req_in() {
    for (auto& ch : simobject_->tex_req_in) {
      if (kDescMode) {
        this->desc_stage(ch, true);
        return;
      }
      if (ch.empty()) continue;
      if (this->accept(ch.peek())) {
        ch.pop();
      }
      return;
    }
  }

  // A request enters the front: the pair buffer answers a PAIR op whose first
  // op it holds, else the request takes a sample entry and its first pass
  // enters this cycle when a scheduler entry is free. False when it must wait
  // (the bypass register busy, its first op still in flight, every reference
  // slot or sample entry taken). A descriptor-mode request names its resolved
  // slot as its stage; the stage state is read here and rides with the request
  // from then on.
  bool accept(const TexReq &r) {
    int32_t pb_entry = -1;
    if (kPairBuffer && kExtFormats) {
      const uint32_t kind = pair_kind(r);
      if (kind == 2) { // a PAIR op
        bool wait = false;
        int32_t hit = -1;
        for (uint32_t e = 0; e < kPairEntries; ++e) {
          if (pb_[e].valid && pb_match(pb_[e], r)) {
            if (pb_[e].done) {
              hit = (int32_t)e;
              break;
            }
            wait = true;
          }
        }
        if (hit >= 0) {
          if (!pb_bypass_.empty()) {
            return false; // the one bypass register is busy
          }
          PairBypass b;
          b.req = r;
          b.ready = cycle_ + 1;
          b.texels = pb_[hit].ba;
          pb_bypass_.push_back(b);
          ++perf_pair_hits_;
          if (r.stage >= VX_TEX_STAGE_COUNT) {
            ++desc_.stats().pair_hits;
          }
          return true;
        }
        if (wait) {
          return false; // its first op is still in flight: hold the input
        }
      } else if (kind == 1) {
        pb_entry = (int32_t)pb_ptr_; // taken when the op enters
      }
    }
    if (r.cmp && refs_used_ >= kRefSlots) {
      return false; // every reference slot taken
    }
    uint32_t mi = UINT32_MAX;
    for (uint32_t i = 0; i < samples_.size(); ++i) {
      if (!samples_[i].in_use) {
        mi = i;
        break;
      }
    }
    if (mi == UINT32_MAX) {
      return false;
    }
    Sample &m = samples_[mi];
    m.in_use = true;
    m.req = r;
    m.issue_cycle = cycle_;
    m.pb_entry = pb_entry;
    m.rsp_ready = false;
    m.rsp_sent = false;
    m.rsp_at = 0;
    m.pair_first = {};
    if (pb_entry >= 0) {
      auto &e = pb_[pb_entry];
      e.valid = true;
      e.done = false;
      e.gen += 1;
      e.req = m.req;
      m.pb_gen = e.gen;
      pb_ptr_ = (pb_ptr_ + 1) % kPairEntries;
    }
    if (m.req.cmp) {
      ++refs_used_;
    }
    this->address_sample(m);
    m.ba = (pb_entry >= 0);
    const uint32_t nlv = m.tri ? 2u : 1u;
    m.rg_left = nlv;
    m.ba_left = m.ba ? nlv : 0u;
    front_.push_back(mi);
    front_passes_.clear();
    for (uint32_t b = 0; b < (m.ba ? 2u : 1u); ++b) {
      for (uint32_t k = 0; k < nlv; ++k) {
        front_passes_.push_back(PassSpec{k, b != 0});
      }
    }
    DT(4, simobject_->name() << " accept: uuid=" << m.req.uuid
                             << ", stage=" << m.req.stage << ", sample=" << mi);
    // its first pass enters this cycle when a scheduler entry is free
    this->emit_pass();
    return true;
  }

  // ── Stage: tex_desc — the descriptor cache's D stage (tex_desc.h) ─────
  // In order, at the head of the TEX input: a DCR-stage request enters as
  // before. A descriptor-mode head takes one cycle of tag compare; a hit
  // registers its slot (and reads the slot RAM), and the head enters the front
  // the cycle after, naming the slot as its stage; the next head compares once
  // it has left. A miss holds the head, and everything behind it, while its
  // fill runs; after the fill's finalize cycle the head compares again and
  // hits. `can_enter`: the front is free this cycle (its pipe
  // register).
  template <typename Ch>
  void desc_stage(Ch &ch, bool can_enter) {
    auto &st = desc_.stats();
    switch (d_state_) {
    case DState::IDLE: {
      if (ch.empty()) {
        return;
      }
      const TexReq &r = ch.peek();
      if (!r.desc) { // a DCR-stage request
        if (can_enter && this->accept(r)) {
          ch.pop();
        }
        return;
      }
#ifdef VX_DBG_TEX_DESC_LATE_LATCH
      const uint32_t h = (uint32_t)*r.late_handle;
#else
      const uint32_t h = (uint32_t)r.handle;
#endif
      const int i = desc_.lookup(h);
      // a head's lookup counts once (its compare after a fill is not another)
      const bool first = !d_refilled_;
      d_refilled_ = false;
      if (first) {
        ++st.lookups;
      }
      if (i >= 0) {
        auto &e = desc_.entry(i);
        e.last_use = desc_.touch();
        if (first) {
          ++st.hits;
        }
        // every request resolves exactly once (a missed one after its fill)
        const uint64_t lanes = (uint64_t)__builtin_popcountll(r.tmask_bits);
        if (e.layout_form) {
          st.lanes_layout += lanes;
          ++st.reqs_layout;
        } else {
          st.lanes_explicit += lanes;
          ++st.reqs_explicit;
        }
        if (can_enter) {
          ++st.cmp_free_cycles; // the front was free during the compare
        }
        d_slot_ = i;
        d_state_ = DState::RESOLVED;
        return;
      }
      ++st.misses;
      desc_.start_fill(desc_.victim(), h, kDescFillBytes, cycle_);
      d_state_ = DState::FILL;
      ++st.block_cycles;
      return;
    }
    case DState::RESOLVED: {
      if (!can_enter) {
        return;
      }
      TexReq r = ch.peek();
      r.stage = VX_TEX_STAGE_COUNT + (uint32_t)d_slot_;
      if (!this->accept(r)) {
        return;
      }
      ch.pop();
      // known-bad control 3: the resolved slot outlives its request, so the
      // next descriptor-mode head skips its compare and samples that slot
      if (VX_DBG_TEX_DESC_BAD != 3 || ch.empty() || !ch.peek().desc) {
        d_state_ = DState::IDLE;
      }
      return;
    }
    case DState::FILL:
    case DState::FIN:
      this->desc_fill_step();
      return;
    }
  }

  // The fill's progress (the D stage holds the input meanwhile): the cycle
  // after its last word is written, finalize the slot (decode the staged words
  // and write the slot RAM); the head compares again the cycle after.
  void desc_fill_step() {
    auto &st = desc_.stats();
    ++st.block_cycles;
    if (d_state_ == DState::FILL) {
      if (!desc_.fill_written()) {
        return;
      }
      d_fin_at_ = desc_.fill().done_at + 1;
      d_state_ = DState::FIN;
    }
    if (cycle_ < d_fin_at_) {
      return;
    }
    gfx_tex_desc_state_t d;
    const int v = desc_.finalize(&d);
    this->load_desc_slot((uint32_t)v, d);
    for (auto &e : pb_) {
      e.valid = false; // a slot's texture state changed
    }
    d_state_ = DState::IDLE;
    d_refilled_ = true;
  }

  // The fill's word reads: one a cycle, on the request port of the word's
  // tcache bank, ahead of the memory scheduler's word walk (issue_tick), which
  // loses that port for the cycle.
  void desc_issue_tick() {
    if (!kDescMode) {
      return;
    }
    auto &f = desc_.fill();
    // the fill's requests are a registered output of the compare: the first
    // word goes the cycle after the miss
    if (!f.active || f.start_cycle == cycle_) {
      return;
    }
#ifdef VX_DBG_TEX_DESC_FILL_REPEAT
    // known-bad timing control (SimX only): every fill word holds the port
    // VX_DBG_TEX_DESC_FILL_REPEAT cycles, as if issued that many times
    if (f.hold) {
      --f.hold;
      fill_port_cycle_ = cycle_;
      fill_port_ = 0;
      return;
    }
#endif
    if (f.issued >= f.words) {
      return;
    }
    const uint64_t addr = desc_.word_addr(f.issued) & kTcacheLineMask;
    const uint32_t port = (uint32_t)((addr / kTcacheLineSize) % kTcacheNumReqs);
    auto &req_ch = simobject_->tcache_req_out.at(port);
    if (req_ch.full()) {
      return;
    }
#ifdef VX_DBG_TEX_PORT_HALF
    if (cycle_ < port_next_) {
      return;
    }
    port_next_ = cycle_ + 2;
#endif
    MemReq mreq;
    mreq.addr = addr;
    mreq.op = MemOp::LD;
    mreq.tag = next_mem_tag_++;
    mreq.hart_id = 0;
    mreq.uuid = 0;
    desc_.track(mreq.tag, f.issued);
    req_ch.send(mreq);
    ++f.issued;
#ifdef VX_DBG_TEX_DESC_FILL_REPEAT
    f.hold = VX_DBG_TEX_DESC_FILL_REPEAT - 1;
#endif
    ++desc_.stats().fill_words;
    fill_port_cycle_ = cycle_;
    fill_port_ = port;
  }

  // ── Addressing: per-lane TexelRequest for both levels ──────────────────
  // Under mip-linear the lod operand is fixed-point: an integer level with a
  // blend weight in its low bits. Both bracketing levels are addressed here
  // (each pass fetches its own), and the sample completes when all its passes
  // are filtered. A lane may carry its own tap and mip mode, and its array
  // layer, in the operand's upper fields.
  void address_sample(Sample &s) {
    const bool stage_mip_linear = sampler_.mip_linear(s.req.stage);
    // Extended formats decode at the tcache response (narrow: to A8R8G8B8 for
    // the 8-bit lerps; wide: to the op's two halves for the wide filter). The
    // depth formats keep the compare path.
    s.fmt_class = kExtFormats ? gfx_tex::TexFmtClass(sampler_.format(s.req.stage))
                              : (uint32_t)gfx_tex::TEX_FMT_CLASS_NONE;
    s.canonical = (sampler_dcrs_.read(s.req.stage, VX_DCR_TEX_LAYOUT) & VX_TEX_LAYOUT_CANONICAL) != 0;
    s.stage_mip_linear = stage_mip_linear;
    s.tri = false;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      LaneState& l = s.lanes[t];
      if (!(s.req.tmask_bits & (uint64_t(1) << t))) {
        l.active = false;
        continue;
      }
      l.active = true;
      const uint32_t arg = s.req.lod[t];
      // A gather reads the bilinear footprint of one level, whatever the filter,
      // and a compare one level too (the shader blends two for MIP_LINEAR).
      l.gather = (arg >> VX_TEX_ARG_GATHER) & 1u;
      l.gather_comp = (arg >> VX_TEX_ARG_GATHER_COMP) & 3u;
      l.pair = (arg >> VX_TEX_ARG_PAIR) & 1u;
      const bool lane_filter = (arg >> VX_TEX_ARG_LANE_FILTER) & 1u;
      const bool mip_linear = !l.gather && !s.req.cmp && (lane_filter ? ((arg >> VX_TEX_ARG_MIP_LINEAR) & 1u) : stage_mip_linear);
      const uint32_t tap_filter = l.gather      ? (uint32_t)VX_TEX_FILTER_BILINEAR
                                  : lane_filter ? ((arg >> VX_TEX_ARG_BILINEAR) & 1u)
                                                : ~0u;
      const uint32_t layer = (arg >> VX_TEX_ARG_LAYER_SHIFT) & ((1u << VX_TEX_ARG_LAYER_BITS) - 1u);
      uint32_t li = arg & (uint32_t)VX_TEX_LOD_MAX;
      if (mip_linear) {
        li = (arg >> VX_TEX_LOD_FRAC_BITS) & (uint32_t)VX_TEX_LOD_MAX;
        l.lod_frac = arg & ((1u << VX_TEX_LOD_FRAC_BITS) - 1u);
      } else {
        l.lod_frac = 0;
      }
      s.tri = s.tri || (l.lod_frac != 0);
      // At the top of the chain there is no level above, so the second set
      // selects the same level; the weight then blends a value with itself.
      const uint32_t lj = (li < (uint32_t)VX_TEX_LOD_MAX) ? li + 1u : li;
      l.trq[0] = sampler_.compute_request(s.req.stage, s.req.u[t], s.req.v[t], li, layer,
                                          tap_filter);
      l.trq[1] = mip_linear
                     ? sampler_.compute_request(s.req.stage, s.req.u[t], s.req.v[t], lj, layer,
                                                tap_filter)
                     : l.trq[0];
      l.levels   = mip_linear ? 2u : 1u;
      l.reduction = sampler_.reduction(s.req.stage);
      l.cmp = s.req.cmp;
      l.ref = s.req.ref[t];
      l.compare_func = sampler_.compare_func(s.req.stage);
      l.need_mask = l.gather ? 0xfu : 0u;
      for (uint32_t k = 0; !l.gather && k < l.levels; ++k) {
        if (k == 1 && l.lod_frac == 0) {
          continue;
        }
        const TexelRequest &r = l.trq[k];
        if (r.filter != VX_TEX_FILTER_BILINEAR) {
          l.need_mask |= 1u << (k * 4);
          continue;
        }
        for (uint32_t j = 0; j < 4; ++j) {
          if (((j & 1u) && r.alpha == 0) || ((j & 2u) && r.beta == 0)) {
            continue;
          }
          l.need_mask |= 1u << (k * 4 + j);
        }
      }
      l.filtered = 0;
    }
    this->compute_dups(s);
  }

  // ── Stage: tex_addr — the pass enters the scheduler ────────────────────
  void advance_addr(Slot &s) {
    if (kXcutIn && cycle_ <= samples_[s.sample].issue_cycle) {
      return; // the request register ahead of the layer multiply
    }
    if (kLoffGroup > 1) {
      if (!s.addr_started) {
        if (cycle_ < addr_free_) {
          return; // a pass ahead still iterates
        }
        s.addr_started = true;
        const uint32_t p = loff_passes(samples_[s.sample], s.lv);
        addr_free_ = cycle_ + p + ((kXcutAddrMem && p > 1) ? 1u : 0u);
        s.addr_wait = p - 1;
      }
      if (s.addr_wait > 0) {
        --s.addr_wait;
        return;
      }
    }
    s.state = State::MEM;
    issue_q_.push_back((uint32_t)(&s - &slots_[0]));
  }

  // TEX_LOFF_GROUP: the address stage's passes for one pass of a request -- the
  // largest count, over the lane groups, of distinct (layer, level) pairs among
  // the pass's lanes, where layer 0 is one pair whatever the level. The layer is
  // the canonical layout's (0 otherwise), the level the pass's.
  uint32_t loff_passes(const Sample &m, uint32_t lv) const {
    const TexReq &r = m.req;
    const bool canonical = m.canonical;
    const bool stage_mip_linear = m.stage_mip_linear;
    uint32_t passes = 1;
    for (uint32_t g = 0; g < VX_CFG_NUM_THREADS; g += kLoffGroup) {
      uint32_t keys[VX_CFG_NUM_THREADS];
      uint32_t n = 0;
      for (uint32_t t = g; t < g + kLoffGroup && t < VX_CFG_NUM_THREADS; ++t) {
        if (!(r.tmask_bits & (uint64_t(1) << t))) {
          continue;
        }
        const uint32_t arg = r.lod[t];
        const bool gather = (arg >> VX_TEX_ARG_GATHER) & 1u;
        const bool lane_filter = (arg >> VX_TEX_ARG_LANE_FILTER) & 1u;
        const bool mip_linear = !gather && !r.cmp && (lane_filter ? ((arg >> VX_TEX_ARG_MIP_LINEAR) & 1u) : stage_mip_linear);
        const uint32_t frac = mip_linear ? (arg & ((1u << VX_TEX_LOD_FRAC_BITS) - 1u)) : 0u;
        if (lv == 1 && frac == 0) {
          continue; // off the upper level's pass
        }
        uint32_t layer = (arg >> VX_TEX_ARG_LAYER_SHIFT) & ((1u << VX_TEX_ARG_LAYER_BITS) - 1u);
        if (!canonical) {
          layer = 0;
        }
        uint32_t li = mip_linear ? ((arg >> VX_TEX_LOD_FRAC_BITS) & (uint32_t)VX_TEX_LOD_MAX)
                                 : (arg & (uint32_t)VX_TEX_LOD_MAX);
        if (lv == 1 && li < (uint32_t)VX_TEX_LOD_MAX) {
          li += 1;
        }
        const uint32_t key = (layer == 0) ? 0u : ((layer << 8) | (li + 1u));
        bool seen = false;
        for (uint32_t i = 0; i < n; ++i) {
          seen = seen || (keys[i] == key);
        }
        if (!seen) {
          keys[n++] = key;
        }
      }
      passes = std::max(passes, n);
    }
    return passes;
  }

  // ── Pair buffer (kPairBuffer) ──────────────────────────────────────────
  // 1: a four-channel wide first op (no active lane's PAIR bit); 2: its PAIR
  // op (every active lane's); 0: neither.
  uint32_t pair_kind(const TexReq &r) const {
    if (r.cmp || gfx_tex::TexFmtClass(sampler_.format(r.stage)) != gfx_tex::TEX_FMT_CLASS_WIDE4) {
      return 0;
    }
    bool any = false, all = true;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!(r.tmask_bits & (uint64_t(1) << t))) {
        continue;
      }
      const bool p = (r.lod[t] >> VX_TEX_ARG_PAIR) & 1u;
      any = any || p;
      all = all && p;
    }
    return !any ? 1u : (all ? 2u : 0u);
  }

  // The entry's first op against a PAIR op: stage, lane mask, and each active
  // lane's coordinates and lod operand but its PAIR bit.
  struct PairEntry;
  static bool pb_match(const PairEntry &e, const TexReq &r);

  // Byte address of a lane's corner `c` = level * 4 + tap.
  static uint64_t corner_addr(const LaneState& l, uint32_t c) {
    return l.trq[c / 4].addr[c % 4];
  }

  static bool needs(const LaneState &l, uint32_t c) {
    return (l.need_mask >> c) & 1u;
  }

  // Duplicate-address squash: when every active lane addresses the same
  // texel for a corner, only lane 0 fetches it and the response fans out
  // to all lanes. Anchored on lane 0 being active.
  void compute_dups(Sample &s) {
    s.dups = {};
    const LaneState& l0 = s.lanes[0];
    if (!l0.active) {
      return;
    }
    for (uint32_t c = 0; c < kMaxTaps; ++c) {
      if (!needs(l0, c)) {
        continue;
      }
      uint64_t a0 = corner_addr(l0, c);
      bool dup = true;
      for (uint32_t t = 1; t < VX_CFG_NUM_THREADS; ++t) {
        const LaneState& l = s.lanes[t];
        if (!l.active || !needs(l, c)) {
          continue;
        }
        // A block format's lanes share a fetch only for the same texel of
        // the block: the decoder at the response reads one texel per tap.
        if (corner_addr(l, c) != a0 || (s.fmt_class != gfx_tex::TEX_FMT_CLASS_NONE && l.trq[c / 4].sub[c % 4] != l0.trq[c / 4].sub[c % 4])) {
          dup = false;
          break;
        }
      }
      s.dups[c] = dup;
    }
  }

  // ── Stage: tex_mem — the scheduler's word walk ─────────────────────────
  // The tap words are the memory scheduler's: one per (corner, lane)
  // of the pass's level, corner-major (word = corner * lanes + lane). The
  // scheduler takes one pass at a time, oldest first, and walks its words
  // kTcacheNumReqs positions a cycle (one per request port) from the first to
  // the last it needs -- a word it does not need (the lane is off, the tap
  // weighs nothing, or lane 0 fetches it for every lane) still takes its slot
  // -- issuing each word it needs to the port of its line's bank, waiting
  // while that port is busy or already took a word this cycle. Then the next
  // pass starts.
  void issue_tick() {
    if (issue_cur_ < 0) {
      while (!issue_q_.empty() && issue_cur_ < 0) {
        const uint32_t i = issue_q_.front();
        issue_q_.pop_front();
        const Slot &s = slots_[i];
        if (!s.in_use || s.state != State::MEM) {
          continue;
        }
        int32_t last = -1;
        for (uint32_t w = 0; w < 4 * VX_CFG_NUM_THREADS; ++w) {
          if (word_needed(s, w)) {
            last = (int32_t)w;
          }
        }
        if (last < 0) {
          continue;
        }
        issue_cur_ = (int32_t)i;
        issue_pos_ = 0;
        issue_last_ = (uint32_t)last;
        issue_sent_ = 0;
      }
      if (issue_cur_ < 0) {
        return;
      }
    }
    Slot &s = slots_[issue_cur_];
    uint32_t used = 0; // ports taken this cycle
    if (fill_port_cycle_ == cycle_) {
      used |= 1u << fill_port_; // a descriptor fill's word
    }
    bool done = true;
    for (uint32_t k = 0; k < kTcacheNumReqs; ++k) {
      const uint32_t w = issue_pos_ + k;
      if (w > issue_last_) {
        break;
      }
      if (!word_needed(s, w) || ((issue_sent_ >> k) & 1u)) {
        continue;
      }
      const Sample &m = samples_[s.sample];
      const uint32_t t = w % VX_CFG_NUM_THREADS, c = s.lv * 4 + w / VX_CFG_NUM_THREADS;
      const uint64_t cl = corner_addr(m.lanes[t], c) & kTcacheLineMask;
      const uint32_t port = (uint32_t)((cl / kTcacheLineSize) % kTcacheNumReqs);
      auto &req_ch = simobject_->tcache_req_out.at(port);
      if (req_ch.full() || ((used >> port) & 1u)) {
        done = false;
        continue;
      }
#ifdef VX_DBG_TEX_PORT_HALF
      // Known-bad timing control: the port takes one read every other cycle.
      if (cycle_ < port_next_) {
        done = false;
        continue;
      }
      port_next_ = cycle_ + 2;
#endif
      used |= 1u << port;
      issue_sent_ |= 1u << k;
      this->issue_word(s, t, c, port);
    }
    if (!done) {
      return;
    }
    issue_sent_ = 0;
    issue_pos_ += kTcacheNumReqs;
    if (issue_pos_ > issue_last_) {
      issue_cur_ = -1;
    }
  }

  // The pass's word w: lane w % lanes, corner (of its level) w / lanes. The
  // upper level's pass carries only the lanes with a level fraction.
  bool word_needed(const Slot &s, uint32_t w) const {
    const uint32_t t = w % VX_CFG_NUM_THREADS, c = s.lv * 4 + w / VX_CFG_NUM_THREADS;
    const Sample &m = samples_[s.sample];
    const LaneState &l = m.lanes[t];
    return l.active && needs(l, c) && !(m.dups[c] && t != 0);
  }

  void issue_word(Slot &s, uint32_t t, uint32_t c, uint32_t port) {
    Sample &m = samples_[s.sample];
    LaneState &l = m.lanes[t];
    auto &req_ch = simobject_->tcache_req_out.at(port);
    uint64_t byte_addr = corner_addr(l, c);
    uint64_t cl_addr = byte_addr & kTcacheLineMask;

    MemReq mreq;
    mreq.addr = cl_addr;
    mreq.op = MemOp::LD;
    mreq.tag = next_mem_tag_++;
    mreq.hart_id = 0;
    mreq.uuid = m.req.uuid;

    // Track which (slot, lane, corner) this tag fills.
    PendingFill pf;
    pf.slot = (uint32_t)(&s - &slots_[0]);
    pf.lane = uint8_t(t);
    pf.corner = uint8_t(c);
    pf.dup = m.dups[c];
    pf.byte_off = uint32_t(byte_addr - cl_addr);
    pf.stride = uint8_t(l.trq[c / 4].stride);
    pending_mem_[mreq.tag] = pf;

    req_ch.send(mreq);
    ++s.pending_lines;
    ++perf_stats_.mem_reads;
  }

  void advance_mem(Slot &s) {
    if (issue_cur_ == (int32_t)(&s - &slots_[0])) {
      return; // still issuing
    }
    Sample &m = samples_[s.sample];
    bool all_filled = true;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS && all_filled; ++t) {
      const LaneState &l = m.lanes[t];
      if (!l.active) {
        continue;
      }
      for (uint32_t j = 0; j < 4; ++j) {
        if (needs(l, s.lv * 4 + j) && !((s.filled[t] >> j) & 1u)) {
          all_filled = false;
          break;
        }
      }
    }
    if (!all_filled || s.pending_lines != 0) {
      return;
    }
    // The pass's taps are in (every tap passed the decoder slot: pipelined,
    // its latency once). The sampler takes passes in order, one lane group a
    // cycle (kFilterGroups cycles), or a wide pass for its groups through the
    // shared wide filter and its stages, nothing entering behind it. Its
    // scheduler entry frees once the sampler has taken its last group.
    // With the ADDR_MEM cut, the tcache request register's cycle (charged here,
    // on the fill's timeline: a longer port link would hold the cache's input
    // room a cycle more, which the RTL's full-rate register does not) and, with
    // the formats, the decoder's BC6H product register.
    const uint64_t ready = cycle_ + (kExtFormats ? kDecodeLatency : 0u) + (kXcutAddrMem ? (kExtFormats ? 2u : 1u) : 0u);
    const uint64_t start = std::max<uint64_t>(ready, sampler_free_);
    uint64_t out;
    if (m.fmt_class >= gfx_tex::TEX_FMT_CLASS_WIDE2) {
      // A wide pass takes the input for its groups and owns one of the two
      // output slots until it leaves; a pair's second pass trails its first
      // by kWideMinSep at least.
      const uint32_t groups = (VX_CFG_NUM_THREADS + kWideLanes - 1) / kWideLanes;
      const uint32_t wide = groups + kWideFixedLatency;
      const uint32_t b = s.ba ? 1u : 0u;
      uint64_t ws = std::max<uint64_t>(start, wide_slot_free_[wide_alloc_]);
      if (m.tri && m.pair_first[b]) {
        ws = std::max<uint64_t>(ws, m.wide_first_start[b] + kWideMinSep);
      }
      if (m.tri && !m.pair_first[b]) {
        m.wide_first_start[b] = ws;
      }
      sampler_free_ = ws + groups;
      s.free_at = ws + groups;
      out = ws + ((wide > kNarrowSamplerLatency) ? (wide - kNarrowSamplerLatency) : 0u);
      // The slot is held in cycles, not on the response timeline `out` (the
      // wide filter's excess over the 8-bit path): until the pass's last group
      // leaves the filter (its input register, then kWideStages registers),
      // and a response one until the cycle after it leaves; a first pass of a
      // pair leaves no response.
      const bool drops = m.tri && !m.pair_first[b];
      wide_slot_free_[wide_alloc_] = ws + groups + kWideStages + (drops ? 1u : 2u);
      wide_alloc_ ^= 1u;
    } else {
      sampler_free_ = start + kFilterGroups;
      s.free_at = start + kFilterGroups;
      // the 8-bit path's stage after the compare (pipe_regb), with the cut
      out = start + (kFilterGroups - 1) + (kXcutSb ? 1u : 0u);
    }
    s.state = State::SAMP;
    this->pass_filtered(s, out);
  }

  // A pass has entered the sampler (in order), leaving at `out`. The first of
  // a pair leaves no result; the second blends and frees the pair id.
  void pass_filtered(const Slot &s, uint64_t out) {
    Sample &m = samples_[s.sample];
    const uint32_t b = s.ba ? 1u : 0u;
    if (m.tri) {
      if (!m.pair_first[b]) {
        m.pair_first[b] = true;
      } else {
        pair_release_.push_back(out);
      }
    }
    if (s.ba) {
      if (--m.ba_left == 0) {
        this->fill_pair_entry(m);
      }
      return;
    }
    if (--m.rg_left == 0) {
      // the sample's values, from the taps every colour pass fetched
      this->sample_values(m);
      m.rsp_at = out;
      m.rsp_ready = true;
      rsp_order_.push_back((uint32_t)(&m - &samples_[0]));
    }
  }

  void advance_samp(Slot &s) {
    if (cycle_ < s.free_at) {
      return;
    }
    Sample &m = samples_[s.sample];
    if (m.req.cmp) {
      --refs_used_; // the sampler read its references
    }
    s.in_use = false;
    s.state = State::ADDR;
    s.pending_lines = 0;
    this->retire_sample(m);
  }

  // A sample is done once its response left and none of its passes remain.
  void retire_sample(Sample &m) {
    if (!m.rsp_sent || m.ba_left != 0) {
      return;
    }
    const uint32_t mi = (uint32_t)(&m - &samples_[0]);
    for (auto &s : slots_) {
      if (s.in_use && s.sample == mi) {
        return;
      }
    }
    for (auto f : front_) {
      if (f == mi) {
        return;
      }
    }
    m.in_use = false;
  }

  // ── Drain memory responses; deposit bytes into per-lane corner ──────
  void drain_mem_rsp() {
    // One response per port per cycle (each channel in tcache_rsp_in is a port).
    for (auto& ch : simobject_->tcache_rsp_in) {
      if (ch.empty()) continue;
      auto& rsp = ch.peek();
      // a descriptor fill's word: into the slot
      if (kDescMode && desc_.on_response(uint32_t(rsp.tag), rsp.data ? rsp.data->data() : nullptr,
                                         cycle_)) {
        ch.pop();
        continue;
      }
      auto it = pending_mem_.find(uint32_t(rsp.tag));
      if (it == pending_mem_.end()) {
        // Stale / unknown tag: drop.
        ch.pop();
        continue;
      }
      const PendingFill pf = it->second;
      pending_mem_.erase(it);

      Slot& s = slots_[pf.slot];
      Sample &m = samples_[s.sample];

      uint32_t v = 0;
      std::array<uint32_t, kTapWords> raw = {};
      if (rsp.data) {
        // Extract `stride` bytes at byte_off → uint32_t (zero-extended).
        const uint8_t* src = rsp.data->data() + pf.byte_off;
        uint32_t n = std::min<uint32_t>(pf.stride, sizeof(uint32_t));
        std::memcpy(&v, src, n);
        // An extended format's tap is a whole texel or block, up to 16 bytes,
        // which never crosses the line (texels and blocks are naturally aligned).
        const uint32_t nr = std::min<uint32_t>(std::min<uint32_t>(pf.stride, kTapWords * 4u),
                                               kTcacheLineSize - pf.byte_off);
        assert(pf.byte_off + std::min<uint32_t>(pf.stride, kTapWords * 4u) <= kTcacheLineSize);
        std::memcpy(raw.data(), src, nr);
      }
      const uint32_t j = pf.corner % 4;
      if (pf.dup) {
        // Squashed duplicate: fan the texel out to every active lane.
        for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
          auto &l = m.lanes[t];
          if (!l.active) continue;
          l.texels[pf.corner] = v;
          l.raw[pf.corner] = raw;
          s.filled[t] |= uint8_t(1u << j);
        }
      } else {
        LaneState &l = m.lanes[pf.lane];
        l.texels[pf.corner] = v;
        l.raw[pf.corner] = raw;
        s.filled[pf.lane] |= uint8_t(1u << j);
      }
      if (s.pending_lines > 0) --s.pending_lines;
      ch.pop();
    }
  }

  // ── Stage: tex_sampler — apply_filter per active lane ───────────────
  void sample_values(Sample &s) {
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      LaneState& l = s.lanes[t];
      if (!l.active) continue;
      if (s.fmt_class != gfx_tex::TEX_FMT_CLASS_NONE && !l.cmp) {
        this->sample_ext(s, l);
        continue;
      }
      if (l.gather) {
        l.filtered = gfx_tex::tex_apply_gather(l.trq[0], &l.texels[0], l.gather_comp);
        continue;
      }
      if (l.cmp) {
        // A compare samples one level; the shader blends two for MIP_LINEAR.
        const float r = (float)gfx_tex::tex_apply_compare(l.trq[0], &l.texels[0],
                                                          l.compare_func, l.ref) *
                        (1.0f / 65536.0f);
        std::memcpy(&l.filtered, &r, sizeof r);
        continue;
      }
      const uint32_t mode = l.reduction;
      auto level = [&](uint32_t k) {
        return mode ? gfx_tex::tex_apply_reduce(l.trq[k], &l.texels[k * 4], mode)
                    : TextureSampler::apply_filter(l.trq[k], &l.texels[k * 4]);
      };
      const uint32_t c0 = level(0);
      if (l.levels == 1) {
        l.filtered = c0;
        continue;
      }
      const uint32_t c1 = level(1);
      l.filtered = mode ? gfx_tex::TexLodReduce(c0, c1, l.lod_frac, mode)
                        : TexLodLerp(c0, c1, l.lod_frac);
    }
  }

  // TEX format extension: decode each tap the lane read, as the decoder at
  // the tcache response does, then filter -- a narrow format through the
  // A8R8G8B8 path unchanged, a wide one through the wide filter
  // (gfx_tex::tex_wide_apply: exact products, aligned sums, one rounding).
  void sample_ext(const Sample &s, LaneState &l) {
    const bool wide = s.fmt_class >= gfx_tex::TEX_FMT_CLASS_WIDE2;
#if VX_DBG_TEX_FMT_BAD == 1
    // Known-bad control: an sRGB format filtered on its encoded values and
    // linearised after the filter.
    if (wide && srgb_twin(l.trq[0].format) != l.trq[0].format) {
      this->sample_srgb_late(l);
      return;
    }
#endif
    std::array<uint32_t, kMaxTaps> taps = {};
    for (uint32_t c = 0; c < kMaxTaps; ++c) {
      if (!needs(l, c)) {
        continue;
      }
      const TexelRequest &r = l.trq[c / 4];
      const uint32_t j = c % 4;
      if ((r.border_mask >> j) & 1u) {
        taps[c] = wide ? gfx_tex::TexFmtBorderWide(r.border, l.pair) : r.border;
        continue;
      }
      const uint32_t sub = (VX_DBG_TEX_FMT_BAD == 6 && gfx_tex::TexIsBlockFormat(r.format))
                               ? (r.sub[j] ^ 1u)
                               : r.sub[j];
      taps[c] = wide ? gfx_tex::TexFmtDecodeWide(r.format, l.raw[c].data(), sub, l.pair)
                     : gfx_tex::TexFmtDecodeNarrow(r.format, l.raw[c].data(), sub);
      if (VX_DBG_TEX_FMT_BAD == 7 && !wide && !gfx_tex::TexIsBlockFormat(r.format)) {
        const uint32_t v = taps[c];
        taps[c] = (v & 0xff00ff00u) | ((v >> 16) & 0xffu) | ((v & 0xffu) << 16);
      }
    }
    if (wide) {
      // A wide format filters by the average only (the driver keeps reduction
      // and gather samplers of these formats on the software sampler).
      l.filtered = gfx_tex::tex_wide_apply(l.trq.data(), taps.data(), l.need_mask,
                                           (l.levels == 2 && l.lod_frac) ? 2u : 1u,
                                           l.lod_frac);
      return;
    }
    // Narrow: the decoded taps are A8R8G8B8 texels with no border left to take.
    std::array<TexelRequest, 2> rq = l.trq;
    for (auto &r : rq) {
      r.format = VX_TEX_FORMAT_A8R8G8B8;
      r.border_mask = 0;
    }
    if (l.gather) {
      l.filtered = gfx_tex::tex_apply_gather(rq[0], &taps[0], l.gather_comp);
      return;
    }
    const uint32_t mode = l.reduction;
    auto level = [&](uint32_t k) {
      return mode ? gfx_tex::tex_apply_reduce(rq[k], &taps[k * 4], mode)
                  : TextureSampler::apply_filter(rq[k], &taps[k * 4]);
    };
    const uint32_t c0 = level(0);
    if (l.levels == 1) {
      l.filtered = c0;
      return;
    }
    const uint32_t c1 = level(1);
    l.filtered = mode ? gfx_tex::TexLodReduce(c0, c1, l.lod_frac, mode)
                      : TexLodLerp(c0, c1, l.lod_frac);
  }

#if VX_DBG_TEX_FMT_BAD == 1
  static uint32_t srgb_twin(uint32_t f) {
    switch (f) {
    case VX_TEX_FORMAT_SRGB8:
    case VX_TEX_FORMAT_SRGB8A8:
      return VX_TEX_FORMAT_A8R8G8B8;
    case VX_TEX_FORMAT_SRGBA8:
      return VX_TEX_FORMAT_RGBA8;
    case VX_TEX_FORMAT_SBGRA8:
      return VX_TEX_FORMAT_BGRA8;
    case VX_TEX_FORMAT_SRGBX8:
      return VX_TEX_FORMAT_RGBX8;
    case VX_TEX_FORMAT_SBGRX8:
      return VX_TEX_FORMAT_BGRX8;
    case VX_TEX_FORMAT_BC1_SRGB:
      return VX_TEX_FORMAT_BC1;
    case VX_TEX_FORMAT_BC1A_SRGB:
      return VX_TEX_FORMAT_BC1A;
    case VX_TEX_FORMAT_BC2_SRGB:
      return VX_TEX_FORMAT_BC2;
    case VX_TEX_FORMAT_BC3_SRGB:
      return VX_TEX_FORMAT_BC3;
    case VX_TEX_FORMAT_BC7_SRGB:
      return VX_TEX_FORMAT_BC7;
    default:
      return f;
    }
  }

  void sample_srgb_late(LaneState &l) {
    std::array<uint32_t, kMaxTaps> taps = {};
    for (uint32_t c = 0; c < kMaxTaps; ++c) {
      if (!needs(l, c)) {
        continue;
      }
      const TexelRequest &r = l.trq[c / 4];
      const uint32_t j = c % 4;
      taps[c] = ((r.border_mask >> j) & 1u)
                    ? gfx_tex::TexFmtBorderWide(r.border, l.pair)
                    : gfx_tex::TexFmtDecodeWide(srgb_twin(r.format), l.raw[c].data(), r.sub[j], l.pair);
    }
    const uint32_t f = gfx_tex::tex_wide_apply(l.trq.data(), taps.data(), l.need_mask,
                                               (l.levels == 2 && l.lod_frac) ? 2u : 1u, l.lod_frac);
    uint32_t out = 0;
    for (uint32_t k = 0; k < 2; ++k) {
      const uint16_t h = (uint16_t)(f >> (16 * k));
      float v = gfx_tex::HalfToFloat(h);
      if (!(l.pair && k == 1)) { // alpha stays linear
        v = v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
      }
      out |= (uint32_t)gfx_tex::TexFloatToHalf(v) << (16 * k);
    }
    l.filtered = out;
  }
#endif

  // A first op's entry takes its lanes' B,A (the B,A passes' filter result).
  void fill_pair_entry(Sample &s) {
    if (s.pb_entry < 0 || pb_[s.pb_entry].gen != s.pb_gen) {
      return;
    }
    auto &e = pb_[s.pb_entry];
    e.done = true;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      LaneState &l = s.lanes[t];
      if (!l.active) {
        e.ba[t] = 0;
        continue;
      }
      const uint32_t keep = l.filtered, keep_pair = l.pair;
      l.pair = 1;
      this->sample_ext(s, l);
      e.ba[t] = l.filtered;
      l.filtered = keep;
      l.pair = keep_pair;
    }
  }

  // ── Stage: response — package texels into a TexRsp ──────────────────
  // In the order the sampler finished the samples, one a cycle, the cycle
  // after the last colour pass leaves it.
  void send_responses() {
    if (rsp_order_.empty()) {
      return;
    }
    Sample &s = samples_[rsp_order_.front()];
    if (cycle_ <= s.rsp_at) {
      return;
    }
    auto& rsp_ch = simobject_->tex_rsp_out.at(0);
    if (rsp_ch.full()) return;

    TexRsp rsp;
    rsp.uuid     = s.req.uuid;
    rsp.tag      = s.req.tag;
    rsp.trace    = s.req.trace;
    rsp.block_id = s.req.block_id;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      rsp.texels[t] = (s.req.tmask_bits & (uint64_t(1) << t)) ? s.lanes[t].filtered : 0u;
    }
    rsp_ch.send(rsp);
    sent_this_cycle_ = true;
    DT(4, simobject_->name() << " complete: uuid=" << s.req.uuid
       << ", latency=" << (cycle_ - s.issue_cycle));
    rsp_order_.pop_front();
    s.rsp_sent = true;
    this->retire_sample(s);
  }

  // ── Members ──────────────────────────────────────────────────────────
  struct PendingFill {
    uint32_t slot;
    uint8_t  lane;
    uint8_t  corner;
    uint8_t  stride;
    bool     dup;
    uint32_t byte_off;
  };

  // Descriptor-mode TEX: a filled slot's registers, written as a DCR write
  // would write them (the unit's DCR state path); the explicit form's pitches.
  void load_desc_slot(uint32_t slot, const gfx_tex_desc_state_t &d) {
    uint32_t dcr[VX_DCR_TEX_STATE_COUNT - 1] = {};
    auto set = [&](uint32_t addr, uint32_t v) { dcr[VX_DCR_TEX_STATE(addr - 1)] = v; };
    set(VX_DCR_TEX_ADDR, d.addr);
    set(VX_DCR_TEX_DIM, d.dim);
    set(VX_DCR_TEX_FORMAT, d.format);
    set(VX_DCR_TEX_FILTER, d.filter);
    set(VX_DCR_TEX_WRAP, d.wrap);
    set(VX_DCR_TEX_BORDER, d.border);
    set(VX_DCR_TEX_LAYOUT, d.layout);
    for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; ++l) {
      set(VX_DCR_TEX_MIPOFF(l), d.mipoff[l]);
    }
    // the RTL reads the LAYOUT form only: HW_LAYOUT index 0 loads LAYOUT 0
    // (the packed chain) with LAYER_STRIDE 0, as its ROM entry 0 does
    const bool explicit_pitch = false;
    sampler_dcrs_.load_slot(VX_TEX_STAGE_COUNT + slot, dcr, explicit_pitch, d.row_pitch,
                            d.slice_pitch);
    sampler_.configure(sampler_dcrs_);
  }

public:
  const TexDescCache::Stats &desc_stats() const { return desc_.stats(); }
  std::string desc_stats_str() const {
    const auto &d = desc_.stats();
    char buf[512];
    std::snprintf(buf, sizeof buf, "lookups=%llu hits=%llu misses=%llu fill_words=%llu "
                                   "cmp_free_cycles=%llu block_cycles=%llu reqs_layout=%llu reqs_explicit=%llu "
                                   "lanes_layout=%llu lanes_explicit=%llu pair_hits=%llu tex_reads=%llu",
                  (unsigned long long)d.lookups, (unsigned long long)d.hits,
                  (unsigned long long)d.misses, (unsigned long long)d.fill_words,
                  (unsigned long long)d.cmp_free_cycles, (unsigned long long)d.block_cycles,
                  (unsigned long long)d.reqs_layout, (unsigned long long)d.reqs_explicit,
                  (unsigned long long)d.lanes_layout, (unsigned long long)d.lanes_explicit,
                  (unsigned long long)d.pair_hits, (unsigned long long)perf_stats_.mem_reads);
    return buf;
  }
  // The tcache flush empties the descriptor cache.
  void desc_flush() { desc_.invalidate(); }

private:
  TexDescCache desc_;
  uint64_t stats_printed_ = 0;
  // The D stage (desc_stage): idle (comparing a descriptor-mode head), its
  // head resolved to d_slot_, filling, finalizing.
  enum class DState : uint8_t { IDLE,
                                RESOLVED,
                                FILL,
                                FIN };
  DState d_state_ = DState::IDLE;
  uint64_t d_fin_at_ = 0;
  int32_t d_slot_ = -1;
  bool d_refilled_ = false;                 // the head's compare after its fill
  uint64_t fill_port_cycle_ = ~uint64_t(0); // a fill took a port
  uint32_t fill_port_ = 0;
  TexCore*                                  simobject_;
  TexDCRS                         sampler_dcrs_;
  TextureSampler                  sampler_{nullptr, nullptr};
  std::vector<Slot>                         slots_;
  std::vector<Sample> samples_;
  std::unordered_map<uint32_t, PendingFill> pending_mem_;
  uint32_t                                  next_mem_tag_ = 0;
  uint64_t                                  cycle_;
  uint64_t sampler_free_ = 0;                   // the sampler's input
  std::array<uint64_t, 2> wide_slot_free_ = {}; // the wide output slots
  uint32_t wide_alloc_ = 0;
  uint64_t addr_free_ = 0;       // TEX_LOFF_GROUP passes
  uint64_t port_next_ = 0;       // VX_DBG_TEX_PORT_HALF
  std::deque<uint32_t> issue_q_; // passes waiting for the scheduler
  int32_t issue_cur_ = -1;       // the pass it walks
  uint32_t issue_pos_ = 0;
  uint32_t issue_last_ = 0;
  uint32_t issue_sent_ = 0;           // words of the position sent
  std::deque<uint32_t> front_;        // the request in the pipe register
  std::deque<PassSpec> front_passes_; // its passes left
  uint32_t pairs_used_ = 0;           // pair ids taken
  uint32_t refs_used_ = 0;            // compare reference slots taken
  std::deque<uint64_t> pair_release_; // when taken ids free again
  std::deque<uint32_t> rsp_order_;    // samples, sampler order
  struct PairEntry {
    bool valid = false;
    bool done = false;
    uint32_t gen = 0;
    TexReq req;
    std::array<uint32_t, VX_CFG_NUM_THREADS> ba = {};
  };
  struct PairBypass {
    TexReq req;
    uint64_t ready = 0;
    std::array<uint32_t, VX_CFG_NUM_THREADS> texels = {};
  };
  std::array<PairEntry, kPairEntries> pb_;
  uint32_t pb_ptr_ = 0;
  std::deque<PairBypass> pb_bypass_; // the pair buffer's bypass register
  uint64_t perf_pair_hits_ = 0;
  // the bypass register's response, after the sampler's (which has priority)
  void send_bypass() {
    if (pb_bypass_.empty() || pb_bypass_.front().ready > cycle_) {
      return;
    }
    auto &rsp_ch = simobject_->tex_rsp_out.at(0);
    if (rsp_ch.full() || sent_this_cycle_) {
      return;
    }
    const PairBypass &b = pb_bypass_.front();
    TexRsp rsp;
    rsp.uuid = b.req.uuid;
    rsp.tag = b.req.tag;
    rsp.trace = b.req.trace;
    rsp.block_id = b.req.block_id;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      rsp.texels[t] = (b.req.tmask_bits & (uint64_t(1) << t)) ? b.texels[t] : 0u;
    }
    rsp_ch.send(rsp);
    pb_bypass_.pop_front();
  }
  bool sent_this_cycle_ = false;
  TexCore::PerfStats                        perf_stats_;
};

bool TexCore::Impl::pb_match(const PairEntry &e, const TexReq &r) {
  if (e.req.stage != r.stage || e.req.tmask_bits != r.tmask_bits) {
    return false;
  }
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (!(r.tmask_bits & (uint64_t(1) << t))) {
      continue;
    }
    if (e.req.u[t] != r.u[t] || e.req.v[t] != r.v[t] || ((e.req.lod[t] ^ r.lod[t]) & ~(1u << VX_TEX_ARG_PAIR))) {
      return false;
    }
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════
// TexCore — wrappers
// ════════════════════════════════════════════════════════════════════

TexCore::TexCore(const SimContext& ctx, const char* name, Socket* socket)
  : SimObject<TexCore>(ctx, name)
  , tex_req_in(this, kNumTexCores, 2)
  , tex_rsp_out(this, kNumTexCores)
  , tcache_req_out(this, kTcacheNumReqs)
  , tcache_rsp_in(this, kTcacheNumReqs, 2)
{
  __unused(socket);
  impl_ = new Impl(this);
}

TexCore::~TexCore() {
  if (kDescMode && impl_->desc_stats().lookups) {
    std::cout << "PERF: " << this->name() << ": tex_desc: " << impl_->desc_stats_str() << std::endl;
  }
  delete impl_;
}

void TexCore::on_reset() { impl_->reset(); }
void TexCore::on_tick()  { impl_->tick(); }

void TexCore::desc_flush() {
  impl_->desc_flush();
}

int TexCore::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

const TexCore::PerfStats& TexCore::perf_stats() const {
  return impl_->perf_stats();
}
