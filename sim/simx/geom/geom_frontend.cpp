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

// Mirrors: VX_geom_pipe

// The setup math runs the SIMT front end's own source (gfx_prim_setup.h) in
// IEEE binary32 with no contraction (this file builds with -ffp-contract=off,
// the device kernel likewise), float-to-int conversions saturate as the
// device's do, and a setup job divides as the setup engine does, on the TFU's
// table reciprocal (setup_div_geom). The per-primitive fetch (primitive
// assembly, the vertex words, the viewport slot) is the kernel's own source
// too, run through this model's line-buffer accessor.
#define GFX_SETUP_DEVICE_CVT 1
#define GFX_SETUP_GEOM_DIV 1
#ifdef VX_DBG_GEOM_NO_EDGE_FALLBACK
// Known-bad control: a triangle whose snapped vertices leave the fixed-point
// edge range is dropped instead of falling back to the float edges.
#define GFX_SETUP_DBG_NO_EDGE_FALLBACK 1
#endif

#include "constants.h"

#ifndef VX_CFG_EXT_RASTER_ENABLE
#error "the geometry front end requires the RASTER engine (VX_CFG_EXT_RASTER_ENABLE)"
#endif
#include "debug.h"
#include "geom_frontend.h"
#include "mem/mem_block_pool.h"
#include <VX_geom_prep_timing.h>
#include <VX_geom_setup_timing.h>
#include <VX_types.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <gfx_frag_rast.h>
#include <gfx_prim_setup.h>
#include <map>
#include <unordered_map>

using namespace vortex;

namespace {

constexpr uint32_t kLineSize = VX_CFG_L2_WORD_SIZE;
constexpr uint64_t kLineMask = ~uint64_t(kLineSize - 1);
// The engine: prep takes one primitive every kPrepII
// cycles (on its round boundary) and hands it on kPrepLat cycles later; the
// sequencer spends kSeqCycles on it, then issues its setup jobs (the
// triangles prep made of it: 1-3 for a clipped triangle, 2 for a line's or a
// point's quad, none for a culled one) to setup, one every kII cycles on
// setup's round boundary; a job's record leaves setup kLatency cycles later.
// Prep stalls, round counter and all, while the sequencer cannot take its
// output. The engines' II and latency are the generated engines': the
// generator writes them into the timing headers included above.
// VX_DBG_GEOM_SIMX_II: a known-bad control, SimX alone takes a primitive every
// that many cycles in prep and setup.
#ifdef VX_DBG_GEOM_SIMX_II
constexpr uint32_t kII = VX_DBG_GEOM_SIMX_II;
constexpr uint32_t kPrepII = VX_DBG_GEOM_SIMX_II;
#else
constexpr uint32_t kII = VX_GEOM_SETUP_II;
constexpr uint32_t kPrepII = VX_GEOM_PREP_II;
#endif
constexpr uint32_t kLatency = VX_GEOM_SETUP_LATENCY;
constexpr uint32_t kPrepLat = VX_GEOM_PREP_LATENCY;
// The sequencer's cycles per primitive (the take and the stipple constant's
// FCVT and FMA).
constexpr uint32_t kSeqCycles = 17;
// The fetch: one primitive at a time, one word a cycle on a line-buffer hit,
// one line miss outstanding, plus kFetchFixed cycles of per-primitive steps
// (the stepping states and the three of the record-address multiply). A fetched primitive waits in the look-ahead register for prep
// while the next one is fetched.
constexpr uint32_t kFetchFixed = 10;
// The fetch's per-pass steps after the descriptor words: the three serial
// divisions of the pass's first primitive (instance, / 3, / 3) and the count
// and address set-up states.
constexpr uint32_t kPassFixed = 110;
// The primitives in the fetch: the one fetching and the look-ahead register.
constexpr uint32_t kWindow = 2;
static_assert(kII >= 1 && kPrepII >= 1, "initiation intervals");
constexpr uint32_t kLineBuf = VX_CFG_GEOM_LINE_BUF;
constexpr bool kSmallCull = VX_CFG_GEOM_SMALL_CULL != 0;
constexpr uint32_t kOutFifo = VX_CFG_GEOM_OUT_FIFO;
constexpr uint32_t kStoreQueue = VX_CFG_GEOM_STORE_QUEUE;
// Primitives in the engine: in prep's pipeline, between the sequencer and
// setup, in setup's pipeline, waiting for the record writer.
constexpr uint32_t kResultQueue = (kPrepLat + kPrepII - 1) / kPrepII + (kLatency + kII - 1) / kII + 4;

using vortex::graphics::FloatE;
using vortex::graphics::rast_prim_t;
using vortex::graphics::vec3e_t;

// How many records of byte stride `stride` one memory line can hold bytes of.
constexpr uint32_t records_per_line(uint32_t stride) {
  return stride >= kLineSize ? 2u : (kLineSize - 2) / stride + 2;
}
// A record is released to the walk once its writes and those of the records
// after it that can share a line with it are acknowledged: then any line the
// fragment stage caches holds only final bytes. rast_vary_t (56 bytes) spans up
// to three records per 64-byte line, rast_prim_t (220 bytes) two.
constexpr uint32_t kRecordSpan = std::max(records_per_line(sizeof(rast_prim_t)),
                                          records_per_line(sizeof(rast_vary_t)));
#ifdef VX_DBG_GEOM_RELEASE_AHEAD
// Known-bad control: release a record with fewer of its successors written.
constexpr uint32_t kReleaseAhead = VX_DBG_GEOM_RELEASE_AHEAD;
#else
constexpr uint32_t kReleaseAhead = kRecordSpan - 1;
static_assert(kLineSize != 64 || sizeof(rast_vary_t) != 56 || kReleaseAhead == 2,
              "a 64-byte line spans three 56-byte rast_vary_t records");
#endif
// The writer must be able to queue a record and the kReleaseAhead after it,
// or the first of them is never released.
static_assert(kOutFifo >= kRecordSpan, "the record FIFO must hold kReleaseAhead + 1 records");
static_assert(sizeof(rast_prim_t) % 4 == 0 && sizeof(rast_prim_t) / 4 <= 64,
              "the record write mask covers rast_prim_t in 64 words");
static_assert(GFX_FS_PRIM_FACING == offsetof(rast_prim_t, facing), "fragment read set");
static_assert(GFX_FS_PRIM_ZPLANE == offsetof(rast_prim_t, attribs.z), "fragment read set");
static_assert(GFX_FS_PRIM_BIAS == offsetof(rast_prim_t, attribs.r.x), "fragment read set");
static_assert(GFX_FS_PRIM_POINT == offsetof(rast_prim_t, attribs.g), "fragment read set");
static_assert(GFX_FS_PRIM_STIPPLE == offsetof(rast_prim_t, attribs.b), "fragment read set");
static_assert(GFX_FS_PRIM_ACROSS == offsetof(rast_prim_t, attribs.a), "fragment read set");
static_assert(GFX_FS_PRIM_ALONG == offsetof(rast_prim_t, attribs.u), "fragment read set");
static_assert(GFX_FS_PRIM_SMOOTH == offsetof(rast_prim_t, attribs.v), "fragment read set");
static_assert(GFX_FS_PRIM_ZFLOAT == offsetof(rast_prim_t, attribs.w0), "fragment read set");
static_assert(GFX_FS_PRIM_ZORIGIN == offsetof(rast_prim_t, attribs.w1), "fragment read set");

// Request tags stay narrow (a cache keeps them per request): loads count in the
// low half of a 15-bit space, stores in the high half.
constexpr uint32_t kStoreTag = 0x4000u;
constexpr uint32_t kTagMask = kStoreTag - 1;
using gfx_pipe::pipe_prim_ref;
using gfx_pipe::pipe_prim_view;

static_assert(sizeof(rast_prim_t) >= 14 * 4, "record head");

bool geom_trace() {
  static const bool on = std::getenv("VX_GEOM_TRACE") != nullptr;
  return on;
}

} // namespace

class GeomFrontEnd::Impl {
public:
  Impl(const char *name, SimPortOutArray<MemReq> &req_out,
       SimPortInArray<MemRsp> &rsp_in, uint32_t cluster)
      : name_(name)
      , req_out_(req_out)
      , rsp_in_(rsp_in)
      , cluster_(cluster) {
    this->reset();
  }

  void reset() {
    phase_ = Phase::IDLE;
    for (auto &e : lines_) {
      e = Line();
    }
    line_idx_.clear();
    load_q_.clear();
    load_tags_.clear();
    store_q_.clear();
    store_tags_.clear();
    st_hold_ = false;
    wbuf_.clear();
    wpend_.clear();
    ack_front_ = 0;
    meta_pending_ = 0;
    window_.clear();
    init_ = Slot();
    init_.id = kInitSlot;
    results_.clear();
    out_.clear();
    out_rec_.clear();
    next_t_ = 0;
    next_slot_id_ = 0;
    misses_ = 0;
    fetch_free_ = 0;
    prep_next_ = 0;
    prep_phase_ = 0;
    seq_free_ = 0;
    setup_next_ = 0;
    writer_free_ = 0;
    produced_all_ = false;
    tail_sent_ = false;
    kept_total_ = 0;
    stipple_run_ = 0;
    vp_table_.clear();
    cycle_ = 0;
    out_held_ = 0;
  }

  void start(uint64_t arg_addr, bool msaa, uint32_t sl, uint32_t sr, uint32_t st, uint32_t sb) {
    this->reset();
    arg_addr_ = arg_addr;
    msaa_ = msaa;
    sc_left_ = sl;
    sc_right_ = sr;
    sc_top_ = st;
    sc_bottom_ = sb;
    phase_ = Phase::DESC;
  }

  void step(uint64_t cycle, uint32_t out_held) {
    cycle_ = cycle;
    out_held_ = out_held;
    if (phase_ == Phase::IDLE) {
      return;
    }
    if (phase_ != Phase::DONE) {
      ++perf_.busy_cycles;
    }
    this->handle_responses();
    switch (phase_) {
    case Phase::DESC: {
      bool miss = false;
      this->read(init_, arg_addr_, &arg_, sizeof(arg_), miss);
      if (!miss) {
        phase_ = Phase::INIT;
      }
    } break;
    case Phase::INIT:
      this->init_step();
      break;
    case Phase::RUN:
      this->run_step();
      break;
    case Phase::TAIL:
      this->drain_writer();
      if (out_.empty() && out_held_ == 0 && meta_pending_ == 0 && store_q_.empty() && wbuf_.empty()) {
        phase_ = Phase::DONE;
      }
      break;
    default:
      break;
    }
    this->issue_memory();
  }

  bool idle() const {
    return phase_ == Phase::IDLE || phase_ == Phase::DONE;
  }

  bool released(size_t i) const {
    const uint32_t r = out_rec_.at(i);
    if (ack_front_ >= r + 1 + kReleaseAhead) {
      return true;
    }
    // Past the pass's last record nothing more is written.
    return produced_all_ && wbuf_.empty() && ack_front_ == wpend_.size();
  }

#ifdef VX_DBG_GEOM_SWAP_PAIRS
  // VX_DBG_GEOM_SWAP_PAIRS: a known-bad control for primitive order. Each record
  // pair (2k, 2k+1) goes to the walk odd first.
  size_t out_index() const {
    const uint32_t pid = out_.front().pid;
    if ((pid & 1) == 0 && out_.size() > 1 && out_[1].pid == pid + 1) {
      return 1;
    }
    return 0;
  }
#else
  size_t out_index() const { return 0; }
#endif

  bool out_valid() const {
    if (out_.empty()) {
      return false;
    }
#ifdef VX_DBG_GEOM_SWAP_PAIRS
    // An even record waits for its pair unless the pass has no more.
    const uint32_t pid = out_.front().pid;
    if ((pid & 1) == 0 && out_.size() == 1 && !(produced_all_ && wbuf_.empty())) {
      return false;
    }
#endif
    return released(0) && released(out_index());
  }

  const GeomPrim &out_front() const { return out_.at(out_index()); }

  void out_pop() {
    const size_t i = out_index();
    out_.erase(out_.begin() + i);
    out_rec_.erase(out_rec_.begin() + i);
  }

  uint32_t bin_cols() const { return arg_.bin_cols; }

  const PerfStats &perf_stats() const { return perf_; }

private:
  enum class Phase { IDLE,
                     DESC,
                     INIT,
                     RUN,
                     TAIL,
                     DONE };

  static constexpr uint32_t kInitSlot = 0xffffffffu;

  // An entry of the vertex line buffer: free, in flight (data pending) or held.
  // The primitives that asked for a line while in flight capture it as it
  // arrives. `age` is the hardware's: 8 bits, saturating, larger = older; a
  // word read from the entry or its fill makes it 0 and ages every other entry
  // by one.
  struct Line {
    bool valid = false;
    uint64_t tag = 0;
    std::shared_ptr<mem_block_t> data;
    bool ready = false;
    uint8_t age = 0;
    std::vector<uint32_t> waiters;
  };

  struct Store {
    uint64_t line;
    std::shared_ptr<mem_block_t> data;
    uint64_t byteen;
    int64_t rec; // record index, or -1 for the pass's counters
  };

  // One primitive between its first fetch and its setup. `cap` stands for the
  // input registers the fetch fills: the lines whose words it read.
  struct Slot {
    uint32_t id = 0;
    uint32_t t = 0;    // pass-local index
    int stage = 0;     // 0: assembly, 1: vertex words, 2: ready for setup
    bool skip = false; // past what the input assembly made
    bool head = false; // a stippled strip's run starts here
    bool cull_dist = false;
    float psize = 0.0f;
    pipe_prim_ref ref{};
    setup_vertex_t v[3]{};
    pipe_prim_view view{};
    uint32_t words = 0;   // words the fetch read for it
    uint64_t fetched = 0; // the cycle its fetch completes
    std::map<uint64_t, std::shared_ptr<mem_block_t>> cap;
  };

  // One primitive's setup, waiting for the record writer.
  struct Result {
    uint64_t prep_out = 0;           // when prep hands it to the sequencer
    bool issued = false;             // its jobs are issued to setup
    uint32_t jobs = 0;               // setup jobs
    uint64_t ready[SETUP_MAX_SUB]{}; // when each kept record leaves setup
    uint32_t kept = 0;
    uint32_t next = 0; // next of `kept` to write
    rast_prim_t pr[SETUP_MAX_SUB];
    setup_bbox_t bb[SETUP_MAX_SUB];
    rast_vary_t vr;
  };

  // The fetch helpers' memory accessor (gfx_prim_setup.h): a read of a line
  // the primitive has not captured and the buffer does not hold returns zeros,
  // asks for the line, and marks the step to be retried.
  struct Acc {
    Impl *g;
    Slot *s;
    mutable bool miss = false;
    mutable uint32_t words = 0; // words read (the RTL fetch reads one a cycle)
    // Words the RTL reads one cycle later: its hit is registered, so a word right
    // after a jump, or across a line edge, waits a cycle.
    mutable uint32_t jumps = 0;
    mutable uint64_t last = ~uint64_t(0);
    void track(uint64_t a, uint32_t n) const {
      for (uint32_t w = 0; w < n; ++w, a += 4) {
        if (a != last + 4 || (a & (kLineSize - 1)) == 0) {
          ++jumps;
        }
        last = a;
      }
    }
    mutable std::array<std::array<uint64_t, 32>, 8> scratch{};
    mutable uint32_t next = 0;

    template <typename T>
    struct ptr {
      uint64_t a;
      ptr operator+(size_t n) const { return ptr{a + n * sizeof(T)}; }
    };
    template <typename T>
    static ptr<T> cast(uint64_t a) { return ptr<T>{a}; }
    template <typename T, typename U>
    static ptr<T> recast(ptr<U> p) { return ptr<T>{p.a}; }
    template <typename T>
    static ptr<T> null() { return ptr<T>{0}; }
    template <typename T>
    static bool nonnull(ptr<T> p) { return p.a != 0; }
    template <typename T>
    const T *at(ptr<T> p, size_t i) const {
      static_assert(sizeof(T) <= sizeof(scratch[0]), "accessor scratch");
      auto &buf = scratch[next++ % scratch.size()];
      words += uint32_t((sizeof(T) + 3) / 4);
      this->track(p.a + i * sizeof(T), uint32_t((sizeof(T) + 3) / 4));
      g->read(*s, p.a + i * sizeof(T), buf.data(), sizeof(T), miss);
      return reinterpret_cast<const T *>(buf.data());
    }
    uint32_t count(uint64_t a) const {
      uint32_t v = 0;
      ++words;
      this->track(a, 1);
      g->read(*s, a, &v, 4, miss);
      return v;
    }
    const setup_vp_slot_t *vp_slot(const pipe_arg_t *, uint32_t i) const {
      return &g->vp_table_.at(i);
    }
  };

  // ── Memory ─────────────────────────────────────────────────────────

  Slot *slot_of(uint32_t id) {
    if (id == kInitSlot) {
      return &init_;
    }
    for (auto &s : window_) {
      if (s.id == id) {
        return &s;
      }
    }
    return nullptr;
  }

  // `events` RTL age events (a word read or a fill) on entry `idx`: it becomes
  // the youngest and every other entry ages, saturating at 255.
  void touch(uint32_t idx, uint32_t events) {
    for (uint32_t i = 0; i < kLineBuf; ++i) {
      if (i == idx) {
        lines_[i].age = 0;
      } else {
        lines_[i].age = uint8_t(std::min<uint32_t>(255u, lines_[i].age + events));
      }
    }
  }

  // Ask for `line` on behalf of slot `sid`: join its waiters while it is in
  // flight, or take a buffer entry (evicting a held line when all kLineBuf are
  // taken). With every entry in flight, nothing happens and
  // the slot asks again next cycle.
  void want(uint64_t line, uint32_t sid) {
    auto it = line_idx_.find(line);
    if (it != line_idx_.end()) {
      auto &w = lines_[it->second].waiters;
      if (std::find(w.begin(), w.end(), sid) == w.end()) {
        w.push_back(sid);
      }
      return;
    }
    if (misses_ != 0) {
      return; // one line miss outstanding: asked again once it is in
    }
    // The RTL's victim: the lowest free entry, else the oldest held one, the
    // highest index among equal ages. An entry in flight is never a victim.
    int victim = -1;
    for (uint32_t i = 0; i < kLineBuf; ++i) {
      if (!lines_[i].valid) {
        victim = int(i);
        break;
      }
    }
    if (victim < 0) {
      for (uint32_t i = 0; i < kLineBuf; ++i) {
        if (lines_[i].ready && (victim < 0 || lines_[i].age >= lines_[victim].age)) {
          victim = int(i);
        }
      }
      if (victim < 0) {
        return;
      }
      line_idx_.erase(lines_[victim].tag);
    }
    Line &l = lines_[victim];
    l = Line();
    l.valid = true;
    l.tag = line;
    l.waiters.push_back(sid);
    line_idx_.emplace(line, uint32_t(victim));
    load_q_.push_back(line);
    ++misses_;
  }

  void read(Slot &s, uint64_t addr, void *dst, uint64_t bytes, bool &miss) {
    auto *out = static_cast<uint8_t *>(dst);
    while (bytes != 0) {
      const uint64_t line = addr & kLineMask;
      const uint32_t off = uint32_t(addr - line);
      const uint32_t n = uint32_t(std::min<uint64_t>(bytes, kLineSize - off));
      std::shared_ptr<mem_block_t> data;
      bool have = false;
      auto it = line_idx_.find(line);
      const bool held = (it != line_idx_.end()) && lines_[it->second].ready;
      if (held) {
        // each word read from the buffer is an RTL hit
        this->touch(it->second, (off + n + 3) / 4 - off / 4);
      }
      auto c = s.cap.find(line);
      if (c != s.cap.end()) {
        data = c->second;
        have = true;
      } else if (held) {
        data = lines_[it->second].data;
        s.cap.emplace(line, data);
        have = true;
      }
      if (have && data) {
        std::memcpy(out, data->data() + off, n);
      } else {
        std::memset(out, 0, n);
      }
      if (!have) {
        miss = true;
        this->want(line, s.id);
      }
      out += n;
      addr += n;
      bytes -= n;
    }
  }

  // Queue the line writes of `bytes` at `addr` (one per line touched, with its
  // byte enables), word by word under `mask` (bit k: word k), into `out`.
  static void pack_writes(uint64_t addr, const void *src, uint32_t words, uint64_t mask, int64_t rec,
                          std::deque<Store> &out) {
    const auto *in = static_cast<const uint8_t *>(src);
    for (uint32_t k = 0; k < words; ++k) {
      if (!((mask >> k) & 1)) {
        continue;
      }
      const uint64_t a = addr + 4 * k;
      const uint64_t line = a & kLineMask;
      const uint32_t off = uint32_t(a - line);
      if (out.empty() || out.back().line != line || out.back().rec != rec) {
        Store s;
        s.line = line;
        s.data = make_mem_block();
        std::memset(s.data->data(), 0, kLineSize);
        s.byteen = 0;
        s.rec = rec;
        out.push_back(s);
      }
      Store &s = out.back();
      std::memcpy(s.data->data() + off, in + 4 * k, 4);
      s.byteen |= uint64_t(0xf) << off;
    }
  }

  void handle_responses() {
    for (uint32_t p = 0; p < GEOM_MEM_PORTS; ++p) {
      auto &ch = rsp_in_.at(p);
      if (ch.empty()) {
        continue;
      }
      const auto &rsp = ch.peek();
      const uint32_t tag = uint32_t(rsp.tag);
      if (tag & kStoreTag) {
        auto it = store_tags_.find(tag);
        assert(it != store_tags_.end());
        const int64_t rec = it->second;
        store_tags_.erase(it);
        if (rec >= 0) {
          assert(wpend_.at(rec) > 0);
          --wpend_.at(rec);
          while (ack_front_ < wpend_.size() && wpend_[ack_front_] == 0) {
            ++ack_front_;
          }
        } else {
          --meta_pending_;
        }
      } else {
        auto it = load_tags_.find(tag);
        assert(it != load_tags_.end());
        const uint64_t line = it->second;
        load_tags_.erase(it);
        if (!rsp.data) {
          std::fprintf(stderr, "error: geometry front end read of 0x%llx returned no data\n",
                       (unsigned long long)line);
          std::abort();
        }
        const uint32_t idx = line_idx_.at(line);
        auto &e = lines_[idx];
        e.data = rsp.data;
        e.ready = true;
        --misses_;
        this->touch(idx, 1);
        for (uint32_t sid : e.waiters) {
          if (Slot *s = this->slot_of(sid)) {
            s->cap.emplace(line, e.data);
          }
        }
        e.waiters.clear();
      }
      ch.pop();
    }
  }

  void send_store(uint32_t p) {
    const Store &s = store_q_.front();
    MemReq req;
    req.op = MemOp::ST;
    req.addr = s.line;
    req.data = s.data;
    req.byteen = s.byteen;
    req.tag = kStoreTag | next_store_tag_;
    req.hart_id = 0;
    req.uuid = 0;
    req.flags.raw = 0;
    req.flags.strsp = 1; // acknowledged where the write is performed (the L2)
    store_tags_[req.tag] = s.rec;
    next_store_tag_ = (next_store_tag_ + 1) & kTagMask;
    store_q_.pop_front();
    req_out_.at(p).send(req);
    ++perf_.mem_writes;
  }

  // One line request per port per cycle; on the shared port a load goes first
  // (setup waits on it, a store only delays a release), except over a store
  // the port has shown and not sent: that one keeps the port until it leaves.
  void issue_memory() {
    auto &ch = req_out_.at(0);
    if (ch.full()) {
      st_hold_ = st_hold_ || (load_q_.empty() && !store_q_.empty());
      return;
    }
    const bool hold = st_hold_;
    st_hold_ = false;
    if (!load_q_.empty() && !hold) {
      MemReq req;
      req.op = MemOp::LD;
      req.addr = load_q_.front();
      req.tag = next_load_tag_;
      req.hart_id = 0;
      req.uuid = 0;
      load_tags_[next_load_tag_] = load_q_.front();
      next_load_tag_ = (next_load_tag_ + 1) & kTagMask;
      load_q_.pop_front();
      ch.send(req);
      ++perf_.mem_reads;
    } else if (!store_q_.empty()) {
      this->send_store(0);
    }
  }

  // ── Pass setup ─────────────────────────────────────────────────────

  bool kia() const { return arg_.ia_addr != 0; }

  // The kick-time reads: the input assembly's counts, the device-side
  // primitive count, the viewport table (registers from here on) and the
  // stipple counter a previous pass left.
  void init_step() {
    Acc m{this, &init_};
    if (arg_.vp_table_addr) {
      vp_table_.resize(std::max(arg_.vp_count, 1u));
      m.words += uint32_t(vp_table_.size() * sizeof(setup_vp_slot_t) / 4);
      m.track(arg_.vp_table_addr, uint32_t(vp_table_.size() * sizeof(setup_vp_slot_t) / 4));
      this->read(init_, arg_.vp_table_addr, vp_table_.data(),
                 vp_table_.size() * sizeof(setup_vp_slot_t), m.miss);
    }
    counts_ = kia() ? gfx_pipe::pipe_counts(m, &arg_) : gfx_pipe::pipe_arg_counts(m, &arg_);
    ntri_ = gfx_pipe::pipe_prim_count(m, &arg_);
    stipple_run_ = (arg_.stipple_strip && arg_.prim_base) ? m.count(arg_.meta_addr + 3 * 4) : 0u;
    if (m.miss) {
      return;
    }
    init_.cap.clear();
    // The RTL reads the descriptor's 62 words and the rest one a cycle, then
    // makes the pass's divisions and set-up. The descriptor's words are read
    // out of order (each a jump: two cycles). The multiplier's operand register
    // adds a cycle to the draw counts (IA descriptor) and the instance base.
    fetch_free_ = cycle_ + 2 * 62 + m.words + m.jumps + kPassFixed + (kia() ? 1u : 0u) + ((counts_.inst_prims != 0) ? 1u : 0u);
    // The default viewport (pipe_setup_stages).
    have_vp_ = (arg_.vp_sx != 0.0f) || (arg_.vp_tx != 0.0f) || (arg_.vp_sy != 0.0f) || (arg_.vp_ty != 0.0f) || (arg_.vp_halfz != 0u);
    vp_.sx = arg_.vp_sx;
    vp_.tx = arg_.vp_tx;
    vp_.sy = arg_.vp_sy;
    vp_.ty = arg_.vp_ty;
    vp_.minz = arg_.vp_minz;
    vp_.maxz = arg_.vp_maxz;
    vp_.halfz = arg_.vp_halfz;
    perf_.prims += ntri_;
    phase_ = Phase::RUN;
  }

  // ── Small-primitive cull ───────────────────────────────────────────

  static bool small_record(uint32_t l, uint32_t r, uint32_t t, uint32_t b) {
    return r > l && b > t && uint64_t(r - l) * (b - t) <= 4;
  }

  void record_rect(const rast_prim_t &p, uint32_t &l, uint32_t &r, uint32_t &t, uint32_t &b) const {
    l = std::max(sc_left_, RAST_SCISSOR_LO(p.scissor_x));
    r = std::min(sc_right_, RAST_SCISSOR_HI(p.scissor_x));
    t = std::max(sc_top_, RAST_SCISSOR_LO(p.scissor_y));
    b = std::min(sc_bottom_, RAST_SCISSOR_HI(p.scissor_y));
  }

  // Whether the walk would cover a sample of a record whose rectangle holds at
  // most four pixels; true (keep) for a larger one. The walk's own coverage
  // test: edges evaluated in wrapping 32-bit arithmetic, the top-left rule, the
  // record's rectangle intersected with the draw-wide one.
  bool covers_a_sample(const rast_prim_t &p) const {
    uint32_t l, r, t, b;
    this->record_rect(p, l, r, t, b);
    if (r <= l || b <= t) {
      return false;
    }
    if (!small_record(l, r, t, b)) {
      return true;
    }
    const FloatE z(0);
    bool tl[3];
    for (int k = 0; k < 3; ++k) {
      tl[k] = (p.edges[k].x > z) || (p.edges[k].x == z && p.edges[k].y > z);
    }
#ifdef VX_DBG_GEOM_SMALL_CULL_1X
    // Known-bad control: the pixel centre stands for every sample under MSAA.
    const bool msaa = false;
#else
    const bool msaa = msaa_;
#endif
    for (uint32_t py = t; py < b; ++py) {
      for (uint32_t px = l; px < r; ++px) {
        vec3e_t e;
        FloatE *ev[3] = {&e.x, &e.y, &e.z};
        bool in = true;
        for (int k = 0; k < 3; ++k) {
          const uint32_t v = uint32_t(p.edges[k].x.bits) * px + uint32_t(p.edges[k].y.bits) * py + uint32_t(p.edges[k].z.bits);
          *ev[k] = FloatE::make(int32_t(v));
          in = in && (tl[k] ? (*ev[k] >= z) : (*ev[k] > z));
        }
        if (msaa ? gfx_rast::rast_sample_mask(p.edges, e) != 0 : in) {
          return true;
        }
      }
    }
    return false;
  }

  // ── Pipeline ───────────────────────────────────────────────────────

  // A fetch step through the shared helpers; the primitive's captured words
  // are kept only once a step reads them all.
  void fetch_step(Slot &s) {
    const uint32_t g = arg_.prim_base + s.t;
    if (s.stage == 0) {
      Acc m{this, &s};
      pipe_prim_ref ref{};
      if (!s.skip) {
        ref = gfx_pipe::pipe_prim_records(m, &arg_, counts_, g);
      }
      // A skipped segment's strip head is still read.
      const bool head = arg_.stipple_strip ? gfx_pipe::pipe_strip_head(m, &arg_, counts_, g) : false;
      if (m.miss) {
        return;
      }
      s.ref = ref;
      s.head = head;
      s.words += m.words + m.jumps;
      s.stage = s.skip ? 2 : 1;
    }
    if (s.stage == 1) {
      Acc m{this, &s};
      setup_vertex_t v[3];
      const float psize = gfx_pipe::pipe_load_prim(m, &arg_, g, s.ref, v);
      const pipe_prim_view view = gfx_pipe::pipe_prim_viewport(m, &arg_, s.ref, have_vp_ ? &vp_ : nullptr);
      const bool cull = gfx_pipe::pipe_cull_distance(m, &arg_, s.ref);
      if (m.miss) {
        return;
      }
      std::memcpy(s.v, v, sizeof(v));
      s.psize = psize;
      s.view = view;
      s.cull_dist = cull;
      s.words += m.words + m.jumps;
      s.stage = 2;
    }
    if (s.stage == 2) {
      // The serial fetch's words, one a cycle, after the misses it waited for.
      s.fetched = std::max<uint64_t>(cycle_, fetch_free_) + s.words + kFetchFixed;
    }
  }

  // Round boundary of an engine with initiation interval `ii` (its phase
  // counter shifted by `shift` stalled cycles) at or after `t`.
  static uint64_t round_at(uint64_t t, uint32_t ii, uint64_t shift) {
    const uint64_t r = (t + ii - (shift % ii)) % ii;
    return t + (r == 0 ? 0 : ii - r);
  }

  void run_step() {
    // Admit the next primitive (behind a look-ahead register: once the one
    // before it is fetched, and starting its words from here).
    if (window_.size() < kWindow && next_t_ < ntri_ && (window_.empty() || (window_.back().stage == 2 && cycle_ >= window_.back().fetched))) {
      fetch_free_ = std::max<uint64_t>(fetch_free_, cycle_);
      Slot s;
      s.id = next_slot_id_++ & 0x7fffffffu;
      s.t = next_t_++;
      s.skip = kia() && (arg_.prim_base + s.t) >= counts_.prims;
      window_.push_back(std::move(s));
    }

    // Advance the fetch, oldest first.
    for (auto &s : window_) {
      if (s.stage < 2) {
        this->fetch_step(s);
      }
    }

    // Prep takes the oldest fetched primitive on its round boundary.
    if (!window_.empty() && window_.front().stage == 2 && results_.size() < kResultQueue && cycle_ >= window_.front().fetched && cycle_ >= prep_next_ && round_at(cycle_, kPrepII, prep_phase_) == cycle_) {
      Slot &s = window_.front();
      results_.emplace_back();
      Result &r = results_.back();
      r.jobs = this->setup(s, r);
      r.prep_out = cycle_ + kPrepLat;
      prep_next_ = cycle_ + kPrepII;
      window_.pop_front();
    }

    // The sequencer takes prep's output and issues its jobs to setup.
    for (auto &r : results_) {
      if (r.issued) {
        continue;
      }
      if (r.prep_out > cycle_) {
        break;
      }
      if (cycle_ < seq_free_) {
        // Prep's output waits: the whole prep pipeline stalls a cycle.
        for (auto &q : results_) {
          if (!q.issued) {
            ++q.prep_out;
          }
        }
        prep_next_ = std::max(prep_next_, cycle_) + 1;
        ++prep_phase_;
        break;
      }
      uint64_t t = cycle_ + 1 + kSeqCycles;
      uint64_t last = t;
      for (uint32_t k = 0; k < r.jobs; ++k) {
        t = round_at(std::max(t, setup_next_), kII, 0);
        if (k < SETUP_MAX_SUB) {
          r.ready[k] = t + kLatency;
        }
        setup_next_ = t + kII;
        last = t;
        ++t;
      }
      // Records follow their jobs in order; a primitive without jobs has none.
      for (uint32_t k = r.jobs; k < SETUP_MAX_SUB; ++k) {
        r.ready[k] = r.jobs ? r.ready[r.jobs - 1] : last + kLatency;
      }
      perf_.jobs += r.jobs;
      seq_free_ = last + 1;
      r.issued = true;
      break;
    }

    // The record writer: one record at a time.
    this->drain_writer();
    if (!results_.empty() && results_.front().issued && cycle_ >= writer_free_ && wbuf_.empty() && results_.front().ready[std::min<uint32_t>(results_.front().next, SETUP_MAX_SUB - 1)] <= cycle_) {
      Result &r = results_.front();
      while (r.next < r.kept) {
        const uint32_t s = r.next;
        uint32_t l, rr, t, b;
        this->record_rect(r.pr[s], l, rr, t, b);
        const bool small = small_record(l, rr, t, b);
        if (kSmallCull && !this->covers_a_sample(r.pr[s])) {
          // The coverage test of a small record: four pixels, each sample in
          // turn under MSAA.
          ++r.next;
          ++perf_.small_culled;
          writer_free_ = cycle_ + (msaa_ ? 4 : 1);
          break;
        }
        if (out_.size() + out_held_ >= kOutFifo) {
          break;
        }
        ++r.next;
        this->emit_record(r, s);
        writer_free_ = cycle_ + ((kSmallCull && small && msaa_) ? 4 : 1);
        break;
      }
      if (r.next >= r.kept) {
        results_.pop_front();
      }
    }

    if (next_t_ >= ntri_ && window_.empty() && results_.empty() && wbuf_.empty() && !produced_all_) {
      produced_all_ = true;
    }
    if (produced_all_ && !tail_sent_) {
      // The pass's counters: P, and the stipple counter for the next pass.
      const uint32_t P = kept_total_;
      pack_writes(arg_.meta_addr, &P, 1, 1, -1, wbuf_);
      if (arg_.stipple_strip) {
        pack_writes(arg_.meta_addr + 3 * 4, &stipple_run_, 1, 1, -1, wbuf_);
      }
      meta_pending_ += uint32_t(wbuf_.size());
      tail_sent_ = true;
      phase_ = Phase::TAIL;
    }
  }

  // Move the writer's line writes into the store queue as it has room.
  void drain_writer() {
    while (!wbuf_.empty() && store_q_.size() < kStoreQueue) {
      store_q_.push_back(wbuf_.front());
      wbuf_.pop_front();
    }
  }

  // The setup jobs prep makes of primitive `s` (geom_prep_prog.py): a
  // triangle's near/far clip fan (one when no vertex is outside the planes),
  // a line's or point's quad (two), a polygon by its mode; none for a
  // primitive past the assembly, culled by distance, or a filled polygon's
  // second and third primitives.
  uint32_t prep_jobs(const Slot &s, const setup_vertex_t *v, const pipe_prim_view &view) {
    if (s.skip || s.cull_dist) {
      return 0;
    }
    uint32_t type = arg_.prim_type;
    if (type == SETUP_PRIM_POLYGON) {
      const gfx_setup::setup_rect_t rc = gfx_setup::setup_rect(view.vp, int(arg_.width), int(arg_.height),
                                                               SETUP_NEAR, SETUP_FAR);
      const int facing = gfx_setup::triangle_facing(v[0], v[1], v[2], rc, arg_.cull_mode, arg_.front_face);
      if (facing < 0) {
        return 0;
      }
      const uint32_t mode = facing ? arg_.poly_back : arg_.poly_front;
      if (mode != SETUP_POLY_FILL) {
        return 2;
      }
      if (s.ref.sub != 0) {
        return 0;
      }
      type = SETUP_PRIM_TRIANGLE;
    }
    if (type == SETUP_PRIM_LINE || type == SETUP_PRIM_POINT) {
      return 2;
    }
    const bool halfz = view.vp && view.vp->halfz, near_off = arg_.near_clip_off != 0;
    if (gfx_setup::clip_inside(v[0], halfz, near_off) && gfx_setup::clip_inside(v[1], halfz, near_off) && gfx_setup::clip_inside(v[2], halfz, near_off)) {
      return 1;
    }
    ++perf_.clipped;
    clip_tri_t sub[SETUP_MAX_SUB];
    return uint32_t(std::max(0, gfx_setup::clip_near(v[0], v[1], v[2], sub, halfz, near_off)));
  }

  // Runs primitive `s`'s setup into `out`; returns its setup jobs.
  uint32_t setup(const Slot &s, Result &out) {
    const int W = int(arg_.width), H = int(arg_.height);
    const bool coverage_only = (arg_.vsrec_addr != 0);
    float start = 0.0f;
    if (arg_.stipple_strip) {
      if (s.head) {
        stipple_run_ = 0;
      }
      start = float(stipple_run_);
    }
    out.kept = 0;
    std::memset(&out.vr, 0, sizeof(out.vr));
    if (s.skip) {
      return 0;
    }
    setup_vertex_t v[3];
    std::memcpy(v, s.v, sizeof(v));
    const pipe_prim_view &view = s.view;
    if (arg_.stipple_strip) {
      stipple_run_ += gfx_pipe::pipe_stipple_steps(v[0], v[1], W, H, &arg_, view.vp);
    }
    if (s.cull_dist) {
      return 0;
    }
    const uint32_t jobs = this->prep_jobs(s, v, view);
    uint32_t kept = gfx_pipe::pipe_prim_setup(v, s.ref, s.psize, start, W, H, &arg_, view.vp,
                                              coverage_only, out.pr, out.bb,
                                              arg_.vary_addr ? &out.vr : nullptr);
    const uint32_t kept_setup = kept;
    kept = gfx_pipe::pipe_prim_scissor(out.pr, out.bb, kept, view);
    if (geom_trace()) {
      std::fprintf(stderr, "[GEOMTRACE] t=%u setup=%u scissor=%u jobs=%u W=%d H=%d cull=%u ff=%u vp=%s",
                   s.t, kept_setup, kept, jobs, W, H, arg_.cull_mode, arg_.front_face,
                   view.vp ? "y" : "n");
      if (view.vp) {
        std::fprintf(stderr, " vp(sx=%g tx=%g sy=%g ty=%g z=%g..%g hz=%u)", view.vp->sx, view.vp->tx,
                     view.vp->sy, view.vp->ty, view.vp->minz, view.vp->maxz, view.vp->halfz);
      }
      for (int k = 0; k < 3; ++k) {
        std::fprintf(stderr, " v%d=(%g,%g,%g,%g)", k, v[k].pos[0], v[k].pos[1], v[k].pos[2], v[k].pos[3]);
      }
      std::fprintf(stderr, "\n");
    }
    if (arg_.vary_addr) {
      out.vr.vp_layer = RAST_VARY_VP_LAYER(view.index, view.layer);
      out.vr.prim_id = s.ref.id;
    }
    out.kept = kept;
    return jobs;
  }

  void emit_record(const Result &r, uint32_t s) {
    const uint32_t pid = kept_total_++;
    if (pid >= GFX_RASTER_MAX_PRIMS) {
      std::fprintf(stderr, "error: geometry front end pass exceeds %u records\n", GFX_RASTER_MAX_PRIMS);
      std::abort();
    }
    const uint32_t rec = uint32_t(wpend_.size());
    wpend_.push_back(0);
    // Only the words the fragment stage reads (the walk takes the head from
    // here).
    const uint64_t pmask = uint64_t(GFX_FS_PRIM_READ_MASK);
    const size_t n0 = wbuf_.size();
    pack_writes(arg_.prim_addr + uint64_t(pid) * sizeof(rast_prim_t), &r.pr[s],
                sizeof(rast_prim_t) / 4, pmask, rec, wbuf_);
    if (arg_.vary_addr) {
      pack_writes(arg_.vary_addr + uint64_t(pid) * sizeof(rast_vary_t), &r.vr,
                  sizeof(rast_vary_t) / 4, ~uint64_t(0), rec, wbuf_);
    }
    wpend_.back() = uint32_t(wbuf_.size() - n0);
    if (wpend_.back() == 0) {
      while (ack_front_ < wpend_.size() && wpend_[ack_front_] == 0) {
        ++ack_front_;
      }
    }
    this->drain_writer();
    GeomPrim gp;
    gp.pid = pid;
    std::memcpy(gp.head, &r.pr[s], sizeof(gp.head));
    gp.bbL = r.bb[s].bbL;
    gp.bbR = r.bb[s].bbR;
    gp.bbT = r.bb[s].bbT;
    gp.bbB = r.bb[s].bbB;
    out_.push_back(gp);
    out_rec_.push_back(rec);
    ++perf_.records;
  }

  // ── State ──────────────────────────────────────────────────────────
  std::string name_;
  SimPortOutArray<MemReq> &req_out_;
  SimPortInArray<MemRsp> &rsp_in_;
  uint32_t cluster_ = 0;

  Phase phase_ = Phase::IDLE;
  uint64_t cycle_ = 0;
  // Records taken from the FIFO that the walk has not yet taken (the record
  // port's occupancy): they still hold their FIFO slots.
  uint32_t out_held_ = 0;
  uint64_t arg_addr_ = 0;
  bool msaa_ = false;
  uint32_t sc_left_ = 0, sc_right_ = 0, sc_top_ = 0, sc_bottom_ = 0;

  pipe_arg_t arg_{};
  gfx_pipe::pipe_draw_counts_t<Acc> counts_{};
  uint32_t ntri_ = 0;
  bool have_vp_ = false;
  setup_viewport_t vp_{};
  std::vector<setup_vp_slot_t> vp_table_;
  uint32_t stipple_run_ = 0;

  std::array<Line, kLineBuf> lines_;                // the vertex line buffer
  std::unordered_map<uint64_t, uint32_t> line_idx_; // line -> entry, a lookup only (never iterated)
  std::deque<uint64_t> load_q_;
  std::unordered_map<uint32_t, uint64_t> load_tags_;
  uint32_t next_load_tag_ = 0;
  std::deque<Store> wbuf_;    // the record being written, line by line
  std::deque<Store> store_q_; // at most kStoreQueue line writes
  bool st_hold_ = false;      // the head store was shown and stalled
  std::unordered_map<uint32_t, int64_t> store_tags_;
  uint32_t next_store_tag_ = 0;
  std::vector<uint32_t> wpend_; // stores outstanding, per record
  uint32_t ack_front_ = 0;      // records 0 .. ack_front_-1 fully written
  uint32_t meta_pending_ = 0;

  Slot init_;
  std::deque<Slot> window_;
  std::deque<Result> results_;
  std::deque<GeomPrim> out_; // at most kOutFifo records
  std::deque<uint32_t> out_rec_;
  uint32_t next_t_ = 0;
  uint32_t next_slot_id_ = 0;
  uint32_t misses_ = 0;     // line reads in flight
  uint64_t fetch_free_ = 0; // the serial fetch's next primitive starts here
  uint64_t prep_next_ = 0;  // prep's next round that can take a primitive
  uint64_t prep_phase_ = 0; // cycles prep's round counter stalled
  uint64_t seq_free_ = 0;   // the sequencer takes the next primitive here
  uint64_t setup_next_ = 0; // setup's next free issue slot
  uint64_t writer_free_ = 0;
  bool produced_all_ = false;
  bool tail_sent_ = false;
  uint32_t kept_total_ = 0;

  PerfStats perf_;
};

///////////////////////////////////////////////////////////////////////////////

GeomFrontEnd::GeomFrontEnd(const char *name, SimPortOutArray<MemReq> &req_out,
                           SimPortInArray<MemRsp> &rsp_in, uint32_t cluster)
    : impl_(new Impl(name, req_out, rsp_in, cluster)) {}

GeomFrontEnd::~GeomFrontEnd() = default;

void GeomFrontEnd::reset() { impl_->reset(); }

void GeomFrontEnd::start(uint64_t arg_addr, bool msaa, uint32_t sl, uint32_t sr, uint32_t st,
                         uint32_t sb) {
  impl_->start(arg_addr, msaa, sl, sr, st, sb);
}

void GeomFrontEnd::step(uint64_t cycle, uint32_t out_held) { impl_->step(cycle, out_held); }

bool GeomFrontEnd::idle() const { return impl_->idle(); }

bool GeomFrontEnd::out_valid() const { return impl_->out_valid(); }

const GeomPrim &GeomFrontEnd::out_front() const { return impl_->out_front(); }

void GeomFrontEnd::out_pop() { impl_->out_pop(); }

uint32_t GeomFrontEnd::bin_cols() const { return impl_->bin_cols(); }

const GeomFrontEnd::PerfStats &GeomFrontEnd::perf_stats() const { return impl_->perf_stats(); }
