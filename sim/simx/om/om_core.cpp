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

#include "om_core.h"
#include "cluster.h"
#include "constants.h"
#include "debug.h"
#include "gfx_ff_model.h"
#include "gfx_sw.h"
#include "mem_block_pool.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <map>
#include <unordered_map>
#include <vector>

using namespace vortex;

namespace {

// Ocache configuration constants (default config).
constexpr uint32_t kOcacheNumReqs  = VX_CFG_OCACHE_NUM_BANKS;
constexpr uint32_t kOcacheMemPorts = 1;
constexpr uint32_t kOcacheLineSize = VX_CFG_L2_WORD_SIZE;
constexpr uint64_t kOcacheLineMask = ~uint64_t(kOcacheLineSize - 1);
static_assert(kOcacheNumReqs < 32, "OM input masks");
// The ocache flush token's tag, above every memory request's tag (whose top
// bits stay clear for the early-Z arbiter's select bit).
constexpr uint32_t kFlushTag = 1u << 30;
// VX_DBG_OM_REQ_DELAY delays every ocache request (and the flush token behind
// them), to show the early-Z culls do not follow the OM's timing.
#ifndef VX_DBG_OM_REQ_DELAY
#define VX_DBG_OM_REQ_DELAY 0
#endif
constexpr uint32_t kOmDbgReqDelay = VX_DBG_OM_REQ_DELAY;

// Samples of a multisampled pixel, each its own column of the planes.
constexpr uint32_t kMsaaSamples = 4;
constexpr uint32_t kMsaaSampleBits = 2;
static_assert((1u << kMsaaSampleBits) == kMsaaSamples, "sample bits");

// Inflight OmReq slot count.
constexpr uint32_t kInflight = VX_CFG_OM_MEM_QUEUE_SIZE;

// Socket->L2 trunk inputs per cluster: one OM steer and ingress each.
constexpr uint32_t kTrunkPorts = NUM_SOCKETS * VX_CFG_L1_MEM_PORTS;
// The ingress hold table's entries: one open record per thread of the
// socket's issue slots.
constexpr uint32_t kMaxOpen = VX_CFG_SOCKET_SIZE * VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_THREADS;

// An aperture store arrives as an L2 word whose byteen selects its words.
constexpr uint32_t kApertureLine = VX_CFG_L2_WORD_SIZE;
constexpr uint32_t kApertureWords = kApertureLine / 4;

// The ingress's record stage (2 entries, registered) and its OM bus output
// buffer: a fragment reaches the OM bus two cycles after its word.
constexpr uint32_t kIngressDepth = 4;
constexpr uint32_t kIngressLatency = 2;

} // namespace

// ════════════════════════════════════════════════════════════════════
// OmCore::Impl
// ════════════════════════════════════════════════════════════════════

class OmCore::Impl {
public:
  // Per-request lifecycle: mem_read → ds/blend compute → mem_write.
  enum class State : uint8_t {
    ADDR,         // compute per-lane addresses + read/write enables
    READ_ISSUE,   // issue MemReq{READ} for needed (lane, port)
    READ_GATHER,  // wait for MemRsps; capture dst_color / dst_depthstencil
    COMPUTE,      // run DS test + blend; decide what to write
    WRITE_ISSUE,  // issue MemReq{WRITE} per lane port that needs it
    DONE,         // free slot
  };

  // Per-thread lane state.
  struct LaneState {
    bool      active             = false;
    uint32_t  pos_x              = 0;
    uint32_t  pos_y              = 0;
    bool      face               = false;
    uint32_t  src_color          = 0;
    uint32_t  src_depth          = 0;
    // Which records this fragment actually carries (the export mask). A record
    // it does not carry has no source value, so it can be neither tested nor
    // written.
    bool      has_color          = false;
    bool      has_depth          = false;

    uint64_t  zbuf_addr_byte     = 0;
    uint64_t  cbuf_addr_byte     = 0;

    bool      need_z_read        = false;
    bool      need_c_read        = false;

    bool      z_arrived          = false;
    bool      c_arrived          = false;
    uint32_t  dst_depthstencil   = 0;
    uint32_t  dst_color          = 0;
    // A D32F_S8 texel keeps its stencil in a second word, read and written
    // through a port of its own.
    bool need_s_read = false;
    bool s_read_issued = false;
    bool s_arrived = false;
    uint32_t dst_stencil = 0;
    bool need_s_write = false;
    uint32_t s_write_value = 0;
    bool s_write_issued = false;

    bool      ds_pass            = false;
    uint32_t  merged_depthstencil = 0;
    uint32_t  blended_color      = 0;
    uint32_t dst_color_raw = 0; // the stored texel, before decode

    bool      need_z_write       = false;
    bool      need_c_write       = false;
    uint32_t  z_write_value      = 0;
    uint32_t  c_write_value      = 0;
    bool      z_write_issued     = false;
    bool      c_write_issued     = false;
    bool      z_read_issued      = false;
    bool      c_read_issued      = false;
  };

  struct Slot {
    bool                                    in_use = false;
    // Holds its pixels' interlock buckets: a read-modify-write fragment.
    bool                                    rmw    = false;
    State                                   state  = State::ADDR;
    OmReq                                   req;
    std::array<LaneState, VX_CFG_NUM_THREADS>      lanes  = {};
    uint64_t                                issue_cycle = 0;
    uint64_t                                seq = 0; // admission order
  };

  // Pending memory request bookkeeping. Each tag identifies a unique
  // (slot, lane, port) triple so the response can be deposited in the right
  // lane buffer. Port: 0 = zbuf (depth+stencil), 1 = cbuf (color), 2 = the
  // stencil word of a D32F_S8 texel.
  struct PendingFill {
    uint32_t slot;
    uint8_t  lane;
    uint8_t port;         // 0=zbuf, 1=cbuf, 2=zbuf stencil word
    uint32_t byte_off;    // offset within the 64-byte cache line
  };

  // The ingress: a held beat drained a word per cycle, the colour words of
  // two-word records waiting for their depth word, and the formed fragments.
  struct Ingress {
    uint64_t word_rem = 0; // words of the head beat still to drain
    bool draining = false;
    // (record index, exporting warp) -> colour: two warps can each hold a
    // record of one pixel open, and their depth words can arrive in either order
    std::map<std::pair<uint64_t, uint32_t>, uint32_t> open;
    std::deque<std::pair<uint64_t, OmReq>> frags; // (visible cycle, fragment)
    bool flush_req = false;                       // the steer holds a flush token
    uint32_t flush_op = 0;                        // that token's fence operation
    bool flush_round = false;                     // the current OM flush round serves it
  };

  // The OM-side flush round (tick_flush).
  enum class Omf { Idle,
                   Drain,
                   Flush,
                   Rearm };

  explicit Impl(OmCore *simobject)
      : simobject_(simobject)
      , slots_(kInflight)
      , ingress_(kTrunkPorts)
      , cycle_(0) {}

  void reset() {
    cycle_ = 0;
    sched_open_ = false;
    sched_at_ = 0;
    sched_next_ = 0;
    // perf_stats_ survives: the MPM counters run from device reset.
    for (auto& s : slots_) {
      s.in_use = false;
      s.state  = State::ADDR;
      for (auto& l : s.lanes) l = LaneState{};
    }
    pending_mem_.clear();
    next_mem_tag_ = 0;
    rr_req_ = 0;
    next_seq_ = 0;
    for (auto &in : ingress_) {
      in = Ingress{};
    }
    omf_state_ = Omf::Idle;
    omf_sys_ = false;
    omf_sent_ = 0;
    omf_done_ = 0;
    omf_rearm_ = 0;
  }

  int dcr_write(uint32_t addr, uint32_t value) {
    if (addr == VX_DCR_OM_OCC_CTRL) {
      occ_enable_ = (value & 0x1) != 0;
      return 0;
    }
    dcrs_.write(addr, value);
    depth_stencil_.configure(dcrs_);
    for (uint32_t rt = 0; rt < VX_OM_MAX_RT; ++rt) {
      blender_[rt].configure(dcrs_, rt);
    }
    recompute_state();
    return 0;
  }

  const OmCore::PerfStats& perf_stats() const { return perf_stats_; }

  uint32_t occ_count() const { return occ_count_; }

  bool busy() const {
    for (auto& s : slots_) {
      if (s.in_use) return true;
    }
    for (auto &in : ingress_) {
      if (in.draining || !in.open.empty() || !in.frags.empty()) {
        return true;
      }
    }
    return false;
  }

  void tick() {
    ++cycle_;

    // 1) Drain ocache responses.
    drain_mem_rsp();

    // 2) Per-slot state advance.
    for (auto& s : slots_) {
      if (!s.in_use) continue;
      switch (s.state) {
      case State::ADDR:        advance_addr(s);        break;
      case State::READ_ISSUE:  advance_read_issue(s);  break;
      case State::READ_GATHER: advance_read_gather(s); break;
      case State::COMPUTE:     advance_compute(s);     break;
      case State::WRITE_ISSUE: advance_write_issue(s); break;
      case State::DONE:        free_slot(s);           break;
      }
    }

    // 3) Drain the ingresses' fragments into free slots (round-robin per trunk).
    drain_req_in();

    // 4) Each ingress turns one aperture word into a fragment step.
    for (uint32_t p = 0; p < kTrunkPorts; ++p) {
      tick_ingress(p);
    }

    // 5) Answer the steers' flush requests once no complete fragment is left.
    tick_flush();

    // perf
    bool stalled = false;
    for (auto& s : slots_) {
      if (s.in_use && (s.state == State::READ_GATHER ||
                       s.state == State::READ_ISSUE ||
                       s.state == State::WRITE_ISSUE)) {
        stalled = true;
        break;
      }
    }
    if (stalled) ++perf_stats_.stall_cycles;
    perf_stats_.mem_latency += pending_mem_.size();
  }

private:
  // ── DCR-derived state (cached, recomputed on every dcr_write) ───────
  void recompute_state() {
    zbuf_baseaddr_           = uint64_t(dcrs_.read(VX_DCR_OM_ZBUF_ADDR)) << 6;
    zbuf_pitch_              = dcrs_.read(VX_DCR_OM_ZBUF_PITCH);
    zbuf_sample_stride_ = dcrs_.read(VX_DCR_OM_ZBUF_SAMPLE_STRIDE);
    depth_writemask_         = dcrs_.read(VX_DCR_OM_DEPTH_WRITEMASK) & 0x1;
    stencil_front_writemask_ = dcrs_.read(VX_DCR_OM_STENCIL_WRITEMASK) & 0xffff;
    stencil_back_writemask_  = dcrs_.read(VX_DCR_OM_STENCIL_WRITEMASK) >> 16;
    stencil_writeen_ = (depth_stencil_.stencil_enabled(false) && (stencil_front_writemask_ & 0xff)) || (depth_stencil_.stencil_enabled(true) && (stencil_back_writemask_ & 0xff));

    // In an owned draw early-Z has tested every fragment in primitive order and
    // written its depth: the OM writes no depth, an opaque attachment re-tests
    // read-only with the relaxed function (it settles the colour order of
    // out-of-order arrivals), a blended one ignores the re-test, and occlusion
    // is counted on arrival. A draw that also merges in primitive order has no
    // out-of-order arrivals, so the OM runs no depth test and reads no depth.
  #if VX_CFG_RASTER_EARLYZ_ENABLED
    const uint32_t depth_func = dcrs_.read(VX_DCR_OM_DEPTH_FUNC);
    const bool depth_d24 = !depth_stencil_.depth_float() && !depth_stencil_.depth_d16() && !depth_stencil_.depth_s8();
    const bool stencil = depth_stencil_.stencil_enabled(false) || depth_stencil_.stencil_enabled(true);
    const EarlyZMode ez = earlyz_mode(dcrs_.read(VX_DCR_OM_EARLYZ_SAFE), depth_d24, depth_func,
                                      depth_writemask_, stencil);
    ez_owns_ = ez.owns;
    if (ez.ordered) {
      depth_writemask_ = false;
      depth_stencil_.disable_depth();
    } else if (ez_owns_) {
      depth_writemask_ = false;
      depth_stencil_.set_depth_func(earlyz_relaxed_func(depth_func));
    }
  #else
    ez_owns_ = false;
  #endif

    for (uint32_t rt = 0; rt < VX_OM_MAX_RT; ++rt) {
      cbuf_baseaddr_[rt] = uint64_t(dcrs_.read(rt, VX_DCR_OM_CBUF_ADDR)) << 6;
      cbuf_pitch_[rt]    = dcrs_.read(rt, VX_DCR_OM_CBUF_PITCH);
      cbuf_sample_stride_[rt] = dcrs_.read(rt, VX_DCR_OM_CBUF_SAMPLE_STRIDE);
      cbuf_format_[rt] = dcrs_.read(rt, VX_DCR_OM_CBUF_FORMAT);
#ifndef VX_CFG_EXT_OM_SRGB_ENABLE
      // OM_SRGB (misa ext bit 18) not built: the colour port has no sRGB
      // conversion, so an SRGB8A8 attachment merges as the A8R8G8B8 bytes it
      // holds, as the device's colour port does.
      if (cbuf_format_[rt] == VX_OM_COLOR_FORMAT_SRGB8A8) {
        cbuf_format_[rt] = VX_OM_COLOR_FORMAT_A8R8G8B8;
      }
#endif
      cbuf_bpp_[rt] = gfx_sw::om_color_bpp(cbuf_format_[rt]);
      uint32_t cbuf_writemask = dcrs_.read(rt, VX_DCR_OM_CBUF_WRITEMASK) & 0xf;
      cbuf_writemask_[rt] = (((cbuf_writemask >> 0) & 0x1) * 0x000000ff)
                          | (((cbuf_writemask >> 1) & 0x1) * 0x0000ff00)
                          | (((cbuf_writemask >> 2) & 0x1) * 0x00ff0000)
                          | (((cbuf_writemask >> 3) & 0x1) * 0xff000000);
      color_read_[rt]  = (cbuf_writemask != 0xf);
      color_write_[rt] = (cbuf_writemask != 0x0);
      // The merger stores only its own formats, and writes a packed 16-bit
      // texel whole, so it takes one only with every stored channel or none.
      const uint32_t fmt = cbuf_format_[rt];
      const uint32_t stored = (fmt == VX_OM_COLOR_FORMAT_R5G6B5) ? 0x7u : 0xfu;
      const bool packed = (fmt == VX_OM_COLOR_FORMAT_R5G6B5 || fmt == VX_OM_COLOR_FORMAT_A1R5G5B5);
      const uint32_t m = cbuf_writemask & stored;
      cbuf_ff_ok_[rt] = gfx_sw::om_ff_color_format(fmt) && (!packed || m == 0 || m == stored);
    }
  }

  // Same-pixel R-M-W interlock: a real ROP serialises fragments that touch the
  // same (x,y) so the depth/colour read-modify-write of one fragment is visible
  // to the next. OM runs up to kInflight slots concurrently, so two same-pixel
  // fragments could otherwise both READ stale depth before either WRITES, and
  // the last write would win by slot scheduling rather than submit order.
  //
  static uint32_t pixel_hash(uint32_t x, uint32_t y) {
    return ((y & 0x7) << 3) | (x & 0x7);
  }

  // A fragment of a draw that reads the destination back (a depth/stencil
  // test, a blend, or a partial colour writemask) is a read-modify-write and
  // takes part in the interlock; a write-only fragment goes straight to the
  // write port and neither holds nor waits for a pixel.
  bool is_rmw(uint32_t rt) const {
    const bool depth_enabled = depth_stencil_.depth_enabled();
    const bool ds_enable = depth_enabled || depth_stencil_.stencil_enabled(false)
                        || depth_stencil_.stencil_enabled(true);
    const bool ds_writeen = (depth_enabled && depth_writemask_) || stencil_writeen_;
    const bool ds_color_writeen = ds_writeen || (ds_enable && (color_write_[rt] || (occ_enable_ && !ez_owns_)));
    const bool blend_writeen = blender_[rt].enabled() && color_write_[rt];
    return ds_color_writeen || blend_writeen || (color_write_[rt] && color_read_[rt]);
  }

  // The compare is on the pixel's 8x8-tile hash bucket, not the exact
  // coordinate: two pixels alias only across tiles and an alias costs a
  // stall, never a wrong result. A slot holds its buckets until its last write
  // has issued: the request port is in order, so a later read stays behind it.
  // Returns true if `cand` covers a bucket an in-flight slot still owns.
  bool collides_with_inflight(const OmReq& cand) const {
    for (uint32_t s = 0; s < slots_.size(); ++s) {
      if (!slots_[s].in_use || !slots_[s].rmw) continue;
      const OmReq& other = slots_[s].req;
      for (uint32_t a = 0; a < VX_CFG_NUM_THREADS; ++a) {
        if (!(cand.tmask_bits & (1u << a))) continue;
        for (uint32_t b = 0; b < VX_CFG_NUM_THREADS; ++b) {
          if (!(other.tmask_bits & (1u << b))) continue;
          if (pixel_hash(cand.pos_x[a], cand.pos_y[a])
           == pixel_hash(other.pos_x[b], other.pos_y[b])) {
            return true;
          }
        }
      }
    }
    return false;
  }

  // ── Stage: ACCEPT (drain per-core inputs into free slots) ───────────
  // vx_om_export arrives as an aperture ADDRESS, not a position: recovering
  // (x, y, face) needs the aperture DCRs, which are cluster state. This is the
  // model of the OM's ingress -- the core-side unit deliberately does not
  // have the OM's DCRs, so the decode belongs here.
  //
  // The encoding is shift-only (the pitch is padded to a power of two), so this
  // is bit-slicing, not division:
  //     one-word record:   offset = ((face << ybits | y) << xbits | x) << record_shift
  //     colour+depth pair: offset = (y << xbits | x) << record_shift, with the
  //                        attachment and face in the depth word
  //     float pair:        offset = (((rt << 1 | face) << ybits | y) << xbits | x)
  //                        << record_shift, the depth word all depth
  // Under 4x multisampling a record names one sample k, carried as column x*4 + k:
  // in the depth word of a colour+depth pair, else in the address between y and
  // the face.
  static_assert(VX_OM_DEPTH_WORD_RT_SHIFT >= VX_OM_DEPTH_BITS && (1u << (VX_OM_DEPTH_WORD_FACE_SHIFT - VX_OM_DEPTH_WORD_RT_SHIFT)) >= VX_OM_MAX_RT && VX_OM_DEPTH_WORD_FACE_SHIFT < VX_OM_DEPTH_WORD_SAMPLE_SHIFT && VX_OM_DEPTH_WORD_SAMPLE_SHIFT + 2 <= 32, "depth word fields overlap");
  void decode_aperture(OmReq& req) const {
    uint32_t xbits = dcrs_.read(VX_DCR_OM_APERTURE_XBITS);
    uint32_t ybits = dcrs_.read(VX_DCR_OM_APERTURE_YBITS);
    uint32_t shift = dcrs_.read(VX_DCR_OM_APERTURE_RECORD_SHIFT);
    const bool pair = (shift == 3);
    const bool depth_float = depth_stencil_.depth_float();
    const uint32_t sbits = msaa() ? kMsaaSampleBits : 0u;
    bool rt_seen = false;
    req.rt = 0;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!(req.tmask_bits & (uint64_t(1) << t))) continue;
      uint64_t off = req.addr[t] - uint64_t(VX_MEM_OM_BASE_ADDR);
      uint64_t rec = off >> shift;
      const uint32_t x = uint32_t(rec & ((1ull << xbits) - 1));
      // A 4x column holds the pixel's x in all but its sample bits.
      assert((x >> (VX_OM_DIM_BITS - sbits)) == 0 && "OM: 4x fragment column past the position field");
      req.pos_y[t] = uint32_t((rec >> xbits) & ((1ull << ybits) - 1));
      const uint32_t smask = (1u << sbits) - 1;
      uint32_t sample = 0;
      if (!pair || depth_float) {
        sample = uint32_t(rec >> (xbits + ybits)) & smask;
        req.face[t] = uint8_t((rec >> (xbits + ybits + sbits)) & 0x1);
      }
      if (!pair) {
        req.pos_x[t] = (x << sbits) | sample;
        if (!depth_float) {
          req.depth[t] &= (1u << VX_OM_DEPTH_BITS) - 1;
        }
        continue;
      }
      uint32_t rt;
      if (depth_float) {
        rt = uint32_t(rec >> (xbits + ybits + sbits + 1)) & (VX_OM_MAX_RT - 1);
      } else {
        const uint32_t word = req.depth[t];
        req.face[t] = uint8_t((word >> VX_OM_DEPTH_WORD_FACE_SHIFT) & 0x1);
        req.depth[t] = word & ((1u << VX_OM_DEPTH_BITS) - 1);
        rt = (word >> VX_OM_DEPTH_WORD_RT_SHIFT) & (VX_OM_MAX_RT - 1);
        sample = (word >> VX_OM_DEPTH_WORD_SAMPLE_SHIFT) & smask;
      }
      req.pos_x[t] = (x << sbits) | sample;
      // The attachment names the whole record, so every lane of one export
      // must agree.
      assert((!rt_seen || rt == req.rt) && "OM: one export spans two colour attachments");
      req.rt  = rt;
      rt_seen = true;
    }
    __unused(rt_seen);
    // Several attachments share one depth attachment, so a fragment covering
    // them exports once per attachment and each export runs the depth/stencil
    // test. The repeats only agree if the test writes nothing back.
    assert((req.rt == 0 || !depth_writemask_)
           && "OM: colour attachment exported while the depth write is enabled");
    assert((req.rt == 0 || dcrs_.read(VX_DCR_OM_STENCIL_WRITEMASK) == 0)
           && "OM: colour attachment exported while the stencil write is enabled");
    // A one-word record holds colour or depth, never both. Which one is stated
    // twice and by two different producers: the host writes it as a DCR, the
    // shader encodes it in the export. This is the only place that holds both,
    // and a disagreement writes the wrong buffer with no other symptom.
    if (shift != 3) {
      uint32_t depth_only = dcrs_.read(VX_DCR_OM_APERTURE_DEPTH_ONLY);
      assert((req.export_mask & 0x3) == (depth_only ? 0x2u : 0x1u)
             && "OM: aperture record shape disagrees with the export mask");
      __unused(depth_only);
    }
    req.from_aperture = false;   // decoded; downstream sees an ordinary request
  }

  // ── Stage: INGRESS ─────────────────────────────────────────────────
  // The bypass path widens a word store into a line store whose byteen selects
  // the words, and the LSU merges the lanes that share a line, so a beat can
  // carry several records; it is drained a word per cycle, low to high, which is
  // also colour before depth within a record. In two-word mode a colour word
  // only opens its record; the depth word completes it and forms the fragment.
  void tick_ingress(uint32_t p) {
    auto &in = ingress_.at(p);
    auto &ch = simobject_->aperture_in.at(p);
    if (ch.empty() || in.frags.size() >= kIngressDepth) {
      return;
    }
    auto &beat = ch.peek();
    VX_ASSERT(beat.is_write(), "OM: read of the aperture -- nothing answers it");
    if (!in.draining) {
      in.word_rem = 0;
      for (uint32_t w = 0; w < kApertureWords; ++w) {
        if ((beat.byteen >> (4 * w)) & 0xf) {
          in.word_rem |= uint64_t(1) << w;
        }
      }
      VX_ASSERT(in.word_rem != 0, "OM: an aperture beat with no word enabled");
    }
    uint32_t w = __builtin_ctzll(in.word_rem);
    in.word_rem &= in.word_rem - 1;
    in.draining = (in.word_rem != 0);
    uint64_t byte_addr = (beat.addr & ~uint64_t(kApertureLine - 1)) + 4 * w;
    uint32_t word = 0;
    std::memcpy(&word, beat.data->data() + (byte_addr & (kApertureLine - 1)), 4);
    uint64_t uuid = beat.uuid;
    // the exporting warp, {core, wid}: the hart id less its thread bits
    uint32_t warp = beat.hart_id >> log2ceil(VX_CFG_NUM_THREADS);
    if (!in.draining) {
      ch.pop();
    }

    const bool pair = (dcrs_.read(VX_DCR_OM_APERTURE_RECORD_SHIFT) == 3);
    uint64_t off = byte_addr - uint64_t(VX_MEM_OM_BASE_ADDR);
    OmReq frag;
    frag.uuid = uuid;
    frag.tmask_bits = 1;
    frag.from_aperture = true;
    if (pair) {
      auto key = std::make_pair(off >> 3, warp);
      uint64_t rec = key.first;
      if ((off & 0x4) == 0) {
        bool fresh = in.open.emplace(key, word).second;
        VX_ASSERT(fresh, "OM: a colour word reopened an open record");
        // the ingress hold table cannot fill: every thread of the socket's
        // issue slots holds at most one open record
        VX_ASSERT(in.open.size() <= kMaxOpen, "OM: more open records than the ingress table holds");
        return;
      }
      auto it = in.open.find(key);
      VX_ASSERT(it != in.open.end(), "OM: a depth word without its colour word");
      frag.addr[0] = uint64_t(VX_MEM_OM_BASE_ADDR) + (rec << 3);
      frag.color[0] = it->second;
      frag.depth[0] = word;
      frag.export_mask = 0x3;
      in.open.erase(it);
    } else {
      bool depth_only = (dcrs_.read(VX_DCR_OM_APERTURE_DEPTH_ONLY) != 0);
      frag.addr[0] = byte_addr;
      (depth_only ? frag.depth[0] : frag.color[0]) = word;
      frag.export_mask = depth_only ? 0x2 : 0x1;
    }
    in.frags.emplace_back(cycle_ + kIngressLatency, frag);
  }

  // The OM side of the graphics flush: a steer holds its trunk's flush token
  // until the OM side is flushed. Each round serves the steers holding a token
  // when it starts: it waits until no complete fragment is left in the OM, so
  // the ocache's flush tokens queue behind its writes, then flushes the ocache
  // (one token per OM input, an acquire and release, system scope when a
  // served token orders beyond the device) and releases those steers. A
  // half-received record is not waited for: its depth word can sit behind the
  // held token.
  void tick_flush() {
#if VX_CFG_RASTER_EARLYZ_ENABLED
    while (!simobject_->earlyz_wr_busy_in.empty()) {
      earlyz_wr_busy_ = simobject_->earlyz_wr_busy_in.pop();
    }
#endif
    for (uint32_t p = 0; p < kTrunkPorts; ++p) {
      auto &ch = simobject_->flush_req_in.at(p);
      if (!ch.empty()) {
        ingress_.at(p).flush_req = true;
        ingress_.at(p).flush_op = ch.peek();
        ch.pop();
      }
    }
    switch (omf_state_) {
    case Omf::Idle: {
      bool sys = false;
      for (uint32_t p = 0; p < kTrunkPorts; ++p) {
        auto &in = ingress_.at(p);
        in.flush_round = in.flush_req;
        if (in.flush_req) {
          sys |= (in.flush_op & (VX_FENCE_SYS | VX_FENCE_IO)) != 0;
          omf_state_ = Omf::Drain;
        }
      }
      omf_sys_ = sys;
      break;
    }
    case Omf::Drain:
      // Early-Z writes depth on ocache inputs that carry no flush token.
      if (earlyz_wr_busy_) {
        return;
      }
      for (auto &s : slots_) {
        if (s.in_use) {
          return;
        }
      }
      for (auto &in : ingress_) {
        if (!in.frags.empty()) {
          return;
        }
      }
      omf_sent_ = 0;
      omf_done_ = 0;
      omf_state_ = Omf::Flush;
      break;
    case Omf::Flush: {
      for (uint32_t i = 0; i < kOcacheNumReqs; ++i) {
        auto &req_ch = simobject_->ocache_req_out.at(i);
        if ((omf_sent_ & (1u << i)) || req_ch.full()) {
          continue;
        }
        MemReq token;
        token.flags.flush = 1;
        token.flags.fence_op = VX_FENCE_ACQ | VX_FENCE_REL | (omf_sys_ ? VX_FENCE_SYS : 0);
        token.tag = kFlushTag;
        // the token leaves through a registered output
        req_ch.send(token, 1 + kOmDbgReqDelay);
        DT(3, simobject_->name() << " ocache-flush: " << token);
        omf_sent_ |= 1u << i;
      }
      if (omf_done_ != (1u << kOcacheNumReqs) - 1) {
        break;
      }
      // the steers' release is registered
      for (uint32_t p = 0; p < kTrunkPorts; ++p) {
        auto &in = ingress_.at(p);
        if (in.flush_round) {
          simobject_->flush_ack_out.at(p).send(true, 1);
          in.flush_req = false;
          in.flush_round = false;
        }
      }
      // the injectors re-arm once the request drops: two cycles
      omf_rearm_ = 2;
      omf_state_ = Omf::Rearm;
      break;
    }
    case Omf::Rearm:
      if (--omf_rearm_ == 0) {
        omf_state_ = Omf::Idle;
      }
      break;
    }
  }

  void drain_req_in() {
    for (uint32_t i = 0; i < kTrunkPorts; ++i) {
      uint32_t port = (rr_req_ + i) % kTrunkPorts;
      auto &frags = ingress_.at(port).frags;
      if (frags.empty() || frags.front().first > cycle_) {
        continue;
      }

      OmReq req = frags.front().second;
      if (req.from_aperture) {
        decode_aperture(req);
      }

      // Hold a same-pixel fragment until the in-flight owner retires (ROP
      // ordering); other pixels on other channels still make progress.
      // NOTE: this must run on the DECODED request -- it compares positions.
      const bool rmw = is_rmw(req.rt);
      if (rmw && collides_with_inflight(req)) continue;

      uint32_t free_slot = UINT32_MAX;
      for (uint32_t s = 0; s < slots_.size(); ++s) {
        if (!slots_[s].in_use) { free_slot = s; break; }
      }
      if (free_slot == UINT32_MAX) break; // no slot

      auto& slot = slots_[free_slot];
      slot.in_use      = true;
      slot.rmw         = rmw;
      slot.state       = State::ADDR;
      slot.req         = req;
      slot.issue_cycle = cycle_;
      slot.seq         = next_seq_++;
      for (auto& l : slot.lanes) l = LaneState{};
      frags.pop_front();
      rr_req_ = (port + 1) % kTrunkPorts;
      DT(4, simobject_->name() << " accept: uuid=" << slot.req.uuid
         << ", slot=" << free_slot);
      break;
    }
  }

  // ── Stage: ADDR — compute per-lane addresses + read/write enables ───
  void advance_addr(Slot& s) {
    bool depth_enabled    = depth_stencil_.depth_enabled();
    bool blend_enabled    = blender_[s.req.rt].enabled();
    // funct7[1:0] = {has_depth, has_colour}. A shader may export colour only
    // (the common case once early-Z owns both the depth test and the depth
    // write), depth only (z-prepass), or both. A record the fragment does not
    // carry cannot be tested or written: there is no source value for it.
    bool has_color = (s.req.export_mask & 0x1) != 0;
    bool has_depth = (s.req.export_mask & 0x2) != 0;

    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      if (!(s.req.tmask_bits & (uint64_t(1) << t))) {
        s.lanes[t].active = false;
        continue;
      }
      LaneState& l = s.lanes[t];
      l.active    = true;
      l.has_color = has_color;
      l.has_depth = has_depth;
      l.pos_x     = s.req.pos_x[t];
      l.pos_y     = s.req.pos_y[t];
      l.face      = s.req.face[t] != 0;
      l.src_color = s.req.color[t];
      l.src_depth = s.req.depth[t];

      const uint32_t zbpp = depth_stencil_.depth_stencil_word() ? 8 : zbuf_bytes();
      // The unit addresses depth a word at a time: a D16 or S8 row starts on one.
      assert(((!depth_stencil_.depth_d16() && !depth_stencil_.depth_s8()) || (zbuf_pitch_ & 3u) == 0) && "OM: a D16 or S8 depth/stencil pitch is a multiple of 4 bytes");
      // Under 4x the column is x*4 + k: pixel x of sample k's image.
      const uint32_t sbits = msaa() ? kMsaaSampleBits : 0u;
      const uint32_t px = l.pos_x >> sbits;
      const uint32_t sample = l.pos_x & ((1u << sbits) - 1);
      l.zbuf_addr_byte = zbuf_baseaddr_ + uint64_t(sample) * zbuf_sample_stride_ + uint64_t(l.pos_y) * zbuf_pitch_ + uint64_t(px) * zbpp;
      assert((!has_color || cbuf_ff_ok_[s.req.rt]) && "OM: a colour format and writemask the merger stores");
      l.cbuf_addr_byte = cbuf_baseaddr_[s.req.rt] + uint64_t(sample) * cbuf_sample_stride_[s.req.rt] + uint64_t(l.pos_y) * cbuf_pitch_[s.req.rt] + uint64_t(px) * cbuf_bpp_[s.req.rt];

      bool stencil_enabled = depth_stencil_.stencil_enabled(l.face);
      l.need_z_read = has_depth && (depth_enabled || stencil_enabled);
      l.need_s_read = l.need_z_read && depth_stencil_.depth_stencil_word();
      l.need_c_read = has_color && color_write_[s.req.rt] && (color_read_[s.req.rt] || blend_enabled);
    }
    s.state = State::READ_ISSUE;
  }

  // ── Stage: READ_ISSUE — issue MemReq{READ} for needed lane ports ────
  void advance_read_issue(Slot& s) {
    bool any_read_needed = false;
    bool all_issued      = true;

    // One transaction per ocache request port per cycle. All issuance targets
    // ocache_req_out.at(0) (a single req port), so the per-tick cap is 1. If OM
    // ever gains multiple ocache request channels, fan out across the distinct
    // channels — do NOT loop >1 request into one channel (that fabricates BW).
    uint32_t budget = 1;

    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS && budget > 0; ++t) {
      LaneState& l = s.lanes[t];
      if (!l.active) {
        continue;
      }

      const uint32_t last = l.need_s_read ? 2 : (l.need_c_read ? 1 : 0);
      if (l.need_z_read && !l.z_read_issued) {
        any_read_needed = true;
        if (try_issue_read(s, t, /*port=*/0, l.zbuf_addr_byte, last)) {
          l.z_read_issued = true;
          if (--budget == 0) {
            break;
          }
        } else {
          all_issued = false;
          break;
        }
      }
      if (l.need_c_read && !l.c_read_issued) {
        any_read_needed = true;
        if (try_issue_read(s, t, /*port=*/1, l.cbuf_addr_byte, last)) {
          l.c_read_issued = true;
          if (--budget == 0) {
            break;
          }
        } else {
          all_issued = false;
          break;
        }
      }
      if (l.need_s_read && !l.s_read_issued) {
        any_read_needed = true;
        if (try_issue_read(s, t, /*port=*/2, l.zbuf_addr_byte + 4, last)) {
          l.s_read_issued = true;
          if (--budget == 0) {
            break;
          }
        } else {
          all_issued = false;
          break;
        }
      }
    }
    // Detect "is anything still un-issued?"
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      LaneState& l = s.lanes[t];
      if (!l.active) {
        continue;
      }
      if (l.need_z_read && !l.z_read_issued) { all_issued = false; }
      if (l.need_s_read && !l.s_read_issued) {
        all_issued = false;
      }
      if (l.need_c_read && !l.c_read_issued) { all_issued = false; }
    }

    if (!any_read_needed) {
      // No reads needed — color-write-only bypass path; jump to COMPUTE.
      s.state = State::COMPUTE;
    } else if (all_issued) {
      s.state = State::READ_GATHER;
    }
  }

  // The colour port hands a lane's read, or its write, to the memory scheduler as one
  // request of three slots -- depth, colour, D32F_S8 stencil -- which, with one
  // ocache port, are three batches sent a cycle apart in that order up to the
  // last live one. A dead batch before it still takes its cycle (a colour-only
  // request takes two), and no other request is sent until this one is.
  // The slot's port number is its batch index.
  bool sched_admit(const Slot &s, uint32_t lane, bool rw, uint32_t batch) {
    const uint32_t slot = uint32_t(&s - &slots_[0]);
    if (sched_open_) {
      if (slot != sched_slot_ || lane != sched_lane_ || rw != sched_rw_) {
        return false;
      }
    } else {
      sched_open_ = true;
      sched_slot_ = slot;
      sched_lane_ = lane;
      sched_rw_ = rw;
      sched_batch_ = 0;
      sched_at_ = std::max(cycle_, sched_next_);
    }
    return cycle_ >= sched_at_ + (batch - sched_batch_);
  }

  void sched_sent(uint32_t batch, uint32_t last_batch) {
    sched_next_ = cycle_ + 1;
    if (batch >= last_batch) {
      sched_open_ = false;
    } else {
      sched_batch_ = batch + 1;
      sched_at_ = cycle_ + 1;
    }
  }

  // ── Try to issue a read MemReq for (slot, lane, port). ──────────────
  // Returns true if sent, false if backpressured.
  bool try_issue_read(Slot &s, uint32_t lane, uint8_t port, uint64_t byte_addr,
                      uint32_t last_batch) {
    auto& req_ch = simobject_->ocache_req_out.at(0);
    if (!sched_admit(s, lane, false, port) || req_ch.full()) {
      return false;
    }

    uint64_t cl_addr = byte_addr & kOcacheLineMask;
    uint32_t off     = uint32_t(byte_addr - cl_addr);

    MemReq mreq;
    mreq.addr  = cl_addr;
    mreq.op    = MemOp::LD;
    mreq.tag = next_mem_tag_++ & (kFlushTag - 1);
    mreq.hart_id   = s.req.tag;
    mreq.uuid  = s.req.uuid;

    PendingFill pf;
    pf.slot     = (uint32_t)(&s - &slots_[0]);
    pf.lane     = uint8_t(lane);
    pf.port     = port;
    pf.byte_off = off;
    pending_mem_[mreq.tag] = pf;

    req_ch.send(mreq, req_ch.latency() + kOmDbgReqDelay);
    sched_sent(port, last_batch);
    ++perf_stats_.mem_reads;
    return true;
  }

  // ── Drain ocache responses → fill per-lane buffers ──────────────────
  void drain_mem_rsp() {
    // One response per port per cycle (each channel in ocache_rsp_in is a port).
    for (uint32_t i = 0; i < kOcacheNumReqs; ++i) {
      auto &ch = simobject_->ocache_rsp_in.at(i);
      if (ch.empty()) continue;
      auto& rsp = ch.peek();
      if (rsp.tag == kFlushTag) {
        omf_done_ |= 1u << i;
        ch.pop();
        continue;
      }
      auto it = pending_mem_.find(uint32_t(rsp.tag));
      if (it == pending_mem_.end()) {
        ch.pop();
        continue;
      }
      const PendingFill pf = it->second;
      pending_mem_.erase(it);

      Slot& s = slots_[pf.slot];
      LaneState& l = s.lanes[pf.lane];

      uint32_t v = 0;
      if (rsp.data) {
        std::memcpy(&v, rsp.data->data() + pf.byte_off, pf.port == 1 ? cbuf_bpp_[s.req.rt] : (pf.port == 0 ? zbuf_bytes() : 4));
      }
      if (pf.port == 0) {
        // A D16 texel widens to the 24-bit key, high byte replicated, and has
        // no stencil; an S8 texel is the stencil field alone; a float depth is
        // compared as its key.
        l.dst_depthstencil = depth_stencil_.depth_d16()     ? ((v << 8) | (v >> 8))
                             : depth_stencil_.depth_s8()    ? (v << VX_OM_DEPTH_BITS)
                             : depth_stencil_.depth_float() ? gfx_sw::om_float_depth_key(v)
                                                            : v;
        l.z_arrived        = true;
      } else if (pf.port == 2) {
        l.dst_stencil = v & 0xff;
        l.s_arrived = true;
      } else {
        l.dst_color_raw = v;
        l.dst_color = gfx_sw::om_decode_color(cbuf_format_[s.req.rt], v);
        l.c_arrived = true;
      }
      ch.pop();
    }
  }

  // ── Stage: READ_GATHER — wait for all needed responses ──────────────
  void advance_read_gather(Slot& s) {
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      const LaneState& l = s.lanes[t];
      if (!l.active) {
        continue;
      }
      if (l.need_z_read && !l.z_arrived) {
        return;
      }
      if (l.need_s_read && !l.s_arrived) {
        return;
      }
      if (l.need_c_read && !l.c_arrived) {
        return;
      }
    }
    s.state = State::COMPUTE;
  }

  // ── Stage: COMPUTE — run DS test + blend, decide writes ─────────────
  void advance_compute(Slot& s) {
    bool depth_enabled = depth_stencil_.depth_enabled();
    bool blend_enabled = blender_[s.req.rt].enabled();

    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      LaneState& l = s.lanes[t];
      if (!l.active) {
        continue;
      }

      bool stencil_enabled = l.has_depth && depth_stencil_.stencil_enabled(l.face);
      bool ds_active = l.has_depth && depth_enabled;
      ds_active = ds_active || stencil_enabled;

      const bool stencil_word = depth_stencil_.depth_stencil_word();
      uint32_t merged = 0, stencil_result = 0;
      if (stencil_word) {
        l.ds_pass = !ds_active || depth_stencil_.test_split(l.face, l.src_depth, l.dst_depthstencil,
                                                            l.dst_stencil, &stencil_result);
        merged = l.src_depth;
      } else {
        l.ds_pass = !ds_active || depth_stencil_.test(l.face, l.src_depth, l.dst_depthstencil, &merged);
      }
      l.merged_depthstencil = merged;
      if (ez_owns_ && blend_enabled) {
        l.ds_pass = true; // early-Z's decision is final
      }

      l.blended_color = (blend_enabled && l.ds_pass)
                      ? blender_[s.req.rt].blend(l.src_color, l.dst_color)
                      : l.src_color;

      // Decide writes. A D32F word is all depth.
      const bool depth_float = depth_stencil_.depth_float();
      uint32_t stencil_writemask = l.face ? stencil_back_writemask_ : stencil_front_writemask_;
      uint32_t ds_writemask =
          ((l.has_depth && depth_enabled && l.ds_pass && depth_writemask_)
               ? (depth_float ? 0xffffffffu : OM_DEPTH_MASK)
               : 0u) |
          ((stencil_enabled && !depth_float) ? (uint32_t(stencil_writemask) << VX_OM_DEPTH_BITS) : 0u);
      if (stencil_word) {
        // A texel is written back when any stencil write is on or the depth
        // test passed with depth writes on. Its stencil word goes out with a
        // stencil write, its depth word only with a new depth, so a stencil-only
        // update leaves the stored float exactly as it was.
        const bool fire = l.has_depth && (stencil_writeen_ || (depth_enabled && depth_writemask_ && l.ds_pass));
        const uint32_t s_writemask = stencil_writemask & 0xff;
        l.need_s_write = fire && s_writemask != 0;
        if (l.need_s_write) {
          l.s_write_value = (l.dst_stencil & ~s_writemask) | (stencil_result & s_writemask);
        }
        const bool depth_write = l.has_depth && depth_enabled && depth_writemask_ && l.ds_pass;
        ds_writemask = depth_write ? 0xffffffffu : 0u;
        merged = depth_write ? l.src_depth : l.dst_depthstencil;
        l.merged_depthstencil = merged;
      }

      l.need_z_write = (ds_writemask != 0);
      if (l.need_z_write) {
        l.z_write_value = (l.dst_depthstencil & ~ds_writemask)
                        | (l.merged_depthstencil & ds_writemask);
      }

      // A fragment covering several colour attachments is merged once per
      // attachment, each time with the same test result; attachment zero is
      // always among them, so only that merge counts. Early-Z's survivors are
      // counted as they arrive.
      if (occ_enable_ && s.req.rt == 0 && (l.ds_pass || ez_owns_)) {
        ++occ_count_;
      }

      l.need_c_write = l.has_color && color_write_[s.req.rt] && l.ds_pass;
      if (l.need_c_write) {
        // If color_read_ is false (writemask == 0xf), dst_color is unread —
        // the whole texel is written and the merge is a no-op.
        l.c_write_value = gfx_sw::om_merge_color(cbuf_format_[s.req.rt], l.dst_color_raw,
                                                 l.dst_color, l.blended_color,
                                                 cbuf_writemask_[s.req.rt]);
      }
    }
    s.state = State::WRITE_ISSUE;
  }

  // ── Stage: WRITE_ISSUE — emit per-lane writes (rate-limited) ────────
  void advance_write_issue(Slot& s) {
    bool all_done    = true;

    // One write per ocache request port per cycle. If OM ever gains multiple
    // ocache request channels, fan out across distinct channels — do NOT loop
    // >1 request into one channel (that fabricates BW).
    uint32_t budget = 1;

    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS && budget > 0; ++t) {
      LaneState& l = s.lanes[t];
      if (!l.active) {
        continue;
      }

      const uint32_t last = l.need_s_write ? 2 : (l.need_c_write ? 1 : 0);
      if (l.need_z_write && !l.z_write_issued) {
        if (try_issue_write(s, t, /*port=*/0, l.zbuf_addr_byte, l.z_write_value, last)) {
          l.z_write_issued = true;
          if (--budget == 0) {
            break;
          }
        } else {
          all_done = false;
          break;
        }
      }
      if (l.need_c_write && !l.c_write_issued) {
        if (try_issue_write(s, t, /*port=*/1, l.cbuf_addr_byte, l.c_write_value, last)) {
          l.c_write_issued = true;
          if (--budget == 0) {
            break;
          }
        } else {
          all_done = false;
          break;
        }
      }
      if (l.need_s_write && !l.s_write_issued) {
        if (try_issue_write(s, t, /*port=*/2, l.zbuf_addr_byte + 4, l.s_write_value, last)) {
          l.s_write_issued = true;
          if (--budget == 0) {
            break;
          }
        } else {
          all_done = false;
          break;
        }
      }
    }

    // Re-scan for un-issued writes.
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      const LaneState& l = s.lanes[t];
      if (!l.active) {
        continue;
      }
      if (l.need_z_write && !l.z_write_issued) {
        all_done = false;
      }
      if (l.need_s_write && !l.s_write_issued) {
        all_done = false;
      }
      if (l.need_c_write && !l.c_write_issued) {
        all_done = false;
      }
    }

    if (!all_done)
      return;  // still issuing writes

    // Writes are posted: the ocache acknowledges none (the OM sets no write
    // response attribute), and a later same-pixel read enters the in-order
    // request port behind them, so the slot retires once they are issued.
    s.state = State::DONE;
  }

  // The RTL's writes leave in admission order. Slots reach the scheduler in
  // any order, so a write waits while an older slot that may still write one
  // of the lane's pixel buckets has not issued all its writes: a fragment the
  // OM does not interlock (a write bypass) then cannot overtake an older one.
  bool write_in_order(const Slot& s, uint32_t lane) const {
    const uint32_t hash = pixel_hash(s.req.pos_x[lane], s.req.pos_y[lane]);
    for (const auto& o : slots_) {
      if (!o.in_use || o.state == State::DONE || o.seq >= s.seq) continue;
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        if ((o.req.tmask_bits & (1u << t))
         && pixel_hash(o.req.pos_x[t], o.req.pos_y[t]) == hash) {
          return false;
        }
      }
    }
    return true;
  }

  // ── Issue a 4-byte write at byte_addr. Software RMW already merged. ─
  bool try_issue_write(Slot &s, uint32_t lane, uint8_t port,
                       uint64_t byte_addr, uint32_t value, uint32_t last_batch) {
    auto& req_ch = simobject_->ocache_req_out.at(0);
    if (!write_in_order(s, lane) || !sched_admit(s, lane, true, port) || req_ch.full()) {
      return false;
    }

    uint64_t cl_addr = byte_addr & kOcacheLineMask;
    uint32_t off     = uint32_t(byte_addr - cl_addr);

    MemReq mreq;
    mreq.addr   = cl_addr;
    mreq.op     = MemOp::ST;
    mreq.tag = next_mem_tag_++ & (kFlushTag - 1);
    mreq.hart_id    = s.req.tag;
    mreq.uuid   = s.req.uuid;
    // A D32F_S8 stencil write touches only the stencil byte of its word, and a
    // colour write the attachment's texel.
    const uint32_t bytes = (port == 2) ? 1u : (port == 1 ? cbuf_bpp_[s.req.rt] : zbuf_bytes());
    mreq.byteen = uint64_t((1u << bytes) - 1u) << off;
    if (port == 0 && depth_stencil_.depth_d16()) {
      value = (value & OM_DEPTH_MASK) >> 8; // the key's top 16 bits
    } else if (port == 0 && depth_stencil_.depth_s8()) {
      value >>= VX_OM_DEPTH_BITS;
    } else if (port == 0 && depth_stencil_.depth_float()) {
      value = gfx_sw::om_float_depth_from_key(value);
    }

    auto blk = make_mem_block();
    std::memcpy(blk->data() + off, &value, bytes);
    mreq.data   = blk;

    req_ch.send(mreq, req_ch.latency() + kOmDbgReqDelay);
    sched_sent(port, last_batch);
    ++perf_stats_.mem_writes;
    return true;
  }

  // 4x multisampling (VX_DCR_OM_SAMPLES).
  bool msaa() const {
    return dcrs_.read(VX_DCR_OM_SAMPLES) == kMsaaSamples;
  }

  // Bytes of the depth/stencil word a port-0 access moves.
  uint32_t zbuf_bytes() const {
    return depth_stencil_.depth_d16() ? 2u : depth_stencil_.depth_s8() ? 1u
                                                                       : 4u;
  }

  void free_slot(Slot& s) {
    DT(4, simobject_->name() << " complete: uuid=" << s.req.uuid
       << ", latency=" << (cycle_ - s.issue_cycle));
    s.in_use = false;
    s.rmw    = false;
    s.state  = State::ADDR;
    for (auto& l : s.lanes) l = LaneState{};
  }

  // ── Members ──────────────────────────────────────────────────────────
  OmCore*                                   simobject_;
  OMDCRS                          dcrs_;
  DepthTencil                     depth_stencil_;
  // One blender per colour attachment; the depth/stencil test is shared.
  Blender                         blender_[VX_OM_MAX_RT];

  // DCR-derived cache (recomputed on every dcr_write).
  uint64_t  cbuf_baseaddr_[VX_OM_MAX_RT]  = {};
  uint32_t  cbuf_pitch_[VX_OM_MAX_RT]     = {};
  uint32_t cbuf_sample_stride_[VX_OM_MAX_RT] = {};
  uint32_t cbuf_format_[VX_OM_MAX_RT] = {};
  uint32_t cbuf_bpp_[VX_OM_MAX_RT] = {};
  bool cbuf_ff_ok_[VX_OM_MAX_RT] = {};
  uint32_t  cbuf_writemask_[VX_OM_MAX_RT] = {};
  bool      color_read_[VX_OM_MAX_RT]     = {};
  bool      color_write_[VX_OM_MAX_RT]    = {};
  uint64_t  zbuf_baseaddr_   = 0;
  uint32_t  zbuf_pitch_      = 0;
  uint32_t zbuf_sample_stride_ = 0;
  bool      depth_writemask_ = false; // the OM's own depth write
  bool      ez_owns_ = false;
  bool      earlyz_wr_busy_ = false;  // an early-Z depth write is on its way
  uint32_t  stencil_front_writemask_ = 0;
  uint32_t  stencil_back_writemask_  = 0;
  bool stencil_writeen_ = false; // some face writes stencil

  std::vector<Slot>                         slots_;
  std::vector<Ingress> ingress_;
  std::unordered_map<uint32_t, PendingFill> pending_mem_;
  uint32_t                                  next_mem_tag_ = 0;
  uint32_t                                  rr_req_ = 0;
  uint64_t                                  next_seq_ = 0;
  Omf omf_state_ = Omf::Idle;
  bool omf_sys_ = false;  // a served token orders beyond the device
  uint32_t omf_sent_ = 0; // OM inputs whose ocache flush token is sent
  uint32_t omf_done_ = 0; // OM inputs whose ocache flush token is answered
  uint32_t omf_rearm_ = 0;
  uint64_t                                  cycle_;
  // The memory scheduler's batch walk (sched_admit).
  bool sched_open_ = false;
  bool sched_rw_ = false;
  uint32_t sched_slot_ = 0;
  uint32_t sched_lane_ = 0;
  uint32_t sched_batch_ = 0;
  uint64_t sched_at_ = 0;
  uint64_t sched_next_ = 0;
  OmCore::PerfStats                         perf_stats_;
  // Device state rather than launch state: a launch resets the unit, these
  // survive it.
  bool occ_enable_ = false;
  uint32_t occ_count_ = 0;
};

// ════════════════════════════════════════════════════════════════════
// OmCore — wrappers
// ════════════════════════════════════════════════════════════════════

OmCore::OmCore(const SimContext &ctx, const char *name, Cluster *cluster)
    : SimObject<OmCore>(ctx, name)
    , aperture_in(this, kTrunkPorts, 2)
    , flush_req_in(this, kTrunkPorts, 2)
#if VX_CFG_RASTER_EARLYZ_ENABLED
    , earlyz_wr_busy_in(this, 2)
#endif
    , flush_ack_out(this, kTrunkPorts)
    , ocache_req_out(this, kOcacheNumReqs)
    , ocache_rsp_in(this, kOcacheNumReqs, 2) {
  __unused(cluster);
  impl_ = new Impl(this);
}

OmCore::~OmCore() {
  delete impl_;
}

void OmCore::on_reset() { impl_->reset(); }
void OmCore::on_tick()  { impl_->tick(); }

int OmCore::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

uint32_t OmCore::occ_count() const {
  return impl_->occ_count();
}

const OmCore::PerfStats& OmCore::perf_stats() const {
  return impl_->perf_stats();
}

bool OmCore::holds_work() const {
  return impl_->busy();
}
