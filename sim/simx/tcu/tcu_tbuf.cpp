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

#include "tcu_tbuf.h"
#include "constants.h"
#include "debug.h"
#include "mem_block_pool.h"
#include <array>
#include <cassert>
#include <cstring>
#include <deque>
#include <unordered_map>

using namespace vortex;

namespace {

constexpr uint64_t kLineMask = ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);

// Q+1 buffers share one LMEM port. Buffer IDs, in priority order:
//   0 .. VX_CFG_NUM_TCU_BLOCKS-1   → abuf[b]
//   VX_CFG_NUM_TCU_BLOCKS          → bbuf
// and with the streaming buffers, one ID per slot:
//   kSBOffset + s                  → stream B slot s
//   kSAOffset + b * A_SLOTS + s    → stream A slot s of block b
constexpr uint32_t kAOffset    = 0;
constexpr uint32_t kBOffset    = VX_CFG_NUM_TCU_BLOCKS;
#ifdef VX_CFG_TCU_STREAM_ENABLE
constexpr uint32_t kSBOffset = VX_CFG_NUM_TCU_BLOCKS + 1;
constexpr uint32_t kSAOffset = kSBOffset + TcuTbuf::STREAM_B_SLOTS;
constexpr uint32_t kNumBuffers = kSAOffset + VX_CFG_NUM_TCU_BLOCKS * TcuTbuf::STREAM_A_SLOTS;
#else
constexpr uint32_t kNumBuffers = VX_CFG_NUM_TCU_BLOCKS + 1;
#endif

struct Buffer {
  std::deque<TcuTbuf::LmemRead> pending_;
  std::unordered_map<uint32_t, uint64_t> inflight_;   // tag → line
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  std::unordered_map<uint32_t, std::vector<uint64_t>> gather_segs_; // tag → segments
#endif
  std::unordered_map<uint64_t, std::shared_ptr<mem_block_t>> lines_;
  bool     rsp_seen_ = false;   // a response arrived this cycle
  uint32_t next_tag_ = 0;
  uint64_t reads_ = 0;
  uint32_t max_inflight_ = 1;
  uint32_t prio_ = 0;  // a streaming slot's issue order in its buffer
  uint32_t xkey_ = 0;  // a stream A slot's key against the other blocks'
  bool xpend_ = false; // ... and whether it had reads left at the cycle's start

  bool filling() const {
    return !pending_.empty() || !inflight_.empty();
  }

  void fill(std::vector<TcuTbuf::LmemRead>&& reads) {
    this->invalidate();
    for (auto& r : reads) {
      pending_.push_back(std::move(r));
    }
  }

  std::shared_ptr<mem_block_t> read(uint64_t line_addr) const {
    auto it = lines_.find(line_addr & kLineMask);
    if (it == lines_.end()) {
      return nullptr;
    }
    return it->second;
  }

  // A response still in flight for an abandoned fill finds no tag and is dropped.
  void invalidate() {
    pending_.clear();
    inflight_.clear();
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    gather_segs_.clear();
#endif
    lines_.clear();
  }

  void reset() {
    this->invalidate();
    rsp_seen_ = false;
    next_tag_ = 0;
    // reads_ survives: it backs an MPM counter, which runs from device reset.
    max_inflight_ = 1;
  }
};

// Pack the buffer ID alongside the per-buffer tag in MemReq::tag.
constexpr uint32_t kSrcShift = 16;
constexpr uint32_t kSubTagMask = (1u << kSrcShift) - 1;

inline uint32_t pack_tag(uint32_t source, uint32_t sub_tag) {
  return (source << kSrcShift) | (sub_tag & kSubTagMask);
}
inline uint32_t unpack_source(uint32_t tag)  { return tag >> kSrcShift; }
inline uint32_t unpack_sub_tag(uint32_t tag) { return tag & kSubTagMask; }

} // namespace

class TcuTbuf::Impl {
public:
  Impl(TcuTbuf* simobject) : simobject_(simobject) {}

  void reset() {
    for (auto& b : bufs_) {
      b.reset();
    }
  }

  Buffer& buf(uint32_t source) {
    return bufs_.at(source);
  }

  const Buffer& buf(uint32_t source) const {
    return bufs_.at(source);
  }

  uint64_t reads() const {
    uint64_t total = 0;
    for (auto& b : bufs_) {
      total += b.reads_;
    }
    return total;
  }

  void tick() {
    for (auto& b : bufs_) {
      b.rsp_seen_ = false;
    }

    for (auto& rsp : simobject_->lmem_rsp_in) {
      if (rsp.empty()) {
        continue;
      }
      auto& r = rsp.peek();
      uint32_t source = unpack_source(r.tag);
      if (source < kNumBuffers) {
        auto& b = bufs_.at(source);
        auto it = b.inflight_.find(unpack_sub_tag(r.tag));
        if (it != b.inflight_.end()) {
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
          auto git = b.gather_segs_.find(unpack_sub_tag(r.tag));
          if (git != b.gather_segs_.end()) {
            // each segment's bytes go to its line; the rest of the line is
            // never read
            for (uint32_t i = 0; r.data && i < git->second.size(); ++i) {
              uint64_t seg = git->second.at(i);
              auto &line = b.lines_[seg & kLineMask];
              if (!line) {
                line = make_mem_block();
              }
              std::memcpy(line->data() + (seg & (VX_CFG_MEM_BLOCK_SIZE - 1)),
                          r.data->data() + LocalMem::GATHER_SEG_BYTES * i,
                          LocalMem::GATHER_SEG_BYTES);
            }
            b.gather_segs_.erase(git);
          } else
#endif
              if (r.data) {
            b.lines_[it->second] = r.data;
          }
          b.inflight_.erase(it);
          b.rsp_seen_ = true;
          if (!b.filling()) {
            DT(3, simobject_->name() << " " << this->buf_name(source) << ": READY");
          }
        }
      }
      rsp.pop();
    }

    // The port arbiter presents one read at a time, and picks it as the
    // previous one is taken: the highest-priority buffer with reads left. A
    // fill's first read is sent in the cycle the fill starts, seen by the LMEM
    // the next. An abuf issues its next read in the cycle its previous one
    // returns; the bbuf issues it the cycle after.
    for (uint32_t p = 0; p < LMEM_PORTS; ++p) {
      if (simobject_->lmem_req_out.at(p).size() != 0) {
        return;
      }
    }
    for (uint32_t s = 0; s <= kBOffset; ++s) {
      auto& b = bufs_.at(s);
      if (b.pending_.empty() || b.inflight_.size() >= b.max_inflight_) {
        continue;
      }
      if (s == kBOffset && b.rsp_seen_ && b.max_inflight_ == 1) {
        continue;
      }
      this->issue(s, b);
      return;
    }
#ifdef VX_CFG_TCU_STREAM_ENABLE
    // A streaming buffer presents its slot of lowest priority value with
    // reads left, whatever is in flight; stream B, then stream A by block.
    // A stream A slot is held while another block's slot that had reads left
    // at the cycle's start has a lower key, or the same key in a lower block
    // (VX_tcu_tbuf sk_hold): the blocks fire together, so all their first
    // stripes of a turn go before any second.
    auto held = [&](uint32_t q, uint32_t s) {
      auto &bs = bufs_.at(s);
      for (uint32_t o = 0; o < VX_CFG_NUM_TCU_BLOCKS; ++o) {
        for (uint32_t j = 0; o != q && j < TcuTbuf::STREAM_A_SLOTS; ++j) {
          auto &bt = bufs_.at(kSAOffset + o * TcuTbuf::STREAM_A_SLOTS + j);
          if (bt.xpend_ && (bt.xkey_ < bs.xkey_ || (bt.xkey_ == bs.xkey_ && o < q))) {
            return true;
          }
        }
      }
      return false;
    };
    auto stream_pick = [&](uint32_t first, uint32_t count, int32_t q) -> int32_t {
      int32_t pick = -1;
      for (uint32_t s = first; s < first + count; ++s) {
        auto &b = bufs_.at(s);
        if (!b.pending_.empty() && !(q >= 0 && held(uint32_t(q), s)) && (pick < 0 || b.prio_ < bufs_.at(pick).prio_)) {
          pick = int32_t(s);
        }
      }
      return pick;
    };
    int32_t pick = stream_pick(kSBOffset, TcuTbuf::STREAM_B_SLOTS, -1);
    for (uint32_t q = 0; pick < 0 && q < VX_CFG_NUM_TCU_BLOCKS; ++q) {
      pick = stream_pick(kSAOffset + q * TcuTbuf::STREAM_A_SLOTS, TcuTbuf::STREAM_A_SLOTS, int32_t(q));
    }
    if (pick >= 0) {
      this->issue(uint32_t(pick), bufs_.at(pick));
    }
#endif
  }

private:
  void issue(uint32_t source, Buffer& b) {
    auto& lines = b.pending_.front();
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    if (lines.gather) {
      this->issue_gather(source, b);
      return;
    }
#endif
    uint32_t n = std::min<uint32_t>(lines.size(), LMEM_PORTS);
    for (uint32_t p = 0; p < n; ++p) {
      if (simobject_->lmem_req_out.at(p).full()) {
        return;
      }
    }
    for (uint32_t p = 0; p < n; ++p) {
      uint64_t addr = lines.at(p);
      // inflight_ is keyed by the tag as it appears on the wire, so the
      // counter must be masked here and not only inside pack_tag().
      uint32_t sub_tag = (b.next_tag_++) & kSubTagMask;
      MemReq m(MemOp::LD, addr, /*data*/nullptr, /*byteen*/0,
               pack_tag(source, sub_tag), /*hart_id*/0, /*uuid*/0);
      m.flags.local = 1;
      simobject_->lmem_req_out.at(p).send(m, 1);
      b.inflight_[sub_tag] = addr;
    }
    DT(3, simobject_->name() << " " << this->buf_name(source)
          << ": rd_req addr=0x" << std::hex << lines.front() << std::dec
          << ", lines=" << n);
    // A read wider than the port set finishes as a further read.
    if (n < lines.size()) {
      lines.erase(lines.begin(), lines.begin() + n);
    } else {
      b.pending_.pop_front();
    }
    ++b.reads_;
  }

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  // A gather read: its segments go on the channels in order,
  // GATHER_SEGS_PER_PORT to a channel, all in one access.
  void issue_gather(uint32_t source, Buffer &b) {
    constexpr uint32_t kPer = LocalMem::GATHER_SEGS_PER_PORT;
    auto &segs = b.pending_.front();
    assert(!segs.empty() && segs.size() <= LMEM_PORTS * kPer);
    uint32_t ports = (segs.size() + kPer - 1) / kPer;
    for (uint32_t p = 0; p < ports; ++p) {
      if (simobject_->lmem_req_out.at(p).full()) {
        return;
      }
    }
    for (uint32_t p = 0; p < ports; ++p) {
      uint32_t first = p * kPer;
      uint32_t count = std::min<uint32_t>(kPer, segs.size() - first);
      auto addrs = make_mem_block();
      std::vector<uint64_t> list(segs.begin() + first, segs.begin() + first + count);
      for (uint32_t i = 0; i < count; ++i) {
        std::memcpy(addrs->data() + 8 * i, &list.at(i), sizeof(uint64_t));
      }
      uint32_t sub_tag = (b.next_tag_++) & kSubTagMask;
      MemReq m(MemOp::LD, list.front(), addrs, /*byteen*/ count,
               pack_tag(source, sub_tag), /*hart_id*/ 0, /*uuid*/ 0);
      m.flags.local = 1;
      m.flags.gather = 1;
      simobject_->lmem_req_out.at(p).send(m, 1);
      b.inflight_[sub_tag] = list.front() & kLineMask;
      b.gather_segs_[sub_tag] = std::move(list);
    }
    DT(3, simobject_->name() << " " << this->buf_name(source)
                             << ": gather_req addr=0x" << std::hex << segs.front() << std::dec
                             << ", segments=" << segs.size());
    b.pending_.pop_front();
    ++b.reads_;
  }
#endif

  std::string buf_name(uint32_t source) const {
#ifdef VX_CFG_TCU_STREAM_ENABLE
    if (source >= kSAOffset) {
      uint32_t i = source - kSAOffset;
      return "sabuf" + std::to_string(i / TcuTbuf::STREAM_A_SLOTS) + "." + std::to_string(i % TcuTbuf::STREAM_A_SLOTS);
    }
    if (source >= kSBOffset) {
      return "sbbuf." + std::to_string(source - kSBOffset);
    }
#endif
    return (source == kBOffset) ? std::string("bbuf")
                                : ("abuf" + std::to_string(source - kAOffset));
  }

  TcuTbuf* simobject_;
  std::array<Buffer, kNumBuffers> bufs_;
};

TcuTbuf::TcuTbuf(const SimContext& ctx, const char* name)
  : SimObject<TcuTbuf>(ctx, name)
  , lmem_req_out(this, LMEM_PORTS)
  , lmem_rsp_in(this, LMEM_PORTS, 2)
  , impl_(new Impl(this))
{}

TcuTbuf::~TcuTbuf() { delete impl_; }

void TcuTbuf::on_reset() { impl_->reset(); }
void TcuTbuf::on_tick()  { impl_->tick(); }

void TcuTbuf::fill_a(uint32_t b, std::vector<LmemRead> reads) {
  impl_->buf(kAOffset + b).fill(std::move(reads));
}
void TcuTbuf::fill_b(std::vector<LmemRead> reads, uint32_t max_inflight) {
  auto& b = impl_->buf(kBOffset);
  b.fill(std::move(reads));
  b.max_inflight_ = max_inflight;
}

bool TcuTbuf::filling_a(uint32_t b) const { return impl_->buf(kAOffset + b).filling(); }
bool TcuTbuf::filling_b() const           { return impl_->buf(kBOffset).filling(); }

std::shared_ptr<mem_block_t> TcuTbuf::read_a(uint32_t b, uint64_t line_addr) const {
  return impl_->buf(kAOffset + b).read(line_addr);
}
std::shared_ptr<mem_block_t> TcuTbuf::read_b(uint64_t line_addr) const {
  return impl_->buf(kBOffset).read(line_addr);
}

void TcuTbuf::invalidate_a(uint32_t b) { impl_->buf(kAOffset + b).invalidate(); }
void TcuTbuf::invalidate_b()           { impl_->buf(kBOffset).invalidate(); }

#ifdef VX_CFG_TCU_STREAM_ENABLE
static uint32_t sa_id(uint32_t b, uint32_t slot) { return kSAOffset + b * TcuTbuf::STREAM_A_SLOTS + slot; }
static uint32_t sb_id(uint32_t slot) { return kSBOffset + slot; }

void TcuTbuf::stream_fill_a(uint32_t b, uint32_t slot, std::vector<LmemRead> reads, uint32_t prio) {
  auto &buf = impl_->buf(sa_id(b, slot));
  buf.fill(std::move(reads));
  buf.prio_ = prio;
  buf.xkey_ = prio;
}
void TcuTbuf::stream_fill_b(uint32_t slot, std::vector<LmemRead> reads, uint32_t prio) {
  auto &buf = impl_->buf(sb_id(slot));
  buf.fill(std::move(reads));
  buf.prio_ = prio;
}
void TcuTbuf::stream_prio_a(uint32_t b, uint32_t slot, uint32_t prio) { impl_->buf(sa_id(b, slot)).prio_ = prio; }
void TcuTbuf::stream_prio_b(uint32_t slot, uint32_t prio) { impl_->buf(sb_id(slot)).prio_ = prio; }
void TcuTbuf::stream_key_a(uint32_t b, uint32_t slot, bool live, uint32_t key) {
  auto &buf = impl_->buf(sa_id(b, slot));
  buf.xkey_ = key;
  buf.xpend_ = live && !buf.pending_.empty();
}
void TcuTbuf::stream_drop_a(uint32_t b, uint32_t slot) { impl_->buf(sa_id(b, slot)).pending_.clear(); }
void TcuTbuf::stream_drop_b(uint32_t slot) { impl_->buf(sb_id(slot)).pending_.clear(); }

bool TcuTbuf::stream_filling_a(uint32_t b, uint32_t slot) const { return impl_->buf(sa_id(b, slot)).filling(); }
bool TcuTbuf::stream_filling_b(uint32_t slot) const { return impl_->buf(sb_id(slot)).filling(); }
bool TcuTbuf::stream_inflight_a(uint32_t b, uint32_t slot) const { return !impl_->buf(sa_id(b, slot)).inflight_.empty(); }
bool TcuTbuf::stream_inflight_b(uint32_t slot) const { return !impl_->buf(sb_id(slot)).inflight_.empty(); }

std::shared_ptr<mem_block_t> TcuTbuf::stream_read_a(uint32_t b, uint32_t slot, uint64_t line_addr) const {
  return impl_->buf(sa_id(b, slot)).read(line_addr);
}
std::shared_ptr<mem_block_t> TcuTbuf::stream_read_b(uint32_t slot, uint64_t line_addr) const {
  return impl_->buf(sb_id(slot)).read(line_addr);
}
#endif

uint64_t TcuTbuf::reads() const { return impl_->reads(); }
