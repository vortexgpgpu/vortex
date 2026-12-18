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
#include <cstring>
#include <deque>
#include <unordered_map>

using namespace vortex;

namespace {

constexpr uint64_t kLineMask = ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);

// The buffers share one LMEM port. Buffer IDs, in priority order:
//   0 .. VX_CFG_NUM_TCU_BLOCKS-1   → abuf[b]
//   VX_CFG_NUM_TCU_BLOCKS          → bbuf
//   VX_CFG_NUM_TCU_BLOCKS + 1      → cbuf (TMEM builds)
#ifdef VX_CFG_TCU_TMEM_ENABLE
constexpr uint32_t kNumBuffers = VX_CFG_NUM_TCU_BLOCKS + 2;
#else
constexpr uint32_t kNumBuffers = VX_CFG_NUM_TCU_BLOCKS + 1;
#endif
constexpr uint32_t kAOffset    = 0;
constexpr uint32_t kBOffset    = VX_CFG_NUM_TCU_BLOCKS;
[[maybe_unused]] constexpr uint32_t kCOffset = VX_CFG_NUM_TCU_BLOCKS + 1;

struct Buffer {
  std::deque<TcuTbuf::LmemRead> pending_;
  std::unordered_map<uint32_t, uint64_t> inflight_;   // tag → line
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  // tag → the K-slices a gather read returns on that port
  std::unordered_map<uint32_t, TcuTbuf::LmemRead> gathers_;
#endif
  std::unordered_map<uint64_t, std::shared_ptr<mem_block_t>> lines_;
  bool     rsp_seen_ = false;   // a response arrived this cycle
  uint32_t next_tag_ = 0;
  uint64_t reads_ = 0;
  uint32_t max_inflight_ = 1;
  uint64_t done_ = 0;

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

  const mem_block_t *line(uint64_t line_addr) const {
    auto it = lines_.find(line_addr & kLineMask);
    return (it == lines_.end()) ? nullptr : it->second.get();
  }

  // A response still in flight for an abandoned fill finds no tag and is dropped.
  void invalidate() {
    pending_.clear();
    inflight_.clear();
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    gathers_.clear();
#endif
    lines_.clear();
    done_ = 0;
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
          auto git = b.gathers_.find(it->first);
          if (git != b.gathers_.end()) {
            this->take_gather(b, git->second, *r.data);
            b.gathers_.erase(git);
          } else
#endif
              if (r.data) {
            b.lines_[it->second] = r.data;
          }
          b.inflight_.erase(it);
          ++b.done_;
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
    // returns. The single-read B and copy paths issue the cycle after.
    for (uint32_t p = 0; p < LMEM_PORTS; ++p) {
      if (simobject_->lmem_req_out.at(p).size() != 0) {
        return;
      }
    }
    for (uint32_t s = 0; s < kNumBuffers; ++s) {
      auto& b = bufs_.at(s);
      if (b.pending_.empty() || b.inflight_.size() >= b.max_inflight_) {
        continue;
      }
      if ((s == kBOffset || s == kCOffset) && b.rsp_seen_ && b.max_inflight_ == 1) {
        continue;
      }
      this->issue(s, b);
      break;
    }
  }

private:
  void issue(uint32_t source, Buffer& b) {
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    if (b.pending_.front().slice_bytes != 0) {
      this->issue_gather(source, b);
      return;
    }
#endif
    auto &lines = b.pending_.front().addrs;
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
  // Send a gather read: the bank row of every bank a K-slice lies in, over all
  // the ports in the same cycle.
  void issue_gather(uint32_t source, Buffer &b) {
    constexpr uint32_t kRowBytes = LocalMem::DMA_ROW_SIZE;
    constexpr uint32_t kPortBytes = LocalMem::DMA_PORT_BYTES;
    constexpr uint32_t kWordBytes = VX_CFG_XLEN / 8;
    for (uint32_t p = 0; p < LMEM_PORTS; ++p) {
      if (simobject_->lmem_req_out.at(p).full()) {
        return;
      }
    }
    auto read = std::move(b.pending_.front());
    b.pending_.pop_front();
    for (uint32_t p = 0; p < LMEM_PORTS; ++p) {
      auto rows = make_mem_block();
      std::memset(rows->data(), 0, rows->size());
      LmemRead slices;
      slices.slice_bytes = read.slice_bytes;
      for (uint64_t addr : read.addrs) {
        uint32_t off = addr % kRowBytes;
        if (off / kPortBytes != p) {
          continue;
        }
        uint64_t row = (addr - VX_MEM_LMEM_BASE_ADDR) / kRowBytes;
        for (uint32_t w = 0; w < read.slice_bytes; w += kWordBytes) {
          std::memcpy(rows->data() + (off + w) % kPortBytes, &row, kWordBytes);
        }
        slices.addrs.push_back(addr);
      }
      uint32_t sub_tag = (b.next_tag_++) & kSubTagMask;
      MemReq m(MemOp::LD, read.addrs.front(), rows, /*byteen*/ ~uint64_t(0),
               pack_tag(source, sub_tag), /*hart_id*/ 0, /*uuid*/ 0);
      m.flags.local = 1;
      simobject_->lmem_req_out.at(p).send(m, 1);
      b.inflight_[sub_tag] = read.addrs.front() & kLineMask;
      b.gathers_[sub_tag] = std::move(slices);
    }
    DT(3, simobject_->name() << " " << this->buf_name(source)
                             << ": gather_req addr=0x" << std::hex << read.addrs.front() << std::dec
                             << ", slices=" << read.addrs.size());
    ++b.reads_;
  }

  // Put a gather response's K-slices in the lines they belong to.
  static void take_gather(Buffer &b, const LmemRead &read, const mem_block_t &data) {
    for (uint64_t addr : read.addrs) {
      auto &line = b.lines_[addr & kLineMask];
      if (!line) {
        line = make_mem_block();
      }
      std::memcpy(line->data() + (addr & ~kLineMask),
                  data.data() + addr % LocalMem::DMA_PORT_BYTES, read.slice_bytes);
    }
  }
#endif

  std::string buf_name(uint32_t source) const {
    if (source == kBOffset) {
      return "bbuf";
    }
    if (source > kBOffset) {
      return "cbuf";
    }
    return "abuf" + std::to_string(source - kAOffset);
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

void TcuTbuf::prefetch_b(std::vector<LmemRead> reads) {
  auto &b = impl_->buf(kBOffset);
  for (auto &r : reads) {
    b.pending_.push_back(std::move(r));
  }
}

uint64_t TcuTbuf::done_b() const { return impl_->buf(kBOffset).done_; }

bool TcuTbuf::filling_a(uint32_t b) const { return impl_->buf(kAOffset + b).filling(); }
bool TcuTbuf::filling_b() const           { return impl_->buf(kBOffset).filling(); }

const mem_block_t *TcuTbuf::line_a(uint32_t b, uint64_t line_addr) const {
  return impl_->buf(kAOffset + b).line(line_addr);
}
const mem_block_t *TcuTbuf::line_b(uint64_t line_addr) const {
  return impl_->buf(kBOffset).line(line_addr);
}

#ifdef VX_CFG_TCU_TMEM_ENABLE
void TcuTbuf::fill_c(std::vector<LmemRead> reads) {
  impl_->buf(kCOffset).fill(std::move(reads));
}
uint64_t TcuTbuf::done_c() const { return impl_->buf(kCOffset).done_; }
bool TcuTbuf::filling_c() const { return impl_->buf(kCOffset).filling(); }
std::shared_ptr<mem_block_t> TcuTbuf::read_c(uint64_t line_addr) const {
  return impl_->buf(kCOffset).read(line_addr);
}
#endif

void TcuTbuf::invalidate_a(uint32_t b) { impl_->buf(kAOffset + b).invalidate(); }
void TcuTbuf::invalidate_b()           { impl_->buf(kBOffset).invalidate(); }

uint64_t TcuTbuf::reads() const { return impl_->reads(); }
