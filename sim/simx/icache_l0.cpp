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

#include "icache_l0.h"
#include "debug.h"
#include <algorithm>
#include <cstring>

using namespace vortex;

IcacheL0::IcacheL0(const SimContext &ctx, const char *name, uint32_t lines, uint32_t beats)
    : SimObject<IcacheL0>(ctx, name)
    , CoreReqIn(this, 2)
    , CoreRspOut(this)
    , MemReqOut(this)
    , MemRspIn(this, 2)
    , idx_bits_(log2ceil(lines))
    , beat_bits_(log2ceil(beats))
    , beat_mask_((1u << beats) - 1)
    , lines_(lines)
    , lru_(lines / 2) {
  assert(ispow2(lines) && lines >= 4);
  assert(ispow2(beats) && beats <= 16);
}

void IcacheL0::on_reset() {
  for (auto &l : lines_) {
    l = Line();
    l.bvalid = beat_mask_;
  }
  std::fill(lru_.begin(), lru_.end(), 0);
  fill_valid_ = false;
  held_valid_ = false;
  seq_left_ = 0;
}

void IcacheL0::flush() {
  for (auto &l : lines_) {
    l.valid = false;
  }
}

// a beat's L1 read; its tag carries the fetch's tag and whether the beat
// answers it, the way and the beat
void IcacheL0::send_beat(const MemReq &req, uint64_t line, uint32_t beat, uint32_t idx, bool fwd) {
  MemReq mreq;
  mreq.addr = line * VX_CFG_L1_LINE_SIZE + beat * (VX_CFG_L1_LINE_SIZE >> beat_bits_);
  mreq.tag = (((((fwd ? req.tag : 0) << 1) | (fwd ? 1 : 0)) << idx_bits_ | idx) << beat_bits_) | beat;
  mreq.hart_id = req.hart_id;
  mreq.uuid = req.uuid;
  MemReqOut.send(mreq, 1);
}

// A hit's response and a miss's L1 requests leave the cycle after the fetch
// arrives, and a beat is handled in the cycle it arrives.
void IcacheL0::on_tick() {
  this->latch_fill();
  uint32_t nlines = lines_.size();
  uint32_t nsets = nlines / 2;
  // the fetch's beat goes to the fetch first; the others do not use it
  bool beat_valid = fill_valid_;
  bool fwd = beat_valid && ((fill_.tag >> (beat_bits_ + idx_bits_)) & 1);
  bool fill_valid = beat_valid && fwd;
  bool out_free = !CoreRspOut.full();

  // a miss's other beats leave one a cycle, and the next miss waits for them
  bool seq_busy = (seq_left_ != 0);
  if (seq_busy && !MemReqOut.full()) {
    this->send_beat(seq_req_, seq_line_, seq_beat_, seq_idx_, false);
    seq_beat_ = (seq_beat_ + 1) & ((1u << beat_bits_) - 1);
    --seq_left_;
  }

  // the fetch: a hit answers it; a miss asks the L1 for its line, the fetch's
  // beat first, into its set's lru way, or the other while that one has beats
  // in flight; with both in flight it waits. The fetch is the held one, else
  // the request port's; one the lookup does not take is held off the port, and
  // the port waits while a held one leaves.
  bool miss_fire = false;
  uint32_t r_set = 0;
  uint32_t r_vidx = 0;
  uint32_t r_beat = 0;
  uint64_t r_line = 0;
  if (held_valid_ || !CoreReqIn.empty()) {
    const MemReq req = held_valid_ ? held_ : CoreReqIn.peek();
    bool r_take = false;
    r_line = req.addr / VX_CFG_L1_LINE_SIZE;
    r_set = r_line & (nsets - 1);
    r_beat = (req.addr % VX_CFG_L1_LINE_SIZE) / (VX_CFG_L1_LINE_SIZE >> beat_bits_);
    bool line_hit = false;
    uint32_t r_hway = 0;
    for (uint32_t w = 0; w < 2; ++w) {
      auto &l = lines_.at(r_set * 2 + w);
      if (l.valid && l.tag == r_line) {
        line_hit = true;
        r_hway = w;
      }
    }
    auto &l = lines_.at(r_set * 2 + r_hway);
    bool hit = line_hit && ((l.bvalid >> r_beat) & 1);
    uint32_t lru = lru_.at(r_set);
    uint32_t r_vway = this->pend(lines_.at(r_set * 2 + lru)) ? (lru ^ 1) : lru;
    r_vidx = r_set * 2 + r_vway;
    if (hit) {
      if (!fill_valid && out_free) {
        lru_.at(r_set) = r_hway ^ 1;
        // the memory block holding the fetch, filled from the line's bytes in it
        auto data = std::make_shared<mem_block_t>();
        data->fill(0);
        uint64_t blk = req.addr & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
        uint64_t base = std::max(blk, r_line * VX_CFG_L1_LINE_SIZE);
        uint64_t end = std::min(blk + VX_CFG_MEM_BLOCK_SIZE, (r_line + 1) * VX_CFG_L1_LINE_SIZE);
        std::memcpy(data->data() + (base - blk), l.data.data() + (base % VX_CFG_L1_LINE_SIZE), end - base);
        MemRsp rsp(req.tag, req.hart_id, req.uuid, data);
        CoreRspOut.send(rsp, 1);
        DT(3, this->name() << " hit: addr=0x" << std::hex << req.addr << ", tag=0x" << req.tag << std::dec);
        r_take = true;
      }
    } else if (!line_hit && !this->pend(lines_.at(r_vidx)) && !seq_busy && !MemReqOut.full()) {
      this->send_beat(req, r_line, r_beat, r_vidx, true);
      DT(3, this->name() << " miss: addr=0x" << std::hex << req.addr << ", tag=0x" << req.tag << std::dec);
      if (beat_bits_ != 0) {
        seq_left_ = (1u << beat_bits_) - 1;
        seq_beat_ = (r_beat + 1) & ((1u << beat_bits_) - 1);
        seq_line_ = r_line;
        seq_idx_ = r_vidx;
        seq_req_ = req;
      }
      lru_.at(r_set) = r_vway ^ 1;
      miss_fire = true;
      r_take = true;
    }
    if (held_valid_) {
      held_valid_ = !r_take;
    } else if (r_take) {
      CoreReqIn.pop();
    } else {
      held_ = CoreReqIn.pop();
      held_valid_ = true;
    }
  }

  // the beat: installed while its way is still allocated (a flush clears it);
  // the fetch's is passed to the fetch
  if (beat_valid && (!fwd || out_free)) {
    uint32_t i_beat = fill_.tag & ((1u << beat_bits_) - 1);
    uint32_t i_idx = (fill_.tag >> beat_bits_) & (nlines - 1);
    auto &l = lines_.at(i_idx);
    assert(!((l.bvalid >> i_beat) & 1) && "a beat returned that was not requested");
    assert(fill_.data && "an icache response carries its line");
    if (l.valid) {
      // the beat's bytes sit at their offset in the memory block it returns
      uint32_t beat_size = VX_CFG_L1_LINE_SIZE >> beat_bits_;
      uint64_t beat_addr = l.tag * VX_CFG_L1_LINE_SIZE + i_beat * beat_size;
      std::memcpy(l.data.data() + i_beat * beat_size, fill_.data->data() + (beat_addr % VX_CFG_MEM_BLOCK_SIZE), beat_size);
    }
    l.bvalid |= (1u << i_beat);
    if (fwd) {
      MemRsp out(fill_.tag >> (beat_bits_ + idx_bits_ + 1), fill_.hart_id, fill_.uuid, fill_.data);
      CoreRspOut.send(out, 1);
    }
    fill_valid_ = false;
  }

  if (miss_fire) {
    auto &l = lines_.at(r_vidx);
    l.valid = true;
    l.bvalid = 0;
    l.tag = r_line;
  }
}

void IcacheL0::latch_fill() {
  if (!fill_valid_ && !MemRspIn.empty()) {
    fill_ = MemRspIn.peek();
    fill_valid_ = true;
    MemRspIn.pop();
  }
}
