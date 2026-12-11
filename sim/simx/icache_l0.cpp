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

using namespace vortex;

IcacheL0::IcacheL0(const SimContext &ctx, const char *name, uint32_t lines, uint32_t beats)
    : SimObject<IcacheL0>(ctx, name)
    , CoreReqIn(this, 2)
    , CoreRspOut(this)
    , MemReqOut(this)
    , MemRspIn(this, 2)
    , set_bits_(log2ceil(lines))
    , beat_bits_(log2ceil(beats))
    , beat_mask_((1u << beats) - 1)
    , lines_(lines) {
  assert(ispow2(lines) && lines >= 2);
  assert(ispow2(beats) && beats <= 16);
}

void IcacheL0::on_reset() {
  for (auto &l : lines_) {
    l = Line();
    l.bvalid = beat_mask_;
  }
  fill_valid_ = false;
  seq_left_ = 0;
}

void IcacheL0::flush() {
  for (auto &l : lines_) {
    l.valid = false;
  }
}

// a beat's L1 read; its tag carries the fetch's tag and whether the beat
// answers it, the set and the beat
void IcacheL0::send_beat(const MemReq &req, uint64_t line, uint32_t beat, uint32_t set, bool fwd) {
  MemReq mreq;
  mreq.addr = line * VX_CFG_MEM_BLOCK_SIZE + beat * (VX_CFG_MEM_BLOCK_SIZE >> beat_bits_);
  mreq.tag = (((((fwd ? req.tag : 0) << 1) | (fwd ? 1 : 0)) << set_bits_ | set) << beat_bits_) | beat;
  mreq.hart_id = req.hart_id;
  mreq.uuid = req.uuid;
  MemReqOut.send(mreq, 1);
}

// A hit's response and a miss's L1 requests leave the cycle after the fetch
// arrives, and a beat is handled in the cycle it arrives.
void IcacheL0::on_tick() {
  this->latch_fill();
  uint32_t nsets = lines_.size();
  // the fetch's beat goes to the fetch first; the others do not use it
  bool beat_valid = fill_valid_;
  bool fwd = beat_valid && ((fill_.tag >> (beat_bits_ + set_bits_)) & 1);
  bool fill_valid = beat_valid && fwd;
  bool out_free = !CoreRspOut.full();

  // a miss's other beats leave one a cycle, and the next miss waits for them
  bool seq_busy = (seq_left_ != 0);
  if (seq_busy && !MemReqOut.full()) {
    uint32_t set = seq_line_ & (nsets - 1);
    this->send_beat(seq_req_, seq_line_, seq_beat_, set, false);
    seq_beat_ = (seq_beat_ + 1) & ((1u << beat_bits_) - 1);
    --seq_left_;
  }

  // the fetch: a hit answers it; a miss asks the L1 for its line, the fetch's
  // beat first, unless its set has beats in flight
  bool miss_fire = false;
  uint32_t r_set = 0;
  uint32_t r_beat = 0;
  uint64_t r_line = 0;
  if (!CoreReqIn.empty()) {
    auto &req = CoreReqIn.peek();
    r_line = req.addr / VX_CFG_MEM_BLOCK_SIZE;
    r_set = r_line & (nsets - 1);
    r_beat = (req.addr % VX_CFG_MEM_BLOCK_SIZE) / (VX_CFG_MEM_BLOCK_SIZE >> beat_bits_);
    auto &l = lines_.at(r_set);
    bool hit = l.valid && l.tag == r_line && ((l.bvalid >> r_beat) & 1);
    if (hit) {
      if (!fill_valid && out_free) {
        auto data = std::make_shared<mem_block_t>(l.data);
        MemRsp rsp(req.tag, req.hart_id, req.uuid, data);
        CoreRspOut.send(rsp, 1);
        DT(3, this->name() << " hit: addr=0x" << std::hex << req.addr << ", tag=0x" << req.tag << std::dec);
        CoreReqIn.pop();
      }
    } else if (!this->pend(l) && !seq_busy && !MemReqOut.full()) {
      this->send_beat(req, r_line, r_beat, r_set, true);
      DT(3, this->name() << " miss: addr=0x" << std::hex << req.addr << ", tag=0x" << req.tag << std::dec);
      if (beat_bits_ != 0) {
        seq_left_ = (1u << beat_bits_) - 1;
        seq_beat_ = (r_beat + 1) & ((1u << beat_bits_) - 1);
        seq_line_ = r_line;
        seq_req_ = req;
      }
      miss_fire = true;
      CoreReqIn.pop();
    }
  }

  // the beat: installed while its set is still allocated (a flush clears it);
  // the fetch's is passed to the fetch
  if (beat_valid && (!fwd || out_free)) {
    uint32_t i_beat = fill_.tag & ((1u << beat_bits_) - 1);
    uint32_t i_set = (fill_.tag >> beat_bits_) & (nsets - 1);
    auto &l = lines_.at(i_set);
    assert(!((l.bvalid >> i_beat) & 1) && "a beat returned that was not requested");
    assert(fill_.data && "an icache response carries its line");
    if (l.valid) {
      l.data = *fill_.data;
    }
    l.bvalid |= (1u << i_beat);
    if (fwd) {
      MemRsp out(fill_.tag >> (beat_bits_ + set_bits_ + 1), fill_.hart_id, fill_.uuid, fill_.data);
      CoreRspOut.send(out, 1);
    }
    fill_valid_ = false;
  }

  if (miss_fire) {
    auto &l = lines_.at(r_set);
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
