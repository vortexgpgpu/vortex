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

#include "scoreboard.h"
#include <algorithm>

using namespace vortex;

Scoreboard::Scoreboard(const SimContext &ctx, const char *name)
    : SimObject<Scoreboard>(ctx, name)
    , in_use_regs_(VX_CFG_NUM_WARPS)
    , in_use_fcsr_(VX_CFG_NUM_WARPS, 0)
    , in_use_fflags_acc_(VX_CFG_NUM_WARPS, 0)
    , release_gen_(VX_CFG_NUM_WARPS, 0)
    , owners_(VX_CFG_NUM_WARPS << RegOpd::ID_BITS, nullptr)
    , commit_counts_(VX_CFG_NUM_WARPS << RegOpd::ID_BITS, 0) {
  for (auto& in_use_reg : in_use_regs_) {
    in_use_reg.resize((int)RegType::Count);
  }
  this->on_reset();
}

Scoreboard::~Scoreboard() {
}

void Scoreboard::on_reset() {
  for (auto& in_use_reg : in_use_regs_) {
    for (auto& mask : in_use_reg) {
      mask.reset();
    }
  }
  std::fill(in_use_fcsr_.begin(), in_use_fcsr_.end(), 0);
  std::fill(in_use_fflags_acc_.begin(), in_use_fflags_acc_.end(), 0);
  std::fill(owners_.begin(), owners_.end(), nullptr);
  std::fill(commit_counts_.begin(), commit_counts_.end(), 0);
  pending_releases_.clear();
  for (auto &gen : release_gen_) {
    ++gen;
  }
}

void Scoreboard::on_tick() {
  uint64_t now = SimPlatform::instance().cycles();
  while (!pending_releases_.empty() && pending_releases_.front().due <= now) {
    auto& r = pending_releases_.front();
    ++release_gen_.at(r.wid);
    if (r.fcsr != 0) {
      if (r.fcsr & Instr::FCSR_FFLAGS_ACC) {
        assert(in_use_fflags_acc_.at(r.wid) > 0);
        --in_use_fflags_acc_.at(r.wid);
      }
      in_use_fcsr_.at(r.wid) &= ~(r.fcsr & ~Instr::FCSR_FFLAGS_ACC);
    } else {
      owners_[get_reg_id(r.reg, r.wid)] = nullptr;
      in_use_regs_.at(r.wid).at((int)r.reg.type).reset(r.reg.idx);
    }
    pending_releases_.pop_front();
  }
}

bool Scoreboard::in_use(instr_trace_t* trace) const {
  auto& instr = *trace->instr_ptr;
  if (in_use_fcsr_.at(trace->wid) & (instr.fcsr_reads() | instr.fcsr_writes())) {
    return true;
  }
  if ((in_use_fflags_acc_.at(trace->wid) > 0) && (instr.fcsr_reads() & Instr::FCSR_FFLAGS_ACC)) {
    return true;
  }
  if ((in_use_fflags_acc_.at(trace->wid) >= kFflagsAccMax) && (instr.fcsr_writes() & Instr::FCSR_FFLAGS_ACC)) {
    return true;
  }
  if (trace->wb) {
    assert(trace->dst_reg.type != RegType::None);
    if (in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).test(trace->dst_reg.idx)) {
      return true;
    }
  #ifdef LSU_WIDE_ENABLE
    // a wide load's other registers
    for (uint32_t k = 1; k < trace->dst_cnt; ++k) {
      if (in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).test(trace->dst_reg.idx + k)) {
        return true;
      }
    }
  #endif
  }
  for (uint32_t i = 0; i < trace->src_regs.size(); ++i) {
    if (trace->src_regs[i].type != RegType::None) {
      if (in_use_regs_.at(trace->wid).at((int)trace->src_regs[i].type).test(trace->src_regs[i].idx)) {
        return true;
      }
    }
  }
  return false;
}

std::vector<Scoreboard::reg_use_t> Scoreboard::get_uses(instr_trace_t* trace) const {
  std::vector<reg_use_t> out;
  if (trace->wb) {
    assert(trace->dst_reg.type != RegType::None);
    if (in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).test(trace->dst_reg.idx)) {
      uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
      auto owner = owners_.at(reg_id);
      out.push_back({trace->dst_reg.type, trace->dst_reg.idx, owner->fu_type, owner->op_type, owner->uuid});
    }
  #ifdef LSU_WIDE_ENABLE
    for (uint32_t k = 1; k < trace->dst_cnt; ++k) {
      RegOpd r{trace->dst_reg.type, trace->dst_reg.idx + k};
      if (in_use_regs_.at(trace->wid).at((int)r.type).test(r.idx)) {
        auto owner = owners_.at(get_reg_id(r, trace->wid));
        out.push_back({r.type, r.idx, owner->fu_type, owner->op_type, owner->uuid});
      }
    }
  #endif
  }
  for (uint32_t i = 0; i < trace->src_regs.size(); ++i) {
    if (trace->src_regs[i].type != RegType::None) {
      if (in_use_regs_.at(trace->wid).at((int)trace->src_regs[i].type).test(trace->src_regs[i].idx)) {
        uint32_t reg_id = get_reg_id(trace->src_regs[i], trace->wid);
        auto owner = owners_.at(reg_id);
        out.push_back({trace->src_regs[i].type, trace->src_regs[i].idx, owner->fu_type, owner->op_type, owner->uuid});
      }
    }
  }
  return out;
}

void Scoreboard::reserve(instr_trace_t* trace) {
  uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
  assert(trace->wb);
  in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).set(trace->dst_reg.idx);
  assert(owners_[reg_id] == nullptr);
  owners_[reg_id] = trace;
#ifdef LSU_WIDE_ENABLE
  for (uint32_t k = 1; k < trace->dst_cnt; ++k) {
    RegOpd r{trace->dst_reg.type, trace->dst_reg.idx + k};
    in_use_regs_.at(trace->wid).at((int)r.type).set(r.idx);
    owners_[get_reg_id(r, trace->wid)] = trace;
  }
#endif
}

void Scoreboard::release(instr_trace_t* trace) {
  uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
  assert(trace->wb);
  assert(in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).test(trace->dst_reg.idx));
  assert(owners_[reg_id] != nullptr);
  commit_counts_[reg_id] = 0;
  pending_releases_.push_back({trace->wid, trace->dst_reg, 0,
                               SimPlatform::instance().cycles() + kReleaseDelay});
#ifdef LSU_WIDE_ENABLE
  for (uint32_t k = 1; k < trace->dst_cnt; ++k) {
    pending_releases_.push_back({trace->wid, {trace->dst_reg.type, trace->dst_reg.idx + k}, 0,
                                 SimPlatform::instance().cycles() + kReleaseDelay});
  }
#endif
  this->tick_wake();
}

void Scoreboard::reserve_fcsr(instr_trace_t* trace) {
  uint8_t fields = trace->instr_ptr->fcsr_writes();
  uint8_t mask = fields & ~Instr::FCSR_FFLAGS_ACC;
  assert((in_use_fcsr_.at(trace->wid) & mask) == 0);
  in_use_fcsr_.at(trace->wid) |= mask;
  if (fields & Instr::FCSR_FFLAGS_ACC) {
    assert(in_use_fflags_acc_.at(trace->wid) < kFflagsAccMax);
    ++in_use_fflags_acc_.at(trace->wid);
  }
}

void Scoreboard::release_fcsr(instr_trace_t* trace) {
  uint8_t fields = trace->instr_ptr->fcsr_writes();
  uint8_t mask = fields & ~Instr::FCSR_FFLAGS_ACC;
  __unused(mask);
  assert((in_use_fcsr_.at(trace->wid) & mask) == mask);
  if (fields & Instr::FCSR_FFLAGS_ACC) {
    assert(in_use_fflags_acc_.at(trace->wid) > 0);
  }
  pending_releases_.push_back({trace->wid, {RegType::None, 0}, fields,
                               SimPlatform::instance().cycles() + kReleaseDelay});
  this->tick_wake();
}

bool Scoreboard::commit_packet(instr_trace_t* trace) {
  uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
  auto& n = commit_counts_[reg_id];
  ++n;
  if (n >= trace->num_pkts) {
    // All packets committed; release() will clear the counter.
    return true;
  }
  return false;
}
