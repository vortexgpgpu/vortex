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
#include <iostream>

using namespace vortex;

namespace {

constexpr bool kShortMode = (VX_CFG_SB_SHORT_TABLE_SIZE != 0);
// A table that covers every register is direct-mapped: the per-register bits,
// as the RTL builds it (VX_scoreboard_table).
constexpr bool kTableCovers = (uint64_t(VX_CFG_SB_TABLE_SIZE) * VX_CFG_SB_TABLE_SECTOR >= MAX_NUM_REGS);
constexpr bool kTableMode = (VX_CFG_SB_TABLE_SIZE != 0) && (kShortMode || !kTableCovers);
// Sectored table entries: an aligned block of kSector registers, a pending
// bit each.
constexpr uint32_t kSector = VX_CFG_SB_TABLE_SECTOR;
constexpr bool kSectored = (kSector > 1);

// Registers an instruction writes: its destination, or its register group.
uint32_t dst_count(const instr_trace_t* trace) {
#ifdef WB_GROUP_ENABLE
  return trace->dst_cnt;
#else
  __unused(trace);
  return 1;
#endif
}

// Whether a table holds `capacity` entries (a parameter, so that a zero-sized
// table's comparison is not folded into a warning).
template <typename Table>
bool at_capacity(const Table& table, size_t capacity) {
  return table.size() >= capacity;
}

}

Scoreboard::Scoreboard(const SimContext& ctx, const char* name)
  : SimObject<Scoreboard>(ctx, name)
  , in_use_regs_(VX_CFG_NUM_WARPS)
  , in_use_fcsr_(VX_CFG_NUM_WARPS, 0)
  , in_use_fflags_acc_(VX_CFG_NUM_WARPS, 0)
  , tables_(VX_CFG_NUM_WARPS)
  , short_tables_(VX_CFG_NUM_WARPS) {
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
  for (auto& table : tables_) {
    table.clear();
  }
  for (auto& table : short_tables_) {
    table.clear();
  }
  owners_.clear();
  commit_counts_.clear();
  pending_releases_.clear();
}

void Scoreboard::table_remove(table_t& table, const RegOpd& reg) {
  if (kSectored) {
    auto it = sector_entry(table, reg);
    uint64_t bit = uint64_t(1) << (reg.idx & (kSector - 1));
    if (it == table.end() || (it->pending & bit) == 0) {
      std::cerr << "*** table write without a pending bit: " << reg << std::endl;
      std::abort();
    }
    it->pending &= ~bit;
    if (it->pending == 0) {
      table.erase(it);
    }
    return;
  }
  auto it = std::find_if(table.begin(), table.end(), [&reg](const entry_t& e) {
    return e.reg.type == reg.type && e.reg.idx == reg.idx;
  });
  if (it == table.end()) {
    std::cerr << "*** table write without an entry: " << reg << std::endl;
    std::abort();
  }
  table.erase(it);
}

Scoreboard::table_t::iterator Scoreboard::sector_entry(table_t& table, const RegOpd& reg) {
  uint32_t base = reg.idx & ~(kSector - 1);
  return std::find_if(table.begin(), table.end(), [&](const entry_t& e) {
    return e.reg.type == reg.type && e.reg.idx == base;
  });
}

void Scoreboard::table_add(table_t& table, const instr_trace_t* trace) {
  uint32_t n = dst_count(trace);
  if (!kSectored) {
    table.push_back({trace->dst_reg, n});
    return;
  }
  auto it = sector_entry(table, trace->dst_reg);
  if (it == table.end()) {
    table.push_back({{trace->dst_reg.type, trace->dst_reg.idx & ~(kSector - 1)}, kSector});
    it = table.end() - 1;
  }
  uint32_t off = trace->dst_reg.idx - it->reg.idx;
  if (off + n > kSector) {
    std::cerr << "*** a write crosses a table sector: " << trace->dst_reg << " +" << n << std::endl;
    std::abort();
  }
  for (uint32_t k = 0; k < n; ++k) {
    uint64_t bit = uint64_t(1) << (off + k);
    if (it->pending & bit) {
      std::cerr << "*** a write over a pending register: " << trace->dst_reg << std::endl;
      std::abort();
    }
    it->pending |= bit;
  }
}

bool Scoreboard::sector_live(const table_t& table, const RegOpd& reg) {
  uint32_t base = reg.idx & ~(kSector - 1);
  return kSectored && std::any_of(table.begin(), table.end(), [&](const entry_t& e) {
    return e.reg.type == reg.type && e.reg.idx == base;
  });
}

void Scoreboard::on_tick() {
  uint64_t now = SimPlatform::instance().cycles();
  while (!pending_releases_.empty() && pending_releases_.front().due <= now) {
    auto& r = pending_releases_.front();
    if (r.fcsr != 0) {
      if (r.fcsr & Instr::FCSR_FFLAGS_ACC) {
        assert(in_use_fflags_acc_.at(r.wid) > 0);
        --in_use_fflags_acc_.at(r.wid);
      }
      in_use_fcsr_.at(r.wid) &= ~(r.fcsr & ~Instr::FCSR_FFLAGS_ACC);
    } else {
      owners_.erase(get_reg_id(r.reg, r.wid));
      in_use_regs_.at(r.wid).at((int)r.reg.type).reset(r.reg.idx);
      switch (r.track) {
      case Track::Bits:
        break;
      case Track::Table:
        table_remove(tables_.at(r.wid), r.reg);
        break;
      case Track::Short:
        table_remove(short_tables_.at(r.wid), r.reg);
        break;
      }
    }
    pending_releases_.pop_front();
  }
}

Scoreboard::OpClass Scoreboard::op_class(const instr_trace_t* trace) {
  switch (trace->fu_type) {
  case FUType::ALU:
    if (auto mdv = std::get_if<MdvType>(&trace->op_type)) {
      switch (*mdv) {
      case MdvType::DIV:
      case MdvType::DIVU:
      case MdvType::REM:
      case MdvType::REMU:
        return kAluDiv;
      default:
        break;
      }
    }
    return kAluShort;
  case FUType::FPU:
    if (auto fpu = std::get_if<FpuType>(&trace->op_type)) {
      if (*fpu == FpuType::FDIV || *fpu == FpuType::FSQRT) {
        return kFpuDiv;
      }
    }
    return kFpuShort;
  case FUType::LSU:
    return kLsu;
  case FUType::SFU:
    if (std::holds_alternative<CsrType>(trace->op_type)
     || std::holds_alternative<WctlType>(trace->op_type)) {
      return kCsr;
    }
    return kSfu;
#ifdef VX_CFG_EXT_TCU_ENABLE
  case FUType::TCU:
    return kTcu;
#endif
  default:
    std::abort();
  }
}

Scoreboard::Track Scoreboard::track_of(const instr_trace_t* trace) {
  if (kShortMode && !is_long(trace)) {
    return Track::Short;
  }
  if (kTableMode) {
    return Track::Table;
  }
  return Track::Bits;
}

bool Scoreboard::bits_busy(const instr_trace_t* trace) const {
  auto& regs = in_use_regs_.at(trace->wid);
  if (trace->wb) {
    assert(trace->dst_reg.type != RegType::None);
    for (uint32_t k = 0, n = dst_count(trace); k < n; ++k) {
      if (regs.at((int)trace->dst_reg.type).test(trace->dst_reg.idx + k)) {
        return true;
      }
    }
  }
  for (uint32_t i = 0; i < trace->src_regs.size(); ++i) {
    auto& src = trace->src_regs[i];
    if (src.type != RegType::None && regs.at((int)src.type).test(src.idx)) {
      return true;
    }
  }
  return false;
}

bool Scoreboard::entry_hit(const entry_t& e, const instr_trace_t* trace) {
  // covers: register r lies in the entry's range
  auto in_range = [&](const RegOpd& r) {
    return e.reg.type == r.type && r.idx >= e.reg.idx && r.idx < e.reg.idx + e.cnt;
  };
  // a sectored entry: the register's own write in flight
  auto covers = [&](const RegOpd& r) {
    return in_range(r) && (!kSectored || ((e.pending >> (r.idx - e.reg.idx)) & 1) != 0);
  };
  if (trace->wb) {
    for (uint32_t k = 0, n = dst_count(trace); k < n; ++k) {
      if (covers({trace->dst_reg.type, trace->dst_reg.idx + k})) {
        return true;
      }
    }
  }
  for (uint32_t i = 0; i < trace->src_regs.size(); ++i) {
    if (trace->src_regs[i].type != RegType::None && covers(trace->src_regs[i])) {
      return true;
    }
  }
  return false;
}

Scoreboard::Block Scoreboard::table_block(const table_t& table, const instr_trace_t* trace) {
  for (auto& e : table) {
    if (entry_hit(e, trace)) {
      return Block::Dependency;
    }
  }
  return Block::None;
}

bool Scoreboard::table_full(const instr_trace_t* trace) const {
  if (!trace->wb) {
    return false;
  }
  switch (track_of(trace)) {
  case Track::Table:
    return !sector_live(tables_.at(trace->wid), trace->dst_reg)
        && at_capacity(tables_.at(trace->wid), VX_CFG_SB_TABLE_SIZE);
  case Track::Short:
    return !sector_live(short_tables_.at(trace->wid), trace->dst_reg)
        && at_capacity(short_tables_.at(trace->wid), VX_CFG_SB_SHORT_TABLE_SIZE);
  default:
    return false;
  }
}

Scoreboard::Block Scoreboard::blocked(const instr_trace_t* trace) const {
  auto& instr = *trace->instr_ptr;
  if (in_use_fcsr_.at(trace->wid) & (instr.fcsr_reads() | instr.fcsr_writes())) {
    return Block::Fcsr;
  }
  if ((in_use_fflags_acc_.at(trace->wid) > 0) && (instr.fcsr_reads() & Instr::FCSR_FFLAGS_ACC)) {
    return Block::Fcsr;
  }
  if ((in_use_fflags_acc_.at(trace->wid) >= kFflagsAccMax) && (instr.fcsr_writes() & Instr::FCSR_FFLAGS_ACC)) {
    return Block::Fcsr;
  }
  if (!kTableMode && !kShortMode) {
    return this->bits_busy(trace) ? Block::Dependency : Block::None;
  }
  // The hardware sees the tables only.
  auto block = table_block(short_tables_.at(trace->wid), trace);
  if (block == Block::None) {
    block = table_block(tables_.at(trace->wid), trace);
  }
  if (block != Block::None) {
    return block;
  }
  if (this->table_full(trace)) {
    return Block::TableFull;
  }
  return Block::None;
}

void Scoreboard::count_stall(Block cause, const instr_trace_t* trace) {
  switch (cause) {
  case Block::Dependency:
    ++stats_.dep_stalls;
    if (!this->bits_busy(trace)) {
      ++stats_.false_dep_stalls;
    }
    break;
  case Block::TableFull:
    if (track_of(trace) == Track::Short) {
      ++stats_.short_full_stalls;
    } else {
      ++stats_.table_full_stalls;
    }
    break;
  default:
    break;
  }
}

std::vector<Scoreboard::reg_use_t> Scoreboard::get_uses(instr_trace_t* trace) const {
  std::vector<reg_use_t> out;
  auto add = [&](const RegOpd& r) {
    if (in_use_regs_.at(trace->wid).at((int)r.type).test(r.idx)) {
      auto owner = owners_.at(get_reg_id(r, trace->wid));
      out.push_back({r.type, r.idx, owner->fu_type, owner->op_type, owner->uuid});
    }
  };
  if (trace->wb) {
    assert(trace->dst_reg.type != RegType::None);
    for (uint32_t k = 0, n = dst_count(trace); k < n; ++k) {
      add({trace->dst_reg.type, trace->dst_reg.idx + k});
    }
  }
  for (uint32_t i = 0; i < trace->src_regs.size(); ++i) {
    if (trace->src_regs[i].type != RegType::None) {
      add(trace->src_regs[i]);
    }
  }
  return out;
}

void Scoreboard::check_hazards(const instr_trace_t* trace) const {
  if (!VX_CFG_SB_HAZARD_CHECK_ENABLED || !this->bits_busy(trace)) {
    return;
  }
  // The owners' traces may have retired: name the registers only.
  auto& regs = in_use_regs_.at(trace->wid);
  std::cerr << "*** " << this->name() << " missed hazard: " << *trace
            << " issues while it names a register with a write in flight:";
  if (trace->wb) {
    for (uint32_t k = 0, n = dst_count(trace); k < n; ++k) {
      RegOpd r{trace->dst_reg.type, trace->dst_reg.idx + k};
      if (regs.at((int)r.type).test(r.idx)) {
        std::cerr << " rd " << r;
      }
    }
  }
  for (uint32_t i = 0; i < trace->src_regs.size(); ++i) {
    auto& r = trace->src_regs[i];
    if (r.type != RegType::None && regs.at((int)r.type).test(r.idx)) {
      std::cerr << " rs" << i << " " << r;
      auto owner = owners_.at(get_reg_id(r, trace->wid));
      std::cerr << " (written by " << *owner << ")";
    }
  }
  std::cerr << std::endl;
  this->dump_tables(std::cerr, trace->wid);
  std::abort();
}

void Scoreboard::reserve(instr_trace_t* trace) {
  this->check_hazards(trace);
  if (!trace->wb) {
    return;
  }
  auto& regs = in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type);
  for (uint32_t k = 0, n = dst_count(trace); k < n; ++k) {
    RegOpd r{trace->dst_reg.type, trace->dst_reg.idx + k};
    uint32_t reg_id = get_reg_id(r, trace->wid);
    regs.set(r.idx);
    assert(k != 0 || owners_.count(reg_id) == 0);
    owners_[reg_id] = trace;
  }
  switch (track_of(trace)) {
  case Track::Bits:
    break;
  case Track::Table: {
    auto& table = tables_.at(trace->wid);
    table_add(table, trace);
    stats_.table_peak = std::max<uint32_t>(stats_.table_peak, table.size());
    break;
  }
  case Track::Short: {
    auto& table = short_tables_.at(trace->wid);
    table_add(table, trace);
    stats_.short_peak = std::max<uint32_t>(stats_.short_peak, table.size());
    break;
  }
  }
}

void Scoreboard::release(instr_trace_t* trace) {
  uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
  assert(trace->wb);
  assert(in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).test(trace->dst_reg.idx));
  assert(owners_.count(reg_id) != 0);
  commit_counts_.erase(reg_id);
  uint64_t due = SimPlatform::instance().cycles() + kReleaseDelay;
  // The first register frees the instruction's entry; a wide load's other
  // registers clear their reference bits (and, sectored, their pending bits).
  pending_releases_.push_back({trace->wid, trace->dst_reg, 0, due, track_of(trace)});
  for (uint32_t k = 1, n = dst_count(trace); k < n; ++k) {
    pending_releases_.push_back({trace->wid, {trace->dst_reg.type, trace->dst_reg.idx + k}, 0, due,
                                 kSectored ? track_of(trace) : Track::Bits});
  }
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
                               SimPlatform::instance().cycles() + kReleaseDelay, Track::Bits});
  this->tick_wake();
}

bool Scoreboard::commit_packet(instr_trace_t* trace) {
  uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
  auto& n = commit_counts_[reg_id];
  ++n;
  if (n >= trace->num_pkts) {
    // All packets committed; release() will erase the counter entry.
    return true;
  }
  return false;
}

void Scoreboard::dump_tables(std::ostream& os, uint32_t wid) const {
  if (!kTableMode) {
    return;
  }
  auto dump = [&](const char* name, const table_t& table) {
    os << name << "={";
    for (auto& e : table) {
      os << " " << e.reg << "+" << e.cnt;
      if (kSectored) {
        os << " pending=0x" << std::hex << e.pending << std::dec;
      }
    }
    os << " }" << std::endl;
  };
  dump("table", tables_.at(wid));
  dump("short", short_tables_.at(wid));
}
