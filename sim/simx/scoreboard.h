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

#pragma once

#include "types.h"
#include "instr_trace.h"
#include <deque>
#include <ostream>
#include <unordered_map>
#include <vector>

namespace vortex {

// Tracks per-warp register reservations between issue and writeback.
//
// The registers with a write in flight are held as the RTL holds them
// (VX_scoreboard_table): an in-flight destination table (VX_CFG_SB_TABLE_SIZE
// entries of VX_CFG_SB_TABLE_SECTOR registers, sized from the register count
// by default), or one busy bit per register per warp when the table covers
// every register (direct-mapped) or is off. The other VX_CFG_SB_* knobs are
// SimX prototype: the hybrid adds a short-op table
// (VX_CFG_SB_SHORT_TABLE_SIZE) for the short ops, the table then holding the
// long ops only.
// A table entry holds an aligned sector of VX_CFG_SB_TABLE_SECTOR registers
// with a pending bit per register, so writes in flight to one sector (a
// fragment, a wide load, neighbouring results) share an entry.
// The per-register bits are kept in every mode as the reference: they are the
// scoreboard without a table, and with VX_CFG_SB_HAZARD_CHECK_ENABLED they
// check that the scheme in use never lets a RAW or WAW through.
class Scoreboard : public SimObject<Scoreboard> {
public:
  struct reg_use_t {
    RegType  reg_type;
    uint32_t reg_id;
    FUType   fu_type;
    OpType   op_type;
    uint64_t uuid;
  };

  // Why an instruction may not issue this cycle, for the stall counters.
  enum class Block {
    None,       // it may issue
    Fcsr,       // an FCSR field or the trap CSRs it uses are claimed
    Dependency, // a register it reads or writes has a write in flight
    TableFull,  // its write finds no free entry in its table
  };

  // Op classes (VX_CFG_SB_LONG_CLASSES has a bit per class).
  enum OpClass : uint32_t {
    kAluShort = 0, // integer, branch, multiply
    kAluDiv   = 1, // integer divide and remainder
    kFpuShort = 2, // pipelined FPU ops
    kFpuDiv   = 3, // FPU divide and square root
    kLsu      = 4,
    kSfu      = 5, // texture, transcendental, ray tracing, DXA
    kTcu      = 6,
    kCsr      = 7, // CSR and warp-control ops: SFU ops of short fixed latency
  };

  // Stall cycles by cause and table use, summed over the warps.
  struct Stats {
    uint64_t dep_stalls = 0;
    uint64_t false_dep_stalls = 0; // dependency stalls the reference bits do not see
    uint64_t table_full_stalls = 0;
    uint64_t short_full_stalls = 0;
    uint32_t table_peak = 0;
    uint32_t short_peak = 0;
  };

  Scoreboard(const SimContext& ctx, const char* name);
  ~Scoreboard();

  Block blocked(const instr_trace_t* trace) const;

  bool in_use(const instr_trace_t* trace) const {
    return this->blocked(trace) != Block::None;
  }

  // Counts a cycle in which the warp's issue candidate is blocked.
  void count_stall(Block cause, const instr_trace_t* trace);

  std::vector<reg_use_t> get_uses(instr_trace_t* trace) const;

  void reserve(instr_trace_t* trace);

  // The destination is written to the register file the cycle after
  // commit and clears in the scoreboard the cycle after that; a dependent
  // instruction sees it free from then on.
  void release(instr_trace_t* trace);

  // Per-packet commit notifier. Returns true when every SIMD-split packet
  // for the instruction owning this destination register has committed
  // (i.e., when the caller should call release()). For non-split traces
  // (num_pkts==1) this returns true on the first call. Independent of the
  // dispatcher's `eop` flag — eop fires on the last DISPATCHED packet,
  // but cache responses may complete out of order, so we count COMMITS.
  bool commit_packet(instr_trace_t* trace);

  // FCSR fields (Instr::FCSR_*) the instruction writes: claimed at
  // issue, freed on the same schedule as a destination register once the
  // instruction's last packet commits.
  void reserve_fcsr(instr_trace_t* trace);
  void release_fcsr(instr_trace_t* trace);

  const Stats& stats() const { return stats_; }

  // Prints a warp's table entries (prototype modes), for a stall report.
  void dump_tables(std::ostream& os, uint32_t wid) const;

  // The op class of an instruction or uop.
  static OpClass op_class(const instr_trace_t* trace);

  // Whether the instruction's write is a long op's (VX_CFG_SB_LONG_CLASSES).
  static bool is_long(const instr_trace_t* trace) {
    return (VX_CFG_SB_LONG_CLASSES >> op_class(trace)) & 1;
  }

protected:
  void on_reset();
  void on_tick();
  bool busy() const { return !pending_releases_.empty(); }

private:
  static uint32_t get_reg_id(const RegOpd& reg, uint32_t wid) {
    return (wid << RegOpd::ID_BITS) | reg.id();
  }

  // A committed result is written back from the commit arbiter's output
  // register, and the issue stage reads a registered readiness.
  static constexpr uint32_t kReleaseDelay = 2;

  // In-flight fflags writers a warp may have; the next one waits while the
  // count is at this cap.
  static constexpr uint32_t kFflagsAccMax = 63;

  // Where an issued write is tracked, besides the reference bits.
  enum class Track : uint8_t {
    Bits,  // the per-register scoreboard (default mode)
    Table, // an entry of the in-flight destination table
    Short, // an entry of the short-op table
  };

  // A destination table entry: registers idx .. idx+cnt-1 of one type. A
  // write never issues over a register its table holds (WAW stalls), so the
  // destination is unique in its table and its writeback frees it by rd.
  // A sectored entry covers an aligned block of VX_CFG_SB_TABLE_SECTOR
  // registers; bit k of `pending` is register idx + k's write in flight, and
  // the entry frees when no bit is left.
  struct entry_t {
    RegOpd   reg;
    uint32_t cnt;
    uint64_t pending = 0;
  };
  using table_t = std::vector<entry_t>;

  struct pending_release_t {
    uint32_t wid;
    RegOpd   reg;
    uint8_t  fcsr;
    uint64_t due;
    Track    track;
  };

  // Where the instruction's write is tracked in the configured mode.
  static Track track_of(const instr_trace_t* trace);

  // Whether one of the warp's reference bits covers a register the
  // instruction reads or writes.
  bool bits_busy(const instr_trace_t* trace) const;

  // Whether an entry covers a register the instruction reads or writes.
  static bool entry_hit(const entry_t& e, const instr_trace_t* trace);

  // Whether a table blocks the instruction, and why.
  static Block table_block(const table_t& table, const instr_trace_t* trace);

  // Whether the instruction's write needs a table entry it cannot get.
  bool table_full(const instr_trace_t* trace) const;

  // Aborts when the instruction issues with a hazard on a register
  // (VX_CFG_SB_HAZARD_CHECK_ENABLED).
  void check_hazards(const instr_trace_t* trace) const;

  // Adds an issued write to a table, and removes a written-back register.
  static void table_add(table_t& table, const instr_trace_t* trace);
  static void table_remove(table_t& table, const RegOpd& reg);

  // Sectored tables (VX_CFG_SB_TABLE_SECTOR > 1): the entry of a register's
  // block, and whether its block has an entry.
  static table_t::iterator sector_entry(table_t& table, const RegOpd& reg);
  static bool sector_live(const table_t& table, const RegOpd& reg);

  std::vector<std::vector<RegMask>> in_use_regs_;
  std::vector<uint8_t> in_use_fcsr_;
  std::vector<uint32_t> in_use_fflags_acc_;
  std::vector<table_t> tables_;
  std::vector<table_t> short_tables_;
  std::deque<pending_release_t> pending_releases_;
  std::unordered_map<uint32_t, instr_trace_t*> owners_;
  std::unordered_map<uint32_t, uint32_t> commit_counts_;
  Stats stats_;

  friend class SimObject<Scoreboard>;
};

}
