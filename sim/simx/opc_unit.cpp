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

#include "opc_unit.h"
#include "core.h"
#include <algorithm>
#include <iostream>
#include <iomanip>
#include "types.h"
#include <nan_box.h>

using namespace vortex;

// wid → local slot index inside this OpcUnit.
inline static constexpr uint32_t wid_to_opc_slot(uint32_t wid) {
  return (wid / VX_CFG_ISSUE_WIDTH) / VX_CFG_NUM_OPCS;
}

OpcUnit::OpcUnit(uint32_t num_warp_slots)
  : regs_(num_warp_slots) {}

void OpcUnit::on_reset() {
  total_stalls_ = 0;
  cur_trace_ = nullptr;
  release_cycle_ = 0;
  consume_cycle_ = 0;
  consumed_ = false;
  // The register files are excluded: they are storage, not pipeline state, and
  // a launch is not a device reset. A slot that skips its startup relies on the
  // stack pointer that startup left behind, so clearing them here would strand
  // it at zero. They are zero-initialized at construction.
}

// Each bank serves one operand per cycle. The uniform file has its own banks;
// u0 takes no row, so u(n) sits in bank (n-1) % VX_CFG_NUM_UREG_BANKS.
static uint32_t compute_bank_conflicts(const instr_trace_t* trace) {
  uint32_t per_bank[VX_CFG_NUM_GPR_BANKS] = {};
  uint32_t per_ubank[VX_CFG_NUM_UREG_BANKS] = {};
  uint32_t most = 0;
  for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) {
    auto& reg = trace->src_regs[i];
    if (reg.type == RegType::None) {
      continue;
    }
    if (reg.type == RegType::Integer && reg.id() == 0) {
      continue; // skip x0
    }
    if (reg.type == RegType::Uniform) {
      if (reg.idx != 0) {
        most = std::max(most, ++per_ubank[(reg.idx - 1) % VX_CFG_NUM_UREG_BANKS]);
      }
      continue;
    }
    most = std::max(most, ++per_bank[reg.idx % VX_CFG_NUM_GPR_BANKS]);
  }
  return most ? (most - 1) : 0;
}

// The collector reads one SIMD slice per pass and skips the slices with no
// active thread; an instruction with none still takes one pass.
static uint32_t count_active_slices(const instr_trace_t* trace) {
  constexpr uint32_t kSimdCount = VX_CFG_NUM_THREADS / VX_CFG_SIMD_WIDTH;
  uint32_t count = 0;
  for (uint32_t s = 0; s < kSimdCount; ++s) {
    for (uint32_t t = s * VX_CFG_SIMD_WIDTH, n = t + VX_CFG_SIMD_WIDTH; t < n; ++t) {
      if (trace->tmask.test(t)) {
        ++count;
        break;
      }
    }
  }
  return std::max(count, 1u);
}

void OpcUnit::accept(instr_trace_t* trace, uint64_t cur_cycle) {
  // Each slice repeats the bank-conflict passes of its operand reads.
  uint32_t conflicts = compute_bank_conflicts(trace);
  uint32_t slices = count_active_slices(trace);
  uint32_t passes = slices * (1 + conflicts);
  total_stalls_ += slices * conflicts;
  cur_trace_ = trace;
  consume_cycle_ = cur_cycle + passes - 1;
  release_cycle_ = cur_cycle + passes;
  consumed_ = false;
}

void OpcUnit::read_src(RegDataVec& out,
                       uint32_t wid,
                       uint32_t src_index,
                       const RegOpd& reg) const {
  __unused(src_index);
  const auto& slot = regs_[wid_to_opc_slot(wid)];
  switch (reg.type) {
  case RegType::Integer: {
    const auto& src = slot.ireg_file[reg.idx];
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      out[t].u = src[t];
    }
  } break;
  case RegType::Uniform: {
    // broadcast to every lane
    Word value = slot.ureg_file[reg.idx];
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      out[t].u = value;
    }
  } break;
  case RegType::None:
    break;
  default:
    std::abort();
  }
}

// Expand an 8-bit bytesel mask into a per-byte 64-bit mask:
// each set bit i in `bs` produces 0xFF in byte i of the result.
static inline uint64_t expand_bytesel64(uint8_t bs) {
  uint64_t m = 0;
  for (uint32_t b = 0; b < 8; ++b) {
    if (bs & (1u << b)) m |= 0xFFull << (8 * b);
  }
  return m;
}

void OpcUnit::writeback(instr_trace_t* trace, uint32_t wid) {
  if (trace->dst_data.empty())
    return;
  uint32_t warp_slot = wid_to_opc_slot(wid);
  auto& rdest = trace->dst_reg;
  constexpr uint32_t num_threads = VX_CFG_NUM_THREADS;
  // Bytesel: 0xFF (default) collapses to full overwrite. Partial-width writers
  // (packLD uops) supply a sub-mask so we OR-merge into the regfile slot.
  uint64_t mask = expand_bytesel64(uint8_t(trace->dst_bytesel));
  switch (rdest.type) {
  case RegType::None:
    break;
  case RegType::Integer: {
    auto& bank = regs_.at(warp_slot).ireg_file.at(rdest.idx);
    DPH(2, "Dest Reg: " << rdest << "={");
    for (uint32_t t = 0; t < num_threads; ++t) {
      if (t) DPN(2, ", ");
      if (!trace->tmask.test(t)) {
        DPN(2, "-");
        continue;
      }
      Word cur = bank.at(t);
      Word incoming = trace->dst_data[t].i;
      bank.at(t) = (cur & ~Word(mask)) | (incoming & Word(mask));
      DPN(2, "0x" << std::hex << trace->dst_data[t].u << std::dec);
    }
    DPN(2, "} (#" << std::dec << trace->uuid << ")" << std::endl);
#ifdef WB_GROUP_ENABLE
    static_assert(VX_CFG_NUM_GPR_BANKS >= 4, "a register group's 4 registers need 4 GPR banks");
    if (trace->dst_cnt > 1) {
      // A register group is written one register per GPR bank: word k of a
      // thread, sign-extended as Zfinx holds a single in an x register, to
      // register rd + k. (The phases' writebacks are modelled as beats; the
      // last one carries the values.)
      for (uint32_t k = 0; k < trace->dst_cnt; ++k) {
        auto &wbank = regs_.at(warp_slot).ireg_file.at(rdest.idx + k);
        for (uint32_t t = 0; t < num_threads; ++t) {
          if (!trace->tmask.test(t)) {
            continue;
          }
          uint64_t pair = (k < 2) ? trace->dst_data[t].u64 : trace->dst_data_hi.at(t);
          wbank.at(t) = Word(int32_t(pair >> (32 * (k % 2))));
        }
      }
    }
  #endif
  } break;
  case RegType::Uniform: {
    // the first active lane's result; u0 reads zero
    if (rdest.idx == 0)
      break;
    for (uint32_t t = 0; t < num_threads; ++t) {
      if (trace->tmask.test(t)) {
        regs_.at(warp_slot).ureg_file.at(rdest.idx) = trace->dst_data[t].u;
        DPH(2, "Dest Reg: " << rdest << "=0x" << std::hex << trace->dst_data[t].u
            << std::dec << " (#" << trace->uuid << ")" << std::endl);
        break;
      }
    }
  } break;
  default:
    std::cout << "Unrecognized register write back type: " << rdest.type << std::endl;
    std::abort();
    break;
  }
}
