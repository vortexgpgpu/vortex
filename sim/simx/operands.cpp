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

#include "operands.h"
#include <util.h>
#include "core.h"
#include "debug.h"
#include "scheduler.h"

using namespace vortex;

// wid → which OpcUnit within the issue lane owns this warp.
inline static constexpr uint32_t wid_to_opc_idx(uint32_t wid) {
  return (wid / VX_CFG_ISSUE_WIDTH) % VX_CFG_NUM_OPCS;
}

// wid → slot inside that OpcUnit. Inverse of OpcUnit's
// (wis / VX_CFG_NUM_OPCS) packing — see opc_unit.h for the lane/wis/opc/slot
// breakdown.
inline static constexpr uint32_t wid_to_slot(uint32_t wid) {
  return (wid / VX_CFG_ISSUE_WIDTH) / VX_CFG_NUM_OPCS;
}

// With fewer register rows than a full set for every warp of a collector
// (VX_opc_unit's packed bases), a warp's set is the running kernel's count,
// and the next warp's registers follow it.
static constexpr uint32_t PER_OPC_WARPS = (PER_ISSUE_WARPS + VX_CFG_NUM_OPCS - 1) / VX_CFG_NUM_OPCS;
static constexpr bool GPR_PACKED = VX_CFG_GPR_ROWS < MAX_NUM_REGS * PER_OPC_WARPS;

namespace {

// Emit a "DEBUG SrcN Reg: <reg>={values...} (#uuid)" line for trace_csv.py.
inline void log_src_operand(uint32_t src_index,
                            const RegOpd& reg,
                            const RegDataVec& values,
                            const ThreadMask& tmask,
                            uint64_t uuid) {
  // All five params are referenced only inside DPH/DPN, which expand to
  // no-ops under NDEBUG. Suppress unused-warnings in release builds.
  __unused(src_index);
  __unused(reg);
  __unused(values);
  __unused(tmask);
  __unused(uuid);
  switch (reg.type) {
  case RegType::None:
    break;
  case RegType::Integer: {
    DPH(2, "Src" << src_index << " Reg: " << reg << "={");
    for (uint32_t t = 0; t < tmask.size(); ++t) {
      if (t) DPN(2, ", ");
      if (!tmask.test(t)) {
        DPN(2, "-");
        continue;
      }
      DPN(2, "0x" << std::hex << values[t].u << std::dec);
    }
    DPN(2, "} (#" << std::dec << uuid << ")" << std::endl);
  } break;
  default:
    std::abort();
  }
}

} // namespace

Operands::Operands(const SimContext &ctx, const char *name, const Scheduler &sched)
    : SimObject<Operands>(ctx, name)
    , Input(this)
    , Output(this)
    , sched_(sched)
    , opc_units_(VX_CFG_NUM_OPCS)
    , merge_in_(this, VX_CFG_NUM_OPCS, 2)
    , merge_arb_(ArbiterType::RoundRobin, VX_CFG_NUM_OPCS) {
  static_assert(VX_CFG_NUM_OPCS <= PER_ISSUE_WARPS, "invalid VX_CFG_NUM_OPCS value");

  // Per-OPC warp slot count: each OPC owns the warps where
  //   (wid % VX_CFG_ISSUE_WIDTH == lane) && ((wid/IW) % VX_CFG_NUM_OPCS == opc_idx)
  // Slot count = ceil(VX_CFG_NUM_WARPS / (VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS)).
  uint32_t num_warps   = VX_CFG_NUM_WARPS;
  uint32_t per_opc_warps = (num_warps + (VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS) - 1) / (VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS);

  for (uint32_t i = 0; i < VX_CFG_NUM_OPCS; i++) {
    opc_units_.at(i) = std::make_unique<OpcUnit>(per_opc_warps);
  }

  // The scoreboard's output skid buffer: two entries, the one being collected
  // among them, with a registered ready.
  Input.set_registered_ready(true);
}

Operands::~Operands() {
  //--
}

void Operands::on_reset() {
  for (auto& opc : opc_units_) {
    opc->on_reset();
  }
  merge_arb_.reset();
  head_ready_ = 0;
}

void Operands::on_tick() {
  auto cur_cycle = SimPlatform::instance().cycles();
  for (uint32_t i = 0; i < VX_CFG_NUM_OPCS; ++i) {
    auto& opc = *opc_units_[i];
    // forward held uop once its collection phase has elapsed
    if (opc.cur_trace_ != nullptr && cur_cycle >= opc.release_cycle_) {
      if (VX_CFG_NUM_OPCS == 1) {
        if (!Output.try_send(opc.cur_trace_, 1))
          continue;
      } else {
        if (merge_in_[i].full())
          continue;
        merge_in_[i].push(opc.cur_trace_, 1);
      }
      DT(3, this->name() << "-pipeline operands: " << *opc.cur_trace_);
      opc.cur_trace_ = nullptr;
    }
    // accept next uop into the holding slot; it stays in the input buffer
    // until its last operand read
    if (opc.cur_trace_ == nullptr && !Input.empty() && cur_cycle >= head_ready_
     && wid_to_opc_idx(Input.peek()->wid) == i) {
      opc.accept(Input.peek(), cur_cycle);
    }
    if (opc.cur_trace_ != nullptr && !opc.consumed_ && cur_cycle >= opc.consume_cycle_) {
      Input.pop();
      opc.consumed_ = true;
      head_ready_ = cur_cycle + 1;
    }
  }
  if (VX_CFG_NUM_OPCS > 1) {
    uint64_t requests = merge_in_.ready_mask();
    if (requests != 0 && !Output.full()) {
      uint32_t g = merge_arb_.select(requests);
      Output.send(merge_in_[g].pop(), 1);
      merge_arb_.commit(g);
    }
  }
}

bool Operands::busy() const {
  for (auto& opc : opc_units_) {
    if (opc->cur_trace_ != nullptr) {
      return true;
    }
  }
  return false;
}

uint32_t Operands::total_stalls() const {
  uint32_t total = 0;
  for (const auto& opc_unit : opc_units_) {
    total += opc_unit->total_stalls();
  }
  return total;
}

Word& Operands::dtm_ireg(uint32_t wid, uint32_t reg) {
  // DTM debug single-hart access: lane is selected by Core (we are inside
  // one issue-lane already), so the wid we receive is whole-warp; we look
  // up its OpcUnit + slot here.
  return opc_units_.at(wid_to_opc_idx(wid))->dtm_ireg(wid_to_slot(wid), reg);
}

int Operands::get_exit_code() const {
  // x3 of warp 0, thread 0 (RISC-V _exit convention). Warp 0 routes to
  // opc_units_[0] slot 0, so read directly via Operands' friend access.
  return static_cast<int>(opc_units_.at(0)->regs_.at(0).ireg_file.at(3).at(0));
}

// A register past the warp's set is in the next warp's rows: the kernel names
// more registers than its image declares. The RTL asserts the same.
void Operands::check_set(const instr_trace_t *trace, const RegOpd &reg, uint32_t count, const char *what) const {
  if (!GPR_PACKED || reg.type != RegType::Integer)
    return;
  uint32_t set = sched_.cta_dispatcher()->cur_set_regs();
  if (reg.idx + count > set) {
    std::cerr << "Error: x" << reg.idx << " " << what << " past the warp's " << set
              << "-register set (wid=" << trace->wid << ", PC=0x" << std::hex << trace->PC
              << std::dec << ", #" << trace->uuid << "): the kernel names more registers"
              << " than its image declares" << std::endl;
    std::abort();
  }
}

void Operands::fetch_operands(instr_trace_t* trace) {
  assert(trace != nullptr);
  auto* opc = opc_units_.at(wid_to_opc_idx(trace->wid)).get();

  // Read operands from the warp's current tmask; None-typed entries keep
  // default values (downstream units gate on src_regs[i].type).
  auto &tmask = sched_.warp(trace->wid).tmask;
  for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) {
    if (trace->src_regs[i].type == RegType::None)
      continue;
    check_set(trace, trace->src_regs[i], 1, "read");
    opc->read_src(trace->src_data[i], trace->wid, i, trace->src_regs[i]);
    // Per-instruction trace line consumed by ci/trace_csv.py to match
    // each Src to its uuid.
    log_src_operand(i, trace->src_regs[i], trace->src_data[i], tmask, trace->uuid);
  }
}

void Operands::writeback(instr_trace_t* trace) {
  assert(trace != nullptr);
  if (!trace->dst_data.empty()) {
#ifdef WB_GROUP_ENABLE
    check_set(trace, trace->dst_reg, std::max<uint32_t>(trace->dst_cnt, 1), "written");
#else
    check_set(trace, trace->dst_reg, 1, "written");
#endif
  }
  auto* opc = opc_units_.at(wid_to_opc_idx(trace->wid)).get();
  opc->writeback(trace, trace->wid);
}
