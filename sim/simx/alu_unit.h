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

#include "func_unit.h"
#include <array>
#include <deque>

namespace vortex {

class AluUnit : public FuncUnit<AluUnit, VX_CFG_NUM_ALU_BLOCKS> {
public:
  // Cycles the multiply/divide pipeline adds over the integer result stage:
  // the 32-bit multiplier or, opted in, the DPI models
  // (VX_CFG_IMUL_DPI_ENABLE / VX_CFG_IDIV_DPI_ENABLE).
  static constexpr uint32_t kMulDivLatency = 3;

  // Packets a warp's instruction reaches a block in.
  static constexpr uint32_t kWarpPackets = VX_CFG_NUM_THREADS / VX_CFG_NUM_ALU_LANES;

  // A shuffle on a warp of several SIMD slices collects its packets like a
  // multi-packet vote; a warp of one slice is shuffled at dispatch.
  static constexpr bool kShflCollect = (VX_CFG_NUM_THREADS != VX_CFG_SIMD_WIDTH);

  // XLEN 64 multiplies take 1 (MULW), 3 (MUL) or 4
  // (MULH*) passes through the 32-bit multiplier, one a cycle while the
  // operation holds the block's input, then the multiplier and one
  // accumulate stage after the last pass.
#if defined(VX_CFG_XLEN_64) && !VX_CFG_IMUL_DPI_ENABLED
  static constexpr bool kMultiPassMul = true;
#else
  static constexpr bool kMultiPassMul = false;
#endif

  // The iterative divider, one operation at a time per block, over XLEN-bit
  // operands: XLEN division steps, and past 32
  // bits a step before them that takes the operands' magnitudes and one after
  // them that applies the result signs. The unit is busy for its steps; its
  // result is ready the cycle after the last one, and it takes the next
  // operation the cycle after it hands the result on (unless the DPI model is
  // opted in).
  static constexpr bool kSerialDiv = !VX_CFG_IDIV_DPI_ENABLED;
  static constexpr uint32_t kSerialDivSteps = (VX_CFG_XLEN > 32) ? (1 + VX_CFG_XLEN + 1) : VX_CFG_XLEN;
  static constexpr uint32_t kSerialDivLatency = kSerialDivSteps + 1;
  static constexpr uint32_t kMulLatency = kMulDivLatency + (kMultiPassMul ? 1 : 0);

  // Partial bandwidth: a lane-gather stage registers the results once more.
  static constexpr bool kGather = (VX_CFG_NUM_ALU_BLOCKS != VX_CFG_ISSUE_WIDTH)
                               || (VX_CFG_NUM_ALU_LANES != VX_CFG_SIMD_WIDTH);

  // Ops the block's input channel holds (see the constructor).
  static constexpr uint32_t kInputSlots = kGather ? 2 : 1;

  AluUnit(const SimContext& ctx, const char* name, Core*);

  // Passes a multiply takes on the multiplier (1 for every other operation).
  static uint32_t mul_passes(const instr_trace_t *trace);

  // Resolved branch of a stalled warp, registered toward the scheduler.
  SimPortOut<BranchCtl> branch_ctl_out;
  // Full bandwidth: the dispatch queue feeds the unit directly, so an op
  // returns its issue credit as the unit accepts it.
  SimPortOut<instr_trace_t*> ReleaseOut;
  // Per block, the cycles in which the buffer behind the switch is full.
  SimPortInArray<uint64_t> result_stall_in;

  void on_reset();
  void on_tick();
  bool busy() const;

  // Branches resolved, for the core's perf counters; kept across resets.
  uint64_t branches() const { return branches_; }

private:
  // Per-unit functional execution. Called only from this unit's tick().
  // Reads operands from trace->src_data, populates trace->dst_data, and
  // for a branch, fills branch_ctl_ with its outcome.
  void execute(uint32_t b, instr_trace_t* trace);

  // The outcome of the branch execute() last resolved.
  BranchCtl branch_ctl_;
  uint64_t branches_ = 0;

  uint32_t latency_of(const instr_trace_t* trace) const;

  // Per block, the passes the multiply at its input has issued so far.
  std::array<uint32_t, VX_CFG_NUM_ALU_BLOCKS> mul_pass_{};

  // Per block, the first cycle the iterative divider takes a new operation.
  std::array<uint64_t, VX_CFG_NUM_ALU_BLOCKS> div_free_{};

  // Takes the block's input op, or holds it (false).
  bool issue(uint32_t b, instr_trace_t *trace);

  // The result switch: per block, a round-robin arbiter over the integer and
  // multiply/divide units' results that passes one a cycle to the output.
  void respond(uint32_t b);

  static constexpr uint32_t kPeInt = 0;
  static constexpr uint32_t kPeMdv = 1;

  struct Result {
    uint64_t ready; // the cycle it reaches the result switch
    instr_trace_t *trace;
    bool branch; // releases its stalled warp with ctl as it leaves
    BranchCtl ctl;
    bool divide; // from the divider, which yields to the multiplier
  };
  // [block][unit] results on their way to the switch, in completion order.
  std::array<std::array<std::deque<Result>, 2>, VX_CFG_NUM_ALU_BLOCKS> pe_results_;
  // [block] the unit the switch granted last.
  std::array<uint32_t, VX_CFG_NUM_ALU_BLOCKS> rsp_grant_{};

  // Per block: an atomic's alignment check found a misaligned lane in an
  // earlier packet of the instruction; its packets reach the block back to
  // back, and the last one resolves the check.
  std::array<bool, VX_CFG_NUM_ALU_BLOCKS> chk_mis_{};

  // Per block: a vote spanning several packets (back to back on the block), or
  // a collected shuffle. The earlier packets' votes accumulate and the packets
  // are held; the last packet completes the result, and the held packets then
  // leave one per cycle while the block takes no input (until busy_until).
  struct Collector {
    bool any_true = false;
    bool any_false = false;
    Word ballot = 0;
    Word result = 0; // the warp's result, set by the last packet
    std::vector<instr_trace_t *> held;
    uint64_t busy_until = 0;
  };
  std::array<Collector, VX_CFG_NUM_ALU_BLOCKS> collector_;
  std::array<bool, VX_CFG_NUM_ALU_BLOCKS> chk_acc_{};
};

}
