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

#include <array>
#include "func_unit.h"

namespace vortex {

class AluUnit : public FuncUnit<AluUnit, VX_CFG_NUM_ALU_BLOCKS> {
public:
  // Cycles the multiply/divide pipeline adds over the integer result stage:
  // the 32-bit multiplier (VX_multiplier) or, opted in, the DPI models
  // (VX_CFG_IMUL_DPI_ENABLE / VX_CFG_IDIV_DPI_ENABLE).
  static constexpr uint32_t kMulDivLatency = 3;

  // XLEN 64 multiplies run on VX_mul_multipass: 1 (MULW), 3 (MUL) or 4
  // (MULH*) passes through the 32-bit multiplier, one a cycle while the
  // operation holds the block's input, then the multiplier and one
  // accumulate stage after the last pass.
#if defined(VX_CFG_XLEN_64) && !VX_CFG_IMUL_DPI_ENABLED
  static constexpr bool kMultiPassMul = true;
#else
  static constexpr bool kMultiPassMul = false;
#endif

  // VX_serial_div, one operation at a time per block, as VX_alu_muldiv
  // instantiates it with WIDTHN = XLEN: WIDTHN division steps, and past 32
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
  static uint32_t mul_passes(const instr_trace_t* trace);

  // Resolved branch of a stalled warp, registered toward the scheduler.
  SimPortOut<uint32_t> branch_ctl_out;
  // Full bandwidth: the dispatch queue feeds the unit directly, so an op
  // returns its issue credit as the unit accepts it.
  SimPortOut<instr_trace_t*> ReleaseOut;

  void on_reset();
  bool issue(uint32_t b, instr_trace_t*& trace);

private:
  // Per-unit functional execution. Called only from this unit's tick().
  // Reads operands from trace->src_data, populates trace->dst_data,
  // mutates warp.PC for branches.
  void execute(instr_trace_t* trace);

  uint32_t latency_of(const instr_trace_t* trace) const;

  // Per block, the passes the multiply at its input has issued so far.
  std::array<uint32_t, VX_CFG_NUM_ALU_BLOCKS> mul_pass_{};

  // Per block, the first cycle the iterative divider takes a new operation.
  std::array<uint64_t, VX_CFG_NUM_ALU_BLOCKS> div_free_{};

  // Cycles a result entering the block's output on `ready` waits there behind
  // the results already headed to it, one leaving per cycle.
  uint32_t output_wait(uint32_t b, uint64_t ready);

  // Per block: the cycles on which results already sent reach the output, in
  // the order they reach it.
  std::array<std::vector<uint64_t>, VX_CFG_NUM_ALU_BLOCKS> out_ready_;
  // Per block: the first cycle the output is free after the results already
  // gone from out_ready_.
  std::array<uint64_t, VX_CFG_NUM_ALU_BLOCKS> out_free_{};
};

}
