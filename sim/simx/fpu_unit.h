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
#include <deque>
#include <optional>

namespace vortex {

class CsrUnit;

class FpuUnit : public FuncUnit<FpuUnit, VX_CFG_NUM_FPU_BLOCKS> {
public:
  FpuUnit(const SimContext& ctx, const char* name, Core*);

  // Partial bandwidth: a lane-gather stage takes results off the response
  // port. Otherwise the commit arbiter reads the response port directly.
  static constexpr bool kGather = (VX_CFG_NUM_FPU_BLOCKS != VX_CFG_ISSUE_WIDTH)
                               || (VX_CFG_NUM_FPU_LANES != VX_CFG_SIMD_WIDTH);

  // FP64 lanes (VX_CFG_NUM_FP64_LANES). Below the FPU lanes (FLEN 64), an
  // operation on FP64 values runs on a narrow FP64 datapath beside an FP32-only
  // one, issued in kFp64Batches batches of kFp64Lanes, at most one per cycle.
  // The narrow datapath serves each batch at its class's PE ratio over its own
  // kFp64Lanes lanes.
  static constexpr uint32_t kFp64Lanes = (VX_CFG_NUM_FP64_LANES < VX_CFG_NUM_FPU_LANES)
                                             ? VX_CFG_NUM_FP64_LANES
                                             : VX_CFG_NUM_FPU_LANES;
  static constexpr bool kFp64Split = (VX_CFG_FLEN >= 64) && (kFp64Lanes < VX_CFG_NUM_FPU_LANES);
  static constexpr uint32_t kFp64Batches = VX_CFG_NUM_FPU_LANES / kFp64Lanes;
  static_assert(VX_CFG_NUM_FPU_LANES % kFp64Lanes == 0, "FP64 lanes must divide the FPU lanes");

  // Full bandwidth: the dispatch queue feeds the unit directly, so an op
  // returns its issue credit as the unit accepts it.
  SimPortOut<instr_trace_t*> ReleaseOut;

  // The exception flags of each result, toward the warp's fcsr.
  SimPortOut<FpuCsrWrite> fflags_out;

  // The CSR unit, whose frm the dynamic rounding mode reads. Set at
  // elaboration.
  void set_csr_unit(const CsrUnit *csr_unit) { csr_unit_ = csr_unit; }

  void on_reset();
  void on_tick();
  bool busy() const;

private:
  // Per-unit functional execution, returning the exception flags the result
  // raised. Called only from this unit's tick().
  uint32_t execute(instr_trace_t *trace);

  // Cycles from issue to result on a datapath of `lanes` lanes.
  uint32_t latency_of(const instr_trace_t *trace, uint32_t lanes) const;

  // The operation reads or writes an FP64 value.
  static bool is_fp64(const instr_trace_t *trace);

  // Per block: batches of the FP64 operation at the input head still to issue.
  std::array<uint32_t, VX_CFG_NUM_FPU_BLOCKS> fp64_batches_{};
  // the flags of the FP64 operation whose batches are issuing
  std::array<uint32_t, VX_CFG_NUM_FPU_BLOCKS> fp64_fflags_{};

  // Per block: the narrow FP64 datapath's two-entry input buffer, an output
  // register the datapath reads and a skid slot that fills while the head
  // batch is being served, and the cycles the head batch has been served.
  struct Fp64Batch {
    instr_trace_t *trace;
    bool last;
    uint32_t fflags; // the operation's exception flags, reported with its result
  };
  struct Fp64Input {
    std::optional<Fp64Batch> head;
    std::optional<Fp64Batch> skid;
    uint32_t served = 0;
  };
  std::array<Fp64Input, VX_CFG_NUM_FPU_BLOCKS> fp64_in_{};

  // Serves the head batch of the narrow FP64 datapath for one cycle and
  // returns whether its output register takes a new batch this cycle.
  bool serve_fp64(uint32_t b);

  // Cycles an operation holds a datapath of `lanes` lanes: its class serves
  // them on fewer processing elements, one batch of lanes per cycle.
  uint32_t batches_of(const instr_trace_t *trace, uint32_t lanes) const;

  std::array<uint32_t, VX_CFG_NUM_FPU_BLOCKS> batch_idx_{};

  // Result pipelines, in the order of the block's response arbiter inputs;
  // the divide and square-root paths share one input, in priority order:
  // divide, square root, then the F64 divide and square root of a split
  // divide/square-root core.
  enum : uint32_t { kPipeFma,
                    kPipeDiv,
                    kPipeCvt,
                    kPipeNcp,
                    kPipeFma64,
                    kPipeSqrt,
                    kPipeDiv64,
                    kPipeSqrt64,
                    kNumPipes };
  // respond() indexes arbiter inputs 0..4 directly as pipes; the paths from
  // kPipeSqrt on share div's input.
  static_assert(kPipeFma64 == 4 && kPipeSqrt == 5 && kPipeSqrt64 == kNumPipes - 1, "arbiter input order");
  uint32_t pipe_of(const instr_trace_t* trace) const;

  // Hands the block one result per cycle, round-robin over the classes whose
  // result has left its pipeline.
  void respond(uint32_t b);

  struct Result {
    uint64_t       ready; // cycle it reaches the response arbiter
    instr_trace_t* trace;
    uint32_t fflags;
  };
  std::array<std::array<std::deque<Result>, kNumPipes>, VX_CFG_NUM_FPU_BLOCKS> results_;

  // Each class's pipeline (STD, DSP and DPI cores) advances on one enable,
  // ready || ~valid at its last stage, into a one-entry bypass buffer before
  // the response arbiter. A result that loses arbitration waits in the
  // buffer; while it does, a result reaching the last stage holds the whole
  // pipeline, and the class takes no new operation. One pipeline per class
  // only without the narrow FP64 datapath; FPNEW has its own handshake.
#ifdef VX_CFG_FPU_TYPE_FPNEW
  static constexpr bool kPipeStall = false;
#else
  static constexpr bool kPipeStall = !kFp64Split;
#endif
  // the class's head result is held in its bypass buffer
  std::array<std::array<bool, kNumPipes>, VX_CFG_NUM_FPU_BLOCKS> held_{};
  // the class's pipeline is held this cycle
  std::array<std::array<bool, kNumPipes>, VX_CFG_NUM_FPU_BLOCKS> stalled_{};
  std::array<uint32_t, VX_CFG_NUM_FPU_BLOCKS> num_results_{};
  std::array<uint32_t, VX_CFG_NUM_FPU_BLOCKS> rsp_grant_{};
  const CsrUnit *csr_unit_ = nullptr;
};

}
