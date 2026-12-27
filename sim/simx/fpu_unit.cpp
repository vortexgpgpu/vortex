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

#include "fpu_unit.h"
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <string.h>
#include <assert.h>
#include <util.h>
#include <rvfloats.h>
#include <nan_box.h>
#include "debug.h"
#include "core.h"
#include "csr_unit.h"
#include "constants.h"

using namespace vortex;

namespace {
inline uint64_t nan_box(uint32_t value) {
  return nanbox::box32(value);
}
inline int64_t check_boxing(int64_t a) {
  return nanbox::box32(nanbox::unbox32(a, 0x7fc00000));
}
inline uint64_t nan_box16(uint16_t value) {
  return nanbox::box16(value);
}
inline uint16_t check_boxing16(uint64_t a) {
  return nanbox::unbox16(a, 0x7e00);
}
}

FpuUnit::FpuUnit(const SimContext &ctx, const char *name, Core *core)
    // One output slot per tag: an operation holds its slot from acceptance
    // until its result is taken off the response port, however deep the
    // pipelines are.
    // No buffer between the dispatch queue and the unit (!kGather): the input
    // holds only the queue's head.
    : FuncUnit<FpuUnit, VX_CFG_NUM_FPU_BLOCKS>(ctx, name, core, core, kGather ? 2 : 1, VX_CFG_FPU_QUEUE_SIZE)
    , ReleaseOut(this)
    , fflags_out(this) {
  if (kGather) {
    // the lane-dispatch skid buffer's ready is registered
    for (auto &input : Inputs) {
      input.set_registered_ready(true);
    }
  }
}

bool FpuUnit::is_fp64(const instr_trace_t *trace) {
  auto fpuArgs = std::get<IntrFpuArgs>(trace->instr_ptr->get_args());
  if (std::get<FpuType>(trace->op_type) == FpuType::F2F) {
    if (fpuArgs.is_f16) {
      return fpuArgs.cvt == 1; // FCVT.H.D
    }
    if (fpuArgs.cvt == 2) {
      return fpuArgs.is_f64; // FCVT.D.H
    }
    return true; // FCVT.D.S, FCVT.S.D
  }
  return fpuArgs.is_f64;
}

namespace {
// F64-only cores beside F32-only ones in the datapath that serves both (the
// DSP backend at FLEN 64): F32 operations of the class run at the F32 cores'
// own depth. A narrow FP64 datapath (kFp64Split) sees no F32 operation.
constexpr bool kFma64Class = (VX_CFG_FLEN >= 64) && !FpuUnit::kFp64Split && (VX_CFG_FPU_FMA64_SPLIT != 0);
constexpr bool kDivSqrt64Split = (VX_CFG_FLEN >= 64) && !FpuUnit::kFp64Split && (VX_CFG_FPU_FDIVSQRT64_SPLIT != 0);
constexpr uint32_t pe_batches(uint32_t lanes, uint32_t pe_ratio) {
  return lanes / std::max<uint32_t>(lanes / pe_ratio, 1);
}
// A serialized divide or square root reaches its units through a register
// after the batch select, one cycle deeper.
constexpr uint32_t pe_reg(uint32_t lanes, uint32_t pe_ratio) {
  return (pe_batches(lanes, pe_ratio) > 1) ? 1 : 0;
}
} // namespace

uint32_t FpuUnit::latency_of(const instr_trace_t *trace, uint32_t lanes) const {
  // Split datapaths: the FP32-only one runs at FP32's own depth, the narrow
  // FP64 one at the shared depth; so do split F32 and F64 cores.
  bool f32 = !is_fp64(trace);
  bool fma_f32 = (kFp64Split || kFma64Class) && f32;
  bool divsqrt_f32 = (kFp64Split || kDivSqrt64Split) && f32;
  auto fpu_type = std::get<FpuType>(trace->op_type);
  switch (fpu_type) {
  case FpuType::FCMP:
  case FpuType::FSGNJ:
  case FpuType::FCLASS:
  case FpuType::FMVXW:
  case FpuType::FMVWX:
  case FpuType::FMINMAX:
    return VX_CFG_FNCP_LATENCY;
  case FpuType::FADD:
  case FpuType::FSUB:
  case FpuType::FMUL:
  case FpuType::FMADD:
  case FpuType::FMSUB:
  case FpuType::FNMADD:
  case FpuType::FNMSUB:
    return fma_f32 ? VX_CFG_FMA_F32_LATENCY : VX_CFG_FMA_LATENCY;
  case FpuType::FDIV:
    return (divsqrt_f32 ? VX_CFG_FDIV_F32_LATENCY : VX_CFG_FDIV_LATENCY) + pe_reg(lanes, VX_CFG_FDIV_PE_RATIO);
  case FpuType::FSQRT:
    return (divsqrt_f32 ? VX_CFG_FSQRT_F32_LATENCY : VX_CFG_FSQRT_LATENCY) + pe_reg(lanes, VX_CFG_FSQRT_PE_RATIO);
  case FpuType::F2I:
  case FpuType::I2F:
  case FpuType::F2F:
    // A 64-bit build splits the 64-bit negate from the leading-zero count.
    return VX_CFG_FCVT_LATENCY + ((VX_CFG_XLEN == 64) ? 1 : 0);
  default:
    std::abort();
  }
}

namespace {
// A 64-bit FMA on fewer processing elements than the 32-bit one, or on split
// F64 cores, has its own pipeline and response arbiter input.
constexpr bool kFma64Split = (VX_CFG_FLEN >= 64) && ((pe_batches(VX_CFG_NUM_FPU_LANES, VX_CFG_FMA64_PE_RATIO) != pe_batches(VX_CFG_NUM_FPU_LANES, VX_CFG_FMA_PE_RATIO)) || kFma64Class);
constexpr uint32_t kRspInputs = kFma64Split ? 5 : 4;
} // namespace

uint32_t FpuUnit::pipe_of(const instr_trace_t* trace) const {
  switch (std::get<FpuType>(trace->op_type)) {
  case FpuType::FADD:
  case FpuType::FSUB:
  case FpuType::FMUL:
  case FpuType::FMADD:
  case FpuType::FMSUB:
  case FpuType::FNMADD:
  case FpuType::FNMSUB: {
    const auto& fpu_args = std::get<IntrFpuArgs>(trace->instr_ptr->get_args());
    return (kFma64Split && fpu_args.is_f64) ? kPipeFma64 : kPipeFma;
  }
  case FpuType::FDIV:
    return (kDivSqrt64Split && is_fp64(trace)) ? kPipeDiv64 : kPipeDiv;
  case FpuType::FSQRT:
    return (kDivSqrt64Split && is_fp64(trace)) ? kPipeSqrt64 : kPipeSqrt;
  case FpuType::F2I:
  case FpuType::I2F:
  case FpuType::F2F:
    return kPipeCvt;
  case FpuType::FCMP:
  case FpuType::FSGNJ:
  case FpuType::FCLASS:
  case FpuType::FMVXW:
  case FpuType::FMVWX:
  case FpuType::FMINMAX:
    return kPipeNcp;
  default:
    std::abort();
  }
}

uint32_t FpuUnit::batches_of(const instr_trace_t *trace, uint32_t lanes) const {
  auto fpu_type = std::get<FpuType>(trace->op_type);
  switch (fpu_type) {
  case FpuType::FCMP:
  case FpuType::FSGNJ:
  case FpuType::FCLASS:
  case FpuType::FMVXW:
  case FpuType::FMVWX:
  case FpuType::FMINMAX:
    return pe_batches(lanes, VX_CFG_FNCP_PE_RATIO);
  case FpuType::FADD:
  case FpuType::FSUB:
  case FpuType::FMUL:
  case FpuType::FMADD:
  case FpuType::FMSUB:
  case FpuType::FNMADD:
  case FpuType::FNMSUB: {
    auto fpuArgs = std::get<IntrFpuArgs>(trace->instr_ptr->get_args());
    return pe_batches(lanes, fpuArgs.is_f64 ? VX_CFG_FMA64_PE_RATIO : VX_CFG_FMA_PE_RATIO);
  }
  case FpuType::FDIV:
    return pe_batches(lanes, VX_CFG_FDIV_PE_RATIO);
  case FpuType::FSQRT:
    return pe_batches(lanes, VX_CFG_FSQRT_PE_RATIO);
  case FpuType::F2I:
  case FpuType::I2F:
  case FpuType::F2F:
    return pe_batches(lanes, VX_CFG_FCVT_PE_RATIO);
  default:
    std::abort();
  }
}

uint32_t FpuUnit::execute(instr_trace_t *trace) {
  uint32_t result_fflags = 0;
  // Use trace->tmask captured at issue, not the live warp.tmask; divergent
	// control flow may change the warp's tmask before this trace executes.
	auto& tmask = trace->tmask;
	auto& instr = *trace->instr_ptr;
	auto instrArgs = instr.get_args();
	auto fpuArgs = std::get<IntrFpuArgs>(instrArgs);
	auto fpu_type = std::get<FpuType>(trace->op_type);
	uint32_t wid = trace->wid;
	uint32_t num_threads = VX_CFG_NUM_THREADS;
	auto& rs1_data = trace->src_data[0];
	auto& rs2_data = trace->src_data[1];
	auto& rs3_data = trace->src_data[2];

	uint32_t thread_start = 0;
	for (; thread_start < num_threads; ++thread_start) {
		if (tmask.test(thread_start)) break;
	}

	trace->dst_data.assign(num_threads, reg_data_t{});
	auto& rd_data = trace->dst_data;

	switch (fpu_type) {
	case FpuType::FADD: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fadd_d(rs1_data[t].u64, rs2_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fadd_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FSUB: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fsub_d(rs1_data[t].u64, rs2_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fsub_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FMUL: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fmul_d(rs1_data[t].u64, rs2_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fmul_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FDIV: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fdiv_d(rs1_data[t].u64, rs2_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fdiv_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FSQRT: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fsqrt_d(rs1_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fsqrt_s(check_boxing(rs1_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FSGNJ: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
			uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				switch (fpuArgs.frm) {
				case 0: rd_data[t].u64 = rv_fsgnj_d(rs1_data[t].u64, rs2_data[t].u64); break;
				case 1: rd_data[t].u64 = rv_fsgnjn_d(rs1_data[t].u64, rs2_data[t].u64); break;
				case 2: rd_data[t].u64 = rv_fsgnjx_d(rs1_data[t].u64, rs2_data[t].u64); break;
				}
			} else {
				switch (fpuArgs.frm) {
				case 0: rd_data[t].u64 = nan_box(rv_fsgnj_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64))); break;
				case 1: rd_data[t].u64 = nan_box(rv_fsgnjn_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64))); break;
				case 2: rd_data[t].u64 = nan_box(rv_fsgnjx_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64))); break;
				}
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FMINMAX: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
			uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				if (fpuArgs.frm) rd_data[t].u64 = rv_fmax_d(rs1_data[t].u64, rs2_data[t].u64, &fflags);
				else             rd_data[t].u64 = rv_fmin_d(rs1_data[t].u64, rs2_data[t].u64, &fflags);
			} else {
				if (fpuArgs.frm) rd_data[t].u64 = nan_box(rv_fmax_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), &fflags));
				else             rd_data[t].u64 = nan_box(rv_fmin_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FCMP: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
			uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				switch (fpuArgs.frm) {
				case 0: rd_data[t].i = rv_fle_d(rs1_data[t].u64, rs2_data[t].u64, &fflags); break;
				case 1: rd_data[t].i = rv_flt_d(rs1_data[t].u64, rs2_data[t].u64, &fflags); break;
				case 2: rd_data[t].i = rv_feq_d(rs1_data[t].u64, rs2_data[t].u64, &fflags); break;
				}
			} else {
				switch (fpuArgs.frm) {
				case 0: rd_data[t].i = rv_fle_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), &fflags); break;
				case 1: rd_data[t].i = rv_flt_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), &fflags); break;
				case 2: rd_data[t].i = rv_feq_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), &fflags); break;
				}
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::F2I: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				switch (fpuArgs.cvt) {
				case 0: rd_data[t].i = sext((uint64_t)rv_ftoi_d(rs1_data[t].u64, frm, &fflags), 32); break;
				case 1: rd_data[t].i = sext((uint64_t)rv_ftou_d(rs1_data[t].u64, frm, &fflags), 32); break;
				case 2: rd_data[t].i = rv_ftol_d(rs1_data[t].u64, frm, &fflags); break;
				case 3: rd_data[t].i = rv_ftolu_d(rs1_data[t].u64, frm, &fflags); break;
				}
			} else {
				switch (fpuArgs.cvt) {
				case 0: rd_data[t].i = sext((uint64_t)rv_ftoi_s(check_boxing(rs1_data[t].u64), frm, &fflags), 32); break;
				case 1: rd_data[t].i = sext((uint64_t)rv_ftou_s(check_boxing(rs1_data[t].u64), frm, &fflags), 32); break;
				case 2: rd_data[t].i = rv_ftol_s(check_boxing(rs1_data[t].u64), frm, &fflags); break;
				case 3: rd_data[t].i = rv_ftolu_s(check_boxing(rs1_data[t].u64), frm, &fflags); break;
				}
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::I2F: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				switch (fpuArgs.cvt) {
				case 0: rd_data[t].u64 = rv_itof_d(rs1_data[t].i, frm, &fflags); break;
				case 1: rd_data[t].u64 = rv_utof_d(rs1_data[t].i, frm, &fflags); break;
				case 2: rd_data[t].u64 = rv_ltof_d(rs1_data[t].i, frm, &fflags); break;
				case 3: rd_data[t].u64 = rv_lutof_d(rs1_data[t].i, frm, &fflags); break;
				}
			} else {
				switch (fpuArgs.cvt) {
				case 0: rd_data[t].u64 = nan_box(rv_itof_s(rs1_data[t].i, frm, &fflags)); break;
				case 1: rd_data[t].u64 = nan_box(rv_utof_s(rs1_data[t].i, frm, &fflags)); break;
				case 2: rd_data[t].u64 = nan_box(rv_ltof_s(rs1_data[t].i, frm, &fflags)); break;
				case 3: rd_data[t].u64 = nan_box(rv_lutof_s(rs1_data[t].i, frm, &fflags)); break;
				}
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::F2F: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f16) {
				if (fpuArgs.cvt == 1) {
					rd_data[t].u64 = nan_box16(rv_dtoh(rs1_data[t].u64, frm, &fflags));
				} else {
					rd_data[t].u64 = nan_box16(rv_ftoh_s(check_boxing(rs1_data[t].u64), frm, &fflags));
				}
			} else if (fpuArgs.cvt == 2) {
				auto h = check_boxing16(rs1_data[t].u64);
				if (fpuArgs.is_f64) {
					rd_data[t].u64 = rv_htod(h, frm, &fflags);
				} else {
					rd_data[t].u64 = nan_box(rv_htof_s(h, frm, &fflags));
				}
			} else if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_ftod(check_boxing(rs1_data[t].u64), frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_dtof(rs1_data[t].u64, frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FCLASS: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
			uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].i = rv_fclss_d(rs1_data[t].u64);
			} else {
				rd_data[t].i = rv_fclss_s(check_boxing(rs1_data[t].u64));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FMVXW: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
			uint32_t fflags = 0;
			if (fpuArgs.is_f16) {
				rd_data[t].i = sext((uint64_t)uint16_t(rs1_data[t].u64), 16);
			} else if (fpuArgs.is_f64) {
				rd_data[t].u64 = rs1_data[t].u64;
			} else {
				uint32_t result = (uint32_t)rs1_data[t].u64;
				rd_data[t].i = sext((uint64_t)result, 32);
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FMVWX: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
			uint32_t fflags = 0;
			if (fpuArgs.is_f16) {
				rd_data[t].u64 = nan_box16(uint16_t(rs1_data[t].i));
			} else if (fpuArgs.is_f64) {
				rd_data[t].u64 = rs1_data[t].i;
			} else {
				rd_data[t].u64 = nan_box((uint32_t)rs1_data[t].i);
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FMADD: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fmadd_d(rs1_data[t].u64, rs2_data[t].u64, rs3_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fmadd_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), check_boxing(rs3_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FMSUB: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fmsub_d(rs1_data[t].u64, rs2_data[t].u64, rs3_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fmsub_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), check_boxing(rs3_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FNMADD: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fnmadd_d(rs1_data[t].u64, rs2_data[t].u64, rs3_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fnmadd_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), check_boxing(rs3_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	case FpuType::FNMSUB: {
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
      uint32_t frm = csr_unit_->fpu_rm(fpuArgs.frm, wid);
      uint32_t fflags = 0;
			if (fpuArgs.is_f64) {
				rd_data[t].u64 = rv_fnmsub_d(rs1_data[t].u64, rs2_data[t].u64, rs3_data[t].u64, frm, &fflags);
			} else {
				rd_data[t].u64 = nan_box(rv_fnmsub_s(check_boxing(rs1_data[t].u64), check_boxing(rs2_data[t].u64), check_boxing(rs3_data[t].u64), frm, &fflags));
			}
      result_fflags |= fflags;
    }
	} break;
	default:
		std::abort();
	}
	DT(3, this->name() << " execute: op=" << fpu_type << ", " << *trace);
  return result_fflags;
}

void FpuUnit::on_reset() {
  fp64_batches_.fill(0);
  fp64_in_.fill(Fp64Input{});
  fp64_fflags_.fill(0);
  batch_idx_.fill(0);
  for (auto& pipes : results_) {
    for (auto& pipe : pipes) {
      pipe.clear();
    }
  }
  num_results_.fill(0);
  for (auto &held : held_) {
    held.fill(false);
  }
  for (auto &stalled : stalled_) {
    stalled.fill(false);
  }
  // the arbiter's reset seed gives its first input the first grant
  rsp_grant_.fill(kRspInputs - 1);
}

void FpuUnit::respond(uint32_t b) {
  auto& pipes = results_.at(b);
  auto &held = held_.at(b);
  auto &stalled = stalled_.at(b);
  uint64_t now = SimPlatform::instance().cycles();
  // whether a result is at the class's last stage, behind its held one if any
  std::array<bool, kNumPipes> at_last{};
  std::array<bool, kNumPipes> was_held{};
  for (uint32_t p = 0; p < kNumPipes; ++p) {
    auto &q = pipes.at(p);
    size_t i = held.at(p) ? 1 : 0;
    at_last.at(p) = (q.size() > i) && (q.at(i).ready <= now);
    was_held.at(p) = held.at(p);
    stalled.at(p) = false;
  }
  auto ready = [&](uint32_t p) {
    return was_held.at(p) || at_last.at(p);
  };
  uint32_t granted = kNumPipes;
  for (uint32_t i = 1; i <= kRspInputs; ++i) {
    uint32_t input = (rsp_grant_.at(b) + i) % kRspInputs;
    uint32_t p = input;
    if (input == kPipeDiv) {
      // the divide/square-root paths' priority arbiter
      for (uint32_t q : {kPipeDiv, kPipeSqrt, kPipeDiv64, kPipeSqrt64}) {
        if (ready(q)) {
          p = q;
          break;
        }
      }
    }
    if (!ready(p)) {
      continue;
    }
    // the arbiter's output register
    auto &result = pipes.at(p).front();
    if (Outputs.at(b).try_send(result.trace, 1)) {
      // the result's exception flags reach the warp's fcsr with it
      if (result.fflags != 0) {
        fflags_out.send(FpuCsrWrite{result.trace->wid, result.fflags}, 1);
      }
      pipes.at(p).pop_front();
      --num_results_.at(b);
      rsp_grant_.at(b) = input;
      granted = p;
    }
    break;
  }
  if (!kPipeStall) {
    return;
  }
  for (uint32_t p = 0; p < kNumPipes; ++p) {
    if (was_held.at(p)) {
      // The full bypass buffer takes nothing: a result at the last stage
      // holds the pipeline, every operation in it one cycle later.
      if (at_last.at(p)) {
        stalled.at(p) = true;
        auto &q = pipes.at(p);
        for (size_t i = (granted == p) ? 0 : 1; i < q.size(); ++i) {
          ++q.at(i).ready;
        }
      }
      held.at(p) = (granted != p);
    } else if (at_last.at(p) && granted != p) {
      // the result that lost arbitration moves into the bypass buffer
      held.at(p) = true;
    }
  }
}

bool FpuUnit::serve_fp64(uint32_t b) {
  auto &in = fp64_in_.at(b);
  if (!in.head) {
    return true;
  }
  auto trace = in.head->trace;
  // The head batch enters its class's pipeline with its last cycle of lane
  // serialization, and only then frees the output register.
  if (++in.served < this->batches_of(trace, kFp64Lanes)) {
    return false;
  }
  in.served = 0;
  if (in.head->last) {
    // the operation's last batch completes its result, which crosses the
    // class's output buffer to the response arbiter
    uint64_t ready = SimPlatform::instance().cycles() + this->latency_of(trace, kFp64Lanes) + 1;
    results_.at(b).at(this->pipe_of(trace)).push_back({ready, trace, in.head->fflags});
  }
  in.head.reset();
  return true;
}

void FpuUnit::on_tick() {
  for (uint32_t b = 0; b < VX_CFG_NUM_FPU_BLOCKS; ++b) {
    this->respond(b);
    auto& input = Inputs.at(b);
    if (kFp64Split) {
      // The narrow datapath's input buffer: its output register loads when the
      // head batch leaves (or there is none), from the skid slot first; the
      // input side takes a batch while the skid slot is empty.
      auto &in = fp64_in_.at(b);
      bool load = this->serve_fp64(b);
      std::optional<Fp64Batch> issued;
      if (!in.skid && !input.empty() && is_fp64(input.peek())) {
        auto trace = input.peek();
        auto &batches = fp64_batches_.at(b);
        auto &output = Outputs.at(b);
        // An FP64 operation holds the block's input while its batches issue. It
        // takes its tag (its response slot) with the first batch and leaves the
        // input with the last.
        if (batches != 0 || (!output.full() && output.size() + num_results_.at(b) < output.capacity())) {
          auto &fflags = fp64_fflags_.at(b);
          if (batches == 0) {
            fflags = this->execute(trace);
            ++num_results_.at(b);
            batches = kFp64Batches;
          }
          issued = Fp64Batch{trace, batches == 1, fflags};
          if (--batches == 0) {
            input.pop();
            if (!kGather && trace->eop) {
              ReleaseOut.send(trace, 0);
            }
          }
        }
      }
      if (load) {
        in.head = in.skid ? in.skid : issued;
        in.skid.reset();
      } else if (issued) {
        in.skid = issued;
      }
      if (input.empty() || is_fp64(input.peek()) || issued) {
        continue;
      }
    }
    if (!input.empty()) {
      auto& output = Outputs.at(b);
      auto trace = input.peek();
      // A full response port (every tag in use) stalls admission even though
      // the arithmetic pipelines are deeper; a held pipeline takes nothing.
      if (!output.full() && output.size() + num_results_.at(b) < output.capacity() && !stalled_.at(b).at(this->pipe_of(trace))) {
        // The operation holds the block's input, whatever its class, until its
        // last batch of lanes enters the pipeline.
        if (batch_idx_.at(b) + 1 < this->batches_of(trace, VX_CFG_NUM_FPU_LANES)) {
          ++batch_idx_.at(b);
          continue;
        }
        batch_idx_.at(b) = 0;
        uint32_t fflags = this->execute(trace);
        // The result passes its class's zero-latency skid register to the
        // response arbiter, and keeps its tag until the lane gather, or
        // without one the commit arbiter, takes it.
        uint64_t ready = SimPlatform::instance().cycles() + this->latency_of(trace, VX_CFG_NUM_FPU_LANES);
        results_.at(b).at(this->pipe_of(trace)).push_back({ready, trace, fflags});
        ++num_results_.at(b);
        input.pop();
        if (!kGather && trace->eop) {
          ReleaseOut.send(trace, 0);
        }
      }
    }
  }
}

bool FpuUnit::busy() const {
  for (uint32_t n : num_results_) {
    if (n != 0) {
      return true;
    }
  }
  return false;
}
