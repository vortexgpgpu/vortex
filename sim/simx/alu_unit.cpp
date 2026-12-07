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

#include "alu_unit.h"
#include "constants.h"
#include "core.h"
#include "debug.h"
#include "scheduler.h"
#include "stack_interleave.h"
#include <algorithm>
#include <assert.h>
#include <iomanip>
#include <iostream>
#include <string.h>
#include <util.h>

using namespace vortex;

AluUnit::AluUnit(const SimContext &ctx, const char *name, Core *core)
    // The input holds the op on its way in: without the lane-gather stage the
    // dispatch queue feeds the block directly, so an op the block holds waits
    // at the queue's head; with it, the stage's 2-entry buffer sits in
    // between.
    // The output channel also counts results still in flight: it covers the
    // deepest path plus the result waiting for the commit side, so the
    // multiplier keeps one result per cycle.
    // A multi-packet vote's held packets add up to kVotePackets results.
    : FuncUnit<AluUnit, VX_CFG_NUM_ALU_BLOCKS>(ctx, name, core, core, kInputSlots,
                                               kMulLatency + (kGather ? 1 : 0) + 2 + ((kVotePackets > 1) ? kVotePackets : 0))
    , branch_ctl_out(this)
    , ReleaseOut(this)
    , result_stall_in(this, VX_CFG_NUM_ALU_BLOCKS, 2) {
  if (kGather) {
    // the lane-dispatch skid buffer's ready is registered
    for (auto &input : Inputs) {
      input.set_registered_ready(true);
    }
  }
}

// Cycles from this unit's execute to its output, beyond the commit-queue hop.
// Execute stands for the integer ALU's registered result (the branch_ctl
// stage), so a plain op leaves at once.
uint32_t AluUnit::latency_of(const instr_trace_t* trace) const {
	if (std::get_if<AluType>(&trace->op_type)) {
		auto alu_type = std::get<AluType>(trace->op_type);
		switch (alu_type) {
		case AluType::LUI:
		case AluType::AUIPC:
		case AluType::ADD:
		case AluType::SUB:
		case AluType::SLL:
		case AluType::SRL:
		case AluType::SRA:
		case AluType::SLT:
		case AluType::SLTU:
		case AluType::XOR:
		case AluType::AND:
		case AluType::OR:
		case AluType::CZERO:
			return 0;
		default:
			std::abort();
		}
	} else if (std::get_if<VoteType>(&trace->op_type)) {
		return 0;
	} else if (std::get_if<ShflType>(&trace->op_type)) {
		return 0;
	} else if (std::get_if<WgatherType>(&trace->op_type)) {
		return 0;
	} else if (std::get_if<BrType>(&trace->op_type)) {
		auto br_type = std::get<BrType>(trace->op_type);
		switch (br_type) {
		case BrType::BR:
		case BrType::JAL:
		case BrType::JALR:
		case BrType::SYS:
		case BrType::ILLEGAL:
		case BrType::AMOCHK:
			return 0;
		default:
			std::abort();
		}
	} else if (std::get_if<MdvType>(&trace->op_type)) {
		auto mdv_type = std::get<MdvType>(trace->op_type);
		switch (mdv_type) {
    // Three multiplier stages plus the multiply/divide response register,
    // against the integer ALU's single response stage (from the last pass,
    // plus the accumulate stage of the multi-pass multiplier at XLEN 64),
    // or the iterative divider's steps (see kSerialDiv).
    case MdvType::MUL:
    case MdvType::MULHU:
    case MdvType::MULH:
    case MdvType::MULHSU:
      return kMulLatency;
    case MdvType::DIV:
    case MdvType::DIVU:
    case MdvType::REM:
    case MdvType::REMU:
      return kSerialDiv ? kSerialDivLatency : kMulDivLatency;
    default:
      std::abort();
    }
  }
  std::abort();
}

void AluUnit::execute(uint32_t b, instr_trace_t *trace) {
  // Use trace->tmask captured at issue for per-thread active checks.
  // The warp's live thread mask may change due to divergent
  // control flow before this trace executes; the rest of the pipeline
  // (commit, writeback) keys off trace->tmask, so a mismatch leaves lanes
  // with stale dst_data. See LsuUnit::execute for the same pattern.
  auto& tmask = trace->tmask;
	auto& instr = *trace->instr_ptr;
	auto instrArgs = instr.get_args();
	uint32_t num_threads = VX_CFG_NUM_THREADS;
	auto& rs1_data = trace->src_data[0];
	auto& rs2_data = trace->src_data[1];
	auto& rs3_data = trace->src_data[2];

	// derive thread bounds from operand mask
	uint32_t thread_start = 0;
	for (; thread_start < num_threads; ++thread_start) {
		if (tmask.test(thread_start))
			break;
	}
	int32_t thread_last = num_threads - 1;
	for (; thread_last >= 0; --thread_last) {
		if (tmask.test(thread_last))
			break;
	}

	bool is_w_enabled = false;
#ifdef VX_CFG_XLEN_64
	is_w_enabled = true;
#endif

	// always size dst_data so per-op compute can write unconditionally;
	// commit_writeback gates regfile actual write on wb (skipped for x0 dst).
	trace->dst_data.assign(num_threads, reg_data_t{});
	auto& rd_data = trace->dst_data;

	if (std::get_if<AluType>(&trace->op_type)) {
		auto alu_type = std::get<AluType>(trace->op_type);
		auto aluArgs = std::get<IntrAluArgs>(instrArgs);
		Word imm = sext<Word>(aluArgs.imm, 32);
		switch (alu_type) {
		case AluType::LUI: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				rd_data[t].i = imm;
			}
		} break;
		case AluType::AUIPC: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				rd_data[t].i = imm + trace->PC;
			}
		} break;
		case AluType::ADD: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && aluArgs.is_w) {
					auto result = rs1_data[t].i32 + (int32_t)(aluArgs.is_imm ? aluArgs.imm : rs2_data[t].i32);
					rd_data[t].i = sext((uint64_t)result, 32);
				} else {
					rd_data[t].i = rs1_data[t].i + (aluArgs.is_imm ? imm : rs2_data[t].i);
				}
			}
		} break;
		case AluType::SUB: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && aluArgs.is_w) {
					auto result = rs1_data[t].i32 - (int32_t)(aluArgs.is_imm ? aluArgs.imm : rs2_data[t].i32);
					rd_data[t].i = sext((uint64_t)result, 32);
				} else {
					rd_data[t].i = rs1_data[t].i - (aluArgs.is_imm ? imm : rs2_data[t].i);
				}
			}
		} break;
		case AluType::SLT: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				rd_data[t].i = rs1_data[t].i < (aluArgs.is_imm ? WordI(imm) : rs2_data[t].i);
			}
		} break;
		case AluType::SLTU: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				rd_data[t].i = rs1_data[t].u < (aluArgs.is_imm ? imm : rs2_data[t].u);
			}
		} break;
		case AluType::SLL: {
			Word shamt_mask = (Word(1) << log2up(VX_CFG_XLEN)) - 1;
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && aluArgs.is_w) {
					uint32_t shamt = (aluArgs.is_imm ? aluArgs.imm : rs2_data[t].i32) & shamt_mask;
					uint32_t result = (uint32_t)rs1_data[t].i << shamt;
					rd_data[t].i = sext((uint64_t)result, 32);
				} else {
					Word shamt = (aluArgs.is_imm ? imm : rs2_data[t].i) & shamt_mask;
					rd_data[t].i = rs1_data[t].i << shamt;
				}
			}
		} break;
		case AluType::SRA: {
			Word shamt_mask = (Word(1) << log2up(VX_CFG_XLEN)) - 1;
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && aluArgs.is_w) {
					uint32_t shamt = (aluArgs.is_imm ? aluArgs.imm : rs2_data[t].i32) & shamt_mask;
					uint32_t result = (int32_t)rs1_data[t].i >> shamt;
					rd_data[t].i = sext((uint64_t)result, 32);
				} else {
					Word shamt = (aluArgs.is_imm ? imm : rs2_data[t].i) & shamt_mask;
					rd_data[t].i = rs1_data[t].i >> shamt;
				}
			}
		} break;
		case AluType::SRL: {
			Word shamt_mask = (Word(1) << log2up(VX_CFG_XLEN)) - 1;
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && aluArgs.is_w) {
					uint32_t shamt = (aluArgs.is_imm ? aluArgs.imm : rs2_data[t].i32) & shamt_mask;
					uint32_t result = (uint32_t)rs1_data[t].i >> shamt;
					rd_data[t].i = sext((uint64_t)result, 32);
				} else {
					Word shamt = (aluArgs.is_imm ? imm : rs2_data[t].i) & shamt_mask;
					rd_data[t].i = rs1_data[t].u >> shamt;
				}
			}
		} break;
		case AluType::AND: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				rd_data[t].i = rs1_data[t].i & (aluArgs.is_imm ? imm : rs2_data[t].i);
			}
		} break;
		case AluType::OR: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				rd_data[t].i = rs1_data[t].i | (aluArgs.is_imm ? imm : rs2_data[t].i);
			}
		} break;
		case AluType::XOR: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				rd_data[t].i = rs1_data[t].i ^ (aluArgs.is_imm ? imm : rs2_data[t].i);
			}
		} break;
		case AluType::CZERO: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				bool cond = (rs2_data[t].i == 0) ^ aluArgs.imm;
				rd_data[t].i = cond ? 0 : rs1_data[t].i;
			}
		} break;
		default:
			std::abort();
		}
		DT(3, this->name() << " execute: op=" << alu_type << ", " << *trace);
	} else if (std::get_if<VoteType>(&trace->op_type)) {
    // A vote reduces over the warp: a packet of a multi-packet vote adds
    // to the earlier packets' votes, and a lane's ballot bit is its thread
    // index (bits past XLEN drop out).
    auto vote_type = std::get<VoteType>(trace->op_type);
    auto &vc = vote_.at(b);
    bool multi = (kVotePackets > 1) && !(trace->sop && trace->eop);
    bool has_vote_true = multi && vc.any_true;
    bool has_vote_false = multi && vc.any_false;
    Word ballot = multi ? vc.ballot : 0;
    for (uint32_t t = thread_start; t < num_threads; ++t) {
      if (!tmask.test(t))
        continue;
      auto is_pred = rs1_data[t].i & 0x1;
      if (is_pred) {
        has_vote_true = true;
        if (t < VX_CFG_XLEN) {
          ballot |= (Word(1) << t);
        }
      } else {
        has_vote_false = true;
      }
    }
    Word result;
    switch (vote_type) {
    case VoteType::ALL:
      result = !has_vote_false;
      break;
    case VoteType::ANY:
      result = has_vote_true;
      break;
    case VoteType::UNI:
      result = !has_vote_true || !has_vote_false;
      break;
    case VoteType::BAL:
      result = ballot;
      break;
    default:
      std::abort();
    }
    if (multi) {
      vc.any_true = !trace->eop && has_vote_true;
      vc.any_false = !trace->eop && has_vote_false;
      vc.ballot = trace->eop ? 0 : ballot;
      vc.result = result;
    }
    for (uint32_t t = thread_start; t < num_threads; ++t) {
      rd_data[t].i = result;
    }
	} else if (std::get_if<ShflType>(&trace->op_type)) {
		// The permute network spans one SIMD group, not the warp: a warp wider than
		// the datapath executes as NUM_THREADS/NUM_ALU_LANES back-to-back groups,
		// each with its own register-file row, and a shuffle cannot cross a group.
		// The lane-select operands are therefore sliced to the group's lane width,
		// and a masked source lane yields the reader's own value.
		auto shfl_type = std::get<ShflType>(trace->op_type);
		const uint32_t lanes = VX_CFG_NUM_ALU_LANES;
		const int lane_mask = (int)lanes - 1;
		for (uint32_t t = thread_start; t < num_threads; ++t) {
			if (!tmask.test(t)) continue;
			uint32_t base = (t / lanes) * lanes;
			int i = (int)(t - base);
			auto bc  = rs2_data[t].i;
			int bval = (bc >>  0) & lane_mask;
			int cval = (bc >>  6) & lane_mask;
			int mask = (bc >> 12) & lane_mask;
			int minLane = i & mask;
			int maxLane = minLane | (cval & ~mask);
			int lane = i;
			switch (shfl_type) {
			case ShflType::UP: {
				int up = i - bval;
				if (up >= minLane) {
					lane = up;
				}
				break;
			}
			case ShflType::DOWN: {
				int down = i + bval;
				if (down <= maxLane) {
					lane = down;
				}
				break;
			}
			case ShflType::BFLY: {
				int bfly = i ^ bval;
				if (bfly <= maxLane) {
					lane = bfly;
				}
				break;
			}
			case ShflType::IDX: {
				int idx = minLane | (bval & ~mask);
				if (idx <= maxLane) {
					lane = idx;
				}
				break;
			}
			default: std::abort();
			}
			uint32_t src = base + (uint32_t)lane;
			rd_data[t].i = tmask.test(src) ? rs1_data[src].i : rs1_data[t].i;
		}
	} else if (std::get_if<WgatherType>(&trace->op_type)) {
    // Each group of 4 lanes operates independently; the nominal source lane
    // (group_base + src_offset) is suppressed by clearing its tmask bit so
    // the standard writeback path skips it (regfile keeps its prior value).
    // When that nominal lane is masked (partial warp), the read falls back
    // to the last active lane of the ALU packet.
    // WGATHER writes every non-source lane of its packet regardless of the
    // active mask; an all-masked packet is not executed, so its lanes keep
    // their prior values.
    auto wgArgs = std::get<IntrWgatherArgs>(instrArgs);
    uint32_t src_offset = wgArgs.src_lane;
    const uint32_t L = (trace->pid < 0) ? num_threads : VX_CFG_NUM_ALU_LANES;
    const uint32_t dst_base = (trace->pid < 0) ? 0 : uint32_t(trace->pid) * L;
    // Snapshot the issue-time active mask: the loop below mutates trace->tmask
    // (which `tmask` aliases) to suppress source lanes, so source-lane liveness
    // must be judged against the pre-suppression mask, not the live one.
    auto active = tmask;
    uint32_t last_tid = (thread_last >= 0) ? uint32_t(thread_last) : 0;
    trace->tmask.reset();
		for (uint32_t t = dst_base; t < dst_base + L; ++t) {
			if ((t & 0x3u) == src_offset) {
				continue;              // source lane: writeback suppressed
			}
			trace->tmask.set(t);       // force-write non-source lane
			// a group wider than the packet (NUM_ALU_LANES < 4) has no nominal lane in it
      int64_t nominal = int64_t((t & ~0x3u) + src_offset);
      bool in_packet = (nominal >= int64_t(dst_base)) && (nominal < int64_t(dst_base + L));
      uint32_t sl = (in_packet && active.test(uint32_t(nominal))) ? uint32_t(nominal) : last_tid;
      uint32_t offset = (t - src_offset) & 0x3u;
      if (offset == 1)
        rd_data[t].i = rs1_data[sl].i;
      else if (offset == 2) rd_data[t].i = rs2_data[sl].i;
			else if (offset == 3) rd_data[t].i = rs3_data[sl].i;
		}
	} else if (std::get_if<BrType>(&trace->op_type)) {
		auto br_type = std::get<BrType>(trace->op_type);
		auto brArgs = std::get<IntrBrArgs>(instrArgs);
		Word offset = sext<Word>(brArgs.offset, 32);
    branch_ctl_ = BranchCtl();
    branch_ctl_.wid = trace->wid;
    branch_ctl_.trap_pc = trace->PC;
    branch_ctl_.code = trace->code;
    // Without C, a target with bit 1 set is misaligned: the jump or taken
		// branch traps instead, and writes no lane.
		auto misaligned = [](Word target) {
		#ifdef VX_CFG_EXT_C_ENABLE
			__unused(target);
			return false;
		#else
			return (target & 0x2) != 0;
		#endif
		};
		// A warp follows its last active thread; with more threads than lanes
		// the last packet decides the redirect or trap, as each packet only
		// writes its own lanes.
		switch (br_type) {
		case BrType::BR: {
			bool curr_taken = false;
			uint32_t t = static_cast<uint32_t>(thread_last);
			switch (brArgs.cmp) {
			case 0: curr_taken = (rs1_data[t].i == rs2_data[t].i); break;
			case 1: curr_taken = (rs1_data[t].i != rs2_data[t].i); break;
			case 4: curr_taken = (rs1_data[t].i <  rs2_data[t].i); break;
			case 5: curr_taken = (rs1_data[t].i >= rs2_data[t].i); break;
			case 6: curr_taken = (rs1_data[t].u <  rs2_data[t].u); break;
			case 7: curr_taken = (rs1_data[t].u >= rs2_data[t].u); break;
			default: std::abort();
			}
			if (trace->eop) {
				if (curr_taken) {
					Word target = trace->PC + offset;
          branch_ctl_.op = misaligned(target) ? BranchCtl::MISALIGNED : BranchCtl::JUMP;
          branch_ctl_.target = target;
        }
        ++branches_;
      }
		} break;
		case BrType::JAL:
		case BrType::JALR: {
			// JALR clears bit 0 of the computed target.
			Word target = (br_type == BrType::JAL) ? (trace->PC + offset)
			            : ((rs1_data[thread_last].u + offset) & ~Word(1));
			if (misaligned(target)) {
				tmask.reset();
			} else {
				// RVC source returns PC+2; full RV32I returns PC+4.
				Word link_pc = trace->PC + (brArgs.is_rvc ? 2 : 4);
				for (uint32_t t = thread_start; t < num_threads; ++t) {
					if (!tmask.test(t)) continue;
					rd_data[t].i = link_pc;
				}
			}
			if (trace->eop) {
        branch_ctl_.op = misaligned(target) ? BranchCtl::MISALIGNED : BranchCtl::JUMP;
        branch_ctl_.target = target;
        ++branches_;
      }
		} break;
		case BrType::SYS:
			if (trace->eop) {
				switch (brArgs.offset) {
				// ECALL / EBREAK: synchronous trap — redirect warp PC to mtvec.
        case 0x000:
          branch_ctl_.op = BranchCtl::ECALL;
          break;
        case 0x001:
          branch_ctl_.op = BranchCtl::EBREAK;
          break;
        // URET / SRET / MRET: trap return — restore warp PC from mepc.
        case 0x002:
        case 0x102:
        case 0x302:
          branch_ctl_.op = BranchCtl::MRET;
          break;
        // WFI: no interrupt to wait for, so it falls through.
				case 0x105: break;
				default: std::abort();
				}
        ++branches_;
      }
			break;
		case BrType::ILLEGAL:
			if (trace->eop) {
        branch_ctl_.op = BranchCtl::ILLEGAL;
        ++branches_;
      }
			break;
		case BrType::AMOCHK: {
      // The atomic traps when an active lane's address is not aligned to
      // its size (address misaligned), or else when a register-pair
      // atomic has one in the stack window (access fault); the LSU drops
      // the atomic itself.
      bool mis = chk_mis_.at(b);
      bool acc = chk_acc_.at(b);
      for (uint32_t t = thread_start; t < num_threads; ++t) {
        if (!tmask.test(t))
          continue;
        mis |= (rs1_data[t].u % brArgs.offset) != 0;
        acc |= StackInterleave::splits(rs1_data[t].u, brArgs.offset);
      }
      chk_mis_.at(b) = mis && !trace->eop;
      chk_acc_.at(b) = acc && !trace->eop;
      if (trace->eop) {
        // LR traps as a load, every other atomic as a store/AMO; LR is
        // never a pair (LR.D is illegal on a 32-bit hart).
        if (mis) {
          branch_ctl_.op = brArgs.cmp ? BranchCtl::LOAD_MISALIGNED : BranchCtl::AMO_MISALIGNED;
        } else if (acc) {
          branch_ctl_.op = BranchCtl::AMO_ACCESS_FAULT;
        }
        ++branches_;
      }
    } break;
    default:
      std::abort();
		}
		DT(3, this->name() << " execute: op=" << br_type << ", " << *trace);
	} else if (std::get_if<MdvType>(&trace->op_type)) {
		auto mdv_type = std::get<MdvType>(trace->op_type);
		auto mdvArgs = std::get<IntrMdvArgs>(instrArgs);
		switch (mdv_type) {
		case MdvType::MUL: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && mdvArgs.is_w) {
					auto product = rs1_data[t].i32 * rs2_data[t].i32;
					rd_data[t].i = sext((uint64_t)product, 32);
				} else {
					rd_data[t].i = rs1_data[t].i * rs2_data[t].i;
				}
			}
		} break;
		case MdvType::MULH: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				auto first = static_cast<DWordI>(rs1_data[t].i);
				auto second = static_cast<DWordI>(rs2_data[t].i);
				rd_data[t].i = (first * second) >> VX_CFG_XLEN;
			}
		} break;
		case MdvType::MULHSU: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				auto first = static_cast<DWordI>(rs1_data[t].i);
				auto second = static_cast<DWord>(rs2_data[t].u);
				rd_data[t].i = (first * second) >> VX_CFG_XLEN;
			}
		} break;
		case MdvType::MULHU: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				auto first = static_cast<DWord>(rs1_data[t].u);
				auto second = static_cast<DWord>(rs2_data[t].u);
				rd_data[t].i = (first * second) >> VX_CFG_XLEN;
			}
		} break;
		case MdvType::DIV: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && mdvArgs.is_w) {
					auto dividen = rs1_data[t].i32;
					auto divisor = rs2_data[t].i32;
					int32_t largest_negative = 0x80000000;
					int32_t quotient;
					if (divisor == 0)                                   quotient = -1;
					else if (dividen == largest_negative && divisor == -1) quotient = dividen;
					else                                                quotient = dividen / divisor;
					rd_data[t].i = sext((uint64_t)quotient, 32);
				} else {
					auto dividen = rs1_data[t].i;
					auto divisor = rs2_data[t].i;
					auto largest_negative = WordI(1) << (VX_CFG_XLEN-1);
					WordI quotient;
					if (divisor == 0)                                   quotient = -1;
					else if (dividen == largest_negative && divisor == -1) quotient = dividen;
					else                                                quotient = dividen / divisor;
					rd_data[t].i = quotient;
				}
			}
		} break;
		case MdvType::DIVU: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && mdvArgs.is_w) {
					auto dividen = rs1_data[t].u32;
					auto divisor = rs2_data[t].u32;
					uint32_t quotient;
					if (divisor != 0) quotient = dividen / divisor;
					else              quotient = -1;
					rd_data[t].i = sext((uint64_t)quotient, 32);
				} else {
					auto dividen = rs1_data[t].u;
					auto divisor = rs2_data[t].u;
					Word quotient;
					if (divisor != 0) quotient = dividen / divisor;
					else              quotient = -1;
					rd_data[t].i = quotient;
				}
			}
		} break;
		case MdvType::REM: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && mdvArgs.is_w) {
					auto dividen = rs1_data[t].i32;
					auto divisor = rs2_data[t].i32;
					int32_t largest_negative = 0x80000000;
					int32_t remainder;
					if (divisor == 0)                                   remainder = dividen;
					else if (dividen == largest_negative && divisor == -1) remainder = 0;
					else                                                remainder = dividen % divisor;
					rd_data[t].i = sext((uint64_t)remainder, 32);
				} else {
					auto dividen = rs1_data[t].i;
					auto divisor = rs2_data[t].i;
					auto largest_negative = WordI(1) << (VX_CFG_XLEN-1);
					WordI remainder;
					if (rs2_data[t].i == 0)                             remainder = dividen;
					else if (dividen == largest_negative && divisor == -1) remainder = 0;
					else                                                remainder = dividen % divisor;
					rd_data[t].i = remainder;
				}
			}
		} break;
		case MdvType::REMU: {
			for (uint32_t t = thread_start; t < num_threads; ++t) {
				if (!tmask.test(t)) continue;
				if (is_w_enabled && mdvArgs.is_w) {
					auto dividen = (uint32_t)rs1_data[t].u32;
					auto divisor = (uint32_t)rs2_data[t].u32;
					uint32_t remainder;
					if (divisor != 0) remainder = dividen % divisor;
					else              remainder = dividen;
					rd_data[t].i = sext((uint64_t)remainder, 32);
				} else {
					auto dividen = rs1_data[t].u;
					auto divisor = rs2_data[t].u;
					Word remainder;
					if (rs2_data[t].i != 0) remainder = dividen % divisor;
					else                    remainder = dividen;
					rd_data[t].i = remainder;
				}
			}
		} break;
		default:
			std::abort();
		}
		DT(3, this->name() << " execute: op=" << mdv_type << ", " << *trace);
	} else {
		std::abort();
	}
}

uint32_t AluUnit::mul_passes(const instr_trace_t *trace) {
  if (!kMultiPassMul) {
    return 1;
  }
  auto mdv = std::get_if<MdvType>(&trace->op_type);
  if (!mdv) {
    return 1;
  }
  auto args = trace->instr_ptr->get_args();
  switch (*mdv) {
  case MdvType::MUL:
    return std::get<IntrMdvArgs>(args).is_w ? 1 : 3;
  case MdvType::MULH:
  case MdvType::MULHSU:
  case MdvType::MULHU:
    return 4;
  default:
    return 1;
  }
}

void AluUnit::on_reset() {
  mul_pass_.fill(0);
  div_free_.fill(0);
  for (auto &pes : pe_results_) {
    for (auto &results : pes) {
      results.clear();
    }
  }
  // From reset the switch favors the integer unit.
  rsp_grant_.fill(kPeMdv);
  chk_mis_.fill(false);
  for (auto &vc : vote_) {
    vc = VoteCollector{};
  }
  chk_acc_.fill(false);
}

void AluUnit::on_tick() {
  for (uint32_t b = 0; b < VX_CFG_NUM_ALU_BLOCKS; ++b) {
    // The integer unit's result register frees as the switch takes its
    // result, in time for the next op in the same cycle. Behind the lane
    // gather every result is a cycle away from the switch, so the switch
    // goes first; without it an op's result competes in its own cycle.
    if (kGather) {
      this->respond(b);
    }
    auto &input = Inputs.at(b);
    if (!input.empty() && this->issue(b, input.peek())) {
      input.pop();
    }
    if (!kGather) {
      this->respond(b);
    }
  }
}

bool AluUnit::busy() const {
  for (auto &pes : pe_results_) {
    for (auto &results : pes) {
      if (!results.empty()) {
        return true;
      }
    }
  }
  return false;
}

void AluUnit::respond(uint32_t b) {
  auto &pes = pe_results_.at(b);
  uint64_t now = SimPlatform::instance().cycles();
  // A full result queue closes the switch for the cycle.
  bool stalled = false;
  auto &stall_in = result_stall_in.at(b);
  while (!stall_in.empty()) {
    stalled |= (stall_in.peek() == now);
    stall_in.pop();
  }
  if (stalled) {
    return;
  }
  for (uint32_t i = 1; i <= 2; ++i) {
    uint32_t pe = (rsp_grant_.at(b) + i) % 2;
    auto &results = pes.at(pe);
    if (results.empty() || results.front().ready > now) {
      continue;
    }
    auto &result = results.front();
    if (!Outputs.at(b).try_send(result.trace, 0)) {
      return;
    }
    // A branch releases its warp as its result leaves the switch: the result
    // register, then the branch register (behind the lane gather's register,
    // the result is a cycle further on already).
    if (result.branch) {
      branch_ctl_out.send(result.ctl, kGather ? 1 : 2);
    }
    results.pop_front();
    rsp_grant_.at(b) = pe;
    return;
  }
}

bool AluUnit::issue(uint32_t b, instr_trace_t *trace) {
  // The output counts the results still on their way to the switch.
  auto& output = Outputs.at(b);
  uint32_t pending = pe_results_.at(b).at(kPeInt).size() + pe_results_.at(b).at(kPeMdv).size();
  const uint64_t now = SimPlatform::instance().cycles();
  if constexpr (kVotePackets > 1) {
    auto &vc = vote_.at(b);
    if (now < vc.busy_until) {
      return false;
    }
    if (std::get_if<VoteType>(&trace->op_type) && !(trace->sop && trace->eop)) {
      // The last packet needs the output's room for the whole vote, and the
      // integer unit's result buffer, which replays the held packets.
      if (trace->eop && ((output.size() + pending + vc.held.size() + 1 > output.capacity())
                         || !pe_results_.at(b).at(kPeInt).empty())) {
        return false;
      }
      this->execute(b, trace);
      vc.held.push_back(trace);
      if (trace->eop) {
        // The held packets leave the integer unit in order, one per cycle
        // from the next, each with the warp's result in every lane.
        Word result = vc.result;
        uint32_t base = this->latency_of(trace) + (kGather ? 1 : 0);
        for (uint32_t i = 0; i < vc.held.size(); ++i) {
          auto held = vc.held[i];
          for (auto &d : held->dst_data) {
            d.i = result;
          }
          pe_results_.at(b).at(kPeInt).push_back(Result{now + base + 1 + i, held, false, {}, false});
        }
        vc.busy_until = now + vc.held.size() + 1;
        vc.held.clear();
        if (!kGather) {
          ReleaseOut.send(trace, 0);
        }
      }
      return true;
    }
  }
  if (output.full() || output.size() + pending >= output.capacity()) {
    return false;
  }
  // The integer unit holds one result: an op waits while the switch has not
  // taken the previous one.
  uint32_t pe = std::get_if<MdvType>(&trace->op_type) ? kPeMdv : kPeInt;
  if (pe == kPeInt && !pe_results_.at(b).at(kPeInt).empty()) {
    return false;
  }
  // A multi-pass multiply holds the block's input, one pass a cycle while the
  // multiplier advances, and leaves on its last pass.
  if (mul_pass_.at(b) + 1 < mul_passes(trace)) {
    ++mul_pass_.at(b);
    return false;
  }
  // An operation for the busy iterative divider holds the block's input.
  auto mdv = std::get_if<MdvType>(&trace->op_type);
  bool is_div = kSerialDiv && mdv && (*mdv == MdvType::DIV || *mdv == MdvType::DIVU || *mdv == MdvType::REM || *mdv == MdvType::REMU);
  if (is_div && now < div_free_.at(b)) {
    return false;
  }
  if (is_div) {
    div_free_.at(b) = now + kSerialDivLatency + 1;
  }
  mul_pass_.at(b) = 0;
  this->execute(b, trace);
  // The result reaches the switch, which the commit side reads in the same
  // cycle, `latency` cycles on.
  uint32_t latency = this->latency_of(trace) + (kGather ? 1 : 0);
  Result result{now + latency, trace, false, {}, false};
  // A branch releases its warp as it resolves, not when its result retires,
  // and it resolves as its result leaves the switch, behind any multiply or
  // divide result the switch takes first. The scheduler applies the
  // branch's redirect or trap as it releases the warp, which stays stalled
  // until then.
  if (std::get_if<BrType>(&trace->op_type) && trace->eop) {
    assert(trace->resume_warp);
    result.branch = true;
    result.ctl = branch_ctl_;
    trace->resume_warp = false;
  }
  // The multiply/divide unit's multiplier passes a result of its divider:
  // results leave in the order they complete, a multiply ahead of a divide
  // completing in the same cycle.
  result.divide = mdv && (*mdv == MdvType::DIV || *mdv == MdvType::DIVU || *mdv == MdvType::REM || *mdv == MdvType::REMU);
  auto &results = pe_results_.at(b).at(pe);
  auto pos = std::upper_bound(results.begin(), results.end(), result, [](const Result &x, const Result &y) {
    return (x.ready != y.ready) ? (x.ready < y.ready) : (!x.divide && y.divide);
  });
  results.insert(pos, result);
  if (!kGather && trace->eop) {
    ReleaseOut.send(trace, 0);
  }
  return true;
}
