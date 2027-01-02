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

#include "lsu_unit.h"
#include "VX_config.h"
#include "VX_types.h"
#include "constants.h"
#include "core.h"
#include "debug.h"
#include "local_mem.h"
#include "local_mem_switch.h"
#include "mem_block_pool.h"
#include "stack_interleave.h"
#include <assert.h>
#include <iomanip>
#include <iostream>
#include <string.h>
#include <util.h>
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
#include "fragment_layout.h"
#endif

using namespace vortex;

#if defined(VX_CFG_EXT_LDST_MATRIX_ENABLE) || defined(VX_CFG_EXT_LDST_WIDE_ENABLE)
// A register group at x0 names x0 for each of its registers, as a register
// pair at x0 does (amo_pair_uop): a load into it writes nothing and a store
// of it stores zeros.
static uint32_t group_reg(uint32_t base, uint32_t reg) {
  return (base == 0) ? 0 : reg;
}
#endif
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
// A fragment register offset wraps inside the base register's 32-register window.
static uint32_t frag_reg(uint32_t base, uint32_t off) {
  return group_reg(base, (base & ~0x1fu) | ((base + off) & 0x1fu));
}
#endif
// An atomic: check [release fence] atomic [acquire fence]. The fences order a
// .aq/.rl atomic with the hart's other accesses, unless the dcache is itself
// the point of coherence. On a 32-bit hart a 64-bit atomic is a three-uop
// register-pair burst (amo_pair_uop).
static bool amo_fenced(uint32_t bit) {
  return bit && !DCACHE_SHARED_LLC;
}

static uint32_t amo_body_count(const IntrAmoArgs& amo) {
  return (VX_CFG_XLEN == 32 && amo.width == 3) ? 3 : 1;
}

uint32_t LsuUopGen::uop_count(const Instr& instr) {
  if (auto amo = std::get_if<IntrAmoArgs>(&instr.get_args())) {
    return 1 + amo_body_count(*amo) + amo_fenced(amo->aq) + amo_fenced(amo->rl);
  }
  // PACKLB.F: width=0 (LB), 4 byte-elements
  // PACKLH.F: width=1 (LH), 2 halfword-elements
  // VX_FSW.D: width=3, 2 words; .Q: width=4, 4 words (wide loads are not
  // macro-ops)
  // VX_LDM/VX_STM: one word per register of the fragment shape
  auto args = std::get<IntrLsuArgs>(instr.get_args());
  if (args.export_mask) {
    return (args.export_mask & 1) + ((args.export_mask >> 1) & 1);
  }
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
  if (args.matrix) {
    return frag::ldm_count(frag::ldm_shape(args.offset));
  }
#endif
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
  if (args.width >= 3) {
    return 1u << (args.width - 2);
  }
#endif
  return (args.width == 0) ? 4 : 2;
}

// A 64-bit atomic on a 32-bit hart reads rs1, the rs2 pair and the rd pair
// (the compare-and-swap comparand), and writes the rd pair: more than one
// instruction's three source slots and one destination. It issues as a locked
// burst:
//   AMO_CMP : reads rd, rd+1 -> the LSU stages them as the comparand
//   AMO     : reads rs1, rs2, rs2+1; writes rd (the old low word)
//   AMO_HI  : writes rd+1 (the old high word)
// AMO_CMP leads every pair atomic: reading rd+1 orders the burst after an older
// write of rd+1, which the atomic's high word would otherwise race. AMO_HI
// reserves rd+1 at issue; the LSU retires it with the high half of the AMO's
// response. x0 as a pair base names x0 for both halves.
static Instr::Ptr amo_pair_uop(PoolAllocator<Instr, 64>& pool,
                               const Instr& macro_instr,
                               uint32_t uop_index,
                               uint64_t uop_uuid) {
  auto amo_type = std::get<AmoType>(macro_instr.get_op_type());
  uint32_t role  = uop_index; // 0: CMP, 1: AMO, 2: HI
  uint32_t rd    = macro_instr.get_dest_reg().idx;
  uint32_t rs1   = macro_instr.get_src_reg(0).idx;
  uint32_t rs2   = macro_instr.get_src_reg(1).idx;
  uint32_t rd_hi  = rd  ? (rd + 1)  : 0;
  uint32_t rs2_hi = rs2 ? (rs2 + 1) : 0;

  auto uop = std::allocate_shared<Instr>(pool, uop_uuid, FUType::LSU);
  uop->set_parent_uuid(macro_instr.get_uuid());
  switch (role) {
  case 0:
    uop->set_op_type(LsuType::AMO_CMP);
    uop->set_args(IntrLsuArgs{3, 0, 0});
    uop->set_src_reg(1, rd, RegType::Integer);
    uop->set_src_reg(2, rd_hi, RegType::Integer);
    break;
  case 1:
    uop->set_op_type(amo_type);
    uop->set_args(macro_instr.get_args());
    uop->set_dest_reg(rd, RegType::Integer);
    uop->set_src_reg(0, rs1, RegType::Integer);
    uop->set_src_reg(1, rs2, RegType::Integer);
    uop->set_src_reg(2, rs2_hi, RegType::Integer);
    break;
  default:
    uop->set_op_type(LsuType::AMO_HI);
    uop->set_args(IntrLsuArgs{3, 0, 0});
    uop->set_dest_reg(rd_hi, RegType::Integer);
    break;
  }
  // The comparand is staged per issue slot and operand collector, so no other
  // warp of the slot may issue inside the burst.
  uop->set_fu_lock(role == 0);
  uop->set_fu_unlock(role == 2);
  return uop;
}

Instr::Ptr LsuUopGen::get(const Instr& macro_instr, uint32_t uop_index) {
  uint64_t parent_uuid = macro_instr.get_uuid();
  uint64_t uop_uuid = make_uop_uuid(parent_uuid, uop_index);

  if (auto amo = std::get_if<IntrAmoArgs>(&macro_instr.get_args())) {
    if (uop_index == 0) {
      // The alignment check, a branch-port uop on rs1: it traps when an active
      // lane's address is misaligned, and releases the warp as it resolves.
      // It reads the trap state so that an older mtvec write has landed.
      auto chk_instr = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::ALU);
      chk_instr->set_parent_uuid(parent_uuid);
      bool is_lr = (std::get<AmoType>(macro_instr.get_op_type()) == AmoType::LR);
      chk_instr->set_op_type(BrType::AMOCHK);
      chk_instr->set_args(IntrBrArgs{is_lr ? 1u : 0u, 0, 1u << (amo->width & 0x3)});
      auto rs1 = macro_instr.get_src_reg(0);
      chk_instr->set_src_reg(0, rs1.idx, rs1.type);
      chk_instr->set_fcsr_use(Instr::TRAP_CSRS, 0);
      chk_instr->set_wstall(true);
      return chk_instr;
    }
    uint32_t amo_index = 1 + amo_fenced(amo->rl);
    uint32_t body = amo_body_count(*amo);
    if (body > 1 && uop_index >= amo_index && uop_index < amo_index + body) {
      return amo_pair_uop(pool_, macro_instr, uop_index - amo_index, uop_uuid);
    }
    auto uop_instr = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::LSU);
    uop_instr->set_parent_uuid(parent_uuid);
    if (uop_index == amo_index) {
      uop_instr->set_op_type(macro_instr.get_op_type());
      uop_instr->set_args(*amo);
      // an atomic into x0 writes nothing back
      auto rd = macro_instr.get_dest_reg();
      if (!(rd.type == RegType::Integer && rd.idx == 0)) {
        uop_instr->set_dest_reg(rd.idx, rd.type);
      }
      for (uint32_t i = 0; i < Instr::MAX_REG_SOURCES; ++i) {
        auto rs = macro_instr.get_src_reg(i);
        uop_instr->set_src_reg(i, rs.idx, rs.type);
      }
    } else {
      IntrLsuArgs fence_args{0, 0, 0};
      fence_args.fence_op = (uop_index < amo_index) ? VX_FENCE_REL : VX_FENCE_ACQ;
      uop_instr->set_op_type(LsuType::FENCE);
      uop_instr->set_args(fence_args);
    }
    return uop_instr;
  }

  auto args = std::get<IntrLsuArgs>(macro_instr.get_args());
  if (args.export_mask) {
    // vx_om_export: a one-word record's word at +0, a colour+depth pair's depth
    // at +4; the pair holds the issue lock so no warp splits the record
    bool has_colour = (args.export_mask & 1);
    bool is_depth = !has_colour || (uop_index == 1);
    auto uop_instr = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::LSU);
    uop_instr->set_parent_uuid(parent_uuid);
    uop_instr->set_op_type(LsuType::STORE);
    uop_instr->set_src_reg(0, macro_instr.get_src_reg(0).idx, RegType::Integer);
    uop_instr->set_src_reg(1, macro_instr.get_src_reg(is_depth ? 2 : 1).idx, RegType::Integer);
    uop_instr->set_args(IntrLsuArgs{/*SW*/ 2, 0, (is_depth && has_colour) ? 4 : 0});
    uop_instr->set_fu_lock(uop_index == 0);
    uop_instr->set_fu_unlock(uop_index + 1 == uop_count(macro_instr));
    return uop_instr;
  }
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
  if (args.matrix) {
    // a fragment uop reads its base from rs1 | grp, ORs its column into the
    // offset (whose low 3 bits held the shape) and moves register fd/fs2 + reg_off
    bool is_load = (std::get<LsuType>(macro_instr.get_op_type()) == LsuType::LOAD);
    uint32_t shape = frag::ldm_shape(args.offset);
    auto u = frag::ldm_uop(shape, uop_index);
    auto uop_instr = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::LSU);
    uop_instr->set_parent_uuid(parent_uuid);
    uop_instr->set_op_type(macro_instr.get_op_type());
    uop_instr->set_src_reg(0, macro_instr.get_src_reg(0).idx | u.grp, RegType::Integer);
    if (is_load) {
      uop_instr->set_dest_reg(frag_reg(macro_instr.get_dest_reg().idx, u.reg_off), FpRegType);
    } else {
      uop_instr->set_src_reg(1, frag_reg(macro_instr.get_src_reg(1).idx, u.reg_off), FpRegType);
    }
    // a K-paired packed register moves as a doubleword; a packed word as a
    // word the bytesel places (load) or the data word selects (store)
    IntrLsuArgs uop_args{frag::ldm_whole(shape) ? /*LD*/ 3u : /*LW*/ 2u, /*stride*/ 0, int32_t(frag::ldm_offset(args.offset, shape) | u.col)};
    if (u.word != frag::kLdmWhole) {
      if (is_load) {
        uop_instr->set_dst_bytesel(uint8_t(0x0F << (4 * u.word)));
      } else {
        uop_args.src_word = uint8_t(u.word);
      }
    }
    uop_instr->set_args(uop_args);
    // every uop but the last continues the sequence unlocked, so several
    // warps' fragment accesses interleave at issue as their scalar loads would
    bool last = (uop_index + 1 == uop_count(macro_instr));
    uop_instr->set_fu_lock(last);
    uop_instr->set_fu_unlock(last);
    return uop_instr;
  }
#endif
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
  if (args.width >= 3) {
    // a wide store's uop k moves word k: register fs2 + k, offset + 4k
    auto uop_instr = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::LSU);
    uop_instr->set_parent_uuid(parent_uuid);
    uop_instr->set_op_type(macro_instr.get_op_type());
    uop_instr->set_src_reg(0, macro_instr.get_src_reg(0).idx, RegType::Integer);
    uint32_t fs2 = macro_instr.get_src_reg(1).idx;
    uop_instr->set_src_reg(1, group_reg(fs2, fs2 + uop_index), FpRegType);
    uop_instr->set_args(IntrLsuArgs{/*LW*/ 2, /*stride*/ 0, args.offset + int32_t(4 * uop_index)});
    // every uop but the last continues the sequence unlocked, so several
    // warps' wide stores interleave at issue as their scalar stores would
    bool last = (uop_index + 1 == uop_count(macro_instr));
    uop_instr->set_fu_lock(last);
    uop_instr->set_fu_unlock(last);
    return uop_instr;
  }
#endif

  // Macro encodes elem-size as width: 0=byte (PACKLB), 1=halfword (PACKLH).
  // Each uop is a regular load whose element the bytesel places in the
  // register; the LSU shifts the loaded data into place and
  // OpcUnit::writeback merges by mask. The leading uops load unsigned
  // (LBU/LHU = width + 4) and write their element only. The last loads signed
  // (LB/LH) and writes every byte from its element up, so the packed word is
  // sign-extended to XLEN as Zfinx holds a single in an x register.
  uint32_t elem_bytes = 1u << args.width;
  uint32_t byte_off   = uop_index * elem_bytes;  // byte offset in dst register
  bool last = (uop_index + 1 == uop_count(macro_instr));
  uint32_t uop_width = last ? args.width : (args.width + 4);
  uint32_t wb_bytes = last ? (sizeof(Word) - byte_off) : elem_bytes;
  uint8_t bytesel = uint8_t(((1u << wb_bytes) - 1u) << byte_off);

  auto uop_instr = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::LSU);
  uop_instr->set_parent_uuid(parent_uuid);
  uop_instr->set_op_type(LsuType::LOAD);
  uop_instr->set_dest_reg(macro_instr.get_dest_reg().idx, macro_instr.get_dest_reg().type);
  uop_instr->set_src_reg(0, macro_instr.get_src_reg(0).idx, RegType::Integer);
  uop_instr->set_src_reg(1, macro_instr.get_src_reg(1).idx, RegType::Integer);
  // Per-uop AGU input: stride = uop_index → addr = rs1 + uop_index*rs2 + 0.
  uop_instr->set_args(IntrLsuArgs{uop_width, /*stride*/ uop_index, /*offset*/ 0});
  uop_instr->set_dst_bytesel(bytesel);
  return uop_instr;
}

LsuUnit::LsuUnit(const SimContext &ctx, const char *name, Core *core)
    // the result arbiter's buffer, two entries
    : FuncUnit<LsuUnit, VX_CFG_NUM_LSU_BLOCKS>(ctx, name, core, core, 2, 2)
#ifdef TCU_META_ENABLE
    , TcuReqIn(this, TCU_AGU_PORTS, 2)
    , TcuRspOut(this, TCU_AGU_PORTS)
#endif
    , dc_req_out(this, VX_CFG_NUM_LSU_BLOCKS)
    , lmem_req_out(this, VX_CFG_NUM_LSU_BLOCKS)
    , mem_rsp_in(this, VX_CFG_NUM_LSU_BLOCKS, 1)
    , lmem_ready_in(this, VX_CFG_NUM_LSU_BLOCKS)
    , lmem_write_done_in(this, VX_CFG_NUM_LSU_BLOCKS)
    , drained_out(this)
    , requests_sent_out(this)
    , rsp_bufs_(this, VX_CFG_NUM_LSU_BLOCKS, 2)
    , no_rsp_bufs_(this, VX_CFG_NUM_LSU_BLOCKS, 2)
    , pending_loads_(0)
    , drained_sent_(LSU_BLOCKS_MASK) {
	// the lane-dispatch skid buffer's ready is registered
	for (auto& input : Inputs) {
		input.set_registered_ready(true);
	}
	// so are the result path's buffers'
	for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
		rsp_bufs_.at(b).set_registered_ready(true);
		no_rsp_bufs_.at(b).set_registered_ready(true);
		this->output(b).set_registered_ready(true);
	}
}

void LsuUnit::arbitrate_results(uint32_t b) {
	auto& output = Outputs.at(b);
	if (output.full())
		return;
	for (auto* buf : {&rsp_bufs_.at(b), &no_rsp_bufs_.at(b)}) {
		if (!buf->empty()) {
			output.send(buf->peek(), 1);
			buf->pop();
			return;
		}
	}
}

LsuUnit::~LsuUnit()
{}

// Returns true when block b holds no instruction with requests still to send
// or a read awaiting its response. With LocalMem::WRITE_DRAIN, LMEM writes
// drain through their last pass.
// Operations in the dispatch buffer or the address stages do not hold a
// barrier: an access of the barrier's own warp there has not committed, so the
// warp's pending count holds the barrier instead. A TCU metadata port is part
// of the LSU block it enters.
bool LsuUnit::drained(uint32_t b) const {
#ifdef TCU_META_ENABLE
	// TcuRspOut forwards to the TCU's endpoint, so query via size().
  if (b < TCU_AGU_PORTS && TcuRspOut.at(b).size() != 0) {
    return false;
  }
#endif
  return requests_sent(b) && states_.at(b).pending_reqs.empty();
}

bool LsuUnit::requests_sent(uint32_t b) const {
#ifdef TCU_META_ENABLE
  if (b < TCU_AGU_PORTS && !TcuReqIn.at(b).empty()) {
    return false;
  }
#endif
  const auto &state = states_.at(b);
  return lmem_writes_.at(b) == 0 && state.req_queue.empty();
}

bool LsuUnit::drained() const {
  for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
    if (!this->drained(b)) {
      return false;
    }
  }
  return true;
}

void LsuUnit::on_reset() {
	for (auto& state : states_) {
		state.reset();
	}
	pending_loads_ = 0;
  drained_sent_ = LSU_BLOCKS_MASK;
  requests_sent_ = LSU_BLOCKS_MASK;
  // A dedicated engine accepts its first request without arbitration.
  lmem_ready_.fill(VX_CFG_NUM_LSU_BLOCKS == 1 || VX_CFG_LMEM_WR_ROW_ENABLED);
  lmem_sent_cycle_.fill(-1ull);
  lmem_writes_.fill(0);
}

bool LsuUnit::is_pair_amo(const instr_trace_t* trace) {
	auto* amo_tag = std::get_if<AmoType>(&trace->op_type);
	if (amo_tag == nullptr || VX_CFG_XLEN != 32) {
		return false;
	}
	auto amo_args = std::get<IntrAmoArgs>(trace->instr_ptr->get_args());
	return (amo_args.width == 3);
}

static uint64_t sext_word(uint32_t value) {
	return (uint64_t)(int64_t)(int32_t)value;
}

// AMO_HI retires the old high words of the threads whose atomic went to
// memory; a faulted thread's lane writes nothing.
static void retire_pair_hi(instr_trace_t* hi_trace, const std::vector<uint32_t>& hi, const ThreadMask& hi_mask) {
	hi_trace->tmask &= hi_mask;
	for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
		if (hi_trace->tmask.test(t)) {
			hi_trace->dst_data.at(t).u64 = sext_word(hi.at(t));
		}
	}
}

// The pair atomic claims the state its AMO_CMP opened: the oldest of its warp
// and packet not yet claimed. Its lanes left after the alignment check
// (check_amo) are the ones its AMO_HI retires.
LsuUnit::pair_state_t* LsuUnit::claim_pair(uint32_t b, const instr_trace_t* trace) {
	auto& state = states_.at(b);
	auto it = state.pairs.begin();
	while (it != state.pairs.end()
	    && !(it->wid == trace->wid && it->pid == trace->pid && !it->has_amo)) {
		++it;
	}
	if (it == state.pairs.end()) {
		std::cout << "Error: pair AMO without its AMO_CMP: " << *trace << std::endl;
		std::abort();
	}
	it->has_amo = true;
	it->hi.assign(VX_CFG_NUM_THREADS, 0);
	it->hi_mask = trace->tmask;
	return &*it;
}

// The companion uops of a register-pair atomic. AMO_CMP stages the comparand
// and retires like a store; AMO_HI retires the old high words once the AMO has
// returned every beat, and parks with the pair until then. Returns false on
// output backpressure.
bool LsuUnit::process_pair_uop(uint32_t b, instr_trace_t* trace) {
	auto& state = states_.at(b);
	// it commits without a response, through the no-response buffer
	auto& output = no_rsp_bufs_.at(b);
	auto lsu_type = std::get<LsuType>(trace->op_type);
	if (lsu_type == LsuType::AMO_CMP) {
		if (output.full()) {
			return false;
		}
		pair_state_t ps;
		ps.wid = trace->wid;
		ps.pid = trace->pid;
		ps.cmp.assign(VX_CFG_NUM_THREADS, 0);
		for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
			if (!trace->tmask.test(t)) {
				continue;
			}
			ps.cmp.at(t) = (uint64_t)(uint32_t)trace->src_data[1][t].u
			             | ((uint64_t)(uint32_t)trace->src_data[2][t].u << 32);
		}
		state.pairs.push_back(std::move(ps));
		DT(3, this->name() << " amo-cmp: " << *trace);
		output.push(trace, 1);
		return true;
	}
	assert(lsu_type == LsuType::AMO_HI);
	auto it = state.pairs.begin();
	while (it != state.pairs.end()
	    && !(it->wid == trace->wid && it->pid == trace->pid && it->has_amo && !it->has_hi)) {
		++it;
	}
	if (it == state.pairs.end()) {
		std::cout << "Error: AMO_HI without its AMO: " << *trace << std::endl;
		std::abort();
	}
	if (it->issued && it->beats == 0) {
		if (output.full()) {
			return false;
		}
		retire_pair_hi(trace, it->hi, it->hi_mask);
		DT(3, this->name() << " amo-hi: " << *trace);
		output.push(trace, 1);
		state.pairs.erase(it);
	} else {
		it->has_hi = true;
		it->hi_trace = trace;
	}
	return true;
}

// A pair response retires as two beats, as the hardware's does: the low half
// into the AMO's rd, then the high half into rd+1. The high beat is AMO_HI's
// retirement when it completes the AMO and AMO_HI has arrived, otherwise a
// writeback-less commit-port slot.
bool LsuUnit::process_pair_response(uint32_t b) {
	auto& state = states_.at(b);
	auto& lsu_rsp_in = mem_rsp_in[b];
	auto& lsu_rsp = lsu_rsp_in.peek();
	auto& entry = state.pending_reqs.at(lsu_rsp.tag);
	auto& output = rsp_bufs_.at(b);
	if (output.full()) {
		return false;
	}
	if (!state.rsp_hi_phase) {
		auto trace = entry.trace;
		auto ps = entry.pair;
		state.rsp_pair = ps;
		DT(3, this->name() << " mem-rsp: " << lsu_rsp);
		for (uint32_t lane = 0; lane < lsu_rsp.mask.size(); ++lane) {
			if (!lsu_rsp.mask.test(lane)) {
				continue;
			}
			const auto& lane_info = entry.lanes.at(lane);
			uint32_t off = lane_info.addr & (VX_CFG_MEM_BLOCK_SIZE - 1);
			uint64_t old = 0;
			std::memcpy(&old, lsu_rsp.data.at(lane)->data() + off, 8);
			trace->dst_data.at(lane_info.tid).u64 = sext_word((uint32_t)old);
			ps->hi.at(lane_info.tid) = (uint32_t)(old >> 32);
		}
		if (ps->issued && (ps->beats == 1)) {
			// the AMO's last beat: the AMO retires, and its trace is not
			// touched again
			state.rsp_hi_beat = nullptr;
			output.push(trace, 1);
		} else {
			auto beat_alloc = core_->trace_pool().allocate(1);
			auto beat = new (beat_alloc) instr_trace_t(*trace);
			beat->wb = false;
			beat->eop = false;
			auto hi_alloc = core_->trace_pool().allocate(1);
			state.rsp_hi_beat = new (hi_alloc) instr_trace_t(*beat);
			output.push(beat, 1);
		}
		state.rsp_hi_phase = true;
		return true;
	}
	auto ps = state.rsp_pair;
	if (state.rsp_hi_beat) {
		output.push(state.rsp_hi_beat, 1);
		state.rsp_hi_beat = nullptr;
		ps->beats -= 1;
	} else if (ps->hi_trace) {
		retire_pair_hi(ps->hi_trace, ps->hi, ps->hi_mask);
		DT(3, this->name() << " amo-hi: " << *ps->hi_trace);
		output.push(ps->hi_trace, 1);
		for (auto it = state.pairs.begin(); it != state.pairs.end(); ++it) {
			if (&*it == ps) {
				state.pairs.erase(it);
				break;
			}
		}
	} else {
		// AMO_HI has not reached the unit yet; it retires on arrival
		ps->beats = 0;
	}
	state.rsp_pair = nullptr;
	entry.count -= lsu_rsp.mask.count();
	assert(entry.count == 0);
	state.pending_reqs.release(lsu_rsp.tag);
	pending_loads_ -= lsu_rsp.mask.count();
	state.rsp_hi_phase = false;
	lsu_rsp_in.pop();
	return true;
}

// Work besides a packet in one of its ports: a trace queued, in flight or
// awaiting a response (a fence's token included), or a load outstanding (a
// tick accumulates their latency).
bool LsuUnit::busy() const {
  if (pending_loads_ != 0) {
    return true;
  }
#ifdef TCU_META_ENABLE
  // a response still on its way to the TCU holds the drained level low until
  // the TCU takes it
  for (uint32_t p = 0; p < TCU_AGU_PORTS; ++p) {
    if (TcuRspOut.at(p).size() != 0) {
      return true;
    }
  }
#endif
  for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
    auto &state = states_.at(b);
    if (!state.req_queue.empty() || !state.pending_reqs.empty() || state.staged_reads != 0 || !state.meta_reqs.empty() || state.head_staged || state.remain_addrs != 0 || !state.rsp_tracks.empty() || !state.agu_stage[0].empty() || !state.agu_stage[1].empty() || !state.pairs.empty() || state.rsp_hi_phase) {
      return true;
    }
  }
  return false;
}

void LsuUnit::compute_addrs(uint32_t b, instr_trace_t* trace) {
	// AGU formula: addr[t] = rs1[t] + stride * rs2[t] + offset
	auto& state = states_.at(b);
	state.addr_list.clear();
	auto* lsu_tag = std::get_if<LsuType>(&trace->op_type);
	auto* amo_tag = std::get_if<AmoType>(&trace->op_type);
	const bool is_amo = (amo_tag != nullptr);
	auto& tmask = trace->tmask;
	auto& rs1_data = trace->src_data[0];
	auto& rs2_data = trace->src_data[1];
	// Compare-and-swap alone reads a third operand: the comparand, which the
	// instruction takes from rd. Decode adds rd to the source set for it.
	const bool is_cas = is_amo && (*amo_tag == AmoType::AMOCAS);
	pair_state_t* pair = is_pair_amo(trace) ? this->claim_pair(b, trace) : nullptr;
	state.head_pair = pair;
	uint32_t num_threads = VX_CFG_NUM_THREADS;
	uint32_t data_bytes;
	bool is_write;
	int64_t  offset;
	uint32_t stride;
  uint32_t data_shift = 0; // a store's data word: a packed fragment word
  // A wide load's words are XLEN-bit slots, `slots` to a thread, listed
  // thread-major, then placed in the packet's passes by channel (below).
  uint32_t slots = 1;
	if (is_amo) {
		auto amo_args = std::get<IntrAmoArgs>(trace->instr_ptr->get_args());
		data_bytes = 1u << (amo_args.width & 0x3);
		is_write   = false;        // AMO never writes via the regular store path
		offset     = 0;            // AMO has no immediate offset
		stride     = 0;            // single-word access — addr = rs1[t]
	} else {
		auto lsu_args = std::get<IntrLsuArgs>(trace->instr_ptr->get_args());
		data_bytes = 1u << (lsu_args.width & 0x3);
		is_write   = (lsu_tag && *lsu_tag == LsuType::STORE);
		offset     = lsu_args.offset;
		stride     = lsu_args.stride;
    data_shift = 32 * lsu_args.src_word;
    if (is_write && lsu_args.width > 3)
      std::abort();
#ifdef LSU_WIDE_ENABLE
    if (lsu_args.wide) {
      slots = (4 * lsu_args.wide) / data_bytes;
    }
#endif
	}
  // The per-thread slot is tid-stable: entry index == tid (a wide load's
  // slot s of thread t is entry t * slots + s until the passes place it,
  // on a lane of the thread's channel), inactive threads hold a
  // size-0 hole. Lane position downstream is entry % NUM_LSU_LANES, the
  // same fixed binding the hardware LSU uses. Compacting
  // active threads into low lanes would let the same thread's consecutive
  // accesses ride different per-lane channels when the thread mask changes
  // between them, and the per-bank arbiter could then reorder same-address
  // requests.
  for (uint32_t f = 0; f < num_threads * slots; ++f) {
    uint32_t t = f / slots;
		mem_addr_size_t e;
		e.addr = 0;
		e.size = 0;
		e.tid  = t;
		e.data = 0;
		e.amo_cmp = 0;
#ifdef LSU_WIDE_ENABLE
    e.slot = f % slots;
#endif
		if (tmask.test(t)) {
			// AGU result is VX_CFG_XLEN-bit wide.
			// Cast through Word so 32-bit VX_CFG_XLEN doesn't carry sign-extended
			// upper bits into the 64-bit address field.
			e.addr = Word(rs1_data[t].i + (uint64_t)stride * rs2_data[t].u + offset);
#ifdef LSU_WIDE_ENABLE
      e.addr = Word(e.addr + uint64_t(e.slot) * data_bytes);
#endif
			e.size = data_bytes;
			if (StackInterleave::contains(e.addr)) {
				// Interleaving is word-granular; a wider access would straddle two threads.
				if (e.size > StackInterleave::WORD_SIZE) {
					std::cout << "Error: stack access wider than a word: addr=0x" << std::hex
					          << e.addr << std::dec << ", size=" << e.size << std::endl;
					std::abort();
				}
				e.addr = StackInterleave::map(e.addr);
			}
			// The datapath has no misalignment support: only a naturally aligned
			// access is guaranteed to sit inside one memory block, which is what
			// lets a lane's payload pack into a single block downstream.
			// The hardware LSU enforces the same contract, so modelling
			// anything looser here would let a shader pass in simulation and fail
			// on the device.
			if ((e.addr % e.size) != 0) {
				std::cout << "Error: misaligned memory access: addr=0x" << std::hex
				          << e.addr << std::dec << ", size=" << e.size << std::endl;
				std::abort();
			}
			if (is_write || is_amo) {
				// Stores carry rs2 as data; AMOs carry rs2 as the RMW operand
				// (LR encodes rs2 = x0, so the captured value is 0).
				e.data = rs2_data[t].u64;
			}
      if (is_write) {
        e.data >>= data_shift;
      }
      if (is_cas) {
        e.amo_cmp = trace->src_data[2][t].u64;
      }
      if (pair) {
				// the operand is the rs2 pair; the comparand was staged by AMO_CMP
				e.data = (uint64_t)(uint32_t)rs2_data[t].u
				       | ((uint64_t)(uint32_t)trace->src_data[2][t].u << 32);
				e.amo_cmp = is_cas ? pair->cmp.at(t) : 0;
			}
		}
		state.addr_list.push_back(e);
	}
#ifdef LSU_WIDE_ENABLE
  if (slots > 1) {
    // Every slot of a thread rides a lane of the thread's own D-cache
    // channel, the LPC lanes the coalescer merges into one port, as the
    // thread's other accesses do: each port keeps its own order up to the
    // banks, and only that orders a thread's load behind its older store
    // to the same word. A channel's LPC * slots entries are thread-major,
    // and pass j takes the channel's LPC entries (j + rot) % slots, rot
    // stepping one every DCACHE_CHANNELS / slots channels, so a pass reads
    // LPC consecutive words in each channel at every residue modulo
    // NUM_LSU_LANES words (VX_lsu_block).
    constexpr uint32_t L = VX_CFG_NUM_LSU_LANES;
    constexpr uint32_t LPC = L / DCACHE_CHANNELS;
    const uint32_t chunk = L * slots;
    auto &passes = state.wide_passes;
    passes.assign(state.addr_list.size(), mem_addr_size_t{});
    for (uint32_t f = 0; f < state.addr_list.size(); ++f) {
      uint32_t p = f / chunk;
      uint32_t v = (f % chunk) / slots; // the thread's lane in its packet
      uint32_t c = v / LPC;
      uint32_t q = (v % LPC) * slots + f % slots;
      uint32_t rot = (DCACHE_CHANNELS >= slots) ? (c / (DCACHE_CHANNELS / slots)) : c;
      uint32_t j = (q / LPC + slots - rot % slots) % slots;
      passes.at(p * chunk + j * L + c * LPC + q % LPC) = state.addr_list.at(f);
    }
    state.addr_list.swap(passes);
  }
#endif
  // Trailing holes never issue anything; trim them so the last beat that
  // carries a request is also the one that marks end-of-packet.
  while (!state.addr_list.empty() && state.addr_list.back().size == 0) {
    state.addr_list.pop_back();
  }
  state.remain_addrs = state.addr_list.size();
}

static bool amo_is_lr(const instr_trace_t *trace) {
  const auto *amo_type = std::get_if<AmoType>(&trace->op_type);
  return amo_type && (*amo_type == AmoType::LR);
}

// An atomic with an active lane whose address (rs1) is not aligned to the
// access size, a register-pair atomic with one in the stack window
// (StackInterleave::splits), or an atomic other than LR with one in the I/O
// window (in_io_window), performs no access from that lane's packet on:
// its warp traps through the atomic's check, and the instruction's later
// packets fault too. Its earlier packets go to memory. The faulted lanes leave
// the mask, so they write nothing.
void LsuUnit::check_amo(uint32_t b, instr_trace_t* trace) {
	auto& state = states_.at(b);
	state.amo_checked = trace;
	state.amo_partial = false;
	state.amo_full = false;
	auto amo_args = std::get<IntrAmoArgs>(trace->instr_ptr->get_args());
	uint32_t size = 1u << (amo_args.width & 0x3);
	auto& rs1_data = trace->src_data[0];
	uint32_t num_threads = VX_CFG_NUM_THREADS;
	uint32_t from = num_threads;
	if (state.amo_fault_open) {
		from = 0;
	} else {
		for (uint32_t t = 0; t < num_threads; ++t) {
      if (trace->tmask.test(t) && ((rs1_data[t].u % size) != 0 || StackInterleave::splits(rs1_data[t].u, size) || (!amo_is_lr(trace) && in_io_window(rs1_data[t].u)))) {
        from = t - (t % VX_CFG_NUM_LSU_LANES);
        break;
      }
    }
  }
  bool faulted = (from < num_threads);
  state.amo_fault_open = faulted && !trace->eop;
	if (!faulted)
		return;
	for (uint32_t t = from; t < num_threads; ++t) {
		trace->tmask.reset(t);
	}
	state.amo_partial = trace->tmask.any();
	state.amo_full = !state.amo_partial;
	DT(3, this->name() << " amo-fault: from=" << from << ", " << *trace);
}

// Per-cycle response handler. Consumes at most one response packet
// from lmem_switch and forwards through to writeback when the
// originating request retires. Includes the per-lane response
// formatter (sign- or zero-extend) and the response demux that
// matches each fragment back to its in-flight request entry.
void LsuUnit::process_response_step(uint32_t b) {
	auto& lsu_rsp_in = mem_rsp_in[b];
	if (lsu_rsp_in.empty())
		return;
	auto& state = states_.at(b);
	auto& lsu_rsp = lsu_rsp_in.peek();
	auto& entry = state.pending_reqs.at(lsu_rsp.tag);
	if (entry.pair) {
		this->process_pair_response(b);
		return;
	}

#ifdef TCU_META_ENABLE
	// TCU metadata response: forward the fragment with the client's tag
	// restored; no register writeback, no trace retirement.
	if (entry.is_tcu) {
		if (TcuRspOut.at(b).full())
			return; // stall
		LsuRsp fwd = lsu_rsp;
		fwd.tag = entry.client_tag;
		TcuRspOut.at(b).send(fwd);
		DT(3, this->name() << " tcu-meta-rsp: " << fwd);
		entry.count -= lsu_rsp.mask.count();
		if (entry.count == 0) {
			state.pending_reqs.release(lsu_rsp.tag);
		}
		lsu_rsp_in.pop();
		return;
	}
#endif

  // A fence retires through the response buffer as a load does. Its answer
  // opens the block's input from the next cycle.
  if (entry.is_flush) {
    auto &output = rsp_bufs_.at(b);
    if (output.full()) {
      return; // stall
    }
    DT(3, this->name() << " fence-token-rsp: " << lsu_rsp);
		entry.count -= lsu_rsp.mask.count();
		if (entry.count == 0) {
      auto trace = entry.trace;
      state.pending_reqs.release(lsu_rsp.tag);
      state.fence_lock = false;
      output.push(trace, 1);
      DT(3, this->name() << " fence-unlock: " << *trace);
    }
		lsu_rsp_in.pop();
		return;
	}

	auto trace = entry.trace;
	auto& output = rsp_bufs_.at(b);
  // The response ready is the response buffer's room, so a full buffer
  // holds every fragment, also one that completes nothing.
  if (output.full())
    return; // stall
  DT(3, this->name() << " mem-rsp: " << lsu_rsp);
  assert(entry.count != 0);

#ifdef LSU_WIDE_ENABLE
  // a wide load's slots are placed raw; writeback splits them into words
  const bool is_load = entry.is_load && !entry.is_wide;
  if (entry.is_wide) {
    // each lane's slot, raw, into the thread's words: 0-1 in dst_data,
    // 2-3 in dst_data_hi
    uint32_t slot_bytes = 1u << (entry.lsu_args.width & 0x3);
    for (uint32_t lane = 0; lane < lsu_rsp.mask.size(); ++lane) {
      if (!lsu_rsp.mask.test(lane))
        continue;
      const auto &lane_info = entry.lanes.at(lane);
      assert(lsu_rsp.data.at(lane) && "LOAD response must carry line payload");
      uint32_t off = lane_info.addr & (VX_CFG_MEM_BLOCK_SIZE - 1);
      uint64_t read_data = 0;
      std::memcpy(&read_data, lsu_rsp.data.at(lane)->data() + off, slot_bytes);
      uint32_t pos = lane_info.slot * slot_bytes;
      uint64_t &dst = (pos < 8) ? entry.trace->dst_data.at(lane_info.tid).u64
                                : entry.trace->dst_data_hi.at(lane_info.tid);
      uint32_t sh = 8 * (pos % 8);
      uint64_t m = (slot_bytes == 8) ? ~0ull : (((1ull << (8 * slot_bytes)) - 1) << sh);
      dst = (dst & ~m) | ((read_data << sh) & m);
    }
  }
#else
  const bool is_load = entry.is_load;
#endif
  if (is_load) {
    uint32_t data_bytes = 1u << (entry.lsu_args.width & 0x3);
    uint32_t data_width = 8 * data_bytes;
    // the bytesel's lowest byte places the data (0xF0: a packed fragment's
    // high word)
    uint8_t data_bs = trace->dst_bytesel;
    uint32_t byte_off = (data_bs == 0) ? 0 : (uint32_t)__builtin_ctz(data_bs);

    for (uint32_t lane = 0; lane < lsu_rsp.mask.size(); ++lane) {
      if (!lsu_rsp.mask.test(lane))
        continue;
      const auto &lane_info = entry.lanes.at(lane);
      assert(lsu_rsp.data.at(lane) && "LOAD response must carry line payload");
      uint32_t off = lane_info.addr & (VX_CFG_MEM_BLOCK_SIZE - 1);
      uint64_t read_data = 0;
      std::memcpy(&read_data, lsu_rsp.data.at(lane)->data() + off, data_bytes);
      // Format the loaded value at low bits per RISC-V load semantics.
      uint64_t formatted = 0;
      switch (entry.lsu_args.width) {
      case 0: // LB
        formatted = (uint64_t)(int64_t)sext((Word)read_data, data_width);
        break;
      case 1: // LH
      case 2: // LW
        formatted = (uint64_t)(int64_t)sext((Word)read_data, data_width);
        break;
      case 3: // LD
      case 4: // LBU
      case 5: // LHU
      case 6: // LWU
        formatted = read_data;
        break;
      default:
        std::abort();
      }
      // Place at the bytesel-specified position.
      auto &dst = entry.trace->dst_data.at(lane_info.tid);
      dst.u64 = formatted << (8 * byte_off);
    }
  }
  entry.count -= lsu_rsp.mask.count(); // track remaining
  entry.returned += lsu_rsp.mask.count();
  bool is_final = (entry.count == 0);
  uint32_t returned = entry.returned;
  uint32_t track_id = entry.track;
  bool final_eop = entry.eop;
#ifdef LSU_WIDE_ENABLE
  // a wide load's pass carries its part of a phase to the lane gather
  const bool wide_beat = entry.is_wide;
  if (wide_beat && is_final) {
    // the packet retires with the last of its passes' responses
    auto it = state.wide_tracks.find(trace);
    assert(it != state.wide_tracks.end() && it->second.outstanding != 0);
    final_eop = (--it->second.outstanding == 0) && it->second.last_issued;
    if (final_eop) {
      state.wide_tracks.erase(it);
    }
  }
  const int wide_pid = entry.beat_pid;
  const uint16_t wide_bs = uint16_t((trace->dst_bytesel & 0xFF) | (entry.beat_phase << 8));
#endif
	if (is_final) {
		state.pending_reqs.release(lsu_rsp.tag);
	}
	// The instruction's last response is the final fragment of its last
	// outstanding request once its final request has issued.
	bool rsp_last = false;
	if (is_final) {
		auto& track = state.rsp_tracks.at(track_id);
		assert(track.outstanding != 0);
		if (--track.outstanding == 0 && track.last_issued) {
			rsp_last = true;
			state.rsp_tracks.release(track_id);
		}
	}
  if (is_final && final_eop) {
		trace->rsp_tracked = true;
		trace->rsp_last = rsp_last;
#ifdef LSU_WIDE_ENABLE
    if (wide_beat) {
      trace->pid = wide_pid;
      trace->dst_bytesel = wide_bs;
    }
#endif
		output.push(trace, 1);
  } else if (is_final) {
    // A request that is not the instruction's last answers in a
    // writeback-less beat that carries no retirement.
    auto beat_alloc = core_->trace_pool().allocate(1);
    auto beat = new (beat_alloc) instr_trace_t(*trace);
    beat->wb = false;
    beat->eop = false;
		beat->rsp_tracked = true;
		beat->rsp_last = rsp_last;
#ifdef LSU_WIDE_ENABLE
    if (wide_beat) {
      beat->pid = wide_pid;
      beat->dst_bytesel = wide_bs;
    }
#endif
		output.push(beat, 1);
  }
  // A fragment that leaves lanes of its request outstanding takes no beat:
  // the request answers once, with all its lanes, when its last one returns,
  // and its lanes stay outstanding loads until then (VX_CSR_MPM_LOAD_LT
  // counts a lane until the scheduler's whole response fires).
  if (is_final) {
    pending_loads_ -= returned;
  }
  lsu_rsp_in.pop();
}

// Move ONE trace from the address stages into the dispatch-side req_queue per
// cycle, then advance the stages and refill them from Inputs[b]. At most one
// transaction/cycle: the trace is not dispatchable until the next cycle, so
// req_queue adds a real cycle of latency, and the address stages one more each
// (the address sum, and past 32 bits its stack interleave, each registered
// with the request). Each stage is a two-entry skid buffer: it passes one request per
// cycle and, while the next stage refuses, holds a second, so a stalled LSU
// keeps four requests in the stages, not two. A while-loop here would
// fabricate write bandwidth and collapse that latency to zero.
void LsuUnit::ingest_inputs(uint32_t b, bool queue_room, uint32_t reads_held, bool fence_held) {
  auto& state = states_.at(b);
	auto& input = Inputs.at(b);
  auto &stage0 = state.agu_stage[0];
  auto &stage1 = state.agu_stage[1];
  // a stage's ready is its skid slot being empty as the cycle begins
  bool stage0_ready = (stage0.size() < 2);
  bool stage1_ready = (stage1.size() < 2);
  this->ingest_staged(b, queue_room, reads_held, fence_held);
  if (state.kAguStages > 1 && stage1_ready && !stage0.empty()) {
    stage1.push(stage0.front());
    stage0.pop();
  }
#ifdef LSU_WIDE_ENABLE
  if (state.hold_passes != 0) {
    // the packet's later passes: an active one waits for the stage, an empty
    // one only takes the cycle; the input is free after the last
    if ((state.hold_empty & 1) || stage0_ready) {
      state.hold_empty >>= 1;
      if (--state.hold_passes == 0) {
        input.pop();
      }
    }
    return;
  }
#endif
  if (stage0_ready && !input.empty()) {
    auto trace = input.peek();
    stage0.push(trace);
#ifdef LSU_WIDE_ENABLE
    if (wide_input_hold(trace, &state.hold_passes, &state.hold_empty)) {
      return;
    }
#endif
    input.pop();
  }
}

#ifdef LSU_WIDE_ENABLE
// A wide load packet's passes after its first, up to its last active pass:
// lane l of pass j reads slot j * L + l of the packet's thread-major slots
// (S per thread), so thread t's slots fall in passes (t * S) / L through
// (t * S + S - 1) / L.
bool LsuUnit::wide_input_hold(const instr_trace_t *trace, uint32_t *passes, uint32_t *empty) {
  auto lsu_tag = std::get_if<LsuType>(&trace->op_type);
  if (!lsu_tag || *lsu_tag != LsuType::LOAD)
    return false;
  auto la = std::get<IntrLsuArgs>(trace->instr_ptr->get_args());
  if (!la.wide)
    return false;
  const uint32_t L = VX_CFG_NUM_LSU_LANES;
  const uint32_t S = (4 * la.wide) / (1u << (la.width & 0x3));
  const uint32_t t0 = (trace->pid < 0) ? 0 : uint32_t(trace->pid) * L;
  uint32_t active = 0;
  for (uint32_t t = 0; t < L; ++t) {
    if (trace->tmask.test(t0 + t)) {
      for (uint32_t s = 0; s < S; ++s) {
        active |= 1u << ((t * S + s) / L);
      }
    }
  }
  if (active <= 1)
    return false;
  uint32_t span = 32 - __builtin_clz(active);
  *passes = span - 1;
  *empty = ~(active >> 1) & ((1u << (span - 1)) - 1);
  return true;
}
#endif

void LsuUnit::ingest_staged(uint32_t b, bool queue_room, uint32_t reads_held, bool fence_held) {
  auto &state = states_.at(b);
  // A fence's earlier packets retire at once through the no-response path,
  // sending nothing, so they wait for no room in the request queue. The
  // fence lock holds them as it holds every packet of the block.
  bool skip_head = false;
  if (!fence_held && !state.agu_out().empty()) {
    auto head = state.agu_out().front();
    auto head_type = std::get_if<LsuType>(&head->op_type);
    skip_head = head_type && *head_type == LsuType::FENCE && !head->eop;
    if (skip_head && !no_rsp_bufs_.at(b).full()) {
      no_rsp_bufs_.at(b).push(head, 1);
      state.agu_out().pop();
    }
  }
  if (!queue_room) {
    return;
  }
#ifdef TCU_META_ENABLE
	// The TCU metadata client and the block's own requests share the request
	// queue, one entry per cycle, granted round-robin.
	bool meta_req = (b < TCU_AGU_PORTS)
	             && !TcuReqIn.at(b).empty()
	             && (reads_held < VX_CFG_LSU_PENDING_SIZE);
  if (meta_req && (state.agu_out().empty() || !state.meta_last)) {
    state.meta_reqs.push_back(TcuReqIn.at(b).peek());
    TcuReqIn.at(b).pop();
    state.push_req(nullptr);
    ++state.staged_reads;
    state.meta_last = true;
    return;
  }
#endif
  if (skip_head || state.agu_out().empty()) {
    return;
  }
  // While a fence is out, nothing else of the block enters the request
  // queue: the block's input is held from the fence's request until its
  // response, so a later store does not commit, and its warp does not move
  // on, before the fence is answered. The lock is a register: the cycle that
  // answers the fence still holds the input.
  if (fence_held) {
    return;
  }
  auto trace = state.agu_out().front();
  auto lsu_type_tag = std::get_if<LsuType>(&trace->op_type);
  // a fence's request goes with its last packet, on every lane
  const bool is_fence = lsu_type_tag && *lsu_type_tag == LsuType::FENCE;
  // a fence's token is answered like a read, so it holds a pending slot too
  const bool is_read = !lsu_type_tag || *lsu_type_tag == LsuType::LOAD || is_fence;
  if (is_read) {
    if (reads_held >= VX_CFG_LSU_PENDING_SIZE) {
      return;
    }
    ++state.staged_reads;
  }
  if (lsu_type_tag && *lsu_type_tag == LsuType::STORE) {
    // A store commits as the request queue accepts it, through the
    // no-response path, and is sent to memory later. The commit stage
    // retires the trace, so the queue keeps a copy of its own.
    if (no_rsp_bufs_.at(b).full()) {
      return;
    }
    auto copy = new (core_->trace_pool().allocate(1)) instr_trace_t(*trace);
    no_rsp_bufs_.at(b).push(trace, 1);
    trace = copy;
  }
  if (is_fence) {
    state.fence_lock = true;
    DT(3, this->name() << " fence-lock: " << *trace);
  }
  state.push_req(trace);
  state.agu_out().pop();
#ifdef TCU_META_ENABLE
	state.meta_last = false;
#endif
}

bool LsuUnit::req_ready(uint32_t b, bool to_dc, bool to_lmem) {
  if (to_dc && dc_req_out[b].full()) {
    return false;
  }
  if (!to_lmem) {
    return true;
  }
  // The switch's local buffer holds one request, with a combinational ready:
  // it takes the next when empty, or as local memory takes the one it holds.
  auto &out = lmem_req_out[b];
  if (out.size() == 0) {
    return true;
  }
  return (out.size() == 1) && lmem_ready_.at(b) && (lmem_sent_cycle_.at(b) != SimPlatform::instance().cycles());
}

void LsuUnit::send_req(uint32_t b, const LsuReq &req) {
  uint32_t num_lanes = req.mask.size();
  LsuReq dc_req(num_lanes);
  LsuReq lmem_req(num_lanes);
  for (auto *part : {&dc_req, &lmem_req}) {
    part->op = req.op;
    part->flags = req.flags;
    part->tids = req.tids;
    part->tag = req.tag;
    part->cid = req.cid;
    part->wid = req.wid;
    part->uuid = req.uuid;
  }
  for (uint32_t i = 0; i < num_lanes; ++i) {
    if (!req.mask.test(i)) {
      continue;
    }
    auto &part = (get_addr_type(req.addrs.at(i)) == AddrType::Shared) ? lmem_req : dc_req;
    part.mask.set(i);
    part.addrs.at(i) = req.addrs.at(i);
    part.data.at(i) = req.data.at(i);
    part.byteen.at(i) = req.byteen.at(i);
    part.amo_cmp.at(i) = req.amo_cmp.at(i);
  }
  if (dc_req.mask.any()) {
    dc_req_out[b].send(dc_req);
    DT(4, this->name() << " dc-req: " << dc_req);
  }
  if (lmem_req.mask.any()) {
    if (LocalMem::WRITE_DRAIN && (req.is_write() || req.is_amo())) {
      ++lmem_writes_.at(b);
    }
    lmem_req_out[b].send(lmem_req);
    lmem_sent_cycle_.at(b) = SimPlatform::instance().cycles();
    DT(4, this->name() << " lmem-req: " << lmem_req);
  }
}

// The fence travels to the data cache as a flush token behind every request
// the block issued before it. It goes out on every lane, whatever the thread
// mask: the block's older requests travel on all of them, and each copy only
// follows those on its own lane. The cache
// answers once it has drained, flushed and invalidated, so the fence holds
// the block until the token's response returns.
void LsuUnit::send_fence_token(uint32_t b, instr_trace_t *trace) {
  auto &state = states_.at(b);
  uint32_t base = ((VX_CFG_NUM_THREADS - 1) / VX_CFG_NUM_LSU_LANES) * VX_CFG_NUM_LSU_LANES;
	LsuReq lsu_req(VX_CFG_NUM_LSU_LANES);
	lsu_req.op = MemOp::LD;
	lsu_req.flags.flush = 1;
	lsu_req.flags.fence_op = std::get<IntrLsuArgs>(trace->instr_ptr->get_args()).fence_op;
	std::vector<mem_addr_size_t> lane_entries(VX_CFG_NUM_LSU_LANES);
	for (uint32_t i = 0; i < VX_CFG_NUM_LSU_LANES; ++i) {
		lsu_req.mask.set(i);
		lsu_req.tids.at(i) = base + i;
	}
	uint32_t count = lsu_req.mask.count();
  pending_req_t entry{trace, count, true, std::move(lane_entries), IntrLsuArgs{}, false};
  entry.is_flush = true;
	lsu_req.tag  = state.pending_reqs.allocate(std::move(entry));
	lsu_req.cid  = trace->cid;
	lsu_req.wid  = trace->wid;
	lsu_req.uuid = trace->uuid;
  this->send_req(b, lsu_req);
  DT(3, this->name() << " fence-token: " << lsu_req);
}

// Per-cycle request handler. Dispatches at most one batch (one
// memory-side mem_req) per call. The head trace stays at the queue
// front until all its batches are issued (req_sent_all-driven).
void LsuUnit::process_request_step(uint32_t b) {
	auto& state = states_.at(b);

#ifdef TCU_META_ENABLE
  // TCU metadata client (blocks below TCU_AGU_PORTS): its request leaves the
  // shared request queue in order with the block's own. The wire tag
  // is re-allocated from pending_reqs so it stays unique on the switch; the
  // client's own tag is restored on the response. An independent client, so
  // not gated by the fence lock.
  if (!state.req_queue.empty() && state.req_queue.front() == nullptr) {
		const LsuReq& meta_req = state.meta_reqs.front();
		bool to_dc = false, to_lmem = false;
		for (uint32_t i = 0; i < VX_CFG_NUM_LSU_LANES; ++i) {
			if (meta_req.mask.test(i)) {
				bool local = (get_addr_type(meta_req.addrs.at(i)) == AddrType::Shared);
				to_lmem |= local;
				to_dc   |= !local;
			}
		}
    if (!state.pending_reqs.full() && this->req_ready(b, to_dc, to_lmem)) {
      LsuReq lsu_req = meta_req;
			uint32_t count = lsu_req.mask.count();
			std::vector<mem_addr_size_t> lane_entries(VX_CFG_NUM_LSU_LANES);
			for (uint32_t i = 0; i < VX_CFG_NUM_LSU_LANES; ++i) {
				if (!lsu_req.mask.test(i)) {
					continue;
				}
				mem_addr_size_t e;
				e.addr    = lsu_req.addrs.at(i);
				e.size    = 4;
				e.data    = 0;
				e.amo_cmp = 0;
				e.tid     = lsu_req.tids.at(i);
				lane_entries.at(i) = e;
			}
			IntrLsuArgs meta_args{};
			meta_args.width = 2; // 32-bit metadata words
			pending_req_t entry{nullptr, count, true, std::move(lane_entries), meta_args, true};
			entry.is_tcu     = true;
			entry.client_tag = lsu_req.tag;
			uint32_t tag = state.pending_reqs.allocate(std::move(entry));
			lsu_req.tag = tag;
      this->send_req(b, lsu_req);
      DT(3, this->name() << " tcu-meta-req: " << lsu_req);
			state.meta_reqs.pop_front();
			state.pop_req();
			--state.staged_reads;
    }
    return; // one request per cycle into the switch
	}
#endif

  // A partially faulted atomic holds the block until its requests are
	// answered.
	if (state.fault_hold != nullptr) {
		for (uint32_t i = 0; i < VX_CFG_LSU_PENDING_SIZE; ++i) {
			if (state.pending_reqs.contains(i) && state.pending_reqs.at(i).trace == state.fault_hold)
				return;
		}
		state.fault_hold = nullptr;
	}

	if (state.req_queue.empty())
		return;

	auto trace = state.req_queue.front();
	auto* lsu_tag = std::get_if<LsuType>(&trace->op_type);
	auto* amo_tag = std::get_if<AmoType>(&trace->op_type);
	if (!lsu_tag && !amo_tag) {
		// Trace landed on the LSU with neither LsuType nor AmoType. This
		// would only happen on a build mismatch (VX_CFG_EXT_A_ENABLE off but
		// decode emitted AmoType, or unrelated op_type alias).
		std::abort();
	}
#if !VX_CFG_EXT_A_ENABLED
	if (amo_tag) {
		// AMO ops are unsupported in this build.
		std::abort();
	}
#endif
	if (lsu_tag && (*lsu_tag == LsuType::AMO_CMP || *lsu_tag == LsuType::AMO_HI)) {
		if (this->process_pair_uop(b, trace)) {
			state.pop_req();
		}
		return;
	}
	const bool is_amo   = (amo_tag != nullptr);
	const bool is_fence = (lsu_tag && *lsu_tag == LsuType::FENCE);
	const bool is_write = (lsu_tag && *lsu_tag == LsuType::STORE);
	// A register-pair atomic issues one thread per beat: the hardware carries
	// its 64-bit operand on two adjacent lanes that the coalescer fuses.
	const bool is_pair = is_pair_amo(trace);
	const uint32_t beat_lanes = is_pair ? 1 : VX_CFG_NUM_LSU_LANES;

	if (is_fence) {
    // The cache cannot see older local writes. Another LSU block or a DMA
    // port could reach them before they leave the switch, or before their
    // last pass with the DMA ports or row engines.
    constexpr bool kReleaseDrain = (VX_CFG_NUM_LSU_BLOCKS > 1) || LocalMem::WRITE_DRAIN;
    auto fence_op = std::get<IntrLsuArgs>(trace->instr_ptr->get_args()).fence_op;
    if (kReleaseDrain && (fence_op & VX_FENCE_REL) && (lmem_req_out[b].size() != 0 || lmem_writes_.at(b) != 0)) {
      return;
    }
    // the token's lanes carry no address: it goes to the data cache
    if (state.pending_reqs.full() || !this->req_ready(b, true, false)) {
      return;
    }
    this->send_fence_token(b, trace);
    state.pop_req();
    --state.staged_reads;
    return;
	}

	if (is_amo && state.amo_checked != trace) {
		this->check_amo(b, trace);
	}
	if (is_amo && state.amo_full) {
		// performs no access: retires writing nothing. As the instruction's
		// last packet it holds the block until the requests of its earlier
		// packets are answered, then closes their response track, which
		// would otherwise take the next instruction's requests.
		uint32_t track_id = trace->eop ? state.open_track : kNoTrack;
		if (track_id != kNoTrack && state.rsp_tracks.at(track_id).outstanding != 0) {
			return; // stall
		}
		if (no_rsp_bufs_.at(b).full())
			return; // stall
		assert(state.remain_addrs == 0);
		if (track_id != kNoTrack) {
			state.rsp_tracks.release(track_id);
			state.open_track = kNoTrack;
		}
		// the read slot reserved at entry
		--state.staged_reads;
		state.amo_full = false;
		state.amo_checked = nullptr;
		if (is_pair) {
			// no beat goes: its AMO_HI retires on arrival, writing nothing
			auto pair = this->claim_pair(b, trace);
			pair->issued = true;
		}
		no_rsp_bufs_.at(b).push(trace, 1);
		state.pop_req();
		return;
	}

	// check pending queue capacity. AMO always needs a return → reserve
	// like a load, even though it carries write-bearing semantics.
	if ((!is_write || is_amo) && state.pending_reqs.full()) {
		if (!trace->log_once(true)) {
			DT(4, this->name() << " queue-full: " << *trace);
		}
		return;
	} else {
		trace->log_once(false);
	}

	// First time we see this trace: derive the per-lane addr/size/data
	// list via compute_addrs(). Persists across multi-batch dispatch via
	// state.remain_addrs; rebuilt only when the previous trace is fully
	// drained.
	if (state.remain_addrs == 0) {
		this->compute_addrs(b, trace);
		state.head_staged = !is_write || is_amo;
	}

	// A store committed when the queue accepted it. AMO always returns to rd,
	// so it is not direct-commit even though it carries a side-effect write.
	bool direct_commit = !is_write && 0 == state.addr_list.size() && !is_amo;

#ifdef LSU_WIDE_ENABLE
  // A wide load's packet is served in `slots` passes, one beat each.
  uint32_t wide_slots = 0;
  if (lsu_tag && *lsu_tag == LsuType::LOAD) {
    auto la = std::get<IntrLsuArgs>(trace->instr_ptr->get_args());
    if (la.wide) {
      wide_slots = (4 * la.wide) / (1u << (la.width & 0x3));
    }
  }
  bool wide_bubble = false;
#endif

	// Skip beats whose tid group is entirely inactive — nothing to issue.
	while (state.remain_addrs != 0) {
		uint32_t t0 = state.addr_list.size() - state.remain_addrs;
		uint32_t n  = std::min<uint32_t>(beat_lanes, state.remain_addrs);
		bool any = false;
		for (uint32_t i = 0; i < n; ++i) {
			if (state.addr_list.at(t0 + i).size != 0) {
				any = true;
				break;
			}
		}
		if (any)
			break;
#ifdef LSU_WIDE_ENABLE
    if (wide_slots != 0) {
      // a pass of the packet without an active thread takes a cycle when a
      // later pass of the packet has one; the packet ends with its last
      // active pass, so trailing empty passes take none
      uint32_t g0 = (t0 / (beat_lanes * wide_slots)) * (beat_lanes * wide_slots);
      uint32_t g1 = std::min<uint32_t>(g0 + beat_lanes * wide_slots, state.addr_list.size());
      for (uint32_t i = t0 + n; i < g1; ++i) {
        if (state.addr_list.at(i).size != 0) {
          wide_bubble = true;
          break;
        }
      }
      if (wide_bubble)
        break;
    }
#endif
		state.remain_addrs -= n;
	}

#ifdef LSU_WIDE_ENABLE
  if (wide_bubble) {
    state.next_pass_enter(state.req_cycle.front(), true);
    state.remain_addrs -= std::min<uint32_t>(beat_lanes, state.remain_addrs);
    assert(state.remain_addrs != 0);
    return;
  }
#endif

	// Check output backpressure AFTER skipping inactive beats: only the last
	// active beat commits the trace to the no-response buffer, and leading
	// inactive beats can make this call that last beat even when the entry
	// remain_addrs exceeded a single beat. Testing full() against the
	// post-skip remainder ensures the direct-commit send below never
	// overflows.
	if (direct_commit && state.remain_addrs <= VX_CFG_NUM_LSU_LANES) {
		if (no_rsp_bufs_.at(b).full())
			return; // stall
	}

	if (state.remain_addrs != 0) {
		// check backpressure at the switch buffers this beat addresses
		uint32_t beat_t0 = state.addr_list.size() - state.remain_addrs;
		uint32_t beat_len = std::min<uint32_t>(beat_lanes, state.remain_addrs);
		bool to_dc = false, to_lmem = false;
		for (uint32_t i = 0; i < beat_len; ++i) {
			auto& entry = state.addr_list.at(beat_t0 + i);
			if (entry.size == 0)
				continue;
			bool local = (get_addr_type(entry.addr) == AddrType::Shared);
			to_lmem |= local;
			to_dc   |= !local;
		}
    if (!this->req_ready(b, to_dc, to_lmem))
      return; // stall

		// setup memory request
		LsuReq lsu_req(VX_CFG_NUM_LSU_LANES);
		// LsuReq.write is derived from op via is_write(); no separate field.
		lsu_req.wid = trace->wid;
		// Typed op (warp-uniform). For AMO, amo_to_memop() picks the family
		// member; for plain stores/loads, it's ST/LD. AMO MIN/MAX collapse
		// signed/unsigned into one op + flag.
		lsu_req.op = is_amo ? amo_to_memop(*amo_tag)
		            : (is_write ? MemOp::ST : MemOp::LD);
		if (is_amo) {
			lsu_req.flags.amo_unsigned = amo_is_unsigned(*amo_tag);
		}
		uint32_t t0 = state.addr_list.size() - state.remain_addrs;
		uint32_t beat_n = std::min<uint32_t>(beat_lanes, state.remain_addrs);
		std::vector<mem_addr_size_t> lane_entries(VX_CFG_NUM_LSU_LANES);
		for (uint32_t i = 0; i < beat_n; ++i) {
			auto& entry = state.addr_list.at(t0 + i);
			if (entry.size == 0)
				continue; // inactive tid: keep the lane hole (tid-stable mapping)
			// A pair atomic rides its thread's own lane, which keeps it behind
			// the thread's older accesses to the same word.
			const uint32_t lane = is_pair ? (entry.tid % VX_CFG_NUM_LSU_LANES) : i;
			// Address goes downstream as VA. The per-core dcache MMU
			// (under VX_CFG_VM_ENABLE) substitutes PA before the request reaches
			// the cache; with VM off, the address is already the PA.
			lsu_req.mask.set(lane);
			lsu_req.addrs.at(lane) = entry.addr;
			lane_entries.at(lane) = entry;
			if (is_write || is_amo) {
				// Package the lane's value into a per-lane block + byteen.
				// Stores: store data. AMOs: rhs (rs2). The cache extracts
				// rhs at byte_off using the same path.
				auto block = make_mem_block();
				std::memset(block->data(), 0, block->size());
				uint32_t off = entry.addr & (VX_CFG_MEM_BLOCK_SIZE - 1);
				for (uint32_t bo = 0; bo < entry.size; ++bo) {
					(*block)[off + bo] = uint8_t((entry.data >> (8 * bo)) & 0xff);
				}
				lsu_req.data.at(lane) = block;
				lsu_req.byteen.at(lane) = ((1ull << entry.size) - 1) << off;
			}
			lsu_req.amo_cmp.at(lane) = entry.amo_cmp;
			// The lane's original thread index rides along so the adapter can
			// recover hart_id = make_hart_id(cid, wid, tids[i]).
			lsu_req.tids.at(lane) = entry.tid;
		}
		state.remain_addrs -= beat_n;

		uint32_t count = lsu_req.mask.count();
		bool is_eop = (state.remain_addrs == 0);

		uint32_t tag = 0;
		if (!is_write || is_amo) {
			// pending_reqs allocation: AMOs need a return, so they're tracked
			// the same way as loads. Encode AMO width in lsu_args so the
			// existing response formatter sign-extends correctly.
			IntrLsuArgs entry_args{};
			if (is_amo) {
				auto amoArgs = std::get<IntrAmoArgs>(trace->instr_ptr->get_args());
				entry_args.width  = amoArgs.width & 0x3;
				entry_args.stride = 0;
				entry_args.offset = 0;
			} else {
				entry_args = std::get<IntrLsuArgs>(trace->instr_ptr->get_args());
			}
			if (state.head_staged) {
				// the slot reserved at entry becomes this request's tag
				--state.staged_reads;
				state.head_staged = false;
			}
			pending_req_t pending{trace, count, is_eop, std::move(lane_entries), entry_args, true};
#ifdef LSU_WIDE_ENABLE
      if (wide_slots != 0) {
        // pass k of the warp (wide_slots to a packet) is part
        // k % (packets * wide_slots) of its SIMD slice, packets parts to
        // a phase
        constexpr uint32_t L = VX_CFG_NUM_LSU_LANES;
        constexpr uint32_t packets = (L < VX_CFG_SIMD_WIDTH) ? (VX_CFG_SIMD_WIDTH / L) : 1;
        uint32_t k = t0 / L;
        uint32_t part = k % (packets * wide_slots);
        pending.is_wide = true;
        auto &wt = state.wide_tracks[trace];
        ++wt.outstanding;
        wt.last_issued = is_eop;
        pending.beat_pid = (L < VX_CFG_SIMD_WIDTH) ? int((k / (packets * wide_slots)) * packets + part % packets)
                                                   : trace->pid;
        pending.beat_phase = part / packets;
      }
#endif
			if (state.head_pair) {
				// a register-pair atomic retires through process_pair_response,
				// beat by beat, not through the response tracking
				pending.track = kNoTrack;
			} else {
				if (state.open_track == kNoTrack) {
					state.open_track = state.rsp_tracks.allocate({});
				}
				uint32_t track_id = state.open_track;
				auto& track = state.rsp_tracks.at(track_id);
				++track.outstanding;
				if (trace->eop && is_eop) {
					track.last_issued = true;
					state.open_track = kNoTrack;
				}
				pending.track = track_id;
			}
			pending.pair = state.head_pair;
			tag = state.pending_reqs.allocate(std::move(pending));
			if (state.head_pair) {
				state.head_pair->beats += 1;
				state.head_pair->issued = (state.remain_addrs == 0);
			}
		}
		lsu_req.tag  = tag;
		lsu_req.cid  = trace->cid;
		lsu_req.uuid = trace->uuid;

		// send memory request
    this->send_req(b, lsu_req);
    DT(3, this->name() << " mem-req: " << lsu_req);

#ifdef LSU_WIDE_ENABLE
    // every request takes its own cycle into the scheduler queue, so a pass
    // or a packet behind a wide load's passes enters after its trace did
    uint64_t pass_entered = state.next_pass_enter(state.req_cycle.front(), false);
    state.note_issue();
#endif

		// update stats
		if (is_write) {
      perf_.stores += count;
    } else {
      perf_.loads += count;
      pending_loads_ += count;
			// VX_CSR_MPM_LOAD_LT counts a read lane from the cycle after it
			// entered the scheduler's request queue (its registered request);
			// pending_loads_ covers it from issue on.
			uint64_t entered = state.req_cycle.front();
#ifdef LSU_WIDE_ENABLE
      entered = pass_entered;
#endif
			assert(SimPlatform::instance().cycles() > entered);
      perf_.load_latency += uint64_t(count) * (SimPlatform::instance().cycles() - entered - 1);
    }
	}

	if (state.remain_addrs == 0) {
		if (is_amo) {
			if (state.amo_partial) {
				state.fault_hold = trace;
			}
			state.amo_partial = false;
			state.amo_checked = nullptr;
		}
		if (direct_commit) {
			no_rsp_bufs_.at(b).push(trace, 1);
		}
		if (state.head_staged) {
			// a read with no active lane never issues: return its reservation
			--state.staged_reads;
			state.head_staged = false;
		}
		state.pop_req();
		if (is_write) {
			trace->~instr_trace_t();
			core_->trace_pool().deallocate(trace, 1);
		}
	}
}

void LsuUnit::on_tick() {
  perf_.load_latency += pending_loads_;

  for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
    auto &done = lmem_write_done_in[b];
    while (!done.empty()) {
      VX_ASSERT(lmem_writes_.at(b) != 0, "unexpected LMEM write completion");
      --lmem_writes_.at(b);
      done.pop();
    }
    auto &in = lmem_ready_in[b];
    while (!in.empty()) {
      lmem_ready_.at(b) = in.peek();
      in.pop();
    }
  }

  for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
		// Drain-before-fill ordering: consume responses, dispatch from req_queue
		// as it stood at the start of this cycle, THEN ingest one new trace for
		// next cycle. Dispatching before ingest makes req_queue a 1-cycle stage
		// rather than a same-tick passthrough.
		// The scheduler's request queue and its pending table register their
		// full flags: a slot freed this cycle takes a new request next cycle.
		auto& state = states_.at(b);
		bool queue_room = !state.req_queue.full();
		uint32_t reads_held = state.pending_reqs.size() + state.staged_reads;
    bool fence_held = state.fence_lock;
    this->arbitrate_results(b);
		this->process_response_step(b);
		this->process_request_step(b);
    this->ingest_inputs(b, queue_room, reads_held, fence_held);
  }

  uint32_t drained = 0;
  uint32_t sent = 0;
  for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
    drained |= uint32_t(this->drained(b)) << b;
    if (VX_CFG_BAR_DRAIN_SCOPE != 0 && this->requests_sent(b)) {
      sent |= 1u << b;
    }
  }
  if (VX_CFG_BAR_DRAIN_SCOPE != 0 && sent != requests_sent_) {
    requests_sent_out.send(sent);
    requests_sent_ = sent;
  }
  if (drained != drained_sent_) {
    drained_out.send(drained);
    drained_sent_ = drained;
  }
}
