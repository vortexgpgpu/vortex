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

#include <memory>
#include <iostream>
#include <util.h>
#include "types.h"
#include "debug.h"
#include "instr.h"

namespace vortex {

struct instr_trace_t {
public:
  const uint64_t uuid;

  uint32_t    cid;
  uint32_t    wid;
  uint32_t    cta_id;
  ThreadMask  tmask;
  Word        PC;
  uint32_t    code;
  uint32_t    group_code; // the next instruction of its fetch group
  // the upper word of its 8-byte fetch word, when it is the lower (register
  // windows without C); code2_valid tells it apart from the upper half
  uint32_t code2;
  bool code2_valid;
  bool        wb;

  RegOpd      dst_reg;

  FixedVector<RegOpd, NUM_SRC_REGS> src_regs;

  FUType     fu_type;

  OpType     op_type;

  // Operands data
  FixedVector<RegDataVec, NUM_SRC_REGS> src_data;

  // Destination data
  RegDataVec dst_data;

  // Byte write enable; above it, a register group's result phase
  // (WB_GROUP_ENABLE), which keeps the lane gather from merging phases
  uint16_t dst_bytesel;

#ifdef WB_GROUP_ENABLE
  // A register group is dst_reg .. dst_reg + dst_cnt - 1: words 0 and 1 of a
  // thread in dst_data, words 2 and 3 in dst_data_hi, sign-extended at writeback.
  uint32_t dst_cnt;
  std::vector<uint64_t> dst_data_hi;
#endif

  std::shared_ptr<Instr> instr_ptr;

  // The instruction's threads, of which tmask is this packet's share.
  ThreadMask op_tmask;

  int  pid;
  bool sop;
  bool eop;

  // Total SIMD-split packets for this warp instruction. Commit defers
  // scoreboard release until all packets' writebacks have applied, preventing
  // out-of-order cache responses from releasing the destination prematurely.
  uint32_t num_pkts;

  // A memory response: the instruction's responses arrive in any order, and
  // the last one to arrive carries rsp_last.
  bool rsp_tracked;
  bool rsp_last;

  bool fetch_stall;

  // Set by a func-unit when a fetch_stall instruction has resolved; the warp
  // is released when the trace drains from the FU output (commit fan-in).
  // Branches and warp-control ops release their warp as they resolve instead
  // and leave this clear.
  bool resume_warp;

  // Cycle the instruction entered its warp's instruction buffer.
  uint64_t ibuf_time;

  // The macro-op a micro-op was expanded from, or null.
  instr_trace_t* macro;

  // Issuing this buffer entry returns the warp's fetch credit: every
  // instruction but a macro-op's micro-ops before its last.
  bool ibuf_last;

  instr_trace_t(uint64_t uuid)
      : uuid(uuid)
      , cid(0)
      , wid(0)
      , cta_id(0)
      , tmask(0)
      , PC(0)
      , code(0)
      , group_code(0)
      , code2(0)
      , code2_valid(false)
      , wb(false)
      , dst_reg({RegType::None, 0})
      , src_regs(NUM_SRC_REGS, {RegType::None, 0})
      , fu_type(FUType::ALU)
      , op_type({})
      , src_data(NUM_SRC_REGS, RegDataVec(VX_CFG_NUM_THREADS))
      , dst_data(VX_CFG_NUM_THREADS)
      , dst_bytesel(0xFF)
#ifdef WB_GROUP_ENABLE
      , dst_cnt(1)
      , dst_data_hi(VX_CFG_NUM_THREADS, 0)
#endif
      , op_tmask(0)
      , pid(-1)
      , sop(true)
      , eop(true)
      , num_pkts(1)
      , rsp_tracked(false)
      , rsp_last(false)
      , fetch_stall(false)
      , resume_warp(false)
      , ibuf_time(0)
      , macro(nullptr)
      , ibuf_last(true)
      , log_once_(false) {
  }

  instr_trace_t(const instr_trace_t &rhs)
      : uuid(rhs.uuid)
      , cid(rhs.cid)
      , wid(rhs.wid)
      , cta_id(rhs.cta_id)
      , tmask(rhs.tmask)
      , PC(rhs.PC)
      , code(rhs.code)
      , group_code(rhs.group_code)
      , code2(rhs.code2)
      , code2_valid(rhs.code2_valid)
      , wb(rhs.wb)
      , dst_reg(rhs.dst_reg)
      , src_regs(rhs.src_regs)
      , fu_type(rhs.fu_type)
      , op_type(rhs.op_type)
      , src_data(rhs.src_data)
      , dst_data(rhs.dst_data)
      , dst_bytesel(rhs.dst_bytesel)
#ifdef WB_GROUP_ENABLE
      , dst_cnt(rhs.dst_cnt)
      , dst_data_hi(rhs.dst_data_hi)
#endif
      , instr_ptr(rhs.instr_ptr)
      , op_tmask(rhs.op_tmask)
      , pid(rhs.pid)
      , sop(rhs.sop)
      , eop(rhs.eop)
      , num_pkts(rhs.num_pkts)
      , rsp_tracked(rhs.rsp_tracked)
      , rsp_last(rhs.rsp_last)
      , fetch_stall(rhs.fetch_stall)
      , resume_warp(rhs.resume_warp)
      , ibuf_time(rhs.ibuf_time)
      , macro(rhs.macro)
      , ibuf_last(rhs.ibuf_last)
      , log_once_(false) {
  }

  ~instr_trace_t() {}

  bool log_once(bool enable) {
    bool old = log_once_;
    log_once_ = enable;
    return old;
  }

  friend std::ostream &operator<<(std::ostream &os, const instr_trace_t& trace) {
    os << "cid=" << trace.cid;
    os << ", wid=" << trace.wid;
    os << ", cta_id=" << trace.cta_id;
    os << ", tmask=";
    for (uint32_t i = 0, n = VX_CFG_NUM_THREADS; i < n; ++i) {
      os << trace.tmask.test(i);
    }
    os << ", PC=0x" << std::hex << trace.PC << std::dec;
    os << ", wb=" << trace.wb;
    if (trace.dst_reg.type != RegType::None) {
      os << ", rd=" << trace.dst_reg;
    }
    for (uint32_t i = 0; i < trace.src_regs.size(); ++i) {
      if (trace.src_regs[i].type != RegType::None) {
        os << ", rs" << i << "=" << trace.src_regs[i];
      }
    }
    os << ", ex=" << trace.fu_type;
    if (trace.pid != -1) {
      os << ", pid=" << trace.pid;
      os << ", sop=" << trace.sop;
      os << ", eop=" << trace.eop;
    }
    os << " (#" << trace.uuid << ")";
    return os;
  }

private:
  bool log_once_;
};

using TraceArbiter = TxArbiter<instr_trace_t*>;

}
