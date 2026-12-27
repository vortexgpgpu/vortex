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

namespace vortex {

enum class Opcode : uint8_t {
  NONE = 0b0000000,
  R = 0b0110011,
  L = 0b0000011,
  I = 0b0010011,
  S = 0b0100011,
  B = 0b1100011,
  LUI = 0b0110111,
  AUIPC = 0b0010111,
  JAL = 0b1101111,
  JALR = 0b1100111,
  SYS = 0b1110011,
  FENCE = 0b0001111,
  AMO = 0b0101111,
  // F Extension (Zfinx: no FP loads or stores)
  FCI = 0b1010011,
  FMADD = 0b1000011,
  FMSUB = 0b1000111,
  FNMSUB = 0b1001011,
  FNMADD = 0b1001111,
  // RV64 Standard Extension
  R_W = 0b0111011,
  I_W = 0b0011011,
  // Custom Extensions
  EXT1 = 0b0001011,
  EXT2 = 0b0101011,
  EXT3 = 0b1011011,
  EXT4 = 0b1111011
};
;

enum class InstType {
  R,
  I,
  S,
  B,
  U,
  J,
  V,
  R4
};

enum DecodeConstants {
  width_opcode= 7,
  width_reg   = 5,
  width_funct2= 2,
  width_funct3= 3,
  width_funct5= 5,
  width_funct6= 6,
  width_funct7= 7,
  width_i_imm = 12,
  width_j_imm = 20,
  width_vmop  = 2,
  width_vmew  = 1,
  width_vnf   = 3,
  width_vm    = 1,
  width_vzimm = 11,
  width_vma   = 1,
  width_vta   = 1,
  width_vsew  = 3,
  width_vlmul = 3,
  width_aq    = 1,
  width_rl    = 1,

  shift_opcode= 0,
  shift_rd    = width_opcode,
  shift_funct3= shift_rd + width_reg,
  shift_rs1   = shift_funct3 + width_funct3,
  shift_rs2   = shift_rs1 + width_reg,
  shift_funct2= shift_rs2 + width_reg,
  shift_funct5= shift_funct2 + width_funct2,
  shift_funct7= shift_funct2,
  shift_rl    = shift_funct2,
  shift_aq    = shift_rl + width_rl,
  shift_rs3   = shift_funct7 + width_funct2,
  shift_vm    = shift_funct7,
  shift_vmop  = shift_funct7 + width_vm,
  shift_vmew  = shift_vmop + width_vmop,
  shift_vnf   = shift_vmew + width_vmew,
  shift_funct6= shift_funct7 + width_vm,
  shift_vset  = shift_funct7 + width_funct6,
  shift_vsew  = width_vlmul,
  shift_vta   = shift_vsew + width_vsew,
  shift_vma   = shift_vta + width_vta,
  shift_vzimm = shift_rs2,

  mask_opcode = (1 << width_opcode) - 1,
  mask_reg    = (1 << width_reg)   - 1,
  mask_funct2 = (1 << width_funct2) - 1,
  mask_funct3 = (1 << width_funct3) - 1,
  mask_funct5 = (1 << width_funct5) - 1,
  mask_funct6 = (1 << width_funct6) - 1,
  mask_funct7 = (1 << width_funct7) - 1,
  mask_aq     = (1 << width_aq) - 1,
  mask_rl     = (1 << width_rl) - 1,
  mask_i_imm  = (1 << width_i_imm) - 1,
  mask_j_imm  = (1 << width_j_imm) - 1,
  mask_vmop   = (1 << width_vmop) - 1,
  mask_vmew   = (1 << width_vmew) - 1,
  mask_vnf    = (1 << width_vnf) - 1,
  mask_vm     = (1 << width_vm) - 1,
  mask_vzimm  = (1 << width_vzimm) - 1,
  mask_vma    = (1 << width_vma) - 1,
  mask_vta    = (1 << width_vta) - 1,
  mask_vsew   = (1 << width_vsew) - 1,
  mask_vlmul  = (1 << width_vlmul) - 1,
};

class Instr {
public:
  using Ptr = std::shared_ptr<Instr>;

  enum {
    MAX_REG_SOURCES = 3
  };

  Instr(uint64_t uuid, FUType fu_type = FUType::ALU)
      : uuid_(uuid)
      , parent_uuid_(uuid)
      , fu_type_(fu_type)
      , dst_bytesel_(0xFF)
#ifdef WB_GROUP_ENABLE
      , dst_cnt_(1)
#endif
      , fcsr_rd_(0)
      , fcsr_wr_(0)
      , is_uop_(false)
      , is_macro_op_(false)
      , is_wstall_(false)
      , has_tmask_(false)
      , fu_lock_(true)
      , fu_unlock_(true)
      , umode_(UMODE_STD) {
  }

  // Instruction bits [1:0] with XVortexU: which operands are uniform.
  enum : uint8_t {
    UMODE_FIRST   = 0b00,  // a uniform first operand of a per-thread instruction
    UMODE_OPERAND = 0b01,  // a uniform second operand of a per-thread instruction
    UMODE_UNIFORM = 0b10,  // every operand uniform: one value per warp
    UMODE_STD     = 0b11,
  };
  void set_umode(uint8_t value) { umode_ = value; }
  uint8_t get_umode() const { return umode_; }

  void set_fu_type(FUType fu_type) {
    fu_type_ = fu_type;
  }

  template <typename T> void set_op_type(T op_type) {
    op_type_ = static_cast<T>(op_type);
  }

  template <typename T> void set_args(T args) {
    args_ = static_cast<T>(args);
  }

  void set_tmask(const ThreadMask& tmask) {
    tmask_ = tmask;
    has_tmask_ = true;
  }

  void set_dest_reg(uint32_t destReg, RegType type) {
    rdest_ = {type, destReg };
  }

  void set_src_reg(uint32_t index, uint32_t srcReg, RegType type) {
    rsrc_[index] = { type, srcReg};
  }

  // Encoding field a source was read from (0=rd, 1=rs1, 2=rs2, 3=rs3); it
  // selects the register window. Defaults to rs<index+1>.
  void set_src_field(uint32_t index, uint8_t field) {
    rsrc_field_[index] = field;
  }

  // Widens each register operand by the window of its encoding field; field 0
  // names x0 only in window 0.
  void apply_reg_window(uint32_t win) {
    auto widen = [win](RegOpd& r, uint32_t field) {
      if (r.type == RegType::None)
        return;
    #ifdef VX_CFG_EXT_U_ENABLE
      if (r.type == RegType::Uniform)
        return; // u registers are never windowed
    #endif
      r.idx |= ((win >> (RWIN_BITS * field)) & RWIN_MASK) << 5;
    };
    widen(rdest_, 0);
    for (uint32_t i = 0; i < MAX_REG_SOURCES; ++i) {
      widen(rsrc_[i], rsrc_field_[i]);
    }
  }

  void set_parent_uuid(uint64_t parent_uuid) {
    parent_uuid_ = parent_uuid;
    is_uop_ = true;
  }

  FUType get_fu_type() const { return fu_type_; }

  OpType get_op_type() const { return op_type_; }

  const IntrArgs& get_args() const { return args_; }

  RegOpd get_src_reg(uint32_t i) const { return rsrc_[i]; }

  RegOpd get_dest_reg() const { return rdest_; }

  uint64_t get_uuid() const { return uuid_; }

  uint64_t get_parent_uuid() const { return parent_uuid_; }

  bool is_uop() const {
    return is_uop_;
  }

  void set_macro_op() {
    is_macro_op_ = true;
  }

  bool is_macro_op() const {
    return is_macro_op_;
  }

  void set_wstall(bool value) {
    is_wstall_ = value;
  }

  bool is_wstall() const {
    return is_wstall_;
  }

  bool has_tmask() const {
    return has_tmask_;
  }

  const ThreadMask& get_tmask() const {
    return tmask_;
  }

  void set_fu_lock(bool value) { fu_lock_ = value; }
  bool get_fu_lock() const { return fu_lock_; }

  void set_fu_unlock(bool value) { fu_unlock_ = value; }
  bool get_fu_unlock() const { return fu_unlock_; }

  // A uop that neither takes nor releases the issue lock continues a sequence:
  // while its warp holds the lock it keeps it, and while the lock is open it
  // hands the next issue cycle to another warp that also continues one.
  bool uop_hint_continue() const { return !fu_lock_ && !fu_unlock_; }

  void set_dst_bytesel(uint8_t value) { dst_bytesel_ = value; }
  uint8_t get_dst_bytesel() const { return dst_bytesel_; }

#ifdef WB_GROUP_ENABLE
  // The registers the instruction writes from its destination register on: 1,
  // or a register group of 2 or 4, aligned to the count.
  void set_dest_count(uint32_t count) { dst_cnt_ = uint8_t(count); }
  uint32_t get_dest_count() const { return dst_cnt_; }
#endif

  // CSR fields the scoreboard orders like GPRs: an instruction naming one,
  // read or written, waits for an older writer to commit. Besides the FP
  // control fields, TRAP_CSRS stands for mstatus/mtvec/mepc/mcause, which a
  // trap and MRET read or write outside the CSR unit; a CSR read of them
  // claims it as a write, so a younger trap cannot overtake the read (WAR).
  // FCSR_FFLAGS_ACC is counted instead: FP ops that OR into fflags write it
  // without ordering among themselves, and a reader waits until none is in
  // flight.
  enum : uint8_t {
    FCSR_FFLAGS     = 1u << 0,
    FCSR_FRM        = 1u << 1,
    TRAP_CSRS       = 1u << 2,
    FCSR_FFLAGS_ACC = 1u << 3,
  };
  void set_fcsr_use(uint8_t rd_mask, uint8_t wr_mask) {
    fcsr_rd_ = rd_mask;
    fcsr_wr_ = wr_mask;
  }
  uint8_t fcsr_reads() const { return fcsr_rd_; }
  uint8_t fcsr_writes() const { return fcsr_wr_; }

private:

  uint64_t uuid_;
  uint64_t parent_uuid_;
  FUType   fu_type_;
  OpType   op_type_;
  IntrArgs args_;
  RegOpd   rsrc_[MAX_REG_SOURCES];
  uint8_t rsrc_field_[MAX_REG_SOURCES] = {1, 2, 3};
  RegOpd   rdest_;
  uint8_t  dst_bytesel_;
#ifdef WB_GROUP_ENABLE
  uint8_t dst_cnt_;
#endif
  uint8_t  fcsr_rd_;
  uint8_t  fcsr_wr_;
  bool     is_uop_;
  bool     is_macro_op_;
  bool     is_wstall_;
  ThreadMask tmask_;
  bool     has_tmask_;
  bool     fu_lock_;
  bool fu_unlock_;
  uint8_t umode_;

  friend std::ostream &operator<<(std::ostream &, const Instr &);
};

// A micro-op's uuid puts its index in the top byte of the low word, over the
// parent's low 24 bits. The index wraps past 255 micro-ops (trace naming only).
inline uint64_t make_uop_uuid(uint64_t parent_uuid, uint32_t uop_index) {
  constexpr uint32_t kIndexShift = 24;
  constexpr uint32_t kIndexMask = (1u << (32 - kIndexShift)) - 1;
  uint64_t lo = (uint64_t(uop_index & kIndexMask) << kIndexShift)
              | (parent_uuid & ((1u << kIndexShift) - 1));
  return (parent_uuid & ~uint64_t(0xffffffff)) | lo;
}

}
