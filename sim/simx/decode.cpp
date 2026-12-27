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

#include <iostream>
#include <string>
#include <sstream>
#include <stdlib.h>
#include <string.h>
#include <iomanip>
#include <vector>
#include <unordered_map>
#include <util.h>
#include "debug.h"
#include "constants.h"
#include "types.h"
#include "decode.h"
#include "decompressor.h"
#include "instr.h"
#include "gfx_doctrine.h"

#ifdef VX_CFG_EXT_TCU_ENABLE
#include "tensor_cfg.h"
#include "tcu_unit.h"
#endif
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
#include "fragment_layout.h"
#endif

#if defined(VX_CFG_EXT_LDST_WIDE_ENABLE) && !defined(VX_CFG_EXT_F_ENABLE)
#error "VX_CFG_EXT_LDST_WIDE_ENABLE requires VX_CFG_EXT_F_ENABLE"
#endif
#if defined(VX_CFG_EXT_LDST_MATRIX_ENABLE) && !defined(VX_CFG_EXT_F_ENABLE)
#error "VX_CFG_EXT_LDST_MATRIX_ENABLE requires VX_CFG_EXT_F_ENABLE"
#endif
#if !defined(VX_CFG_EXT_TCU_ENABLE) && (defined(VX_CFG_TCU_WGMMA_ENABLE) || defined(VX_CFG_TCU_SPARSE_ENABLE) || defined(VX_CFG_TCU_MX_ENABLE))
#error "VX_CFG_TCU_WGMMA/SPARSE/MX_ENABLE require VX_CFG_EXT_TCU_ENABLE"
#endif
#if defined(VX_CFG_EXT_DXA_ENABLE) && !defined(VX_CFG_LMEM_ENABLE)
#error "VX_CFG_EXT_DXA_ENABLE requires VX_CFG_LMEM_ENABLE"
#endif

using namespace vortex;

// FP format codes: 0 = S, 1 = D, 2 = H. Arithmetic and integer conversions
// take S, or D with FLEN 64; Zfhmin (Zhinxmin, as FP values are in x
// registers) adds H to float conversions only.
static bool fmt_supported(uint32_t fmt) {
#ifdef VX_CFG_FLEN_64
  return (fmt == 0) || (fmt == 1);
#else
  return (fmt == 0);
#endif
}

static bool cvt_fmt_supported(uint32_t fmt) {
#ifdef VX_CFG_EXT_ZFHMIN_ENABLE
  return fmt_supported(fmt) || (fmt == 2);
#else
  return fmt_supported(fmt);
#endif
}

#ifdef VX_CFG_EXT_TCU_ENABLE
// The scoreboard's two FCSR bits double as the TCU metadata slots, as in the
// RTL: a TCU_LD writes the sparse (fflags) or MX (frm) bit, and an MMA that
// consumes that metadata reads it.
static uint8_t tcu_meta_reads(uint32_t fmt_s, bool is_sparse) {
  uint8_t mask = 0;
  __unused(fmt_s, is_sparse);
#ifdef VX_CFG_TCU_SPARSE_ENABLE
  if (is_sparse) {
    mask |= Instr::FCSR_FFLAGS;
  }
#endif
#ifdef VX_CFG_TCU_MX_ENABLE
  if (fmt_s & 0x8) {
    mask |= Instr::FCSR_FRM;
  }
#endif
  return mask;
}
#endif

static op_string_t op_string(const Instr &instr) {
  auto op_type = instr.get_op_type();
  auto instrArgs = instr.get_args();
  // clang-format off
  return visit_var(op_type,
    [&](AluType alu_type)-> op_string_t {
      auto aluArgs = std::get<IntrAluArgs>(instrArgs);
      switch (alu_type) {
      case AluType::LUI:   return {"LUI", to_hex_str(aluArgs.imm)};
      case AluType::AUIPC: return {"AUIPC", to_hex_str(aluArgs.imm)};
      case AluType::ADD: {
        if (aluArgs.is_imm) {
          return {aluArgs.is_w ? "ADDIW":"ADDI", to_hex_str(aluArgs.imm)};
        } else {
          return {aluArgs.is_w ? "ADDW":"ADD", ""};
        }
      }
      case AluType::SUB: {
        if (aluArgs.is_imm) {
          return {aluArgs.is_w ? "SUBW":"SUB", to_hex_str(aluArgs.imm)};
        } else {
          return {aluArgs.is_w ? "SUBW":"SUB", ""};
        }
      }
      case AluType::SLL: {
        if (aluArgs.is_imm) {
          return {aluArgs.is_w ? "SLLIW":"SLLI", to_hex_str(aluArgs.imm)};
        } else {
          return {aluArgs.is_w ? "SLLW":"SLL", ""};
        }
      }
      case AluType::SRL: {
        if (aluArgs.is_imm) {
          return {aluArgs.is_w ? "SRLIW":"SRLI", to_hex_str(aluArgs.imm)};
        } else {
          return {aluArgs.is_w ? "SRLW":"SRL", ""};
        }
      }
      case AluType::SRA: {
        if (aluArgs.is_imm) {
          return {aluArgs.is_w ? "SRAIW":"SRAI", to_hex_str(aluArgs.imm)};
        } else {
          return {aluArgs.is_w ? "SRAW":"SRA", ""};
        }
      }
      case AluType::SLT: {
        if (aluArgs.is_imm) {
          return {"SLTI", to_hex_str(aluArgs.imm)};
        } else {
          return {"SLT", ""};
        }
      }
      case AluType::SLTU: {
        if (aluArgs.is_imm) {
          return {"SLTIU", to_hex_str(aluArgs.imm)};
        } else {
          return {"SLTU", ""};
        }
      }
      case AluType::AND: {
        if (aluArgs.is_imm) {
          return {"ANDI", to_hex_str(aluArgs.imm)};
        } else {
          return {"AND", ""};
        }
      }
      case AluType::OR: {
        if (aluArgs.is_imm) {
          return {"ORI", to_hex_str(aluArgs.imm)};
        } else {
          return {"OR", ""};
        }
      }
      case AluType::XOR: {
        if (aluArgs.is_imm) {
          return {"XORI", to_hex_str(aluArgs.imm)};
        } else {
          return {"XOR", ""};
        }
      }
      case AluType::CZERO: return {aluArgs.imm ? "CZERO.NEZ":"CZERO.EQZ", ""};
      default:
        std::abort();
      }
    },
    [&](VoteType vote_type)-> op_string_t {
      switch (vote_type) {
      case VoteType::ALL: return {"VOTE.ALL", ""};
      case VoteType::ANY: return {"VOTE.ANY", ""};
      case VoteType::UNI: return {"VOTE.UNI", ""};
      case VoteType::BAL: return {"VOTE.BAL", ""};
      default:
        std::abort();
      }
    },
    [&](ShflType shfl_type)-> op_string_t {
      switch (shfl_type) {
      case ShflType::UP:   return {"SHFL.UP", ""};
      case ShflType::DOWN: return {"SHFL.DOWN", ""};
      case ShflType::BFLY: return {"SHFL.BFLY", ""};
      case ShflType::IDX:  return {"SHFL.IDX", ""};
      default:
        std::abort();
      }
    },
    [&](WgatherType)-> op_string_t {
      return {"WGATHER", ""};
    },
    [&](BrType br_type)-> op_string_t {
      auto brArgs = std::get<IntrBrArgs>(instrArgs);
      switch (br_type) {
      case BrType::BR: {
        switch (brArgs.cmp) {
        case 0: return {"BEQ",  to_hex_str(brArgs.offset)};
        case 1: return {"BNE",  to_hex_str(brArgs.offset)};
        case 4: return {"BLT",  to_hex_str(brArgs.offset)};
        case 5: return {"BGE",  to_hex_str(brArgs.offset)};
        case 6: return {"BLTU", to_hex_str(brArgs.offset)};
        case 7: return {"BGEU", to_hex_str(brArgs.offset)};
        default:
          std::abort();
        }
      }
      case BrType::JAL:  return {"JAL", to_hex_str(brArgs.offset)};
      case BrType::JALR: return {"JALR", to_hex_str(brArgs.offset)};
      case BrType::SYS:
        switch (brArgs.offset) {
        case 0x000: return {"ECALL", ""};
        case 0x001: return {"EBREAK", ""};
        case 0x002: return {"URET", ""};
        case 0x102: return {"SRET", ""};
        case 0x302: return {"MRET", ""};
        case 0x105: return {"WFI", ""};
        default:
          std::abort();
        }
      case BrType::ILLEGAL: return {"ILLEGAL", ""};
      case BrType::AMOCHK: return {brArgs.cmp ? "LRCHK" : "AMOCHK", ""};
      default:
        std::abort();
      }
    },
    [&](MdvType mdv_type)-> op_string_t {
      auto mdvArgs = std::get<IntrMdvArgs>(instrArgs);
      switch (mdv_type) {
      case MdvType::MUL:    return {mdvArgs.is_w ? "MULW":"MUL", ""};
      case MdvType::MULHU:  return {"MULHU", ""};
      case MdvType::MULH:   return {"MULH", ""};
      case MdvType::MULHSU: return {"MULHSU", ""};
      case MdvType::DIV:    return {mdvArgs.is_w ? "DIVW":"DIV", ""};
      case MdvType::DIVU:   return {mdvArgs.is_w ? "DIVUW":"DIVU", ""};
      case MdvType::REM:    return {mdvArgs.is_w ? "REMW":"REM", ""};
      case MdvType::REMU:   return {mdvArgs.is_w ? "REMUW":"REMU", ""};
      default:
        std::abort();
      }
    },
    [&](FpuType fpu_type)-> op_string_t {
      auto fpuArgs = std::get<IntrFpuArgs>(instrArgs);
      switch (fpu_type) {
      case FpuType::FADD:   return {fpuArgs.is_f64 ? "FADD.D":"FADD.S", ""};
      case FpuType::FSUB:   return {fpuArgs.is_f64 ? "FSUB.D":"FSUB.S", ""};
      case FpuType::FMUL:   return {fpuArgs.is_f64 ? "FMUL.D":"FMUL.S", ""};
      case FpuType::FDIV:   return {fpuArgs.is_f64 ? "FDIV.D":"FDIV.S", ""};
      case FpuType::FSQRT:  return {fpuArgs.is_f64 ? "FSQRT.D":"FSQRT.S", ""};
      case FpuType::FMADD:  return {fpuArgs.is_f64 ? "FMADD.D":"FMADD.S", ""};
      case FpuType::FMSUB:  return {fpuArgs.is_f64 ? "FMSUB.D":"FMSUB.S", ""};
      case FpuType::FNMADD: return {fpuArgs.is_f64 ? "FNMADD.D":"FNMADD.S", ""};
      case FpuType::FNMSUB: return {fpuArgs.is_f64 ? "FNMSUB.D":"FNMSUB.S", ""};
      case FpuType::F2I: {
        switch (fpuArgs.cvt) {
        case 0: return {fpuArgs.is_f64 ? "FCVT.W.D":"FCVT.W.S", ""};
        case 1: return {fpuArgs.is_f64 ? "FCVT.WU.D":"FCVT.WU.S", ""};
        case 2: return {fpuArgs.is_f64 ? "FCVT.L.D":"FCVT.L.S", ""};
        case 3: return {fpuArgs.is_f64 ? "FCVT.LU.D":"FCVT.LU.S", ""};
        default:
          std::abort();
        }
      }
      case FpuType::I2F: {
        switch (fpuArgs.cvt) {
        case 0: return {fpuArgs.is_f64 ? "FCVT.D.W":"FCVT.S.W", ""};
        case 1: return {fpuArgs.is_f64 ? "FCVT.D.WU":"FCVT.S.WU", ""};
        case 2: return {fpuArgs.is_f64 ? "FCVT.D.L":"FCVT.S.L", ""};
        case 3: return {fpuArgs.is_f64 ? "FCVT.D.LU":"FCVT.S.LU", ""};
        default:
          std::abort();
        }
      }
      case FpuType::F2F: {
        if (fpuArgs.is_f16) {
          return {(fpuArgs.cvt == 1) ? "FCVT.H.D":"FCVT.H.S", ""};
        }
        if (fpuArgs.cvt == 2) {
          return {fpuArgs.is_f64 ? "FCVT.D.H":"FCVT.S.H", ""};
        }
        return {fpuArgs.is_f64 ? "FCVT.D.S":"FCVT.S.D", ""};
      }
      case FpuType::FCMP: {
        switch (fpuArgs.frm) {
        case 0: return {fpuArgs.is_f64 ? "FLE.D":"FLE.S", ""};
        case 1: return {fpuArgs.is_f64 ? "FLT.D":"FLT.S", ""};
        case 2: return {fpuArgs.is_f64 ? "FEQ.D":"FEQ.S", ""};
        default:
          std::abort();
        }
      }
      case FpuType::FSGNJ: {
        switch (fpuArgs.frm) {
        case 0: return {fpuArgs.is_f64 ? "FSGNJ.D":"FSGNJ.S", ""};
        case 1: return {fpuArgs.is_f64 ? "FSGNJN.D":"FSGNJN.S", ""};
        case 2: return {fpuArgs.is_f64 ? "FSGNJX.D":"FSGNJX.S", ""};
        default:
          std::abort();
        }
      }
      case FpuType::FCLASS: return {fpuArgs.is_f64 ? "FCLASS.D":"FCLASS.S", ""};
      case FpuType::FMINMAX: {
        switch (fpuArgs.frm) {
        case 0: return {fpuArgs.is_f64 ? "FMIN.D":"FMIN.S", ""};
        case 1: return {fpuArgs.is_f64 ? "FMAX.D":"FMAX.S", ""};
        default:
          std::abort();
        }
      }
      default:
        std::abort();
      }
    },
    [&](LsuType lsu_type)-> op_string_t {
      switch (lsu_type) {
      case LsuType::LOAD: {
        auto lsuArgs = std::get<IntrLsuArgs>(instrArgs);
        if (lsuArgs.matrix) {
          return {"VX_LDM", to_hex_str(lsuArgs.offset)};
        }
      #ifdef LSU_WIDE_ENABLE
        if (lsuArgs.wide) {
          return {(lsuArgs.wide == 4) ? "VX_FLW.Q" : "VX_FLW.D", to_hex_str(lsuArgs.offset)};
        }
      #endif
        if (instr.is_macro_op() && lsuArgs.width == 0) {
          return {"PACKLB.F", ""};
        }
        if (instr.is_macro_op() && lsuArgs.width == 1) {
          return {"PACKLH.F", ""};
        }
        if (instr.is_macro_op()) {
          return {(lsuArgs.width == 4) ? "VX_FLW.Q" : "VX_FLW.D", to_hex_str(lsuArgs.offset)};
        }
        switch (lsuArgs.width) {
        case 0: return {"LB",  to_hex_str(lsuArgs.offset)};
        case 1: return {"LH",  to_hex_str(lsuArgs.offset)};
        case 2: return {"LW",  to_hex_str(lsuArgs.offset)};
        case 3: return {"LD",  to_hex_str(lsuArgs.offset)};
        case 4: return {"LBU", to_hex_str(lsuArgs.offset)};
        case 5: return {"LHU", to_hex_str(lsuArgs.offset)};
        case 6: return {"LWU", to_hex_str(lsuArgs.offset)};
        default:
          std::abort();
        }
      }
      case LsuType::STORE: {
        auto lsuArgs = std::get<IntrLsuArgs>(instrArgs);
        if (lsuArgs.matrix) {
          return {"VX_STM", to_hex_str(lsuArgs.offset)};
        }
        if (instr.is_macro_op()) {
          return {(lsuArgs.width == 4) ? "VX_FSW.Q" : "VX_FSW.D", to_hex_str(lsuArgs.offset)};
        }
        switch (lsuArgs.width) {
        case 0: return {"SB", to_hex_str(lsuArgs.offset)};
        case 1: return {"SH", to_hex_str(lsuArgs.offset)};
        case 2: return {"SW", to_hex_str(lsuArgs.offset)};
        case 3: return {"SD", to_hex_str(lsuArgs.offset)};
        default:
          std::abort();
        }
      }
      case LsuType::FENCE: return {"FENCE", ""};
      case LsuType::AMO_CMP: return {"AMO_CMP.D", ""};
      case LsuType::AMO_HI: return {"AMO_HI.D", ""};
      default:
        std::abort();
      }
    },
    [&](AmoType amo_type)-> op_string_t {
      auto amoArgs = std::get<IntrAmoArgs>(instrArgs);
      switch (amoArgs.width) {
      case 2: {
        switch (amo_type) {
        case AmoType::LR:      return {"LR.W", ""};
        case AmoType::SC:      return {"SC.W", ""};
        case AmoType::AMOADD:  return {"AMOADD.W", ""};
        case AmoType::AMOSWAP: return {"AMOSWAP.W", ""};
        case AmoType::AMOAND:  return {"AMOAND.W", ""};
        case AmoType::AMOOR:   return {"AMOOR.W", ""};
        case AmoType::AMOXOR:  return {"AMOXOR.W", ""};
        case AmoType::AMOMIN:  return {"AMOMIN.W", ""};
        case AmoType::AMOMAX:  return {"AMOMAX.W", ""};
        case AmoType::AMOMINU: return {"AMOMINU.W", ""};
        case AmoType::AMOMAXU: return {"AMOMAXU.W", ""};
        case AmoType::AMOCAS:  return {"AMOCAS.W", ""};
        default:
          std::abort();
        }
      }
      case 3: {
        switch (amo_type) {
        case AmoType::LR:      return {"LR.D", ""};
        case AmoType::SC:      return {"SC.D", ""};
        case AmoType::AMOADD:  return {"AMOADD.D", ""};
        case AmoType::AMOSWAP: return {"AMOSWAP.D", ""};
        case AmoType::AMOAND:  return {"AMOAND.D", ""};
        case AmoType::AMOOR:   return {"AMOOR.D", ""};
        case AmoType::AMOXOR:  return {"AMOXOR.D", ""};
        case AmoType::AMOMIN:  return {"AMOMIN.D", ""};
        case AmoType::AMOMAX:  return {"AMOMAX.D", ""};
        case AmoType::AMOMINU: return {"AMOMINU.D", ""};
        case AmoType::AMOMAXU: return {"AMOMAXU.D", ""};
        case AmoType::AMOCAS:  return {"AMOCAS.D", ""};
        default:
          std::abort();
        }
      }
      default:
        std::abort();
      }
    },
    [&](CsrType csr_type)-> op_string_t {
      auto csrArgs = std::get<IntrCsrArgs>(instrArgs);
      if (csrArgs.is_imm) {
        switch (csr_type) {
        case CsrType::CSRRW: return {"CSRRWI", to_hex_str(csrArgs.imm) + ", " + to_hex_str(csrArgs.csr)};
        case CsrType::CSRRS: return {"CSRRSI", to_hex_str(csrArgs.imm) + ", " + to_hex_str(csrArgs.csr)};
        case CsrType::CSRRC: return {"CSRRCI", to_hex_str(csrArgs.imm) + ", " + to_hex_str(csrArgs.csr)};
        default:
          std::abort();
        }
      } else {
        switch (csr_type) {
        case CsrType::CSRRW: return {"CSRRW", to_hex_str(csrArgs.csr)};
        case CsrType::CSRRS: return {"CSRRS", to_hex_str(csrArgs.csr)};
        case CsrType::CSRRC: return {"CSRRC", to_hex_str(csrArgs.csr)};
        default:
          std::abort();
        }
      }
    },
    [&](WctlType wctl_type)-> op_string_t {
      auto wctlArgs = std::get<IntrWctlArgs>(instrArgs);
      switch (wctl_type) {
      case WctlType::TMC:    return {"TMC", ""};
      case WctlType::WSPAWN: return {"WSPAWN", ""};
      case WctlType::SPLIT:  return {wctlArgs.is_cond_neg ? "SPLIT.N":"SPLIT", ""};
      case WctlType::JOIN:   return {"JOIN", ""};
      case WctlType::BAR: {
        if (wctlArgs.is_sync_bar) {
          return {"BAR", ""};
        } else {
          if (wctlArgs.is_bar_arrive) return {"BAR.ARRIVE", ""};
          else return {"BAR.WAIT", ""};
        }
      }
      case WctlType::PRED:   return {wctlArgs.is_cond_neg ? "PRED.N":"PRED", ""};
      case WctlType::WSYNC:  return {"WSYNC", ""};
      case WctlType::WG_WAIT: return {"WG_WAIT", ""};
      case WctlType::FRAG_WAIT:    return {"FRAG.WAIT", ""};
      case WctlType::FRAG_RELEASE: return {"FRAG.RELEASE", ""};
      default:
        std::abort();
      }
    }
#ifdef VX_CFG_EXT_DXA_ENABLE
    ,[&](DxaType /*dxa_type*/)-> op_string_t {
      return {"DXA.ISSUE", ""};
    }
#endif
  #ifdef VX_CFG_EXT_TCU_ENABLE
    ,[&](TcuType tcu_type)-> op_string_t {
      auto tpuArgs = std::get<IntrTcuArgs>(instrArgs);
      return TcuUnit::op_string(tcu_type, tpuArgs);
    }
  #endif // VX_CFG_EXT_TCU_ENABLE
  #ifdef VX_CFG_EXT_TFU_ENABLE
    ,[&](TfuType tfu_type)-> op_string_t {
      std::ostringstream os;
      os << tfu_type;
      return {os.str(), ""};
    }
  #endif
  #ifdef VX_CFG_EXT_TEX_ENABLE
    ,[&](TexType tex_type)-> op_string_t {
      return {tex_type == TexType::SAMPLE_CMP ? "TEX_CMP" : "TEX", ""};
    }
  #endif
  #ifdef VX_CFG_EXT_RTU_ENABLE
    ,[&](GfxwType rtu_type)-> op_string_t {
      switch (rtu_type) {
      case GfxwType::CB_RET: return {"GFXW.CB_RET", ""};
      case GfxwType::TRACE: return {"GFXW.TRACE", ""};
      case GfxwType::WAIT:  return {"GFXW.WAIT",  ""};
      case GfxwType::GETWF:  return {"GFXW.GETWF",  ""};
      case GfxwType::GETW:   return {"GFXW.GETW",   ""};
      }
      return {"GFXW.?", ""};
    }
  #endif
 );
 return {"", ""};
 // clang-format on
}

namespace vortex {
std::ostream &operator<<(std::ostream &os, const Instr &instr) {
  auto sintr = ::op_string(instr);
  int sep = 0;
  os << sintr.op;
  auto rd = instr.get_dest_reg();
  if (rd.type != RegType::None) {
    if (sep++ != 0) { os << ", "; } else { os << " "; }
    os << rd;
  }
  for (uint32_t i = 0; i < Instr::MAX_REG_SOURCES; ++i) {
    auto rs = instr.get_src_reg(i);
    if (rs.type != RegType::None) {
      if (sep++ != 0) { os << ", "; } else { os << " "; }
      os << rs;
    }
  }
  if (sintr.arg != "") {
    if (sep++ != 0) { os << ", "; } else { os << " "; }
    os << sintr.arg;
  }
  if (instr.fu_lock_) {
    os << " [fu_lock";
    if (instr.fu_unlock_) {
      os << ",fu_unlock";
    }
    os << "]";
  }
  return os;
}
}

Decoder::Decoder(const SimContext& ctx, const char* name, PoolAllocator<Instr, 64>& instr_pool)
  : SimObject<Decoder>(ctx, name)
  , instr_pool_(instr_pool)
{}

Decoder::~Decoder() {}

Decoder::RwinOp Decoder::decode_rwin(uint32_t code) {
  RwinOp op{false, false, 0};
#ifdef VX_CFG_EXT_RWIN_ENABLE
  auto opcode = Opcode((code >> shift_opcode) & mask_opcode);
  auto funct7 = (code >> shift_funct7) & mask_funct7;
  if (opcode != Opcode::EXT3 || (funct7 != 1 && funct7 != 2))
    return op;
  uint32_t w[RWIN_FIELDS] = {
      (code >> shift_rd) & mask_reg,
      (code >> shift_rs1) & mask_reg,
      (code >> shift_rs2) & mask_reg,
      (code >> shift_funct3) & mask_funct3,
  };
  // A window above the configured registers drops its high bits, as the
  // RTL decode does: each field keeps its low RWIN_BITS.
  for (uint32_t i = 0; i < RWIN_FIELDS; ++i) {
    op.win |= (w[i] & RWIN_MASK) << (RWIN_BITS * i);
  }
  op.valid = true;
  op.prefix = (funct7 == 2);
#else
  __unused(code);
#endif
  return op;
}

// Without C, a jump or taken branch to a target with bit 1 set traps in the
// ALU, so it is ordered against the trap CSRs like ECALL. The PC is 4-byte
// aligned then, so a JAL or branch can trap only when its offset has bit 1
// set; a JALR's target is a register.
#ifdef VX_CFG_EXT_C_ENABLE
static constexpr uint8_t kBranchTrapCsrs = 0;
#else
static constexpr uint8_t kBranchTrapCsrs = Instr::TRAP_CSRS;
#endif

Instr::Ptr Decoder::illegal(uint64_t uuid, bool is_rvc) {
  auto instr = std::allocate_shared<Instr>(instr_pool_, uuid, FUType::ALU);
  instr->set_op_type(BrType::ILLEGAL);
  instr->set_args(IntrBrArgs{0, is_rvc, 0});
  instr->set_wstall(true);
  instr->set_fcsr_use(Instr::TRAP_CSRS, 0);
  return instr;
}

Instr::Ptr Decoder::decode(uint32_t code, uint64_t uuid, uint32_t rwin) {
  Instr::Ptr instr;
#ifdef VX_CFG_EXT_U_ENABLE
  static_assert(!VX_CFG_EXT_C_ENABLED, "uniform registers take the compressed encodings");
  if ((code & 0x3u) != Instr::UMODE_STD) {
    instr = decode_uniform(code | 0x3u, uuid, rwin, code & 0x3u);
  } else
#endif
  {
    instr = decode_code(code, uuid, rwin);
  }
#ifdef VX_CFG_EXT_RWIN_ENABLE
  // after the uniform conversion: a u register is never windowed
  if (rwin != 0) {
    instr->apply_reg_window(rwin);
  }
#else
  __unused(rwin);
#endif
  return instr;
}

#ifdef VX_CFG_EXT_U_ENABLE
Instr::Ptr Decoder::decode_uniform(uint32_t code, uint64_t uuid, uint32_t rwin, uint8_t umode) {
  auto op     = Opcode((code >> shift_opcode) & mask_opcode);
  auto funct3 = (code >> shift_funct3) & mask_funct3;
  auto funct7 = (code >> shift_funct7) & mask_funct7;
  auto rd  = (code >> shift_rd)  & mask_reg;
  auto rs1 = (code >> shift_rs1) & mask_reg;
  auto rs2 = (code >> shift_rs2) & mask_reg;
  const bool uniform = (umode == Instr::UMODE_UNIFORM);

  // Moves between the files, on the fmv.d.x / fmv.x.d encodings: a per-thread
  // add of zero whose uniform destination takes the first active lane
  // (u.mvx), or whose uniform source is broadcast (x.mvu).
  if (uniform && op == Opcode::FCI && funct3 == 0 && rs2 == 0
   && (funct7 == 0x79 || funct7 == 0x71)) {
    auto instr = std::allocate_shared<Instr>(instr_pool_, uuid, FUType::ALU);
    bool to_u = (funct7 == 0x79);
    instr->set_op_type(AluType::ADD);
    instr->set_args(IntrAluArgs{1, 0, 0});
    instr->set_dest_reg(rd, to_u ? RegType::Uniform : RegType::Integer);
    instr->set_src_reg(0, rs1, to_u ? RegType::Integer : RegType::Uniform);
    instr->set_umode(Instr::UMODE_OPERAND);
    return instr;
  }

  const bool first = (umode == Instr::UMODE_FIRST);
  bool legal;
  switch (op) {
  case Opcode::R:
  case Opcode::B:
    legal = true;
    break;
  case Opcode::I:
    legal = !first;
    break;
  case Opcode::S:
    legal = (VX_CFG_XLEN == 64 || funct3 != 3);
    break;
  case Opcode::R_W:
    legal = (VX_CFG_XLEN == 64);
    break;
  case Opcode::I_W:
    legal = !first && (VX_CFG_XLEN == 64);
    break;
  case Opcode::LUI:
  case Opcode::AUIPC:
  case Opcode::JALR:
    legal = uniform;
    break;
  case Opcode::L:
    // ld and lwu are RV64 only, as in the base ISA
    legal = !first && (VX_CFG_XLEN == 64 || (funct3 != 3 && funct3 != 6));
    break;
  case Opcode::SYS:
    legal = uniform && (funct3 != 0);
    break;
  case Opcode::EXT1:
    // custom instructions whose integer operands are all warp-invariant
    switch (funct7) {
    case 0: legal = uniform && (funct3 == 0 || funct3 == 1 || funct3 == 4 || funct3 == 6); break; // tmc, wspawn, bar, arrive/wait
    case 2: legal = uniform && (funct3 == 2); break; // tcu_ld
    case 5: // tmem
    case 6: legal = uniform; break; // tensor jobs
    default: legal = false; break;
    }
    break;
  default:
    legal = false;
    break;
  }
  if (!legal) {
    std::cout << "Error: reserved uniform-mode encoding 0x" << std::hex << (code ^ 0x3u ^ umode)
              << std::dec << std::endl;
    std::abort();
  }

  auto instr = decode_code(code, uuid, rwin);
  if (uniform) {
    auto rd_reg = instr->get_dest_reg();
    if (rd_reg.type == RegType::Integer) {
      instr->set_dest_reg(rd_reg.idx, RegType::Uniform);
    }
    for (uint32_t i = 0; i < Instr::MAX_REG_SOURCES; ++i) {
      auto rs = instr->get_src_reg(i);
      if (rs.type == RegType::Integer) {
        instr->set_src_reg(i, rs.idx, RegType::Uniform);
      }
    }
  } else {
    // the uniform operand: the first source in mode 00; otherwise the second,
    // or the only one of an immediate form or a load
    bool only = (op == Opcode::I || op == Opcode::I_W || op == Opcode::L);
    uint32_t i = (first || only) ? 0 : 1;
    instr->set_src_reg(i, instr->get_src_reg(i).idx, RegType::Uniform);
  }
  instr->set_umode(umode);
  return instr;
}
#endif

// The windows name x0 per field (rwin); the caller applies them after the
// uniform conversion.
Instr::Ptr Decoder::decode_code(uint32_t code, uint64_t uuid, uint32_t rwin) {
  __unused(rwin); // read only with register windows
  // Detect RVC from the raw bits and expand to a 32-bit instruction.
  const bool is_rvc = (code & 0x3u) != 0x3u;
  if (is_rvc) {
  #ifdef VX_CFG_EXT_C_ENABLE
    auto r = rvc_decompress(code & 0xFFFFu);
    if (r.illegal) {
      return this->illegal(uuid, true);
    }
    code = r.instr32;
  #else
    return this->illegal(uuid, false);
  #endif
  }
  auto op = Opcode((code >> shift_opcode) & mask_opcode);
  auto funct2 = (code >> shift_funct2) & mask_funct2;
  auto funct3 = (code >> shift_funct3) & mask_funct3;
  auto funct5 = (code >> shift_funct5) & mask_funct5;
  auto funct6 = (code >> shift_funct6) & mask_funct6;
  auto funct7 = (code >> shift_funct7) & mask_funct7;
  __unused(funct6);

  auto rd  = (code >> shift_rd)  & mask_reg;
  auto rs1 = (code >> shift_rs1) & mask_reg;
  auto rs2 = (code >> shift_rs2) & mask_reg;
  auto rs3 = (code >> shift_rs3) & mask_reg;

  // Encodings of disabled extensions are illegal. Zfinx has no mstatus.FS gate:
  // the FP instructions operate on the integer register file.
  switch (op) {
#ifndef VX_CFG_EXT_F_ENABLE
  case Opcode::FMADD:
  case Opcode::FMSUB:
  case Opcode::FNMSUB:
  case Opcode::FNMADD:
  case Opcode::FCI:
    return this->illegal(uuid, is_rvc);
#endif
#ifndef VX_CFG_EXT_A_ENABLE
  case Opcode::AMO:
    return this->illegal(uuid, is_rvc);
#endif
#if !defined(VX_CFG_EXT_LDST_MATRIX_ENABLE) && !defined(VX_CFG_EXT_LDST_WIDE_ENABLE)
  case Opcode::EXT4:
    return this->illegal(uuid, is_rvc);
#endif
  default:
    break;
  }

  auto instr = std::allocate_shared<Instr>(instr_pool_, uuid, FUType::ALU);

  switch (op) {
  case Opcode::LUI:
  case Opcode::AUIPC: { // RV32I: LUI / AUIPC
    auto imm20 = (code >> shift_funct3) << shift_funct3;
    instr->set_op_type((op == Opcode::LUI) ? AluType::LUI : AluType::AUIPC);
    instr->set_args(IntrAluArgs{1, 0, imm20});
    instr->set_dest_reg(rd, RegType::Integer);
  } break;
#ifdef VX_CFG_XLEN_64
  case Opcode::R_W:
  case Opcode::I_W:
#endif
  case Opcode::R:
  case Opcode::I: {
    bool is_w = (op == Opcode::R_W) || (op == Opcode::I_W);
    bool is_imm = (op == Opcode::I) || (op == Opcode::I_W);
    // shamt[5] of an immediate shift is reserved on RV32 and for the word shifts
    if (is_imm && (funct3 & 0x3) == 0x1 && (funct7 & 0x1)) {
    #ifdef VX_CFG_XLEN_64
      if (is_w) {
        return this->illegal(uuid, is_rvc);
      }
    #else
      return this->illegal(uuid, is_rvc);
    #endif
    }
    if (op == Opcode::R && funct7 == 0x7) {
      uint32_t imm;
      if (funct3 == 0x5) { // CZERO.EQZ
        imm = 0;
      } else
      if (funct3 == 0x7) { // CZERO.NEZ
        imm = 1;
      } else {
        std::abort();
      }
      instr->set_op_type(AluType::CZERO);
      instr->set_args(IntrAluArgs{0, 0, imm});
    } else
    if ((op == Opcode::R || op == Opcode::R_W) && (funct7 == 0x1)) {
      switch (funct3) {
      case 0: instr->set_op_type(MdvType::MUL); break;
      case 1: instr->set_op_type(MdvType::MULH); break;
      case 2: instr->set_op_type(MdvType::MULHSU); break;
      case 3: instr->set_op_type(MdvType::MULHU); break;
      case 4: instr->set_op_type(MdvType::DIV); break;
      case 5: instr->set_op_type(MdvType::DIVU); break;
      case 6: instr->set_op_type(MdvType::REM); break;
      case 7: instr->set_op_type(MdvType::REMU); break;
      default:
        std::abort();
      }
      instr->set_args(IntrMdvArgs{is_w});
    } else {
      uint32_t imm = 0;
      if (funct3 == 0x1 || funct3 == 0x5) {
        // Shift instructions
        imm = rs2; // uint5
      #ifdef VX_CFG_XLEN_64
        imm |= ((funct7 & 0x1) << 5);
      #endif
      } else {
        auto imm12 = code >> shift_rs2;
        imm = sext(imm12, width_i_imm);
      }
      switch (funct3) {
      case 0: instr->set_op_type((!is_imm && funct7 == 0x20) ? AluType::SUB : AluType::ADD); break;
      case 1: instr->set_op_type(AluType::SLL); break;
      case 2: instr->set_op_type(AluType::SLT); break;
      case 3: instr->set_op_type(AluType::SLTU); break;
      case 4: instr->set_op_type(AluType::XOR); break;
      // For RV64I SRAI/SRLI with shamt[5]=1, the upper-imm field is funct6
      // (bits[31:26]), and bit 25 carries shamt[5] — which makes funct7 read
      // back as 0x21 instead of 0x20. Match on funct6 (top 6 bits of funct7)
      // so SRAI with shamt >= 32 isn't mis-decoded as SRLI.
      case 5: instr->set_op_type((((funct7 >> 1) == 0x10)) ? AluType::SRA : AluType::SRL); break;
      case 6: instr->set_op_type(AluType::OR); break;
      case 7: instr->set_op_type(AluType::AND); break;
      default:
        std::abort();
      }
      instr->set_args(IntrAluArgs{is_imm, is_w, imm});
    }
    instr->set_dest_reg(rd, RegType::Integer);
    instr->set_src_reg(0, rs1, RegType::Integer);
    if (!is_imm) {
      instr->set_src_reg(1, rs2, RegType::Integer);
    }
  } break;
  case Opcode::B: {
    auto bit_11   = rd & 0x1;
    auto bits_4_1 = rd >> 1;
    auto bit_10_5 = funct7 & 0x3f;
    auto bit_12   = funct7 >> 6;
    auto imm12 = (bits_4_1 << 1) | (bit_10_5 << 5) | (bit_11 << 11) | (bit_12 << 12);
    auto addr = sext(imm12, width_i_imm+1);
    if (funct3 == 2 || funct3 == 3) {
      return this->illegal(uuid, is_rvc);
    }
    instr->set_op_type(BrType::BR);
    instr->set_args(IntrBrArgs{funct3, is_rvc, addr});
    instr->set_src_reg(0, rs1, RegType::Integer);
    instr->set_src_reg(1, rs2, RegType::Integer);
    instr->set_wstall(true);
    instr->set_fcsr_use((imm12 & 0x2) ? kBranchTrapCsrs : 0, 0);
  } break;
  case Opcode::JAL: {
    auto unordered  = code >> shift_funct3;
    auto bits_19_12 = unordered & 0xff;
    auto bit_11     = (unordered >> 8) & 0x1;
    auto bits_10_1  = (unordered >> 9) & 0x3ff;
    auto bit_20     = (unordered >> 19) & 0x1;
    auto imm20 = (bits_10_1 << 1) | (bit_11 << 11) | (bits_19_12 << 12) | (bit_20 << 20);
    auto addr = sext(imm20, width_j_imm+1);
    instr->set_op_type(BrType::JAL);
    instr->set_args(IntrBrArgs{0, is_rvc, addr});
    instr->set_dest_reg(rd, RegType::Integer);
    instr->set_wstall(true);
    instr->set_fcsr_use((imm20 & 0x2) ? kBranchTrapCsrs : 0, 0);
  } break;
  case Opcode::JALR: {
    auto imm12 = code >> shift_rs2;
    auto addr = sext(imm12, width_i_imm);
    instr->set_op_type(BrType::JALR);
    instr->set_args(IntrBrArgs{0, is_rvc, addr});
    instr->set_dest_reg(rd, RegType::Integer);
    instr->set_src_reg(0, rs1, RegType::Integer);
    instr->set_wstall(true);
    instr->set_fcsr_use(kBranchTrapCsrs, 0);
  } break;
  case Opcode::L:
  case Opcode::S: {
    bool is_load = (op == Opcode::L);
    // A 32-bit hart has no 64-bit integer access (ld, lwu, sd).
    if (VX_CFG_XLEN == 32) {
      bool legal = is_load ? ((funct3 <= 2) || (funct3 == 4) || (funct3 == 5))
                           : (funct3 <= 2);
      if (!legal) {
        return this->illegal(uuid, is_rvc);
      }
    }
    instr->set_fu_type(FUType::LSU);
    {
      instr->set_src_reg(0, rs1, RegType::Integer);
      uint32_t imm12 = 0;
      if (is_load) {
        imm12 = code >> shift_rs2;
        instr->set_dest_reg(rd, RegType::Integer);
      } else {
        imm12 = (funct7 << width_reg) | rd;
        instr->set_src_reg(1, rs2, RegType::Integer);
      }
      auto offset = sext(imm12, width_i_imm);
      instr->set_op_type(is_load ? LsuType::LOAD : LsuType::STORE);
      instr->set_args(IntrLsuArgs{funct3, /*stride*/ 0, (int32_t)offset});
    }
  } break;
  case Opcode::FENCE: {
    instr->set_fu_type(FUType::LSU);
    instr->set_op_type(LsuType::FENCE);
    // pred = code[27:24], succ = code[23:20], IORW. A fence with no memory
    // read or write in either set orders only device accesses. Otherwise a
    // later read must see other harts' data (acquire) when the successor set
    // reads, and earlier writes must be visible (release) when the
    // predecessor set writes. A fence with neither releases; one with a
    // device access in its predecessor set, or fence.i, does both.
    uint32_t pred = (code >> 24) & 0xf;
    uint32_t succ = (code >> 20) & 0xf;
    uint8_t fence_op;
    if (funct3 == 0 && (pred & 0x3) == 0 && (succ & 0x3) == 0) {
      fence_op = VX_FENCE_IO;
    } else {
      bool both = (funct3 != 0) || (pred & 0xc) != 0;
      bool aq = both || (succ & 0x2) != 0;
      bool rl = both || (pred & 0x1) != 0 || (succ & 0x2) == 0;
      fence_op = (aq ? VX_FENCE_ACQ : 0) | (rl ? VX_FENCE_REL : 0);
    }
    IntrLsuArgs args{0, 0, 0};
    args.fence_op = fence_op;
    instr->set_args(args);
  } break;
  case Opcode::AMO: {
    uint32_t aq = (code >> shift_aq) & mask_aq;
    uint32_t rl = (code >> shift_rl) & mask_rl;
    bool legal = true;
    AmoType amo_type = AmoType::LR;
    switch (funct5) {
    case 0x00: amo_type = AmoType::AMOADD; break;
    case 0x01: amo_type = AmoType::AMOSWAP; break;
    case 0x02: amo_type = AmoType::LR; break;
    case 0x03: amo_type = AmoType::SC; break;
    case 0x04: amo_type = AmoType::AMOXOR; break;
    case 0x08: amo_type = AmoType::AMOOR; break;
    case 0x0c: amo_type = AmoType::AMOAND; break;
    case 0x10: amo_type = AmoType::AMOMIN; break;
    case 0x14: amo_type = AmoType::AMOMAX; break;
    case 0x18: amo_type = AmoType::AMOMINU; break;
    case 0x1c: amo_type = AmoType::AMOMAXU; break;
    case 0x05: amo_type = AmoType::AMOCAS; legal = VX_CFG_EXT_ZACAS_ENABLED; break;
    default:   legal = false; break;
    }
    const bool is_lrsc = (amo_type == AmoType::LR || amo_type == AmoType::SC);
    // A 64-bit atomic on a 32-bit hart names even-aligned register pairs. LR.D
    // and SC.D have no pair form.
    const bool is_pair = (VX_CFG_XLEN == 32) && (funct3 == 3);
    if (!VX_CFG_EXT_A_ENABLED || (funct3 != 2 && funct3 != 3)) {
      legal = false;
    }
    if (is_pair && !(VX_CFG_EXT_AMO64_ENABLED && !is_lrsc && (rd % 2) == 0 && (rs2 % 2) == 0)) {
      legal = false;
    }
    if (!legal) {
      return this->illegal(uuid, is_rvc);
    }
    instr->set_fu_type(FUType::LSU);
    instr->set_op_type(amo_type);
    instr->set_args(IntrAmoArgs{funct3, aq, rl});
    // An atomic expands into its alignment check and, with .aq/.rl, the fences
    // around it (LsuUopGen). The warp fetches on once the check resolves.
    instr->set_macro_op();
    instr->set_wstall(true);
    instr->set_dest_reg(rd, RegType::Integer);
    instr->set_src_reg(0, rs1, RegType::Integer);
    if (funct5 != 0x02) { // LR's rs2 field is fixed at 0, not an operand
      instr->set_src_reg(1, rs2, RegType::Integer);
    }
    if (amo_type == AmoType::AMOCAS) {
      // Compare-and-swap reads rd as well as writing it: rd carries the
      // comparand in, the loaded word out. It has to join the source set or
      // the operand collector supplies a stale comparand and the swap decides
      // on the wrong value.
      instr->set_src_reg(2, rd, RegType::Integer);
      instr->set_src_field(2, 0);
    }
  } break;
  case Opcode::SYS: {
    if (funct3 != 0) { // CSRRW/CSRRS/CSRRC — dispatched to the SFU's CSR sub-unit
      instr->set_fu_type(FUType::SFU);
      instr->set_dest_reg(rd, RegType::Integer);
      switch (funct3) {
      case 1: case 5: instr->set_op_type(CsrType::CSRRW); break;
      case 2: case 6: instr->set_op_type(CsrType::CSRRS); break;
      case 3: case 7: instr->set_op_type(CsrType::CSRRC); break;
      default:
        return this->illegal(uuid, is_rvc);
      }
      auto imm12 = code >> shift_rs2;
      {
        bool csr_write = (funct3 == 1) || (funct3 == 5) || (rs1 != 0);
        // CSR addresses 0xC00-0xFFF are read-only
        if (csr_write && ((imm12 >> 10) & 0x3) == 0x3) {
          return this->illegal(uuid, is_rvc);
        }
        uint8_t fcsr_rd = 0;
        uint8_t fcsr_wr = 0;
        if (imm12 == VX_CSR_FFLAGS || imm12 == VX_CSR_FCSR) {
          fcsr_rd |= Instr::FCSR_FFLAGS | Instr::FCSR_FFLAGS_ACC;
          fcsr_wr |= Instr::FCSR_FFLAGS;
        }
        if (imm12 == VX_CSR_FRM || imm12 == VX_CSR_FCSR) {
          // A frm write waits for the older FP ops, which read frm when the
          // FPU takes them, not at issue.
          fcsr_rd |= Instr::FCSR_FRM | (csr_write ? Instr::FCSR_FFLAGS_ACC : 0);
          fcsr_wr |= Instr::FCSR_FRM;
        }
        if (imm12 == VX_CSR_MSTATUS || imm12 == VX_CSR_MTVEC || imm12 == VX_CSR_MEPC
         || imm12 == VX_CSR_MCAUSE) {
          fcsr_rd |= Instr::TRAP_CSRS;
          fcsr_wr |= Instr::TRAP_CSRS;
        }
        // A trap CSR read claims TRAP_CSRS too: a younger trap or MRET, which
        // writes them from the branch port, waits until the read has been made.
        instr->set_fcsr_use(fcsr_rd, csr_write ? fcsr_wr : (fcsr_wr & Instr::TRAP_CSRS));
      }
      if (funct3 < 5) {
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_args(IntrCsrArgs{0, 0, imm12});
      } else { // zimm
        instr->set_args(IntrCsrArgs{1, rs1, imm12});
      }
    } else { // ECALL/EBREAK/URET/SRET/MRET/WFI
      auto imm12 = code >> shift_rs2;
      switch (imm12) {
      case 0x000: case 0x001: case 0x002: case 0x102: case 0x302: case 0x105: break;
      default:
        return this->illegal(uuid, is_rvc);
      }
      instr->set_op_type(BrType::SYS);
      instr->set_args(IntrBrArgs{0, 0, imm12});
      instr->set_wstall(true);
      instr->set_fcsr_use(Instr::TRAP_CSRS, 0);
    }
  } break;
  case Opcode::FCI: {
    instr->set_fu_type(FUType::FPU);
    instr->set_args(IntrFpuArgs{funct3, rs2, (funct7 & 0x1), ((funct7 & 0x3) == 0x2)});
    // Most FP ops accumulate exception flags and wait for an in-flight
    // fflags CSR write; a dynamic rounding mode also reads frm.
    uint8_t frm_rd = ((funct3 == 0x7) ? Instr::FCSR_FRM : 0) | Instr::FCSR_FFLAGS;
    {
      uint32_t fmt = funct7 & 0x3;
      uint32_t group = funct7 >> 2;
      bool is_f2f = (group == 0x08);
      if (!is_f2f && !fmt_supported(fmt)) {
        return this->illegal(uuid, is_rvc);
      }
    }
    switch (funct7) {
    case 0x00: // RV32F: FADD.S
    case 0x01: // RV32D: FADD.D
      instr->set_op_type(FpuType::FADD);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_src_reg(1, rs2, FpRegType);
      instr->set_fcsr_use(frm_rd, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x04: // RV32F: FSUB.S
    case 0x05: // RV32D: FSUB.D
      instr->set_op_type(FpuType::FSUB);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_src_reg(1, rs2, FpRegType);
      instr->set_fcsr_use(frm_rd, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x08: // RV32F: FMUL.S
    case 0x09: // RV32D: FMUL.D
      instr->set_op_type(FpuType::FMUL);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_src_reg(1, rs2, FpRegType);
      instr->set_fcsr_use(frm_rd, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x10: // RV32F: FSGNJ.S, FSGNJN.S, FSGNJX.S
    case 0x11: // RV32D: FSGNJ.D, FSGNJN.D, FSGNJX.D
      instr->set_op_type(FpuType::FSGNJ);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_src_reg(1, rs2, FpRegType);
      break;
    case 0x14: // RV32F: FMIN.S, FMAX.S
    case 0x15: // RV32D: FMIN.D, FMAX.D
      instr->set_op_type(FpuType::FMINMAX);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_src_reg(1, rs2, FpRegType);
      instr->set_fcsr_use(Instr::FCSR_FFLAGS, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x0c: // RV32F: FDIV.S
    case 0x0d: // RV32D: FDIV.D
      instr->set_op_type(FpuType::FDIV);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_src_reg(1, rs2, FpRegType);
      instr->set_fcsr_use(frm_rd, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x20: // FCVT.S.D, FCVT.S.H
    case 0x21: // FCVT.D.S, FCVT.D.H
    case 0x22: { // FCVT.H.S, FCVT.H.D
      // fmt codes: 0 = S, 1 = D, 2 = H
      uint32_t dst_fmt = funct7 & 0x3;
      uint32_t src_fmt = rs2;
      bool supported = (src_fmt != dst_fmt) && cvt_fmt_supported(src_fmt) && cvt_fmt_supported(dst_fmt);
      if (!supported) {
        return this->illegal(uuid, is_rvc);
      }
      instr->set_op_type(FpuType::F2F);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_fcsr_use(frm_rd, Instr::FCSR_FFLAGS_ACC);
    } break;
    case 0x2c: // FSQRT.S
    case 0x2d: // FSQRT.D
      instr->set_op_type(FpuType::FSQRT);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_fcsr_use(frm_rd, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x50: // FLE.S, FLT.S, FEQ.S
    case 0x51: // FLE.D, FLT.D, FEQ.D
      instr->set_op_type(FpuType::FCMP);
      instr->set_dest_reg(rd, RegType::Integer);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_src_reg(1, rs2, FpRegType);
      instr->set_fcsr_use(Instr::FCSR_FFLAGS, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x60: // FCVT.W.S, FCVT.WU.S, FCVT.L.S, FCVT.LU.S
    case 0x61: // FCVT.W.D, FCVT.WU.D, FCVT.L.D, FCVT.LU.D
#ifndef VX_CFG_XLEN_64
      if (rs2 & 0x2) { // FCVT.L[U] needs RV64
        return this->illegal(uuid, is_rvc);
      }
#endif
      instr->set_op_type(FpuType::F2I);
      instr->set_dest_reg(rd, RegType::Integer);
      instr->set_src_reg(0, rs1, FpRegType);
      instr->set_src_reg(1, rs2, RegType::None);
      instr->set_fcsr_use(frm_rd, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x68: // FCVT.S.W, FCVT.S.WU, FCVT.S.L, FCVT.S.LU
    case 0x69: // FCVT.D.W, FCVT.D.WU, FCVT.D.L, FCVT.D.LU
#ifndef VX_CFG_XLEN_64
      if (rs2 & 0x2) { // FCVT.*.L[U] needs RV64
        return this->illegal(uuid, is_rvc);
      }
#endif
      instr->set_op_type(FpuType::I2F);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, RegType::Integer);
      instr->set_src_reg(1, rs2, RegType::None);
      instr->set_fcsr_use(frm_rd, Instr::FCSR_FFLAGS_ACC);
      break;
    case 0x70:           // FCLASS.S
    case 0x71:           // FCLASS.D
      if (funct3 != 1) { // FMV.X.W (funct3 0) does not exist under Zfinx
        return this->illegal(uuid, is_rvc);
      }
      instr->set_op_type(FpuType::FCLASS);
      instr->set_dest_reg(rd, RegType::Integer);
      instr->set_src_reg(0, rs1, FpRegType);
      break;
    default:
      return this->illegal(uuid, is_rvc);
    }
  } break;
  case Opcode::FMADD:
  case Opcode::FMSUB:
  case Opcode::FNMADD:
  case Opcode::FNMSUB: {
    if (!fmt_supported(funct2)) {
      return this->illegal(uuid, is_rvc);
    }
    instr->set_fu_type(FUType::FPU);
    instr->set_op_type((op == Opcode::FMADD) ? FpuType::FMADD :
                     (op == Opcode::FMSUB) ? FpuType::FMSUB :
                     (op == Opcode::FNMADD) ? FpuType::FNMADD : FpuType::FNMSUB);
    instr->set_args(IntrFpuArgs{funct3, funct2, (funct7 & 0x1), 0});
    instr->set_dest_reg(rd, FpRegType);
    instr->set_src_reg(0, rs1, FpRegType);
    instr->set_src_reg(1, rs2, FpRegType);
    instr->set_src_reg(2, rs3, FpRegType);
    instr->set_fcsr_use(((funct3 == 0x7) ? Instr::FCSR_FRM : 0) | Instr::FCSR_FFLAGS, Instr::FCSR_FFLAGS_ACC);
  } break;
  case Opcode::EXT1: {
    switch (funct7) {
    case 0: {
      instr->set_fu_type(FUType::SFU);
      IntrWctlArgs wctlArgs{};
      switch (funct3) {
      case 0: // TMC
        instr->set_op_type(WctlType::TMC);
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_wstall(true);
        break;
      case 1: // WSPAWN
        instr->set_op_type(WctlType::WSPAWN);
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_src_reg(1, rs2, RegType::Integer);
        instr->set_wstall(true);
        break;
      case 2: // SPLIT
        instr->set_op_type(WctlType::SPLIT);
        instr->set_dest_reg(rd, RegType::Integer);
        instr->set_src_reg(0, rs1, RegType::Integer);
        wctlArgs.is_cond_neg = (rs2 != 0);
        instr->set_wstall(true);
        break;
      case 3: // JOIN
        instr->set_op_type(WctlType::JOIN);
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_wstall(true);
        break;
      case 4: // BAR (sync)
        instr->set_op_type(WctlType::BAR);
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_src_reg(1, rs2, RegType::Integer);
        wctlArgs.is_sync_bar = 1;
        wctlArgs.is_bar_arrive = 0;
        instr->set_wstall(true);
        break;
      case 5: // PRED
        instr->set_op_type(WctlType::PRED);
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_src_reg(1, rs2, RegType::Integer);
        wctlArgs.is_cond_neg = (rd != 0);
        instr->set_wstall(true);
        break;
      case 6: // BAR ARRIVE / WAIT
        instr->set_op_type(WctlType::BAR);
        instr->set_dest_reg(rd, RegType::Integer);
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_src_reg(1, rs2, RegType::Integer);
        wctlArgs.is_sync_bar = 0;
        wctlArgs.is_bar_arrive = (rd != 0);
        instr->set_wstall(true);
        break;
      case 7: // WSYNC
        instr->set_op_type(WctlType::WSYNC);
        instr->set_wstall(true);
        break;
      default:
        std::abort();
      }
      instr->set_args(wctlArgs);
    } break;
    case 1: { // VOTE
      instr->set_dest_reg(rd, RegType::Integer);
      instr->set_src_reg(0, rs1, RegType::Integer);
      switch (funct3) {
      case 0: instr->set_op_type(VoteType::ALL); break;
      case 1: instr->set_op_type(VoteType::ANY); break;
      case 2: instr->set_op_type(VoteType::UNI); break;
      case 3: instr->set_op_type(VoteType::BAL); break;
      case 4:
        instr->set_op_type(ShflType::UP);
        instr->set_src_reg(1, rs2, RegType::Integer);
        break;
      case 5:
        instr->set_op_type(ShflType::DOWN);
        instr->set_src_reg(1, rs2, RegType::Integer);
        break;
      case 6:
        instr->set_op_type(ShflType::BFLY);
        instr->set_src_reg(1, rs2, RegType::Integer);
        break;
      case 7:
        instr->set_op_type(ShflType::IDX);
        instr->set_src_reg(1, rs2, RegType::Integer);
        break;
      default:
        std::abort();
      }
    } break;
#ifdef VX_CFG_EXT_DXA_ENABLE
    case 3: { // DXA issue
      instr->set_fu_type(FUType::SFU);
      IntrDxaArgs dxaArgs{};
      instr->set_args(dxaArgs);
      instr->set_op_type(DxaType::ISSUE);
      instr->set_src_reg(0, rs1, RegType::Integer);
      instr->set_src_reg(1, rs2, RegType::Integer);
    } break;
#else
    case 3:
      std::cout << "Error: DXA instruction on a core built without VX_CFG_EXT_DXA_ENABLE" << std::endl;
      std::abort();
#endif
#ifdef VX_CFG_EXT_TCU_ENABLE
    case 64 ... 127: { // TCU MMAs: funct7 = {1, sparse, fmt_s}, funct3 = the MMA
      uint32_t fmt_s = funct7 & 0x1f;
      bool is_sparse = (funct7 >> 5) & 1;
      if (is_sparse && !VX_CFG_TCU_SPARSE_ENABLED) {
        return this->illegal(uuid, is_rvc);
      }
      // the output format follows the input format (tcu_output_valid)
      uint32_t fmt_d = (fmt_s >= vortex::tensor::int32::id) ? vortex::tensor::int32::id
                                                            : vortex::tensor::fp32::id;
      // a field names x0 when it is 0 in window 0
      auto names_x0 = [rwin](uint32_t field_val, uint32_t field) {
        return field_val == 0 && ((rwin >> (RWIN_BITS * field)) & RWIN_MASK) == 0;
      };
      switch (funct3) {
#ifdef VX_CFG_TCU_WMMA_ENABLE
      case 0: { // vx_wmma: rd, rs1 and rs2 name the C/D, A and B groups
        using wmma = vortex::tensor::wmma_config_t<VX_CFG_NUM_THREADS>;
        uint32_t nrb = (wmma::NRB == 4) ? 4 : 8;
        // Each group stays inside its window and keeps the fixed map's bank
        // residues (C/D and B at 0 mod 4, A at 2 mod 4), so the three operands
        // of every uop sit in different banks; no group may hold x0. The
        // format codes no format has are reserved.
        if (!vortex::tensor::fmt_defined(fmt_s)) {
          return this->illegal(uuid, is_rvc);
        }
        bool bad_c = (rd % 4) != 0 || rd + 8 > 32 || names_x0(rd, 0);
        bool bad_a = (rs1 % 4) != 2 || rs1 + 8 > 32;
        bool bad_b = (rs2 % 4) != 0 || rs2 + nrb > 32 || names_x0(rs2, 2);
        if (bad_c || bad_a || bad_b) {
          return this->illegal(uuid, is_rvc);
        }
        instr->set_fu_type(FUType::TCU);
        instr->set_op_type(is_sparse ? TcuType::WMMA_SP : TcuType::WMMA);
        instr->set_args(IntrTcuArgs{0, 0, fmt_s, fmt_d, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        instr->set_fcsr_use(tcu_meta_reads(fmt_s, is_sparse), 0);
        // the groups' first registers, widened by their windows below; the
        // uops read and write the groups (TcuUopGen)
        instr->set_dest_reg(rd, FpRegType);
        instr->set_src_reg(0, rs1, FpRegType);
        instr->set_src_reg(1, rs2, FpRegType);
        instr->set_macro_op();
      } break;
#endif
#ifdef VX_CFG_TCU_WGMMA_ENABLE
      case 1: { // vx_wgmma: rd names the C/D group; rs2 = {0, A in shared memory, size, 0}
        uint32_t cd_nregs = (rs2 >> 1) & 0x3;
        bool is_a_smem = (rs2 >> 3) & 1;
        uint32_t nrc = 8u << cd_nregs;
        // rs1 and the format codes no format has are reserved; the group is
        // aligned to its size (so inside one window) and may not hold x0.
        bool bad_fields = rs1 != 0 || (rs2 & 0x11) != 0 || cd_nregs > 2 || !vortex::tensor::fmt_defined(fmt_s);
        if (bad_fields || (rd % nrc) != 0 || names_x0(rd, 0)) {
          return this->illegal(uuid, is_rvc);
        }
#ifdef VX_CFG_TCU_UMMA_ENABLE
        std::cout << "Error: WGMMA in a UMMA build" << std::endl;
        std::abort();
#endif
        instr->set_fu_type(FUType::TCU);
        instr->set_op_type(is_sparse ? TcuType::WGMMA_SP : TcuType::WGMMA);
        instr->set_args(IntrTcuArgs{is_a_smem ? 1u : 0u, cd_nregs, fmt_s, fmt_d, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        instr->set_fcsr_use(tcu_meta_reads(fmt_s, is_sparse), 0);
        // the group's first register, widened by its window below; the uops
        // read and write the group (TcuUopGen)
        instr->set_dest_reg(rd, FpRegType);
        instr->set_macro_op();
      } break;
#endif
      default:
        return this->illegal(uuid, is_rvc);
      }
    } break;
#endif
  #ifdef VX_CFG_EXT_TCU_ENABLE
    case 2: {
#ifndef VX_CFG_TCU_WMMA_ENABLE
      std::cout << "Error: per-warp MMA or TCU_LD without VX_CFG_TCU_WMMA_ENABLE" << std::endl;
      std::abort();
#endif
      // funct3 0 and 1 are illegal: the MMAs name their registers (funct7
      // 64..127), so an MMA built for fragments at fixed registers traps
      // instead of running on other registers.
      instr->set_fu_type(FUType::TCU);
      switch (funct3) {
#ifdef VX_CFG_TCU_WGMMA_ENABLE
#ifndef VX_CFG_TCU_UMMA_ENABLE
      case 3: { // WG_COMMIT
        if (rd != 0) {
          return this->illegal(uuid, is_rvc);
        }
        instr->set_op_type(TcuType::WG_COMMIT);
        instr->set_args(IntrTcuArgs{});
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_src_reg(1, rs2, RegType::Integer);
      } break;
      case 4: // WG_WAIT — a barrier wait, run by the warp-control unit
        if (rd != 0) {
          return this->illegal(uuid, is_rvc);
        }
        instr->set_fu_type(FUType::SFU);
        instr->set_op_type(WctlType::WG_WAIT);
        instr->set_args(IntrWctlArgs{});
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_src_reg(1, rs2, RegType::Integer);
        instr->set_wstall(true);
        break;
#endif // VX_CFG_TCU_UMMA_ENABLE
#endif // VX_CFG_TCU_WGMMA_ENABLE
#ifdef TCU_META_ENABLE
      case 2: { // TCU_LD — rd[4] selects sparse/MX metadata namespace.
        uint32_t fmt_s = rs2;
        uint32_t slot  = rd;
        instr->set_op_type(TcuType::TCU_LD);
        instr->set_args(IntrTcuArgs{0, 0, fmt_s, slot, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        // rs1 holds the warp-broadcast base address (real I-reg read).
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_fcsr_use(0, (rd & 0x10) ? Instr::FCSR_FRM : Instr::FCSR_FFLAGS);
      } break;
#endif // TCU_META_ENABLE
      default:
        return this->illegal(uuid, is_rvc);
      }
    } break;
#else
    case 2:
      std::cout << "Error: TCU instruction on a core built without VX_CFG_EXT_TCU_ENABLE" << std::endl;
      std::abort();
#endif
#ifdef VX_CFG_TCU_UMMA_ENABLE
    case 5: {
      instr->set_fu_type(FUType::TCU);
      IntrTcuArgs args{};
      switch (funct3) {
      case 0: // TMEM_LD rd, (rs1), n: rd = first destination, rs2 = n-1
      case 4: // TMEM_LD.F: fragment shape
        args.tmem_row = (funct3 == 4);
        args.tmem_n = rs2 + 1;
        instr->set_op_type(TcuType::TMEM_LD);
        instr->set_src_reg(0, rs1, RegType::Integer);
        // the uops write registers rd .. rd+n-1 (rd windowed)
        instr->set_dest_reg(rd, FpRegType);
        instr->set_macro_op();
        break;
      case 1: // TMEM_ST rs, (rs1), n: rd field = first source, rs2 = n-1
      case 5: // TMEM_ST.F: fragment shape
        args.tmem_row = (funct3 == 5);
        args.tmem_n = rs2 + 1;
        instr->set_op_type(TcuType::TMEM_ST);
        instr->set_src_reg(0, rs1, RegType::Integer);
        // the uops read registers rd .. rd+n-1 (rd windowed)
        instr->set_src_reg(1, rd, FpRegType);
        instr->set_src_field(1, 0);
        instr->set_macro_op();
        break;
      case 6: // TMEM_ALLOC rd, rs1: rs1 columns
        instr->set_op_type(TcuType::TMEM_ALLOC);
        instr->set_dest_reg(rd, RegType::Integer);
        instr->set_src_reg(0, rs1, RegType::Integer);
        break;
      case 7: // TMEM_DEALLOC rs1, rs2: rs2 columns from column rs1
        instr->set_op_type(TcuType::TMEM_DEALLOC);
        instr->set_src_reg(0, rs1, RegType::Integer);
        instr->set_src_reg(1, rs2, RegType::Integer);
        break;
      default:
        return this->illegal(uuid, is_rvc);
      }
      instr->set_args(args);
    } break;
    case 6: { // tcgen05-style async tensor ops
      instr->set_fu_type(FUType::TCU);
      IntrTcuArgs args{};
      switch (funct3) {
      case 1: // TC_COMMIT rs1, rs2: barrier id, arrival count
        instr->set_op_type(TcuType::TC_COMMIT);
        instr->set_src_reg(1, rs2, RegType::Integer);
        break;
      case 2: // TC_CP rs1, rs2: {columns, taddr}, source
        instr->set_op_type(TcuType::TC_CP);
        instr->set_src_reg(1, rs2, RegType::Integer);
        break;
      case 4: // TC_MMA rs1, rs2, rs3 (rd field): instruction descriptor, A, B
        instr->set_op_type(TcuType::TC_MMA);
        instr->set_src_reg(1, rs2, RegType::Integer);
        instr->set_src_reg(2, rd, RegType::Integer);
        instr->set_src_field(2, 0);
        break;
      default:
        return this->illegal(uuid, is_rvc);
      }
      instr->set_src_reg(0, rs1, RegType::Integer);
      instr->set_args(args);
    } break;
#endif
    case 4: { // Load/Store Packing extensions — macro-ops, sequencer expands to N single-elem uops
      instr->set_fu_type(FUType::LSU);
      instr->set_op_type(LsuType::LOAD);
      instr->set_dest_reg(rd, FpRegType);
      instr->set_src_reg(0, rs1, RegType::Integer);
      instr->set_src_reg(1, rs2, RegType::Integer);
      switch (funct3) {
      case 1: { // vx_packlb_f: 4 strided bytes (LB-width) → packed FP
        instr->set_args(IntrLsuArgs{/*width=LB*/ 0, /*stride*/ 0, /*offset*/ 0});
      } break;
      case 2: { // vx_packlh_f: 2 strided halfwords (LH-width) → packed FP
        instr->set_args(IntrLsuArgs{/*width=LH*/ 1, /*stride*/ 0, /*offset*/ 0});
      } break;
      default:
        return this->illegal(uuid, is_rvc);
      }
      instr->set_macro_op();
    } break;
    default:
      return this->illegal(uuid, is_rvc);
    }
  } break;
  case Opcode::EXT2: {
    switch (funct3) {
    case 0: { // WGATHER
      instr->set_op_type(WgatherType::WGATHER);
      instr->set_dest_reg(rd, RegType::Integer);
      instr->set_src_reg(0, rs1, RegType::Integer);
      instr->set_src_reg(1, rs2, RegType::Integer);
      instr->set_src_reg(2, rs3, RegType::Integer);
      IntrWgatherArgs wgArgs{};
      wgArgs.src_lane = funct2;
      instr->set_args(wgArgs);
    } break;
#ifdef VX_CFG_EXT_TEX_ENABLE
    case 1:   // vx_tex_cmp: R4-type. rs1=u, rs2=v (fields above the coordinates),
              // rs3=f32 reference, rd=f32 compare result, funct2=stage.
    case 5: { // vx_tex: R4-type. rs1=u, rs2=v, rs3=lod, rd=texel, funct2=stage.
      instr->set_fu_type(FUType::SFU);
      instr->set_op_type(funct3 == 1 ? TexType::SAMPLE_CMP : TexType::SAMPLE);
      instr->set_dest_reg(rd, RegType::Integer);    // texel
      instr->set_src_reg(0, rs1, RegType::Integer); // u
      instr->set_src_reg(1, rs2, RegType::Integer); // v
      instr->set_src_reg(2, rs3, RegType::Integer); // lod
      IntrTexArgs texArgs{};
      texArgs.stage = funct2 & 0x1;
#ifdef VX_CFG_EXT_TEX_ENABLE
      // Descriptor-mode TEX: funct2 bit 1 names the warp's VX_CSR_TEX_DESC
      // descriptor instead of DCR stage funct2[0].
#ifdef VX_CFG_TEX_DESC_CMP_ENABLE
      // a vx_tex_cmp names the descriptor too (its compare
      // function then comes from the descriptor, gfx_tex_desc_decode).
      texArgs.desc = (funct2 & VX_TEX_FUNCT2_DESC) ? 1 : 0;
#else
      // vx_tex only: a depth compare always samples its stage.
      texArgs.desc = (funct3 == 5 && (funct2 & VX_TEX_FUNCT2_DESC)) ? 1 : 0;
#endif
#endif
      instr->set_args(texArgs);
    } break;
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    case 4: { // vx_frag_order_{wait,release}: R4-type, no operands; funct2 selects.
              // Brackets a fragment warp's merge so overlapping fragments merge
              // in the order the rasterizer launched them.
      instr->set_fu_type(FUType::SFU);
      switch (funct2) {
      case 0:
        instr->set_op_type(WctlType::FRAG_WAIT);
        break;
      case 1:
        instr->set_op_type(WctlType::FRAG_RELEASE);
        break;
      default:
        return this->illegal(uuid, is_rvc);
      }
      instr->set_args(IntrWctlArgs{});
      instr->set_wstall(true);
    } break;
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
    case 3: { // vx_om_export: R4-type, rd=x0. rs1=aperture address, rs2=colour,
              // rs3=depth; funct7[1:0] = {has_depth, has_colour}. One ordinary
              // store per word of the aperture record; the
              // cluster's OM steer peels them off the L1->L2 trunk.
      instr->set_fu_type(FUType::LSU);
      instr->set_op_type(LsuType::STORE);
      instr->set_src_reg(0, rs1, RegType::Integer);
      instr->set_src_reg(1, rs2, RegType::Integer);
      instr->set_src_reg(2, rs3, RegType::Integer);
      IntrLsuArgs lsuArgs{2, 0, 0};
      lsuArgs.export_mask = funct7 & 0x3;
      instr->set_args(lsuArgs);
        instr->set_macro_op();
    } break;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    case 6: { // RTU callback / hit-window ops. funct2 selects:
              //   sub_op=0  CB_RET  R4-type, rs1=action, rs2=t, rs3=attr, no rd
              //   sub_op=2  GETWF   FP windowed read; sub_op=3 GETW (GP twin)
              // The window is written by the RTU and read by the shader; a
              // candidate's verdict carries its own t/attr, so there is no
              // shader-side window write.
      instr->set_fu_type(FUType::SFU);
      uint32_t sub_op = funct2;
      switch (sub_op) {
#ifdef VX_CFG_EXT_RTU_ENABLE
      case 0: { // CB_RET — releases this lane's parked context in RtuCore,
                // handing back the shader's hit distance and attribute.
                // Dispatcher follows up with `mret` to resume the post-wait PC.
        instr->set_op_type(GfxwType::CB_RET);
        instr->set_src_reg(0, rs1, RegType::Integer); // action
        instr->set_src_reg(1, rs2, FpRegType);        // hit distance t
        instr->set_src_reg(2, rs3, RegType::Integer); // hit attribute
        IntrGfxwArgs args{};
        instr->set_args(args);
      } break;
#endif
      // GETWF / GETW are window reads shared by RTU (vx_rt_get / vx_rt_wait hit
      // window) AND the gfx FF path (FWD-5 vx_frag_payload), so they are gated on
      // the window, not the RTU. A multi-slot read (count > 1, only RTU's windowed
      // vx_rt_wait) is a macro-op expanded by RtuUopGen; a single-slot read
      // (count <= 1, the gfx frag payload + vx_rt_get) is a plain op handled
      // directly by the SFU window dispatch — so it needs no RTU uop sequencer and
      // works in a pure-gfx (no-RTU) build.
      case 2: { // GETWF — FP windowed regfile read into rd..rd+count-1.
        instr->set_op_type(GfxwType::GETWF);
        instr->set_dest_reg(rd, FpRegType);           // window base register
        instr->set_src_reg(0, rs1, RegType::Integer); // optional scoreboard chain (x0=none)
        IntrGfxwArgs args{};
        args.slot  = (funct7 >> 2) & 0x1F;         // 5-bit window start slot (funct7[6:2])
        args.count = rs2 & 0xF;                     // slot count (rs2 = imm)
        instr->set_args(args);
        if (args.count > 1) {                      // windowed (RTU) -> macro-op
          instr->set_macro_op();
        }
      } break;
      case 3: { // GETW — GP twin of GETWF: read `count` contiguous integer slots.
        instr->set_op_type(GfxwType::GETW);
        instr->set_dest_reg(rd, RegType::Integer);  // window base register
        instr->set_src_reg(0, rs1, RegType::Integer); // optional scoreboard chain (x0=none)
        IntrGfxwArgs args{};
        args.slot  = (funct7 >> 2) & 0x1F;         // 5-bit window slot (funct7[6:2])
        args.count = rs2 & 0xF;
        instr->set_args(args);
        if (args.count > 1) {                      // windowed (RTU) -> macro-op
          instr->set_macro_op();
        }
      } break;
      default:
        return this->illegal(uuid, is_rvc);
      }
    } break;
#endif // VX_CFG_EXT_RTU_ENABLE
#ifdef VX_CFG_EXT_RTU_ENABLE
    case 7: { // RTU — single-issue trace / register-window wait.
              // Both are macro-ops: the per-warp sequencer (RtuUopGen)
              // expands them into the micro-ops that stream the a0..a7 ray
              // window into the pool slot (TRACE) or retire the hit window
              // (WAIT). funct2 selects:
              //   sub_op=0  TRACE  rd=handle, rs1=lane-packed config
              //   sub_op=1  WAIT   rd=status, rs1=handle
              //   sub_op=2  TRACE.PL  as TRACE, rs2=per-lane flags|cull,
              //                       rs3=per-lane scene
              // The a0..a7 ray window / a0..a2 + t3..t5 hit window are read
              // and written by HW convention (see RtuUopGen), so the
              // architectural encoding names only rd/rs1.
      instr->set_fu_type(FUType::SFU);
      uint32_t sub_op = funct2;
      switch (sub_op) {
      case 0:   // TRACE — warp-uniform scene (lane-packed config in rs1)
      case 2: { // TRACE.PL — per-lane scene/flags/cull in rs3/rs2
        instr->set_op_type(GfxwType::TRACE);
        instr->set_dest_reg(rd, RegType::Integer);   // handle
        instr->set_src_reg(0, rs1, RegType::Integer); // lane-packed config
        IntrGfxwArgs args{};
        if (sub_op == 2) {
          args.pl = 1;
          instr->set_src_reg(1, rs2, RegType::Integer); // per-lane flags|cull
          instr->set_src_reg(2, rs3, RegType::Integer); // per-lane scene
        }
        instr->set_args(args);
        instr->set_macro_op();
        instr->set_wstall(true);
      } break;
      case 1: { // WAIT — single-op block: park until terminal, return status.
                // NOT a macro-op; reuses the v1 park/revive path so it survives
                // an async callback trap. The hit window is delivered by a
                // separate WAIT_WB the vx_rt_wait intrinsic emits next.
        instr->set_op_type(GfxwType::WAIT);
        instr->set_dest_reg(rd, RegType::Integer);   // status
        instr->set_src_reg(0, rs1, RegType::Integer); // handle
        instr->set_args(IntrGfxwArgs{});
        // WAIT owns the block: it suspends its warp until a record lands and it
        // retires with the status. That is what keeps the warp from fetching past
        // a WAIT whose response has not arrived, so TRACE does not have to hold
        // the warp until the traversal answers — the RTU releases it once the
        // burst has handed over the ray.
        instr->set_wstall(true);
      } break;
      default:
        return this->illegal(uuid, is_rvc);
      }
    } break;
#endif
    default:
      // Includes the units this build leaves out (TEX funct3 1/5, RASTER 4,
      // OM 3, RTU 6/7; misa ext bits 6, 7, 8, 11).
      return this->illegal(uuid, is_rvc);
    }
    // FF<->SIMT interface-law structural assertion: every FF
    // op routed to the SFU must declare a scoreboarded / side-effect-free /
    // known-violation handoff class, checked against its decoded destination.
    gfx_doctrine::check(*instr);
  } break;
  case Opcode::EXT4: {
    // vx_ldm (funct3 0) and vx_stm (funct3 2): a macro-op of one flw/fsw per
    // register of a matrix fragment; imm[2:0] is the fragment shape.
    if (funct3 == 0 || funct3 == 2) {
    #ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
      bool is_load = (funct3 == 0);
      uint32_t imm12 = is_load ? (code >> shift_rs2) : ((funct7 << width_reg) | rd);
      uint32_t shape = imm12 & frag::kLdmMask;
      if (!frag::ldm_valid(shape)) {
        return this->illegal(uuid, is_rvc);
      }
      instr->set_fu_type(FUType::LSU);
      instr->set_op_type(is_load ? LsuType::LOAD : LsuType::STORE);
      instr->set_src_reg(0, rs1, RegType::Integer);
      if (is_load) {
        instr->set_dest_reg(rd, FpRegType);
      } else {
        instr->set_src_reg(1, rs2, FpRegType);
      }
      IntrLsuArgs args{/*LW*/ 2, /*stride*/ 0, (int32_t)sext(imm12, width_i_imm)};
      args.matrix = true;
      instr->set_args(args);
      instr->set_macro_op();
      break;
    #else
      std::cout << "Error: matrix load/store on a core built without VX_CFG_EXT_LDST_MATRIX_ENABLE" << std::endl;
      std::abort();
    #endif
    }
    // vx_flw.d/.q (funct3 3/4) and vx_fsw.d/.q (funct3 5/6) over an aligned
    // FP register group of 2 or 4: a wide load is one LSU instruction, a wide
    // store a macro-op of 2 or 4 fsw uops. The width is the access's log2
    // bytes, as for fld/flq.
    bool is_load = (funct3 == 3 || funct3 == 4);
    if (!is_load && funct3 != 5 && funct3 != 6) {
      return this->illegal(uuid, is_rvc);
    }
  #ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
    uint32_t width = is_load ? funct3 : (funct3 - 2);
    uint32_t words = 1u << (width - 2);
    uint32_t reg   = is_load ? rd : rs2;
    uint32_t imm12 = is_load ? (code >> shift_rs2) : ((funct7 << width_reg) | rd);
    auto offset = (int32_t)sext(imm12, width_i_imm);
    if ((reg % words) != 0 || (offset % int32_t(4 * words)) != 0) {
      return this->illegal(uuid, is_rvc);
    }
    instr->set_fu_type(FUType::LSU);
    instr->set_op_type(is_load ? LsuType::LOAD : LsuType::STORE);
    instr->set_src_reg(0, rs1, RegType::Integer);
    if (is_load) {
      instr->set_dest_reg(rd, FpRegType);
    } else {
      instr->set_src_reg(1, rs2, FpRegType);
    }
    if (is_load) {
      // one LSU instruction: its words travel as XLEN-bit slots (LW at XLEN
      // 32, LD at XLEN 64), served in phases, each writing the registers of
      // the threads it completes
      IntrLsuArgs la{(VX_CFG_XLEN == 64) ? 3u : 2u, /*stride*/ 0, offset};
      la.wide = uint8_t(words);
      instr->set_args(la);
      instr->set_dest_count(words);
      break;
    }
    instr->set_args(IntrLsuArgs{width, /*stride*/ 0, offset});
    instr->set_macro_op();
  #else
    std::cout << "Error: wide load/store on a core built without VX_CFG_EXT_LDST_WIDE_ENABLE" << std::endl;
    std::abort();
  #endif
  } break;
#ifdef VX_CFG_EXT_TFU_ENABLE
  case Opcode::EXT3: {
    if (funct7 != 0 || funct3 != 0 || rs2 > uint32_t(TfuType::TANH)) {
      return this->illegal(uuid, is_rvc);
    }
    instr->set_fu_type(FUType::SFU);
    instr->set_op_type(TfuType(rs2));
    instr->set_dest_reg(rd, FpRegType);
    instr->set_src_reg(0, rs1, FpRegType);
  } break;
#endif
  default:
    return this->illegal(uuid, is_rvc);
  }


  return instr;
}
