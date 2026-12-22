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

#include "decompressor.h"
#include "instr_trace.h"
#include "VX_config.h"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace vortex {

static inline uint32_t bit(uint32_t x, int b) { return (x >> b) & 1u; }
static inline uint32_t bits(uint32_t x, int hi, int lo) { return (x >> lo) & ((1u << (hi - lo + 1)) - 1u); }
static inline uint32_t sext_imm(uint32_t val, int width) {
    uint32_t m = 1u << (width - 1);
    return (val ^ m) - m;
}

// compressed register mapping: rd' (3 bits) -> x8..x15
static inline uint32_t rcp(uint32_t r3) { return 8u + r3; }

// Build I-type, S-type, U-type, R-type 32-bit encodings (RV32I)
static inline uint32_t ENCI(uint32_t imm12, uint32_t rs1, uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return ((imm12 & 0xFFF) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | ((rd & 31) << 7) | (opcode & 0x7F);
}
static inline uint32_t ENCR(uint32_t funct7, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return ((funct7 & 0x7F) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | ((rd & 31) << 7) | (opcode & 0x7F);
}
static inline uint32_t ENCS(uint32_t imm12, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t opcode) {
    uint32_t imm11_5 = (imm12 >> 5) & 0x7F;
    uint32_t imm4_0  = imm12 & 0x1F;
    return (imm11_5 << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | (imm4_0 << 7) | (opcode & 0x7F);
}
static inline uint32_t ENCU(uint32_t imm20, uint32_t rd, uint32_t opcode) {
    return ((imm20 & 0xFFFFF) << 12) | ((rd & 31) << 7) | (opcode & 0x7F);
}
static inline uint32_t ENCUJ(uint32_t imm21, uint32_t rd, uint32_t opcode) { // JAL
    // J-type bit shuffle: [20|10:1|11|19:12]
    uint32_t i = imm21 & 0x001FFFFF;
    uint32_t enc = ((i & (1<<20)) << 11)         // 20 -> 31
                 | ((i & 0x000007FE) << 20)      // 10:1 -> 30:21
                 | ((i & (1<<11)) << 9)          // 11 -> 20
                 | ((i & 0x000FF000));           // 19:12 -> 19:12
    return enc | ((rd & 31) << 7) | (opcode & 0x7F);
}
static inline uint32_t ENCB(uint32_t imm13, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t opcode) {
    // B-type: imm[12|10:5|4:1|11] -> [31|30:25|11:8|7]
    uint32_t i = imm13 & 0x1FFF;
    uint32_t imm12 = (i >> 12) & 1;
    uint32_t imm10_5 = (i >> 5) & 0x3F;
    uint32_t imm4_1 = (i >> 1) & 0xF;
    uint32_t imm11 = (i >> 11) & 1;
    uint32_t enc = (imm12 << 31) | (imm10_5 << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) |
                   ((funct3 & 7) << 12) | (imm4_1 << 8) | (imm11 << 7) | (opcode & 0x7F);
    return enc;
}

// --- main ---------------------------------------------------------------

DecompResult rvc_decompress(uint32_t word) {
    DecompResult out{};

    if ((word & 0x3) == 0x3) {
        out.instr32 = word;
        out.size    = 4;
        out.illegal = false;
        return out;
    }

    // 16-bit compressed
    const uint16_t h = static_cast<uint16_t>(word & 0xFFFF);
    const uint32_t quadrant = h & 0x3;              // 0,1,2
    const uint32_t funct3   = (h >> 13) & 0x7;

    out.size    = 2;
    out.illegal = false;

    switch (quadrant) {
    // ---------------- Quadrant 0 (opcode 00) ----------------
    case 0:
        switch (funct3) {
        case 0b000: { // C.ADDI4SPN -> ADDI rd', x2, nzimm
            uint32_t rd_ = rcp(bits(h, 4, 2));
            uint32_t nzuimm = (bits(h, 12, 11) << 4) | (bits(h,10, 7) << 6) | (bit(h, 5) << 3) | (bit(h, 6) << 2);
            if (nzuimm == 0) { out.illegal = true; break; }
            out.instr32 = ENCI(nzuimm, 2, 0b000, rd_, 0b0010011);
            break;
        }
        case 0b001: { // C.FLD (RV32DC/RV64DC) -> FLD rd', uimm(rs1')
        #ifndef VX_CFG_FLEN_64
            out.illegal = true; break;
        #endif
            uint32_t rd_  = rcp(bits(h, 4, 2));
            uint32_t rs1_ = rcp(bits(h, 9, 7));
            uint32_t uimm = (bits(h, 12, 10) << 3) | (bits(h, 6, 5) << 6);
            out.instr32 = ENCI(uimm, rs1_, 0b011, rd_, 0b0000111);
            break;
        }
        case 0b010: { // C.LW -> LW rd', offset(rs1')
            uint32_t rd_  = rcp(bits(h, 4, 2));
            uint32_t rs1_ = rcp(bits(h, 9, 7));
            uint32_t uimm = (bit(h, 5) << 6) | (bits(h, 12, 10) << 3) | (bit(h, 6) << 2);
            out.instr32 = ENCI(uimm, rs1_, 0b010, rd_, 0b0000011);
            break;
        }
        case 0b101: { // C.FSD (RV32DC/RV64DC) -> FSD rs2', uimm(rs1')
        #ifndef VX_CFG_FLEN_64
            out.illegal = true; break;
        #endif
            uint32_t rs2_ = rcp(bits(h, 4, 2));
            uint32_t rs1_ = rcp(bits(h, 9, 7));
            uint32_t uimm = (bits(h, 12, 10) << 3) | (bits(h, 6, 5) << 6);
            out.instr32 = ENCS(uimm, rs2_, rs1_, 0b011, 0b0100111);
            break;
        }
        case 0b011: {
#ifdef VX_CFG_XLEN_64
            // RV64C: C.LD -> LD rd', uimm(rs1')
            uint32_t rd_  = rcp(bits(h, 4, 2));
            uint32_t rs1_ = rcp(bits(h, 9, 7));
            uint32_t uimm = (bits(h, 12, 10) << 3) | (bits(h, 6, 5) << 6);
            out.instr32 = ENCI(uimm, rs1_, 0b011, rd_, 0b0000011);
#else
            // RV32FC: C.FLW -> FLW rd', offset(rs1')
            uint32_t rd_  = rcp(bits(h, 4, 2));
            uint32_t rs1_ = rcp(bits(h, 9, 7));
            uint32_t uimm = (bit(h, 5) << 6) | (bits(h, 12, 10) << 3) | (bit(h, 6) << 2);
            out.instr32 = ENCI(uimm, rs1_, 0b010, rd_, 0b0000111);
#endif
            break;
        }
        case 0b110: { // C.SW -> SW rs2', offset(rs1')
            uint32_t rs2_ = rcp(bits(h, 4, 2));
            uint32_t rs1_ = rcp(bits(h, 9, 7));
            uint32_t uimm = (bit(h, 5) << 6) | (bits(h, 12, 10) << 3) | (bit(h, 6) << 2);
            out.instr32 = ENCS(uimm, rs2_, rs1_, 0b010, 0b0100011);
            break;
        }
        case 0b111: {
#ifdef VX_CFG_XLEN_64
            // RV64C: C.SD -> SD rs2', uimm(rs1')
            uint32_t rs2_ = rcp(bits(h, 4, 2));
            uint32_t rs1_ = rcp(bits(h, 9, 7));
            uint32_t uimm = (bits(h, 12, 10) << 3) | (bits(h, 6, 5) << 6);
            out.instr32 = ENCS(uimm, rs2_, rs1_, 0b011, 0b0100011);
#else
            // RV32FC: C.FSW -> FSW rs2', offset(rs1')
            uint32_t rs2_ = rcp(bits(h, 4, 2));
            uint32_t rs1_ = rcp(bits(h, 9, 7));
            uint32_t uimm = (bit(h, 5) << 6) | (bits(h, 12, 10) << 3) | (bit(h, 6) << 2);
            out.instr32 = ENCS(uimm, rs2_, rs1_, 0b010, 0b0100111);
#endif
            break;
        }
        default:
            out.illegal = true; break;
        }
        break;

    // ---------------- Quadrant 1 (opcode 01) ----------------
    case 1:
        switch (funct3) {
        case 0b000: { // C.ADDI -> ADDI rd, rd, imm  (and C.NOP when rd=0,imm=0)
            uint32_t rd = bits(h, 11, 7);
            int32_t imm = static_cast<int32_t>(sext_imm(((bit(h,12)<<5) | bits(h,6,2)), 6));
            out.instr32 = ENCI(imm & 0xFFF, rd, 0b000, rd, 0b0010011);
            if (rd == 0 && imm == 0) {
                out.illegal = false;
                out.instr32 = ENCI(0, 0, 0b000, 0, 0b0010011); // C.NOP -> ADDI x0,x0,0
            }
            break;
        }
        case 0b001: {
#ifdef VX_CFG_XLEN_64
            // RV64C: C.ADDIW -> ADDIW rd, rd, imm (rd != 0)
            uint32_t rd = bits(h, 11, 7);
            int32_t imm = static_cast<int32_t>(sext_imm(((bit(h,12)<<5) | bits(h,6,2)), 6));
            if (rd == 0) { out.illegal = true; break; }
            out.instr32 = ENCI(imm & 0xFFF, rd, 0b000, rd, 0b0011011);
#else
            // RV32C: C.JAL -> JAL x1, imm
            uint32_t imm =
                (bit(h,12)<<11) | (bit(h,8)<<10) | (bits(h,10,9)<<8) | (bit(h,6)<<7) |
                (bit(h,7)<<6) | (bit(h,2)<<5) | (bit(h,11)<<4) | (bits(h,5,3)<<1);
            int32_t simm = static_cast<int32_t>(sext_imm(imm, 12));
            uint32_t imm21 = static_cast<uint32_t>(simm) & 0x001FFFFF;
            out.instr32 = ENCUJ(imm21, 1, 0b1101111);
#endif
            break;
        }
        case 0b010: { // C.LI -> ADDI rd, x0, imm (rd=x0 is HINT, treat as NOP)
            uint32_t rd = bits(h, 11, 7);
            int32_t imm = static_cast<int32_t>(sext_imm(((bit(h,12)<<5) | bits(h,6,2)), 6));
            out.instr32 = ENCI(imm & 0xFFF, 0, 0b000, rd, 0b0010011);
            break;
        }
        case 0b011: {
            uint32_t rd = bits(h, 11, 7);
            if (rd == 2) {
                // C.ADDI16SP -> ADDI x2, x2, imm
                int32_t imm = (bit(h,12)<<9) | (bit(h,6)<<4) | (bit(h,5)<<6) | (bits(h,4,3)<<7) | (bit(h,2)<<5);
                imm = static_cast<int32_t>(sext_imm(imm, 10));
                if (imm == 0) { out.illegal = true; break; }
                out.instr32 = ENCI(imm & 0xFFF, 2, 0b000, 2, 0b0010011);
            } else {
                // C.LUI -> LUI rd, imm (rd=x0 is a HINT)
                int32_t imm = static_cast<int32_t>(sext_imm((bit(h,12)<<17) | (bits(h,6,2)<<12), 18));
                if (imm == 0) { out.illegal = true; break; }
                out.instr32 = ENCU((imm >> 12), rd, 0b0110111);
            }
            break;
        }
        case 0b100: {
            uint32_t subfunct = bits(h, 11, 10);
            if (subfunct == 0b00) { // C.SRLI
                uint32_t rd_ = rcp(bits(h,9,7));
            #ifndef VX_CFG_XLEN_64
                // For XLEN=32 shamt[5] must be zero; those code points are
                // reserved for custom extensions, not a shift by 32 or more.
                if (bit(h, 12)) { out.illegal = true; break; }
            #endif
                uint32_t sh  = (bit(h,12)<<5) | bits(h,6,2);
                out.instr32 = ENCI(sh, rd_, 0b101, rd_, 0b0010011);
            } else if (subfunct == 0b01) { // C.SRAI
                uint32_t rd_ = rcp(bits(h,9,7));
            #ifndef VX_CFG_XLEN_64
                if (bit(h, 12)) { out.illegal = true; break; }
            #endif
                uint32_t sh  = (bit(h,12)<<5) | bits(h,6,2);
                out.instr32 = ENCI(sh, rd_, 0b101, rd_, 0b0010011) | (0x40000000u);
            } else if (subfunct == 0b10) { // C.ANDI
                uint32_t rd_ = rcp(bits(h,9,7));
                int32_t imm = static_cast<int32_t>(sext_imm(((bit(h,12)<<5) | bits(h,6,2)), 6));
                out.instr32 = ENCI(imm & 0xFFF, rd_, 0b111, rd_, 0b0010011);
            } else { // 0b11: C.SUB/XOR/OR/AND, or RV64C C.SUBW/C.ADDW (bit12=1)
                uint32_t rd_  = rcp(bits(h,9,7));
                uint32_t rs2_ = rcp(bits(h,4,2));
                uint32_t op2  = bits(h, 6,5);
                if (bit(h,12) == 0) {
                    switch (op2) {
                        case 0b00: out.instr32 = ENCR(0b0100000, rs2_, rd_, 0b000, rd_, 0b0110011); break; // C.SUB
                        case 0b01: out.instr32 = ENCR(0b0000000, rs2_, rd_, 0b100, rd_, 0b0110011); break; // C.XOR
                        case 0b10: out.instr32 = ENCR(0b0000000, rs2_, rd_, 0b110, rd_, 0b0110011); break; // C.OR
                        case 0b11: out.instr32 = ENCR(0b0000000, rs2_, rd_, 0b111, rd_, 0b0110011); break; // C.AND
                    }
                } else {
#ifdef VX_CFG_XLEN_64
                    switch (op2) {
                        case 0b00: out.instr32 = ENCR(0b0100000, rs2_, rd_, 0b000, rd_, 0b0111011); break; // C.SUBW
                        case 0b01: out.instr32 = ENCR(0b0000000, rs2_, rd_, 0b000, rd_, 0b0111011); break; // C.ADDW
                        default:   out.illegal = true; break;
                    }
#else
                    out.illegal = true;
#endif
                }
            }
            break;
        }
        case 0b101: { // C.J -> JAL x0, imm
            uint32_t imm =
                (bit(h,12)<<11) | (bit(h,8)<<10) | (bits(h,10,9)<<8) | (bit(h,6)<<7) |
                (bit(h,7)<<6) | (bit(h,2)<<5) | (bit(h,11)<<4) | (bits(h,5,3)<<1);
            int32_t simm = static_cast<int32_t>(sext_imm(imm, 12));
            uint32_t imm21 = static_cast<uint32_t>(simm) & 0x001FFFFF;
            out.instr32 = ENCUJ(imm21, 0, 0b1101111);
            break;
        }
        case 0b110: { // C.BEQZ
            uint32_t rs1_ = rcp(bits(h, 9,7));
            uint32_t imm = (bit(h,12)<<8) | (bit(h,6)<<7) | (bit(h,5)<<6) | (bit(h,2)<<5) | (bits(h,11,10)<<3) | (bits(h,4,3)<<1);
            int32_t simm = static_cast<int32_t>(sext_imm(imm, 9));
            uint32_t imm13 = static_cast<uint32_t>(simm) & 0x1FFF;
            out.instr32 = ENCB(imm13, 0, rs1_, 0b000, 0b1100011);
            break;
        }
        case 0b111: { // C.BNEZ
            uint32_t rs1_ = rcp(bits(h, 9,7));
            uint32_t imm = (bit(h,12)<<8) | (bit(h,6)<<7) | (bit(h,5)<<6) | (bit(h,2)<<5) | (bits(h,11,10)<<3) | (bits(h,4,3)<<1);
            int32_t simm = static_cast<int32_t>(sext_imm(imm, 9));
            uint32_t imm13 = static_cast<uint32_t>(simm) & 0x1FFF;
            out.instr32 = ENCB(imm13, 0, rs1_, 0b001, 0b1100011);
            break;
        }
        default:
            out.illegal = true; break;
        }
        break;

    // ---------------- Quadrant 2 (opcode 10) ----------------
    case 2:
        switch (funct3) {
        case 0b000: { // C.SLLI (rd=x0 is a HINT)
            uint32_t rd = bits(h, 11, 7);
        #ifndef VX_CFG_XLEN_64
            if (bit(h, 12)) { out.illegal = true; break; }
        #endif
            uint32_t sh = (bit(h,12)<<5) | bits(h,6,2);
            out.instr32 = ENCI(sh, rd, 0b001, rd, 0b0010011);
            break;
        }
        case 0b001: { // C.FLDSP (RV32DC/RV64DC) -> FLD rd, uimm(x2)
        #ifndef VX_CFG_FLEN_64
            out.illegal = true; break;
        #endif
            uint32_t rd = bits(h, 11, 7);
            uint32_t uimm = (bit(h, 12) << 5) | (bits(h, 6, 5) << 3) | (bits(h, 4, 2) << 6);
            out.instr32 = ENCI(uimm, 2, 0b011, rd, 0b0000111);
            break;
        }
        case 0b101: { // C.FSDSP (RV32DC/RV64DC) -> FSD rs2, uimm(x2)
        #ifndef VX_CFG_FLEN_64
            out.illegal = true; break;
        #endif
            uint32_t rs2 = bits(h, 6, 2);
            uint32_t uimm = (bits(h, 12, 10) << 3) | (bits(h, 9, 7) << 6);
            out.instr32 = ENCS(uimm, rs2, 2, 0b011, 0b0100111);
            break;
        }
        case 0b010: { // C.LWSP
            uint32_t rd = bits(h, 11, 7);
            if (rd == 0) { out.illegal = true; break; }
            uint32_t uimm = (bit(h, 12) << 5) | (bits(h, 6, 4) << 2) | (bits(h, 3, 2) << 6);
            out.instr32 = ENCI(uimm, 2, 0b010, rd, 0b0000011);
            break;
        }
#ifdef VX_CFG_XLEN_64
        case 0b011: { // RV64C: C.LDSP -> LD rd, uimm(x2), rd != 0
            uint32_t rd = bits(h, 11, 7);
            if (rd == 0) { out.illegal = true; break; }
            uint32_t uimm = (bit(h, 12) << 5) | (bits(h, 6, 5) << 3) | (bits(h, 4, 2) << 6);
            out.instr32 = ENCI(uimm, 2, 0b011, rd, 0b0000011);
            break;
        }
#else
        case 0b011: { // RV32FC: C.FLWSP -> FLW rd, uimm(x2)
            uint32_t rd = bits(h, 11, 7);
            uint32_t uimm = (bit(h, 12) << 5) | (bits(h, 6, 4) << 2) | (bits(h, 3, 2) << 6);
            out.instr32 = ENCI(uimm, 2, 0b010, rd, 0b0000111);
            break;
        }
#endif
        case 0b100: {
            uint32_t rd  = bits(h, 11, 7);
            uint32_t rs2 = bits(h, 6, 2);
            uint32_t s12 = bit(h, 12);
            if (rs2 == 0) {
                if (s12 == 0) {
                    // C.JR
                    if (rd == 0) { out.illegal = true; break; }
                    out.instr32 = ENCI(0, rd, 0b000, 0, 0b1100111);
                } else {
                    if (rd == 0) {
                        // C.EBREAK
                        out.instr32 = 0x00100073;
                    } else {
                        // C.JALR
                        out.instr32 = ENCI(0, rd, 0b000, 1, 0b1100111);
                    }
                }
            } else {
                // rd=x0 is a HINT
                if (s12 == 0) {
                    // C.MV
                    out.instr32 = ENCR(0b0000000, rs2, 0, 0b000, rd, 0b0110011);
                } else {
                    // C.ADD
                    out.instr32 = ENCR(0b0000000, rs2, rd, 0b000, rd, 0b0110011);
                }
            }
            break;
        }
        case 0b110: { // C.SWSP
            uint32_t rs2 = bits(h, 6, 2);
            uint32_t imm = (bits(h, 12, 9) << 2) | (bits(h, 8, 7)  << 6);
            out.instr32 = ENCS(imm, rs2, 2, 0b010, 0b0100011);
            break;
        }
#ifdef VX_CFG_XLEN_64
        case 0b111: { // RV64C: C.SDSP -> SD rs2, uimm(x2)
            uint32_t rs2 = bits(h, 6, 2);
            uint32_t uimm = (bits(h, 12, 10) << 3) | (bits(h, 9, 7) << 6);
            out.instr32 = ENCS(uimm, rs2, 2, 0b011, 0b0100011);
            break;
        }
#else
        case 0b111: { // RV32FC: C.FSWSP -> FSW rs2, uimm(x2)
            uint32_t rs2 = bits(h, 6, 2);
            uint32_t uimm = (bits(h, 12, 9) << 2) | (bits(h, 8, 7) << 6);
            out.instr32 = ENCS(uimm, rs2, 2, 0b010, 0b0100111);
            break;
        }
#endif
        default:
            out.illegal = true; break;
        }
        break;

    default:
        out.illegal = true; break;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Decompressor — per-core RVC fetch SimObject
// ---------------------------------------------------------------------------

Decompressor::Decompressor(const SimContext& ctx, const char* name, uint32_t num_warps)
    : SimObject<Decompressor>(ctx, name)
    , slots_(num_warps)
    , s1_(nullptr)
{}

Decompressor::~Decompressor() {}

void Decompressor::on_reset() {
    for (auto& s : slots_) {
        s = Slot{};
    }
    s1_ = nullptr;
}

// Lowest warp id first.
int Decompressor::follow_pick() const {
    for (uint32_t w = 0, n = slots_.size(); w < n; ++w) {
        auto& s = slots_[w];
        if (s.state == Buf::HI32 && !s.inflight) {
            return w;
        }
    }
    return -1;
}

Word Decompressor::follow_addr(uint32_t wid) const {
    return (slots_.at(wid).pc & ~Word(3)) + 4;
}

static inline bool is_rvc16(uint16_t h) { return (h & 0x3u) != 0x3u; }

bool Decompressor::fast_path(const Response& rsp, Word pc) const {
    return (s1_ == nullptr)
        && ((pc & Word(2)) == 0)
        && !is_rvc16(uint16_t(rsp.word))
        && (slots_.at(rsp.wid).state == Buf::EMPTY);
}

// One case a cycle, in the RTL's priority: a buffered emit for the scheduler's
// warp, then the response. A redirect (the scheduler presents a buffered warp at
// another PC) drops what is buffered, or with its follow in flight drops the
// follow's response when it comes.
Decompressor::Stage0 Decompressor::stage0(instr_trace_t* sched, const Response* rsp, Word rsp_pc) {
    Stage0 out{false, false};
    assert(s1_ == nullptr);

    Slot* ss = sched ? &slots_.at(sched->wid) : nullptr;
    bool sched_at = ss && (ss->pc == sched->PC);
    bool have_C = sched_at && (ss->state == Buf::RVC);
    bool have_B_emit = sched_at && (ss->state == Buf::RDY32);
    bool redirect_hit = ss && (ss->state == Buf::HI32) && !sched_at;

    Slot* rs = rsp ? &slots_.at(rsp->wid) : nullptr;
    bool rsp_hi32 = rs && (rs->state == Buf::HI32);
    bool rsp_discard = rsp_hi32 && (rs->drain || (redirect_hit && sched->wid == rsp->wid));
    bool follow_rsp = rsp_hi32 && !rsp_discard;
    bool rsp_empty = rs && (rs->state == Buf::EMPTY);
    uint16_t rsp_lo = rsp ? uint16_t(rsp->word) : 0;
    uint16_t rsp_hi = rsp ? uint16_t(rsp->word >> 16) : 0;
    bool pc_low = (rsp_pc & Word(2)) == 0;

    if (ss && !sched_at) {
        if (ss->state == Buf::HI32) {
            ss->drain = true;
        } else if (ss->state != Buf::EMPTY) {
            ss->state = Buf::EMPTY;
        }
    }

    if (have_C) {
        sched->code = ss->lo;
        s1_ = sched;
        ss->state = Buf::EMPTY;
        out.sched_taken = true;
    } else if (have_B_emit) {
        sched->code = (uint32_t(ss->hi) << 16) | ss->lo;
        s1_ = sched;
        ss->state = Buf::EMPTY;
        out.sched_taken = true;
    } else if (rsp_discard) {
        rs->state = Buf::EMPTY;
        rs->drain = false;
        out.rsp_taken = true;
    } else if (follow_rsp && !rs->spec) {
        // the straddle's own fetch waited for it: emit
        rs->trace->code = (uint32_t(rsp_lo) << 16) | rs->lo;
        s1_ = rs->trace;
        rs->trace = nullptr;
        rs->state = Buf::EMPTY;
        out.rsp_taken = true;
    } else if (follow_rsp) {
        // it trails an RVC that may branch: wait for the scheduler
        rs->hi = rsp_lo;
        rs->state = Buf::RDY32;
        out.rsp_taken = true;
    } else if (rsp_empty && pc_low && is_rvc16(rsp_lo)) {
        // an RVC; the word's other half stays buffered
        rsp->trace->code = rsp_lo;
        s1_ = rsp->trace;
        rs->pc = rsp_pc + 2;
        rs->lo = rsp_hi;
        if (is_rvc16(rsp_hi)) {
            rs->state = Buf::RVC;
        } else {
            rs->state = Buf::HI32;
            rs->spec = true;
        }
        out.rsp_taken = true;
    } else if (rsp_empty && !pc_low && is_rvc16(rsp_hi)) {
        rsp->trace->code = rsp_hi;
        s1_ = rsp->trace;
        out.rsp_taken = true;
    } else if (rsp_empty && !pc_low) {
        // a cross-word 32-bit: its fetch waits for the follow
        rs->pc = rsp_pc;
        rs->lo = rsp_hi;
        rs->state = Buf::HI32;
        rs->spec = false;
        rs->trace = rsp->trace;
        out.rsp_taken = true;
    }
    return out;
}

} // namespace vortex
