// Copyright © 2019-2026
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

#include <cstdint>
#include <cstdlib>
#include "tensor_cfg.h"
#include "VX_config.h"

// The register layout of a warp's matrix fragments: the matrix loads and
// stores (vx_ldm/vx_stm) move fragments in it and the tensor core reads its
// operands from it.
namespace vortex {
namespace frag {

using cfg = vortex::tensor::wmma_config_t<VX_CFG_NUM_THREADS>;

constexpr uint32_t clog2(uint32_t x) {
  return (x < 2) ? 0 : (1 + clog2(x / 2));
}

constexpr uint32_t kLgM   = clog2(cfg::m_steps);
constexpr uint32_t kLgN   = clog2(cfg::n_steps);
constexpr uint32_t kLgK   = clog2(cfg::k_steps);
constexpr uint32_t kLgBSb = clog2(cfg::b_sub_blocks);

constexpr uint32_t hi_bit(uint32_t x, uint32_t lg) {
  return (x >> (lg ? (lg - 1) : 0)) & 1;
}

// Register offsets of the operands of MMA step (m, n, k), permuted so the
// three operands of a step never share a register bank.
//   one B sub-block:   A={m[0],~m[hi],k}, B={n^k,~k}, C={m[0],~m[hi],XNOR(m[hi],n)}
//   two B sub-blocks:  A={k[0],~m,m^k[hi]}, B={k[0],k[hi]^np,~np}, C={n[0],~m,n[hi]}
//   asymmetric sparse: B={n[hi],~(n[0]^k),~k}, C={n[hi],m,~(m^n[0])}
inline uint32_t ra_off(uint32_t m, uint32_t k) {
  if (kLgBSb == 0) {
    return ((m & 1) << 2) | ((1 - hi_bit(m, kLgM)) << 1) | (k & 1);
  }
  return ((k & 1) << 2) | ((1 - (m & 1)) << 1) | ((m & 1) ^ hi_bit(k, kLgK));
}

inline uint32_t rb_off(uint32_t n, uint32_t k) {
  if (kLgBSb == 0) {
    return (((n ^ k) & 1) << 1) | (1 - (k & 1));
  }
  uint32_t np = hi_bit(n, kLgN);
  return ((k & 1) << 2) | ((hi_bit(k, kLgK) ^ np) << 1) | (1 - np);
}

inline uint32_t rc_off(uint32_t m, uint32_t n) {
  if (kLgBSb == 0) {
    uint32_t m_hi = hi_bit(m, kLgM);
    return ((m & 1) << 2) | ((1 - m_hi) << 1) | (1 - (m_hi ^ (n & 1)));
  }
  return ((n & 1) << 2) | ((1 - (m & 1)) << 1) | hi_bit(n, kLgN);
}

inline uint32_t rb_off_sp(uint32_t n, uint32_t k) {
  return (hi_bit(n, kLgN) << 2) | ((1 - ((n ^ k) & 1)) << 1) | (1 - (k & 1));
}

inline uint32_t rc_off_sp(uint32_t m, uint32_t n) {
  return (hi_bit(n, kLgN) << 2) | ((m & 1) << 1) | (1 - ((m ^ n) & 1));
}

// At XLEN 64 a register holds two 32-bit fragment words (bits 31:0 are word
// 0), so a fragment takes half the registers. A packed micro-op runs two (or
// four) FEDP passes and writes its 64-bit result once. Its passes pair:
//   along M: pass p is m-step 2m'+p; A and C give word p, B gives word k[0];
//   along K: C word s is n-step 2n'+s (n' the B register's sub-block pair),
//            and A and B give word q to k-step 2k'+q.
// Sparse operations keep one word per register.
constexpr bool kPacked = (VX_CFG_XLEN == 64);

enum class pair_t { none,
                    m,
                    k,
                    kn };

// K pairing needs the two C words' B columns in one register: the two B
// sub-blocks of a register.
constexpr bool kKPairOk = (kLgBSb == 1);

static_assert(!kPacked || (kLgBSb == 1 ? (cfg::m_steps == 2 && cfg::n_steps == 4 && cfg::k_steps == 4)
                                       : (cfg::m_steps == 4 && cfg::n_steps == 2 && cfg::k_steps == 2)),
              "packed fragment offsets cover the 8-register tile shapes");

// Packed register offsets, chosen so that a micro-op's three operands meet
// at most two in one of four GPR banks (A at 2 mod 4, B and C at 0 mod 4);
// with K pairing on two B sub-blocks they never meet.
//   M pairing: A {m', k}, B {k[1], n/2} (one B sub-block: n), C per shape.
//   K pairing: A {m, k'}, B {n'} + k' + 1, C {m, n'^m}.
inline uint32_t pa_off_m(uint32_t mp, uint32_t k) {
  return mp * cfg::k_steps + k;
}

inline uint32_t pb_off_m(uint32_t nb, uint32_t kp) {
  return nb + (cfg::n_steps >> kLgBSb) * kp;
}

inline uint32_t pc_off_m(uint32_t mp, uint32_t n) {
  if (kLgBSb != 0) {
    return n; // the warp-group C chunk's layout, so one shape moves both
  }
  return (mp << 1) | (1 - ((n ^ mp) & 1));
}

inline uint32_t pa_off_k(uint32_t m, uint32_t kp) {
  return m * (cfg::k_steps / 2) + kp;
}

inline uint32_t pb_off_k(uint32_t np, uint32_t kp) {
  return (np * (cfg::k_steps / 2) + kp + 1) & 3;
}

inline uint32_t pc_off_k(uint32_t m, uint32_t np) {
  return (m << 1) | ((np ^ m) & 1);
}

// vx_ldm/vx_stm shapes, imm[2:0]; imm[11:3] is a byte offset
constexpr uint32_t kLdmA    = 0; // A, row-major
constexpr uint32_t kLdmASp  = 1; // sparse A, row-major
constexpr uint32_t kLdmB    = 2; // B, col-major
constexpr uint32_t kLdmBSp  = 3; // symmetric sparse B, col-major
constexpr uint32_t kLdmC    = 4; // C, row-major
constexpr uint32_t kLdmWgC  = 5; // warp-group C, row-major, one 8-register chunk
constexpr uint32_t kLdmAM = 6;   // packed, two B sub-blocks: M-paired A (MX formats)
constexpr uint32_t kLdmBM = 7;   // packed, two B sub-blocks: M-paired B (MX formats)
constexpr uint32_t kLdmMask = 0x7;
// Shape 6 with imm[3] set (packed, two B sub-blocks): a 2-k-step M-paired A,
// the WGMMA RS-mode A fragment (2 registers); its byte offset is imm[11:4].
constexpr uint32_t kLdmAMh = kLdmAM | 0x8;

// Byte strides between the words a lane holds along a fragment row
constexpr uint32_t kLdmLgCsK = clog2(cfg::tcK * 4);
constexpr uint32_t kLdmLgCsN = clog2(cfg::tcN * 4);
// Row groups of a col-major B fragment
constexpr uint32_t kLdmLgBRows = kLgN - kLgBSb;
constexpr uint32_t kLdmLgKSp   = (kLgK > 0) ? (kLgK - 1) : 0;

// Uop e of a fragment access moves register fd/fs2 + reg_off to or from
// x[rs1 | grp] + (offset | col).
// A packed fragment's uop moves the whole register (kLdmWhole) or one of its
// words.
constexpr uint32_t kLdmWhole = 2;

struct LdmUop {
  uint32_t reg_off;
  uint32_t grp;
  uint32_t col;
  uint32_t word;
};

// A packed fragment's addresses interleave K (the dense formats' A and B, a
// lane's K column doubled) and, with two B sub-blocks, N (C), so the two words
// of a K-paired register (B at any shape; A and C with two B sub-blocks) are
// adjacent in memory: one doubleword uop moves the register, half the uops and
// requests of a word per register. Every other packed register moves one word
// per uop, each at the address its unpacked word had in the interleaved
// fragment, so its uops and requests are the unpacked fragment's. The MX
// formats' shapes 6 and 7 interleave nothing.
inline bool ldm_whole(uint32_t shape) {
  return kPacked && (shape == kLdmB || (kKPairOk && (shape == kLdmA || shape == kLdmC)));
}

// The interleaved column of k-step (n-step) s: word s[0] of its pair.
inline uint32_t ldm_col_i(uint32_t s, uint32_t lg_cs) {
  return ((s >> 1) << (lg_cs + 1)) | ((s & 1) << 2);
}

inline bool ldm_valid(uint32_t shape) {
  switch (shape) {
  case kLdmA:
  case kLdmASp:
  case kLdmB:
  case kLdmC:
  case kLdmWgC:
    return true;
  case kLdmBSp:
    return cfg::sym_sparse;
  case kLdmAM:
  case kLdmAMh:
  case kLdmBM:
    return kPacked && kKPairOk;
  default:
    return false;
  }
}

// The shape an immediate names, and its byte offset: shape 6 with imm[3] is
// the 2-k-step A, whose offset is imm[11:4] (the offset of every shape is a
// multiple of its fragment's row span, so imm[3] was always 0 for shape 6).
inline uint32_t ldm_shape(int32_t imm) {
  uint32_t shape = uint32_t(imm) & kLdmMask;
  if (kPacked && kKPairOk && shape == kLdmAM && (imm & 0x8) != 0) {
    return kLdmAMh;
  }
  return shape;
}

inline int32_t ldm_offset(int32_t imm, uint32_t shape) {
  return imm & ~int32_t((shape == kLdmAMh) ? 0xF : kLdmMask);
}

inline uint32_t ldm_count(uint32_t shape) {
  uint32_t words;
  switch (shape) {
  case kLdmA:
  case kLdmAM:
    words = 1u << (kLgM + kLgK);
    break;
  case kLdmAMh:
    words = 2u << kLgM;
    break;
  case kLdmASp:
    words = 1u << (kLgM + kLdmLgKSp);
    break;
  case kLdmB:
  case kLdmBM:
  case kLdmBSp:
    words = cfg::NRB;
    break;
  default:
    words = 8;
    break;
  }
  return ldm_whole(shape) ? (words / 2) : words;
}

// A K-paired register's uop e: e = {k', m} (A), {k', n} (B, n the register's
// row group), {n', m} (C); the column steps over a word pair.
inline LdmUop ldm_uop_k(uint32_t shape, uint32_t e) {
  LdmUop u{0, 0, 0, kLdmWhole};
  switch (shape) {
  case kLdmA:
    u.grp = e & 1;
    u.col = (e >> 1) << (kLdmLgCsK + 1);
    u.reg_off = pa_off_k(e & 1, e >> 1);
    break;
  case kLdmB: {
    uint32_t n = e & ((1u << kLdmLgBRows) - 1), kp = e >> kLdmLgBRows;
    u.grp = n;
    u.col = kp << (kLdmLgCsK + 1);
    u.reg_off = kKPairOk ? pb_off_k(n, kp) : pb_off_m(n, kp);
  } break;
  default:
    u.grp = e & 1;
    u.col = (e >> 1) << (kLdmLgCsN + 1);
    u.reg_off = pc_off_k(e & 1, e >> 1);
    break;
  }
  return u;
}

// A packed word uop e moves word w = e / (count / 2) of a register: all first
// words, then all second words, so a register's second word waits at most for
// the write of its first.
//   A: word w of {m', k} is m = 2m'+w (K interleaved but for shape 6);
//   B (shape 7): of {k', n}, k = 2k'+w;
//   C: of {m', n} (n for the warp-group chunk), m = 2m'+w.
constexpr uint32_t kLgMp = (kLgM > 0) ? (kLgM - 1) : 0;

inline LdmUop ldm_uop_m(uint32_t shape, uint32_t e) {
  uint32_t half = ldm_count(shape) / 2;
  uint32_t w = e / half, i = e % half;
  LdmUop u{0, 0, 0, w};
  switch (shape) {
  case kLdmA:
  case kLdmAM:
  case kLdmAMh: { // i = {k, m'}
    uint32_t mp = i & ((1u << kLgMp) - 1), k = i >> kLgMp;
    u.grp = 2 * mp + w;
    u.col = (shape == kLdmA) ? ldm_col_i(k, kLdmLgCsK) : (k << kLdmLgCsK);
    u.reg_off = pa_off_m(mp, k);
  } break;
  case kLdmBM: { // i = {k', n}
    uint32_t n = i & ((1u << kLdmLgBRows) - 1), kp = i >> kLdmLgBRows;
    u.grp = n;
    u.col = (2 * kp + w) << kLdmLgCsK;
    u.reg_off = pb_off_m(n, kp);
  } break;
  case kLdmC: { // i = {n, m'}
    uint32_t mp = i & ((1u << kLgMp) - 1), n = i >> kLgMp;
    u.grp = 2 * mp + w;
    u.col = n << kLdmLgCsN;
    u.reg_off = pc_off_m(mp, n);
  } break;
  default: // warp-group C, i = n: register n holds rows 0 and 1
    u.grp = w;
    u.col = i << kLdmLgCsN;
    u.reg_off = i;
    break;
  }
  return u;
}

// Uop e moves element e of the fragment, column by column, the order the
// MMA's K-outer steps read them, so its first steps find their operands loaded
// first; its register is the one the fragment register layout puts the
// element in.
inline LdmUop ldm_uop(uint32_t shape, uint32_t e) {
  if (kPacked && shape != kLdmASp && shape != kLdmBSp) {
    return ldm_whole(shape) ? ldm_uop_k(shape, e) : ldm_uop_m(shape, e);
  }
  LdmUop u{0, 0, 0, kLdmWhole};
  switch (shape) {
  case kLdmA: { // e = {k, m}: row group m, word column k
    uint32_t m = e & ((1u << kLgM) - 1), k = e >> kLgM;
    u.grp     = m;
    u.col     = k << kLdmLgCsK;
    u.reg_off = ra_off(m, k);
  } break;
  case kLdmASp: { // e = {k, m} over half the K steps; registers in element order {m, k}
    uint32_t m = e & ((1u << kLgM) - 1), k = e >> kLgM;
    u.grp     = m;
    u.col     = k << kLdmLgCsK;
    u.reg_off = (m << kLdmLgKSp) | k;
  } break;
  case kLdmB: { // e = {k, n}: a col-major B row is one of its columns (a pair with two sub-blocks)
    uint32_t n = e & ((1u << kLdmLgBRows) - 1), k = e >> kLdmLgBRows;
    u.grp     = n;
    u.col     = k << kLdmLgCsK;
    u.reg_off = rb_off(n << kLgBSb, k);
  } break;
  case kLdmBSp: // symmetric sparse: one row per register
    u.grp     = e;
    u.reg_off = e;
    break;
  case kLdmC: { // e = {n, m}
    uint32_t m = e & ((1u << kLgM) - 1), n = e >> kLgM;
    u.grp     = m;
    u.col     = n << kLdmLgCsN;
    u.reg_off = rc_off(m, n);
  } break;
  default: // warp-group C, e = {n, m}: n-major registers, two row groups
    u.grp     = e & 1;
    u.col     = (e >> 1) << kLdmLgCsN;
    u.reg_off = e;
    break;
  }
  return u;
}

} // namespace frag
} // namespace vortex
