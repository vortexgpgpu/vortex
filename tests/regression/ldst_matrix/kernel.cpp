#include <vx_spawn2.h>
#include <vx_tensor.h>
#include "common.h"

namespace vt = vortex::tensor;
using cfg = vt::wmma_config_t<VX_CFG_NUM_THREADS>;

// vx_ldm fd, imm(rs1) and vx_stm fs2, imm(rs1) (custom-3 funct3 0/2, I- and
// S-type), written as .insn so the encodings are tested independently of the
// compiler. imm[2:0] is the fragment shape, imm[11:3] a byte offset; rs1 is
// the first of J registers, a multiple of J, holding one address per row group.
enum : uint32_t {
  SHAPE_A    = 0,
  SHAPE_A_SP = 1,
  SHAPE_B    = 2,
  SHAPE_B_SP = 3, // symmetric sparse only
  SHAPE_C    = 4,
  SHAPE_WG_C = 5
};

// A fragment of a shape: J row groups of C words, CS bytes apart in a row.
struct geom_t {
  uint32_t J, C, CS;
};

constexpr geom_t geom(uint32_t shape) {
  switch (shape) {
  case SHAPE_A:    return {cfg::m_steps, cfg::k_steps, cfg::tcK * 4};
  case SHAPE_A_SP: return {cfg::m_steps, cfg::k_steps / 2, cfg::tcK * 4};
  case SHAPE_B:    return {cfg::b_sub_steps, cfg::k_steps, cfg::tcK * 4};
  case SHAPE_B_SP: return {cfg::NRB, 1, 4};
  case SHAPE_C:    return {cfg::m_steps, cfg::n_steps, cfg::tcN * 4};
  default:         return {2, 4, cfg::tcN * 4};
  }
}

constexpr uint32_t lg2(uint32_t x) {
  return (x < 2) ? 0 : 1 + lg2(x / 2);
}

constexpr uint32_t bit(uint32_t x, uint32_t i) {
  return (x >> i) & 1;
}

// the top bit of a step index of lg bits
constexpr uint32_t hi(uint32_t x, uint32_t lg) {
  return bit(x, (lg > 0) ? (lg - 1) : 0);
}

// The register the WMMA/WGMMA expansion reads element c of row group j of a
// fragment from: the TCU's bank-conflict-free operand permutations, written
// out independently of the header, SimX and the RTL.
constexpr uint32_t frag_reg(uint32_t shape, uint32_t j, uint32_t c) {
  constexpr uint32_t lgM = lg2(cfg::m_steps), lgN = lg2(cfg::n_steps), lgK = lg2(cfg::k_steps);
  constexpr bool two_sb = (cfg::b_sub_blocks > 1);
  switch (shape) {
  case SHAPE_A: // A={m[0],~m[hi],k} or {k[0],~m,m^k[hi]}
    return two_sb ? ((bit(c, 0) << 2) | ((1 - bit(j, 0)) << 1) | (bit(j, 0) ^ hi(c, lgK)))
                  : ((bit(j, 0) << 2) | ((1 - hi(j, lgM)) << 1) | bit(c, 0));
  case SHAPE_B: { // B={n^k,~k} or {k[0],k[hi]^n[hi],~n[hi]}, n the row group's first step
    uint32_t n = j * cfg::b_sub_blocks;
    return two_sb ? ((bit(c, 0) << 2) | ((hi(c, lgK) ^ hi(n, lgN)) << 1) | (1 - hi(n, lgN)))
                  : (((bit(n, 0) ^ bit(c, 0)) << 1) | (1 - bit(c, 0)));
  }
  case SHAPE_C: // C={m[0],~m[hi],~(m[hi]^n)} or {n[0],~m,n[hi]}
    return two_sb ? ((bit(c, 0) << 2) | ((1 - bit(j, 0)) << 1) | hi(c, lgN))
                  : ((bit(j, 0) << 2) | ((1 - hi(j, lgM)) << 1) | (1 - (hi(j, lgM) ^ bit(c, 0))));
  case SHAPE_WG_C: // n-major
    return (c << 1) | j;
  default: // sparse A and B: element order
    return j * geom(shape).C + c;
  }
}

template <uint32_t SHAPE>
constexpr bool frag_reg_is_permutation() {
  constexpr geom_t g = geom(SHAPE);
  uint32_t seen = 0;
  for (uint32_t j = 0; j < g.J; ++j) {
    for (uint32_t c = 0; c < g.C; ++c) {
      uint32_t r = frag_reg(SHAPE, j, c);
      if (r >= g.J * g.C || (seen & (1u << r))) {
        return false;
      }
      seen |= 1u << r;
    }
  }
  return true;
}

constexpr uint32_t pow2ceil(uint32_t x) {
  uint32_t p = 1;
  while (p < x) {
    p <<= 1;
  }
  return p;
}

// One asm block: vx_ldm from the source group, read every register of the
// fragment, vx_stm the same registers to the destination group. Group fd is
// x(32 + fd) up, so each instruction names x(fd + i) under a one-shot vx_rpfx
// that sets that field's window to 1.
#define HI_0 "x32"
#define HI_1 "x33"
#define HI_2 "x34"
#define HI_3 "x35"
#define HI_4 "x36"
#define HI_5 "x37"
#define HI_6 "x38"
#define HI_7 "x39"
#define HI_8 "x40"
#define HI_9 "x41"
#define HI_10 "x42"
#define HI_11 "x43"
#define HI_12 "x44"
#define HI_13 "x45"
#define HI_14 "x46"
#define HI_15 "x47"
#define HI_16 "x48"
#define HI_17 "x49"
#define HI_18 "x50"
#define HI_19 "x51"
#define HI_20 "x52"
#define HI_21 "x53"
#define HI_22 "x54"
#define HI_23 "x55"
#define HI_24 "x56"
#define HI_25 "x57"
#define HI_26 "x58"
#define HI_27 "x59"
#define HI_28 "x60"
#define HI_29 "x61"
#define HI_30 "x62"
#define HI_31 "x63"
#define HI(n) HI_##n
#define LDM(lo)   "vx_rpfx 1, 0, 0, 0\n\t.insn i 0x7b, 0, x" #lo ", %[gs], %[im]\n\t"
#define STM(lo)   "vx_rpfx 0, 0, 1, 0\n\t.insn s 0x7b, 2, x" #lo ", %[im](%[gd])"
#define RD(d, lo) "vx_rpfx 0, 1, 0, 0\n\t.insn i 0x13, 0, " d ", x" #lo ", 0\n\t"
#define FRAG_MOVE8(imm, a, b, c, d, e, f, g, h) \
  asm volatile (LDM(a) \
                RD("%0", a) RD("%1", b) RD("%2", c) RD("%3", d) \
                RD("%4", e) RD("%5", f) RD("%6", g) RD("%7", h) \
                STM(a) \
                : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]), \
                  "=&r"(w[4]), "=&r"(w[5]), "=&r"(w[6]), "=&r"(w[7]) \
                : [gs]"r"(s0), "r"(s1), "r"(s2), "r"(s3), \
                  [gd]"r"(d0), "r"(d1), "r"(d2), "r"(d3), [im]"i"(imm) \
                : HI(a), HI(b), HI(c), HI(d), HI(e), HI(f), HI(g), HI(h), "memory")

#define FRAG_MOVE4(imm, a, b, c, d) \
  asm volatile (LDM(a) \
                RD("%0", a) RD("%1", b) RD("%2", c) RD("%3", d) \
                STM(a) \
                : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]) \
                : [gs]"r"(s0), "r"(s1), "r"(s2), "r"(s3), \
                  [gd]"r"(d0), "r"(d1), "r"(d2), "r"(d3), [im]"i"(imm) \
                : HI(a), HI(b), HI(c), HI(d), "memory")

// Moves the fragment of SHAPE at byte offset OFF, with fd = FD, between the
// thread's source and destination regions, whose row groups are row bytes
// apart from byte S on; returns the number of wrong words.
template <uint32_t SHAPE, uint32_t FD, int32_t OFF>
uint32_t check(volatile uint32_t* src, volatile uint32_t* dst, uint32_t region_words, uint32_t row) {
  constexpr geom_t g = geom(SHAPE);
  constexpr uint32_t NR = g.J * g.C;
  constexpr uint32_t S = pow2ceil((g.C * g.CS > 32) ? (g.C * g.CS) : 32);
  static_assert((g.J == 2 || g.J == 4) && (NR == 4 || NR == 8), "unexpected fragment geometry");
  static_assert(frag_reg_is_permutation<SHAPE>(), "fragment register map is not a permutation");

  uintptr_t gs[4] = {0, 0, 0, 0};
  uintptr_t gd[4] = {0, 0, 0, 0};
  for (uint32_t j = 0; j < g.J; ++j) {
    gs[j] = reinterpret_cast<uintptr_t>(src) + S + j * row;
    gd[j] = reinterpret_cast<uintptr_t>(dst) + S + j * row;
  }
  constexpr int32_t imm = OFF | int32_t(SHAPE);
  uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#ifdef __VX_GROUP_LDST
  // The same move through the register-group builtins: the compiler picks
  // the fragment's and the addresses' register groups, so FD only names the
  // test case here.
  (void)FD;
  {
    float v[NR];
    if constexpr (g.J == 2) {
      const uintptr_t s2[2] = {gs[0], gs[1]}, d2[2] = {gd[0], gd[1]};
      vx_ldm<0, NR, 2, 0, imm>(v, s2);
      vx_stm<0, NR, 2, 0, imm>(v, d2);
    } else {
      vx_ldm<0, NR, 4, 0, imm>(v, gs);
      vx_stm<0, NR, 4, 0, imm>(v, gd);
    }
    for (uint32_t i = 0; i < NR; ++i) {
      w[i] = __builtin_bit_cast(uint32_t, v[i]);
    }
  }
#else
  register uintptr_t s0 __asm__("x28") = gs[0];
  register uintptr_t s1 __asm__("x29") = gs[1];
  register uintptr_t s2 __asm__("x30") = gs[2];
  register uintptr_t s3 __asm__("x31") = gs[3];
  register uintptr_t d0 __asm__("x12") = gd[0];
  register uintptr_t d1 __asm__("x13") = gd[1];
  register uintptr_t d2 __asm__("x14") = gd[2];
  register uintptr_t d3 __asm__("x15") = gd[3];

  if constexpr (NR == 8 && FD == 0) {
    FRAG_MOVE8(imm, 0, 1, 2, 3, 4, 5, 6, 7);
  } else if constexpr (NR == 8 && FD == 10) {
    FRAG_MOVE8(imm, 10, 11, 12, 13, 14, 15, 16, 17);
  } else if constexpr (NR == 8 && FD == 13) {
    FRAG_MOVE8(imm, 13, 14, 15, 16, 17, 18, 19, 20);
  } else if constexpr (NR == 8 && FD == 24) {
    FRAG_MOVE8(imm, 24, 25, 26, 27, 28, 29, 30, 31);
  } else if constexpr (NR == 4 && FD == 10) {
    FRAG_MOVE4(imm, 10, 11, 12, 13);
  } else {
    static_assert(NR == 4 && FD == 28, "unsupported fragment registers");
    FRAG_MOVE4(imm, 28, 29, 30, 31);
  }
#endif

  // the footprint, as word indices into the regions
  uint32_t foot[8];
  uint32_t errors = 0;
  for (uint32_t j = 0, e = 0; j < g.J; ++j) {
    for (uint32_t c = 0; c < g.C; ++c, ++e) {
      foot[e] = (S + j * row + OFF + c * g.CS) / 4;
      // each register holds the element the TCU reads from it
      errors += (w[frag_reg(SHAPE, j, c)] != src[foot[e]]);
    }
  }
  // the store wrote the footprint; clearing it lets the final scans of the
  // destination regions catch a word written anywhere else
  for (uint32_t e = 0; e < NR; ++e) {
    errors += (foot[e] >= region_words) || (dst[foot[e]] != src[foot[e]]);
  }
  for (uint32_t e = 0; e < NR; ++e) {
    dst[foot[e]] = 0;
  }
  return errors;
}

// Every offset form on one shape and register base: zero, positive, negative.
template <uint32_t SHAPE, uint32_t FD>
uint32_t check_offsets(volatile uint32_t* src, volatile uint32_t* dst, uint32_t region_words, uint32_t row) {
  constexpr geom_t g = geom(SHAPE);
  constexpr int32_t S = int32_t(pow2ceil((g.C * g.CS > 32) ? (g.C * g.CS) : 32));
  uint32_t errors = 0;
  errors += check<SHAPE, FD, 0>(src, dst, region_words, row);
  // the smallest 8-byte multiple of the column span
  errors += check<SHAPE, FD, int32_t((g.C * g.CS + 7) / 8 * 8)>(src, dst, region_words, row);
  errors += check<SHAPE, FD, S>(src, dst, region_words, row);
  errors += check<SHAPE, FD, 2 * S>(src, dst, region_words, row);
  errors += check<SHAPE, FD, -S>(src, dst, region_words, row);
  return errors;
}

constexpr uint32_t kFdB = (cfg::NRB == 8) ? 24 : 28;

// The same move through the vx_ldm/vx_stm intrinsics, with the register bases
// and 4-register groups (QS for the load, QD for the store) the fragment
// helpers of vx_tensor.h do not use.
template <uint32_t SHAPE, uint32_t FD, uint32_t QS, uint32_t QD>
uint32_t check_intrinsics(volatile uint32_t* src, volatile uint32_t* dst, uint32_t region_words, uint32_t row) {
  constexpr geom_t g = geom(SHAPE);
  constexpr uint32_t NR = g.J * g.C;
  constexpr uint32_t S = pow2ceil((g.C * g.CS > 32) ? (g.C * g.CS) : 32);
  uintptr_t gs[g.J];
  uintptr_t gd[g.J];
  for (uint32_t j = 0; j < g.J; ++j) {
    gs[j] = reinterpret_cast<uintptr_t>(src) + S + j * row;
    gd[j] = reinterpret_cast<uintptr_t>(dst) + S + j * row;
  }
  float v[NR];
  vx_ldm<FD, NR, g.J, QS, int32_t(SHAPE)>(v, gs);
  vx_stm<FD, NR, g.J, QD, int32_t(SHAPE)>(v, gd);

  uint32_t foot[NR];
  uint32_t errors = 0;
  for (uint32_t j = 0, e = 0; j < g.J; ++j) {
    for (uint32_t c = 0; c < g.C; ++c, ++e) {
      foot[e] = (S + j * row + c * g.CS) / 4;
      uint32_t w;
      __builtin_memcpy(&w, &v[frag_reg(SHAPE, j, c)], sizeof(w));
      errors += (w != src[foot[e]]);
    }
  }
  for (uint32_t e = 0; e < NR; ++e) {
    errors += (foot[e] >= region_words) || (dst[foot[e]] != src[foot[e]]);
  }
  for (uint32_t e = 0; e < NR; ++e) {
    dst[foot[e]] = 0;
  }
  return errors;
}

// A fragment at x0 names x0 for each of its registers, as a register pair at
// x0 does: vx_ldm into it writes nothing, so x1-x7 keep their values (the asm
// puts them back should the load write them), and vx_stm of it stores zeros.
template <uint32_t SHAPE>
uint32_t check_x0(volatile uint32_t* src, volatile uint32_t* dst, uint32_t row) {
  constexpr geom_t g = geom(SHAPE);
  constexpr uint32_t S = pow2ceil((g.C * g.CS > 32) ? (g.C * g.CS) : 32);
  static_assert(g.J == 2, "check_x0 takes a fragment of two row groups");
  register uintptr_t s0 __asm__("x28") = reinterpret_cast<uintptr_t>(src) + S;
  register uintptr_t s1 __asm__("x29") = reinterpret_cast<uintptr_t>(src) + S + row;
  register uintptr_t d0 __asm__("x30") = reinterpret_cast<uintptr_t>(dst) + S;
  register uintptr_t d1 __asm__("x31") = reinterpret_cast<uintptr_t>(dst) + S + row;
  uint32_t foot[8];
  for (uint32_t j = 0, e = 0; j < g.J; ++j) {
    for (uint32_t c = 0; c < g.C; ++c, ++e) {
      foot[e] = (S + j * row + c * g.CS) / 4;
      dst[foot[e]] = ~0u;
    }
  }
  uintptr_t t[7], diff;
  // x1 is listed as clobbered so that no operand is placed in it: the
  // compiler may allocate ra
  // clang-format off
  asm volatile ("mv %0, x1\n\t" "mv %1, x2\n\t" "mv %2, x3\n\t" "mv %3, x4\n\t"
                "mv %4, x5\n\t" "mv %5, x6\n\t" "mv %6, x7\n\t"
                ".insn i 0x7b, 0, x0, %[gs], %[im]\n\t"
                "xor %0, %0, x1\n\t" "xor x1, x1, %0\n\t" "xor %1, %1, x2\n\t" "xor x2, x2, %1\n\t"
                "xor %2, %2, x3\n\t" "xor x3, x3, %2\n\t" "xor %3, %3, x4\n\t" "xor x4, x4, %3\n\t"
                "xor %4, %4, x5\n\t" "xor x5, x5, %4\n\t" "xor %5, %5, x6\n\t" "xor x6, x6, %5\n\t"
                "xor %6, %6, x7\n\t" "xor x7, x7, %6\n\t"
                "or %7, %0, %1\n\t" "or %7, %7, %2\n\t" "or %7, %7, %3\n\t" "or %7, %7, %4\n\t"
                "or %7, %7, %5\n\t" "or %7, %7, %6\n\t"
                ".insn s 0x7b, 2, x0, %[im](%[gd])"
                : "=&r"(t[0]), "=&r"(t[1]), "=&r"(t[2]), "=&r"(t[3]), "=&r"(t[4]), "=&r"(t[5]), "=&r"(t[6]),
                  "=&r"(diff)
                : [gs]"r"(s0), "r"(s1), [gd]"r"(d0), "r"(d1), [im]"i"(int32_t(SHAPE))
                : "x1", "x5", "x6", "x7", "memory");
  // clang-format on
  uint32_t errors = (diff != 0);
  for (uint32_t e = 0; e < g.J * g.C; ++e) {
    errors += (dst[foot[e]] != 0);
    dst[foot[e]] = 0;
  }
  return errors;
}

uint32_t check_shapes(volatile uint32_t* src, volatile uint32_t* dst, uint32_t region_words, uint32_t row) {
  uint32_t errors = 0;
  errors += check_offsets<SHAPE_A, 10>(src, dst, region_words, row);
  errors += check_offsets<SHAPE_A, 13>(src, dst, region_words, row);
  errors += check_offsets<SHAPE_B, kFdB>(src, dst, region_words, row);
  errors += check_offsets<SHAPE_C, 0>(src, dst, region_words, row);
  errors += check_offsets<SHAPE_A_SP, 10>(src, dst, region_words, row);
  if constexpr (cfg::sym_sparse) {
    errors += check_offsets<SHAPE_B_SP, kFdB>(src, dst, region_words, row);
  }
  errors += check_offsets<SHAPE_WG_C, 0>(src, dst, region_words, row);
  errors += check_offsets<SHAPE_WG_C, 24>(src, dst, region_words, row);
  errors += check_x0<SHAPE_WG_C>(src, dst, row);
  errors += check_intrinsics<SHAPE_A, 3, 16, 20>(src, dst, region_words, row);
  errors += check_intrinsics<SHAPE_A_SP, 21, 24, 16>(src, dst, region_words, row);
  errors += check_intrinsics<SHAPE_B, 17, 20, 24>(src, dst, region_words, row);
  errors += check_intrinsics<SHAPE_C, 9, 24, 12>(src, dst, region_words, row);
  errors += check_intrinsics<SHAPE_WG_C, 22, 28, 16>(src, dst, region_words, row);
  return errors;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto lmem = reinterpret_cast<volatile uint32_t*>(__local_mem());
  const uint32_t lid = threadIdx.x;
  const uint32_t tid = blockIdx.x * blockDim.x + lid;

  if (tid == 0) {
    uint32_t shapes = (1u << SHAPE_A) | (1u << SHAPE_A_SP) | (1u << SHAPE_B) | (1u << SHAPE_C)
                    | (1u << SHAPE_WG_C) | (cfg::sym_sparse ? (1u << SHAPE_B_SP) : 0);
    *reinterpret_cast<uint32_t*>(arg->shape_addr) = shapes;
  }

  // local regions: this thread's source, then its destination
  auto lsrc = lmem + lid * 2 * LOCAL_REGION_WORDS;
  auto ldst = lsrc + LOCAL_REGION_WORDS;
  for (uint32_t i = 0; i < LOCAL_REGION_WORDS; ++i) {
    lsrc[i] = src_word(tid, i, LOCAL_SALT);
    ldst[i] = 0;
  }
  auto gsrc = reinterpret_cast<volatile uint32_t*>(arg->src_addr) + tid * GLOBAL_REGION_WORDS;
  auto gdst = reinterpret_cast<volatile uint32_t*>(arg->dst_addr) + tid * GLOBAL_REGION_WORDS;

  // row strides that are not powers of two; the global one exceeds 256 bytes
  uint32_t errors = 0;
  errors += check_shapes(lsrc, ldst, LOCAL_REGION_WORDS, 68);
  errors += check_shapes(gsrc, gdst, GLOBAL_REGION_WORDS, 68);
  errors += check_shapes(gsrc, gdst, GLOBAL_REGION_WORDS, 260);
  // the host scans the global destination regions
  for (uint32_t i = 0; i < LOCAL_REGION_WORDS; ++i) {
    errors += (ldst[i] != 0);
  }
  reinterpret_cast<uint32_t*>(arg->err_addr)[tid] = errors;
}
